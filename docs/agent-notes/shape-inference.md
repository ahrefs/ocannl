# Shape inference and einsum

The solver, einsum notation, row and dim variables, padding-mode windows.

Part of the agent notes; the [index](../agent-notes.md) carries the scope discipline and the other
files.

## Operators, lexing and solver deferral

- Operator gotchas: unary sum-reduction is `++` (einsum1, e.g. `a ++ "i => 0"`); `+++` is the
  BINARY `outer_sum`, not a reduction. `m ++ "ii => i"` extracts diagonals. The `%op` `O` scope
  has the full comparison set `<`, `<=`, `>`, `>=`, `=`, `<>` (plus `not`, `where`) since the
  `Cmple` primitive (staging#216); `<=` is IEEE-exact (NaN-false), not a `not <` composite.
  A NUMBER in an axis spec is a fixed-index placement (size k+1 axis, value at slot k), not "axis
  N": per-axis index grids are `range n ++ "i=>i0"` ([n,1]) and `range n ++ "j=>0j"` ([1,n]),
  and comparing them broadcasts to an [n,n] grid; `range_of_shape` gives row-major flattened
  offsets, not per-axis indices. In `%op` only numeric literals auto-lift to tensors — a
  let-bound float needs `!.x`.
- The single-char einsum lexer inserts a comma after each identifier or fixed index. Call
  `Lexer.token` once per parse so each parser and each diagnostic reparse has its own pending
  separator (gh-ocannl-1537).
- Solver deferral discipline: `unify_dim` solves eagerly (recursing internally), so any
  constraint it RETURNS is a deferral that cannot progress in the current env — e.g. a conv axis
  whose kernel dim is still a variable. Deferrals are idempotent: re-solving one in place
  livelocks; hand it to the driver's next pass, where substitution can make it actionable
  (`solve_inequalities` is the pattern). Executable probe for output-only windowed specs:
  `test/einsum/test_conv_output_only.ml`. A `Shape` call site of `unify_row` outside the driver
  pushes what it returns onto `active_constraints`, never asserts it empty: `deduce_within`
  (`~deduced:Input_equals_output`) defers an unpadded window over an open kernel and a held window
  pair (gh-ocannl-2030, `test/einsum/input_equals_output_deferral.ml`).
- A valid window's kernel can be a composite expression (gh-ocannl-2254): concatenation
  cancellation can bind it to `[2v; 1]`. Infer its size through `unify_dim` on that expression,
  then recheck the window's forward basis rule only once substitution sizes the kernel. If its
  own equation defers, retain the window without recursing on it. Pass `settling` through the
  inverse and its single concat residual so a nested stride chooses its basis at the fixpoint,
  rather than a shape-row guess (gh-ocannl-2245's filler rule makes this choice ambiguous). Deferral and the shared
  `closing_dim_dependencies` reader include every kernel variable inside `Concat` and `Affine`,
  in ordinary closing and the stage-7 fixed-index prepass; rigid symbolic kernels cannot equal a
  concrete size. Pins: `test_concat_order_independence.ml`.
- A stored round-up total can retain a dimension solved at Stage1, when its coefficient must
  stay lazy (gh-ocannl-2032). `apply_row_constraint` normalizes both sides of `row_conjunction`:
  a range against a stale `Strided_var` defers, and an early `Shape_row` adds a copy each pass.
  `round_up_total_termination` bounds that incremental reproducer with `Bounded_run`, also pinning
  lazy coefficients and the driver's stage-4 shape-row insertion order. After gh-ocannl-2126 the
  driver still inserts ordinary `Shape_row`s at stage 4; no user path to the stage-2 case is shown.
- A deferred valid-window equality constrains guessing order too (gh-ocannl-2156): its plain
  extent waits for the window, and a kernel inferred from a fixed extent waits for the iterator.
  `solve_inequalities` recomputes these dependencies after substitution and threads them through
  terminal, `Shape_row` and row-constraint closing (the composite-part close too, gh-ocannl-2159).
  A blocked composite total keeps one explicit revisit, without appending a fresh shape closer
  on each retry: duplicate closers can prevent a cyclic window from reaching the final fixpoint.
  Known bounds propagate and unsized parameters still refuse; at a final fixpoint one waiting dim
  may close, preferring a kernel, to break cycles with or without a fixed extent. Shape, cycle and
  executed pins: `input_equals_output_deferral.ml` and `product_tie_concat_affine.ml` in `test/einsum/`.
- The occurs check around ONE row variable (the equal-variable arms of `unify_row` and
  `solve_row_ineq`, gh-ocannl-2036) turns on which side has the surplus axes. An equation with
  unequal totals, and an inequality whose OPERAND has the surplus, hold for no finite value and
  raise "Infinite number of axes by self-reference" (`self_reference_error`). An inequality whose
  RESULT has the surplus is satisfiable (`<v>.[2] >= <v>` at `v = []`): it defers like the shifted
  case, keeping the outer-anchored overlaps, and the substituted check decides it once `v` is
  solved or closed. Einsum equates operands with their slots without broadcasting, so one tensor in
  two slots that put different axes around one `..c..`
  (`st +* "...|h,w,..c..; ...|..c.. => ...|h" st`) is a true refusal, and `(st *. x) +* ... st` is
  the program meant. Pinned by `test/einsum/test_row_self_reference` (last block) and
  `test/operations/self_contraction_occurs`.
- gh-ocannl-2154's program (`st *. 2` self-contracted, then `y + p *. x`) had two false refusals
  in a row (`contraction_pointwise_closing`, executed). First, Stage6a's balanced-flank trial
  `[w].<c> = <m>.[a]` committed the empty overlap in the pass where the `Shape_row` closed `m` (p's
  middle, holding `st`'s resolve-at-use mark through the einsum) to its use-site bound `<r>.[4]`.
  Two guesses collided, with no deterministic bound left to drain, so the closing stages became one
  replay search over those overlaps (`Row.solve_closing_stages`, see the gh-ocannl-2037 bullet below). Second,
  `solve_row_ineq` held two closed rows with a leading result surplus (`[v].[4; 5] >= [3; 4; 5]`) to
  stage 7, where the final `Shape_row` guessed `v` from the literal's `1_(bcast_if_1)` before the
  flat pairing bounded it by 3. Closed rows are aligned already, so they no longer wait. Inferred:
  `st=[1]`, `p=[1;4;1]`, `y=[1]`, `q=z=[3;4;5]`. The added scalar witness (`st=[]`, `p=[1;5]`) is
  also valid, but it is not what the closing policy picks: it would need p's middle to skip its
  use-site close.
- Deferral audit (gh-ocannl-2210): no two closed rows reach `solve_row_ineq`'s final
  wildcard. The earlier closed-result rank check refuses a longer operand immediately
  ("Too many axes in an operand"); all other closed pairs take the flat-pairing arm.
  `test/einsum/test_row_self_reference.ml` pins every marker split of ranks 1 and 2 at
  Stage1 and Stage7. The equal-variable surplus/shifted arms, leading-result-surplus
  guard and open-result/closed-operand arm each require an open row. The stage-6 close
  and rank-expansion template also re-emit the inequality, alongside an equation that
  makes progress, and each requires an open row. No closing policy or error timing changed.

## Concatenation arithmetic in the solver

- `Row.Concat` dimensions (block tensors, `^` in specs) are solved as ARITHMETIC SUMS, not
  structural lists: equality lives in `unify_dim` (single-component unwrap, `Concat=Dim`
  subtraction, cancel-common residuals, nested-`Concat` flattening), and the equal-arity
  all-`Var` pairing must fire at ANY solver stage or incremental Stage-1 solving livelocks. It is
  the only pairing: unequal arity or a solved size on a side waits in the arithmetic arm until the
  components are sized (gh-ocannl-2368), since pairing there chooses a split the sum does not force.
  Solver-level facts are testable directly via `Row.solve_inequalities` on hand-built
  constraints (`test/operations/test_concat_dim_solver.ml`).
- A concatenation arm may decide a basis only as the fully solved check would (gh-ocannl-2191):
  the axis takes its components' one claim (`concat_claim`: none for `default` and `bcast_if_1`
  at size <= 1), and an arm that cannot keep that exact defers the unchanged equation. Three arms
  decided on partial information, so the verdict followed constraint order (96 of t2129's 16730
  systems): `bcast_if_1` above size 1 was claim-free in concatenations only (fixing that alone left
  96); the `Concat = Dim` residual merged a solved claim with a `default` size the fully solved arm
  refuses; and the `Concat = Concat` arms dropped a side's claim (subtracting a solved side,
  cancelling to a zero residual, `cancel_common_dims` cancelling `2_a` against `2_a`). Reading
  `bcast_if_1` as claim-free at every size instead also ends the order dependence, but the solver
  then refuses its own answers: `subst_dim` sums solved concatenations into plain Dims, which Dim
  equality compares strictly. The recipe that caught both: re-solve each accepted store with its
  answer stated first (`test/einsum/test_concat_order_independence.ml`). Still open: a residual
  variable whose tag is not forced (claim-free or the size's claim) takes the claim, so a later
  `u = 3_default` meets it in one order and not the other (gh-ocannl-2095's algebra).
  With one free variable per side and unequal solved sums carrying the same claim, close the
  component on the larger-sum side first, while the smaller-sum side waits (gh-ocannl-2223).
  Keep the original equation: even if the nonzero arithmetic residual retains the shared claim,
  dropping its other copy falsely refuses a later `k = 3_default`. The order-independence test
  pins both that later constraint and the open examples (`u = 1`, `k = 3_a`, and `h`). This returns
  the two rule-consistent deferrals from staging#2006's 297 newly refused stores plus one of its
  96 inert-atom cases (`bcast_if_1` above size 1); equal solved sums still wait. A use-site GLB
  on the waiting side is the one bound carried across the sum (gh-ocannl-2268,
  `concat_bounded_waiting`): the waiting variable is the closing one plus the sum difference, so
  it exceeds 1, cannot be the top its bound admits, and closes to that GLB at stage 7 before the
  closing side guesses. Adding `k >= 5_default` to the example then settles to `u = 3_a,
  k = 5_default` in every order and batched, the answer accepted when stated first (refused in
  all six orders on the base). The literal transfer, closing `u` at the bound shifted by the
  difference, stays refused: the equation then sizes `k`, which takes the shared claim against
  its own `default` GLB. It fires only above the difference plus 1, where the minimal guess of
  `u` must miss the bound: at `k >= 3_a` the old order gives `u = 1_(bcast_if_1)`, which a bound
  `u >= 2_default` needs (forcing `k` would give `u = 1_a`). A GLB not above the difference
  (`k >= 2_default`) stays refused: closing `k` there would size `u` to 0 (next bullet).
  The test's bounded sub-search (gh-ocannl-2223's store with at most one bound on `k` and one on
  `u`, sizes 2-6, every tag: 1,764 stores) measures the reach: 177 accepted on the base, 213
  after, the 36 new all refused before, no accepted store changed (210 since gh-ocannl-2316
  refuses the three that sized `u` to 0). Two plain GLBs with the positive residual size above
  1 now close together (gh-ocannl-2317): `k >= 5_default ; u >= 3_default` gives both plain
  dimensions because neither can broadcast and both sums already carry the shared claim. Closing
  `k` alone gave `u` the shared tag, which its own bound rejects. A plain bound at the minimum
  with an unbounded closing component also goes first: `k >= 3_default` gives `u = 1_a`, the
  existing positive residual. A competing held dimension or row relation on either component
  can supply its tag during closure, so the new choices require an independent pair. Both answers
  are accepted when stated first. The bounded sweep adds 12 stores (222 accepted), nine matching
  plain pairs and three plain bounds at the minimum. All 210 previously accepted stores retain
  their exact answers. For that shared `a` store, `k >= 5_default ; u >= 3_h` forces a
  conflicting `h` claim. The joint close also accepts a waiting GLB carrying the shared claim
  when the closing GLB is plain and matches the residual above 1 (gh-ocannl-2369):
  `k >= 5_a ; u >= 3_default` gives both GLBs. At the minimum, a plain waiting GLB and a
  plain closing GLB above 1 give the waiting GLB and a broadcast top:
  `k >= 3_default ; u >= 2_default` gives `k = 3_default, u = 1_(bcast_if_1)`. Both choices
  require independent components and a closing component that cannot be empty through an alias.
  The bounded sweep's `--dump-bounded-outcomes=PATH` comparison against the gh-ocannl-2368
  merge found 24 new accepted stores (246 of 1,764), with all 222 previous answers unchanged
  in every order and batched. Several free components and equal sums still wait without bounds.
  Compare future dumps with `tools/compare-bounded-outcomes.py` using the exact expected
  row counts for each transition. Counts include ordered and batched rows, so the gh-ocannl-2369
  comparison expects 600 refused-to-accepted rows across the 24 stores. The comparator checks
  coverage relative to its two inputs. Atomic publication prevents two identically interrupted
  runs from agreeing on a prefix. The exporter test injects a batch exception after an ordered
  row and checks that the fresh destination is absent. The residual-one choice also applies
  to named closing bounds above 1 (gh-ocannl-2419). For `k >= 3_default` and `u >= 2_h`
  under claim `a`, the same witness satisfies the bound because the size-one broadcast top
  admits any result basis. It contributes no claim to either concatenated sum. The order test
  pins `k = 3_default, u = 1_(bcast_if_1)` in 24 orders and in a batch. The bounded sweep
  adds 45 stores (1,125 rows) and preserves the exact answers of all 246 previously accepted
  stores.
- No path sizes a non-emptiable concatenation component to 0 (gh-ocannl-2316, gh-ocannl-2368,
  gh-ocannl-2418). Zero permission is split into environment sets (with `discardable_vars ⊆
  emptiable_vars` held at `add_zero_permissions` / `solve_inequalities` entry, and `non_zero_vars`
  recording variables that appear both as a concatenation component and as a required
  standalone/affine axis in a spec, overriding zero permissions across shared captures even against
  an already-solved 0 without touching plain non-concat specs), all read through aliases by the
  shared `marked` helper via `dims_mentioning` (as is `concat_component_vars` in
  `is_concat_component`), so unrelated closure guesses avoid scanning the component set and no
  verdict depends on which variable of an alias class substitution presents:
  - Structural emptiability (`emptiable_vars`, read via `may_be_empty`): computed by
    `Shape.compute_emptiable_vars` / `emptiable_and_required_of_bios` (the four-quantifier
    complement test in both directions minus variables appearing in any non-`Concat` axis of any
    slot; the intersection with the spec's `Concat` variables goes into `non_zero_vars`) for
    `Block`, `Permute`, `Einsum` and `Einsum_tern`, carried through `derive_projections`,
    `product_space_shape`, and `Shape.Scheme`. It lets a stated or forced 0 bind a component
    without licensing closure to guess one.
  - Closure's guess-to-0 permission (`discardable_vars`, read via `closure_guesses_empty`): set by
    `Block` (`++^`) only. Closure's four guess-to-0 sites, `refuse_concat_component_guess`'s
    exemption (which now reads `is_concat_component` through aliases too, fixing aliased
    representatives escaping gh-ocannl-1656), and `concat_bounded_waiting`'s new-choice guard read
    `closure_guesses_empty`. `concat_bounded_waiting`'s usual close (the waiting side takes its GLB)
    applies to a closing component that closure would guess empty too: an empty one would size the
    waiting side to the difference under the shared claim, which its GLB refutes.
  - Arithmetic: in `unify_dim`'s `Concat`/`Dim` arm a zero residual on a single non-emptiable `Var`
    waits once its basis is decided (a conflict still refuses, so a GLB merge of `4` and `[u; 4_a]`
    still demotes to the broadcast top), and closure then sizes the component (here, refused by the
    sum); a single-component zero residual (`[k; u; 2] = [k; 2]`) flows into `Concat`/`Dim` after
    cancellation too. When the variable may be empty, the zero-residual arm holds until the Stage
    2+ fixpoint (`settling`) and then adopts a compatible `Dim 0` GLB basis or falls back to
    `0_default`, so `[4_rgb; u] = 4_rgb` accepts `u = 0_default` or `u = 0_rgb` while catching a
    conflicting `0_hsv` GLB in every order. A zero-residual named claim with no solved carrier is
    held while Stage-1 emptiability aliases can still register or while the variable may be empty
    (so an explicit `0_rgb` is accepted under `sum_solved_components`, while an unstated
    discardable segment guesses `0_default` and fails at closure). Out of scope: a hand-built
    non-variable component (an affine `2v`) left alone with a zero residual, whose `v = 0` the
    affine arms construct.
  - Pairing: only the equal-arity, variables-only, no-solved-component case pairs (the first
    `Row.Concat` bullet). A stage-4+ generalization paired the rest too and left the leftover to
    arithmetic: `[a; b; c] = [d; e]` gave `c = 0`, `[a; b] = [4; e]` chose `b = 4`, and `[a; b;
    2] = [d; e]` was refused. The equation now waits; arithmetic sizes the last component once
    the others are known, and closure closes it at stage 7 (an einsum component is refused,
    gh-ocannl-1656).
  - Statement: a constraint stating a concrete 0 (`0`, `Concat []`) for a variable that may not be
    empty waits while constraints register and is refused from stage 5 (`stated_zero`, read where
    `solve_inequalities` dispatches a `Dim_eq` or a `Dim_size`: a setter's number is a `Dim_size`
    when its reference carries no basis, and must meet the same verdict as the `Dim_eq` it
    otherwise is). A published solution re-delivered through the same arm is judged as a statement
    too, which is conservative. Out of scope: a literal 0 written as a row's axis (a 0-extent
    tensor axis), which `unify_row` passes to `unify_dim` axis by axis; such a row is a shape,
    not a size statement. Waiting keeps one verdict when the alias or the emptiable mark arrives
    after the 0 (`u = 0; u = w` with `w` emptiable is accepted in both orders). A 0 that reaches a
    variable through a variable already sized 0 is no statement: `u = w` after `w = 0`, or a row
    equation substituting `w`, gives `u = 0` in either order, since every 0 binding passed the rule.
    Equal values are no alias: `w = 0; u = 0` refuses `u`. Because `stated_zero` reads only
    `may_be_empty` (no blanket `is_concat_component` exemption), `p^o => o` with stated `o = 0` is
    refused on both `++` and `++^`, while `p^o^q => o` with `q = 0` (stated or forced) still solves
    and uncaptured `a => a^b` stays refused.
  - History and pins: before gh-ocannl-2316, `[u; 2v]=[k; 2 T]` with `k = 2_default` first gave
    `u = 0_T` (eighteen bounded runs, now refused in every order); before gh-ocannl-2368 a stated
    `u = 0` was accepted in every order; before gh-ocannl-2418 `stated_zero` exempted any
    registered concat component and `refuse_concat_component_guess` checked plain membership.
    `solve_dim_ineq`'s discardable count, which keeps a broadcast inequality rather than an
    equation, still reads plain membership: it is not a zero rule. Pins: `test_zero_component`,
    `test_alias_guesses_empty`, `test_aliased_concat_component_refused`,
    `test_unequal_arity_waits` in `test/operations/test_concat_dim_solver.ml`,
    `test/einsum/concat_extraction.ml`, and the stated-zero runs of
    `test/einsum/test_concat_order_independence.ml`. The refusals among them also pin
    `zero_waits`' invariant that no settling arm binds a held stated 0: each holds its 0 through
    the stage 2-4 fixpoints where `settle_window` probes it, so a mutant settling arm firing on a
    bare `Var = Dim` turns the stated-0 refusals among them red.
- Whole-sum minimum and zero-padded identity for concatenated axes (gh-ocannl-2916):
  - An `At_least_dim` meeting an open `Concat` or `Affine` stays on the `solve_inequalities`
    worklist (`Dim_constr` re-emits it with its original whole-extent minimum) until
    `solved_extent_of_dim` knows the extent or substitution reduces it to a `Var`;
    `apply_dim_constraint` checks the whole extent once known (including rigid symbolic components,
    so `concat_axis_consumers`'s symbolic fixed-index case discharges and reaches its projection
    diagnostic rather than staying pending forever) and never weakens an open `Affine` into a
    quotient or applies a plain-stride fallback to an unpadded window with an open kernel. Retained
    `At_least_dim` constraints supply no basis and are excluded from `concat_bounded_waiting`'s
    competing-equation check. Never distribute a whole-sum minimum across multiple open components
    (when flattening leaves a single open component beside solved `Dim` sizes, `window_minimum`
    subtracts the solved sizes and passes the residual on while keeping the whole-sum check,
    gh-ocannl-3087).
  - In `unify_dim`'s equal-arity variable-pairing arm for `Concat = Concat`, once `cancel_common_dims`
    has cancelled all structurally identical claim-free components (including neutral `0`s), pairing
    the sole residual pair discharges directly without re-running on `(dim1, dim2)` (and longer
    residuals recurse on the residuals only), preventing a manufactured stricter bare-variable
    identity when both variables later solve to `0_(bcast_if_1)` or `0_rgb`.
  - Open `Concat` preservation across substitution (gh-ocannl-2948, removing gh-ocannl-2916's
    zero-erasure boundary): `s_dim_one` and `subst_dim` share one closing rule
    (`close_concat_if_concrete` via `concrete_extent` / `sum_solved_components`), keeping every
    open `Concat` intact (no zero filter, no `[ single ] -> single` unwrap) until all components are
    `Dim _`. In `unify_dim`, a bare-variable neutral zero-padded self-equation
    (`Var v = Concat [v; 0]`, `is_zero_padded_var` dropping claim-free zeros after `flatten_concat`)
    is held until `v` is solved so `sum_solved_components` decides basis compatibility (accepting
    `4_default` / `0_rgb`, refusing `0_(bcast_if_1)` / `1_(bcast_if_1)`). Before singleton
    peeling, `Concat [ Var x ] = Concat dims` with `neutral_zero_padded_var_of_concat dims = Some y`
    discharges when `x = y` and otherwise keeps both components under sum semantics
    without binding `x := [y; 0]`. Multi-component peeling (`[c] = [a; b]`) stays intact.
    `Concat [ x ], Dim n` flows into `Concat xs, Dim n`, which rejects a whole sum tagged
    `0/1_(bcast_if_1)` and retains claims that normalizing multi-variable residuals would lose.
    An emptiable zero residual settles at the Stage 2+ fixpoint with a compatible zero GLB or
    `0_default`. At total extent zero a sole remaining component must supply a missing named
    claim. At a positive total an unstated discardable segment still guesses `0_default`.
  - Concatenation tag choices (gh-ocannl-3000, `test_concat_order_independence`): a neutral
    single-variable sum folds both `default` and `bcast_if_1` to `default` at sizes 0 and 1.
    Hold pairs of these sums through registration. Before each pass `share_concat_emptiability`
    propagates structural permission across pending pairs until no endpoint gains it, before a
    stated zero can consume the middle of a chain. Required nonzero variables block propagation.
    Stage 2/3 fixpoints settle individual tags first (a unit residual tries `default`, then
    `bcast_if_1`), then link still-open pairs. Each successful choice binds a variable.
    The eager equal-arity pairing described above applies to multiple pairs or a cancelled
    open component. Only in the latter case does a sole pair discharge directly. After cancelling
    only solved claim-free components, retain the sole pair as singleton sums (gh-ocannl-3052).
    Thus `[u; 2] = [w; 2]` admits `1_default` and `1_bcast_if_1` in every order.
    With only `u` emptiable, both registration orders and both batch permutations let `w`
    inherit empty permission and preserve a forced zero claim (gh-ocannl-3070). When a raw
    `Dim_eq (Concat xs, Concat ys)` arrives during `defers_concat_tags ~stage` and cancelling
    claim-free literal solved components (including at least one positive size, via
    `positive_padded_concat_pair`) leaves a sole variable on each side where one is already a
    permitted zero (`may_be_empty` and substituted to `Dim 0`, with `solve_var_dim` and `unify_dim`
    preserving `emptiable_vars` across `Var = Var` aliases in either arrival order relative to
    `Dim 0`, sharing the required-nonzero guard via `share_emptiable_var`) and the other is still
    an open `Var`, `process_constraint` rewrites the equation to singleton sums `Concat [Var x] =
    Concat [Var y]` before `unify_dim` folds the concrete side. The next pass runs
    `share_concat_emptiability` (still respecting `non_zero`) and exposes a zero-total sum to
    `unify_concat_dim`. The alias preservation also resolves equation-first alias-after-zero
    chains and neutral zero-padded pairs (`[x; 0] = [y; 0]`) after `x = w, w = 0`.
    A raw `Row_eq` between two closed single-axis rows gets the same positive-padding recovery
    before `subst_row` folds either axis (gh-ocannl-3101). It does not split larger or open rows.
    For neutral padding (`[x; 0] = [y; 0]`), both forms share permission before a known
    zero folds, then use their own unifier because the total stays zero (gh-ocannl-3134).
    **Boundary.** Through a shared row or dimension variable, binding both sums before
    `x = 0` works. If the zero precedes the second binding, the stored `[x; 2]` has already
    become a size indistinguishable from a standalone 2. Then `[y; 2] = 2` grants no permission,
    waits at Stage 2 and fails at closing with `solved dimensions for axis: mismatch`.
    For `0_rgb` the solver refuses at Stage 2 with `concat: conflicting dimension bases`.
    Equate the parts directly to retain the connection. A literal `[0; 2]` grants no permission.
    At tensor level each spec must also permit its own empty part during projection.
    For a length-2 input, take `a => x^a` followed by `y^2 => ` with captured `y`.
    Here `Shape.set_dim x 0` carries no basis, so its `Dim_size` waits for the ordinary
    equations whether called before or after the second operation. Both placements reach
    closure publication. Only projection refuses with `y is sized 0`.
    Setting `y` to zero or equating the captures alone cannot change that spec. To extract
    the nonempty part use `y^b => b` with `Shape.set_dim b 2`, then reduce it if needed.
    In `[k; u] = [k; w]`, `k` may later supply a name, so the residual sums alone cannot
    decide the claims. Mixed unit tags remain order-dependent while `k` is open.
    The bounded dump also includes
    the rigid and valid-window zero residuals against the shared bound `[k; 3_rgb]` in both
    orders and batched. Only the window has an extent `u` to close.
    The new holds end at the Stage 4 GLB commit threshold. Inspecting a trial's returned
    constraints would miss `[x; 0] = 1_default` elsewhere on the worklist when the trial
    unifying `[x; 0]` with 4 binds `x` outright.
    An open component cancelled at equal solved sizes can supply a missing claim on either
    side. Hold the equation while that choice is open. With matching claims, check the residual
    immediately so an impossible zero still demotes a GLB trial. After sizing an empty segment, recheck
    the original sum so `[k; u; 0_rgb] = [k; 0_rgb]` still refuses `k = 4_hsv`. The existing
    matching-name hold waits for substitution at every stage.
    Closing readers (`eliminate_dim_entry`, `close_dim_terminal`,
    `pending_minimum_size`) still exclude `is_zero_padded_var` self-bounds via `non_self_glb` so
    closure cannot stall. Extent-only policy readers (`marked` and `is_resolve_at_use_dim_in`
    sharing `marked_with` over `dims_mentioning`, `Dim_constr` for `At_least_dim`,
    `collect_dim_factors` for `Total_elems`, and `subst_row_constraint_impl`'s `Strided_var`
    counter substitution) recognize a zero-padded single-component `Concat` via
    `zero_padded_single_of_concat` / `zero_padded_var_of_concat` / `flatten_concat`.
  - Pins: `test_concat_at_least_dim_retained` and `test_concat_zero_padded_equality` in
    `test/einsum/test_concat_dim_solver.ml` (Row-level in both arrival orders, plus a tensor-level
    `Shape.For_testing.with_closure_publication_hook` pin proving refusal precedes closure
    publication), and the `open Concat preserved across substitution (gh-ocannl-2948)` case in
    `test/einsum/test_concat_order_independence.ml` (latent `[y; z] <= v`, all four gh-ocannl-2948
    counterexamples in all arrival orders / batched / replay, and `marked`/`resolve_at_use_dim`
    controls).

## Row closing and parameter closure

- A nonidentity plain or padded stride derives `default` from a claim-free extent
  (gh-ocannl-2245), through `stride_input_basis` in substitution and unification. Copying
  `1_(bcast_if_1)`'s tag onto size 2 created a concatenation claim from a filler: 20 of
  gh-ocannl-2191's refused stores return to solved. Its reported group of 25 also contained
  five stores with both `[u; 2v]=[k; 2 default]` and `[u; 2v]=[k; 2 bcast_if_1]` (alone or
  with one window pair). Their old all-top answer drops the explicit size-2 atom's claim,
  so they remain refused; finding other sizes/tags is a separate concatenation search problem.
  Twenty atom-counterpart stores become refused. The original 16,730-store pool accepts 1,689
  before/after on base `608c490e`, and 1,692 before/after on `39bdb75d` after gh-ocannl-2223;
  the combined expanded pool accepts 2,358 stores in 8,484 runs, with no order dependence,
  self-refusal, or batch/individual difference.
  Identity strides keep the tag; atoms keep their claim.
  Reverse inference filters candidates through the forward rule and defers an ambiguous
  size-1 result through the window settling mechanism. Thus `2_default / 2` can be
  `1_default` or the top, while `2_(bcast_if_1) / 2` has no candidate and is refused.
  Equal strides cannot cancel over open extents: that would equate tags the stride maps
  together, reintroducing order dependence. They use the held padded-window pair path.
  `test_concat_order_independence` checks the original pool, plain/padded stride families,
  identities, pairs and a pinned matrix in both orientations and registration orders;
  undoing the fix fails the settling claim and matrix while reaching every claim.
- `Shape.compute_row_product` must not latch a product while the row still ends in an open
  `Row_var` — the historical bug silently resolved xavier/kaiming fan products to 1 for every
  `{ w }` param with an inferred input row (fixed; regression `test/operations/layer_norm_1d.ml`,
  `test_default_init_std.ml`). Fixed-index output axes (`=> ...|0`, recognized via their
  `At_least_dim`) close minimal at stage 7 and broadcast into their consumers; equating one with a
  consumer's axis once made layer_norm's mean over a 1-D input take dim 4.
- Row closing goes by role (gh-ocannl-2126). Row GLBs propagate as constraints only for closed
  results of rank zero or one, where a change of marker cannot select another axis
  (gh-ocannl-2982, `test/einsum/test_row_marker_chain.ml`). A use-site row can inherit a size
  at closing. `sizing_entry` follows `res` links even past direct bounds. It combines common
  flanks after applying each node's own `closing_flanks` and held comparisons. Its `may_inherit` filter is a negative check only.
  A first cap or a new link from a capped or flagged row marks downstream operands. Removing a
  link leaves the bit set, so always check the current graph before using a hint.
  An operation result takes no
  use-site bound and closes after its arguments: stage 6 is two stages, `Stage6a` with results held
  open while use-site rows take their bounds and the constraints settle, and `Stage6b` closing the
  results. A caller of `Row.solve_inequalities` that closes runs both (`Shape.finish_inference`,
  `derive_projections`, a test's own stage list); a test of one stage-6 closing arm calls `Stage6b`. Three traps. Forwarding must count a change of
  axes modulo variables and projection ids (`same_glb_axes`): the GLB join keeps the incoming
  side's variable and mints a fresh broadcast top, so with `equal_row` as the change test
  resnet_block's diamonds trade two renamed GLBs forever. A result closed while a leaf under it is
  still taking its bound ends with fewer axes than its own operand ("Too many axes in an operand"
  on `(u + v) *. c` with two draws). And no arm may equate two rows because each is the other's
  only bound: that guess stands in for the reach along unary chains only, fires only on a
  re-processed pair, and passes marks across the merge (`[1;2] + ({w} * {x})` closed the
  unspecified axis between two parameters empty, `w`'s safe-to-guess input row merged with `x`'s
  output row). Probe a change here on programs whose chains BRANCH, a result of two draws or a
  parameter behind a pointwise result of two parameters: a unary chain exercises none of the
  three. Pins: `test_row_glb_reach` (chains of every length), `row_glb_reach_executed`,
  `test_row_bound_emissions` (neither a repeated bound nor the old emission changes a store),
  and the program-level sweep `shape_program_sweep` (gh-ocannl-2181): 2000 seeded expression
  DAGs judged by a ground-row oracle that shares no code with the solver, with a known list of
  the repeats and refusals master still has. An entry's fix removes the entry: the sweep fails a
  stale one. A packed draw must close in `Stage6a` whenever its GLB
  has an axis a use site bounds, a concrete one included (`glb_has_bounded_axis`, gh-ocannl-2244):
  waiting on the GLB's open tail, it was still open when the result above it closed empty at
  `Stage6b`, which closed the draw empty too. That made draws under a unary operation, under a
  self-product and under a compose operand close to one element (all three filled at `a98ee3785`,
  through the deleted guess), and it was most of nested branching's (`c + (u + (v *. w))`); some
  nested programs still collapse. The draw's closing reads the environment, so it runs at
  quiescence too (`solve_inequalities`' `is_draw_row`): closed before a pending equation settled,
  `row_closure_guess`'s refuted-GLB statistic took a GLB that equation refutes.
  The dimension twin of the guess is deleted too (`solve_dim_ineq`, gh-ocannl-2141): it fired on
  every mutually-sole pair, since the closure re-solves every stage-1 constraint at Stage2, so a
  solve depended on whether a bound was repeated (`test_row_bound_emissions` claims it does not).
  Its first deletion (staging#1927) made `Nn_blocks.dropout`'s mask one value with the full suite
  green (gh-ocannl-2185); on top of the role fix (gh-ocannl-2180, below) one case was left, and
  it was a closing order, not a role: `uniform_at`'s `range_over_offsets` leaf axis is bounded
  below only by the packed draw's block counter, which the draw sizes in the final stage itself,
  and the final stage's guess closed the leaf to 1 first (16 elements drew 4 values). The guess
  had equated the leaf with the counter. Now `draw_counter_leaves` defers such a leaf at Stage7
  until the draw sizes the counter. Keep it narrow: deferring every resolve-at-use axis with an
  open lower bound refused 13 oracle-solvable `shape_program_sweep` programs with a fixed index.
  A fixed-index input's minimum above 1 must settle before those final minimal guesses
  (gh-ocannl-2229). With no GLB and no parameter role, and outside held window or concat
  dependencies, stage 7 closes it to its minimum, then repeats stage 6a/6b to propagate the
  concrete size to leaves before results close.
  This fills the draw under two or three pointwise results before a fixed index; copying the
  minimum down a broadcast inequality would instead forbid its operand from broadcasting.
  Size-1 fixed-index outputs keep their existing minimal rule, and parameters remain excluded.
  Exclusion includes the unresolved dimension-bound component connected to a parameter
  (gh-ocannl-2236, staging#2041 reconciliation): a non-parameter result's guessed minimum can
  otherwise flow back as a GLB and size the parameter. This is eligibility for the early guess,
  not a transfer of parameter roles to initializer-private axes. The matrix pins both refusal
  from an index alone and acceptance when a real use sizes the parameter before indexing it.
  The sweep pins the identities and acceptance of the 13 programs the broad deferral refused.
  Its residual literal entry now covers only five stretches adopting a fixed-index output axis;
  the reduction half retires with gh-ocannl-2247, as does the nested-branching entry when the fixes
  are combined. `x[16] *. normal ()` agrees in both internal shapes and executed fill.
  The minimum reaches a draw behind a stretch or a reduction under a pointwise result too
  (gh-ocannl-2318, retiring the sweep's last fixed-index entry, gh-ocannl-2270), through two
  separate gaps. A stretch between the draw and the result closes to the result's open axis by
  role at stage 6a, and the inequality it holds closed the still-waiting draw empty at stage 6b:
  a packed draw now takes by role, at stage 6a, a non-parameter axis with a minimum above 1 and
  no GLB, as it takes a bounded one, but only when its block counter is its own, or when every
  draw sharing it needs the same number of blocks with its GLB at its least sizes (gh-ocannl-2370,
  `packed_counter_minimum_sizes`, each draw's demand with its own coefficient): two conversions
  of the same bits indexed at 8 and 11 (9 and 12 cells, three blocks each) both fill. Indexed at
  7 and 11 they need 2 and 3 blocks, and taking both was refused. No counter holds both at their
  minima (`k` round-up blocks of 4 hold `4k-3` to `4k` cells), and serving 8 from three blocks
  would grow the result past the minimum its fixed index sets, so `packed_minimum_policy` selects one broadcast
  block at stage 6a when all demands are known, none pending and the counter admits one block
  (printed in `row_glb_reach_executed`). A minimum
  counts only where stage 7 closes the axis at it first (not one a held window or concat equation
  defers, nor one in a parameter's bound component), and on a shared counter a total still pending
  in the pass blocks the rule, as it blocks gh-ocannl-2319's (an own counter keeps gh-ocannl-2318's
  rule unchanged); both rules read blocks through `round_up_blocks` and pending totals through
  `pending_total_vars`, evaluated with the call's env so an in-pass counter rename cannot escape
  the guard (gh-ocannl-2420, pinned at stage 6a in `test_row_glb_reach`, both unrenamed and renamed
  in-pass). Quiescence splitting keeps a pending total visible to the other partition too
  (gh-ocannl-2463). A packed `Shape_row` runs with the draws at stage 6a and with the other
  constraints at stage 6b. After an equality solves a row, its stored total can be emitted back
  into the worklist, so the pass also tracks totals emitted before the next closing. The staged
  stores pin both partition directions and put the row equality directly in the Stage6b worklist
  to pin the emission. At `3475f89a5`, a trace of the `shape_program_sweep` entry `c[|2,5] + u`
  showed its packed total re-emitted by `Row_eq` at Stage6a (gh-ocannl-2491). The sweep pins
  the entry's shape and draw fill. Skipping guard tracking for all totals emitted by `Row_eq`
  while still returning them to the worklist made the staged Stage6b exact-total check fail.
  The sweep's listed shapes and draw fills agreed with and without tracking.
  No store was found where the two `packed_minimum_demand` exclusions
  (`deferred_dims`, `in_param_bound_component`) change an outcome (staged attempts are refused on
  the base too). The same test pins both agreeing rules at two lane widths (9 single and 6 double
  cells, three blocks each, by constants and by minima; an f64 leg): forcing one coefficient on
  either rule fails its case. A reduced draw's leaf axis under the result guessed 1 at stage 5
  (`close_dim_terminal`): it now waits until stage 7 while a non-parameter result
  above it, through `res` links, still has such a minimum, unless the walk meets an axis a held
  window or concat equation defers: stage 7 does not close that axis to its minimum first, so the
  leaf keeps its stage-5 guess. No program reaching that guard was found; a staged store in
  `test_row_glb_reach` pins it (removing it, the leaf waits and still closes 1, only later).
  The stage-7 closings propagate in their own pass first,
  since solving the result consumes the `res` link the leaf reads. With only a stretch or a
  reduction between, the index's axis is the draw's own and never needed either.
  The unbatched `term_init` and `reshape` programs from gh-ocannl-2225 also fill on
  `44404a7fb`: scaled log, Box-Muller-shaped arithmetic, two draws added, and nested log,
  with the leaf created before or after the whole draw expression. The executed reach test
  pins all 16 cases; these reported refusals and repetitions no longer reproduce.
  A dimension's role (gh-ocannl-2180): a row closing to its GLB (`role_template`) takes fresh
  resolve-at-use variables bounded by the GLB's axes, not the axes themselves, which keep the
  role of the result that minted them (closing minimal: a draw behind `u + 1` used to repeat
  along the literal's size-1 axis). Two traps. The GLB join of two different variables dropped
  one result's relation to the row; adopting, that was harmless by luck, with axes of its own the
  dropped result closed 1 over a leaf of 3 and projection refused `3 = 1` (the two-consumer pin):
  the join now holds the incoming inequality until the row is solved. And a packed draw's row
  closes through the Strided_var arms, not the close-to-GLB arm, so it needs its own `Stage6a`
  arm, restricted to GLB axes a use site bounds (an unbounded one sized by the block arithmetic
  turned `uniform () + 1` into 4 values) and to a GLB that is not leading axes over an open
  middle (one ran ahead of `contraction_pointwise_closing`'s balanced-flank search; requiring a
  closed tail instead left a draw under an unbatched `c[|16]` repeating). Giving literals no axes is not a
  shortcut: it moved 27 test actions, a transformer's logits closing `2x3x1` among them.
  A mixed variable/concrete GLB join (gh-ocannl-2224) keeps the concrete axis and holds the
  displaced variable's bound: the incoming inequality or the old GLB, by orientation. Keeping the
  variable alone made `(u *. c[3]) + reduce (u + 1)` draw once for three cells. A packed GLB's tail
  first closed at stage 6b can still leave a bounded result-axis variable unresolved: generic
  elimination rereads concrete flanks, but waits on that variable until stage 7 closes it minimal.
  The packed role arm therefore retries after stage 6a, with its balanced-flank guard unchanged.
  `row_glb_reach_executed` pins concrete and bounded-variable late tails in staged stores; the
  variable case drew once for three cells before the retry. No natural program reaching that exact
  path was found; the staged store pins it and its configured draw is an execution smoke check.
  A mixed row GLB join of a variable with `Sym`, `Affine` or `Concat` keeps the existing axis in
  both orientations and holds the incoming inequality for a subsequent equality (gh-ocannl-2269).
  If the join still has this form in Stage6a, it raises `Shape_error`. The cc census of einsum,
  conv/pool, operations concatenation and program sweep tests found zero such joins, including a
  draw used by a valid window and an open pointwise consumer. Packed `Total_elems` rejects symbolic
  axes. The staged stores in `test_row_glb_reach` pin the refusals and late equality. Its numeric
  pins distinguish holding the old GLB: without it the displaced result closes to 1 while its draw is 3.
  An einsum can leave a result's remainder open after its leading axes are known (gh-ocannl-2257).
  In `relu u + (c[3] ++ "a => a...")`, Stage6a held the packed draw's leading GLB. Stage6b then
  closed `relu` empty in `process_shape_row`, and `solve_row_ineq` closed the draw empty against it.
  At Stage6a quiescence, a packed draw with a fully sized leading flank and an open result
  remainder can settle the remainder first if its connected bare rows are unsized ordinary
  results and no held structural constraint still bears on them. The existing packed-role arm
  then reads a closed GLB. A shared counter can settle here if every total mentioning it is a
  ready draw with the same block demand (gh-ocannl-2319). Removing a remainder from the ready set
  can make a peer ineligible, so the solver filters to a fixpoint and closes the survivors together.
  The executed test sequences the 9- and 12-cell use sites without adding shape constraints and
  reads both draws, which fill from three shared blocks. The incompatible 8- and 12-cell pair keeps
  its ordinary closing order and broadcasts one block. Without the agreement check, the first
  conversion fixes two blocks and the second refuses the resulting 5–8-cell range.
  A shared demand must also satisfy the counter's own dimension bounds. Unresolved dimension
  neighbors defer the early close. A staged store pins the one-block lower bound: committing
  three blocks before it is checked would refuse `1 ⊑ 3`.
  A solved row passes its role on too (gh-ocannl-2247): when `unify_row` commits `v := value` for a
  marked `v`, the variables that determine the extents of `subst_row env value` take the mark.
  A draw read through an einsum spec (`u ++ "ab => ba"`) is solved to the spec's axes, minted for
  the result; unmarked, they closed minimal and the draw was one value. Only `record_row_solution` writes a
  `Solved_row`; a crossing's bindings reach it recursively, so the rule lives there alone.
  Measured over gh-ocannl-2244: 34 sweep programs agree that did not, and the einsum entry kept
  only fixed indices (17 to 3, narrowed to them); no parameter's shape moved.
  The executed window probes (gh-ocannl-2271) tile a draw with three stride-two windows of two
  taps each. A draw read directly by the spec needs the row mark to reach the window's variables.
  An identity einsum first gives the draw a marked dimension variable, so `unify_dim` has to
  pass the mark to the variables determining the affine extent. Dropping either transfer makes its
  probe fail the six-cell fill claim. Both transfers follow extent dependencies. A padded kernel
  needs its own sizing use, since only the output axis and stride determine the padded extent.
  `padded_operand_offset_windows` pins the refusal of a kernel reached only by a pointwise use site
  for direct and relabeled draw reads.
- Solver deletion experiments: a green suite does not prove a guess or closing arm redundant
  unless executed pins check that draws vary across their use sites. Before making that claim,
  run `@test/operations/runtest-dropout_mask_varies`,
  `@test/operations/runtest-row_glb_reach_executed` and
  `@test/operations/runtest-shape_program_sweep`, inspect their draw probes (the sweep's stderr
  counts each known entry; its `--list-known` flag, gh-ocannl-2256, on a direct run from
  `_build/default/test/operations` (recipe in the test's header), lists each excused program's
  node, oracle and solver shapes and cause, every accepted program's per-node shapes, and every
  refused program's case and solver message (gh-ocannl-2705), so a before/after `diff` needs no
  patched copy), and record the runs and what they establish in the
  PR. Run `tools/draw-pins-diff.sh --merge-base --base origin/master [--head <ref>] [--out DIR]`
  (gh-ocannl-2799) under `fleet-worker.sh execution slot --cpu --` on a fleet box. It builds the
  merge base and head in one throwaway worktree, runs the three pins (the sweep with
  `--list-known`) from `_build/default/test/operations` with the ambient `OCANNL_*` settings
  removed and `OCANNL_BACKEND=cc` pinned, refuses a side whose `ocannl_config` or resolved
  backend is not that pin, and diffs each pin's stdout, stderr and exit status, leaving out only
  the stderr lines tagged `(timing, not compared)` (the sweep's wall time; exit 0 identical, 1
  differ, 2 no verdict). A hand-rolled base
  side once found no `ocannl_config` and ran on CUDA while the head ran cc. Cite its verdict lines
  and `--out` directory in the PR.
  `@test/operations/runtest-shape_program_sweep-list-known` runs the same flag in `runtest`
  (gh-ocannl-2307). The alias uses the listing's claims and exit status, so a solver fix
  that changes the known entries needs only the usual sweep golden promotion.
  `test/operations/dropout_mask_varies.ml` pins both a mask that keeps some entries and drops
  others and raw draws distinct per element; the `row_glb_reach_executed` probes cover branching and repeated consumers, including documented
  repetition cases rather than claiming every draw fills. The full green suite missed a
  constant dropout mask after a guess deletion (gh-ocannl-2185, staging#1927); the failure story
  and what that guess stood in for are above. The draw-variation pins also do not detect
  forcing-order or memo side effects: before deleting an arm, inspect it for side effects such as
  `Utils.safe_force` or memo/table writes (or probe whether it fires), as deleting the stage-5
  `Strided_var` force in `eliminate_row_constraint` left all three pins identical while changing
  whether `apply_row_constraint`'s GLB shortcut fires (gh-ocannl-2678, `row_elimination_arms`).
- For a keyed comparison of solver outcomes, also run
  `tools/row-solver-diff.sh --merge-base --base origin/master [--head REV] [--out NEW_DIR] -j 4`
  in a CPU slot (gh-ocannl-3141). The head's driver runs against both revisions, falling back
  to the launching checkout's committed driver for a historical head without one.
  The five row populations cover bounds, reapplication, later equalities and packed rows.
  The tensor sweep and separate indexed reads include the direct, independent and second-reader
  cases that distinguished staging#3215 at index 5. These compare inferred shapes and refusals,
  without executing tensors. Neither comparison proves equivalence outside its inputs or
  checks forcing order and memo effects. Use a fresh output directory outside the checkout
  to retain the tables. Exit 2 means no verdict (including incomplete populations).
  Losses and changed solutions require exact totals (`--expect-lost N`, `--expect-changed N`,
  default zero), with exit 1 on mismatch. Gains and refusal text changes are informational
  unless pinned with `--expect-new N` or `--expect-refusal-text N`. Pending and unexpected
  exceptions are unresolved. The per-side counts include identical unresolved cases.
  Moving to or from a solution counts as a gain or loss. Other unresolved changes
  are listed as `unresolved-changed`, including changes to partial packed answers.
  Exit 0 means all expectations matched.
- Parameter closure is initializer independent (gh-ocannl-2236). Keep `Terminal_row`s on unused
  parameters, retain the original full row terminal when closing a row to its GLB, carry
  `is_in_param` through dimension substitutions, and mark substituted axes.
  Otherwise `uniform1` fixed-index-only axes take the ordinary minimum-size guess. Decide forgotten
  dimensions only at the final stage: `checkpoint_rewind`'s valid suffix bounds arrive late.
  `Row.parameter_outputs` also refuses an inferred output closing empty. Output rows have no
  implicit-omission exception, even if the initializer unified one with its omitted input. Input
  omission comes from the parameter declaration itself, not the initializer's choice of row marks.
- The parameter flag must not depend on the order constraints arrive in (gh-ocannl-2634, the
  maintainer's decision): it decides whether an unsized axis is guessed to 1 or refused as an
  unresolved parameter. A `Var ⊑ Var` bound (one arm in each of `solve_dim_ineq` and
  `solve_row_ineq`) gives its result `is_in_param = iip_res || iip_opnd` whether or not the result
  already had an entry, and a flag that rises later -- from another bound, or from a parameter
  terminal through `update_dim_is_param`/`update_row_is_param` -- passes down the recorded `res`
  links (`flag_dims_in_param`, `flag_rows_in_param`), so a flagged entry's results are always
  flagged. Every rebuild of an existing dimension entry keeps its `Total_elems` mark
  (`has_uniq_constr_unless`), by record update; only a fresh entry starts unmarked. Both rules are
  now held by type (gh-ocannl-2679): `dim_entry` and `row_entry` are `private` (sealed inside
  `Bounds_env` in `tensor/row.ml`), so only `mark_*_in_param` and `add_*_bound_edge` can raise
  `is_in_param` or add to `res`, and `update_bounds_*` preserves the flag and mark.
  `test/operations/row_var_var_bounds` pins both rules in both arrival orders; later
  decompositions of these solvers must keep them.
- Implicit (omitted) row specs are shared and safe-to-guess; an explicit `...` stays strict; row
  variables in kernel slots need the `|` prefix. Symbolic extents (`Row.Sym`, gh-490) are rigid:
  equal only to themselves, materialized at their declared maximum; `Total_elems` against them
  fails fast, and `Total_elems` cannot resolve conv/affine dims either — give leaves explicit
  dims (e.g. `Operation.init ~o:[n] ~grad_spec:Require_grad`) instead of `Tensor.term_init` when
  the consumer is a windowed spec. The distinct-symbol check in `derive_projections` is defensive:
  projection ids can share a product iterator (a unit-stride window is one source of aliasing),
  but equating two plain symbolic axes first goes through dimension solving, which requires the
  same static symbol. The check only compares axes with actual iterators. Extent-one axes can
  share the absence of an iterator without identifying their symbols.

## Captures and shape equality

- `einsum_n_constraints` (the shared constraint-generation helper for binary Einsum, Block/concat
  and ternary Einsum) takes `?lhs_constraints_first` because the branches need OPPOSITE orders and
  no global choice works: binary Einsum passes `true` (the LHS constraint must precede RHS Affine
  constraints so a conv `over` variable resolves against an LHS-specified axis), while Block/concat
  and ternary keep the `false` default (RHS before LHS, or concat rows get prematurely solved to a
  concrete dimension). If a change makes one family's tests go green and another's red, the fix is
  the per-caller flag, not flipping the default.
- A capture reference (`delayed_var_ref`) passed by hand to several operations names ONE dimension
  (gh-ocannl-1545). Each operation's `bind_delayed_vars_to_envs` rebinds `var` to its own
  variable, so it also ties the new variable to the previous binding, solved or not: `Dim_eq` for
  dims, `Row_eq` for rows, equal products (`Total_elems` over a `Strided_var`, as `set_equal`) for
  a mixed dim/row pair. Tying rows by product instead looks consistent with the solved arm
  (`solved_dim` -> `Total_elems`) but `Total_elems` refuses rows holding a `Sym`, so two captures
  of one symbolic row would fail. Across a closure `solved_dim`/`solved_sym` carry the value, and a
  row reference's `carried_row` its axes (gh-ocannl-1689): `update_delayed_var_refs` publishes a
  dim variable's solution of either kind (`Sym` too, through `Row.get_dim_from_env`,
  gh-ocannl-1616) and a row's numeric product (none for a row holding a `Sym`). The carried row is
  published at the CLOSURE only (`~closure:true`, from `finish_inference`), from the binding the
  reference has then: a `Row` binding whose substituted row is `Broadcastable` with only `Dim`/`Sym`
  axes writes it (even over a held product, e.g. `set_dim` on a row reference), a `Dim` binding
  clears it. A step holding a surviving `Concat` (a symbolic component) or `Affine` axis cannot close
  at all (`padding_of_row`), so only a scheme instance's internal row reaches `carried_row_of` with
  one (no update step, no projections): pin such a case through `Tensor.Scheme.instantiate`. One
  over a `Sym` stays uncarried: carried into the next inference it would crash there. Do not publish it as a row resolves mid-inference: within one inference a row captured
  after a dimension binding is product-tied (row, dim, row ties the last row to the first by
  product only), and an early publication would make the carried value depend on whether the row
  resolved at a registration's Stage1 or at the closure. The parity table in
  `capture_per_call.ml` (`rebind_scenarios`) runs each scenario within one inference and across
  closures and asserts the outcomes equal. The product is written only to a reference with
  neither number set, and a held one is never adjudicated: every
  held solution has a constraint on the current variable (`set_dim`/`set_sym_dim` push one, a later
  binding emits the `solved` arm), so a dim meeting a symbol is the solver's `Shape_error` first, and
  the `Ir.Indexing` second-kind refusal is an unreached backstop (pinned directly, and every meeting
  order, in `capture_per_call.ml`). After the closure `var` names a variable of the reset environment,
  free in the open work, so the tie to it constrains nothing: a binding drops it (`previous_of`) and
  lets the `solved` arm carry the value -- for a row binding, `Row_eq` against the carried row,
  standing in for the dead previous row binding; `Total_elems` remains for a closed dimension (the
  tie is not transitive, maintainer's call in gh-ocannl-1969: row, dimension, row stays a product
  tie, and identifying the rows takes an explicit `set_equal`). `var` is always a binding inference
  made: `bind_ref` skips `set_var` for projections (gh-ocannl-1969), whose variables nothing reads
  through it; rewriting it left a closed reference with the kind of its oldest step, which
  `set_scale`'s row refusal and `set_equal`'s `row_numbered_refs` marking read backwards. A closed reference holding no number (a `Sym` row) still has its
  carried row for the `as_row` uses (a row binding, a Row-Row `set_equal`), but has lost its
  constraint for every use needing a number, which refuses it naming the closure (gh-ocannl-1655,
  `refuse_closed_unsolved_ref`): a dimension binding, `set_dim`, `set_sym_dim`, a mixed
  `set_equal`, `set_scale`. Refuse at the use, not at the closure: a `Sym` row that is never reused
  is a valid program. The checks run BEFORE `set_var`,
  which touches the reference into `open_refs` and would make it read as open. An unbound
  reference `set_equal` relates to a row reference is marked (`row_numbered_refs`), and binding it
  to a row later is refused (product-only tie; binding it first gives `Row_eq`). Pinned by the shared-reference cases of
  `test/operations/capture_per_call.ml`, which assert the reference unsolved after both
  registrations: an operand of fixed size solves it at that step's Stage1 and exercises only the
  solved arm.
- A capture reference publishes a bare size (`Ir.Indexing.variable_ref.solved_dim`), and projection
  derivation re-solves each step with it (`get_inequalities ~for_projections:true`), re-emitted as
  `get_default_dim`: that refused every capture whose dimension solved to another tag, a free one
  (closed to `1_(bcast_if_1)`) or a named one (gh-ocannl-2033). `solve_with_sizing` adds those
  sizes only after a first Stage1 solve, dropping the ones the closed axes already fix at that
  size, so the size claims no basis there. Carrying the tag on the reference does not replace this:
  the tag is per BINDING, and a dim binding product-tied to a later row binding has its own, which
  the reference never sees (`product_tie_cancellation`'s "nothing sizes" case). Across a closure the
  reference does carry it (`Delayed_ref.solved_basis`, written with the size by
  `publish_ref_solutions`), and a later dimension capture takes it exactly, as `carried_row` keeps a
  row's tags: a named dimension is captured again as itself, and a free one closed to
  `1_(bcast_if_1)` as that top, so a plain `1` captured afterwards is refused though one inference
  would accept it (both pinned in `free_capture_basis.ml`). Since gh-ocannl-2131, `set_dim` and
  a row product make only a size claim (`Row.Dim_size`); `solved_basis = None` distinguishes it
  from a solved dimension's `Some basis`, including `Some default`. Stage1 checks already-solved
  axes and defers open bases; at each solver fixpoint, ordinary constraints run first, then held
  sizes, then window settling. Keeping sizes in an outer pass let a Stage2 window pair settle
  before a held output size reached it (review of gh-ocannl-2131). An open size takes its matching
  use-site basis or else `default`. Documented limit on named composite axes (gh-ocannl-2847,
  pinned in `test/operations/dim_size_composite.ml`): setting an arithmetically compatible numeric
  size via `Shape.set_dim` on a captured composite axis (`Concat` such as `2_rgb^i = 6`, or
  valid-window `Affine` such as `i<+3_rgb = 6` or `4_rgb<+k = 6`) whose known component carries a
  named basis refuses loudly (`concat: conflicting dimension bases` / `convolution: conflicting
  dimension bases`) in both arrival orders whenever `Dim_size` falls back to `default` (arithmetic
  checks that fire before basis selection -- excess concatenation, indivisible kernel span,
  incompatible stride, and Stage 1 numerical inconsistency checks -- still refuse on arithmetic
  first). Two failure paths produce the basis
  refusal: on `2_rgb^i = 6` and `i<+3_rgb = 6` (and direct Row-level `Dim_size` on `4_rgb<+k`),
  `process_constraint`'s `Dim_size` arm in `tensor/row.ml` turns the open `Concat` or valid-window
  `Affine` target under `Fallback_default` into `get_default_dim ~d:size ()` and unifies strictly,
  imposing `default` onto the named component; on captured `Shape.set_dim` for `4_rgb<+k = 6`,
  `unify_dim` defers the captured variable's equation with the valid window while `k` is open, so
  without a matching use-site bound on the captured variable, its `Var` fallback supplies
  `6_default` and the deferred equation then rejects it (if a matching use-site bound such as
  `6_rgb ⊑ t` is present on that deferred capture variable, the `Var` arm selects `6_rgb` and
  `4_rgb<+k = 6` solves without sizing `k` first). Workaround: state the open component's size
  directly (e.g. `~output_dims:[ 4 ]`, which lets `subst_dim` fold the composite axis before
  `Dim_size` runs), or capture and `Shape.set_dim` the open component instead of the composite axis.
  Before retrying basis-free composite `Dim_size` in the solver, cover both paths (direct composite
  `Dim_size` and deferred open-kernel capture equations); the valid-window kernel positivity
  prerequisite is now settled by one solver rule (`check_valid_window_kernel_size`, gh-ocannl-2950)
  enforced through one recursive validator (`validate_valid_windows`, checking
  `solved_extent_of_dim ~check_valid_window:true`) at two canonical boundaries — constraint entry
  (after `subst_dim`/`subst_row` and before any `equal_row`/`equal_dim`, broadcast-top, or
  closed-row discharge) and stored-binding substitution (`visit_dims_for_dim_solution` /
  `visit_rows_for_dim_solution`, `record_dim_solution`, post-flank `unify_row`, and two-phase
  `s_dim_one_raw` + `simplify_dim` validating concrete nested kernels before a padded fold discards
  `conv`) — plus inverse solving (`kernel_size_of_span` before `window_kernel_bases`) and the
  retained projection-time backstops (`to_proj`, `dim_to_proj`), with `is_identity_window` checking
  `k.d = 1` directly (avoiding 63-bit dilation overflow) and `window_pair_equation` encoding
  `span < 1` algebraic offsets as the solver-internal `Row.Window_pair_offset` constructor (never
  reaching projections) so `record_dim_solution` preserves `origin/master`'s closing, use-site
  transfer, and uncapped `param_dims` provenance without fabricating a non-positive helper kernel.
  Raw-AST boundary: an unresolved valid window nested directly inside a padded window's
  `conv.kernel` in a hand-built `Row` AST is not retained across padded extent folds
  (`Shape.affine_dim_of_spec` always places a `Row.Var` in `conv.kernel`, so a producer-reachable
  `v = 2<+p` + `j=+v` remains in its pending `Dim_eq` or in `Solved_dim` and is refused by Boundary
  1 or Boundary 2a when `p` resolves). A total's unit quotient (the arms that once bound a factor to
  `1_(bcast_if_1)`, and a single remaining factor at 1, also when substitution left it alone) is a
  `Dim_size` too, whose `fallback` is the broadcast top (`unit_quotient` in `tensor/row.ml`,
  gh-ocannl-2677): an ordinary equation that solves the axis first, such as a data flank's strict
  `1_default` or a concatenation's residual under its shared claim, supplies the basis in every
  order, and otherwise the axis takes the top the quotient always gave. A use-site GLB does not name
  it: the top admits every size-1 bound, and naming `r * o = 1`'s factors after `1_rgb` bounds
  refused `r^o = 2_default`. The top claims resolve ahead of the `default` claims, each commitment
  followed by the ordinary worklist: the top forces whatever it bounds (`top ⊑ o` only by `o` =
  top), which a `default` spent in the same fold refuses, and a pending window, concatenation or
  stored bound names what the top leaves, so a quotient's factors can need to part (`2*o<+k` over a
  plain 1 needs one of `o`, `k` plain; `r^o = 2_rgb` with `2_default ⊑ o` needs `o` at the top and
  `r` named). From Stage2 the open top claims are decided by a search (gh-ocannl-2787). A branch
  commits bases for some claims and the rest of the stage solves from there; a refusal of the
  branch's own consequences, before the next decision starts, restores the checkpoint and tries the
  next branch, and with every branch refused the first branch's error is raised. A refusal after a
  later decision propagates: no backtracking across decisions, so a refusal costs one decision's
  branches, not a product over decisions (each deduction's choices in every order would be
  factorial in independent totals). A claim the branch solved to another size, a quotient's or a
  setter's, refuses before the next decision starts, so it counts as that branch's own consequence
  (`[o; q]`/`[r; a; b]`: `[r; a; b]`'s tops solve `q` to 2; a setter's 2 on `w ⊑ o` meets the `rgb`
  a concatenation gave `o`). Branches: each deduction's eager answer (`eager`: the top, or
  for a closed row's total `default` when one factor occurrence is left open, so a repeated or
  aliased factor keeps the top; a deduction is the claims one emission shares a `deduction` stamp
  with, compared and never ordered, so 15 single-factor totals over one axis, as in `bench_conv`,
  stay 15 deductions of one open factor each), the deduction with the most open factors first; then the subsets of one deduction's
  open factors at the top, larger first, split only over the factors a pending constraint or a
  stored bound mentions (the rest join every subset: a 15-factor total of `bench_conv` would
  otherwise enumerate 2^15 branches on a refusal). Ties go to the sorted targets, then the bases,
  so the order reads only what the fixpoint left open, never when a total or an equation arrived.
  Most-open first keeps the multi-factor tops ahead of a singleton's `default`: `[o; q]`/`[r]` with
  `r^o = 2`, `w ⊑ o`, `w^q = 3` fits only with `[o; q]`'s tops committed first, and `[x]`/`[x; k]`
  gives both the top. One total over `[r; o; k]` needing `r`, `o` at the top and `k` named takes
  a proper subset. All of these solve the same in every pinned order, which the bounded candidate
  list before it (arrival-ordered, vetted by a probe holding the other claims open) did not. Over
  `test/operations` the search goes past its first branch only in `solved_capture_basis` and
  `product_tie_cancellation`, and the shape-program sweep never reaches it.
  The split unit totals `[r]`, `[o]` with `r^o = 2_default` under `1_rgb` bounds now give
  `r = o = 1_bcast_if_1` in either order (gh-ocannl-3000). Once one top commits, the plain
  unit residual waits for the other total. This removes the need for a joint choice in that
  system. Each branch still covers one deduction. A short check of split totals with plain
  and named sums found no remaining example requiring two simultaneous commitments.
  The search still cannot undo a decision after a later one. With three singleton unit totals
  `[r]`, `[o]`, `[t]` (r allocated first), `r^o^t = 3_rgb` and `2_default` bounding o and t,
  r's default leaves o and t to supply the claim. Both need the top, so the later decision
  fails. Giving o its top first yields `r = 1_rgb` and both tops. Both outcomes are pinned in
  `solved_capture_basis`.
  `set_dim n 1` alone closes a free axis to `default`, but two open axes with total 1 both take the broadcast
  top, and a bound `r ⊑ o` carries it to a setter-sized `o` (all pinned in
  `solved_capture_basis.ml`). A quotient above 1 still binds an eager `default`, an intended
  refusal of a strict `n_rgb` arriving after it (accepted arriving first, pinned): held, every
  total-derived size would wait past Stage1 (gh-ocannl-2787). A held row total no
  longer names a unit factor's tag ahead of a concatenation: `test_concat_dim_solver` pins `u = 1_a`
  in three arrival orders, where the eager `1_default` won only when the total reached `u` before
  `k` was sized. A dimension
  publication records the actual tag even
  when the reference held its size already. `set_equal` between dimensions carries the solved
  tag in either argument order and checks two held tags; any row in the pair keeps only the
  product (the Row-Row arm still compares rows). Two live dimension bindings also retain their
  `Dim_eq` after numeric forwarding: when one or both references hold only sizes, later basis
  information must still propagate or conflict across the equality (`solved_capture_basis.ml`'s
  left/right/both size matrix, in both argument orders). This also carries a free source's committed
  broadcast top: equating it with a plain `1_default` now refuses, where dropping the source tag
  used to accept it. Pins: `solved_capture_basis.ml`. Before holding a size at Stage1,
  `solve_inequalities` checks disjoint numeric intervals over pending dimension constraints and
  dimension bounds (gh-ocannl-2204), using held variable sizes without assigning their bases.
  Unknown axes range from zero upward; an inequality whose operand can still be the size-1
  broadcast top stays possible. `scheme_error_locality` pins the concatenation's scheme refusal
  at application and the fixed-width size claim at definition. `concat_extraction` pins the existing
  excess-component diagnosis too, with origins capped at zero as well as the default cap.
  The numeric check propagates exact sizes in a local map, forward through equalities and backward
  through an affine's `over`; a dependency-indexed worklist retries only affected relations, and
  each variable acquires a number once. These facts never enter the solver environment or choose
  a basis. The valid-3x3 residual's trace has open extents, but its checked application supplies 8 and 12:
  the known kernel size 3 determines 6 and 10, neither the broadcast top, so application refuses
  before forcing dims (`scheme_strided_residual.ml`, also in `scheme_error_locality`).
  A discarded size probe is not a refusal oracle: the open store `n = conv(o, k)`, `n` refining
  `o`, and held `k = 3` has the later solution `o = 1_(bcast_if_1)`, `n = 3_default`.
  Substituting `k = 3_default` in a probe before those extents arrive instead raises the occurs
  check. Discarding the probe's state does not make its premature refusal sound (gh-ocannl-2204
  review counterexample, recorded on staging#2033). Numeric bound checks walk only the
  dimensions reachable from held or newly learned sizes, through GLBs and both bound-edge directions.
  The symbolic analog did not reproduce: `Shape.set_sym_dim` and every other `Shape` constructor
  mint only `default` symbols. Recapture across closure and the product-space proxy both preserve
  these. `Row.get_sym_dim ~basis` can build a named symbol in a hand-built solver store, but no
  public `Shape` path inserts it into a private shape or reference; carrying a symbolic tag is
  needed when such a constructor is added. Since gh-ocannl-2132, numeric `unify_dim` reports unequal
  sizes before blaming unequal basis tags, including against the broadcast top. Equal-size tag
  conflicts still report different bases; same-tag size mismatches keep their existing diagnostic.
- `Shape.set_equal` on two row references is `Row_eq` in every solved state (gh-ocannl-1617): its
  Row-Row arm matches on `var` BEFORE the `solved_sym`/`solved_dim` arms. A row reference's
  `solved_dim` is only its product, and it is set early (by `set_dim`, or by
  `update_delayed_var_refs` at the registering step's Stage1 when an operand is fixed), so deciding
  on it first tied two rows by product, or compared two products, depending on what was solved
  by the time of the call. `Total_elems` is for a row against a number or a dimension variable only
  (`set_dim` on a row, the Dim-Row arm). In a Row-Row pair a reference bound before the last
  closure (its uid no longer in `open_refs`, its `var` dead) contributes its `carried_row`
  (`row_for_set_equal`, gh-ocannl-1689). With both closed the rows hold no variable, so `row_row`
  asks the solver at the call (gh-ocannl-1969, `Row.solve_inequalities` over `Row.empty_env`): the
  rank, size, basis and `Sym` rules stay the solver's, the closed-rows arm of `unify_row` writes
  nothing, and a refusal leaves no constraint behind, so it taints nothing and needs no rewind.
  Pinned under both registration and argument orders by `test/operations/set_equal_rows.ml`.

## Padding margins and padded windows

- Which leaves take margins (gh-ocannl-1982): `Keep_shape_no_padding` commits an unpadded layout at
  birth (`Tnode.create_from_padded` forces `padding`, and `Shape.fresh_proj_ids` then registers
  zeros as resolved), so `wrap`, `wrap_param` and a loaded node refuse a margin demand. Everything
  whose `padding` is a lazy over the shape takes margins: `init` and `reshape` copy their array
  into the padded buffer at link time (`Tnode.create_with_reshape`), `range_of_shape` and params
  fetch into it. The price of the lazy is that reading the node's `dims` or `padding` closes the
  session, as for any other leaf, so `init` sits on the `Reshape` route only because it owns its
  array; `test/operations/padded_conv_init_leaf` holds the executed values and both refusals.
  The refusal ("exceeds resolved padding") names the operand and gives only the remedy for how
  its layout committed (gh-ocannl-2041): `Row` cannot see that, so `fresh_proj_ids` registers each
  locked axis as a `Row_proj.committed_padding` carrying the node's label and
  `Tnode.layout_at_creation` (set only by `create_from_padded`), and the check keeps every entry
  of a class rather than their elementwise minimum, so it can name the one the demand exceeds.
- Committed tensor-node margins are a snapshot (gh-ocannl-3082). `Tnode.Padding.t` hides the
  stored array, and `Tnode.get_padding` returns a copy. Physical dimensions and the reshape
  initializer use the same snapshot. A shape-derived padding lazy takes that snapshot when
  forced, while an already-resolved input takes it at node creation.
- Padded (`=`-mode) windows: max/tropical-family accumulations lower with clamped window bounds
  and demand NO margins (gh-504: `Row_proj.proj_env.clamp_padded`; interval-based range guards in
  `Assignments.to_low_level`); add-family keeps physical halos committed as tensor-node identity
  (padded convs lower offset-free). The product case in `clamped_window_pool` reads a halo of ones
  at both edges from a materialized producer. The padded dim equation requires the input divisible
  by the stride, and a stride-2 window only clips on the right for window ≥ 4. A padded window in the
  RESULT slot is refused before any write (gh-ocannl-1550, `refuse_result_side_padded_window`,
  run from `propagate_shapes` like `refuse_unsized_kernels` below, so the refusal leaves the
  session untainted, gh-ocannl-2042); a padded window's backward writes through the same window
  but reuses the forward projections, so it never comes through there.
  The refusal stays (gh-ocannl-1619, maintainer's call): its message gives the two-step recipe,
  `<+` then a crop by a slice (`"s, p^o^q => s, o"`), executed against PyTorch's
  `ConvTranspose1d` in `result_side_affine_forms` beside the older one-hot-window crop.
- An unsized padded kernel has two refusals with one message (`Row_proj.unsized_kernel_error`).
  `Einsum_refusals.refuse_unsized_kernels`, in `propagate_shapes` beside
  `refuse_discarded_operands`, takes what spec and captures decide, before any write:
  `get_inequalities` is too late for any structural refusal, its einsum branches `unmark_unused`
  first, which would taint the session (gh-ocannl-1983, gh-ocannl-2042). It sits on the
  registration path, so projection derivation never runs it. `to_proj` takes the rest: a capture
  nothing set, and a kernel an axis carries that closure guessed to `1_(bcast_if_1)`. That guess
  used to surface as `different bases` at strides above 1 and pass silently at stride 1, by
  `s_dim_one`'s padded arm merging two reserved tags. A broadcast consumer does not size such an
  axis, an einsum consumer does (`scheme_unsized_kernel`).

## Operand preflight and concatenation projections

- Forcing a step's cached parse is what `propagate_shapes` does first: `Shape.einsum_of_spec` parses
  and renames placeholders (`Einsum_slots.anonymize_placeholders`), and `Shape.parse_einsum_step`
  checks the operand count. The checks that then read only the parsed slots and the captures are
  `tensor/einsum_refusals.ml`, below `Shape`: an entry point takes the slots and an opaque error
  trace, so a check there cannot come to depend on a shape. The slot readers they share with
  elaboration (`slot_names`, `concat_labels`) are `tensor/einsum_slots.ml`.
- Only successful propagation returns a `Shape.registered_step`, the private abbreviation of
  `update_step` that `Shape.get_projections` takes (gh-ocannl-3042). A caller can coerce back to
  inspect it. `Tensor.op` keeps an option because `op_asn` gets the lazy handle before registration.
- Operand-count, dimension/row name-clash and missing-capture errors precede registration
  (gh-ocannl-2162): the parse above refuses the first, and
  `Einsum_refusals.refuse_invalid_einsum_spec` checks dimension/row name clashes and every capture
  label from the parsed slots in `propagate_shapes`. The same preflight validates affine
  coefficients, offsets and explicit padding, and rejects empty concat components (gh-ocannl-2206),
  sharing pure checks with elaboration and preserving their messages. It reads parsed axes only:
  constructing temporary rows would already write the solver's used-in-spec and safe-to-guess sets. `slot_names` supplies
  the preflight and is checked against the environments real elaboration produces. Capture-label
  checks are shared with binding, and run over the whole list before any reference is bound. The public
  unary, binary, ternary and block paths are pinned in `spec_error_session`: each refusal leaves
  the session untainted and permits an unrelated operation without a rewind, including a missing
  capture after a valid one. The adjacent extent-as-`Batch_slice` refusal also leaves no taint
  and permits continuation, pinned in the same test; it needs no change to registration.
  `scheme_error_locality` still reports an empty component at the definition trace.
  Solver-dependent failures still require a rewind as above.
- Extraction and replacement (`p^o^q => o`, `b => a^b^c`, gh-ocannl-1656) are a concat TARGET
  exactly one of whose components another access names. `solve_proj_equations` gives such a target
  a SHIFT index (the named component's index plus the preceding extents) and the unnamed
  components no iterator; as `Concat` segments, a width-1 named component (indexed `Fixed_idx 0`
  like every dimension-1 axis) selected no segment and every segment hit the one cell. Concat
  targets never get an ordinary product iterator: an extraction's target is an operand axis, which
  is `Iterated`. A middle form's split is not carried by the closed shapes, so captured dims reach
  `derive_projections`' local re-solve as size-only constraints, filtered out of
  `get_proj_equations` (a dimension-1 size there would pin the axis at 0). Closure refuses to guess
  a concat component (or an alias of one) to 1 (`Row.add_concat_component`); `++^`'s discardable
  components still guess 0, while einsum's structural `emptiable_vars` allow only stated or forced
  0s. Executed: `test/einsum/concat_extraction`.
- No route through `Shape` chains windows in one step: a tensor axis has one role per step (plain
  label, window, concat or fixed index), operands that alias are de-aliased, and a window ranges
  over a label, so a target is never what a window ranges over. `solve_proj_equations` still goes
  in dependency order (gh-ocannl-1971, hand-built in `test/operations/proj_window_verify`), for
  windows among themselves only: a window over a concat target is still an unknown projection.
  Likewise a later step sees a concatenation as a plain `Dim` (`test/einsum/concat_axis_consumers`
  executes slices, fixed indices and windows over one): `subst_dim` sums concrete components with
  a variable behind them or not, so `Concat` stays in a closed row only for a symbolic component,
  refused by `symbolic_concat_error`. Only `keep_affine` keeps concrete parts, for projections
  (integer components alone, `2^3 =>`: `test/einsum/concat_integer_components`, gh-ocannl-2019).
  The solver holds such an axis as a `Dim`, so a hand-built case reaching a `Concat` arm of
  `unify_dim` or the GLB merge needs a free component.
- A concat's segments are alternatives, and a block that cannot substitute an access is silently
  empty, so a form with no meaning used to compute all zeros or partly zeros: `p^q => p, q`,
  `a, b => a^b`. A result concat no operand names was iterated like a plain axis, each cell taking
  the reduced operand (`a => 2^3`, `p^q => r^s`), though an integer is a skipped segment everywhere
  else (`2^b => 2^b` is `[0 0 3 4 5]`). `Einsum_refusals.refuse_meaningless_concats`
  decides these from the spec, since closure sums the axis and a width-1 axis indexes at `Fixed_idx 0`, and `loop_accum`
  refuses an operand no block reached; refusing empty BLOCKS or unreached segments would be wrong,
  replacements leave segments unwritten (gh-ocannl-2017). Only a single LHS `Concat` of one segment
  per operand selects operands by position, and only if each operand names its own segment (or none,
  at width 1): `block_selector` otherwise lets substitution decide, so two viable operands are
  refused as ambiguous rather than filling a segment from the wrong one.
- Each `Concat` index resolves by its own symbols (`Projection_nests.block_subst`), so slots may list a
  component's segments in different orders and subsets: a segment an index does not list raises
  `Empty_block` for that index (`a^b^c => c^a`, `a^c => a^b^c`), but only when the index's symbols
  are one product component's -- any other unresolved `Concat` is a misclassification and stays a
  hard error (gh-ocannl-2087). A label listed twice in one concatenation has one iterator, and
  `concat_offset_for` took the LAST copy's offset: `a => a^a` silently gave `[0 0 1 2]`. Refused
  from the spec and, by any other route, in lowering. A multiplicative einsum whose operand lacks a
  segment the result lists (`a^c; a^b^c => a^b^c` under `+*`) is an operand-arity shortfall,
  refused in lowering with a message of its own naming the block and the missing operand
  (gh-ocannl-2088).
- Product components are CONNECTED components of concatenation symbols, so one tensor's two
  concatenated axes sharing a component (`a^b, a^c => a`) fuse into one set of alternatives and
  lowering reaches only the blocks where both are in the shared segment, silently dropping the
  rest. `refuse_meaningless_concats` refuses that per slot unless the two concatenations are equal
  component lists: `a^b, a^b => a^b` is the axis's diagonal and stays, as do sharings with a plain
  axis or across tensors (gh-ocannl-2167, pinned in `test/einsum/concat_axis_consumers.ml`).
- The same "needs both" rule applies across a fused product component, not just one
  concatenation: `a^b; a^c => b, c` needs incompatible alternatives `b` and `c`.
  `refuse_meaningless_concats` merges concatenation label sets transitively from the spec alone
  before any inference write (gh-ocannl-2198). The base refused this binary form in lowering
  with an operand-arity shortfall, pointing at operand 1 in operand 2's second segment instead
  of the incompatible result axes. Construction-only binary and transitive ternary refusals,
  plus an executed `a^b; a^c => a` control, live in `concat_axis_consumers`.

## Affine axes and window extents

- An affine axis's constant offset is sized for by nothing: the dim formulas omit it, so an offset
  at or past the stride, or on an unpadded window, indexes past the extent. On the result side
  those writes were silently dropped (stride 1 died in `projection_of_solved_dims`); on an
  operand they read past it. `refuse_out_of_extent_offset` (gh-ocannl-1618) refuses them in
  `einsum_slot_spec_to_dims_bio`, so every slot of every route; padded windows keep offsets.
  `test/einsum/result_side_affine_forms` executes every accepted result-side form against an
  oracle — extend it when adding one. The `%op`/`%cd` renderer (`Ppx_shared`) re-renders only specs
  reading a runtime value (a stride identifier, a padding-less `+` window); a grammar form it
  renders wrong is a parse error of a spec the user never wrote. A literal passes as written
  (gh-ocannl-2163).
- A padded window's margins follow the DILATED kernel extent, `left = (span - 1) / 2` and
  `right = (span + 1) / 2` (the `Conv_input` arm of `Row`'s projection derivation): PyTorch's
  `padding='same'`, the extra tap of an even span on the right (gh-ocannl-1692; the
  `padded_operand_offset_windows` oracle's numbers are torch's); sizing them by the undilated
  kernel left dilated windows off-center, a wrong value no structural test saw (gh-ocannl-1657).
  Taps past the margins are
  range-guarded in `Projection_nests` (`clamp_conds`), so any padded offset reads zero there.
  `refuse_nonpositive_coefficient` refuses a stride or dilation below 1 at the same spot as the
  offset refusal. `test/einsum/padded_operand_offset_windows` is the operand-side oracle audit.
- A one-operand window (`x @^^ "s, 2*o=+k => s, o" ["k"]`, no kernel tensor) gets its kernel's
  extent from the capture alone, in two places that re-elaborate the spec with FRESH variables
  (gh-ocannl-1691): `derive_projections`' local solve (the projection-sizing constraints, which
  gh-ocannl-1656 added for concat splits and which fixed the forward as a side effect) and
  `product_space_shape`, the `*_pspace` gate proxy of a max-family backward, which ties each
  captured label to the operation's binding (`capture_ties_for_proxy`; untied, the kernel closed to
  1 and lowering died in `Indexing.prod_project_for`). A new fresh re-elaboration of a spec needs
  the same tie: operand equalities reach only labels an operand row carries. The audit of every fresh elaboration (gh-ocannl-1734) found four environments, all tied:
  `einsum_n_constraints` (einsum, ternary, block) and the `Permute` arm rebind captures through
  `bind_delayed_vars_to_envs` (in a projection re-solve, the closure-published value as a sizing
  constraint), `product_space_shape` adds `capture_ties_for_proxy`, and `of_spec` takes no captures;
  the binary route with a kernel neither operand carries executes in `padded_operand_offset_windows`.
  `Row_proj.dim_to_proj` reads a window's kernel extent through `proj_env.v_env` and refuses an unsized
  or symbolic one as `get_proj_equations` does (`unsized_kernel_error`); no `Shape` route is known
  to hand it a variable kernel, so `test/operations/affine_dim_index_kernel` builds the environment
  by hand.

## Use-site resolution and row totals

- Use-site row resolution is opt-in (gh-ocannl-544): an operation result's open row variables
  close DOWN to its arguments' shapes; a use site broadcasts the result in but cannot widen it.
  The resolve-at-use mark (`Row.add_resolve_at_use`, propagated through unification) grants the
  old widening behavior and is registered for: terminal rows (leaves and params), parameter
  initialization cones (`Tensor.mark_init_cone` — init intermediates must FILL the param's shape,
  or broadcasting repeats random values), sampler results (`uint4x32_to_prec_uniform{,1}` — a
  draw fills whatever shape context demands), and the explicit `stretch` identity wrapper (which
  replaced the `0.5 + 0.5` shape-inferred-constant idiom, e.g. pooling kernels `stretch 0.0`).
  The motivating trap (gh-ocannl-540): `Mixed_prec`'s cast twin read as the weight operand of a
  *batched* matmul was widened by the use site to `[batch, out, in]` — a per-batch-row copy of
  one weight. Nothing catches that downstream: every slice holds the same value, so results,
  gradients and loss trajectories are all correct, and the only symptoms are `batch`x memory/work
  and the row symbol appearing in an operand index. A parity oracle whose model has no batch axis
  cannot see a batch-broadcast bug — `mixed_prec_parity.ml` had covered this recipe for a whole
  release; `mixed_prec_twin_shape.ml` and `stretch_resolution.ml` pin the shapes directly.
  Dim variables follow the same policy (`Row.add_resolve_at_use_dim`): unmarked
  `Unconstrained_dim` axes are guessed minimal instead of widening to the use-site GLB — but only
  at stage 7, because stage-6 row closings still push concrete dims through einsum equality
  chains and an eager stage-6 guess-to-1 conflicts with a dim arriving in the same stage
  (box_muller's interior axes were the canary). `At_least_dim` axes always meet their use sites
  (direct indexing is a dim-carrying use).
- An exact `Strided_var` whose variable is also a factor of the constrained product cancels
  (`Row.cancel_strided_var`, gh-ocannl-1960): `(coeff * v / denom) / (v * rest) =
  (coeff / denom) / rest`, so `v` stays free and only `rest` is checked. This is what a product tie
  means for a row holding its own dimension, in either form (`v` among the row's axes or, after
  reduction, in `divided_by`). A numerator variable is never solved from such a constraint, and a
  fractional `coeff / denom` is a refusal, not a wait: no dimension can make it whole. The closed-row
  path, row elimination and `row_conjunction` all go through it, and the closed-row path marks `v`
  as if it were in `divided_by`, or the leftover `has_uniq_constr_unless` would keep it from ever
  closing.
- A `Strided_var` whose variable is solved to a `Concat` or an `Affine` with a part still open
  (`a^2`, `2*a`, `a<+k` against a product tie of the same capture) keeps the solved variable: one
  variable times a coefficient cannot carry `a + 2`, so `Row.subst_row_constraint` substitutes only
  the divisors and waits, as its stage-1 `Dim` arm does. The wait closes because every later
  application substitutes through the environment (which sums a concrete extent into a `Dim`), and a
  closed row's total reaches the variable as a `Dim_eq` whose solution carries to the parts
  (gh-ocannl-2086, `test/einsum/product_tie_concat_affine.ml`). With nothing sized, stage 6 holds
  the guess of total 1 over open parts (gh-ocannl-2159). Larger totals keep the exact-solving path:
  a known row prefix can determine the parts. Free affine parts close here, and their total sizes
  the row before another shape can close: emitting equations alone leaves consumers closing too
  soon. A remaining hold re-emits at stage 7, since the stored constraint mentions only the
  numerator variable, so a part's solution need not revisit it. Concatenation components retain
  the deliberate refusal to guess (gh-ocannl-1656, above). `close_row_terminal` keeps the
  environment from `eliminate_row_constraint` (gh-ocannl-2629) and retains `Terminal_row` until
  elimination closes the row variable in place or hands it off to a `Rows_constr` on that variable
  (gh-ocannl-2690): dropping it at `Stage6a` lost totals that stay open there (concat counters,
  deferred/`At_least_dim`/param affine parts, underdetermined divisors) and skipped `is_param`
  propagation onto dims exposed by a closing `Row_eq`, while keeping it across an in-place close
  or a `Rows_constr` handoff hits a false fixpoint or duplicates `Rows_constr` every pass
  (gh-ocannl-2858: `Handed_off` drops `Terminal_row` unconditionally; from `close_row_terminal`'s
  empty-flank call, only Stage 7 arms hand off, and keeping `Terminal_row` on a handoff at any
  stage would livelock).
  `eliminate_row_constraint` substitutes its constraint at entry so a stored `Strided_var` whose
  composite part solved outside that arm reduces instead of falling into the open-counter guess
  (`test/operations/row_close_terminal_env.ml`).
- `divided_by` is a multiset, and a repeat in it is an equation: `n / w` over `[w, ..r..]` leaves
  `n / (w * w)` on `r` (`Row.reduce_row_constraint` appends the consumed variables as they are), and
  the closed-row check takes any number of `divided_by` variables. A shortcut that treats a repeat
  as unsolvable (dropping the constraint, or waiting) silently stops enforcing the total: a wrong
  size passes and a size the total fixes stays unsolved (gh-ocannl-2034; `divided_by_repeat.ml`
  solves in two calls, as the incremental solver does, since a single call re-reads the original
  constraint and hides the drop).
- An `Exact` reduced by an open row's flanks loses the dims the flanks take, so
  `Row.reduce_row_constraint` returns them paired with the flank axes, and the store phase and
  elimination equate them (`flank_equations` in `tensor/row.ml`). Dropped, a flank that disagrees
  with the dim it consumes is never compared: `wrap ~o:[7]` of a 2x5 array with the batch row open
  solved to 2x7 (gh-ocannl-2633; `test/operations/row_exact_flank_equations`). The pairing is a
  strict `Dim_eq`, as in the closed-row and equal-rank arms: a data extent's `default` is an atom,
  and a size-only pairing would decide by whether substitution had run yet and turn an inherited 0
  into a stated one. A total's unit quotient over the same flank is a held size claim instead, so
  the data's `1_default` wins in every order (gh-ocannl-2677, pinned in the test).
- An open row's total over a `Concat` or valid (unpadded) window stays a `Rows_constr` until
  substitution makes the consumed axes factorable (gh-ocannl-2127). `reduce_row_constraint` raises
  `Given_up` there; application and elimination keep the whole row and its total, as the closed-row
  path does. Storing `Unconstrained` on the tail loses the equation between incremental solves.
  When a divisor already stored in `divided_by` later solves to a non-factorable composite
  (`s_dim_one_in_bounds_constr` / `subst_total_elems_divided_by`, gh-ocannl-2930), bare
  reapplication on the row variable is insufficient across incremental solves (`apply_row_constraint`
  swallows the unchanged stored total via `On_var { updated = false }` while `a`/`b` are not
  indexed on the row); instead, the stored total is cleared to `Unconstrained` and evicted onto a
  whole-row `Rows_constr` with the substituted divisor list as flank axes (`divided_by = []`),
  reusing `Given_up` retention and `Shape.refuse_unsolved`'s sizing remedy.
  `test/operations/row_total_pending` pins both flanks, every closing stage, a later wrong total
  and inference of the remaining factor; `test/einsum/test_unify_row_stored_constraint` pins the
  late-divisor handoff too. A total still undecidable at closure is refused by
  `Shape.refuse_unsolved` with the axis and a sizing remedy.
- `eliminate_row_constraint`'s Stage 3 singleton defaults (`site:55` for `glb = None`, `site:56`
  for a matching `Some glb`, gh-ocannl-2949) preserve a matching trailing GLB dimension's basis
  uniformly (`get_dim ~d ~basis ~site ()`) through a pass-level fixpoint-release tier in
  `solve_inequalities`'s `finish_pass`. For fixed totals all three callers of the shared
  elimination path wait for release, including `Rows_constr`, `Terminal_row` and `Shape_row`
  (gh-ocannl-3001). This includes unbounded unit defaults (scalar or `site:60`):
  a queued bound is shape information and can permit the empty shortcut. While the gate is
  closed (`Defer_no_glb_default`), a default sets the pass-local flag and returns
  `Waiting_for_glb v`. Each owner keeps one retry, even a final-stage `Shape_row`.
  `eliminate_rows_constraint` re-emits a single `Rows_constr` (ordered before `other_eqs` on
  `flatten_now`) rather than falling through to `keep_constr ()` (which drops an unchanged
  `On_var` retry). Once ordinary worklist passes, top claims, and held default sizes settle — and
  before `settle_window` — `finish_pass` re-runs one pass with `~allow_no_glb_default:true` only
  when a default actually deferred, resetting back to the closed gate on any resulting progress.
  On release, `site:55` joins rigid trailing evidence from `pending_glb` and settled `held_caps`
  (`join_rigid` over `Dim`/`Sym` trailing dims of `trailing_glb_dims`, handling gh-ocannl-2984's
  unequal-rank held caps while demoting conflicting caps to top so ordinary comparison still
  refuses) and falls back to `default_basis` when none matches `d`. Whenever `closing_target`
  drops the flat suffix of a non-empty closed stored GLB (empty `closing_flanks = (0, 0)` or a
  nonempty retained prefix `closing_flanks = (l, 0)`), `Truncated` carries the original closed
  bound so elimination can join its last axis with settled `held_caps`. Inherited hints can
  shorten the candidate further, but only the direct bound supplies dropped axes.
  Where either owner would take a closed candidate (terminal role closure or the shape's
  empty shortcut), `closing_total` prefers a singleton only if no completion can satisfy
  the undivided fixed total and the trailing evidence supplies a valid singleton.
  `total_elems_divide` checks the known product even with factors open. For 6, keep the rank
  of `[1; 6_rgb]` or `[x; 3]`, but take `[6_rgb]` from `[2; x; 6_rgb]`. A terminal's sole
  plain unknown with unit quotient takes a broadcastable 1 so later bounds remain possible.
  Generic `Shape_row` elimination still takes a singleton for an unknown trailing axis even
  when the cap is feasible. For total 6 and `[2; x]` it gives `[6]` in both orders, while
  `Terminal_row` gives `[2; 3]`. The Stage 4 `Shape_row` choice also precedes later
  equalities (gh-ocannl-3051). With that bound and total installed at Stage 1, the
  equality `v = [2; 3]` succeeds at Stage 3 but fails on rank at Stage 5.
  With a dropped suffix, the joined last axis must match or be unknown (gh-ocannl-3002).
  A genuine rank-zero cap and a rigid mismatch still reach the bound check. An unknown
  trailing variable can take the singleton at release. This covers bounds queued after
  the owner in the same solve, leaving general divisor guesses and packed-draw ordering
  alone.
  A mixed split can also drop a required prefix (gh-ocannl-3050). When the common flanks
  have the wrong known product and no singleton works, elimination can take the direct
  closed word with the exact fixed product. Thus `[]◇[6_rgb; 1]` and `[6_rgb]◇[1]` keep
  both axes for 6. Held caps and shorter inherited hints still limit the choice.
  For a packed draw, `sizing_entry_with_cut` compares direct and inherited bounds
  before cutting them. If all agree on the ordered flat axes and bases, the first
  closed word supplies the marker. Nested ReLUs can leave only inherited bounds
  for `[2; 3]`. Joining by marker alone would give a scalar. Shorter, conflicting,
  open or held bounds keep the common flanks. The block demand must fit the counter, including any
  operands under `uniform_at`. Check both stored sharers and `held_totals`, including
  emissions from Stage 3 on, when `Terminal_row` can first close a packed parameter.
  In `row_closure_guess` the bare `uniform ()` already has a stored batch total when
  `Shape_row` reaches the empty shortcut at Stage 4. Closing to the common flanks
  gave one value for six cells.
  Pointwise addition can lose the axes earlier (gh-ocannl-3084). With only
  the batch of a uniform draw open, two additions first give opposite open
  bounds `[6]◇t` and `s◇[6]`. Intersecting their flanks stores just a remainder,
  so even an uncut bound gives one draw. For opposite single flanks with
  potentially equal literal axes on a packed row, `solve_row_ineq` keeps an
  open bound and retries the other. With two open bounds it stores the leading
  one, since the trailing one alone could size the draw by role at Stage 6a.
  When one closes first, its held comparison keeps the opposite open flank
  from sizing the draw. From Stage 6b the empty guess settles ordinary result
  remainders before the draw, including the stored one when separate reductions
  leave it unbounded. Agreeing closed words then reach the packed rule above.
  Both marker orders give six distinct values for `[6]` and `[2; 3]`, cellwise
  equal to either matching marker pair. The tests also fix one rank early
  with `"i| => |"` in either order, and pin `closing_target`'s held-cap guard
  via a first-fixed shared-counter `[6]`/`[9]` pair. When all three rows are
  open (`TDSL.uniform () ()`), the multi-row total is not stored on any single
  row during incremental Stage 1 `propagate_inline` solves; `Bounds_env`
  records open members of multi-row packed totals in `packed_draw_rows`
  (propagated across `solve_row` aliases and seeded per pass) so
  `opposite_draw_bounds` preserves opposite open flanks across Stage 1,
  Stage 6b's empty guess and `closing_target`. At closing Stages 3–7, a
  pass-level multi-row packed-group index runs `packed_can_fill_group`
  (checking `counter_sharers`, self-excluding pending-sharer totals and
  `counter_accepts_blocks`) through `sizing_entry_with_cut` and
  `eliminate_rows_constraint` (normalizing a worklist `Strided_var` whose
  counter solved earlier in the same pass to `Range_elems`), and waits at Stage
  6a only when a held opposite-marker comparison still bounds the draw (so
  non-opposite draws keep their Stage 6a closing before intermediate results
  close at Stage 6b, while never closing a round-up sibling with non-empty GLB
  axes empty at Stage 7, and letting downstream results of a packed draw row
  that solves to concrete axes at Stage 6b+ expand instead of hitting
  `empty_guess`). `TDSL.uniform () ()` then gives exact batch, input
  and output rows matching both equal-marker twins cellwise across `Sum`,
  `Reduce`, early-fixed ranks and simultaneous output demands, while conflicting
  consumers still broadcast.
  When two incompatible draws reach closing with their shared block counter
  still open, both broadcast from one block (gh-ocannl-3103). Once a peer
  settles the counter, the waiting draw's agreed demand stands and a mismatch
  is refused with a message naming the shared blocks.
  Two closed packed totals can emit different equations for one counter in
  the same Stage 2 pass (gh-ocannl-3132). The solver keeps each equation's
  right-hand side and origins for the refusal. When both the stored count and
  the failing equation came from closed packed totals, the message names both
  demands. It names a draw when exactly one retained origin is a packed-total
  origin, even when a consumer's equation comes first. With zero or several
  packed-total origins, the count appears with an unnamed draw (gh-ocannl-3143).
  **Ranges still depend on arrival order.** Only `Rows_constr` gates the range's
  `site:55` default. `Terminal_row` and `Shape_row` can spend the upper endpoint
  before a queued bound arrives. A range of 1..4 with mixed bounds `[6]◇[]` and
  `[]◇[6]` gives `[]` with both installed but refuses when they follow `Shape_row`.
  Waiting for every cap loses terminal solutions. With 5..6 and `[2; 6]`, or
  1..3 and `[2; x]` with `x` bounded by 3, the queued cap allows the singleton
  (`[6]` or `[3]`) and the installed cap refuses.
  Reapplying `Rows_constr` with an installed `[2]` leaves room for a later `[3]`
  to force a broadcast unit. Both arrival orders and both `unify_row` retry
  placements are pinned in `test/einsum/test_row_stage3_basis`.
  A packed draw reaches a range when its block count solves before its shape
  (gh-ocannl-3051, gh-ocannl-3077). Three stated blocks at single precision give
  9..12, and sharing the bits with a second conversion sized to `[12]` gives the
  same range in either construction order. To keep those draws from dropping a
  bounded sibling row at Stage 5 or truncating a multi-axis GLB via
  `last_dim_is`, multi-row `Range_elems` totals wait through Stage 4, close only
  `closeable` siblings at Stage 5 (and never close a sibling with a non-empty
  GLB empty even at Stage 7), and run in `draws_at_quiescence` together with
  their `Shape_row`s. Single-row `Range_elems` totals on draw rows
  (`is_resolve_at_use` or `is_in_param`) wait through Stage 5 and at Stage 6a+
  close to their full `Broadcastable` GLB by role in `process_shape_row` (after
  `close_packed_glb_remainders` settles ordinary unsized result remainders so
  `Range_elems` never transfers onto a result tail and widens it); `apply_row_constraint`
  then validates the closed product against `lo..hi`. For both single-row and
  multi-row `Range_elems` draws, agreeing opposite-marker closed words survive
  `closing_flanks` through `sizing_entry_with_cut` so Stage 5 does not treat a
  demanded batch as empty and an over-capacity word is refused rather than cut
  to a broadcasting scalar. Thus `[12]`, `[9]`, `[10]`,
  `[11]`, `[3; 4]` (3 blocks) and batch `[2]` by output `[2]` (1 block) all fill
  their full shapes with distinct executed values on `cc`, while out-of-window
  shapes (`[13]` on 3 blocks; `[2]` by `[3]` and `[3; 4]` on 1 block) are
  refused and never repeated. Unmarked single-row `Range_elems` and
  `Terminal_row` Stage 3 defaults stay unchanged (zero lost solutions across the
  published comparison sets; pinned in `test/einsum/test_row_stage3_basis` and
  `test/operations/packed_draw_known_blocks`).
  A fixed index alone gives a minimum. For a known block count, use the
  largest fitting size so the index does not choose how much of the last
  block to use (gh-ocannl-3102). At Stage 7, `early_stage7_closings` runs
  before `eliminate_dim_entry`. Both read the range from the worklist
  after role closing, or from a marked draw row with a closed GLB while
  it still waits. A marked plain variable with known positive product
  `p` on the other axes and no divisor admits `ceil(lo/p)..floor(hi/p)`.
  At the early closing, intersect all such operand ranges and take the
  largest fitting size (gh-ocannl-3133). A total that cannot supply a range
  still competes. For `1|5 => 0` on `stretch u *. stretch w`, the two-block
  draw stays at 6 so the three-block draw can fit batch 2 by output 6.
  An extra reader may follow the choice if the entire bound component has
  no competing minimum, use-site bound, parameter, held relation or other
  total. A minimum propagated to a reader must have the same single index
  site and size and see the same operand draws. Keep the old minimum when
  both the draw axis and its result have minima, since separate reads can
  share the same spec and axis kind. Two independent three-block
  draws at index 5 give 12 each, as does a draw read through both
  `s ++ "5 => 0"` and `(s *. 2) ++ "i => 0"` with `s = stretch u`.
  A direct `u ++ "5 => 0"` may also use the range when batch and input are
  bare, unbound rows with ordinary empty closure and no other demand.
  The multi-row total waits because its output row is closed. A single
  remaining row could absorb a factor, so it keeps its old rule.
  For `stretch u` at index 0 or 5 and for `stretch u *. 2` or
  `(u *. 2) *. 2` at index 5, two blocks give 8 cells and three give 12.
  With one block, `stretch u` takes 4 cells at indices 0 through 3,
  previously the index plus one. An excessive minimum still fails the
  range check. An open counter still follows the minimum. Repeated or
  composite variables, symbolic extents and other open row remainders
  keep their defaults.
  Earlier, taking a fitting closed bound at Stage 7 alone was rejected because
  Stage 5 had already closed the batch row empty, turning one block at batch `[2]`
  by output `[2]` into a two-cell draw repeated across four cells on `cc`.
- The packed sampler's round-up total (`Total_elems` over a `Strided_var { round_up = true }`,
  minted by `Uint4x32_to_prec`) has to wait for the same use-site bound, in
  `Row.eliminate_row_constraint`: an arm that settles the counter from the already-closed axes
  alone is a guess, valid only when no bound gives the leftover row variable axes
  (gh-ocannl-1868). The stage-6 arm for `denom % coeff = 0` took any GLB for absent, so a param
  whose bound arrives late — bigram's `{ w } + 1`, reaching the matmul through a pointwise op —
  drew 28 values for `28 -> 28` whenever the closed axes' product was a multiple of the block size
  (4 at single precision), repeated along the axis constraint order happened to leave open. A GLB
  the caller passes in counts as pending while its dims are unresolved, like one read from the
  environment. Symptom to recognize: `range_over_offsets` smaller than the param by a whole axis;
  `test_default_init_std.ml` claims distinctness on the executed values.
- A draw's closure must not trust what the environment says mid-pass (gh-ocannl-1961). A bound
  solved this pass has already left its operands' `res` while the `Row_ineq` carrying it is still in
  the list, so a sibling reads as boundless for one pass; adding `res = []` to `closeable` did not
  fix it, and neither did it once the rest below was in, so it is not there. A variable shared with
  another row's `Total_elems` shows no bound at all, because a multi-row constraint is stored on no
  row. Hence round-up siblings close from stage 5 only, and `solve_inequalities` runs draws at
  quiescence at stages 5 and 6. A parameter never had this: its rows carry `is_in_param`.
  Non-parameter draws do, since `operation.ml` marks them resolve-at-use; `row_closure_guess.ml`
  compares them to explicit twins, with shape and count claimed too, since a smaller draw is distinct
  as well. Non-round-up totals keep the stage-3 closing: gating them at stage 5 with quiescence, as
  draws are, refused 8 claims in 3 tests (gh-ocannl-2025), since a reshape sized at stage 3 is what
  bounds a draw or parameter beside it. A fixed total closing a sibling cannot fail silently, only
  refuse or pick another valid split; the one false refusal found, an output row bounded by a closed
  use site short of the total, takes that bound and leaves the rest to its one sibling.

## Finalization stages and trial solves

- A `Row_ineq` that reaches stage 6 unsolved closes its row variable to empty
  (`solve_row_ineq`'s first arm): the operand broadcasts in. So a size that arrives at stage 6
  through a chain does not widen a draw; only one arriving by stage 5 does.
- A balanced mixed-flank equation (`begS.<v> = <v2>.dimsR`, `|begS| = |dimsR|`) waits until
  stage 6, then commits the least overlap whose commit raises nothing, trying each in turn under
  `capture_globals`/`restore_globals` (gh-ocannl-2037). Refuting overlaps pair by pair missed two
  occurrences of one variable forced apart (`[x; x]` against `[3; 5]`), and `Affine`/`Concat`
  pairs: a loud refusal of a store satisfiable at a larger overlap. A refused trial must restore
  the module-level sets, not only drop its environment: `unify_dim` shares a use-site mark across a
  `Var = Var` merge before a later pair conflicts. Every pair the old check refuted, `unify_dim`
  refuses too, so a store accepted before keeps its overlap. A later closing can still refute the
  overlap (gh-ocannl-2154), so a closing caller runs Stages 6a, 6b and 7 through
  `Row.solve_closing_stages`, a depth-first replay. The `i`-th trial on a run's path (refused
  overlaps take their nested trials' indices back) starts at the floor the run gives it. A refused
  run retries the last trial short of its principal overlap one larger, with the earlier ones
  pinned to what they committed. The search is bounded (`max_closing_attempts`) and raises the
  first run's error; only `Shape_error` rejects a run. The first run is the plain fold, so an
  accepted store's shapes cannot move. It is still order-dependent where the plain fold was: with
  the closer after the equation in the pass, the empty overlap is accepted (pins:
  `test_row_self_reference`'s gh-ocannl-2154 blocks, `Row.trial_replays`). A bare `solve_inequalities ~stage`
  does not search: a test's own stage list gets the old behavior. The trial index and log are in
  `capture_globals`, so a trial inside a discarded probe or a refused settle candidate leaves no
  choice behind.
- **Every trial solve keeps its module-level effects exactly when it keeps its environment**
  (gh-ocannl-2129). The trial sites: the mixed-flank overlaps above; `solve_dim_ineq`'s
  `merge_by_equality`, rolled back on a refusal (demotion) and on a postponement below stage 4,
  which drops `env'`; `settle_open`'s refused candidates; the `fits` probe, whose environment is
  always discarded; and `settle_window`'s equation that settled nothing. A
  leak is silent: a mark shared inside a refused trial closes a bound variable to its GLB (7)
  instead of 1. `test/einsum/test_trial_rollback` pins it on a refused overlap (`[a; e; 3].<v> =
  <v2>.[b; f; 5]`, whose k = 0 shares `a`'s mark with `b` before `3 = 5` refuses); since
  gh-ocannl-2368 the equality merge pairs only where that discharges the equation whole, and no
  fixture found reaches a refused merge sharing a mark, so its legs pin the postponement and the
  reconciled commit. Not rewound: fresh ids and the mutation serial
  (forward-only), transient flags cleared on raise, test switches and work counters. A new trial
  site goes through `capture_globals`, and a new inference set is a `Session` cell of `Row`'s layer,
  which `capture_globals` takes with the rest.
- Vetting a window's candidate against every other held constraint (gh-ocannl-2129's second part)
  was tried and NOT landed. Over 16730 systems of windows, bounds, shared kernels, window pairs
  and concatenations, in every order, it changed only four verdicts, each from refused in every
  order to order-dependent. With no concatenation involved, no system was order-dependent with or
  without it. The 96 order-dependent systems that do exist on the base all mix a window with
  concatenations of tagged components: that was the concatenation arithmetic's basis handling, not
  vetting (gh-ocannl-2191, above); the four were its `Concat = Dim` residual arm, refused in every
  order now.
- That spurious axis is also how a shape defect reaches the SCHEDULER, which is where it actually
  got noticed: `Tensorize`'s role check rejects an operand mentioning the third micro symbol, and
  `Stage`'s insertion point L\* is "the deepest loop carrying an outer-part symbol", so an operand
  that spuriously depends on the row loop pins the cooperative load nest INSIDE it and breaks the
  perfect nest. One shape bug, two unrelated-looking decline families, split exactly by whether the
  seed stages operands (`sk_bk > 0`) or not. When a whole autotune family declines structurally,
  check the operands' index expressions before suspecting the scheduler.

- The solver's fixpoint is list equality over CONSECUTIVE iterations, so a constraint is deferred by
  re-emitting the SAME value, never a freshly built one: re-emitting a fresh `Rows_constr` from an
  `eliminate_*` arm churns substitutions, defeats that equality and livelocks the
  per-stage loop (gh-ocannl-509 task 5) — defer through the stored-constraint path
  (`keep_constr`/`apply_rows_constraint`) instead. Same discipline the `unify_dim` deferral rule
  above states for dim constraints. The equality is up to origins
  (`Row.equal_constraint_up_to_origin`, gh-ocannl-2000): they explain a constraint and say nothing.
  The one re-emission is the stage-7 pending round-up arm, whose value is stable: it wants the
  fixpoint, since there `Shape.refuse_unsolved` reports what stayed stuck, and the stored path
  re-fires on the constraint's own variables, not its GLB's.
- `Shape_row` constraints (added in `finish_inference` from every update row) are the ONLY mechanism
  that finalizes NON-terminal variables — `Terminal_dim`/`Terminal_row` cover leaf tensors alone. So
  a `process_shape_row` arm that closes a row var via its GLB must RE-EMIT the `Shape_row` unless it
  is the final stage (row.ml's `keep`), or a dim var in that row whose elimination is deferred (a
  fixed-index `=> …|0` axis: `At_least_dim 1`, guessed 1 at stage 7) is silently orphaned and
  lowering dies with "Not enough shape information: unresolved variable". Recipe for that message:
  dump `unsolved` (`[%sexp_of: Row.environment]`) after each stage of `finish_inference` and find the
  stage where the variable's `Shape_row` vanishes. The same orphaning surfaces instead as "You forgot
  to specify the hidden dimension(s)" when the var `is_in_param` — which is also the correct message
  for a genuinely underdetermined param dim, so the message does not tell you which you have. One
  cause is told apart (gh-ocannl-1508): a param dim held open only by a fixed-index lower bound
  (`At_least_dim`, minted solely for fixed-index spec axes) reports "Unresolved parameter dimension"
  naming the spec, via `unresolved_param_dim_error` (`tensor/row.ml`) at the stage-7
  `process_shape_row` arm; a new raise site for an open param dim should go through it. The spec
  rides on the bound itself (`At_least_dim`'s `sites`, unioned by `dim_conjunction`, carried
  through `apply_dim_constraint`'s affine step), never recovered from origins: origins are capped
  (`max_shape_error_origins`), and the message used to degrade to "an einsum spec" at cap 0 or in
  a deep graph (gh-ocannl-2044; `runtest-test_param_shape_error-origins_cap_0` pins it). A
  diagnostic a user needs on a large model belongs on the solver's data, not its origins.
- `unify_dim` and `solve_dim_ineq` end in CATCH-ALL arms, so adding a `Row.dim` constructor does not
  break the build. The equal-constructor arm in `unify_dim`, the inequality's final mismatch arm, and
  `join_dim` in `solve_row_ineq`'s GLB merge (whose wildcards keep a side instead of demoting to the
  top) each need a hand-written arm; that audit is the checklist a new dim constructor comes with
  (learned adding `Row.Sym`, gh-ocannl-490).
- A solver site that mints a dimension tags it with `~site:N` (`Row.site_tag`, printed `s<N>` by
  `Projection_and_size`), never `~proj_id:N`: projection inference reads any present `proj_id` as a
  projection, and `populate_dim_proj_in_solved` fills only absent ones, so a literal id minted in
  `derive_projections`' local solve would merge the classes of two axes closed at one site, or pin
  the genuine projection of that number (gh-ocannl-2630; `test/operations/site_tag_projection.ml`,
  whose census saw no tag in the local environment `populate_dim_proj_in_solved` receives, nor in
  any dimension `get_proj_equations` reads or substitutes, before the split). `Proj_id.t` is
  private: only `Proj_id.fresh` mints one, and `Row.For_testing.default_dim_with_proj_id` gives
  tests that hand-build projection equations a literal id.

## Projection ids, closed shapes and checkpoints

- Projection ids live on the `Dim`s of a shape's rows, and `fresh_proj_ids` freshens a shape IN
  PLACE, so one tensor that is several operands of one step (`(w, w) ++^ ...`, `m +* "a, b; b, c
  => a, c" m`, `m * m`) used to give every occurrence the same ids: the solver equated the axes the
  spec keeps apart. A self-product silently computed its diagonal; a self-concatenation lowered one
  segment twice and died "Ambiguous indices in concatenation" (gh-ocannl-1476).
  `Shape.dealias_operands` gives each repeated occurrence a shallow copy (same `id`, own rows) and
  `merge_dealiased_padding` folds the copy's inferred padding back. Pointwise self-operands are
  unaffected: their equations unify the copies' ids again. Executed parity:
  `test/operations/self_concat.ml`, and library-wide `test/operations/self_operand_sites.ml`
  (gh-ocannl-1497): it derives the library's own self-operand sites from the ppxlib parse of
  `lib/` and `tensor/` (all pointwise or same-spec today, so none depends on the de-aliasing) and
  runs each against a host oracle, and runs `*` plus every binary einsum operator `Einsum_parser`
  generates specs for on one matrix twice -- the cases that fail with `dealias_operands` reverted.
  A new self-operand site in `%op`/`%cd` library code fails that test until it gets a case.
- Closed shapes are write-guarded (gh-ocannl-1301): `Shape.t.closed` is set by a SUCCESSFUL
  `finish_inference` (after every derivation), and every write of rows, paddings and `padding_elem`
  checks equality first — rows modulo projection ids (`Row.equal_modulo_proj`; `fresh_shape`
  re-mints them per derivation). Since gh-ocannl-1506 the compiler enforces the routing: `Shape.t`
  is a `private` record, inside `shape.ml` too, whose only writers are the sealed `Shape_record`
  submodule's guarded setters (`set_rows`, `set_paddings`, `set_padding_elem`, plus `of_rows`,
  `copy`, `close`, `mark_discarded`); `shape_private_compile_control` holds the interface to it. A
  new kind of write is a new setter there. The privacy is shallow: a padding array read off a shape
  is still mutable. Since gh-ocannl-1573 the rest of gh-ocannl-903's frontier is private the same
  way: an `update_step` is built only by `make_update_step` (and `dealias_operands`' same-id
  `with_logic` copy) and its projections published once, by `set_projections`; a capture reference
  (`delayed_var_ref`) is written only by the sealed `Delayed_ref`'s setters, each of which refuses a
  rewound reference and counts the write (its open/discarded tracking is keyed by the reference's
  `uid`, so it stays top-level state the scan reads); and the `Ir.Indexing.variable_ref` it carries
  is private in `indexing.mli`, solved once through `set_solved_dim`/`set_solved_sym` (same value a
  no-op, a different one or a second kind refused). Since gh-ocannl-1624 those setters, and
  `commit_role` (a `static_symbol`'s `used_as_extent`/`used_as_slice`; the record is private too),
  take an `Ir.Indexing.shape_writer`: one per process, which `Shape` claims as it initializes, so
  `Delayed_ref` and `finish_inference`'s role commit are their only callers and any other claim
  raises (`indexing_shape_writer` claims it in a Shape-free process; `capture_per_call` holds the
  refusal). Hand-built IR gives a symbol its role at birth (`make_static_symbol ~used_as`). A
  `Tnode`'s delayed precision is sealed in `Tnode.Prec_cell`: only `update_prec`/`update_infer_prec`
  write it, and each changing write calls the hook `Tnode.set_prec_write_hook` installs, which
  `Tensor` sets to `Session.note_mutation` — callers no longer count precision writes themselves. Reads of committed
  state
  (`to_dims`/`to_padding` of a closed shape, `get_projections` of a committed step) skip
  `finish_inference`: a failed closure of OTHER work would otherwise poison a closed tensor's lazies
  (OCaml lazies re-raise their first exception). Tests that deliberately continue after an
  expected shape error must `Tensor.rewind_to_last_closure ()` when `Shape.taint_provenance ()` is
  set (`Shape_test.expect_shape_error` does this for two-phase construction/run probes,
  `Shape_test.with_rewind` for tests that check the taint itself). A test that closes an operand
  to inspect it (e.g. via `Shape.to_padding`) can no longer then give it a padded consumer — read
  the fields instead
  (`neutral_elem_guard.ml`).
- The inference session's module-level state is `tensor/session.ml`'s cells (gh-ocannl-2846's Y4b;
  it retired `mutation_serial_scan`, gh-ocannl-1506): each of `Row`, `Shape` and `Tensor` declares
  its own `Session.layer`, and every value a failed construction can leave behind is a cell of it,
  made `Session.counted` (a write through `Session.set` advances the serial) or
  `Session.fingerprinted` (`Shape.state` and the active steps, constraints and scheme instances: no
  count, but `Session.mutated_since` compares them physically, so a write a scoped `Scheme.check`
  restores leaves no taint). `Session.set` is the one writer of open work; a commit, a rewind, a
  reset or a scoped restore (`with_unchanged_roots`' `finally`, `with_saved_random_seed`, the root
  hiding around `op_asn`) writes through `Session.restore` or `Session.set_at_boundary`, counting
  nothing. Both, and `Row`'s exported boundaries (`restore_globals`, `commit_symbol_roles`,
  `drop_symbol_roles`, `retire_closed_variables`), carry the `session_boundary` alert, an error in
  `ocannl_tensor` (`tensor/frontend_alert_flags.sexp`; the root `dune` silences it elsewhere): a
  boundary waives it on its definition (`[@@alert "-session_boundary"]`) or at the reference, and an
  ordinary writer reaching for an uncounted write does not compile
  (`shape_private_compile_control`). Every raw boundary of a frontend module lives exclusively
  inside one sealed `module Boundary : sig ... end = struct [@@@alert "-session_boundary"] ... end`
  submodule declared before its first in-file caller, with `[@@alert session_boundary ...]` on every
  exported member (gh-ocannl-2876): `Row.Boundary` (`commit_symbol_roles`, `drop_symbol_roles`,
  `restore_globals`, `retire_closed_variables`, nested `Restore.globals`), `Shape.Boundary`
  (`close_session`, `unsafe_reinitialize`, `restore_after_check`, nested `Checkpoint` over
  `Checkpoint_data` with alerted `rewind`), and `Tensor.Boundary` (`record_checkpoint`,
  `restore_checkpoint`, `restore_roots`, `with_hidden_forward_roots`, `restore_random_seed`,
  `reset_session`). `Row` and `Shape` immediately `include Boundary` (which requires no waiver and
  preserves every member's alert for later in-file callers and `.mli` exports); `Tensor` qualifies
  callers through `Boundary.*` without an `include`. No unalerted binding exists before `Boundary`
  and no direct `Session.set_at_boundary`/`Session.restore` call appears outside it, so deleting a
  signature member or `include Boundary` fails compilation rather than reopening an uncounted write;
  a new boundary goes into its file's `Boundary` submodule. Writes outside the cells that open work
  makes (a capture reference's binding, a node's precision through `Tnode.set_prec_write_hook`, a
  refused rank edge) call `Session.note_mutation`.
  What no type holds: state declared as a plain `ref` of these modules is neither counted nor
  captured, so new session state must be a cell; whether a waiving call or `Boundary` definition
  really is a commit, reset, rewind or scoped restore is the waiver's claim, which review reads; and
  plain refs are what is NOT session state (fresh-id counters, a solver pass's transient flags and
  trial log, test switches, work counters, trace scratch, registries rewinds extend), each saying so
  in a comment.
- Explicit checkpoints (gh-ocannl-903) snapshot the open frontier; their completeness is held two
  ways. Module-level state: `Session.capture` takes every cell of a layer, by construction; `Row`
  adds its trial index and log, `Tensor` the open nodes' tail, each in a record its restore
  destructures exhaustively. Objects: each sealed owner's
  `snapshot` (`Shape_record`, `Update_step_record`, `Delayed_ref`, `Ir.Indexing.variable_ref`,
  `Tnode.snapshot_open`, `Prec_cell`) destructures its record with no wildcard: a new mutable field
  is a compile error there. The frontier is the active steps' shapes and steps (every in-place
  shape write goes through a step's `iter_shapes`; the rewind refuses a stray older shape), every
  LIVE capture reference (`Delayed_ref`'s weak registry: a caller may hold one no step reaches),
  and `Tensor.open_nodes`. What a rewind cannot reset makes it refuse: a raising committed-state
  read of a frontier shape (`failed_reads`; OCaml lazies memoize the exception) and a precision
  whose settling began (`Prec_cell`'s flag, set as the force starts, so a raising force counts).
  Oracles independent of the snapshots, and a negative control per restore category
  (`Tensor.For_testing.rewind_omitting`): `test/operations/checkpoint_rewind.ml`. A window op that
  rewrites an older shape's rows in place needs an equation: pointwise ops only add broadcasting
  inequalities, an einsum (`+*`) equates.
  The "steps" category restores only projections, which only a closure writes, so its control
  needs a closure failing PARTWAY through derivation (gh-ocannl-1827): `finish_inference` derives
  newest step first, so the step that keeps stale projections sits between the window's step and
  an older one that the window makes fail -- there a sum window whose operand's margins a window
  op with another FINITE neutral (a product accumulation; the max family is clamped, gh-504)
  committed first -- with the closure forced through a window shape, which leaves the rewind
  available. Nothing but `get_projections` compares a step's projections with the shapes they index
  (a closure derives none for a step that has them), so it refuses disagreeing ones on the way out
  of every path (gh-ocannl-1970).
  Registration alone does not prove a step is live or its projections committed. A failed closure
  may already have published some projections. Before clearing the active list, a session reset
  marks its steps discarded and clears those projections. Previously committed steps are outside
  that list and stay readable. Propagation refuses to put a discarded or already published step
  back on the list. `einsum_spec_arity_refusals` pins both sides and the refusal when a rewind
  undoes registration before publication (gh-ocannl-3042).
  A step made before the checkpoint but registered later survives discard and has no snapshot.
  Both rewinds clear active steps' projections before restoring snapshots (gh-ocannl-3079).
  This restores the empty projections required at registration, so the caller can register the
  step again with live shapes. The same test omits `steps` to expose the stale publication.
  The carried-row control installs `Shape.For_testing.with_closure_publication_hook`
  and throws after reading the captured axes, before the closure commits. A normal rewind clears
  those axes, and skipping reference restoration leaves them behind. The earlier `closed_kind`
  field was retired when projection derivation stopped rewriting the binding (gh-ocannl-1969).
- What a rewind discarded is recorded where it lasts only as long as someone can present it
  (gh-ocannl-1789): a shape's, a capture reference's and an update step's own `discarded_by` field,
  and a node's entry in `Tensor`'s weak `discarded_nodes` (an ephemeron table). A schemed closure's
  trace rewinds once, and a REPL rewinds per re-run cell, so a record keyed by id in a strong table
  grows with the session. Marking needs the window's objects: references come from `Delayed_ref`'s
  weak `live` registry (by the uids in `open_refs`), steps from `Update_step_record`'s weak `made`,
  the steps made since the last closure (a rewind cannot cross one; registered or not). A mark is
  set once: the provenance reported is the rewind that discarded the object, not a later enclosing
  one. `test/operations/rewind_registries_bounded.ml` pins the counts flat over 1400 rewinds and
  traces, with held stale handles as the control.

## Shape schemes

- Shape schemes (gh-ocannl-404, `Shape.Scheme`): replaying a trace's constraints with renamed
  variables is unsound alone. The solver mints variables mid-solve (row flank splits, the template
  rule's `more_dims`), `apply_env_step` writes them into shapes, and LATER constraints mention them,
  so the scheme also carries each constraint variable's solution under the trace's final
  environment. Export everything else substituted under that environment, so it holds only unsolved
  variables. A reference made before the trace may already be in `open_refs`, which lists each once
  per inference: the trace records its own touches (`trace_touches`).
- A closure retires the solver's per-variable tables (gh-ocannl-1859, `Row.retire_closed_variables`):
  the marks, the rank graph and the template cache, ahead of `on_closure` so the closure checkpoint
  does not pin them, and `Shape.unused_shapes` beside them. They were about 96% of what a session
  building fresh graphs retained per graph. A closed variable is therefore unknown to the solver, so
  a scheme applied after a closure generalizes even the variables from before its trace, and its
  anchors pin the fresh ones to the now-ground shapes: without that, shared-parameter variables
  re-entered the solver asking about facts that were gone. `debug_check_retired_solver_vars`, on
  across the suite, refuses any read of a retired variable, the only way to see the emptied table
  answer "no"; a new read of these tables goes through `refuse_retired_read`.
- External capture references in schemes (gh-ocannl-1791, `ref_inputs`): a reference made before
  the trace that the body binds is an input, not a refusal. During the trace it must read as unbound
  AND unsolved in every branch of `binding_constraints` -- the `unsolved` flag behind the mixed
  ties and the row arm's symbolic refusal too -- and `publish_ref_solutions` skips it, or the scheme
  bakes in the trace-time state. Instantiation relates the FIRST binding to the reference's current
  state; an explicit instance binds it to the LAST (what the body leaves it bound to). Setters on
  such a reference refuse at entry (`refuse_external_in_trace`): a satisfied `set_dim` and the
  row/row `set_equal` touch nothing, so `trace_touches` alone would miss them. A dim/row mixed
  binding traces (gh-ocannl-1890): both product ties (`Shape.product_tie`) have a constant
  coefficient (`Utils.safe_value`), which Stage1's cancellation may read early -- the
  `is_safe_val` disjunct of its `can_force` exists for constants.
- Random draws in schemes (gh-ocannl-1890): a packed conversion's `Strided_var` coefficient is a
  lazy over its result node's `storage_prec`, set top-down by consumers as they register
  (`update_infer_prec`). Every arm that reads a lazy coefficient is gated on Stage2+ (`late` in the
  merge arms, `is_stage2_up`/`is_stage5_up` elsewhere), so it is forced at closure, at its call
  site's precision. A scheme never forces it (trace, check and instance are Stage1): the trace
  swaps it for a hole that raises if read (`Row.map_draw_coefficients`; the kept `env` too, or the
  scheme pins the trace's precision cells); the body's conversion node fills it per application.
  An explicit `instantiate` has no node and refuses. A new Stage1 arm reading a lazy coefficient
  would break this, and inline precision too. A round-up `Strided_var` is the draw marker: only
  `Uint4x32_to_prec` mints one. `product_tie_cancellation` passes a nine-element row and a
  callback coefficient of four to the solver. Stage1 leaves the callback unread and Stage2
  takes it once, yielding three blocks. The `op_schemes` GC control witnesses the retained precision cell
  directly (gh-ocannl-2170): precision cells no longer capture tensor nodes, so even a sabotaged
  scheme retaining its draw coefficients lets the nodes collect.
- Printing a scheme (gh-ocannl-1753, `Shape.Scheme.to_string`): substituted boundary rows alone
  say almost nothing -- after a trace an argument's and its result's rows are distinct unsolved
  variables, related only by broadcasting bounds -- so the scheme keeps the trace's final
  environment (`env`) and the printer walks `Bounds_row`/`Bounds_dim` monotone chains through the
  intermediate variables (`res` side: refines; `opnd` side: refined). Names go by first appearance
  in reading order, never by id: a trace's ids come from the reserved range, and so do the ids in
  its errors' constraint sexps, which a golden must not pin. The chains stop at the printed
  variables -- the boundary's and those a lower bound names -- and at the fixed ones, and the
  relations are computed structurally first, then ordered by a name-independent key (a boundary
  variable by its header position; a fixed one by the sorted list of its relations to named
  variables, then by its pre-trace id) and only then rendered, so the naming follows the reading
  order and the text does not follow the solver's traversal (gh-ocannl-1988; before, the
  `nn_blocks_definitions` golden churned on solver-only changes). An intermediate that refines two
  printed variables with none refining it prints as `_ ⊑ a, b` -- a common refinement, dropped
  when a printed variable's own group witnesses it (`test/operations/scheme_printed_relations.ml`
  is the pin, with `cross_entropy_loss` in the inventory as the library's case). Numeric capture
  setters held at Stage1 print as `size('a) = n` when the signature names their dimension
  (gh-ocannl-2131): printing does not settle the dimension or commit a basis.
- The results of an automatic scheme (gh-ocannl-1801, `Tensor.Scheme.traced_results`): the ppx
  cannot name a function's result type, so its tracer hands the body's value over untyped and the
  runtime finds the tensors in it by physical identity, among the tensors `add_fwd_root` saw while
  the body ran (`made_by_traced_body`) and the tracers. Not by the forward roots a body leaves: the
  backprop `%cd` of `@^^`/`@^+` makes inline tensors (`cond_pspace`, `sum_rhs1`) that stay roots
  nothing forward consumes, a tuple's intermediate is no root at all, and roots are weak, so a
  dropped tensor's presence would depend on the GC. A `{ t with forward = ... }` copy
  (`Nn_blocks`' batch norm in training) is matched by holding `t`'s node in the same field.
  `Scheme.check` passes `~results:None` to `instantiate_core`: results only print and instantiate.

## Shape errors and their origins

- Printing a shape error (gh-ocannl-1799, `Shape.error_to_string_hum`): `Printexc.to_string`
  (the toplevel) and `Exn.to_string` render a `Row.Shape_error` readably by default, naming
  variables and reserved-range tensors (`n'1`) by first appearance, also inside the message text
  (`$<id>`, `n<id>`, `#<id>`); `shape_error_full_sexp=true` restores the raw sexp. Build every
  part in reading order with explicit `let`s: a `[%string]` or list literal evaluates its parts
  back to front, which would name the variables right to left. The renderer is
  `tensor/shape_error_text.ml`, below `Shape`, which hands it the shapes of a trace entry and calls
  its `register_printers`; that call is what keeps the printers installed. A golden prints the rendering, not
  the sexp (`scheme_error_rendering` pins it with a reserved-id control).
  Two caught failures and a session reset retain their own text in `sexp_of_exn`, `Exn.to_string`
  and `Printexc.to_string` (`shape_error_converters`, gh-ocannl-2211). For a probe, match the caught
  `Row.Shape_error (msg, trace)` and print `Shape.error_to_string_hum msg trace` alongside its
  backtrace; this renders that payload, just as the converters do. A closing replay can deliberately
  re-raise its first trial's error (`Row.solve_closing_stages` above); it keeps that trial's raw
  backtrace alongside the payload (gh-ocannl-2243), so both identify the same failure. Held-size
  arithmetic checks likewise attach the equation, inequality or size being compared/inverted,
  rather than the first held size that triggers the pass. Environment-derived bounds are named
  as inequalities. An unpadded inverse requires an input at least as large as its effective
  kernel span, just as the unifier does; it must not temporarily learn an empty output.
- A check that reports at the definition needs its verdict to hold for EVERY application, and for
  whatever else holds the function's tensors (gh-ocannl-1803). Reachability from the boundary rows
  does not decide that: an inline `{ w }` is an anchor built before the trace, and a padded kernel
  sits in the argument's row (inside the `Affine`) yet is certain, because the error concerns a
  variable each `derive_projections` re-mints, whose trace counterpart Stage 7 would guess
  silently. So decide such a check from what fixes the verdict
  (`Einsum_refusals.unsized_padded_kernels` reads the spec and captures), never from trace variables; a check that only needs that much
  need not be a trace's at all (gh-ocannl-1983). Underspecification (a forgotten hidden
  dimension, a fixed-index parameter) stays at the closure by design: early reporting of it is out
  of the core calculus, and an analysis, if ever done, covers the whole class, not one case.
- Which origins an error keeps (gh-ocannl-1903): `Row.merge_origins` interleaves the incoming
  constraint's origins with the entry's in arrival order (never sorted: a sort by name made the
  `max_shape_error_origins` cap keep the alphabetically first), then ranks by the focus stack
  `Row.with_origin_focus` -- `Scheme.trace` and `instantiate_core` push the scheme's tensors
  (`Shape.traced_names`, filled by `Shape.make`/`of_spec` while a trace runs, and a scheme's
  `tensor_names`) -- before the cap. A new window that should own its errors' origins pushes a
  focus; ranking at a rethrow handler instead would come too late, after the cap has trimmed.
- Origins are diagnostics, and `max_shape_error_origins` must stay execution-neutral
  (gh-ocannl-2000): never decide anything from an origin list a solve has touched, since
  `merge_origins` may have trimmed it. Nothing reads them outside error text (the solver's fixpoint
  does not compare them: on 49 shape-heavy tests, 269k continuations, no pass had continued for an
  origin alone, at cap 0 or 20). Where inference must tell constraints apart, it keeps them in
  separate lists or constructors: `get_inequalities` returns a step's capture constraints apart
  from the `Row.Minted.t` list `derive_projections` hands `Row_proj.get_proj_equations`, whose type
  (gh-ocannl-2717) has no size and no solver-derived total; there a size would raise
  `to_proj: Dim without proj_id`
  (`concat_extraction`'s unary, block, binary and ternary cases each fail if their branch loses or
  misroutes the sizes, gh-ocannl-2043). The `-origins_cap_0` aliases (`concat_extraction`, `transformer_test`, `resnet_block`)
  rerun at cap 0 against the default run's golden; what cap 0 may move is error text
  (`test_param_shape_error` loses its spec, by design) and allocation (`scheme_payoff`'s ratio).

## Scheme cost and nested applications

- Scheme cost (gh-ocannl-1752, `test/operations/scheme_payoff.ml`, `Shape.registration_times`):
  a scheme only checks; it cannot stand in for the body's registration. An instantiation carries
  about as many constraints as the body's inline registration produces (C' + E' vs the steps'
  inequalities) and costs about as long, and constraints left pending beside later ties are
  re-solved by every tie solve. Count before claiming a solver win: `registration_counts` splits the store by
  source, and `closure_constraints` is the store at closure. Error locality is the payoff that
  holds (`scheme_error_locality` is the catalogue).
- Nested applications (gh-ocannl-1814, `Scheme.For_ppx.in_checked_body`): `apply_variants` runs
  plain inside the body of an application whose check really ran, set only after it did, so an
  outer that is refused, opted out or could not checkpoint leaves its applications checked. It
  moves no error (the outer check always came first, so a nested check could only speak after it
  passed), and a body breaking the determinism premise still registers inline. Nested applications
  skip `due` too, but two traces stay, each holding what no outer window does: a multi-pattern
  function's first application traces its other patterns, and `closure_variants` its eager trace,
  for a closure built in a body and never applied. On a schemed decoder, tracing is about two thirds
  of check's time, and those eager per-layer traces are most of it.
  `Tensor.For_testing.with_nested_rechecks` is the control, and `scheme_payoff --bench`'s `recheck`
  row its A/B in one process.

## Rank cycles

- A rank-cycle error is usually a consequence: find the commitment that made it (gh-ocannl-1955).
  Two sit in the closing path. An equation `match_flanks` leaves as `Crosses` solves neither variable,
  and what is left there is the rest of the other side, so `visit_rows_for_row_solution` (which reads
  `v = value` into every bound through `v`) runs only on the arm recording the solution. The same
  applies to parameter terminal marks: emitting one on the residual remainder can falsely mark
  another row and its dimensions as parameters (gh-ocannl-2236). And closing
  a row to its GLB is a choice, so every close reads the entry through `rank_refutes_glb`, a
  read-only query of the rank graph: `entry_for_closing` for the terminal close and
  `process_shape_row`, `eliminate_row_constraint` when it re-reads the GLB from the environment
  (`collect_factors` looks at flanks only, so `4,4,..w..` counts as settled). A refuted GLB is
  absent, not an error (gh-ocannl-1961), except its trailing flank: it bounds the row's last axes
  at any rank, so a row that must take axes reads it (gh-ocannl-2035, `refuted_flank`), a draw
  filling it and a fixed total taking it when it holds the total. In gh-ocannl-1955 the old `pointdiv` gradient formed a
  pointwise tensor over both primals, so dividing `h, w, ..c..` by `..c..` bounded the statistic by a
  spatial row. The separate operand projections of gh-ocannl-3119 remove that source of the bound.
  `batch_norm_closure` still checks fresh training with both leaves and operation results (a leaf
  closes rows at once, a result only bounds them). It no longer pins that particular GLB.
- On an open-operand deficit, record the zero rank edge from the template variable to the
  operand immediately (gh-ocannl-2976). Equal total lengths justify that edge even when
  the two splits differ. Waiting for a retry can lose the fact when the operand grows, and
  a shifted pair can defer without reaching the aligned arm. Keep the dimension comparison
  separate. The cycle and its satisfiable neighbour are in `test/einsum/test_row_rank_cycle.ml`.

## Inference time and substitution indexing

- Where inference time goes: profile before blaming a term, per trace kind. `scheme_payoff`'s
  `tracing` column is per-block traces; a trace of a whole body is `--stacks`, a window of its own
  (gh-ocannl-1891). The rank-cycle check is `Row.add_rank_edge` over `global_rank_potentials`,
  checkpointed with the edges: `p v >= p w + k` on every edge is a proof no cycle is positive, so an
  edge that satisfies it needs no search, and one that breaks it lowers what must move, Dijkstra-style
  over reduced costs. The work is `registration_counts.rank_search_visits`, which doubles per depth
  doubling (before this it was the largest solver term left: 4x visits, 18.3 s of 42.9 s at decoder
  depth 64). `Row.with_unbounded_rank_search` is the old walk, and compares verdicts edge by edge.
  `solve_dim_ineq`'s `cyclic` was the exponential one: unsized dims stay `Bounds_dim`, so a trace's
  end validation re-fed each inequality over a graph that residual connections fill with diamonds.
  It keeps a visited set, a recorded edge skips it (a merge re-emits bounds as inequalities, so every
  edge that adds a path is still checked), `Row.with_unmemoized_cycle_search` is the old walk, and
  `dim_cycle_visits` still grows 4x with a small constant. What is left past depth 16 is not the
  solver's: tensor construction's set unions (schemes off too), and each closure's trace
  checkpointing the session's open frontier (quadratic in closures, 11.7 s of 43.9 s tracing at
  decoder depth 128). Allocation (`OCAMLRUNPARAM=v=0x400`) is a deterministic proxy when the box is noisy.
  `scheme_payoff`'s allocation bands assume the default `max_shape_error_origins` and the
  cross-check off (gh-ocannl-1968; its header): cap 0 drops the origin lists, a term linear in the
  merges, and the decoder trace's deepest doubling reads 2.88 against its 2.9 ceiling; under the
  cross-check they are a skipped leg.
- Row-solution visit emissions (gh-ocannl-1977, gh-ocannl-2182, gh-ocannl-2982). The solved
  row's own links are re-emitted. A visited entry passes `value ⊑ opnd` on only if `value` is
  closed with at most one axis. The ResNet depth 4/8/16 pins now count 0/0/0 such shortcuts
  (formerly 12/24/48). Repeated walks for indirect sizes can dominate allocation on the decoder
  case. Keep the negative reachability check above and run `scheme_payoff` when changing it.
  `Row.with_transitive_row_emissions` retains the original emissions as a test control only.
  They need not be valid through a marker change. Keep the control intact for the random-store
  sweep and the cost comparison in `scheme_payoff` so neither can miss a shared change.
- Substitution is indexed (gh-ocannl-1904): a solution visits the entries mentioning its variable
  and, for a dimension solution, the pending ones (`environment`'s doc comment), not the whole
  environment. Every write goes through `set_dim`/`set_row`, which index it: a `Tree_map.add` on
  `dim_env`/`row_env` elsewhere, or a mention a visit reads that `dim_entry_mentions`/
  `row_entry_*_mentions` do not list, is a missed visit. The whole map also changed entries that
  do not mention the variable -- it summed a stored `Concat` of solved parts and collapsed
  windows -- which is why written entries stay pending until an unrelated visit leaves them
  unchanged. A `Total_elems` row no longer does: a solution reaching no divisor is no change, where
  it used to re-emit and stay pending, rows times solutions (gh-ocannl-1977). When a dimension
  solution does change a divisor or a `Strided_var` counter (`s_dim_one_in_bounds_constr`), the
  re-emission is required (gh-ocannl-2858): at Stage 7 `process_shape_row` drops `Shape_row`
  (`keep = []`) on a row whose stored total cannot eliminate yet, so without re-emission a late
  divisor or counter solution leaves the open row unresolved (`row_reapply_emission_order`).
  Verify a change here with `OCANNL_SHAPE_SUBSTITUTION_CROSS_CHECK=true` over the shape tests (it
  fails on the first solution whose indexed visit differs from the whole map's, leaves an unsolved
  mention out of the index, or leaves a solved variable anywhere outside a `Total_elems` tie's
  `Strided_var` numerator or `divided_by` -- checked per position by `Bounds_env.index_misses`
  regardless of bucket presence, at every `checked_visit`, `solve_dim` and `solve_row`, with
  `Total_elems` filtered before unioning with `glb` so a tie never masks a stale GLB mention;
  gh-ocannl-2888), and `test/operations/shape_substitution_chains` for the chains. The daily
  `.github/workflows/ci.yml` sweep also runs this check as its own Ubuntu job, `Shape substitution
  cross-check` (`shape-cross-check`, step `Run shape-touching tests under
  shape_substitution_cross_check`, gh-ocannl-2889), over `@test/einsum/runtest`,
  `@test/operations/runtest-env_spelling_gate`, and every `runtest-<stem>` / `runtest-<stem>-*`
  alias Dune defines in `test/operations` whose `<stem>.ml` directly references `Row.` or `Shape.`;
  a red shows on that job and step in the scheduled run and fires `notify-triage-routine`. Narrowing that
  check from a blanket solved-variable exclusion exposed three stale writes: `subst_row_constraint_impl`'s
  `Var` and stage-2+ `Dim` arms now substitute `divided_by` too, `unify_row` substitutes `value`
  after flank unification before visiting and calling `solve_row`, and `solve_dim_ineq`'s
  `merge_by_equality` keeps `env'`'s substituted GLB and handles a variable-collapsed `glb2` via
  `merge_by_equality` directly rather than restoring pre-unification `glb2`. Under it `scheme_payoff` runs one
  depth shallower in every table (gh-ocannl-1968): at its full depths the cross-check took over 12
  minutes, nearly all in the depth-16 decoder stacks, where the default run takes about 25 s; one
  depth shallower it takes under 3 minutes. The counts it claims are the default run's at every
  depth, so the check loses nothing but the deepest doubling. The eager, resolved representation
  stays quadratic on an alias chain solved oldest-first (`x1:=x2, x2:=x3, ...`); no model workload
  showed one.

## Symbolic traces and valid-window bases

- A trace solves symbolically what inline construction solves numerically (gh-ocannl-1820): a
  scheme's tracer widths are unsolved variables, so an `Affine` the `Dim` arms would collapse to a
  number stays a term, and each symbolic arm of `unify_dim` must agree with the concrete
  arithmetic. Two windows over one extent relate through `window_pair_equation` (`tensor/row.ml`;
  applied only as a closing fallback since gh-ocannl-2038, below), which writes both as `stride * (o - 1) + span`: a padded window or plain affine of stride `s`
  has span `s`, not 1 (read as 1, a padded stride-4 shortcut against a stride-2 pool derived
  `2*o - 1` where concrete solving gives `2*o`, gh-ocannl-1823; equal strides hid it). A span
  difference `gcd s1 s2` does not divide has no solution and is refused, not truncated. Strides
  that do not divide each other (2 and 3) have solutions but no functional relation, so the pair
  stays a `Dim_eq` until a side is solved, then the solved arms decide it (gh-ocannl-1972); a
  rigid `Sym` on both sides is refused, since nothing would ever solve one. No width at all still
  fails: closure sizes each output at 1 on its own, and `2 = 3` fails in the plain arms; from
  Stage5 `solve_inequalities`' handler rewords a size failure of a pair stored with both outputs
  open (`unsized_window_pair_message`) to name both windows, the sizes closing chose, and the
  widths that fit both (gh-ocannl-2040). It rewords only what closing's sizes broke, so a width
  that arrives and does not fit keeps its own `incompatible stride`. When the reduced helper span
  is below 1 (`o2 = o1 - 2` or `o2 = 2 * (o1 - 1)`), `window_pair_equation` encodes the signed
  algebraic offset as the solver-internal `Row.Window_pair_offset` rather than an unpadded
  `Affine` convolution window (gh-ocannl-2950), so real valid windows enforce `kernel_size >= 1`
  unconditionally while `record_dim_solution` handles closing, `resolve_at_use_dim`, uncapped
  `param_dims`, and termination identically to `origin/master`; `Window_pair_offset` never reaches
  projection derivation (the original window pair stays in the constraint list). Reorienting the
  helper would not do: at unequal strides no orientation has a positive span. A fixed-index
  minimum on the dependent extent also bounds the open output (gh-ocannl-3003). The
  `Dim_constr` arm of `process_constraint` retains the whole check while `window_minimum`
  passes `1 + ceil((d_min - span) / stride)` inward through known `pair_window` spans
  and positive strides, including plain and padded affines (span = stride). Keep the sign
  until reaching a variable. For `y = 2*(x-1)+5`, a minimum of 2 permits `x = 0`, while 4
  rules it out. A non-positive minimum adds nothing. A minimum of 1 marks a discardable
  variable non-zero if closure could guess it empty. An explicit `At_least_dim 1` would
  override use-site sizing. A larger minimum carries the original sites and origin to the
  variable only if the bound increases or gains sites. An unknown valid kernel or a sum
  with two or more open components waits for substitution. Never distribute the minimum over
  multiple open components. When flattening leaves solved `Dim` components beside a single open
  component, subtract the solved sizes from the minimum (keeping the sign until reaching a
  variable) and pass the residual on to that component, even if it is another window, while keeping
  the whole-sum check (gh-ocannl-3053, gh-ocannl-3087).
  A stride-1 valid window of span 1 over an unsolved extent is the identity and collapses in
  `unify_dim`'s stride-1 arm and in `s_dim_one` (`is_identity_window`); kept, a residual add
  equating its `over` with it reads as an occurs-check cycle. Collapsed, nothing constrains the
  extent's basis later, so the identity passes the basis through over a solved `Dim` too
  (gh-ocannl-1824): the solved arms' basis rule turned the other reserved tag into the
  kernel's (`bcast_if_1` into `default`), and `conv(v + kernel 1) = 4_(bcast_if_1)` solved before
  `v = 4_(bcast_if_1)` but not after. `s_dim_one` applies `is_identity_window` before its solved
  arms for the same reason, and `unify_dim`'s kernel-inference arm (a window over a solved extent
  whose kernel is a variable, against a solved `Dim`) re-unifies the equation once it has bound
  the kernel: it picks the kernel from the sizes alone, and used to skip the basis check a kernel
  solved earlier would have met. A named kernel tag still converts (its window is no identity).
  The occurs check is unchanged. Pinned by
  `test/operations/scheme_strided_residual`: `check` against `off` on schemed blocks with equal
  and unequal strides, the window-pair equations solved directly in both orders, and the identity's
  basis over every reserved tag pair, constraint order and a kernel solved late.
- A valid window's basis has one forward rule, `window_input_basis` (gh-ocannl-1968); the reverse
  arm and the kernel-inference arm enumerate candidates through it (`window_bases`) instead of
  inverting it by hand, which is how reverse came to accept what forward refused. The rule is not
  injective: `default` and `1_(bcast_if_1)` both map to the kernel's tag, so an equation with
  several surviving tags stays a `Dim_eq`, and `solve_inequalities` settles the first one on
  `default` at a fixpoint from Stage2 up. At a fixpoint, not at the stage: `set_dim` and the other
  trailing setters push constraints no Stage1 pass read, so a stage gate would settle a window ahead
  of an older `set_dim` in the same pass. `default` is in every ambiguous set, so it satisfies every
  open window over an output at once, which `merge_derived_basis`'s answer does not; a bound on the
  variable or a nested window can still rule it out, so a candidate is vetted by solving what it
  emits, and one that binds nothing settles nothing, or the fixpoint would repeat. `bcast_if_1`
  above size 1 is an atom in the rule, or the whole conv path would be ambiguous and every window
  output would leave Stage1; contested outputs are size 1 and those of a named kernel, and such an
  output is unknown until closure if nothing else solves it. Padded windows derive their basis
  from the stride rule above, whatever the kernel. A window pair with a kernel that claims a tag stays a `Dim_eq` after its size
  equation, since that equation carries no basis; once the reduction changes nothing, the pair alone
  stays, or a deferred reduction would pile up a copy a pass. Pinned by
  `test/operations/scheme_strided_residual`'s matrix over tags, window shapes and orders.
- A window pair's size equation is a whole-dim equation, so applied while an output is open it
  equates the outputs' tags too (gh-ocannl-2038). The pair says only that the inputs coincide, and
  the rule is not injective: `1_(bcast_if_1)` and `1_default` under `default` kernels, or `1_h` and
  `1_default` under `h` kernels, derive one input, and were refused pair-first. The helper window's
  `default` kernel also carried a tag across sizes: an inert `2_(bcast_if_1)` became the top at
  size 1, accepted pair-first where the windows refuse it. So `unify_dim`'s `window_pair` holds an
  open pair: once one output is solved, the solved arms decide the other's size and its tag
  candidates exactly. The size equation applies only from `settle_window`, at a closing fixpoint
  and in a second pass after no open tag settled (`merge_pairs`): closure sizes each open output on
  its own, and `2*(o1-1)+3 = (o2-1)+2` closed at 1 and 1 is a mismatch. Merging first was itself
  order-dependent, since a pair merged before a tag settled bound an output a solved input had left
  free. The pair stays with its equation, to check the tags once closure solves the merged output;
  rigid outputs are decided at once, as before. A traced scheme now carries the held pair and two
  output variables (traces solve Stage1 only); an application replays it. Pinned by the same test's
  "a window pair's verdict and tags do not depend on constraint order" (both orientations, solved
  and late kernels, padded against valid), the solved-input case and the closing case.
- Every benchmark model builds under `check` with `off`'s dims (gh-ocannl-1908):
  `test/operations/bench_model_schemes` builds each conv, GPT and MLP workload of
  `benchmarks/workloads` from a synthetic zero-valued fixture through the runners' model builders.
  It constructs the GPT runner's inference or training step at f32 with no device context.
  It also checks `Nn_blocks.resnet_block` at stride 2 and compares every graph tensor's label and dims.
  A new workload JSON is covered without an edit; a new model kind needs its fixture layout in
  the test's `fixture_tensors` and a graph builder.
