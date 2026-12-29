# `verdict_ratchet` synthetic controls: the mutation-run manifest

`test/operations/verdict_ratchet.ml` carries its own negative and near-miss controls (the
`quantified_helper_controls` list and the `run_*_control` families). A control earns its place by
a **mutation run**: the scanner mechanism it pins is deliberately disabled, the focused alias
`dune build @test/operations/runtest-verdict_ratchet` is run, and exactly the intended control(s)
fail while their accepting neighbours stay green. Those runs were made through `tools/test-run.sh`
while landing staging PR #633 (gh-ocannl-887, gh-ocannl-891), and their evidence was cited only in
the PR's inline review replies. This file is the one place that collects them, so a scanner change
can find every control that guards the mechanism it touches and re-run the same mutation.

Conventions:

- **Round** is the *Review fixes round N* commit on `master` that introduced the mechanism and its
  control, by the id the commit has on `master` (PR #633 was rebased before it merged, so the ids
  its review thread cites for rounds 1-17 resolve nowhere in the merged history; `git log
  --grep='Review fixes round N:' -- test/operations/verdict_ratchet.ml` is how to look one up).
- **Mutation** is what was disabled or reverted in the scanner for the run; the control names are
  the exact labels in `quantified_helper_controls`, which is also how they print in
  `verdict_ratchet.expected` under "Synthetic helper-rule controls:".
- **Run** is the `tools/test-run.sh` run id. The log lives at `~/.ocannl-test-runs/<run>/log` on
  the machine that ran the review (`lukstafi`'s macOS box, worktree `ocannl-887`); the id is the
  durable citation, the path is machine-local. Every mutation run exited 1 with exactly the listed
  controls reporting `false` (verified 2026-09-05 against the retained logs); the confirmation
  runs exited 0.
- A control listed here is **maintained**, and the ratchet checks it on every run: a backticked
  phrase containing a space in this file names a control (the one exception is a phrase starting
  with `dune`, a command), every such phrase must be a control label the ratchet prints under
  "Synthetic helper-rule controls:" in its golden, every label printed there, the
  `run_*_control` families included, must appear in this file, and each exactly once: a control
  belongs to one row, and a second row citing it names its mechanism only in prose. Renaming a control on one side only fails the run
  with the offending names on stderr. When a scanner change makes a mutation no longer meaningful,
  replace the row rather than deleting it.

## Mutation runs with a retained log

| Round | Mutation applied to the scanner | Control(s) that failed under the mutation | Run |
|---|---|---|---|
| 5 `b9d4f58ac` | Match-bound return values not mapped back to the scrutinee producer | `refuses a helper that returns a match-bound quantified value` | `20260904T165054Z-79197` |
| 5 `b9d4f58ac` | Recursive binding group analysed as non-recursive (no sibling fixed point) | `refuses a quantified helper reached through a mutually recursive sibling` | `20260904T165128Z-90221` |
| 5 `b9d4f58ac` | Function parameters left in the outer helper lookup while the body is analysed | `does not resolve an outer quantified binding shadowed by a function parameter` | `20260904T165229Z-31857` |
| 6 `5eb4dceff` | `Fn.id`/`Fun.id`/`Stdlib.Fun.id` not treated as transparent Boolean wrappers | `refuses a fully applied quantifier through a transparent Boolean wrapper` | `20260904T171029Z-46614` |
| 6 `5eb4dceff` | `returned_binding_polarities` resolves names past an intervening `let` | `does not return a quantified binding shadowed by a later local` | `20260904T171113Z-53808` |
| 6 `5eb4dceff` | `filter`/`filter_map` views collapsed to the source name as population identity | `refuses a guard on a differently filtered population` (the same-filter control stays accepted) | `20260904T171139Z-60506` |
| 7 `d5c432535` | Dependency collection skips `if` conditions and protected `try` bodies | `refuses a bound quantifier returned through an if condition`; `refuses a bound quantifier returned from a protected try body`; also flags the `shell_scripts_parse.ml:line_enables_errexit` exemption as no longer earned, proving that exemption live | `20260904T172446Z-69949` |
| 8 `59a228a52` | Match/try case patterns not removed from the outer helper environment | `does not resolve an outer binding shadowed by a match pattern` | `20260904T173912Z-15580` |
| 8 `59a228a52` | Optional-default dependency edges disabled | `resolves an outer quantified binding used by an optional default` | `20260904T173938Z-31569` |
| 8 `59a228a52` | Match-case guard traversal disabled | `refuses a bound quantifier returned through a match guard` | `20260904T174007Z-50752` |
| 9 `df1232140` | Supplied-optional-label set cleared at helper calls | `does not use an optional default dependency when the caller supplies the argument`; `suppresses an earlier default inside a later default when the caller supplies it` | `20260904T175423Z-47445` |
| 9 `df1232140` | Earlier optional defaults removed from the environment of later defaults | `resolves a quantified binding through chained optional defaults` | `20260904T175458Z-67152` |
| 9 `df1232140` | Direct condition quantifiers not attributed through complementary Boolean `if` branches | `refuses a direct quantifier returned through an if condition` | `20260904T175530Z-87146` |
| 10 `c34125adf` | Every `?label` forwarding treated as supplying the optional | `uses an optional default when a forwarded argument is None` (forwarded `Some` stays accepted) | `20260904T180755Z-76190` |
| 10 `c34125adf` | Direct quantifiers in match guards not collected | `refuses a direct quantifier returned through a match guard` | `20260904T180830Z-85990` |
| 10 `c34125adf` | `Pfunction_cases` bodies not traversed for returned quantifiers | `refuses a quantified helper written with function-case syntax` (its guarded neighbour stays accepted) | `20260904T180904Z-95866` |
| 11 `2c2add4ed` | Non-empty witnesses unioned across `function` cases | `does not share a function-case guard with another case` | `20260904T182203Z-82716` |
| 11 `2c2add4ed` | Match/try patterns not shadowed in `returned_binding_polarities` | `does not return an outer quantified local shadowed by a match pattern` | `20260904T182252Z-93990` |
| 12 `4a92d6d4f` | Scrutinee attribution through complementary `true`/`false` constructor matches disabled | `refuses a direct quantifier forwarded by a Boolean constructor match` | `20260904T183621Z-80904` |
| 13 `816675a71` | Local Verdict claim wrappers not recognised | `refuses a quantified binding passed through a Verdict wrapper`; `refuses a direct quantifier passed through a Verdict wrapper` | `20260904T185240Z-12119` |
| 14 `9c25abea2` | Wrapper slot signature replaced by an empty one | the two round-13 wrapper controls plus `refuses a direct exists negated by a labeled Verdict wrapper parameter`; `refuses a bound exists negated by a labeled Verdict wrapper parameter` | `20260904T190912Z-77325` |
| 14 `9c25abea2` | `try` handler guards not analysed for direct quantifiers | `refuses a direct quantifier returned through a try-case guard` | `20260904T190946Z-84558` |
| 15 `7d98daa1f` | `boolean_match_polarity` not composed with the claim polarity for bound scrutinees | `refuses a bound exists inverted by a Boolean constructor match` | `20260904T192620Z-99615` |
| 15 `7d98daa1f` | `try` handler guard dependencies not signed by the handler result | `refuses a bound exists inverted through a try-case guard` | `20260904T192722Z-34041` |
| 15 `7d98daa1f` | Wrapper optional-default traversal disabled | `uses an omitted optional default that feeds a Verdict wrapper claim` | `20260904T192814Z-66163` |
| 15 `7d98daa1f` | Tuple/record bindings do not retain unguarded quantified components | `refuses a quantified component destructured from an intermediate aggregate` | `20260904T192852Z-77163` |
| 16 `65292bc31` | Unknown forwarded `?opt:expr` treated as `None` | `inspects the possible payload of an unknown forwarded wrapper option` | `20260904T195049Z-54546` |
| 16 `65292bc31` | `Verdict.p` applied to its label alone records no owed Boolean slot | `refuses a direct quantifier passed to a partially applied Verdict claim` | `20260904T195124Z-76928` |
| 16 `65292bc31` | Nested-`let` witness boundary not sealed against outer same-spelled witnesses | `keeps an outer witness from guarding a shadowed nested population` | `20260904T195208Z-90599` |
| 17 `bd67f0778` | Owed Boolean slot created only for parameterless partial wrappers | `refuses a direct quantifier passed to a curried partial Verdict wrapper` | `20260904T200334Z-43193` |
| 17 `bd67f0778` | Case-guard polarity falls back to positive-only when the result is not a literal | `refuses a direct match guard whose false result is a Boolean alias`; `refuses a bound match guard whose false result is a Boolean alias` | `20260904T200408Z-50550` |
| 24 `d230df573` | Match-case returned quantifiers not sealed before re-entering an outer Boolean | `does not let an outer guard witness a match-bound population` | `20260904T215904Z-75791` |
| 24 `d230df573` | Wrapper-return polarity extraction ignores the `if` condition | `refuses a quantified condition used as a wrapper claim value` | `20260904T215941Z-83437` |
| 24 `d230df573` | Qualified lookup of file-local module wrappers broken | `refuses a quantified argument passed to a qualified local-module wrapper` | `20260904T220149Z-91421` |
| 25 `8c090d393` | Opened-module prefix corrupted on import of local wrapper exports | `refuses a quantified argument passed through an opened local module` | `20260904T221532Z-96093` |
| 25 `8c090d393` | Returned match-pattern bindings not mapped to the scrutinee for wrapper slots | `refuses a quantified argument forwarded through a match wrapper` | `20260904T221610Z-4324` |
| 25 `8c090d393` | Wildcard cases ignored when deriving Boolean match polarity | `refuses a direct quantifier forwarded by a wildcard Boolean match` | `20260904T221501Z-88511` |
| 26 `5b5cba542` | Local modules export only claim wrappers, not quantified helpers | `refuses a quantified helper called through a local module`; `refuses a quantified helper called through an opened local module` | `20260904T222946Z-71923` |
| 26 `5b5cba542` | Immediately invoked function body not traversed on the direct-quantifier path | `refuses a direct quantifier returned by an immediately invoked function` | `20260904T223017Z-79747` |
| 26 `5b5cba542` | Immediately invoked function body not traversed on the named-dependency path | `refuses a quantified binding returned by an immediately invoked function` | `20260904T223101Z-87728` |
| 26 `5b5cba542` | Quantifier-function alias lookup broken | `refuses a direct quantifier called through a function alias` (the inverted near-miss stays accepted) | `20260904T223205Z-12199` |
| 27 `1e14b1368` | Boolean-match result not applied to the scrutinee before deriving wrapper slots | `refuses a quantified argument forwarded by a Boolean match wrapper` | `20260904T224356Z-80717` |
| 27 `1e14b1368` | Callback bodies not traversed during wrapper claim discovery | `refuses a quantified argument claimed inside a callback` | `20260904T224435Z-88688` |
| 27 `1e14b1368` | Callback parameter shadowing done by filtering instead of lexical tombstones | `does not connect a callback-shadowed parameter to its wrapper` | `20260904T224511Z-96391` |

### The deferred prototype

| Round | Prototype | What it showed | Run |
|---|---|---|---|
| 25 `8c090d393` | Native `Verdict.*` calls scanned for direct quantifiers (not merged) | Caught the proposed fixture, and also 65 clean-tree corpus sites plus three claim-local controls now reporting `Verdict.p` as the helper. Deferred to ahrefs/ocannl#908 as an audited migration, which landed with the gh-ocannl-931 provenance layer: the corpus sites were migrated to the `p_*` combinators or exempted by claim label, one decision per site, and a direct quantifier reaching a native claim is named by the claim's label. | `20260904T221248Z-50429` |

## The provenance layer (gh-ocannl-931) and its precision controls (gh-ocannl-908)

`test/support/verdict_provenance.ml` replaced the ratchet's separate walkers with one
scope-and-polarity model, so most of the mechanisms above are now one rule each of that model
rather than a path of their own. The controls this round added pin the model's new behaviour; the
mutation for each was made in the provenance module and run through the focused alias like the
rounds above (runs of 2026-09-10, on the same box; the corpus was clean before each run, and each
run's log ends with exactly the controls the row names reporting `false`).

| Mechanism | Mutation applied to the provenance layer | Control(s) that failed under the mutation | Run |
|---|---|---|---|
| Witnesses swap polarity with the value, so a guarded conjunction negated into a binding keeps its population witnessed when read back through `not` (gh-ocannl-908 item 1); coverage is decided where witness and source meet, so a negation has nothing to undo | `negate` drops the swapped views' witnesses -- which is the single-negation guard of a negated is_empty too, so this mutation fails every guarded control, `accepts a guarded quantifier assigned through a double negation` among them, and 105 corpus sites (`refuses a double negation without the non-empty witness` and `refuses a double negation guarded over a different population` stay refused) | `20260910T101641Z-78070` |
| A conditional whose alternatives all return one Boolean is that constant, through aliases and nesting (item 2) | Constant agreement across alternatives not folded | `does not attribute a condition whose branches return the same Boolean alias`; `does not attribute a condition whose branches agree through a nested condition`; the round-18 same-literal control; and the four matrix rows whose shadowed case is a constant conditional (`refuses a condition with one constant branch and one the reader cannot prove` stays refused) | `20260910T101648Z-83242` |
| A condition steers between values and is the value only where a branch returns a constant | (design rule, exercised on every run) | `does not attribute a condition steering between two unproven branches`; `accepts a witness from a condition selecting the claimed branch` | -- |
| Function parameters are bindings in the one environment, so a wrapper body's claim scanning sees the parameter and not the outer binding it shadows, while an optional default is walked before its parameter is bound (item 3) | (structural in the model: there is no second environment to leave unshadowed; exercised on every run) | `accepts a constant argument through a parameter shadowing an outer quantified binding`; `still refuses the outer quantified binding a wrapper closes over`; `evaluates a wrapper's optional default before its parameter shadows the name` | -- |
| A destructured parameter receives the component of the actual argument its name was bound to (item 4) | `projected_arguments` hands every name the whole actual | `accepts a quantified sibling ignored by a destructured wrapper parameter`; `accepts a quantified field ignored by a record wrapper parameter`; the destructured-parameter matrix row (`refuses the claimed component of a destructured wrapper parameter`, `refuses the claimed field of a record wrapper parameter` and `conservatively inspects a wrapper argument its pattern cannot align` stay refused) | `20260910T101655Z-88455` |
| Native claims are closures like local wrappers, so a quantifier written directly in `Verdict.p`'s argument is found and named by the label (item 5) | Claims fired by a native closure not emitted | `refuses a quantifier written directly in a native claim`; `refuses a quantifier written directly in a computed-label native claim`; `refuses a quantifier piped into a native claim`; `refuses a quantifier written directly in an opened native claim`; `names a native claim's non-literal label by its expression`; `the shipping ratchet process refuses a quantifier written directly in a native claim`; every matrix row (each fires through a native claim), the wrapper-call shadowed-quantified controls, and the label-keyed exemptions reported stale (`accepts a guarded quantifier written directly in a native claim` and `accepts a negated quantifier written directly in a native claim` stay accepted) | `20260910T101701Z-93611` |
| An open of List or Array, a module alias of either, and `List.(…)` bring the quantifier functions into scope by name (item 6) | `quantifier_exports` exports nothing | `refuses a quantifier reached through an open of List`; `refuses a negated exists reached through an open of Array`; `refuses a quantifier reached through a module alias`; `refuses a quantifier reached through a local open`; `refuses a quantifier reached through a let-open of Array`; and every matrix row, through its opened, aliased and local-open columns (`accepts an inverted quantifier reached through an open of List`, `does not resolve an unqualified for_all with no open in scope` and `keeps a local open of List inside its scope` stay accepted) | `20260910T101708Z-98774` |
| An unknown forwarded option (`?label:e` with `e` neither `Some` nor `None`) is both `e`'s payload and the default, and a later `None` leaves the default (staging#681 round 1, a finding the control rebuts: the path was already so) | `Unknown` counted among the supplied labels, dropping the tagged default | `keeps a wrapper's default alive through an unknown forwarded option` | `20260910T105029Z-41307` |
| A quantifier function is a value only once every population and, but for is_empty, its predicate have arrived; until then it stays a closure carrying what it received (staging#681 round 1) | A quantifier completes on its first positional argument | `refuses a quantifier completed by a later predicate argument`; `refuses a for_all2_exn completed one population at a time` (`does not treat a partially applied quantifier as a Boolean` stays accepted) | `20260910T105036Z-46539` |
| A projection out of an aggregate -- a record field, `fst`/`snd` -- conservatively carries the whole aggregate's sources, as a destructuring of a bound aggregate does (staging#681 round 1) | `Pexp_field` left to the fallback, which reads the record only for the claims it fires | `refuses a quantified field read from a record binding`; `conservatively refuses a sibling field read from a quantified record binding`; the record-field matrix row (`refuses a quantified component read through fst` covers the tuple projections) | `20260910T105042Z-53672` |
| The claim functions live at the top of `Verdict` as well as in `Verdict.Claims`, so an open or a module alias of `Verdict` itself brings them into scope (staging#681 round 2) | Only the `Verdict.Claims` path exports the native claims | `refuses a quantifier written directly in a claim opened from Verdict`; `refuses a quantifier written directly in a claim through a module alias of Verdict` | `20260910T110848Z-84200` |
| A length compared unequal to zero witnesses the population (round 2) | Inequality with zero not read as a witness | `accepts a length inequality with zero as the non-empty witness` (`refuses a length inequality with a positive literal as a witness` stays refused) | `20260910T110854Z-89392` |
| An alternative the value avoided vouches only for the alternatives after it: a later case's guard is never evaluated once an earlier case was taken (round 2) | Avoided alternatives pooled regardless of order | `does not let a later case's guard witness an earlier case's quantifier` (`accepts a witness from an earlier avoided case` stays accepted) | `20260910T110901Z-94684` |
| A format-taking claim whose format is not a literal stays a closure across partial applications, claiming each application's last positional argument (round 2) | The loose closure fires once and returns nothing | `refuses a quantifier reaching a dynamically formatted claim through a partial application` | `20260910T110907Z-99855` |
| A condition selecting a branch that returns a parameter defers the decision -- a `Steering` source -- until the actual argument is known: the constant the branch selects makes the condition the value, the other constant discards it, a parameter defers again (round 2) | Steering sources not created for parameter-valued branches | `refuses a quantified condition selecting constant wrapper arguments`; `defers a quantified condition through a wrapper that forwards its arguments` (`accepts a quantified condition selecting inverted constant wrapper arguments` stays accepted) | `20260910T110913Z-5708` |
| A constructor's payload carries its provenance -- [Ok b], a polymorphic variant -- for the match that reads it out, and a constructor pattern aligns exactly against the same constructor (staging#681 round 3) | Payloads other than `Some` discarded | `refuses a quantifier carried in a constructor payload and matched out` (`accepts a negated quantifier carried in a constructor payload` and `reads a constructor pattern's payload exactly against a matching constructor` stay accepted) | `20260910T121157Z-42194` |
| A builtin -- `not`, `fst`/`snd`, `&&`/`\|\|`, the comparisons, `Fn.id` -- is read as itself only where nothing in scope has rebound its name (round 3) | Builtin rewrites applied before the environment is consulted | `does not read a locally bound not as the Boolean primitive`; `does not read a locally bound fst as a projection` | `20260910T121204Z-47425` |
| A formal's population is substituted only from a component the pattern aligned exactly; a bound aggregate hands every formal the whole argument, which names no one formal's population (round 3) | Population substitution derived from inexact parts too | `does not let a bound aggregate's witness cover a sibling formal` (`accepts a literal tuple argument whose witness and quantifier share the actual` stays accepted) | `20260910T121210Z-52593` |
| A function selected by control flow -- a native claim chosen by an `if`, a wrapper chosen by a match -- is every function it could be, and applying it applies each (round 3) | Alternatives' closures dropped | `refuses a quantifier passed to a native claim selected by control flow`; `refuses a quantifier passed to a wrapper selected by a match` | `20260910T121216Z-57773` |
| A polymorphic variant's payload carries its provenance and a variant pattern aligns exactly against the same tag, as ordinary constructors do (staging#681 round 4) | Variant payloads left to the fallback | `refuses a quantifier carried in a polymorphic variant payload and matched out` (`reads a variant pattern's payload exactly against a matching tag` stays accepted) | `20260910T123138Z-96539` |
| The pipeline and application operators are rewritten to plain application only where nothing in scope has rebound them (round 4) | Rewrite applied regardless of a local binding | `does not read a locally bound pipeline operator as the builtin` | `20260910T123145Z-2339` |
| A recursive group's own members are in scope, pending, while each round walks them, so a forward reference resolves on demand in the first round and the second round is for a binding on a cycle to see its partners resolved -- two rounds, where the cap alone had propagated one link per round (round 4) | The round's own bindings left out of their environment | `refuses a quantifier reached through a three-sibling recursive chain` (`refuses a quantifier reached around a recursive cycle` stays refused) | `20260910T123151Z-7602` |
| A guarded Boolean case is still selected by the scrutinee: a case is reachable on the values its pattern admits that no earlier unguarded case took, and one reachable on a single value is selected by the scrutinee at that polarity whatever its guard adds (staging#681 round 5) | Guarded cases skipped when deriving the scrutinee's selection | `refuses a direct quantifier selected by a guarded Boolean case` (`accepts a direct quantifier inverted by a guarded Boolean case` stays accepted) | `20260910T125004Z-85016` |
| A population key is the expression's text plus the scope of every name it mentions, behind a separator no printed source contains, so a filtered view under a rebound predicate is another population and a parameter mark is read from the scopes, never from the text (round 5) | Only the source collection's scope in a filtered view's key | `refuses a filtered population whose predicate was rebound after the witness` (`accepts a filtered population witnessed under the same predicate binding` and `does not mistake a parameter mark spelled inside a filter predicate` stay as they are) | `20260910T125012Z-90207` |
| A quantifier function that captured a population from a parameter has it substituted when the closure is returned, so its later completion ranges over the actual (round 5) | Quantifier partials left unsubstituted | `refuses a quantifier completed after its population passed through a helper` | `20260910T125019Z-95434` |
| A function selected by control flow keeps every alternative, however many (staging#681 round 6; the bound of round 3 is gone -- the cost it guarded against was the recursive group's rounds, capped since) | Alternatives beyond the fourth dropped | `refuses a quantifier passed to the fifth of five alternative claim functions` | `20260910T131841Z-20969` |
| A `length` is a witness only where nothing in scope has rebound its module (round 6) | The length call read without the environment | `does not read a locally bound List.length as a witness` | `20260910T131747Z-54494` |
| A necessary parameter -- the value's own slot, a conjunct -- brings its actual argument's witnesses to the value; one that is only an alternative brings nothing (round 6) | Witnesses inherited from no parameter | `accepts a witness passed to a wrapper as a conjunct of its claim` (`refuses a witness passed to a wrapper as an alternative of its claim` stays refused) | `20260910T131753Z-60134` |
| An application of a parameter is deferred, its arguments walked where they are written, until a call supplies a function for the parameter, which is then applied to them (round 6) | Deferred calls never made | `refuses a quantifier claimed through a claim function passed as an argument`; `refuses a quantifier claimed through a wrapper passed as an argument` | `20260910T131759Z-65307` |
| A `Stdlib.List`/`Stdlib.Array` quantifier takes its predicate first and positionally, and its pairwise form is `for_all2` (round 6) | Stdlib read with Base's argument order | `refuses a quantifier spelled in Stdlib's argument order` (`accepts a negated quantifier spelled in Stdlib's argument order` stays accepted) | `20260910T131806Z-71069` |
| A recursive module's exports enter the environment like an ordinary module's (round 6) | Recursive module exports discarded | `refuses a quantifier passed to a recursive module's claim wrapper` | `20260910T131813Z-76633` |
| A deferred call's result stands in the body as a placeholder that the result replaces once the call is made, so a wrapper applying a parameter for its value returns that value (staging#681 round 7) | The deferred call's result discarded | `refuses a quantifier returned through a function parameter applied for its result` (`accepts a negated quantifier returned through a function parameter applied for its result` stays accepted) | `20260910T133815Z-33184` |
| A predicate's own sources, its parameters sealed, join the quantifier it decides, at each polarity: an element satisfying the predicate vacuously decides the quantifier as an empty population would (round 7) | Predicate sources discarded | `refuses a vacuous quantifier inside the predicate deciding its quantifier` (`accepts a guarded quantifier inside the predicate deciding its quantifier` stays accepted) | `20260910T133821Z-38390` |
| A let operator binds its pattern to the producer's provenance, conservatively as an identity operator would (round 7) | `Pexp_letop` left to the fallback | `refuses a quantifier bound by a let operator` (`accepts a negated quantifier bound by a let operator` stays accepted) | `20260910T133828Z-43682` |
| An alias or open of a `Stdlib` collection module exports its quantifiers under `Stdlib`'s calling convention (staging#681 round 8) | Exports built under Base's convention regardless | `refuses a quantifier spelled in Stdlib's argument order through a module alias` | `20260910T135708Z-93058` |
| A recursive module group is scanned twice, the second time with the first round's exports in scope, so an earlier module resolves a later sibling (round 8) | One round | `refuses a quantifier passed through an earlier recursive module calling a later one` | `20260910T135715Z-98261` |
| A repeatable population expression -- a record field, a qualified value -- is a population by its text and the scope of every name it mentions, as a filtered view is (round 8) | Fields and qualified values given no identity | `accepts a witness over a record field guarding the same field's quantifier`; `accepts a witness over a qualified population guarding its quantifier` (`refuses a witness over one record field against another's quantifier` stays refused) | `20260910T135723Z-4107` |
| A function handed to something the reader does not model fires its claims with its parameters sealed, so a quantifier over a callback's own population is refused (round 8) | Callback closures discarded at unmodelled applications | `refuses a quantifier claimed inside a callback over the callback's own population` (`accepts a guarded quantifier claimed inside a callback over its own population` stays accepted, as does the round-27 control of a callback parameter that shadows its wrapper's) | `20260910T135730Z-9349` |
| An avoided alternative vouches through its steering only where the steering alone decided it -- an `if` branch, an irrefutable case, a Boolean case -- and as the negation of the steering as a whole, one condition of several (round 8) | Every avoided case's guard read as false, each condition separately | `does not let a refutable case's guard witness a later case` (`accepts an irrefutable case's guard as a witness for a later case` stays accepted) | `20260910T135738Z-14602` |
| A predicate selected by control flow contributes every function it could be (round 8) | Only a single-function predicate read | `refuses a vacuous quantifier inside a predicate selected by control flow` | `20260910T135746Z-19835` |
| A predicate's own claims -- over its element parameter -- fire as a released callback's do (staging#681 round 9) | Predicate closures' claims dropped | `refuses a claim fired inside a predicate over its own population` (`accepts a guarded claim fired inside a predicate over its own population` stays accepted) | `20260910T141528Z-9022` |
| A qualified name in a population key carries the scope of the binding it resolves to, so a module rebound between a witness and a quantifier tells the two populations apart (round 9) | Only unqualified names scoped | `refuses a qualified population whose module was rebound after the witness` | `20260910T141536Z-14305` |
| A functor exports its body, its parameter unresolved, and an application of it exports what the functor does (round 9) | Functor forms export nothing | `refuses a quantifier passed to a wrapper exported by an applied functor` | `20260910T141544Z-19544` |
| A file-local module named like a known one shadows it for opens and aliases (round 9) | Known-module exports before local ones | `resolves an opened local module that shadows List to its own members` | `20260910T141628Z-40484` |
| `phys_equal` and `==` select the other operand against a Boolean constant as `=` does (round 9) | Physical equality unrecognized | `refuses a quantifier compared with true through phys_equal` (`accepts a quantifier compared with false through phys_equal` stays accepted) | `20260910T141557Z-29952` |
| `not` as a value -- aliased, passed along -- is the closure that negates its argument (round 9) | `not` resolved to nothing as a value | `refuses a negated exists through an alias of not` (`accepts a negated for_all through an alias of not` stays accepted) | `20260910T141605Z-35176` |
| A file-local functor keeps its body, and an application scans that body with the argument's exports bound to the parameter (staging#681 round 10) | The argument's exports discarded, the parameter unresolved | `refuses a quantifier passed through a functor parameter's claim` | `20260910T144004Z-65349` |
| A parameter that may also be a callable -- an optional parameter's default -- is both deferred and applied, and the value is either result (round 10) | Only the default applied | `refuses a quantifier passed to a supplied callable optional parameter` (`does not fire a callable optional parameter's inert default` stays accepted) | `20260910T143941Z-60060` |
| A projection out of an aggregate may be any callable component, so a record of claim functions keeps them (round 10) | Aggregates drop every closure | `refuses a quantifier passed to a claim function stored in a record field` | `20260910T143804Z-33374` |
| `for_alli` and `existsi` are the indexed spellings of `for_all` and `exists` (round 10) | Indexed forms unregistered | `refuses a vacuous indexed quantifier` (`accepts a positive indexed exists` stays accepted) | `20260910T143811Z-38602` |
| A recursive module group is scanned once per module, so a chain of any length resolves (round 10) | Two rounds | `refuses a quantifier passed through a three-module recursive chain` | `20260910T143817Z-43839` |
| A let operator defined in the file is applied as the syntax desugars it, continuation included; one from elsewhere still binds its pattern as an identity would (round 10) | Every operator read as an identity | `refuses a quantifier claimed by a let operator's own definition`; the round-7 let-operator controls now name the operator (`conservatively binds a let operator defined elsewhere as an identity` stays as it is) | `20260910T143824Z-49080` |
| An avoided alternative vouches for every later alternative where its steering alone decided it, and only for the alternatives repeating its pattern where a later case repeats it (staging#681 round 11) | A repeated pattern's guard read as decisive for every later case | `does not let a repeated pattern's guard witness a differently matched case` (`accepts a repeated pattern's guard as a witness for the case that repeats it` stays accepted) | 20260910T150114Z-21575 |
| A functor bound by a local module binding is registered for its scope as a structure-level one is (round 11) | Expression-level functors unregistered | `refuses a quantifier passed through a functor parameter's claim inside an expression` | 20260910T150120Z-26832 |
| Two Booleans compared are equal when both are true or both false, so each operand's polarities reach the value (round 11) | A comparison of two non-constant operands read as nothing | `refuses two quantifiers compared for equality` (`accepts two quantifiers compared for equality under a witness` stays accepted) | 20260910T150127Z-32061 |
| A functor is a binding of the environment, so a module prefix, an alias or an open qualifies its name as it does a value's, and an application by any path that reaches it scans the body (round 12) | Applications looked up by the functor's bare name | `refuses a quantifier through a functor applied by its qualified path` (`accepts a guarded quantifier through a functor applied by its qualified path` stays accepted) | 20260910T152217Z-68501 |
| A for loop's variable is a binder of its own, so a population mentioning it is not an outer namesake's (round 12) | The loop body walked with the outer scope | `binds a for loop's variable apart from an outer namesake` (`accepts a for loop body's quantifier witnessed on the loop's own variable` stays accepted) | 20260910T152225Z-79460 |
| A field some assignment in the file writes is read afresh at each occurrence, so a witness taken on one reading covers no other (round 12) | Assigned fields read as stable populations | `refuses a witness on a field the file assigns` (`accepts a witness on a field nothing in the file assigns` stays accepted) | 20260910T152233Z-86035 |
| A helper's population parameters are substituted by the actual arguments, so a caller's witness covers the helper's quantifier over the same actual and a helper's own witness covers the caller's quantifier | Population substitution at application disabled | `accepts an outer guard forwarded to a helper call over the same actual`; `accepts a witness a helper establishes over the same actual` (`refuses a helper applied to an expression that is not a population` and `refuses a witness a helper establishes over a different actual` stay refused) | `20260910T101714Z-4598` |

## Mutation runs recorded only in the PR thread

These rounds report the mutation in their inline review reply on staging PR #633 but retain no run
id. The control names are the ones the round added; re-running the mutation is the way to
re-establish them.

| Round | Mutation reported | Control(s) |
|---|---|---|
| 1 `ae1b06a51` | Explicit true/false comparison polarity disabled | `refuses a fully applied quantifier compared with true`; `accepts a fully applied quantifier compared with false` |
| 1 `ae1b06a51` | Lexical environment for `let` bindings nested inside a claim argument removed | `refuses a binding nested directly inside a claim argument` (guarded and negated neighbours stay accepted) |
| 2 `ec34361be` | Direct `Bool.equal` dispatch removed | `refuses a direct Bool.equal true around a fully applied quantifier`; `accepts a direct Bool.equal false around a fully applied quantifier` |
| 2 `ec34361be` | Intermediate dependencies collected without polarity; inherited guards not propagated | `accepts a negated intermediate binding`; `accepts a guarded intermediate binding` |
| 2 `ec34361be` | Literal tuple/record pattern mapping to producers disabled | `refuses a quantified component of a destructured tuple binding`; `conservatively refuses a quantified component of a record binding` |
| 3 `dca4325db` | Inherited guards forwarded across helper calls (superseded: the provenance layer of gh-ocannl-931 substitutes a helper's population parameters by the actual arguments, so the same-actual guard is now accepted, by the control the gh-ocannl-931 table lists under population substitution, while the mismatched actual stays refused; the mutation for the substitution is in the gh-ocannl-931 table below) | `refuses a mismatched actual hidden by equal formal names` |
| 4 `dcf717100` | Inherited guard identity forwarded into a nested `let` | `refuses a shadowed guard identity across a nested alias` |
| 4 `dcf717100` | Pipeline-position `not`/`Bool.not` not recognised | `accepts a piped negated intermediate binding`; `accepts a directly quantified value piped through not` |
| 4 `dcf717100` | Negative dependency edges dropped | `refuses a negated bound exists` (`accepts a positive bound exists` stays accepted) |
| 4 `dcf717100` | Signed local returns removed, in each direction | `accepts a helper that negates a quantified local binding`; `refuses a double negation around a quantified local binding` |
| 18 `eb72b88a0` | Constant Boolean alias resolution for `if` polarity disabled | `refuses a direct if condition whose false outcome is a Boolean alias`; `refuses a bound if condition whose false outcome is a Boolean alias` (`does not attribute a condition whose branches return the same literal` stays accepted) |
| 18 `eb72b88a0` | Tail-position setup unwrapping (let/sequence/local open/constraint/coercion) disabled | `refuses a direct quantifier passed through a wrapper with tail setup`; `refuses a returned quantifier behind a local open` |
| 18 `eb72b88a0` | Polarity flip through `not` applied with `@@` removed | `refuses a negated exists written with the application operator` |
| 18 `eb72b88a0` | Direct wrapper quantifiers keyed by the wrapper definition offset | the "reused wrapper call" shadowed-quantified controls (`run_shadowed_quantified_controls`) |
| 19 `5a04464da` | Scoped alias map dropped from wrapper tail traversal | `refuses a direct quantifier passed through a wrapper setup alias` (`does not connect a wrapper parameter hidden by a setup constant` stays accepted) |
| 20 `539804bc7` | Constructor-match polarity without constant-alias resolution | `refuses a bound exists inverted by aliased Boolean match outcomes`; `refuses a direct exists inverted by aliased Boolean match outcomes` |
| 20 `539804bc7` | Boolean comparison without constant-alias resolution | `refuses a direct exists compared with a false Boolean alias`; `refuses a bound exists compared with a false Boolean alias` |
| 21 `16839405f` | Unsupplied claim slots not forwarded through a partially applied local wrapper | `refuses a direct quantifier passed to a partially applied local wrapper` |
| 22 `b9cdffab2` | Direct wrapper quantifiers keyed by the call offset instead of the argument offset | the "call slots" shadowed-quantified controls (`run_shadowed_quantified_controls`) |
| 23 `5e92676b0` | Local-module/local-exception setup not recursed into for returned quantifiers | `refuses a returned quantifier behind local module setup` |

## Confirmation runs

Green runs cited beside the mutations, on the rebased head of the round: the focused ratchet alias,
then `@test/operations/scans`, then `@check`.

| Round | Ratchet (and co-migrated aliases) | Scans | `@check` |
|---|---|---|---|
| 6 | `20260904T171421Z-23314` (with `launch_predicate_parity`, `config_usage_scan`, `dead_export_scan_cases`, `env_var_deps`) | | |
| 13 | `20260904T185518Z-88373` (with `test_random_histograms`, `threefry4x32_demo`) | `20260904T185630Z-26420` | `20260904T185651Z-35075` |
| 14 | `20260904T191034Z-91792` | `20260904T191059Z-98768` | `20260904T191118Z-6656` |
| 15 | `20260904T193638Z-84803` (with `autotune_arm_containment`, `test_random_histograms`, `threefry4x32_demo`) | `20260904T193649Z-91822` | `20260904T193704Z-8077` |
| 16 | `20260904T195243Z-886` | `20260904T195304Z-9381` | `20260904T195321Z-18572` |
| 17 | `20260904T200448Z-57923` | `20260904T200503Z-65115` | `20260904T200518Z-72328` |

## The other controls, exercised on every run

Every remaining label in `quantified_helper_controls`, grouped by the commit that added it: the
accepting neighbours of the mutation rows above (the near-miss that must stay accepted while its
refusal twin fails), the refusals whose review reply reported the fix without a separate mutation,
and the controls that predate PR #633. None has a one-off mutation run behind it; each is
exercised by every `dune build @test/operations/runtest-verdict_ratchet`. A round number is a
*Review fixes round N* commit of PR #633; a bare id is an earlier commit.

| Introduced by | Controls |
|---|---|
| `b0f17a019` (Ratchet helper-wrapped quantified claims) | `refuses an unguarded for_all2_exn helper behind a local Verdict alias`; `refuses a sibling for_all helper through an intermediate result binding`; `refuses an is_empty helper whose claim can pass on an empty source`; `refuses a negated exists helper with the same empty-population hole`; `accepts the explicit non-empty guard installed by the parity sweep`; `does not let a guard on somebody else's population answer for the helper`; `accepts a positive literal length as the non-empty witness`; `accepts a negated for_all2_exn discrimination helper`; `accepts a positive exists helper, which is false on an empty population`; `ignores a quantified helper that reaches no Verdict claim` |
| `4598a029b` (Close quantified helper analysis gaps) | `refuses a helper that returns a fully applied quantified local binding`; `refuses a quantifier written in pipeline style`; `keeps helper resolution inside its lexical scope`; `refuses a reversed length upper bound masquerading as a witness`; `preserves positive polarity through comparison with false` |
| `b9775c3ce` (Add the open-oriented Verdict.Claims surface (gh-ocannl-815)) | `refuses an unguarded helper behind an open of Verdict.Claims`; `keeps an open of Verdict.Claims inside its local scope` |
| `7c4e8a826` (verdict_ratchet: close bound-value and site identity holes) | `refuses a fully applied quantifier bound before the claim`; `accepts a fully applied quantified binding with a non-empty witness`; `accepts a negated fully applied quantified binding` |
| 1 `ae1b06a51` (preserve claim polarity and nested scope) | `accepts a guarded binding nested directly inside a claim argument`; `accepts a negated binding nested directly inside a claim argument` |
| 2 `ec34361be` (retain binding semantics through indirection) | `refuses a positive intermediate binding` |
| 5 `b9d4f58ac` (close remaining binding scope gaps) | `still resolves a non-shadowed quantified binding returned by a function` |
| 6 `5eb4dceff` (preserve returned population identity) | `accepts a quantifier guarded by the same filtered population` |
| 7 `d5c432535` (trace returned control-flow dependencies) | `accepts an inverted bound quantifier returned through an if condition` |
| 8 `59a228a52` (scope match and optional bindings) | `accepts an inverted bound quantifier returned through a match guard`; `preserves polarity through an optional default` |
| 9 `df1232140` (make optional defaults call-aware) | `accepts an inverted direct quantifier returned through an if condition` |
| 10 `c34125adf` (cover forwarding and function cases) | `accepts an inverted direct quantifier returned through a match guard`; `does not use an optional default when a forwarded argument is definitely Some`; `accepts a guarded quantified helper written with function-case syntax` |
| 12 `4a92d6d4f` (trace Boolean constructor matches) | `accepts a direct quantifier inverted by a Boolean constructor match` |
| 13 `816675a71` (trace Verdict wrapper arguments) | `accepts a guarded direct quantifier passed through a Verdict wrapper`; `accepts a negated direct quantifier passed through a Verdict wrapper` |
| 14 `9c25abea2` (map claim wrapper formals) | `accepts a positive exists passed through a labeled Verdict wrapper parameter`; `accepts an inverted direct quantifier returned through a try-case guard` |
| 15 `7d98daa1f` (retain remaining claim dependencies) | `does not use a Verdict wrapper default when its argument is supplied` |
| 16 `65292bc31` (close forwarded and scoped claim gaps) | `accepts a nested quantified population with its own witness` |
| 19 `5a04464da` (retain local and wrapper aliases) | `refuses a direct if condition whose local false outcome is a Boolean alias` |
| 20 `539804bc7` (complete wrapper and Boolean alias coverage) | `refuses a direct quantifier passed to a formatted partial Verdict wrapper`; `refuses every quantified argument passed through a sequential wrapper` |
| 21 `16839405f` (follow wrapper branches and partials) | `refuses a quantified argument claimed inside wrapper control flow`; `refuses an aliased quantified condition in a protected try body` |
| 22 `b9cdffab2` (expose nested wrapper claims) | `refuses a quantified argument claimed inside an eager wrapper call`; `refuses a quantified argument claimed under a local Verdict open` |
| 23 `5e92676b0` (trace function cases and local setup) | `uses a Verdict wrapper default preserved through partial optional None`; `refuses a quantified argument claimed by a function-case wrapper` |
| 24 `d230df573` (isolate scopes and export local wrappers) | `accepts an inverted quantified condition used as a wrapper claim value` |
| 25 `8c090d393` (trace opened and matched wrappers) | `accepts a direct quantifier inverted by a wildcard Boolean match` |
| 26 `5b5cba542` (retain callable quantifier origins) | `accepts a negated quantifier returned by an immediately invoked function`; `accepts a negated quantifier called through a function alias` |
| 27 `1e14b1368` (trace match and callback claims) | `accepts a quantified argument inverted by a Boolean match wrapper` |

## The `run_*_control` families

These predate PR #633 and are exercised on every run rather than by a one-off mutation; every
label they print is listed so the inventory the ratchet checks is complete.

- `run_refusal_controls` (`--quantified-helper-refusal-control`,
  `--direct-quantifier-refusal-control`): the ratchet re-executes itself on a synthetic offending
  fixture and checks the exact refusal diagnostic and exit status -- one child per diagnostic, the
  bound-helper one introduced by `cf1874075` (bind refusal markers to exercised controls) and the
  direct-quantifier one with gh-ocannl-908. Labels:
  `the shipping ratchet process refuses the planted helper fixture` (listed here; its twin is in
  the gh-ocannl-908 table above).
- `run_stale_quantified_control`: an exemption whose key no longer matches a live claim is refused.
  Introduced by `ad983d863`. Label: `refuses a stale quantified-helper exemption`.
- `run_shadowed_quantified_controls`: an exempted quantified helper key must name exactly one
  definition, including two definitions on one physical line, one call site, or one call slot.
  Introduced by `ad983d863`; the wrapper call-site and call-slot members by rounds 18 and 22 above.
  Labels, a resolution claim and a refusal claim per fixture:
  `a shadowed helper name resolves to two definitions, not one`;
  `refuses an exemption key that names both shadowed definitions`;
  `a same-line shadowed helper name resolves to two definitions, not one`;
  `refuses an exemption key that names both same-line shadowed definitions`;
  `a reused wrapper call helper name resolves to two call sites, not one`;
  `refuses an exemption key that names both reused wrapper call call sites`;
  `a multi-slot wrapper call helper name resolves to two call slots, not one`;
  `refuses an exemption key that names both multi-slot wrapper call call slots`.
- `run_colliding_site_controls`: literal-label and computed-label exemption keys that resolve to
  two sites, on separate lines or twice on one line, are refused. Introduced by `7c4e8a826`
  (gh-ocannl-891 offset-based identities). Labels, the same pair per fixture:
  `a repeated literal-label exemption key resolves to two source sites, not one`;
  `refuses an exemption key that names both repeated literal-label source sites`;
  `a same-line repeated literal-label exemption key resolves to two source sites, not one`;
  `refuses an exemption key that names both same-line repeated literal-label source sites`;
  `a repeated computed-label exemption key resolves to two source sites, not one`;
  `refuses an exemption key that names both repeated computed-label source sites`;
  `a same-line repeated computed-label exemption key resolves to two source sites, not one`;
  `refuses an exemption key that names both same-line repeated computed-label source sites`.
- `run_manifest_controls`: this file against every label above, both directions, as the
  conventions state, after holding the labels themselves duplicate-free (two controls under one
  label would be one row here and one golden line, so the second identity would vanish before
  either direction is checked). Labels: `every synthetic control has a row in the mutation-run manifest`;
  `every control phrase in the mutation-run manifest names a live control`;
  `synthetic control labels are pairwise distinct` (mutation: a duplicated label in
  `quantified_helper_controls`, `20260905T010417Z-49456`);
  `every control phrase appears once in the mutation-run manifest` (mutation: one label pasted
  into a second row here, `20260905T011116Z-11226`). Its inventory mutation runs
  misspelled one phrase here and saw both claims report `false` with the missing label and the
  stale phrase named on stderr: a quantified-list row (`value` to `result` in a round-5 row,
  `20260905T004841Z-76830`) and a family label (`20260905T005706Z-70118`).

## The syntax coverage matrix

The hand-written controls each pin one shape a review round found. What none of them can show is
the cross-product nobody wrote, so the ratchet also generates one (gh-ocannl-931): every value form
below, under each quantifier kind (`for_all`, `for_all2_exn`, `is_empty`, negated `exists`) and each
spelling of the quantifier's function (qualified, through a structure-level `open`, through a
module alias, through a local open), in four cases -- the refusal (the quantifier reaching the
claim in its vacuous polarity, which must be refused), the inverted spelling (accepted), the guarded
spelling (accepted), and the shadowed spelling (accepted: a constant intercepts the value where the
form binds a name, or an ignored sibling receives it). The grid prints in the golden, a cell
reading its case letter where the verdict is as the case requires and `!` otherwise, and each row
is one claim, labelled by its value form. The families are the data table `matrix_families` in the
ratchet; adding a form there adds its row here and its claim to the golden.

| Value form | Claim |
|---|---|
| the argument of a native claim | `a native claim's argument: every syntax matrix cell reads as expected` |
| a structure-level binding | `a structure-level binding: every syntax matrix cell reads as expected` |
| a binding local to the argument | `a binding local to the argument: every syntax matrix cell reads as expected` |
| a helper applied to the population | `a helper applied to the population: every syntax matrix cell reads as expected` |
| a helper written with function-case syntax | `a function-case helper: every syntax matrix cell reads as expected` |
| a wrapper's positional parameter | `a wrapper's positional parameter: every syntax matrix cell reads as expected` |
| a wrapper's labelled parameter | `a wrapper's labelled parameter: every syntax matrix cell reads as expected` |
| a wrapper's optional default | `a wrapper's optional default: every syntax matrix cell reads as expected` |
| a destructured (tuple) wrapper parameter | `a destructured wrapper parameter: every syntax matrix cell reads as expected` |
| a match forwarding its scrutinee through a variable pattern | `a match forwarding its scrutinee: every syntax matrix cell reads as expected` |
| a complementary Boolean constructor match | `a Boolean constructor match: every syntax matrix cell reads as expected` |
| an if condition selecting literal branches | `an if condition: every syntax matrix cell reads as expected` |
| a match guard selecting literal results | `a match guard: every syntax matrix cell reads as expected` |
| a protected try body | `a protected try body: every syntax matrix cell reads as expected` |
| a member of a local module, qualified | `a member of a local module: every syntax matrix cell reads as expected` |
| the same member through a structure-level open | `a member reached through open: every syntax matrix cell reads as expected` |
| the same member through a local open | `a member reached through a local open: every syntax matrix cell reads as expected` |
| a claim fired inside a callback of the wrapper | `a claim inside a callback: every syntax matrix cell reads as expected` |
| an immediately invoked function | `an immediately invoked function: every syntax matrix cell reads as expected` |
| a partially applied native claim | `a partially applied native claim: every syntax matrix cell reads as expected` |
| a pipeline into the claim | `a pipeline into the claim: every syntax matrix cell reads as expected` |
| the tail of a sequence | `a sequence's tail: every syntax matrix cell reads as expected` |
| a tuple component destructured at binding | `a tuple component destructured at binding: every syntax matrix cell reads as expected` |
| a field of a record binding | `a field of a record binding: every syntax matrix cell reads as expected` |
| a comparison with true | `a comparison with true: every syntax matrix cell reads as expected` |

## gh-ocannl-968 mutation runs

All runs used tools/mutation-run.sh on the provenance module and the focused verdict_ratchet alias. Each exited 1 on the listed false claims and restored the source byte-for-byte with cmp. Other listed controls stayed green.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Boolean aliases retain constants and partial arguments | Unshadowed Boolean operator identifiers no longer resolve to closures | Failed: `refuses a quantifier through an aliased Boolean conjunction`, `refuses a quantifier through an aliased Boolean disjunction`, `refuses a quantifier through a partially applied Boolean conjunction`, `refuses a quantifier through a partially applied Boolean disjunction`. Stayed green: `accepts a witnessed quantifier through an aliased Boolean conjunction`, `accepts a shadowed Boolean conjunction alias`, `accepts a witnessed quantifier through an aliased Boolean disjunction`, `accepts a shadowed Boolean disjunction alias`, `accepts an annihilated aliased Boolean conjunction`, `accepts an annihilated aliased Boolean disjunction` | 20260912T202325Z-58660 |
| Curried functors retain each residual expression and captured environment | A nested functor application cannot supply its next parameter | Failed: `refuses a quantifier through a curried functor`. Stayed green: `accepts a witnessed quantifier through a curried functor`, `refuses a quantifier through a partially applied functor`, `accepts a witnessed quantifier through a partially applied functor` | 20260912T202336Z-60784 |
| Deferred calls preserve exact whole-argument population identity | Saved population keys discarded during replay | Failed: `accepts the same population witness through a deferred helper`, `accepts the same population witness through a deferred partial helper`. Stayed green: `refuses a different population witness through a deferred helper`, `refuses a different population witness through a deferred partial helper` | 20260912T202345Z-62925 |
| Boolean ordering uses both operand views after length witnesses | All four Boolean ordering cases disabled | Failed: `refuses a quantifier in Boolean greater or equal ordering`, `refuses a quantifier in Boolean greater ordering`, `refuses a quantifier in Boolean less or equal ordering`, `refuses a quantifier in Boolean less ordering`. Stayed green: `accepts a witnessed quantifier in Boolean greater or equal ordering`, `accepts a witnessed quantifier in Boolean greater ordering`, `accepts a witnessed quantifier in Boolean less or equal ordering`, `accepts a witnessed quantifier in Boolean less ordering` | 20260912T202355Z-65492 |

## staging PR 697 review mutations

All three runs used the same mutation runner and focused alias, exited 1 on the named false claims, and restored the source byte-for-byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Boolean aliases respect known namespaces and lexical open ordering | Restore the pre-review operator resolver | Failed: `does not assume a qualified external operator is Boolean`, `does not assume an opened external operator is Boolean`, `does not assume operators from an aliased external module are Boolean`, `does not retain an earlier Boolean operator binding across an unknown open`, `reopening standard operators shadows an earlier local Boolean operator`. Stayed green: `refuses a quantifier through an explicitly qualified standard Boolean alias`, `refuses a quantifier after reopening standard Boolean operators`, `keeps unknown local opens out of the outer Boolean alias scope`, `keeps unknown nested module opens out of the outer Boolean alias scope`, `resolves a local Boolean operator defined after an unknown open`, `refuses a Boolean quantifier through a known standard module alias` | 20260912T210603Z-3772 |
| Ordering algebra requires known Boolean operands | Remove the Boolean-result checks from all four ordering cases | Failed: `does not use Boolean ordering for tuples carrying a quantifier`, `does not use Boolean ordering for bound tuples carrying a quantifier`, `does not use Boolean ordering for constructor payloads`, `does not use Boolean ordering for record payloads`. Stayed green: `refuses ordering of a bound Boolean quantifier` | 20260912T210619Z-5721 |
| Optional defaults tag captured Boolean operands | Restore top-level-only source tagging | Failed: `accepts a supplied replacement for a partial Boolean default`, `accepts a supplied replacement for a selected partial Boolean default`. Stayed green: `refuses an omitted partial Boolean default` | 20260912T210635Z-7642 |

## staging PR 697 round 2 mutations

Both runs used the mutation runner and focused alias, exited 1 on the named false claims, and restored the source byte-for-byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Direct parameter returns retain Boolean identity through substitution | Keep the parameter's unresolved Boolean metadata | Failed: `refuses Boolean ordering after an identity helper forwards a quantifier`, `refuses Boolean ordering after a deferred call returns a quantifier`. Stayed green: `accepts witnessed Boolean ordering after an identity helper`, `accepts witnessed Boolean ordering after a deferred call`, `keeps a helper constructor result separate from its Boolean argument` | 20260912T212236Z-53990 |
| Boolean literals establish comparison operand type inside helpers | Remove the Boolean constant operand evidence | Failed: `refuses a Boolean literal comparison inside a helper`. Stayed green: `accepts a witnessed Boolean literal comparison inside a helper` | 20260912T212255Z-56040 |

## staging PR 697 round 3 mutations

All three runs used the mutation runner and focused alias, exited 1 on the named false claims, and restored the source byte-for-byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Ordering on unresolved operands uses deferred-call replay | Discard pending ordering results | Failed: `refuses ordering after both helper operands are substituted`, `refuses ordering after a partially applied comparison helper`, `refuses ordering in a nested helper capturing its outer operand`, `refuses a claim inside a helper comparing two parameters`. Stayed green: `accepts witnessed ordering after both helper operands are substituted`, `accepts witnessed ordering after a partially applied comparison helper`, `keeps substituted aggregate ordering outside Boolean algebra`, `accepts witnessed ordering in a nested helper capturing its outer operand` | 20260912T214647Z-27050 |
| Ordering shares lexical operator namespace resolution | Treat every operator namespace as standard | Failed: `does not apply Boolean ordering to a qualified external operator`, `does not apply Boolean ordering after an unknown open`, `does not apply Boolean ordering through an unknown module alias`, `does not retain a local ordering operator across an unknown open`. Stayed green: `restores Boolean ordering after reopening standard operators`, `resolves Boolean ordering through a known standard module alias`, `keeps unknown local opens out of the outer ordering scope`, `reopening standard ordering shadows an earlier local operator` | 20260912T214700Z-29059 |
| Captured direct parameters transfer Boolean constants | Retain the unresolved parameter constant | Failed: `accepts a true annihilator captured through a disjunction helper`, `accepts a false annihilator captured through a conjunction helper`. Stayed green: `refuses a quantifier behind a false operand captured through a disjunction helper`, `refuses a quantifier behind a true operand captured through a conjunction helper` | 20260912T214710Z-31003 |

## staging PR 697 round 4 mutations

Both runs used the mutation runner and focused alias, exited 1 on the named false claims, and restored the source byte-for-byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Optional parameters retain their default until replacement | Discard optional result identity | Failed: `refuses ordering through supplied optional Boolean parameters`, `refuses ordering through an omitted quantified Boolean default`, `refuses ordering through a partially supplied optional helper`. Stayed green: `accepts witnessed ordering through optional Boolean parameters`, `accepts ordering through omitted constant Boolean defaults`, `accepts an omitted Boolean default annihilating ordering`, `accepts an explicit replacement of a quantified ordering default`, `accepts a captured outer default annihilating ordering` | 20260912T220252Z-73975 |
| Direct parameter returns retain callable closures | Keep only the formal closure during substitution | Failed: `refuses a Boolean alias returned through an identity helper`. Stayed green: `accepts a witnessed Boolean alias returned through an identity helper`, `accepts an annihilating Boolean alias returned through an identity helper`, `accepts a local operator returned through an identity helper` | 20260912T220324Z-75990 |

## staging PR 697 round 5 mutations

All four runs used the mutation runner and focused alias, exited 1 on the named false claims, and restored the source byte-for-byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Pending calls follow forwarded parameters into the enclosing closure | Drop surviving calls when the inner helper fires | Failed: `refuses a Boolean combinator forwarded through two helpers`, `refuses an ordering call forwarded with two unresolved operands`, `refuses a different population witness around forwarded ordering`. Stayed green: `accepts a witnessed Boolean combinator forwarded through two helpers`, `accepts witnessed ordering forwarded with two unresolved operands`, `accepts an annihilating Boolean combinator forwarded through two helpers` | 20260912T223328Z-37082 |
| One known Boolean operand establishes standard comparison type | Reject an unknown result category beside a known Boolean | Failed: `refuses a partially applied ordering with a branch-selected first operand`, `refuses ordering of a branch-selected Boolean helper result`, `refuses ordering when only the left operand establishes Boolean type`. Stayed green: `accepts witnessed partial ordering with a branch-selected first operand`, `accepts witnessed ordering of a branch-selected Boolean result`, `keeps branch-selected aggregate ordering outside Boolean algebra` | 20260912T223344Z-38899 |
| Empty local modules preserve namespace shadowing | Omit the empty local-module presence marker | Failed: `does not reopen standard ordering through an empty local Base`, `does not reopen standard Boolean aliases through an empty local Stdlib`. Stayed green: `retains implicit standard ordering after opening an empty local module`, `restores a captured standard namespace after an empty local Base` | 20260912T223353Z-40685 |
| Boolean predicates retain captured operand views | Ignore saved Boolean predicate operands | Failed: `refuses a vacuous operand captured by a Boolean conjunction predicate`, `refuses a vacuous operand captured by a Boolean disjunction predicate`, `refuses a vacuous operand in a selected Boolean predicate`. Stayed green: `accepts a witnessed operand captured by a Boolean conjunction predicate`, `accepts an annihilated operand in a Boolean predicate`, `accepts a witnessed operand in a selected Boolean predicate` | 20260912T223403Z-42475 |

## Bounded higher-order residual contract (gh-ocannl-973)

Functor-valued module arguments and first-class standard Boolean ordering are supported. General module typing and polymorphic structural comparison remain outside the contract. The three named refusal controls deliberately assert conservative refusals, not semantic invalidity; they pin loud boundaries pending corpus demand.

| Mechanism | Controls | Mutation run |
|---|---|---|
| Ordering primitive closure disabled; Failed | `refuses full first-class ordering >` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed full first-class ordering >` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses partial first-class ordering >` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed partial first-class ordering >` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses full first-class ordering >=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed full first-class ordering >=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses partial first-class ordering >=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed partial first-class ordering >=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses full first-class ordering <` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed full first-class ordering <` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses partial first-class ordering <` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed partial first-class ordering <` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses full first-class ordering <=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed full first-class ordering <=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses partial first-class ordering <=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts witnessed partial first-class ordering <=` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts opaque shadowed first-class ordering` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts opaque external first-class ordering` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts opaque unknown-open first-class ordering` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green | `accepts opaque aggregate first-class ordering` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses qualified Stdlib first-class ordering` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses qualified Base first-class ordering` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Failed | `refuses first-class ordering forwarded through a helper` | 20260913T195820Z-36571 |
| Exact functor argument binding discarded; Failed | `refuses named functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Stayed green | `accepts witnessed named functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Failed | `refuses anonymous functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Stayed green | `accepts witnessed anonymous functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Failed | `refuses partial functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Stayed green | `accepts witnessed partial functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Failed | `refuses qualified functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Stayed green | `accepts witnessed qualified functor-valued module argument` | 20260913T195843Z-38769 |
| Exact functor argument binding discarded; Stayed green | `accepts shadowed functor-valued module argument` | 20260913T195843Z-38769 |
| Ordering primitive closure disabled; Stayed green (conservative boundary/control) | `retains named refusal recursive-empty-standard-namespace` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green (conservative boundary/control) | `retains named refusal partial-ordering-optional-default` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green (conservative boundary/control) | `accepts full ordering with an omitted annihilating default` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green (conservative boundary/control) | `retains named refusal supplied-unapplied-callable-default` | 20260913T195820Z-36571 |
| Ordering primitive closure disabled; Stayed green (conservative boundary/control) | `refuses omitted unapplied callable default` | 20260913T195820Z-36571 |

Both mutations exited 1 with exactly the failed controls listed above; each runner confirmed byte-identical restoration with cmp. The baseline run 20260913T195809Z-34949 and restored run 20260913T195852Z-40468 exited 0. Runs used tools/mutation-run.sh on macOS at source revision 12311e04d, with a 300-second cap. The named conservative boundaries also stayed green in the functor mutation.

## gh-ocannl-997 mutation runs

`Verdict.gated` is read as a native claim, and the dialect-pairing reader
(`Verdict_scan.dialect_census`) refuses a label reported through both `pass_fail` and `skipped`.
Every run used tools/mutation-run.sh on the named module and the focused verdict_ratchet alias,
exited 1 on exactly the listed false claims, and restored the source byte-for-byte with cmp.
The baseline run `20260925T141810Z-58665` exited 0.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| `Verdict.gated` is a native claim by its qualified path, a claim name the one resolver decides (gh-ocannl-1361) | `verdict_callee.ml`: `gated` dropped from the members it resolves | Failed: `refuses an unguarded quantifier handed to Verdict.gated`, every gated-boolean refusal of the gh-ocannl-1361 section, `the readers agree on a claim qualified by Verdict` and the other agreement controls that read a claim, and the claims that the resolver decides every member Verdict.Claims exports and that the line-break reader reads every label form; the opened twin below stays green, the provenance layer's own open of Verdict.Claims carrying `gated` | `20261019T120551Z-62623` |
| `gated` is a native claim through an open of `Verdict.Claims` | `verdict_provenance.ml`: the `gated` entry removed from `claim_kinds` | Failed: `refuses an unguarded quantifier handed to gated through an open of Verdict.Claims`, the qualified twin above, and every agreement control that reads a claim | `20261019T120615Z-89523` |
| A pairing refuses the run | `verdict_scan.ml`: `same_label` answers false | Failed: `refuses a pass_fail claim whose label binding a skip also reports`, `refuses a planted pass_fail and skipped pairing, naming the gated remedy`, and with them the three other refusing pairing controls below | `20260925T141839Z-66269` |
| A name bound to one literal is that literal | `verdict_scan.ml`: the literal-binding lookup never answers | Failed: `resolves a label binding to the literal the other side spells out`, and the first pairing control above, which then reports the name rather than its literal | `20260925T141849Z-67834` |
| `pass_fail_all2` is the PASS/FAIL dialect too | `verdict_scan.ml`: `"pass_fail_all2"` removed from `pass_fail_callees` | Failed: `refuses an opened pass_fail_all2 paired with a bound skip wrapper` | `20260925T141902Z-71852` |
| A computed label is keyed by its printed expression | `verdict_scan.ml`: each computed key made unique to its site | Failed: `refuses a label computed by the same expression on both sides` | `20260925T141912Z-74727` |
| `p` is not the PASS/FAIL dialect | `verdict_scan.ml`: `"p"` added to `pass_fail_callees` | Failed: `accepts a gated claim reported through p on its evaluated side`, and the corpus claim that no label reaches both dialects, since every correctly converted gated leg then reads as a pairing | `20260925T141922Z-77799` |
| A pairing needs one label on both sides | `verdict_scan.ml`: the key comparison dropped from `same_label` | Failed: `accepts pass_fail and skipped on different labels`, `does not pair labels computed by different expressions, the blind spot gated closes` | `20260925T141933Z-80834` |

## gh-ocannl-1291 claim coverage controls

These runs used `tools/mutation-run.sh` with `OCANNL_BACKEND=cc` on macbook-pro against
`@test/operations/runtest-verdict_ratchet`. Each mutant exited 1 and the runner restored the
affected file byte-for-byte. The unmutated baselines exited 0. The same new export on the base
(`20261119T153116Z-42849`) failed the resolver, label, leg, and folded-gate coverage checks.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A new export needs a quantifier classification | `verdict.ml`: add “let p_1291_new = p” inside `Claims` | Failed: “and the quantifier reader classifies each Verdict.Claims member exactly once” and the four existing coverage checks above | `20261119T153741Z-53592` |
| A classification needs a live export | `verdict.ml`: remove the `pf_all2` binding from `Claims` | Failed: “and the quantifier reader classifies each Verdict.Claims member exactly once” and the resolver, label, floor, leg, and folded-gate checks | `20261119T153825Z-71810` |
| The Boolean claim table covers exported forms | `verdict_provenance.ml`: remove `claimf` from `claim_kinds` | Failed: “and the quantifier reader classifies each Verdict.Claims member exactly once” | `20261119T153955Z-4141` |
| Each export has one classification | `verdict_provenance.ml`: duplicate `p_pairwise_distinct` in `claims_without_boolean_argument` | Failed: “and the quantifier reader classifies each Verdict.Claims member exactly once” | `20261119T154034Z-18345` |
| The derived PASS/FAIL family includes paired claims | `verdict_scan.ml`: replace the `pass_fail_` prefix match with an exact match for `pass_fail_close` | Failed: “refuses an opened pass_fail_all2 paired with a bound skip wrapper” | `20261119T154215Z-67018` |
| The live partition check refuses changes to the source census | `verdict_ratchet.ml`: accept every partition | Failed: `refuses an unclassified quantifier form added to Verdict.Claims`, `refuses a quantifier classification for an export removed from Verdict.Claims` | `20261119T155311Z-24849` |
| The derived PASS/FAIL family includes numeric comparison claims | `verdict_scan.ml`: exclude `pass_fail_close` from the derived family | Failed: `refuses pass_fail_close paired with a skip under the same label` | `20261119T155434Z-62734` |

## gh-ocannl-1289 mutation runs

The gate-population reader (`Verdict_scan.gate_census`) refuses a `gated_all`, `gated_alli` or
`gated_exists` claim whose `~when_` gate reads the population the claim quantifies, or a
collection that population is built from. Every run used tools/mutation-run.sh on the named
module and the focused verdict_ratchet alias, on the reader as revised by review round 12 (comments
aside, as merged), and restored the source byte-for-byte with cmp. The baseline run `20261013T182022Z-18563` and the restored run `20261013T183222Z-42661` exited 0.

Every mutated run reported the listed false claims. The runner exited 4 (STOPPED EARLY, by row
count) for all but one, rather than 1. That is the ratchet's shape, not the mutant's: its
trailing `OK:` row and the blank row before it print only when no claim failed, so a failing run
of this test is two rows short of its golden, beside the refusal-manifest marker of each failed
claim; the one that exited 1 printed enough corpus refusal rows to outnumber what was missing. Each
mutated stdout was diffed against the golden after the run: it differed in exactly the listed
claims (true to false), the corpus refusal's own `FAIL:` row where the corpus claim failed, the
two trailing rows, and those markers -- every row before the trailer was reached. The runner now
reads that shape itself (it prints "success trailer omitted: 2 rows"), so such a run exits 1: the
first row of the table below, rerun with the report guarded by a constant false, exited 1 on the
same 51 claims as run 20261013T201519Z-14871.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A binding both sides share refuses the claim | `verdict_scan.ml`: the shared set is never reported | Failed: `refuses a gate that tests its own population for emptiness`; `refuses a gate read off the collection the population is mapped from`; `refuses a gate bound to a name that reads the population's source`; `refuses a gate read off a collection a match branch builds the population from`; `refuses a gate read off a collection a protected try body builds the population from`; `refuses a gate that reads a dereferenced population appended with another`; `refuses a population gate behind a partially applied gated wrapper`; `refuses a population gate applied through a pipeline`; `refuses a population gate on a wrapper's own parameter`; `refuses a gate on a population name an unmodelled open brings in`; `refuses a population gate through a module alias of Verdict`; `refuses a gate read off the default the population falls back to`; `refuses a gate read off a collection a local module expression builds the population from`; `follows a collection module through its alias`; `follows the collection a Base function takes after a first-class module`; `refuses a gate read off the second list a population is appended from`; `follows a Stdlib-ordered collection call through its last argument`; `reads an unqualified collection call before a later open Base in Stdlib's order`; `refuses a gate read off an element inserted into the population`; `refuses a gate read off a value assigned into a dereferenced population`; `refuses a gate read off a value pushed into a mutable population`; `refuses a gate read off a ref's initializer`; `refuses a gate read off a value a Stdlib writer adds before its container`; `follows List.Assoc under an open Base`; `refuses a gate read off the hash set a population is listed from`; `refuses a gate read off a value pushed through an alias of a mutable module`; `refuses a gate read off the value a constructor fills the population with`; `refuses a gate read off the scrutinee a match case returns a part of`; `reads a collection call after open Stdlib in Stdlib's order`; `refuses a gate read off a thunk the population defaults to`; `refuses a gate a later write computes from the population`; `refuses a gate read off what an initializer's callback fills the population with`; `refuses a gate read off a value written through an alias of the population`; `refuses a gate read off what a binding operator builds the population from`; `refuses a gate read off a positional Stdlib initializer callback`; `refuses a gate read off a function-case callback`; `refuses a gate read off the source a labeled blit copies into the population`; `refuses a gate read off a key inserted into the population`; `refuses a gate read off the source a transfer drains into the population`; `follows a collection module beneath an alias of Base`; `refuses a gate read off a default find_or_add inserts into the population`; `refuses a gate read off a value written through a constrained alias`; `refuses a gate read off what a map's callback returns`; `refuses a gate read off what a Map.update callback puts in the population`; `refuses a gate read off what a Hashtbl.update callback writes into the population`; `refuses a gate a recursive peer reads the population through`; `refuses a gate read off a value piped into a writer`; `refuses a gate read off a value an unsafe setter writes`; `follows a population through Result`; `follows a collection call under a type annotation`; `refuses a planted gate that reads its population, and a gated claim it cannot read` | `20261013T182027Z-22840` |
| The population follows a name into its right-hand side | `verdict_scan.ml`: the population side stops at the name | Failed: refuses a gate that tests its own population for emptiness; refuses a gate read off the collection the population is mapped from; refuses a gate bound to a name that reads the population's source; refuses a gate read off a collection a match branch builds the population from; refuses a gate read off a collection a protected try body builds the population from; refuses a gate read off the default the population falls back to; refuses a gate read off a collection a local module expression builds the population from; follows a collection module through its alias; follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; refuses a gate read off an element inserted into the population; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a ref's initializer; refuses a gate read off a value a Stdlib writer adds before its container; follows List.Assoc under an open Base; refuses a gate read off the hash set a population is listed from; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the value a constructor fills the population with; refuses a gate read off the scrutinee a match case returns a part of; reads a collection call after open Stdlib in Stdlib's order; refuses a gate read off a thunk the population defaults to; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a value written through an alias of the population; refuses a gate read off what a binding operator builds the population from; refuses a gate read off a positional Stdlib initializer callback; refuses a gate read off a function-case callback; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off a key inserted into the population; refuses a gate read off the source a transfer drains into the population; follows a collection module beneath an alias of Base; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes; follows a population through Result; follows a collection call under a type annotation | `20261013T182037Z-27316` |
| The gate follows a name into its right-hand side | `verdict_scan.ml`: the gate side stops at the names it spells | Failed: refuses a gate that tests its own population for emptiness; refuses a gate bound to a name that reads the population's source; refuses a gate a later write computes from the population; refuses a gate a recursive peer reads the population through | `20261013T182048Z-31797` |
| A match builds the population from its cases | `verdict_scan.ml`: the match arm of the population side visits no case | Failed: refuses a gate read off a collection a match branch builds the population from; refuses a gate read off the scrutinee a match case returns a part of | `20261013T182058Z-36291` |
| A protected try body is the population on success | `verdict_scan.ml`: the try arm visits its handlers only | Failed: refuses a gate read off a collection a protected try body builds the population from | `20261013T182250Z-86030` |
| A let module body is the population | `verdict_scan.ml`: the let-module arm follows nothing | Failed: refuses a gate read off a collection a local module expression builds the population from | `20261013T182433Z-32619` |
| Dereference and append are followed | `verdict_scan.ml`: the operator arm of the population side follows nothing | Failed: refuses a gate that reads a dereferenced population appended with another; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a ref's initializer; refuses a gate read off a value written through an alias of the population; refuses a gate read off a value written through a constrained alias | `20261013T182108Z-40772` |
| An if condition steers the population and is not part of it | `verdict_scan.ml`: the condition visited with the branches | Failed: refuses a gate read off the collection the population is mapped from; refuses a gate bound to a name that reads the population's source; `accepts a capability-derived gate over a population built from the same program`; `accepts a backend gate that also steers the population's construction`; the corpus claim | `20261013T182118Z-45253` |
| A collection-module call builds the population from the arguments carrying the collection | `verdict_scan.ml`: the collection-module arm follows nothing | Failed: refuses a gate that tests its own population for emptiness; refuses a gate read off the collection the population is mapped from; refuses a gate bound to a name that reads the population's source; refuses a gate read off a collection a match branch builds the population from; refuses a gate read off a collection a protected try body builds the population from; refuses a gate read off the default the population falls back to; refuses a gate read off a collection a local module expression builds the population from; follows a collection module through its alias; follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; refuses a gate read off an element inserted into the population; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a ref's initializer; refuses a gate read off a value a Stdlib writer adds before its container; follows List.Assoc under an open Base; refuses a gate read off the hash set a population is listed from; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the value a constructor fills the population with; reads a collection call after open Stdlib in Stdlib's order; refuses a gate read off a thunk the population defaults to; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a value written through an alias of the population; refuses a gate read off what a binding operator builds the population from; refuses a gate read off a positional Stdlib initializer callback; refuses a gate read off a function-case callback; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off a key inserted into the population; refuses a gate read off the source a transfer drains into the population; follows a collection module beneath an alias of Base; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes; follows a population through Result; follows a collection call under a type annotation | `20261013T182210Z-68005` |
| A collection call builds the population from every positional argument | `verdict_scan.ml`: the first positional argument alone followed | Failed: follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; refuses a gate read off an element inserted into the population; reads a collection call after open Stdlib in Stdlib's order; follows a collection call under a type annotation | `20261013T182412Z-23408` |
| In Base order a selector's key, index or count selects the population | `verdict_scan.ml`: selectors take every positional argument | Failed: `accepts a backend gate on the key that selects the population`; `accepts a backend gate on the key a Map.remove drops from the population` | `20261013T182402Z-18780` |
| A Stdlib-ordered selector takes every positional argument | `verdict_scan.ml`: every selector read in Base order | Failed: follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; reads a collection call after open Stdlib in Stdlib's order | `20261013T182454Z-41753` |
| An unqualified collection module is Stdlib's until an open Base | `verdict_scan.ml`: every unqualified collection module read as Base's | Failed: follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; refuses a gate read off a value a Stdlib writer adds before its container | `20261013T182515Z-51024` |
| An open Base rebinds the collection modules in its scope | `verdict_scan.ml`: an open Base rebinds nothing | Failed: accepts a backend gate on the key that selects the population; accepts a backend gate on the key a Map.remove drops from the population | `20261013T182505Z-46416` |
| Data-bearing labels are followed | `verdict_scan.ml`: the default, init and data labels dropped | Failed: refuses a gate read off the default the population falls back to; refuses a gate read off a thunk the population defaults to | `20261013T182423Z-28007` |
| What is written into a binding the population reaches is followed | `verdict_scan.ml`: recorded writes never followed | Failed: refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a value a Stdlib writer adds before its container; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off a value written through an alias of the population; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off the source a transfer drains into the population; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes | `20261013T182526Z-55566` |
| An assignment is a write | `verdict_scan.ml`: assignments never recorded | Failed: refuses a gate read off a value assigned into a dereferenced population; refuses a gate a later write computes from the population; refuses a gate read off a value written through an alias of the population; refuses a gate read off a value written through a constrained alias | `20261013T182536Z-60106` |
| A collection writer is a write into its first argument | `verdict_scan.ml`: writer calls never recorded | Failed: refuses a gate read off a value pushed into a mutable population; refuses a gate read off a value a Stdlib writer adds before its container; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off the source a transfer drains into the population; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes | `20261013T182546Z-64721` |
| A ref is built from its initializer | `verdict_scan.ml`: ref not followed | Failed: refuses a gate read off a ref's initializer | `20261013T182607Z-73966` |
| A Stdlib-ordered writer may write into any of its arguments | `verdict_scan.ml`: every writer read in Base order | Failed: refuses a gate read off a value a Stdlib writer adds before its container | `20261013T182618Z-78606` |
| A collection submodule under an opened Base is a collection module | `verdict_scan.ml`: List.Assoc under an opened Base read as another module | Failed: follows List.Assoc under an open Base | `20261013T182628Z-83172` |
| Base's Hash_set is a collection module | `verdict_scan.ml`: Hash_set dropped from the registry | Failed: refuses a gate read off the hash set a population is listed from | `20261013T182638Z-87746` |
| A writer of a mutable container is a write | `verdict_scan.ml`: no collection module mutable | Failed: refuses a gate read off a value a Stdlib writer adds before its container | `20261013T182659Z-97134` |
| A persistent collection's writer is not a write | `verdict_scan.ml`: every collection module mutable | Failed: `accepts a gate on an element a persistent Set.add leaves out of the original` | `20261013T182649Z-92413` |
| A make or create builds from the value it fills in | `verdict_scan.ml`: constructors contribute only their labeled data | Failed: refuses a gate read off the value a constructor fills the population with | `20261013T182720Z-7091` |
| A match case returning a part of its scrutinee is built from it | `verdict_scan.ml`: case-bound names unrelated to the scrutinee | Failed: refuses a gate read off the scrutinee a match case returns a part of | `20261013T182731Z-11806` |
| A function in data position is built from what it returns | `verdict_scan.ml`: function bodies not followed | Failed: refuses a gate read off a thunk the population defaults to; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a positional Stdlib initializer callback; refuses a gate read off a function-case callback; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population | `20261013T182752Z-21041` |
| An open Stdlib rebinds the collection modules back | `verdict_scan.ml`: open Stdlib rebinds nothing | Failed: reads a collection call after open Stdlib in Stdlib's order | `20261013T182742Z-16464` |
| The gate follows writes into the bindings it reads | `verdict_scan.ml`: the gate side ignores writes | Failed: refuses a gate a later write computes from the population | `20261013T182802Z-25615` |
| An init builds from what its callback returns | `verdict_scan.ml`: init callbacks dropped | Failed: refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a function-case callback | `20261013T182812Z-30186` |
| A write through an alias is a write into what it names | `verdict_scan.ml`: write targets not resolved through aliases | Failed: refuses a gate read off a value written through an alias of the population; refuses a gate read off a value written through a constrained alias | `20261013T182823Z-34829` |
| A binding operator's body is built from its operands | `verdict_scan.ml`: binding operators not followed | Failed: refuses a gate read off what a binding operator builds the population from | `20261013T182833Z-39477` |
| A positional initializer callback builds the population | `verdict_scan.ml`: positional init arguments dropped | Failed: refuses a gate read off a positional Stdlib initializer callback | `20261013T182843Z-44053` |
| A function-case callback is followed into its cases | `verdict_scan.ml`: function cases not followed | Failed: refuses a gate read off a function-case callback | `20261013T182854Z-48716` |
| A labeled destination is a container and its labeled source a write | `verdict_scan.ml`: labeled destinations not containers | Failed: refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off the source a transfer drains into the population | `20261013T182905Z-53405` |
| A range builds from none of its bounds | `verdict_scan.ml`: range read as an init | Failed: `accepts a gate on the bounds of a range population` | `20261013T182915Z-57988` |
| An inserting function's labeled key joins the population | `verdict_scan.ml`: labeled keys dropped | Failed: refuses a gate read off a key inserted into the population | `20261013T182925Z-62648` |
| A transfer is a write | `verdict_scan.ml`: transfer dropped from the writers | Failed: refuses a gate read off the source a transfer drains into the population | `20261013T182936Z-67308` |
| A collection module beneath an alias of Base or Stdlib is a collection module | `verdict_scan.ml`: paths beneath a library alias read as another module | Failed: follows a collection module beneath an alias of Base | `20261013T182957Z-76652` |
| find_or_add is a write | `verdict_scan.ml`: find_or_add dropped from the writers | Failed: refuses a gate read off a default find_or_add inserts into the population | `20261013T183008Z-81268` |
| A write through a constrained alias is a write into what it names | `verdict_scan.ml`: constrained alias definitions not followed | Failed: refuses a gate read off a value written through a constrained alias | `20261013T183018Z-85959` |
| A transforming function builds from what its callback returns | `verdict_scan.ml`: transforming callbacks dropped | Failed: refuses a gate that tests its own population for emptiness; refuses a gate read off what a map's callback returns | `20261013T183029Z-90656` |
| An update-like selector builds from its callback's result | `verdict_scan.ml`: update-like callbacks dropped | Failed: refuses a gate read off what a Map.update callback puts in the population | `20261013T183040Z-95392` |
| A writer's callback is written into its container | `verdict_scan.ml`: writer callbacks dropped | Failed: refuses a gate read off what a Hashtbl.update callback writes into the population | `20261013T183050Z-191` |
| A value piped into a writer is written | `verdict_scan.ml`: writes recorded before the pipeline rewrite | Failed: refuses a gate read off a value piped into a writer | `20261013T183111Z-10219` |
| An unsafe setter is a writer | `verdict_scan.ml`: unsafe_ variants not matched | Failed: refuses a gate read off a value an unsafe setter writes | `20261013T183122Z-14943` |
| Result is a collection module | `verdict_scan.ml`: Result dropped from the registry | Failed: follows a population through Result | `20261013T183133Z-19645` |
| A collection callee under a type annotation is the callee | `verdict_scan.ml`: annotated callees not unwrapped | Failed: follows a collection call under a type annotation | `20261013T183143Z-24339` |
| No other call builds it | `verdict_scan.ml`: every call's positional arguments followed | Failed: refuses a gate read off the collection the population is mapped from; refuses a gate bound to a name that reads the population's source; accepts a capability-derived gate over a population built from the same program; `does not take a shadowed collection module for the standard one` | `20261013T182220Z-72503` |
| A name no binding gives is still an identity | `verdict_scan.ml`: free names dropped on the population side | Failed: refuses a gate that tests its own population for emptiness; refuses a gate on a population name an unmodelled open brings in; refuses a population gate through a module alias of Verdict; refuses a gate read off the default the population falls back to; refuses a gate read off a collection a local module expression builds the population from; follows a collection module through its alias; follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; refuses a gate read off an element inserted into the population; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a ref's initializer; refuses a gate read off a value a Stdlib writer adds before its container; follows List.Assoc under an open Base; refuses a gate read off the hash set a population is listed from; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the value a constructor fills the population with; refuses a gate read off the scrutinee a match case returns a part of; reads a collection call after open Stdlib in Stdlib's order; refuses a gate read off a thunk the population defaults to; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a value written through an alias of the population; refuses a gate read off what a binding operator builds the population from; refuses a gate read off a positional Stdlib initializer callback; refuses a gate read off a function-case callback; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off a key inserted into the population; refuses a gate read off the source a transfer drains into the population; follows a collection module beneath an alias of Base; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes; follows a population through Result; follows a collection call under a type annotation | `20261013T182352Z-14240` |
| Module names resolve through the module environment | `verdict_scan.ml`: the module environment never consulted | Failed: accepts a backend gate on the key that selects the population; `does not take another module's gated_all for Verdict's`; refuses a population gate through a module alias of Verdict; accepts a backend gate on the key a Map.remove drops from the population; follows a collection module through its alias; does not take a shadowed collection module for the standard one; refuses a gate read off a value pushed through an alias of a mutable module; `does not take a gated_all a local module brings in by open for Verdict's`; follows a collection module beneath an alias of Base | `20261013T182444Z-37221` |
| A module alias denotes what it aliases | `verdict_scan.ml`: an alias denotes another module | Failed: refuses a population gate through a module alias of Verdict; refuses a gate read off the default the population falls back to; refuses a gate read off a collection a local module expression builds the population from; follows a collection module through its alias; follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; refuses a gate read off an element inserted into the population; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a ref's initializer; refuses a gate read off the hash set a population is listed from; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the value a constructor fills the population with; reads a collection call after open Stdlib in Stdlib's order; refuses a gate read off a thunk the population defaults to; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a value written through an alias of the population; refuses a gate read off what a binding operator builds the population from; refuses a gate read off a function-case callback; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off a key inserted into the population; refuses a gate read off the source a transfer drains into the population; does not take a gated_all a local module brings in by open for Verdict's; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes | `20261013T182331Z-4895` |
| A partial application bound to a name is completed at its uses | `verdict_scan.ml`: the name lookup of the claim resolver never answers | Failed: refuses a population gate behind a partially applied gated wrapper; `accepts a host gate behind a partially applied gated wrapper`; `accepts a host gate behind a renamed partially applied wrapper`; `names a gated wrapper handed to another function beside a use it reads`; the corpus claim | `20261013T182128Z-49808` |
| A claim bound by a let is read at its name's uses, not as a use itself | `verdict_scan.ml`: no let right-hand side is recorded as bound | Failed: refuses a population gate behind a partially applied gated wrapper; accepts a host gate behind a partially applied gated wrapper; accepts a host gate behind a renamed partially applied wrapper; names a gated wrapper handed to another function beside a use it reads; the corpus claim | `20261013T182240Z-81518` |
| A bound partial no resolved use completes is reported | `verdict_scan.ml`: uncompleted bound partials dropped | Failed: `names a bound partial claim whose only use goes through a module path` | `20261013T182341Z-9609` |
| The callee of an application is read with it | `verdict_scan.ml`: a resolved callee is not marked consumed | Failed: refuses a gate that tests its own population for emptiness; refuses a gate read off the collection the population is mapped from; refuses a gate bound to a name that reads the population's source; refuses a gate read off a collection a match branch builds the population from; refuses a gate read off a collection a protected try body builds the population from; refuses a gate that reads a dereferenced population appended with another; refuses a population gate behind a partially applied gated wrapper; refuses a population gate on a wrapper's own parameter; accepts a capability-derived gate over a population built from the same program; accepts a backend gate that also steers the population's construction; accepts a host gate behind a partially applied gated wrapper; accepts a host gate behind a renamed partially applied wrapper; `does not take a shadowed binding of the same name for the population`; `names a gated claim it cannot complete instead of counting it clean`; names a gated wrapper handed to another function beside a use it reads; accepts a backend gate on the key that selects the population; accepts a backend gate on the key a Map.remove drops from the population; refuses a gate read off the default the population falls back to; refuses a gate read off a collection a local module expression builds the population from; follows a collection module through its alias; does not take a shadowed collection module for the standard one; follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; follows a Stdlib-ordered collection call through its last argument; refuses a gate read off an element inserted into the population; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a ref's initializer; refuses a gate read off a value a Stdlib writer adds before its container; follows List.Assoc under an open Base; accepts a gate on an element a persistent Set.add leaves out of the original; `accepts a gate and a population destructured from one pattern`; refuses a gate read off the hash set a population is listed from; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the value a constructor fills the population with; refuses a gate read off the scrutinee a match case returns a part of; reads a collection call after open Stdlib in Stdlib's order; refuses a gate read off a thunk the population defaults to; refuses a gate a later write computes from the population; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a value written through an alias of the population; refuses a gate read off what a binding operator builds the population from; refuses a gate read off a positional Stdlib initializer callback; refuses a gate read off a function-case callback; refuses a gate read off the source a labeled blit copies into the population; accepts a gate on the bounds of a range population; refuses a gate read off a key inserted into the population; refuses a gate read off the source a transfer drains into the population; follows a collection module beneath an alias of Base; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate a recursive peer reads the population through; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes; follows a population through Result; follows a collection call under a type annotation; the corpus claim | `20261013T182300Z-90576` |
| A pipeline is an application | `verdict_scan.ml`: the pipeline rewrite never answers | Failed: refuses a population gate applied through a pipeline; refuses a gate read off a value piped into a writer | `20261013T182139Z-54377` |
| Identity is lexical, a name plus its binding | `verdict_scan.ml`: the shared set compared by name alone | Failed: refuses a gate read off the collection the population is mapped from; does not take a shadowed binding of the same name for the population | `20261013T182149Z-58866` |
| A destructured name keeps its own identity | `verdict_scan.ml`: the shared set compared by binding alone | Failed: refuses a gate that tests its own population for emptiness; refuses a gate on a population name an unmodelled open brings in; refuses a population gate through a module alias of Verdict; refuses a gate read off the default the population falls back to; refuses a gate read off a collection a local module expression builds the population from; follows a collection module through its alias; follows the collection a Base function takes after a first-class module; refuses a gate read off the second list a population is appended from; follows a Stdlib-ordered collection call through its last argument; reads an unqualified collection call before a later open Base in Stdlib's order; refuses a gate read off an element inserted into the population; refuses a gate read off a value assigned into a dereferenced population; refuses a gate read off a value pushed into a mutable population; refuses a gate read off a ref's initializer; refuses a gate read off a value a Stdlib writer adds before its container; follows List.Assoc under an open Base; accepts a gate and a population destructured from one pattern; refuses a gate read off the hash set a population is listed from; refuses a gate read off a value pushed through an alias of a mutable module; refuses a gate read off the value a constructor fills the population with; refuses a gate read off the scrutinee a match case returns a part of; reads a collection call after open Stdlib in Stdlib's order; refuses a gate read off a thunk the population defaults to; refuses a gate read off what an initializer's callback fills the population with; refuses a gate read off a value written through an alias of the population; refuses a gate read off what a binding operator builds the population from; refuses a gate read off a positional Stdlib initializer callback; refuses a gate read off a function-case callback; refuses a gate read off the source a labeled blit copies into the population; refuses a gate read off a key inserted into the population; refuses a gate read off the source a transfer drains into the population; follows a collection module beneath an alias of Base; refuses a gate read off a default find_or_add inserts into the population; refuses a gate read off a value written through a constrained alias; refuses a gate read off what a map's callback returns; refuses a gate read off what a Map.update callback puts in the population; refuses a gate read off what a Hashtbl.update callback writes into the population; refuses a gate read off a value piped into a writer; refuses a gate read off a value an unsafe setter writes; follows a population through Result; follows a collection call under a type annotation | `20261013T182710Z-2325` |
| A recursive group's names see one another's definitions | `verdict_scan.ml`: recursive definitions left unset | Failed: refuses a gate a recursive peer reads the population through | `20261013T183101Z-5519` |
| A local binding of a claim's name comes before Verdict's (re-run against the resolver, gh-ocannl-1361) | `verdict_callee.ml`: a source binding read as Verdict's | Survived: `does not take a file's own gated_all for Verdict's`, which the gate reader also guards on its own -- it follows the binding into its definition first, and that reaches no claim; the run's other failures are the line-break row's below | `20261019T120634Z-3774` |
| An open of a local structure brings its names into scope (re-run against the resolver, gh-ocannl-1361) | `verdict_callee.ml`: a structure's own bindings not exported | Failed: `the readers agree that a claim name a local structure binds is its own`, the line-break and quantified readers then reading the name as Verdict's; does not take a gated_all a local module brings in by open for Verdict's stays green, the gate reader's own open of the structure binding the name too | `20261019T122130Z-36708` |
| A qualified claim is Verdict's only through a module denoting Verdict (re-run against the resolver, gh-ocannl-1361) | `verdict_callee.ml`: any other qualifier read as Verdict | Failed: does not take another module's gated_all for Verdict's; `the readers agree that a module taking over the name Verdict is not Verdict`; and the two line-break near misses below (a taken-over Verdict, a path through Other.Verdict) | `20261019T120710Z-53540` |
| The reader recognizes every gated form Verdict.Claims exports | `verdict_scan.ml`: gated_exists dropped from the recognized forms | Failed: refuses a gate read off the collection the population is mapped from; refuses a gate bound to a name that reads the population's source; the claim that the recognized forms equal the exported ones | `20261013T182557Z-69338` |
| A partial application nothing completes is reported | `verdict_scan.ml`: an unbound partial application is never reported | Failed: names a gated claim it cannot complete instead of counting it clean; refuses a planted gate that reads its population, and a gated claim it cannot read | `20261013T182159Z-63443` |
| A claim named as a value is reported | `verdict_scan.ml`: an unapplied reference is never reported | Failed: names a gated wrapper handed to another function beside a use it reads | `20261013T182230Z-77014` |
| A gate reader exception on a parsing source is the reader's, not a parse failure | `verdict_ratchet.ml`: the raised arm reports nothing | Failed: refuses a planted gate that reads its population, and a gated claim it cannot read | `20261013T183154Z-29060` |

A control named in more than one row is backticked in the first only.

The two shipped shapes, re-seeded into the corpus rather than into the reader: in
`test/operations/qkv_zero_init.ml`, the backend gate of the claim over every GPU sketch replaced by
a gate on its own `results` being non-empty (staging#1049's shape, run `20261013T183204Z-33689`),
and by a gate asking whether the `real` seeds `results` is mapped from hold a tensorized one
(staging#1063's shape, run `20261013T183213Z-38190`). Each failed the corpus claim, naming
qkv_zero_init.ml:121 and the bindings the gate reads, and nothing else.

## Line-break label mutation runs (post-wave task of staging#1134)

The line-break reader (`Verdict_scan.line_break_census`) refuses a Verdict claim whose LITERAL
label, or the format a computed one is rendered from, carries a line break; Verdict prints every
claim line through `Verdict.one_line`, so a computed label stays one row. Every run used
tools/mutation-run.sh on `test/support/verdict_scan.ml` and the focused verdict_ratchet alias,
exited 1 on exactly the listed false claims, and restored the source byte-for-byte with cmp. The
baseline run `20261015T033208Z-65805` exited 0. The printing side is pinned by verdict_teardown
rather than here: with `one_line` mutated to the identity its line-break child and its teardown
child fail (run `20261015T021554Z-66471`), and a mutation of test_random_histograms to a false
claim with a computed two-line label lists one false claim over the golden's 59 rows (run
`20261015T021536Z-60525`), where with the sanitizer disabled it listed none over 60 rows (run
`20261015T021611Z-75132`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A literal label with a line break refuses the run | `has_line_break` answers false | Failed: `refuses a claim label literal that starts with a line break`, `refuses a line break in the format an opened pf renders its label from`, `resolves a label binding to the literal whose line break it carries`, `refuses a planted label literal carrying a line break, naming the one-line remedy`, and the seven found-label controls of the rows below, which then find nothing | `20261015T033222Z-70528` |
| A claim name the source binds is not Verdict's, whatever opens it lies inside (re-run against the resolver, gh-ocannl-1361) | `verdict_callee.ml`: a source binding read as Verdict's | Failed: `does not read a claim name the source binds itself as Verdict's`, `reads a claim name a later let binds as the source's own, past an open of Verdict`, `the readers agree that a claim name the source binds is its own`, four quantified controls whose claim function is a parameter (does not fire a callable optional parameter's inert default and three refusals), and both corpus claims (bench_checksum_discrimination binds its own printing helper under that name) | `20261019T120634Z-3774` |
| A failure message is not a label | `"fail"` added to `labelled_claims` | Failed: `accepts a multi-line failure message, which fail prefixes line by line`, the corpus claim, and the claim that the reader reads every claim form Verdict.Claims exports | `20261015T033245Z-80415` |
| A computed label is the sanitizer's, not this reader's | every computed key read as carrying a line break | Failed: `accepts a computed label, which Verdict prints on one line`, and the corpus claim, through every computed label in the tree | `20261015T033257Z-85387` |
| A qualifier is resolved through the module bindings in scope, not by its spelling (staging#1150 round 1; re-run against the resolver) | `verdict_callee.ml`: the module bindings never consulted | Failed: `resolves a claim qualified through a module alias of Verdict`, `does not read a module that took over the name Verdict as Verdict`, `the readers agree on a claim through a module alias of Verdict`, the other alias and structure agreement controls, does not take another module's gated_all for Verdict's, and refuses a population gate through a module alias of Verdict | `20261019T120732Z-76779` |
| Only the head of a qualifier decides (re-run against the resolver) | `verdict_callee.ml`: any path component spelled Verdict reads as Verdict | Failed: `does not read a path that only passes through a module named Verdict`, `the readers agree that a path through another module's Verdict is not Verdict` | `20261019T120751Z-86967` |
| Only an open of a module denoting Verdict brings claim names in (re-run against the resolver) | `verdict_callee.ml`: an open of an unreadable module binds the claim names as Verdict's | Failed: `does not read an unqualified claim name no open of Verdict brings in`, and the ambiguous controls of the rows below | `20261019T120809Z-1713` |
| An open of Verdict brings claim names in, structure or local (re-run against the resolver) | `verdict_callee.ml`: an open of Verdict binds nothing | Failed: `resolves a claim name a local open of Verdict.Claims brings in`, `the readers agree on a claim an open of Verdict.Claims brings in`, the first row's opened-pf control, and the ambiguous controls below | `20261019T120833Z-16861` |
| A claim name reaching an open of Verdict past an open of another module is ambiguous: read, and refused with the qualified remedy (staging#1150 rounds 2-3; re-run against the resolver) | `verdict_callee.ml`: ambiguity read as not Verdict's (round 2's reading, which left every claim after an open Ll_test unread) | Failed: `refuses a claim name past a later open as ambiguous, naming the qualified remedy`, `the readers agree that a claim name past an open of another module is ambiguous` | `20261019T120856Z-37780` |
| An ambiguous site is told apart from a plain one, so its refusal names the remedy (re-run against the resolver) | `verdict_callee.ml`: ambiguity read as Verdict's | Failed: the ambiguous controls of the row above, which then find their labels unmarked | `20261019T120914Z-52617` |
| A type constraint around a literal label is transparent (staging#1150 round 2) | `Pexp_constraint` not peeled | Failed: `refuses a literal label under a type constraint`, and the constrained-callee control below | `20261015T033407Z-15927` |
| A coercion around a bound literal is transparent | `Pexp_coerce` not peeled | Failed: `resolves a label binding written with a type annotation` | `20261015T033419Z-20885` |
| A name bound to a name denotes what that name does (staging#1150 round 4) | a renaming resolves to no literal | Failed: `resolves a label through a chain of let renamings` | `20261015T033442Z-30823` |
| A constrained callee is the path it wraps (staging#1150 round 5) | the callee not peeled | Failed: `reads a claim whose callee is under a type constraint` | `20261015T033454Z-35798` |

## gh-ocannl-1361 mutation runs

Whose a claim is became one resolver's answer (`test/support/verdict_callee.ml`), which the
provenance layer, the line-break reader and the gate reader look up; the gate reader learned to
read `Verdict.gated`'s boolean. Rows above whose mutation targeted a reader's own ownership logic,
since moved into the resolver, were re-run against the resolver and replaced in place
(gh-ocannl-997's two rows, gh-ocannl-1289's rows on local bindings, local-structure opens and
qualifiers, and the line-break rows on bindings, qualifiers, opens and ambiguity). Every run used
tools/mutation-run.sh on the named module and the focused verdict_ratchet alias, exited 1 on
exactly the listed false claims, and restored the source byte-for-byte with cmp. The runs came in
four batches, controls being added between them; each batch's baseline exited 0
(`20261019T120541Z-43268`, `20261019T121617Z-58901`, `20261019T122119Z-22070`,
`20261019T123158Z-40198`, review round 1's `20261019T124720Z-1529` round 2's `20261019T131053Z-13186`, and round 3's `20261019T132946Z-99721` and `20261019T133110Z-38406`). The two rows marked "local review" answer the pre-PR codex review, which
found that a structure's own `Verdict` module was resolved outside the structure.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A qualified Verdict past an open of another module may be that module's: ambiguous | `verdict_callee.ml`: an unbound `Verdict` is never ambiguous | Failed: `the readers agree that a Verdict past an open of another module is ambiguous`; `names the qualified remedy for a quantified claim past an open of another module`; refuses a gate on a population name an unmodelled open brings in, whose reading is marked ambiguous | `20261019T120936Z-69039` |
| An open of another module makes every alias of Verdict ambiguous too | `verdict_callee.ml`: `ambiguate` keeps a Verdict alias certain | Failed: `the readers agree that an alias of Verdict past an open of another module is ambiguous` | `20261019T121001Z-89275` |
| The standard libraries are readable, exporting no claim name and no Verdict | `verdict_callee.ml`: no standard library known | Failed: `the readers agree on a claim qualified by Verdict past an open of a standard library`; `omits the qualified remedy for a quantified claim past an open of a standard library`; and thirty-six gate controls written under an open Base, whose readings are then marked ambiguous | `20261019T121022Z-7170` |
| A structure that includes Verdict.Claims exports its claim names as Verdict's | `verdict_callee.ml`: an include of Verdict exports nothing | Failed: `the readers agree on a claim a local structure includes from Verdict.Claims` | `20261019T121645Z-80988` |
| The provenance layer carries the resolver's ambiguity into its claims | `verdict_provenance.ml`: every native claim marked certain | Failed: the three ambiguous agreement controls, and names the qualified remedy for a quantified claim past an open of another module | `20261019T122148Z-46122` |
| A functor applied to Verdict carries Verdict into its body, by the resolver's reading of the argument | `verdict_callee.ml`: no module expression denotes Verdict | Failed: the nine functor controls of the provenance section, and the corpus claim | `20261019T121111Z-63138` |
| A gated boolean's population is what its quantifiers range over | `verdict_scan.ml`: no quantifier known | Failed: `refuses a gated boolean bound to a name before the claim`, the other five gated-boolean refusals, and every agreement control that reads a claim | `20261019T121129Z-75413` |
| The boolean is read through not, && and \|\| | `verdict_scan.ml`: no connective followed | Failed: `refuses a gated boolean whose gate tests the population its quantifier ranges over`; `refuses a gated boolean whose quantified population is mapped from what the gate reads` | `20261019T121149Z-96559` |
| A Stdlib-ordered quantifier ranges over every positional argument | `verdict_scan.ml`: a Stdlib quantifier read in Base order | Failed: `refuses a gated boolean whose Stdlib quantifier ranges over the gated population` | `20261019T121210Z-22748` |
| What the source writes into the boolean's binding is followed | `verdict_scan.ml`: writes not followed on the boolean side | Failed: `refuses a gated boolean written into a ref the claim dereferences` | `20261019T121229Z-35774` |
| An if condition steers the boolean and is not part of it | `verdict_scan.ml`: the boolean's condition visited with its branches | Failed: `accepts a gated boolean whose condition, not its value, quantifies what the gate reads` | `20261019T121736Z-7135` |
| An if condition steers a gated boolean's population and is not part of it | `verdict_scan.ml`: the population's condition visited with its branches | Failed: `accepts a gated boolean over a population a backend gate steers`, the four gh-ocannl-1289 controls row 488 names, and the corpus claim | `20261019T121752Z-14959` |
| No other call's arguments build the boolean's population | `verdict_scan.ml`: every qualified call's arguments followed | Failed: `accepts a gated boolean comparing against the invariant its gate reads`, and the corpus claim | `20261019T121309Z-69519` |
| `gated` is a gated form | `verdict_scan.ml`: `gated` dropped from the forms the claim resolver completes | Failed: `refuses a population gate behind a partially applied gated boolean wrapper`; `names a gated boolean claim it cannot complete instead of counting it clean`; the other gated-boolean refusals; every agreement control that reads a claim | `20261019T121326Z-84164` |
| A gated claim is told ambiguous where the resolver says so | `verdict_scan.ml`: every reached claim marked certain | Failed: refuses a gate on a population name an unmodelled open brings in; the three ambiguous agreement controls | `20261019T121719Z-97540` |
| A gated name nothing binds is Verdict's | `verdict_scan.ml`: a free gated name not read | Failed: `reads a gated claim nothing binds as Verdict's, its name being Verdict's alone` | `20261019T121353Z-5453` |
| A structure's items resolve in the scope it builds up, its own modules included (local review) | `verdict_callee.ml`: a structure's includes resolved in the scope around it | Failed: `the readers agree that a structure including its own Verdict module does not include Verdict` | `20261019T123212Z-49565` |
| An open of a structure brings in the modules it binds (local review) | `verdict_callee.ml`: an open of a structure brings its values alone | Failed: `the readers agree that a Verdict module an opened structure binds is not Verdict` | `20261019T123229Z-57983` |
| Base's pairwise existential is a quantifier (review round 1) | `verdict_scan.ml`: `exists2_exn` dropped from the quantifiers | Failed: `refuses a gated boolean whose pairwise existential is Base's exists2_exn` | `20261019T124729Z-9085` |
| A connective or operator the source rebinds is not the standard one (review round 1) | `verdict_scan.ml`: the boolean side ignores a binding of the connective | Failed: `does not read a connective the source rebinds as the standard one` | `20261019T124744Z-16999` |
| An unreadable include keeps a structure's earlier Verdict names, ambiguously (review round 2) | `verdict_callee.ml`: an unreadable include replaces every claim name | Failed: `the readers agree that a structure's later unreadable include leaves its Verdict names ambiguous` | `20261019T131102Z-20342` |
| A quantifier nested in a predicate is read on the boolean side (review round 2) | `verdict_scan.ml`: a quantifier's arguments not read as booleans | Failed: `refuses a gated boolean whose quantifier's predicate quantifies the gated population` | `20261019T131118Z-27931` |
| A module a structure's pattern unpacks shadows its name for the items after it (review round 3) | `verdict_callee.ml`: unpacks not forgotten in a structure | Failed: `the readers agree that a structure's unpacked Verdict module is not Verdict` | `20261019T132955Z-7745` |
| A structure that includes an unreadable module carries that open's ambiguity into an open of it (review round 3) | `verdict_callee.ml`: no marker left in the structure's modules | Failed: `the readers agree that an opened structure including an unreadable module leaves Verdict ambiguous` | `20261019T133010Z-15280` |
| Collapsed alternative claims keep the ambiguity of either (review round 3) | `verdict_provenance.ml`: ambiguity not merged on deduplication | Failed: `names the qualified remedy when either alternative claim function is ambiguous` (it now tries both branch orders: with one it survived, run `20261019T133025Z-23067`) | `20261019T133119Z-45626` |
| The ambiguity remedy is named in the refusal | `verdict_ratchet.ml`: the remedy never added | Failed: names the qualified remedy for a quantified claim past an open of another module | `20261019T121413Z-15477` |

The shipped shape, re-seeded into the corpus: in `test/operations/placement_store.ml`, run 8's gate
on `stores8` being non-empty restored (the gate gh-ocannl-1361 replaced) failed the corpus claim
that no gated claim's gate reads its population, naming placement_store.ml and `stores8`, and
nothing else (run `20261019T121430Z-23875`). Before the reader learned the boolean, that gate passed
(the base's run `20261019T114043Z-2650`).

Two mutations are no evidence and are not cited above: dropping every resolver answer from the
provenance layer, and every ambiguous one, stopped early (exit 4) under the hundreds of claims each
fails; the narrower ambiguity mutation in its row replaced them.

## gh-ocannl-1310 mutation runs

The folded-gate reader (`Verdict_scan.folded_gate_census`) refuses a `Verdict` claim whose value has
a run-constant disjunct -- a value the configuration fixes, such as `on_cpu` -- beside one the test
computed. Every run used tools/mutation-run.sh on the named module and the focused verdict_ratchet
alias, on the reader as first pushed (the rows marked review round 1 to 5, and the Sys row's rerun, on
that round's reader), exited 1 on exactly the listed false claims, and restored the
source byte-for-byte with cmp; the baseline run `20261019T172927Z-24672` exited 0. "The name-gated
refusals" are the thirteen refusals whose gate is a name (all but the two if refusals and the
lazy-probe, host and settings ones).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A run-constant disjunct beside a computed one refuses the claim | `verdict_scan.ml`: no fold ever recorded | Failed: `refuses a negated backend gate folded into a claim's value`, every other refusal of this section, and the planted-refusal control | `20261019T172956Z-52554` |
| A claim's value is followed through a name into its right-hand side | `verdict_scan.ml`: the name arm of the disjunct split stops at the name | Failed: `refuses a fold bound to a name before the claim` | `20261019T173016Z-70412` |
| A name that is one disjunct is reported by its name, as a remedy's `~when_` spells it | `verdict_scan.ml`: the name always expanded | Failed: the name-gated refusals, whose expected gates then read as the expansion | `20261019T173035Z-92126` |
| `\|\|` splits a claim's value into disjuncts | `verdict_scan.ml`: no disjunction split | Failed: `refuses a backend gate that is itself a disjunct of the claim`; `refuses a gate written after the claim it folds`; every other refusal written with `\|\|`, and the planted-refusal control | `20261019T173055Z-19536` |
| Under a negation, `&&` splits | `verdict_scan.ml`: no conjunction split | Failed: `refuses a fold behind a negated conjunction`; `refuses a backend gate conjoined into an implication's antecedent`; and the p_none refusal | `20261019T173115Z-40862` |
| A conjunction does not split at the claim's own polarity | `verdict_scan.ml`: `&&` split at either polarity | Failed: `accepts a gate folded below a conjunction, which the claim checks in part everywhere` | `20261019T173135Z-63683` |
| `not` swaps the polarity it is read at | `verdict_scan.ml`: `not` keeps the polarity | Failed: the twelve refusals spelled with `not`, whose gates then print negated | `20261019T173154Z-82415` |
| An if whose else branch is the passing constant is a disjunction | `verdict_scan.ml`: that arm dropped | Failed: `refuses a fold spelled as an if whose else branch passes` | `20261019T173212Z-8967` |
| An if whose then branch is the passing constant is a disjunction | `verdict_scan.ml`: that arm dropped | Failed: `refuses a fold spelled as an if whose then branch passes` | `20261019T173231Z-29568` |
| An if splits only where a branch is the passing constant | `verdict_scan.ml`: any branch read as the passing constant | Failed: `accepts an if both of whose branches the test computes`, the then-branch refusal (whose gate then reads negated), and the corpus claim | `20261019T173248Z-45570` |
| What a configuration reader returns is run-constant | `verdict_scan.ml`: no configuration reader | Failed: every refusal but the host and settings ones, the planted-refusal control, and the corpus claim | `20261019T173306Z-68926` |
| The settings record is run-constant | `verdict_scan.ml`: `Utils.settings` a library value | Failed: `refuses a gate read off the settings record` | `20261019T173324Z-92785` |
| Every value of Sys is run-constant (review round 1) | `verdict_scan.ml`: only `Sys.win32` | Failed: `refuses a fold read off any value of Sys` | `20261019T180005Z-40045` |
| What the source writes into a cell is a value it holds (review round 1; rerun on round 2's reader) | `verdict_scan.ml`: writes not followed | Failed: `refuses a gate a later assignment writes into a ref`; and the assigned-over refusal | `20261019T181744Z-96759` |
| A cell that ever holds a run-constant is a gate, whatever order it is written in (review round 2) | `verdict_scan.ml`: a written cell joins its values | Failed: `refuses a ref that ever holds a run-constant, whatever overwrites it`; `refuses a gate assigned over a ref the test initialized`; and the ref-write refusal | `20261019T181803Z-5963` |
| A match with a passing case is a disjunction over its scrutinee (review round 2) | `verdict_scan.ml`: that arm dropped | Failed: `refuses a fold spelled as a match on the backend with a passing case` | `20261019T181824Z-15831` |
| A match splits only where a case is the passing constant (review round 2) | `verdict_scan.ml`: every match read as having a passing case | Failed: `accepts a match on the backend every case of which the test computes`, and the corpus claim | `20261019T181843Z-24194` |
| A write through an alias of a cell is a write into the cell (review round 3) | `verdict_scan.ml`: the write keyed by the name written | Failed: `refuses a gate written through an alias of the ref` | `20261019T183310Z-13614` |
| A function-case predicate is a match over the element, guards included (review round 3) | `verdict_scan.ml`: each case's body read alone | Failed: `refuses a fold in a function-case predicate's guard` | `20261019T183329Z-22037` |
| Cases whose patterns all match anything select by their guards alone (review round 3) | `verdict_scan.ml`: the scrutinee always read | Failed: `refuses a fold in a match guard whose patterns match anything`; the function-case refusal | `20261019T183349Z-36660` |
| A qualified path into a module of the source is that module's binding (review round 4) | `verdict_scan.ml`: such a path read as a library value | Failed: `refuses a gate a module of the source binds`; `accepts a value of a module the source names Sys` | `20261019T184759Z-25577` |
| A try is its body's and its handlers' (review round 4) | `verdict_scan.ml`: every try computed | Failed: `refuses a gate a try computes from the configuration` | `20261019T184818Z-33931` |
| A field of a record the source writes out is that field's value (review round 4) | `verdict_scan.ml`: a field read as its whole record | Failed: `refuses a gate read off a field of a record that also holds the test's data` | `20261019T184838Z-42320` |
| A try's body and handlers are disjuncts of the claim (review round 5) | `verdict_scan.ml`: a try left whole | Failed: `refuses a fold inside a protected expression` | `20261019T185957Z-49678` |
| A module member is classified as its binding is, writes included (review round 5) | `verdict_scan.ml`: a member's writes not joined | Failed: `refuses a gate a module of the source writes into its cell` | `20261019T190027Z-64569` |
| Context's device and backend reports are configuration readers (review round 5) | `verdict_scan.ml`: `codegen_capabilities` not a reader | Failed: `refuses a gate read off the backend's codegen capabilities` | `20261019T190047Z-73130` |
| A gated claim's gate makes a copy of its own negation unreachable (review round 1) | `verdict_scan.ml`: the gate's disjuncts not discounted | Failed: `accepts a gated claim whose value repeats its own gate`; `accepts a gated_all whose predicate repeats a conjunct of its gate` | `20261019T180056Z-65750` |
| A Sys host value is run-constant | `verdict_scan.ml`: no value of Sys (rerun on the round-1 reader) | Failed: `refuses a host gate folded into a claim's value`, and the any-value and ref-write refusals | `20261019T175949Z-31538` |
| A library call over run-constant and constant arguments is run-constant | `verdict_scan.ml`: every library call computed | Failed: every refusal but the host and settings ones, and the planted-refusal control | `20261019T173400Z-33261` |
| A library call over constants alone is the test's computation | `verdict_scan.ml`: such a call is constant | Failed: the fifteen refusals whose computed disjunct is such a call (a fresh context, and what reads it), and the planted-refusal control | `20261019T173419Z-50437` |
| A parameter or pattern variable is the test's own | `verdict_scan.ml`: such a name is constant | Failed: the four refusals whose computed disjunct reads a predicate's parameter | `20261019T173437Z-70328` |
| A value that reads the test's computation is the test's, though it reads a run-constant too | `verdict_scan.ml`: a run-constant part dominates a computed one | Failed: `accepts a disjunct computed from the program though it read the backend on its way`; `accepts an antecedent that compares the element under test with the backend` | `20261019T174037Z-83383` |
| A name is run-constant as its right-hand side is | `verdict_scan.ml`: every bound name computed | Failed: every refusal but the host and settings ones, the planted-refusal control, and the corpus claim | `20261019T173456Z-95076` |
| A lazy value is its body's | `verdict_scan.ml`: `lazy` not read through | Failed: `refuses a gate read off a lazy hardware probe` | `20261019T173514Z-16520` |
| A field of a run-constant value is run-constant | `verdict_scan.ml`: a field not read through | Failed: the lazy-probe refusal (whose probe reads the limits' `mma` field), the settings refusal, and the corpus claim | `20261019T173533Z-31479` |
| A match over run-constant parts is run-constant | `verdict_scan.ml`: every match computed | Failed: `refuses a gate a match on the backend computes` | `20261019T173551Z-46815` |
| A quantified claim's predicate body is read | `verdict_scan.ml`: no function body read | Failed: `refuses a fold in a quantified claim's predicate`; the named-predicate, p_none and conjoined-antecedent refusals | `20261019T173609Z-63764` |
| A predicate a name is bound to is followed | `verdict_scan.ml`: the name arm reads no body | Failed: `refuses a fold in a predicate a name is bound to` | `20261019T173628Z-83750` |
| p_none's element passes where its predicate is false | `verdict_scan.ml`: `p_none` read at the positive polarity | Failed: `refuses a fold in p_none's predicate, whose element passes where it is false` | `20261019T173646Z-1643` |
| A format's boolean is its last positional argument | `verdict_scan.ml`: `pf` read at its second | Failed: `refuses a fold in a computed-label claim` | `20261019T173705Z-12278` |
| A gated boolean is read | `verdict_scan.ml`: `gated` dropped from the slots | Failed: `refuses a fold in a gated boolean, beside its own gate`, and the corpus claim that the reader judges every Claims member | `20261019T173722Z-23784` |
| A connective the source rebinds is not split | `verdict_scan.ml`: connectives read by spelling alone | Failed: `does not split a disjunction whose connective the source rebinds` | `20261019T173740Z-42409` |
| Only Verdict's claims are read | `verdict_scan.ml`: every ownership read | Failed: `does not read a claim name the source binds itself` | `20261019T173759Z-62193` |
| A fold past an open of another module is ambiguous | `verdict_scan.ml`: every fold certain | Failed: `marks a fold past an open of another module ambiguous` | `20261019T173816Z-75339` |
| Only a disjunct the test computed makes a run-constant one a fold | `verdict_scan.ml`: any disjunct that is not run-constant does | Failed: `accepts a disjunct that is a library constant, which the test did not compute` | `20261019T173833Z-83725` |
| A claim about the configuration alone is no fold | `verdict_scan.ml`: no computed disjunct required | Failed: `accepts a claim about the configuration alone`, the library-constant near miss, and the corpus claim | `20261019T173850Z-92043` |
| A finding refuses the run | `verdict_ratchet.ml`: the fold refusal never fails | Failed: `refuses a planted folded gate, and names a folded-gate reader that raised` | `20261019T173908Z-11432` |
| A reader that raises on a source that parses refuses the run | `verdict_ratchet.ml`: the raise never fails | Failed: the planted-refusal control | `20261019T173931Z-38938` |

The accepting neighbours no single mutation above turns red are exercised on every run:
`accepts the gated spelling of the same claim`;
`accepts a skip spelled as a branch`;
`accepts a ref the test alone writes`;
`accepts a field of a record that holds the test's data`;
`accepts a function-case predicate that selects on the element`;
`accepts an implication whose antecedent the test computed`.

The shipped shape, re-seeded into the corpus: in `test/operations/tile_mma_declines.ml`, one of
staging#1087's sites restored to its folded spelling (the per-chunk re-pack's declines-to-serial
claim, `p` over the disjunction with not on_cpu) failed the corpus claim that no claim folds a
run-constant gate into its value, naming tile_mma_declines.ml:253 and `on_cpu`, and nothing else
(run `20261019T173949Z-59137`). Before the conversion, a draft of the reader refused the 32 shipped
sites, and only them (run `20261019T165108Z-75301`); the rebase onto master brought one more
candidate, `cc_kept_library`'s claim that a library is kept where the configuration requests it,
which is a claim over the configuration alone and taught the reader the settings record.

## gh-ocannl-996 mutation runs

The folded-hatch half of the same reader (`Verdict_scan.folded_gate_census`'s `folded_hatches`)
refuses a `Verdict` claim whose value has a disjunct, at its passing polarity, that is a field or a
bare name spelled `contended`, `dispersed` or `unbatched` -- the timing instrument's run-time
verdicts about its own window -- beside one the test computed: the hatch belongs in the
`~unless` argument of `Verdict.p_unless` (or of a `gated` form), which records a bypass. Every run used
tools/mutation-run.sh on the named module and the focused verdict_ratchet alias, exited 1 on exactly
the listed false claims, and restored the source byte-for-byte; the `verdict_scan.ml` rows ran as
one batch against baseline `20261119T184446Z-72003`, the other two against their own
(`20261119T185228Z-25957`, `20261119T190030Z-6867`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A hatch disjunct beside a computed one refuses the claim | `verdict_scan.ml`: no leaf is a hatch | Failed: `refuses a contention hatch folded into a claim's value`; `refuses a hatch folded into a quantified claim's predicate, and a dispersed one`; `refuses a hatch folded into a hatched claim's own value`; `refuses a hatch a bare name carries`; and `refuses a planted folded hatch` | `20261119T184510Z-3693` |
| A bare name spelled as a hatch is one | `verdict_scan.ml`: only a field projection is a hatch | Failed: the bare-name refusal | `20261119T184805Z-87174` |
| Only a hatch at the claim's passing polarity is one | `verdict_scan.ml`: a hatch at either polarity | Failed: `accepts a negated hatch, which checks the claim exactly where it is contended` | `20261119T184557Z-63029` |
| A claim about contention alone is no fold | `verdict_scan.ml`: no computed disjunct required | Failed: `accepts a claim about contention itself`, and the corpus claim (the tree's own claims about contention, the stalled-window one over `burst.contended` among them) | `20261119T184649Z-21951` |
| A hatched claim's own value is read | `verdict_scan.ml`: `p_unless` dropped from the slots | Failed: the hatched-claim refusal, and the corpus claim that the reader judges every Claims member | `20261119T184853Z-41042` |
| A finding refuses the run | `verdict_ratchet.ml`: the hatch refusal never fails | Failed: the planted-refusal control | `20261119T185324Z-14032` |

The accepting neighbour no single mutation above turns red is exercised on every run:
`accepts a hatch taken as the claim's argument`.

The shipped shape, re-seeded into the corpus: in `test/operations/autotune_timing_modes.ml`, the
64-batch dispatch-cap claim restored to its folded spelling (`p` over the disjunction of
`que.contended` and the cap)
failed the corpus claim that no claim folds a run-time hatch into its value, naming that site and
`que.contended`, and nothing else (run `20261119T190114Z-78730`).

## gh-ocannl-1303 mutation runs

The gate reader's residue from staging#1089's review (ahrefs/ocannl#1303): its collection-module
functions became a closed table (`Verdict_scan.collection_functions`) whose unlisted members are
refused rather than read by a name-prefix guess, and in-place filters and maps are writers; a
callee is followed through the `let`s that rename it; an opened local structure's exports keep their
definitions; a match pattern's name is a part of the component it takes apart; and only a write
that may run before the claim is followed. Every
run used tools/mutation-run.sh on the named module and the focused verdict_ratchet alias, exited 1
on exactly the listed false claims, and restored the source byte-for-byte with cmp; the baseline
run `20261019T200705Z-70844` exited 0.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A population that reaches an unlisted collection-module function is refused | `verdict_scan.ml`: the population side's unlisted call not reported | Failed: `names a collection-module function the table does not list instead of guessing`, and the planted-refusal control, whose unlisted fixture it is | `20261019T200755Z-22996` |
| A gated boolean that reaches an unlisted collection-module function is refused | `verdict_scan.ml`: the boolean side's unlisted call not reported | Failed: `names an unlisted quantifier-position function of a gated boolean` | `20261019T200836Z-76185` |
| An unlisted function handed a mutable container may write into it | `verdict_scan.ml`: unlisted calls on a mutable module not recorded | Failed: `names an unlisted function handed a mutable container the population reads` | `20261019T200954Z-53873` |
| An in-place filter writes what its predicate reads into its container | `verdict_scan.ml`: `filter_keys_inplace` dropped from the writers' row (left unlisted, its write reads as an unlisted call) | Failed: `refuses a gate read off the set an in-place filter keeps the population's keys by` | `20261019T201015Z-98952` |
| A callee is resolved through the `let`s that rename it | `verdict_scan.ml`: an aliased callee not followed | Failed: `follows a collection function through a value alias`; `follows a quantifier of a gated boolean through a value alias`; `refuses a gate read off a value pushed through a writer's value alias` | `20261019T201837Z-46559` |
| An opened local structure's exports denote their definitions | `verdict_scan.ml`: an open of a structure binds its exports as fresh locals | Failed: `follows a Verdict alias a local module exports through an open of it` | `20261019T202035Z-82757` |
| A match pattern's name is a part of the component it takes apart, not the whole literal scrutinee | `verdict_scan.ml`: every name a case binds is a part of the whole scrutinee | Failed: `accepts a backend gate beside a population a match takes apart from a literal pair`; `refuses a gate read off the literal record field a match takes the population from` (a field the population side never reads, so the whole record yields nothing); `accepts a backend gate beside a population a match takes from a constructor payload`; `accepts a backend gate beside a gated boolean a match takes apart from a literal pair` | `20261019T202621Z-93594` |
| A scrutinee is followed through the names that bind it to its literal | `verdict_scan.ml`: a scrutinee name not followed | Failed: accepts a backend gate beside a population a match takes apart from a literal pair, and the literal-record-field refusal | `20261019T202644Z-19743` |
| A name in a tuple component's place is a part of that component | `verdict_scan.ml`: a literal tuple's components bind nothing | Failed: `refuses a gate read off the component a match takes the population from` | `20261019T202503Z-33678` |
| Only a write that may run before the claim is followed | `verdict_scan.ml`: every write precedes every claim | Failed: `accepts a gate on a value written into the population only after the claim`; `accepts a gate on a value written after the one call of the function making the claim`; `accepts a gate on a value written after the iteration whose callback makes the claim` | `20261019T203621Z-73269` |
| A function handed to a collection-module function runs synchronously, as a loop | `verdict_scan.ml`: no callback is synchronous | Failed: accepts a gate on a value written after the iteration whose callback makes the claim | `20261019T203337Z-29970` |
| A function handed to a collection-module function is a loop only in a position that function calls before it returns | `verdict_scan.ml`: every function handed to a collection-module function is a callback | Failed: `refuses a gate on a value written before a claim a collection stores is called`; `refuses a gate on a value written before a claim a Stdlib collection stores is called` | `20261019T204737Z-19119` |
| A local function its name calls exactly once runs at that call | `verdict_scan.ml`: no function is once | Failed: accepts a gate on a value written after the one call of the function making the claim | `20261019T203400Z-56779` |
| A point in a once function is placed in the frames of its call | `verdict_scan.ml`: a once frame skipped, its point left in its lexical frames | Failed: `refuses a gate on a value written after a once-called claim inside the loop calling it` | `20261019T203422Z-81920` |
| A write and a claim in one repeating frame may run in either order | `verdict_scan.ml`: a shared frame not read | Failed: `refuses a gate on a value written after the claim in the loop that repeats it`; refuses a gate on a value written after a once-called claim inside the loop calling it | `20261019T203445Z-99022` |
| A claim in a frame that may run later than the write follows it | `verdict_scan.ml`: the claim's own deferred frames not read | Failed: `refuses a gate on a value written between two calls of the function making the claim`; `refuses a gate on a value written before a lazy claim is forced`; `refuses a gate on a value written after an expect test making the claim` | `20261019T203507Z-10140` |
| `lazy` is deferred | `verdict_scan.ml`: no frame for lazy, binding operators and objects | Failed: refuses a gate on a value written before a lazy claim is forced | `20261019T203529Z-22077` |
| An extension's payload is deferred | `verdict_scan.ml`: no frame for an extension | Failed: refuses a gate on a value written after an expect test making the claim | `20261019T203551Z-45983` |
| An aliased collection function's module is resolved in the scope the alias was defined in | `verdict_scan.ml`: the module resolved at the call site | Failed: `accepts a gate on a value written after an aliased iteration whose module is later shadowed` | `20261019T210419Z-87576` |
| A local structure's export keeps the denotation its declaration gave it | `verdict_scan.ml`: a later open in the structure re-denotes its exports | Failed: `follows a Verdict alias a local module exports past a later open of a same-named value` | `20261019T210440Z-3843` |
| A recursive module shadows its name for the structure's later exports | `verdict_scan.ml`: a recursive module leaves the scope unchanged | Failed: `accepts a gate beside an alias a local module exports past its own recursive List` | `20261019T210501Z-20024` |
| A for loop's bounds are outside its repeating frame | `verdict_scan.ml`: the whole for expression is the Loop | Failed: `accepts a gate on a value written after a claim in a for loop's bound` | `20261019T210522Z-32834` |
| A binding operator's operands are outside its deferred frame | `verdict_scan.ml`: the whole let+ expression is Deferred | Failed: `accepts a gate on a value written after a claim in a binding operator's operand` | `20261019T210543Z-57617` |
| A body enters its frame before the body itself is placed | `verdict_scan.ml`: no body frame | Failed: `refuses a gate on a value written after a binding operator whose body makes the claim`; refuses a gate on a value written after the claim in the loop that repeats it | `20261019T210605Z-78152` |
| Only a complete application calls the callback it is handed | `verdict_scan.ml`: a partial application calls its callback | Failed: `refuses a gate on a value written before a partially applied iteration's callback runs` | `20261019T212151Z-85295` |
| A pipeline is read as the application it spells for completeness | `verdict_scan.ml`: a pipeline not normalized | Failed: `accepts a gate on a value written after a piped iteration whose callback makes the claim` | `20261019T212228Z-4983` |
| Operands evaluated in an unspecified order may run either way | `verdict_scan.ml`: no unordered operands | Failed: `refuses a gate on a value written in an argument evaluated in unspecified order beside the claim` | `20261019T212253Z-24935` |
| A conjunction's operands are ordered | `verdict_scan.ml`: a conjunction's operands are unordered | Failed: `accepts a gate on a value written in the right operand of a conjunction after the claim` | `20261019T212318Z-44833` |
| An unlisted collection-module function the gate reaches is reported | `verdict_scan.ml`: the gate side's unlisted call not reported | Failed: `names an unlisted function the gate reaches` | `20261019T212341Z-59598` |
| A rebound conjunction is an application with unordered operands | `verdict_scan.ml`: a conjunction is ordered whatever binds it | Failed: `refuses a gate on a value written in an operand of a rebound conjunction` | `20261019T214029Z-14312` |
| A writer's effect takes place once its arguments are evaluated | `verdict_scan.ml`: a write takes effect where the writer starts | Failed: `accepts a gate on a value a writer stores once its argument making the claim is evaluated` | `20261019T214054Z-43584` |
| A claim in a callback the writer calls may precede the write | `verdict_scan.ml`: no callback inside the writer | Failed: `refuses a gate on a value written by a writer whose callback makes the claim` | `20261019T214120Z-81788` |
| An unqualified listed function under an open of a collection module is the module's | `verdict_scan.ml`: an open of a collection module brings nothing in | Failed: `follows a collection function a local open of List brings in` | `20261019T214149Z-16012` |
| A name bound inside the open is the source's own | `verdict_scan.ml`: an open's names shadow the bindings inside it | Failed: `accepts a gate beside a helper bound inside an open of List under a listed name` | `20261019T214216Z-51479` |
| A counter's increment is written into its table | `verdict_scan.ml`: the by label not written | Failed: `refuses a gate read off the increment a hash table counter is bumped by` | `20261019T214246Z-87343` |
| An open of a module the reader cannot read ends an older collection open's claim on unqualified names | `verdict_scan.ml`: no barrier | Failed: `accepts a gate beside a helper an unknown open brings in after an open of List` | `20261019T221053Z-22983` |
| A structure's binding group evaluates its right-hand sides in an unspecified order | `verdict_scan.ml`: structure-level groups not in the unordered census | Failed: `refuses a gate on a value written in a top-level binding beside the claim's` | `20261019T221127Z-65764` |
| A removal from a mutable container writes into it | `verdict_scan.ml`: remove and remove_multi plain selectors | Failed: `refuses a gate read off the key removed from the hash table the population reads` | `20261019T222502Z-61335` |
| A mutable field assignment writes into the record, which is then not taken apart as its literal | `verdict_scan.ml`: a field assignment not recorded | Failed: `refuses a gate read off the value a mutable field of a matched record is set to` | `20261019T222528Z-87077` |
| A field write reaches only the field it writes when the record is taken apart | `verdict_scan.ml`: a field write is a write of the whole record | Failed: `accepts a gate read off a value written into another field of the matched record` | `20261019T224420Z-3439` |
| A writer handed its container alone is partially applied, and refused | `verdict_scan.ml`: an empty write recorded as nothing | Failed: `names a writer partially applied to the container the population reads` | `20261019T224443Z-21832` |
| A pipeline's absorbed application is written through once, not again on its own | `verdict_scan.ml`: the absorbed application read again as partially applied | Failed: refuses a gate read off a value piped into a writer | `20261019T224505Z-39998` |
| A writer whose value is bound to a name may be partially applied, and is refused | `verdict_scan.ml`: a name-bound writer read as complete | Failed: `names a writer bound to a name after some of its arguments` | `20261019T225518Z-73647` |
| A data-bearing label (`~sep`, `~with_`, `~replacement`) builds the population | `verdict_scan.ml`: the new data labels dropped | Failed: `refuses a gate read off the separator interspersed into the population` | `20261019T230955Z-24490` |
| A membership test quantifies over its collection | `verdict_scan.ml`: mem a plain selector | Failed: `refuses a gate that closes on the collection a gated membership claim ranges over` | `20261019T231018Z-49607` |
| A predicate true or false of a collection as a whole quantifies over it | `verdict_scan.ml`: the containment and order predicates do not quantify | Failed: `refuses a gate that closes on the string a gated containment claim reads` | `20261019T232515Z-88755` |
| An open of a local structure brings in the modules it exports | `verdict_scan.ml`: an open brings its values alone | Failed: `follows a collection module a local module exports through an open of it` | `20261019T232536Z-99591` |
| A module path into a local structure resolves through the modules it exports | `verdict_scan.ml`: a path into a local structure is another module | Failed: `follows a collection module a local module exports through a path into it` | `20261019T232557Z-17040` |
| A predicate's labelled collection is quantified over | `verdict_scan.ml`: the of_ label dropped | Failed: `refuses a gate that closes on the labelled collection a gated subset claim reads` | `20261019T233904Z-59201` |
| An update builds its result from the key it inserts | `verdict_scan.ml`: update a selector with a callback | Failed: `refuses a gate read off the key a map update inserts into the population` | `20261019T233926Z-71503` |
| A record update's given field is its component | `verdict_scan.ml`: a record with a base not taken apart | Failed: `refuses a gate read off a field a matched record update gives`; refuses a gate read off the base of a matched record update for a field it leaves | `20261019T234114Z-65972` |
| A field a record update leaves is a part of its base | `verdict_scan.ml`: such a field a part of the whole scrutinee | Failed: `refuses a gate read off the base of a matched record update for a field it leaves` | `20261019T234135Z-81988` |
| A data-producing callback under another label (combine, get_key, finish) builds the population | `verdict_scan.ml`: those labels dropped | Failed: `refuses a gate read off the value a merge's combining callback returns` | `20261019T235614Z-8230` |
| UTF-8 validity quantifies over its string | `verdict_scan.ml`: is_valid_utf_8 a pattern test | Failed: `refuses a gate that closes on the string a gated validity claim reads` | `20261019T235636Z-25376` |
| A callback's optional parameter is a part of its default | `verdict_scan.ml`: the default dropped | Failed: `refuses a gate read off the default of a callback's optional parameter` | `20261019T235658Z-39149` |
| The reference primitives qualified by a standard library are followed as unqualified ones | `verdict_scan.ml`: a qualified primitive is another module's function | Failed: `refuses a gate read off the initializer of a qualified Stdlib reference` | `20261020T001533Z-48552` |

## gh-ocannl-1292 mutation runs

The claim readers over one source and the syntax matrix's per-cell reader classify a failure
through `Test_scan.Scan_attempt`: a source that does not parse is reported by name, an exception
from one that parses is the reader's own defect, named as such. Each run used tools/mutation-run.sh
on `verdict_ratchet.ml` and the focused verdict_ratchet alias, exited 1 on exactly the listed false
claims, and restored the source byte-for-byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A claim reader that raises on a source that parses refuses as a reader defect | `verdict_ratchet.ml`: the raised arm of `read_claims` reports nothing | Failed: `a claim reader's exception on a source that parses reaches the scanner-defect refusal, not the parse one` | `20261019T223808Z-39359` |
| A matrix cell whose reader raises reads as a reader defect | `verdict_ratchet.ml`: `matrix_cell_helpers` classifies a raise as a parse failure | Failed: `a syntax matrix cell whose reader raises reads as a reader defect, not a parse failure` | `20261019T223830Z-62902` |

## gh-ocannl-1224 mutation runs

The tolerance reader (`Verdict_scan.tolerance_census`) refuses a Verdict parity claim (`p_all2`,
`pf_all2`, `pass_fail_all2`) whose `~f` predicate hand-rolls a float tolerance -- a function applying
`abs` to a difference, inline or through a name its scope binds to one -- since `Verdict.p_close`
names a failure's worst cell and a bare `false` does not. Each run used tools/mutation-run.sh on the
named module and the focused verdict_ratchet alias, exited 1 on exactly the listed false claims, and
restored the source byte-for-byte. Each run's baseline exited 0 (`20261020T074259Z-75071`,
`20261020T074352Z-54285`, `20261020T074446Z-41902`, `20261020T074535Z-34295`,
`20261020T074637Z-12691`, `20261020T074730Z-66560`, `20261020T074918Z-30841`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A function applying abs to a difference is a hand-rolled tolerance | `verdict_scan.ml`: no subtraction recognized under an abs | Failed: `refuses an inline abs-of-difference predicate in an opened p_all2`, `refuses a predicate bound to a tolerance function, in each parity form`, `refuses a partially applied tolerance function and a renaming of one`, `refuses a planted hand-rolled tolerance, and names a tolerance reader that raised` | `20261020T074316Z-2989` |
| A predicate name is read through the binding its scope gives it | `verdict_scan.ml`: a bound name never resolves | Failed: refuses a predicate bound to a tolerance function, in each parity form; refuses a partially applied tolerance function and a renaming of one | `20261020T074419Z-95282` |
| A partial application of a tolerance function is one | `verdict_scan.ml`: an applied name not followed | Failed: refuses a partially applied tolerance function and a renaming of one | `20261020T074511Z-90239` |
| A name is a tolerance only through its binding, not by being a name | `verdict_scan.ml`: every unqualified predicate name read as a tolerance | Failed: `accepts an exact or bitwise parity predicate, which has no tolerance to name`, does not read a predicate name a later binding takes over, and the corpus claim | `20261020T074704Z-33925` |
| A later binding of a name replaces what it denoted | `verdict_scan.ml`: a name once bound to a tolerance stays one | Failed: `does not read a predicate name a later binding takes over` | `20261020T074756Z-99032` |
| Only Verdict's parity claims are read | `verdict_scan.ml`: every callee of a parity name read as Verdict's | Failed: `does not read a p_all2 the source binds itself` | `20261020T074609Z-91663` |
| A tolerance reader that raises on a source that parses refuses as a reader defect | `verdict_ratchet.ml`: the raised arm of `read_tolerances` reports nothing | Failed: refuses a planted hand-rolled tolerance, and names a tolerance reader that raised | `20261020T074933Z-67188` |

## gh-ocannl-1449 mutation run

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Literal stdout trailer rows go through the shared printer | `verdict_scan.ml`: no literal recognized as a trailer, then qualified stdout forms left unread in a separate run | Failed: `refuses planted hand-rolled success trailers in literal stdout rows` | `20261119T154313Z-83525`, `20261119T161922Z-72006` |

## gh-ocannl-1794 mutation runs

The gate reader (`Verdict_scan.gate_census`) now reads leg claims too: an `in_leg`/`in_legf`
claim's gate is the `~when_` of the `Verdict.leg`/`Verdict.sub_leg` its `~leg` is bound to,
through every `sub_leg`'s outer leg, an `if`'s or `match`'s choice of leg (whose condition and
scrutinee are gates) and a local function's body; its population is what the claims its make
function makes range over, or, where it makes them through a helper, everything it hands that
helper. The population side now follows a data thunk (a lazy value and `Lazy.force`), for gated claims
too. The skip-list reader (`Verdict_scan.skip_list_census`) refuses a skip handed to an iteration,
a callback or loop that only skips, and a branch applying two or more skips. Every run used
tools/mutation-run.sh --batch on the named module and focused alias, and restored the source
byte-for-byte; each batch's baseline exited 0 (`20261102T201437Z-13361`, `20261102T201820Z-43104`, `20261102T201904Z-73198`, and for the three mutants first written with an unused variable, which failed to compile and were rewritten, `20261102T202100Z-97744` and `20261102T202144Z-26378`; the local review's four rows ran later, on baselines `20261102T204037Z-20472` and `20261102T204156Z-60315`, and PR review round 1's two on `20261102T211705Z-35891` and `20261102T211412Z-41369`, round 2's on `20261102T212700Z-82004`, round 3's on `20261102T213539Z-9742`, `20261102T213609Z-14810` and `20261102T213642Z-21837`, round 4's on `20261102T215019Z-6151` and `20261102T215052Z-27993`, round 5's on `20261102T220105Z-99979`, round 6's on `20261102T221136Z-53087` and `20261102T221105Z-47148`, round 7's on `20261102T222059Z-8616` and `20261102T222131Z-17079`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A leg claim is a gated claim | `verdict_scan.ml`: no callee resolves to a leg claim | Failed: `refuses a leg gate that tests its claims' own population for emptiness`; `refuses a leg gate a boolean claim's quantifier ranges over`; `names a leg handed in as a parameter uncompared rather than counting it read`; every other refusing leg control and both unread-leg controls, each named in its own row; and the corpus claim that the reader compared leg claims | `20261102T201446Z-17689` |
| A sub-leg's own gate is one of its gates | `verdict_scan.ml`: a `sub_leg` contributes only its outer leg's gates | Failed: `refuses a sub-leg gate read off the collection its claims' population is mapped from` | `20261102T202122Z-13487` |
| `Lazy.force` reads what the lazy holds | `verdict_scan.ml`: nothing forces | Failed: `refuses a gated claim's gate read off a lazy population`; refuses a leg gate that tests its claims' own population for emptiness; refuses a sub-leg gate read off the collection its claims' population is mapped from | `20261102T201512Z-32174` |
| A lazy value is its body's | `verdict_scan.ml`: the population side stops at `lazy` | Failed: refuses a leg gate that tests its claims' own population for emptiness; refuses a sub-leg gate read off the collection its claims' population is mapped from | `20261102T201535Z-43837` |
| A match's scrutinee picks the leg and is a gate | `verdict_scan.ml`: the scrutinee is not read | Failed: `refuses a leg a match picks on a scrutinee read off the population` | `20261102T201559Z-51543` |
| A local function's body is the leg it returns | `verdict_scan.ml`: a local function is not followed | Failed: `refuses a leg a local function builds from the population` | `20261102T201623Z-63760` |
| A make function with no claim in place makes one from what it hands a helper | `verdict_scan.ml`: no fallback population | Failed: `refuses a leg gate read off what a helper making the claim is handed` | `20261102T201646Z-72341` |
| A gate reads only what it spells | `verdict_scan.ml`: a leg gate is taken to read its whole population | Failed: `accepts a leg gated on a capability over a population built from the same program`; `accepts a sub-leg gated on an invariant its claims' population does not decide`; refuses a sub-leg gate read off the collection its claims' population is mapped from and refuses a leg gate read off what a helper making the claim is handed, whose readings then name every population binding; and the corpus claim, refusing about thirty sites' legs | `20261102T201710Z-88441` |
| An incomplete leg and stale-exemption count drift are refused | `verdict_scan.ml`: no unread leg reported; `verdict_ratchet.ml`: no count drift returned | Failed: `names a leg claim applied in part instead of counting it clean`; `refuses a leg claim it cannot complete, a planted hand-written skip list, a skip-list reader that raised, and a stale exemption` | `20261102T201733Z-3874`, `20261116T034356Z-413645` |
| A leg the reader cannot follow is reported uncompared | `verdict_scan.ml`: no uncompared leg reported | Failed: names a leg handed in as a parameter uncompared rather than counting it read | `20261102T201758Z-26046` |
| A match guard picks the leg and is a gate (local review) | `verdict_scan.ml`: guards not read | Failed: `refuses a leg a match guard picks on the population` | `20261102T204047Z-28668` |
| Both branches of a choice are read, an ancestor they share on each path (local review: one visited set across branches lost the second path) | `verdict_scan.ml`: an `if`'s else branch reads as unresolved, as a shared ancestor's second visit did | Failed: `reads a population gate on an outer leg both branches of a choice share` | `20261102T204111Z-43247` |
| An `in_legf` is complete only with its literal format's arguments and then its make function (local review) | `verdict_scan.ml`: the format's arity ignored | Failed: `names a formatted leg claim still awaiting its make function unread` | `20261102T204134Z-55744` |
| Only the make function is the claim's population, not the `~leg` or the label (PR review round 1) | `verdict_scan.ml`: the collector is registered at the `~leg` argument instead of the make function | Failed: `accepts a leg built in place, whose gate is no argument the make function hands a helper`; the refusing leg controls, whose make functions then go uncollected; and the corpus claim, `division_special_values`' in-place legs then read as their own population | `20261102T211727Z-44749` |
| A pipelined claim in a make function is the application it spells (PR review round 3) | `verdict_scan.ml`: the collector reads pipelines as written | Failed: `refuses a leg gate on the population a pipelined claim ranges over` | `20261102T213548Z-12034` |
| A helper's arguments are its claim's population on a path where no claim read in place runs (PR review round 4) | `verdict_scan.ml`: no two points sit on disjoint paths | Failed: `refuses a leg gate read off what a helper on one path is handed beside a claim on another` | `20261102T215028Z-14920` |
| A deferred function or lazy in a make function makes no claim of its own (PR review round 6) | `verdict_scan.ml`: the collectors run on inside deferred values | Failed: `refuses a helper's population gate beside a claim only a deferred function makes` | `20261102T221147Z-57646` |
| A leg claim nested in a make function is that make function's claim (PR review round 7) | `verdict_scan.ml`: a population reaches the innermost leg only | Failed: `refuses an outer leg's gate on the population a nested leg claim ranges over` | `20261102T222108Z-12927` |
| `Verdict.leg` and `Verdict.sub_leg` resolve as Verdict's | `verdict_callee.ml`: no leg constructor recorded | Failed: every refusing leg control above but the two unread-leg ones, both accepting leg controls, and the corpus claim that the reader compared leg claims: each leg then reads as uncompared | `20261102T201842Z-60598` |

The skip-list reader's cases are `verdict_scan_cases`' skip-list rows, run under the
`runtest-verdict_scan_cases` alias:

| Mechanism | Mutation | Cases that failed | Run |
|---|---|---|---|
| A skip handed to an iteration is a skip list | `verdict_scan.ml`: a skip handed as a value is not read | an iteration handed a skip | `20261102T201915Z-84868` |
| A callback that only skips is one | `verdict_scan.ml`: a callback's body is not read | a callback that only skips | `20261102T201926Z-99562` |
| Two skips in one branch are a run | `verdict_scan.ml`: a run needs three | a branch running two literal skips; a match case running two skips through a per-test partial skip | `20261102T201937Z-12253` |
| A `skipped` its scope binds to something else is no skip | `verdict_scan.ml`: every `skipped` is a skip | a local function that only shares the name (a parameter named `skipped` is passed over by the applied-skips rule instead: only an applied skip counts inside a callback) | `20261102T202157Z-36567` |
| A loop body that only skips is a skip list | `verdict_scan.ml`: loop bodies not read | a loop body that only skips | `20261102T201951Z-30851` |
| A nested branch is judged on its own | `verdict_scan.ml`: a branch counts the skips of the branches nested in it | a nested branch, judged on its own | `20261102T202003Z-47482` |
| A callback that evaluates its claim on one side of the gate is no skip list | `verdict_scan.ml`: evaluating claims not counted | a loop whose callback evaluates on one side of its gate and skips on the other | `20261102T202208Z-44233` |
| Another module's `skipped` is no skip (local review) | `verdict_scan.ml`: every qualified `skipped` is a skip | another module's skipped | `20261102T204207Z-65992` |
| An `open` may shadow a skip alias, which the resolver then decides (PR review round 1) | `verdict_scan.ml`: an open binds nothing in the alias scope | a skip alias a local open shadows with another skipped | `20261102T211421Z-48647` |
| An open of a standard library shadows no skip alias (PR review round 2) | `verdict_scan.ml`: every open defers `skipped` to the resolver | a skip alias past an open of a standard library | `20261102T212708Z-84233` |
| Only an argument a collection function calls back is iterated (PR review round 2) | `verdict_scan.ml`: every argument of a collection function read as called back | a skip callback a collection stores rather than calls | `20261102T212719Z-86797` |
| A collection module is resolved through the source's module bindings (PR review round 3) | `verdict_scan.ml`: the module read by its spelling | an iteration through a module alias of a collection; a source's own List module, which only stores its callback | `20261102T213652Z-24405` |
| A function value inside a callback or loop body is deferred (PR review round 3) | `verdict_scan.ml`: nested functions read as run | a function value a loop body only builds | `20261102T213622Z-19085` |
| A partial collection application stores its callback (PR review round 4) | `verdict_scan.ml`: completeness not checked | a partial iteration, which stores its skip callback | `20261102T215102Z-32306` |
| A pipelined iteration is the application it spells (PR review round 5) | `verdict_scan.ml`: pipelines read as written | an iteration written as a pipeline | `20261102T220114Z-5289` |
| A lazy inside a callback or loop body is deferred (PR review round 5) | `verdict_scan.ml`: lazies read as forced | a lazy a loop body only builds | `20261102T220125Z-10029` |
| A lazy sequence's builders do not call back; its consumers do (PR review round 6) | `verdict_scan.ml`: every Seq function read as calling back | a lazy sequence a map only builds | `20261102T221114Z-49706` |
| A skip runs where it is handed its label (PR review round 7) | `verdict_scan.ml`: a partial skip counted as run | a partial skip a loop body only builds | `20261102T222141Z-19889` |
| A lazy in a branch is deferred, as in a callback (PR review round 7) | `verdict_scan.ml`: branch counting reads lazies as run | a lazy a branch only builds | `20261102T222153Z-22786` |
| An Option iteration runs at most once | `verdict_scan.ml`: Option read as a collection iteration | an Option iteration, which runs at most once | `20261102T202018Z-64542` |

## gh-ocannl-1893 mutation runs

The leg reader resolves a leg or a make function passed as a parameter at the applications of its
function in the source, one comparison per application; follows a make function given by name to
its definition; runs a local function or lazy a make function applies or forces; and compares a
`gated_*` claim inside a named function once per application. Each leg call-site row also states how
many leg claims were compared. Every run used tools/mutation-run.sh --batch on
`test/support/verdict_scan.ml` with the focused alias, on a green baseline (`20261116T163843Z-9021`), and
restored the source byte for byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A leg parameter is its applications' arguments | `verdict_scan.ml`: a parameter on a leg's way stays unresolved | Failed: `refuses a leg a helper is handed, gated by its caller on the population it hands in`; `accepts a leg a helper is handed, gated by its caller on an invariant`; `refuses a positional leg parameter gated at its application`; `refuses an optional leg parameter one application supplies and another defaults`; `refuses a leg passed through two helpers`; `refuses the one offending application of a helper applied twice`; `refuses a make function a helper is handed, whose population its caller's gate reads`; and the other leg call-site rows whose leg is a parameter, each then uncompared, among them terminates on a helper that passes its leg back to itself | `20261116T163901Z-25677` |
| Each resolution is compared under its own applications | `verdict_scan.ml`: every resolution compared with no application chosen | Failed: `accepts a helper applied twice whose gates each read only the other call's rows` | `20261116T164023Z-82525` |
| A claim is compared under each chain of applications reaching its enclosing function (local review round 2) | `verdict_scan.ml`: a leg comparison seeded with no chain | Failed: `accepts a helper building its own leg, applied twice with each gate reading the other's rows` | `20261116T174324Z-62202` (baseline `20261116T174306Z-50256`; the forwarding row's control fails too) |
| A leg a helper builds from its own parameter reads its callers' arguments (local review round 2) | `verdict_scan.ml`: a parameter's arguments not followed | Failed: `refuses a helper building its own leg from a gate its caller reads off the rows`, with the rows of the parameter-following mutation above | `20261116T174506Z-33517` |
| A chain follows a forwarded parameter up through its callers (local review round 2) | `verdict_scan.ml`: a chain stops at the first application | Failed: `accepts a forwarding helper applied twice with each gate reading the other's rows` | `20261116T174407Z-97506` |
| A leg claim nested in a replayed make function keeps the collectors (PR review round 2) | `verdict_scan.ml`: the collectors pause in a nested leg's make function during a replay | Failed: `refuses a make function given by name whose nested leg claims the gated population` | `20261116T185915Z-32806` (baseline `20261116T185855Z-20100`) |
| A pattern takes apart the one argument a parameter is read under (PR review round 2) | `verdict_scan.ml`: a parameter's literal not followed | Failed: `accepts a gated wrapper taking apart a tuple its caller hands in` | `20261116T190011Z-62216` |
| A nested leg's make function given by name is replayed with the collectors (PR review round 8) | `verdict_scan.ml`: only a nested make function written in place is live | Failed: `refuses a nested leg's make function given by name inside a replayed make function` | `20261116T205309Z-7897` (baseline `20261116T205252Z-99793`) |
| A leg's resolutions are bounded (PR review round 8) | `verdict_scan.ml`: no bound on resolutions | Failed: `names a leg uncompared past the bound on the choices of applications it passes through` | `20261116T205350Z-20101` |
| A function spelled other than as an applied callee is not resolved | `verdict_scan.ml`: no escape check | Failed: `names a leg uncompared whose helper is also handed on as a value` | `20261116T164108Z-27757` |
| A leg passed back to its own function adds no gate | `verdict_scan.ml`: the cycle reads as unresolved | Failed: `terminates on a helper that passes its leg back to itself` | `20261116T164155Z-61920` |
| A make function given by name is its definition | `verdict_scan.ml`: a named make function not followed through its `let` | Failed: `refuses a make function given by name whose population the leg's gate reads`; `accepts a make function given by name under an invariant gate` | `20261116T164239Z-94253` |
| A make function passed as a parameter is its applications' arguments | `verdict_scan.ml`: a make parameter not resolved | Failed: refuses a make function a helper is handed, whose population its caller's gate reads | `20261116T164321Z-32077` |
| A local function or lazy a make function runs is its run code | `verdict_scan.ml`: no deferred value replayed | Failed: `refuses a make function whose local function it applies claims the gated population`; `refuses a make function whose local lazy it forces claims the gated population` | `20261116T164405Z-96070` |
| A local function a make function runs takes that application's arguments (local review) | `verdict_scan.ml`: the body replayed in its definition's scope | Failed: `refuses a make function whose local function is handed the gated population` | `20261116T172759Z-4719` (baseline `20261116T172738Z-91350`) |
| A `function` local helper a make function applies is its run code (PR review round 5) | `verdict_scan.ml`: only a helper with a plain body is replayed | Failed: `refuses a make function whose function-case local helper claims the gated population` | `20261116T200035Z-68840` (baseline `20261116T200017Z-54758`) |
| A `function` local helper's pattern takes apart the argument it is applied to (PR review round 6) | `verdict_scan.ml`: the cases replayed with the implicit argument unbound | Failed: `refuses a make function whose function-case local helper is handed the gated population` | `20261116T202220Z-43003` (baseline `20261116T202202Z-21771`) |
| A deferred value a make function never runs makes no claim | `verdict_scan.ml`: the collectors run on inside deferred values | Failed: `accepts a make function that never runs its local function claiming the population`; refuses a helper's population gate beside a claim only a deferred function makes | `20261116T163942Z-55810` |
| A parameter is followed into its applications' arguments on both sides | `verdict_scan.ml`: a parameter's arguments not followed | Failed: `refuses a gated wrapper whose caller's gate reads the population it hands in`; and the refusing leg call-site rows, whose populations then stop at the helper's parameter | `20261116T164452Z-48019` |
| A gated claim in a named function is compared once per application | `verdict_scan.ml`: one comparison with no application chosen | Failed: `accepts a gated wrapper applied twice whose gates each read only the other call's rows`; and the corpus claim, `placement_store`'s gated claim in a helper applied twice then refused by one call's gate meeting another's population | `20261116T164534Z-89969` |

The skip-list reader's deferred skip values are `verdict_scan_cases`' skip-list rows, run under the
`runtest-verdict_scan_cases` alias (baseline `20261116T164653Z-78465`; the two sequence rows ran again after the
cases' `Sequence` spelling changed, on baseline `20261116T170703Z-74375`):

| Mechanism | Mutation | Cases that failed | Run |
|---|---|---|---|
| A skip bound to a name of any spelling is a skip | `verdict_scan.ml`: only a `skipped` binding is a skip | a skip alias of another name handed to an iteration | `20261116T164717Z-3577` |
| A skip wrapper's application runs its skips | `verdict_scan.ml`: a wrapper's application runs nothing | a wrapper of two skips run in a branch; a wrapper of a wrapper run in a branch; a one-skip wrapper applied twice in a branch | `20261116T164741Z-27501` |
| A skip wrapper handed to an iteration is a skip handed there | `verdict_scan.ml`: a wrapper's name skips nothing as a callback | a one-skip wrapper handed to an iteration | `20261116T164801Z-44497` |
| A deferred value that evaluates a claim is no skip wrapper | `verdict_scan.ml`: its evaluating claims ignored | a wrapper that also evaluates a claim; a lazy that also evaluates a claim | `20261116T164826Z-65460` |
| A wrapper handed as a callback runs only where the call saturates it (local review) | `verdict_scan.ml`: saturation not checked | a two-parameter wrapper a map only applies in part | `20261116T172923Z-58444` (baseline `20261116T172842Z-36394`) |
| Only a complete application runs a wrapper | `verdict_scan.ml`: completeness not checked | a wrapper applied in part | `20261116T164846Z-84672` |
| A stored partial iteration is completed where its name is applied | `verdict_scan.ml`: an application of the name read as written | a partial iteration stored and applied later; a stored partial iteration applied through a pipeline | `20261116T164906Z-3127` |
| A forced lazy runs its skips | `verdict_scan.ml`: nothing forces | a lazy of two skips forced in a branch | `20261116T164925Z-21095` |
| A lazy forced through a wrapper keeps its identity (local review) | `verdict_scan.ml`: a wrapper's skips lose the lazy they run through | a lazy forced twice through a wrapper, which runs once | `20261116T172902Z-46656` (baseline `20261116T172842Z-36394`) |
| A lazy a wrapper allocates is a new cell per application (PR review round 2) | `verdict_scan.ml`: its identity outlives the application | a wrapper allocating its own lazy, applied twice in a branch | `20261116T190133Z-99295` (baseline `20261116T190107Z-45369`) |
| A `force` the source binds is not the lazy force (PR review round 2) | `verdict_scan.ml`: every unqualified `force` forces | a parameter named force, which is not the lazy force | `20261116T190202Z-59572` |
| A consumer consumes only its collection argument (PR review round 2) | `verdict_scan.ml`: every positional argument read as consumed | a lazy sequence a fold only carries as its accumulator | `20261116T190225Z-2112` |
| A comparator takes two elements (PR review round 2) | `verdict_scan.ml`: a comparator read as taking one | a comparator wrapper a sort runs | `20261116T190251Z-54932` |
| A named callback's skips are its whole body's, a `function`'s cases included (PR review round 3) | `verdict_scan.ml`: a named callback runs only what an application runs | a function-case wrapper handed to an iteration | `20261116T191905Z-74421` (baseline `20261116T191846Z-44485`) |
| `Lazy.force` is the standard library's only through the source's module bindings (PR review round 3) | `verdict_scan.ml`: every path ending in `Lazy.force` forces | a source's own Lazy, whose force is no lazy force | `20261116T191812Z-8877` (baseline `20261116T191747Z-66249`) |
| A sequence constructor's element is stored, not consumed (PR review round 4) | `verdict_scan.ml`: a constructor's element read as a sequence it is built from | a lazy sequence stored as another sequence's element | `20261116T194018Z-25610` (baseline `20261116T193959Z-16811`) |
| A stored iteration complete in one library's order only still awaits its collection (PR review round 4) | `verdict_scan.ml`: completion stops at either order's arity | a stored Stdlib iteration completed later | `20261116T194039Z-37166` |
| An application omitting an optional parameter runs its default (PR review round 5) | `verdict_scan.ml`: defaults not run | a wrapper whose omitted optional default skips | `20261116T200207Z-27025` (baseline `20261116T200140Z-7821`) |
| A named callback runs a default only where the stored arguments omit its label (PR review round 6) | `verdict_scan.ml`: a callback's defaults run whatever it is handed | a callback whose skipping optional default the stored arguments supply | `20261116T202320Z-90683` (baseline `20261116T202301Z-70657`) |
| A default's evaluating claims count only where the call omits it (PR review round 7) | `verdict_scan.ml`: a wrapper's defaults count toward its own evaluating claims | a wrapper whose evaluating default the stored arguments supply | `20261116T203712Z-17894` (baseline `20261116T203656Z-3191`) |
| A literal `?label:None` runs the default (PR review round 8) | `verdict_scan.ml`: every `?label:` argument supplies it | a wrapper whose skipping default a literal None leaves to run | `20261116T205449Z-46687` (baseline `20261116T205431Z-34858`) |
| A summary keeps at most the skip cap's skips (PR review round 9) | `verdict_scan.ml`: no cap | a doubling chain of wrappers, read up to the skip cap | `20261116T211220Z-10145` (baseline `20261116T211203Z-2409`) |
| A lazy runs once per branch | `verdict_scan.ml`: every force runs it | a lazy forced twice in a branch, which runs once | `20261116T164945Z-43669` |
| A consumer runs the callbacks of the lazy sequence it is handed | `verdict_scan.ml`: producers not carried to their consumer | a lazy sequence of skips a consumer runs; a lazy sequence of skips materialised | `20261116T165005Z-74800` |
| Which sequence functions consume is the table's | `verdict_scan.ml`: `count` dropped from the consuming group | a sequence consumer the table marks consuming | `20261116T170730Z-96728` |
| A sequence function that does not consume only builds | `verdict_scan.ml`: every sequence function runs its callback | a sequence transformation that only builds; a lazy sequence a map only builds | `20261116T170801Z-18157` |

## gh-ocannl-2286 mutation runs

The leg reader resolves a function's parameters at the applications other sources make of it, each
caller handed in by the ratchet's cross-source index and walked under positions of its own; and
follows a leg read from a record field, out of a destructured parameter, or from the element an
iteration hands its callback, to the literals it is taken from, one comparison per element. Each
row also states how many claims were compared, as the gh-ocannl-1893 rows do. Every run used
tools/mutation-run.sh --batch on `test/support/verdict_scan.ml` with the focused alias, on a green
baseline (`20261118T022430Z-49505`; the five local-review rows ran on baseline `20261118T021832Z-56833`, the submodule row's mutation again on `20261118T022245Z-89363` after its first spelling did not compile), and restored the source byte for byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Another source's applications are call sites | `verdict_scan.ml`: no caller walked | Failed: `refuses a leg another source hands a helper, gated by that caller on the rows it hands in`; `accepts a leg another source hands a helper, gated by that caller on an invariant`; `refuses the one offending application among two sources' applications of a helper`; `refuses a leg another source applies under an open of the helper's module`, each then uncompared; and the same-offset acceptance row named below | `20261118T022524Z-74314` |
| A caller's positions are its own | `verdict_scan.ml`: every caller parsed from position 0 | Failed: `accepts a caller's gate on its own rows beside the helper's like-named rows at the same offset` | `20261118T022616Z-98696` |
| A caller that may hide an application leaves the function uncompared | `verdict_scan.ml`: no spelling of the module read as hiding one | Failed: `names a leg uncompared whose module another source re-exports through an include`; and the wrapped-open and submodule rows named below | `20261118T022706Z-33697` |
| A function another source spells other than as an applied callee escapes | `verdict_scan.ml`: a qualified name not recorded as a use | Failed: `names a leg uncompared whose helper another source also hands on as a value` | `20261118T022810Z-59174` |
| A caller that does not parse leaves the function uncompared | `verdict_scan.ml`: an unparsed caller ignored | Failed: `names a leg uncompared whose helper's module a caller that does not parse may spell` | `20261118T022857Z-85582` |
| A leg read from a field is the record literal's field | `verdict_scan.ml`: a field not followed | Failed: `refuses a leg read from a field of a record literal gated on the population`; `accepts a leg read from a field of a record literal gated on an invariant` | `20261118T022952Z-14647` |
| A destructured parameter is a part of each argument | `verdict_scan.ml`: a destructured parameter not registered | Failed: `refuses a leg a helper destructures from the element of an iterated list gated on its rows`; `accepts a leg a helper destructures from the element of an iterated list gated on an invariant`; `refuses the one element of an iterated list whose leg is gated on its own rows`; and the two-element acceptance, record-update and field-write rows named below | `20261118T023101Z-75045` |
| An iteration's callback parameter is each element of a literal collection | `verdict_scan.ml`: no callback registered | Failed: the four iterated-list rows of the mutation above | `20261118T023145Z-8994` |
| Each element is compared under its own choice | `verdict_scan.ml`: every element read under any choice | Failed: `accepts two elements of an iterated list whose legs each gate on the other element's rows`; and the callback-own-leg row named below | `20261118T023228Z-50766` |
| A claim inside an element callback is compared once per element (local review) | `verdict_scan.ml`: no element choice for the callbacks enclosing a claim | Failed: `accepts a callback's own leg gated on one part of each element beside a claim on the other` | `20261118T021854Z-76751` |
| A field a record update leaves is taken from its base literal (local review) | `verdict_scan.ml`: an inherited field read as the whole base | Failed: `refuses a leg a helper destructures from a record update whose inherited rows its gate reads` | `20261118T021939Z-21110` |
| A destructured parameter's part keeps the field writes before the claim (local review) | `verdict_scan.ml`: the writes dropped | Failed: `refuses a helper's leg gated on the rows its caller writes into the record it destructures` | `20261118T022026Z-89331` |
| Only an open of the module itself is one the walk binds (local review) | `verdict_scan.ml`: any path spelling the module counts | Failed: `names a leg uncompared whose module a caller opens through another module's path` | `20261118T022117Z-31965` |
| A re-export leaves the submodules' functions uncompared too (local review) | `verdict_scan.ml`: only top-level functions marked | Failed: `names a leg uncompared in a submodule whose module another source re-exports` | `20261118T022331Z-10144` |
| The index reads a select arm as the module dune copies it to (PR review) | `verdict_ratchet.ml`: a module named by the file name up to its last dot | Failed: `the index reads each select arm as the module dune copies it to`; and the directory row below, whose arms then lose their spelled-elsewhere mark (tools/mutation-run.sh --batch on `verdict_ratchet.ml`, baseline `20261118T030030Z-48719`) | `20261118T030046Z-57413` |
| The index hands a caller to its own directory's module of the name, the rest to every one (PR review) | `verdict_ratchet.ml`: every caller handed to every source of the name | Failed: `the index hands a caller to its own directory's module of the name, and the rest to every one` | `20261118T030123Z-68818` |
| An iterated collection that is no literal leaves the leg uncompared | none: the boundary row, read by the rows above | `names a leg uncompared whose iterated collection is no literal` stays green under every mutation | the runs above |

## gh-ocannl-2336 mutation runs

The leg reader follows a leg that is the result of another source's function (M.f applied, M a
module the ratchet's index gives a corpus source for, or a structure in scope) into that function's
body, with the application's arguments bound; and the ratchet refuses every leg claim the reader
leaves uncompared unless `exempt_uncompared_legs` names it, stale-checked. Each row also states how
many claims were compared, as the gh-ocannl-1893 rows do. Every run used tools/mutation-run.sh
--batch with the focused alias on mac-studio (M4 Max), on a green baseline (`verdict_scan.ml`:
`20261118T213400Z-37206`; `verdict_ratchet.ml`: `20261118T205244Z-97507`; the Codex round 2 rows ran on `20261119T000358Z-46285`, round 3's on `20261119T003257Z-76899`, round 4's on `20261119T014428Z-20228`, round 5's on `20261119T015917Z-34637`), and restored the source
byte for byte.

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| Another source's function is its body, the application's arguments bound | `verdict_scan.ml`: no qualified function followed | Failed: `accepts a leg another source's function returns, its sub-leg gated on an invariant`; `refuses a leg another source's function returns, its sub-leg gated on the rows handed in`; `refuses a leg a caller builds by another source's function from the rows it hands in`, each then uncompared, as the corpus's 13 `Ll_test.cuda_arm_leg` sites are, refused; and the destructured-tuple, default and speller-directory rows named below | `20261118T213421Z-57186` |
| A later include of a module whose exports are unknown leaves an earlier export uncompared, in another source or a structure of this one (Codex review) | `verdict_scan.ml`: no export read as rebindable | Failed: `names a leg uncompared whose function a later include in its source may rebind`; `names a leg uncompared whose function a structure of the source may rebind by a later include`; and the nested-include row named below | `20261118T213823Z-32267` |
| An include of a structure that holds an include the reader cannot read is one too (local review) | `verdict_scan.ml`: an included structure's opacity not carried | Failed: `names a leg uncompared whose function a later include of a structure including another may rebind` | `20261118T213507Z-38783` |
| A function whose body writes into a binding is not followed (Codex review) | `verdict_scan.ml`: no write read inside the function | Failed: `names a leg uncompared whose other-source function writes the reference its gate reads` | `20261118T213909Z-22323` |
| A destructured parameter is bound to the parts of the argument (Codex review) | `verdict_scan.ml`: a destructured parameter bound to nothing | Failed: `refuses a leg another source's function gates on a part of a tuple it destructures` | `20261118T213954Z-95429` |
| A defining source is walked as a caller is, so its writes are read (local review) | `verdict_scan.ml`: no defining source walked | Failed: `names a leg uncompared that another source's function takes from a record it writes into`; and the reference-write row named below | `20261118T213553Z-13037` |
| A definition is the one in its speller's own directory (local review) | `verdict_scan.ml`: every definition asked for this source's directory | Failed: `refuses a leg built by the definition in its speller's own directory, not the claim's` | `20261118T213643Z-72984` |
| The definition index prefers the speller's directory (local review) | `verdict_ratchet.ml`: the index asked for the claim's source's directory | Failed: `the definition index reads a module from its speller's own directory, else every source of the name` | `20261118T205522Z-27425` |
| `?l:None` for a parameter with a default binds the default (local review) | `verdict_scan.ml`: `?l:e` bound to `e` whatever the default | Failed: `refuses a leg another source's function gates on the default its caller's None leaves` | `20261118T213735Z-48993`, `20261119T000520Z-96749` |
| An uncompared leg claim outside its exemption, and a stale exemption, are refused; one under its exemption is counted | `verdict_ratchet.ml`: the uncompared refusal, then the stale one, fails nothing; then the exemption is not consulted | Failed: `refuses a leg claim it leaves uncompared outside its exemption, counts one under it, and refuses a stale exemption`, under each | `20261118T205359Z-53571`, `20261118T205440Z-88801`, `20261118T205606Z-71688` |
| A later opaque include may replace a submodule too (Codex round 2) | `verdict_scan.ml`: a submodule's exports not marked rebindable | Failed: `names a leg uncompared whose function a submodule exports before a later include may replace it` | `20261119T000642Z-35402` |
| A gate the body builds on a binding written elsewhere is not followed (Codex round 2) | `verdict_scan.ml`: no gate read for a written binding | Failed: `names a leg uncompared whose other-source gate reads a reference a helper there writes` | `20261119T000732Z-53391` |
| A defining caller's values keep the scope it was walked in (Codex round 2) | `verdict_scan.ml`: a defining caller's values rebuilt in an empty scope | Failed: `accepts a leg a caller builds through a third source's function that applies the claim's own` | `20261119T000820Z-80316` |
| An optional handed by name to a defaulted parameter leaves the leg uncompared (Codex round 2) | `verdict_scan.ml`: the unresolved optional not refused on another source's function | Failed: `names a leg uncompared that another source's function builds from an optional it is handed by name` | `20261119T000928Z-13303` |
| A destructured optional parameter resolves a literal `None` to its default first (Codex round 3) | `verdict_scan.ml`: the option itself destructured | Failed: `refuses a leg another source's function destructures from the default its caller's None leaves` | `20261119T003318Z-556` |
| An opaque include forgets only the including structure's exports (Codex round 3) | `verdict_scan.ml`: the original bindings marked rebindable | Failed: `accepts a leg built by a structure's function that another structure includes before an unreadable include` | `20261119T003421Z-37502` |
| A gate anywhere in a source read as a definition is checked for writes, its helpers' included (Codex round 4) | `verdict_scan.ml`: only gates inside the followed body checked | Failed: `names a leg uncompared whose other-source helper's gate reads a reference another helper writes` | `20261119T014453Z-43507` |
| What follows an opaque include sees the earlier names as unknown (Codex round 4) | `verdict_scan.ml`: the post-include scope keeps the earlier bindings | Failed: `names a leg uncompared whose other-source function applies a name a later include may rebind` | `20261119T014538Z-7949` |
| What follows an opaque include sees the earlier submodules as forgotten too (Codex round 5) | `verdict_scan.ml`: the post-include scope keeps the earlier modules | Failed: `names a leg uncompared whose other-source function applies a submodule a later include may replace` | `20261119T015943Z-57721` |
| A body applying a function that writes, through any number of calls, is not followed (Codex round 5) | `verdict_scan.ml`: no writing function read as applied | Failed: `names a leg uncompared whose other-source function hands its gate's reference to a writing helper` | `20261119T020039Z-91316` |
| A module no source is compiled as leaves the leg uncompared | none: the boundary row, read by the rows above | `names a leg uncompared that is the result of a function of a module no source defines` stays green under every mutation | the runs above |
| The resolved path follows the caller's alias | Base leaves the population-dependent leg uncompared | `refuses a leg returned by an aliased helper gated on its caller's rows` | `20261210T105455Z-57811` |
| Shadowing a compilation-unit alias selects the inner structure | Near miss for the aliased population gate | `uses the local helper that shadows an alias of another source` | `20261210T105455Z-57811` |
| An unreadable include can replace an alias | Uncompared boundary beside the resolved alias | `leaves an alias hidden by an unknown include uncompared` | `20261210T105455Z-57811` |
| A support wrapper exports the indexed module | Base leaves the safe leg uncompared | `compares a leg returned through a support module re-export` | `20261210T105455Z-57811` |
| The wrapper selects the next definition in its own directory | Base leaves the population-dependent leg uncompared | `refuses a re-exported helper gated on the rows in its defining directory` | `20261210T105455Z-57811` |
| A readable exported submodule has its own helper binding | Base leaves the leg uncompared | `compares a leg exported by a readable submodule of another source` | `20261210T105751Z-84068` |
| The name gate is independent of the census's dialect branch | Independent-gate control | `compares a backend-name leg over a census branching on its dialect` | `20261210T105751Z-84068` |
| A source module alias carries its exported gate | Base misses the fold | `refuses a folded gate from a source module through its alias` | `20261210T105751Z-84068` |
| A source-local reader has its own binding | Base misclassifies the local call | `accepts a folded predicate using a reader defined by a local Sys module` | `20261210T105751Z-84068` |
| An open brings the structure's gate into scope | Base misses the fold | `refuses a folded gate imported by an open of a source structure` | `20261210T105751Z-84068` |
| A reader re-export chain resolves at any length (Codex round 1) | `verdict_scan.ml`: the previous 16-alias cutoff | `refuses a folded gate read through a long chain of reader re-exports` | `20261210T154432Z-19070` (macbook-pro) |
| A gate derived from the dialect a census is built from is compared, not refused (review checkpoint: the gh-ocannl-1426 report's shape, reproduced synthetically) | none: the boundary row | `compares a dialect-derived leg gate over a census built from that dialect` | `20261210T152434Z-65788` (macbook-pro) |
| An unknown include before an alias may bind the aliased name (local review 1) | Base follows the compilation unit and refuses it ambiguously | `leaves an alias declared after an unknown include uncompared` | `20261210T145836Z-76971` (macbook-pro) |
| An unknown include before a module path may bind its head (local review 1) | Base follows the compilation unit | `leaves a module path spelled after an unknown include uncompared` | `20261210T145836Z-76971` (macbook-pro) |
| A signature hides a member of the opened structure (local review 2) | Base lets the hidden helper shadow the outer one | `uses the outer helper where a signature hides the opened structure's` | `20261210T145836Z-76971` (macbook-pro) |
| A signature the reader cannot read exports unknown bindings (local review 2) | Base follows the implementation's helper | `leaves a helper of a structure under an unread signature uncompared` | `20261210T145836Z-76971` (macbook-pro) |
| A signature-hidden member shadows no outer gate in the folded reader (local review 2) | Base misses the fold | `refuses a folded gate a signature-hidden member of an opened structure does not shadow` | `20261210T145836Z-76971` (macbook-pro) |
| A `let` re-export of a reader is followed in its declaration scope (local review 3) | Base reads the call as computed | `refuses a folded gate read through a source module's re-export of a reader` | `20261210T145836Z-76971` (macbook-pro) |
| Leaves compare by resolved binding, through a local open (local review 4) | Base refuses the gate's own conjunct | `accepts a gated claim whose gate a local open spells unqualified` | `20261210T145836Z-76971` (macbook-pro) |
| Same-spelled leaves of different bindings stay distinct (local review 4) | Base drops the fold as the gate's own | `refuses a gated claim whose same-spelled leaf a local open rebinds` | `20261210T145836Z-76971` (macbook-pro) |
| A qualified exported boolean splits into its disjuncts (local review 5) | Base misses the fold | `refuses a folded gate inside a qualified exported boolean` | `20261210T145836Z-76971` (macbook-pro) |

## gh-ocannl-1470 mutation runs

The tolerance reader now also reads every other Verdict claim's arguments (`helper_claim_callees`:
the label aside, and not the `p_close` family, `fail`, `skipped`, `in_leg`, `in_legf` or `case`)
for a function BOUNDING an abs-of-difference, or a name its scope binds to anything holding one --
a helper, or a value computed through it. Each run used tools/mutation-run.sh `--batch` on
`test/support/verdict_scan.ml` and the focused verdict_ratchet alias (macbook-pro, M4 Pro); each
mutant exited 1 on exactly the listed false claims, and the source was restored byte-for-byte. The
two batches' baselines exited 0 (`20261102T215754Z-24690`, `20261102T215951Z-74446`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A function bounding an abs-of-difference, reaching a claim, is a hand-rolled tolerance | `verdict_scan.ml`: no inline function read as bounding one | Failed: `refuses a plain claim over an array helper bounding a difference inline`, `refuses a tolerance helper reaching p, p_all and p_exists, and a value computed through one` | `20261102T215803Z-33156` |
| A value computed through a tolerance helper carries it | `verdict_scan.ml`: only a binding to a function becomes a tolerance name | Failed: refuses a tolerance helper reaching p, p_all and p_exists, and a value computed through one | `20261102T215824Z-40257` |
| Only a BOUNDED difference counts outside a parity predicate | `verdict_scan.ml`: any abs-of-difference inside a function counts | Failed: `accepts a scalar bound and a discrimination margin, but refuses a bounded maximum-error helper`, and the corpus claim | `20261102T220013Z-84431` |
| A maximum-error helper is no tolerance name outside a parity predicate | `verdict_scan.ml`: a parity-only name resolves as a tolerance in any claim | Failed: accepts a scalar bound and a discrimination margin, but refuses a bounded maximum-error helper, and the corpus claim | `20261102T220034Z-92761` |
| A leg's or a case's closure is not read as the claim's value | `verdict_scan.ml`: `in_leg`, `in_legf` and `case` read as claims | Failed: `does not read the closure of a leg or a case, whose claims are read where written`, and the corpus claim | `20261102T215852Z-51469` |
| Only Verdict's claims are read, plain ones included | `verdict_scan.ml`: every claim-named callee read as Verdict's | Failed: `does not read a p the source binds itself`, does not read a p_all2 the source binds itself, and the corpus claim | `20261102T215912Z-56632` |

## Literal floor mutation runs (post-1-task-4 of staging#1578)

The floor reader (`Verdict_scan.floor_census`) refuses a `~min` written as an integer literal below
one on a Verdict claim whose definition takes a floor (`Verdict_scan.floor_claims`, held equal to
the `Verdict.Claims` members whose definition in `test/support/verdict.ml` takes a `?min`), where
`Verdict.check_floor` refuses it only on a run that reaches the claim. A computed floor stays the
runtime refusal's. The runtime refusal's own controls in `verdict_quantified.ml` are exempted site by
site in `exempt_floors`, keyed by source, callee as written and label, each required to be exactly
one site. Every run used tools/mutation-run.sh `--batch` on the named module and focused alias, and
restored the source byte-for-byte; each batch's baseline exited 0 (`20261103T015616Z-84194`, `20261103T020006Z-91857`, `20261103T015832Z-47630`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A floor written as a literal below one refuses the run | `verdict_ratchet.ml`: `refuse_floor` reports nothing | Failed: `refuses a planted literal floor below one, a stale floor exemption, and a floor reader that raised` | `20261103T015630Z-96296` |
| A stale floor exemption refuses the run | `verdict_ratchet.ml`: `refuse_stale_floors` reports nothing | Failed: refuses a planted literal floor below one, a stale floor exemption, and a floor reader that raised | `20261103T015659Z-8366` |
| A floor reader that raises on a source that parses refuses as a reader defect | `verdict_ratchet.ml`: the raised arm of `read_floors` reports nothing | Failed: refuses a planted literal floor below one, a stale floor exemption, and a floor reader that raised | `20261103T015727Z-21044` |
| The exemptions are live: each is a site the reader finds | `verdict_ratchet.ml`: one `exempt_floors` entry dropped | Failed: the corpus claim that no quantified claim passes a literal floor below one, on the dropped site | `20261103T015756Z-31769` |
| The floored claims are held equal to Verdict's | `verdict_scan.ml`: `gated_exists` dropped from `floor_claims` | Failed: the claim that it reads the floor of every claim Verdict.Claims exports with one, and the stale-exemption refusal for the gated_exists site it no longer finds | `20261103T020037Z-99810` |

The floor reader's cases are `verdict_scan_cases`' floor rows, run under the
`runtest-verdict_scan_cases` alias:

| Mechanism | Mutation | Cases that failed | Run |
|---|---|---|---|
| An integer literal floor is read | `verdict_scan.ml`: no integer constant read as a floor | a floor of zero on an opened p_all; a negative floor, which the parser folds into one constant; a zero written in hexadecimal, with underscores, and under a type constraint; a hexadecimal floor above one, and a floor of one (its read count) | `20261103T015847Z-55302` |
| A literal is read under a type constraint | `verdict_scan.ml`: the argument is not peeled | a zero written in hexadecimal, with underscores, and under a type constraint | `20261103T015904Z-64405` |
| A literal is read by its value | `verdict_scan.ml`: only its first character parsed | a negative floor, which the parser folds into one constant; a hexadecimal floor above one, and a floor of one | `20261103T015921Z-73563` |
| Only Verdict's claims are read | `verdict_scan.ml`: a claim the source binds read as Verdict's | a p_all the source binds itself | `20261103T015939Z-83071` |

## Bound error-fold controls (gh-ocannl-1837)

The control `refuses bound folds and derived metrics, but accepts lower margins and shadowing`
tracks a direct fold through a renaming, division and Boolean binding, reads a reversed upper
bound, and accepts an ordering between two error metrics, a lower discrimination bound
and a shadowed name. The planted-tolerance refusal control now exercises this fold fixture through the shipping
refusal path. The earlier maximum-error near miss now refuses its upper-bounded claim.

The preceding maximum-error mutation rows record the pre-gh-1837 boundary. Disabling bounded-name
recognition and restoring the old Ll_test.close in `20261108T164803Z-17874` (mac-studio) exited 1:
the two bounded-metric controls, the planted-tolerance refusal control, and the helper's worst-cell
and length diagnostics failed, with no early stop. Restoring the mechanisms passes those controls.

The review control run `20261108T172343Z-30681` (mac-studio, exit 1) removed the scalar-ordering
filter and the readback index: the derived-metric control detected the spurious ordering refusal,
the corpus named both affected scalar claims, and the helper's readback-identification claim
failed. Restoring both mechanisms passed the targeted Metal batch `20261108T172435Z-58975`.

## Loop-carried and reduced error metrics (gh-ocannl-2122)

The tolerance reader now follows what the source writes into a `let`-bound `ref` (an assignment to it, by the
binding's lexical identity, through renamings of it): a write inside a loop or a function body its
binding encloses carries an error into the ref as a reduction over cells, and a bound it applies to
an abs-of-difference cell by cell; a write at the binding's own depth is a value like any binding's.
It also reads a reduction whose callee ends in `fold`, `foldi`, `fold2`, `fold2_exn`, `fold_left`,
`fold_right`, `max_elt`, `reduce` or `reduce_exn`, applied or piped (`|>`, `@@`), over an
abs-of-difference or a name holding one (a one-cell error or a cell-by-cell mapped error collection,
which a bound alone does not make a tolerance). The control
`refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing`
pins the first, and
`refuses piped and applied max_elt and reduce metrics bounded from above, but accepts lower margins, orderings, mapped errors and shadowing`
the second. Each run used tools/mutation-run.sh `--batch` on `test/support/verdict_scan.ml` and the
focused verdict_ratchet alias (mac-studio); each mutant exited 1 and the source was restored
byte-for-byte. The batch's baseline exited 0 (`20261110T173928Z-99425`).

| Mechanism | Mutation | Controls | Run |
|---|---|---|---|
| A write into a ref is followed | `verdict_scan.ml`: no write recorded | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174013Z-37233` |
| A write at the binding's own depth is one value, not a reduction | `verdict_scan.ml`: every write read as loop-carried | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174057Z-70428` |
| A callback body is a loop | `verdict_scan.ml`: only `for` and `while` bodies counted | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174136Z-2894` |
| A loop-carried bound on an abs-of-difference is a tolerance | `verdict_scan.ml`: no bound read in a carried write | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174215Z-32166` |
| A write through a renaming reaches the renamed binding | `verdict_scan.ml`: a renaming gets a binding of its own | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174255Z-57747` |
| A write reaches its binding, not its name | `verdict_scan.ml`: bindings keyed by name | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174337Z-78221` |
| A name holding an abs-of-difference carries it into a reduction or a write | `verdict_scan.ml`: only an abs-of-difference written in place | Failed: both controls | `20261110T174412Z-96314` |
| A one-cell or mapped error is no tolerance until reduced | `verdict_scan.ml`: an abs-of-difference value denotes a metric | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing, and the corpus's scalar relative-error claims in `data_parallel` and `fused_classifier` | `20261110T174449Z-31404` |
| A pipeline is read as the reduction it spells | `verdict_scan.ml`: `\|>` and `@@` not read | Failed: refuses piped and applied max_elt and reduce metrics bounded from above, but accepts lower margins, orderings, mapped errors and shadowing | `20261110T174531Z-57421` |
| `max_elt`, `reduce` and Stdlib's folds are reductions | `verdict_scan.ml`: only the four Base fold names | Failed: refuses piped and applied max_elt and reduce metrics bounded from above, but accepts lower margins, orderings, mapped errors and shadowing | `20261110T174613Z-81694` |
| Bounds are read only over settled metrics | `verdict_scan.ml`: bounds derived in the metric stage | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174702Z-17772` |
| A loop-carried bound on a name holding a difference is a tolerance | `verdict_scan.ml`: only an abs-of-difference written in the bound | Failed: refuses loop-carried ref metrics bounded from above, but accepts lower margins, orderings, one-cell errors and shadowing | `20261110T174747Z-71254` |

## RNG scope collapse controls (gh-ocannl-1997)

- On macbook-pro (cc, M4 Pro), making `rng_collapsible` always accept left
  `test_uniform_virtual_lane`, its `-lane_checked` variant, and its `-outlined` variant green
  (`20261122T214748Z-75163`, exit 0). The float rows still exercise cross-precision parity.
  The uint16 row also reaches `integer_scope_exact`, which has no range proof for an RNG
  lane conversion at a different precision.
- Removing the RNG clause of the separate render-time check in `C_syntax.exact_scope_collapse`
  exposed the missing local with the original draw fixture (`20261122T213013Z-36967`, exit 1).
  With a zero addend on the host, the same removal also fails the bitwise readback at
  `narrow_compute_f32=true` (`20261122T214552Z-20651`, exit 1). The zero-addend fixture passes
  with the render-time clause in place (`20261122T214748Z-75163`, exit 0).
- The packed draw in `scope_collapse_rounding` keeps the `Where` condition at single for both
  single and half stores (gh-ocannl-2437). On mac-studio (cc, M4 Max), making `rng_collapsible`
  always accept drops the half-store scope under both policies and breaks bitwise parity when half
  computes in single (`20261124T123531Z-98081`, exit 1). Reading lane zero at every position breaks
  parity at both store widths under both policies (`20261124T123400Z-65147`, exit 1).
- Removing the RNG arm of `Low_level.rendered_store_prec` on mac-studio (cc, M4 Max) fails the half
  residual claim when half computes in single (`20261124T130243Z-97660`, exit 1). The inlined
  subtraction runs in single and keeps the residual that the storage pin should erase.

## Leg-gate independence and ambient-policy alignment (gh-ocannl-2434)

`Verdict_scan.leg_gate_census` checks every `Verdict.leg` and `Verdict.sub_leg` condition against
the closed independent-gate allowlist (`leg_gate_allowed_paths`) and refuses ambient-policy leg
gates (`Ll_test.advertised` without `~policy`, `Ll_test.tensorized_capability`, `Ir.Numerics.get`)
evaluated outside an enclosing `Test_utils.with_*` policy wrapper.

| Mechanism | Mutation | Control(s) | Run |
|---|---|---|---|
| Non-allowlisted external calls in a `Verdict.sub_leg` or `Verdict.leg` gate are refused (including through module aliases, destructured matches, shared tuple projections, helper call sites, optional `?arg:None` defaults, helper-returned record fields, repeated nested forwarding helpers, unresolved helper parameters, aliased ref writes, and context-query non-handle arguments) | `verdict_scan.ml`: `is_allowed_path` forced `true` | `refuses a sub_leg gated on a production function under test`; `refuses a leg gated on a production function reached through a module alias`; `refuses a leg whose condition is destructured from a match over a production call`; `refuses a production call in the second component of a shared tuple binding`; `refuses a helper-parameterized leg whose call site supplies a production call`; `refuses a production call in an optional default triggered by ?arg:None`; `refuses a production call projected from a record returned by a local helper`; `refuses a production call hidden in the second call to a nested forwarding gate helper`; `refuses a leg gated on an unresolved helper parameter with no local callers`; `refuses a production call in a non-handle argument or condition of a context query`; `refuses a leg whose gate ref is mutated through an alias to a production call`; `refuses a leg gated on pinned workgroup alignment and granule fields of codegen_capabilities`; `refuses a non-allowlisted leg-gate call, an ambient-policy mismatch, a stale leg-gate exemption, and a leg-gate reader that raised` (also flags all `exempt_leg_gate_calls` entries stale) | `20261124T122954Z-27499` |
| Unqualified field projections on `Context.codegen_capabilities` (including via aliased producers, `fst`/`snd` tuple selectors, enclosing matches, `function` helpers, inline iterator callbacks, and `List.fold` `~init` accumulators) are checked against `Ir.Backend_intf` | `verdict_scan.ml`: unqualified `expr_is_cap_record` field branch disabled | `refuses a leg reading an unqualified non-allowlisted field from Context.codegen_capabilities`; `refuses a leg reading an unqualified capability field through an aliased capability producer`; `refuses a leg reading an unqualified capability field selected through fst`; `refuses a leg gated on a non-allowlisted capability field bound by an enclosing match`; `refuses a leg gated on a non-allowlisted capability field matched by a function helper`; `refuses a leg gating on an unqualified capability field inside an inline iterator callback`; `refuses a leg gating on an unqualified capability field supplied through List.fold ~init` (qualified control stays refused) | `20261124T122603Z-92523` |
| Ambient-policy leg gates evaluated outside `Test_utils.with_policy` (including `@@`, nonliteral unit args, named callbacks, eager callback-construction `let`s, named and inline iterator callbacks, helper calls and leg parameters inside callbacks, hoisted eager bindings and records, locally returned legs, pre-forced `sub_leg`s, shared lazy conditions across distinct `sub_leg`s, in-helper unwrapped-before-wrapped uses, shared `sub_leg`s across distinct wrapper and nested-helper invocations, partial-application policy captures on external and local helpers, aliased `tensorized_capability`/`tensorized_matmul_capability`, absent `?policy:None`, unchanged `Ir.Numerics.get` through aliases or forwarding helpers, and inline parent legs) are refused when `in_leg` runs inside | `verdict_scan.ml`: policy-wrapper mismatch check disabled | `refuses a leg calling Ll_test.advertised without ~policy outside Test_utils.with_policy`; `refuses an ambient-policy leg used inside Test_utils.with_policy applied with @@`; `refuses ?policy:None and unchanged ~policy:(Ir.Numerics.get ()) on Ll_test.advertised outside Test_utils.with_policy`; `refuses an explicit policy supplied through an alias of Ir.Numerics.get outside Test_utils.with_policy`; `refuses an explicit policy forwarded through a local identity helper outside Test_utils.with_policy`; `refuses a leg calling Ll_test.advertised with a nonliteral unit argument outside Test_utils.with_policy`; `refuses an eager ambient read hoisted before Test_utils.with_policy even when Verdict.leg sits inside`; `refuses an eager ambient read stored in a record before Test_utils.with_policy and projected inside`; `refuses an ambient-policy leg returned by a local helper before Test_utils.with_policy and used inside`; `refuses a partial Ll_test.advertised binding capturing an unchanged ambient policy before Test_utils.with_policy`; `refuses a partially applied local gate helper capturing an unchanged ambient policy before Test_utils.with_policy`; `refuses an ambient-policy leg passed as a parameter to a local claim helper inside Test_utils.with_policy`; `refuses a stale ambient-policy leg passed to a second call of a local claim helper inside Test_utils.with_policy`; `refuses a deferred lazy sub_leg used unwrapped before Test_utils.with_policy inside the same local helper call`; `refuses a shared deferred lazy sub_leg used across two separate invocations of a Test_utils.with_policy helper`; `refuses a shared deferred lazy sub_leg used across two separate nested-helper invocations`; `refuses a shared deferred lazy sub_leg used across two elements of an inline iterator callback`; `refuses two sub_legs sharing a named lazy condition when the first is claimed before Test_utils.with_policy`; `refuses an ambient-policy leg used inside a named iterator callback under Test_utils.with_policy`; `refuses an ambient-policy leg built in an eager let before the Test_utils.with_policy callback function`; `refuses an ambient-policy leg used inside a named callback passed to Test_utils.with_policy`; `refuses an ambient-policy leg used inside a local helper called from a Test_utils.with_policy callback`; `refuses a deferred lazy sub_leg explicitly forced with Lazy.force before Test_utils.with_policy`; `refuses an aliased or partially applied Ll_test.tensorized_capability outside Test_utils.with_policy`; `refuses an aliased or partially applied Ll_test.tensorized_matmul_capability outside Test_utils.with_policy`; `refuses an inline parent leg reading ambient policy when its sub_leg is used inside Test_utils.with_policy`; plus the refusal-wiring control above | `20261124T122802Z-50573` |
| Accepting neighbours and local-module shadowing hygiene | (exercised on every run) | `accepts a sub_leg gated on an allowlisted independent MMA ISA capability and config`; `accepts a leg passing ~policy explicitly to Ll_test.advertised outside Test_utils.with_policy`; `accepts a partially applied Ll_test.advertised alias when the full call supplies ~policy`; `accepts a leg calling Ll_test.advertised without ~policy inside the same Test_utils.with_policy`; `accepts an ambient-policy leg returned by a local helper called inside Test_utils.with_policy`; `accepts a leg returned by a terminating recursive helper`; `accepts a deferred lazy sub_leg first forced inside Test_utils.with_policy`; `accepts a deferred lazy sub_leg gated through a local alias to a lazy binding`; `accepts a deferred lazy sub_leg referenced in an unforced lazy binding before Test_utils.with_policy`; `accepts a helper with an unused nested claim helper before claiming a deferred sub_leg inside Test_utils.with_policy`; `accepts a deferred lazy sub_leg first forced through a named callback passed to Test_utils.with_policy`; `accepts a leg whose gate uses an inline let-binding inside Test_utils.with_policy or a deferred sub_leg`; `accepts a policy-independent leg built outside Test_utils.with_policy and used inside it`; `accepts a leg gated on backend identity rather than pinned alignment fields`; `does not treat a local module shadowing an external module as a disallowed leg-gate call` | -- |
| Immediately applied anonymous functions in `Verdict.leg` / `Verdict.sub_leg` gates bind actual arguments with capability-record provenance (`bind_local_call` / `bind_match_pattern_in`, gh-ocannl-2470) and still inspect unused eager arguments in their caller policy context, evaluated optional defaults, executed inline body expressions (including forced lazy results and named helpers invoked inside them), and projected or destructured results | Base `verdict_scan.ml` before gh-ocannl-2470 (`e0d003bdbd0d`), pre-local-review `159dc935`, round-1 `82bfe481`, round-2 `1fd2318c`, round-3 `06beda8b`, round-4 `5d02a18b`, round-5 `47761bfd`, round-6 `7f5e0b12`, and round-7 `73929522` | `refuses a leg gating on an unqualified capability field inside an immediately applied anonymous function`; `refuses a leg gating on a capability field matched by an immediately applied function expression`; `refuses a disallowed call in an unused argument of an immediately applied anonymous function`; `refuses a disallowed call in an eager argument when projecting a field from an immediately applied anonymous function`; `refuses a disallowed call in an unused optional default of an immediately applied anonymous function`; `refuses a disallowed call in an eager argument when a destructured result projects only part of an immediately applied anonymous function`; `refuses an eager ambient read passed to an immediately applied anonymous function that consumes it inside Test_utils.with_policy`; `refuses an eager ambient read passed to an immediately applied anonymous function that consumes it inside an explicit Ll_test.advertised policy`; `refuses a disallowed call in a sequence prefix inside an immediately applied anonymous function whose record field is projected`; `refuses a disallowed call in a forced lazy sequence prefix inside an immediately applied anonymous function whose record field is projected`; `refuses a disallowed call in a named helper invoked inside an immediately applied anonymous function whose record field is projected` | `20261126T125140Z-3988937` |
| First-force memoization of named `lazy` bindings (guaranteed-path only, excluding conditionals, loops, parameter defaults, iterator callbacks, uninvoked closures, functors, and classes) and per-invocation identity of helper-allocated `sub_leg`s including nested local factories (gh-ocannl-2470) | Base `verdict_scan.ml` before gh-ocannl-2470 (`e0d003bdbd0d`) failed the accepting controls; round-1 `82bfe481`, round-2 `1fd2318c`, round-3 `06beda8b`, round-8 `63b3f0e0`, and policy-mismatch check disabled failed the refusing twins | `accepts repeated Lazy.force calls on the same named lazy binding running Test_utils.with_policy`; `refuses distinct lazy bindings forced across two invocations of a Test_utils.with_policy helper`; `refuses a lazy policy-wrapper force after a conditional first force and an unwrapped claim`; `refuses a lazy policy-wrapper force after an iterator callback force over an unknown collection and an unwrapped claim`; `refuses a lazy policy-wrapper force after an uncalled optional default force and an unwrapped claim`; `refuses a lazy policy-wrapper force after a stored anonymous closure force and an unwrapped claim`; `refuses a lazy policy-wrapper force after an uninstantiated functor force and an unwrapped claim`; `accepts separately allocated sub_legs returned by distinct invocations of a factory helper`; `accepts separately allocated sub_legs returned through a nested local factory helper`; `refuses the same factory-allocated sub_leg reused outside and inside Test_utils.with_policy` | `20261126T125140Z-3988937`, `20261126T130617Z-4034782` |

- CUDA Ampere+ descriptor negative control (`tile_mma_forced_decline`, `rog-nv-linux` RTX 5070 Ti, `OCANNL_BACKEND=cuda`, `OCANNL_TF32_MATMULS=true`): mutating `arrayjit/lib/cuda_mma.ml` to drop `Wmma_tf32` from `Cuda_mma.capability` turned the descriptor-gated `fragment_scope` leg into a skip while the independently SM80-gated claim printed false for "CUDA Ampere+ with tf32_matmuls enabled advertises Mma_tf32 in a persistent-fragment scope" (exit 1; baseline `20261124T133204Z-2954532`, mutant `20261124T133217Z-2958688`).

### Tuple bindings and subprocess stdout tokens (gh-ocannl-2435)

| Mutation | Refusing control | Accepting control | Run |
|---|---|---|---|
| Base folded-gate reader leaves tuple bindings opaque | `refuses each passing component of a backend-gated tuple` | `accepts a tuple component computed on both sides of a backend gate` | `20261124T163220Z-47713` (mac-studio, cc) |
| Base quantifier reader sees only the parent's token lookup | `refuses a stdout probe token that can pass on an empty population` | `accepts a stdout probe token with a nonempty population witness`; `accepts a stdout probe token that explicitly permits empty input`; `accepts separate stdout tokens for independently checked rows` | `20261124T163220Z-47713` (mac-studio, cc) |
| Prior reader leaves a sequential or let-bound passing Boolean opaque (the strengthened HIP fixture above also failed at its DSL binding) | `refuses a tuple component that passes after printing a skip diagnostic` | computed tuple twin above | `20261124T165635Z-97426` (mac-studio, cc) |
| The DSL extension enclosing the tuple-producing condition is opaque to the folded-gate analysis | `refuses a folded tuple component in a DSL binding continuation` | computed tuple twin above; `leaves a scalar passing arm with setup outside tuple projection` | `20261124T171221Z-88828` (mac-studio, cc) |

### Leg-constructor interface discovery (post-1-task-24)

`Verdict_callee.declared_leg_constructors` walks the parsed `test/support/verdict.mli` signature
rather than line suffixes in `test/support/verdict.ml`.

| Mechanism | Mutation | Control(s) | Run |
|---|---|---|---|
| Parsed interface ignores line wrapping in `verdict.ml` and `verdict.mli` | Base line-suffix scan on wrapped “let leg … :\n leg =” in `verdict.ml` (`20261210T061505Z-14280`, exit 1; passes with fix `20261210T061911Z-32209`); `verdict_callee.ml`: ignore multi-line `Psig_value` | `discovers a leg constructor whose signature wraps across lines in verdict.mli` | `20261210T062055Z-85027` (mac-studio, cc) |
| Unresolved additions and removals in `verdict.mli` fail equality | `verdict_ratchet.ml`: `leg_constructors_match` forced true | `refuses an unresolved leg constructor added to verdict.mli`; `refuses a leg constructor removed from verdict.mli` | `20261210T062210Z-68833` (mac-studio, cc) |
| Compound return types, parameter/type aliases of `leg`, non-abstract “type leg”, and external includes fail closed | `verdict_callee.ml`: fail-closed sentinels dropped (and `core_type_aliases_leg` disabled) | `refuses a compound leg return, aliased leg type, non-abstract type leg, or unreadable include in verdict.mli` | `20261210T062342Z-21521`, `20261210T064455Z-27708` (mac-studio, cc) |

### Claim diagnostics

| Mechanism | Mutation | Control | Run |
|---|---|---|---|
| Raw printer | Treat every printer as Verdict.pf | `directs a raw computed claim to Verdict.pf` | `20261224T233825Z-3894913` (rog-nv-linux) |
| Verdict.pf label | Give every printer the raw print remedy | `directs a claim-shaped Verdict.pf label to describe the claim` | `20261224T233956Z-3917382` (rog-nv-linux) |
| Opened claim | Drop bare pf from label advice | `keeps an opened pf when correcting its label` | `20261225T003023Z-1161331` (rog-nv-linux) |
| Failure-only claim | Drop claimf from label advice | `keeps claimf silent on success when correcting its label` | `20261225T003023Z-1161331` (rog-nv-linux) |
| Shadowing | Treat a locally bound pf as Verdict's | `shows the original label for a raw print shadowing pf` | `20261225T003132Z-1202177` (rog-nv-linux) |
| Pairwise comparison | Give pf_all2 the boolean ending | `keeps both arrays and the predicate when correcting a pf_all2 label` | `20261225T213348Z-785760` (minix-amd-linux) |
| Tolerance comparison | Give pf_close the boolean ending | `keeps both arrays and the tolerance when correcting a pf_close label` | `20261225T213506Z-843346` (minix-amd-linux) |
| Leg callback | Give in_legf the boolean ending | `keeps the callback when correcting an in_legf label` | `20261225T213624Z-920633` (minix-amd-linux) |
| Open ambiguity | Drop the ambiguity flag from formatted label advice | `names the qualified remedy for a formatted claim past an open of another module` | `20261225T213738Z-941934` (minix-amd-linux) |
| Modules of Ir | List `Assignments` among the modules an open of `Ir` brings in | `under an open of Ir, attributes Ir's own module to Ir and leaves Assignments under its own name` | `20261229T085936Z-3603859` (rog-nv-linux) |
