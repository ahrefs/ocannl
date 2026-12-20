# A3 · Inferring shapes once

A Lean 4.36.0 and Std experiment for [gh-ocannl-2979](https://github.com/ahrefs/ocannl/issues/2979).
Run `lake build` here. The default target checks proofs and concrete examples,
treats warnings as errors and prints the main theorems’ axioms.

## What a trace must preserve

[Eliminate.lean](Replay/Eliminate.lean) starts at a list of dimension equalities.
An atom is a natural number or a variable. The ports are argument and result
axes, parameter dimensions and dimension captures. A temporary belongs to the
body of one call. `trace` eliminates temporaries by substituting through the
remaining equations. For example, `t = x, y = t, t = c` yields `y = x, x = c`.
Dropping the three equations that mention the private variable would lose both
the result shape and the tie to the capture.

`project_correct` works for every choice of variables to hide. An assignment
satisfies the residual exactly when some assignment agreeing on every visible
variable solves the original system. This preserves correlations between
unknowns even if neither side has a concrete size. Hiding all variables gives
a decision procedure for consistency, proved correct by `consistent_iff`.

The model assumes a complete list of equalities, including any equations the
solver introduced. It does not recover that list from an OCaml trace. See
[shape schemes](../../docs/shape_inference.md#shape-schemes) for the solution
equations and anchors real traces carry. There is no model of row variables,
mixed row and dimension captures, basis tags, broadcasting, bounds, affine
constraints, staged closing or projection failures. This is a separate Lake
project with no compiler or timing claim.

## Wiring a call

[Instantiate.lean](Replay/Instantiate.lean) compares two operations. Fresh
inference connects every formal port in the original system to its actual
argument or result and then eliminates private variables. Replay connects
the same ports in the summary computed once at definition. `replay_correct`
proves that both have the same solutions under every environment. In
particular, conjoining any caller constraints preserves that equivalence.
`trace_consistent` gives the corresponding definition-time verdict.

A call may identify two ports, including with a shared parameter or capture,
or supply a literal. The two private name supplies may differ. Each has a left
inverse, so different temporaries cannot collide. No port may refer to a
private name. Parameters and captures keep their identity across calls.
A dimension equality can therefore describe sharing visible through later
constraints. There is no assertion about tensor identity or storage aliasing.

The example `disjoint` admits shapes 2 and 3 on distinct argument ports.
Wiring both to the same actual axis fails. The certificate for a fresh
renaming would be the wrong restriction to put on this boundary wiring.

## What a client can tell after failure

[Session.lean](Replay/Session.lean) checks the definition eagerly with all
ports open. At each call the current caller equations constrain the ports.
`register` writes equations in order up to the first contradiction. A tainted
trial contains the successful prefix. `recover` rewinds that trial to the
pre-call checkpoint, and `recover_register` proves that this implements
an atomic attempt. The rollback is part of this client's protocol.

`history_correct` quantifies over every body, caller system and finite script
of calls to that body and noncommitting consistency probes. Both clients
produce the same sequence of observations, distinguishing definition errors,
application errors, successes and probe answers. Their final states have
exactly the same solutions. This also applies to any prefix, so it covers
a successful retry after a failed call and the effects of sharing on future
calls. The proof permits different private names on the two sides. They do
not escape a call. It does not compare the dirty states before rewind, the
first offending equation or the error text.

[Controls.lean](Replay/Controls.lean) checks a two-axis layer. The parameter
width is already 5. Calling it at (3,4) writes capture and result 3 before
the width conflict. Rewind and retry at (7,5) succeeds. A later (3,5) fails
because it would change the capture. Every final solution has parameter 5,
capture 7 and successful result 7.

| Change to the protocol | Distinguishing observation |
| --- | --- |
| Restore everything except the capture | The (7,5) retry fails. |
| Quantify the capture as private | Both (7,5) and (3,5) succeed. |
| Freeze a previous capture of 3 in the trace | Even (7,5) alone fails after rewind. |
| Defer every check until application | An unused definition requiring one axis to be both 2 and 3 raises no error. |

OCANNL's [session protocol](../../docs/shape_inference.md#session-consistency-closure-taint-and-rewind-gh-ocannl-1301)
has a much larger mutable frontier. This model assumes a usable checkpoint
and represents all persistent inference state by equalities. It omits graph
effects, stale handles, refused rewinds and closure commits. The basic client
above ignores caller constraints at definition. The contextual variant
below accounts for existing parameter sizes. The
automatic OCaml scheme checks a call and still runs its body. This experiment
isolates when a summary can replace fresh equality inference, without
validating that replacement for the full implementation.

## From a program to a summary

[Surface.lean](Replay/Surface.lean) gives an axis language a direct evaluator.
An identity copies an axis, optionally tying it to a shared capture. A
contraction requires two sizes to agree. The body returns one surviving axis.
Arguments, shared parameters, literal sizes and locals can all supply axes.
Local indices can only name earlier copies. A body can therefore return an
older axis even after introducing a newer one.

The compiler emits an equality system with one private variable per copy.
`summary_correct` proves under every assignment of the ports that solving
the summary is equivalent to the direct evaluator returning the proposed
result. `call_correct` transfers the result to both fresh and replayed calls
under arbitrary valid wiring, including aliased arguments. This language
describes axis effects. The data values of a contraction and OCaml object
identity are outside its semantics.

## Reading concrete shapes at closing

[Closing.lean](Replay/Closing.lean) implements a policy for dimensions that
must be determined. `resolve` follows a queried axis through elimination.
For a consistent equality system, `resolve_exact` proves that the admitted
sizes are either one concrete value or every natural number. The latter
case leaves the size open. `close_exact` proves that `close` returns a list of
dimensions precisely when at least one solution exists and all solutions
agree on that list. In particular, aliasing two unknown axes leaves both
open until some constraint supplies a size.

The client supplies its required axes and may repeat them. This policy
captures the obligation to determine dimensions. It does not reproduce
OCANNL's defaults for unconstrained broadcast axes.

## Three protocols and the phase of failure

[Protocols.lean](Replay/Protocols.lean) compares one closure under three
protocols. All three use caller checkpoints around attempts, then finish
with a single closing boundary.

* **Off** builds the body's equations afresh at every call.
* **Explicit instance** checks the definition and replays the summary at
  each call, including ties to the supplied result.
* **Automatic check** checks the definition and tests the summary with the
  formal result hidden. If this test passes, the body still runs afresh.

`definable_iff` characterizes the eager definition check. Some assignment to
the caller must admit a concrete evaluation with the same parameter sizes.
Repeated uses of an external capture share one size while tracing, but its
current caller value stays out of the trace. At application the check reads
the caller's capture too. `precheck_iff` makes precise which inputs are
shared. These distinctions model the reference inputs in
[Shape.Scheme](../../tensor/shape.ml) and the speculative check in
[Tensor.Scheme](../../tensor/tensor.ml).

`check_run` proves the precheck preserves the recovered history of fresh
inference. It cannot reject a successful application. It can pass when
the caller's result port conflicts with the body. The formal result must be
hidden *before* plugging in actual ports to avoid accidentally quantifying
away an input that aliases the result.

For every finite script, `automatic_explicit` proves the eager protocols give
identical observations, including the final concrete readback or its failure.
`automatic_off_iff` identifies exactly when the off protocol has the same
observations. The definition must be admissible. An unused closure trying
to contract a width-5 parameter against size 4 already separates the modes.

[ProtocolControls.lean](Replay/ProtocolControls.lean) and
[the OCaml experiment](../../test/operations/scheme_replay_history.ml) use two
copies of the first axis with one shared capture and contract the second
against a parameter of width 5. The calls (3,4), (7,5), (3,5), (7,5) fail,
succeed, fail and succeed respectively. Both successful results close to 7.
The OCaml experiment also observes that the failed first call leaves the
capture at 3 with schemes off and unset with the automatic check. Inspecting
the dirty state, taint or invocation counts distinguishes the protocols before
rewind. The theorem compares application verdicts and recovered observations
only. The Lean control with no shared capture accepts the third call too.
The proofs assume exact equality solving at each step, so they do not predict
the phase of failures deferred by the staged OCaml solver.

## How many concrete pins reveal a missing equality?

[Distinguish.lean](Replay/Distinguish.lean) compares **arbitrary** finite
equality summaries. For each residual equation in one summary, try fixing
its two sides at unequal sizes in the other. Repeat in the reverse direction.
The sizes to test are finite. Include the literals of the equation and the
system under test, zero, and two fresh sizes larger than all these. To shrink
a countermodel, keep the constants, send one unmentioned size to the first
fresh size and send the other unmentioned sizes to the second. This preserves
every satisfied equality and can keep the selected pair distinct.

`same_iff` proves that this executable test decides equality of visible
solution sets. `contexts` equates passing it with agreement under **every**
additional system of caller equalities. On failure, `distinguish` proves
there is a separating pair of pins from those finite samples using only
visible ports or constants. A single pin on a variable is insufficient in
general. If the original ties an open parameter to an open result and the
replacement forgets that tie, every individual size still works on either
port. Pinning the parameter at 2 and the result at 3 exposes the loss.

This is a bound on the size of a diagnostic in the equality model. Which
boundary ports can be pinned by a particular OCaml program is a separate
question.
