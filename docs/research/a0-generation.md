# A0 · One shape for every use

Can a compiler check each operation again with fresh local variables after a
global solve? Yes, for the shape relation below, as long as every operation
sees the same **marked** shape of each shared tensor. Giving the operations
the same sequence of widths can still lose a constraint.

## One permutation, two consumers

Take a tensor `x` with output [3,5] and two weights `w` and `v` with input
[3,9,5] and [9,3,5] respectively. Both weights have output [2]. The remaining
rows are empty. Consider these bindings individually and together.

```ocaml
let%op y = x ++ "..r.. => ..r.." in
let%op a = w * y in
let%op b = v * y in
```

The fragment starts after parsing. Number the vertices x, y, w, v, a, b
from 0 to 5. Give y's output the global row variable ρ and the results
their declared [2] outputs. Number the spec's output label r locally as 0
and its two contextual ellipses as 1 and 2. The first operation's r is
then the fresh row variable (0,0), written σ below. The nontrivial
constraints in `Example.graph` are

```text
y    ρ ≈ σ             σ ≈ ◇[3,5]
a    ◇[3,9,5] ≼ ρ
b    ◇[9,3,5] ≼ ρ
```

The spec equations require both words to be [3,5]. They say nothing about
the split. The consumer chooses the demanded rank, and the operand's marker
selects the position for inserting broadcast axes.

| Candidate for ρ | Expansion to rank three | a | b |
|---|---|---|---|
| ◇[3,5] | [⊤,3,5] | fails | passes |
| [3]◇[5] | [3,⊤,5] | passes | fails |
| [3,5]◇ | [3,5,⊤] | fails | fails |

Thus every rank requirement holds simultaneously with rank two for ρ and σ.
The dimensions make the combined program impossible. A leading marker fails
at a's second axis. Every nonempty leading flank fails at b's first axis.
`Example.incompatible` rules out **all** global models, including arbitrary
choices of the fresh labels. `Example.placements` replays the two individual
successes and the failed leading placement against a.

For a alone there is a second question. Which model does the solver choose?
The whole-row identity inherits x's leading marker and the implementation
rejects. To obtain a successful closing use
`x ++ "i,..r..,j => i,..r..,j"`. The spec equations read
ρ ≈ i·σ·j ≈ ◇[3,5]. Choose i = 3, j = 5, σ empty and ρ = [3]◇[5].
The spec and composition tests both pass. `Example.namedIdentity` checks
this certificate. The [OCaml probes](../../test/einsum/test_marker_composition.ml)
check the whole-row rejection, the successful middle placement and its
executed coordinates. They also revisit one shared shape from two clients.
The combined impossibility proof concerns the abstract graph and needs no
assumption about which operation the production solver processes first.

## What the generator preserves

[Shape.Generation](../../lean/shape/Shape/Generation.lean) takes a finite
list of operations and a symbolic layout. Each vertex has batch, input and
output terms with at most one row hole per term. The same vertex or variable
may occur many times. One valuation g gives all of them their values,
including the marker of each row variable. A literal atom records an exact
width and basis. In this fragment widths are positive. Only `none` represents
⊤, the claim-free broadcast singleton. The theorems are parametric in the
atom type.

* Pointwise operations require each operand to fit the result at every port.
  Transpose swaps input and output. Composition checks the right operand's
  output against the left operand's input and checks four flows to the result.
  The direct reading allows the operand to insert any number of tops at its
  marker, then pairs axes at equal total length. `accepts_iff` derives the
  exact gap length used by the constraint semantics.
* An ordinary permutation or einsum matches slot words exactly. Each
  occurrence has one dictionary for dimension labels and one for row
  labels. All slots, including the result, share these dictionaries.
  A mismatch of widths or bases rules out exact matching even when a
  pointwise use would broadcast. `Example.exactSingleton` checks the four
  operand cases ⊤, exact 1, exact 2 and 2 with a different basis against 2.
  `Example.exactSpec` shows that the [⊤] to [2] identity has no witness.
* Generation adds a separate namespace for (occurrence, label) within each
  sort. `Example.disjointScopes` checks that two occurrences can reuse r for
  [3,5] and [2]. For the induction, assigning the head's dictionary after
  solving the tail cannot affect any tail label.

For every visible g, `generate_iff` says the direct checks have local
witnesses exactly when g extends to a model of the entire generated
[Binding store](../../lean/shape/Shape/Binding.lean). The equivalence keeps
the visible assignment fixed. It therefore applies to satisfiability,
replaying a particular closing, and comparing which assignments survive a
policy decision.

## The rank check distinguishes two sources of failure

[Shape.GenerationRank](../../lean/shape/Shape/GenerationRank.lean) numbers
row variables by the first appearance of each hole in the generated store.
A term contributes its leading and trailing lengths plus the rank of that
hole, or zero for a closed middle. Equations keep equality of total ranks.
Refinement requires at least as many result axes as operand axes. The
relaxation forgets dimensions and marker agreement.

`check_iff` proves that the [signed preflight](../../lean/shape/Shape/Preflight.lean)
accepts exactly the stores admitting such a rank assignment.
`source_requires` makes a negative answer conclusive for the generated
graph. By `lower_bound` the computed rank for each occurring hole is a lower
bound in every actual solution. The preflight succeeds on the shared
identity above with least ranks two for both ρ and σ (`false_positive`).

In contrast, take the [shifted cycle](https://github.com/ahrefs/ocannl/issues/2978)
[2]a ≼ b[2,2] and [2]b ≼ a[2]. The ranks alone require |a| ≥ |b|+1 and
|b| ≥ |a|. `shifted_cycle` compiles these rows as two annotated unary
pointwise operations and checks the resulting contradiction. Give the
second result another leading 2, and the preflight succeeds. The full
store also passes replay at a = [2]◇ and b = ◇. These judgments use the
Lean preflight. They do not establish a bound on OCaml worklist retries.

## Closing and local regeneration

* `replay_iff` gives the certificate version. Supply g and the local
  dictionaries, and [Decision.replay](../../lean/shape/Shape/Decision.lean)
  checks the original generated store. Failure rejects that certificate.
  Refuting g requires excluding every local dictionary.
* `local_iff_global` freezes the three marked rows per vertex under g.
  Every operation may now be checked separately, even reusing the same
  numbering for fresh labels in different calls. The conjunction of those
  checks is equivalent to the existence of one global extension of g.
* `trace_regenerate` derives those local witnesses after a finite
  `Binding.Trace` when the final valuation satisfies its entire residual
  store. That hypothesis includes parked work. An empty active queue alone
  gives no such certificate.

## Correspondence and limits

The [generation note](../shape-constraint-generation.md) gives the full
rule table. In [shape.ml](../../tensor/shape.ml), compare `get_inequalities`
for pointwise, transpose and compose, and `spec_row_eq` for the orientation
of exact equations. The generator groups constraints differently, preserving
their conjunction. `axes_spec_to_dims_bio`, `einsum_slot_spec_to_dims_bio`,
the `Permute` arm and `einsum_n_constraints` give the label scopes.
`derive_projections` generates fresh local variables after
`finish_inference_body` applies the global solution.

The formal input already has resolved names, omitted kinds expanded and
well-formed operation slots. It isolates shape constraints over the supplied
layout. It omits OCaml parsing, graph construction, initializer arithmetic,
terminal diagnostics, explicit captures, fixed indices, affine axes,
concatenation and staged policy. Fresh local shape witnesses give no guarantee
that the production re-solver finds them. Proving identity of generated index
maps or execution requires more than the shape facts proved here.

```sh
(cd lean/shape && lake build Shape.GenerationRank)
OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc build @test/einsum/runtest-test_marker_composition
```
