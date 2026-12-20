# A2 · Storage in the backward pass

Run `lake build` in `lean/adjoint` with Elan. The project pins Lean 4.36.0 and
uses only Std. The build checks the proofs and concrete examples, treats warnings
as errors and prints the axioms of the main theorems. This is a mathematical
model for [#2977](https://github.com/ahrefs/ocannl/issues/2977), separate from
the OCaml build.

## What reverses

[Routing.lean](Adjoint/Routing.lean) starts with a finite list of events. Each
event reads two operands at addresses `p i` and `q i`, multiplies by a fixed
weight and accumulates at `r i`. Repeated events contribute repeatedly.

* `linearization` expands the perturbed contraction including its quadratic term.
* `adjoint` pairs the linear term with an output cotangent. Exchanging the output
  with each input in turn gives the two pullbacks, even with overlapping reads.
* `Examples.mask_overwrite` reproduces the mechanism behind
  [overlapping window gradients](../../test/operations/overlapping_window_grads.ml).
  For windows [3,2] and [2,1], the middle input loses then wins. Saving a single
  mask bit per input with the last write winning sends gradient 18 instead of 11
  to the middle input.

The model uses formal polynomial coefficients over integers. A mask is fixed for
the pullback. The theorems make no choice of derivative at a tie and give no
floating-point, parallel scheduling or compiler refinement guarantee.

## Which cells can be shared?

[Storage.lean](Adjoint/Storage.lean) checks direct reads on a finite event list.
A layout declares a capacity and a slot per event. For fixed data, `store_iff`
requires in-bounds slots and equal values whenever two events share a slot.
For an unknown function of a supplied dependency key, `supports_iff` instead
requires equal keys at each collision. A key that omits a dependency invalidates
the application of the result. An overly detailed key can waste space.

`choose_spec` minimizes allocated cells among supplied layouts. With arbitrary
address arithmetic, `packed_safe` and `packed_minimal` show that exactly one cell
per distinct active key suffices and is necessary for the universal guarantee.
The reference decision procedure checks pairs of events. It does not infer keys
from OCaml code or price the cost of computing addresses.

For two overlapping width-two windows the example selector chooses 2 cells for
an output-only key, 3 for input-only and 4 for the pair. Even restricted to
actual max gates, `Windows.max_gate_lower_bound` proves the 4-cell lower bound
for one fixed layout over all inputs. Two inputs suffice to distinguish every
pair of events. A winner index decoded on read, a packed bit encoding or
recomputation uses a different model.

## What selection preserves

[Backward.lean](Adjoint/Backward.lean) connects these results.
`selected_pullbacks` proves that materializing a function of the supplied key
and reading it at the chosen addresses leaves both pullbacks unchanged.
The executable examples run selection through the backward assignment. With
the same windows and cotangents, an output-only weight uses two cells and
gives [14,47,33], while the max gate uses four and gives [7,11,0]. These are
logical capacities. The reference store models the contents of each cell by a
list search. It makes no claim about a particular allocation or a speedup.
