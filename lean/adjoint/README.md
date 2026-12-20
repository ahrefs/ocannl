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
