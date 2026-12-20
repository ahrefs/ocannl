# A0 search cost on a shared periodic row

Start from the [periodic example](a0-small-model.md). Replace the two
explicit 3s in the minimum-rank condition by tops. The original ends
already exclude a joint solution with the two marker tests, even if
we drop the rotation. Here the rotation matters. The store is

    x[5,3] ≈ [3,5]x     x ≼ [⊤]◇[⊤]     x[5] ≼ x     [5]x ≼ x.

Without the rotation, all three placements of [5,5] work. The rank
condition makes the shortest separate witnesses have rank three.
The equality forces an alternating word. Its two uses require
incompatible marker positions. Neither a length check nor separate tests
of the two uses can refute the conjunction.

## Count the work before comparing times

Write n for the rank limit and a for the number of atoms including top.
A row of length i has i + 1 possible marker positions. Direct enumeration
visits `Σ(i + 1) aⁱ` marked words for i from zero to n. The symbolic
reference visits `(n + 1)(n + 2)/2` pairs of a rank and a split. Each pair
then requires a scalar solve. The table counts attempts, including those
that fail before scalar propagation.

| Rank limit | Pairs | Marked words | Symbolic CPU ms | Ground CPU ms |
|---:|---:|---:|---:|---:|
| 2 | 6 | 34 | 0.054 | 0.082 |
| 4 | 15 | 547 | 0.210 | 1.231 |
| 6 | 28 | 7,108 | 0.503 | 15.662 |
| 8 | 45 | 83,653 | 0.995 | 128.440 |
| 23 | 300 | 3,318,547,053,652 | 10.444 | count only |

The first four rows refute only the chosen box. At 23 the small-model
theorem supplies a sufficient bound. The final ground count is a formula.
No timing was extrapolated. For several holes the counts multiply, and
each free scalar multiplies the ground count by a. These are measurements
of the Python implementations on one family. They say little about the
time taken by OCANNL's incremental solver or a compiled Lean program.

## Independent replay

Run `python3 -B docs/research/a0_cost.py` to check the split sets.
Add `--timing` to reproduce the measurements. The table reports median
process CPU time over five calls on Minix (Linux x86-64, AMD Ryzen AI Max+
395, CPython 3.14.4). Both procedures exhaust their domain even for a
positive input. Store construction and cutoff calculation occur before
timing. The symbolic times include replay of returned witnesses.

The [ground check](a0_cost.py) builds literal words directly, using
the finite alphabet of input atoms and the broadcast top. It reads
operand flanks from opposite ends of the result and checks flat equality
by tuple comparison. It shares the syntax with [the symbolic solver](a0_bounded.py).
It does not call that solver's placement generator, expansion, lowering,
or scalar propagation. Each procedure returns the **whole set** of joint
ranks and splits that admit some scalar assignment. We compare these
sets and independently replay each symbolic answer. This distinguishes
getting the right verdict by losing some valid placements from getting
every placement right.

* With just one of the two uses at limit eight, ranks 3, 5 and 7 succeed.
  Which end gets the marker changes with the use. Both procedures
  recover exactly those three splits on each input.
* Two rows of rank at most two each give 36 joint splits. All 36 work
  when two equations require the same scalar atom. Changing just its
  basis in the second equation refutes all 36.
* Both procedures refute the shared fork. On the chain
  `x ≼ y ≼ ◇[1]` with an exact 1 and rank limit two, y can have one
  or two axes. Its two rank-one splits permit five splits of x apiece.
  Its three rank-two splits permit three each. All 19 occur.
