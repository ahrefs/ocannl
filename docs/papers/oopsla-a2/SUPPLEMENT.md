# Checking the storage results and process summaries

The proof project and the timing analysis run independently. Neither
requires the compiler used for the CPU experiment.

## Proofs

Run from this directory with Elan and Lake. The first run may download
the pinned Lean 4.36.0 toolchain. The project uses the standard library.

```sh
lake check-build
lake build
```

Warnings are errors. The build checks worked examples and prints the
axioms of the main results. Use `lake clean` before rebuilding to repeat
all checks. The following files are in `Adjoint/`.

| Question | File | Declarations or checks |
| --- | --- | --- |
| What is a direct read? | `Storage.lean` | `store_iff`, `supports_iff`, `packed_minimal` |
| What does exact addition permit? | `Tropical.lean` | `covers_iff`, `binary_iff` |
| What changes after rounding? | `Incidence.lean` | `rounded`, `peak`, `pit`, `entails_iff`, `key_iff` |
| How are layouts selected? | `IncidenceLayout.lean` | `supports_iff_safe`, `selection`, `pullbacks`, `replay` |
| How many cells are necessary? | `IncidenceCapacity.lean` | `capacity_eq`, `minimum`, the corner and affine examples |
| What if only both backward sums are visible? | `Margins.lean` | `margins_iff`, `scatter_optimal`, `monotone_forced` |
| Which probe alphabets work? | `IncidenceBinary.lean`, `IncidenceSharp.lean` | `checked_iff`, `binary_insufficient`, `two_by_three` |
| How long must a common suite be? | `ProbeBound.lean` | `upper`, `lower` |
| How are representative writes checked? | `RoundedReplica.lean` | `compact_eq`, `compact_pullbacks`, `minimum` |

The formal rounding example uses integer sums with 24 significant bits,
nearest-even rounding and unbounded exponents. The probe inputs lie within
binary32 range. Both exact backward sums use the convention that every
tied winner receives the full contribution. The storage lower bound counts
fixed direct Boolean cells. Variable-length encodings and recomputation
have different interfaces.

## Measurements

Run `python3 data/summarize.py` with Python 3.9 or later. The script reads
the two supplied CSVs, verifies the design and memory counters and prints
a table per window. Each timing column is in microseconds.

- `rounded-cc.csv` and `rounded-cc-checked.csv` each contain 96 fresh
  process summaries. The second run checked the gate buffer before and
  after timing. Both checked the two computed arrays against independent
  expected backward results.
- The three replica counts are 1, 4 and 16. At each count eight orders
  each run P, Q, C and R once. P and Q use the same product implementation.
  C shares a gate over replicas. R recomputes the final comparison.
- Each process did eight warmups and 41 timed synchronized updates.
  The printed median and range summarize the eight **process medians**
  for one tag and size. Individual update samples are unavailable.
  Pool bytes measure the allocator's high-water count after warmup.
  They exclude storage outside that pool.
- These timings measure specialized compiled implementations. They do
  not time the general inference algorithm or its replay on the other
  fixtures. This package supports reanalysis of the recorded measurements.
  It does not include the compiler or rerun hardware measurements.
