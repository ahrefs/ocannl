# OOPSLA 2027 working draft · Sharing rounded winning predicates

Start with [the manuscript](paper.tex). Two occurrences selecting the same
address pair can disagree on who wins. A third pair can seem irrelevant
under exact addition and become decisive after rounding. The paper asks
how much direct storage is necessary once the arithmetic and the backward
observations are fixed.

- [Proof and data guide](SUPPLEMENT.md) and [full storage development](../../../lean/adjoint/README.md)
- [Layout inference and replay](../../../test/operations/gate_layouts.ml)
- [Compiled replica routes](../../../test/support/tropical_routes.ml) and [CPU benchmark](../../../test/operations/gate_rounded_bench.ml)
- [Prior work and claim boundaries](../../research/a2-related-work.md)

Two experiments support different claims. Inference over ten compiled
fixtures counts logical cells and replays the inferred reads on the host.
Only the specialized replica experiment compares compiled storage routes.
The [summary script](summarize.py) recovers the timing tables from the
process summaries. It also verifies the run design and both sets of memory
counters.

## Rebuild and check

From this directory, use a TeX distribution with `acmart`, TikZ, BibTeX
and the ACM reference style. Keep the generated files outside the source tree.

```sh
out=$(mktemp -d)
latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir="$out" paper.tex
echo "$out/paper.pdf"
python3 summarize.py ../../../lean/adjoint
```

To run the implementation examples from the repository root with the
OCaml dependencies installed, use the test harness.

```sh
OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc build @test/operations/runtest-gate_layouts @test/operations/runtest-gate_rounded
```

## Prepare the review supplement

From the directory containing `paper.tex`, run the following in a fresh
shell with Elan, Lake, zip, unzip and Python 3.9 or later. It packages the
proof sources before building them, changes the Lake package name and
removes project references from comments. It checks an unpacked copy.
Inspect the archive and PDF metadata again after any changes.

```sh
set -eu
src=../../../lean/adjoint
out=$(mktemp -d)
mkdir "$out/Adjoint"
cp SUPPLEMENT.md "$out/README.md"
cp "$src/lean-toolchain" "$out/"
for file in lakefile.toml lake-manifest.json; do
  sed 's/OcannlAdjoint/ReviewAdjoint/g' "$src/$file" > "$out/$file"
done
cp "$src/Adjoint.lean" "$out/"
for file in "$src"/Adjoint/*.lean; do
  sed 's/as gate_rounded.ml/as the compiled example/' "$file" > "$out/Adjoint/$(basename "$file")"
done
mkdir "$out/data"
cp summarize.py "$src/rounded-cc.csv" "$src/rounded-cc-checked.csv" "$out/data/"
(cd "$out" && zip -q -X supplement.zip README.md lean-toolchain lakefile.toml lake-manifest.json Adjoint.lean Adjoint/*.lean data/*.csv data/*.py)
mkdir "$out/check"
(cd "$out/check" && unzip -q ../supplement.zip && lake check-build && lake build && python3 data/summarize.py)
echo "$out/supplement.zip"
```

## Before submission

The [OOPSLA 2027 call](https://2027.splashcon.org/track/splashoopsla2027)
sets an initial limit of 23 pages excluding required statements,
references and supplementary material. The Data-Availability Statement
belongs immediately before the references. Confirm the artifact evaluation
decision with the authors. Disclose closely related work under review or
recently accepted, including the alignment paper if applicable.

A possible disclosure, to adapt to the actual submission state, follows.

> A related manuscript studies how source-level tensor declarations determine
> iteration maps. This manuscript begins with those maps as input and studies
> equivalence of rounded winning predicates and storage in the backward pass.
> The two papers share a motivating compiler. They address different semantic
> questions using separate proof developments and experiments.

This directory contains an internal draft. Only the typeset anonymous
paper and checked supplement are intended for review. Confirm all claims,
bibliography entries, author information, AI disclosures and relationships
to prior publications with the authors. Check the current call again
before submitting.
