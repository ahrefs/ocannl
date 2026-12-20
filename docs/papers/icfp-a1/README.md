# ICFP 2027 working draft · Observable alignment

Start with [the manuscript](paper.tex). Two identity views of one tensor
can leave its elements unchanged and produce different answers in a later
contraction. The paper asks what a compiler must remember to preserve all
clients and what suffices for a single known consumer.

- [Proof guide](SUPPLEMENT.md) and [full shape development](../../../lean/shape/README.md)
- [OCaml examples](../../../test/einsum/test_marker_composition.ml)
- [Prior work and claim boundaries](../../research/a1-related-work.md)

The opening example uses pseudocode. In the OCaml test above, `whole`
uses `"..r.. => ..r.."` and `middle` uses `"i,..r..,j => i,..r..,j"`.
The shared-use example in the paper applies `whole` after `middle`.
The first and third sums are 9,270 and 7,770 even though both
contractions see consumer widths 3, 3, 5.

Keep the paper's theorem about fixed-rank programs separate from termination
of the implementation. The example with identical axes and different reads
tests the distinction. The characterization of client behavior assumes
an already closed environment. Re-solving with new constraints changes the question.

## Rebuild and check

From this directory, use a TeX distribution with `acmart`, TikZ, BibTeX
and the ACM reference style. Keep the generated files outside the source tree.

```sh
out=$(mktemp -d)
latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir="$out" paper.tex
echo "$out/paper.pdf"
```

To run the implementation examples from the repository root with the
OCaml dependencies installed, use the test harness.

```sh
OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc build @test/einsum/runtest-test_marker_composition
```

## Prepare the review supplement

From the directory containing `paper.tex`, run the following in a fresh
shell with Elan, Lake, zip and unzip. It packages the
proof sources before building them, changes the Lake package name and
removes project references from comments. It checks an unpacked copy.
Inspect the archive and PDF metadata again after any changes.

```sh
set -eu
src=../../../lean/shape
out=$(mktemp -d)
mkdir "$out/Shape"
cp SUPPLEMENT.md "$out/README.md"
cp "$src/lean-toolchain" "$out/"
for file in lakefile.toml lake-manifest.json; do
  sed 's/OcannlShape/ReviewShape/g' "$src/$file" > "$out/$file"
done
for name in Placement Surface Identity Alignment Projection Contraction Program Solve Sharing Values Stripe Data; do
  sed -e 's/A closed fragment of §7 of the OCANNL formal core report. //' \
      -e 's/ (gh-ocannl-1476)//' \
      -e 's/in test_marker_composition.ml/in the shared example/' \
      "$src/Shape/$name.lean" > "$out/Shape/$name.lean"
done
printf '%s\n' 'import Shape.Data' 'import Shape.Sharing' 'import Shape.Stripe' > "$out/Shape.lean"
(cd "$out" && zip -q -X supplement.zip README.md lean-toolchain lakefile.toml lake-manifest.json Shape.lean Shape/*.lean)
mkdir "$out/check"
(cd "$out/check" && unzip -q ../supplement.zip && lake check-build && lake build)
echo "$out/supplement.zip"
```

## Before submission

The [ICFP 2027 call](https://icfp27.sigplan.org/track/icfp-2027-icfp-papers)
specifies ACM Small with numeric references. The full paper limit is 25
pages, including AI Use and excluding the bibliography and clearly marked
appendices. Check that figures remain legible in black and white. Submit
proofs as anonymous supplementary material alongside the manuscript.
External repository links cannot substitute for the supplement.

This directory contains an internal draft. Only the typeset anonymous
paper and checked supplement are intended for review. Confirm all claims,
bibliography entries, author information, AI disclosures and relationships
to prior publications with the authors. Check the current call again
before submitting.
