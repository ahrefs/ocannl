#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: what a change reaches among this
# repository's own harnesses, read from their text and declarations.
# Usage: tools/test-affected-tests-repository.sh [--self-check] [--keep] [--only REGEX]
#
# Read one top-level ppx_ocannl library in tensor/dune with one explicit, nonempty
# list of lowercase-initial module basenames. Includes and ordered set expressions are outside
# this fixture. A missing library or unsupported list fails the leg.
# affected-reads: tools/dune_sexp.py --only '^harness legs of this repository$'
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.
# This leg reads the scan-case stubs directory:
# affected-reads: test/operations/scan_case_stubs/* --only '^harness legs of this repository$'
# It pins what every member's declarations select:
# affected-reads: @declarations --only '^harness legs of this repository$'

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
harness_require python3
harness_fixture

if harness_leg 'harness legs of this repository'; then
  # The ppx the #project legs expand their arms through, every module of its
  # stanza: read from there, since a module path spelled here would reach this
  # harness too, and a ppx module outside the declaration's glob must show.
  ppx_modules=$(python3 -B - "$root/tensor/dune" "$HERE" <<'PY'
import re
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from dune_sexp import parse

stanzas = parse(Path(sys.argv[1]).read_text(encoding="utf-8"), sys.argv[1])
[lib] = [s for s in stanzas if s[:1] == ["library"] and ["name", "ppx_ocannl"] in s]
[modules] = [f[1:] for f in lib if f[:1] == ["modules"]]
if not modules or not all(re.fullmatch(r"[a-z][a-zA-Z0-9_]*", m) for m in modules):
    sys.exit("expected an explicit list of ppx module basenames")
print(*modules)
PY
  ) || { report 1 'tensor/dune lists the ppx modules' 'cannot read ppx_ocannl modules'; ppx_modules=; }
  # Two owners of one basename (gh-ocannl-2342), spelled in two parts so this
  # harness's own text names neither: the driver harness copies the one beside
  # it (`$here/NAME`), never the summary's golden test of the same name.
  gs=gh1133_summary'.py'
  # The tables --stubbed checks, found as tools/typecheck-scan-cases.sh finds
  # them: each companion under scan_case_stubs names its table beside it.
  stubs=()
  for stub in "$root"/test/operations/scan_case_stubs/*; do
    [ ! -f "$stub" ] || stubs+=("${stub##*/}")
  done
  # Every question of this leg, asked in one call.
  # Spelled in two parts: the leg reads the member's text, not the runner's.
  rask tools/test-run''.sh
  rask benchmarks/fixture_digest.py
  rask tools/typecheck-scan-cases.sh
  rask "benchmarks/$gs"
  rask "test/operations/$gs"
  for name in ${stubs[@]+"${stubs[@]}"}; do
    rask "test/operations/scan_case_stubs/$name"
    rask "test/operations/${name%.*}.ml"
  done
  for m in $ppx_modules; do rask "tensor/$m.ml"; done
  rask_all
  ranswer tools/test-run''.sh
  rhas 'tools/test-run''.sh reaches a member of its harness whole' tools/test-test-run-bisect.sh
  ranswer benchmarks/fixture_digest.py
  rhas 'benchmarks/fixture_digest.py reaches the harness probing it' benchmarks/test-check-box.sh
  ranswer tools/typecheck-scan-cases.sh
  rhas 'the scan-case type check reaches its harness whole' tools/test-typecheck-scan-cases.sh
  ranswer "benchmarks/$gs"
  rhas "benchmarks/$gs reaches the harness copying it" benchmarks/test-gh1133-cells.sh
  ranswer "test/operations/$gs"
  if [ "$rc" = 0 ] && ! grep -qxF benchmarks/test-gh1133-cells.sh "$out"; then
    report 0 "test/operations/$gs, its namesake, does not"
  else report 1 "test/operations/$gs, its namesake, does not" "exit $rc; got [$(tr '\n' '|' <"$out")]"; fi
  for name in ${stubs[@]+"${stubs[@]}"}; do
    ranswer "test/operations/scan_case_stubs/$name"
    printf '%s\n' "tools/${0##*/} --only '^harness legs of this repository\$'" \
      "tools/test-typecheck-scan-cases.sh --only '^(1|10):'" >"$TMP/want"
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then
      report 0 "the stub $name reaches the legs over the repository tables and this leg, and nothing else"
    else report 1 "the stub $name reaches the legs over the repository tables and this leg, and nothing else" "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
    ranswer "test/operations/${name%.*}.ml"
    rhas "its table ${name%.*}.ml reaches those legs" "tools/test-typecheck-scan-cases.sh --only '^(1|10):'"
  done
  [ ${#stubs[@]} -ge 1 ] || report 1 'the repository has stubbed scan-case tables' 'none under test/operations/scan_case_stubs'
  for m in $ppx_modules; do
    ranswer "tensor/$m.ml"
    rhas "the ppx module $m reaches the #project legs" "tools/test-typecheck-scan-cases.sh --only '^(10|11|16):'"
  done
  # The legs that selector picks are exactly the ones over the repository's
  # tables, as their names say: a new such leg must join the declaration.
  if "$root/tools/test-typecheck-scan-cases.sh" --list-legs >"$TMP/legs" 2>&1; then
    sed -n 's/^LEG  //p' "$TMP/legs" >"$TMP/leg-names"
    picked=$(while IFS= read -r l; do [[ $l =~ ^(1|10): ]] && printf '%s\n' "$l"; done <"$TMP/leg-names")
    named=$(grep -F 'the repository tables' "$TMP/leg-names")
    if [ -n "$picked" ] && [ "$picked" = "$named" ]; then report 0 "'^(1|10):' selects exactly the legs over the repository tables"
    else report 1 "'^(1|10):' selects exactly the legs over the repository tables" "picked [$picked] named [$named]"; fi
    picked=$(while IFS= read -r l; do [[ $l =~ ^(10|11|16): ]] && printf '%s\n' "$l"; done <"$TMP/leg-names")
    named=$(grep -F '#project' "$TMP/leg-names")
    if [ -n "$picked" ] && [ "$picked" = "$named" ]; then report 0 "'^(10|11|16):' selects exactly the #project legs"
    else report 1 "'^(10|11|16):' selects exactly the #project legs" "picked [$picked] named [$named]"; fi
  else report 1 'tools/test-typecheck-scan-cases.sh lists its legs' "$(tail -n 3 "$TMP/legs")"; fi
  # Every declared selector of every harness selects some leg of it.
  bash "$root/tools/test-harnesses.sh" --list >"$TMP/members" || exit 2
  while IFS= read -r h; do
    grep -q '^# affected-reads: .* --only ' "$root/$h" || continue
    "$root/$h" --list-legs 2>/dev/null | sed -n 's/^LEG  //p' >"$TMP/leg-names"
    while IFS= read -r ere; do
      hit=0
      while IFS= read -r l; do [[ $l =~ $ere ]] && hit=1; done <"$TMP/leg-names"
      [ "$hit" = 1 ] && report 0 "$h: --only '$ere' selects a leg" ||
        report 1 "$h: --only '$ere' selects a leg" "its --list-legs: $(tr '\n' '|' <"$TMP/leg-names")"
    done < <(sed -n "s/^# affected-reads: .* --only '\\([^']*\\)'\$/\\1/p" "$root/$h")
  done <"$TMP/members"
fi

affected_close no-controls
