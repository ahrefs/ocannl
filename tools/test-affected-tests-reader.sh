#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: the reader without its probe, on the
# fixture project -- which per-test aliases a change reaches, the verdict
# trailer, the link-only ranking, --why, the git forms, and what it refuses.
# Usage: tools/test-affected-tests-reader.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.
# affected-reads: tools/dune-sexp.pl tools/pin-depends.pl

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
dune_shim

if harness_leg 'cold build'; then
  # On a build directory that has never built t6/word.txt, `dune rules` builds
  # it to print dyn.actual's rule, and its action's stderr line must not be
  # read as part of the answer (gh-ocannl-1389: "unexpected atom"). Only the
  # file `dune rules -o` writes is the answer; dune's own streams are kept apart.
  rm -rf "$repo/_build"
  rc=0
  (cd "$TMP" && DUNE_CACHE=disabled "$repo/tools/affected-tests.sh" --files t6/dyn.expected) >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'a cold build directory: what an action prints while dune rules builds an input is not read as rules' 0 \
    @t6/runtest-dyn $opaque_all
  mkdir -p "$TMP/kept" || exit 2
  rm -rf "$repo/_build"
  cold_label='negative control: reading dune rules'"'"' streams as its answer fails on the cold build, naming the atom'
  if TMPDIR=$TMP/kept DUNE_CACHE=disabled run_affected_mutant "$cold_label" \
      'my $text = slurp("$tmp/rules-out");' 'my $text = slurp("$tmp/rules-log") . slurp("$tmp/rules-out");' \
      --files t6/dyn.expected; then
    # The refusal names the atom and keeps the answer it refused (gh-ocannl-1431).
    # Which atom comes first is dune's: 3.24 prints the noise line alone, the 3.20
    # floor echoes the command first, wrapped in ANSI dim codes.
    if [ "$rc" = 2 ] && grep -Eq 'unexpected atom in dune rules output: ".+" at byte [0-9]+: ' "$err" &&
       grep -q noise-from-an-action "$TMP"/kept/affected-dune-rules.*.txt; then
      report_mutant 0 "$cold_label"
    else report_mutant 1 "$cold_label" "exit $rc; $(cat "$err")"; fi
  fi
fi

if harness_leg 'library chain'; then
  affected --files lib/helper.ml
  # shellcheck disable=SC2086 # the list is words by design
  expect 'with forced dune colour, a library module reaches tests through a library chain, an executable of another name, a variant, a scan reading it' 0 $reached_by_core
  grep -q 'lib/helper.ml: module Helper of library core (lib)' "$err" ||
    report 1 'the mapping names the owning module and library' "$(cat "$err")"
fi

if harness_leg 'sibling library'; then
  affected --files lib/leaf.ml
  expect 'a sibling library reaches only its own users (and the scan reading it)' 0 \
    @t1/runtest-t_leaf @t1/runtest-ta @t1/runtest-tb @t2/runtest-scan
  # t_leaf is compiled with -open Leaf, so its code can use Leaf's names bare; ta and tb name nothing.
  affected --referenced-only --files lib/leaf.ml
  expect 'a stanza compiled with -open is never ranked link-only' 0 @t1/runtest-t_leaf @t2/runtest-scan
fi

if harness_leg 'select choice'; then
  affected --files mid/choice.core.ml
  expect 'a (select) choice maps to its module' 0 @t1/runtest-t_core
fi

if harness_leg 'tests helper module'; then
  affected --files t1/shared.ml
  expect 'a module of a tests stanza (undescribed) reaches every tests stanza of its directory' 0 \
    @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb
fi

if harness_leg 'library module alias'; then
  affected --files t1/m_one.ml
  expect 'a per-module alias of a library is attributed by the module name' 0 @t1/runtest-m_one
fi

if harness_leg 'ppx rewriter'; then
  affected --files lib/myppx.ml
  expect 'a ppx rewriter reaches a library it preprocesses (an edge dune describe workspace omits)' 0 \
    @t1/runtest-m_one @t2/runtest-scan
  # tlib's code never names Myppx, but the rewriter that changed rewrites it: never link-only.
  affected --referenced-only --files lib/myppx.ml
  expect 'code a changed rewriter preprocesses is never ranked link-only' 0 @t1/runtest-m_one @t2/runtest-scan
fi

if harness_leg 'generated module'; then
  affected --files lib/lx.mll
  expect 'an .mll reaches both the generated module and the scan globbing lib/*.ml' 0 \
    @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
fi

if harness_leg 'golden'; then
  # The diff reading a golden is the alias's own action, which dune does not
  # dump; the golden's copy into the build is one of the alias's own targets.
  affected --files t2/gen-v1.expected
  # shellcheck disable=SC2086
  expect 'a golden lists the alias diffing it (and the aliases with undumped actions)' 0 \
    @t2/runtest-gen-v1 $opaque_all
fi

if harness_leg 'dune-project'; then
  affected --files dune-project
  expect 'dune-project reaches every per-test alias beneath it' 0 \
    @t1/runtest-m_one @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb \
    @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan \
    @t2/runtest-scenario_x @t2/slow-gen @t3/runtest-cfgread @t3/runtest-esc @t3/runtest-neg @t3/runtest-py @t3/runtest-t_plain @t3/runtest-t_stub \
    @t3/runtest-uses @t4/runtest-gated @t4/runtest-objs @t4/runtest-t_gate @t4/runtest-t_gate-pre \
    @t4/sub/runtest-t_sub @t5/slow-usesh @t6/runtest-dyn @t6/runtest-inc @t7/runtest-g7 @t7/runtest-inc
  # A first tier spanning most of the suite says so (gh-ocannl-1765), keeping the slow- aliases
  # no CI job runs local (slow-gen, slow-usesh); a narrow one does not.
  cross_label='a first tier over half the per-test aliases is called cross-cutting, a narrow one is not'
  if [ "$rc" = 0 ] &&
     grep -q '^affected: CROSS-CUTTING: 31 of the 31 per-test aliases rank first, so this change is cross-cutting: a full-suite run on a CPU-only box before the merge (`env OCANNL_BACKEND=cc tools/test-run''.sh run --expect-backend cc runtest -j 4`, then `tools/owed-run''.sh record <its run directory>`) owns the full list but its 2 slow- alias(es) (listed below), which no CI job runs: run those locally or fold them into `build @runtest <slow-alias>...` (recordable via `tools/owed-run''.sh record`);' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t2/slow-gen' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t5/slow-usesh' "$err"; then
    affected --files lib/leaf.ml
    if [ "$rc" = 0 ] && [ -s "$out" ] && ! grep -q 'CROSS-CUTTING' "$err"; then report 0 "$cross_label"
    else report 1 "$cross_label" "a narrow change: exit $rc; $(tr '\n' '|' <"$err")"; fi
    # The slow- aliases ranked link-only count too (local review): with core's helper changed, 10 of
    # the 31 rank first by a mutant threshold, slow-gen among the link-only ones.
    local_slow_label='negative control: the slow- aliases kept local include the link-only ones'
    printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
    if run_affected_mutant "$local_slow_label" \
        'return $n_all && 2 * $n_first > $n_all;' 'return $n_all && $n_first;' HEAD -- lib; then
      if [ "$rc" = 0 ] && grep -qx 'affected: link-only: @t2/slow-gen' "$err" &&
         grep -q 'but its 2 slow- alias(es) (listed below)' "$err" &&
         grep -qxF 'affected: CROSS-CUTTING slow: @t2/slow-gen' "$err" &&
         grep -qxF 'affected: CROSS-CUTTING slow: @t5/slow-usesh' "$err"; then
        report_mutant 0 "$local_slow_label"
      else report_mutant 1 "$local_slow_label" "exit $rc; $(tr '\n' '|' <"$err")"; fi
    fi
  else report 1 "$cross_label" "dune-project: exit $rc; $(tr '\n' '|' <"$err")"; fi
fi

# The pins an opam template moved (gh-ocannl-3208). The packages are ones every OCaml switch has a
# library of; a pin of one reaches what names the library, wherever the package comes from.
if harness_leg 'moved pins'; then
  mkdir -p "$repo/pins" && cp "$HERE/pin-depends.pl" "$repo/tools/" || exit 2
  cat >"$repo/pins/dune" <<'DUNE'
(library (name wraps) (modules wraps) (libraries unix))
(test (name p_direct) (modules p_direct) (libraries unix))
(test (name p_via) (modules p_via) (libraries wraps))
(test (name p_sub) (modules p_sub) (libraries compiler-libs.common))
(test (name p_opt) (modules p_opt pick) (libraries (select pick.ml from (not_here.sub -> pick.a.ml) (-> pick.b.ml))))
(test (name p_none) (modules p_none))
DUNE
  for f in wraps p_direct p_via p_sub p_opt pick.a pick.b p_none; do echo 'let () = ()' >"$repo/pins/$f.ml"; done
  for f in p_direct p_via p_sub p_opt p_none; do : >"$repo/pins/$f.expected"; done
  template=$repo/fx.opam.template
  pins() { # PACKAGE=REF...: the template that pins these
    local p
    { echo 'pin-depends: ['
      for p in "$@"; do printf '  ["%s.dev" "git+https://example.invalid/%s.git#%s"]\n' "${p%%=*}" "${p%%=*}" "${p#*=}"; done
      printf ']'; } >"$template"
  }
  c1=1111111111111111111111111111111111111111 c2=2222222222222222222222222222222222222222
  pins unix=$c1 compiler-libs=0.1 not_here=$c1 nobody=$c1
  git_q add -A && git_q commit -qm pins || exit 2
  # Any changed template is data that an action not dumped here may read, so $opaque_all is listed
  # for each: what a moved pin adds stands beside it.
  pins unix=$c2 compiler-libs=0.1 not_here=$c1 nobody=$c1
  affected HEAD
  # shellcheck disable=SC2086
  expect 'a moved pin reaches the tests that name its package, and those linking a library that does' 0 \
    @pins/runtest-p_direct @pins/runtest-p_via $opaque_all
  if [ "$(tail -n 1 "$out")" = @pins/runtest-p_via ] && grep -qx 'affected: link-only: @pins/runtest-p_via' "$err"; then
    report 0 'the latter only link it, so they are listed last'
  else report 1 'the latter only link it, so they are listed last' "$(tail -n 2 "$out" | tr '\n' ' '); $(tr '\n' '|' <"$err")"; fi
  affected --referenced-only HEAD
  # shellcheck disable=SC2086
  expect '--referenced-only keeps those that name it' 0 @pins/runtest-p_direct $opaque_all
  affected --why @pins/runtest-p_via --why @pins/runtest-p_direct HEAD
  if grep -qF 'fx.opam.template (it moved the pin of unix, whose library the stanza names)' "$err" &&
     grep -qF 'link-only on its account: it links only a library naming a package whose pin moved: tests p_via (pins) -> library wraps (pins)' "$err"; then
    report 0 '--why names the template, the package and the library between'
  else report 1 '--why names the template, the package and the library between' "$(grep 'why' "$err" | tr '\n' '|')"; fi
  # shellcheck disable=SC2086
  reach_control 'without the external edges a moved pin reaches no test' \
    'for my $package (moved_pins($p)) {' 'for my $package (()) {' HEAD \
    -- @pins/runtest-p_direct @pins/runtest-p_via $opaque_all -- $opaque_all
  # A module change beside it is ranked by its names as ever, and the pin's direct users stay first.
  printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
  affected --referenced-only HEAD
  # shellcheck disable=SC2086
  expect 'a library edit beside it leaves the direct users first and the indirect ones link-only' 0 \
    @pins/runtest-p_direct @t2/runtest-scan $opaque_all
  git_q checkout -q -- lib/helper.ml
  pins unix=$c1 compiler-libs=0.2 not_here=$c1 nobody=$c1
  affected HEAD
  # shellcheck disable=SC2086
  expect 'a moved tag reaches the users of PACKAGE.SUB' 0 @pins/runtest-p_sub $opaque_all
  pins unix=$c1 compiler-libs=0.1 not_here=$c2 nobody=$c1
  affected HEAD
  # shellcheck disable=SC2086
  expect 'a package this switch lacks reaches its optional users' 0 @pins/runtest-p_opt $opaque_all
  pins unix=$c1 compiler-libs=0.1 not_here=$c1 nobody=$c2
  affected HEAD
  # shellcheck disable=SC2086
  expect 'one no stanza names reaches none' 0 $opaque_all
  if grep -qF 'the pin of nobody moved: no stanza names a library of it' "$err"; then report 0 'and stderr says so'
  else report 1 'and stderr says so' "$(tr '\n' '|' <"$err")"; fi
  pins not_here=$c1 nobody=$c1 compiler-libs=0.1 unix=$c1
  perl -pi -e 's/^  /  # moved\n  /' "$template"
  affected HEAD
  # shellcheck disable=SC2086
  expect 'another order and a comment move no pin' 0 $opaque_all
  pins unix=$c1 compiler-libs=0.1 not_here=$c1 nobody=$c1
  perl -pi -e 's/compiler-libs[.]dev/compiler-libs.1.0/' "$template"
  affected HEAD
  # shellcheck disable=SC2086
  expect 'the version a package is pinned as is part of its pin' 0 @pins/runtest-p_sub $opaque_all
  pins compiler-libs=0.1 not_here=$c1 nobody=$c1
  affected HEAD
  # shellcheck disable=SC2086
  expect 'a pin that is gone moved' 0 @pins/runtest-p_direct @pins/runtest-p_via $opaque_all
  git_q commit -qam gone && git_q checkout -q HEAD~1 -- fx.opam.template
  affected HEAD~1..HEAD
  # shellcheck disable=SC2086
  expect 'a range compares its two ends, whatever the worktree holds' 0 \
    @pins/runtest-p_direct @pins/runtest-p_via $opaque_all
  affected --files fx.opam.template
  # shellcheck disable=SC2086
  expect '--files has no old side, so every pin counts' 0 \
    @pins/runtest-p_direct @pins/runtest-p_via @pins/runtest-p_sub @pins/runtest-p_opt $opaque_all
  if grep -qF 'no old side to compare its pins with, so every pin in it counts as moved' "$err"; then report 0 'and says so'
  else report 1 'and says so' "$(tr '\n' '|' <"$err")"; fi
  echo 'pin-depends: "x"' >"$template"
  affected --files fx.opam.template
  if [ "$rc" = 0 ] && grep -qF 'its pins are unread on one side' "$err"; then report 0 'a field that is not read is said'
  else report 1 'a field that is not read is said' "exit $rc; $(tr '\n' '|' <"$err")"; fi
fi

if harness_leg 'dune file elsewhere'; then
  # t1/dune makes made.txt, which a t3 rule reads.
  affected --files t1/dune
  expect 'a dune file reaches the rules elsewhere that read the files it makes' 0 \
    @t1/runtest-m_one @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb @t3/runtest-uses
fi

if harness_leg 'test with no libraries'; then
  # t_plain names no library, so neither describe answer lists its stanza.
  affected --files t3/t_plain.ml
  expect 'a test stanza naming no library is still found, through its executable' 0 @t3/runtest-t_plain
fi

if harness_leg 'opaque action'; then
  # t_plain has no golden: dune runs it as the alias's own action under the
  # stanza's (deps), which `dune rules` does not show; this reader reads them
  # in t3/dune. Only an alias whose stanzas it cannot read is listed blind.
  affected --files t3/plain.cfg
  # shellcheck disable=SC2086
  expect 'a data file lists every alias whose action dune does not dump' 0 $opaque_all
fi

if harness_leg 'foreign stubs'; then
  affected --files lib/stubbed_c.c
  expect 'a C stub reaches the library whose stub archive bundles its object' 0 @t3/runtest-t_stub
  affected --files t3/cexe_c.c
  expect 'a C stub no archive bundles reaches every executable and test stanza of its directory' 0 \
    @t3/runtest-cfgread @t3/runtest-esc @t3/runtest-neg @t3/runtest-py @t3/runtest-t_plain @t3/runtest-t_stub \
    @t3/runtest-uses
fi

if harness_leg 'negated glob'; then
  affected --files mid/mid.ml
  expect 'a [!set] glob matches outside its set (the select-choice leg pins the inside)' 0 \
    @t1/runtest-t_core @t3/runtest-neg
fi

if harness_leg 'escaped glob'; then
  affected --files 'docs/{x}one.md'
  # dune prints `\{x\}*.md` as `{x}*.md`: the escapes are gone, so braces are also read literally.
  # shellcheck disable=SC2086
  expect 'a glob with escaped characters matches the file it names' 0 @t3/runtest-esc $opaque_all
fi

if harness_leg 'copied file'; then
  # cfg/ has no dune file; t3 copies cfg/base.cfg in (copy_files), a rule
  # reads the copy, and t_plain's (deps) name it.
  affected --files cfg/base.cfg
  # shellcheck disable=SC2086
  expect 'a file copied into a directory reaches the rules reading the copy' 0 @t3/runtest-cfgread $opaque_all
fi

if harness_leg 'batched query'; then
  # A tiny budget splits `dune rules` into many calls; the answer must not move.
  affected --files cfg/base.cfg
  cp "$out" "$TMP/whole"
  rc=0
  (cd "$TMP" && OCANNL_TOOL_AFFECTED_ARGS=40 "$repo/tools/affected-tests.sh" --files cfg/base.cfg) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && [ -s "$out" ] && cmp -s "$TMP/whole" "$out"; then
    report 0 'dune rules queried in small batches gives the same list'
  else report 1 'dune rules queried in small batches gives the same list' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'generated targets'; then
  generated_targets
  control 'the more specific name excludes the shorter unit' \
    '($near->{$_} // "") eq $unit' 'index($_, "${unit}_") == 0' \
    --files owners/foo_bar.ml -- @owners/runtest-foo_bar
  control 'a generated dependency is followed regardless of extension' \
    '!$product{$rel} && $rel !~' '$rel !~ $artifact && $rel !~' \
    --files owners/emit.ml -- @owners/runtest-read_js @owners/runtest-read_ml @owners/runtest-read_obj
  affected --files owners/make_data.ml
  expect 'the longest unit owns its underscore target' 0 @owners/runtest-foo_bar
  affected --why all --files owners/native_c.c
  expect 'a stub object belongs to its library' 0 @owners/runtest-read_stub @owners/runtest-read_foreign @owners/runtest-read_archive
  if [ "$rc" != 0 ] || grep -Fq 'reads owners/native_c.c' "$err"; then
    report 1 'the reader followed a compiled stub as a user rule' "$(tail -8 "$err")"
  else report 0 'the compiled stub reaches its test through the library alone'; fi
fi

if harness_leg 'compiled ppx golden'; then
  printf '(test (name t_gate_expected) (modules t_gate_expected))\n' >>"$repo/t4/dune"
  affected --files t4/t_gate_expected.ml
  expect 'a compiled golden also reaches its unprobed diff' 0 @t4/runtest-t_gate-pre @t4/runtest-t_gate_expected
fi

if harness_leg 'compiled artifacts'; then
  # objs.actual reads inert's compiled interfaces without linking it.
  affected --files t4/inert.ml
  expect 'a rule reading a stanza'"'"'s compiled objects is reached through that stanza' 0 @t4/runtest-objs
fi

if harness_leg 'alias dependency'; then
  # gated.actual needs the alias runtest-t_gate, listed for its changed executable.
  affected --files t4/t_gate.ml
  expect 'an alias whose rules need a listed alias is listed too' 0 @t4/runtest-gated @t4/runtest-t_gate @t4/runtest-t_gate-pre
  # runtest-pkg and runtest-t_gate are listed only because their actions are unknown;
  # what needs them is listed with them, in their tier (gh-ocannl-1431 review).
  affected --files docs/other.md
  # shellcheck disable=SC2086
  expect 'an alias needing one listed only blind is listed with it' 0 $opaque_all
fi

if harness_leg 'run-and-diff golden'; then
  # runtest-py runs and diffs in its own action and owns a golden; taken for a
  # golden pair, it was never listed for the file its own (deps) name outside its
  # directory (gh-ocannl-1431). With no rule-made target beside its golden it is
  # opaque, and listed blind.
  affected --files cfg/extra.py
  # shellcheck disable=SC2086
  expect 'a run-and-diff alias owning a golden is opaque, so a file its (deps) name lists it' 0 $opaque_all
fi

if harness_leg 'dune subtree'; then
  affected --files t4/dune
  expect 'a dune file reaches the per-test aliases of the directories beneath it' 0 \
    @t4/runtest-gated @t4/runtest-objs @t4/runtest-t_gate @t4/runtest-t_gate-pre @t4/sub/runtest-t_sub
fi

if harness_leg 'underscore target'; then
  # runtest-t_gate-pre diffs t_gate_actual.ml, which pre.exe makes: the test/ppx shape (its
  # name owner, t_gate, is not reached; runtest-t_gate shares the t_gate_ targets, and gated needs it).
  affected --files t4/pre.ml
  expect 'an alias owns the UNIT_ targets beside it, and so the executable their rules run' 0 \
    @t4/runtest-gated @t4/runtest-t_gate @t4/runtest-t_gate-pre
fi

if harness_leg 'CDPATH'; then
  # Invoked by a relative path, the root lookup must not follow CDPATH to a
  # decoy holding a tools/ directory (and print it on stdout).
  mkdir -p "$TMP/decoy/tools" || exit 2
  rc=0
  (cd "$repo" && CDPATH="$TMP/decoy" tools/affected-tests.sh --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'CDPATH does not move the repository root' 0 $reached_by_core
fi

if harness_leg 'undescribed stanza'; then
  affected --files lib/optlib.ml
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: lib/optlib.ml' "$err" &&
     grep -q 'does not build: library optlib (lib)' "$err" && [ "$(cat "$out")" = @t2/runtest-scan ]; then
    report 0 'a module of a library this build does not compile is UNMAPPED, exit 3, its rule readers still listed'
  else report 1 'a module of a library this build does not compile is UNMAPPED, exit 3, its rule readers still listed' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'OS-gated Metal probe module'; then
  # On Linux this is the actual Metal gate. On macOS reverse the comparison
  # value so the same fixture exercises both Dune enablement outcomes.
  gate=macosx
  [ "$(ocamlc -config-var system)" != macosx ] || gate=linux
  probe_dir=test/metal_probe
  ml_ext=.ml
  probe=$probe_dir/metal_hang_probe$ml_ext
  mkdir -p "$repo/$probe_dir" || exit 2
  printf 'let () = ()\n' >"$repo/$probe"
  printf '(executable (name metal_hang_probe) (optional) (modules metal_hang_probe) (enabled_if (= %%{system} %s)) (libraries fixture_probe_library_missing_everywhere))\n' \
    "$gate" >"$repo/$probe_dir/dune"
  git_q add -A test && git_q commit -qm os-gated-probe || exit 2
  affected --files "$probe"
  if alias_reader_completed && [ "$verdict" = ok ] && [ ! -s "$out" ] &&
     grep -q "^affected: $probe: stanzas disabled on system .*: executable metal_hang_probe$" "$err"; then
    report 0 'a wholly OS-disabled directory owns its module without owing aliases'
  else report 1 'a wholly OS-disabled directory owns its module without owing aliases' "exit $rc; $(cat "$out" "$err")"; fi

  printf '(executable (name other) (modules other))\n' >>"$repo/$probe_dir/dune"
  printf 'let () = ()\n' >"$repo/$probe_dir/other.ml"
  git_q add -A test && git_q commit -qm mixed-probe || exit 2
  affected --files "$probe"
  if alias_reader_completed && [ "$verdict" = incomplete ] && grep -qF "UNMAPPED: $probe" "$err"; then
    report 0 'a directory with mixed enablement keeps the ordinary mapping requirement'
  else report 1 'a directory with mixed enablement keeps the ordinary mapping requirement' "exit $rc; $(cat "$out" "$err")"; fi
  # Leave only the false guard in the probe's own file. The enabled
  # executable comes from a parent include and still makes the directory mixed.
  git_q restore --source=HEAD~1 "$probe_dir/dune" || exit 2
  parent=${probe_dir%/*}
  printf '(include extra.inc)\n' >"$repo/$parent/dune"
  printf '(subdir metal_probe (executable (name other) (modules other)))\n' >"$repo/$parent/extra.inc"
  git_q add -A test && git_q commit -qm included-mixed-probe || exit 2
  affected --files "$probe"
  if alias_reader_completed && [ "$verdict" = incomplete ] && grep -qF "UNMAPPED: $probe" "$err"; then
    report 0 'a parent include can make an apparently disabled directory mixed'
  else report 1 'a parent include can make an apparently disabled directory mixed' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'off-build reach'; then
  # What a build that compiles opt9 would reach (gh-ocannl-1651: cuda_backend.ml on a Mac): sel
  # links it through a (select) by its local name, which dune lists by its public one, so this
  # build has no edge to it; its tests are named when their own code names Opt9.
  mkdir -p "$repo/t9/opt" || exit 2
  printf '(library (name opt9) (public_name fx.opt9) (optional) (modules opt9) (libraries not_installed_anywhere))\n' \
    >"$repo/t9/opt/dune"
  printf 'let () = ()\n' >"$repo/t9/opt/opt9.ml"
  cat >"$repo/t9/dune" <<'DUNE'
(library
 (name sel)
 (public_name fx.sel)
 (modules sel choice9)
 (libraries (select choice9.ml from (opt9 -> choice9.on.ml) (-> choice9.off.ml))))
(test (name t_sel_named) (modules t_sel_named) (libraries sel))
(test (name t_sel_plain) (modules t_sel_plain) (libraries sel))
DUNE
  for f in sel choice9.on choice9.off t_sel_plain; do printf 'let () = ()\n' >"$repo/t9/$f.ml"; done
  printf 'let () = ignore Opt9.x\n' >"$repo/t9/t_sel_named.ml"
  git_q add -A t9 && git_q commit -qm select-optional || exit 2
  affected --files t9/opt/opt9.ml
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: t9/opt/opt9.ml' "$err" && [ ! -s "$out" ] &&
     grep -q 'OFF-BUILD: t9/opt/opt9.ml is a module of library fx.opt9 (t9/opt), which this build does not compile. Where it is compiled, library fx.sel (t9) links it (by name or a (select)), reaching 2 per-test alias(es)' "$err" &&
     grep -q '1 of them name the module in their own code (or hold code not all known), named below, 1 only link it' "$err" &&
     [ "$(grep '^affected: off-build: ' "$err")" = 'affected: off-build: @t9/runtest-t_sel_named' ]; then
    report 0 'an off-build module names what a build compiling it reaches, on stderr only, still exit 3'
  else report 1 'an off-build module names what a build compiling it reaches, on stderr only, still exit 3' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'off-build library edge'; then
  # offb requires offa by its local name; external-lib-deps names offa by its
  # public one, and neither is compiled here, so the edge is skipped, not fatal.
  affected --files opt/offa.ml
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: opt/offa.ml' "$err" &&
     grep -q 'library offa (required by library fx.offb (opt)) is not in this build, nor is the stanza requiring it; edge skipped' "$err"; then
    report 0 'a library a stanza this build does not compile requires by its local name is skipped and said so'
  else report 1 'a library a stanza this build does not compile requires by its local name is skipped and said so' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'dune file'; then
  affected --files t2/dune
  expect 'a changed dune file lists every per-test alias of its directory, never an aggregate' 0 \
    @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen
fi

if harness_leg 'data read'; then
  affected --files docs/notes.md
  # shellcheck disable=SC2086
  expect 'a non-OCaml file a rule reads lists that rule'"'"'s alias' 0 @t2/runtest-scan $opaque_all
  affected --files docs/other.md
  printf '%s\n' $opaque_all | sort >"$TMP/want"
  if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out" && grep -q 'unread: docs/other.md' "$err"; then
    report 0 'a file no rule reads lists only the undumped actions and says so'
  else report 1 'a file no rule reads lists only the undumped actions and says so' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'unmapped'; then
  affected --files nowhere/ghost.ml
  if [ "$rc" = 3 ] && [ ! -s "$out" ] && grep -q 'UNMAPPED: nowhere/ghost.ml' "$err"; then
    report 0 'an .ml no stanza owns and no rule reads is UNMAPPED, exit 3'
  else report 1 'an .ml no stanza owns and no rule reads is UNMAPPED, exit 3' "exit $rc; $(cat "$out" "$err")"; fi
fi

if harness_leg 'deleted module'; then
  # gh-ocannl-2671: a module the change deleted has no stanza to own it, and is not UNMAPPED for
  # that. It reaches the stanza that lost it. The first two cases delete from an IMPLICIT module
  # set, so no dune file changes with it and the deletion alone reaches the alias expected: `imp`
  # loses a module of its own directory, `inc` (include_subdirs) one from the directory below
  # it. The third deletes from an explicit list beside a library this build does not compile, as
  # a real deletion does (staging#2525: `ir` beside the optional backends): the old dune file
  # says who lost it. The fourth loses a module of such an uncompiled library itself.
  deleted_base=$(git_q rev-parse HEAD) || exit 2
  mkdir -p "$repo/imp" "$repo/timp" "$repo/inc/sub" "$repo/tinc" "$repo/exp" "$repo/texp" "$repo/off" "$repo/ord" "$repo/tdel" "$repo/tdel_open" "$repo/tsub/cases" "$repo/tsub/deep/inner" "$repo/tdel_off" || exit 2
  printf '(library (name imp))\n' >"$repo/imp/dune"
  printf '(test (name t_imp) (modules t_imp) (libraries imp))\n' >"$repo/timp/dune"
  printf '(include_subdirs unqualified)\n(library (name inc))\n' >"$repo/inc/dune"
  printf '(test (name t_inc) (modules t_inc) (libraries inc))\n' >"$repo/tinc/dune"
  printf '(library (name exp_a) (modules exp_a exp_gone))\n(library (name exp_off) (modules exp_off) (optional) (libraries not_installed_anywhere))\n' >"$repo/exp/dune"
  printf '(test (name t_exp) (modules t_exp) (libraries exp_a))\n' >"$repo/texp/dune"
  printf '(library (name offlib) (optional) (libraries not_installed_anywhere))\n' >"$repo/off/dune"
  printf '(library (name ord_a) (modules :standard \\ ord_b))\n(library (name ord_b) (modules ord_b \\ ord_gone))\n' >"$repo/ord/dune"
  printf '(test (name td_a) (modules td_a))\n(test (name td_b) (modules td_b))\n' >"$repo/tdel/dune"
  printf '(test (name td_lit) (modules td_lit))\n(test (name td_open) (modules :standard \\ td_lit))\n' >"$repo/tdel_open/dune"
  printf '(subdir cases (test (name td_sub) (modules td_sub td_sub_h)))\n(subdir deep (subdir inner (test (name td_deep) (modules td_deep))))\n' >"$repo/tsub/dune"
  printf '(test (name td_off_run) (modules :standard \\ td_off_lib))\n(library (name td_off_lib) (optional) (libraries not_installed_anywhere))\n' >"$repo/tdel_off/dune"
  for f in imp/imp_a.ml imp/imp_b.ml timp/t_imp.ml inc/inc_a.ml inc/sub/inc_b.ml tinc/t_inc.ml \
    exp/exp_a.ml exp/exp_gone.ml exp/exp_off.ml texp/t_exp.ml off/off_a.ml off/off_b.ml \
    ord/ord_main.ml ord/ord_b.ml ord/ord_gone.ml lib/stray.ml \
    tdel/td_a.ml tdel/td_b.ml tdel/stray.ml tdel_open/td_lit.ml tdel_open/td_open.ml tdel_open/td_helper.ml \
    tsub/cases/td_sub.ml tsub/cases/td_sub_h.ml tsub/deep/inner/td_deep.ml \
    tdel_off/td_off_run.ml tdel_off/td_off_helper.ml tdel_off/td_off_lib.ml; do
    printf 'let () = ()\n' >"$repo/$f"
  done
  for f in tdel/td_a.mli tdel/td_a.expected tdel/td_b.expected tdel_open/td_lit.expected tdel_open/td_open.expected \
    tsub/cases/td_sub_h.mli tsub/cases/td_sub.expected tsub/deep/inner/td_deep.expected tdel_off/td_off_run.expected; do
    : >"$repo/$f"
  done
  git_q add imp timp inc tinc exp texp off ord lib/stray.ml tdel tdel_open tsub tdel_off && git_q commit -qm 'deleted-module fixture' || exit 2
  rm -f "$repo/imp/imp_b.ml" || exit 2
  affected HEAD
  expect 'a module the change deleted reaches the stanza that lost it, the list complete' 0 @timp/runtest-t_imp
  grep -q 'imp/imp_b.ml: deleted module Imp_b, which no stanza owns any more; reaching every stanza there whose modules are or were not a literal list, in its directory' "$err" ||
    report 1 'the mapping names the deletion' "$(tr '\n' '|' <"$err")"
  # The mutant must report the deleted module as UNMAPPED, rather than fail for another reason.
  deleted_label='negative control: reading the deletion is what keeps a deleted module from UNMAPPED'
  if run_affected_mutant "$deleted_label" '} elsif (!@ix && $deleted{$p} && !-e $p && !-l $p) {' '} elsif (0) {' HEAD; then
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: imp/imp_b.ml' "$err" && ! grep -qx @timp/runtest-t_imp "$out"; then report_mutant 0 "$deleted_label"
    else report_mutant 1 "$deleted_label" "mutant exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  fi
  git_q checkout -q -- imp || exit 2
  rm -f "$repo/inc/sub/inc_b.ml" || exit 2
  affected HEAD
  expect 'one compiled from the directory above (include_subdirs) reaches the stanza there' 0 @tinc/runtest-t_inc
  above_label='negative control: the walk to the directory above is what maps a module compiled from there'
  if run_affected_mutant "$above_label" '        last if @here || $up eq ".";' '        last;' HEAD; then
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: inc/sub/inc_b.ml' "$err"; then report_mutant 0 "$above_label"
    else report_mutant 1 "$above_label" "mutant exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  fi
  git_q checkout -q -- inc || exit 2
  # An explicit list loses a module, its dune listing edited with it, beside a library this build
  # does not compile: the old dune file names the loser, so the uncompiled sibling is no owner.
  rm -f "$repo/exp/exp_gone.ml" || exit 2
  (cd "$repo/exp" && sed 's/(modules exp_a exp_gone)/(modules exp_a)/' dune >dune.edited && mv dune.edited dune) || exit 2
  affected HEAD
  if [ "$rc" = 0 ] && ! grep -q 'UNMAPPED' "$err" && grep -qx @texp/runtest-t_exp "$out" &&
    grep -q 'exp/exp_gone.ml: deleted module Exp_gone, which no stanza owns any more; reaching the stanza that listed it, in its directory: library exp_a (exp)' "$err"; then
    report 0 'a module deleted from an explicit list is mapped to the stanza that listed it, an uncompiled sibling beside it'
  else report 1 'a module deleted from an explicit list is mapped to the stanza that listed it, an uncompiled sibling beside it' "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  listed_label='negative control: the old dune file is what tells the loser from an uncompiled sibling'
  if run_affected_mutant "$listed_label" '    if (-f $file) {' '    if (-f $file) { return undef;' HEAD; then
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: exp/exp_gone.ml' "$err"; then report_mutant 0 "$listed_label"
    else report_mutant 1 "$listed_label" "mutant exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  fi
  git_q checkout -q -- exp || exit 2
  # A name a `modules` field subtracts is not one it lists: `ord_b` held `(modules ord_b \ ord_gone)`,
  # and the module was `ord_a`'s (`:standard \ ord_b`). Neither set is a literal list, so both
  # stanzas are reached, the owner among them.
  rm -f "$repo/ord/ord_gone.ml" || exit 2
  (cd "$repo/ord" && sed 's/ord_b \\ ord_gone/ord_b/' dune >dune.edited && mv dune.edited dune) || exit 2
  affected HEAD
  ord_line=$(grep '^affected: ord/ord_gone.ml: ' "$err")
  case $ord_line in
    *'reaching every stanza there whose modules are or were not a literal list, in its directory: '*'library ord_a (ord)'*'library ord_b (ord)'*)
      if [ "$rc" = 0 ]; then report 0 'a module a modules field subtracts is not listed by it: every stanza with a non-literal set is reached'
      else report 1 'a module a modules field subtracts is not listed by it: every stanza with a non-literal set is reached' "exit $rc; $ord_line"; fi ;;
    *) report 1 'a module a modules field subtracts is not listed by it: every stanza with a non-literal set is reached' "exit $rc; $ord_line; $(tr '\n' '|' <"$err")" ;;
  esac
  subtracted_label='negative control: a literal list is what makes a mention a listing'
  if run_affected_mutant "$subtracted_label" '    if (!$m || grep { ref $_ || /^[:\\]|%\{/ } @$m) { push @{$old{open}}, dnames($ds); next }' '    if (!$m) { push @{$old{open}}, dnames($ds); next }' HEAD; then
    if grep -q '^affected: ord/ord_gone.ml: deleted module Ord_gone, which no stanza owns any more; reaching the stanza that listed it, in its directory: library ord_b (ord)' "$err"; then report_mutant 0 "$subtracted_label"
    else report_mutant 1 "$subtracted_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
  git_q checkout -q -- ord || exit 2
  # A module of a library this build does not compile: this build cannot run what its deletion
  # reaches, so it stays UNMAPPED, with the off-build line a live module of it gets.
  rm -f "$repo/off/off_b.ml" || exit 2
  affected HEAD
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: off/off_b.ml' "$err" && grep -q 'OFF-BUILD: off/off_b.ml' "$err"; then
    report 0 'a module deleted from a library this build does not compile stays UNMAPPED, exit 3, off-build'
  else report 1 'a module deleted from a library this build does not compile stays UNMAPPED, exit 3, off-build' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  git_q checkout -q -- off || exit 2
  # gh-ocannl-852: the deletion takes the directory's dune file with it, so no stanza is left there
  # to have lost the module. What linked the library changed its own dune file, which is mapped on
  # its own. With the dune file still present, nothing says who lost the module: UNMAPPED.
  mkdir -p "$repo/gone" "$repo/tgone" || exit 2
  printf '(library (name gone) (modules gone))\n' >"$repo/gone/dune"
  printf 'let () = ()\n' >"$repo/gone/gone.ml"
  printf '(test (name t_gone) (modules t_gone) (libraries gone))\n' >"$repo/tgone/dune"
  printf 'let () = ()\n' >"$repo/tgone/t_gone.ml"
  git_q add gone tgone && git_q commit -qm 'whole-directory fixture' || exit 2
  rm -f "$repo/gone/gone.ml" "$repo/gone/dune" || exit 2
  printf '(test (name t_gone) (modules t_gone))\n' >"$repo/tgone/dune"
  affected HEAD
  if [ "$rc" = 0 ] && ! grep -q 'UNMAPPED' "$err" && grep -qx @tgone/runtest-t_gone "$out" &&
    grep -q 'gone/gone.ml: deleted module Gone, .*gone with the whole of gone: library or executable gone' "$err"; then
    report 0 'a module deleted with its whole library directory is mapped, and what linked it is reached'
  else report 1 'a module deleted with its whole library directory is mapped, and what linked it is reached' "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  whole_label='negative control: the old dune file of the deleted directory is what maps its modules'
  if run_affected_mutant "$whole_label" 'my $whole = !@here &&' 'my $whole = 0 &&' HEAD; then
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: gone/gone.ml' "$err"; then report_mutant 0 "$whole_label"
    else report_mutant 1 "$whole_label" "mutant exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  fi
  printf '; no stanza left\n' >"$repo/gone/dune"
  affected HEAD
  if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: gone/gone.ml' "$err"; then
    report 0 'a module deleted from a directory whose dune file is still there and names no owner stays UNMAPPED'
  else report 1 'a module deleted from a directory whose dune file is still there and names no owner stays UNMAPPED' "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  git_q checkout -q -- gone tgone || exit 2
  # A stanza may still name the deleted library, build all the same and differ: its dune file does
  # not change, so nothing maps it, and the path stays UNMAPPED. Each case is that stanza's
  # directory committed with the library there, then the library deleted.
  for f in arm.on arm.off; do printf 'let () = ()\n' >"$repo/tgone/$f.ml"; done
  gone_named() { # LABEL WHY, tgone/dune (and any fragment) already written
    git_q add tgone && git_q commit -qm "$1" || exit 2
    rm -f "$repo/gone/gone.ml" "$repo/gone/dune" || exit 2
    affected HEAD
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: gone/gone.ml' "$err" &&
      grep -qF "gone/gone.ml: deleted module Gone, gone with the whole of gone, but $2" "$err"; then
      report 0 "a module deleted with its library stays UNMAPPED while $1"
    else report 1 "a module deleted with its library stays UNMAPPED while $1" "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  }
  gone_mutant() { # LABEL FROM TO -- the tree gone_named left, wrongly mapped
    run_affected_mutant "negative control: $1" "$2" "$3" HEAD || return 0 # anchors: from the caller
    if [ "$rc" = 0 ] && ! grep -q 'UNMAPPED' "$err"; then report_mutant 0 "negative control: $1"
    else report_mutant 1 "negative control: $1" "mutant exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  }
  gone_test='(test (name t_gone) (modules t_gone arm) (libraries (select arm.ml from'
  printf '%s (gone -> arm.on.ml) (-> arm.off.ml))))\n' "$gone_test" >"$repo/tgone/dune"
  gone_named 'a (select) condition names it' 'tgone/dune still names gone'
  gone_mutant 'the names left in live dune files are what keep that path UNMAPPED' \
    'if ($whole && defined(my $why = still_named(' 'if (0 && defined(my $why = still_named('
  # A library of that name declared elsewhere and not buildable leaves the other arm taken.
  mkdir -p "$repo/tother" || exit 2
  printf '(library (name gone) (optional) (modules) (libraries not_installed_anywhere))\n' >"$repo/tother/dune"
  affected HEAD
  if [ "$rc" = 3 ] && grep -qF 'gone with the whole of gone, but tgone/dune still names gone' "$err"; then
    report 0 'an optional library of the same name that cannot be built does not map the deleted one'
  else report 1 'an optional library of the same name that cannot be built does not map the deleted one' "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  gone_mutant 'a live library of that name is no replacement by its declaration' \
    'my %lost = map { $_ => 1 } @_;' \
    'my %lost = map { $_ => 1 } @_; delete @lost{map { dnames($_) } grep { $_->{kind} eq "library" } @dstanzas};'
  rm -rf "${repo:?}/tother" && git_q checkout -q -- gone || exit 2
  printf '%s (!gone -> arm.off.ml) (-> arm.on.ml))))\n' "$gone_test" >"$repo/tgone/dune"
  gone_named 'a negated (select) condition names it' 'tgone/dune still names gone'
  gone_mutant 'a name is read inside its atom, for a negated condition' \
    'map { split m{[^A-Za-z0-9_.\-/]+} } atoms_of' 'atoms_of'
  git_q checkout -q -- gone || exit 2
  printf '(test (name t_gone) (modules t_gone))\n(rule (alias runtest-avail) (enabled_if %%{lib-available:gone}) (action (progn)))\n' >"$repo/tgone/dune"
  gone_named 'an enabled_if asks whether it is available' 'tgone/dune still names gone'
  gone_mutant 'a name is read inside its atom, for %{lib-available:}' \
    'map { split m{[^A-Za-z0-9_.\-/]+} } atoms_of' 'atoms_of'
  git_q checkout -q -- gone || exit 2
  printf '(include arm.inc)\n' >"$repo/tgone/dune"
  printf '%s (gone -> arm.on.ml) (-> arm.off.ml))))\n' "$gone_test" >"$repo/tgone/arm.inc"
  gone_named 'an included fragment names it' 'tgone/arm.inc still names gone'
  gone_mutant 'an included fragment is read for the name' \
    'push @todo, map { [$_->{dir}, $_->{kind}, $_->{x}, $f] }' 'push @todo, map { () }'
  git_q rm -rqf tgone && git_q commit -qm 'no whole-directory fixture' && git_q checkout -q -- gone || exit 2
  # Removed from the index and still on disk: git reports the deletion, the tree holds a live
  # module no stanza owns. That is UNMAPPED, not a deletion.
  git_q rm -q --cached lib/stray.ml || exit 2
  affected HEAD
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: lib/stray.ml' "$err"; then
    report 0 'a path git calls deleted that is still on disk stays UNMAPPED'
  else report 1 'a path git calls deleted that is still on disk stays UNMAPPED' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  git_q reset -q -- lib/stray.ml || exit 2
  # gh-ocannl-2751: a deleted module in a directory holding (test) stanzas reaches the
  # deleted-file lookup rather than falling back to every tests stanza there.
  rm -f "$repo/tdel/stray.ml" || exit 2
  affected HEAD
  expect 'a deleted unowned module in a (test) directory reaches no stanza there' 0
  if ! grep -q 'tdel/stray.ml: deleted module Stray, which no stanza of its directory can have held' "$err" ||
    grep -q 'a module of a tests stanza here' "$err"; then
    report 1 'the deleted unowned module reports the deletion diagnostic rather than the tests fallback' "$(tr '\n' '|' <"$err")"
  fi
  reach_control 'guarding the undescribed-tests fallback is what keeps a deleted module from reaching every test stanza' \
    'if (@named || !($deleted{$p} && !-e $p && !-l $p)) {' 'if (1) {' HEAD -- \
    -- @tdel/runtest-td_a @tdel/runtest-td_b
  if [ "$self_check" = 0 ] && ! grep -q 'tdel/stray.ml: a module of a tests stanza here (dune does not describe theirs), so all of' "$err"; then
    report 1 'the unguarded fallback mutant reports the tests fallback diagnostic' "$(tr '\n' '|' <"$err")"
  fi
  git_q checkout -q -- tdel || exit 2
  # With both a literal and an open (test) stanza in the directory, a deleted module reaches
  # only the open stanza the old dune file says may have held it.
  rm -f "$repo/tdel_open/td_helper.ml" || exit 2
  affected HEAD
  expect 'a deleted module in a (test) directory reaches only the open stanza from the old dune file' 0 @tdel_open/runtest-td_open
  grep -q 'tdel_open/td_helper.ml: deleted module Td_helper, which no stanza owns any more; reaching every stanza there whose modules are or were not a literal list, in its directory: tests td_open (tdel_open)' "$err" ||
    report 1 'the open-stanza deletion names tests td_open' "$(tr '\n' '|' <"$err")"
  git_q checkout -q -- tdel_open || exit 2
  # Deleting an .mli of a live (test) stanza still matches the named test stanza directly.
  rm -f "$repo/tdel/td_a.mli" || exit 2
  affected HEAD
  expect 'deleting a live (test) stanza'"'"'s .mli still matches only that named test stanza' 0 @tdel/runtest-td_a
  grep -q 'tdel/td_a.mli: test module Td_a of tests td_a (tdel)' "$err" ||
    report 1 'the deleted .mli matches test module Td_a directly' "$(tr '\n' '|' <"$err")"
  git_q checkout -q -- tdel || exit 2
  # Removed from the index but still on disk in a (test) directory: still live, so the
  # undescribed-tests fallback applies rather than UNMAPPED.
  git_q rm -q --cached tdel/stray.ml || exit 2
  affected HEAD
  expect 'a cached-deleted file still on disk in a (test) directory keeps the live fallback' 0 @tdel/runtest-td_a @tdel/runtest-td_b
  grep -q 'tdel/stray.ml: a module of a tests stanza here (dune does not describe theirs), so all of' "$err" ||
    report 1 'the cached-deleted live module reports the tests fallback' "$(tr '\n' '|' <"$err")"
  tdel_live_label='negative control: checking disk absence keeps a cached-deleted live module from UNMAPPED'
  if run_affected_mutant "$tdel_live_label" \
      'if (@named || !($deleted{$p} && !-e $p && !-l $p)) {' 'if (@named || !$deleted{$p}) {' HEAD; then
    expect_mutant "$tdel_live_label" 3
    if [ "$self_check" = 0 ] && ! grep -qF 'UNMAPPED: tdel/stray.ml' "$err"; then
      report 1 'the bare !$deleted mutant reports UNMAPPED for the cached-deleted live file' "$(tr '\n' '|' <"$err")"
    fi
  fi
  git_q reset -q -- tdel/stray.ml || exit 2
  # A (subdir ...)-only directory (no local dune file) must still be queried by
  # dune show aliases/targets so edits and deletions there map instead of exiting UNMAPPED.
  printf 'let () = ignore 1\n' >"$repo/tsub/cases/td_sub.ml"
  affected HEAD
  expect 'an edit in a (subdir)-only directory with no local dune maps its test' 0 @tsub/cases/runtest-td_sub
  subdir_dirs_label='negative control: parsing (subdir) targets into dirs is what keeps a (subdir)-only directory from UNMAPPED'
  if run_affected_mutant "$subdir_dirs_label" \
      '    dune_stanzas($dir, $items, { resolve => $subdir_path, on_subdir => sub { $seen{$_[0]} = 1 } });' \
      '    1;' HEAD; then
    expect_mutant "$subdir_dirs_label" 3
    if [ "$self_check" = 0 ] && ! grep -qF 'UNMAPPED: tsub/cases/td_sub.ml' "$err"; then
      report 1 'the no-(subdir)-walk mutant reports UNMAPPED for tsub/cases/td_sub.ml' "$(tr '\n' '|' <"$err")"
    fi
  fi
  git_q checkout -q -- tsub || exit 2
  printf 'let () = ignore 2\n' >"$repo/tsub/deep/inner/td_deep.ml"
  affected HEAD
  expect 'an edit in a nested (subdir)-only directory maps its test' 0 @tsub/deep/inner/runtest-td_deep
  git_q checkout -q -- tsub || exit 2
  # A test stanza declared in an ancestor dune file's (subdir ...): deleting a helper .mli
  # must still resolve through the ancestor's old dune file.
  rm -f "$repo/tsub/cases/td_sub_h.mli" || exit 2
  affected HEAD
  expect 'a deleted helper in an ancestor (subdir) test stanza reaches that test stanza' 0 @tsub/cases/runtest-td_sub
  grep -q 'tsub/cases/td_sub_h.mli: deleted module Td_sub_h, which no stanza owns any more; reaching the stanza that listed it, in its directory: tests td_sub (tsub/cases)' "$err" ||
    report 1 'the ancestor (subdir) deletion names tests td_sub' "$(tr '\n' '|' <"$err")"
  reach_control 'reading ancestor old dune files is what preserves (subdir) test ownership' \
    '    last if $anc eq ".";' '    last;' HEAD -- @tsub/cases/runtest-td_sub --
  git_q checkout -q -- tsub || exit 2
  # When a deleted module has both a runnable open test and an off-build optional library
  # as candidates, the path stays UNMAPPED (exit 3) while keeping the runnable test in the list.
  rm -f "$repo/tdel_off/td_off_helper.ml" || exit 2
  affected HEAD
  expect 'an off-build deletion candidate keeps runnable sibling test candidates in the list' 3 @tdel_off/runtest-td_off_run
  if ! grep -qF 'UNMAPPED: tdel_off/td_off_helper.ml' "$err" || ! grep -qF 'OFF-BUILD: tdel_off/td_off_helper.ml' "$err"; then
    report 1 'the off-build deletion reports UNMAPPED and OFF-BUILD' "$(tr '\n' '|' <"$err")"
  fi
  tdel_off_label='negative control: keeping all deletion candidates preserves runnable tests beside off-build stanzas'
  if run_affected_mutant "$tdel_off_label" \
      '} elsif (grep { $st[$_]{undescribed} } @cand) {' '} elsif (my @off = grep { $st[$_]{undescribed} } @cand) {' \
      --edit '        @ix = @cand;
        $how = "deleted module $mod, which a stanza of $where that this build does not compile may have held:";' \
             '        @ix = @off;
        $how = "deleted module $mod, which a stanza of $where that this build does not compile may have held:";' HEAD; then
    expect_mutant "$tdel_off_label" 3
    if [ "$self_check" = 0 ] && ! grep -qF 'UNMAPPED: tdel_off/td_off_helper.ml' "$err"; then
      report 1 'the @off-only mutant still reports UNMAPPED' "$(tr '\n' '|' <"$err")"
    fi
  fi
  git_q checkout -q -- tdel_off || exit 2
  # Generator reach is independent of deleted-module ownership: a generated module whose
  # glob reads a directory must not hide the deleted module's stanza owner or off-build status,
  # while a generator-only input in a stanza-free directory stays mapped without UNMAPPED.
  mkdir -p "$repo/tgen_open" "$repo/tgen_off" "$repo/tgen_only" "$repo/gen_inputs" || exit 2
  printf '(library (name gencat_open) (modules catalog))\n(rule (target catalog.ml) (deps (glob_files ../tdel_open/*.ml)) (action (write-file %%{target} "let x = 1")))\n(test (name t_gencat_open) (modules t_gencat_open) (libraries gencat_open))\n' >"$repo/tgen_open/dune"
  printf '(library (name gencat_off) (modules catalog))\n(rule (target catalog.ml) (deps (glob_files ../tdel_off/*.ml)) (action (write-file %%{target} "let x = 1")))\n(test (name t_gencat_off) (modules t_gencat_off) (libraries gencat_off))\n' >"$repo/tgen_off/dune"
  printf '(library (name gencat_only) (modules catalog))\n(rule (target catalog.ml) (deps (glob_files ../gen_inputs/*.ml)) (action (write-file %%{target} "let x = 1")))\n(test (name t_gencat_only) (modules t_gencat_only) (libraries gencat_only))\n' >"$repo/tgen_only/dune"
  for f in tgen_open/t_gencat_open.ml tgen_off/t_gencat_off.ml tgen_only/t_gencat_only.ml gen_inputs/only_in.ml; do
    printf 'let () = ()\n' >"$repo/$f"
  done
  for f in tgen_open/t_gencat_open.expected tgen_off/t_gencat_off.expected tgen_only/t_gencat_only.expected; do
    : >"$repo/$f"
  done
  git_q add tgen_open tgen_off tgen_only gen_inputs && git_q commit -qm 'deleted-module generator glob fixture' || exit 2
  rm -f "$repo/tdel_open/td_helper.ml" || exit 2
  affected HEAD
  expect 'a generator glob reading a deleted open-test helper keeps both generator and test reach' 0 \
    @tdel_open/runtest-td_open @tgen_open/runtest-t_gencat_open
  if ! grep -q 'the rule generating tgen_open/catalog.ml reads it' "$err" ||
    ! grep -q 'deleted module Td_helper, which no stanza owns any more' "$err"; then
    report 1 'the generator-globbed open-test deletion reports both generator and deletion reach' "$(tr '\n' '|' <"$err")"
  fi
  reach_control 'running the deleted-file lookup independently of @gen preserves open-test reach under a generator glob' \
    '} elsif (!@ix && $deleted{$p} && !-e $p && !-l $p) {' '} elsif (!@ix && !@gen && $deleted{$p} && !-e $p && !-l $p) {' \
    HEAD -- @tdel_open/runtest-td_open @tgen_open/runtest-t_gencat_open -- @tgen_open/runtest-t_gencat_open
  git_q checkout -q -- tdel_open || exit 2
  rm -f "$repo/tdel_off/td_off_helper.ml" || exit 2
  affected HEAD
  expect 'a generator glob reading a deleted off-build helper keeps runnable test reach and UNMAPPED' 3 \
    @tdel_off/runtest-td_off_run @tgen_off/runtest-t_gencat_off
  if ! grep -qF 'UNMAPPED: tdel_off/td_off_helper.ml' "$err" || ! grep -qF 'OFF-BUILD: tdel_off/td_off_helper.ml' "$err"; then
    report 1 'the generator-globbed off-build deletion reports UNMAPPED and OFF-BUILD' "$(tr '\n' '|' <"$err")"
  fi
  tgen_off_label='negative control: running the deleted-file lookup independently of @gen preserves off-build UNMAPPED under a generator glob'
  if run_affected_mutant "$tgen_off_label" \
      '} elsif (!@ix && $deleted{$p} && !-e $p && !-l $p) {' '} elsif (!@ix && !@gen && $deleted{$p} && !-e $p && !-l $p) {' HEAD; then
    expect_mutant "$tgen_off_label" 0 @tgen_off/runtest-t_gencat_off
  fi
  git_q checkout -q -- tdel_off || exit 2
  rm -f "$repo/gen_inputs/only_in.ml" || exit 2
  affected HEAD
  expect 'a deleted generator-only input in a stanza-free directory stays mapped without UNMAPPED' 0 \
    @tgen_only/runtest-t_gencat_only
  tgen_only_label='negative control: guarding !@here with unless (@gen) keeps generator-only deletions from UNMAPPED'
  if run_affected_mutant "$tgen_only_label" \
      '      } elsif (!@here) {
        unless (@gen) {' \
      '      } elsif (!@here) {
        if (1) {' HEAD; then
    expect_mutant "$tgen_only_label" 3 @tgen_only/runtest-t_gencat_only
    if [ "$self_check" = 0 ] && ! grep -qF 'UNMAPPED: gen_inputs/only_in.ml' "$err"; then
      report 1 'the unguarded !@here mutant reports UNMAPPED for the generator-only deletion' "$(tr '\n' '|' <"$err")"
    fi
  fi
  git_q reset -q --hard "$deleted_base" &&
    rm -rf "${repo:?}/imp" "${repo:?}/timp" "${repo:?}/inc" "${repo:?}/tinc" "${repo:?}/exp" "${repo:?}/texp" "${repo:?}/off" "${repo:?}/ord" "${repo:?}/lib/stray.ml" "${repo:?}/tdel" "${repo:?}/tdel_open" "${repo:?}/tsub" "${repo:?}/tdel_off" "${repo:?}/tgen_open" "${repo:?}/tgen_off" "${repo:?}/tgen_only" "${repo:?}/gen_inputs" || exit 2
  # A path that was never there is not a deletion either: `--files` names paths, not a change.
  affected --files lib/never_was.ml
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: lib/never_was.ml' "$err"; then
    report 0 'a named path that does not exist stays UNMAPPED'
  else report 1 'a named path that does not exist stays UNMAPPED' "exit $rc; $(tr '\n' '|' <"$err")"; fi
fi

if harness_leg 'verdict trailer'; then
  # The machine-readable verdict (gh-ocannl-1921): the last line of stderr, one
  # of four, whenever the list is printed; `tools/test-run.sh prepush` reads it.
  vt_detail=
  for vt_case in "ok|0|--files lib/leaf.ml" \
                 "cross-cutting|0|--files dune-project" \
                 "incomplete|3|--files nowhere/ghost.ml" \
                 "incomplete|3|--files lib/optlib.ml" \
                 "cross-cutting,incomplete|3|--files dune-project nowhere/ghost.ml" \
                 "ok|0|--referenced-only --files lib/helper.ml" \
                 "ok|0|--files lib/core.ml lib/leaf.ml lib/stubbed.ml" \
                 "cross-cutting|0|--files lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml" \
                 "ok|0|--referenced-only --files lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml" \
                 "cross-cutting,incomplete|3|--files lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml nowhere/ghost.ml" \
                 "<none>|2|--files" \
                 "<none>|2|--no-such-option"; do
    IFS='|' read -r vt_want vt_rc vt_args <<<"$vt_case"
    # shellcheck disable=SC2086 # the case's operands, split on purpose
    affected $vt_args
    trailer
    # The prose and the trailer say the same thing, and no other line looks like a trailer.
    vt_prose=
    ! grep -q '^affected: CROSS-CUTTING:' "$err" || vt_prose=cross-cutting
    ! grep -q '; INCOMPLETE, see UNMAPPED above$' "$err" || vt_prose=${vt_prose:+$vt_prose,}incomplete
    [ "$vt_want" = '<none>' ] || [ -n "$vt_prose" ] || vt_prose=ok
    [ "$vt_want" != '<none>' ] || vt_prose='<none>'
    { [ "$rc" = "$vt_rc" ] && [ "$verdict" = "$vt_want" ] && [ "$vt_prose" = "$vt_want" ] &&
      [ "$(grep -c 'verdict=' "$err")" = "$([ "$vt_want" = '<none>' ] && echo 0 || echo 1)" ]; } ||
      { vt_detail="$vt_args: exit $rc (want $vt_rc), trailer $verdict (want $vt_want), prose says $vt_prose; stderr: $(tr '\n' '|' <"$err")"; break; }
  done
  vt_label='the last line of stderr is the verdict: ok, cross-cutting, incomplete or both; none when no list is printed'
  if [ -z "$vt_detail" ]; then report 0 "$vt_label"; else report 1 "$vt_label" "$vt_detail"; fi
  # (`--harnesses`, which prints no alias list, gives none: 'harness names and loads'.)
  # One definition: a mutant threshold in `verdict` moves the trailer and the
  # CROSS-CUTTING line together, for a change the shipping script calls ok.
  vt_label='negative control: the trailer and the CROSS-CUTTING line read one definition of the verdict'
  if run_affected_mutant "$vt_label" \
      'return $n_all && 2 * $n_first > $n_all;' 'return $n_all && $n_first;' --files lib/leaf.ml; then
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -q '^affected: CROSS-CUTTING:' "$err"; then report_mutant 0 "$vt_label"
    else report_mutant 1 "$vt_label" "mutant exit $rc, trailer $verdict; $(tr '\n' '|' <"$err")"; fi
  fi
  # A list spanning over half the per-test aliases over a narrower first tier
  # (gh-ocannl-1996): 16 of the 31 listed, 10 first, where 15 listed is ok above
  # and the first tier alone (--referenced-only) is too. Its line names the
  # first tier as where the local run starts, and keeps the slow- aliases local.
  vt_label='a list over half the per-test aliases is cross-cutting by its list, and says how many rank first'
  affected --files lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && [ "$(wc -l <"$out" | tr -d ' ')" = 16 ] &&
     grep -q '^affected: CROSS-CUTTING: 16 of the 31 per-test aliases are listed, 6 of them link-only, so this change is cross-cutting by its list, though only 10 rank first: a full-suite run on a CPU-only box before the merge (`env OCANNL_BACKEND=cc tools/test-run''.sh run --expect-backend cc runtest -j 4`, then `tools/owed-run''.sh record <its run directory>`) owns the full list but its 2 slow- alias(es) (listed below), which no CI job runs: run those locally or fold them into `build @runtest <slow-alias>...` (recordable via `tools/owed-run''.sh record`); locally run the tests that exercise the change, named in the PR body with that run -- the 10 that rank first (--referenced-only) are where to start -- and `dune build @check`$' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t2/slow-gen' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t5/slow-usesh' "$err" &&
     ! grep -q '^affected: CROSS-CUTTING train:' "$err"; then
    report 0 "$vt_label"
  else report 1 "$vt_label" "exit $rc, trailer $verdict; $(tr '\n' '|' <"$err")"; fi
  # Without the list's threshold that change reads ok, as it did before it.
  vt_label='negative control: without the threshold on the list, the wide list reads ok'
  if run_affected_mutant "$vt_label" \
      'return $n_all && 2 * $n_listed > $n_all;' 'return 0;' --files lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml; then
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = ok ] && ! grep -q 'CROSS-CUTTING' "$err"; then report_mutant 0 "$vt_label"
    else report_mutant 1 "$vt_label" "mutant exit $rc, trailer $verdict; $(tr '\n' '|' <"$err")"; fi
  fi
  # The rule itself, on the counts this repository gave when gh-ocannl-1996 was
  # decided (825 per-test aliases): the fixture is too small to hold a list
  # that is mostly link-only. Each case: first tier, printed, all, UNMAPPED.
  vt_label='the verdict on a low_level.ml- and an autotune.ml-shaped list, their --referenced-only forms and the boundaries'
  vt_detail=$(perl -e '
    local $/; open my $fh, "<", $ARGV[0] or die "unreadable\n"; my $s = <$fh>;
    $s =~ /^(sub first_tier_wide \{.*?^sub verdict \{.*?^\})/ms or die "no verdict in the script\n";
    eval "$1; 1" or die "verdict does not load: $@";
    for (["low_level: whole module", 379, 815, 825, 0, "cross-cutting"],
         ["low_level: one function", 27, 815, 825, 0, "cross-cutting"],
         ["low_level --referenced-only", 379, 379, 825, 0, "ok"],
         ["autotune", 307, 636, 825, 0, "cross-cutting"],
         ["autotune --referenced-only", 307, 307, 825, 0, "ok"],
         ["metal_backend, nearly all link-only", 27, 815, 825, 0, "cross-cutting"],
         ["test/support/ll_test, none link-only", 329, 329, 825, 0, "ok"],
         ["shape, by its first tier", 544, 633, 825, 0, "cross-cutting"],
         ["half the aliases listed", 10, 412, 824, 0, "ok"],
         ["one over half listed", 10, 413, 824, 0, "cross-cutting"],
         ["one over half ranking first", 413, 413, 824, 0, "cross-cutting"],
         ["a wide list with an UNMAPPED path", 27, 815, 825, 1, "cross-cutting,incomplete"],
         ["an UNMAPPED path alone", 0, 0, 825, 1, "incomplete"],
         ["no per-test alias at all", 0, 0, 0, 0, "ok"]) {
      my ($what, @c) = @$_; my $want = pop @c;
      my $got = join(",", verdict(@c)) || "ok";
      print "$what (@c): $got, want $want; " if $got ne $want;
    }' "$repo/tools/affected-tests.sh" 2>&1)
  if [ -z "$vt_detail" ]; then report 0 "$vt_label"; else report 1 "$vt_label" "$vt_detail"; fi
fi

if harness_leg 'cross-cutting opens stderr and leaves the verdict trailer last'; then
  affected --files dune-project lib/leaf.ml
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     head -n 1 "$err" | grep -q '^affected: CROSS-CUTTING:' &&
     grep -q '^affected: CROSS-CUTTING reason: dune-project (' "$err"; then
    report 0 'the cross-cutting banner comes first, its contributor is named, and the only trailer stays last'
  else report 1 'the cross-cutting banner comes first, its contributor is named, and the only trailer stays last' \
    "exit $rc; first: $(head -n 1 "$err"); last: $(tail -n 1 "$err")"; fi
  rc=0
  (cd "$TMP" && harness_dune_colour "$repo/tools/affected-tests.sh" \
    --files lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml) >"$TMP/combined" 2>&1 || rc=$?
  if [ "$rc" = 0 ] && head -n 1 "$TMP/combined" | grep -q '^affected: CROSS-CUTTING: full list' &&
     grep -q '^affected: link-only: ' "$TMP/combined" &&
     [ "$(tail -n 1 "$TMP/combined")" = 'affected: verdict=cross-cutting' ]; then
    report 0 'the wide-list banner precedes even stdout aliases when both streams are combined'
  else report 1 'the wide-list banner precedes even stdout aliases when both streams are combined' \
    "exit $rc; first: $(head -n 1 "$TMP/combined"); last: $(tail -n 1 "$TMP/combined")"; fi
fi

if harness_leg 'cross-cutting names the ranked source path'; then
  mkdir -p "$repo/ranked"
  for i in $(seq 1 32); do
    printf '(test (name uses_%s) (modules uses_%s) (libraries core))\n' "$i" "$i" >>"$repo/ranked/dune"
    printf 'let () = ignore Core.H.used\n' >"$repo/ranked/uses_$i.ml"
  done
  git_q add ranked && git_q commit -qm rank-fixture || exit 2
  printf '\n(* A comment-only edit in the same library. *)\n' >>"$repo/lib/core.ml"
  printf 'let used = 4\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected --referenced-only --since HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -q '^affected: CROSS-CUTTING reason: lib/helper.ml (' "$err"; then
    report 0 'the definition named by the first tier outranks a comment-only change to its library'
  else report 1 'the definition named by the first tier outranks a comment-only change to its library' \
    "exit $rc, verdict $verdict; $(head -n 2 "$err")"; fi
fi

if harness_leg 'link-only'; then
  # Ranked, not dropped (gh-ocannl-1431): what names the changed module is printed first,
  # what only links its library last, and both are printed unless --referenced-only.
  # slow-usesh is ranked first through its generator: genh links core and writes the
  # header its stub compiles, so a core edit is code it builds under no name it shows.
  ordered() { # LABEL ALIAS... : stdout exactly, in this order
    local label=$1
    shift
    printf '%s\n' "$@" >"$TMP/want"
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then report 0 "$label"
    else report 1 "$label" "exit $rc; got [$(tr '\n' ' ' <"$out")] want [$*]; stderr: $(tr '\n' '|' <"$err")"; fi
  }
  affected --files lib/helper.ml
  ordered 'a module names its tests first (by name or a re-export), the link-only ones last' \
    @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh @t1/runtest-t_mid @t1/runtest-t_mid-blind
  grep -qx 'affected: link-only: @t1/runtest-t_mid' "$err" && grep -q '2 LINK-ONLY alias(es), printed LAST' "$err" ||
    report 1 'the link-only aliases are named on stderr' "$(cat "$err")"
  affected --referenced-only --files lib/helper.ml
  ordered '--referenced-only leaves the link-only ones off' \
    @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  # Uncertainty ranks first: t_mid-blind runs t_mid under an unknown action, so with a data
  # file changed too it is never link-only.
  affected --referenced-only --files lib/helper.ml docs/other.md
  if [ "$rc" = 0 ] && grep -qx @t1/runtest-t_mid-blind "$out"; then
    report 0 'an alias whose unknown action might read a changed path is never ranked link-only'
  else report 1 'an alias whose unknown action might read a changed path is never ranked link-only' "exit $rc; $(cat "$out")"; fi
  printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
  affected HEAD
  # t_core links mid, whose (select) module is a copy of the arm this build chose, so read
  # through it (gh-ocannl-1765; before, code not all known, never link-only).
  ordered 'a change to one definition ranks first only what names it' \
    @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t5/slow-usesh @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen
  printf 'let used = 2\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected HEAD
  ordered '... and t_core names `used`' \
    @t1/runtest-t_core @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t5/slow-usesh @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen
  # A changed line holding no code changes no definition (gh-ocannl-1765): the blank line and
  # doc comment above an added definition were attributed to the definition above them, so a
  # test naming only that neighbour ranked first.
  printf 'let () = () (* Core.H.used *)\n' >"$repo/t2/gen.ml"
  printf 'let used = 1\nlet unused = 2\n' >"$repo/lib/helper.ml"
  git_q commit -qam gen-names-used || exit 2
  printf 'let used = 1\n\n(** A doc. *)\nlet added = 0\nlet unused = 2\n' >"$repo/lib/helper.ml"
  inert_label='an added definition touches no neighbour through the blank line or doc comment above it'
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && ! grep -qx @t2/runtest-gen-v1 "$out" && grep -qF 'a changed module, Helper (added), but' "$err"; then
    report 0 "$inert_label"
  else report 1 "$inert_label" "exit $rc; $(tr '\n' ' ' <"$out"); $(tr '\n' '|' <"$err")"; fi
  inert_mutant_label="negative control: $inert_label"
  if run_affected_mutant "$inert_mutant_label" '        next if $inert{$which}{$n};' '' --referenced-only HEAD; then
    if [ "$rc" = 0 ] && grep -qx @t2/runtest-gen-v1 "$out"; then report_mutant 0 "$inert_mutant_label"
    else report_mutant 1 "$inert_mutant_label" "exit $rc; $(cat "$out")"; fi
  fi
  printf 'let used = 1\n(* A note, "quoted". *)\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected HEAD --why @t2/runtest-gen-v1
  if [ "$rc" = 0 ] && grep -qF 'names Helper (`H`, re-exporting Helper from Core: `Core.H` at t2/gen.ml (its own source)) but no definition of it changed (only comments or blank lines did)' "$err" \
      && grep -qF 'Helper (no definition: only comments or blank lines changed)' "$err"; then
    report 0 'a comment-only change changes no definition, and says so'
  else report 1 'a comment-only change changes no definition, and says so' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  # ... but delimiters that comment out lines git shows unchanged change them: the whole module
  # (local review). gen names `used`, which `(*` and `*)` lines around it remove.
  printf '(*\nlet used = 1\n*)\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qx @t2/runtest-gen-v1 "$out"; then
    report 0 'commenting out an unchanged line changes the module as a whole'
  else report 1 'commenting out an unchanged line changes the module as a whole' "exit $rc; $(tr '\n' ' ' <"$out"); $(tr '\n' '|' <"$err")"; fi
  # A blank line inside a string literal is a changed value, not an inert line.
  printf 'let used = 1\nlet unused = 2\nlet text = {|a\nb|}\n' >"$repo/lib/helper.ml"
  git_q commit -qam helper-text || exit 2
  printf 'let used = 1\nlet unused = 2\nlet text = {|a\n\nb|}\n' >"$repo/lib/helper.ml"
  affected HEAD --why @t2/runtest-gen-v1
  if [ "$rc" = 0 ] && grep -qF 'Helper (text)' "$err"; then
    report 0 'a blank line inside a string literal changes the definition holding it'
  else report 1 'a blank line inside a string literal changes the definition holding it' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  git_q reset -q --hard HEAD~2 || exit 2
  changed_defs_label='negative control: the changed definitions are what rank a test naming only the module'
  printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
  if run_affected_mutant "$changed_defs_label" \
      'my @d = sort grep { def_named($tok, $_) } keys %$defs;' 'my @d = sort keys %$defs;' --referenced-only HEAD; then
    if [ "$rc" = 0 ] && grep -qx @t2/runtest-gen-v1 "$out"; then
      report_mutant 0 "$changed_defs_label"
    else report_mutant 1 "$changed_defs_label" "exit $rc; $(cat "$out")"; fi
  fi
  printf 'let used = 1\nlet unused = 2\nlet ( +! ) a b = a + b\n' >"$repo/lib/helper.ml"
  affected HEAD
  ordered 'a changed operator definition counts as the whole module (tokens hold identifiers)' \
    @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh @t1/runtest-t_mid @t1/runtest-t_mid-blind
  # A type counts by its name, the constructors and fields its changed lines name, and what its
  # derivers make of its name (gh-ocannl-1651): gen names only `Core.H`, so a new type leaves it last.
  gen_first='@t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh @t1/runtest-t_mid @t1/runtest-t_mid-blind'
  gen_last='@t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t5/slow-usesh @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen'
  printf 'let used = 1\nlet unused = 2\ntype t = A | B\n' >"$repo/lib/helper.ml"
  affected HEAD
  # shellcheck disable=SC2086
  ordered 'a new type ranks first only what names it, its constructors or what its derivers make' $gen_last
  git_q checkout -q -- lib/helper.ml || exit 2
  # gen names one field of a record type, which then gains another.
  printf 'let used = 1\nlet unused = 2\n\ntype r = {\n  first : int;\n}\n' >"$repo/lib/helper.ml"
  printf 'let () = () (* Core.H.first *)\n' >"$repo/t2/gen.ml"
  git_q commit -qam helper-record || exit 2
  printf 'let used = 1\nlet unused = 2\n\ntype r = {\n  first : int;\n  second : int;\n}\n' >"$repo/lib/helper.ml"
  affected HEAD
  # shellcheck disable=SC2086
  ordered 'a field added to a record ranks a test naming only another field last' $gen_last
  printf 'let used = 1\nlet unused = 2\n\ntype r = {\n  first : float;\n}\n' >"$repo/lib/helper.ml"
  affected HEAD
  # shellcheck disable=SC2086
  ordered '... and a changed field ranks first what names that field' \
    @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind
  printf 'let used = 1\nlet unused = 2\n\ntype r = {\n  first : int;\n}\n[@@deriving sexp]\n' >"$repo/lib/helper.ml"
  affected HEAD
  # shellcheck disable=SC2086
  ordered '... and a changed attribute of a type counts as the whole module' $gen_first
  git_q reset -q --hard HEAD~1 || exit 2
  # A new interface can hide any member: the whole module changed, whatever its hunks show.
  printf 'val used : int\n' >"$repo/lib/helper.mli"
  git_q add lib/helper.mli && git_q commit -qm helper-mli || exit 2
  affected --referenced-only HEAD~1..HEAD
  if [ "$rc" = 0 ] && grep -qx @t2/runtest-gen-v1 "$out"; then
    report 0 'a file new on one side changes its module as a whole'
  else report 1 'a file new on one side changes its module as a whole' "exit $rc; $(cat "$out")"; fi
fi

if harness_leg 'same-file callers'; then
  mkdir -p "$repo/chain" || exit 2
  cat >"$repo/chain/dune" <<'DUNE'
(library (name chain) (modules chain part bare))
(test (name t_one) (modules t_one) (libraries chain))
(test (name t_two) (modules t_two) (libraries chain))
(test (name t_next) (modules t_next) (libraries chain))
DUNE
  printf 'let exported () = 1\n' >"$repo/chain/part.ml"
  printf 'val exported : unit -> int\n' >"$repo/chain/part.mli"
  cp "$repo/chain/part.ml" "$repo/chain/bare.ml"
  for t in one two next; do
    printf 'let () = ignore (Chain.via_%s ())\n' "$t" >"$repo/chain/t_$t.ml"
    : >"$repo/chain/t_$t.expected"
  done
  cat >"$repo/chain/chain.ml" <<'ML'
let private_helper () = 1
let via_one () = private_helper ()
let via_two () = via_one ()
let via_next () = (* via_one *) 0
ML
  git_q add chain && git_q commit -qm chain || exit 2
  callers=(@chain/runtest-t_one @chain/runtest-t_two)
  all_chain=("${callers[@]}" @chain/runtest-t_next)
  sed 's/= 1$/= 2/' "$repo/chain/chain.ml" >"$TMP/changed"
  cp "$TMP/changed" "$repo/chain/chain.ml"
  affected HEAD --why @chain/runtest-t_two
  expect 'all callers and the unrelated linker stay listed' 0 "${all_chain[@]}"
  if grep -qxF 'affected: link-only: @chain/runtest-t_next' "$err" &&
     grep -qF 'via_two <- via_one <- private_helper' "$err"; then
    report 0 'why follows both steps back to the edited helper'
  else report 1 'why follows both steps back to the edited helper' "$(cat "$err")"; fi
  reach_control 'same-file callers name the edited helper indirectly' \
    'while (@def_front) {' 'while (0) {' --referenced-only HEAD -- "${callers[@]}" --
  reach_control 'same-file callers include the second step' \
    'while (@def_front) {' 'if (@def_front) {' --referenced-only HEAD -- "${callers[@]}" -- @chain/runtest-t_one
  git_q show HEAD:chain/chain.ml >"$repo/chain/chain.ml"
  printf 'let () = ignore (via_two ())\n' >>"$repo/chain/chain.ml"
  git_q commit -qam effect || exit 2
  cp "$TMP/changed" "$repo/chain/chain.ml"
  printf 'let () = ignore (via_two ())\n' >>"$repo/chain/chain.ml"
  affected --referenced-only HEAD
  expect 'a reached initializer widens the module' 0 "${all_chain[@]}"

  git_q show HEAD:chain/chain.ml >"$TMP/effect"
  sed '/^let () =/d' "$TMP/effect" >"$repo/chain/chain.ml"
  printf 'let other = 0\nand _ = ignore (via_two ())\n' >>"$repo/chain/chain.ml"
  git_q commit -qam wildcard || exit 2
  sed 's/= 1$/= 2/' "$repo/chain/chain.ml" >"$TMP/changed"
  cp "$TMP/changed" "$repo/chain/chain.ml"
  reach_control 'a wildcard in a reached group can run an initializer' \
    '/ && $1 ne "_") {' '/) {' --referenced-only HEAD -- "${all_chain[@]}" -- "${callers[@]}"

  # The reference follows a column-zero binding inside the string. Both the
  # caller walk and a hunk in the payload must find via_one (gh-ocannl-2517).
  cat >"$repo/chain/chain.ml" <<'ML'
let private_helper () = 1
let quote = '"'
(* a quote '"' in a comment *)
let via_one () =
  ignore "escaped \" and continued \
let fake = 0";
  private_helper ()
let via_two () = via_one ()
let via_next () = 0
ML
  git_q commit -qam multiline || exit 2
  sed 's/= 1$/= 2/' "$repo/chain/chain.ml" >"$TMP/changed"
  cp "$TMP/changed" "$repo/chain/chain.ml"
  affected --referenced-only HEAD
  expect 'an ordinary string leaves the subsequent call in via_one' 0 "${callers[@]}"
  git_q show HEAD:chain/chain.ml >"$TMP/original"
  sed 's/fake = 0/fake = 3/' "$TMP/original" >"$repo/chain/chain.ml"
  affected --referenced-only HEAD
  expect 'an edit to a binding inside an ordinary string belongs to via_one' 0 "${callers[@]}"
  printf 'let unfinished = "\n' >>"$repo/chain/chain.ml"
  affected --referenced-only HEAD
  expect 'an unclosed ordinary string keeps the whole module' 0 "${all_chain[@]}"

  for t in int bool; do
    cat >"$repo/chain/chain.ml" <<ML
type source = $t
type carrier = Unit
[@@deriving equal]
and dependent = source
let via_one (_ : carrier) = ()
let via_two (_ : dependent) = ()
let via_next () = 0
ML
    if [ "$t" = int ]; then git_q commit -qam group || exit 2; fi
  done
  reach_control 'an item attribute does not break the group of dependent types' \
    '&& !$attached &&' '&&' --referenced-only HEAD -- "${callers[@]}" -- "${all_chain[@]}"

  # Only the right-hand 'mode' is a use. Editing size alone does not
  # reach placement, but it must not mask a simultaneous change to mode.
  for t in int bool; do
    cat >"$repo/chain/chain.ml" <<ML
type mode = A | B
type carrier = {
  mode : mode;
  placement : int;
  size : $t;
}
let via_one r = r.placement
let via_two () = 0
let via_next () = 0
ML
    if [ "$t" = int ]; then git_q commit -qam carrier || exit 2; fi
  done
  affected --referenced-only HEAD
  expect 'the changed field and type head do not reach a sibling through declarations' 0
  sed 's/A | B/A | C/' "$repo/chain/chain.ml" >"$TMP/changed"
  cp "$TMP/changed" "$repo/chain/chain.ml"
  reach_control 'a directly edited type still forwards a change to a type it uses' \
    'my ($by) = grep { $c->{tok}{$_} } @def_front;' \
    'next if $c->{types} && @{$c->{types}} == 1 && $path_defs{$p}{$c->{types}[0]}; my ($by) = grep { $c->{tok}{$_} } @def_front;' \
    --referenced-only HEAD -- @chain/runtest-t_one --

  # A bogus head in a multi-line comment must not take the next body line.
  for n in 1 2; do
    printf 'module Worker = struct\n(*\nmodule Phantom = struct\n  *)\n  let value = %s\nend\nlet via_one () = Worker.value\n' "$n" >"$repo/chain/chain.ml"
    if [ "$n" = 1 ]; then git_q commit -qam comment || exit 2; fi
  done
  reach_control 'hunk attribution skips module heads inside comments' \
    'enclosing_def($path_ft_snap{$p}{$which}{raw_code},' 'enclosing_def($side{$which},' --referenced-only HEAD -- @chain/runtest-t_one --

  # Even a readable signature cannot prove that an include has no other effect.
  printf 'let via_one () = exported ()\nlet via_two () = via_one ()\nlet via_next () = 0\n' >"$repo/chain/chain.ml"
  git_q commit -qam facade || exit 2
  for form in 'open Part' 'include Bare' 'include Part'; do
    printf '%s\n' "$form" >"$repo/chain/chain.ml"
    git_q show HEAD:chain/chain.ml >>"$repo/chain/chain.ml"
    affected --referenced-only HEAD
    expect "$form keeps the whole module" 0 "${all_chain[@]}"
  done
  reach_control 'an include cannot be ignored' \
    'return undef;   # open, include,' 'return [] if $l =~ /^include /; return undef;   # open, include,' \
    --referenced-only HEAD -- "${all_chain[@]}" --
fi

if harness_leg 'option order'; then
  # `--referenced-only` is read in any position before `--` (gh-ocannl-1651): after the paths of
  # `--files`, after a revision, after `--since BASE`; after `--` it is a pathspec like any word.
  affected --referenced-only --files lib/helper.ml
  cp "$out" "$TMP/lead" || exit 2
  affected --files lib/helper.ml --referenced-only
  if [ "$rc" = 0 ] && [ -s "$TMP/lead" ] && cmp -s "$TMP/lead" "$out"; then report 0 '--files PATH --referenced-only reads as the leading spelling'
  else report 1 '--files PATH --referenced-only reads as the leading spelling' "exit $rc; got [$(tr '\n' ' ' <"$out")] want [$(tr '\n' ' ' <"$TMP/lead")]; $(tr '\n' '|' <"$err")"; fi
  printf 'let used = 1\nlet unused = 2\nlet more = 3\n' >"$repo/lib/helper.ml"
  affected --referenced-only HEAD
  cp "$out" "$TMP/lead" || exit 2
  affected HEAD --referenced-only
  if [ "$rc" = 0 ] && [ -s "$TMP/lead" ] && cmp -s "$TMP/lead" "$out"; then report 0 'REV --referenced-only reads as the leading spelling'
  else report 1 'REV --referenced-only reads as the leading spelling' "exit $rc; got [$(tr '\n' ' ' <"$out")] want [$(tr '\n' ' ' <"$TMP/lead")]; $(tr '\n' '|' <"$err")"; fi
  affected --since HEAD --referenced-only
  if [ "$rc" = 0 ] && cmp -s "$TMP/lead" "$out"; then report 0 '--since BASE --referenced-only reads as the leading spelling'
  else report 1 '--since BASE --referenced-only reads as the leading spelling' "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  affected HEAD -- --referenced-only
  if [ "$rc" = 0 ] && [ ! -s "$out" ]; then report 0 'after --, --referenced-only is a pathspec (matching nothing here)'
  else report 1 'after --, --referenced-only is a pathspec (matching nothing here)' "exit $rc; got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  git_q checkout -q -- lib/helper.ml || exit 2
  # A flag takes no value: after the `--files` paths `--referenced-only=1` was read as one more
  # path, the flag silently dropped. The mutant without the refusal must answer the call.
  flag_label='--referenced-only=1 is refused by name, never read as a path'
  flag_refusal='--referenced-only is a flag and takes no value: --referenced-only=1'
  affected --files lib/helper.ml --referenced-only=1
  if reader_completed "$flag_refusal" --files; then
    report 0 "$flag_label"
  else report 1 "$flag_label" "exit $rc (want 2); got [$(tr '\n' ' ' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  flag_mutant_label="negative control: $flag_label"
  if run_affected_mutant "$flag_mutant_label" \
      '    --referenced-only=*) die' '    --referenced-only-cut=*) die' \
      --noop-refuses "$flag_refusal" --files lib/helper.ml --referenced-only=1; then
    if [ "$rc" != 2 ] || ! grep -qF -- '--referenced-only is a flag' "$err"; then report_mutant 0 "$flag_mutant_label"
    else report_mutant 1 "$flag_mutant_label" "the mutant refused it too: exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
fi

# A private helper library and four tests linking it or core, committed as t8 (the
# 'helper definitions' and 'explain' legs).
helper_fixture() {
  mkdir -p "$repo/t8" || exit 2
  cat >"$repo/t8/dune" <<'DUNE'
(library (name hlp) (modules hlp) (libraries core))
(test (name t_hplain) (modules t_hplain) (libraries hlp))
(test (name t_hnamed) (modules t_hnamed) (libraries hlp))
(test (name t_hindirect) (modules t_hindirect) (libraries hlp))
(test (name t_hbare) (modules t_hbare) (libraries core))
(test (name t_hbeside) (modules t_hbeside) (libraries core))
(test (name t_hopen) (modules t_hopen) (libraries core))
(test (name t_halias) (modules t_halias) (libraries core))
(test (name t_haopen) (modules t_haopen) (libraries core))
(executable (name t_hgen) (modules t_hgen) (libraries core))
(rule (target t_hgen.ml) (deps t_hgen.src.ml) (action (with-stdout-to %{target} (echo "let () = ignore Core.H.unused\n"))))
(rule (alias runtest-t_hgen) (action (run %{exe:t_hgen.exe})))
(test (name t_hcross) (modules t_hcross) (libraries hlp))
(library (name hinc) (modules hinc) (libraries core))
(test (name t_hinc) (modules t_hinc) (libraries hinc))
(test (name t_hsel) (modules t_hsel) (libraries (select t_hsel.ml from (core -> t_hsel.real.ml) (-> t_hsel.missing.ml))))
DUNE
  cat >"$repo/t8/hlp.ml" <<'ML'
(* A header naming Core.H.used, as a doc would. *)
open Stdlib
open! Core

(** plain reads nothing of Core.H. *)
let plain () = ()

let names_core () = ignore Core.H.used

let indirect () = names_core ()
ML
  printf 'let () = Hlp.plain ()\n' >"$repo/t8/t_hplain.ml"
  printf 'let () = Hlp.names_core ()\n' >"$repo/t8/t_hnamed.ml"
  printf 'let () = Hlp.indirect ()\n' >"$repo/t8/t_hindirect.ml"
  # `H` with no `Core` beside it is some other H: a local module, or Stdlib's.
  printf 'module H = struct let used = 0 end\nlet () = ignore H.used\n' >"$repo/t8/t_hbare.ml"
  # Nor beside a token of Core that neither qualifies nor opens it (gh-ocannl-1765) ...
  printf 'module H = struct let used = 0 end\nlet () = ignore H.used (* not from Core *)\n' >"$repo/t8/t_hbeside.ml"
  # ... while an open of Core makes a bare `H` Core's.
  printf 'open Core\nlet () = ignore H.used\n' >"$repo/t8/t_hopen.ml"
  # ... and so does a qualifier through a local alias of Core.
  printf 'module C = Core\nlet () = ignore C.H.used\n' >"$repo/t8/t_halias.ml"
  # ... or an open of that alias (local review).
  printf 'module C = Core\nlet () = let open C in ignore H.used\n' >"$repo/t8/t_haopen.ml"
  # A generated module whose rule is no copy is not read through its one input (local review).
  printf 'let () = ()\n' >"$repo/t8/t_hgen.src.ml"
  # An open in the helper opens nothing in the test calling it: this `H` is its own.
  printf 'module H = struct let used = 0 end\nlet () = Hlp.plain (); ignore H.used\n' >"$repo/t8/t_hcross.ml"
  # `include` re-exports Helper's members as Hinc's own: `Hinc.used` names Helper (local review).
  printf 'include Core.H\n' >"$repo/t8/hinc.ml"
  printf 'let () = ignore Hinc.used\n' >"$repo/t8/t_hinc.ml"
  # A `(select)` module is read through every arm (gh-ocannl-1765), the one not built here too.
  printf 'let () = ()\n' >"$repo/t8/t_hsel.real.ml"
  printf 'let () = ignore Core.H.used\n' >"$repo/t8/t_hsel.missing.ml"
  git_q add -A t8 && git_q commit -qm helper-library || exit 2
}

if harness_leg 'helper definitions'; then
  # A private helper library counts by the definitions a test names (gh-ocannl-1651), its
  # comments left out; a re-export counts only beside the module making it.
  helper_fixture
  affected --referenced-only --files lib/helper.ml
  expect 'a helper library names a module through the definitions a test names, never its comments; a bare re-export name is no mention' 0 \
    @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen \
    @t5/slow-usesh @t8/runtest-t_hindirect @t8/runtest-t_hnamed @t8/runtest-t_hopen @t8/runtest-t_halias @t8/runtest-t_hsel @t8/runtest-t_hinc @t8/runtest-t_haopen @t8/runtest-t_hgen
  if grep -qx 'affected: link-only: @t8/runtest-t_hplain' "$err" && grep -qx 'affected: link-only: @t8/runtest-t_hbare' "$err" \
      && grep -qx 'affected: link-only: @t8/runtest-t_hbeside' "$err" && grep -qx 'affected: link-only: @t8/runtest-t_hcross' "$err"; then
    report 0 'what names neither is ranked link-only, and named on stderr'
  else report 1 'what names neither is ranked link-only, and named on stderr' "$(cat "$err")"; fi
  hctl() { # LABEL FROM TO ALIAS: the mutant must list ALIAS under --referenced-only
    local label="negative control: $1"
    if run_affected_mutant "$label" "$2" "$3" --referenced-only --files lib/helper.ml; then # anchors: from the caller
      if [ "$rc" = 0 ] && grep -qx "$4" "$out"; then report_mutant 0 "$label"
      else report_mutant 1 "$label" "exit $rc; $(cat "$out")"; fi
    fi
  }
  hctl 'the definitions named are what leave an unnamed one out' \
    'next if $done{"$f\0$k"} || ($c->{names} && !(@by = grep { $tok{$_} } @{$c->{names}}));' 'next if $done{"$f\0$k"};' @t8/runtest-t_hplain
  hctl 'blanking comments is what keeps a doc comment from naming a module' \
    '    my $code = code_of($s, 0, \%lex);' '    my $code = $s;' @t8/runtest-t_hplain
  hctl 'naming the re-exporting module is what a re-exported name needs' \
    'next if $via && !@by;' '' @t8/runtest-t_hbare
  hctl 'a qualified path or an open, not any token of the re-exporting module, is what a re-exported name needs' \
    'my @by = $via ? grep { $through->($_, $n) } sort keys %$via : ();' 'my @by = $via ? grep { $tok->{$_} } sort keys %$via : ();' @t8/runtest-t_hbeside
  cat >"$repo/t8/hlp.ml" <<'ML'
let plain () =
  ignore {%fixture.payload|literal (*
let fake = 0
  *) text|};
  ignore Core.H.used
let names_core () =
  ignore "literal
let pretend = 0";
  ignore Core.H.used
ML
  git_q commit -qm quoted-helper -- t8/hlp.ml || exit 2
  perl -pi -e 's/^let used = 1$/let used = 3/' "$repo/lib/helper.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@t8/runtest-t_hplain' "$out"; then
    report 0 'a payload line resembling a binding leaves the subsequent reference in the named helper definition'
  else report 1 'a payload line resembling a binding leaves the subsequent reference in the named helper definition' \
    "exit $rc; $(grep -F 't_hplain' "$err")"; fi
  if [ "$rc" = 0 ] && grep -qxF '@t8/runtest-t_hnamed' "$out"; then
    report 0 'an ordinary string leaves the subsequent reference in the named helper definition'
  else report 1 'an ordinary string leaves the subsequent reference in the named helper definition' \
    "exit $rc; $(grep -F 't_hnamed' "$err")"; fi
  printf 'let indirect () = ()\nlet unfinished = "\n' >>"$repo/t8/hlp.ml"
  git_q commit -qm unfinished-helper -- t8/hlp.ml || exit 2
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@t8/runtest-t_hindirect' "$out"; then
    report 0 'an unclosed ordinary string counts even uncalled helper definitions'
  else report 1 'an unclosed ordinary string counts even uncalled helper definitions' \
    "exit $rc; $(grep -F 't_hindirect' "$err")"; fi
  git_q reset -q --hard HEAD~2 || exit 2
  # A comment-only edit in a private helper library must not hide a substantive
  # reference to a library that helper links (gh-ocannl-2733).
  perl -pi -e 's/^let used = 1$/let used = 3/' "$repo/lib/helper.ml"
  printf '\n(* Comment-only helper edit. *)\n' >>"$repo/t8/hlp.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@t8/runtest-t_hindirect' "$out" &&
     grep -qxF '@t8/runtest-t_hnamed' "$out" &&
     ! grep -qxF '@t8/runtest-t_hplain' "$out" &&
     grep -qxF 'affected: link-only: @t8/runtest-t_hplain' "$err"; then
    report 0 'a comment-only edit to a private helper keeps indirect references first-tier and plain callers link-only'
  else report 1 'a comment-only edit to a private helper keeps indirect references first-tier and plain callers link-only' \
    "exit $rc; out: $(grep -F 't8/' "$out" | tr '\n' ' '); err: $(grep -F 't_hplain' "$err")"; fi
fi

if harness_leg 'explain'; then
  # `--why ALIAS` (gh-ocannl-1711) names why an alias is listed: the changed path, the chain of
  # libraries to it, and the token that made it referenced -- through a helper definition, a
  # re-export, or none (link-only). Each line is pinned whole, so an explanation that loses its
  # chain, its token or its file fails.
  helper_fixture
  why_has() { # LABEL LINE... : each line occurs whole on stderr
    local label=$1 l miss=
    shift
    for l in "$@"; do grep -qxF -- "$l" "$err" || miss="$miss [$l]"; done
    if [ "$rc" = 0 ] && [ -z "$miss" ]; then report 0 "$label"
    else report 1 "$label" "exit $rc; missing:$miss; stderr: $(grep '^affected: why ' "$err" | tr '\n' '|')"; fi
  }
  printf 'let used = 2\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected HEAD --why @t8/runtest-t_hindirect --why t8/runtest-t_hplain --why @t2/runtest-gen-v1 \
    --why @t2/runtest-scan --why @t3/runtest-neg --why @t9/runtest-none --why @t8/runtest-t_hopen --why @t8/runtest-t_hbeside \
    --why @t8/runtest-t_hsel --why @t8/runtest-t_hinc
  cp "$out" "$TMP/why-out" || exit 2
  why_has 'helper: the changed definition is named through the helper definitions a test names, back to its own source' \
    'affected: why @t8/runtest-t_hindirect: REFERENCED: printed first' \
    'affected: why @t8/runtest-t_hindirect: its owner tests t_hindirect (t8) -> library hlp (t8) -> library core (lib), which lib/helper.ml (its module Helper) reached' \
    'affected: why @t8/runtest-t_hindirect:   referenced: it names Helper: `H`, re-exporting Helper from Core: `Core.H` at t8/hlp.ml (definition `names_core`) <- `names_core` at t8/hlp.ml (definition `indirect`) <- `indirect` at t8/t_hindirect.ml (its own source); and its changed definition(s): `used` at t8/hlp.ml (definition `names_core`) <- `names_core` at t8/hlp.ml (definition `indirect`) <- `indirect` at t8/t_hindirect.ml (its own source)'
  why_has 'link-only: what names neither the module nor a re-export of it says so (the leading @ optional)' \
    'affected: why @t8/runtest-t_hplain: LINK-ONLY: printed last; --referenced-only leaves it off' \
    'affected: why @t8/runtest-t_hplain: its owner tests t_hplain (t8) -> library hlp (t8) -> library core (lib), which lib/helper.ml (its module Helper) reached' \
    'affected: why @t8/runtest-t_hplain:   link-only on its account: its code (its sources, its project ppx'"'"'s, the helper definitions it names) names neither Helper nor a re-export of it through the module making it (H through Core, Hinc through Hinc)'
  why_has 're-export: a test naming the module through a re-export, but no changed definition, is link-only and told so' \
    'affected: why @t2/runtest-gen-v1: LINK-ONLY: printed last; --referenced-only leaves it off' \
    'affected: why @t2/runtest-gen-v1:   link-only on its account: its code (its sources, its project ppx'"'"'s, the helper definitions it names) names Helper (`H`, re-exporting Helper from Core: `Core.H` at t2/gen.ml (its own source)) but none of its changed definitions (used)'
  why_has 're-export: an open of the re-exporting module is the reference, any other token of it is not (gh-ocannl-1765)' \
    'affected: why @t8/runtest-t_hopen: REFERENCED: printed first' \
    'affected: why @t8/runtest-t_hopen:   referenced: it names Helper: `H`, re-exporting Helper from Core: `open Core: H` at t8/t_hopen.ml (its own source); and its changed definition(s): `used` at t8/t_hopen.ml (its own source)' \
    'affected: why @t8/runtest-t_hbeside: LINK-ONLY: printed last; --referenced-only leaves it off' \
    'affected: why @t8/runtest-t_hbeside:   link-only on its account: its code (its sources, its project ppx'"'"'s, the helper definitions it names) names neither Helper nor a re-export of it through the module making it (H through Core, Hinc through Hinc)'
  why_has 'select: a (select) module is read through every arm, the one this build did not choose included (gh-ocannl-1765)' \
    'affected: why @t8/runtest-t_hsel: REFERENCED: printed first' \
    'affected: why @t8/runtest-t_hsel:   referenced: it names Helper: `H`, re-exporting Helper from Core: `Core.H` at t8/t_hsel.missing.ml (its own source); and its changed definition(s): `used` at t8/t_hsel.missing.ml (its own source)'
  # Hinc's own `include Core.H` names H through Core too; the second reason is the include's.
  why_has 'include: naming the including module is a reference to what it includes (local review)' \
    'affected: why @t8/runtest-t_hinc:   referenced: it names Helper: `H`, re-exporting Helper from Core: `Core.H` at t8/hinc.ml (a top-level form, counted whenever Hinc is named) <- `Hinc` at t8/t_hinc.ml (its own source); `Hinc`, re-exporting Helper from Hinc: `Hinc` at t8/t_hinc.ml (its own source); and its changed definition(s): `used` at t8/t_hinc.ml (its own source)'
  why_has 'a scan: its own rule reads the changed path; an alias nothing reaches, and a name dune does not list, say so' \
    'affected: why @t2/runtest-scan: REFERENCED: printed first' \
    'affected: why @t2/runtest-scan: the rule of its own target t2/scan.actual reads lib/helper.ml' \
    'affected: why @t3/runtest-neg: NOT LISTED: no changed path reaches it' \
    'affected: why @t9/runtest-none: no per-test alias dune lists has this name (`dune show aliases DIR` lists them)'
  affected HEAD
  if [ "$rc" = 0 ] && cmp -s "$out" "$TMP/why-out" && ! grep -q '^affected: why ' "$err"; then
    report 0 '--why changes nothing on stdout, and without it nothing is explained'
  else report 1 '--why changes nothing on stdout, and without it nothing is explained' "exit $rc; $(diff "$TMP/why-out" "$out")"; fi
  # The whole module changed: the re-export alone now names the changed part.
  affected --files lib/helper.ml --why @t2/runtest-gen-v1
  why_has 're-export: with the whole module changed, the re-export beside its module is the reference' \
    'affected: why @t2/runtest-gen-v1: REFERENCED: printed first' \
    'affected: why @t2/runtest-gen-v1:   referenced: it names Helper: `H`, re-exporting Helper from Core: `Core.H` at t2/gen.ml (its own source); and Helper changed as a whole'
  # ... and, its code known, it is link-only for a definition no arm names (it was "code not all
  # known", so first, before).
  printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
  affected HEAD --why @t8/runtest-t_hsel --why @t8/runtest-t_hgen
  why_has 'select: with every arm read, a test naming no changed definition is link-only' \
    'affected: why @t8/runtest-t_hsel: LINK-ONLY: printed last; --referenced-only leaves it off'
  why_has 'a generated module whose rule is no copy stays code not all known, whatever its one input names' \
    'affected: why @t8/runtest-t_hgen: REFERENCED: printed first' \
    'affected: why @t8/runtest-t_hgen:   referenced: its code is not all known: it has a generated module (a (select), a rule'"'"'s output)'
  printf 'let used = 2\nlet unused = 2\n' >"$repo/lib/helper.ml"
  # `--why all` explains every listed alias, and its verdicts are the tiers the list was ranked
  # by: REFERENCED or BLIND for each alias printed first, LINK-ONLY for each one printed last.
  affected HEAD --why all
  sed -n 's/^affected: link-only: //p' "$err" | sort >"$TMP/why-link"
  grep -vxF -f "$TMP/why-link" "$out" | sort >"$TMP/why-first"
  sed -n 's/^affected: why \(@[^:]*\): LINK-ONLY: .*/\1/p' "$err" | sort >"$TMP/why-v-link"
  sed -nE 's/^affected: why (@[^:]*): (REFERENCED|BLIND): .*/\1/p' "$err" | sort >"$TMP/why-v-first"
  if [ "$rc" = 0 ] && [ -s "$TMP/why-link" ] && [ -s "$TMP/why-first" ] &&
     cmp -s "$TMP/why-link" "$TMP/why-v-link" && cmp -s "$TMP/why-first" "$TMP/why-v-first"; then
    report 0 '--why all: one verdict per listed alias, agreeing with its rank'
  else report 1 '--why all: one verdict per listed alias, agreeing with its rank' \
    "exit $rc; link [$(tr '\n' ' ' <"$TMP/why-link")] vs [$(tr '\n' ' ' <"$TMP/why-v-link")]; first [$(tr '\n' ' ' <"$TMP/why-first")] vs [$(tr '\n' ' ' <"$TMP/why-v-first")]"; fi
  affected HEAD --why
  if [ "$rc" = 2 ] && grep -q -- '--why needs an alias, or all' "$err"; then report 0 '--why with no alias is refused'
  else report 1 '--why with no alias is refused' "exit $rc; $(cat "$err")"; fi
fi

if harness_leg 'dune fragment'; then
  # t6 includes extra.inc: its stanzas are not read here, so the directory's
  # aliases stay blind, and an edit to the fragment reaches like one to t6/dune.
  affected --files t6/extra.inc
  # shellcheck disable=SC2086
  expect 'an included dune fragment reaches every directory including it, as their dune files would' 0 \
    @t6/runtest-dyn @t7/runtest-g7 $opaque_all
fi

if harness_leg 'git forms'; then
  printf 'let x = 1\n' >"$repo/lib/leaf.ml"
  affected HEAD
  # The fixture does not ignore _build/, so this also pins that it is never a change.
  expect 'the working-tree form takes in an uncommitted edit' 0 \
    @t1/runtest-t_leaf @t1/runtest-ta @t1/runtest-tb @t2/runtest-scan
  git_q commit -qam leaf || exit 2
  printf 'let y = 2\n' >"$repo/lib/core.ml"
  printf 'let () = ()\n' >"$repo/t1/new_helper.ml"
  affected HEAD~1..HEAD
  expect 'a range form reads only the commits named' 0 \
    @t1/runtest-t_leaf @t1/runtest-ta @t1/runtest-tb @t2/runtest-scan
  affected HEAD -- t1
  expect 'the working-tree form takes in an untracked file, limited by a pathspec' 0 \
    @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb
  rm -f "$repo/t1/new_helper.ml" && git_q checkout -q -- lib/core.ml || exit 2
  affected
  if [ "$rc" = 2 ] && grep -q 'name the base' "$err" && [ ! -s "$out" ]; then
    report 0 'no revision is refused: the base is named, never guessed from a remote'
  else report 1 'no revision is refused: the base is named, never guessed from a remote' "exit $rc; $(cat "$err")"; fi
  affected HEAD HEAD~1
  if [ "$rc" = 2 ] && grep -q 'one revision argument at most' "$err"; then
    report 0 'two revision arguments are refused'
  else report 1 'two revision arguments are refused' "exit $rc; $(cat "$err")"; fi
  # A branch whose base moved on (gh-ocannl-1379): the base gains a core edit
  # after the branch forks, and the branch commits a leaf edit.
  trunk=$(git_q rev-parse --abbrev-ref HEAD) || exit 2
  git_q checkout -qb side || exit 2
  printf 'let z = 3\n' >"$repo/lib/leaf.ml"
  git_q commit -qam side-leaf || exit 2
  git_q checkout -q "$trunk" || exit 2
  printf 'let y = 2\n' >"$repo/lib/core.ml"
  git_q commit -qam trunk-core || exit 2
  git_q checkout -q side || exit 2
  affected --since "$trunk"
  expect '--since compares with the merge-base: the branch'"'"'s own change, not what its base gained since' 0 \
    @t1/runtest-t_leaf @t1/runtest-ta @t1/runtest-tb @t2/runtest-scan
  affected "$trunk"
  if [ "$rc" = 0 ] && grep -q 'is not an ancestor of HEAD' "$err" && grep -qx @t1/runtest-t_core "$out"; then
    report 0 'a REV that is not an ancestor of HEAD is warned about (and its later commits count)'
  else report 1 'a REV that is not an ancestor of HEAD is warned about (and its later commits count)' "exit $rc; $(cat "$out" "$err")"; fi
  affected --since "$trunk" HEAD
  if [ "$rc" = 2 ] && grep -q 'exclusive' "$err"; then
    report 0 '--since and a revision argument are refused together'
  else report 1 '--since and a revision argument are refused together' "exit $rc; $(cat "$err")"; fi
  affected --since "$trunk..side"
  if [ "$rc" = 2 ] && grep -qF -- "--since takes a base, not a range: name the range positionally, affected $trunk..side" "$err"; then
    report 0 '--since refuses a range, naming the positional form'
  else report 1 '--since refuses a range, naming the positional form' "exit $rc; $(cat "$err")"; fi
  # A single commit can spell `..` itself: the message selector below finds the trunk's tip.
  affected --since "$trunk^{/trunk..ore}"
  expect '--since takes a single commit whose spelling holds two dots' 0 \
    @t1/runtest-t_leaf @t1/runtest-ta @t1/runtest-tb @t2/runtest-scan
  git_q checkout -q "$trunk" || exit 2
  # On trunk the merge base keeps the core edit and leaves the side's leaf edit out.
  # shellcheck disable=SC2086
  control 'the merge-base is what --since compares with' \
    'revs=("$base")' 'revs=("$since")' \
    --since side -- $reached_by_core
fi

if harness_leg 'reader refusal'; then
  for what in aliases targets; do
    rc=0
    (cd "$TMP" && SHIM_EXTRA_FOR=$what PATH="$TMP/shim:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) \
      >"$out" 2>"$err" || rc=$?
    if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -q "unexpected line from dune show $what: Warning: something new" "$err"; then
      report 0 "an unknown line from dune show $what stops the run, printing nothing"
    else report 1 "an unknown line from dune show $what stops the run, printing nothing" "exit $rc; $(cat "$out" "$err")"; fi
  done
fi

if harness_leg 'shared sexp reader escapes'; then
  mkdir -p "$TMP/sexp-shim" || exit 2
  cat >"$TMP/sexp-shim/rewrite.pl" <<'PERL'
use strict;
use warnings;
local $/;
my $text = <STDIN>;
my ($which, $mode) = @ARGV;
# Every supported escape form:
# \\, \", \', \%, \n, \r, \t, \b, \065 (decimal 65 = A), \x42 (hex 0x42 = B), \\n (literal \ + n)
my $esc_tag = q{u_\\\\_\\"_\\'_\\%_\\n_\\r_\\t_\\b_\\065_\\x42_\\\\n};
# Equivalent string using literal bytes (', %, LF, CR, TAB, BS, A, B) and cross-checked numeric
# forms (\092 = \, \x22 = ", \092n = \n).
my $lit_tag = "u_\\092_\\x22_\x27_%_\n_\r_\t_\b_A_B_\\092n";
if ($which eq "workspace") {
  if ($mode eq "escapes") {
    $text =~ /\(library\s+\(\s*\(name\s+core\)\s*\(uid\s+([^\s()"]+)\)/s
      or die "cannot locate core library uid\n";
    my $uid = $1;
    my $n_name = ($text =~ s/\(name\s+core\)/(name "$esc_tag")/g);
    my $n_uid  = ($text =~ s/\(uid\s+\Q$uid\E\)/(uid "$esc_tag")/g);
    my $n_req  = ($text =~ s/(?<=[\s(])\Q$uid\E(?=[\s)])/"$lit_tag"/g);
    die "workspace rewrite failed (name=$n_name uid=$n_uid req=$n_req)\n"
      unless $n_name == 1 && $n_uid == 1 && $n_req >= 1;
  } elsif ($mode eq "bad_escape") {
    $text =~ s/\(build_context\s+_build\/default\)/(build_context "bad\\q")/ or die "workspace rewrite failed\n";
  } elsif ($mode eq "bad_decimal") {
    $text =~ s/\(build_context\s+_build\/default\)/(build_context "bad\\256")/ or die "workspace rewrite failed\n";
  } elsif ($mode eq "unbalanced") {
    $text .= ")";
  } elsif ($mode eq "unclosed") {
    $text .= "(";
  } else {
    die "unknown mode: $mode\n";
  }
} elsif ($which eq "external-lib-deps" && $mode eq "escapes") {
  $text =~ s/\(names\s+\(core\)\)/(names ("$lit_tag"))/g;
  my $n_dep = ($text =~ s/\(core\s+required\)/("$lit_tag" required)/g);
  die "external-lib-deps rewrite failed (dep=$n_dep)\n" unless $n_dep >= 1;
}
print $text;
PERL
  cat >"$TMP/sexp-shim/dune" <<SHIM
#!/usr/bin/env bash
if [ "\${1:-}" = describe ] && { [ "\${2:-}" = workspace ] || [ "\${2:-}" = external-lib-deps ]; }; then
  "$REAL_DUNE" "\$@" | perl "$TMP/sexp-shim/rewrite.pl" "\$2" "\${SHIM_SEXP_MODE:-escapes}"
  exit "\${PIPESTATUS[0]}"
fi
exec "$REAL_DUNE" "\$@"
SHIM
  chmod +x "$TMP/sexp-shim/dune"

  rc=0
  (cd "$TMP" && SHIM_SEXP_MODE=escapes PATH="$TMP/sexp-shim:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'shared sexp reader decodes every Dune escape form in dune describe workspace' 0 $reached_by_core

  rc=0
  (cd "$TMP" && SHIM_SEXP_MODE=bad_escape PATH="$TMP/sexp-shim:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -qF 'invalid escape sequence in dune describe workspace at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 'shared sexp reader refuses unknown escape in dune describe workspace with byte offset'
  else
    report 1 'shared sexp reader refuses unknown escape in dune describe workspace with byte offset' "exit $rc; $(cat "$out" "$err")"
  fi

  rc=0
  (cd "$TMP" && SHIM_SEXP_MODE=bad_decimal PATH="$TMP/sexp-shim:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -qF 'out-of-range decimal escape \256 in dune describe workspace at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 'shared sexp reader refuses out-of-range decimal escape in dune describe workspace with byte offset'
  else
    report 1 'shared sexp reader refuses out-of-range decimal escape in dune describe workspace with byte offset' "exit $rc; $(cat "$out" "$err")"
  fi

  rc=0
  (cd "$TMP" && SHIM_SEXP_MODE=unbalanced PATH="$TMP/sexp-shim:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -qF 'unbalanced output from dune describe workspace at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 'shared sexp reader refuses unbalanced paren in dune describe workspace with byte offset'
  else
    report 1 'shared sexp reader refuses unbalanced paren in dune describe workspace with byte offset' "exit $rc; $(cat "$out" "$err")"
  fi

  rc=0
  (cd "$TMP" && SHIM_SEXP_MODE=unclosed PATH="$TMP/sexp-shim:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -qF 'unbalanced output from dune describe workspace (1 list(s) left open) at byte ' "$err" && grep -qF ': ...' "$err"; then
    report 0 'shared sexp reader refuses unclosed list in dune describe workspace with byte offset'
  else
    report 1 'shared sexp reader refuses unclosed list in dune describe workspace with byte offset' "exit $rc; $(cat "$out" "$err")"
  fi
fi

# Negative controls: each mutant drops one source of reach, and the leg that
# pins it must see the list change. Without them a leg could pass on a
# fixture too small to exercise the path it names.
if harness_leg 'named let extension'; then
  # t_core calls the edited function. The executable behind gen-v1 and its
  # variants also links Helper, but calls only the unchanged neighbour. Both
  # name Helper through Core's re-export from the fixture baseline.
  printf 'let%%track6_sexp rec used n =\n  if n = 0 then 1 else used (n - 1)\nlet unused = 2\n' >"$repo/lib/helper.ml"
  printf 'let () = ignore (Core.H.used 0)\n' >"$repo/t1/t_core.ml"
  printf 'let () = ignore Core.H.unused\n' >"$repo/t2/gen.ml"
  git_q commit -qam named-let-extension || exit 2
  sed 's/then 1/then 3/' "$repo/lib/helper.ml" >"$TMP/edited-helper.ml"
  cp "$TMP/edited-helper.ml" "$repo/lib/helper.ml"
  local_readers=(@t1/runtest-t_core @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t5/slow-usesh)
  reach_control 'a named let extension reaches its caller and source reader' \
    '^let(?:%$ext_ident)?\s+' '^let\s+' --referenced-only HEAD -- \
    "${local_readers[@]}" -- "${local_readers[@]}" @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen
  # The shared pattern's mutant also renames helper chunks; restoring only the
  # hunk reader's old head test shows that reader is what ranks the neighbour last.
  old_hunk_head='return [$1] if $l =~ /^let\s+(?:rec\s+)?(?:%\w+\s+)?([a-z_][\w'"'"']*)\b(?!\s*,)/'
  reach_control 'the hunk reader is what ranks a named let extension by its value' \
    'return [$1] if $l =~ $named_let' "$old_hunk_head" --referenced-only HEAD -- \
    "${local_readers[@]}" -- "${local_readers[@]}" @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen
  # A comment between the first name and the comma must not hide the pattern:
  # the edit supplies `unused` too, so the whole module counts.
  printf 'let%%track6_sexp used (* the pair *), unused =\n  ((fun n -> n + 1), 2)\n' >"$repo/lib/helper.ml"
  git_q commit -qam named-let-extension-pattern || exit 2
  sed 's/, 2)/, 3)/' "$repo/lib/helper.ml" >"$TMP/edited-helper.ml"
  cp "$TMP/edited-helper.ml" "$repo/lib/helper.ml"
  reach_control 'a commented let extension pattern counts the whole module' \
    '(?![\w'"'"']|\s*,)/;' '(?![\w'"'"'])/;' --referenced-only HEAD -- \
    "${local_readers[@]}" @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen -- "${local_readers[@]}"
fi

if harness_leg 'negative controls'; then
  # shellcheck disable=SC2086
  control 'a rule'"'"'s glob over sources is what lists the scan' \
    'push @g, [$gd, $matches] unless' 'push @g, [$gd, $matches] if 0 &&' \
    --files lib/helper.ml -- $reached_by_core
  # shellcheck disable=SC2086
  control 'the executable a target'"'"'s rule runs is what owns runtest-scenario_x' \
    'map { %{$runs{$_} // {}} } @{$a->{own}}' '()' \
    --files lib/helper.ml -- $reached_by_core
  control 'an undescribed tests module reaches its directory'"'"'s tests stanzas' \
    '@ix = @named ? @named : @tests;' '@ix = @named;' \
    --files t1/shared.ml -- @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb
  control 'external-lib-deps'"'"' edges are what carry a ppx rewriter to a described library' \
    'push @edges, [$i, field($v, "internal_deps")];' 'push @edges, [$i, field($v, "internal_deps")] if $kind eq "tests";' \
    --files lib/myppx.ml -- @t1/runtest-m_one @t2/runtest-scan
  control 'a generated module file is what carries an .mll to its stanza' \
    'push @{$generated{$rel}}, $i unless -e $rel;' '' \
    --files lib/lx.mll -- @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  # shellcheck disable=SC2086
  control 'an opaque action is what lists the aliases for a changed config' \
    'my $blind = $unknown_touched || $opaque_listed;' 'my $blind = $unknown_touched;' \
    --files t3/plain.cfg -- $opaque_all
  control 'a stub archive is what carries a C stub to its library' \
    '$obj_libs{$o}{$_} = 1 for @libs' '1' \
    --files lib/stubbed_c.c -- @t3/runtest-t_stub
  control 'following generated inputs is what reaches a copied file' \
    '$v{$rel} = 1 if (!-e $rel ||' '$v{$rel} = 1 if 0 && (!-e $rel ||' \
    --files cfg/base.cfg -- @t3/runtest-cfgread $opaque_all
  control 'reading the files a changed dune file makes is what reaches a consumer elsewhere' \
    '$n_made++ unless $read_by{$p}{$a->{name}}++;' '' \
    --files t1/dune -- @t1/runtest-m_one @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb @t3/runtest-uses
  # shellcheck disable=SC2086
  control 'a generator run by a stub object'"'"'s inputs is what reaches the executable linking it' \
    'for my $w (obj_owners($o)) { push @{$st[$w]{to}}, keys %{$runs{$o}}; push @{$st[$w]{gen_to}}, keys %{$runs{$o}} }' '' \
    --files lib/helper.ml -- $reached_by_core
  control 'UNIT_ targets are what tie an alias to the executable making them' \
    'my @near = grep { ($near->{$_} // "") eq $unit } @files;' 'my @near;' \
    --files t4/pre.ml -- @t4/runtest-gated @t4/runtest-t_gate @t4/runtest-t_gate-pre
  control 'a compiled-object glob is what reaches the stanza it reads' \
    'if ($where eq "In_build_dir" and my @o = compiled_owners("$path/")) { $r{$_} = 1 for @o; next }' '' \
    --files t4/inert.ml -- @t4/runtest-objs
  control 'the alias fixpoint is what lists an alias needing a listed one' \
    'next unless $best > $now;' 'next;' \
    --files t4/t_gate.ml -- @t4/runtest-gated @t4/runtest-t_gate @t4/runtest-t_gate-pre
  # shellcheck disable=SC2086
  control 'the guess tier'"'"'s rank is what lists an alias needing one listed blind' \
    'my %rank = (main => 4, guess => 3, link => 2, comment_link => 1);' 'my %rank = (main => 4, link => 2, comment_link => 1);' \
    --files docs/other.md -- $opaque_all
  # Both rankings read the fixture baseline's re-export of Helper from Core.
  # shellcheck disable=SC2086
  control 'the ranking is what leaves a link-only alias off --referenced-only' \
    'return 0 unless $rank_links;' 'return 0;' \
    --referenced-only --files lib/helper.ml -- @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  control 'a re-export is what ranks a test naming only the re-exported name' \
    '$as{$_}{$as_name}{$x} = 1 for grep { $_ ne $as_name } @names;' '1;' \
    --referenced-only --files lib/helper.ml -- @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  # shellcheck disable=SC2086
  control 'a rule-made target beside a golden is what makes a golden pair' \
    'grep { !/\.expected$/ && !-e in_dir($d, $_) } @mine, @near' '1' \
    --files cfg/extra.py -- $opaque_all
  # shellcheck disable=SC2086
  control 'skipping an off-build stanza'"'"'s unresolved edge is what lets the run finish' \
    'elsif ($st[$i]{undescribed}) {' 'elsif (0) {' \
    --stops 'library fx.offb (opt) uses project library offa, which dune does not describe' \
    --files lib/helper.ml -- $reached_by_core
  control 'an executable target is what finds a test stanza naming no library' \
    'push @st, { kind => "tests", dir => $d, names => [$x]' 'next; push @st, { kind => "tests", dir => $d, names => [$x]' \
    --files t3/t_plain.ml -- @t3/runtest-t_plain
fi

# Static anchor checks inside run_affected_mutant (gh-ocannl-2967): reject empty
# FROM, non-unique FROM (0 or >1 matches), and FROM == TO, remove the scratch
# file on refusal, and report both the control and the anchor.
leg_mutant_anchor_static_checks() {
  local srepo=$TMP/static-anchor-repo live_rank mutant_path sa_rc sc_m
  rm -rf "$srepo"
  mkdir -p "$srepo/tools" || { harness_abandon 'could not create static-anchor fixture directory'; return; }
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$srepo/tools/" || {
    harness_abandon 'could not copy affected-tests.sh into static-anchor fixture'; return
  }
  { git -C "$srepo" init -q &&
    mutant_ignored "$srepo" &&
    git -C "$srepo" -c user.name=t -c user.email=t@t -c commit.gpgsign=false add -A &&
    git -C "$srepo" -c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -qm base; } || {
    harness_abandon 'could not initialize static-anchor git fixture'; return
  }
  live_rank=$(grep -m1 '^my %rank = ' "$srepo/tools/affected-tests.sh")
  [ -n "$live_rank" ] || { harness_abandon 'could not locate my %rank line in affected-tests.sh'; return; }
  mutant_path=$srepo/tools/affected-mutant.sh

  sa_call() { # SELF_CHECK LABEL FROM TO [EXTRA-ENV...] -> $TMP/sa-report, $sa_rc
    local sc_mode=$1 lbl=$2 from=$3 to=$4 kv
    shift 4
    sa_rc=0
    (
      repo=$srepo out=$TMP/sa-out err=$TMP/sa-err self_check=$sc_mode pending_mutant=
      failures=0 harness_checks=0
      for kv in ${1+"$@"}; do export "$kv"; done
      run_affected_mutant "$lbl" "$from" "$to" --harnesses --files x # anchors: synthetic
    ) >"$TMP/sa-report" 2>&1 || sa_rc=$?
  }

  # 1. Empty FROM anchor is rejected and scratch file is removed.
  sa_call 0 'negative control: empty anchor probe' '' 'x'
  if [ "$sa_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
     grep -qxF 'FAIL  negative control: empty anchor probe' "$TMP/sa-report" &&
     grep -qxF '      could not construct the scratch mutant: empty mutant anchor' "$TMP/sa-report"; then
    report 0 'run_affected_mutant: empty FROM anchor is rejected naming its label and reason'
  else
    report 1 'run_affected_mutant: empty FROM anchor is rejected naming its label and reason' \
      "exit $sa_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
  fi

  # 2. Identical FROM == TO is rejected in both ordinary and --self-check runs.
  for sc_m in 0 1; do
    sa_call "$sc_m" 'negative control: identical anchor probe' "$live_rank" "$live_rank"
    if [ "$sa_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
       grep -qxF 'FAIL  negative control: identical anchor probe' "$TMP/sa-report" &&
       grep -qxF "      could not construct the scratch mutant: no-op mutant edit: FROM and TO are identical [$live_rank]" "$TMP/sa-report"; then
      report 0 "run_affected_mutant: identical FROM == TO is rejected (self_check=$sc_m) naming its label and anchor"
    else
      report 1 "run_affected_mutant: identical FROM == TO is rejected (self_check=$sc_m) naming its label and anchor" \
        "exit $sa_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
    fi
  done

  # 3. staging#2872 shape: mutating %rank so the guess tier's rank anchor no longer applies
  #    fails in both ordinary and --self-check runs, naming the control and the anchor.
  LIVE_RANK=$live_rank perl -0777 -pi -e '
    my $r = $ENV{LIVE_RANK};
    my $m = $r;
    $m =~ s/=> 4/=> 5/ or die "cannot mutate rank";
    s/\Q$r\E/$m/ or die "rank not found";
  ' "$srepo/tools/affected-tests.sh" || { harness_abandon 'could not mutate %rank line in static-anchor fixture'; return; }
  for sc_m in 0 1; do
    sa_call "$sc_m" "negative control: the guess tier's rank is what lists an alias needing one listed blind" "$live_rank" 'my %rank = ();'
    if [ "$sa_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
       grep -qxF "FAIL  negative control: the guess tier's rank is what lists an alias needing one listed blind" "$TMP/sa-report" &&
       grep -qxF "      could not construct the scratch mutant: expected one match for [$live_rank], got 0" "$TMP/sa-report"; then
      report 0 "run_affected_mutant: broken %rank anchor fails (self_check=$sc_m) naming its label and anchor"
    else
      report 1 "run_affected_mutant: broken %rank anchor fails (self_check=$sc_m) naming its label and anchor" \
        "exit $sa_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
    fi
  done

  # 4. Anchor collision (2 matches) fails naming its label and anchor, removing scratch file.
  git -C "$srepo" show HEAD:tools/affected-tests.sh >"$srepo/tools/affected-tests.sh" || {
    harness_abandon 'could not restore affected-tests.sh from fixture HEAD'; return
  }
  printf '\n# duplicate: %s\n' "$live_rank" >>"$srepo/tools/affected-tests.sh" || {
    harness_abandon 'could not append duplicate anchor line'; return
  }
  sa_call 0 "negative control: the guess tier's rank is what lists an alias needing one listed blind" "$live_rank" 'my %rank = ();'
  if [ "$sa_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
     grep -qxF "FAIL  negative control: the guess tier's rank is what lists an alias needing one listed blind" "$TMP/sa-report" &&
     grep -qxF "      could not construct the scratch mutant: expected one match for [$live_rank], got 2" "$TMP/sa-report"; then
    report 0 'run_affected_mutant: duplicated %rank anchor (got 2) fails naming its label and anchor'
  else
    report 1 'run_affected_mutant: duplicated %rank anchor (got 2) fails naming its label and anchor' \
      "exit $sa_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
  fi

  # 5. Negative control: an unanchored edit of affected-tests.sh leaves the anchor matching once
  #    and triggers exactly one reader invocation (no refusal and no extra run).
  local inv_log=$TMP/sa-invocations inv_count
  : >"$inv_log" || { harness_abandon 'could not create invocation marker log'; return; }
  { printf '#!/usr/bin/env bash\n[ -z "${SA_INVOCATIONS:-}" ] || printf "invoked\\n" >>"$SA_INVOCATIONS"\n'
    git -C "$srepo" show HEAD:tools/affected-tests.sh | sed 1d; } >"$srepo/tools/affected-tests.sh" || {
    harness_abandon 'could not write unanchored invocation-marker edit'; return
  }
  sa_call 0 "negative control: unanchored edit keeps rank anchor valid" "$live_rank" 'my %rank = ();' \
    OCANNL_TOOL_AFFECTED_NEEDS_DUNE=1 SA_INVOCATIONS="$inv_log"
  inv_count=$(wc -l <"$inv_log" | tr -d ' ')
  if [ "$sa_rc" = 0 ] && [ ! -e "$mutant_path" ] && [ ! -s "$TMP/sa-report" ] && [ "$inv_count" = 1 ]; then
    report 0 'run_affected_mutant (negative control): unanchored affected-tests.sh edit triggers no refusal and exactly one reader run'
  else
    report 1 'run_affected_mutant (negative control): unanchored affected-tests.sh edit triggers no refusal and exactly one reader run' \
      "exit $sa_rc; invocations=$inv_count; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
  fi
}
harness_leg_run 'mutant anchor static checks' leg_mutant_anchor_static_checks

affected_close
