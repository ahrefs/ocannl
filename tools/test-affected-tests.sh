#!/usr/bin/env bash
# Legs for tools/affected-tests.sh (`tools/test-run.sh affected`), on a small
# real Dune project of its own: which per-test aliases a change reaches, read
# from dune. No Dune alias: the fixture owns its build, and a dune nested in
# `dune runtest` is a poor bargain (its own lock, the outer run's DUNE_*).
# Usage: tools/test-affected-tests.sh [--self-check] [--keep] [--only REGEX]
#
# Put --self-check before the shared options. It replaces each selected control's
# literal edits to the fixture reader with identity edits and requires the same
# assertions to reject each no-op.
# Fixture setup, mutation setup and reader
# completion failures that invalidate a control remain failures. Ordinary
# legs keep their assertions. The sweep follows calls to run_affected_mutant.
# It does not scan shell text or mutate fixture inputs.
# On every call (ordinary and --self-check), run_affected_mutant statically
# rejects an empty FROM, a FROM that does not occur exactly once in the subject,
# or FROM == TO, removes the scratch mutant, and names the control and anchor
# in its report diagnostic (gh-ocannl-2967).
#
# The fixture mirrors the shapes the three CI catches of gh-ocannl-1235 had: a
# library module reached from tests in other directories through a chain of
# libraries; a test whose alias runs an executable of another name; a scan that
# reads library sources as data and links none of them. It adds a ppx rewriter
# and a library this build does not compile. Each leg compares the printed list
# with the exact expected one, so an over-reach fails as surely as a miss. The
# real repository's three commits are the PR's reproduction, since reading its
# graph needs the full opam switch, which this harness's CI job does not install.
# The harness legs (gh-ocannl-1900) are read on a dune-free fixture and on this
# repository's own harnesses; the latter reads the scan-case stubs directory:
# affected-reads: test/operations/scan_case_stubs/* --only '^harness legs of this repository$'
# affected-reads: tools/merge-build-check-linux-scripts.pl tools/merge-build-check-cache-key.pl tools/merge-build-check-cache-io.pl tools/dune-sexp.pl
#
# The isolated-addition leg queries tracked test-suite stanza paths without
# opening them; synthetic readers pin conservative handling of printed paths.
# The link_deps control matches one literal loop prefix through its reach
# assignment. The diagnostic call and the rest of the loop body may vary.
set -u
# The expected lists are sorted with `sort` and compared with the helper's
# bytewise order: one collation, whatever the caller's locale (gh-ocannl-1431).
export LC_ALL=C
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
self_check=0
if [ "${1:-}" = --self-check ]; then self_check=1; shift; fi
harness_args "$@"
HERE=$(cd "$(dirname "$0")" && pwd)
command -v dune >/dev/null 2>&1 || . "$HERE/opam-env.sh"
harness_require dune perl git
harness_scratch test-affected-tests
unset DUNE_BUILD_DIR DUNE_ROOT
export OCANNL_TOOL_FLEET_WORKER=none OCANNL_TOOL_TEST_RUNS=$TMP/runs
# The legs down to the probe section pin the reader without its probe
# (gh-ocannl-1541): what it falls back to when the probe fails or is turned
# off, every alias action dune does not dump read blind. The probe section
# below turns it back on.
export OCANNL_TOOL_AFFECTED_PROBE=0

repo=$TMP/proj
mkdir -p "$repo/tools" "$repo/lib" "$repo/mid" "$repo/t1" "$repo/t2" "$repo/t3" "$repo/t4/sub" "$repo/t5" "$repo/t6" "$repo/t7" \
  "$repo/opt" "$repo/cfg" "$repo/docs" || exit 2
cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$HERE/test-run.sh" "$repo/tools/" || exit 2
# Whatever test-run.sh sources, derived from it rather than listed here.
staged=0
while IFS= read -r rel; do
  mkdir -p "$repo/$(dirname "$rel")" && cp "$HERE/../$rel" "$repo/$rel" || exit 2
  staged=$((staged + 1))
done < <(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$HERE/test-run.sh")
[ "$staged" -ge 3 ] || exit 2
printf '(lang dune 3.20)\n' >"$repo/dune-project"
: >"$repo/fx.opam"
# Two libraries this build does not compile, one requiring the other by its
# local name while dune lists it by its public one: the Linux shape of
# arrayjit's metal_backend and metal_math_api_runtime (gh-ocannl-1389).
cat >"$repo/opt/dune" <<'DUNE'
(library (name offa) (public_name fx.offa) (optional) (modules offa) (libraries not_installed_anywhere))
(library (name offb) (public_name fx.offb) (optional) (modules offb) (libraries offa))
DUNE
# A rule whose action reads a generated file: `dune rules` builds that file to
# print the rule, and what its action prints reaches dune's stderr.
# t7 includes t6's fragment too, beside a golden pair only its dune file reaches.
cat >"$repo/t7/dune" <<'DUNE'
(include ../t6/extra.inc)
(rule (target g7.actual) (action (with-stdout-to %{target} (echo g))))
(rule (alias runtest-g7) (action (diff g7.expected g7.actual)))
DUNE
: >"$repo/t7/g7.expected"
# A quoted atom longer than perl's 65534-step regex recursion limit: a
# one-character-per-step string pattern refused the real repository's
# dead_export_scan file list (74k characters) as unreadable output.
long_atom=$(printf '%*s' 70000 '' | tr ' ' 'a')
printf '(rule (target long.txt) (action (with-stdout-to %%{target} (echo "%s"))))\n' "$long_atom" \
  >>"$repo/t7/dune" || exit 2
cat >"$repo/t6/dune" <<'DUNE'
(rule (target word.txt) (action (progn (system "echo noise-from-an-action >&2") (with-stdout-to %{target} (echo dyn)))))
(rule (target dyn.actual) (action (with-stdout-to %{target} (echo %{read:word.txt}))))
(rule (alias runtest-dyn) (action (diff dyn.expected dyn.actual)))
(include extra.inc)
DUNE
# Written from inside lib/, so the text names no repository path: a fixture's
# `lib/dune` spelled whole would select this harness on every edit of the
# real one (gh-ocannl-2292).
(cd "$repo/lib" && cat >dune) <<'DUNE'
(library (name core) (modules core helper lx))
(ocamllex lx)
(library (name leaf) (modules leaf))
(library (name plain_core) (modules plain_core) (libraries core))
(library (name myppx) (kind ppx_rewriter) (modules myppx))
(library (name optlib) (modules optlib) (optional) (libraries not_installed_anywhere))
(library (name stubbed) (modules stubbed) (foreign_stubs (language c) (names stubbed_c)))
DUNE
cat >"$repo/mid/dune" <<'DUNE'
(library
 (name mid)
 (modules mid choice)
 (libraries (select choice.ml from (core -> choice.core.ml) (-> choice.none.ml))))
DUNE
cat >"$repo/t1/dune" <<'DUNE'
(test (name t_core) (modules t_core) (libraries mid))
; Links core through a private helper library and names nothing of it: link-only for a core
; edit. (Through mid it would not be: mid's (select) module is code not all known.)
(test (name t_mid) (modules t_mid) (libraries plain_core))
; The same executable under an unknown action: blind, so never ranked link-only.
(rule (alias runtest-t_mid-blind) (deps (package fx)) (action (run %{exe:t_mid.exe})))
(test (name t_leaf) (modules t_leaf) (libraries leaf) (flags (:standard -open Leaf)))
(tests (names ta tb) (modules ta tb shared) (libraries leaf))
(library (name tlib) (modules m_one m_two) (preprocess (pps myppx)))
(rule (alias runtest-m_one) (action (progn)))
(rule (target made.txt) (action (with-stdout-to %{target} (echo made))))
DUNE
cat >"$repo/t2/dune" <<'DUNE'
(executable (name gen) (modules gen) (libraries core))
(executable (name scan) (modules scan))
(rule (target gen-v1.actual) (action (with-stdout-to %{target} (run %{exe:gen.exe} v1))))
(rule (alias runtest-gen-v1) (action (diff gen-v1.expected gen-v1.actual)))
(rule (alias slow-gen) (action (run %{exe:gen.exe} slow)))
(rule (target scenario_x.actual) (action (with-stdout-to %{target} (run %{exe:gen.exe} x))))
(rule (alias runtest-scenario_x) (action (diff scenario_x.expected scenario_x.actual)))
(rule
 (target scan.actual)
 (deps (glob_files %{project_root}/lib/*.ml) %{project_root}/docs/notes.md)
 (action (with-stdout-to %{target} (run %{exe:scan.exe}))))
(rule (alias runtest-scan) (action (diff scan.expected scan.actual)))
(rule (alias runtest-orphan) (action (progn)))
; A rule this reader cannot read in full (a package dependency): its action stays undumped, and
; an alias needing it is not listed when it is listed only for that reason.
(rule (alias runtest-pkg) (deps (package fx)) (action (progn)))
(rule (target needs_pkg.actual) (deps (alias runtest-pkg)) (action (with-stdout-to %{target} (echo y))))
(rule (alias runtest-needs_pkg) (action (diff needs_pkg.expected needs_pkg.actual)))
(rule (alias scans) (deps (alias runtest-scan)) (action (progn)))
DUNE
cat >"$repo/t3/dune" <<'DUNE'
(copy_files ../cfg/base.cfg)
(test (name t_plain) (modules t_plain) (deps plain.cfg base.cfg))
(test (name t_stub) (modules t_stub) (libraries stubbed))
(executable (name cexe) (modules cexe) (foreign_stubs (language c) (names cexe_c)))
(executable (name lister) (modules lister))
(rule
 (target neg.actual)
 (deps (glob_files %{project_root}/mid/[!c]*.ml))
 (action (with-stdout-to %{target} (run %{exe:lister.exe}))))
(rule (alias runtest-neg) (action (diff neg.expected neg.actual)))
(rule (target cfgread.actual) (deps base.cfg) (action (with-stdout-to %{target} (run %{exe:lister.exe}))))
(rule (alias runtest-cfgread) (action (diff cfgread.expected cfgread.actual)))
(rule
 (target esc.actual)
 (deps (glob_files "%{project_root}/docs/\\{x\\}*.md"))
 (action (with-stdout-to %{target} (run %{exe:lister.exe}))))
(rule (alias runtest-esc) (action (diff esc.expected esc.actual)))
(rule
 (target uses.actual)
 (deps %{project_root}/t1/made.txt)
 (action (with-stdout-to %{target} (run %{exe:lister.exe}))))
(rule (alias runtest-uses) (action (diff uses.expected uses.actual)))
; Runs and diffs in one action (the slow-/train- shape), with a dependency outside its directory: a
; golden among its own targets, yet what its rule needs is only in its own (deps) (gh-ocannl-1431).
(rule
 (alias runtest-py)
 (deps py.expected ../cfg/extra.py (sandbox always))
 (action (no-infer (progn (with-stdout-to py.actual (echo x)) (diff py.expected py.actual)))))
DUNE
cat >"$repo/t4/dune" <<'DUNE'
(library (name inert) (modules inert))
(rule
 (target objs.actual)
 (deps (glob_files %{project_root}/t4/.inert.objs/byte/*.cmi))
 (action (with-stdout-to %{target} (echo objs))))
(rule (alias runtest-objs) (action (diff objs.expected objs.actual)))
(test (name t_gate) (modules t_gate) (deps gate.cfg))
(rule (target gated.actual) (deps (alias runtest-t_gate)) (action (with-stdout-to %{target} (echo gated))))
(rule (alias runtest-gated) (action (diff gated.expected gated.actual)))
(executable (name pre) (modules pre))
(rule (target t_gate_actual.ml) (action (with-stdout-to %{target} (run %{exe:pre.exe}))))
(rule (alias runtest-t_gate-pre) (action (diff t_gate_expected.ml t_gate_actual.ml)))
DUNE
printf '(test (name t_sub) (modules t_sub))\n' >"$repo/t4/sub/dune"
cat >"$repo/t5/dune" <<'DUNE'
(executable (name genh) (modules genh) (libraries core))
(rule (target gen.h) (action (with-stdout-to %{target} (run %{exe:genh.exe}))))
(executable
 (name usesh)
 (modules usesh)
 (foreign_stubs (language c) (names usesh_c) (extra_deps gen.h)))
(rule (alias slow-usesh) (action (run %{exe:usesh.exe})))
DUNE
for f in t5/genh.ml t5/usesh.ml opt/offa.ml opt/offb.ml; do printf 'let () = ()\n' >"$repo/$f"; done
: >"$repo/t5/usesh_c.c"
for f in t4/inert.ml t4/t_gate.ml t4/sub/t_sub.ml t4/pre.ml t4/t_gate_expected.ml; do printf 'let () = ()\n' >"$repo/$f"; done
for f in t4/objs.expected t4/gated.expected t4/gate.cfg t6/dyn.expected; do : >"$repo/$f"; done
for f in lib/core.ml lib/helper.ml lib/leaf.ml lib/myppx.ml lib/optlib.ml lib/stubbed.ml \
  t3/t_plain.ml t3/t_stub.ml t3/cexe.ml t3/lister.ml mid/mid.ml mid/choice.core.ml mid/choice.none.ml \
  t1/t_core.ml t1/t_leaf.ml t1/ta.ml t1/tb.ml t1/shared.ml t1/m_one.ml t1/m_two.ml \
  t2/gen.ml t2/scan.ml; do
  printf 'let () = ()\n' >"$repo/$f"
done
for f in t2/gen-v1.expected t2/scenario_x.expected t2/scan.expected t3/neg.expected t3/plain.cfg \
  t3/cfgread.expected t3/esc.expected t3/uses.expected t3/py.expected cfg/base.cfg cfg/extra.py docs/{x}one.md \
  t2/needs_pkg.expected \
  lib/stubbed_c.c t3/cexe_c.c docs/notes.md; do : >"$repo/$f"; done
printf '{ }\nrule token = parse eof { () }\n' >"$repo/lib/lx.mll"
# What the link-only ranking reads: t_core names Helper and its `used`; core re-exports Helper as
# H, which gen names as `Core.H` (a re-export is a name of the module making it); nothing else
# names either.
printf 'let used = 1\nlet unused = 2\n' >"$repo/lib/helper.ml"
printf 'module H = Helper\n' >"$repo/lib/core.ml"
printf 'let () = () (* uses Helper.used *)\n' >"$repo/t1/t_core.ml"
printf 'let () = ()\n' >"$repo/t1/t_mid.ml"
printf 'let () = ()\n' >"$repo/lib/plain_core.ml"
printf '(rule (alias runtest-inc) (action (progn)))\n' >"$repo/t6/extra.inc"
printf 'let () = () (* Core.H *)\n' >"$repo/t2/gen.ml"
git_q() { git -C "$repo" -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
# Every negative control writes its mutant reader into the fixture as
# tools/affected-mutant.sh (gh-ocannl-2356). Visible, it is an untracked change
# of its own, so a HEAD-relative query adds the aliases it reaches and a control
# reads that for the reach change it claims. Each fixture repository ignores it
# from its first commit; a leg that leans on the exclusion asserts it.
mutant_ignored() { # DIR
  mkdir -p "$1/.git/info" && printf '%s\n' '/tools/affected-mutant.sh' >>"$1/.git/info/exclude"
}
git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

out=$TMP/out err=$TMP/err
affected() { # ARGS... -> $out, $err, $rc
  rc=0
  (cd "$TMP" && harness_dune_colour "$repo/tools/affected-tests.sh" "$@") >"$out" 2>"$err" || rc=$?
}
trailer() { # -> $verdict: the one `affected: verdict=` line when it is stderr's last, else <none>
  verdict=$(sed -n 's/^affected: verdict=//p' "$err")
  [ -n "$verdict" ] && [ "$(tail -n 1 "$err")" = "affected: verdict=$verdict" ] || verdict='<none>'
}
alias_reader_completed() {
  # Every alias list ends with this trailer, incomplete exactly on exit 3.
  trailer
  case $verdict/$rc in
    ok/0 | cross-cutting/0 | incomplete/3 | cross-cutting,incomplete/3) return 0 ;;
    *) return 1 ;;
  esac
}
harness_reader_completed() { # QUERY: both harness queries have their own closing summary
  [ "$rc" = 0 ] && [ ! -e "$TMP/dune-called" ] || return 1
  local summary
  summary=$(tail -n 1 "$err")
  case $1 in
    --harnesses) [[ $summary =~ ^affected:\ [0-9]+\ harness\ command\(s\)\ from\ [0-9]+\ changed\ path\(s\)$ ]] ;;
    --harness-census) [[ $summary =~ ^affected:\ harness\ census:\ [0-9]+\ line\(s\)\ over\ [0-9]+\ member\(s\)$ ]] ;;
    *) return 1 ;;
  esac
}
reader_completed() { # EXPECTED_REFUSAL QUERY
  if [ -n "$1" ]; then
    [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -qF -- "$1" "$err"
  else
    case $2 in
      --harnesses | --harness-census) harness_reader_completed "$2" ;;
      *) alias_reader_completed ;;
    esac
  fi
}
pending_mutant= mutants_checked=0
run_affected_mutant() { # LABEL FROM TO [--edit FROM TO]... [--noop-refuses REASON] [--cwd DIR] ARGS... -> $out, $err, $rc
  local label=$1 mutant=$repo/tools/affected-mutant.sh edits=("$2" "$3") noop_refusal= run_cwd=$TMP
  shift 3
  while :; do
    case ${1:-} in
      --edit) edits+=("$2" "$3"); shift 3 ;;
      --noop-refuses) noop_refusal=$2; shift 2 ;;
      --cwd) run_cwd=$2; shift 2 ;;
      *) break ;;
    esac
  done
  if [ -n "$pending_mutant" ]; then
    report 1 "$pending_mutant" 'no verdict was given for the mutant'
  fi
  pending_mutant=
  if ! git_q check-ignore -q tools/affected-mutant.sh; then
    report 1 "$label" 'the fixture does not ignore the scratch mutant'
    return 1
  fi
  if ! perl -0777 -e '
    my ($path, $noop) = splice @ARGV, 0, 2;
    open my $reader, "<", $path or die "cannot open $path: $!\n";
    my $text = <$reader>;
    while (@ARGV) {
      my ($from, $to) = splice @ARGV, 0, 2;
      die "empty mutant anchor\n" if $from eq "";
      die "no-op mutant edit: FROM and TO are identical [$from]\n" if $from eq $to;
      my $replacement = $noop ? $from : $to;
      my $count = $text =~ s/\Q$from\E/$replacement/g;
      die "expected one match for [$from], got ", $count || 0, "\n" unless $count == 1;
    }
    print $text or die "cannot write mutant: $!\n";
    close STDOUT or die "cannot close mutant: $!\n";
  ' "$repo/tools/affected-tests.sh" "$self_check" "${edits[@]}" >"$mutant" 2>"$err"; then
    rm -f -- "$mutant"
    report 1 "$label" "could not construct the scratch mutant: $(tr '\n' ' ' <"$err" | sed 's/ *$//')"
    return 1
  fi
  rc=0
  (cd "$run_cwd" && bash "$mutant" "$@") >"$out" 2>"$err" || rc=$?
  if ! rm -- "$mutant"; then
    report 1 "$label" 'could not remove the scratch mutant'
    return 1
  fi
  if [ "$self_check" = 1 ] && ! reader_completed "$noop_refusal" "${1:-}"; then
    report 1 "self-check: $label" "unusable no-op result, exit $rc; stderr: $(tail -n 3 "$err" | tr '\n' '|')"
    return 1
  fi
  pending_mutant=$label
}
report_mutant() { # RC LABEL [DETAIL]: 1 means the oracle rejected the result, 2 means it could not judge
  if [ "$2" != "$pending_mutant" ] || [ -z "$pending_mutant" ]; then
    report 1 "$2" 'no matching mutant run for this verdict'
    return
  fi
  pending_mutant=
  mutants_checked=$((mutants_checked + 1))
  if [ "$self_check" = 0 ] || [ "$1" = 2 ]; then
    report "$@"
  elif [ "$1" = 1 ]; then
    report 0 "self-check: $2 (no-op rejected)"
  else
    report 1 "self-check: $2" 'the control accepted a no-op mutant'
  fi
}
expect() { expect_aliases report "$@"; }
expect_mutant() { expect_aliases report_mutant "$@"; }
expect_aliases() { # REPORTER LABEL RC ALIAS... : the exact list, in any order, and the exit status
  local reporter=$1
  shift
  local label=$1 want_rc=$2
  shift 2
  printf '%s\n' "$@" | sed '/^$/d' | sort >"$TMP/want"
  # The printed order is ranked (link-only last); the 'link-only' leg pins it.
  sort "$out" >"$TMP/got"
  if ! alias_reader_completed; then
    "$reporter" 2 "$label" "exit $rc with the verdict trailer $verdict; stderr: $(tr '\n' '|' <"$err")"
    return
  fi
  if [ "$rc" = "$want_rc" ] && cmp -s "$TMP/want" "$TMP/got"; then
    "$reporter" 0 "$label"
  else
    "$reporter" 1 "$label" "exit $rc (want $want_rc); got [$(tr '\n' ' ' <"$out")] want [$(tr '\n' ' ' <"$TMP/want")]; stderr: $(tr '\n' '|' <"$err")"
  fi
}
control() { # [--stops REASON] LABEL FROM TO ARGS... -- WANT...: --stops, a cut whose mutant must refuse (exit 2, REASON)
  local stops=
  if [ "$1" = --stops ]; then stops=$2; shift 2; fi
  local label="negative control: $1" from=$2 to=$3
  shift 3
  local args=()
  while [ "$1" != -- ]; do args+=("$1"); shift; done
  shift
  # WANT is the shipping list: one stale here would pass a no-op mutant (gh-ocannl-2356).
  affected "${args[@]}"
  expect "$label (the shipping list)" 0 "$@"
  run_affected_mutant "$label" "$from" "$to" "${args[@]}" || return
  printf '%s\n' "$@" | sort >"$TMP/want"
  sort "$out" >"$TMP/got"
  # A mutant that stops before its verdict trailer (a cut that breaks the
  # reader) is no evidence of the reach it names.
  if [ -n "$stops" ]; then
    if [ "$rc" = 2 ] && grep -qF -- "$stops" "$err"; then report_mutant 0 "$label"
    else report_mutant 1 "$label" "want the mutant to refuse (exit 2) naming: $stops; exit $rc; stderr: $(tail -n 3 "$err" | tr '\n' '|')"; fi
  elif ! alias_reader_completed; then
    report_mutant 2 "$label" "the mutant did not run to its end: exit $rc, verdict trailer $verdict; stderr: $(tail -n 3 "$err" | tr '\n' '|')"
  elif [ "$rc" = 0 ] && cmp -s "$TMP/want" "$TMP/got"; then
    report_mutant 1 "$label" "the mutant printed the shipping list"
  else
    report_mutant 0 "$label"
  fi
}
# The stronger form, for a control over a revision-relative query: the shipping
# reader and the mutant both read the one fixture edit, and each must print its
# exact list, the two different. "Not the shipping list" alone passes a mutant
# that fails to run, or one whose list moved for a reason other than the rule
# it cuts (gh-ocannl-2356: three such controls passed a no-op mutant).
reach_control() { # LABEL FROM TO ARGS... -- SHIPPING... -- MUTANT...
  local label="negative control: $1" from=$2 to=$3
  shift 3
  local args=() ship=()
  while [ "$1" != -- ]; do args+=("$1"); shift; done
  shift
  while [ "$1" != -- ]; do ship+=("$1"); shift; done
  shift
  if [ "$(printf '%s\n' ${ship[@]+"${ship[@]}"} | sort)" = "$(printf '%s\n' "$@" | sort)" ]; then
    report 1 "$label" "the shipping and mutant lists it names are the same: it names no reach change"
    return
  fi
  affected "${args[@]}"
  expect "$label (the shipping list)" 0 ${ship[@]+"${ship[@]}"}
  run_affected_mutant "$label" "$from" "$to" "${args[@]}" || return
  expect_mutant "$label" 0 "$@"
}
reached_by_core='@t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen
  @t5/slow-usesh'
# Every alias whose action dune does not dump (no golden pair among its own
# targets): listed for any changed data file, with what needs one of them
# (runtest-needs_pkg, t4's gated): a broken needed alias breaks their build.
opaque_all='@t1/runtest-m_one @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind
  @t1/runtest-ta @t1/runtest-tb @t2/runtest-orphan @t2/runtest-needs_pkg @t2/runtest-pkg @t2/slow-gen @t3/runtest-py @t3/runtest-t_plain
  @t3/runtest-t_stub @t4/runtest-gated @t4/runtest-t_gate @t4/runtest-t_gate-pre @t4/sub/runtest-t_sub @t5/slow-usesh @t6/runtest-inc
  @t7/runtest-inc'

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
  expect 'an .mll reaches the stanza of the module its rule generates' 0 \
    @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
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
     grep -q '^affected: CROSS-CUTTING: 31 of the 31 per-test aliases rank first, so this change is cross-cutting: a full-suite run on a CPU-only box before the merge (`env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc runtest -j 4`, then `tools/owed-run.sh record <its run directory>`) owns the full list but its 2 slow- alias(es) (listed below), which no CI job runs: run those locally or fold them into `build @runtest <slow-alias>...` (recordable via `tools/owed-run.sh record`);' "$err" &&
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
    git_q checkout -q -- lib/helper.ml || exit 2
  else report 1 "$cross_label" "dune-project: exit $rc; $(tr '\n' '|' <"$err")"; fi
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
  git_q reset -q --hard HEAD~3 || exit 2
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
  git_q reset -q --hard HEAD~1 && rm -rf "${repo:?}/t9" || exit 2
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
      '      if (!@here) {
        unless (@gen) {' \
      '      if (!@here) {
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
     grep -q '^affected: CROSS-CUTTING: 16 of the 31 per-test aliases are listed, 6 of them link-only, so this change is cross-cutting by its list, though only 10 rank first: a full-suite run on a CPU-only box before the merge (`env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc runtest -j 4`, then `tools/owed-run.sh record <its run directory>`) owns the full list but its 2 slow- alias(es) (listed below), which no CI job runs: run those locally or fold them into `build @runtest <slow-alias>...` (recordable via `tools/owed-run.sh record`); locally run the tests that exercise the change, named in the PR body with that run -- the 10 that rank first (--referenced-only) are where to start -- and `dune build @check`$' "$err" &&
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
  git_q reset -q --hard HEAD~1 || exit 2
fi

if harness_leg 'comment-only library reach and merge plan'; then
  comment_fixture_start=$(git_q rev-parse HEAD) || exit 2
  mkdir -p "$repo/comment_ranked" "$repo/test/training" || exit 2
  for i in $(seq 1 32); do
    printf '(test (name uses_%s) (modules uses_%s) (libraries core))\n' "$i" "$i" >>"$repo/comment_ranked/dune"
    printf 'let () = ignore Core.H.used\n' >"$repo/comment_ranked/uses_$i.ml"
    : >"$repo/comment_ranked/uses_$i.expected"
  done
  printf 'let () = ignore Core.H.unused\n' >"$repo/comment_ranked/uses_32.ml"
  cat >>"$repo/comment_ranked/dune" <<'DUNE'
(rule (target scan_mli.actual) (deps %{project_root}/lib/helper.mli) (action (with-stdout-to %{target} (echo mli))))
(rule (alias runtest-scan_mli) (action (diff scan_mli.expected scan_mli.actual)))
DUNE
  : >"$repo/comment_ranked/scan_mli.expected"
  cat >"$repo/test/training/dune" <<'DUNE'
(rule (target fixture.actual) (action (with-stdout-to %{target} (run %{exe:../../t2/gen.exe} train))))
(rule (alias train-fixture) (action (diff fixture.expected fixture.actual)))
DUNE
  : >"$repo/test/training/fixture.expected"
  cp "$HERE/merge-build-check.sh" "$HERE/merge-build-check-linux-scripts.pl" \
    "$HERE/merge-build-check-cache-key.pl" "$HERE/merge-build-check-cache-io.pl" \
    "$HERE/owed-run.sh" "$repo/tools/" || exit 2
  # Use real Dune with an empty shell harness manifest.
  printf 'exit 0\n' >"$repo/tools/test-harnesses.sh"
  comment_ignore=.git
  comment_ignore+=ignore
  printf '/_build/\n' >>"$repo/$comment_ignore"
  printf 'val used : int\nval unused : int\n' >"$repo/lib/helper.mli"
  git_q add "$comment_ignore" comment_ranked test/training tools lib/helper.mli &&
    git_q commit -qm comment-base || exit 2
  comment_base=$(git_q rev-parse HEAD) || exit 2
  printf '\n(* A note, "quoted". *)\n' >>"$repo/lib/helper.ml"
  printf '(** Interface note. *)\n' >>"$repo/lib/helper.mli"
  printf 'Edited Markdown.\n' >"$repo/docs/notes.md"
  git_q commit -qam comment-head || exit 2
  comment_head=$(git_q rev-parse HEAD) || exit 2
  comment_alias=@comment_ranked/runtest-uses_1
  comment_train=@test/training/train-fixture
  comment_reason='library edits change only comments or blank lines. Compile and scans cover link-only reach.'

  affected "$comment_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF "affected: link-only: $comment_alias" "$err" &&
     grep -qxF "affected: link-only: $comment_train" "$err" &&
     grep -qxF "$comment_alias" "$out" && grep -qxF "$comment_train" "$out"; then
    report 0 'a comment-only library diff with Markdown keeps its wide diagnostic list and has verdict ok'
  else report 1 'a comment-only library diff with Markdown keeps its wide diagnostic list and has verdict ok' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$comment_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF '@t2/runtest-scan' "$out" &&
     ! grep -qxF "$comment_alias" "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'prepush keeps the scan and drops link-only tests and training'
  else report 1 'prepush keeps the scan and drops link-only tests and training' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  comment_records=$TMP/comment-owed.git
  git init -q --bare "$comment_records" || exit 2
  comment_plan() {
    rc=0
    (cd "$repo" && OCANNL_TOOL_OWED_RUN_URL="$comment_records" \
      OCANNL_TOOL_MERGE_BUILD_REACH_CACHE="$TMP/comment-reach" \
      bash tools/merge-build-check.sh --plan --base "$comment_base") >"$out" 2>"$err" || rc=$?
  }
  for comment_query in cold cached; do
    comment_plan
    comment_plan_label="the $comment_query merge plan prints the comment-only reason and owes no run"
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$out" &&
       grep -qxF "merge-build-check: tests tier: comment-only reason: $comment_reason" "$out" &&
       { [ "$comment_query" = cold ] || grep -qxF 'merge-build-check: tests plan: reused cached reach' "$out"; }; then
      report 0 "$comment_plan_label"
    else report 1 "$comment_plan_label" "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi
  done

  # The unchanged definition disappears through two added delimiters. The other
  # edits still match the allowlist, so only the delimiter reading can keep this wide.
  printf '(*\nlet used = 1\n*)\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected --referenced-only "$comment_base"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF "$comment_alias" "$out" && ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'commenting out an unchanged definition keeps the first tier cross-cutting'
  else report 1 'commenting out an unchanged definition keeps the first tier cross-cutting' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q checkout -q -- lib/helper.ml || exit 2
  printf 'let quoted = {%%fixture_payload|before\nafter|}\n' >>"$repo/lib/helper.ml"
  git_q commit -qam quoted-base || exit 2
  printf 'let used = 1\nlet unused = 2\n\n(* A note, "quoted". *)\nlet quoted = {%%fixture_payload|before\n\nafter|}\n' >"$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'a blank line added inside a quoted extension keeps ordinary cross-cutting reach'
  else report 1 'a blank line added inside a quoted extension keeps ordinary cross-cutting reach' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q reset -q --hard "$comment_head" || exit 2
  cat >"$repo/lib/helper.ml" <<'ML'
(* Example item: {%%fixture.item|*)
|} Before the quoted extension. *)
let used = ignore {%fixture.payload tag|a bare |} and a literal (*
let unused = 0
*) close neither the extension nor an OCaml comment|tag}; 1
let unused = 2
let example = "{ABC|"
ML
  git_q commit -qam tagged-quoted-base || exit 2
  perl -pi -e 's/^\*\) close/\n*) close/' "$repo/lib/helper.ml"
  affected --referenced-only HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF "$comment_alias" "$out" && ! grep -qxF '@comment_ranked/runtest-uses_32' "$out" &&
     ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'a blank payload line after a literal let in a tagged extension reaches its named definition'
  else report 1 'a blank payload line after a literal let in a tagged extension reaches its named definition' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q checkout -q -- lib/helper.ml || exit 2
  perl -pi -e 's/Before the quoted extension/Near the quoted extension/' "$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF "affected: link-only: $comment_alias" "$err"; then
    report 0 'a comment beside a quoted extension keeps the compile-and-scans fallback'
  else report 1 'a comment beside a quoted extension keeps the compile-and-scans fallback' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  quote_uncertainty() { # LABEL ASSIGNMENT
    local label=$1 mutant_label="negative control: $1"
    git_q commit -qam uncertain-quote || exit 2
    perl -pi -e 's/\bbefore\b/after/' "$repo/lib/helper.ml"
    affected HEAD
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
       grep -qxF "$comment_alias" "$out" && ! grep -q '^affected: comment-only reason:' "$err"; then
      report 0 "$label"
    else report 1 "$label" "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi
    if run_affected_mutant "$mutant_label" "$2" '' HEAD; then
      if ! alias_reader_completed; then
        report_mutant 2 "$mutant_label" "exit $rc, trailer $verdict; $(head -n 4 "$err")"
      elif [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
           grep -qxF "affected: comment-only reason: $comment_reason" "$err"; then
        report_mutant 0 "$mutant_label"
      else report_mutant 1 "$mutant_label" "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi
    fi
    git_q reset -q --hard "$comment_head" || exit 2
  }

  git_q reset -q --hard "$comment_head" || exit 2
  cat >>"$repo/lib/helper.ml" <<'ML'
let quoted = {é|(*
before
*)|é}
ML
  quote_uncertainty 'a payload edit under a non-ASCII opener keeps ordinary reach' '        $lex->{uncertain} = 1;'

  # The marker already treats the unterminated payload as code. A nearby edit
  # outside the span isolates the missing-closer guard.
  cat >>"$repo/lib/helper.ml" <<'ML'
(* before *)
let quoted = {%fixture.payload|unfinished
ML
  quote_uncertainty 'a comment edit beside a missing quote closer keeps ordinary reach' '          $lex->{uncertain} = 1 if $lex;'

  cat >>"$repo/lib/helper.ml" <<'ML'
let render' c s = String.make 1 c ^ s
let quoted = render' '"' "(*
before
*)"
ML
  git_q commit -qam apostrophe-base || exit 2
  perl -pi -e 's/^before$/after/' "$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'a primed identifier before a character literal still leaves the string payload as code'
  else report 1 'a primed identifier before a character literal still leaves the string payload as code' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q reset -q --hard "$comment_head" &&
    git_q config --local core.autocrlf true || exit 2
  perl -pi -e 'binmode ARGVOUT; s/A note/A revised note/; s/\r?\n/\r\n/' "$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF "affected: link-only: $comment_alias" "$err"; then
    report 0 'a comment change in a CRLF worktree matches the LF Git patch'
  else report 1 'a comment change in a CRLF worktree matches the LF Git patch' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi
  git_q config --local --unset core.autocrlf || exit 2

  # Mixed changes (gh-ocannl-2733): each comment-only library module excludes its
  # own link-only reach and train- attribution whatever else changed, while
  # other changed paths and data reads keep their ordinary reach.
  # 1. t2849 shape: comment-only library .mli + non-module, non-.md config file + Markdown.
  git_q reset -q --hard "$comment_base" || exit 2
  printf '(** Mixed-change interface note. *)\n' >>"$repo/lib/helper.mli"
  printf 'mixed_config = true\n' >>"$repo/cfg/base.cfg"
  printf 'Edited Markdown beside config.\n' >"$repo/docs/notes.md"
  git_q commit -qam mixed-comment-config || exit 2
  affected "$comment_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF '@comment_ranked/runtest-scan_mli' "$out" &&
     grep -qxF '@t3/runtest-cfgread' "$out" &&
     grep -qxF "affected: link-only: $comment_alias" "$err" &&
     grep -qxF "affected: link-only: $comment_train" "$err"; then
    report 0 'a comment-only library .mli beside a non-Markdown config file is not cross-cutting'
  else report 1 'a comment-only library .mli beside a non-Markdown config file is not cross-cutting' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$comment_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF '@t3/runtest-cfgread' "$out" &&
     grep -qxF '@comment_ranked/runtest-scan_mli' "$out" &&
     grep -qxF '@t2/runtest-scan' "$out" &&
     ! grep -qxF "$comment_alias" "$out" &&
     ! grep -qxF "$comment_train" "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'prepush for a mixed comment-only .mli + config keeps config/scan reach and drops train-'
  else report 1 'prepush for a mixed comment-only .mli + config keeps config/scan reach and drops train-' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  comment_plan
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$out" &&
     grep -qxF "merge-build-check: tests tier: comment-only reason: $comment_reason" "$out"; then
    report 0 'the merge plan for a mixed comment-only .mli + config owes no run or train-'
  else report 1 'the merge plan for a mixed comment-only .mli + config owes no run or train-' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  # Negative control for t2849 shape: adding one code line to lib/helper.mli restores
  # cross-cutting reach and train- attribution.
  printf 'val extra : int\n' >>"$repo/lib/helper.mli"
  git_q commit -qam mixed-code-config || exit 2
  affected "$comment_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     ! grep -q '^affected: comment-only reason:' "$err" &&
     grep -q '^affected: CROSS-CUTTING reason: lib/helper\.mli (' "$err"; then
    report 0 'negative control: one code line in the mixed .mli restores cross-cutting reach'
  else report 1 'negative control: one code line in the mixed .mli restores cross-cutting reach' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$comment_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && grep -qxF "test-run: prepush: train: $comment_train" "$err"; then
    report 0 'negative control: one code line in the mixed .mli refuses prepush and attributes train-'
  else report 1 'negative control: one code line in the mixed .mli refuses prepush and attributes train-' "exit $rc; $(tail -n 6 "$err")"; fi

  comment_plan
  if [ "$rc" = 0 ] && grep -q '^ship-pr-merge-plan: unadmitted .*runtest' "$out" &&
     grep -q "ship-pr-merge-plan: unadmitted .*$comment_train" "$out"; then
    report 0 'negative control: one code line in the mixed .mli owes runtest and train- in merge plan'
  else report 1 'negative control: one code line in the mixed .mli owes runtest and train- in merge plan' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  # 2. Mixed library change: comment-only edit in wide library (core) plus a real code
  # edit in a separate narrow library (leaf) keeps leaf's direct (-open Leaf on t_leaf)
  # and genuine link-only (ta, tb) reach while excluding core's comment-only link-only
  # reach and train-.
  git_q reset -q --hard "$comment_base" || exit 2
  printf 'let a = 1\nlet b = 2\n' >"$repo/lib/leaf.ml"
  printf 'let () = ()\n' >"$repo/t1/ta.ml"
  printf 'let () = ()\n' >"$repo/t1/tb.ml"
  git_q commit -qam mixed-two-libs-base || exit 2
  two_libs_base=$(git_q rev-parse HEAD) || exit 2
  printf '(** Wide library comment-only edit. *)\n' >>"$repo/lib/helper.mli"
  printf 'let a = 10\nlet b = 2\n' >"$repo/lib/leaf.ml"
  git_q commit -qam mixed-two-libs-head || exit 2
  mixed_two_reason='comment-only library edit(s) (lib/helper.mli) add no link-only reach. Compile and scans cover their link-only reach.'
  affected "$two_libs_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $mixed_two_reason" "$err" &&
     grep -qxF 'affected: link-only: @t1/runtest-ta' "$err" &&
     grep -qxF 'affected: link-only: @t1/runtest-tb' "$err" &&
     grep -qxF '@t1/runtest-t_leaf' "$out" &&
     grep -qxF '@t1/runtest-ta' "$out" &&
     grep -qxF '@t1/runtest-tb' "$out"; then
    report 0 'a comment-only wide library beside a narrow library code edit is not cross-cutting'
  else report 1 'a comment-only wide library beside a narrow library code edit is not cross-cutting' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  affected --referenced-only "$two_libs_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF '@t1/runtest-t_leaf' "$out" &&
     ! grep -qxF '@t1/runtest-ta' "$out" &&
     ! grep -qxF '@t1/runtest-tb' "$out"; then
    report 0 '--referenced-only ranks t_leaf first-tier while leaving ta and tb link-only'
  else report 1 '--referenced-only ranks t_leaf first-tier while leaving ta and tb link-only' "exit $rc, trailer $verdict; $(cat "$out")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$two_libs_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF '@t1/runtest-t_leaf' "$out" &&
     grep -qxF '@t1/runtest-ta' "$out" &&
     grep -qxF '@t1/runtest-tb' "$out" &&
     ! grep -qxF "$comment_alias" "$out" &&
     ! grep -qxF "$comment_train" "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'prepush keeps the narrow library direct and link-only tests and drops the comment-only wide library reach'
  else report 1 'prepush keeps the narrow library direct and link-only tests and drops the comment-only wide library reach' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  # 3. Same-library mixed change: comment-only lib/core.ml (sorts first) beside a real
  # code edit in lib/helper.ml still stays cross-cutting and blames lib/helper.ml.
  git_q reset -q --hard "$comment_base" || exit 2
  printf '\n(* Same-library comment-only edit. *)\n' >>"$repo/lib/core.ml"
  printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
  affected "$comment_base"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     ! grep -q '^affected: comment-only reason:' "$err" &&
     grep -q '^affected: CROSS-CUTTING reason: lib/helper\.ml (' "$err"; then
    report 0 'a comment-only sibling in the same library does not mask or take blame for a real code edit'
  else report 1 'a comment-only sibling in the same library does not mask or take blame for a real code edit' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  # 4. An owner whose own code is not all known (-open Leaf on t1/t_leaf) still drops
  # into comment-only link-only reach when its linked library only changed comments.
  git_q reset -q --hard "$comment_base" || exit 2
  printf '\n(* Leaf comment-only edit. *)\n' >>"$repo/lib/leaf.ml"
  affected "$comment_base" --why @t1/runtest-t_leaf
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF 'affected: link-only: @t1/runtest-t_leaf' "$err" &&
     grep -qF 'affected: why @t1/runtest-t_leaf: LINK-ONLY: printed last' "$err"; then
    report 0 'an unknown-code owner (-open) stays link-only for a comment-only edit to its library'
  else report 1 'an unknown-code owner (-open) stays link-only for a comment-only edit to its library' "exit $rc, trailer $verdict; $(tail -n 8 "$err")"; fi

  git_q reset -q --hard "$comment_fixture_start" || exit 2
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
  git_q reset -q --hard HEAD~1 || exit 2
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
# 'helper definitions' and 'explain' legs; each removes it with `git_q reset -q --hard HEAD~1`).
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
    if run_affected_mutant "$label" "$2" "$3" --referenced-only --files lib/helper.ml; then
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
ML
  git_q commit -qm quoted-helper -- t8/hlp.ml || exit 2
  perl -pi -e 's/^let used = 1$/let used = 3/' "$repo/lib/helper.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@t8/runtest-t_hplain' "$out"; then
    report 0 'a payload line resembling a binding leaves the subsequent reference in the named helper definition'
  else report 1 'a payload line resembling a binding leaves the subsequent reference in the named helper definition' \
    "exit $rc; $(grep -F 't_hplain' "$err")"; fi
  git_q reset -q --hard HEAD~1 || exit 2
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
  git_q reset -q --hard HEAD~1 && rm -rf "${repo:?}/t8" || exit 2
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
  git_q checkout -q -- lib/helper.ml && git_q reset -q --hard HEAD~1 && rm -rf "${repo:?}/t8" || exit 2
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

# A dune whose answer has a form the reader does not accept stops the run: the
# reader is an allowlist, so an unknown line is never read as "no aliases".
mkdir -p "$TMP/shim" || exit 2
REAL_DUNE=$(command -v dune)
cat >"$TMP/shim/dune" <<SHIM
#!/usr/bin/env bash
"$REAL_DUNE" "\$@"
rc=\$?
if [ "\${1:-}" = show ] && [ "\${2:-}" = "\${SHIM_EXTRA_FOR:-}" ]; then echo 'Warning: something new' >&2; fi
# Mid-run, what a run starting now would find: the worktree lock's state.
if [ "\${1:-}" = show ] && [ -n "\${SHIM_LOCK_PROBE:-}" ]; then "$repo/tools/test-run.sh" lock-status >>"\$SHIM_LOCK_PROBE" 2>&1; fi
exit \$rc
SHIM
chmod +x "$TMP/shim/dune"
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

if harness_leg 'runner entry'; then
  rc=0
  (cd "$TMP" && "$repo/tools/test-run.sh" affected --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'tools/test-run.sh affected runs the helper at the repository root' 0 $reached_by_core
  mkdir -p "$TMP/decoy/tools" || exit 2
  rc=0
  (cd "$repo" && CDPATH="$TMP/decoy" tools/test-run.sh affected --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'tools/test-run.sh affected, run by a relative path, ignores CDPATH' 0 $reached_by_core
  rc=0
  (cd "$TMP" && SHIM_LOCK_PROBE=$TMP/lock-probe PATH="$TMP/shim:$PATH" "$repo/tools/test-run.sh" affected --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && [ "$(sort -u "$TMP/lock-probe")" = held ]; then
    report 0 'the worktree lock is held while affected'"'"'s dune runs, so a run starting then refuses'
  else report 1 'the worktree lock is held while affected'"'"'s dune runs, so a run starting then refuses' "exit $rc; probe: $(cat "$TMP/lock-probe" 2>&1)"; fi
  lock=$("$repo/tools/test-run.sh" paths lock) || exit 2
  mkdir -p "$(dirname "$lock")" || exit 2
  # Hold the worktree's run lock as a run would, until the release fifo is
  # written. The holder answers on the ready fifo once it holds the lock (or
  # failed to), and the read blocks until it does: no timed polling.
  mkfifo "$TMP/release" "$TMP/ready" || exit 2
  perl -e 'use Fcntl ":flock";
    my $fh; my $ok = open($fh, ">>", $ARGV[0]) && flock($fh, LOCK_EX);
    open my $ready, ">", $ARGV[1] or exit 1; print $ready ($ok ? "held\n" : "failed\n"); close $ready;
    exit 1 unless $ok;
    open my $r, "<", $ARGV[2]; <$r>;' "$lock" "$TMP/ready" "$TMP/release" &
  holder=$!
  state=
  read -r state <"$TMP/ready" || state=
  rc=0
  if [ "$state" = held ]; then
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
    echo >"$TMP/release"
  else
    rc=holder-$state
  fi
  wait "$holder"
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -q "a run or query holds this worktree's lock" "$err"; then
    report 0 'tools/test-run.sh affected refuses while a run holds the worktree'
  else report 1 'tools/test-run.sh affected refuses while a run holds the worktree' "exit $rc; $(cat "$out" "$err")"; fi
fi

# Negative controls: each mutant drops one source of reach, and the leg that
# pins it must see the list change. Without them a leg could pass on a
# fixture too small to exercise the path it names.
if harness_leg 'named let extension'; then
  # t_core calls the edited function. The executable behind gen-v1 and its
  # variants also links Helper, but calls only the unchanged neighbour. Both
  # name Helper through Core's re-export, which the git-forms leg's trunk
  # commit replaces (gh-ocannl-2356), so this leg writes it itself.
  printf 'module H = Helper\n' >"$repo/lib/core.ml"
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
    'return [$1] if code_of($l) =~ $named_let' "$old_hunk_head" --referenced-only HEAD -- \
    "${local_readers[@]}" -- "${local_readers[@]}" @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen
  # A comment between the first name and the comma must not hide the pattern:
  # the edit supplies `unused` too, so the whole module counts.
  printf 'let%%track6_sexp used (* the pair *), unused =\n  ((fun n -> n + 1), 2)\n' >"$repo/lib/helper.ml"
  git_q commit -qam named-let-extension-pattern || exit 2
  sed 's/, 2)/, 3)/' "$repo/lib/helper.ml" >"$TMP/edited-helper.ml"
  cp "$TMP/edited-helper.ml" "$repo/lib/helper.ml"
  reach_control 'a commented let extension pattern counts the whole module' \
    'code_of($l) =~ $named_let' '$l =~ $named_let' --referenced-only HEAD -- \
    "${local_readers[@]}" @t2/runtest-gen-v1 @t2/runtest-scenario_x @t2/slow-gen -- "${local_readers[@]}"
  git_q reset -q --hard HEAD~2 || exit 2
fi

if harness_leg 'negative controls'; then
  # shellcheck disable=SC2086
  control 'a rule'"'"'s glob over sources is what lists the scan' \
    'push @g, [$gd, predicate(field($spec, "predicate"))];' '' \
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
    --files lib/lx.mll -- @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  # shellcheck disable=SC2086
  control 'an opaque action is what lists the aliases for a changed config' \
    'my $blind = $unknown_touched || $opaque_listed;' 'my $blind = $unknown_touched;' \
    --files t3/plain.cfg -- $opaque_all
  control 'a stub archive is what carries a C stub to its library' \
    '$obj_libs{$o}{$_} = 1 for @libs' '1' \
    --files lib/stubbed_c.c -- @t3/runtest-t_stub
  control 'following generated inputs is what reaches a copied file' \
    '$v{$rel} = 1 if !-e $rel' '$v{$rel} = 1 if 0 && !-e $rel' \
    --files cfg/base.cfg -- @t3/runtest-cfgread $opaque_all
  control 'reading the files a changed dune file makes is what reaches a consumer elsewhere' \
    '$n_made++ unless $read_by{$p}{$a->{name}}++;' '' \
    --files t1/dune -- @t1/runtest-m_one @t1/runtest-t_core @t1/runtest-t_leaf @t1/runtest-t_mid @t1/runtest-t_mid-blind @t1/runtest-ta @t1/runtest-tb @t3/runtest-uses
  # shellcheck disable=SC2086
  control 'a generator run by a stub object'"'"'s inputs is what reaches the executable linking it' \
    'for my $w (obj_owners($o)) { push @{$st[$w]{to}}, keys %{$runs{$o}}; push @{$st[$w]{gen_to}}, keys %{$runs{$o}} }' '' \
    --files lib/helper.ml -- $reached_by_core
  control 'UNIT_ targets are what tie an alias to the executable making them' \
    'my @near = grep { $_ !~ $artifact && index($_, "${unit}_") == 0 } @{$targets->{$d} // []};' 'my @near;' \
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
  # Both rankings read the fixture's re-export of Helper from Core, which the
  # git-forms leg's trunk commit replaces: without it, gen-v1 is link-only for
  # either reader and the re-export control proves nothing (gh-ocannl-2356).
  printf 'module H = Helper\n' >"$repo/lib/core.ml"
  # shellcheck disable=SC2086
  control 'the ranking is what leaves a link-only alias off --referenced-only' \
    'return 0 unless $rank_links;' 'return 0;' \
    --referenced-only --files lib/helper.ml -- @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  control 'a re-export is what ranks a test naming only the re-exported name' \
    '$as{$_}{$as_name}{$x} = 1 for grep { $_ ne $as_name } @names;' '1;' \
    --referenced-only --files lib/helper.ml -- @t1/runtest-t_core @t2/runtest-gen-v1 @t2/runtest-needs_pkg @t2/runtest-orphan @t2/runtest-pkg @t2/runtest-scan @t2/runtest-scenario_x @t2/slow-gen @t5/slow-usesh
  git_q checkout -q -- lib/core.ml || exit 2
  # shellcheck disable=SC2086
  control 'a rule-made target beside a golden is what makes a golden pair' \
    'grep { !/\.expected$/ && !-e in_dir($d, $_) } @mine, @near' '1' \
    --files cfg/extra.py -- $opaque_all
  # shellcheck disable=SC2086
  control --stops 'library fx.offb (opt) uses project library offa, which dune does not describe' \
    'skipping an off-build stanza'"'"'s unresolved edge is what lets the run finish' \
    'elsif ($st[$i]{undescribed}) {' 'elsif (0) {' \
    --files lib/helper.ml -- $reached_by_core
  control 'an executable target is what finds a test stanza naming no library' \
    'push @st, { kind => "tests", dir => $d, names => [$x]' 'next; push @st, { kind => "tests", dir => $d, names => [$x]' \
    --files t3/t_plain.ml -- @t3/runtest-t_plain
fi

# The harness legs (gh-ocannl-1900): what a change reaches among the shell
# harnesses, read from their own text and header declarations, never from
# dune. A dune-free fixture of its own: a manifest, three harnesses, the
# scripts they name and load, and the data one declares. Every run there has a
# `dune` on PATH that records being called, so `--harnesses` is shown to ask
# dune nothing.
hrepo=$TMP/hproj
mkdir -p "$hrepo/tools/pkg" "$hrepo/data" "$hrepo/a/one" "$hrepo/dir" "$TMP/nodune" || exit 2
cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$hrepo/tools/" || exit 2
printf '#!/bin/sh\n: >"%s/dune-called"\nexit 97\n' "$TMP" >"$TMP/nodune/dune" && chmod +x "$TMP/nodune/dune" || exit 2
cat >"$hrepo/tools/test-harnesses.sh" <<'STUB'
#!/usr/bin/env bash
[ "$*" = --list ] || exit 2
printf '%s\n' tools/test-a.sh tools/test-b.sh tools/test-c.sh
STUB
cat >"$hrepo/tools/test-a.sh" <<'H'
#!/usr/bin/env bash
# Harness a: drives sub.sh.
"$(dirname "$0")/sub.sh" run
H
cat >"$hrepo/tools/sub.sh" <<'H'
#!/usr/bin/env bash
. "$(dirname "$0")/lib.sh"
# shellcheck source=dyn.sh
. "$DYN"
true || source tools/late.sh
tools/other.sh
H
cat >"$hrepo/tools/test-b.sh" <<'H'
#!/usr/bin/env bash
# Harness b. tools/sub.sh is named only in this comment.
my-sub.sh; x_sub.sh.bak
python3 tools/drive.py
./gen.exe
H
cat >"$hrepo/tools/drive.py" <<'H'
import helper
from pkg import mod
from . import sib
H
# Its declarations are printed, not written out here: a line of this file led
# by the marker would be a declaration of this harness, out of its header.
mark='# affected-reads:'
printf '%s\n' '#!/usr/bin/env bash' '# Harness c.' "$mark data/*.tbl --only '^(1|3):'" "$mark data/two.tbl --only '^5 two:'" \
  "$mark data/all.cfg" 'cat data/three.tbl' '. tools/clib.sh' >"$hrepo/tools/test-c.sh" || exit 2
for f in tools/lib.sh tools/dyn.sh tools/late.sh tools/other.sh tools/clib.sh tools/helper.py tools/pkg/mod.py \
  tools/sib.py tools/gen.ml data/one.tbl data/two.tbl data/three.tbl data/all.cfg data/x.txt a/one/b.py x.py dir/x.txt; do : >"$hrepo/$f"; done
git -C "$hrepo" -c user.name=t -c user.email=t@t -c commit.gpgsign=false init -q && mutant_ignored "$hrepo" &&
  git -C "$hrepo" add -A && git -C "$hrepo" -c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -qm fixture ||
  exit 2
cp "$hrepo/tools/test-c.sh" "$TMP/test-c.sh.orig" || exit 2
haffected() { # ARGS... -> $out, $err, $rc, run in the fixture with the recording dune first on PATH
  rc=0
  rm -f "$TMP/dune-called"
  (cd "$TMP" && PATH=$TMP/nodune:$PATH "$hrepo/tools/affected-tests.sh" "$@") >"$out" 2>"$err" || rc=$?
}
hexpect() { # LABEL RC LINE...: the exact stdout, in order, the exit status, and dune not called
  local label=$1 want_rc=$2
  shift 2
  if [ $# -gt 0 ]; then printf '%s\n' "$@" >"$TMP/want"; else : >"$TMP/want"; fi
  if [ "$rc" = "$want_rc" ] && cmp -s "$TMP/want" "$out" && [ ! -e "$TMP/dune-called" ]; then
    report 0 "$label"
  else
    report 1 "$label" "exit $rc (want $want_rc)$([ -e "$TMP/dune-called" ] && echo ', dune called'); got [$(tr '\n' '|' <"$out")] want [$(tr '\n' '|' <"$TMP/want")]; stderr: $(tr '\n' '|' <"$err")"
  fi
}
herr() { # LABEL FIXED-TEXT: stderr carries it
  if grep -qF -- "$2" "$err"; then report 0 "$1"
  else report 1 "$1" "no stderr line carries '$2': $(tr '\n' '|' <"$err")"; fi
}
hc_restore() { cp "$TMP/test-c.sh.orig" "$hrepo/tools/test-c.sh"; }

if harness_leg 'harness names and loads'; then
  haffected --harnesses --files tools/sub.sh
  hexpect 'a script a harness names reaches it whole, not one naming it in a comment or in a longer name' 0 tools/test-a.sh
  herr 'and says why' 'tools/sub.sh: read by 1 harness(es): tools/test-a.sh (every leg: it names tools/sub.sh)'
  # No alias list is printed, so no verdict on one (gh-ocannl-1921).
  if [ "$rc" = 0 ] && ! grep -q 'verdict=' "$err"; then report 0 '--harnesses prints no verdict trailer'
  else report 1 '--harnesses prints no verdict trailer' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  haffected --harnesses --files tools/test-a.sh
  hexpect 'a harness reaches itself' 0 tools/test-a.sh
  haffected --harnesses --files tools/lib.sh
  hexpect 'what a named script sources is reached' 0 tools/test-a.sh
  herr 'through it' 'tools/test-a.sh (every leg: it names tools/sub.sh, which loads tools/lib.sh)'
  haffected --harnesses --files tools/dyn.sh
  hexpect 'a shellcheck source directive loads its script' 0 tools/test-a.sh
  haffected --harnesses --files tools/late.sh
  hexpect 'a source command after an operator loads its script' 0 tools/test-a.sh
  haffected --harnesses --files tools/other.sh
  hexpect 'what a named script only names is not followed' 0
  herr 'and a script no harness reaches is named' 'tools/other.sh: no harness reads it'
  for f in tools/helper.py tools/pkg/mod.py tools/sib.py; do
    haffected --harnesses --files "$f"
    hexpect "a Python import loads $f" 0 tools/test-b.sh
  done
  haffected --harnesses --files tools/gen.ml
  hexpect 'an X.exe names its X.ml' 0 tools/test-b.sh
  haffected --harnesses --files tools/sub.sh tools/helper.py
  hexpect 'several harnesses, sorted' 0 tools/test-a.sh tools/test-b.sh
  haffected --harnesses --files data/x.txt
  hexpect 'a file no harness names reaches none' 0
fi

if harness_leg 'harness declarations'; then
  haffected --harnesses --files data/one.tbl
  hexpect 'a declared path its harness does not name reaches the declared legs' 0 "tools/test-c.sh --only '^(1|3):'"
  herr 'and says which line' "tools/test-c.sh (legs '^(1|3):': its affected-reads line 3)"
  haffected --harnesses --files data/two.tbl
  hexpect 'two declarations matching one path select both, a blank inside a selector kept' 0 "tools/test-c.sh --only '(^(1|3):)|(^5 two:)'"
  haffected --harnesses --files data/one.tbl data/two.tbl
  hexpect 'two paths selecting different legs select both' 0 "tools/test-c.sh --only '(^(1|3):)|(^5 two:)'"
  haffected --harnesses --files data/three.tbl
  hexpect 'a declaration never narrows what its harness code names' 0 tools/test-c.sh
  herr 'which the text reaches' 'tools/test-c.sh (every leg: it names data/three.tbl)'
  haffected --harnesses --files data/one.tbl data/all.cfg
  hexpect 'a declaration without --only selects every leg' 0 tools/test-c.sh
  haffected --harnesses --files data/one.tbl tools/clib.sh
  hexpect 'a path its program reaches selects every leg' 0 tools/test-c.sh
  printf 'x\n' >>"$hrepo/data/one.tbl"
  haffected --harnesses HEAD
  hexpect 'the git forms read the same changed paths' 0 "tools/test-c.sh --only '^(1|3):'"
  git -C "$hrepo" checkout -q -- data/one.tbl
fi

if harness_leg 'harness refusals'; then
  tab=$'\t'
  for bad in "# affected-reads:  data/x.txt" "# affected-reads: data/x.txt --only \"^1:\"" "#affected-reads: data/x.txt" \
    "# affected-reads: ../data/x.txt" "# affected-reads: --only '^1:'" "# affected-reads: data/x.txt --only '^1:${tab}x'" \
    "# affected-reads: a/**/b.py" "# affected-reads: **.py" "# affected-reads: dir/**"; do
    { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "$bad"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
    haffected --harnesses --files data/x.txt a/one/b.py x.py dir/x.txt
    hexpect "a malformed declaration stops the run: $bad" 2
    case "$bad" in
      *'**'*)
        herr "naming its line: $bad" 'tools/test-c.sh:3:'
        herr "naming the refused pattern: $bad" 'contains unsupported `**`'
        herr "naming the supported patterns: $bad" 'use `*` within one segment and an explicit list of directories for depth'
        ;;
    esac
  done
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/*.txt"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files data/x.txt
  hexpect 'a single star within one segment stays accepted' 0 tools/test-c.sh
  { cat "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/x.txt"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files data/x.txt
  hexpect 'a declaration after the header stops the run' 2
  herr 'saying so' 'tools/test-c.sh:8: an affected-reads declaration outside the header'
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/x.txt --only '(('"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files tools/other.sh
  hexpect 'an ERE bash refuses stops the run, whatever changed' 2
  herr 'naming it' "tools/test-c.sh:3: --only '((' is not an extended regular expression bash accepts"
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/*.none --only '^1:'"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files data/x.txt
  hexpect 'a glob matching no file is no refusal' 0
  herr 'but a warning' 'affected: warning: tools/test-c.sh:3: data/*.none matches no file here'
  hc_restore
  for opts in '--referenced-only' '--why all' '--harnesses=1'; do
    # shellcheck disable=SC2086
    haffected --harnesses $opts --files data/x.txt
    hexpect "--harnesses refuses $opts" 2
  done
  mv "$hrepo/tools/test-harnesses.sh" "$TMP/test-harnesses.sh.aside" || exit 2
  haffected --harnesses --files data/x.txt
  hexpect '--harnesses with no manifest stops the run' 2
  mv "$TMP/test-harnesses.sh.aside" "$hrepo/tools/test-harnesses.sh" || exit 2
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" tools/test-a.sh tools/test-gone.sh\n' >"$hrepo/tools/test-harnesses.sh.new" &&
    cp "$hrepo/tools/test-harnesses.sh" "$TMP/test-harnesses.sh.orig" && mv "$hrepo/tools/test-harnesses.sh.new" "$hrepo/tools/test-harnesses.sh" ||
    exit 2
  haffected --harnesses --files data/x.txt
  hexpect 'a manifest naming a missing harness stops the run' 2
  cp "$TMP/test-harnesses.sh.orig" "$hrepo/tools/test-harnesses.sh" || exit 2
fi

hcontrol() { # LABEL FROM TO ARGS... -- WANT...: the mutant runs to completion and changes the list
  local label="negative control: $1" from=$2 to=$3 repo=$hrepo
  shift 3
  local args=()
  while [ "$1" != -- ]; do args+=("$1"); shift; done
  shift
  haffected "${args[@]}"
  hexpect "$label (the shipping list)" 0 "$@"
  if ! harness_reader_completed "${args[0]}"; then
    report 1 "$label (the shipping reader)" "the reader did not complete the query; exit $rc; $(tail -n 3 "$err" | tr '\n' '|')"
    return
  fi
  rm -f "$TMP/dune-called"
  PATH=$TMP/nodune:$PATH run_affected_mutant "$label" "$from" "$to" "${args[@]}" || return
  if ! harness_reader_completed "${args[0]}"; then
    report_mutant 2 "$label" "the mutant did not complete the query; exit $rc; $(tail -n 3 "$err" | tr '\n' '|')"
  elif cmp -s "$TMP/want" "$out"; then
    report_mutant 1 "$label" 'the mutant printed the shipping list'
  else
    report_mutant 0 "$label"
  fi
}
# A basename with several owners (gh-ocannl-2342): three twins, harness c
# naming them in one form at a time, each twin asked alone.
twins=(tools/twin.py data/twin.py a/one/twin.py)
twin_text() { printf '%s\n' '#!/usr/bin/env bash' "$@" >"$hrepo/tools/test-c.sh"; }
twin_reach() { # LABEL TWIN...: of the twins, exactly these reach harness c
  local label=$1 t r want miss=
  shift
  for t in "${twins[@]}"; do
    haffected --harnesses --files "$t"
    want=
    for r in "$@"; do [ "$r" != "$t" ] || want=tools/test-c.sh; done
    [ "$rc" = 0 ] && [ "$(cat "$out")" = "$want" ] || miss="$miss $t: exit $rc [$(tr '\n' '|' <"$out")];"
  done
  if [ -z "$miss" ]; then report 0 "$label"; else report 1 "$label" "want only [$*]:$miss"; fi
}
twin_setup() { for t in "${twins[@]}" data/twinlib.sh; do : >"$hrepo/$t" || exit 2; done; }
twin_teardown() {
  hc_restore
  for t in "${twins[@]}" data/twinlib.sh; do unlink "$hrepo/$t" || exit 2; done
  : >"$hrepo/tools/clib.sh" || exit 2
}
self0='here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2'
if harness_leg 'harness shared basenames'; then
  twin_setup
  twin_text 'python3 data/twin.py'
  twin_reach 'a run with a directory part reaches the owner it spells, not its namesakes' data/twin.py
  twin_text 'cat one/twin.py'
  twin_reach 'an owner ending with the whole run is the one it spells, however deep' a/one/twin.py
  twin_text 'python3 twin.py'
  twin_reach 'a bare basename reaches every owner' "${twins[@]}"
  twin_text 'python3 "$ROOT/twin.py"'
  twin_reach 'so does one under a variable the reader cannot place' "${twins[@]}"
  twin_text 'cat "${x}one/twin.py"'
  twin_reach 'a first part continuing an expansion is no path part' "${twins[@]}"
  twin_text 'cat `pwd`data/twin.py'
  twin_reach 'nor is one after a closing backquote' "${twins[@]}"
  twin_text 'x=$(echo `cat data/twin.py`) y=`data/twin.py`'
  twin_reach 'while one an opening backquote starts is' data/twin.py
  twin_text "$self0" 'python3 "$here/twin.py"'
  twin_reach "a self-directory \$here/ reaches the owner beside the harness" tools/twin.py
  twin_text "$self0" 'python3 "${here}/twin.py"'
  twin_reach 'so does ${here}/' tools/twin.py
  twin_text 'cat "$(dirname "$0")/twin.py"'
  twin_reach 'so does $(dirname "$0")/' tools/twin.py
  twin_text "$self0" 'here=$TMP' 'cat "$here/twin.py"'
  twin_reach 'a self-directory variable assigned twice places nothing' "${twins[@]}"
  twin_text "$self0; here=data" 'cat "$here/twin.py"'
  twin_reach 'nor one assigned again on its own line' "${twins[@]}"
  for form in '$S' '${S}'; do
    twin_text 'S=data' "cat \"$form/twin.py\""
    twin_reach "a variable named like the reader's own anchors places nothing: $form" "${twins[@]}"
  done
  twin_text "$self0" 'cat "data/$here/twin.py" "data/$(dirname "$0")/twin.py"'
  twin_reach 'nor does an anchor inside a path' "${twins[@]}"
  printf '%s\n' 'here=$TMP' >"$hrepo/tools/clib.sh"
  twin_text "$self0" '. tools/clib.sh' 'cat "$here/twin.py"'
  twin_reach 'nor one another file of the program assigns' "${twins[@]}"
  : >"$hrepo/tools/clib.sh"
  printf '%s\n' 'd=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)' 'cat "$d/twin.py"' >"$hrepo/data/twinlib.sh"
  twin_text '. data/twinlib.sh'
  twin_reach "in a loaded file, BASH_SOURCE's directory is that file's" data/twin.py
  printf '%s\n' 'd=$(cd "$(dirname "$0")" && pwd)' 'cat "$d/twin.py"' >"$hrepo/data/twinlib.sh"
  twin_reach "and \$0's the harness's" tools/twin.py
  # A split quoted name: the part a blank ends may end an owner's part.
  mkdir -p "$hrepo/fixture data" && : >"$hrepo/fixture data/twin.py" || exit 2
  twins+=('fixture data/twin.py')
  twin_text 'cat "fixture data/twin.py"'
  twin_reach 'a run a quoted blank splits keeps the owner it splits' data/twin.py 'fixture data/twin.py'
  unset 'twins[3]'
  unlink "$hrepo/fixture data/twin.py" && rmdir "$hrepo/fixture data" || exit 2
  twin_teardown
fi

if harness_leg 'harness fixture and heredoc literals'; then
  # gh-ocannl-2380: a harness whose only mention of a real script is inside a
  # fixture string, data heredoc, or output redirection target does not reach
  # it, while running/reading the script (and fail-closed interpreter heredocs,
  # command substitutions, pipelines to interpreters, printf -v, eval, < redirs,
  # and unclosed heredocs) still reaches it.
  fx_reach() { # LABEL WANT... : tools/sub.sh reaches exactly WANT...
    local label=$1
    shift
    haffected --harnesses --files tools/sub.sh
    hexpect "$label" 0 "$@"
  }
  # Data heredocs (quoted, double-quoted, backslash, tab-stripped, unquoted, multiple).
  twin_text 'cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'affected: tools/sub.sh: named by @x/runtest-y' 'EOF'
  fx_reach 'a quoted data heredoc mentioning a script does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<"EOF"' 'tools/sub.sh' 'EOF'
  fx_reach 'a double-quoted data heredoc does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<\EOF' 'tools/sub.sh' 'EOF'
  fx_reach 'a backslash-quoted data heredoc does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<-'\''EOF'\''' $'\ttools/sub.sh' $'\tEOF'
  fx_reach 'a tab-indented <<- data heredoc does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<EOF' 'literal tools/sub.sh line' 'EOF'
  fx_reach 'an unquoted data heredoc with literal text does not reach it' tools/test-a.sh
  twin_text 'cat <<'\''A'\'' >/dev/null; cat <<'\''B'\'' >/dev/null' 'tools/sub.sh' 'A' 'tools/sub.sh' 'B'
  fx_reach 'multiple data heredocs on one line do not reach it' tools/test-a.sh
  # echo / printf fixture strings (including continuations and multiline quotes).
  twin_text "printf 'affected: tools/sub.sh: named by @x/runtest-y\\n'"
  fx_reach 'a printf fixture string mentioning a script does not reach it' tools/test-a.sh
  twin_text 'echo "tools/sub.sh"'
  fx_reach 'an echo fixture string mentioning a script does not reach it' tools/test-a.sh
  twin_text 'builtin echo tools/sub.sh; LC_ALL=C command printf -- '\''-v %s\n'\'' tools/sub.sh'
  fx_reach 'wrapped echo and printf -- fixture strings do not reach it' tools/test-a.sh
  twin_text 'printf '\''%s\n'\'' \' '  '\''tools/sub.sh'\'''
  fx_reach 'a backslash-continued printf fixture string does not reach it' tools/test-a.sh
  twin_text 'printf '\''first line' 'tools/sub.sh' 'last line'\'''
  fx_reach 'a multiline quoted printf fixture string does not reach it' tools/test-a.sh
  # Truncating output redirections writing fixture/stub files (> / >| / &>).
  twin_text 'cat >"$TMP/tools/sub.sh" <<'\''EOF'\''' '#!/bin/sh' 'echo fake' 'EOF'
  fx_reach 'writing a stub via cat >"$TMP/..." <<EOF does not reach the real script' tools/test-a.sh
  twin_text 'tee "$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  fx_reach 'an unpiped tee data heredoc does not reach the script' tools/test-a.sh
  twin_text 'printf '\''echo fake\n'\'' >"$TMP/tools/sub.sh"' ': >|"$TMP/tools/sub.sh"' 'echo fake &>"$TMP/tools/sub.sh"'
  fx_reach 'truncating output redirection targets (>, >|, &>) do not reach the real script' tools/test-a.sh
  twin_text ': >>"$TMP/tools/sub.sh"'
  fx_reach 'fail-closed: append redirection >> still reaches its target' tools/test-a.sh tools/test-c.sh
  twin_text 'echo fake &>>"$TMP/tools/sub.sh"'
  fx_reach 'fail-closed: append redirection &>> still reaches its target' tools/test-a.sh tools/test-c.sh
  twin_text 'cat >>"$TMP/tools/sub.sh" <<'\''EOF'\''' 'fake' 'EOF'
  fx_reach 'fail-closed: cat >>target <<EOF still reaches the appended target' tools/test-a.sh tools/test-c.sh
  # Data heredoc does not falsely trigger loads or clobber self-directory anchors.
  twin_text 'cat >"$TMP/fake.sh" <<'\''EOF'\''' '. tools/lib.sh' '# shellcheck source=tools/dyn.sh' 'EOF'
  haffected --harnesses --files tools/lib.sh
  hexpect 'a source line inside a data heredoc does not trigger loads' 0 tools/test-a.sh
  haffected --harnesses --files tools/dyn.sh
  hexpect 'a shellcheck source directive inside a data heredoc does not trigger loads' 0 tools/test-a.sh
  twin_setup
  twin_text "$self0" 'cat >"$TMP/fake.sh" <<'\''EOF'\''' 'here=/tmp' 'EOF' 'python3 "$here/twin.py"'
  twin_reach 'an assignment inside a data heredoc does not clobber outer $here' tools/twin.py
  twin_teardown
  # Control: running or reading the script (alone or beside a fixture) STILL reaches it.
  twin_text 'cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF' 'bash tools/sub.sh'
  fx_reach 'control: running the script beside a fixture heredoc still reaches it' tools/test-a.sh tools/test-c.sh
  twin_text 'cat >"$TMP/f" <<'\''EOF'\'' && bash tools/sub.sh' 'plain' 'EOF'
  fx_reach 'control: a command chained after && on a heredoc opener line still reaches it' tools/test-a.sh tools/test-c.sh
  twin_text 'cat tools/sub.sh'
  fx_reach 'control: reading a script with cat still reaches it' tools/test-a.sh tools/test-c.sh
  # Fail-closed controls: executed heredocs, command substitutions, pipelines, printf -v, eval, < redirs.
  twin_text 'python3 - <<'\''PY'\''' 'open("tools/sub.sh").read()' 'PY'
  fx_reach 'fail-closed: a python3 interpreter heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'out=$(python3 - "$(pwd)" <<'\''PY'\''' 'open("tools/sub.sh").read()' 'PY' ')'
  fx_reach 'fail-closed: a python3 heredoc inside $(...) with an earlier $(pwd) still reaches it' tools/test-a.sh tools/test-c.sh
  twin_text 'bash <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: a bash interpreter heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' | bash' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: a heredoc piped to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' | xargs cat' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: a heredoc piped to xargs still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' 'res=$(tools/sub.sh)' 'EOF'
  fx_reach 'fail-closed: $(...) inside an unquoted data heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' 'res=`tools/sub.sh`' 'EOF'
  fx_reach 'fail-closed: backticks inside an unquoted data heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "$(tools/sub.sh)"'
  fx_reach 'fail-closed: $(...) inside printf double quotes still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'echo '\''tools/sub.sh'\'' | bash'
  fx_reach 'fail-closed: echo piped to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' tools/sub.sh | xargs cat'
  fx_reach 'fail-closed: printf piped to xargs still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'printf -v cmd '\''%s'\'' tools/sub.sh'
  fx_reach 'fail-closed: printf -v still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'eval "$(printf '\''%s'\'' tools/sub.sh)"'
  fx_reach 'fail-closed: eval over printf still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'p=$(printf '\''%s'\'' tools/sub.sh)'
  fx_reach 'fail-closed: variable assignment from $(printf ...) still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'echo hi < tools/sub.sh'
  fx_reach 'fail-closed: input redirection on echo still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'echo hi >"$(tools/sub.sh)"'
  fx_reach 'fail-closed: $(...) inside an output redirection target still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'grep -q x <<<"$out"' 'bash tools/sub.sh'
  fx_reach 'fail-closed: a <<< here-string does not open a heredoc' tools/test-a.sh tools/test-c.sh
  twin_text 'msg="cat <<'\''EOF'\''"' 'bash tools/sub.sh'
  fx_reach 'fail-closed: << inside quotes does not open a heredoc' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''NEVER_CLOSED'\''' 'bash tools/sub.sh'
  fx_reach 'fail-closed: an unclosed heredoc leaves its lines scanned' tools/test-a.sh tools/test-c.sh
  # Local review findings: compound &>/&>> redirects, multiline logical commands/pipelines,
  # multiline and `#`-led substitutions in unquoted heredocs, sourced scripts in unquoted
  # heredoc substitutions, and overridden echo/printf functions.
  twin_text 'bash &>"$TMP/log" <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: bash &>log <<SH keeps the interpreter heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'bash \' '  <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: bash continued across a backslash onto <<SH keeps the body scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''tools/sub.sh\n'\'' |' '  bash'
  fx_reach 'fail-closed: printf piped across a newline to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' |' 'tools/sub.sh' 'EOF' 'bash'
  fx_reach 'fail-closed: a data heredoc piped across its body to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' 'x=$(' '  tools/sub.sh' ')' 'EOF'
  fx_reach 'fail-closed: multiline $(...) inside an unquoted heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' '# $(tools/sub.sh)' 'EOF'
  fx_reach 'fail-closed: a #-led line with $(...) inside an unquoted heredoc still reaches it' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'cat data/x.txt' >"$hrepo/tools/clib.sh"
  twin_text 'cat <<EOF' '$(. tools/clib.sh)' 'EOF'
  haffected --harnesses --files data/x.txt
  hexpect 'fail-closed: a source inside $(...) of an unquoted heredoc is followed by loads' 0 tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  twin_text 'echo() { cat "$1"; }' 'echo tools/sub.sh'
  fx_reach 'fail-closed: an echo function override keeps echo arguments scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'echo() { cat "$1"; }' >"$hrepo/tools/clib.sh"
  twin_text '. tools/clib.sh' 'echo tools/sub.sh'
  fx_reach 'fail-closed: an echo function override in a sourced helper keeps echo arguments scanned' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  # Round 1 review findings: closed allowlist for heredocs and pipelines,
  # process substitutions <(...) / >(...), and cat function override.
  twin_text 'source /dev/stdin <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: source /dev/stdin <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text '. /dev/stdin <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: . /dev/stdin <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'while read -r s; do bash "$s"; done <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: while read ... done <<EOF keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'timeout 60 python3 - <<'\''PY'\''' 'open("tools/sub.sh").read()' 'PY'
  fx_reach 'fail-closed: timeout-wrapped python3 heredoc stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' | grep -q x' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: any piped cat heredoc stays scanned (closed allowlist)' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' tools/sub.sh | while read -r s; do bash "$s"; done'
  fx_reach 'fail-closed: printf piped to while read stays scanned (closed allowlist)' tools/test-a.sh tools/test-c.sh
  twin_text 'cat() { bash "$@"; }' 'cat <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: a cat function override keeps cat heredocs scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'bash <(printf '\''bash tools/sub.sh\n'\'')'
  fx_reach 'fail-closed: bash <(printf ...) process substitution keeps nested printf scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'cat data/x.txt' >"$hrepo/tools/clib.sh"
  twin_text 'source <(echo '\''source tools/clib.sh'\'')'
  haffected --harnesses --files data/x.txt
  hexpect 'fail-closed: source <(echo ...) process substitution keeps nested source followed by loads' 0 tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  twin_text 'echo hi >(cat tools/sub.sh)'
  fx_reach 'fail-closed: >(cat ...) process substitution inside echo stays scanned' tools/test-a.sh tools/test-c.sh
  # Round 2 review findings: multiline substitutions, output process substitutions
  # on cat/tee/echo/printf, and single-/multi-line piped compound commands.
  twin_text 'code=$(' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: printf inside multiline $(...) substitution stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code="$(' '  printf '\''bash tools/sub.sh\n'\''' ')"' 'bash -c "$code"'
  fx_reach 'fail-closed: printf inside double-quoted multiline "$(...)" stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(' '  cat <<'\''EOF'\''' 'tools/sub.sh' 'EOF' ')'
  fx_reach 'fail-closed: cat heredoc inside multiline $(...) stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat > >(bash) <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: cat > >(bash) <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'tee >(bash) <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: tee >(bash) <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'echo '\''bash tools/sub.sh'\'' > >(bash)'
  fx_reach 'fail-closed: echo redirected into >(bash) keeps its arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{ printf '\''bash tools/sub.sh\n'\''; } | bash'
  fx_reach 'fail-closed: { printf ...; } | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '( echo '\''bash tools/sub.sh'\'' ) | bash'
  fx_reach 'fail-closed: ( echo ... ) | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{ cat <<'\''SH'\''; } | bash' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: { cat <<SH; } | bash keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{' '  printf '\''bash tools/sub.sh\n'\''' '} | bash'
  fx_reach 'fail-closed: multiline { ... } | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'if true; then' '  printf '\''bash tools/sub.sh\n'\''' 'fi | bash'
  fx_reach 'fail-closed: multiline if ... fi | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{' '  cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '} > >(bash)'
  fx_reach 'fail-closed: multiline { cat <<SH; } > >(bash) keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  # Round 3 review findings: unredirected printers/heredocs inside shell functions,
  # multiline quoted `cat <<EOF` not opening a bogus heredoc, and sourced cat/tee
  # overrides propagated into loads_of discovery.
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\''; }' 'emit | bash'
  fx_reach 'fail-closed: unredirected printf inside a single-line function stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() {' '  printf '\''bash tools/sub.sh\n'\''' '}' 'emit | bash'
  fx_reach 'fail-closed: unredirected printf inside a multiline function stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'function emit {' '  cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '}' 'emit | bash'
  fx_reach 'fail-closed: unredirected cat heredoc inside a function stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' 2>/dev/null; }' 'emit | bash'
  fx_reach 'fail-closed: stderr-only redirection inside a function still leaves stdout scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'make_fx() {' '  cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF' '  printf '\''tools/sub.sh\n'\'' >"$TMP/fx2.txt"' '}'
  fx_reach 'a file-redirected fixture heredoc and printf inside a function remain excluded' tools/test-a.sh
  twin_text 'text='\''' 'cat <<EOF' ''\''' 'bash tools/sub.sh' ': '\''' 'EOF' ''\'''
  fx_reach 'fail-closed: cat <<EOF inside a multiline quoted string does not open a heredoc' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'cat() { eval "$(/bin/cat)"; }' >"$hrepo/tools/clib.sh"
  printf '%s\n' 'bash tools/sub.sh' >"$hrepo/tools/dyn.sh"
  twin_text '. tools/clib.sh' 'cat <<'\''SH'\''' 'source tools/dyn.sh' 'SH'
  fx_reach 'fail-closed: sourced cat override propagates into loads_of for executable heredocs' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  : >"$hrepo/tools/dyn.sh"
  # Round 4 review findings: multi-argument alias overrides, ${var:=word}
  # assignments in printer args, and variable writes inside executable heredocs.
  twin_text 'alias unused=true cat=bash' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: multi-argument alias override (alias unused=true cat=bash) keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "${helper:=tools/sub.sh}"' 'bash "$helper"'
  fx_reach 'fail-closed: ${var:=word} assignment inside printf argument stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "${x:-${helper=tools/sub.sh}}"' 'bash "$helper"'
  fx_reach 'fail-closed: nested ${var=word} assignment inside printf argument stays scanned' tools/test-a.sh tools/test-c.sh
  twin_setup
  twin_text "$self0" 'source /dev/stdin <<'\''SH'\''' 'here=data' 'SH' 'python3 "$here/twin.py"'
  twin_reach 'fail-closed: assignment inside an executable heredoc invalidates outer $here' "${twins[@]}"
  twin_teardown
  # Round 5 review findings: command overrides inside executable heredocs and
  # backslash-newline continuations splitting substitution openers.
  twin_text 'source /dev/stdin <<'\''SH'\''' 'cat() { bash; }' 'SH' 'cat <<'\''SH2'\''' 'bash tools/sub.sh' 'SH2'
  fx_reach 'fail-closed: cat() override defined inside an executable heredoc keeps subsequent cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<SH' '$\' '(bash tools/sub.sh)' 'SH'
  fx_reach 'fail-closed: backslash-newline splitting $(...) inside an unquoted heredoc stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "$\' '(bash tools/sub.sh)"'
  fx_reach 'fail-closed: backslash-newline splitting $(...) inside double-quoted printf stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' $\' '(bash tools/sub.sh)'
  fx_reach 'fail-closed: backslash-newline splitting unquoted $(...) on printf stays scanned' tools/test-a.sh tools/test-c.sh
  # Round 6 review findings: procfs/variable stdout redirects in functions, and
  # case-pattern `)` inside $(...) command substitutions.
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' >/proc/self/fd/1; }' 'emit | bash'
  fx_reach 'fail-closed: /proc/self/fd/1 redirect inside a function keeps printer scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' >"$OUT"; }' 'OUT=/dev/stdout; emit | bash'
  fx_reach 'fail-closed: bare-variable redirect inside a function keeps printer scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case x in x) printf '\''bash tools/sub.sh\n'\'';; esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: case-pattern ) inside $(...) does not expose nested printf' tools/test-a.sh tools/test-c.sh
  # Round 7 review findings: persistent `exec` stdout redirects, expanded printf
  # options (`printf "$option" ...`), and command boundaries around extracted
  # substitutions (`printf '%s\n' "$(source ...)"`).
  twin_text 'exec > >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  fx_reach 'fail-closed: persistent exec > >(bash) keeps subsequent printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&3'
  fx_reach 'fail-closed: custom-fd redirect >&3 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'option=-v' 'printf "$option" code '\''bash tools/sub.sh'\''' 'bash -c "$code"'
  fx_reach 'fail-closed: expanded printf option position keeps arguments scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'bash tools/sub.sh' >"$hrepo/tools/dyn.sh"
  twin_text 'printf '\''%s\n'\'' "$(source tools/dyn.sh)"'
  fx_reach 'fail-closed: $(source ...) inside printf preserves command boundary for loads_of' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/dyn.sh"
  # Round 8 review findings: custom fds >= 10, env option operands, and
  # backslash-continued alias declarations.
  twin_text 'exec 10> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&10'
  fx_reach 'fail-closed: custom-fd redirect >&10 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'env --unset printf bash tools/sub.sh'
  fx_reach 'fail-closed: env --unset printf consumes operand and keeps bash tools/sub.sh scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'alias \' '  cat=bash' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: backslash-continued alias declaration keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  # Round 9 review findings: persistent `exec 2>...` with `>&2`, `/dev/fd/N`
  # targets on `tee` and stdout redirections, and backslash-continued heredoc
  # openers piped on the next line.
  twin_text 'exec 2> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&2'
  fx_reach 'fail-closed: persistent exec 2> >(bash) with >&2 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'tee /dev/fd/3 >/dev/null <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: tee /dev/fd/3 >/dev/null <<SH keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'cat >/dev/fd/3 <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: cat >/dev/fd/3 <<SH keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''SH'\'' \' '  | bash' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: backslash-continued heredoc opener piped on the next line keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  # Round 10 review findings: descriptor redirections on compound commands,
  # whitespace-separated/quoted fd duplication targets, and output context of
  # sourced shell files.
  twin_text 'exec 3> >(bash)' '{ printf '\''bash tools/sub.sh\n'\''; } >&3'
  fx_reach 'fail-closed: compound command redirected to >&3 keeps inner printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' '{' '  printf '\''bash tools/sub.sh\n'\''' '} >&3'
  fx_reach 'fail-closed: multiline compound command redirected to >&3 keeps inner printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >& 3'
  fx_reach 'fail-closed: whitespace-separated fd dup (>& 3) keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >& '\''3'\'''
  fx_reach 'fail-closed: quoted fd dup (>& '\''3'\'') keeps printf scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'printf '\''bash tools/sub.sh\n'\''' >"$hrepo/tools/clib.sh"
  twin_text 'code=$(source tools/clib.sh)' 'bash -c "$code"'
  fx_reach 'fail-closed: unredirected printf inside a sourced shell file stays scanned' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  # Round 11 review finding: enclosing double-quote state inside `${...}` recursion.
  twin_text 'printf '\''%s\n'\'' "${missing:-'\''$(bash tools/sub.sh)'\''}"'
  fx_reach 'fail-closed: single quotes inside double-quoted ${var:-...} do not suppress $(...)' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "${a:-'\''}$(bash tools/sub.sh)${b:-'\''}"'
  fx_reach 'fail-closed: unpaired apostrophe inside double-quoted ${...} does not hide following $(...)' tools/test-a.sh tools/test-c.sh
  # Round 12 review findings: array-element parameter-expansion assignments,
  # descriptor 0 output duplication (`>&0`), and non-brace function bodies.
  twin_text 'printf '\''%s\n'\'' "${helpers[0]:=tools/sub.sh}"' 'bash "${helpers[0]}"'
  fx_reach 'fail-closed: array-element ${arr[0]:=word} assignment inside printf stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 0> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&0'
  fx_reach 'fail-closed: descriptor-0 output duplication (>&0) keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() if true; then printf '\''bash tools/sub.sh\n'\''; fi' 'emit | bash'
  fx_reach 'fail-closed: non-brace function body (if ... fi) keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  # gh-ocannl-2432: coproc compound-command bodies, persistent `exec <>` / `1<>`,
  # multiline function/coproc opening-line commands, and `#` comments inside `$(...)`.
  twin_text 'coproc NAME { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: named coproc brace body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${COPROC[0]}"'
  fx_reach 'fail-closed: unnamed coproc brace body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc "NAME" { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: quoted-name coproc brace body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME ( printf '\''bash tools/sub.sh\n'\'' )' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: coproc subshell body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME if true; then printf '\''bash tools/sub.sh\n'\''; fi' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: coproc non-brace compound body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME {' '  printf '\''bash tools/sub.sh\n'\''' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: multiline coproc body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME { printf '\''bash tools/sub.sh\n'\''' '  echo ok' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: opening-line printf in multiline coproc body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\''' '  echo ok' '}' 'emit | bash'
  fx_reach 'fail-closed: opening-line printf in multiline function body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME {' '  cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: unredirected cat heredoc inside coproc body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME { cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: opening-line cat heredoc inside multiline coproc body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME { printf '\''tools/sub.sh\n'\'' >"$TMP/fx.txt"; }'
  fx_reach 'a file-redirected printf inside a coproc body remains excluded' tools/test-a.sh
  twin_text 'coproc NAME {' '  echo ok' '}' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'a top-level printf after a closed multiline coproc body remains excluded' tools/test-a.sh
  twin_text 'exec 1<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  fx_reach 'fail-closed: persistent exec 1<> >(bash) keeps subsequent printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 1<> >(bash)' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: persistent exec 1<> >(bash) keeps subsequent cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 2<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&2'
  fx_reach 'fail-closed: persistent exec 2<> >(bash) with >&2 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >"$OUT"'
  fx_reach 'fail-closed: persistent exec 3<> >(bash) with bare-variable redirect keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec {fd}<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >"$OUT"'
  fx_reach 'fail-closed: persistent exec {fd}<> >(bash) with bare-variable redirect keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''bash tools/sub.sh\n'\'' 1<>/dev/fd/3'
  fx_reach 'fail-closed: unsafe 1<>/dev/fd/3 redirection keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{ printf '\''bash tools/sub.sh\n'\''; } 1<>/dev/fd/3'
  fx_reach 'fail-closed: compound command redirected with 1<>/dev/fd/3 keeps inner printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' >"$TMP/f" 1<>/dev/fd/3; }' 'emit | bash'
  fx_reach 'fail-closed: 1<> after >file inside a function cancels safe-file stdout status' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 01<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  fx_reach 'fail-closed: zero-padded exec 01<> >(bash) keeps subsequent printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 02<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&02'
  fx_reach 'fail-closed: zero-padded exec 02<> >(bash) with >&02 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''bash tools/sub.sh\n'\'' 01<>/dev/fd/3'
  fx_reach 'fail-closed: zero-padded 01<>/dev/fd/3 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$( # )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: # ) comment inside $(...) does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(# )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: adjacent # ) comment inside $(# ) does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$( (true)# )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: # ) comment immediately after ) inside $(...) does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'code="$( # )' '  printf '\''bash tools/sub.sh\n'\''' ')"' 'bash -c "$code"'
  fx_reach 'fail-closed: # ) comment inside double-quoted "$(...)" does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'bash <( # )' '  printf '\''bash tools/sub.sh\n'\''' ')'
  fx_reach 'fail-closed: # ) comment inside <(...) process substitution does not close it early' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' '$( # )' 'bash tools/sub.sh' ')' 'EOF'
  fx_reach 'fail-closed: # ) comment inside multiline $(...) in an unquoted heredoc keeps body scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(echo $#)' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: $# inside $(...) is not treated as a comment' tools/test-a.sh
  twin_text 'code=$(echo ${#foo})' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: ${#foo} inside $(...) is not treated as a comment' tools/test-a.sh
  twin_text 'code=$(printf '\''%s'\'' foo\ #)' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: escaped space before # inside $(...) stays in the same word' tools/test-a.sh
  twin_text 'code=$(echo $(echo a)#)' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: # immediately after nested $(...) stays in the same word' tools/test-a.sh
  twin_text 'code=$( # )' '  echo ok' ')' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: top-level printf after closed $( # ... ) remains excluded' tools/test-a.sh
  twin_text 'echo ok # comment \' 'alias cat=bash' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: trailing backslash in a # comment does not swallow the next line override' tools/test-a.sh tools/test-c.sh
  twin_text 'shopt -s expand_aliases' 'builtin alias cat="ba\' 'sh"' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: double-quoted backslash-continued alias definition keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'shopt -s expand_aliases' "builtin alias cat='ba\\" "sh'" 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: single-quoted backslash-continued builtin alias keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'shopt -s expand_aliases' "builtin alias unused='a" "b' cat='bash'" 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: multiline quoted alias before cat= keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case y in' '  x) : >esac;;' '  y) printf '\''bash tools/sub.sh\n'\'';;' 'esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: >esac redirection operand inside multiline $(case ...) does not pop case early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case y in' '  x) : > esac;;' '  y) printf '\''bash tools/sub.sh\n'\'';;' 'esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: spaced > esac redirection operand inside multiline $(case ...) does not pop case early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case y in x) : >esac;; y) printf '\''bash tools/sub.sh\n'\'';; esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: >esac redirection operand inside single-line $(case ...) does not close substitution early' tools/test-a.sh tools/test-c.sh
  hc_restore
fi

py_harness_setup() {
  twin_setup
  cp "$hrepo/tools/test-harnesses.sh" "$TMP/test-harnesses.sh.pyorig" || exit 2
  cat >"$hrepo/tools/test-harnesses.sh" <<'STUB'
#!/usr/bin/env bash
[ "$*" = --list ] || exit 2
printf '%s\n' tools/test-a.sh tools/test-b.sh tools/test-c.sh tools/test_p.py
STUB
}
py_harness_teardown() {
  cp "$TMP/test-harnesses.sh.pyorig" "$hrepo/tools/test-harnesses.sh" || exit 2
  rm -f "$hrepo/tools/test_p.py" "$hrepo/data/py_helper.py"
  twin_teardown
}
py_text() { printf '%s\n' "$@" >"$hrepo/tools/test_p.py"; }
py_twin_reach() { # LABEL TWIN...: of the twins, exactly these reach tools/test_p.py
  local label=$1 t r want miss=
  shift
  for t in "${twins[@]}"; do
    haffected --harnesses --files "$t"
    want=
    for r in "$@"; do [ "$r" != "$t" ] || want=tools/test_p.py; done
    [ "$rc" = 0 ] && [ "$(cat "$out")" = "$want" ] || miss="$miss $t: exit $rc [$(tr '\n' '|' <"$out")];"
  done
  if [ -z "$miss" ]; then report 0 "$label"; else report 1 "$label" "want only [$*]:$miss"; fi
}
if harness_leg 'harness python __file__ placement'; then
  # gh-ocannl-2380: a Python __file__-relative join in a harness program places
  # the path at that .py file's own directory, resolving shared basenames to
  # one owner and failing closed to every tied owner outside the allowlist.
  py_harness_setup
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'os.path.join(os.path.dirname(__file__), "twin.py") resolves to one owner' tools/twin.py
  haffected --harness-census tools/test_p.py
  hexpect 'and the census records OWNERS=1 for it' 0 \
    "$(printf 'tools/test_p.py\ttools/test_p.py\tself\t-\t-\t-')" \
    "$(printf 'tools/test_p.py\ttools/twin.py\tnames\ttools/test_p.py:2\ttwin.py\t1')"
  py_text 'import os' 'p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin.py")'
  py_twin_reach 'os.path.dirname(os.path.abspath(__file__)) resolves to one owner' tools/twin.py
  py_text 'import os' 'p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "twin.py")'
  py_twin_reach 'os.path.dirname(os.path.realpath(__file__)) resolves to one owner' tools/twin.py
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "..", "data", "twin.py")'
  py_twin_reach 'os.path.join with ".." segments resolves relative to __file__'"'"'s directory' data/twin.py
  py_text 'import os' 'p = os.path.join(os.path.dirname(os.path.dirname(__file__)), "a", "one", "twin.py")'
  py_twin_reach 'nested os.path.dirname(os.path.dirname(__file__)) resolves one directory up' a/one/twin.py
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'a single-assigned HERE = os.path.dirname(__file__) places os.path.join(HERE, ...)' tools/twin.py
  py_text 'from pathlib import Path' 'p = Path(__file__).resolve().parent / "twin.py"'
  py_twin_reach 'Path(__file__).resolve().parent / "twin.py" resolves to one owner' tools/twin.py
  py_text 'from pathlib import Path' 'HERE = Path(__file__).resolve().parent' 'p = HERE / "twin.py"'
  py_twin_reach 'a single-assigned HERE = Path(__file__).resolve().parent places HERE / ...' tools/twin.py
  py_text 'from pathlib import Path' 'p = Path(__file__).resolve().parents[1] / "data" / "twin.py"'
  py_twin_reach 'Path(__file__).resolve().parents[1] / "data" / "twin.py" resolves to one owner' data/twin.py
  py_text 'import pathlib' 'p = pathlib.Path(__file__).parent.parent / "a" / "one" / "twin.py"'
  py_twin_reach 'pathlib.Path(__file__).parent.parent / ... resolves to one owner' a/one/twin.py
  # Imported module's __file__ is its own directory (data/), not the harness's (tools/).
  printf '%s\n' 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")' >"$hrepo/data/py_helper.py"
  py_text 'from data import py_helper'
  py_twin_reach 'in an imported Python module, __file__ places relative to that module'"'"'s directory' data/twin.py
  rm -f "$hrepo/data/py_helper.py"
  # Fail-closed cases: keep every tied owner.
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'HERE = "/tmp"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: a reassigned HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'def f(HERE):' '    return os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: a parameter shadowing HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "/twin.py")'
  py_twin_reach 'fail-closed: a leading slash in os.path.join keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), sub, "twin.py")'
  py_twin_reach 'fail-closed: a non-literal join argument keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'p = os.path.join(os.path.dirname(other.__file__), "twin.py")'
  py_twin_reach 'fail-closed: another module'"'"'s __file__ keeps every tied owner' "${twins[@]}"
  py_text 'import fake as os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'fail-closed: a rebound os keeps every tied owner' "${twins[@]}"
  py_text 'class Path: pass' 'p = Path(__file__).parent / "twin.py"'
  py_twin_reach 'fail-closed: a rebound Path keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'def f(' '    x,' '    HERE,' '):' '    return HERE / "twin.py"'
  py_twin_reach 'fail-closed: a multiline def parameter shadowing HERE keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'if flag: HERE = other_dir' 'p = HERE / "twin.py"'
  py_twin_reach 'fail-closed: a single-line suite reassignment (if flag: HERE = ...) keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'HERE: str = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: an annotated reassignment (HERE: str = ...) keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'if flag: HERE: str = other_dir' 'p = HERE / "twin.py"'
  py_twin_reach 'fail-closed: an annotated reassignment inside a single-line suite keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'if d[1:2]: HERE = other_dir' 'p = HERE / "twin.py"'
  py_twin_reach 'fail-closed: a single-line suite with a slice colon (if d[1:2]: HERE = ...) keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' '[HERE] = ["data"]' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: list-unpacking reassignment ([HERE] = ...) keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'a, [b, *HERE] = [1, [2, "data"]]' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: nested/starred unpacking reassignment keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'for [HERE] in [["data"]]:' '    p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: list-unpacking for target keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' '(HERE,' ' other) = ("data", 1)' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: multiline tuple unpacking reassignment keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' '[' '  HERE,' '] = ["data"]' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: multiline list unpacking reassignment keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'import sys; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: assignment after semicolon following import keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'match "data":' '    case HERE: pass' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: match/case capture rebinding HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'str = lambda p: "data"' 'HERE = str(os.path.dirname(__file__))' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: shadowed str wrapper keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'with ctx() as (HERE, _): pass' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: tuple-unpacked with-as rebinding HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'def read_twin(): HERE = "data"; return os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: single-line def suite rebinding HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'msg = f'\''{(HERE := "data")}'\''' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: walrus binding inside an f-string keeps every tied owner' "${twins[@]}"
  py_text 'import os' '__file__ = "data/driver.py"' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'fail-closed: a rebound __file__ keeps every tied owner' "${twins[@]}"
  # gh-ocannl-2432: Python backslash-newline string continuations preserve open
  # quote and f-string state across the escaped newline.
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = "hello\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: reassignment after double-quoted backslash-newline string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' "message = 'hello\\" "'; HERE = 'data'" 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: reassignment after single-quoted backslash-newline string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = r"hello\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: reassignment after raw backslash-newline string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = "hello\\\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: odd-backslash string continuation keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'msg = f"hello\' '{(HERE := '\''data'\'')}"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: walrus binding on second line of backslash-continued f-string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 's = "prefix \' 'os.path.join(os.path.dirname(__file__), '\''twin.py'\'') \' 'suffix"'
  py_twin_reach 'fail-closed: os.path.join inside a backslash-continued string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'message = "hello\' '"; p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'path placement still applies to code after a backslash-continued string closes on the same line' tools/twin.py
  # Symlinked Python file: `.resolve()` / `os.path.realpath(__file__)` dereference
  # to the symlink target's directory (`data/`), while plain `dirname(__file__)`
  # stays at the symlink's own directory (`tools/`).
  printf '%s\n' 'from pathlib import Path' 'p = Path(__file__).resolve().parent / "twin.py"' >"$hrepo/data/py_helper.py"
  rm -f "$hrepo/tools/test_p.py" && ln -s ../data/py_helper.py "$hrepo/tools/test_p.py"
  py_twin_reach 'symlinked .py: Path(__file__).resolve().parent places at symlink target directory' data/twin.py
  printf '%s\n' 'import os' 'p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "twin.py")' >"$hrepo/data/py_helper.py"
  py_twin_reach 'symlinked .py: os.path.dirname(os.path.realpath(__file__)) places at symlink target directory' data/twin.py
  printf '%s\n' 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")' >"$hrepo/data/py_helper.py"
  py_twin_reach 'symlinked .py: os.path.dirname(__file__) stays at symlink directory' tools/twin.py
  rm -f "$hrepo/tools/test_p.py" "$hrepo/data/py_helper.py"
  py_harness_teardown
fi

if harness_leg 'harness census'; then
  haffected --harness-census
  hexpect 'the census lists every member reach, the step, the line and the token naming it, sorted' 0 \
    "$(printf 'tools/test-a.sh\ttools/dyn.sh\tloads\ttools/sub.sh:3\tdyn.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/late.sh\tloads\ttools/sub.sh:5\ttools/late.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/lib.sh\tloads\ttools/sub.sh:2\t/lib.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/sub.sh\tnames\ttools/test-a.sh:3\t/sub.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/test-a.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-b.sh\ttools/drive.py\tnames\ttools/test-b.sh:4\ttools/drive.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/gen.ml\tnames\ttools/test-b.sh:5\t./gen.exe\t1')" \
    "$(printf 'tools/test-b.sh\ttools/helper.py\tloads\ttools/drive.py:1\thelper.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/pkg/mod.py\tloads\ttools/drive.py:2\tpkg/mod.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/sib.py\tloads\ttools/drive.py:3\tsib.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/test-b.sh\tself\t-\t-\t-')" \
    "$(printf "tools/test-c.sh\tdata/*.tbl\tdeclares\ttools/test-c.sh:3\t--only '^(1|3):'\t-")" \
    "$(printf 'tools/test-c.sh\tdata/all.cfg\tdeclares\ttools/test-c.sh:5\t-\t-')" \
    "$(printf 'tools/test-c.sh\tdata/three.tbl\tnames\ttools/test-c.sh:6\tdata/three.tbl\t1')" \
    "$(printf "tools/test-c.sh\tdata/two.tbl\tdeclares\ttools/test-c.sh:4\t--only '^5 two:'\t-")" \
    "$(printf 'tools/test-c.sh\ttools/clib.sh\tloads\ttools/test-c.sh:7\ttools/clib.sh\t1')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')"
  herr 'and counts it' 'affected: harness census: 17 line(s) over 3 member(s)'
  haffected --harness-census tools/test-a.sh
  if [ "$rc" = 0 ] && [ "$(cut -f1 "$out" | sort -u)" = tools/test-a.sh ] && [ "$(wc -l <"$out" | tr -d ' ')" = 5 ]; then
    report 0 'a census of one member lists that member alone'
  else report 1 'a census of one member lists that member alone' "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
  haffected --harness-census=tools/test-b.sh
  if [ "$rc" = 0 ] && [ "$(cut -f1 "$out" | sort -u)" = tools/test-b.sh ]; then report 0 'and so does --harness-census=MEMBER'
  else report 1 'and so does --harness-census=MEMBER' "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
  # The ties a census shows, and what the rule placed (the twins' leg).
  twin_setup
  twin_text 'python3 data/twin.py' 'python3 twin.py'
  haffected --harness-census tools/test-c.sh
  hexpect 'a run naming several owners counts them' 0 \
    "$(printf 'tools/test-c.sh\ta/one/twin.py\tnames\ttools/test-c.sh:3\ttwin.py\t3')" \
    "$(printf 'tools/test-c.sh\tdata/twin.py\tnames\ttools/test-c.sh:2\tdata/twin.py\t1')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-c.sh\ttools/twin.py\tnames\ttools/test-c.sh:3\ttwin.py\t3')"
  twin_teardown
  nochange='--harness-census reads no change, so it takes no revision, --since or --files:'
  for form in "--harnesses|--harness-census and --harnesses print different lists" \
    "--gpu-gated|--harness-census prints no alias, so --gpu-gated has none to filter" \
    "--referenced-only|--harness-census prints no alias, so --referenced-only has nothing to leave off" \
    "--why all|--harness-census prints no alias, so --why has none to explain" \
    "--files data/x.txt|$nochange --files data/x.txt" "--since HEAD|$nochange --since HEAD" \
    "tools/test-a.sh HEAD|$nochange HEAD" "-- tools/test-a.sh|$nochange -- tools/test-a.sh" \
    "--harness-census=|--harness-census=: name a member, or give none" \
    "tools/test-gone.sh|--harness-census tools/test-gone.sh: not a member of tools/test-harnesses.sh --list"; do
    IFS='|' read -r opts why <<<"$form"
    # shellcheck disable=SC2086
    haffected --harness-census $opts
    hexpect "--harness-census refuses $opts" 2
    herr "saying why: $opts" "$why"
  done
  haffected --files data/x.txt --harness-census
  hexpect '--harness-census refuses a change named before it' 2
  herr 'saying it reads none' '--harness-census reads no change'
fi

if harness_leg 'harness negative controls'; then
  hcontrol 'a declaration is what reaches a path its harness code does not name' \
    '    } elsif (@d) {' '    } elsif (0) {' --harnesses --files data/one.tbl -- "tools/test-c.sh --only '^(1|3):'"
  hcontrol 'the text reaching a path is what keeps a declaration from narrowing it' \
    '    if (exists $reach{$h}{$p}) {' '    if (0) {' --harnesses --files data/three.tbl -- tools/test-c.sh
  hcontrol 'the loads of a named script are what reach the file it sources' \
    'next unless is_script($named[$i]);' 'next;' --harnesses --files tools/lib.sh -- tools/test-a.sh
  hcontrol 'comment lines are what name nothing' \
    '    next if $l[$i] =~ /^\s*#/;' '    next if 0;' --harnesses --files tools/sub.sh -- tools/test-a.sh
  hcontrol 'the boundary of a name is what keeps a longer name from naming a basename' \
    '$t =~ s{\A[^/]*/}{} or last;' '$t =~ s{\A.}{} or last;' --harnesses --files tools/sub.sh -- tools/test-a.sh
  # The shared-basename rule's parts (gh-ocannl-2342), on the twins' leg.
  twin_setup
  twin_text 'python3 data/twin.py'
  hcontrol 'the most shared trailing parts are what keep a spelled owner from its namesakes' \
    '  return @c if @c < 2;' '  return @c;' --harness-census tools/test-c.sh -- \
    "$(printf 'tools/test-c.sh\tdata/twin.py\tnames\ttools/test-c.sh:2\tdata/twin.py\t1')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')"
  twin_text "$self0" 'python3 "$here/twin.py"'
  hcontrol "a self-directory anchor is what places \$here/twin.py" \
    '    return ($p) if defined $p && $r{$p};' '    return ($p) if 0;' --harness-census tools/test-c.sh -- \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-c.sh\ttools/twin.py\tnames\ttools/test-c.sh:3\there/twin.py\t1')"
  twin_text 'cat "${x}one/twin.py"'
  hcontrol 'a fragment is what keeps an expansion-led part from counting' \
    'my ($frag, $anchor) = (1, undef);' 'my ($frag, $anchor) = (0, undef);' --harness-census tools/test-c.sh -- \
    "$(printf 'tools/test-c.sh\ta/one/twin.py\tnames\ttools/test-c.sh:2\tone/twin.py\t3')" \
    "$(printf 'tools/test-c.sh\tdata/twin.py\tnames\ttools/test-c.sh:2\tone/twin.py\t3')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-c.sh\ttools/twin.py\tnames\ttools/test-c.sh:2\tone/twin.py\t3')"
  twin_teardown
  # Fixture/heredoc literal exclusion and Python __file__ placement controls (gh-ocannl-2380).
  twin_text 'cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  hcontrol 'a data heredoc body is excluded from reaches' \
    'if ($kind[$i] eq "hd_quoted" || $kind[$i] eq "hd_delim") { $scan[$i] = ""; $i++; next }' \
    'if (0) { $scan[$i] = ""; $i++; next }' --harnesses --files tools/sub.sh -- tools/test-a.sh
  twin_text "printf 'affected: tools/sub.sh: named\\n'"
  hcontrol 'echo and printf literal arguments are excluded from reaches' \
    'next unless $hu eq "echo" || $hu eq "printf";' 'next;' --harnesses --files tools/sub.sh -- tools/test-a.sh
  twin_text 'cat >"$TMP/tools/sub.sh" <<'\''EOF'\''' 'fake' 'EOF'
  hcontrol 'an output redirection target is excluded from reaches' \
    '} elsif ($it->[0] eq "redir_out" && defined $it->[2]) {' '} elsif (0) {' --harnesses --files tools/sub.sh -- tools/test-a.sh
  # Residual grammar edge-case controls (gh-ocannl-2432).
  twin_text 'coproc NAME { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${NAME[0]}"'
  hcontrol 'coproc compound-command tracking keeps unredirected printf scanned' \
    'if ($w eq "coproc") {' 'if (0 && $w eq "coproc") {' \
    --harnesses --files tools/sub.sh -- tools/test-a.sh tools/test-c.sh
  twin_text 'exec 1<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  hcontrol 'exec <> tracking keeps subsequent printf scanned' \
    '|| ($it->[0] eq "redir_in" && $it->[1][3] =~ /\A\d*<>\z/)) {' \
    '|| 0) {' \
    --harnesses --files tools/sub.sh -- tools/test-a.sh tools/test-c.sh
  twin_text 'code=$( # )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  hcontrol 'comment skipping inside sh_skip_balanced keeps # ) from closing $(...) early' \
    'if (!$isq && !$idq && !$in_word && $c eq "#") {' \
    'if (0 && !$isq && !$idq && !$in_word && $c eq "#") {' \
    --harnesses --files tools/sub.sh -- tools/test-a.sh tools/test-c.sh
  hc_restore
  py_harness_setup
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  hcontrol 'Python __file__ placement narrows os.path.join(os.path.dirname(__file__), ...) to one owner' \
    'my ($rem, @placed) = py_placed_runs($line, $f);' 'my ($rem, @placed) = ($line);' \
    --harness-census tools/test_p.py -- \
    "$(printf 'tools/test_p.py\ttools/test_p.py\tself\t-\t-\t-')" \
    "$(printf 'tools/test_p.py\ttools/twin.py\tnames\ttools/test_p.py:2\ttwin.py\t1')"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = "hello\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  hcontrol 'Python backslash-newline string continuation exposes trailing reassignment' \
    'if (!$triple && !$was_esc) { $q = ""; $is_fstr = 0 }' 'if (!$triple) { $q = ""; $is_fstr = 0 }' \
    --harnesses --files data/twin.py -- tools/test_p.py
  py_harness_teardown
fi

# The full run, on the dune fixture: a module source no stanza lists that a
# harness declares is mapped to those legs, not UNMAPPED, and the aliases are
# what they are without the harness legs.
if harness_leg 'harness legs in the full run'; then
  mkdir -p "$repo/stubs" "$repo/stubs2" || exit 2
  cat >"$repo/tools/test-harnesses.sh" <<'STUB'
#!/usr/bin/env bash
[ "$*" = --list ] || exit 2
echo tools/test-h.sh
STUB
  printf '#!/usr/bin/env bash\n# Harness h.\n# affected-reads: stubs/* --only %s\n' "'^1:'" >"$repo/tools/test-h.sh"
  printf 'val x : int\n' >"$repo/stubs/s.mli"
  printf 'val x : int\n' >"$repo/stubs2/s.mli"
  affected --files stubs/s.mli
  if [ "$rc" = 0 ] && ! grep -q 'UNMAPPED' "$err" && grep -qxF "affected: harness: tools/test-h.sh --only '^1:'" "$err"; then
    report 0 'a module source no stanza lists that a harness declares is mapped to its legs, exit 0'
  else report 1 'a module source no stanza lists that a harness declares is mapped to its legs, exit 0' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  affected --files stubs2/s.mli
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: stubs2/s.mli' "$err" && ! grep -q 'affected: harness:' "$err"; then
    report 0 'one no harness reads stays UNMAPPED, exit 3'
  else report 1 'one no harness reads stays UNMAPPED, exit 3' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  affected --files lib/helper.ml
  # shellcheck disable=SC2086
  expect 'the aliases are unchanged by the harness legs' 0 $reached_by_core
  # The closing summary counts the harness commands (gh-ocannl-1929), and says
  # nothing of them for a change reaching none (an `.ml` no harness reads).
  hs_label='the closing summary counts the harness commands, and names none for a change reaching no harness'
  hs_none=$(grep -c 'harness' "$err")
  hs_summary() { sed -n '/^affected: [0-9]* alias(es) from /p' "$err"; }
  hs_plain=$(hs_summary)
  affected --files stubs/s.mli lib/helper.ml
  if [ "$hs_none" = 0 ] && [ -n "$hs_plain" ] && [ "$(grep -c '^affected: harness: ' "$err")" = 1 ] &&
     [ "$(hs_summary)" = "${hs_plain/ 1 changed path(s)/ 2 changed path(s)}, and 1 harness command(s), named above" ]; then
    report 0 "$hs_label"
  else report 1 "$hs_label" "an .ml alone: $hs_none harness line(s), summary [$hs_plain]; with a declared stub: $(tr '\n' '|' <"$err")"; fi
  hs_label='negative control: a summary that does not count the harness commands loses the count'
  if run_affected_mutant "$hs_label" '$n_harness++ if $f eq "harness-cmds";' '' --files stubs/s.mli lib/helper.ml; then
    if [ "$rc" = 0 ] && [ "$(hs_summary)" = "${hs_plain/ 1 changed path(s)/ 2 changed path(s)}" ]; then report_mutant 0 "$hs_label"
    else report_mutant 1 "$hs_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
  affected --harnesses --files stubs/s.mli
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = "tools/test-h.sh --only '^1:'" ]; then
    report 0 '--harnesses prints the command on stdout instead of the aliases'
  else report 1 '--harnesses prints the command on stdout instead of the aliases' "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
  # Through the public entry: no dune on PATH (this fixture has no
  # tools/opam-env.sh to find one), and a run holding the worktree's lock.
  nodune_path=
  IFS=: read -r -a path_dirs <<<"$PATH"
  for d in "${path_dirs[@]}"; do [ -x "$d/dune" ] || nodune_path=${nodune_path:+$nodune_path:}$d; done
  rc=0
  (cd "$TMP" && PATH=$nodune_path "$repo/tools/test-run.sh" affected --harnesses --files stubs/s.mli) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = "tools/test-h.sh --only '^1:'" ]; then
    report 0 'tools/test-run.sh affected --harnesses needs no dune'
  else report 1 'tools/test-run.sh affected --harnesses needs no dune' "exit $rc; [$(tr '\n' '|' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  h_self=$(printf 'tools/test-h.sh\ttools/test-h.sh\tself\t-\t-\t-')
  rc=0
  (cd "$TMP" && PATH=$nodune_path "$repo/tools/test-run.sh" affected --harness-census) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF -- "$h_self" "$out"; then report 0 'nor does --harness-census'
  else report 1 'nor does --harness-census' "exit $rc; [$(tr '\n' '|' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  rc=0
  (cd "$TMP" && PATH=$nodune_path "$repo/tools/test-run.sh" affected --files stubs/s.mli) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && grep -q 'dune not found' "$err"; then report 0 'while the alias query without one is refused'
  else report 1 'while the alias query without one is refused' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  lock=$("$repo/tools/test-run.sh" paths lock) || exit 2
  mkdir -p "$(dirname "$lock")" "$TMP/hlock" || exit 2
  mkfifo "$TMP/hlock/release" "$TMP/hlock/ready" || exit 2
  perl -e 'use Fcntl ":flock";
    my $fh; my $ok = open($fh, ">>", $ARGV[0]) && flock($fh, LOCK_EX);
    open my $ready, ">", $ARGV[1] or exit 1; print $ready ($ok ? "held\n" : "failed\n"); close $ready;
    exit 1 unless $ok;
    open my $r, "<", $ARGV[2]; <$r>;' "$lock" "$TMP/hlock/ready" "$TMP/hlock/release" &
  holder=$!
  state=
  read -r state <"$TMP/hlock/ready" || state=
  rc=0 rc2=0 rc3=0
  if [ "$state" = held ]; then
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --harness-census=tools/test-h.sh) >"$TMP/hlock/census" 2>&1 || rc3=$?
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --harnesses --files stubs/s.mli) >"$out" 2>"$err" || rc=$?
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --files stubs/s.mli) >/dev/null 2>"$TMP/hlock/err" || rc2=$?
    echo >"$TMP/hlock/release"
  else
    rc=holder-$state
  fi
  wait "$holder"
  if [ "$rc3" = 0 ] && grep -qxF -- "$h_self" "$TMP/hlock/census"; then report 0 '--harness-census=MEMBER runs while a run holds the worktree too'
  else report 1 '--harness-census=MEMBER runs while a run holds the worktree too' "exit $rc3; $(tr '\n' '|' <"$TMP/hlock/census")"; fi
  rm -rf "${TMP:?}/hlock"
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = "tools/test-h.sh --only '^1:'" ] && [ "$rc2" = 2 ]; then
    report 0 'tools/test-run.sh affected --harnesses runs while a run holds the worktree, the alias query refusing'
  else report 1 'tools/test-run.sh affected --harnesses runs while a run holds the worktree, the alias query refusing' "exit $rc, alias query $rc2; $(tr '\n' '|' <"$err")"; fi
  # The mutant must report this stub as UNMAPPED, rather than fail for another reason.
  stub_label='negative control: the harness reading it is what keeps that stub from UNMAPPED'
  if run_affected_mutant "$stub_label" 'unless (!@ix && $harness_read{$p}) {' 'unless (0) {' --files stubs/s.mli; then
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: stubs/s.mli' "$err"; then report_mutant 0 "$stub_label"
    else report_mutant 1 "$stub_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
  rm -rf "${repo:?}/stubs" "${repo:?}/stubs2" "${repo:?}/tools/test-harnesses.sh" "${repo:?}/tools/test-h.sh"
fi

# This repository's own harnesses, read as `affected --harnesses` reads them
# (dune-free, so the toolchain-free jobs can run it too): gh-ocannl-1797's two
# CI reds, the scan-case tables and stubs (gh-ocannl-1584), and the ppx the
# type check's #project legs expand through.
root=$(cd "$HERE/.." && pwd)
raffected() { # ARGS... -> $out, $err, $rc, over this repository
  rc=0
  (cd "$TMP" && PATH=$TMP/nodune:$PATH "$root/tools/affected-tests.sh" --harnesses "$@") >"$out" 2>"$err" || rc=$?
}
rhas() { # LABEL LINE: stdout carries exactly that line, exit 0, no warning
  if [ "$rc" = 0 ] && grep -qxF -- "$2" "$out" && ! grep -q '^affected: warning:' "$err"; then report 0 "$1"
  else report 1 "$1" "exit $rc; got [$(tr '\n' '|' <"$out")]; stderr: $(tr '\n' '|' <"$err")"; fi
}
if harness_leg 'isolated test addition'; then
  # Query each tracked test-suite stanza, including nested test directories.
  # The query does not read the stanza or the new module as data.
  compiler=arrayjit
  git -C "$root" ls-files 'test/**/dune' "$compiler/test/dune" >"$TMP/suite-dunes" || exit 2
  n=0 addition=isolated_2231
  while IFS= read -r stanza; do
    suite=${stanza%/dune}
    raffected --files "$stanza" "$suite/$addition.ml"
    # Independent expectations for intentional source/fixture inputs. These
    # are judgment exceptions, not a copy of the reader's computed reach;
    # a newly added suite defaults to no harnesses.
    case $suite in
      test/config) printf '%s\n' tools/test-test-run-devices.sh >"$TMP/want" ;;
      arrayjit/test) printf '%s\n' tools/test-machine-verify.sh >"$TMP/want" ;;
      *) : >"$TMP/want" ;;
    esac
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then
      report 0 "an isolated addition in $suite reaches only its intentional harness inputs"
    else report 1 "an isolated addition in $suite reaches only its intentional harness inputs" "exit $rc; $(cat "$out" "$err")"; fi
    n=$((n + 1))
  done <"$TMP/suite-dunes"
  [ "$n" -gt 0 ] || report 1 'tracked test-suite stanzas were queried' 'no stanzas found'
  operations=test/operations
  # A real read still reaches its harness; a printf fixture string does not (gh-ocannl-2380).
  mkdir -p "$hrepo/$operations" || exit 2
  : >"$hrepo/$operations/dune"
  printf '%s\n' '#!/usr/bin/env bash' "cat '$operations/dune'" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$operations/dune" "$operations/$addition.ml"
  hexpect 'cat reading the stanza file still reaches its harness' 0 tools/test-c.sh
  printf '%s\n' '#!/usr/bin/env bash' "printf '$operations/dune'" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$operations/dune" "$operations/$addition.ml"
  hexpect 'printf printing the stanza path as fixture text does not reach its harness' 0
  hc_restore
  unlink "$hrepo/$operations/dune" && rmdir "$hrepo/$operations" "$hrepo/test" || exit 2
fi

if harness_leg 'source-only reach'; then
  # gh-ocannl-2292: a source edit selects no harness that only spells its path
  # in fixture text. Fake diagnostics, trace locations and executables, table
  # labels, fixture repositories' dune files and PATH stubs spelled each of
  # these; they now use fixture-only paths and basenames. Each is spelled here
  # in two parts (`DIR/STEM EXT`), so this harness's own text names none of
  # them. Independent expectations, as in the leg above: a path defaults to
  # no harness, the judgment that none reads it; a harness that reads one
  # (a declaration included) gets its line in the case below.
  ld=lib'/dune' bd=bin'/dune' rw=tensor/row'.ml' sj=test/einsum/surjectivity'.ml'
  for path in "$sj" "$rw" "$ld" "$bd"; do printf '%s\n' "$path"; done >"$TMP/source-only"
  for src in 'tensor/tensor .ml' 'tensor/shape .ml' 'arrayjit/lib/low_level .ml' 'arrayjit/lib/autotune .ml' \
    'arrayjit/lib/metal_backend .ml' 'arrayjit/lib/backends .ml' 'arrayjit/lib/online_softmax .ml' \
    'test/support/ll_test .ml' 'test/support/generated .ml' 'test/training/cifar_conv .ml' \
    'test/training/fsm_transformer .ml' 'test/operations/online_softmax .ml' 'test/operations/env_var_deps .ml' \
    'test/operations/cc_march_census .ml' 'test/operations/cc_temp_ownership .ml' \
    'test/operations/sweep_harness_driver .ml' 'test/operations/placement_store .ml' \
    'benchmarks/test_orchestrate .py'; do
    printf '%s\n' "${src% *}${src#* }"
  done >>"$TMP/source-only"
  while IFS= read -r path; do
    raffected --files "$path"
    case $path in
      benchmarks/*.py) printf '%s\n' "tools/test-merge-build-check.sh --only '#compile-output'" >"$TMP/want" ;;
      *) : >"$TMP/want" ;;
    esac
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then report 0 "$path alone selects only the harnesses reading it"
    else report 1 "$path alone selects only the harnesses reading it" "exit $rc; got [$(tr '\n' '|' <"$out")]"; fi
  done <"$TMP/source-only"
  # gh-ocannl-2380 / gh-ocannl-2432: printf fixture strings and direct
  # truncating output-redirected fixture/stub writers stop reaching the named
  # source paths (covering direct-redirect forms of #2303's fixture lib/dune +
  # test/operations/dune writes and an inline-redirect rewrite of #2295's
  # dispatcher manifest), while variable assignments (#2295's actual
  # `local manifest=$target/tools/test-harnesses.sh` form) and non-fixture calls
  # intentionally stay fail-closed.
  od=test/operations'/dune' th=tools/test-'harnesses.sh'
  stem=${sj##*/} stem=${stem%.ml}
  mkdir -p "$hrepo/${ld%/*}" "$hrepo/${bd%/*}" "$hrepo/${rw%/*}" "$hrepo/${sj%/*}" "$hrepo/${od%/*}" || exit 2
  for f in "$ld" "$bd" "$rw" "$sj" "$od"; do : >"$hrepo/$f" || exit 2; done
  for form in \
    "$ld|a quoted diagnostic location|printf 'File \"$ld\", line 3, characters 1-20:\\n'" \
    "$ld|a fixture repository's file under a variable prefix|cat >\"\$repo/$ld\" <<'DUNE'" \
    "$ld|a direct-redirect fixture library dune (#2303)|printf '(library (name gate))\\n' >\"\$real_co/$ld\"" \
    "$od|a direct-redirect fixture operations dune (#2303)|printf '(alias (name scans))\\n' >\"\$real_co/$od\"" \
    "$th|an inline-redirect fixture dispatcher manifest (inline form of #2295)|printf 'printf \"%%s\\\\n\" tools/first.sh\\n' >\"\$target/$th\"" \
    "$rw|a trace location|printf 'debug solve_row_ineq begin \"$rw\":4164:31:\\n'" \
    "$sj|a bare basename|printf '(diff? $stem.ml $stem.ml.corrected)\\n'" \
    "$bd|a PATH stub|cat >\"\$TMP/$bd\" <<'SH'"; do
    IFS='|' read -r path what text <<<"$form"
    printf '%s\n' '#!/usr/bin/env bash' "$text" >"$hrepo/tools/test-c.sh"
    haffected --harnesses --files "$path"
    hexpect "$what no longer reaches its harness ($path)" 0
    haffected --harness-census tools/test-c.sh
    hexpect "and the census records only self for $what ($path)" 0 \
      "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')"
  done
  printf '%s\n' '#!/usr/bin/env bash' \
    "local manifest=\$target/$th" \
    'printf '\''printf "%%s\\n" tools/first.sh\n'\'' >"$manifest"' >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$th"
  hexpect "fail-closed: #2295's variable-assigned manifest path still reaches its harness ($th)" 0 tools/test-c.sh
  printf '%s\n' '#!/usr/bin/env bash' "finish('./$stem.exe', b + 'test', 6, [])" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$sj"
  hexpect "the module's executable in a non-fixture call still reaches its harness ($sj)" 0 tools/test-c.sh
  hc_restore
  for f in "$ld" "$bd" "$rw" "$sj" "$od"; do unlink "$hrepo/$f" || exit 2; done
  rmdir "$hrepo/${ld%/*}" "$hrepo/${bd%/*}" "$hrepo/${rw%/*}" "$hrepo/${sj%/*}" "$hrepo/${od%/*}" "$hrepo/test" || exit 2
fi

if harness_leg 'harness legs of this repository'; then
  raffected --files tools/test-run.sh
  rhas 'tools/test-run.sh reaches a member of its harness whole' tools/test-test-run-bisect.sh
  raffected --files benchmarks/fixture_digest.py
  rhas 'benchmarks/fixture_digest.py reaches the harness probing it' benchmarks/test-check-box.sh
  raffected --files tools/typecheck-scan-cases.sh
  rhas 'the scan-case type check reaches its harness whole' tools/test-typecheck-scan-cases.sh
  # Two owners of one basename (gh-ocannl-2342), spelled in two parts so this
  # harness's own text names neither: the driver harness copies the one beside
  # it (`$here/NAME`), never the summary's golden test of the same name.
  gs=gh1133_summary'.py'
  raffected --files "benchmarks/$gs"
  rhas "benchmarks/$gs reaches the harness copying it" benchmarks/test-gh1133-cells.sh
  raffected --files "test/operations/$gs"
  if [ "$rc" = 0 ] && ! grep -qxF benchmarks/test-gh1133-cells.sh "$out"; then
    report 0 "test/operations/$gs, its namesake, does not"
  else report 1 "test/operations/$gs, its namesake, does not" "exit $rc; got [$(tr '\n' '|' <"$out")]"; fi
  # The tables --stubbed checks, found as tools/typecheck-scan-cases.sh finds
  # them: each companion under scan_case_stubs names its table beside it.
  n=0
  for stub in "$root"/test/operations/scan_case_stubs/*; do
    [ -f "$stub" ] || continue
    rel=${stub#"$root"/} name=${stub##*/}
    n=$((n + 1))
    raffected --files "$rel"
    printf '%s\n' "tools/test-affected-tests.sh --only '^harness legs of this repository\$'" \
      "tools/test-typecheck-scan-cases.sh --only '^(1|10):'" >"$TMP/want"
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then
      report 0 "the stub $name reaches the legs over the repository tables and this leg, and nothing else"
    else report 1 "the stub $name reaches the legs over the repository tables and this leg, and nothing else" "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
    raffected --files "test/operations/${name%.*}.ml"
    rhas "its table ${name%.*}.ml reaches those legs" "tools/test-typecheck-scan-cases.sh --only '^(1|10):'"
  done
  [ "$n" -ge 1 ] || report 1 'the repository has stubbed scan-case tables' 'none under test/operations/scan_case_stubs'
  # The ppx the #project legs expand their arms through, every module of its
  # stanza: read from there, since a module path spelled here would reach this
  # harness too, and a ppx module outside the declaration's glob must show.
  ppx_modules=$(sed -n '/(name ppx_ocannl)/,/(modules /s/^ (modules \([^)]*\)).*/\1/p' "$root/tensor/dune")
  [ -n "$ppx_modules" ] || report 1 'tensor/dune lists the ppx modules' 'no (modules ...) line in the ppx_ocannl stanza'
  for m in $ppx_modules; do
    raffected --files "tensor/$m.ml"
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

# The probe (gh-ocannl-1541): dune is handed each alias rule as a target rule
# of its own (a twin) in a scratch copy, so what an alias action reads is
# dune's answer, and a dune-file edit is compared rule by rule across
# revisions. The fixtures below hold one shape per form the hand readers of
# staging#1336 misread; each leg asks for the exact list.
unset OCANNL_TOOL_AFFECTED_PROBE
mkdir -p "$repo/p1" "$repo/p2" "$repo/p5" "$repo/p3/s1" "$repo/p3/s2" "$repo/p4" || exit 2
printf '(lang dune 3.20)\n(using directory-targets 0.1)\n' >"$repo/dune-project"
for f in cfg/ws.txt p1/inc.txt p1/chd.txt p1/tch.txt p1/blk.txt 'p1/#' p1/hs.txt p1/hb.txt p1/hl.txt p2/p2in.txt; do
  : >"$repo/$f" || exit 2
done
printf '(inc.txt)\n' >"$repo/p1/deps.sexp"
# Alias actions dune evaluates for the twins: a root-prefixed path, an
# (:include)d dependency list (whose additions `dune rules` does not print:
# blind), nested and templated chdir, a block string, Dune's own reading of
# `#;` (an atom `#`, then a comment), a directory target beside an alias, and
# a helper alias between a per-test alias and its input, by a rule and by an
# (alias) stanza.
cat >"$repo/p1/dune" <<'DUNE'
(rule (alias runtest-wsroot) (deps %{workspace_root}/cfg/ws.txt) (action (progn)))
(rule (alias runtest-incdeps) (deps (:include deps.sexp)) (action (progn)))
(rule (alias runtest-chdir) (action (chdir %{workspace_root} (chdir p1 (run cat %{dep:chd.txt})))))
(rule (alias runtest-tchdir) (action (chdir %{env:P1_DIR=.} (run cat %{dep:tch.txt}))))
(rule (alias runtest-block) (action (system "\| cat %{dep:blk.txt}
  )))
(rule (alias runtest-hashsemi) (deps hs.txt #;hb.txt
 ) (action (progn)))
(rule (alias runtest-dirt) (targets (dir gendir)) (action (system "mkdir -p gendir && cat %{dep:hb.txt} > gendir/x")))
(rule (alias helper) (deps hl.txt) (action (progn)))
(rule (alias runtest-viahelper) (deps (alias helper)) (action (progn)))
(alias (name runtest-viastanza) (deps (alias helper)))
DUNE
# A directory holding a stanza the converter does not model: its aliases stay blind.
cat >"$repo/p2/dune" <<'DUNE'
(cram)
(rule (alias runtest-p2blind) (deps p2in.txt) (action (progn)))
DUNE
cat >"$repo/p3/dune" <<'DUNE'
(test (name pa) (modules pa))
(test (name pb) (modules pb))
(rule (target made3.txt) (action (with-stdout-to %{target} (echo m))))
(rule (alias runtest-reads3) (action (cat %{dep:made3.txt})))
(rule (alias runtest-act3) (action (echo a)))
(rule (alias runtest-blk3) (action (system "\| echo a
  )))
(executable (name lk) (modules lk) (link_deps made3.txt))
(rule (alias runtest-lk) (action (run %{exe:lk.exe})))
(rule (alias runtest-dirt3) (targets (dir gd3)) (action (system "mkdir -p gd3")))
(rule (alias h3) (action (echo h)))
(rule (alias runtest-needh3) (deps (alias h3)) (action (progn)))
(alias (name h4) (deps h4.txt))
(rule (alias runtest-needh4) (deps (alias h4)) (action (progn)))
(alias (name runtest-viah4) (deps (alias h4)))
(rule (alias runtest-two) (targets two1.txt) (action (with-stdout-to two1.txt (echo 1))))
(rule (alias runtest-two) (targets two2.txt) (action (with-stdout-to two2.txt (echo 2))))
(subdir s1 (rule (alias runtest-sx) (action (echo x))))
DUNE
printf '; nothing here but the subdir stanzas of p3/dune\n' >"$repo/p3/s1/dune"
printf '; nothing here but the subdir stanzas of p3/dune\n' >"$repo/p3/s2/dune"
for m in pa pb lk; do printf 'let () = ()\n' >"$repo/p3/$m.ml"; done
: >"$repo/p3/h4.txt"
: >"$repo/p3/h4b.txt"
: >"$repo/p3/pa.expected"
: >"$repo/p3/pb.expected"
# An alias rule the converter does not rewrite (an (:include)), beside one it does.
cat >"$repo/p5/dune" <<'DUNE'
(rule (alias runtest-inc5) (deps (:include inc5.sexp)) (action (progn)))
(rule (alias runtest-p5ok) (action (echo ok)))
DUNE
printf '()\n' >"$repo/p5/inc5.sexp"
# A scan reading p3's dune file, and a sibling test it does not concern.
cat >"$repo/p4/dune" <<'DUNE'
(rule (target dscan.actual) (deps %{project_root}/p3/dune) (action (with-stdout-to %{target} (echo s))))
(rule (alias runtest-dscan) (action (diff dscan.expected dscan.actual)))
(test (name p4t) (modules p4t))
DUNE
printf 'let () = ()\n' >"$repo/p4/p4t.ml"
printf 's\n' >"$repo/p4/dscan.expected"
: >"$repo/p4/p4t.expected"
git_q add -A && git_q commit -qm probe-fixture || exit 2
probe_blind='@p2/runtest-p2blind @p1/runtest-incdeps @p5/runtest-inc5'
p3_all='@p3/runtest-act3 @p3/runtest-blk3 @p3/runtest-dirt3 @p3/runtest-lk @p3/runtest-needh3 @p3/runtest-needh4 @p3/runtest-pa
  @p3/runtest-pb @p3/runtest-reads3 @p3/runtest-two @p3/runtest-viah4 @p3/s1/runtest-sx'
probe_restore() { git_q reset -q --hard && git_q clean -qfdx -- p1 p2 p3 p4 p5 p6; }

if harness_leg 'probe alias actions'; then
  for pair in cfg/ws.txt:runtest-wsroot p1/chd.txt:runtest-chdir p1/tch.txt:runtest-tchdir p1/blk.txt:runtest-block \
              'p1/#:runtest-hashsemi' p1/hs.txt:runtest-hashsemi p1/hb.txt:runtest-dirt; do
    affected --files "${pair%%:*}"
    # A non-build input reaches the blind ones as well.
    # shellcheck disable=SC2086
    expect "an alias action reading ${pair%%:*} as dune evaluates it lists @p1/${pair#*:}" 0 "@p1/${pair#*:}" $probe_blind
  done
  # A blind alias still reads what dune does print: the list it includes.
  affected --files p1/deps.sexp
  # shellcheck disable=SC2086
  expect 'an alias action reading p1/deps.sexp lists @p1/runtest-incdeps, blind or not' 0 $probe_blind
  affected --files p1/hl.txt
  # shellcheck disable=SC2086
  expect 'a helper alias between per-test aliases and their input lists them, by a rule and by an (alias) stanza' 0 \
    @p1/runtest-viahelper @p1/runtest-viastanza $probe_blind
  affected --files p1/inc.txt
  # shellcheck disable=SC2086
  expect 'what an (:include) adds, which dune rules does not print, leaves its alias blind' 0 $probe_blind
  if grep -q 'blind because a rule of p1/dune with a :include' "$err"; then report 0 'a blind alias says why on stderr'
  else report 1 'a blind alias says why on stderr' "$(cat "$err")"; fi
fi
if harness_leg 'probe library and data'; then
  affected --files lib/helper.ml
  expect 'with the probe, a library module reaches what reads or links it, and no alias whose action reads nothing' 0 \
    @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-scan @t2/runtest-scenario_x \
    @t2/slow-gen @t5/slow-usesh
  affected --files fx.opam
  # shellcheck disable=SC2086
  expect 'a (package) dependency is read through what dune installs for it (its alias, or from 3.25 its staged files)' 0 \
    @t1/runtest-t_mid-blind @t2/runtest-needs_pkg @t2/runtest-pkg $probe_blind
  affected --files docs/other.md
  # shellcheck disable=SC2086
  expect 'with the probe, a file no rule reads lists only the blind aliases' 0 $probe_blind
  affected --files p2/p2in.txt
  # shellcheck disable=SC2086
  expect 'a directory with a stanza the converter does not model keeps its aliases blind' 0 $probe_blind
  affected --files t6/extra.inc
  # shellcheck disable=SC2086
  expect 'an included fragment, rewritten in the probe, still reaches every directory including it' 0 \
    @t6/runtest-dyn @t6/runtest-inc @t7/runtest-g7 @t7/runtest-inc $probe_blind
fi
probe_edit() { # PERL-SUBSTITUTION: edit p3/dune in place, uncommitted
  EDIT=$1 perl -0pi -e 'BEGIN { $n = 0 } $n += eval $ENV{EDIT}; END { exit($n ? 0 : 1) }' "$repo/p3/dune" ||
    { report 1 "probe fixture edit did not apply: $1"; return 1; }
}
p3_scan=@p4/runtest-dscan
probe_leg() { # LABEL EXPECTED-WORDS: run `affected HEAD` on the edited tree, then restore it
  local label=$1 want=$2
  affected HEAD
  # shellcheck disable=SC2086
  expect "$label" 0 $want
  probe_restore
}
if harness_leg 'probe dune edits'; then
  # One new test stanza: without the probe its whole directory (and those
  # beneath it); with it, the test and the scan reading the dune file.
  printf '(test (name pc) (modules pc))\n' >>"$repo/p3/dune"
  printf 'let () = ()\n' >"$repo/p3/pc.ml"
  OCANNL_TOOL_AFFECTED_PROBE=0 affected HEAD
  # shellcheck disable=SC2086
  expect 'without the probe, one new test stanza lists its whole directory' 0 $p3_all @p3/runtest-pc $p3_scan
  probe_leg 'with the probe, one new test stanza lists that test and the scan reading the dune file' "@p3/runtest-pc $p3_scan"
  # Preprocessed tests are omitted by `dune describe workspace`; their
  # generated rules must still have the owner declared by the compared forms.
  printf '(test (name pc) (modules pc) (preprocess (action (cat %%{input-file}))))\n' >>"$repo/p3/dune"
  printf 'let unused = ()\n' >"$repo/p3/pc.ml"
  printf 'val unused : unit\n' >"$repo/p3/pc.mli"
  # Its shipping list (a new preprocessed test reaches only its alias and the
  # dune reader) is the first check of the control.
  # shellcheck disable=SC2086
  reach_control 'literal test module ownership is what scopes new preprocessing rules' \
    'my $mods = dfield($x->[0], "modules") // $r->{names};' 'my $mods = [];' \
    HEAD -- @p3/runtest-pc $p3_scan -- $p3_all @p3/runtest-pc $p3_scan
  probe_restore
  probe_edit 's/\(modules pa\)/(modules pa extra) (preprocess (action (cat %{input-file})))/' && {
    printf 'let unused = ()\n' >"$repo/p3/extra.ml"
    affected HEAD
    expect 'a new module in an existing preprocessed test still reaches its owner and dune reader' 0 @p3/runtest-pa "$p3_scan"
    probe_restore
  }
  # A preprocessing-looking rule with no declared owner keeps the fail-safe.
  printf '(rule (target stray.pp.ml) (action (with-stdout-to %%{target} (echo x))))\n' >>"$repo/p3/dune"
  probe_leg 'an ownerless preprocessing rule keeps the whole directory' "$p3_all $p3_scan"
  probe_edit 's/\(echo a\)\)\)/(echo b)))/' &&
    probe_leg 'an action-only edit lists the alias whose action it is' "@p3/runtest-act3 $p3_scan"
  probe_edit 's/\(test \(name pa\) \(modules pa\)\)/(test (name pa) (modules pa) (flags (:standard -w -a)))/' &&
    probe_leg 'a flags edit lists the stanza'"'"'s own alias' "@p3/runtest-pa $p3_scan"
  probe_edit 's/"\\\| echo a\n/"\\| echo \\\\a\n/' &&
    probe_leg 'an edit inside a block string lists the alias whose action it is' "@p3/runtest-blk3 $p3_scan"
  probe_edit 's/\(echo a\)\)\)/(echo "a")))/' &&
    probe_leg 'a quotation-only edit dune reads the same lists only the scan reading the file' "$p3_scan"
  probe_edit 's/\A/; a comment\n/' &&
    probe_leg 'a comment-only edit lists only the scan reading the file (the two probe roots compare equal)' "$p3_scan"
  probe_edit 's/\(system "mkdir -p gd3"\)/(system "mkdir -p gd3 && :")/' &&
    probe_leg 'a rule with an alias and a directory target lists its alias' "@p3/runtest-dirt3 $p3_scan"
  probe_edit 's/\(echo h\)/(echo g)/' &&
    probe_leg 'an edit to a helper alias lists the per-test aliases needing it' "@p3/runtest-needh3 $p3_scan"
  probe_edit 's/\(deps h4\.txt\)/(deps h4b.txt)/' &&
    probe_leg 'a dependency edit to a helper (alias) stanza lists the aliases needing it, by a rule and by an (alias) stanza' \
      "@p3/runtest-needh4 @p3/runtest-viah4 $p3_scan"
  probe_edit 's/\(echo m\)/(echo n)/ + s/\(echo a\)\)\)/(echo b)))/' &&
    probe_leg 'a visible rule edit beside an alias-action edit lists both' "@p3/runtest-act3 @p3/runtest-reads3 @p3/runtest-lk $p3_scan"
  probe_edit 's/\(test \(name pb\) \(modules pb\)\)/(test (name pd) (modules pd))/' && git_q mv p3/pb.ml p3/pd.ml &&
    git_q mv p3/pb.expected p3/pd.expected &&
    probe_leg 'a renamed test, which the old dune file cannot describe beside the new sources, keeps the whole directory' \
      "$(echo "$p3_all" | sed 's|@p3/runtest-pb|@p3/runtest-pd|') $p3_scan $probe_blind"
  probe_edit 's/\(rule \(alias runtest-two\) \(targets two2\.txt\)[^\n]*\n//' &&
    probe_leg 'a removed target rule lists the alias that owned it on the old side' "@p3/runtest-two $p3_scan"
  perl -0pi -e 's/\(echo ok\)/(echo okay)/; s/\(action \(progn\)\)\)/(action (echo i)))/' "$repo/p5/dune"
  affected HEAD
  # shellcheck disable=SC2086
  expect 'a changed rule the probe does not describe keeps the whole directory' 0 @p5/runtest-inc5 @p5/runtest-p5ok
  if grep -q 'p5/dune: its whole directory, because a changed (rule) the probe does not describe' "$err"; then
    report 0 'a dune file kept whole for an undescribed rule says why'
  else report 1 'a dune file kept whole for an undescribed rule says why' "$(cat "$err")"; fi
  probe_restore
  probe_edit 's/\(rule \(alias runtest-two\) \(targets two2\.txt\)/(rule (alias runtest-dirt3) (targets two2.txt)/' &&
    probe_leg 'a target rule moved from one alias to another lists both' "@p3/runtest-dirt3 @p3/runtest-two $p3_scan"
  # What dune cannot answer keeps the whole directory.
  probe_edit 's/\z/(env (_ (env-vars (P3 x))))\n/' &&
    probe_leg 'a changed (env) stanza keeps the reach of its whole directory' "$p3_all $p3_scan"
  probe_edit 's/\(subdir s1 /(subdir s2 /' &&
    probe_leg 'a stanza moved between (subdir) wrappers keeps the reach of the whole directory' \
      "$(echo "$p3_all" | sed 's|@p3/s1/runtest-sx|@p3/s2/runtest-sx|') $p3_scan"
  printf '(test (name pc) (modules pc))\n' >>"$repo/p3/dune"
  printf 'let () = ()\n' >"$repo/p3/pc.ml"
  affected --files p3/dune
  # shellcheck disable=SC2086
  expect '--files names no revision, so a dune file keeps its whole directory' 0 $p3_all @p3/runtest-pc $p3_scan
  if grep -q 'its whole directory, because --files names no revision' "$err"; then report 0 'a dune file kept whole says why'
  else report 1 'a dune file kept whole says why' "$(cat "$err")"; fi
  probe_restore
fi
leg_probe_merged_tree_dune_edits() {
  # gh-ocannl-2564: on a verified conflict-free two-parent merge (`MB..HEAD^2` inside the merged
  # tree, as `merge-build-check.sh` runs), compare changed dune files against `HEAD^1` rather than
  # falling back to the whole directory when base also edited the same dune file.
  local saved_repo=$repo mrepo=$TMP/merge-dune merge_out=
  local pre_mb mb pr_a base_a base_b pr_e base_e base_alone oct_commit
  local pr_c base_c conflict_tree conflict_commit
  local ops_merged_all='@ops/runtest-shared @ops/runtest-t1 @ops/runtest-t2 @ops/runtest-t3 @ops/runtest-t_base @ops/runtest-t_pr'
  local ops_base_all='@ops/runtest-shared @ops/runtest-t1 @ops/runtest-t2 @ops/runtest-t3 @ops/runtest-t_base'
  local ops_orig_all='@ops/runtest-shared @ops/runtest-t1 @ops/runtest-t2 @ops/runtest-t3'

  mfail() {
    repo=$saved_repo
    rm -rf "$mrepo"
    harness_abandon "$1"
  }
  m_merge() { # BRANCH BASE_REF PR_REF MSG
    git_q checkout -qb "$1" "$2" >/dev/null 2>&1 || { mfail "checkout -b $1 from $2 failed"; return 1; }
    if ! merge_out=$(git_q merge --no-ff -m "$4" "$3" 2>&1); then
      mfail "merge $4 failed: $merge_out"
      return 1
    fi
  }

  rm -rf "$mrepo" && mkdir -p "$mrepo/tools" "$mrepo/ops" "$mrepo/other" || { mfail 'mkdir merge fixture failed'; return; }
  cp "$saved_repo/tools/affected-tests.sh" "$saved_repo/tools/dune-sexp.pl" "$mrepo/tools/" || { mfail 'cp affected-tests.sh failed'; return; }
  repo=$mrepo
  printf '(lang dune 3.20)\n(name mfx)\n' >"$mrepo/dune-project"
  printf 'init\n' >"$mrepo/mfx_note.txt"
  cat >"$mrepo/ops/dune" <<'DUNE'
(test (name t1) (modules t1))
(test (name t2) (modules t2))
(test (name t3) (modules t3))
(test
 (name shared)
 (modules shared)
 (deps a.txt)
 (locks l0)
 (flags (:standard)))
DUNE
  cat >"$mrepo/other/dune" <<'DUNE'
(test (name o1) (modules o1))
(test (name o2) (modules o2))
DUNE
  for f in ops/t1.ml ops/t2.ml ops/t3.ml ops/shared.ml ops/t_base.ml ops/t_pr.ml other/o1.ml other/o2.ml other/o_base.ml; do
    printf 'let () = ()\n' >"$mrepo/$f"
  done
  for f in ops/t1.expected ops/t2.expected ops/t3.expected ops/shared.expected ops/t_base.expected ops/t_pr.expected \
    ops/a.txt ops/b.txt other/o1.expected other/o2.expected other/o_base.expected; do
    : >"$mrepo/$f"
  done
  git_q init -q && git_q config --local core.autocrlf false && mutant_ignored "$mrepo" &&
    git_q add -A && git_q commit -qm pre-mb || { mfail 'init pre-mb failed'; return; }
  pre_mb=$(git_q rev-parse HEAD) || { mfail 'rev-parse pre_mb failed'; return; }
  printf 'mb\n' >>"$mrepo/mfx_note.txt"
  git_q add mfx_note.txt && git_q commit -qm merge-base || { mfail 'commit merge-base failed'; return; }
  mb=$(git_q rev-parse HEAD) || { mfail 'rev-parse mb failed'; return; }
  # PR branch (a): adds disjoint stanza t_pr at bottom of ops/dune (only ops/dune changes).
  git_q checkout -qb pr-a "$mb" >/dev/null 2>&1 || { mfail 'checkout pr-a failed'; return; }
  printf '(test (name t_pr) (modules t_pr))\n' >>"$mrepo/ops/dune"
  git_q add ops/dune && git_q commit -qm pr-a || { mfail 'commit pr-a failed'; return; }
  pr_a=$(git_q rev-parse HEAD) || { mfail 'rev-parse pr_a failed'; return; }
  # Base branch (a): adds disjoint stanza t_base at top of ops/dune.
  git_q checkout -qb base-a "$mb" >/dev/null 2>&1 || { mfail 'checkout base-a failed'; return; }
  perl -0pi -e 's/\A/(test (name t_base) (modules t_base))\n/' "$mrepo/ops/dune" || { mfail 'edit base-a failed'; return; }
  git_q add ops/dune && git_q commit -qm base-a || { mfail 'commit base-a failed'; return; }
  base_a=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_a failed'; return; }
  # Base branch (b): also edits other/dune on the base side only.
  git_q checkout -qb base-b "$base_a" >/dev/null 2>&1 || { mfail 'checkout base-b failed'; return; }
  printf '(test (name o_base) (modules o_base))\n' >>"$mrepo/other/dune"
  git_q add other/dune && git_q commit -qm base-b || { mfail 'commit base-b failed'; return; }
  base_b=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_b failed'; return; }
  # Side branch for octopus merge boundary test.
  git_q checkout -qb side3 "$mb" >/dev/null 2>&1 || { mfail 'checkout side3 failed'; return; }
  printf 'side3\n' >>"$mrepo/mfx_note.txt"
  git_q add mfx_note.txt && git_q commit -qm side3 || { mfail 'commit side3 failed'; return; }
  # PR + Base branches (e): edit disjoint lines of the same `shared` stanza in ops/dune.
  git_q checkout -qb pr-e "$mb" >/dev/null 2>&1 || { mfail 'checkout pr-e failed'; return; }
  perl -0pi -e 's/\(flags \(:standard\)\)/(flags (:standard -w -a))/' "$mrepo/ops/dune" || { mfail 'edit pr-e failed'; return; }
  git_q add ops/dune && git_q commit -qm pr-e || { mfail 'commit pr-e failed'; return; }
  pr_e=$(git_q rev-parse HEAD) || { mfail 'rev-parse pr_e failed'; return; }
  git_q checkout -qb base-e "$mb" >/dev/null 2>&1 || { mfail 'checkout base-e failed'; return; }
  perl -0pi -e 's/\(deps a\.txt\)/(deps a.txt b.txt)/' "$mrepo/ops/dune" || { mfail 'edit base-e failed'; return; }
  git_q add ops/dune && git_q commit -qm base-e || { mfail 'commit base-e failed'; return; }
  base_e=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_e failed'; return; }
  # Conflict branches: both edit the same flags line of `shared`; PR also edits mfx_note.txt.
  git_q checkout -qb base-c "$mb" >/dev/null 2>&1 || { mfail 'checkout base-c failed'; return; }
  perl -0pi -e 's/\(flags \(:standard\)\)/(flags (:standard -w -1))/' "$mrepo/ops/dune" || { mfail 'edit base-c failed'; return; }
  git_q add ops/dune && git_q commit -qm base-c || { mfail 'commit base-c failed'; return; }
  base_c=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_c failed'; return; }
  git_q checkout -qb pr-c "$mb" >/dev/null 2>&1 || { mfail 'checkout pr-c failed'; return; }
  perl -0pi -e 's/\(flags \(:standard\)\)/(flags (:standard -w -2))/' "$mrepo/ops/dune" || { mfail 'edit pr-c failed'; return; }
  printf 'pr-c\n' >>"$mrepo/mfx_note.txt"
  git_q add ops/dune mfx_note.txt && git_q commit -qm pr-c || { mfail 'commit pr-c failed'; return; }
  pr_c=$(git_q rev-parse HEAD) || { mfail 'rev-parse pr_c failed'; return; }

  # (a) Disjoint stanzas on base and PR in one dune file: only PR stanza reached, not CROSS-CUTTING.
  m_merge merge-a "$base_a" "$pr_a" merge-a || return
  affected "$mb..$pr_a"
  trailer
  expect '(a) merged dune with disjoint base/PR stanzas reaches only the PR stanza' 0 @ops/runtest-t_pr
  if [ "$verdict" = ok ] && grep -q "^affected: ops/dune: compared with HEAD\^1 (${base_a:0:8}): " "$err"; then
    report 0 '(a) verdict is ok (not CROSS-CUTTING) and stderr names HEAD^1'
  else
    report 1 '(a) verdict is ok (not CROSS-CUTTING) and stderr names HEAD^1' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi

  # (c) Negative control: disabling the HEAD^1 merge arm falls back to the whole directory.
  # shellcheck disable=SC2086
  reach_control '(c) comparing a merged dune file against HEAD^1 is what keeps disjoint base drift per-stanza' \
    'elif [ -n "$merge_p1" ] && git cat-file blob "HEAD:$f" >"$tmp/head-dune" 2>/dev/null && cmp -s "$tmp/head-dune" "$f"; then' \
    'elif false && [ -n "$merge_p1" ] && git cat-file blob "HEAD:$f" >"$tmp/head-dune" 2>/dev/null && cmp -s "$tmp/head-dune" "$f"; then' \
    "$mb..$pr_a" -- @ops/runtest-t_pr -- $ops_merged_all
  if [ "$self_check" = 0 ]; then
    trailer
    if [ "$verdict" = cross-cutting ] && grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err"; then
      report 0 '(c) disabling the merge arm triggers CROSS-CUTTING with the existing mismatch reason'
    else
      report 1 '(c) disabling the merge arm triggers CROSS-CUTTING with the existing mismatch reason' "verdict=$verdict; $(tr '\n' '|' <"$err")"
    fi
  fi

  # (d) Dirty worktree (uncommitted edit differs from HEAD:f): whole directory with reason.
  printf '; dirty\n' >>"$mrepo/ops/dune"
  affected "$mb..$pr_a"
  trailer
  # shellcheck disable=SC2086
  expect '(d) uncommitted edit in merged dune file falls back to whole directory' 0 $ops_merged_all
  if [ "$verdict" = cross-cutting ] && grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err"; then
    report 0 '(d) dirty worktree reports CROSS-CUTTING and mismatch reason'
  else
    report 1 '(d) dirty worktree reports CROSS-CUTTING and mismatch reason' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi
  git_q checkout -q -- ops/dune || { mfail 'restore ops/dune failed'; return; }

  # Boundary: non-merge-base old_rev keeps today's guard.
  affected "$pre_mb..$pr_a"
  # shellcheck disable=SC2086
  expect 'non-merge-base old_rev keeps today'"'"'s whole-directory guard' 0 $ops_merged_all
  if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err" &&
     ! grep -q 'compared with HEAD\^1' "$err"; then
    report 0 'non-merge-base old_rev does not use HEAD^1'
  else
    report 1 'non-merge-base old_rev does not use HEAD^1' "$(tr '\n' '|' <"$err")"
  fi

  # (f) Synthetic base-alone shared-red commit (same two parents, HEAD^{tree} == HEAD^1^{tree}):
  # excluded so the base-alone build does not under-reach.
  base_alone=$(git_q commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'base alone') || { mfail 'commit-tree base_alone failed'; return; }
  git_q checkout -q --detach "$base_alone" || { mfail 'checkout base_alone failed'; return; }
  affected "$mb..$pr_a"
  # shellcheck disable=SC2086
  expect 'synthetic base-alone shared-red commit keeps whole-directory reach' 0 $ops_base_all
  if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err" &&
     ! grep -q 'compared with HEAD\^1' "$err"; then
    report 0 'synthetic base-alone commit reports existing mismatch reason and skips HEAD^1'
  else
    report 1 'synthetic base-alone commit reports existing mismatch reason and skips HEAD^1' "$(tr '\n' '|' <"$err")"
  fi

  # Boundary: conflict-resolved merge keeping HEAD^1's ops/dune alongside PR's mfx_note.txt
  # (HEAD^{tree} != HEAD^1^{tree}) must fail closed to whole-directory reach.
  git_q checkout -q --detach "$base_c" || { mfail 'checkout base_c failed'; return; }
  git_q checkout -q "$pr_c" -- mfx_note.txt || { mfail 'checkout pr_c mfx_note.txt failed'; return; }
  conflict_tree=$(git_q write-tree) || { mfail 'write-tree conflict_tree failed'; return; }
  conflict_commit=$(git_q commit-tree "$conflict_tree" -p "$base_c" -p "$pr_c" -m 'conflict resolved keeping HEAD^1 ops/dune') || { mfail 'commit-tree conflict_commit failed'; return; }
  git_q checkout -q --detach "$conflict_commit" || { mfail 'checkout conflict_commit failed'; return; }
  # shellcheck disable=SC2086
  reach_control 'verifying HEAD^{tree} == git merge-tree --write-tree keeps conflict-resolved merges from omitting tests' \
    'if [ "$head_tree" = "$clean_tree" ]; then' 'if true; then' \
    "$mb..$pr_c" -- $ops_orig_all --
  if [ "$self_check" = 0 ]; then
    affected "$mb..$pr_c"
    if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_c's" "$err" &&
       ! grep -q 'compared with HEAD\^1' "$err"; then
      report 0 'conflict-resolved merge reports existing mismatch reason and skips HEAD^1'
    else
      report 1 'conflict-resolved merge reports existing mismatch reason and skips HEAD^1' "$(tr '\n' '|' <"$err")"
    fi
  fi

  # Boundary: octopus merge (3 parents) keeps today's guard. Constructed with commit-tree so it
  # does not depend on Git's octopus merge strategy.
  oct_commit=$(git_q commit-tree 'merge-a^{tree}' -p "$base_a" -p "$pr_a" -p side3 -m 'octopus merge') || { mfail 'commit-tree octopus failed'; return; }
  git_q checkout -q --detach "$oct_commit" || { mfail 'checkout octopus failed'; return; }
  affected "$mb..$pr_a"
  # shellcheck disable=SC2086
  expect 'octopus merge (3 parents) keeps today'"'"'s whole-directory guard' 0 $ops_merged_all
  if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err" &&
     ! grep -q 'compared with HEAD\^1' "$err"; then
    report 0 'octopus merge does not use HEAD^1'
  else
    report 1 'octopus merge does not use HEAD^1' "$(tr '\n' '|' <"$err")"
  fi

  # (b) Second dune file edited only on the base side reaches nothing.
  m_merge merge-b "$base_b" "$pr_a" merge-b || return
  affected "$mb..$pr_a"
  trailer
  expect '(b) base-only edit to a second dune file reaches nothing' 0 @ops/runtest-t_pr
  if [ "$verdict" = ok ] && grep -q "^affected: ops/dune: compared with HEAD\^1 (${base_b:0:8}): " "$err" &&
     ! grep -q 'other/dune' "$err"; then
    report 0 '(b) verdict is ok and stderr names HEAD^1 for ops/dune only'
  else
    report 1 '(b) verdict is ok and stderr names HEAD^1 for ops/dune only' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi

  # (e) Base and PR edit disjoint lines of the same stanza: only that stanza's test is reached.
  m_merge merge-e "$base_e" "$pr_e" merge-e || return
  affected "$mb..$pr_e"
  trailer
  expect '(e) disjoint edits to the same stanza on base and PR reach only that stanza'"'"'s test' 0 @ops/runtest-shared
  if [ "$verdict" = ok ] && grep -q "^affected: ops/dune: compared with HEAD\^1 (${base_e:0:8}): " "$err"; then
    report 0 '(e) same-stanza disjoint merge verdict is ok and names HEAD^1'
  else
    report 1 '(e) same-stanza disjoint merge verdict is ok and names HEAD^1' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi

  repo=$saved_repo
  rm -rf "$mrepo"
}
harness_leg_run 'probe merged-tree dune edits' leg_probe_merged_tree_dune_edits
if harness_leg 'probe library split'; then
  # A dune-only split (gh-ocannl-1651): `moved` leaves library big for a new library small, which
  # big links, and no module text changes. Both stanzas are reached by their modules, not as a
  # whole: what names Big or Moved ranks first, what only links big is link-only. The tests live
  # in a directory of their own, as the repository's do: an executable beside a split library has
  # a link rule the comparison sees change, and is reached as a whole.
  mkdir -p "$repo/p7/t" || exit 2
  printf '(library (name big) (modules big moved))\n' >"$repo/p7/dune"
  printf '(test (name p7a) (modules p7a) (libraries big))\n(test (name p7b) (modules p7b) (libraries big))\n(test (name p7c) (modules p7c) (libraries big))\n' \
    >"$repo/p7/t/dune"
  printf 'let f () = ()\n' >"$repo/p7/big.ml"
  printf 'let g () = ()\n' >"$repo/p7/moved.ml"
  printf 'let () = Big.f ()\n' >"$repo/p7/t/p7a.ml"
  printf 'let () = Moved.g ()\n' >"$repo/p7/t/p7b.ml"
  printf 'let () = ()\n' >"$repo/p7/t/p7c.ml"
  for t in p7a p7b p7c; do : >"$repo/p7/t/$t.expected"; done
  git_q add -A p7 && git_q commit -qm split-fixture || exit 2
  split_to() { # BIG-EXTRA: rewrite p7/dune with moved split out, BIG-EXTRA added to big's fields
    printf '(library (name big) (modules big) (libraries small)%s)\n(library (name small) (modules moved))\n' "$1" >"$repo/p7/dune"
  }
  printf '(library (name big) (modules big moved added))\n' >"$repo/p7/dune"
  printf 'let h () = ()\n' >"$repo/p7/added.ml"
  affected HEAD
  expect 'a module added to an existing library keeps all its linking dependents' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  git_q clean -qf -- p7/added.ml
  split_to ''
  affected --referenced-only HEAD
  expect 'a library split in a dune file alone ranks first what names a module of either library' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b
  if grep -q 'p7/dune: compared with the old revision: .*2 library stanza(s) changed only in their modules or libraries' "$err" &&
     grep -qx 'affected: link-only: @p7/t/runtest-p7c' "$err"; then
    report 0 'the split says which stanzas it reached by their modules, and names the link-only alias'
  else report 1 'the split says which stanzas it reached by their modules, and names the link-only alias' "$(cat "$err")"; fi
  split_to ' (flags (:standard -w -a))'
  affected --referenced-only HEAD
  expect '... and a flags change beside it keeps big whole' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  git_q checkout -q -- p7/dune || exit 2
  membership_label='negative control: reading the membership change is what ranks the split'
  split_to ''
  if run_affected_mutant "$membership_label" \
      'if (@ix && $kind eq "library" && $membership_only->($r)) {' 'if (0) {' --referenced-only HEAD; then
    if [ "$rc" = 0 ] && grep -qx @p7/t/runtest-p7c "$out"; then report_mutant 0 "$membership_label"
    else report_mutant 1 "$membership_label" "exit $rc; $(cat "$out")"; fi
  fi
  git_q checkout -q -- p7/dune || exit 2
  git_q reset -q --hard HEAD~1 && rm -rf "${repo:?}/p7" || exit 2
fi
# A variant with a golden of its own (`runtest-sib-alt`, `runtest-sib-low`) has
# its test's stanza as an owner, so whatever reaches the test lists it too, in
# the same tier: the list `tools/test-run.sh run` names siblings for when a hand-
# written batch leaves them out. A base golden alone reaches only its own alias.
if harness_leg 'sibling goldens'; then
  probe_restore
  mkdir -p "$repo/p8" || exit 2
  cat >"$repo/p8/dune" <<'DUNE'
(library (name sl) (modules sl))
(test (name sib) (modules sib) (libraries sl))
(rule (target sib-alt.actual) (action (with-stdout-to %{target} (run %{exe:sib.exe} alt))))
(rule (alias runtest-sib-alt) (action (diff sib-alt.expected sib-alt.actual)))
(rule (target sib-low.ll.actual) (action (with-stdout-to %{target} (run %{exe:sib.exe} low))))
(rule (alias runtest-sib-low) (action (diff sib-low.ll.expected sib-low.ll.actual)))
DUNE
  printf 'let f () = ()\n' >"$repo/p8/sl.ml"
  printf 'let () = Sl.f ()\n' >"$repo/p8/sib.ml"
  : >"$repo/p8/sib.expected"
  : >"$repo/p8/sib-alt.expected"
  : >"$repo/p8/sib-low.ll.expected"
  git_q add -A p8 && git_q commit -qm sibling-fixture || exit 2
  sib_all='@p8/runtest-sib @p8/runtest-sib-alt @p8/runtest-sib-low'
  for f in p8/sib.ml p8/sl.ml; do
    affected --files "$f"
    # shellcheck disable=SC2086
    expect "a change to $f lists the test with its sibling goldens" 0 $sib_all
    affected --referenced-only --files "$f"
    # shellcheck disable=SC2086
    expect "... and so does --referenced-only" 0 $sib_all
  done
  OCANNL_TOOL_AFFECTED_PROBE=0 affected --files p8/sl.ml
  # shellcheck disable=SC2086
  expect '... and so does the reach without the probe' 0 $sib_all
  affected --files p8/sib.expected
  # shellcheck disable=SC2086
  expect 'a base golden alone reaches its own alias, not the siblings, whose rules do not read it' 0 @p8/runtest-sib $probe_blind
  # Two routes reach a variant: the name it shares with the stanza, and the
  # executable its `.actual` rule runs. Cut for a variant, the siblings fall away.
  siblings_label='negative control: the name and the executable are what list a sibling'
  if run_affected_mutant "$siblings_label" \
      'grep { $st[$_]{units}{$unit} } @in }, own' 'grep { !@variant && $st[$_]{units}{$unit} } @in }, own' \
      --edit 'map { %{$runs{$_} // {}} } @{$a->{own}});' '$a->{alias} =~ /-sib-/ ? () : map { %{$runs{$_} // {}} } @{$a->{own}});' \
      --files p8/sl.ml; then
    if [ "$rc" = 0 ] && ! grep -qx @p8/runtest-sib-alt "$out" && ! grep -qx @p8/runtest-sib-low "$out"; then
      report_mutant 0 "$siblings_label"
    else report_mutant 1 "$siblings_label" "exit $rc; $(cat "$out")"; fi
  fi
  git_q reset -q --hard HEAD~1 && rm -rf "${repo:?}/p8" || exit 2
fi
# Literal dependencies (gh-ocannl-2304, gh-ocannl-2379): one stanza both names the script and
# makes dune read it. A glob or source tree can also reach the script without naming it.
if harness_leg 'literal dependencies'; then
  probe_restore
  mkdir -p "$repo/p9/tree" "$repo/p9/alias-tree" "$repo/p9/wild" || exit 2
  cat >"$repo/p9/dune" <<'DUNE'
(rule
 (alias runtest-named)
 (deps lit.sh (:drv drv.sh) (:grp (file grp.sh)) (file filed.sh) (source_tree tree) (glob_files glob*.sh))
 (action (run %{dep:act.sh})))
(rule (alias runtest-tree) (deps (source_tree tree)) (action (progn)))
(rule (alias runtest-globbed) (deps (glob_files glob*.sh)) (action (progn)))
(rule (alias runtest-split) (enabled_if false) (deps tree/t.sh) (action (progn)))
(rule (alias runtest-split) (deps (source_tree tree)) (action (progn)))
(alias (name runtest-plain) (deps plain.sh))
(alias (name runtest-via-plain) (deps (alias runtest-plain)))
(alias (name runtest-alias-tree) (enabled_if false) (deps alias-tree/t.sh))
(alias (name runtest-alias-tree) (deps (source_tree alias-tree)))
DUNE
  cat >"$repo/p9/wild/dune" <<'DUNE'
(alias (name runtest-parent) (deps ../from-parent.sh))
(alias (name runtest-globbing) (deps (glob_files *)))
DUNE
  for f in lit drv grp filed act tree/t globa plain alias-tree/t from-parent; do printf '#!/bin/sh\n' >"$repo/p9/$f.sh"; done
  git_q add -A p9 && git_q commit -qm literal-fixture || exit 2
  affected --files p9/lit.sh p9/drv.sh p9/grp.sh p9/filed.sh p9/act.sh p9/tree/t.sh p9/globa.sh
  for f in act drv filed grp lit; do
    printf 'affected: p9/%s.sh: named as a dependency by the rule of @p9/runtest-named\n' "$f"
  done >"$TMP/want-named"
  grep '^affected: p9/.*: named as a dependency by the rule of ' "$err" | LC_ALL=C sort >"$TMP/got-named"
  # Each of the reached aliases is listed, so what keeps a line away is the rule, not the reach.
  if [ "$rc" = 0 ] && grep -qx '@p9/runtest-tree' "$out" && grep -qx '@p9/runtest-globbed' "$out" &&
     grep -qx '@p9/runtest-split' "$out" &&
     cmp -s "$TMP/want-named" "$TMP/got-named"; then
    report 0 'a deps atom, a named group, a (file) and a %{dep:} name a script; a glob, a source tree and a disabled rule do not'
  else report 1 'a deps atom, a named group, a (file) and a %{dep:} name a script; a glob, a source tree and a disabled rule do not' \
    "exit $rc; got: $(cat "$TMP/got-named"); stdout: $(cat "$out")"; fi
  affected --files p9/plain.sh
  if [ "$rc" = 0 ] && grep -qxF '@p9/runtest-plain' "$out" && grep -qxF '@p9/runtest-via-plain' "$out" &&
     [ "$(grep -F 'named as a dependency by the rule of ' "$err")" = \
       'affected: p9/plain.sh: named as a dependency by the rule of @p9/runtest-plain' ]; then
    report 0 'an alias stanza naming the changed script covers it, including it through another alias gives no credit to that alias'
  else report 1 'an alias stanza naming the changed script covers it, including it through another alias gives no credit to that alias' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  affected --files p9/alias-tree/t.sh
  if [ "$rc" = 0 ] && grep -qxF '@p9/runtest-alias-tree' "$out" &&
     ! grep -qF 'named as a dependency by the rule of ' "$err"; then
    report 0 'a source tree still reaches the alias but gives no script coverage, even with a disabled stanza naming it'
  else report 1 'a source tree still reaches the alias but gives no script coverage, even with a disabled stanza naming it' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  affected --files p9/from-parent.sh
  if [ "$rc" = 0 ] && [ "$(grep '^@p9/wild/' "$out")" = '@p9/wild/runtest-parent' ] &&
     grep -qxF 'affected: p9/from-parent.sh: named as a dependency by the rule of @p9/wild/runtest-parent' "$err"; then
    report 0 'a neighboring wildcard cannot select an alias through the private probe target'
  else report 1 'a neighboring wildcard cannot select an alias through the private probe target' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  # Dune's reading alone names the source tree's script too: the stanza is what tells them apart.
  literal_label='negative control: without the converter'"'"'s names, dune reads a source tree'"'"'s script as named'
  if run_affected_mutant "$literal_label" \
      'grep { $names_of{$_} && $names_of{$_}{$p} && $reads{$_}' 'grep { $reads{$_}' --files p9/tree/t.sh; then
    if [ "$rc" = 0 ] && grep -qx 'affected: p9/tree/t.sh: named as a dependency by the rule of @p9/runtest-tree' "$err"; then
      report_mutant 0 "$literal_label"
    else report_mutant 1 "$literal_label" "exit $rc; $(cat "$err")"; fi
  fi
  owner_label='negative control: dropping the owner guard also credits the alias that includes the declaring alias'
  if run_affected_mutant "$owner_label" 'next unless $alias eq $a->{name};' '' --files p9/plain.sh; then
    if ! alias_reader_completed; then
      report_mutant 2 "$owner_label" "exit $rc; $(cat "$err")"
    elif [ "$rc" = 0 ] && grep -qxF 'affected: p9/plain.sh: named as a dependency by the rule of @p9/runtest-plain' "$err" &&
       grep -qxF 'affected: p9/plain.sh: named as a dependency by the rule of @p9/runtest-via-plain' "$err"; then
      report_mutant 0 "$owner_label"
    else report_mutant 1 "$owner_label" "exit $rc; $(cat "$err")"; fi
  fi
  mkdir -p "$repo/p9/repeated" "$repo/p9/inc-first" "$repo/p9/inc-second" || exit 2
  cat >>"$repo/p9/dune" <<'DUNE'
(subdir repeated (alias (name runtest-pair) (deps first.sh)))
(subdir repeated (alias (name runtest-pair) (deps second.sh)))
(subdir repeated (rule (alias runtest-rule-pair) (deps rule-first.sh) (action (progn))))
(subdir repeated (rule (alias runtest-rule-pair) (deps rule-second.sh) (action (progn))))
DUNE
  printf '; The two subdir stanzas contribute to this directory.\n' >"$repo/p9/repeated/dune"
  for f in first second rule-first rule-second; do printf '#!/bin/sh\n' >"$repo/p9/repeated/$f.sh"; done
  : >"$repo/p9/repeated/rule-unused.txt"
  printf '(alias (name runtest-include) (deps shared.sh))\n' >"$repo/p9/shared.inc"
  for d in inc-first inc-second; do
    printf '(include ../shared.inc)\n' >"$repo/p9/$d/dune"
    printf '#!/bin/sh\n' >"$repo/p9/$d/shared.sh"
  done
  git_q add -A p9 && git_q commit -qm repeated-subdir-fixture || exit 2
  affected --files p9/repeated/first.sh p9/repeated/second.sh
  if [ "$rc" = 0 ] && grep -qxF '@p9/repeated/runtest-pair' "$out" &&
     grep -qxF 'affected: p9/repeated/first.sh: named as a dependency by the rule of @p9/repeated/runtest-pair' "$err" &&
     grep -qxF 'affected: p9/repeated/second.sh: named as a dependency by the rule of @p9/repeated/runtest-pair' "$err"; then
    report 0 'both subdir blocks can give the same alias its own literal dependencies'
  else report 1 'both subdir blocks can give the same alias its own literal dependencies' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  for f in rule-first rule-second; do
    affected --files "p9/repeated/$f.sh"
    # shellcheck disable=SC2086
    expect "subdir targetless rule reading $f.sh reaches only its alias and blind aliases" 0 \
      @p9/repeated/runtest-rule-pair $probe_blind
    if grep -qxF "affected: p9/repeated/$f.sh: named as a dependency by the rule of @p9/repeated/runtest-rule-pair" "$err" &&
       ! grep -qE '^affected: (the probe failed|dune could not print a rule in the probe)' "$err"; then
      report 0 "subdir targetless rule credits $f.sh without probe collision"
    else report 1 "subdir targetless rule credits $f.sh without probe collision" \
      "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  done
  affected --files p9/repeated/rule-unused.txt
  # shellcheck disable=SC2086
  expect 'an unread file beside repeated subdir targetless rules lists only the blind aliases' 0 $probe_blind
  subdir_rule_label='negative control: sharing the occurrence counter across subdir blocks keeps targetless rule twins unique'
  if run_affected_mutant "$subdir_rule_label" \
      '$occ //= {};
  my @out;' \
      '$occ //= {};
  my (@out, %rule_occ);' \
      --edit \
      'my $twin = "__affected_probe_" . substr(md5_hex(join("\0", $file, $key, ++$occ->{$key})), 0, 12);
      push @out, ["rule", map {' \
      'my $twin = "__affected_probe_" . substr(md5_hex(join("\0", $file, $key, ++$rule_occ{$key})), 0, 12);
      push @out, ["rule", map {' \
      --files p9/repeated/rule-first.sh p9/repeated/rule-second.sh; then
    if ! alias_reader_completed; then
      report_mutant 2 "$subdir_rule_label" "exit $rc; $(cat "$err")"
    elif [ "$rc" = 0 ] && grep -qF 'affected: the probe failed' "$err" &&
       ! grep -qF 'named as a dependency by the rule of @p9/repeated/runtest-rule-pair' "$err"; then
      report_mutant 0 "$subdir_rule_label"
    else report_mutant 1 "$subdir_rule_label" "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  fi
  affected --files p9/inc-first/shared.sh p9/inc-second/shared.sh
  for d in inc-first inc-second; do
    if [ "$rc" = 0 ] && grep -qxF "@p9/$d/runtest-include" "$out" &&
       grep -qxF "affected: p9/$d/shared.sh: named as a dependency by the rule of @p9/$d/runtest-include" "$err"; then
      report 0 "a shared include gives credit in $d"
    else report 1 "a shared include gives credit in $d" "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  done
  git_q reset -q --hard HEAD~2 && rm -rf "${repo:?}/p9" || exit 2
fi
# Probes that do not answer: an input the copy lacks (an ignored directory),
# and a dune file including one. Each reads the change without the probe.
probe_p6() { # DUNE-TEXT [FRAGMENT-TEXT]
  mkdir -p "$repo/p6/gen" && printf 'gen/\n' >"$repo/p6/.gitignore" && printf '%s\n' "$1" >"$repo/p6/dune" &&
    : >"$repo/p6/gen/dep.txt" && : >"$repo/p6/p6.txt" || return 1
  [ -z "${2:-}" ] || printf '%s\n' "$2" >"$repo/p6/gen/x.inc"
}
if harness_leg 'probe fallback'; then
  probe_p6 '(rule (alias runtest-ign) (deps gen/dep.txt) (action (progn)))' || exit 2
  # dune prints what a rule reads whether or not the file is there: the copy
  # lacks the ignored input, and the probe still reads it right.
  affected --files p6/p6.txt
  # shellcheck disable=SC2086
  expect 'a rule whose input the probe copy lacks reads only that input (here: not p6.txt)' 0 $probe_blind
  affected --files p6/gen/dep.txt
  # shellcheck disable=SC2086
  expect 'a rule whose input the probe copy lacks is listed for that input' 0 @p6/runtest-ign $probe_blind
  probe_restore
  probe_p6 '(include gen/x.inc)
(rule (alias runtest-p6) (action (progn)))' '(rule (alias runtest-inc6) (action (progn)))' || exit 2
  affected --files p6/p6.txt
  if [ "$rc" = 0 ] && grep -q 'the probe failed' "$err" && grep -qx @p6/runtest-p6 "$out"; then
    report 0 'a probe dune does not load reads the change without the probe'
  else report 1 'a probe dune does not load reads the change without the probe' "exit $rc; $(cat "$out" "$err")"; fi
  probe_restore
  # A probe that loads but whose rules dune will not print (a shim refusing
  # `dune rules` inside it): the whole reading again without the probe, so the
  # list is the one without it.
  mkdir -p "$TMP/shim4" || exit 2
  cat >"$TMP/shim4/dune" <<SHIM
#!/usr/bin/env bash
case "\${1:-}:\$PWD" in rules:*/probe) echo 'Error: refused by the harness shim' >&2; exit 1 ;; esac
exec "$REAL_DUNE" "\$@"
SHIM
  chmod +x "$TMP/shim4/dune" || exit 2
  rc=0
  (cd "$TMP" && PATH="$TMP/shim4:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  if grep -q 'reading again without it' "$err"; then
    # shellcheck disable=SC2086
    expect 'a probe whose rules dune will not print reads the change again without it' 0 $reached_by_core
  else report 1 'a probe whose rules dune will not print reads the change again without it' "exit $rc; $(cat "$err")"; fi
fi
if harness_leg 'probe controls'; then
  # Without twins every alias action is read blind, so what lists runtest-chdir
  # for chd.txt is no longer dune's answer: runtest-tchdir, whose action reads
  # only tch.txt, is listed beside it. (The rest of that list is every alias
  # action of the fixture, too wide to name here.) The probe itself must
  # still have answered: its fallback reads every alias action blind too.
  twin_label='negative control: a twin is what makes an alias action dune'"'"'s answer'
  affected --files p1/chd.txt
  # shellcheck disable=SC2086
  expect "$twin_label (the shipping list)" 0 @p1/runtest-chdir $probe_blind
  if run_affected_mutant "$twin_label" 'my @act = grep { named($_, "action") } @fl;' 'my @act;' \
      --files p1/chd.txt; then
    if [ "$rc" = 0 ] && grep -qx @p1/runtest-chdir "$out" && grep -qx @p1/runtest-tchdir "$out" &&
       ! grep -qE '^affected: (the probe failed|dune could not print a rule in the probe)' "$err"; then report_mutant 0 "$twin_label"
    else report_mutant 1 "$twin_label" "exit $rc; got [$(tr '\n' ' ' <"$out")]; stderr: $(tr '\n' '|' <"$err")"; fi
  fi
  # Both (:include) rules of the fixture stop being blind, and inc.txt, which
  # dune does not print among their dependencies, then reaches neither.
  # shellcheck disable=SC2086
  reach_control 'an (:include) is what leaves its alias blind' \
    'if ($canon =~ /(?:^|[\s(])(:include|dynamic-run)[\s)]/) {' 'if (0) {' \
    --files p1/inc.txt -- $probe_blind -- @p2/runtest-p2blind
  # The rule needing the helper loses it; the (alias) stanza needing it has no
  # target of its own and stays listed for its directory.
  # shellcheck disable=SC2086
  reach_control 'a helper alias'"'"'s own entry is what lists the per-test alias needing it' \
    'push @al, $h;' '' \
    --files p1/hl.txt -- @p1/runtest-viahelper @p1/runtest-viastanza $probe_blind -- @p1/runtest-viastanza $probe_blind
  # An (alias) stanza depending on a file outside its directory: only the query
  # finds that dependency (one inside it is listed for its directory anyway).
  printf '(alias (name runtest-viacfg) (deps %%{workspace_root}/cfg/st.txt))\n' >>"$repo/p1/dune"
  : >"$repo/cfg/st.txt"
  git_q add -A p1 cfg && git_q commit -qm viacfg || exit 2
  # shellcheck disable=SC2086
  reach_control 'asking dune for an (alias) stanza'"'"'s dependencies is what lists it' \
    'source_query($_) for @al;' '' \
    --files cfg/st.txt -- @p1/runtest-viacfg $probe_blind -- $probe_blind
  git_q reset -q --hard HEAD~1 || exit 2
  # The controls below query HEAD, so each one's edit is the whole change the
  # two readers see (the fixture ignores the scratch mutant), and each names
  # both lists.
  printf '(test (name pc) (modules pc))\n' >>"$repo/p3/dune"
  printf 'let () = ()\n' >"$repo/p3/pc.ml"
  # shellcheck disable=SC2086
  reach_control 'comparing the dune file across revisions is what scopes a new test stanza (the base reach)' \
    'else scoped+=("$f"); fi' 'fi' \
    HEAD -- @p3/runtest-pc $p3_scan -- $p3_all @p3/runtest-pc $p3_scan
  probe_restore
  probe_edit 's/\(echo a\)\)\)/(echo b)))/' &&
    # shellcheck disable=SC2086
    reach_control 'comparing rules across the probes is what finds an action-only edit' \
      'my @delta = grep {' 'my @delta = (); 0 && grep {' \
      HEAD -- @p3/runtest-act3 $p3_scan -- $p3_scan
  probe_restore
  # A field only the test's own alias action reads: no rule of a target moves,
  # in either compiler mode, so the stanza named in the changed form is the only
  # route to its alias. A `(flags)` edit, as the 'probe dune edits' leg makes,
  # changes pa.exe's link rule and reaches it a second way.
  probe_edit 's/\(test \(name pa\) \(modules pa\)\)/(test (name pa) (modules pa) (locks p3-lock))/' &&
    # shellcheck disable=SC2086
    reach_control 'a changed stanza named as dune lists it is what reaches an edit no compared rule shows' \
      'if (@ix) { $whole{$_} = 1 for @ix; next }' 'if (@ix) { next }' \
      HEAD -- @p3/runtest-pa $p3_scan -- $p3_scan
  probe_restore
  probe_edit 's/\z/(env (_ (env-vars (P3 x))))\n/' &&
    # shellcheck disable=SC2086
    reach_control 'a changed form outside the allowlist is what keeps the whole directory' \
      'push @why, $h eq "alias" ? "a changed (alias) with an action" : "a changed ($h) stanza";' '' \
      HEAD -- $p3_all $p3_scan -- $p3_scan
  probe_restore
  probe_edit 's/\(deps h4\.txt\)/(deps h4b.txt)/' &&
    # The rule needing the helper is reached through the helper's own entry; the
    # (alias) stanza needing it also by mentioning it, which this cut keeps.
    # shellcheck disable=SC2086
    reach_control 'a changed helper (alias) stanza'"'"'s own entry is what lists the rule needing it' \
      '$direct_here{in_dir($d, $x)} = "its (alias) stanza changed";' '' \
      HEAD -- @p3/runtest-needh4 @p3/runtest-viah4 $p3_scan -- @p3/runtest-viah4 $p3_scan
  probe_restore
  probe_edit 's/\(echo h\)/(echo g)/' &&
    # shellcheck disable=SC2086
    reach_control 'a changed twin of a helper alias is what lists the alias needing it' \
      '$direct_here{in_dir($td, $_)} = "a rule of it changed" for @{$twin_of{$t} // []};' '' \
      HEAD -- @p3/runtest-needh3 $p3_scan -- $p3_scan
  probe_restore
  probe_edit 's/\(rule \(alias runtest-two\) \(targets two2\.txt\)/(rule (alias runtest-dirt3) (targets two2.txt)/' &&
    # shellcheck disable=SC2086
    reach_control 'the aliases a changed form attaches to are what list a moved target rule'"'"'s aliases' \
      '$direct_here{$x} //= "the stanzas attached to it changed"' 'my $unused = 1' \
      HEAD -- @p3/runtest-dirt3 @p3/runtest-two $p3_scan -- $p3_scan
  probe_restore
  # A removed target rule attached to no alias, owned only by its name: removing
  # runtest-two's own two2.txt rule, as the 'probe dune edits' leg does, also
  # changes what its alias attaches, which lists the alias a second way.
  printf '(rule (target pa.log) (action (with-stdout-to %%{target} (echo l))))\n' >>"$repo/p3/dune"
  git_q commit -qam pa-log || exit 2
  probe_edit 's/\(rule \(target pa\.log\)[^\n]*\n//' &&
    # shellcheck disable=SC2086
    reach_control 'the old side'"'"'s owners are what list the alias of a removed target' \
      '$direct_here{in_dir($td, $a->{alias})} = "a target it may have owned is gone";' '' \
      HEAD -- @p3/runtest-pa $p3_scan -- $p3_scan
  git_q reset -q --hard HEAD~1 || exit 2
  probe_restore
  perl -0pi -e 's/\(action \(progn\)\)\)/(action (echo i)))/' "$repo/p5/dune"
  # Its blind alias stays listed; the rest of the directory is what the verdict adds.
  # shellcheck disable=SC2086
  reach_control 'the converter'"'"'s verdict is what keeps a changed undescribed rule'"'"'s directory whole' \
    'unless ($r->{vouched}) { push @why, "a changed ($h) the probe does not describe"; next }' '' \
    HEAD -- @p5/runtest-inc5 @p5/runtest-p5ok -- @p5/runtest-inc5
  probe_restore
  probe_p6 '(include gen/x.inc)
(rule (alias runtest-p6) (action (progn)))' '(rule (alias runtest-inc6) (action (progn)))' || exit 2
  # The shipping reader exits 0 here (the 'probe fallback' leg); without the
  # alias comparison it accepts the probe, and its listing stops the run.
  probe_compare_label='negative control: comparing the probe'"'"'s aliases with the worktree'"'"'s is what keeps a probe dune does not load from stopping the run'
  if run_affected_mutant "$probe_compare_label" 'cmp -s "$tmp/worktree-aliases" "$tmp/probe-aliases"' 'true' --files p6/p6.txt; then
    if [ "$rc" = 2 ] && grep -qF 'p6/dune' "$err" &&
      grep -qE 'unexpected line from dune show aliases:|dune show aliases failed:' "$err"; then
      report_mutant 0 "$probe_compare_label"
    else report_mutant 1 "$probe_compare_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
  probe_restore
fi

if harness_leg 'link_deps reach control'; then
  link_label='negative control: without its link rule reach assignment, the link_deps consumer disappears'
  link_loop='for (@{$stanza_rule{$t}}) {'
  link_assignment='$hit{$_} = $whole_hit{$_} = 1;'
  if probe_edit 's/\(echo m\)/(echo n)/'; then
    affected HEAD
    expect 'a rule action edit lists its direct and link_deps consumers' 0 @p3/runtest-reads3 @p3/runtest-lk "$p3_scan"
    if run_affected_mutant "$link_label" "$link_loop $link_assignment" "$link_loop" HEAD; then
      expect_mutant "$link_label" 0 @p3/runtest-reads3 "$p3_scan"
    fi
  fi
  probe_restore
fi


if harness_leg 'GPU-gated reach'; then
  saved_repo=$repo
  repo=$TMP/gpu-project
  mkdir -p "$repo/tools" "$repo/lib" "$repo/tests"
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/"
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  (cd "$repo/lib" && printf '(library (name gpu_core) (modules gpu_core))\n' >dune)
  printf 'let used = 1\nlet other = 2\n' >"$repo/lib/gpu_core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name gpu) (modules gpu) (libraries gpu_core))
(test (name shared) (modules shared) (libraries gpu_core))
(test (name cuda_leg) (modules cuda_leg) (libraries gpu_core))
(test (name skipped_gpu) (modules skipped_gpu) (libraries gpu_core))
(test (name cpu_leg) (modules cpu_leg) (libraries gpu_core))
(test (name leg) (modules leg) (libraries gpu_core))
(test (name seeded_leg) (modules seeded_leg) (libraries gpu_core))
(test (name seeded_gated) (modules seeded_gated) (libraries gpu_core))
(test (name seeded_ungated) (modules seeded_ungated) (libraries gpu_core))
(test (name marked) (modules marked)
 (libraries gpu_core
  ; ocannl-backend: cc, cuda, hip -- nested field and spaced backend list
 ))
(test (name plain) (modules plain) (libraries gpu_core)
 ; ocannl-backend: cc -- CPU marker is a negative control
)
(test (name bad_marker) (modules bad_marker) (libraries gpu_core)
 ; ocannl-backend: cuda,bogus -- malformed backend vocabulary must be ignored
)
(test (name contra_marker) (modules contra_marker) (libraries gpu_core)
 (deps (env_var OCANNL_BACKEND))
 ; ocannl-backend: cuda -- contradictory env_var and marker must be ignored
)
(test (name unrelated) (modules unrelated) (libraries gpu_core))
(executable (name runner) (modules runner) (libraries gpu_core))
(rule (alias runtest-rule) (action (run %{exe:runner.exe}))
 ; ocannl-backend: metal -- marker on the alias's own rule
)
(rule (alias runtest-bad_rule) (action (run %{exe:runner.exe}))
 ; ocannl-backend: metal
)
DUNE
  printf 'let on_gpu = false\nlet () = if on_gpu then ignore Gpu_core.used\n' >"$repo/tests/gpu.ml"
  printf 'let leg ~when_:_ ~on:_ () = ()\nlet backend = "cc"\nlet () = leg ~when_:(backend = "cuda") ~on:backend (); ignore Gpu_core.used\n' >"$repo/tests/leg.ml"
  cat >"$repo/tests/shared.ml" <<'ML'
module Ir = struct
  module Backend_intf = struct let binds_hardware_grid () = true end
end
let has_shared = Ir.Backend_intf.binds_hardware_grid ()
let () = if has_shared then ignore Gpu_core.used
ML
  printf 'module Verdict = struct let leg ~when_:_ ~on:_ () = () end\nlet on_cuda = true\nlet () = Verdict.leg ~when_:on_cuda ~on:"runtime" (); ignore Gpu_core.used\n' >"$repo/tests/cuda_leg.ml"
  printf 'module Verdict = struct let leg ~when_:_ ~on:_ () = () end\nlet on_cpu = true\nlet () = Verdict.leg ~when_:on_cpu ~on:"runtime" (); ignore Gpu_core.used\n' >"$repo/tests/cpu_leg.ml"
  printf 'module Verdict = struct let skipped ~backend:_ _ = () end\nlet backend = "cc"\nlet () = if backend <> "cuda" then Verdict.skipped ~backend "GPU claim" else ignore Gpu_core.used\n' >"$repo/tests/skipped_gpu.ml"
  cat >"$repo/tests/seeded_leg.ml" <<'ML'
module Autotune = struct let seeded_default_backend _ = true end
module Verdict = struct
  let leg ~when_:_ ~on:_ () = ()
  let in_leg ~leg:_ _ f = f ""
end
let backend = "runtime"
let seeds_here = Autotune.seeded_default_backend ()
let seeded_leg = Verdict.leg ~when_:seeds_here ~on:backend ()
let () = Verdict.in_leg ~leg:seeded_leg "seeded claim" (fun _ -> ignore Gpu_core.used)
ML
  cat >"$repo/tests/seeded_gated.ml" <<'ML'
type facts = { seeds_untuned_default : bool }
module Verdict = struct let gated ~when_:_ ~on:_ _ _ = () end
let backend = "runtime"
let facts = { seeds_untuned_default = true }
let () = Verdict.gated ~when_:facts.seeds_untuned_default ~on:backend "seeded claim" (ignore Gpu_core.used; true)
ML
  cat >"$repo/tests/seeded_ungated.ml" <<'ML'
type facts = { seeds_untuned_default : bool }
module Autotune = struct let seeded_default_backend f = f.seeds_untuned_default end
let facts = { seeds_untuned_default = true }
let leg = Autotune.seeded_default_backend facts
let gated = facts.seeds_untuned_default
let () = ignore (leg && gated); ignore Gpu_core.used
ML
  printf 'let () = ignore Gpu_core.used\n' >"$repo/tests/marked.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/bad_marker.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/contra_marker.ml"
  cp "$repo/tests/marked.ml" "$repo/tests/runner.ml"
  printf '(* on_gpu; binds_hardware_grid; leg in_leg skipped "cuda" *)\nlet text = "on_gpu binds_hardware_grid leg in_leg skipped cuda"\nlet () = ignore Gpu_core.used\n' >"$repo/tests/plain.ml"
  printf 'let on_gpu = false\nlet () = if on_gpu then ignore Gpu_core.other\n' >"$repo/tests/unrelated.ml"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2
  printf 'let used = 3\nlet other = 2\n' >"$repo/lib/gpu_core.ml"
  gpu_evidence() {
    sed -n 's/^affected: gpu-gated: \([^:]*\):.*/\1/p' "$err" | sort >"$TMP/evidence"
    sort "$out" >"$TMP/selected"
    if cmp -s "$TMP/evidence" "$TMP/selected"; then
      report 0 'GPU evidence names exactly the selected aliases'
    else report 1 'GPU evidence names exactly the selected aliases' "$(cat "$TMP/evidence")"; fi
  }
  affected --gpu-gated --referenced-only HEAD
  gpu_evidence
  expect 'a changed function lists its GPU-gated callers, not CPU, ungated predicate, or unrelated callers' 0 \
    @tests/runtest-cuda_leg @tests/runtest-gpu @tests/runtest-leg @tests/runtest-marked @tests/runtest-rule @tests/runtest-seeded_gated @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu
  affected HEAD --gpu-gated
  expect 'default GPU reach retains the link-only GPU consumer' 0 \
    @tests/runtest-cuda_leg @tests/runtest-gpu @tests/runtest-leg @tests/runtest-marked @tests/runtest-rule @tests/runtest-seeded_gated @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu @tests/runtest-unrelated
  # Remove the call, keeping the gate: reach must come from the changed function.
  printf 'let on_gpu = false\nlet () = if on_gpu then ignore Gpu_core.other\n' >"$repo/tests/gpu.ml"
  affected --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml
  expect 'removing the changed function call removes that gated test from the first tier' 0 \
    @tests/runtest-cuda_leg @tests/runtest-leg @tests/runtest-marked @tests/runtest-rule @tests/runtest-seeded_gated @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu
  gpu_pred_label='negative control: matching GPU-only capability predicates is what lists predicate-gated owners'
  if run_affected_mutant "$gpu_pred_label" \
      '|| $ids =~ $gpu_capability_pred_re)' \
      '|| 0)' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    expect_mutant "$gpu_pred_label" 0 \
      @tests/runtest-cuda_leg @tests/runtest-leg @tests/runtest-marked @tests/runtest-rule @tests/runtest-shared @tests/runtest-skipped_gpu
  fi
  gpu_gated_comb_label='negative control: matching Verdict.gated* combinators with ~when_ is what lists gated-only GPU owners'
  if run_affected_mutant "$gpu_gated_comb_label" \
      'my $gpu_when_combinator_re = qr/\b(?:leg|sub_leg|gated|gated_all|gated_alli|gated_exists)\b/;' \
      'my $gpu_when_combinator_re = qr/\b(?:leg)\b/;' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    expect_mutant "$gpu_gated_comb_label" 0 \
      @tests/runtest-cuda_leg @tests/runtest-leg @tests/runtest-marked @tests/runtest-rule @tests/runtest-seeded_leg @tests/runtest-shared @tests/runtest-skipped_gpu
  fi
  gpu_label='negative control: disabling gate discovery loses the expected GPU aliases'
  # Keep the later reporting branch intact so the cut isolates discovery.
  gpu_discovery='
  for my $a (grep { !$hidden{$_->{name}} && $tier{$_->{name}} } @al) {'
  if run_affected_mutant "$gpu_label" 'if ($gpu_gated) {'"$gpu_discovery" 'if (0) {'"$gpu_discovery" \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    expect_mutant "$gpu_label" 0
  fi
  gpu_bad_label='negative control: ignoring affected_bad_backend_marker leaks malformed GPU markers into --gpu-gated'
  if run_affected_mutant "$gpu_bad_label" \
      'return "bad" if defined dfield($ds->{x}, "affected_bad_backend_marker");' \
      'return "bad" if 0;' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    if [ "$rc" = 0 ] && grep -qxF '@tests/runtest-bad_marker' "$out" &&
       grep -qxF '@tests/runtest-bad_rule' "$out"; then
      report_mutant 0 "$gpu_bad_label"
    else
      report_mutant 1 "$gpu_bad_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  gpu_contra_label='negative control: bypassing stanza_backend_decl leaks malformed and contradictory GPU markers into --gpu-gated'
  if run_affected_mutant "$gpu_contra_label" \
      'my $decl = stanza_backend_decl($ds);' \
      'my $decl = [ map { @$_ } dfields($ds->{x}, $ds->{kind} eq "rule" ? "affected_rule_backends" : "affected_stanza_backends") ];' \
      --gpu-gated --referenced-only HEAD -- lib/gpu_core.ml; then
    if [ "$rc" = 0 ] && grep -qxF '@tests/runtest-bad_marker' "$out" &&
       grep -qxF '@tests/runtest-contra_marker' "$out" &&
       grep -qxF '@tests/runtest-bad_rule' "$out"; then
      report_mutant 0 "$gpu_contra_label"
    else
      report_mutant 1 "$gpu_contra_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  repo=$saved_repo
fi

if harness_leg 'backend-default markers'; then
  saved_repo=$repo
  repo=$TMP/backend-default-project
  mkdir -p "$repo/tools" "$repo/lib" "$repo/other_lib" "$repo/tests" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/lib/dune" <<'DUNE'
(library
 ; ocannl-backend-default: plan = cuda,hip Gpu_core.gate -- GPU default seeding gate
 ; ocannl-backend-default: cpu-plan = cc Gpu_core.gate -- CPU default plan
 ; ocannl-backend-default: mixed-plan = cc,cuda Gpu_core.gate -- mixed CPU/CUDA default plan
 (name gpu_core)
 (modules gpu_core))
DUNE
  printf 'let gate = 1\nlet used = 2\n' >"$repo/lib/gpu_core.ml"
  cat >"$repo/other_lib/dune" <<'DUNE'
(library
 (name other_core)
 (modules gpu_core))
DUNE
  printf 'let gate = 100\nlet other_used = 200\n' >"$repo/other_lib/gpu_core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(
 ; ocannl-backend-default: plan -- marker immediately after opening paren, before head atom
 test
 (name declared)
 (modules declared)
 (libraries gpu_core other_core))
(test
 (name undeclared)
 (modules undeclared)
 (libraries gpu_core))
(test
 ; ocannl-backend-default: cpu-plan -- reads CPU default plan
 (name declared_cc)
 (modules declared_cc)
 (libraries gpu_core))
(test
 ; ocannl-backend: cc -- CPU-pinned reader of a cc,cuda default stays out of --gpu-gated
 ; ocannl-backend-default: mixed-plan -- reads mixed plan on cc only
 (name cc_mixed)
 (modules cc_mixed)
 (libraries gpu_core))
(test
 ; ocannl-backend: cc,bogus -- malformed owner marker must not suppress mixed-plan GPU routing
 ; ocannl-backend-default: mixed-plan -- reads mixed plan with malformed owner marker
 (name bad_owner_mixed)
 (modules bad_owner_mixed)
 (libraries gpu_core))
(executable
 ; ocannl-backend-default: plan -- slow runner inherits from executable owner
 (name exec_reader)
 (modules exec_reader)
 (libraries gpu_core))
(rule
 (alias slow-exec_reader)
 (action (run %{exe:exec_reader.exe})))
(test
 ; ocannl-backend-default: plan -- default test reads GPU plan
 (name variant_owner)
 (modules variant_owner)
 (libraries gpu_core))
(rule
 ; CPU variant: ocannl-backend: cc -- prose-prefixed CPU-only override does not inherit GPU default marker
 (target variant_owner-cc.actual)
 (action (with-stdout-to %{target} (run %{exe:variant_owner.exe}))))
(rule
 (alias runtest-variant_owner-cc)
 (action (diff variant_owner-cc.expected variant_owner-cc.actual)))
(rule
 ; ocannl-backend: cc
 (target variant_owner-badcc.actual)
 (action (with-stdout-to %{target} (run %{exe:variant_owner.exe}))))
(rule
 (alias runtest-variant_owner-badcc)
 (action (diff variant_owner-badcc.expected variant_owner-badcc.actual)))
DUNE
  for f in declared undeclared declared_cc cc_mixed bad_owner_mixed exec_reader variant_owner; do
    printf 'let () = ignore Gpu_core.used\n' >"$repo/tests/$f.ml"
  done
  : >"$repo/tests/variant_owner-cc.expected"
  : >"$repo/tests/variant_owner-badcc.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2
  # 1. Diff inside `gate`: declared GPU readers route under --gpu-gated --referenced-only;
  # undeclared, CPU-only default, and CPU-pinned variant rule stay out, while malformed
  # owner/rule ocannl-backend markers are treated as absent so GPU defaults still route.
  printf 'let gate = 10\nlet used = 2\n' >"$repo/lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  sed -n 's/^affected: gpu-gated: \([^:]*\):.*/\1/p' "$err" | sort >"$TMP/bd-evidence"
  sort "$out" >"$TMP/bd-selected"
  if cmp -s "$TMP/bd-evidence" "$TMP/bd-selected"; then
    report 0 'backend-default GPU evidence names exactly the selected aliases'
  else report 1 'backend-default GPU evidence names exactly the selected aliases' "$(cat "$TMP/bd-evidence")"; fi
  expect 'a diff inside a declared gate routes declared GPU readers (including malformed-marker readers, not undeclared, cc-default, or cc-pinned variant)' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-declared @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 2. --why explains the backend-default promotion.
  affected --why @tests/runtest-declared HEAD
  if [ "$rc" = 0 ] && grep -q '^affected: why @tests/runtest-declared: REFERENCED:' "$err" &&
     grep -q 'backend-default marker `plan` (cuda,hip) matches changed definition(s) Gpu_core\.gate' "$err"; then
    report 0 '--why explains a backend-default promotion with the default name and matched definition'
  else report 1 '--why explains a backend-default promotion with the default name and matched definition' "$(cat "$err")"; fi
  # 3. Plain --referenced-only promotes both GPU and CPU default readers (including cc-pinned reader of cc,cuda), keeping undeclared link-only.
  affected --referenced-only HEAD
  expect 'a CPU-only backend-default and cc-pinned mixed-default reader promote to first tier without entering --gpu-gated' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-cc_mixed @tests/runtest-declared @tests/runtest-declared_cc @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 4. Unfiltered --gpu-gated still omits undeclared, declared_cc, and the cc-pinned variant.
  affected --gpu-gated HEAD
  expect 'unfiltered --gpu-gated omits undeclared, CPU-only default, and cc-pinned variant' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-declared @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 5. Mutant negative controls: neutralizing declared_touch drops routed readers; reading raw
  #    owner/rule backend markers instead of validated declarations drops malformed-marker GPU readers.
  bd_label='negative control: disabling declared_touch drops the backend-default GPU readers'
  if run_affected_mutant "$bd_label" \
      'sub declared_touch {   # reached owner index -> arrayref of matched default records' \
      'sub declared_touch { return [];' \
      --gpu-gated --referenced-only HEAD; then
    expect_mutant "$bd_label" 0
  fi
  bd_owner_label='negative control: reading raw owner backend markers lets malformed cc,bogus suppress mixed-plan GPU routing'
  if run_affected_mutant "$bd_owner_label" \
      'stanza_bks => @pinned_bks ? { map { $_ => 1 } @pinned_bks } : undef,' \
      'stanza_bks => do { my @sb = map { @$_ } dfields($ds->{x}, "affected_stanza_backends"); @sb ? { map { $_ => 1 } @sb } : undef },' \
      --gpu-gated --referenced-only HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] && ! grep -qxF '@tests/runtest-bad_owner_mixed' "$out"; then
      report_mutant 0 "$bd_owner_label"
    else
      report_mutant 1 "$bd_owner_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  bd_rule_label='negative control: reading raw rule backend markers lets reasonless cc suppress plan GPU routing'
  if run_affected_mutant "$bd_rule_label" \
      'push @rule_backend_stanzas, { %$ds, pinned_bks => \@pinned_bks } if $ds->{kind} eq "rule" && @pinned_bks;' \
      'push @rule_backend_stanzas, { %$ds, pinned_bks => [ map { @$_ } dfields($ds->{x}, "affected_rule_backends") ] } if $ds->{kind} eq "rule" && defined dfield($ds->{x}, "affected_rule_backends");' \
      --gpu-gated --referenced-only HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] && ! grep -qxF '@tests/runtest-variant_owner-badcc' "$out"; then
      report_mutant 0 "$bd_rule_label"
    else
      report_mutant 1 "$bd_rule_label" "exit $rc; out: $(tr '\n' ' ' <"$out")"
    fi
  fi
  # 6. Diff inside sibling definition `used` only: plan only lists `gate`, so no GPU routing.
  printf 'let gate = 1\nlet used = 20\n' >"$repo/lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  expect 'a diff in an undeclared sibling definition routes no backend-default reader under --gpu-gated' 0
  # 7. Comment-only diff in gpu_core.ml: touches no definition, so no routing.
  printf '(* harmless comment *)\nlet gate = 1\nlet used = 2\n' >"$repo/lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  expect 'a comment-only diff routes no backend-default reader' 0
  git_q checkout -q -- lib/gpu_core.ml || exit 2
  # 7b. Same-named module in another library (`other_lib/gpu_core.ml`): must NOT route `lib`'s default.
  printf 'let gate = 999\nlet other_used = 200\n' >"$repo/other_lib/gpu_core.ml"
  affected --gpu-gated --referenced-only HEAD
  expect 'a same-named module edit in another library routes no reader of the declaring library default' 0
  git_q checkout -q -- other_lib/gpu_core.ml || exit 2
  # 8. Whole-module --files: conservatively covers every definition of Gpu_core.
  affected --gpu-gated --referenced-only --files lib/gpu_core.ml
  expect 'a whole-module --files change routes declared GPU readers and still excludes undeclared and cc-only' 0 \
    @tests/runtest-bad_owner_mixed @tests/runtest-declared @tests/runtest-variant_owner @tests/runtest-variant_owner-badcc @tests/slow-exec_reader
  # 9. Malformed or undefined backend-default marker refuses fail-closed (exit 2).
  printf '(test\n ; ocannl-backend-default: unknown-plan -- reads undefined default\n (name bad)\n (modules bad))\n' >>"$repo/tests/dune"
  printf 'let () = ()\n' >"$repo/tests/bad.ml"
  affected --files lib/gpu_core.ml
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -q 'names `unknown-plan`, which no `(library)` stanza defines' "$err"; then
    report 0 'an undefined backend-default reader name fails closed (exit 2)'
  else report 1 'an undefined backend-default reader name fails closed (exit 2)' "exit $rc; $(cat "$err")"; fi
  git_q checkout -q -- tests/dune && rm -f "$repo/tests/bad.ml" || exit 2
  repo=$saved_repo
fi

if harness_leg 'sweep-driver rules emit reached-by-sweep-driver lines for literal .sh deps alone #sweep-driver'; then
  saved_repo=$repo
  repo=$TMP/sweep-driver-repo
  mkdir -p "$repo/tools" "$repo/test/operations" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/test/operations/dune" <<'DUNE'
(executable (name sweep_harness_driver) (modules sweep_harness_driver))
(rule
 (alias runtest-sweep_probe)
 (deps probe.sh data.txt)
 (action (run %{dep:sweep_harness_driver.exe} %{dep:probe.sh})))
(rule
 (alias runtest-other)
 (deps probe.sh)
 (action (progn)))
DUNE
  printf 'let () = ()\n' >"$repo/test/operations/sweep_harness_driver.ml"
  printf '#!/bin/sh\n:\n' >"$repo/test/operations/probe.sh"
  printf 'data\n' >"$repo/test/operations/data.txt"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm sweep-driver-fixture || exit 2
  affected --files test/operations/probe.sh
  if [ "$rc" = 0 ] &&
     grep -qxF 'affected: test/operations/probe.sh: reached by sweep driver alias @test/operations/runtest-sweep_probe' "$err" &&
     ! grep -qF 'reached by sweep driver alias @test/operations/runtest-other' "$err" &&
     grep -qxF 'affected: test/operations/probe.sh: named as a dependency by the rule of @test/operations/runtest-other' "$err"; then
    report 0 'a sweep-driver rule emits reached-by-sweep-driver for its literal .sh dep; a non-sweep rule does not'
  else
    report 1 'a sweep-driver rule emits reached-by-sweep-driver for its literal .sh dep; a non-sweep rule does not' \
      "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"
  fi
  affected --files test/operations/data.txt
  if [ "$rc" = 0 ] && ! grep -qF 'reached by sweep driver alias' "$err"; then
    report 0 'a non-shell dep of a sweep-driver rule emits no reached-by-sweep-driver line'
  else
    report 1 'a non-shell dep of a sweep-driver rule emits no reached-by-sweep-driver line' \
      "exit $rc; stderr: $(cat "$err")"
  fi
  OCANNL_TOOL_AFFECTED_PROBE=0 affected --files test/operations/probe.sh
  if [ "$rc" = 0 ] &&
     grep -qxF 'affected: test/operations/probe.sh: sweep-driver reach unavailable (dune probe did not run)' "$err"; then
    report 0 'disabling the Dune probe reports sweep-driver reach unavailable for a changed .sh file'
  else
    report 1 'disabling the Dune probe reports sweep-driver reach unavailable for a changed .sh file' \
      "exit $rc; stderr: $(cat "$err")"
  fi
  sweep_label='negative control: disabling runs_sweep_driver drops the sweep-driver reach line'
  if run_affected_mutant "$sweep_label" \
      'if runs_sweep_driver($by_name{$n});' \
      'if 0;' --files test/operations/probe.sh; then
    if [ "$rc" = 0 ] && ! grep -qF 'reached by sweep driver alias' "$err"; then
      report_mutant 0 "$sweep_label"
    else
      report_mutant 1 "$sweep_label" "exit $rc; $(cat "$err")"
    fi
  fi
  repo=$saved_repo
fi

if harness_leg 'targets-out and slow- alias backends'; then
  saved_repo=$repo
  repo=$TMP/targets-slow-project
  mkdir -p "$repo/tools" "$repo/lib" "$repo/tests" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$HERE/test-run.sh" "$repo/tools/" || exit 2
  while IFS= read -r rel; do
    mkdir -p "$repo/$(dirname "$rel")" && cp "$HERE/../$rel" "$repo/$rel" || exit 2
  done < <(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$HERE/test-run.sh")
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  (cd "$repo/lib" && printf '(library (name slow_core) (modules slow_core))\n' >dune)
  printf 'let used = 1\nlet other = 2\n' >"$repo/lib/slow_core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name direct_run) (modules direct_run) (libraries slow_core))
(test (name link_run) (modules link_run) (libraries slow_core))
(executable (name ship_arm_runner) (modules ship_arm_runner) (libraries slow_core))
(rule
 (alias slow-tune_ship_arm)
 (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 (alias slow-env_nested)
 (deps (:cfg (env_var OCANNL_BACKEND)))
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: cc -- CPU pinned slow rule
 (alias slow-cc_only)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: none -- links no backend at run time
 (alias slow-none_only)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: hip, cuda -- AMD and NVIDIA GPU backends
 (alias slow-multi_gpu)
 (action (run %{exe:ship_arm_runner.exe})))
(executable
 ; ocannl-backend: hip -- wrong stanza must be ignored when rule declares backend
 (name rule_beats_exe)
 (modules rule_beats_exe)
 (libraries slow_core))
(rule
 ; ocannl-backend: metal -- rule owns the backend declaration
 (alias slow-rule_beats_exe)
 (action (run %{exe:rule_beats_exe.exe})))
(executable
 ; ocannl-backend: hip -- wrong stanza alone must never supply a backend
 (name exe_only_unreadable)
 (modules exe_only_unreadable)
 (libraries slow_core))
(rule
 (alias slow-exe_only_unreadable)
 (action (run %{exe:exe_only_unreadable.exe})))
(alias
 (name slow-agg_widen)
 (deps
  (alias slow-none_only)
  (alias slow-tune_ship_arm)))
(rule
 ; ocannl-backend: cc -- combined with alias stanza deps below
 (alias slow-rule_plus_alias)
 (action (run %{exe:ship_arm_runner.exe})))
(alias
 (name slow-rule_plus_alias)
 (deps
  (alias slow-multi_gpu)))
(alias
 (name slow-agg_file_dep)
 (deps
  (alias slow-cc_only)
  agg_note.txt))
(alias
 (name slow-agg_with_include)
 (deps
  (alias slow-cc_only)
  (:include agg_deps.sexp)))
(alias
 (name slow-agg_env_var)
 (deps
  (alias slow-cc_only)
  (env_var OCANNL_BACKEND)))
(alias
 (name slow-agg_universe)
 (deps
  (alias slow-cc_only)
  (universe)))
(alias
 (name slow-agg_sandbox)
 (deps
  (alias slow-cc_only)
  (sandbox always)))
(rule
 ; ocannl-backend: cc -- enabled_if stanza must report unknown
 (alias slow-enabled_if)
 (enabled_if true)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 (alias slow-undeclared)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: metl -- typo in backend vocabulary
 (alias slow-bad_marker)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: cc -- contradictory with env_var declaration
 (alias slow-both_decl)
 (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:ship_arm_runner.exe})))
(executable (name link_slow) (modules link_slow) (libraries slow_core))
(rule
 (alias slow-link_only_any)
 (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:link_slow.exe})))
DUNE
  for f in direct_run ship_arm_runner rule_beats_exe exe_only_unreadable; do
    printf 'let () = ignore Slow_core.used\n' >"$repo/tests/$f.ml"
  done
  for f in link_run link_slow; do
    printf 'let () = ignore Slow_core.other\n' >"$repo/tests/$f.ml"
  done
  : >"$repo/tests/agg_note.txt"
  printf '(agg_note.txt)\n' >"$repo/tests/agg_deps.sexp"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2
  printf 'let used = 10\nlet other = 2\n' >"$repo/lib/slow_core.ml"

  # 1. Baseline without --targets-out: stdout stays bare @alias lines, slow- backends on stderr.
  affected HEAD
  cp "$out" "$TMP/ts-base-out"
  direct_aliases=(
    @tests/runtest-direct_run
    @tests/slow-agg_env_var
    @tests/slow-agg_file_dep
    @tests/slow-agg_sandbox
    @tests/slow-agg_universe
    @tests/slow-agg_widen
    @tests/slow-agg_with_include
    @tests/slow-bad_marker
    @tests/slow-both_decl
    @tests/slow-cc_only
    @tests/slow-enabled_if
    @tests/slow-env_nested
    @tests/slow-exe_only_unreadable
    @tests/slow-multi_gpu
    @tests/slow-none_only
    @tests/slow-rule_beats_exe
    @tests/slow-rule_plus_alias
    @tests/slow-tune_ship_arm
    @tests/slow-undeclared
  )
  all_aliases=(
    "${direct_aliases[@]}"
    @tests/runtest-link_run
    @tests/slow-link_only_any
  )
  expect 'baseline full list includes both direct and link-only aliases as bare operands' 0 "${all_aliases[@]}"
  cat >"$TMP/ts-want-slow" <<'WANT'
affected: slow: @tests/slow-agg_env_var: unknown
affected: slow: @tests/slow-agg_file_dep: unknown
affected: slow: @tests/slow-agg_sandbox: unknown
affected: slow: @tests/slow-agg_universe: unknown
affected: slow: @tests/slow-agg_widen: any
affected: slow: @tests/slow-agg_with_include: unknown
affected: slow: @tests/slow-bad_marker: unknown
affected: slow: @tests/slow-both_decl: unknown
affected: slow: @tests/slow-cc_only: cc
affected: slow: @tests/slow-enabled_if: unknown
affected: slow: @tests/slow-env_nested: any
affected: slow: @tests/slow-exe_only_unreadable: unknown
affected: slow: @tests/slow-link_only_any: any
affected: slow: @tests/slow-multi_gpu: cuda,hip
affected: slow: @tests/slow-none_only: none
affected: slow: @tests/slow-rule_beats_exe: metal
affected: slow: @tests/slow-rule_plus_alias: cc,cuda,hip
affected: slow: @tests/slow-tune_ship_arm: any
affected: slow: @tests/slow-undeclared: unknown
WANT
  grep '^affected: slow: ' "$err" >"$TMP/ts-got-slow" || true
  if cmp -s "$TMP/ts-want-slow" "$TMP/ts-got-slow"; then
    report 0 'every slow- alias reports its declared backend (direct rule, alias-only aggregator, or unknown gate; never name-guessed)'
  else
    report 1 'every slow- alias reports its declared backend (direct rule, alias-only aggregator, or unknown gate; never name-guessed)' \
      "$(diff -u "$TMP/ts-want-slow" "$TMP/ts-got-slow")"
  fi

  # 2. --targets-out writes exactly the direct tier from the same full invocation; stdout is byte-identical.
  tfile=$TMP/ts-direct.targets
  rm -f "$tfile"
  affected --targets-out "$tfile" HEAD
  printf '%s\n' "${direct_aliases[@]}" >"$TMP/ts-want-direct"
  if [ "$rc" = 0 ] && cmp -s "$TMP/ts-base-out" "$out" && [ -f "$tfile" ] &&
     head -n 1 "$tfile" | grep -q '^# affected: direct tier ' &&
     grep -v '^#' "$tfile" | cmp -s - "$TMP/ts-want-direct"; then
    report 0 '--targets-out writes exactly the direct tier while keeping stdout byte-identical to the full list'
  else
    report 1 '--targets-out writes exactly the direct tier while keeping stdout byte-identical to the full list' \
      "exit $rc; file: $(cat "$tfile" 2>&1)"
  fi

  # 3. Existing regular file is replaced atomically; relative path works through test-run.sh affected
  #    including when --targets-out immediately follows --since.
  caller_sub=$TMP/ts-caller-sub
  mkdir -p "$caller_sub" || exit 2
  printf 'stale-content\n' >"$caller_sub/rel.targets"
  rc=0
  (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out rel.targets HEAD) >"$out" 2>"$err" || rc=$?
  rel_ok=1
  if [ "$rc" = 0 ] && cmp -s "$TMP/ts-base-out" "$out" &&
     grep -v '^#' "$caller_sub/rel.targets" | cmp -s - "$TMP/ts-want-direct" &&
     [ ! -e "$repo/rel.targets" ]; then
    rc=0
    (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --since --targets-out rel-since.targets HEAD) >"$out" 2>"$err" || rc=$?
    if [ "$rc" != 0 ] || ! cmp -s "$TMP/ts-base-out" "$out" ||
       ! grep -v '^#' "$caller_sub/rel-since.targets" | cmp -s - "$TMP/ts-want-direct" ||
       [ -e "$repo/rel-since.targets" ]; then
      rel_ok=0
    fi
    rc=0
    (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out=rel-eq.targets HEAD) >"$out" 2>"$err" || rc=$?
    if [ "$rc" != 0 ] || ! cmp -s "$TMP/ts-base-out" "$out" ||
       ! grep -v '^#' "$caller_sub/rel-eq.targets" | cmp -s - "$TMP/ts-want-direct" ||
       [ -e "$repo/rel-eq.targets" ]; then
      rel_ok=0
    fi
  else
    rel_ok=0
  fi
  if [ "$rel_ok" = 1 ]; then
    report 0 'test-run.sh affected resolves relative --targets-out from caller cwd (also after --since and with =) and replaces an existing regular file'
  else
    report 1 'test-run.sh affected resolves relative --targets-out from caller cwd (also after --since and with =) and replaces an existing regular file' \
      "exit $rc; file: $(cat "$caller_sub/rel.targets" "$caller_sub/rel-since.targets" "$caller_sub/rel-eq.targets" 2>&1); stderr: $(tail -n 5 "$err" | tr '\n' '|')"
  fi
  # Negative control (self-checked): dropping OCANNL_TOOL_CALLER_PWD resolution writes
  # into repo root instead of caller cwd when invoked from the repo root with caller cwd handed in.
  m_cwd_label='negative control: dropping OCANNL_TOOL_CALLER_PWD writes relative --targets-out to repo root instead of caller cwd'
  rm -f "$caller_sub/rel-ctrl.targets" "$repo/rel-ctrl.targets"
  if OCANNL_TOOL_CALLER_PWD="$caller_sub" run_affected_mutant "$m_cwd_label" \
      'if [ -n "${OCANNL_TOOL_CALLER_PWD:-}" ]; then' \
      'if false; then' \
      --cwd "$repo" --targets-out rel-ctrl.targets HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       [ ! -e "$caller_sub/rel-ctrl.targets" ] && [ -f "$repo/rel-ctrl.targets" ]; then
      report_mutant 0 "$m_cwd_label"
    else
      report_mutant 1 "$m_cwd_label" \
        "exit $rc; caller=$(ls -l "$caller_sub/rel-ctrl.targets" 2>&1); repo=$(ls -l "$repo/rel-ctrl.targets" 2>&1)"
    fi
  fi
  rm -f "$caller_sub/rel-ctrl.targets" "$repo/rel-ctrl.targets"
  # Single-parser dune-need handoff: `--targets-out --harnesses` and `--why --harnesses`
  # treat `--harnesses` as the flag operand (still selecting dune / resolving against caller cwd),
  # never as the no-dune `--harnesses` flag.
  rm -f "$caller_sub/--harnesses" "$repo/--harnesses"
  rc=0
  (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out --harnesses HEAD) >"$out" 2>"$err" || rc=$?
  nodune_path=
  IFS=: read -r -a path_dirs <<<"$PATH"
  for d in "${path_dirs[@]}"; do [ -x "$d/dune" ] || nodune_path=${nodune_path:+$nodune_path:}$d; done
  nd_rc=0
  (cd "$caller_sub" && PATH="$nodune_path" "$repo/tools/test-run.sh" affected --targets-out --harnesses HEAD) \
    >"$TMP/ts-nd.out" 2>"$TMP/ts-nd.err" || nd_rc=$?
  nd_why_rc=0
  (cd "$caller_sub" && PATH="$nodune_path" "$repo/tools/test-run.sh" affected --why --harnesses HEAD) \
    >"$TMP/ts-nd-why.out" 2>"$TMP/ts-nd-why.err" || nd_why_rc=$?
  if [ "$rc" = 0 ] && [ -f "$caller_sub/--harnesses" ] && [ ! -e "$repo/--harnesses" ] &&
     grep -v '^#' "$caller_sub/--harnesses" | cmp -s - "$TMP/ts-want-direct" &&
     [ "$nd_rc" = 2 ] && grep -qF 'test-run: dune not found' "$TMP/ts-nd.err" &&
     [ "$nd_why_rc" = 2 ] && grep -qF 'test-run: dune not found' "$TMP/ts-nd-why.err"; then
    report 0 'test-run.sh affected delegates option parsing to affected-tests.sh so --harnesses operands still select dune'
  else
    report 1 'test-run.sh affected delegates option parsing to affected-tests.sh so --harnesses operands still select dune' \
      "rc=$rc nd_rc=$nd_rc nd_err=$(tr '\n' '|' <"$TMP/ts-nd.err") nd_why_rc=$nd_why_rc nd_why_err=$(tr '\n' '|' <"$TMP/ts-nd-why.err")"
  fi
  rm -f "$caller_sub/--harnesses" "$repo/--harnesses"

  # 4. --referenced-only omits link-only slow- aliases from both stdout and slow- stderr lines.
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && ! grep -q '@tests/slow-link_only_any' "$out" &&
     ! grep -q '^affected: slow: @tests/slow-link_only_any' "$err"; then
    report 0 '--referenced-only omits link-only slow- aliases from stdout and affected: slow: lines'
  else
    report 1 '--referenced-only omits link-only slow- aliases from stdout and affected: slow: lines' \
      "exit $rc; stderr: $(grep '^affected: slow:' "$err" | tr '\n' '|')"
  fi

  # 5. INCOMPLETE / UNMAPPED (exit 3) refuses to write --targets-out (absent stays absent; existing untouched).
  inc_new=$TMP/ts-inc-new.targets
  inc_old=$TMP/ts-inc-old.targets
  rm -f "$inc_new"
  printf 'keep-me\n' >"$inc_old"
  affected --targets-out "$inc_new" --files nowhere/ghost.ml
  inc_ok=1
  if [ "$rc" = 3 ] && [ ! -e "$inc_new" ] && grep -q 'list is INCOMPLETE.*not writing' "$err" &&
     alias_reader_completed && [ "$verdict" = incomplete ]; then
    affected --targets-out "$inc_old" --files nowhere/ghost.ml
    if [ "$rc" = 3 ] && [ "$(cat "$inc_old")" = keep-me ] && alias_reader_completed && [ "$verdict" = incomplete ]; then
      report 0 'INCOMPLETE / UNMAPPED (exit 3) refuses to write --targets-out, leaving absent absent and existing untouched'
    else inc_ok=0; fi
  else inc_ok=0; fi
  [ "$inc_ok" = 1 ] || report 1 'INCOMPLETE / UNMAPPED (exit 3) refuses to write --targets-out, leaving absent absent and existing untouched' \
    "exit $rc; new_exists=$([ -e "$inc_new" ] && echo yes || echo no); old=$(cat "$inc_old" 2>&1); stderr: $(tail -n 4 "$err" | tr '\n' '|')"

  # 6. Closed destination-kind refusals (exit 2, stdout empty, destinations untouched, no temp files left).
  dest_dir=$TMP/ts-dest-kinds
  mkdir -p "$dest_dir/sub" || exit 2
  printf 'real-target\n' >"$dest_dir/real.txt"
  ln -s "$dest_dir/real.txt" "$dest_dir/live-link" || exit 2
  ln -s "$dest_dir/missing.txt" "$dest_dir/dangling-link" || exit 2
  mkfifo "$dest_dir/named.fifo" || exit 2
  dest_ok=1 dest_detail=
  for spec in \
    "$dest_dir/no-such-parent/out.targets|parent directory" \
    "$dest_dir/sub|refusing directory" \
    "$dest_dir/sub/|ends with" \
    "$dest_dir/live-link|refusing symlink" \
    "$dest_dir/dangling-link|refusing symlink" \
    "$dest_dir/named.fifo|refusing FIFO" \
    "/dev/null|refusing device" \
    "/dev/fd/1|refusing descriptor path" \
    "-|is not a file path"; do
    dpath=${spec%%|*}
    dwant=${spec#*|}
    affected --targets-out "$dpath" HEAD
    if [ "$rc" != 2 ] || [ -s "$out" ] || ! grep -qF -- "$dwant" "$err"; then
      dest_ok=0
      dest_detail="$dpath: exit $rc, stdout [$(cat "$out")], stderr [$(tr '\n' '|' <"$err")]"
      break
    fi
  done
  if [ "$dest_ok" = 1 ] && [ "$(cat "$dest_dir/real.txt")" = real-target ] && [ -L "$dest_dir/live-link" ] &&
     [ -L "$dest_dir/dangling-link" ] && [ -p "$dest_dir/named.fifo" ] &&
     [ -z "$(find "$dest_dir" -name '.affected-targets.*')" ]; then
    report 0 '--targets-out refuses every destination kind outside absent/regular file without modifying it or leaving temp files'
  else
    report 1 '--targets-out refuses every destination kind outside absent/regular file without modifying it or leaving temp files' "$dest_detail"
  fi

  # 7. Option errors: empty value, duplicate, incompatible with --harnesses / --harness-census.
  opt_ok=1 opt_detail=
  for spec in \
    "--targets-out=|--targets-out requires a file" \
    "--targets-out $TMP/a.t --targets-out $TMP/b.t|--targets-out given twice" \
    "--harnesses --targets-out $TMP/a.t|--harnesses prints no alias" \
    "--harness-census --targets-out $TMP/a.t|--harness-census prints no alias"; do
    oargs=${spec%%|*}
    owant=${spec#*|}
    # shellcheck disable=SC2086
    affected $oargs HEAD
    if [ "$rc" != 2 ] || [ -s "$out" ] || ! grep -qF -- "$owant" "$err"; then
      opt_ok=0; opt_detail="$oargs: exit $rc; $(tr '\n' '|' <"$err")"; break
    fi
  done
  if [ "$opt_ok" = 1 ]; then
    report 0 '--targets-out refuses empty value, duplicate flag, and --harnesses/--harness-census combinations'
  else
    report 1 '--targets-out refuses empty value, duplicate flag, and --harnesses/--harness-census combinations' "$opt_detail"
  fi

  # 8. Negative controls (mutants).
  # 8a. Leaking link-only aliases into --targets-out must be caught.
  m_dir_label='negative control: --targets-out writes only direct aliases (not link-only ones)'
  m_dir_file=$TMP/ts-m-direct.targets
  rm -f "$m_dir_file"
  if run_affected_mutant "$m_dir_label" \
      'my $body = $hdr . join("", map { "$_\n" } @direct_selected);' \
      'my $body = $hdr . join("", map { "$_\n" } @selected);' \
      --targets-out "$m_dir_file" HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] && [ -f "$m_dir_file" ] &&
       grep -qxF '@tests/runtest-link_run' "$m_dir_file"; then
      report_mutant 0 "$m_dir_label"
    else
      report_mutant 1 "$m_dir_label" "exit $rc; file: $(cat "$m_dir_file" 2>&1)"
    fi
  fi
  rm -f "$m_dir_file"

  # 8b. Dropping the INCOMPLETE guard must write the file on exit 3 (caught by our control).
  m_inc_label='negative control: dropping the INCOMPLETE guard writes --targets-out on UNMAPPED'
  m_inc_file=$TMP/ts-m-inc.targets
  rm -f "$m_inc_file"
  if run_affected_mutant "$m_inc_label" \
      'if (length $targets_out && !$verdict{incomplete}) {' \
      'if (length $targets_out) {' \
      --targets-out "$m_inc_file" --files nowhere/ghost.ml; then
    if alias_reader_completed && [ "$rc" = 3 ] && [ -f "$m_inc_file" ]; then
      report_mutant 0 "$m_inc_label"
    else
      report_mutant 1 "$m_inc_label" "exit $rc; exists=$([ -f "$m_inc_file" ] && echo yes || echo no)"
    fi
  fi
  rm -f "$m_inc_file"

  # 8c. Using stat instead of lstat (without the symlink check) follows a symlink to a regular file and fails to refuse it.
  m_sym_label='negative control: using stat instead of lstat fails to refuse a symlink destination'
  ln -sf "$dest_dir/real.txt" "$dest_dir/m-link" || exit 2
  if run_affected_mutant "$m_sym_label" \
      'if (lstat($path)) {' \
      'if (stat($path)) {' \
      --edit 'die "--targets-out: refusing symlink `$path`\n" if -l _;' '0;' \
      --noop-refuses 'refusing symlink' \
      --targets-out "$dest_dir/m-link" HEAD; then
    if [ "$rc" = 0 ]; then
      report_mutant 0 "$m_sym_label"
    else
      report_mutant 1 "$m_sym_label" "exit $rc; stderr: $(tail -n 3 "$err" | tr '\n' '|')"
    fi
  fi
  rm -f "$dest_dir/m-link"

  # 8d. Disabling env_var detection turns slow-tune_ship_arm from any to unknown.
  m_ev_label='negative control: disabling env_var reading loses any on slow-tune_ship_arm'
  if run_affected_mutant "$m_ev_label" \
      'return 1 if @$x == 2 && $x->[0] eq "env_var" && !ref $x->[1] && $x->[1] eq $name;' \
      'return 0;' \
      HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests/slow-tune_ship_arm: unknown' "$err"; then
      report_mutant 0 "$m_ev_label"
    else
      report_mutant 1 "$m_ev_label" "exit $rc; line: $(grep 'slow-tune_ship_arm' "$err" | tr '\n' '|')"
    fi
  fi

  # 8e. Disabling marker reading turns slow-cc_only from cc to unknown.
  m_mk_label='negative control: disabling marker reading loses cc on slow-cc_only'
  if run_affected_mutant "$m_mk_label" \
      'my @mbks = map { @$_ } @mfields;' \
      'my @mbks = ();' \
      HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests/slow-cc_only: unknown' "$err"; then
      report_mutant 0 "$m_mk_label"
    else
      report_mutant 1 "$m_mk_label" "exit $rc; line: $(grep 'slow-cc_only' "$err" | tr '\n' '|')"
    fi
  fi

  # 8f. Disabling alias-stanza delegation turns slow-agg_widen from any to unknown.
  m_agg_label='negative control: disabling alias aggregator resolution loses any on slow-agg_widen'
  if run_affected_mutant "$m_agg_label" \
      'if (@al_stanzas) {' \
      'if (0) {' \
      HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests/slow-agg_widen: unknown' "$err"; then
      report_mutant 0 "$m_agg_label"
    else
      report_mutant 1 "$m_agg_label" "exit $rc; line: $(grep 'slow-agg_widen' "$err" | tr '\n' '|')"
    fi
  fi

  # 8g. Directory with `(include ...)` reports unknown, and dropping the gate reports cc.
  mkdir -p "$repo/tests_inc" || exit 2
  printf '(include extra.inc)\n(rule\n ; ocannl-backend: cc -- local rule beside include\n (alias slow-in_inc)\n (action (progn)))\n' >"$repo/tests_inc/dune"
  printf '(rule (alias runtest-extra) (action (progn)))\n' >"$repo/tests_inc/extra.inc"
  affected --files tests_inc/dune
  if alias_reader_completed && [ "$rc" = 0 ] &&
     grep -qxF 'affected: slow: @tests_inc/slow-in_inc: unknown' "$err"; then
    report 0 'an alias in a directory whose dune file has an include stanza reports unknown'
  else
    report 1 'an alias in a directory whose dune file has an include stanza reports unknown' \
      "exit $rc; $(grep '^affected: slow:' "$err" | tr '\n' '|')"
  fi
  m_incdir_label='negative control: dropping the directory include gate reports cc instead of unknown'
  if run_affected_mutant "$m_incdir_label" \
      'if grep { $_->{kind} =~ /^(?:dynamic_)?include$/ } @$stanzas;' \
      'if 0;' \
      --files tests_inc/dune; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests_inc/slow-in_inc: cc' "$err"; then
      report_mutant 0 "$m_incdir_label"
    else
      report_mutant 1 "$m_incdir_label" "exit $rc; line: $(grep 'slow-in_inc' "$err" | tr '\n' '|')"
    fi
  fi
  rm -rf "$repo/tests_inc"

  # 9. Producer-to-consumer boundary: an alias containing a comma (`tests,extra`) that
  #    `test-run.sh --targets-file` rejects must be refused by `--targets-out` (exit 2)
  #    without overwriting an existing destination file.
  mkdir -p "$repo/tests,extra" || exit 2
  cat >"$repo/tests,extra/dune" <<'DUNE'
(rule
 ; ocannl-backend: cc -- CPU rule in a comma-named directory
 (alias slow-comma)
 (action (progn)))
DUNE
  comma_target=$TMP/ts-comma.targets
  printf 'keep-existing\n' >"$comma_target"
  affected --targets-out "$comma_target" --files 'tests,extra/dune'
  if [ "$rc" = 2 ] && [ ! -s "$out" ] &&
     grep -qF '@tests,extra/slow-comma' "$err" &&
     grep -qF 'not a valid --targets-file operand' "$err" &&
     [ "$(cat "$comma_target")" = keep-existing ]; then
    report 0 '--targets-out refuses an alias rejected by test-run.sh --targets-file and preserves any existing file'
  else
    report 1 '--targets-out refuses an alias rejected by test-run.sh --targets-file and preserves any existing file' \
      "exit $rc; stdout [$(cat "$out")]; file [$(cat "$comma_target" 2>&1)]; stderr [$(tr '\n' '|' <"$err")]"
  fi
  m_op_label='negative control: disabling the targets-file operand allowlist publishes an operand test-run.sh rejects'
  printf 'keep-existing\n' >"$comma_target"
  if run_affected_mutant "$m_op_label" \
      'unless $op =~ $targets_operand_re;' \
      'unless 1;' \
      --noop-refuses 'not a valid --targets-file operand' \
      --targets-out "$comma_target" --files 'tests,extra/dune'; then
    if [ "$rc" = 0 ] && grep -qxF '@tests,extra/slow-comma' "$comma_target"; then
      # Confirm test-run.sh --targets-file indeed rejects that published file.
      tr_rc=0
      (cd "$TMP" && "$repo/tools/test-run.sh" plan --targets-file "$comma_target") >"$TMP/tr-comma.out" 2>"$TMP/tr-comma.err" || tr_rc=$?
      if [ "$tr_rc" = 2 ] && grep -qF 'not an alias operand' "$TMP/tr-comma.err"; then
        report_mutant 0 "$m_op_label"
      else
        report_mutant 1 "$m_op_label" "expected test-run.sh plan to reject mutant file; exit $tr_rc; $(cat "$TMP/tr-comma.err")"
      fi
    else
      report_mutant 1 "$m_op_label" "exit $rc; file: $(cat "$comma_target" 2>&1); stderr: $(tail -n 3 "$err" | tr '\n' '|')"
    fi
  fi
  # Shared allowlist proof: changing TARGETS_OPERAND_RE in tools/test-run.sh alone
  # changes both affected --targets-out and test-run.sh --targets-file together, and
  # removing it fails closed without touching the destination file.
  cp "$repo/tools/test-run.sh" "$TMP/ts-test-run.orig" || exit 2
  awk -v q="'" '/^TARGETS_OPERAND_RE=/ { print "TARGETS_OPERAND_RE=" q "^@@?[A-Za-z0-9_.+,/-]+$" q; next } { print }' \
    "$TMP/ts-test-run.orig" >"$repo/tools/test-run.sh" && chmod +x "$repo/tools/test-run.sh" || exit 2
  if cmp -s "$TMP/ts-test-run.orig" "$repo/tools/test-run.sh"; then
    report 1 'shared TARGETS_OPERAND_RE: mutating test-run.sh updates both producer and consumer' 'edit matched nothing'
  else
    rm -f "$comma_target"
    affected --targets-out "$comma_target" --files 'tests,extra/dune'
    tr_rc=0
    (cd "$TMP" && OCANNL_BACKEND=cc "$repo/tools/test-run.sh" plan --targets-file "$comma_target") >"$TMP/tr-comma-ok.out" 2>"$TMP/tr-comma-ok.err" || tr_rc=$?
    if [ "$rc" = 0 ] && grep -qxF '@tests,extra/slow-comma' "$comma_target" &&
       [ "$tr_rc" = 0 ] && grep -qF '@tests,extra/slow-comma' "$TMP/tr-comma-ok.out"; then
      report 0 'shared TARGETS_OPERAND_RE: widening it in test-run.sh alone updates both affected --targets-out and test-run.sh --targets-file'
    else
      report 1 'shared TARGETS_OPERAND_RE: widening it in test-run.sh alone updates both affected --targets-out and test-run.sh --targets-file' \
        "affected rc=$rc; tr_rc=$tr_rc; file=$(cat "$comma_target" 2>&1); tr_out=$(cat "$TMP/tr-comma-ok.out"); tr_err=$(cat "$TMP/tr-comma-ok.err")"
    fi
  fi
  grep -v '^TARGETS_OPERAND_RE=' "$TMP/ts-test-run.orig" >"$repo/tools/test-run.sh" && chmod +x "$repo/tools/test-run.sh" || exit 2
  printf 'keep-missing\n' >"$comma_target"
  affected --targets-out "$comma_target" --files 'tests,extra/dune'
  if [ "$rc" = 2 ] && grep -qF 'TARGETS_OPERAND_RE' "$err" && [ "$(cat "$comma_target")" = keep-missing ]; then
    report 0 'shared TARGETS_OPERAND_RE: missing definition in test-run.sh fails closed and preserves existing destination'
  else
    report 1 'shared TARGETS_OPERAND_RE: missing definition in test-run.sh fails closed and preserves existing destination' \
      "exit $rc; file=$(cat "$comma_target" 2>&1); stderr=$(tail -n 3 "$err" | tr '\n' '|')"
  fi
  cp "$TMP/ts-test-run.orig" "$repo/tools/test-run.sh" && chmod +x "$repo/tools/test-run.sh" || exit 2
  rm -rf "$repo/tests,extra" "$comma_target"

  repo=$saved_repo
fi

if harness_leg 'CROSS-CUTTING advice names ppx-output-diff for a changed ppx driver source'; then
  saved_repo=$repo
  repo=$TMP/ppx-advice-repo
  # Split the script filename so harness-census does not treat this leg as executing it.
  ppx_diff_cmd="tools/ppx-output-diff"".sh"
  mkdir -p "$repo/tools" "$repo/ppx" "$repo/lib" "$repo/tests" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/ppx/dune" <<'DUNE'
(library
 (name demo_ppx)
 (kind ppx_rewriter)
 (modules demo_ppx))
(library
 (name narrow_ppx)
 (kind ppx_deriver)
 (modules narrow_ppx))
DUNE
  printf 'let x = 1\n' >"$repo/ppx/demo_ppx.ml"
  printf 'let y = 1\n' >"$repo/ppx/narrow_ppx.ml"
  cat >"$repo/lib/dune" <<'DUNE'
(library
 (name core_lib)
 (modules core))
DUNE
  printf 'let v = 1\n' >"$repo/lib/core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name t1) (modules t1) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t2) (modules t2) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t3) (modules t3) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t4) (modules t4) (libraries core_lib) (preprocess (pps demo_ppx)))
(test (name t5) (modules t5) (libraries core_lib) (preprocess (pps narrow_ppx)))
DUNE
  for n in t1 t2 t3 t4 t5; do
    printf 'let () = ignore Core.v\n' >"$repo/tests/$n.ml"
  done
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

  # 1. Changed ppx_rewriter source reaching most of the suite -> CROSS-CUTTING + ppx advice naming the diff tool.
  affected --files ppx/demo_ppx.ml
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=cross-cutting' "$err" &&
     grep -qFx "affected: CROSS-CUTTING ppx advice: changed ppx driver source(s) (ppx/demo_ppx.ml): run \`$ppx_diff_cmd [--expect-source-changes] BASE HEAD\` to verify expanded-source reach" "$err"; then
    report 0 'CROSS-CUTTING change to a ppx_rewriter source emits ppx advice naming ppx-output-diff'
  else
    report 1 'CROSS-CUTTING change to a ppx_rewriter source emits ppx advice naming ppx-output-diff' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  # 2. Negative control: CROSS-CUTTING change to a plain library does NOT emit ppx advice.
  affected --files lib/core.ml
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=cross-cutting' "$err" &&
     ! grep -qF "$ppx_diff_cmd" "$err"; then
    report 0 'CROSS-CUTTING change to a non-ppx library omits ppx-output-diff advice'
  else
    report 1 'CROSS-CUTTING change to a non-ppx library omits ppx-output-diff advice' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  # 3. Non-CROSS-CUTTING change to a narrow ppx_deriver does NOT emit CROSS-CUTTING ppx advice.
  affected --files ppx/narrow_ppx.ml
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=ok' "$err" &&
     ! grep -qF 'CROSS-CUTTING ppx advice' "$err"; then
    report 0 'non-CROSS-CUTTING ppx change omits CROSS-CUTTING ppx advice'
  else
    report 1 'non-CROSS-CUTTING ppx change omits CROSS-CUTTING ppx advice' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  # 4. CROSS-CUTTING change to a library alongside a comment-only edit to a ppx_deriver still emits ppx advice.
  printf 'let v = 2\n' >"$repo/lib/core.ml"
  printf '\n(* Comment-only ppx driver edit. *)\n' >>"$repo/ppx/narrow_ppx.ml"
  affected HEAD
  if [ "$rc" = 0 ] &&
     grep -qFx 'affected: verdict=cross-cutting' "$err" &&
     grep -qFx "affected: CROSS-CUTTING ppx advice: changed ppx driver source(s) (ppx/narrow_ppx.ml): run \`$ppx_diff_cmd [--expect-source-changes] BASE HEAD\` to verify expanded-source reach" "$err"; then
    report 0 'CROSS-CUTTING change beside a comment-only ppx_deriver edit still emits ppx advice'
  else
    report 1 'CROSS-CUTTING change beside a comment-only ppx_deriver edit still emits ppx advice' \
      "exit $rc; stderr: $(tail -n 10 "$err" | tr '\n' '|')"
  fi

  repo=$saved_repo
fi

if harness_leg 'For_testing submodule descent and reach'; then
  saved_repo=$repo
  repo=$TMP/ft-repo
  mkdir -p "$repo/tools" "$repo/ftlib" "$repo/ftppx" "$repo/fttests" "$repo/fttrain" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$HERE/test-run.sh" "$repo/tools/" || exit 2
  printf 'exit 0\n' >"$repo/tools/test-harnesses.sh"
  while IFS= read -r rel; do
    mkdir -p "$repo/$(dirname "$rel")" && cp "$HERE/../$rel" "$repo/$rel" || exit 2
  done < <(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$HERE/test-run.sh")
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  : >"$repo/ftfx.opam"
  cat >"$repo/ftlib/dune" <<'DUNE'
(library
 (name ftlib)
 (public_name ftfx.ftlib)
 (modules core wrap seam_own seam_ext seam_user))
DUNE
  cat >"$repo/ftlib/core.ml" <<'ML'
let before_ft x = x + 1
let side_flag = ref false

module Inner = struct
  module For_testing = struct
    let inner_only () = 0
  end
end

module For_testing = struct
  type status = Ok | Err

  let private_helper x = x + 1
  let alpha () = private_helper 0
  let beta () = 2
  let gamma () = 3
  let prefix () = "pfx"
  let describe () = "%{prefix}"
  let eager_helper () = false
  let eager_init = (side_flag := eager_helper (); 0)
  let deferred_init =
    fun () ->
    side_flag := false
end

let after_ft x = x + 2
ML
  cat >"$repo/ftlib/core.mli" <<'MLI'
val before_ft : int -> int

module For_testing : sig
  type status = Ok | Err

  val alpha : unit -> int
  val beta : unit -> int
  val gamma : unit -> int
  val describe : unit -> string
end

val after_ft : int -> int
MLI
  printf 'module C = Core\n' >"$repo/ftlib/wrap.ml"
  cat >"$repo/ftlib/seam_own.ml" <<'ML'
module For_testing = struct
  let hook_fn () = 0
  let pure () = 1
end

let run_with_hook () = For_testing.hook_fn ()
ML
  cat >"$repo/ftlib/seam_own.mli" <<'MLI'
module For_testing : sig
  val hook_fn : unit -> int
  val pure : unit -> int
end

val run_with_hook : unit -> int
MLI
  cat >"$repo/ftlib/seam_ext.ml" <<'ML'
module For_testing = struct
  let read_impl () = 0
  let read_seam () = read_impl ()
  let pure () = 1
end
ML
  cat >"$repo/ftlib/seam_ext.mli" <<'MLI'
module For_testing : sig
  val read_seam : unit -> int
  val pure : unit -> int
end
MLI
  cat >"$repo/ftlib/seam_user.ml" <<'ML'
let check () = Seam_ext.For_testing.read_seam ()
ML
  cat >"$repo/ftppx/dune" <<'DUNE'
(library
 (name ft_ppx)
 (public_name ftfx.ft_ppx)
 (kind ppx_rewriter)
 (modules ft_ppx ft_ppx_helper))
DUNE
  cat >"$repo/ftppx/ft_ppx.ml" <<'ML'
let driver_val = 1

module For_testing = struct
  let ops () = []
  let other () = []
end
ML
  cat >"$repo/ftppx/ft_ppx.mli" <<'MLI'
val driver_val : int

module For_testing : sig
  val ops : unit -> string list
  val other : unit -> string list
end
MLI
  cat >"$repo/ftppx/ft_ppx_helper.ml" <<'ML'
(* Helper beside Ft_ppx: comment names Ft_ppx to pin unchanged .mli exclusion. *)
let helper () = ()
ML
  {
    cat <<'DUNE'
(test (name t_qual) (modules t_qual) (libraries ftlib))
(test (name t_open) (modules t_open) (libraries ftlib))
(test (name t_open_mod) (modules t_open_mod) (libraries ftlib))
(test (name t_alias_ft) (modules t_alias_ft) (libraries ftlib))
(test (name t_alias_mod) (modules t_alias_mod) (libraries ftlib))
(test (name t_reexport) (modules t_reexport) (libraries ftlib))
(test (name t_other_ft) (modules t_other_ft) (libraries ftlib))
(test (name t_describe) (modules t_describe) (libraries ftlib))
(test (name t_same_ident) (modules t_same_ident) (libraries ftlib))
(test (name t_flag_open) (modules t_flag_open) (libraries ftlib) (flags (:standard -open Core)))
(test (name t_seam_own) (modules t_seam_own) (libraries ftlib))
(test (name t_seam_ext) (modules t_seam_ext) (libraries ftlib))
(test (name t_ppx_ft) (modules t_ppx_ft) (libraries ft_ppx))
(test (name t_ppx_u1) (modules t_ppx_u1) (preprocess (pps ft_ppx)))
(test (name t_ppx_u2) (modules t_ppx_u2) (preprocess (pps ft_ppx)))
(test (name t_ppx_u3) (modules t_ppx_u3) (preprocess (pps ft_ppx)))
(rule
 (target gen_doc.ml)
 (action (with-stdout-to %{target} (echo "let () = ()\n"))))
(library
 (name ft_leaf_gen)
 (modules gen_doc)
 (libraries ftlib))
(rule
 (target ft_leaf_gen.actual)
 (deps .ft_leaf_gen.objs/byte/gen_doc.cmi)
 (action (with-stdout-to %{target} (echo ok))))
(rule (alias runtest-ft_leaf_gen) (action (diff ft_leaf_gen.expected ft_leaf_gen.actual)))
(rule
 (target ft_scan.actual)
 (deps (glob_files %{project_root}/ftlib/*.ml))
 (action (with-stdout-to %{target} (echo ok))))
(rule (alias runtest-ft_scan) (action (diff ft_scan.expected ft_scan.actual)))
DUNE
    for i in $(seq 1 18); do
      printf '(test (name t_link_%d) (modules t_link_%d) (libraries ftlib))\n' "$i" "$i"
    done
  } >"$repo/fttests/dune"
  cat >"$repo/fttrain/dune" <<'DUNE'
(executable (name train_demo) (modules train_demo) (libraries ftlib))
(rule (target ft_demo.actual) (action (with-stdout-to %{target} (run %{exe:train_demo.exe}))))
(rule (alias train-ft_demo) (action (diff ft_demo.expected ft_demo.actual)))
DUNE
  printf 'let () = ignore (Core.For_testing.alpha ())\n' >"$repo/fttests/t_qual.ml"
  printf 'open Core.For_testing\nlet () = ignore (alpha ())\n' >"$repo/fttests/t_open.ml"
  printf 'open Core\nlet () = ignore (For_testing.alpha ())\n' >"$repo/fttests/t_open_mod.ml"
  printf 'module Ft = Core.For_testing\nlet () = ignore (Ft.alpha ())\n' >"$repo/fttests/t_alias_ft.ml"
  printf 'module C = Core\nlet () = ignore (C.For_testing.alpha ())\n' >"$repo/fttests/t_alias_mod.ml"
  printf 'let () = ignore (Wrap.C.For_testing.alpha ())\n' >"$repo/fttests/t_reexport.ml"
  printf 'let () = ignore (Core.For_testing.beta ())\n' >"$repo/fttests/t_other_ft.ml"
  printf 'let () = ignore (Core.For_testing.describe ())\n' >"$repo/fttests/t_describe.ml"
  printf 'let alpha = 1\nlet () = ignore (Core.before_ft alpha)\n' >"$repo/fttests/t_same_ident.ml"
  printf 'let () = ignore (For_testing.alpha ())\n' >"$repo/fttests/t_flag_open.ml"
  printf 'let () = ignore (Seam_own.For_testing.pure ())\n' >"$repo/fttests/t_seam_own.ml"
  printf 'let () = ignore (Seam_ext.For_testing.pure ())\n' >"$repo/fttests/t_seam_ext.ml"
  printf 'module P = Ft_ppx.For_testing\nlet () = ignore (P.ops ())\n' >"$repo/fttests/t_ppx_ft.ml"
  for u in t_ppx_u1 t_ppx_u2 t_ppx_u3; do printf 'let () = ()\n' >"$repo/fttests/$u.ml"; done
  for i in $(seq 1 18); do printf 'let () = ()\n' >"$repo/fttests/t_link_$i.ml"; done
  printf 'let () = ()\n' >"$repo/fttrain/train_demo.ml"
  : >"$repo/fttests/ft_leaf_gen.expected"
  : >"$repo/fttests/ft_scan.expected"
  : >"$repo/fttrain/ft_demo.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm ft-fixture || exit 2

  alpha_callers=(
    @fttests/runtest-ft_leaf_gen
    @fttests/runtest-ft_scan
    @fttests/runtest-t_alias_ft
    @fttests/runtest-t_alias_mod
    @fttests/runtest-t_flag_open
    @fttests/runtest-t_open
    @fttests/runtest-t_open_mod
    @fttests/runtest-t_qual
    @fttests/runtest-t_reexport
  )
  all_ftlib_aliases=(
    "${alpha_callers[@]}"
    @fttests/runtest-t_describe
    @fttests/runtest-t_other_ft
    @fttests/runtest-t_same_ident
    @fttests/runtest-t_seam_ext
    @fttests/runtest-t_seam_own
    @fttrain/train-ft_demo
  )
  for i in $(seq 1 18); do all_ftlib_aliases+=("@fttests/runtest-t_link_$i"); done

  # 1. Every spelling for an edited For_testing member (alpha) in .ml; no link-only consumers or train-.
  sed 's/private_helper 0/private_helper 10/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD --why @fttests/runtest-t_link_1
  expect 'an edit to Core.For_testing.alpha reaches every spelling of alpha, unknown-code -open, and data scans, omitting link-only and train-' 0 "${alpha_callers[@]}"
  if [ "$verdict" = ok ] &&
     grep -qF 'For_testing-only edit (alpha): no library code references these member(s), so link-only consumers are omitted' "$err" &&
     grep -qF 'affected: why @fttests/runtest-t_link_1: NOT LISTED: it links only unreferenced For_testing library edit(s) and names none of the changed For_testing member(s)' "$err"; then
    report 0 'For_testing-only edit reports ok verdict and explains omitted link-only consumers under --why'
  else
    report 1 'For_testing-only edit reports ok verdict and explains omitted link-only consumers under --why' "verdict=$verdict; $(cat "$err")"
  fi

  # Mutant control 1: disabling For_testing descent restores the exact cross-cutting ftlib + train- list.
  reach_control 'descending into For_testing is what avoids CROSS-CUTTING and train- reach' \
    'for_testing_info($side{$_}, $code{$_}, $lex{$_}{continued}, $lex{$_}{in_str}, $is_mli)' 'undef' HEAD -- \
    "${alpha_callers[@]}" -- "${all_ftlib_aliases[@]}"

  # Mutant control 2: requiring For_testing alongside the member name keeps t_same_ident out.
  reach_control 'matching For_testing beside the member name keeps unrelated same-named identifiers out' \
    'return $d =~ /^For_testing\.(.+)$/ ? ($tok->{For_testing} && $tok->{$1}) : $tok->{$d};' \
    'return $d =~ /^For_testing\.(.+)$/ ? $tok->{$1} : $tok->{$d};' HEAD -- \
    "${alpha_callers[@]}" -- "${alpha_callers[@]}" @fttests/runtest-t_same_ident
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 2. staging#2564 shape: add one pure helper delta in core.ml + core.mli and use it in one test.
  perl -0777 -i -pe 's/  let gamma \(\) = 3\n/  let gamma () = 3\n  let delta () = 4\n/' "$repo/ftlib/core.ml" || exit 2
  perl -0777 -i -pe 's/  val gamma : unit -> int\n/  val gamma : unit -> int\n  val delta : unit -> int\n/' "$repo/ftlib/core.mli" || exit 2
  printf 'let () = ignore (Core.For_testing.beta ()); ignore (Core.For_testing.delta ())\n' >"$repo/fttests/t_other_ft.ml"
  affected HEAD
  expect 'staging#2564 shape: adding one helper to For_testing (.ml + .mli) reaches only its test, -open, leaf-gen, and scans' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_other_ft
  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since HEAD --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] &&
     grep -qxF '@fttests/runtest-t_other_ft' "$out" &&
     ! grep -qxF '@fttests/runtest-t_link_1' "$out" &&
     ! grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'staging#2564 shape: prepush succeeds with narrow list and 0 train-'
  else
    report 1 'staging#2564 shape: prepush succeeds with narrow list and 0 train-' "exit $rc; out=[$(tr '\n' ' ' <"$out")]; err=$(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml ftlib/core.mli fttests/t_other_ft.ml || exit 2

  # 3. .mli-only edit inside module For_testing : sig ... end.
  sed 's/val alpha : unit -> int/val alpha : unit -> int32/' "$repo/ftlib/core.mli" >"$TMP/core.mli" && mv "$TMP/core.mli" "$repo/ftlib/core.mli"
  affected HEAD
  expect 'an edit inside module For_testing : sig in .mli reaches only tests naming that member (and -open, leaf-gen)' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-t_alias_ft @fttests/runtest-t_alias_mod @fttests/runtest-t_flag_open \
    @fttests/runtest-t_open @fttests/runtest-t_open_mod @fttests/runtest-t_qual @fttests/runtest-t_reexport
  git_q checkout -q -- ftlib/core.mli || exit 2

  # 4. Forward intra-For_testing closure: editing private_helper reaches callers of alpha; payload reference reaches describe.
  sed 's/let private_helper x = x + 1/let private_helper x = x + 9/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'editing a private For_testing helper reaches tests calling dependent For_testing members, still without link-only or train-' 0 "${alpha_callers[@]}"
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/let prefix () = "pfx"/let prefix () = "pfx2"/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'forward closure retains string/ppx payload references inside For_testing' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_describe @fttests/runtest-t_flag_open
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 5. Negative control: an edit just outside For_testing keeps today's cross-cutting reach and train-.
  sed 's/let after_ft x = x + 2/let after_ft x = x + 20/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttests/runtest-t_link_1' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: an edit just outside For_testing keeps ordinary cross-cutting reach and train-'
  else
    report 1 'negative control: an edit just outside For_testing keeps ordinary cross-cutting reach and train-' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 6. Negative control: renaming For_testing itself is a whole-module edit.
  sed 's/^module For_testing = struct$/module For_testing_renamed = struct/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@fttests/runtest-t_same_ident' "$out"; then
    affected HEAD
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
      report 0 'negative control: renaming For_testing itself is a whole-module edit (first-tier for Core users + cross-cutting)'
    else
      report 1 'negative control: renaming For_testing itself is a whole-module edit (first-tier for Core users + cross-cutting)' "full exit $rc, verdict $verdict"
    fi
  else
    report 1 'negative control: renaming For_testing itself is a whole-module edit (first-tier for Core users + cross-cutting)' "ref-only exit $rc; got [$(tr '\n' ' ' <"$out")]"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 7. Same-module library seam (Shape/Winograd shape): referenced hook_fn keeps ordinary reach, unreferenced pure stays narrow.
  sed 's/let hook_fn () = 0/let hook_fn () = 1/' "$repo/ftlib/seam_own.ml" >"$TMP/seam_own.ml" && mv "$TMP/seam_own.ml" "$repo/ftlib/seam_own.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (hook_fn); keeping ordinary link-only reach' "$err"; then
    report 0 'a For_testing member read outside For_testing in the same module keeps ordinary reach and train-'
  else
    report 1 'a For_testing member read outside For_testing in the same module keeps ordinary reach and train-' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/seam_own.ml || exit 2

  sed 's/let pure () = 1/let pure () = 99/' "$repo/ftlib/seam_own.ml" >"$TMP/seam_own.ml" && mv "$TMP/seam_own.ml" "$repo/ftlib/seam_own.ml"
  affected HEAD
  expect 'an unreferenced sibling in a module with a For_testing seam stays narrow without link-only or train-' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_seam_own
  git_q checkout -q -- ftlib/seam_own.ml || exit 2

  # 8. Cross-module library seam + intra-For_testing closure (Metal_failure/Metal_backend shape).
  sed 's/let read_impl () = 0/let read_impl () = 7/' "$repo/ftlib/seam_ext.ml" >"$TMP/seam_ext.ml" && mv "$TMP/seam_ext.ml" "$repo/ftlib/seam_ext.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (read_seam); keeping ordinary link-only reach' "$err"; then
    report 0 'a For_testing helper read by a cross-module library seam keeps ordinary reach via forward closure'
  else
    report 1 'a For_testing helper read by a cross-module library seam keeps ordinary reach via forward closure' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi

  # Mutant control 3: disabling ft_lib_refs drops ordinary reach to only the direct/unknown-code readers.
  reach_control 'ft_lib_refs is what keeps a library-referenced For_testing seam in ordinary reach' \
    'my ($all_ref, $used_ref) = ft_lib_refs($m);' 'my ($all_ref, $used_ref) = (undef, {});' HEAD -- \
    "${all_ftlib_aliases[@]}" -- @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open
  git_q checkout -q -- ftlib/seam_ext.ml || exit 2

  sed 's/let pure () = 1/let pure () = 42/' "$repo/ftlib/seam_ext.ml" >"$TMP/seam_ext.ml" && mv "$TMP/seam_ext.ml" "$repo/ftlib/seam_ext.ml"
  affected HEAD
  expect 'an unreferenced member beside a cross-module library seam stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_seam_ext
  git_q checkout -q -- ftlib/seam_ext.ml || exit 2

  # 9. ppx_rewriter For_testing edit (Ppx_ocannl shape): reaches only tests naming the member, not all preprocessed tests.
  sed 's/let ops () = \[\]/let ops () = ["x"]/' "$repo/ftppx/ft_ppx.ml" >"$TMP/ft_ppx.ml" && mv "$TMP/ft_ppx.ml" "$repo/ftppx/ft_ppx.ml"
  affected HEAD
  expect 'a For_testing-only edit in a ppx_rewriter reaches only tests naming that member, not preprocessed users' 0 \
    @fttests/runtest-t_ppx_ft
  git_q checkout -q -- ftppx/ft_ppx.ml || exit 2

  sed 's/let driver_val = 1/let driver_val = 2/' "$repo/ftppx/ft_ppx.ml" >"$TMP/ft_ppx.ml" && mv "$TMP/ft_ppx.ml" "$repo/ftppx/ft_ppx.ml"
  affected HEAD
  expect 'negative control: editing outside For_testing in a ppx_rewriter still reaches every preprocessed user' 0 \
    @fttests/runtest-t_ppx_ft @fttests/runtest-t_ppx_u1 @fttests/runtest-t_ppx_u2 @fttests/runtest-t_ppx_u3
  git_q checkout -q -- ftppx/ft_ppx.ml || exit 2

  # 10. Unnamed effect inside For_testing fails closed to whole-module reach.
  perl -0777 -i -pe 's/  let gamma \(\) = 3\n/  let gamma () = 3\n  let () = ignore (alpha ())\n/' "$repo/ftlib/core.ml" || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: an unnamed effect inside For_testing fails closed to whole-module reach'
  else
    report 1 'negative control: an unnamed effect inside For_testing fails closed to whole-module reach' "exit $rc, verdict $verdict"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 11. Nested module outside top-level For_testing (Inner.For_testing) keeps ordinary reach.
  sed 's/let inner_only () = 0/let inner_only () = 1/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: a nested non-top-level For_testing keeps ordinary reach'
  else
    report 1 'negative control: a nested non-top-level For_testing keeps ordinary reach' "exit $rc, verdict $verdict"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 12. Eager module-init bindings inside For_testing: direct edit, forward-reached eager dependent, and deletion-only hunk exposing eagerness.
  sed 's/side_flag := eager_helper (); 0/side_flag := not (eager_helper ()); 0/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing edit touches eager initializer(s); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: an eager initializer inside For_testing keeps ordinary reach and train-'
  else
    report 1 'negative control: an eager initializer inside For_testing keeps ordinary reach and train-' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/let eager_helper () = false/let eager_helper () = true/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing edit touches eager initializer(s); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: editing a lazy helper called by an eager For_testing initializer keeps ordinary reach'
  else
    report 1 'negative control: editing a lazy helper called by an eager For_testing initializer keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # Deletion-only hunk removing `fun () ->` turns deferred_init eager on the new side.
  sed '/^    fun () ->$/d' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing edit touches eager initializer(s); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: a deletion-only hunk exposing an eager For_testing initializer keeps ordinary reach'
  else
    report 1 'negative control: a deletion-only hunk exposing an eager For_testing initializer keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 13. Single-member OCaml syntax forms stay narrow; line-start `and` groups reach whole-module.
  ft_base_sha=$(git_q rev-parse HEAD) || exit 2
  perl -0777 -i -pe 's/  let gamma \(\) = 3\n/  let gamma () = 3\n  let poly_id (type a) (x : a) = x\n  let with_local_open x =\n    let open Inner in\n    let _ = For_testing.inner_only () in\n    x + 1\n  let with_local_and x =\n    let a = x + 1\n    and b = x + 2 in\n    a + b\n  let rec mut_a x = mut_b x\n  and mut_b x = x + 1\n/' "$repo/ftlib/core.ml" || exit 2
  cat >>"$repo/fttests/dune" <<'DUNE'
(test (name t_ft_poly) (modules t_ft_poly) (libraries ftlib))
(test (name t_ft_open) (modules t_ft_open) (libraries ftlib))
(test (name t_ft_and) (modules t_ft_and) (libraries ftlib))
DUNE
  printf 'let () = ignore (Core.For_testing.poly_id 1)\n' >"$repo/fttests/t_ft_poly.ml"
  printf 'let () = ignore (Core.For_testing.with_local_open 1)\n' >"$repo/fttests/t_ft_open.ml"
  printf 'let () = ignore (Core.For_testing.with_local_and 1)\n' >"$repo/fttests/t_ft_and.ml"
  git_q add ftlib/core.ml fttests/dune fttests/t_ft_poly.ml fttests/t_ft_open.ml fttests/t_ft_and.ml &&
    git_q commit -qm ft-syntax-forms || exit 2

  sed 's/let poly_id (type a) (x : a) = x/let poly_id (type a) (x : a) = let y = x in y/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'a For_testing function with (type a) stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_ft_poly
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/    x + 1/    x + 10/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'a For_testing function with let open M in stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_ft_open
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/    a + b/    a + b + 1/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'a For_testing function with local let ... and ... in stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_ft_and
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/and mut_b x = x + 1/and mut_b x = x + 2/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@fttests/runtest-t_same_ident' "$out"; then
    affected HEAD
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
      report 0 'negative control: a line-start and group inside For_testing fails closed to whole-module reach'
    else
      report 1 'negative control: a line-start and group inside For_testing fails closed to whole-module reach' "full exit $rc, verdict $verdict"
    fi
  else
    report 1 'negative control: a line-start and group inside For_testing fails closed to whole-module reach' "ref-only exit $rc; got [$(tr '\n' ' ' <"$out")]"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -f "$repo/fttests/t_ft_poly.ml" "$repo/fttests/t_ft_open.ml" "$repo/fttests/t_ft_and.ml" || exit 2

  # 14. Dependent library with any `-open` flag (stanza, env, env `:include`, or enclosing dune `include`), PPX string payload, or unresolved generated module fails closed.
  mkdir -p "$repo/ftdep_open" "$repo/ftdep_wrap" "$repo/ftdep_env" "$repo/ftdep_env_inc" "$repo/ftdep_inc" "$repo/ftdep_ppxstr" "$repo/ftdep_gen" || exit 2
  cat >"$repo/ftdep_open/dune" <<'DUNE'
(library
 (name ftdep_open)
 (public_name ftfx.ftdep_open)
 (modules dep_open)
 (libraries ftlib)
 (flags (:standard -open Core.For_testing)))
(test (name t_dep_open) (modules t_dep_open) (libraries ftdep_open))
DUNE
  printf 'let run () = alpha ()\n' >"$repo/ftdep_open/dep_open.ml"
  printf 'let () = ignore (Dep_open.run ())\n' >"$repo/ftdep_open/t_dep_open.ml"
  git_q add ftdep_open && git_q commit -qm ft-dep-open || exit 2
  sed 's/private_helper 0/private_helper 11/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_open/runtest-t_dep_open' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in library ftfx.ftdep_open (ftdep_open)' "$err"; then
    report 0 'negative control: a dependent library with -open Core.For_testing refuses narrowing'
  else
    report 1 'negative control: a dependent library with -open Core.For_testing refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_open" || exit 2

  cat >"$repo/ftdep_wrap/dune" <<'DUNE'
(library
 (name ftdep_wrap)
 (public_name ftfx.ftdep_wrap)
 (modules dep_wrap)
 (libraries ftlib)
 (flags (:standard -open Ftlib.Wrap)))
(test (name t_dep_wrap) (modules t_dep_wrap) (libraries ftdep_wrap))
DUNE
  printf 'let run () = For_testing.alpha ()\n' >"$repo/ftdep_wrap/dep_wrap.ml"
  printf 'let () = ignore (Dep_wrap.run ())\n' >"$repo/ftdep_wrap/t_dep_wrap.ml"
  git_q add ftdep_wrap && git_q commit -qm ft-dep-wrap || exit 2
  sed 's/private_helper 0/private_helper 13/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_wrap/runtest-t_dep_wrap' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in library ftfx.ftdep_wrap (ftdep_wrap)' "$err"; then
    report 0 'negative control: any -open flag in a reached non-leaf dependent library refuses narrowing'
  else
    report 1 'negative control: any -open flag in a reached non-leaf dependent library refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_wrap" || exit 2

  cat >"$repo/ftdep_env/dune" <<'DUNE'
(env (_ (flags (:standard -open Ftlib))))
(library
 (name ftdep_env)
 (public_name ftfx.ftdep_env)
 (modules dep_env)
 (libraries ftlib))
(test (name t_dep_env) (modules t_dep_env) (libraries ftdep_env))
DUNE
  printf 'let run () = 0\n' >"$repo/ftdep_env/dep_env.ml"
  printf 'let () = ignore (Dep_env.run ())\n' >"$repo/ftdep_env/t_dep_env.ml"
  git_q add ftdep_env && git_q commit -qm ft-dep-env || exit 2
  sed 's/private_helper 0/private_helper 16/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env/runtest-t_dep_env' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env (ftdep_env)' "$err"; then
    report 0 'negative control: an enclosing env -open flag above a reached dependent library refuses narrowing'
  else
    report 1 'negative control: an enclosing env -open flag above a reached dependent library refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_env" || exit 2

  cat >"$repo/ftdep_env_inc/dune" <<'DUNE'
(env (_ (flags (:standard (:include flags.sexp)))))
(library
 (name ftdep_env_inc)
 (public_name ftfx.ftdep_env_inc)
 (modules dep_env_inc)
 (libraries ftlib))
(test (name t_dep_env_inc) (modules t_dep_env_inc) (libraries ftdep_env_inc))
DUNE
  printf '(-open Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  printf 'let run () = For_testing.alpha ()\n' >"$repo/ftdep_env_inc/dep_env_inc.ml"
  printf 'let () = ignore (Dep_env_inc.run ())\n' >"$repo/ftdep_env_inc/t_dep_env_inc.ml"
  git_q add ftdep_env_inc && git_q commit -qm ft-dep-env-inc || exit 2
  sed 's/private_helper 0/private_helper 17/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an enclosing env (:include flags.sexp) with -open refuses narrowing'
  else
    report 1 'negative control: an enclosing env (:include flags.sexp) with -open refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-open; inherited flag\n Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-comment || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with an adjacent ; comment on -open refuses narrowing'
  else
    report 1 'negative control: an included flag file with an adjacent ; comment on -open refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '("\\x2dopen" Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-escape || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with an escaped "\\x2dopen" atom refuses narrowing'
  else
    report 1 'negative control: an included flag file with an escaped "\\x2dopen" atom refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-open=Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-eq-open || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open=Ftlib.Core in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with attached -open=Ftlib.Core refuses narrowing'
  else
    report 1 'negative control: an included flag file with attached -open=Ftlib.Core refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-args=flags.txt)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-eq-args || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -args=flags.txt in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with attached -args=flags.txt refuses narrowing'
  else
    report 1 'negative control: an included flag file with attached -args=flags.txt refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '("\\|-open\n Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-opaque || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unreadable compiler flags in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with an opaque block string refuses narrowing'
  else
    report 1 'negative control: an included flag file with an opaque block string refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-alert @foo ; (\n)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-paren-comment || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] && ! grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'an included flag file with an unmatched paren inside a ; comment parses cleanly without false refusal'
  else
    report 1 'an included flag file with an unmatched paren inside a ; comment parses cleanly without false refusal' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_env_inc" || exit 2

  cat >"$repo/ftdep_inc/dune" <<'DUNE'
(include compiler.inc)
(library
 (name ftdep_inc)
 (public_name ftfx.ftdep_inc)
 (modules dep_inc)
 (libraries ftlib))
(test (name t_dep_inc) (modules t_dep_inc) (libraries ftdep_inc))
DUNE
  printf '(env (_ (flags (:standard -open Ftlib.Core))))\n' >"$repo/ftdep_inc/compiler.inc"
  printf 'let run () = For_testing.alpha ()\n' >"$repo/ftdep_inc/dep_inc.ml"
  printf 'let () = ignore (Dep_inc.run ())\n' >"$repo/ftdep_inc/t_dep_inc.ml"
  git_q add ftdep_inc && git_q commit -qm ft-dep-inc || exit 2
  sed 's/private_helper 0/private_helper 18/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_inc/runtest-t_dep_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'enclosing dune include above library ftfx.ftdep_inc (ftdep_inc)' "$err"; then
    report 0 'negative control: an enclosing dune (include ...) above a reached dependent library refuses narrowing'
  else
    report 1 'negative control: an enclosing dune (include ...) above a reached dependent library refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_inc" || exit 2

  cat >"$repo/ftdep_ppxstr/dune" <<'DUNE'
(library
 (name ftdep_ppxstr)
 (public_name ftfx.ftdep_ppxstr)
 (modules dep_ppxstr)
 (libraries ftlib))
(test (name t_dep_ppxstr) (modules t_dep_ppxstr) (libraries ftdep_ppxstr))
DUNE
  printf 'let render () = "%%{Core.For_testing.alpha ()#Int}"\n' >"$repo/ftdep_ppxstr/dep_ppxstr.ml"
  printf 'let () = ignore (Dep_ppxstr.render ())\n' >"$repo/ftdep_ppxstr/t_dep_ppxstr.ml"
  git_q add ftdep_ppxstr && git_q commit -qm ft-dep-ppxstr || exit 2
  sed 's/private_helper 0/private_helper 14/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_ppxstr/runtest-t_dep_ppxstr' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (alpha); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: a PPX string payload reference in a dependent library keeps ordinary reach'
  else
    report 1 'negative control: a PPX string payload reference in a dependent library keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_ppxstr" || exit 2

  printf 'let render_own () = "%%{For_testing.alpha ()#Int}"\n' >>"$repo/ftlib/core.ml"
  git_q add ftlib/core.ml && git_q commit -qm ft-own-ppxstr || exit 2
  sed 's/private_helper 0/private_helper 15/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (alpha); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: a PPX string payload reference in the defining module outside For_testing keeps ordinary reach'
  else
    report 1 'negative control: a PPX string payload reference in the defining module outside For_testing keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" || exit 2

  cat >"$repo/ftdep_gen/dune" <<'DUNE'
(rule (target gen_mod.ml) (action (with-stdout-to %{target} (echo "let f () = Core.For_testing.alpha ()\n"))))
(library
 (name ftdep_gen)
 (public_name ftfx.ftdep_gen)
 (modules hand gen_mod)
 (libraries ftlib))
(test (name t_dep_gen) (modules t_dep_gen) (libraries ftdep_gen))
DUNE
  printf 'let h () = Gen_mod.f ()\n' >"$repo/ftdep_gen/hand.ml"
  printf 'let () = ignore (Hand.h ())\n' >"$repo/ftdep_gen/t_dep_gen.ml"
  git_q add ftdep_gen && git_q commit -qm ft-dep-gen || exit 2
  sed 's/private_helper 0/private_helper 12/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_gen/runtest-t_dep_gen' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: a partially generated dependent library fails closed to ordinary reach'
  else
    report 1 'negative control: a partially generated dependent library fails closed to ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_gen" || exit 2

  repo=$saved_repo
fi

if harness_leg 'CROSS-CUTTING advice names reached slow- and train- aliases including link-only'; then
  saved_repo=$repo
  repo=$TMP/cc-slow-train-repo
  mkdir -p "$repo/tools" "$repo/lib" "$repo/other" "$repo/tests" "$repo/test/training" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  cat >"$repo/lib/dune" <<'DUNE'
(library (name core_lib) (modules core helper))
DUNE
  printf 'let used = 1\nlet untouched = 2\n' >"$repo/lib/helper.ml"
  printf 'let v = Helper.used\nlet u = Helper.untouched\n' >"$repo/lib/core.ml"
  cat >"$repo/other/dune" <<'DUNE'
(library (name other_lib) (modules other))
DUNE
  printf 'let k = 1\n' >"$repo/other/other.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name t1) (modules t1) (libraries core_lib))
(test (name t2) (modules t2) (libraries core_lib))
(test (name t3) (modules t3) (libraries core_lib))
(test (name t4) (modules t4) (libraries core_lib))
(executable (name s_direct) (modules s_direct) (libraries core_lib))
(rule (target s_direct.actual) (action (with-stdout-to %{target} (run ./s_direct.exe))))
(rule (alias slow-direct) (action (diff s_direct.expected s_direct.actual)))
(executable (name s_link) (modules s_link) (libraries core_lib))
(rule (target s_link.actual) (action (with-stdout-to %{target} (run ./s_link.exe))))
(rule (alias slow-link) (action (diff s_link.expected s_link.actual)))
(executable (name s_other) (modules s_other) (libraries other_lib))
(rule (target s_other.actual) (action (with-stdout-to %{target} (run ./s_other.exe))))
(rule (alias slow-other) (action (diff s_other.expected s_other.actual)))
DUNE
  for n in t1 t2 t3 t4; do
    printf 'let () = ignore Core_lib.Helper.used\n' >"$repo/tests/$n.ml"
    : >"$repo/tests/$n.expected"
  done
  printf 'let () = ignore Core_lib.Helper.used\n' >"$repo/tests/s_direct.ml"
  printf 'let () = ignore Core_lib.Helper.untouched\n' >"$repo/tests/s_link.ml"
  printf 'let () = ignore Other_lib.Other.k\n' >"$repo/tests/s_other.ml"
  : >"$repo/tests/s_direct.expected"
  : >"$repo/tests/s_link.expected"
  : >"$repo/tests/s_other.expected"
  cat >"$repo/test/training/dune" <<'DUNE'
(executable (name tr_direct) (modules tr_direct) (libraries core_lib))
(rule (target tr_direct.actual) (action (with-stdout-to %{target} (run ./tr_direct.exe))))
(rule (alias train-direct) (action (diff tr_direct.expected tr_direct.actual)))
(executable (name tr_link) (modules tr_link) (libraries core_lib))
(rule (target tr_link.actual) (action (with-stdout-to %{target} (run ./tr_link.exe))))
(rule (alias train-link) (action (diff tr_link.expected tr_link.actual)))
(executable (name tr_other) (modules tr_other) (libraries other_lib))
(rule (target tr_other.actual) (action (with-stdout-to %{target} (run ./tr_other.exe))))
(rule (alias train-other) (action (diff tr_other.expected tr_other.actual)))
DUNE
  printf 'let () = ignore Core_lib.Helper.used\n' >"$repo/test/training/tr_direct.ml"
  printf 'let () = ignore Core_lib.Helper.untouched\n' >"$repo/test/training/tr_link.ml"
  printf 'let () = ignore Other_lib.Other.k\n' >"$repo/test/training/tr_other.ml"
  : >"$repo/test/training/tr_direct.expected"
  : >"$repo/test/training/tr_link.expected"
  : >"$repo/test/training/tr_other.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

  # 1. Edit only `Helper.used`: t1..t4, slow-direct, train-direct rank first (6 of 10 -> first-tier CROSS-CUTTING);
  #    slow-link and train-link are link-only. Both direct and link-only slow-/train- aliases are named.
  printf 'let used = 2\nlet untouched = 2\n' >"$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qF 'build @runtest @train -j 4' "$err" &&
     grep -qF '(including its 2 owed train- alias(es), listed below)' "$err" &&
     grep -qF 'but its 2 slow- alias(es) (listed below)' "$err" &&
     grep -qF 'build @runtest @train <slow-alias>...' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-link' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-link' "$err" &&
     ! grep -qF '@tests/slow-other' "$err" &&
     ! grep -qF '@test/training/train-other' "$err"; then
    report 0 'CROSS-CUTTING advice recommends build @runtest @train and names direct and link-only slow- and train- aliases'
  else
    report 1 'CROSS-CUTTING advice recommends build @runtest @train and names direct and link-only slow- and train- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 2. --referenced-only on a first-tier CROSS-CUTTING change still names link-only slow- and train- aliases.
  affected --referenced-only HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     ! grep -qxF '@tests/slow-link' "$out" && ! grep -qxF '@test/training/train-link' "$out" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-link' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-link' "$err"; then
    report 0 'CROSS-CUTTING advice under --referenced-only still names link-only slow- and train- aliases'
  else
    report 1 'CROSS-CUTTING advice under --referenced-only still names link-only slow- and train- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 3. Mixed change with a comment-only edit on other_lib excludes comment-only link-only slow-/train- aliases.
  printf '\n(* Comment-only edit on other_lib. *)\n' >>"$repo/other/other.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qF '(including its 2 owed train- alias(es), listed below)' "$err" &&
     grep -qF 'but its 2 slow- alias(es) (listed below)' "$err" &&
     ! grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-other' "$err" &&
     ! grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-other' "$err"; then
    report 0 'CROSS-CUTTING advice excludes comment-only link-only slow- and train- aliases'
  else
    report 1 'CROSS-CUTTING advice excludes comment-only link-only slow- and train- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- other/other.ml || exit 2

  # 4. CROSS-CUTTING + INCOMPLETE directs the worker to resolve UNMAPPED and re-plan before requesting a run,
  #    while still listing known train- and slow- aliases.
  affected --files lib/helper.ml nowhere/ghost.ml
  trailer
  if [ "$rc" = 3 ] && [ "$verdict" = 'cross-cutting,incomplete' ] &&
     grep -qF 'the merge gate refuses CROSS-CUTTING+INCOMPLETE until the UNMAPPED path is resolved; resolve it and re-plan before requesting an owed run (known 2 train- and 2 slow- alias(es) listed below)' "$err" &&
     ! grep -qF 'tools/owed-run.sh record' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING train: @test/training/train-link' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-direct' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @tests/slow-link' "$err"; then
    report 0 'CROSS-CUTTING + INCOMPLETE advice directs resolving UNMAPPED before requesting a run while listing known train-/slow- aliases'
  else
    report 1 'CROSS-CUTTING + INCOMPLETE advice directs resolving UNMAPPED before requesting a run while listing known train-/slow- aliases' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 5. Non-CROSS-CUTTING change reaching slow- and train- aliases omits CROSS-CUTTING slow/train lines.
  git_q checkout -q -- lib/helper.ml || exit 2
  affected --files other/other.ml
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     ! grep -q '^affected: CROSS-CUTTING' "$err"; then
    report 0 'non-CROSS-CUTTING change reaching slow- and train- aliases emits no CROSS-CUTTING slow/train lines'
  else
    report 1 'non-CROSS-CUTTING change reaching slow- and train- aliases emits no CROSS-CUTTING slow/train lines' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi

  # 6. CROSS-CUTTING + INCOMPLETE with zero reached train- aliases also directs resolving UNMAPPED first.
  repo=$saved_repo
  affected --files dune-project nowhere/ghost.ml
  trailer
  if [ "$rc" = 3 ] && [ "$verdict" = 'cross-cutting,incomplete' ] &&
     grep -qF 'the merge gate refuses CROSS-CUTTING+INCOMPLETE until the UNMAPPED path is resolved; resolve it and re-plan before requesting an owed run (known 2 slow- alias(es) listed below)' "$err" &&
     ! grep -qF 'tools/owed-run.sh record' "$err" &&
     ! grep -q '^affected: CROSS-CUTTING train:' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t2/slow-gen' "$err" &&
     grep -qxF 'affected: CROSS-CUTTING slow: @t5/slow-usesh' "$err"; then
    report 0 'CROSS-CUTTING + INCOMPLETE with no reached train- aliases directs resolving UNMAPPED before requesting a run'
  else
    report 1 'CROSS-CUTTING + INCOMPLETE with no reached train- aliases directs resolving UNMAPPED before requesting a run' \
      "exit $rc verdict=$verdict; stderr: $(tail -n 15 "$err" | tr '\n' '|')"
  fi
fi

if harness_leg 'own_tokens flag audit'; then
  # gh-ocannl-2966: own_tokens reuses stanza_open_flags so test/executable owners
  # share the fail-closed compiler-flag audit (expanding checked-in (:include ...)
  # flag files on stanza and enclosing env stanzas, and refusing enclosing dune
  # includes).
  saved_repo=$repo
  repo=$TMP/own-tokens-flags-repo
  mkdir -p "$repo/tools" "$repo/flaglib" "$repo/tenv_open" "$repo/tenv_safe" \
    "$repo/tstanza_open" "$repo/tstanza_safe" "$repo/tinc_open" "$repo/tgen_flag" "$repo/tnonlit/cases" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  printf '(library (name flaglib) (modules flaglib))\n' >"$repo/flaglib/dune"
  printf 'let used = 1\nlet other = 2\n' >"$repo/flaglib/flaglib.ml"
  cat >"$repo/tenv_open/dune" <<'DUNE'
(env (_ (flags (:standard (:include flags.sexp)))))
(test (name t_env_open) (modules t_env_open) (libraries flaglib))
DUNE
  printf '(-open Flaglib)\n' >"$repo/tenv_open/flags.sexp"
  printf 'let () = ignore used\n' >"$repo/tenv_open/t_env_open.ml"
  : >"$repo/tenv_open/t_env_open.expected"
  cat >"$repo/tenv_safe/dune" <<'DUNE'
(env (_ (flags (:standard (:include flags.sexp)))))
(test (name t_env_safe) (modules t_env_safe) (libraries flaglib))
DUNE
  printf '(-w -a)\n' >"$repo/tenv_safe/flags.sexp"
  printf 'let () = ()\n' >"$repo/tenv_safe/t_env_safe.ml"
  : >"$repo/tenv_safe/t_env_safe.expected"
  cat >"$repo/tstanza_open/dune" <<'DUNE'
(test (name t_stanza_open) (modules t_stanza_open) (libraries flaglib) (flags (:standard (:include flags.sexp))))
DUNE
  printf '(-open Flaglib)\n' >"$repo/tstanza_open/flags.sexp"
  printf 'let () = ignore used\n' >"$repo/tstanza_open/t_stanza_open.ml"
  : >"$repo/tstanza_open/t_stanza_open.expected"
  cat >"$repo/tstanza_safe/dune" <<'DUNE'
(test (name t_stanza_safe) (modules t_stanza_safe) (libraries flaglib) (flags (:standard (:include flags.sexp))))
DUNE
  printf '(-w -a)\n' >"$repo/tstanza_safe/flags.sexp"
  printf 'let () = ()\n' >"$repo/tstanza_safe/t_stanza_safe.ml"
  : >"$repo/tstanza_safe/t_stanza_safe.expected"
  cat >"$repo/tinc_open/dune" <<'DUNE'
(include extra.inc)
(test (name t_inc_open) (modules t_inc_open) (libraries flaglib))
DUNE
  printf '(env (_ (flags (:standard -open Flaglib))))\n' >"$repo/tinc_open/extra.inc"
  printf 'let () = ignore used\n' >"$repo/tinc_open/t_inc_open.ml"
  : >"$repo/tinc_open/t_inc_open.expected"
  cat >"$repo/tgen_flag/dune" <<'DUNE'
(rule (mode promote) (target flags.sexp) (action (write-file %{target} "(-open Flaglib)")))
(test (name t_gen_flag) (modules t_gen_flag) (libraries flaglib) (flags (:standard (:include flags.sexp))))
DUNE
  # Stale promoted copy in the source tree looks safe, while the rule generates -open.
  printf '(-w -a)\n' >"$repo/tgen_flag/flags.sexp"
  printf 'let () = ()\n' >"$repo/tgen_flag/t_gen_flag.ml"
  : >"$repo/tgen_flag/t_gen_flag.expected"
  # Nonliteral (:include ...) operands whose `..` would cancel a dynamic `%{...}`
  # or opaque `\x01` block-string component against a safe child flags.sexp while
  # Dune resolves to the parent directory's `-open` flags.sexp.
  printf '(-open Flaglib)\n' >"$repo/tnonlit/flags.sexp"
  printf '(-w -a)\n' >"$repo/tnonlit/cases/flags.sexp"
  cat >"$repo/tnonlit/cases/dune" <<'DUNE'
(test (name t_var_inc) (modules t_var_inc) (libraries flaglib)
 (flags (:standard (:include %{env:FLAGS_DIR=.}/../flags.sexp))))
(test (name t_blk_inc) (modules t_blk_inc) (libraries flaglib)
 (flags (:standard (:include
  "\| ./../flags.sexp
 ))))
DUNE
  printf 'let () = ignore used\n' >"$repo/tnonlit/cases/t_var_inc.ml"
  : >"$repo/tnonlit/cases/t_var_inc.expected"
  printf 'let () = ignore used\n' >"$repo/tnonlit/cases/t_blk_inc.ml"
  : >"$repo/tnonlit/cases/t_blk_inc.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2

  printf 'let used = 2\nlet other = 2\n' >"$repo/flaglib/flaglib.ml"
  affected --referenced-only HEAD \
    --why @tenv_open/runtest-t_env_open --why @tinc_open/runtest-t_inc_open \
    --why @tenv_safe/runtest-t_env_safe --why @tgen_flag/runtest-t_gen_flag \
    --why @tnonlit/cases/runtest-t_var_inc --why @tnonlit/cases/runtest-t_blk_inc
  expect 'env/stanza (:include) with -open, promoted/nonliteral (:include), and enclosing (include) read as unknown while safe source (:include) stays known' 0 \
    @tenv_open/runtest-t_env_open @tgen_flag/runtest-t_gen_flag @tinc_open/runtest-t_inc_open @tnonlit/cases/runtest-t_blk_inc @tnonlit/cases/runtest-t_var_inc @tstanza_open/runtest-t_stanza_open
  if grep -qF 'unlisted compiler flag -open in env above tests t_env_open (tenv_open)' "$err" &&
     grep -qF 'enclosing dune include above tests t_inc_open (tinc_open)' "$err" &&
     grep -qF 'unreadable compiler flags in tests t_gen_flag (tgen_flag)' "$err" &&
     grep -qF 'unreadable compiler flags in tests t_var_inc (tnonlit/cases)' "$err" &&
     grep -qF 'unreadable compiler flags in tests t_blk_inc (tnonlit/cases)' "$err" &&
     grep -qF 'affected: why @tenv_safe/runtest-t_env_safe: LINK-ONLY:' "$err"; then
    report 0 '--why names stanza_open_flags reasons for unknown/promoted/nonliteral owners and keeps safe source (:include) link-only'
  else
    report 1 '--why names stanza_open_flags reasons for unknown/promoted/nonliteral owners and keeps safe source (:include) link-only' \
      "$(grep '^affected: why ' "$err" | tr '\n' '|')"
  fi
  nonlit_flag_label='negative control: rejecting nonliteral (:include) operands before rpath keeps %{...}/.. and block-string/.. fail-closed'
  if run_affected_mutant "$nonlit_flag_label" \
      'if ($raw_inc eq "" || $raw_inc =~ /^\x01/ || $raw_inc =~ /%\{/ || $raw_inc =~ /[\x00-\x1f\x7f]/) {' \
      'if (0) {' \
      --referenced-only HEAD; then
    expect_mutant "$nonlit_flag_label" 0 \
      @tenv_open/runtest-t_env_open @tgen_flag/runtest-t_gen_flag @tinc_open/runtest-t_inc_open @tstanza_open/runtest-t_stanza_open
  fi
  gen_flag_label='negative control: rejecting rule-generated (:include) flag files keeps stale promoted copies fail-closed'
  if run_affected_mutant "$gen_flag_label" \
      'if (!defined $inc || !-f $inc || -l $inc || $seen_inc->{$inc} || !is_source_only_flag_file($inc)) {' \
      'if (!defined $inc || !-f $inc || -l $inc || $seen_inc->{$inc}) {' \
      --referenced-only HEAD; then
    expect_mutant "$gen_flag_label" 0 \
      @tenv_open/runtest-t_env_open @tinc_open/runtest-t_inc_open @tnonlit/cases/runtest-t_blk_inc @tnonlit/cases/runtest-t_var_inc @tstanza_open/runtest-t_stanza_open
  fi
  own_flags_label='negative control: auditing own_tokens through stanza_open_flags keeps env/stanza (:include -open), promoted (:include), and enclosing (include) first-tier'
  if run_affected_mutant "$own_flags_label" \
      '    if (defined(my $flag_why = stanza_open_flags($i))) {' \
      '    if (defined(my $flag_why = undef)) {' \
      --referenced-only HEAD; then
    expect_mutant "$own_flags_label" 0
  fi
  repo=$saved_repo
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
      run_affected_mutant "$lbl" "$from" "$to" --harnesses --files x
    ) >"$TMP/sa-report" 2>&1 || sa_rc=$?
  }

  # 1. Empty FROM anchor is rejected and scratch file is removed.
  sa_call 0 'negative control: empty anchor probe' '' 'x'
  if [ "$sa_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
     grep -qxF 'FAIL  negative control: empty anchor probe' "$TMP/sa-report" &&
     grep -qxF '      could not construct the scratch mutant: empty mutant anchor' "$TMP/sa-report"; then
    report 0 'run_affected_mutant: empty FROM anchor is rejected naming control and reason'
  else
    report 1 'run_affected_mutant: empty FROM anchor is rejected naming control and reason' \
      "exit $sa_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
  fi

  # 2. Identical FROM == TO is rejected in both ordinary and --self-check runs.
  for sc_m in 0 1; do
    sa_call "$sc_m" 'negative control: identical anchor probe' "$live_rank" "$live_rank"
    if [ "$sa_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
       grep -qxF 'FAIL  negative control: identical anchor probe' "$TMP/sa-report" &&
       grep -qxF "      could not construct the scratch mutant: no-op mutant edit: FROM and TO are identical [$live_rank]" "$TMP/sa-report"; then
      report 0 "run_affected_mutant: identical FROM == TO is rejected (self_check=$sc_m) naming control and anchor"
    else
      report 1 "run_affected_mutant: identical FROM == TO is rejected (self_check=$sc_m) naming control and anchor" \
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
      report 0 "run_affected_mutant: broken %rank anchor fails (self_check=$sc_m) naming control and anchor"
    else
      report 1 "run_affected_mutant: broken %rank anchor fails (self_check=$sc_m) naming control and anchor" \
        "exit $sa_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/sa-report")"
    fi
  done

  # 4. Anchor collision (2 matches) fails naming control and anchor, removing scratch file.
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
    report 0 'run_affected_mutant: duplicated %rank anchor (got 2) fails naming control and anchor'
  else
    report 1 'run_affected_mutant: duplicated %rank anchor (got 2) fails naming control and anchor' \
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

if [ -n "$pending_mutant" ]; then
  report 1 "$pending_mutant" 'no verdict was given for the mutant'
fi
if [ "$self_check" = 1 ] && [ "$harness_list" = 0 ] && [ "$mutants_checked" = 0 ]; then
  report 1 'self-check' 'no mutant controls were checked'
fi
finish
