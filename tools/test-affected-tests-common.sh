#!/usr/bin/env bash
# What the members of tools/affected-tests.sh's harness share (gh-ocannl-2994):
# sourced by each tools/test-affected-tests-NAME.sh, never run. The harness was
# one file of 80 legs and some 500 s; it is several members so that
# tools/test-harnesses.sh --jobs runs them beside one another, and a change
# reaches the members that read it. tools/test-affected-tests.sh runs them all
# from one command. How a leg is named, gated and selected is
# scripts/harness-support.sh's contract.
#
# This file holds the options, the fixture project every member starts from,
# the per-leg baseline reset, the helpers and controls, and, as functions, the
# fixtures that legs of more than one member read (dune_shim, harness_fixture,
# probe_fixture): a member calls the ones its legs need, ahead of them. A
# fixture one member reads sits in that member. What this file names, every
# member reaches, so a script only some legs run is named by their member and
# passed in (stage_runner).
#
# Per-leg fixture baseline (gh-ocannl-2778): on the first selected leg of a
# member (after its shared setup commits), this file records the branch, commit
# and local git config of `$repo` (and of `$hrepo` when `harness_fixture` ran).
# Before each subsequent selected leg, `harness_leg` restores `repo`/`hrepo`,
# resets the recorded branch to that commit with a clean index and working tree,
# removes stray local branches, and cleans untracked/ignored files (keeping
# top-level `$repo/_build` so Dune stays warm). The ignored
# `tools/affected-mutant.sh` is not a baseline change and is cleaned if left.
#
# Put --self-check before the shared options. It replaces each selected control's
# literal edits to the fixture reader with identity edits and requires the same
# assertions to reject each no-op.
# Fixture setup, mutation setup and reader
# completion failures that invalidate a control remain failures. Ordinary
# legs keep their assertions. The sweep follows calls to run_affected_mutant.
# It does not scan shell text or mutate fixture inputs. A member with no
# control says so where it closes (affected_close), and runs as without the flag.
# On every call (ordinary and --self-check), run_affected_mutant statically
# rejects an empty FROM, a FROM that does not occur exactly once in the subject,
# or FROM == TO, removes the scratch mutant, and names the control and anchor
# in its report diagnostic (gh-ocannl-2967). Every member's controls go through
# it; the 'mutant anchor static checks' leg (the reader member) pins it for all.
# tools/test-affected-tests.sh --check-anchors asks it of every control's text
# without running a leg (gh-ocannl-3291).
#
# The fixture mirrors the shapes the three CI catches of gh-ocannl-1235 had: a
# library module reached from tests in other directories through a chain of
# libraries; a test whose alias runs an executable of another name; a scan that
# reads library sources as data and links none of them. It adds a ppx rewriter
# and a library this build does not compile. Each leg compares the printed list
# with the exact expected one, so an over-reach fails as surely as a miss. The
# real repository's three commits are the PR's reproduction, since reading its
# graph needs the full opam switch, which this harness's CI job does not install.
# bytewise order: one collation, whatever the caller's locale (gh-ocannl-1431).
export LC_ALL=C
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
self_check=0
if [ "${1:-}" = --self-check ]; then self_check=1; shift; fi
harness_keep_env OCANNL_TOOL_AFFECTED_CONTROLS
harness_args "$@"
HERE=$(cd "$(dirname "$0")" && pwd)
command -v dune >/dev/null 2>&1 || . "$HERE/opam-env.sh"
harness_require dune perl git
harness_scratch test-affected-tests
unset DUNE_BUILD_DIR DUNE_ROOT
export OCANNL_TOOL_FLEET_WORKER=none OCANNL_TOOL_TEST_RUNS=$TMP/runs
# Without its probe (gh-ocannl-1541) the reader is what it falls back to when
# the probe fails or is turned off: every alias action dune does not dump read
# blind. A member whose legs read with the probe turns it on.
export OCANNL_TOOL_AFFECTED_PROBE=0

repo=$TMP/proj
unset hrepo
hrepo=''
hfixture_registered=0
mkdir -p "$repo/tools" "$repo/lib" "$repo/mid" "$repo/t1" "$repo/t2" "$repo/t3" "$repo/t4/sub" "$repo/t5" "$repo/t6" "$repo/t7" \
  "$repo/opt" "$repo/cfg" "$repo/docs" || exit 2
cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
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

fixture_base_repo='' fixture_base_branch='' fixture_base_commit='' fixture_base_config=''
hfixture_base_repo='' hfixture_base_branch='' hfixture_base_commit='' hfixture_base_config=''
fixture_baseline_recorded=0

_fixture_record_repo() { # DIR PREFIX KEEP_BUILD
  local dir=$1 prefix=$2 keep_build=$3 branch commit dirty cfg_copy
  branch=$(git -C "$dir" symbolic-ref --short HEAD 2>/dev/null) || return 1
  commit=$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null) || return 1
  dirty=$(git -C "$dir" status --porcelain --untracked-files=all 2>/dev/null) || return 1
  if [ "$keep_build" = 1 ] && [ -n "$dirty" ]; then
    dirty=$(printf '%s\n' "$dirty" | grep -v '^?? _build/' || true)
  fi
  if [ -n "$dirty" ]; then
    printf 'test-affected-tests: fixture %s is not clean at baseline:\n%s\n' "$dir" "$dirty" >&2
    return 1
  fi
  cfg_copy=$TMP/fixture-git-config-$prefix
  cp "$dir/.git/config" "$cfg_copy" || return 1
  printf -v "${prefix}_base_repo" '%s' "$dir"
  printf -v "${prefix}_base_branch" '%s' "$branch"
  printf -v "${prefix}_base_commit" '%s' "$commit"
  printf -v "${prefix}_base_config" '%s' "$cfg_copy"
}

_fixture_reset_repo() { # DIR BRANCH COMMIT CFG_COPY KEEP_BUILD
  local dir=$1 branch=$2 commit=$3 cfg_copy=$4 keep_build=$5 refs ref br
  case $dir in "$TMP/"*) ;; *) return 1 ;; esac
  [ -d "$dir/.git" ] || return 1
  if [ -f "$cfg_copy" ] && ! cmp -s "$cfg_copy" "$dir/.git/config" 2>/dev/null; then
    cp "$cfg_copy" "$dir/.git/config" || return 1
  fi
  git -C "$dir" checkout -q -f -B "$branch" "$commit" || return 1
  git -C "$dir" reset -q --hard "$commit" || return 1
  refs=$(git -C "$dir" for-each-ref --format='%(refname)' refs/heads) || return 1
  while IFS= read -r ref; do
    br=${ref#refs/heads/}
    [ -z "$br" ] || [ "$br" = "$branch" ] || git -C "$dir" branch -q -D -- "$br" || return 1
  done <<<"$refs"
  if [ "$keep_build" = 1 ]; then
    git -C "$dir" clean -qffdx -e /_build || return 1
  else
    git -C "$dir" clean -qffdx || return 1
  fi
}

fixture_reset_for_leg() {
  if [ "$fixture_baseline_recorded" = 0 ]; then
    _fixture_record_repo "$repo" fixture 1 || return 1
    if [ "$hfixture_registered" = 1 ]; then
      _fixture_record_repo "$hrepo" hfixture 0 || return 1
    fi
    fixture_baseline_recorded=1
    return 0
  fi
  repo=$fixture_base_repo
  _fixture_reset_repo "$fixture_base_repo" "$fixture_base_branch" "$fixture_base_commit" "$fixture_base_config" 1 || return 1
  if [ -n "$hfixture_base_repo" ]; then
    hrepo=$hfixture_base_repo
    _fixture_reset_repo "$hfixture_base_repo" "$hfixture_base_branch" "$hfixture_base_commit" "$hfixture_base_config" 0 || return 1
  fi
}

_affected_orig_harness_leg_def=$(declare -f harness_leg) || exit 2
case $_affected_orig_harness_leg_def in
  'harness_leg '*) eval "_affected_harness_leg${_affected_orig_harness_leg_def#harness_leg}" ;;
  *) echo 'test-affected-tests: unexpected declare -f harness_leg output' >&2; exit 2 ;;
esac
unset _affected_orig_harness_leg_def

harness_leg() { # NAME
  _affected_harness_leg "$1" || return 1
  if ! fixture_reset_for_leg; then
    echo "test-affected-tests: failed to reset fixture before leg '$1'" >&2
    exit 2
  fi
  return 0
}

out=$TMP/out err=$TMP/err
# Isolate the extra tests from the shared fixture's alias counts and ranking.
generated_targets() {
  mkdir -p "$repo/owners" || exit 2
  cat >"$repo/owners/dune" <<'DUNE'
(library (name common) (modules common))
(test (name foo) (modules foo) (libraries common))
(test (name foo_bar) (modules foo_bar) (libraries common))
(executable (name make_data) (modules make_data))
(rule (target foo_bar_data) (action (with-stdout-to %{target} (run %{exe:make_data.exe}))))
(executable (name emit) (modules emit))
(rule (target payload.js) (action (with-stdout-to %{target} (run %{exe:emit.exe}))))
(rule (target payload.ml-gen) (action (with-stdout-to %{target} (run %{exe:emit.exe}))))
(rule (target payload.o) (action (with-stdout-to %{target} (run %{exe:emit.exe}))))
(test (name read_obj) (modules read_obj) (deps payload.o))
(test (name read_js) (modules read_js) (deps payload.js))
(test (name read_ml) (modules read_ml) (deps payload.ml-gen))
(library (name native) (modules native) (foreign_stubs (language c) (names native_c)))
(test (name read_stub) (modules read_stub) (libraries native) (deps native_c.o))
(test (name read_foreign) (modules read_foreign) (deps native_c.o))
(test (name read_archive) (modules read_archive) (deps native.cma))
(library (name processed) (modules processed) (preprocess (action (cat %{input-file}))))
(test (name read_pp) (modules read_pp) (deps processed.pp.ml))
DUNE
  for f in common foo make_data emit read_js read_ml read_obj native read_stub read_foreign read_archive processed read_pp; do
    : >"$repo/owners/$f.ml"
  done
  printf 'let on_gpu = false\nlet () = if on_gpu then print_endline "gpu"\n' >"$repo/owners/foo_bar.ml"
  : >"$repo/owners/native_c.c"
  for f in foo foo_bar read_js read_ml read_obj read_stub read_foreign read_archive read_pp; do : >"$repo/owners/$f.expected"; done
}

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
    --harnesses) [[ $summary =~ ^([0-9]+$'\t')?affected:\ [0-9]+\ harness\ command\(s\)\ from\ [0-9]+\ changed\ path\(s\)$ ]] ;;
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
pending_mutant= mutants_checked=0 anchors_only=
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
  # tools/affected-control-anchors.sh asks for the check above and nothing more.
  if [ -n "${anchors_only:-}" ]; then rm -f -- "$mutant"; anchors_only=checked; return 1; fi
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
# A runner and what it sources, derived from it rather than listed here, into
# $repo: for the members whose legs run tools/affected-tests.sh through it.
stage_runner() { # RUNNER-FILE
  local rel staged=0
  mkdir -p "$repo/tools" && cp "$1" "$repo/tools/" || return 1
  while IFS= read -r rel; do
    mkdir -p "$repo/$(dirname "$rel")" && cp "$HERE/../$rel" "$repo/$rel" || return 1
    staged=$((staged + 1))
  done < <(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$1")
  [ "$staged" -ge 3 ]
}

# A dune whose answer has a form the reader does not accept stops the run: the
# reader is an allowlist, so an unknown line is never read as "no aliases".
REAL_DUNE=$(command -v dune)
dune_shim() { # the shim is $TMP/shim/dune
  mkdir -p "$TMP/shim" || exit 2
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
}

# The harness legs (gh-ocannl-1900): what a change reaches among the shell
# harnesses, read from their own text and header declarations, never from
# dune. A dune-free fixture of its own: a manifest, three harnesses, the
# scripts they name and load, and the data one declares. Every run there has a
# `dune` on PATH that records being called, so `--harnesses` is shown to ask
# dune nothing.
harness_fixture() {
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
  hfixture_registered=1
}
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

# This repository's own harnesses, read as `affected --harnesses` reads them
# (dune-free, so the toolchain-free jobs can run it too): gh-ocannl-1797's two
# CI reds, the scan-case tables and stubs (gh-ocannl-1584), and the ppx the
# type check's #project legs expand through.
root=$(cd "$HERE/.." && pwd)
# Reading the members takes seconds, so a leg names all its questions first
# (rask) and they are asked in one call (gh-ocannl-3283).
rasks=() rask_args=() rask_rc=
rask() { # PATH...: one question, what a change of these paths reaches
  rasks+=("$*")
  rask_args+=(--files "$@")
}
rask_all() {
  rask_rc=0
  rm -f "$TMP/dune-called"
  (cd "$TMP" && PATH=$TMP/nodune:$PATH "$root/tools/affected-tests.sh" --harnesses --each "${rask_args[@]}") \
    >"$TMP/rask.out" 2>"$TMP/rask.err" || rask_rc=$?
}
ranswer() { # PATH... -> $out, $err, $rc: the answer to that question; one never asked fails its checks
  local i n=
  for i in "${!rasks[@]}"; do [ "${rasks[i]}" != "$*" ] || n=$((i + 1)); done
  rc=$rask_rc
  if [ -n "$n" ] && [ "$rc" = 0 ]; then
    sed -n "s/^$n"$'\t'"//p" "$TMP/rask.out" >"$out"
    sed -n "s/^$n"$'\t'"//p" "$TMP/rask.err" >"$err"
    # A question the call left out has no closing summary, whatever its paths reach.
    harness_reader_completed --harnesses || rc='no answer'
  else
    : >"$out"
    if [ -n "$n" ]; then cp "$TMP/rask.err" "$err"; else rc='never asked'; : >"$err"; fi
  fi
}
rhas() { # LABEL LINE: stdout carries exactly that line, exit 0, no warning
  if [ "$rc" = 0 ] && grep -qxF -- "$2" "$out" && ! grep -q '^affected: warning:' "$err"; then report 0 "$1"
  else report 1 "$1" "exit $rc; got [$(tr '\n' '|' <"$out")]; stderr: $(tr '\n' '|' <"$err")"; fi
}

# The probe (gh-ocannl-1541): dune is handed each alias rule as a target rule
# of its own (a twin) in a scratch copy, so what an alias action reads is
# dune's answer, and a dune-file edit is compared rule by rule across
# revisions. The fixtures below hold one shape per form the hand readers of
# staging#1336 misread; each leg asks for the exact list.
probe_fixture() {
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
}
probe_restore() { git_q reset -q --hard && git_q clean -qfdx -- p1 p2 p3 p4 p5 p6; }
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

# A member's last line: no control left without a verdict, and under
# --self-check at least one checked -- or, for a member that says it has none,
# none run at all, so that the word cannot outlive a control it gains.
affected_close() { # [no-controls]
  # Under a selector the family's command judges the count over its members.
  local family_controls=
  [ "$self_check" = 0 ] || [ "$harness_list" = 1 ] || [ "$harness_only_set" = 0 ] ||
    family_controls=${OCANNL_TOOL_AFFECTED_CONTROLS:-}
  if [ -n "$pending_mutant" ]; then
    report 1 "$pending_mutant" 'no verdict was given for the mutant'
  fi
  if [ "${1:-}" = no-controls ]; then
    [ "$mutants_checked" = 0 ] ||
      report 1 'a member closing with no-controls runs none' "$mutants_checked checked"
  elif [ "$self_check" = 1 ] && [ "$harness_list" = 0 ] && [ "$mutants_checked" = 0 ] &&
    [ -z "$family_controls" ]; then
    report 1 'self-check' 'no mutant controls were checked'
  fi
  [ -z "$family_controls" ] || echo "$mutants_checked" >>"$family_controls"
  finish
}
