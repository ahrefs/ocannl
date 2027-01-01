#!/usr/bin/env bash
# Controls for tools/dependency-candidate.sh (gh-ocannl-3240), over a planted consumer repository
# and a planted package. No toolchain: `dune`, `ocamlfind`, `ocamlc` and `opam` are stand-ins, and so
# is the planted tree's tools/test-run.sh, which writes a log in the form dune prints commands in
# and compares the tree's `stand-in` file with the installed interface.
#
#   tools/test-dependency-candidate.sh          # run every leg
#   tools/test-dependency-candidate.sh --keep   # keep the scratch directory
#
# The package has two commits, `pin` and `next`, which changes its interface; the consumer has
# `old`, whose copy is that of `pin`, and `new`, whose copy is that of `next`. DC_CASE names the one
# thing that goes wrong in a run, in both trees.
set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/dependency-candidate.sh"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
harness_scratch test-dependency-candidate
harness_require git perl
TMP=$(cd "$TMP" && pwd -P)

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES OCAMLPATH DC_CASE
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

R=$TMP/repo P=$TMP/package bin=$TMP/bin out=$TMP/stdout err=$TMP/stderr
export DC_SWITCH=$TMP/switch/lib/cudajit DC_LOGS=$TMP/logs
mkdir -p "$R/tools" "$R/test/config" "$P" "$bin" "$DC_SWITCH" "$DC_LOGS" "$TMP/subject-tmp"
cat >"$bin/dune" <<'FAKE'
#!/bin/sh
case $1 in
  build) [ "${DC_CASE-}" != broken ] || { echo "Error: broken"; exit 1; } ;;
  install) for prefix; do :; done; mkdir -p "$prefix/lib/cudajit" && cp planted.mli "$prefix/lib/cudajit/" ;;
esac
FAKE
cat >"$bin/ocamlfind" <<'FAKE'
#!/bin/sh
if [ "${DC_CASE-}" = query ]; then echo "$DC_SWITCH"; else echo "${OCAMLPATH%%:*}/$2"; fi
FAKE
printf '#!/bin/sh\necho 5.5.1\n' >"$bin/ocamlc"
printf '#!/bin/sh\necho planted-switch\n' >"$bin/opam"
# The planted tree's runner, called as `run build TARGET... --build-dir DIR ...`. By its stem and
# extension apart: spelled out, it would read as the repository's own to tools/affected-tests.sh.
runner=$R/tools/test-run
cat >"$runner".sh <<'FAKE'
#!/bin/sh
case ${DC_CASE-} in refused) echo "SLOT REFUSED"; exit 75 ;; esac
cd "${OCANNL_TOOL_TESTRUN_TREE:-${DUNE_ROOT:-.}}" || exit 2
args=" $* " lib=${OCAMLPATH%%:*}/cudajit rc=0
while [ "$1" != --build-dir ]; do shift; done
dir=$2 record=$(mktemp -d "$DC_LOGS/run.XXXXXX")
log=$record/log
git rev-parse HEAD >"$record/head"
: >"$record/dirty"
case ${DC_CASE-} in
  commit) echo 0123456789 >"$record/head" ;;
  dirty) echo ' M stand-in' >"$record/dirty" ;;
esac
compile=$lib/cuda link="-I $lib/cuda $lib/cuda/cuda.cmxa" other=$lib/nvrtc
case $args in
  *" @check "*)
    case ${DC_CASE-} in
      compile) compile=$DC_SWITCH/cuda ;;
      link) link=$DC_SWITCH/cuda/cuda.cmxa ;;
      archive) link="-I $lib/cuda" ;;
      other) other=$DC_SWITCH/nvrtc ;;
      space) compile="$compile -I '/old switch/lib/cudajit/cuda'" ;;
      paren) link="$link '/old(1)/lib/cudajit/cuda/cuda.cmxa'" ;;
      nested) other="$lib -I /old$lib" ;;
      quoted) compile="$compile -I '/old $lib/cuda'" ;;
      backslash) other='/old\\dir/lib/cudajit/nvrtc' ;;
      equals) compile="$compile -I /old=$lib/cuda" ;;
      option) link="$link /old-I$lib/cuda/cuda.cmxa" ;;
      parent) compile="$compile -I ${lib%/lib/cudajit}/../old/lib/cudajit/cuda" ;;
      sibling) compile="$compile -I ${lib%/lib/cudajit}2/lib/cudajit/cuda" ;;
      absent) compile=/usr/lib/ctypes ;;
      build) rc=1 ;;
      alert) echo 'Alert deprecated: Cuda.old' ;;
    esac >>"$log"
    cat >>"$log" <<LOG
Running[1]: (cd $dir/default && /switch/bin/ocamlopt.opt -g -I /switch/lib/base -I $compile -c -o arrayjit/lib/.cuda_backend.objs/native/cuda_backend.cmx -impl arrayjit/lib/cuda_backend.pp.ml)
Running[2]: (cd $dir/default && /switch/bin/ocamlopt.opt -g -I arrayjit/vendor_stubs/cudajit -I $other -c -o test/other.cmx)
Running[3]: (cd $dir/default && /switch/bin/ocamlopt.opt -g -o bin/device_props.exe $link)
LOG
    mkdir -p "$dir/default/bin"
    printf '#!/bin/sh\necho "backend = %s"\necho "static.device[0].device_name = Planted GPU"\nexit %s\n' \
      "$([ "${DC_CASE-}" = backend ] && echo cc || echo cuda)" \
      "$([ "${DC_CASE-}" = device ] && echo 2 || echo 0)" >"$dir/default/bin/device_props.exe"
    chmod +x "$dir/default/bin/device_props.exe" ;;
  *" @arrayjit/vendor_stubs/cudajit/runtest "*)
    if [ "${DC_CASE-}" = skipped ]; then echo "cudajit stub agreement: SKIPPED"
    elif ! cmp -s stand-in "$lib/planted.mli"; then
      echo 'File "arrayjit/vendor_stubs/cudajit/planted.mli", line 1, characters 0-0:'; rc=1
      [ "${DUNE_DIFF_COMMAND-}" != 'diff -u' ] ||
        printf '\033[1m+++ default/arrayjit/vendor_stubs/cudajit/planted.mli.installed\033[0m\n'
      if [ "${DC_CASE-}" = rule ]; then
        echo 'File "arrayjit/vendor_stubs/cudajit/dune", lines 20-23, characters 0-125:'
        echo 'Error: File unavailable: absent.mli'
      fi
    fi >"$log" ;;
esac
echo "verdict: exit $rc"
echo "log:     $log"
exit $rc
FAKE
chmod +x "$bin"/* "$runner".sh
commit() { # REPO TAG FILE TEXT
  printf '%s\n' "$4" >"$1/$3" && git -C "$1" add -A && git -C "$1" commit -q -m "$2" && git -C "$1" tag "$2"
}
fixture_ok=1
touch "$R/test/config/keep"
{ git -C "$P" init -q && commit "$P" pin planted.mli 'val old : int' && commit "$P" next planted.mli 'val fresh : int' &&
  git -C "$R" init -q && commit "$R" old stand-in 'val old : int' && commit "$R" new stand-in 'val fresh : int'; } ||
  fixture_ok=0

runs=0
run_with() { # SUBJECT CONSUMER ARG...: status in $rc, stdout in $out, stderr in $err
  local s=$1
  git -C "$R" checkout -q "$2" || fixture_ok=0
  shift 2
  runs=$((runs + 1)) rc=0
  PATH="$bin:$PATH" TMPDIR="$TMP/subject-tmp" "$s" -C "$R" --source "$P" --master old \
    --out "$TMP/out-$runs" "$@" >"$out" 2>"$err" || rc=$?
}
run() { run_with "$subject" "$@"; }
expect() { # LABEL WANT FILE TEXT: the status, and a line of FILE holding TEXT
  if [ "$rc" = "$2" ] && grep -qF -- "$4" "$3"; then report 0 "$1 exits $2: $4"
  else report 1 "$1 exits $2: $4" "exited $rc; stdout: $(tr '\n' '|' <"$out") stderr: $(tail -n 12 "$err" | tr '\n' '|')"
  fi
}
untouched() { # the consumer repository has no worktree left, and the scratch directory is empty
  if [ "$(git -C "$R" worktree list | wc -l)" -eq 1 ] && [ -z "$(git -C "$R" status --porcelain)" ] &&
    [ -z "$(ls -A "$TMP/subject-tmp")" ]; then report 0 "the worktree and the builds are removed"
  else report 1 "the worktree and the builds are removed" "$(git -C "$R" worktree list) $(ls -A "$TMP/subject-tmp")"
  fi
}
fixture() { [ "$fixture_ok" = 1 ] || { harness_abandon "the planted repositories could not be built"; return 1; }; }

passes() {
  fixture || return
  local sha c tree
  sha=$(git -C "$R" rev-parse old)
  run old cudajit pin
  expect "a candidate equal to the pin" 0 "$out" "dependency-candidate: PASSED"
  for tree in master consumer; do
    expect "its $tree row" 0 "$out" "| $tree $sha | exit 0 | 0 | \`\$prefix/lib/cudajit/cuda\` | \`\$prefix/lib/cudajit/cuda/cuda.cmxa\` | agrees | exit 0, Planted GPU |"
  done
  untouched
  run new cudajit next
  expect "a candidate with the consumer's copy promoted" 0 "$out" "| differs: the pin and the copies land together |"
  GIT_DIR=$R/.git GIT_WORK_TREE=$R run new cudajit next
  expect "the same as a git hook runs it" 0 "$out" "| consumer $(git -C "$R" rev-parse new) | exit 0 |"
  # The caller's settings name the consumer's tree: master, built there, would agree.
  for c in OCANNL_TOOL_TESTRUN_TREE="$R" DUNE_ROOT="$R" DUNE_DIFF_COMMAND=-; do
    (export "$c" && run new cudajit next && exit "$rc")
    rc=$?
    expect "the same under ${c%%=*}" 0 "$out" "| differs: the pin and the copies land together |"
    runs=$((runs + 1))
  done
}
refuses() {
  fixture || return
  local c text
  while IFS='|' read -r c text; do
    DC_CASE=$c run old cudajit pin
    expect "case $c" 1 "$err" "$text"
    expect "case $c" 1 "$out" "dependency-candidate: FAILED"
  done <<CASES
compile|master: paths outside the prefix: $DC_SWITCH/cuda
link|consumer: paths outside the prefix: $DC_SWITCH/cuda/cuda.cmxa
other|consumer: paths outside the prefix: $DC_SWITCH/nvrtc
space|master: commands naming lib/cudajit with a quote or a backslash, which are not read: Running[1]
paren|consumer: commands naming lib/cudajit with a quote or a backslash, which are not read: Running[3]
quoted|master: commands naming lib/cudajit with a quote or a backslash, which are not read: Running[1]
backslash|master: commands naming lib/cudajit with a quote or a backslash, which are not read: Running[2]
nested|consumer: paths outside the prefix: /old/
equals|master: paths outside the prefix: /old=/
option|consumer: paths outside the prefix: /old-I/
parent|master: paths outside the prefix: $TMP/out-
sibling|consumer: paths outside the prefix: $TMP/out-
commit|master-build: $DC_LOGS/run.
dirty|consumer-standin: $DC_LOGS/run.
absent|master: no compile command names
archive|consumer: no link command names
query|ocamlfind query cudajit names $DC_SWITCH
build|master: the build exits 1
alert|consumer: 1 deprecation alerts
skipped|master: the stand-in check: skipped
device|consumer: device_props: exit 2
backend|master: device_props: another backend
refused|master: the build exits 75
CASES
  untouched
  run old cudajit next
  expect "a consumer whose copy is not promoted" 1 "$err" "consumer: the stand-in check: differs: copy the interfaces from"
  DC_CASE=rule run new cudajit next
  expect "a master that fails beside its differing copy" 1 "$err" "master: the stand-in check: exit 1"
}
left_out() { # the negative control of the table's own check: a tree is not built at all
  fixture || return
  local tree mutant
  for tree in master consumer; do
    mutant=$TMP/without-$tree
    mkdir -p "$mutant" && cp "$script_dir/checkout-record.sh" "$script_dir/credential-env.sh" "$script_dir/device-probe.sh" \
      "$script_dir/scratch-worktree.sh" "$mutant/" &&
      harness_line_mutant "$subject" "$mutant/dependency-candidate.sh" "tree_checks $tree \"\$$tree\"" : &&
      chmod +x "$mutant/dependency-candidate.sh" ||
      { harness_abandon "no mutant without the $tree build"; return; }
    run_with "$mutant/dependency-candidate.sh" old cudajit pin
    expect "the $tree build left out" 1 "$err" "NOT OK: a check was not made"
    expect "the $tree build left out" 1 "$out" "| $tree $(git -C "$R" rev-parse old) | NOT CHECKED |"
  done
}
no_evidence() {
  fixture || return
  local odd
  run old dataprep pin
  expect "another package" 2 "$err" "PACKAGE is cudajit, hipjit or metal"
  run old cudajit absent
  expect "a commit the package has not" 2 "$err" "has no commit absent"
  DC_CASE=broken run old cudajit pin
  expect "a candidate that does not build" 2 "$err" "does not build and install"
  runs=$((runs - 1))
  run old cudajit pin
  expect "a prefix that is not fresh" 2 "$err" "already exists"
  for odd in 'a b' 'a\b' "a'b" 'a(b' 'a:b'; do
    run old --out "$TMP/$odd" cudajit pin
    expect "a prefix with a character of '$odd'" 2 "$err" "use letters, digits and"
  done
  echo edited >"$R/stand-in"
  run old cudajit pin
  expect "an uncommitted consumer" 2 "$err" "has uncommitted changes"
  git -C "$R" checkout -q -- stand-in
  git -C "$R" config status.showUntrackedFiles no
  touch "$R/new"
  run old cudajit pin
  expect "a consumer with a new file its configuration hides" 2 "$err" "has uncommitted changes"
  rm -f "$R/new"
  untouched
}
harness_leg_run '1: a candidate that holds' passes
harness_leg_run '2: each check that does not hold' refuses
harness_leg_run '3: a tree that is left out' left_out
harness_leg_run '4: what gives no evidence' no_evidence
finish
