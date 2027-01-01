#!/usr/bin/env bash
# Shared scratch fixtures for the members of the merge-build-check harness.
# Sourced by each member. tools/test-merge-build-check.sh runs the family.
# Each process creates its own two sample merges and local owed-run repositories,
# so a member can use either without first running a selection or an owed leg.
# The production merge gate and its helpers run inside those disposable fixtures.
# Shared setup creates directories, regular files and private tool symlinks at
# absent paths under fresh scratch. Fixture edits replace the regular files
# created there. The harness takes no caller-supplied output path. Keep
# single-member fixtures and their inputs with the member that uses them.
# affected-reads: tools/owed-run.sh tools/traced-check.sh tools/ci-shard.sh tools/credential-env.sh tools/per-test-cap.sh
# affected-reads: tools/merge-build-check-linux-scripts.pl tools/merge-build-check-cache-key.pl tools/merge-build-check-cache-io.pl
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
# The dispatcher lists legs before running the matching members. Only the run
# itself contributes leg timings.
[ "$harness_list" = 0 ] || harness_clock=
harness_require git
harness_scratch test-merge-build-check
HERE=$(cd "$(dirname "$0")" && pwd)
# The fixtures' own git: no ambient configuration, identity or repository selection.
unset FAKE_REACH GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES SHIP_PR_MERGE_BASE_SHA SHIP_PR_MERGE_HEAD_SHA \
  SHIP_PR_MERGE_REPO SHIP_PR_MERGE_BASE_REF SHIP_PR_MERGE_REFRESH \
  OCANNL_TOOL_OWED_RUN_FETCH_CAP OCANNL_TOOL_OWED_RUN_PUSH_RETRIES OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF \
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP \
  OCANNL_TOOL_LOOP_REPO OCANNL_TOOL_LOOP_BRANCH OCANNL_TOOL_LOOP_BRANCH_WHY OCANNL_TOOL_LOOP_PLAN_PREVIEW
# Keep fake-env fixture legs isolated from each other, from the user's real reach cache, and from
# the host's real fleet-worker.sh / live loop statement; dedicated legs override explicitly.
export OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=off
export OCANNL_TOOL_FLEET_WORKER=none
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid
# resolve_exec_path PATH: normalize a command path returned by `type -P` to an absolute path
# using physical directory traversal (`cd -P`/`pwd -P`) so relative PATH entries crossing a
# symlink before `..` resolve to the same directory as kernel execve.
resolve_exec_path() {
  local p=$1 pdir
  case $p in
    /*) printf '%s' "$p" ;;
    *)
      pdir=$(CDPATH= cd -P -- "$(dirname -- "$p")" && pwd -P) || return 2
      printf '%s/%s' "$pdir" "${p##*/}" ;;
  esac
}
# build_sys_path DIR: populate DIR with symlinks to the caller's active bash and awk (a two-tool
# allowlist preserving tools/test-harnesses.sh's private Bash 3.2 + macOS mawk interpreter
# directory across SYS_PATH resets without leaking dune, opam, ocamlc or git into isolated runs),
# and set SYS_PATH to DIR:/usr/bin:/bin (or /usr/bin:/bin when neither resolved).
build_sys_path() {
  local dir=$1 tool p any=0
  mkdir -p "$dir" || return 2
  dir=$(CDPATH= cd -P -- "$dir" && pwd -P) || return 2
  rm -f "$dir/bash" "$dir/awk" || return 2
  for tool in bash awk; do
    p=$(type -P "$tool" 2>/dev/null || :)
    if [ -n "$p" ] && [ -f "$p" ] && [ -x "$p" ]; then
      p=$(resolve_exec_path "$p") || return 2
      ln -s -- "$p" "$dir/$tool" || return 2
      any=1
    fi
  done
  if [ "$any" = 1 ]; then
    SYS_PATH=$dir:/usr/bin:/bin
  else
    SYS_PATH=/usr/bin:/bin
  fi
}
build_sys_path "$TMP/pinbin" || exit 2
GIT=$(command -v git)

cleanup_fixture() {
  local pidfile pid cmd
  for pidfile in "$TMP"/hang-*.pid; do
    [ -f "$pidfile" ] || continue
    IFS= read -r pid <"$pidfile" || continue
    case $pid in '' | *[!0-9]* | 0*) continue ;; esac
    cmd=$(ps -ww -p "$pid" -o args= 2>/dev/null) || continue
    case $cmd in *" $pidfile") kill -KILL "$pid" 2>/dev/null || : ;; esac
  done
}

mkdir -p "$TMP/dunebin" "$TMP/opambin" "$TMP/emptyopam" "$TMP/linuxbin" "$TMP/darwinbin"
printf '#!/bin/sh\necho Linux\n' >"$TMP/linuxbin/uname"
printf '#!/bin/sh\necho Darwin\n' >"$TMP/darwinbin/uname"
chmod +x "$TMP/linuxbin/uname" "$TMP/darwinbin/uname"
# The tests tier's build is the one that names a width (-j); FAKE_TESTS_RC fails it alone.
cat >"$TMP/dunebin/dune" <<'FAKE'
#!/bin/sh
if [ "$1 $2" = 'show aliases' ]; then
  case $* in
    'show aliases --root . test/training')
      printf '%s\n' train-a train-b
      exit 0 ;;
    'show aliases --root . test/operations')
      printf '%s\n' runtest-sweep_harness runtest-sweep_components runtest-sweep_leg_scripts runtest-prepush_scan_membership
      [ -z "${FAKE_EXTRA_OP_ALIASES:-}" ] || cat "$FAKE_EXTRA_OP_ALIASES"
      exit 0 ;;
    *) echo "dune: no aliases for: $*" >&2; exit 2 ;;
  esac
fi
printf '%s\n' "$*" >>"$FAKE_RECORD"
case " $* " in
  *' --build-dir '*)
    if [ -n "${FAKE_TRACED_ENV:-}" ]; then
      env | grep '^OCANNL_LOG_LEVEL_' | LC_ALL=C sort >"$FAKE_TRACED_ENV"
    fi
    if [ -n "${FAKE_TRACED_BUILD_DIR_OUT:-}" ]; then
      prev=
      for a do
        if [ "$prev" = --build-dir ]; then
          printf '%s\n' "$a" >"$FAKE_TRACED_BUILD_DIR_OUT"
          mkdir -p "$a"
          break
        fi
        prev=$a
      done
    fi ;;
esac
if [ "${FAKE_TERM_DURING_DUNE:-0}" = 1 ]; then
  kill -TERM "$PPID"
  exit 0
fi
sleep "${FAKE_TIER_DELAY:-0}"
case " $* " in
  *' --build-dir '*) exit "${FAKE_TRACED_RC:-${FAKE_DUNE_RC:-0}}" ;;
  *' -j '*) exit "${FAKE_TESTS_RC:-${FAKE_DUNE_RC:-0}}" ;;
esac
exit "${FAKE_DUNE_RC:-0}"
FAKE
# `opam env --shell=sh` puts the fake dune on PATH, as a switch's does.
cat >"$TMP/opambin/opam" <<FAKE
#!/bin/sh
[ "\$*" = 'env --shell=sh' ] || { echo "unexpected opam call: \$*" >&2; exit 64; }
[ -z "\${FAKE_OPAM_ROOT:-}" ] || [ "\$(pwd -P)" = "\$FAKE_OPAM_ROOT" ] || exit 42
echo "PATH='$TMP/dunebin':\"\\\$PATH\"; export PATH;"
FAKE
# An opam whose switch has no dune.
cat >"$TMP/emptyopam/opam" <<'FAKE'
#!/bin/sh
echo ':'
FAKE
chmod +x "$TMP/dunebin/dune" "$TMP/opambin/opam" "$TMP/emptyopam/opam"
mkdir -p "$TMP/gitbin" && ln -s "$GIT" "$TMP/gitbin/git"

# fixture NAME: a repository with the script, opam-env.sh and a fake harness tier, one commit on
# `base`, and `side` (the PR head) branched from it.
fixture() {
  R=$TMP/$1
  mkdir -p "$R/tools/sub"
  cp "$HERE/merge-build-check.sh" "$HERE/merge-build-check-linux-scripts.pl" \
    "$HERE/merge-build-check-cache-key.pl" "$HERE/merge-build-check-cache-io.pl" \
    "$HERE/opam-env.sh" "$HERE/owed-run.sh" "$HERE/fleet-worker-candidates.sh" \
    "$HERE/traced-check.sh" "$HERE/ci-shard.sh" "$HERE/credential-env.sh" "$HERE/per-test-cap.sh" "$R/tools/"
  # The ask (--list) answers each path after --files from FAKE_REACH's `PATH<TAB>COMMAND` lines,
  # no such file reaching nothing, or fails: always with FAKE_ASK_RC, or naming FAKE_ASK_FAILS_ON.
  cat >"$R/tools/test-harnesses.sh" <<'FAKE'
#!/bin/sh
if [ "$*" = '--list' ]; then
  [ -n "${FAKE_MANIFEST:-}" ] && [ -f "$FAKE_MANIFEST" ] || exit 1
  cat "$FAKE_MANIFEST"
  exit 0
fi
if [ "$*" = '--toolchain --list' ]; then
  [ -n "${FAKE_TOOLCHAIN_MANIFEST:-}" ] && [ -f "$FAKE_TOOLCHAIN_MANIFEST" ] && cat "$FAKE_TOOLCHAIN_MANIFEST"
  exit 0
fi
case " $* " in
  *' --list '*)
    [ "${FAKE_ASK_RC:-0}" = 0 ] || exit "$FAKE_ASK_RC"
    while [ "$1" != --files ]; do shift; done
    shift
    for p do
      [ "$p" != "${FAKE_ASK_FAILS_ON:-}" ] || exit 2
      [ ! -f "${FAKE_REACH:-}" ] || awk -F '\t' -v p="$p" '$1 == p { print $2 }' "$FAKE_REACH"
    done
    exit 0 ;;
esac
printf 'shell %s\n' "$*" >>"$FAKE_RECORD"
sleep "${FAKE_TIER_DELAY:-0}"
if [ -n "${FAKE_MEMBER_TIMING:-}" ] && [ -n "${OCANNL_TOOL_HARNESS_TIMINGS_FILE:-}" ]; then
  printf '%s\n' "$FAKE_MEMBER_TIMING" >>"$OCANNL_TOOL_HARNESS_TIMINGS_FILE"
fi
if [ "${FAKE_HARNESS_EMIT:-0}" = 1 ]; then
  if [ "${FAKE_HARNESS_SKIP_ONLY:-0}" = 1 ]; then
    printf 'HARNESS tools/test-one.sh (shell; fake)\nSKIP  all legs skipped\nall legs passed (1 skipped)\nHARNESS tools/test-one.sh exit: 0\n'
  else
    printf 'HARNESS tools/test-one.sh (shell; fake)\nPASS  ok\nall legs passed (0 skipped)\nHARNESS tools/test-one.sh exit: 0\n'
  fi
fi
case " $* " in *' --affected '*) exit "${FAKE_SCOPED_RC:-0}" ;; esac
exit "${FAKE_SHELL_RC:-0}"
FAKE
  chmod +x "$R/tools/test-harnesses.sh"
  # The formatter gate and the pre-push list, recorded apart from dune and the harness tier
  # ($FAKE_RECORD.tiers), so the records the selection legs compare stay what they were. The list
  # is FAKE_LIST under the verdict FAKE_VERDICT and the status FAKE_PREPUSH_RC. An ask with
  # --or-first-tier whose list is so refused as cross-cutting (2) answers the first tier, as prepush
  # does: FAKE_TIER_LIST under FAKE_TIER_VERDICT, stated after that list's trailer, and FAKE_TIER_RC.
  # FAKE_LIST_TRAILER=none drops that trailer, `old` is the earlier tools' answer, the tier's
  # verdict a second trailer, and `twice` adds a second tier line with no value. Each
  # ask counts FAKE_TRAIN_N train- members left off (0; `none`
  # prints no count), and `affected` answers FAKE_AFFECTED under FAKE_AFF_VERDICT and FAKE_AFF_RC.
  # Both asks print FAKE_NAMED's lines on stderr (affected's literal-dependency lines). By default
  # the change reaches no per-test alias.
  cat >"$R/tools/fmt-check.sh" <<'FAKE'
#!/bin/sh
printf 'fmt scans=%s\n' "${OCANNL_TOOL_FMT_CHECK_SCANS-unset}" >>"$FAKE_RECORD.tiers"
exit "${FAKE_FMT_RC:-0}"
FAKE
  cat >"$R/tools/test-run.sh" <<'FAKE'
#!/bin/sh
if [ "$*" = 'paths run last' ]; then
  printf '%s\n' "${FAKE_LAST_RUN:-}"
  exit
fi
case $1 in
  run)
    printf 'test-run %s\n' "$*" >>"$FAKE_RECORD"
    exit "${FAKE_TEST_RUN_RC:-0}" ;;
esac
printf '%s\n' "$*" >>"$FAKE_RECORD.tiers"
if [ -n "${FAKE_MUTATE_FILE:-}" ]; then
  printf 'mutated-mid-query\n' >>"$FAKE_MUTATE_FILE"
fi
if [ -n "${FAKE_PLAN_BASE:-}" ]; then
  [ "$(git rev-parse 'HEAD^1')" = "$FAKE_PLAN_BASE" ] &&
    [ "$(git rev-parse 'HEAD^2')" = "$FAKE_PLAN_HEAD" ] &&
    [ "$(git rev-parse --show-toplevel)" != "$FAKE_PLAN_CALLER" ] || exit 7
fi
if [ "${FAKE_CROSS_ON_MOVED_BASE:-0}" = 1 ] && [ -f moved-marker ]; then
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting
fi
if [ "${FAKE_BAD_RULES:-0}" = 1 ]; then
  raw="${TMPDIR:-/tmp}/affected-dune-rules.$$.txt"
  printf '%s\n' 'raw rejected Dune answer' >"$raw" || exit 8
  printf 'affected: rejected Dune answer, saved to %s\n' "$raw" >&2
  exit 2
fi
reason() {
  [ -z "${FAKE_REASON:-}" ] || printf 'affected: CROSS-CUTTING reason: %s\n' "$FAKE_REASON" >&2
  [ -z "${FAKE_NAMED:-}" ] || cat "$FAKE_NAMED" >&2
}
count() {
  if [ -n "${FAKE_TRAIN_NAMES:-}" ]; then
    while IFS= read -r alias; do printf 'test-run: prepush: train: %s\n' "$alias" >&2; done <"$FAKE_TRAIN_NAMES"
  fi
  [ "${FAKE_TRAIN_N:-0}" = none ] ||
    printf 'test-run: prepush: 1 of the 7 alias(es) the change lists; left off: %s train- (the nightly CI run) and 0 slow-\n' "${FAKE_TRAIN_N:-0}" >&2
}
case " $* " in
  ' affected --files '*)
    [ -z "${FAKE_RENAME_NAMED:-}" ] || cat "$FAKE_RENAME_NAMED" >&2
    exit "${FAKE_RENAME_RC:-0}" ;;
  ' affected '*)
    cat "${FAKE_AFFECTED:-/dev/null}"
    [ "${FAKE_AFF_VERDICT-ok}" = none ] || printf 'affected: verdict=%s\n' "${FAKE_AFF_VERDICT-ok}" >&2
    exit "${FAKE_AFF_RC:-0}" ;;
esac
case "${FAKE_PREPUSH_RC:-0}/${FAKE_VERDICT-ok} $* " in
  '2/cross-cutting '*' --or-first-tier '*)
    cat "${FAKE_TIER_LIST:-/dev/null}"
    reason
    [ "${FAKE_LIST_TRAILER:-}" = none ] || printf 'affected: verdict=cross-cutting\n' >&2
    tier_line='test-run: prepush: first-tier verdict'
    [ "${FAKE_LIST_TRAILER:-}" != old ] || tier_line='affected: verdict'
    [ "${FAKE_TIER_VERDICT-ok}" = none ] || printf '%s=%s\n' "$tier_line" "${FAKE_TIER_VERDICT-ok}" >&2
    [ "${FAKE_LIST_TRAILER:-}" != twice ] || printf '%s=\n' "$tier_line" >&2
    count
    exit "${FAKE_TIER_RC:-0}" ;;
esac
cat "${FAKE_LIST:-/dev/null}"
reason
printf 'affected: 7 alias(es) from 2 changed path(s)\n' >&2
[ "${FAKE_PREPUSH_RC:-0}" = 2 ] || count
[ "${FAKE_VERDICT-ok}" = none ] || printf 'affected: verdict=%s\n' "${FAKE_VERDICT-ok}" >&2
exit "${FAKE_PREPUSH_RC:-0}"
FAKE
  chmod +x "$R/tools/fmt-check.sh" "$R/tools/test-run.sh"
  for f in tools/sub/a.sh b.sh x.ml r.txt m.txt; do printf '1\n2\n3\n4\n5\n6\n' >"$R/$f"; done
  git -C "$R" init -q && git -C "$R" checkout -q -b base && git -C "$R" add -A &&
    git -C "$R" commit -q -m init && git -C "$R" branch side
}
# first FILE / last FILE: an edit at either end, so both sides' edits merge cleanly.
first() { { echo first; tail -n +2 "$R/$1"; } >"$R/$1.new" && mv "$R/$1.new" "$R/$1"; }
last() { echo last >>"$R/$1"; }
commit_on() { # BRANCH: commit what the caller changed on BRANCH
  git -C "$R" add -A && git -C "$R" commit -q -m "$1 change"
}
merge_side() { # HEAD becomes base merged with side: first parent base, second side
  git -C "$R" checkout -q base && git -C "$R" merge -q --no-ff --no-edit side >/dev/null
}
plan() { # [ARG...]: the selection on R's HEAD
  rc=0
  (cd "$R" && "$BASH" tools/merge-build-check.sh --plan "$@") >"$TMP/out" 2>&1 || rc=$?
}
run() { # PATH_PREFIX [ARG...]: a full run on R's HEAD under a PATH of the prefix and the system
  local prefix=$1
  shift
  rc=0
  : >"$TMP/record"
  : >"$TMP/record.tiers"
  (cd "$R" && PATH=$prefix:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record "$BASH" tools/merge-build-check.sh "$@") \
    >"$TMP/out" 2>&1 || rc=$?
}
has() { grep -qF -- "$1" "$TMP/out"; }

# Both sides edit one script, under a nested directory: `*.sh` crosses `/`.
fixture both-script
first tools/sub/a.sh && commit_on base
git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
BOTH_SCRIPT=$R

# The base side changes a script, the head side none: the tier reads the head side's change.
fixture apart
first x.ml && first tools/sub/a.sh && commit_on base
git -C "$R" checkout -q side && last x.ml && last m.txt && commit_on side && merge_side
APART=$R

COMPILE='build --root . @check @test/operations/scans'
# The format tier and the tests tier (the local merge gate: what the scheduled `Formatting` job and
# the affected part of the `Build` shards read). Their fakes record in $TMP/record.tiers.
range_of() { # the head side's change, as the script asks it: MERGE_BASE..HEAD_SIDE of R's HEAD
  local b h
  b=$(git -C "$R" rev-parse 'HEAD^1') && h=$(git -C "$R" rev-parse 'HEAD^2') &&
    printf '%s..%s' "$(git -C "$R" merge-base "$b" "$h")" "$h"
}
tiers() { cat "$TMP/record.tiers"; }
# weigh_fixture SECONDS: R's cost table gives the alias @test/operations/runtest-fixture_costly
# SECONDS, uncommitted; unweigh_fixture restores the table.
weigh_fixture() {
  perl -pe "s/^(WEIGHTS=')\$/\$1\nfixture_costly $1/" "$HERE/ci-shard.sh" >"$R/tools/ci-shard.sh"
}
unweigh_fixture() { cp "$HERE/ci-shard.sh" "$R/tools/"; }
# The owed-run records (tools/owed-run.sh): local bare repositories stand for the PR repository,
# so no fixture reads or writes the real one. OWED_EMPTY holds no record; OWED_FULL a full-suite
# and @train run for APART's head.
OWED_EMPTY=$TMP/owed-empty.git OWED_FULL=$TMP/owed-full.git
git init -q --bare "$OWED_EMPTY" && git init -q --bare "$OWED_FULL"
export OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY
owed() { # URL ARG...: tools/owed-run.sh in R against the records at URL; its status in `orc`
  local url=$1
  shift
  orc=0
  (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$url "$BASH" tools/owed-run.sh "$@") \
    >"$TMP/owed-out" 2>&1 || orc=$?
}
run_line() { # HEAD CMD [EXIT CLEAN BACKEND]: a run record's line, valid by default
  printf 'owed-run: v1 run head=%s exit=%s clean=%s backend=%s source=fixture:/runs/1 cmd=%s' \
    "$1" "${3:-0}" "${4:-yes}" "${5:-cc}" "$2"
}
APART_HEAD=$(git -C "$APART" rev-parse 'HEAD^2')
R=$APART owed "$OWED_FULL" add "$(run_line "$APART_HEAD" 'build @runtest @train -j 4')"
[ "$orc" = 0 ] || { echo "fixture: could not publish APART's record: $(cat "$TMP/owed-out")" >&2; exit 1; }

plant() { # URL HEAD TREE PARENT MESSAGE: refs/owed-runs/HEAD at URL, any commit the caller makes
  local c
  c=$(printf '%s\n' "$5" | git -C "$R" commit-tree "$3" -p "$4") &&
    git -C "$R" push -q -f "$1" "$c:refs/owed-runs/$2"
}
merged_tree() { git -C "$R" rev-parse 'HEAD^{tree}'; }

# Only the scoping and Linux legs change the fake harness census.
empty_reach() {
  export FAKE_REACH=$TMP/reach
  : >"$TMP/reach"
}
