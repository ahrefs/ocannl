#!/usr/bin/env bash
# Fleet fail-lines hook: `fail-lines` in .github/fleet-leg (contract: ludics' fleetworker leg.py,
# THE FAILING LINES). After a run that started and exited nonzero (main or control), the leg runs
# `tools/leg-fail-lines.sh "$@"` in the worktree (bounded to the first 16384 bytes and 100 lines)
# so the failing claims appear in the leg's local log.
#
# Boundary, fail-closed: only `tools/test-run.sh` or `./tools/test-run.sh` with verb `run`,
# foreground `prepush`, or `fresh` (the foreground verbs that publish a single run record with
# `head` and `log`), after an optional leading `env NAME=VALUE...` (matching
# `^[A-Za-z_][A-Za-z0-9_]*=`, no `env` options), is queried. For `prepush`, modes that cannot
# supply a foreground record (`--list`, `--start`, or any unrecognized/incomplete option in the
# prepush option prefix before the first non-option word) are excluded without calling the runner.
# The `env` assignments are kept when asking `paths run last` so a private `OCANNL_TOOL_TEST_RUNS`
# is read where the run wrote it; stdout and stderr of that query are captured separately so
# stderr diagnostics never corrupt the record path. Any other runner, `env` option, or verb
# reports nothing (exit 0) and never calls the runner.
#
# Because `fail-lines` receives NO `FLEET_LEG_RUN_RECORD`, it cannot bind the record to this leg
# invocation: it prints the record's path and recorded head FIRST (labelled unbound), and prints
# NOTHING MORE (exiting 1) when the recorded head does not equal the worktree's current `HEAD`.
# When the head matches `HEAD`, it prints the `FAIL:` and `: false` lines of `$record/log`. Reads
# the record only and writes nothing to the worktree.
#
# Exit status: 0 failing lines found (or nothing to query for that runner); 1 no record, wrong
# head, unreadable log, or no matching failing lines; 2 the checkout cannot be resolved. The leg
# reports this status beside its own and never takes it as the leg's.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=leg-fail-lines
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH='' cd -- "$here/.." && pwd) || exit 2
# shellcheck source=tools/leg-hook-lib.sh
. "$here/leg-hook-lib.sh" || exit 2

# Accept only a foreground `prepush` option prefix (mirroring `tools/test-run.sh`'s prepush
# parser). `--list`, `--start`, missing option values, and unknown/refused options cannot produce
# a foreground record and are excluded before querying `paths run last`.
prepush_is_foreground() {
  local seen_since=0
  prepush_skip_reason=
  while [ $# -gt 0 ]; do
    case $1 in
      --since)
        [ $# -ge 2 ] && [ -n "$2" ] || { prepush_skip_reason="missing value for $1"; return 1; }
        seen_since=1
        shift 2 ;;
      --since=*)
        [ -n "${1#*=}" ] || { prepush_skip_reason="missing value for --since"; return 1; }
        seen_since=1
        shift ;;
      --cap | --test-cap | --expect-backend)
        [ $# -ge 2 ] || { prepush_skip_reason="missing value for $1"; return 1; }
        shift 2 ;;
      --cap=* | --test-cap=* | --expect-backend=* | --referenced-only | --referenced-only=*)
        shift ;;
      --list | --list=*)
        prepush_skip_reason="prepush --list runs no batch"
        return 1 ;;
      --start | --start=*)
        prepush_skip_reason="prepush --start detaches rather than running a foreground batch"
        return 1 ;;
      -*)
        prepush_skip_reason="unrecognized prepush option $1"
        return 1 ;;
      *) break ;;
    esac
  done
  [ "$seen_since" = 1 ] || { prepush_skip_reason="prepush without --since runs no batch"; return 1; }
  [ $# -eq 0 ] || [ "$1" = build ] || { prepush_skip_reason="prepush takes build, not $1"; return 1; }
  return 0
}

if ! leg_parse_runner ${1+"$@"}; then
  echo "$me: the runner is not tools/test-run.sh, so no record is queried: $leg_all"
  exit 0
fi
case $leg_verb in
  run | fresh) ;;
  prepush)
    if ! prepush_is_foreground ${leg_rest[@]+"${leg_rest[@]}"}; then
      echo "$me: $prepush_skip_reason: nothing queried"
      exit 0
    fi ;;
  *) echo "$me: only run, foreground prepush or fresh leaves one foreground record, not tools/test-run.sh ${leg_verb:-<none>}: nothing reported"; exit 0 ;;
esac

cd "$root" || exit 2
if ! leg_query_last_record; then
  echo "$me: no run record in this worktree: $leg_query_err"
  exit 1
fi
record=$leg_record
head_now=$(git rev-parse --verify -q 'HEAD^{commit}') || { echo "$me: cannot read the worktree's HEAD"; exit 1; }
rec_head=$(cat "$record/head" 2>/dev/null) || rec_head=
echo "$me: record $record; head ${rec_head:-unrecorded} (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)"
if [ "$rec_head" != "$head_now" ]; then
  exit 1
fi
log=$record/log
[ -r "$log" ] || { echo "$me: cannot read $log"; exit 1; }
grep -E 'FAIL:|: false' "$log"
