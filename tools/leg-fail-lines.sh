#!/usr/bin/env bash
# Fleet fail-lines hook: `fail-lines` in .github/fleet-leg (contract: ludics' fleetworker leg.py,
# THE FAILING LINES). After a run that started and exited nonzero (main or control), the leg runs
# `tools/leg-fail-lines.sh "$@"` in the worktree (bounded to the first 16384 bytes and 100 lines)
# so the failing claims appear in the leg's local log.
#
# Boundary, fail-closed: only `tools/test-run.sh` or `./tools/test-run.sh` with verb `run`,
# `prepush`, or `fresh` (the foreground verbs that publish a single run record with `head` and
# `log`), after an optional leading `env NAME=VALUE...` (matching `^[A-Za-z_][A-Za-z0-9_]*=`, no
# `env` options), is queried. The `env` assignments are kept when asking `paths run last` so a
# private `OCANNL_TOOL_TEST_RUNS` is read where the run wrote it. Any other runner, `env` option,
# or verb reports nothing (exit 0) and never calls the runner.
#
# Because `fail-lines` receives NO `FLEET_LEG_RUN_RECORD`, it cannot bind the record to this leg
# invocation: it prints the record's path and recorded head FIRST, and prints NOTHING MORE
# (exiting 1) when the recorded head does not equal the worktree's current `HEAD`. When the head
# matches `HEAD`, it prints the `FAIL:` and `: false` lines of `$record/log`. Reads the record
# only and writes nothing.
#
# Exit status: 0 failing lines found (or nothing to query for that runner); 1 no record, wrong
# head, unreadable log, or no matching failing lines; 2 the checkout cannot be resolved. The leg
# reports this status beside its own and never takes it as the leg's.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=leg-fail-lines
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH= cd -- "$here/.." && pwd) || exit 2

all="$*" assigns=()
if [ "${1:-}" = env ]; then
  shift
  while [ $# -gt 0 ] && [[ $1 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do assigns+=("$1"); shift; done
fi
runner=${1:-} verb=${2:-}
case $runner in
  tools/test-run.sh | ./tools/test-run.sh) ;;
  *) echo "$me: the runner is not tools/test-run.sh, so no record is queried: $all"; exit 0 ;;
esac
case $verb in
  run | prepush | fresh) ;;
  *) echo "$me: only run, prepush or fresh leaves one foreground record, not tools/test-run.sh ${verb:-<none>}: nothing reported"; exit 0 ;;
esac

cd "$root" || exit 2
record=$(env ${assigns[@]+"${assigns[@]}"} "$here/test-run.sh" paths run last 2>&1) || {
  echo "$me: no run record in this worktree: $record"; exit 1; }
head_now=$(git rev-parse --verify -q 'HEAD^{commit}') || { echo "$me: cannot read the worktree's HEAD"; exit 1; }
rec_head=$(cat "$record/head" 2>/dev/null) || rec_head=
echo "$me: record $record; head ${rec_head:-unrecorded} (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)"
if [ "$rec_head" != "$head_now" ]; then
  exit 1
fi
log=$record/log
[ -r "$log" ] || { echo "$me: cannot read $log"; exit 1; }
grep -E 'FAIL:|: false' "$log"
