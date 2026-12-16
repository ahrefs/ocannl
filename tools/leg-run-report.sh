#!/usr/bin/env bash
# Fleet run-report hook: `run-report` in .github/fleet-leg (contract: ludics' fleetworker leg.py,
# THE RUN REPORT). After each run that started, the leg runs `<this> <runner argv...>` in its
# worktree and copies the last 200 lines of what this prints next to its verdict. A test's
# `(not part of the golden)` stderr -- the backend a uniform golden cannot name (gh-ocannl-622), a
# float a golden must not carry -- stays in the far-side record's log, which was read over ssh
# before this hook (staging#2731).
#
# Boundary, fail-closed: it reports one run, the leg's main run, and only when the runner is
# `tools/test-run.sh run` or `tools/test-run.sh prepush` (whose foreground batch is a `run`),
# spelled `tools/test-run.sh` or `./tools/test-run.sh`, after an optional `env NAME=VALUE...`,
# whose assignments it keeps when it asks that runner for `paths run last` (so a private
# `OCANNL_TOOL_TEST_RUNS` is read where the run wrote it). The record that names is reported only
# when it is bound by identity to this leg:
#   - the leg sets `FLEET_LEG_RUN_RECORD` to this invocation's run-file path for both the main
#     runner and the main run's report (lukstafi/ludics#1768), and leaves it unset for control runs
#     and older callers; when `FLEET_LEG_RUN_RECORD` is unset or empty, this hook withholds the log
#     without calling the runner;
#   - `run` (and foreground `prepush`) writes that path into `$record/fleet-leg-run-record`, and
#     this hook compares the stored string byte-for-byte against `$FLEET_LEG_RUN_RECORD` without
#     requiring the run file on disk (the `owed-record` hook runs first and may have removed it);
#   - `$record/head` must match the worktree's current `HEAD`.
# A record that fails this (an earlier or SIGKILLed leg's at the same SHA, a run outside any leg,
# a detached `prepush --start`'s, or none at all because the runner stopped before making one, as
# `prepush --list` does) gets one line and none of its log. Any other runner -- a script shipped
# with `--file`, an `env` option before the runner, `fresh`, `bisect`, `repeat`, `start` -- gets
# one line saying nothing is reported: it leaves no one main-run record bound to the leg. From a
# bound record it prints a header (the record, its head, its command, its exit status), its log's
# `(not part of the golden)` lines up to 140 (a cut is said, with the record's log as the place to
# read the rest), then the log's last 40 lines. It reads the record and writes nothing.
#
# Exit status: 0 reported, or nothing to report for that runner; 1 no `FLEET_LEG_RUN_RECORD`, no
# record, or one not bound to this leg at this HEAD; 2 the hook cannot find its own checkout. The
# leg says this status beside its own and never takes it as the leg's.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=leg-run-report
max_lines=140 tail_lines=40
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH= cd -- "$here/.." && pwd) || exit 2
leg_identity=${FLEET_LEG_RUN_RECORD:-}

all="$*" assigns=()
if [ "${1:-}" = env ]; then
  shift
  while [ $# -gt 0 ] && [[ $1 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do assigns+=("$1"); shift; done
fi
runner=${1:-} verb=${2:-}
case $runner in
  tools/test-run.sh | ./tools/test-run.sh) ;;
  *) echo "$me: the runner is not tools/test-run.sh, so no record of this run is reported: $all"; exit 0 ;;
esac
case $verb in
  run | prepush) ;;
  *) echo "$me: only a run or prepush main run leaves one record bound to the leg, not tools/test-run.sh $verb: nothing reported"; exit 0 ;;
esac
if [ -z "$leg_identity" ]; then
  echo "$me: FLEET_LEG_RUN_RECORD is unset or empty (a control run, an older caller, or outside a leg): cannot bind a record to this leg, nothing reported"
  exit 1
fi

cd "$root" || exit 2
record=$(env ${assigns[@]+"${assigns[@]}"} "$here/test-run.sh" paths run last 2>&1) || {
  echo "$me: no run record in this worktree: $record"; exit 1; }
head_now=$(git rev-parse --verify -q 'HEAD^{commit}') || { echo "$me: cannot read the worktree's HEAD"; exit 1; }
rec_head=$(cat "$record/head" 2>/dev/null) || rec_head=
leg_file=$(cat "$record/fleet-leg-run-record" 2>/dev/null) || leg_file=
unbound=
if [ "$rec_head" != "$head_now" ]; then
  unbound="ran at ${rec_head:-an unrecorded head}, not at HEAD $head_now"
elif [ -z "$leg_file" ]; then
  unbound="was made by no leg's main run"
elif ! cmp -s "$record/fleet-leg-run-record" <(printf '%s\n' "$leg_identity"); then
  unbound="belongs to another leg ($leg_file, not $leg_identity)"
fi
if [ -n "$unbound" ]; then
  echo "$me: the last record, $record, $unbound: not this run's, nothing reported"
  exit 1
fi
log=$record/log
echo "$me: record $record"
echo "$me: head $rec_head; command: $(cat "$record/cmd" 2>/dev/null || echo '(none recorded)'); exit $(cat "$record/exit" 2>/dev/null || echo '(none recorded)')"
n=$(grep -cF '(not part of the golden)' "$log" 2>/dev/null) || n=0
echo "$me: $n line(s) of the log are (not part of the golden):"
grep -F '(not part of the golden)' "$log" 2>/dev/null | head -n "$max_lines"
[ "$n" -le "$max_lines" ] || echo "$me: ... $((n - max_lines)) more, in $log"
echo "$me: the log's last $tail_lines line(s):"
tail -n "$tail_lines" "$log" 2>/dev/null
exit 0
