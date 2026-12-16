#!/usr/bin/env bash
# Fleet fail-lines hook: `fail-lines` in .github/fleet-leg (contract: ludics' fleetworker leg.py,
# THE FAILING LINES; scope decision: ahrefs/ocannl#1947#issuecomment-7768893518). After a run
# that started and exited nonzero (main or control), the leg runs `tools/leg-fail-lines.sh "$@"`
# in the worktree (bounded to the first 16384 bytes and 100 lines) so the failing claims appear
# in the leg's local log.
#
# Boundary, fail-closed: this hook serves `tools/test-run.sh run` (spelled `tools/test-run.sh` or
# `./tools/test-run.sh`, after an optional leading `env NAME=VALUE...` matching
# `^[A-Za-z_][A-Za-z0-9_]*=`, no `env` options) ONLY, and parses no option or value of the
# runner. Any other runner, `env` option, or verb (`prepush` in all its forms, `fresh`, `bisect`,
# `repeat`, `start`, `plan`) prints one line saying only `run` legs are reported (exit 0) and
# makes no record query. The `env` assignments are kept when asking `paths run last` so a private
# `OCANNL_TOOL_TEST_RUNS` is read where the run wrote it; stdout and stderr of that query are
# captured separately so stderr diagnostics never corrupt the record path.
#
# What this hook deliberately does NOT cover: because `fail-lines` receives NO
# `FLEET_LEG_RUN_RECORD`, it cannot bind a record to this leg invocation or predict runner
# refusals. A `run` that is refused before it publishes a record (a malformed option, a missing
# targets file, a held lock) leaves `paths run last` pointing at the previous record of the same
# commit. The first line printed here -- naming the record, its head, and that the record is
# unbound -- is how the reader knows. When `$record/head` does not equal the worktree's `HEAD`,
# nothing after that first line is printed (exit 1). Otherwise it prints the `FAIL:` and `: false`
# lines of `$record/log`. Reads the record only and writes nothing to the worktree.
#
# Exit status: 0 failing lines found (or non-`run` runner); 1 no record, wrong head, unreadable
# log, or no matching failing lines; 2 the checkout cannot be resolved. The leg reports this
# status beside its own and never takes it as the leg's.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=leg-fail-lines
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH='' cd -- "$here/.." && pwd) || exit 2
# shellcheck source=tools/leg-hook-lib.sh
. "$here/leg-hook-lib.sh" || exit 2

if ! leg_parse_runner ${1+"$@"}; then
  echo "$me: only tools/test-run.sh run legs are reported, not: $leg_all"
  exit 0
fi
if [ "$leg_verb" != run ]; then
  echo "$me: only tools/test-run.sh run legs are reported, not tools/test-run.sh ${leg_verb:-<none>}: nothing queried"
  exit 0
fi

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
