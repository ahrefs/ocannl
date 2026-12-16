#!/usr/bin/env bash
# Shared argument parser and record lookup for `.github/fleet-leg` hooks
# (`tools/leg-run-report.sh`, `tools/leg-slot-plan.sh`, `tools/leg-fail-lines.sh`).
# Sourced, never executed.
#
# Recognised runner forms (fail-closed allowlist):
#   - optional leading `env NAME=VALUE...` where each assignment matches
#     `^[A-Za-z_][A-Za-z0-9_]*=` (no `env` options such as `-u` or `-i`);
#   - followed by `tools/test-run.sh` or `./tools/test-run.sh`, a verb, and its arguments.

# leg_parse_runner ARGV...:
#   Sets `leg_all`, `leg_assigns` (array), `leg_runner`, `leg_verb`, `leg_rest` (array).
#   Returns 0 iff `leg_runner` is `tools/test-run.sh` or `./tools/test-run.sh`.
leg_parse_runner() {
  leg_all="$*"
  leg_assigns=()
  leg_runner=
  leg_verb=
  leg_rest=()
  if [ "${1:-}" = env ]; then
    shift
    while [ $# -gt 0 ] && [[ $1 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do
      leg_assigns+=("$1")
      shift
    done
  fi
  leg_runner=${1:-}
  leg_verb=${2:-}
  if [ $# -ge 2 ]; then
    shift 2
    if [ $# -gt 0 ]; then
      leg_rest=("$@")
    fi
  fi
  case $leg_runner in
    tools/test-run.sh | ./tools/test-run.sh) return 0 ;;
    *) return 1 ;;
  esac
}

# leg_query_last_record:
#   Queries `"$here/test-run.sh" paths run last` from `$root` with `${leg_assigns[@]}`.
#   Captures stdout (the record path) and stderr separately so stderr diagnostics on a
#   successful query (e.g. `SHELLOPTS=xtrace` or config warnings) never corrupt the path.
#   Writes its temporary stderr file under `${TMPDIR:-/tmp}`, outside the worktree, and removes
#   it before returning. Sets `leg_record` on return 0, or `leg_query_err` on return 1.
leg_query_last_record() {
  local err_file rc=0 raw_err runner_bin="$here/test-run.sh"
  leg_record=
  leg_query_err=
  err_file=$(mktemp "${TMPDIR:-/tmp}/ocannl-leg-query.XXXXXX") || {
    leg_query_err="cannot create scratch file for runner stderr"
    return 1
  }
  leg_record=$(cd "$root" && env ${leg_assigns[@]+"${leg_assigns[@]}"} "$runner_bin" paths run last 2>"$err_file") || rc=$?
  raw_err=$(cat "$err_file" 2>/dev/null) || raw_err=
  rm -f "$err_file"
  if [ "$rc" -ne 0 ]; then
    leg_query_err=${raw_err:-$leg_record}
    leg_record=
    return 1
  fi
  if [ -z "$leg_record" ] || [[ $leg_record = *$'\n'* ]]; then
    leg_query_err="unexpected paths run last stdout: ${leg_record:-<empty>}"
    leg_record=
    return 1
  fi
  return 0
}
