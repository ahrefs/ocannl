#!/usr/bin/env bash
# Fleet slot-plan hook: `slot-plan` in .github/fleet-leg (contract: ludics' fleetworker leg.py,
# THE SLOT PLAN). For a correctness leg declaring neither `--cpu` nor `--gpu`, the leg runs
# `<this> <runner argv...>` in the clean worktree under a `--cpu` slot and takes `--cpu` for the
# leg's runs only when this script exits 0 with `cpu` as its last nonblank stdout line.
#
# Boundary, fail-closed: plan only `tools/test-run.sh` (also with `./`) with verb `run`
# or `fresh` after optional leading `env NAME=VALUE...` (matching `^[A-Za-z_][A-Za-z0-9_]*=`,
# no `env` options). Preserve the assignments and pass `run` arguments through unchanged.
# For `fresh`, take leading `--cap`, `--test-cap`, `--expect-backend`, and `--targets-file`
# options with nonempty values (two words or `=`). Then take only `-j N`, `-jN`, and per-test
# aliases `@DIR/runtest-NAME`, `@DIR/slow-NAME`, `@DIR/train-NAME` (also with `@@`).
# Require an alias or a targets file. Pass the options unchanged to `plan` before `build`,
# then the aliases and any width. The planner reads targets files and resolves their aliases.
# At launch, `fresh` enforces per-test alias syntax in targets files and alias uniqueness
# across the batch. Other argument forms fall back to `gpu` without calling the planner.
# Read only stdout. A successful plan must have one `slot: --cpu` line and no other
# `slot: ` lines. For `fresh`, also reject any other `slot:` line, the line prefixes reporting
# unmerged, alias, marker, or backend refusals, and disabled-alias reports. Other planner
# output is informational. Writes nothing to the worktree.
#
# Exit status: 0 with `cpu` or `gpu` as the final stdout line; 2 if the checkout cannot be
# resolved (which the leg also treats fail-closed as GPU).
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=leg-slot-plan
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd) || exit 2
root=$(CDPATH='' cd -- "$here/.." && pwd) || exit 2
# shellcheck source=tools/leg-hook-lib.sh
. "$here/leg-hook-lib.sh" || exit 2

fresh_plan_args() {
  # Keep this inline alias grammar in step with per_test_alias_re in tools/test-run.sh.
  # The execution flags fresh_argv supplies do not affect the backend question.
  local alias_re='^@@?[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*/(runtest|slow|train)-[A-Za-z0-9_][A-Za-z0-9_.-]*$'
  local arg jobs= has_targets=
  local -a aliases=()
  plan_args=()
  while [ $# -gt 0 ]; do
    case ${1%%=*} in
      --cap | --test-cap | --expect-backend | --targets-file)
        [ "${1%%=*}" != --targets-file ] || has_targets=1
        case $1 in
          *=*) [ -n "${1#*=}" ] || return 1; plan_args+=("$1"); shift ;;
          *) [ -n "${2:-}" ] || return 1; plan_args+=("$1" "$2"); shift 2 ;;
        esac ;;
      *) break ;;
    esac
  done
  while [ $# -gt 0 ]; do
    arg=$1
    shift
    case $arg in
      -j)
        [[ ${1:-} =~ ^[1-9][0-9]*$ ]] || return 1
        jobs=$1
        shift ;;
      -j*)
        jobs=${arg#-j}
        [[ $jobs =~ ^[1-9][0-9]*$ ]] || return 1 ;;
      @*) [[ $arg =~ $alias_re ]] || return 1; aliases+=("$arg") ;;
      *) return 1 ;;
    esac
  done
  [ -n "$has_targets${aliases[0]:-}" ] || return 1
  plan_args+=(build ${aliases[@]+"${aliases[@]}"})
  [ -z "$jobs" ] || plan_args+=(-j "$jobs")
}

if ! leg_parse_runner ${1+"$@"}; then
  echo "$me: runner is not tools/test-run.sh ($leg_all); using gpu"
  echo gpu
  exit 0
fi
slot_prefix='^slot: '
case $leg_verb in
  run) plan_args=(${leg_rest[@]+"${leg_rest[@]}"}) ;;
  fresh)
    if ! fresh_plan_args ${leg_rest[@]+"${leg_rest[@]}"}; then
      echo "$me: unsupported tools/test-run.sh fresh arguments; using gpu"
      echo gpu
      exit 0
    fi
    slot_prefix='^slot:' ;;
  *)
    echo "$me: only tools/test-run.sh run and fresh are planned; using gpu"
    echo gpu
    exit 0 ;;
esac

cd "$root" || exit 2
plan_rc=0
plan_out=$(env ${leg_assigns[@]+"${leg_assigns[@]}"} "$here/test-run.sh" plan ${plan_args[@]+"${plan_args[@]}"}) || plan_rc=$?
if [ "$plan_rc" -ne 0 ]; then
  echo "$me: tools/test-run.sh plan failed (exit $plan_rc); using gpu"
  echo gpu
  exit 0
fi
if [ "$leg_verb" = fresh ] && grep -Eq '^((unmerged|aliases|markers|expect-backend): run would refuse |disabled aliases skipped: |  disabled alias skipped: )' <<<"$plan_out"; then
  echo "$me: plan reports a refusal or disabled aliases; using gpu"
  echo gpu
  exit 0
fi
slot_lines=$(printf '%s\n' "$plan_out" | grep "$slot_prefix") || slot_lines=
if [ "$slot_lines" = 'slot: --cpu' ]; then
  echo "$me: plan says slot: --cpu"
  echo cpu
  exit 0
fi
echo "$me: plan says ${slot_lines:-no slot line}; using gpu"
echo gpu
exit 0
