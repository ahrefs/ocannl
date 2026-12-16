#!/usr/bin/env bash
# Fleet slot-plan hook: `slot-plan` in .github/fleet-leg (contract: ludics' fleetworker leg.py,
# THE SLOT PLAN). For a correctness leg declaring neither `--cpu` nor `--gpu`, the leg runs
# `<this> <runner argv...>` in the clean worktree under a `--cpu` slot and takes `--cpu` for the
# leg's runs only when this script exits 0 with `cpu` as its last nonblank stdout line.
#
# Boundary, fail-closed: only `tools/test-run.sh run ...` or `./tools/test-run.sh run ...` after
# an optional leading `env NAME=VALUE...` (matching `^[A-Za-z_][A-Za-z0-9_]*=`, no `env` options)
# is planned. Its `env` assignments are kept when running `tools/test-run.sh plan` over the
# remaining arguments so `OCANNL_BACKEND`, `OCANNL_TOOL_TEST_RUNS`, etc. reach the planner.
# Prints `cpu` last (exit 0) ONLY when `tools/test-run.sh plan` exits 0 and its stdout contains
# `slot: --cpu` as its sole `^slot: ` line. Every other outcome -- another runner, another verb
# (including `prepush`, `start`, `fresh`, `bisect`, `repeat`), an `env` option, `slot: --gpu`,
# `slot: none ...`, multiple `slot:` lines, or any nonzero `plan` exit -- prints `gpu` last
# (exit 0). Writes nothing to the worktree (the leg refuses a worktree that is not clean after
# the plan).
#
# Exit status: 0 with `cpu` or `gpu` as the final stdout line; 2 if the checkout cannot be
# resolved (which the leg also treats fail-closed as GPU).
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=leg-slot-plan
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
  *)
    echo "$me: runner is not tools/test-run.sh run ($all); using gpu"
    echo gpu
    exit 0 ;;
esac
if [ "$verb" != run ]; then
  echo "$me: only tools/test-run.sh run is planned, not tools/test-run.sh ${verb:-<none>}; using gpu"
  echo gpu
  exit 0
fi
shift 2

cd "$root" || exit 2
plan_rc=0
plan_out=$(env ${assigns[@]+"${assigns[@]}"} "$here/test-run.sh" plan ${1+"$@"}) || plan_rc=$?
if [ "$plan_rc" -ne 0 ]; then
  echo "$me: tools/test-run.sh plan failed (exit $plan_rc); using gpu"
  echo gpu
  exit 0
fi
slot_lines=$(printf '%s\n' "$plan_out" | grep '^slot: ') || slot_lines=
if [ "$slot_lines" = 'slot: --cpu' ]; then
  echo "$me: plan says slot: --cpu"
  echo cpu
  exit 0
fi
echo "$me: plan says ${slot_lines:-no slot line}; using gpu"
echo gpu
exit 0
