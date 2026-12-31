#!/usr/bin/env bash
# Run the harness of tools/affected-tests.sh (`tools/test-run.sh affected`),
# which is several members (gh-ocannl-2994): each
# tools/test-affected-tests-NAME.sh that tools/test-harnesses.sh lists, one
# after another by default. --jobs N runs up to N members at once.
#
#   tools/test-affected-tests.sh                    # every member
#   tools/test-affected-tests.sh --only '^explain$' # the members holding a leg whose name matches
#   tools/test-affected-tests.sh --self-check       # every member, each control given a no-op
#   tools/test-affected-tests.sh --self-check --jobs 4
#   tools/test-affected-tests.sh --check-anchors    # whether each control's quoted text occurs once, in seconds
#   tools/test-affected-tests.sh --members          # list the members, and run nothing
#   tools/test-affected-tests.sh --list-legs        # every member's legs
#
# No Dune alias: the fixture owns its build, and a dune nested in `dune
# runtest` is a poor bargain (its own lock, the outer run's DUNE_*). Put
# --self-check before the other member options, which are forwarded in order.
# tools/test-test-run.sh owns member selection, dispatch and exit statuses,
# and runs the family its caller is named for.
#
# Under --self-check a run that checked no control fails. A member judges that
# itself, except under --only, where the selected legs may lie in several
# members and only one of them hold a control: each then reports its count here.
# The collector appends only to the private regular file created below. In a
# parallel run it receives counts after all selected members have ended.
set -u
# As the members set it, so that a selector's ranges match the same names here.
export LC_ALL=C
if [ "${1:-}" = --check-anchors ]; then
  shift
  exec perl "$(dirname -- "$0")/affected-control-anchors.pl" --check "$@"
fi
OCANNL_TOOL_AFFECTED_CONTROLS=$(mktemp "${TMPDIR:-/tmp}/affected-controls.XXXXXX") || exit 2
export OCANNL_TOOL_AFFECTED_CONTROLS
family_collect_controls() {
  cat "$1" >>"$OCANNL_TOOL_AFFECTED_CONTROLS"
}
family_finish() {
  local rc=$1 count checked=
  while read -r count; do checked=$((${checked:-0} + count)); done <"$OCANNL_TOOL_AFFECTED_CONTROLS"
  rm -f -- "$OCANNL_TOOL_AFFECTED_CONTROLS"
  if [ "$rc" = 0 ] && [ "$checked" = 0 ]; then
    echo "${0##*/}: --self-check: no selected leg holds a mutant control: nothing was checked" >&2
    rc=1
  fi
  exit "$rc"
}
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'family_finish "$?"' EXIT
. "$(dirname -- "$0")/test-test-run.sh"
