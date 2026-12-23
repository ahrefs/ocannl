#!/usr/bin/env bash
# Run the harness of tools/affected-tests.sh (`tools/test-run.sh affected`),
# which is several members (gh-ocannl-2994): each
# tools/test-affected-tests-NAME.sh that tools/test-harnesses.sh lists, one
# after another.
#
#   tools/test-affected-tests.sh                    # every member
#   tools/test-affected-tests.sh --only '^explain$' # the members holding a leg whose name matches
#   tools/test-affected-tests.sh --self-check       # every member, each control given a no-op
#   tools/test-affected-tests.sh --members          # list the members, and run nothing
#   tools/test-affected-tests.sh --list-legs        # every member's legs
#
# No Dune alias: the fixture owns its build, and a dune nested in `dune
# runtest` is a poor bargain (its own lock, the outer run's DUNE_*). Every
# other word goes to each member; --self-check goes first, as a member reads
# it. tools/test-test-run.sh owns the member selection and the exit statuses,
# and runs the family its caller is named for. `tools/test-harnesses.sh
# --promotion --jobs N` runs the members beside one another.
#
# Under --self-check a run that checked no control fails. A member judges that
# itself, except under --only, where the selected legs may lie in several
# members and only one of them hold a control: each then reports its count here.
set -u
# As the members set it, so that a selector's ranges match the same names here.
export LC_ALL=C
OCANNL_TOOL_AFFECTED_CONTROLS=$(mktemp "${TMPDIR:-/tmp}/affected-controls.XXXXXX") || exit 2
export OCANNL_TOOL_AFFECTED_CONTROLS
affected_controls() {
  local rc=$? count checked=
  while read -r count; do checked=$((${checked:-0} + count)); done <"$OCANNL_TOOL_AFFECTED_CONTROLS"
  rm -f -- "$OCANNL_TOOL_AFFECTED_CONTROLS"
  if [ "$rc" = 0 ] && [ "$checked" = 0 ]; then
    echo "${0##*/}: --self-check: no selected leg holds a mutant control: nothing was checked" >&2
    rc=1
  fi
  exit "$rc"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap affected_controls EXIT
. "$(dirname -- "$0")/test-test-run.sh"
