#!/usr/bin/env bash
# Run the merge-build-check harness family in manifest order, serially by
# default. --jobs N runs up to N members at once.
#
#   tools/test-merge-build-check.sh                 # all members
#   tools/test-merge-build-check.sh --only '#scope' # members holding matching legs
#   tools/test-merge-build-check.sh --list-legs     # every member's legs
#   tools/test-merge-build-check.sh --members       # list members without running them
#
# --keep preserves each selected member's fixture. tools/test-harnesses.sh
# --shell --jobs N runs members concurrently. The shared dispatcher takes
# membership from the manifest and carries each member's exit status.
set -u
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
. "$(dirname -- "$0")/test-test-run.sh"
