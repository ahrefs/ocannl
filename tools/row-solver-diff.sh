#!/usr/bin/env bash
# Compare the row solver over the fixed populations in row_solver_probe.ml.
# See --help and row_solver_diff.py for the table, output and recovery contracts.
set -u
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null || :
# As in draw-pins-diff.sh, keep credentials out of Dune traces.
. "$here/credential-env.sh" || exit 2
eval "$(credential_env_scrub_text)" || exit 2
exec python3 -B "$here/row_solver_diff.py" "$@"
