#!/usr/bin/env bash
# Run dune with benign mingw linker noise filtered out of stderr.
#
# On Windows, every link step floods stderr with binutils warnings triggered by
# MSVC-produced import libraries (e.g. the ROCm/CUDA ones):
#
#   Warning: corrupt .drectve at end of def file
#   Warning: .drectve `...' unrecognized
#
# They are harmless but bury real errors. This wrapper drops exactly those
# lines, passes everything else through unchanged (stdout untouched), and
# preserves dune's exit status.
#
# Usage: tools/dune-quiet.sh <any dune arguments>
#   e.g. tools/dune-quiet.sh build --root . @check

command -v dune >/dev/null 2>&1 || . "$(dirname "$0")/opam-env.sh"
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies, after the opam
# environment above, whose updates could set one.
# shellcheck source=credential-env.sh
. "$(dirname "$0")/credential-env.sh" || exit 2
eval "$(credential_env_scrub_text)" || {
  echo "dune-quiet.sh: cannot remove credential variables:$credential_env_left" >&2
  exit 2
}

# Dune's stdout goes around the filter on a descriptor that is free: one this script inherited may
# hold a fleet slot's lock, which has to reach dune. Bash 3.2 has no {fd}>&1 to choose it.
out=3
while { : >&"$out"; } 2>/dev/null; do out=$((out + 1)); done
eval "exec $out>&1"
# Prepush reads scan diagnostics while Dune still holds the run open.
eval "exec dune \"\$@\" 2>&1 1>&$out $out>&-" \
  | grep --line-buffered -vE 'Warning: (corrupt \.drectve at end of def file|\.drectve .* unrecognized)' >&2
exit "${PIPESTATUS[0]}"
