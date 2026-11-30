#!/usr/bin/env bash
# Shared atomic `--summary` staging/publication helpers, sourced by
# tools/aggregate-skips.sh and tools/aggregate-bypasses.sh (gh-ocannl-2553).
# The caller owns `summary_path` and provides `die`. Sourcing does no I/O.

summary_stage=

summary_cleanup() {
  [ -z "$summary_stage" ] || rm -f "$summary_stage"
}

begin_summary_stage() {
  local dir base
  [ ! -d "$summary_path" ] || die "cannot write summary $summary_path: is a directory"
  dir=$(dirname "$summary_path")
  base=$(basename "$summary_path")
  [ -d "$dir" ] || die "cannot stage summary $summary_path"
  summary_stage=$(mktemp "$dir/.${base}.stage.XXXXXX") ||
    die "cannot stage summary $summary_path"
}

commit_summary_stage() {
  mv -f "$summary_stage" "$summary_path" || die "cannot write summary $summary_path"
  summary_stage=
}
