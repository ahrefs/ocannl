#!/usr/bin/env bash
# Capture this shell's stable Linux launcher identity (<pid>:<starttime>) for benchmark drivers
# (`benchmarks/cell_group.py`). Sourced by shell drivers that invoke `cells.py` / `bin_cells.py`.
#
#   . "$(dirname -- "$0")/launcher-identity.sh"
#   run_with_launcher_identity python3 "$HERE/cells.py" ...
#
# Passes `BENCH_LAUNCHER_ID=<pid>:<starttime>` (and clears any inherited `BENCH_LAUNCHER_FD`)
# only to the direct child command so an early shell death cannot be misread as an adoptive parent.
# On non-Linux hosts without `/proc/<pid>/stat`, runs the command with both handoff vars unset.

bench_launcher_identity() {
  local pid=${BASHPID:-$$} line
  local -a fields=()
  bench_launcher_id=
  [ -r "/proc/$pid/stat" ] || return 1
  { read -r line <"/proc/$pid/stat"; } 2>/dev/null || return 1
  line=${line##*) }
  IFS=' ' read -r -a fields <<<"$line"
  case ${fields[19]:-} in '' | *[!0-9]*) return 1 ;; esac
  bench_launcher_id="$pid:${fields[19]}"
}

run_with_launcher_identity() {
  local bench_launcher_id=
  if bench_launcher_identity; then
    env -u BENCH_LAUNCHER_FD "BENCH_LAUNCHER_ID=$bench_launcher_id" "$@"
  else
    env -u BENCH_LAUNCHER_FD -u BENCH_LAUNCHER_ID "$@"
  fi
}
