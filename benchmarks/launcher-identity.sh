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
# A driver that relays its signals to the child sets `bench_launch=driver_relay` (driver-log.sh)
# after sourcing this file: the shell stays the launcher, and the child is the pid it signals.

bench_launch=

bench_launcher_identity() {
  local pid=${BASHPID:-$$} line
  local stat_path=${1:-/proc/$pid/stat}
  local -a fields=()
  bench_launcher_id=
  [ -r "$stat_path" ] || return 1
  { read -r line <"$stat_path"; } 2>/dev/null || return 1
  line=${line##*) }
  IFS=' ' read -r -a fields <<<"$line"
  case ${fields[19]:-} in '' | *[!0-9]*) return 1 ;; esac
  bench_launcher_id="$pid:${fields[19]}"
}

run_with_launcher_identity() {
  local bench_launcher_id= os_name=
  if bench_launcher_identity; then
    $bench_launch env -u BENCH_LAUNCHER_FD "BENCH_LAUNCHER_ID=$bench_launcher_id" "$@"
  elif os_name=$(uname -s 2>/dev/null) && [ -n "$os_name" ] && [ "$os_name" != Linux ]; then
    $bench_launch env -u BENCH_LAUNCHER_FD -u BENCH_LAUNCHER_ID "$@"
  else
    printf '%s\n' \
      "launcher-identity: failed to read launcher identity from /proc/${BASHPID:-$$}/stat (uname -s: ${os_name:-unknown}); refusing to launch without handoff" >&2
    return 1
  fi
}
