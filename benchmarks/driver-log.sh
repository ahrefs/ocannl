#!/usr/bin/env bash
# The log of a benchmark driver that is complete when the driver returns (gh-ocannl-3169). Sourced,
# by a driver run by /bin/bash (macOS's 3.2 included), under `set -e` or not:
#
#   . "$root/benchmarks/driver-log.sh"
#   driver_log "$out/driver.log"      # everything printed from here on goes to that file
#   driver_relay dune build ...       # each command that can run for long
#
# A driver with signal and EXIT traps of its own calls driver_redirect in place of driver_log, and
# replays the log to descriptor $driver_stdout itself.
#
# The file is written synchronously, and replayed to the caller's stdout when the driver exits:
# everything printed after driver_log, while what came before went to the caller directly. An
# asynchronous `tee` can still be writing when the caller reads the log, and a signal sent to the
# driver's group kills it with the last lines unwritten. Follow a live run with `tail -f`.
#
# HUP, INT and TERM (unless ignored on entry, as under nohup) end the driver with 128+N, after the
# command it was running has ended: driver_relay's is sent a TERM, any other is waited for. What
# that command prints as it stops is so in the log too.
#
# Not covered: a SIGKILL of the driver, which leaves the log at its last write and replays nothing,
# and a process that outlives the command that started it.
. "$(dirname -- "${BASH_SOURCE[0]}")/../scripts/process-group.sh"

driver_child=
driver_stopped=

driver_redirect() { # LOG, absolute: the driver changes directory
  driver_log_file=$1
  # The caller's stdout is kept on a descriptor that is free: one the driver inherited may hold a
  # fleet slot's lock, which has to reach the cells. Bash 3.2 has no {fd}>&1 to choose it.
  driver_stdout=3
  while { : >&"$driver_stdout"; } 2>/dev/null; do driver_stdout=$((driver_stdout + 1)); done
  eval "exec $driver_stdout>&1"
  exec >>"$driver_log_file" 2>&1 || exit 2
}

driver_log() { # LOG, as driver_redirect's
  driver_redirect "$1"
  # Before the EXIT trap, so that a subshell keeps each signal's default (gh-ocannl-2332).
  trap 'driver_stop 129' HUP
  trap 'driver_stop 130' INT
  trap 'driver_stop 143' TERM
  # A caller that stopped reading must not become the driver's exit status.
  trap 'cat "$driver_log_file" >&"$driver_stdout" || :' EXIT
}

driver_stop() { # STATUS
  driver_stopped=${driver_stopped:-$1}
  case $driver_child in
    '') driver_exit ;;
    starting) ;; # driver_relay sends the TERM once it has the pid
    *) kill -TERM "$driver_child" 2>/dev/null || : ;;
  esac
}

driver_exit() {
  # By name: the command that was interrupted may have had stdout redirected.
  echo "$(basename -- "$0"): interrupted (exit $driver_stopped)" >>"$driver_log_file"
  exit "$driver_stopped"
}

# [driver_relay COMMAND...]: COMMAND's own exit status, or the driver's end when a signal arrived.
# A cell runner's 125 (a process outlived its cleanup and may hold the device) is returned even
# then: the driver stops on it, and an interruption's status would hide it.
# COMMAND is a program, not a shell function: its pid must be the one signalled.
driver_relay() {
  local rc=0
  driver_child=starting
  # Without the caller's stdout, which a survivor would hold open.
  eval "\"\$@\" $driver_stdout>&- &"
  driver_child=$!
  if [[ -n $driver_stopped ]]; then kill -TERM "$driver_child" 2>/dev/null || :; fi
  wait_child "$driver_child" || rc=$?
  driver_child=
  if [[ -n $driver_stopped && $rc -ne 125 ]]; then driver_exit; fi
  return "$rc"
}
