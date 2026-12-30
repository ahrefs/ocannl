#!/usr/bin/env bash
# What sweep_harness.sh, sweep_aggregators.sh and sweep_remote.sh share (gh-ocannl-2994):
# sourced, never run. The shell's settings, the ERR report, the predicates, the scratch
# directory and the record texts; no sweep and no repository. What drives a nested sweep is
# sweep_harness_fixture.sh's, so that the aggregators' alias does not depend on it.

# -E (errtrace) so the ERR trap below also fires inside helper functions,
# command substitutions and subshells: without it a failing predicate inside a
# helper such as `dest_refused` ends the harness without naming any line.
set -Eeuo pipefail
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
# A named locale the C library cannot load -- macOS's LC_CTYPE=UTF-8, which ssh's `SendEnv LC_*`
# carries onto a Linux box that has no locale by that name -- makes every perl
# here print `Setting locale failed` on stderr, and the supervisor guard cases below assert their
# captured stderr EMPTY. The C library already falls back to C for it, so say C outright; a locale
# that loads is left as it is, and the legs probing locale handling set their own with `env -u`.
case $(perl -e 1 2>&1) in
  *'Setting locale failed'*) export LC_ALL=C ;;
esac
. "$(dirname "$0")/../../scripts/harness-support.sh"
. "$(dirname "$0")/../../scripts/process-group.sh"

# What the run under test said, replayed as this harness's failure output: every line behind
# `| `. The sweep's fixture logs hold dune-shaped error blocks (`File "test/dune", lines 1-4`), and
# this output lands in the CI build log tools/ci-failed-rules.sh reads, which takes a header only
# at the start of its line -- unprefixed, a fixture block read as a failed rule (gh-ocannl-1590).
replayed() { sed 's/^/| /'; }

# Most assertions below are deliberately quiet shell predicates. If one fails
# under errexit, name the exact site before cleanup removes its evidence; the
# expected-error controls temporarily disable errexit and therefore stay quiet.
# One predicate per statement, never `[ A ] && [ B ]`: errexit exempts a failing
# LEFT operand of an `&&` list, so the pair passes silently in exactly the case
# the first half exists to catch -- and an assertion that cannot fail is worse
# than none, because the case around it reads as covered.
# It writes to the stderr the harness started with, kept on descriptor 7: the failing command may be
# one whose stderr its case sent to a file in $tmp (gh-ocannl-3189).
exec 7>&2
on_error() {
  local rc=$1 line=$2 command=$3 file=${4##*/} name part
  # The script that ran, and the sourced file the line is in when that is another. The digest of
  # tools/test-run.sh finds the line by `NAME: line N failed`.
  part=${0##*/} part=${part%.sh}
  [ "$file" = "${0##*/}" ] && file= || file=", in $file"
  case $- in
    *e*) printf '%s: line %s failed (exit %s%s): %s\n' "$part" "$line" "$rc" "$file" "$command" >&2 ;;
    *) return "$rc" ;;
  esac
  # And what the run under test actually said. Nearly every assertion here is a
  # quiet predicate over a CAPTURED string that no file holds, so without this a
  # failure reaches CI as a bare `grep -q` and reproducing it is the only way to
  # learn what the sweep printed (gh-ocannl-893 was diagnosed that way). Named
  # indirectly rather than by a per-capture dump, so a capture added later is
  # covered by adding its name here and nothing else.
  for name in incremental forced slow_forced explicit_unit_cap lifted_unit_cap coverage hostile complete_fail \
    environment_executed partial_matrix singleton_fail repeated_backend_fail \
    repeated_backend_pass mixed_scope_fail mixed_scope_cleared historical_matrix \
    undeclared_cleared undeclared_skipped undeclared_only rerun_cleared rerun_red completion_red \
    retry_agrees retry_executes retry_skips bystander no_records future_kind local_identity_error unsafe_identity_error only_typo_error matrix_error unswept_matrix unswept_pro unswept_bogus unswept_complete_fail unswept_overlap state_first state_same \
    state_other_ref state_green state_unjudged state_regression state_after_fix state_moved \
    capped capped_target remote_opt_in dest_wsl dest_linux dest_missing dest_local_only \
    dest_bogus dest_no_kind_of dest_half dest_override dest_override_wins dest_bad_override \
    dest_inherited_kind_of serial_red serial_clean serial_two_inline \
    serial_many_inline serial_control lanes lane_stop_seed lane_stopped \
    aggregator_missing stamp_advance dxg_clean dxg_red dxg_collection dxg_unavailable \
    dxg_many dxg_bounds dxg_no_trigger native_quiet_block native_red_a native_red_b \
    native_of_dxg dxg_of_native native_collection native_unit_linux native_unit_wsl \
    native_unit_cpu native_abort_run native_other_abort hold_lock_ok \
    map_no_row map_no_boot map_none map_no_script dest_local_no_map map_renamed map_renamed_wsl \
    map_renamed_override map_stale_override contract_lock_path contract_scope \
    lane_lock_linux lane_lock_wsl res_measured res_windows res_renamed res_tuf_wsl res_local res_local_other res_between \
    res_unreadable res_garbled res_off res_absent \
    tuf_asleep tuf_up tuf_unreachable elite_no_row elite_gated elite_up elite_unreachable elite_unit \
    tuf_unguarded tuf_unguarded_prep tuf_unguarded_box tuf_unguarded_wsl tuf_cancelled \
    guard_held guard_refused guard_stalled \
    guard_absent \
    after_cancel prune_raced local_remote local_replaced local_busy local_prep_error local_control local_tokens \
    box_gap box_ready box_broken switch_behind switch_at switch_unasked switch_unread wmma_holds wmma_broke wmma_cpu; do
    [ -n "${!name:-}" ] || continue
    printf -- '--- %s ---\n' "$name" >&2
    printf '%s\n' "${!name}" | replayed >&2
  done
  if [ -n "${remote_root:-}" ] && [ -f "$remote_root/commands" ]; then
    printf -- '--- remote commands ---\n' >&2
    replayed <"$remote_root/commands" >&2
  fi
  if [ -n "${local_log:-}" ] && [ -f "$local_log" ]; then
    printf -- '--- remote unit log ---\n' >&2
    replayed <"$local_log" >&2
  fi
  return "$rc"
} 2>&7
trap 'on_error "$?" "$LINENO" "$BASH_COMMAND" "${BASH_SOURCE[0]}"' ERR

# `! cmd` is exempt from errexit -- bash does not exit on a command whose value
# is being inverted -- so a negative assertion spelled that way can never fail
# this harness. All eight of them were inert, which is why the ambient-backend
# leak below was reported three assertions past the site that saw it first
# (gh-ocannl-893). Routed through a function, the command errexit weighs is the
# CALL, and the ERR trap above names its line. Spelled with `if` rather than the
# inversion it replaces, and saying what matched: from inside a function the
# trap's `$BASH_COMMAND` is the body, which would name no pattern at all.
absent() {
  if grep -q "$@"; then
    printf "${0##*/}"': unexpected match for %s\n' "$*" >&2
    return 1
  fi
}

# gh-ocannl-1280: the fake opam's record of which credential fixtures reached each dune call, one
# line per call -- its argv, a tab, the names it saw. Every call must have seen the plain variable
# (without it the record proves nothing about what the leg's shell inherits) and neither
# credential, and at least MIN calls must be on record.
# A hung test the per-test cap legs left behind (gh-ocannl-1211). The fake test leads its own
# process group, so group_alive reads it state-aware: a killed test still awaiting its reaper (a
# zombie, which `kill -0` counts as alive) is dead. A survivor is killed with its group before the
# failure is reported, so a red leg -- the negative controls' expected outcome -- leaves no hung
# test running past the harness.
hung_test_survives() { # pid-file label
  local pid
  pid=$(cat "$1")
  group_alive "$pid" || return 1
  kill -KILL -- "-$pid" 2>/dev/null || true
  printf "${0##*/}"': the %s hung test outlived its timed-out unit\n' "$2" >&2
}

credential_free() { # record min
  local calls
  calls=$(awk 'END { print NR }' "$1" 2>/dev/null) || calls=0
  if [ "${calls:-0}" -lt "$2" ]; then
    printf "${0##*/}"': %s dune call(s) on record in %s, fewer than %s\n' "${calls:-0}" "$1" "$2" >&2
    return 1
  fi
  if awk -F '\t' '$2 != "plain" { bad = 1 } END { exit !bad }' "$1"; then
    printf "${0##*/}"': credentials reached dune:\n' >&2
    awk -F '\t' '$2 != "plain"' "$1" >&2
    return 1
  fi
}

# The fixture's inputs come from this file and nowhere else. This harness runs
# as a test action INSIDE a sweep unit, so anything the launching sweep exports
# is in scope here; the SWEEP_TEST_ names are what the fake opam below reads, and
# an inherited one would rewrite a unit's log without appearing at any call site.
# The nested sweep's own variables are neutralized at `run_sweep_args`, which is
# where its environment is built.
unset SWEEP_TEST_CC_REPLACED SWEEP_TEST_CALLS SWEEP_TEST_ENV_CALLS SWEEP_TEST_WAIT_PREFIX SWEEP_TEST_OPAM_RC \
  SWEEP_TEST_OPAM_OUT SWEEP_TEST_OPAM_OUT_CC SWEEP_TEST_OPAM_OUT_MULTIDEV_CC \
  SWEEP_TEST_OPAM_OUT_METAL SWEEP_TEST_LOCAL_BOX SWEEP_TEST_JOBS \
  SWEEP_TEST_OPAM_SERIAL_RED SWEEP_TEST_OPAM_OUT_SERIAL SWEEP_TEST_OPAM_OUT_RETRY \
  SWEEP_TEST_OPAM_OUT_BYSTANDER SWEEP_TEST_OPAM_RC_METAL SWEEP_TEST_OPAM_NO_RECORDS \
  SWEEP_TEST_SSH_CALLS \
  SWEEP_TEST_SSH_MODE SWEEP_TEST_OWN_GROUP SWEEP_TEST_WAIT_TICKS \
  SWEEP_TEST_HOSTS SWEEP_TEST_DEST_ROG SWEEP_TEST_DEST_MINIX \
  SWEEP_TEST_KERNEL_LINES SWEEP_TEST_START_STATE SWEEP_TEST_BOOT_ID SWEEP_TEST_DEST_TUF SWEEP_TEST_WAKE_LAB \
  SWEEP_TEST_WAKE_LAB_CALLS SWEEP_TEST_TUF_STATUS SWEEP_TEST_HOLD_DENIED \
  SWEEP_TEST_ELITE_STATUS SWEEP_TEST_DEST_ELITE \
  SWEEP_TEST_PREP_OK SWEEP_TEST_ENDPOINT_MAP SWEEP_TEST_LOCK_PATH_DIR SWEEP_TEST_LAB_LOCK_WAIT \
  SWEEP_TEST_FLEET_WORKER SWEEP_TEST_FLEET_CALLS SWEEP_TEST_FLEET_BOX SWEEP_TEST_REGISTRY \
  SWEEP_TEST_REGISTRY_FROM SWEEP_TEST_REMOTE_DRIVER SWEEP_TEST_REMOTE_ROOT \
  SWEEP_TEST_REMOTE_CASE SWEEP_TEST_CREDENTIALS SWEEP_TEST_CREDENTIAL_PLAIN \
  SWEEP_TEST_SWITCH_CREDENTIALS SWEEP_TEST_OPAM_SELF SWEEP_TEST_SLOT_UNREACHABLE \
  SWEEP_TEST_TOKEN_WAIT SWEEP_TEST_UNIT_CAP \
  SWEEP_TEST_SWITCH SWEEP_TEST_SWITCH_CHECK SWEEP_TEST_SWITCH_CAP
# And the directory the launching sweep collects its own actions' verdict records in
# (gh-ocannl-1114): the probe runs below are this harness's fixtures, and a skip they record
# there would reach the OUTER sweep's aggregation as a claim the suite left unexecuted. Unset
# here rather than only at `run_sweep_args`, because the probe also runs directly.
unset OCANNL_TOOL_VERDICT_RECORDS

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ocannl-sweep-test.XXXXXX")
holder_pid=
wait_prefix=
# sweep_harness.sh takes --keep (harness_args); the other two take no options.
KEEP=0
cleanup() {
  [ -n "$wait_prefix" ] && touch "$wait_prefix.release"
  if [ -n "$holder_pid" ]; then
    kill "$holder_pid" 2>/dev/null || true
    wait "$holder_pid" 2>/dev/null || true
  fi
  # What the far-side fixture started runs while its marker, a file named *live, is there: --keep
  # keeps the rest.
  rm -f "$tmp"/far/*live "$tmp"/far/*/live
  if [ "$KEEP" = 1 ]; then printf 'kept %s\n' "$tmp"; else rm -rf "$tmp"; fi
}
trap cleanup EXIT

# What the sweep hands the aggregator for a unit (gh-ocannl-1114): the probe run
# under a fresh records directory, its per-action file read back. The records
# come from the real Verdict, so the aggregator's input format is never restated
# here.
records_of() { # probe out probe-args...
  local probe=$1 out=$2 dir
  shift 2
  dir=$(mktemp -d "$tmp/records.XXXXXX")
  OCANNL_TOOL_VERDICT_RECORDS=$dir "$probe" "$@" >/dev/null 2>&1
  cat "$dir"/*.tsv >"$out"
}


# The texts a fixture test announces and records, two units' worth. sweep_harness.sh's coverage and
# bypass cases say what each is for.
common=$'SKIPPED on fixture (vacuous): common unevaluated claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tcommon unevaluated claim'
cc_only=$'SKIPPED on fixture (vacuous): cc-only unevaluated claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tcc-only unevaluated claim'
metal_only=$'SKIPPED on fixture (vacuous): metal-only unevaluated claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tmetal-only unevaluated claim'
environment=$'SKIPPED on fixture gate (vacuous): environment-gated claim\nOCANNL_TOOL_VERDICT_SKIP\tenvironment\tfixture.exe\tenvironment-gated claim'
outside=$'SKIPPED on external matrix (vacuous): independently-covered claim\nOCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\tindependently-covered claim\tci-step:ci.yml:test/operations/runtest-fixture:Trace leg'
outside_job=$'SKIPPED on POSIX (vacuous): windows-only claim\nOCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\twindows-only claim\tci-job:ci.yml:run:windows-latest:runtest:test/operations/runtest-fixture'
cc_unit_log=$common$'\n'$cc_only$'\n'$environment$'\n'$outside$'\n'$outside_job
metal_unit_log=$common$'\n'$metal_only$'\n'$environment$'\n'$outside$'\n'$outside_job
hatch_bypass=$'BYPASSED (queued window contended): always-bypassed claim\nOCANNL_TOOL_VERDICT_BYPASS\tqueued window contended\tfixture.exe\talways-bypassed claim'
hatch_checked=$'OCANNL_TOOL_VERDICT_CHECKED\tqueued window contended\tfixture.exe\tsometimes-checked claim'
hatch_bypassed_too=$'BYPASSED (queued window dispersed): sometimes-checked claim\nOCANNL_TOOL_VERDICT_BYPASS\tqueued window dispersed\tfixture.exe\tsometimes-checked claim'
