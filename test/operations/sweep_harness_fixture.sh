#!/usr/bin/env bash
# Sourced by sweep_harness.sh and sweep_remote.sh after sweep_harness_common.sh
# (gh-ocannl-2994): the fixture repository, the fake opam, ssh, wake-lab and fleet registry,
# and run_sweep_args, which runs the sweep under test over them. Its positional parameters are
# its caller's: SWEEP AGGREGATE VERDICT METAL HIP NVRTC, the last three the rendered compiler
# options sweep_harness_driver.ml passes. A caller that sets policy_inventory to a file gets it
# committed as the fixture's test/operations/dune.

sweep=$1
aggregate=$2
verdict_probe=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
rendered_metal_options=$4
rendered_hip_options=$5
rendered_nvrtc_options=$6

origin=$tmp/origin.git
main=$tmp/main
state=$tmp/state
fake_bin=$tmp/bin
calls=$tmp/opam.calls
ssh_calls=$tmp/ssh.calls
wake_lab_calls=$tmp/wake-lab.calls
fleet_calls=$tmp/fleet-worker.calls
# Every fixture wait in this file -- the fake opam's hold, the fake ssh's
# release and hang, and the harness's own readiness checks -- is bounded by
# this many 50ms ticks. Each wait ends as soon as its condition holds, so the
# bound is paid only by a run that is already failing; it is generous so that a
# loaded CI runner starting a nested sweep slowly is not mistaken for one.
wait_ticks=2400
mkdir -p "$state/logs" "$fake_bin"

git init -q --bare "$origin"
git init -q -b master "$main"
git -C "$main" config user.name sweep-test
git -C "$main" config user.email sweep-test@example.invalid
mkdir -p "$main/benchmarks/fixtures"
printf '# measurement-boxes: m4-max minix rog-nv\n' >"$main/benchmarks/fixtures/DIGESTS.txt"
printf 'fixture\n' >"$main/fixture"
mkdir -p "$main/test"
printf 'initial golden\n' >"$main/test/unit.cc_expected.ml"
printf 'unrelated fixture\n' >"$main/test/noise.expected"
# The directory the device probe asks from (tools/device-probe.sh), as the real tree has it.
mkdir -p "$main/test/config"
printf '# the fixture tree\x27s test configuration\n' >"$main/test/config/ocannl_config"
printf 'pre-diff golden\n' >"$main/test/pre_diff_expected.ml"
printf 'let%%expect_test _ = print_endline "old" [%%expect {| old |}]\n' \
  >"$main/test/inline_expect.ml"
printf '(rule\n (alias runtest-state-probe)\n (deps unit.cc_expected.ml noise.expected)\n (action (diff "unit.%%{read:../config/ocannl_backend.txt}_expected.ml" unit.actual)))\n(rule\n (alias runtest-pre-diff-probe)\n (deps pre_diff_expected.ml)\n (action (progn (run crashing.exe) (diff pre_diff_expected.ml pre_diff.actual))))\n' \
  >"$main/test/dune"
# A test/operations/dune with no `@policy-invariance` stanza, as a ref from before the alias has
# (gh-ocannl-1104). The policy cases need a history with and without the alias.
mkdir -p "$main/test/operations"
printf '; a dune file from before the policy-invariance alias\n' >"$main/test/operations/dune"
git -C "$main" add test/operations/dune
git -C "$main" add fixture benchmarks/fixtures/DIGESTS.txt test/dune \
  test/unit.cc_expected.ml test/noise.expected test/config/ocannl_config \
  test/pre_diff_expected.ml test/inline_expect.ml
git -C "$main" commit -qm fixture
fixture_sha=$(git -C "$main" rev-parse HEAD)
mkdir -p "$main/bin"
cp "$(dirname "$0")/../../bin/dune" "$main/bin/dune"
# Without an inventory the fixture has ordinary units only, and no policy alias.
if [ -n "${policy_inventory:-}" ]; then
  cp "$policy_inventory" "$main/test/operations/dune"
fi
# The sweep reads committed bytes, including on Windows with CRLF checkouts.
git -C "$main" -c core.autocrlf=input add bin/dune test/operations/dune
git -C "$main" commit -qm 'declare the twin-tile dry run and the policy alias'
git -C "$main" remote add origin "$origin"
git -C "$main" push -q -u origin master

cat >"$fake_bin/opam" <<'EOF'
#!/bin/sh
# The sweep starts dune as `opam exec -- sh -c TEXT NAME dune ...` (gh-ocannl-1280): TEXT scrubs
# credentials inside opam's environment and execs the rest. This stands in for opam's half --
# applying the switch's environment, in which SWEEP_TEST_SWITCH_CREDENTIALS sets the two fake
# credentials -- and runs TEXT, whose `exec "$@"` comes back to SWEEP_TEST_OPAM_SELF (the remote
# fixture's wrapper) or here, as the plain `exec -- dune ...` every leg reads.
if [ "${1:-}" = exec ] && [ "${2:-}" = -- ] && [ "${3:-}" = sh ] && [ "${4:-}" = -c ]; then
  _text=$5 _name=$6
  shift 6
  if [ -n "${SWEEP_TEST_SWITCH_CREDENTIALS:-}" ]; then
    export GH_TOKEN=fixture-switch-token FOO_API_KEY=fixture-switch-key
  fi
  exec sh -c "$_text" "$_name" "${SWEEP_TEST_OPAM_SELF:-$0}" exec -- "$@"
fi
printf '%s\n' "$*" >>"$SWEEP_TEST_CALLS"
# The configuration a call ran under (gh-ocannl-1778; the cc-outlined unit's case reads it).
if [ -n "${SWEEP_TEST_ENV_CALLS:-}" ]; then
  printf '%s|%s|%s|%s\t%s\n' "${OCANNL_BACKEND-}" "${OCANNL_CC_KERNEL_PART_WEIGHT-}" \
    "${OCANNL_CC_COMPILE_UNIT_MIN_BYTES-}" "${OCANNL_DEBUG_GC_BACKPROP_ROOTS-}" "$*" >>"$SWEEP_TEST_ENV_CALLS"
fi
# The numerics mode a call ran under (gh-ocannl-1104; the policy units' case reads it).
if [ -n "${SWEEP_TEST_POLICY_CALLS:-}" ]; then
  printf '%s|%s|%s\t%s\n' "${OCANNL_BACKEND-}" "${OCANNL_FP16_ARITHMETIC-}" \
    "${OCANNL_BF16_ARITHMETIC-}" "$*" >>"$SWEEP_TEST_POLICY_CALLS"
fi
# Which worktree a call ran in (unit_worktree_name; the per-environment worktree case reads it).
if [ -n "${SWEEP_TEST_CWD_CALLS:-}" ]; then
  printf '%s\t%s\n' "$PWD" "$*" >>"$SWEEP_TEST_CWD_CALLS"
fi
# Which credential fixtures reached this call (gh-ocannl-1280; credential_free reads it): names only.
if [ -n "${SWEEP_TEST_CREDENTIALS:-}" ]; then
  printf '%s\t%s\n' "$*" "${GH_TOKEN+GH_TOKEN }${FOO_API_KEY+FOO_API_KEY }${SWEEP_TEST_CREDENTIAL_PLAIN+plain}" \
    >>"$SWEEP_TEST_CREDENTIALS"
fi
# A diagnostic leg the sweep starts under opam (gh-ocannl-1705): `exec -- bash tools/<leg>.sh ...`
# runs the swept ref's script itself, in opam's environment as the real one would.
case "$1 $2 $3 ${4:-}" in
  "exec -- bash tools/"*) shift 2; exec "$@" ;;
  # The box's switch check (gh-ocannl-3208): the swept ref's own script, over the switch planted at
  # SWEEP_TEST_SWITCH and never the host's, unless SWEEP_TEST_SWITCH_CHECK has it hang or exit.
  "exec -- perl tools/switch-floors.pl")
    case ${SWEEP_TEST_SWITCH_CHECK:-} in
      '') ;;
      hang) exec sleep 60 ;;
      *) exit "$SWEEP_TEST_SWITCH_CHECK" ;;
    esac
    unset OPAM_SWITCH_PREFIX OCAMLPATH
    PATH=${SWEEP_TEST_SWITCH:?}/bin:$PATH
    shift 2
    exec "$@"
    ;;
esac
# What the unit's test actions record (gh-ocannl-1114). Where the sweep names a
# records directory, the fixture text's skip records are re-announced by the
# real Verdict, through a copy of the probe named fixture.exe: `replay` is the
# suite's one test action, re-run by every serial rerun, and `replay bystander`
# a second action of the same executable that only the first attempt runs. The
# fake never prints Verdict's own stderr: the fixture text already carries it.
replay() { # text [action-tag]
  [ -n "${OCANNL_TOOL_VERDICT_RECORDS:-}" ] || return 0
  # A suite whose tests predate the records, or run no Verdict at all.
  [ -z "${SWEEP_TEST_OPAM_NO_RECORDS:-}" ] || return 0
  _text=$1
  shift
  printf '%s\n' "$_text" | "$(dirname "$0")/fixture.exe" replay "$@" >/dev/null 2>&1 || {
    echo "fake opam: the verdict replay failed" >&2
    exit 96
  }
}
suite_text() {
  printf '%s\n' "${SWEEP_TEST_OPAM_OUT:-}"
  case ${OCANNL_BACKEND:-} in
    cc) printf '%s\n' "${SWEEP_TEST_OPAM_OUT_CC:-}" ;;
    multidev_cc) printf '%s\n' "${SWEEP_TEST_OPAM_OUT_MULTIDEV_CC:-}" ;;
    metal) printf '%s\n' "${SWEEP_TEST_OPAM_OUT_METAL:-}" ;;
  esac
}
# A serial rerun (gh-ocannl-945) -- the sweep's `-j 1` call for ONE stanza, its
# alias the last argument -- answers on its own. SWEEP_TEST_OPAM_SERIAL_RED names a red
# stanza by alias or the full pass by `completion`. SWEEP_TEST_OPAM_OUT_SERIAL is its
# failure text, so a fixture can hold one stanza red while another clears. A
# clean one prints SWEEP_TEST_OPAM_OUT_RETRY: what the retry announced. Either
# way the rerun runs the suite's action again, which records what the retry
# announced -- by default what the first attempt did, a deterministic test. The
# completion pass fixture exercises the suite verdict and writes no new action records.
# A hung test (gh-ocannl-1211): the dune call starts one action, as dune does -- a child leading its
# own process group, which dune kills on TERM -- that sleeps the given seconds and records its pid
# in SWEEP_TEST_OPAM_HANG_PID. The parent is perl renamed `dune`: the per-test cap's watcher finds
# tests as the children of a process named dune, and a shebang script's process name is its
# interpreter's.
hang_test() { # seconds
  exec perl -e '$0 = "dune"; my ($pidf, $secs) = @ARGV;
    my $c = fork(); die "fork: $!" unless defined $c;
    if (!$c) { setpgrp(0, 0); open my $f, ">", "$pidf.tmp" or die; print $f "$$\n"; close $f;
               rename "$pidf.tmp", $pidf; exec "sleep", $secs; exit 127 }
    $SIG{TERM} = sub { kill "KILL", -$c; exit 143 };
    waitpid($c, 0); exit 0' "$SWEEP_TEST_OPAM_HANG_PID" "$1"
}
case " $* " in
  *" -j 1 "*)
    # The last positional parameter: `${*##* }` is not it -- pattern removal on
    # `$*` applies to each parameter separately, so it yields the whole line.
    for last; do :; done
    completion=
    case " $* " in *" @runtest @train "*) completion=1 ;; esac
    # A serial-rerun stanza listed in SWEEP_TEST_OPAM_HANG_SERIAL, or the completion pass where it
    # lists `completion`, hangs for SWEEP_TEST_OPAM_HANG_SERIAL_SECS (gh-ocannl-1252).
    if [ -n "$completion" ]; then serial_key=completion; else serial_key=$last; fi
    case " ${SWEEP_TEST_OPAM_HANG_SERIAL:-} " in
      *" $serial_key "*) hang_test "${SWEEP_TEST_OPAM_HANG_SERIAL_SECS:-60}" ;;
    esac
    case " ${SWEEP_TEST_OPAM_SERIAL_RED:-} " in
      *" $serial_key "*)
        [ -n "${SWEEP_TEST_OPAM_OUT_SERIAL:-}" ] && printf '%s\n' "$SWEEP_TEST_OPAM_OUT_SERIAL"
        [ -n "$completion" ] || replay "${SWEEP_TEST_OPAM_OUT_SERIAL:-}"
        exit 1
        ;;
      *)
        [ -n "${SWEEP_TEST_OPAM_OUT_RETRY:-}" ] && printf '%s\n' "$SWEEP_TEST_OPAM_OUT_RETRY"
        if [ -z "$completion" ]; then
          if [ -n "${SWEEP_TEST_OPAM_OUT_RETRY:-}" ]; then
            replay "$SWEEP_TEST_OPAM_OUT_RETRY"
          else
            replay "$(suite_text)"
          fi
        fi
        exit 0
        ;;
    esac
    ;;
  # A forced unit's `dune clean` precondition succeeds whatever the suite's
  # fixture status: a failing clean is harness non-coverage (`error`), and the
  # forced red units below need the suite itself to be what fails.
  *" dune clean "*) exit 0 ;;
esac
# The host toolchain replaced while the suite runs (the fake cc below).
[ -z "${SWEEP_TEST_CC_REPLACED:-}" ] || : >"$SWEEP_TEST_CC_REPLACED"
# The suite leg's hung test: SWEEP_TEST_OPAM_HANG seconds (hang_test above).
if [ -n "${SWEEP_TEST_OPAM_HANG:-}" ]; then
  case " $* " in
    *" @runtest "*) hang_test "$SWEEP_TEST_OPAM_HANG" ;;
  esac
fi
# Stands in for what a test run writes to the unit's log. The common output
# drives failure-fingerprint coverage; the per-backend outputs let the skip
# aggregation controls distinguish an intersection from a union without GPUs.
# A fixture that arms the wait prefix also gets two witnesses of the lanes
# contract (sweep.sh's run_lane): this process's pid, which the cancellation
# controls check is gone once the sweep returns, and an exclusivity marker a
# second concurrent call on the local worktree cannot take -- local units run
# one at a time, so an overlap is a red unit rather than a silent pass. The
# marker is released on TERM too, which is how a cancelled unit ends.
if [ -n "${SWEEP_TEST_WAIT_PREFIX:-}" ]; then
  printf '%s\n' "$$" >>"$SWEEP_TEST_WAIT_PREFIX.opam-pids"
  if ! mkdir "$SWEEP_TEST_WAIT_PREFIX.busy" 2>/dev/null; then
    printf 'overlapping local unit: %s\n' "$*" >>"$SWEEP_TEST_WAIT_PREFIX.overlap"
    exit 98
  fi
  trap 'exit 143' TERM
  trap 'rmdir "$SWEEP_TEST_WAIT_PREFIX.busy"' EXIT
fi
[ -n "${SWEEP_TEST_OPAM_OUT:-}" ] && printf '%s\n' "$SWEEP_TEST_OPAM_OUT"
case ${OCANNL_BACKEND:-} in
  cc) [ -n "${SWEEP_TEST_OPAM_OUT_CC:-}" ] && printf '%s\n' "$SWEEP_TEST_OPAM_OUT_CC" ;;
  # A backend no nested local sweep runs (multidev_cc's unit is on minix), so
  # that the hermeticity control can hand the nested sweep an AMBIENT backend
  # belonging to neither unit and still be answered. Without an arm here a
  # leaked `multidev_cc` produces nothing and the control passes for the wrong
  # reason.
  multidev_cc)
    [ -n "${SWEEP_TEST_OPAM_OUT_MULTIDEV_CC:-}" ] &&
      printf '%s\n' "$SWEEP_TEST_OPAM_OUT_MULTIDEV_CC"
    ;;
  metal) [ -n "${SWEEP_TEST_OPAM_OUT_METAL:-}" ] && printf '%s\n' "$SWEEP_TEST_OPAM_OUT_METAL" ;;
esac
[ -n "${SWEEP_TEST_OPAM_OUT_BYSTANDER:-}" ] && printf '%s\n' "$SWEEP_TEST_OPAM_OUT_BYSTANDER"
replay "$(suite_text)"
[ -z "${SWEEP_TEST_OPAM_OUT_BYSTANDER:-}" ] || replay "$SWEEP_TEST_OPAM_OUT_BYSTANDER" bystander
if [ -n "${SWEEP_TEST_WAIT_PREFIX:-}" ]; then
  : >"$SWEEP_TEST_WAIT_PREFIX.ready"
  waited=0
  while [ ! -e "$SWEEP_TEST_WAIT_PREFIX.release" ]; do
    sleep 0.05
    waited=$((waited + 1))
    [ "$waited" -lt "$SWEEP_TEST_WAIT_TICKS" ] || exit 99
  done
fi
# Metal's suite may answer on its own, so one forced run can hold a red unit
# beside a passing one.
if [ "${OCANNL_BACKEND:-}" = metal ] && [ -n "${SWEEP_TEST_OPAM_RC_METAL:-}" ]; then
  exit "$SWEEP_TEST_OPAM_RC_METAL"
fi
exit "${SWEEP_TEST_OPAM_RC:-0}"
EOF
chmod +x "$fake_bin/opam"
# The host toolchain a unit reads before and after its suite (toolchain_reading_cmd): the suite
# call above replaces it by creating SWEEP_TEST_CC_REPLACED. xcodebuild is a constant, beside the
# warning it prints under a fresh pid each time, which is no part of the reading.
cat >"$fake_bin/cc" <<'EOF'
#!/bin/sh
if [ -n "${SWEEP_TEST_CC_REPLACED:-}" ] && [ -e "$SWEEP_TEST_CC_REPLACED" ]; then
  echo 'fixture cc 2.0'
else
  echo 'fixture cc 1.0'
fi
EOF
cat >"$fake_bin/xcodebuild" <<'EOF'
#!/bin/sh
echo "xcodebuild[$$:1] a warning" >&2
echo 'fixture xcode'
EOF
chmod +x "$fake_bin/cc" "$fake_bin/xcodebuild"
# The device probe's stand-in for bin/device_props (gh-ocannl-1252; OCANNL_TOOL_SWEEP_DEVICE_PROBE):
# each query is a line of SWEEP_TEST_PROBE_CALLS (its directory and argv), and the Nth query hangs
# where SWEEP_TEST_PROBE_HANG_AT lists N, its pid beside the record, as a wedged device's never
# answers. Every other query answers. SWEEP_TEST_PROBE_SILENT=1 stands in for a loaded box's
# start-up outlasting the bound: the query hangs before its first line, recording nothing (a
# marker rather than a delay, which would only race the polled bound; gh-ocannl-1366).
cat >"$fake_bin/fake-device-probe" <<'EOF'
#!/bin/sh
[ -z "${SWEEP_TEST_PROBE_SILENT:-}" ] || exec sleep 30
printf '%s %s\n' "$PWD" "$*" >>"$SWEEP_TEST_PROBE_CALLS"
n=$(grep -c . "$SWEEP_TEST_PROBE_CALLS")
case " ${SWEEP_TEST_PROBE_HANG_AT:-} " in
  *" $n "*) printf '%s\n' "$$" >"$SWEEP_TEST_PROBE_CALLS.pid"; exec sleep 30 ;;
esac
echo "static.device[0].device_name = fixture ${1#--ocannl_backend=}"
EOF
chmod +x "$fake_bin/fake-device-probe"
# How many device queries a unit's log records, read from the sweep's own record of the probe
# (device_probe_sh's lines: `sweep: device probe: <b>: ...` after an answer, the indented record
# in a DEVICE UNHEALTHY refusal) rather than from the stand-in's: a hung query is killed at its
# bound wherever its start-up has got to, so on a loaded box the stand-in can be killed before its
# first line runs and record nothing (gh-ocannl-1807), while the sweep records every query it asked.
probe_queries() { # log
  grep -cE '^(sweep: device probe: |  )[a-z_]+: (answered in |NO ANSWER within |failed fast |the query could not be run )' "$1" || :
}
# One run of the stand-in before any leg bounds it: the first exec of a fresh script pays macOS's
# assessment of it, which a loaded box stretches -- out of the 1s bound the hang legs set.
SWEEP_TEST_PROBE_CALLS=/dev/null "$fake_bin/fake-device-probe" --ocannl_backend=warm-up >/dev/null
# The fake opam's test action: the real probe, under the executable name the
# fixture records carry.
cp "$verdict_probe" "$fake_bin/fixture.exe"

# The harness never reaches a real sweep box. The default below selects only
# cc, while tests that mean to exercise remote selection opt in explicitly and
# hit this recorder. A failed ssh is an ordinary unreachable remote to the
# sweep, so the assertions on this file are the part that makes accidental
# contact fail the harness.
#
# Two opt-in modes stand in for a live remote lane without reaching one:
# `release` waits for the local unit to report ready and releases it, which a
# serial loop -- where the local unit must finish before any remote unit starts
# -- can never do; `hang` answers the reachability probe and then keeps its
# connection busy until killed, so a cancellation control has a remote lane
# in flight. Both stay bounded, and both still end as an unreachable box.
# A third, `window`, answers a remote unit's reachability probe, its guest-identity probe and its
# kernel-window collection -- the last with SWEEP_TEST_KERNEL_LINES as the box's kernel log for the
# window -- and refuses everything else, so the unit ends at its preparation as `error`, which is a
# path that collects the window (gh-ocannl-1034). What the window QUERY was is left in the call log.
cat >"$fake_bin/ssh" <<'EOF'
#!/bin/sh
printf '%s\n' "$*" >>"$SWEEP_TEST_SSH_CALLS"
case ${SWEEP_TEST_SSH_MODE:-} in
  local) exec "$SWEEP_TEST_REMOTE_DRIVER" "$@" ;;
  window)
    # A far side whose supervisor could not take the sleep guard (no polkit grant) says so on the
    # unit's stderr before the unit runs: for every guarded leg (`1`), or for the preparation alone
    # (`prep`, a transient refusal). SWEEP_TEST_PREP_OK lets the preparation succeed, so the unit
    # goes on to its suite (which this fake then refuses: a `fail`) and replaces the log.
    case $* in
      *"-- --hold '"*)
        case ${SWEEP_TEST_HOLD_DENIED:-}:$* in
          1:* | prep:*" prep'"* | box-check:*" box-check'"*)
            echo 'sweep-hold: WARNING: running WITHOUT a sleep guard, so nothing at the OS level stops a suspend under this run -- fixture-inhibit refused: Access denied' >&2
            ;;
        esac
        ;;
    esac
    case $* in
      *"worktree prune"*) [ -n "${SWEEP_TEST_PREP_OK:-}" ] && exit 0 ;;
      *window-bounds*)
        now=$(date +%s)
        printf 'window-bounds %s %s\n' "$((now - 5))" "$((now + 1))"
        printf 'window-boot %s\n' "$SWEEP_TEST_BOOT_ID"
        [ -n "${SWEEP_TEST_KERNEL_LINES:-}" ] && printf '%s\n' "$SWEEP_TEST_KERNEL_LINES"
        exit 0
        ;;
      *'"$HOME"'*)
        printf '%s\n%s\n%s\n' "$HOME" "$(date +%s)" "$SWEEP_TEST_BOOT_ID"
        [ -n "${SWEEP_TEST_START_STATE:-}" ] && printf '%s\n' "$SWEEP_TEST_START_STATE"
        exit 0
        ;;
      *boot_id*) printf '%s\n' "$SWEEP_TEST_BOOT_ID"; exit 0 ;;
    esac
    ;;
  release)
    waited=0
    while [ ! -e "$SWEEP_TEST_WAIT_PREFIX.ready" ]; do
      sleep 0.05
      waited=$((waited + 1))
      [ "$waited" -lt "$SWEEP_TEST_WAIT_TICKS" ] || exit 1
    done
    : >"$SWEEP_TEST_WAIT_PREFIX.release"
    ;;
  hang)
    # The reachability probe, answered rather than hung: it is NOT under a
    # cancellation-visible supervisor, so hanging here would wait out its own 60s
    # cap and the control would never reach the preparation call whose relay and
    # reap it exists to test. Matched on `$HOME` alone, so that what the probe
    # asks for besides it -- the box's clock, since gh-ocannl-979 -- can change
    # without silently turning this control into a 60-second sleep.
    case $* in
      *'"$HOME"'*) printf '%s\n%s\n' "$HOME" "$(date +%s)"; exit 0 ;;
      # A GPU unit's token reading (gh-ocannl-1177), unread at once: the control is about the
      # preparation leg, not the reading before it.
      *'execution slot --probe'*) exit 1 ;;
      # Nor is it about a CUDA unit's memory reading, which comes before the probe (gh-ocannl-3034).
      *memory.free,memory.total*) exit 1 ;;
      # The request to end the cancelled lane's legs (gh-ocannl-3173), from a box that has gone
      # silent: ssh's own failure, so the sweep must name the box rather than pass over it.
      *pidfd_open*) exit 255 ;;
    esac
    printf '%s\n' "$$" >>"$SWEEP_TEST_WAIT_PREFIX.ssh-pids"
    : >"$SWEEP_TEST_WAIT_PREFIX.ssh-running"
    waited=0
    while [ "$waited" -lt "$SWEEP_TEST_WAIT_TICKS" ]; do
      sleep 0.05
      waited=$((waited + 1))
    done
    ;;
esac
exit 1
EOF
chmod +x "$fake_bin/ssh"

# The lab's power script, as the sweep uses it for its gated boxes (gh-ocannl-1035, gh-ocannl-3034):
# `status tuf` and `status elite`, answered as the real script prints a box that is asleep (the
# default), up at its Linux (tuf's own, elite's WSL guest) or, for elite, up in Windows alone. Any
# other power verb is refused with exit 2 and logged, so a sweep that asked to sleep the box shows.
#
# It also answers the two verbs the sweep asks at startup, which need no site table:
# `endpoint-map`, the lab's map as the real script prints it on 2026-09-27 and the ONLY table of
# ssh aliases the sweep reads (gh-ocannl-1121) -- SWEEP_TEST_ENDPOINT_MAP replaces it, and `none` is
# a wake-lab.sh from before the verb -- and `lock-path <box>`, the real script's `<dir>/<box>.lock`
# over WAKE_LAB_LOCK_DIR, which SWEEP_TEST_LOCK_PATH_DIR moves (gh-ocannl-1025). Those two are logged apart, in `<calls>.contract`, so the power
# verbs' log still holds exactly what a gated lane asked.
cat >"$fake_bin/wake-lab.sh" <<'EOF'
#!/bin/sh
case $1 in
  endpoint-map)
    printf '%s\n' "$*" >>"$SWEEP_TEST_WAKE_LAB_CALLS.contract"
    case ${SWEEP_TEST_ENDPOINT_MAP:-} in
      none) echo 'wake-lab.sh: no ssh endpoints for endpoint-map' >&2; exit 1 ;;
      '')
        echo 'rog rog-nv-linux rog-nv-win rog-nv-wsl rog-lan'
        echo 'minix minix-amd-linux minix-amd-win minix-amd-wsl minix-lan'
        echo 'tuf tuf-amd-linux tuf-amd-win tuf-amd-wsl'
        echo 'elite elite-nv-win elite-nv-wsl elite-lan'
        ;;
      *) printf '%s\n' "$SWEEP_TEST_ENDPOINT_MAP" ;;
    esac
    exit 0
    ;;
  lock-path)
    printf '%s\n' "$*" >>"$SWEEP_TEST_WAKE_LAB_CALLS.contract"
    if [ "${SWEEP_TEST_LOCK_PATH_REFUSE:-}" = "$2" ]; then
      printf '%s\n' 'wake-lab.sh: lock-path requires the lab host' \
        'wake-lab.sh: check FLEET_LOCAL_BOX' >&2
      exit 17
    fi
    printf '%s/%s.lock\n' "${SWEEP_TEST_LOCK_PATH_DIR:-$WAKE_LAB_LOCK_DIR}" "$2"
    exit 0
    ;;
esac
printf '%s\n' "$*" >>"$SWEEP_TEST_WAKE_LAB_CALLS"
case $1 in
  status)
    echo 'box    router-active   reached OS and ssh endpoint'
    case $2:${SWEEP_TEST_TUF_STATUS:-down}:${SWEEP_TEST_ELITE_STATUS:-down} in
      elite:*:up) echo 'elite  router-active=?  lan=UP  win=UP  wsl=UP  os=wsl  lane-lock=free' ;;
      elite:*:windows) echo 'elite  router-active=?  lan=UP  win=UP  wsl=--  os=windows  lane-lock=free' ;;
      elite:*) echo 'elite  router-active=?  lan=--  win=--  wsl=--  os=--  lane-lock=free' ;;
      tuf:up:*) echo 'tuf    router-active=?  os=linux  linux=UP  sleep-blocks=0' ;;
      *) echo 'tuf    router-active=?  os=--  linux=--' ;;
    esac
    echo
    echo 'sleep-blocks counts a native Linux box logind block inhibitors on sleep (listed under it):'
    ;;
  *) exit 2 ;;
esac
EOF
chmod +x "$fake_bin/wake-lab.sh"

# The fleet's registry reader, as the sweep uses it (gh-ocannl-1097): `execution slot --probe`,
# answered as a fleet box answers it: the box name comes from FLEET_LOCAL_BOX with the real
# script's `${FLEET_LOCAL_BOX-...}` expansion and its exit 2 on an empty name. run_sweep_args
# EXPORTS FLEET_LOCAL_BOX (SWEEP_TEST_FLEET_BOX, mac-studio by default), as a fleet host's
# environment does, so every case would see an unconsulted registry if the sweep cleared a global of
# that name (gh-ocannl-1097's first sweep did);
# and `execution list --active --compact`, answered with the registry file SWEEP_TEST_REGISTRY names
# -- unset is an empty registry, and `unreadable` an anchor that did not answer, with the real
# script's exit 4. With SWEEP_TEST_REGISTRY_FROM=<n>, reads before the n-th of the run find the
# registry empty and the n-th and later find the file: a measurement reserved while a lane is
# between units. Anything else is refused, so a verb the sweep should not be asking fails loudly.
#
# On a fixture GPU BOX (the remote fixture's driver names it in SWEEP_TEST_REMOTE_HOST) it is that
# box's own fleet-worker.sh, for a GPU unit's token readings and take (gh-ocannl-1177): the probe
# answers the box's slots and tokens -- rog-nv-linux's four and two, where the tokens bind; four and
# four elsewhere -- and `execution slot --gpu --wait <n> -- <command>` takes a token as the real one
# does, a REAL flock on the first free of `slot.1`..`slot.<tokens>` under the box's slot state,
# waited for up to <n> seconds and inherited by the command it then execs, or refuses with the real
# refusal line. SWEEP_TEST_SLOT_UNREACHABLE answers as an anchor whose registry did not.
# `execution slot --holders` (gh-ocannl-1417) answers as the real one does where it can test a
# slot's flock: one line per slot file whose non-blocking test lock fails now, in the fleet's
# fields, of the slot's kind under the box's tokens; the holder's pid -- which the real one reads
# from /proc/locks, absent on macOS -- from the `<slot file>.holder` file a fixture batch leaves
# beside it, else null and named in `unknown`, as the real one says it. The holder's command and
# user come from /proc/<pid> where it exists, as the real one reads them, and from `ps` where it
# does not (macOS): MSYS has a /proc but its `ps` takes no `-o`, so a `ps`-only read left Git Bash
# a holder line with neither (gh-ocannl-1411).
cat >"$fake_bin/fleet-worker.sh" <<'EOF'
#!/bin/sh
printf '%s\n' "$*" >>"$SWEEP_TEST_FLEET_CALLS"
case ${SWEEP_TEST_REMOTE_HOST:-} in
  rog-nv-linux) slots=4 tokens=2 ;;
  *) slots=4 tokens=4 ;;
esac
case $* in
  'execution slot --probe')
    if [ -n "${SWEEP_TEST_REMOTE_HOST:-}" ]; then
      echo "EXECUTION SLOT PROBE $SWEEP_TEST_REMOTE_HOST $slots $tokens"
      exit 0
    fi
    box=${FLEET_LOCAL_BOX-mac-studio}
    if [ -z "$box" ]; then
      echo 'fake fleet-worker.sh: this host has no fleet name; set FLEET_LOCAL_BOX' >&2
      exit 2
    fi
    echo "EXECUTION SLOT PROBE $box 6 6"
    ;;
  'execution slot --gpu --wait '*' -- '*)
    [ -n "${SWEEP_TEST_REMOTE_HOST:-}" ] || { echo 'fake fleet-worker.sh: a take off a GPU box' >&2; exit 2; }
    # What the real one starts may read its standard input, so a leg's must not depend on it.
    cat >/dev/null
    if [ -n "${SWEEP_TEST_SLOT_UNREACHABLE:-}" ]; then
      echo 'EXECUTION SLOT UNREACHABLE mac-studio: registry unread, no slot taken'
      exit 4
    fi
    wait=$5
    shift 6
    dir=$HOME/.local/state/fleet-execution-slots/$SWEEP_TEST_REMOTE_HOST
    mkdir -p "$dir"
    exec perl -e '
      use Fcntl qw(:flock F_GETFD F_SETFD FD_CLOEXEC);
      my ($dir, $box, $slots, $tokens, $wait, @cmd) = @ARGV;
      my $deadline = time + $wait;
      while (1) {
        for my $i (1 .. $tokens) {
          open(my $h, ">>", "$dir/slot.$i") or die "slot.$i: $!";
          next unless flock($h, LOCK_EX | LOCK_NB);
          fcntl($h, F_SETFD, fcntl($h, F_GETFD, 0) & ~FD_CLOEXEC);
          print STDERR "EXECUTION SLOT $box: slot $i of $slots, GPU token $i of $tokens held for: @cmd\n";
          exec @cmd or exit 127;
        }
        last if time >= $deadline;
        select undef, undef, undef, 0.2;
      }
      print "EXECUTION SLOT REFUSED $box: all $tokens GPU tokens (slots 1-$tokens of $slots) busy after ${wait}s; a batch that holds no GPU declares --cpu\n";
      exit 1' "$dir" "$SWEEP_TEST_REMOTE_HOST" "$slots" "$tokens" "$wait" "$@"
    ;;
  'execution slot --holders')
    [ -n "${SWEEP_TEST_REMOTE_HOST:-}" ] || { echo 'fake fleet-worker.sh: holders off a GPU box' >&2; exit 2; }
    exec perl -MJSON::PP -MPOSIX -e '
      use Fcntl ":flock";
      my ($dir, $box, $slots, $tokens) = @ARGV;
      my $at = POSIX::strftime("%Y-%m-%dT%H:%M:%S+00:00", gmtime);
      opendir(my $d, $dir) or exit 0;
      for my $i (sort { $a <=> $b } map { /\Aslot\.([0-9]+)\z/ ? $1 : () } readdir $d) {
        open(my $h, "<", "$dir/slot.$i") or next;
        next if flock($h, LOCK_EX | LOCK_NB);
        my %l = (box => $box, event => "held", at => $at, slot => 0 + $i, slots => 0 + $slots,
          kind => $tokens == $slots || $i <= $tokens ? "gpu" : "cpu", cwd => undef, source => "proc-locks",
          pid => undef, user => undef, command => undef, unknown => {});
        my ($p, $pid);
        if (open($p, "<", "$dir/slot.$i.holder") and defined($pid = <$p>)) {
          chomp $pid;
          my ($args, $user);
          if (open(my $c, "<", "/proc/$pid/cmdline")) {
            local $/;
            $args = <$c> // "";
            $args =~ s/\0+\z//;
            $args =~ tr/\0/ /;
            $args =~ s/\s+/ /g;
            $user = getpwuid((stat "/proc/$pid")[4]) // "";
          } else {
            $args = qx{ps -o args= -p $pid 2>/dev/null};
            chomp $args;
            $user = qx{ps -o user= -p $pid 2>/dev/null};
            $user =~ s/\s+//g;
          }
          @l{qw(pid user command)} = (0 + $pid, $user, substr($args, 0, 300));
        } else {
          $l{unknown}{$_} = "no FLOCK line names this slot file" for qw(pid user command cwd);
        }
        print JSON::PP->new->canonical->encode(\%l), "\n";
      }' "$HOME/.local/state/fleet-execution-slots/$SWEEP_TEST_REMOTE_HOST" "$SWEEP_TEST_REMOTE_HOST" \
      "$slots" "$tokens"
    ;;
  'execution list --active --compact')
    reads=$(grep -c '^execution list' "$SWEEP_TEST_FLEET_CALLS")
    case ${SWEEP_TEST_REGISTRY:-} in
      '') echo '[]' ;;
      unreadable)
        echo 'EXECUTION LIST FAILED: the anchor mac-studio did not answer' >&2
        exit 4
        ;;
      *)
        if [ "$reads" -lt "${SWEEP_TEST_REGISTRY_FROM:-1}" ]; then
          echo '[]'
        else
          cat "$SWEEP_TEST_REGISTRY"
        fi
        ;;
    esac
    ;;
  *) echo "fake fleet-worker.sh: unexpected $*" >&2; exit 2 ;;
esac
EOF
chmod +x "$fake_bin/fleet-worker.sh"

# Stand-ins for the site's wake-lab host table (gh-ocannl-1030), which is site data outside the
# repository: the sweep sources it and asks `kind_of <box>` which boot -- native Ubuntu (`linux`) or
# the WSL guest (`wsl`) -- each GPU box's destination is. The nested sweep is pointed at one of
# these through WAKE_LAB_HOSTS (run_sweep_args pins it), the native one by default because that is
# the lab's boot today. Each defines the table's other functions too, so that only the property a
# case names differs from a real table. tuf has a kind in each, as in the real one (wake-lab.sh asks
# it of every box it acts on): Linux, the laptop's only boot the lab uses. So has elite: WSL, its
# only Linux.
write_hosts() { # path kind-of-body
  cat >"$1" <<HOSTS
mac_of() { case "\$1" in rog|minix) echo 00:00:00:00:00:00 ;; *) return 1 ;; esac; }
eth_mac_of() { mac_of "\$1"; }
ip_of() { case "\$1" in rog|minix) echo 192.0.2.1 ;; *) return 1 ;; esac; }
echo 'a site table that prints while sourced'
$2
HOSTS
}
write_hosts "$tmp/hosts-linux.sh" 'kind_of() { case "$1" in rog|minix|tuf) echo linux ;; elite) echo wsl ;; *) return 1 ;; esac; }'
write_hosts "$tmp/hosts-wsl.sh" 'kind_of() { case "$1" in rog|minix|elite) echo wsl ;; tuf) echo linux ;; *) return 1 ;; esac; }'
# A kind wake-lab itself refuses, as a box booted into Windows would read if someone wrote it down.
write_hosts "$tmp/hosts-bogus.sh" 'kind_of() { case "$1" in rog|minix) echo win ;; *) return 1 ;; esac; }'
# A table from before kind_of existed.
write_hosts "$tmp/hosts-no-kind-of.sh" ''
# One box known, the other not: the sweep must refuse the RUN, not sweep the half it can reach.
write_hosts "$tmp/hosts-half.sh" 'kind_of() { case "$1" in rog) echo linux ;; *) return 1 ;; esac; }'

# Exercise the exact previous schema: old evidence is retained, but marked
# unknown rather than being upgraded retroactively to executed coverage.
printf 'when\tmachine\tbackend\tref\toutcome\tseconds\ttarget\tslow\tlog\n' >"$state/history.tsv"
printf '20260820T000000Z\tlocal\tcc\tdeadbee\tpass\t1\t<all>\t0\t-\n' >>"$state/history.tsv"

run_sweep_args() {
  local arg has_only=0 args=("$@")
  for arg in "${args[@]}"; do
    [ "$arg" = --only ] && has_only=1
  done
  if [ "$has_only" -eq 0 ] && [ "${SWEEP_TEST_ALL_UNITS:-0}" = 0 ]; then
    args=(--only cc "${args[@]}")
  fi
  # The nested sweep's environment, constructed in full rather than added to.
  # `-u` is the load-bearing half: `tools/sweep.sh` runs a unit's tests as
  # `OCANNL_BACKEND=<backend> opam exec -- dune build ...`, so when the sweep
  # runs this harness the backend it selected is exported into it -- and the
  # nested sweep's own forced-clean leg carries no backend of its own, so the
  # fake opam answered the launcher's and wrote one unit's skip records into
  # another unit's log, reading a union as an intersection (gh-ocannl-893). The
  # sweep's caps go with it: an ambient one would silently rewrite the budgets
  # the cancellation controls below depend on. The hostile-ambient control after
  # the coverage assertions is what keeps this from rotting back.
  #
  # The lab lock directory is PINNED rather than merely left to $HOME. The nested sweep reserves
  # each remote lane's box for real, and this harness's remote lanes are fake -- so a run that
  # reached the true lab's locks could wait out OCANNL_TOOL_SWEEP_LAB_LOCK_WAIT on a reservation a
  # genuine sweep was holding, or skip its lanes for that reason, instead of producing the
  # `skip (unreachable)` rows the cases assert. $HOME above already covers the DEFAULT path, but an
  # ambient WAKE_LAB_LOCK_DIR -- the supported way to move that directory, and what the ludics-lite
  # suite sets -- overrides the default and would be inherited straight through. Its wait budget is
  # pinned for the reason the caps above are unset: an ambient one would rewrite a budget these
  # cases depend on. The script's own default, unless a case that holds a lane lock on purpose
  # names SWEEP_TEST_LAB_LOCK_WAIT so its refusal is prompt.
  #
  # The fleet's registry reader is pinned to the fake above for the same reason, and more sharply:
  # on a fleet box the default candidates reach the REAL registry, and a real measurement
  # outstanding on this host would skip the local units the cases assert (gh-ocannl-1097).
  #
  # Quoted, unlike the assignment prefix this replaces: these are `env`'s
  # ARGUMENTS now, so the multi-line fixture logs would otherwise be split into
  # words and `env` would try to run one of them as the command.
  #
  # The site host table and the per-box destination overrides are pinned for the same reason as the
  # lock directory (gh-ocannl-1030): an ambient WAKE_LAB_HOSTS or OCANNL_TOOL_SWEEP_DEST_* -- both
  # supported knobs -- would otherwise decide which alias the fake remote lanes are asked for, and
  # the destination cases below assert exactly that.
  # The outlining and GC-stress keys are unset for the same reason as OCANNL_BACKEND: the sweep's own
  # cc-outlined unit runs this harness with them exported (gh-ocannl-1778), and the plain cc unit's
  # case below asserts its calls carry neither. The numerics modes likewise (gh-ocannl-1104): an
  # exported mode is a supported way to run anything, and the policy units' case asserts the plain
  # unit's calls carry none.
  local environment=(-u OCANNL_BACKEND -u OCANNL_TOOL_SWEEP_CAP -u OCANNL_TOOL_SWEEP_CONTEXT_CAP \
    -u OCANNL_CC_KERNEL_PART_WEIGHT -u OCANNL_CC_COMPILE_UNIT_MIN_BYTES -u OCANNL_DEBUG_GC_BACKPROP_ROOTS \
    -u OCANNL_FP16_ARITHMETIC -u OCANNL_BF16_ARITHMETIC \
    -u OCANNL_TOOL_SWEEP_LOCAL_BOX -u OCANNL_TOOL_VERDICT_RECORDS \
    "OCANNL_TOOL_SWEEP_LAB_LOCK_WAIT=${SWEEP_TEST_LAB_LOCK_WAIT:-300}" \
    "OCANNL_TOOL_FLEET_WORKER=${SWEEP_TEST_FLEET_WORKER-$fake_bin/fleet-worker.sh}" \
    "SWEEP_TEST_FLEET_CALLS=$fleet_calls" \
    "FLEET_LOCAL_BOX=${SWEEP_TEST_FLEET_BOX:-mac-studio}" \
    "SWEEP_TEST_REGISTRY=${SWEEP_TEST_REGISTRY:-}" \
    "SWEEP_TEST_REGISTRY_FROM=${SWEEP_TEST_REGISTRY_FROM:-1}" \
    "SWEEP_TEST_ENDPOINT_MAP=${SWEEP_TEST_ENDPOINT_MAP:-}" \
    "SWEEP_TEST_LOCK_PATH_DIR=${SWEEP_TEST_LOCK_PATH_DIR:-}" \
    "SWEEP_TEST_LOCK_PATH_REFUSE=${SWEEP_TEST_LOCK_PATH_REFUSE:-}" \
    "HOME=$tmp/home" \
    "WAKE_LAB_LOCK_DIR=$tmp/lab-locks" \
    "WAKE_LAB_HOSTS=${SWEEP_TEST_HOSTS:-$tmp/hosts-linux.sh}" \
    "OCANNL_TOOL_SWEEP_DEST_ROG=${SWEEP_TEST_DEST_ROG:-}" \
    "OCANNL_TOOL_SWEEP_DEST_MINIX=${SWEEP_TEST_DEST_MINIX:-}" \
    "OCANNL_TOOL_SWEEP_DEST_TUF=${SWEEP_TEST_DEST_TUF:-}" \
    "OCANNL_TOOL_SWEEP_WAKE_LAB=${SWEEP_TEST_WAKE_LAB-$fake_bin/wake-lab.sh}" \
    "SWEEP_TEST_WAKE_LAB_CALLS=$wake_lab_calls" \
    "OCANNL_TOOL_SWEEP_DEST_ELITE=${SWEEP_TEST_DEST_ELITE:-}" \
    "SWEEP_TEST_TUF_STATUS=${SWEEP_TEST_TUF_STATUS:-down}" \
    "SWEEP_TEST_ELITE_STATUS=${SWEEP_TEST_ELITE_STATUS:-down}" \
    "SWEEP_TEST_HOLD_DENIED=${SWEEP_TEST_HOLD_DENIED:-}" \
    "SWEEP_TEST_PREP_OK=${SWEEP_TEST_PREP_OK:-}" \
    "PATH=$fake_bin:$PATH" \
    "SWEEP_TEST_CALLS=$calls" \
    "SWEEP_TEST_ENV_CALLS=${SWEEP_TEST_ENV_CALLS:-}" \
    "SWEEP_TEST_WAIT_PREFIX=${SWEEP_TEST_WAIT_PREFIX:-}" \
    "SWEEP_TEST_OPAM_RC=${SWEEP_TEST_OPAM_RC:-0}" \
    "SWEEP_TEST_OPAM_OUT=${SWEEP_TEST_OPAM_OUT:-}" \
    "SWEEP_TEST_OPAM_OUT_CC=${SWEEP_TEST_OPAM_OUT_CC:-}" \
    "SWEEP_TEST_OPAM_OUT_MULTIDEV_CC=${SWEEP_TEST_OPAM_OUT_MULTIDEV_CC:-}" \
    "SWEEP_TEST_OPAM_OUT_METAL=${SWEEP_TEST_OPAM_OUT_METAL:-}" \
    "SWEEP_TEST_OPAM_SERIAL_RED=${SWEEP_TEST_OPAM_SERIAL_RED:-}" \
    "SWEEP_TEST_OPAM_OUT_SERIAL=${SWEEP_TEST_OPAM_OUT_SERIAL:-}" \
    "SWEEP_TEST_OPAM_OUT_RETRY=${SWEEP_TEST_OPAM_OUT_RETRY:-}" \
    "SWEEP_TEST_OPAM_OUT_BYSTANDER=${SWEEP_TEST_OPAM_OUT_BYSTANDER:-}" \
    "SWEEP_TEST_OPAM_RC_METAL=${SWEEP_TEST_OPAM_RC_METAL:-}" \
    "SWEEP_TEST_OPAM_NO_RECORDS=${SWEEP_TEST_OPAM_NO_RECORDS:-}" \
    "SWEEP_TEST_SSH_CALLS=$ssh_calls" \
    "SWEEP_TEST_SSH_MODE=${SWEEP_TEST_SSH_MODE:-}" \
    "SWEEP_TEST_REMOTE_DRIVER=${SWEEP_TEST_REMOTE_DRIVER:-}" \
    "SWEEP_TEST_REMOTE_ROOT=${SWEEP_TEST_REMOTE_ROOT:-}" \
    "SWEEP_TEST_REMOTE_CASE=${SWEEP_TEST_REMOTE_CASE:-}" \
    "SWEEP_TEST_SLOT_UNREACHABLE=${SWEEP_TEST_SLOT_UNREACHABLE:-}" \
    "OCANNL_TOOL_SWEEP_TOKEN_WAIT=${SWEEP_TEST_TOKEN_WAIT:-}" \
    "SWEEP_TEST_CREDENTIALS=${SWEEP_TEST_CREDENTIALS:-}" \
    "SWEEP_TEST_SWITCH_CREDENTIALS=${SWEEP_TEST_SWITCH_CREDENTIALS:-}" \
    "SWEEP_TEST_KERNEL_LINES=${SWEEP_TEST_KERNEL_LINES:-}" \
    "SWEEP_TEST_START_STATE=${SWEEP_TEST_START_STATE:-}" \
    "SWEEP_TEST_BOOT_ID=${SWEEP_TEST_BOOT_ID:-fixture-boot}" \
    "SWEEP_TEST_WAIT_TICKS=$wait_ticks" \
    "OCANNL_TOOL_SWEEP_LOCAL_BOX=${SWEEP_TEST_LOCAL_BOX-m4-max}" \
    "OCANNL_TOOL_SWEEP_JOBS=${SWEEP_TEST_JOBS:-}" \
    "OCANNL_TOOL_SWEEP_CAP=${SWEEP_TEST_UNIT_CAP:-}" \
    "OCANNL_TOOL_SWEEP_TEST_CAP=${SWEEP_TEST_TEST_CAP:-}" \
    "OCANNL_TOOL_SWEEP_STREAK_MIN=${SWEEP_TEST_STREAK_MIN:-}" \
    "SWEEP_TEST_CC_REPLACED=${SWEEP_TEST_CC_REPLACED:-}" \
    "SWEEP_TEST_OPAM_HANG=${SWEEP_TEST_OPAM_HANG:-}" \
    "SWEEP_TEST_OPAM_HANG_PID=${SWEEP_TEST_OPAM_HANG_PID:-}" \
    "SWEEP_TEST_OPAM_HANG_SERIAL=${SWEEP_TEST_OPAM_HANG_SERIAL:-}" \
    "SWEEP_TEST_OPAM_HANG_SERIAL_SECS=${SWEEP_TEST_OPAM_HANG_SERIAL_SECS:-}" \
    "OCANNL_TOOL_SWEEP_DEVICE_PROBE=${SWEEP_TEST_DEVICE_PROBE-none}" \
    "OCANNL_TOOL_SWEEP_DEVICE_PROBE_CAP=${SWEEP_TEST_DEVICE_PROBE_CAP:-}" \
    "SWEEP_TEST_PROBE_CALLS=${SWEEP_TEST_PROBE_CALLS:-$tmp/probe.calls}" \
    "SWEEP_TEST_PROBE_HANG_AT=${SWEEP_TEST_PROBE_HANG_AT:-}" \
    "SWEEP_TEST_PROBE_SILENT=${SWEEP_TEST_PROBE_SILENT:-}" \
    "OCANNL_TOOL_SWEEP_SWITCH_CAP=${SWEEP_TEST_SWITCH_CAP:-}" \
    "SWEEP_TEST_SWITCH=${SWEEP_TEST_SWITCH:-}" \
    "SWEEP_TEST_SWITCH_CHECK=${SWEEP_TEST_SWITCH_CHECK:-}" \
    "OCANNL_TOOL_SWEEP_REPO=$main" \
    "OCANNL_TOOL_SWEEP_STATE=$state")
  # The cancellation controls need the sweep's own pid, and a process group
  # that holds nothing but the sweep: `exec` makes the caller's `$!` name the
  # sweep itself, and perl's setpgrp gives it a group of its own to signal.
  # Without descriptor 7, the ERR report's: a process the sweep left would hold the harness's stderr.
  if [ -n "${SWEEP_TEST_OWN_GROUP:-}" ]; then
    exec perl -e 'setpgrp(0, 0); exec @ARGV or exit 127' -- \
      env "${environment[@]}" "$sweep" "${args[@]}" 7>&-
  fi
  env "${environment[@]}" "$sweep" "${args[@]}" 7>&-
}

# A swept ref with the live tools/switch-floors.pl, and a template pinning `binding` to a commit of
# an upstream planted here (gh-ocannl-3208). No other fixture ref has the script. plant_switch makes
# the switch a box has: `binding` built from the pinned commit (`at`) or from its parent, by a clone
# from before the pinned commit was made (`behind`).
switch_upstream=$tmp/binding
switch_old=
switch_pinned=
commit_switch_check() {
  local tools file
  tools=$(dirname "$sweep")
  git init -q -b main "$switch_upstream"
  git -C "$switch_upstream" config user.name sweep-test
  git -C "$switch_upstream" config user.email sweep-test@example.invalid
  printf '(lang dune 3.20)\n(name binding)\n(version 1.0)\n' >"$switch_upstream/dune-project"
  git -C "$switch_upstream" add dune-project
  git -C "$switch_upstream" commit -qm old
  switch_old=$(git -C "$switch_upstream" rev-parse HEAD)
  git clone -q "$switch_upstream" "$tmp/binding-before-the-pin"
  git -C "$switch_upstream" commit -q --allow-empty -m pinned
  switch_pinned=$(git -C "$switch_upstream" rev-parse HEAD)
  mkdir -p "$main/tools"
  for file in switch-floors.pl pin-depends.pl dune-sexp.pl; do cat "$tools/$file" >"$main/tools/$file"; done
  printf '(lang dune 3.20)\n(package\n (name ours)\n (depends binding))\n' >"$main/dune-project"
  printf 'pin-depends: [\n  ["binding.dev" "git+https://example.invalid/binding.git#%s"]\n]\n' \
    "$switch_pinned" >"$main/ours.opam.template"
  git -C "$main" add tools dune-project ours.opam.template
  git -C "$main" commit -qm 'switch check'
  git -C "$main" push -q origin master
}
drop_switch_check() {
  git -C "$main" rm -qr tools dune-project ours.opam.template
  git -C "$main" commit -qm 'drop the switch check'
  git -C "$main" push -q origin master
}
plant_switch() { # dir at|behind
  local from=$switch_upstream commit=$switch_pinned
  [ "$2" = at ] || { from=$tmp/binding-before-the-pin commit=$switch_old; }
  mkdir -p "$1/bin" "$1/lib/binding" "$1/.opam-switch/sources"
  printf '#!/bin/sh\nexit 0\n' >"$1/bin/ocamlc"
  chmod +x "$1/bin/ocamlc"
  printf 'installed: [\n  "binding.dev"\n]\n' >"$1/.opam-switch/switch-state"
  printf 'version = "%s"\n' "$(git -C "$from" rev-parse --short=7 "$commit")" >"$1/lib/binding/META"
  git clone -q "$from" "$1/.opam-switch/sources/binding"
}

run_sweep_backend() {
  local backend=$1
  shift
  run_sweep_args --only "$backend" "$@"
}

run_sweep() { run_sweep_backend cc "$@"; }
