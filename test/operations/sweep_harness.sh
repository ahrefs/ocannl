#!/usr/bin/env bash

# Integration coverage for tools/sweep.sh's execution-accounting contract. The
# fake opam keeps the test small; real git/worktree operations exercise the
# history migration and the reused-worktree path that made cached GPU passes
# ambiguous in the first place.
# Remote reachability audit: sweep_remote_fixture.sh executes the real emitted
# commands for prep, locks, PATH/jobs, collection and serial reruns. The name,
# status, runtime-assertion and collected-window arms of environment_red are
# reachable; the existing corrupted-state fixture reaches lane-stopped.
# Unreachable from the current unit table: a remote destination without a
# -linux/-wsl suffix (startup rejects it), and a CPU unit on rog (no such unit).
# Native/dxg GPU caps, CPU default width and the explicit jobs override are
# exercised. The guest-identity deadline exhausting all retries is not driven
# here (it costs 90s); the underlying bounded supervisor has separate controls.
# Hardware/kernel and actual SSH failures remain fixture inputs.
# The twin-tile and policy cases feed the live bin/dune and the derived policy
# stanzas to the sweep's literal alias admission checks. Fake opam records the
# requested targets without running Dune.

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
on_error() {
  local rc=$1 line=$2 command=$3 name
  case $- in
    *e*) printf 'sweep_harness: line %s failed (exit %s): %s\n' "$line" "$rc" "$command" >&2 ;;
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
    tuf_asleep tuf_up tuf_unreachable tuf_inhibited tuf_sleep_fails \
    tuf_unguarded tuf_unguarded_prep tuf_unguarded_box tuf_unguarded_wsl tuf_self_refusal tuf_cancelled \
    guard_held guard_refused guard_stalled \
    guard_absent \
    after_cancel prune_raced local_remote local_replaced local_busy local_prep_error local_control \
    box_gap box_ready box_broken wmma_holds wmma_broke wmma_cpu; do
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
}
trap 'on_error "$?" "$LINENO" "$BASH_COMMAND"' ERR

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
    printf 'sweep_harness: unexpected match for %s\n' "$*" >&2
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
  printf 'sweep_harness: the %s hung test outlived its timed-out unit\n' "$2" >&2
}

credential_free() { # record min
  local calls
  calls=$(awk 'END { print NR }' "$1" 2>/dev/null) || calls=0
  if [ "${calls:-0}" -lt "$2" ]; then
    printf 'sweep_harness: %s dune call(s) on record in %s, fewer than %s\n' "${calls:-0}" "$1" "$2" >&2
    return 1
  fi
  if awk -F '\t' '$2 != "plain" { bad = 1 } END { exit !bad }' "$1"; then
    printf 'sweep_harness: credentials reached dune:\n' >&2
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
unset SWEEP_TEST_CALLS SWEEP_TEST_ENV_CALLS SWEEP_TEST_WAIT_PREFIX SWEEP_TEST_OPAM_RC \
  SWEEP_TEST_OPAM_OUT SWEEP_TEST_OPAM_OUT_CC SWEEP_TEST_OPAM_OUT_MULTIDEV_CC \
  SWEEP_TEST_OPAM_OUT_METAL SWEEP_TEST_LOCAL_BOX SWEEP_TEST_JOBS \
  SWEEP_TEST_OPAM_SERIAL_RED SWEEP_TEST_OPAM_OUT_SERIAL SWEEP_TEST_OPAM_OUT_RETRY \
  SWEEP_TEST_OPAM_OUT_BYSTANDER SWEEP_TEST_OPAM_RC_METAL SWEEP_TEST_OPAM_NO_RECORDS \
  SWEEP_TEST_SSH_CALLS \
  SWEEP_TEST_SSH_MODE SWEEP_TEST_OWN_GROUP SWEEP_TEST_WAIT_TICKS \
  SWEEP_TEST_HOSTS SWEEP_TEST_DEST_ROG SWEEP_TEST_DEST_MINIX \
  SWEEP_TEST_KERNEL_LINES SWEEP_TEST_BOOT_ID SWEEP_TEST_DEST_TUF SWEEP_TEST_WAKE_LAB \
  SWEEP_TEST_WAKE_LAB_CALLS SWEEP_TEST_TUF_STATUS SWEEP_TEST_TUF_SLEEP SWEEP_TEST_HOLD_DENIED \
  SWEEP_TEST_PREP_OK SWEEP_TEST_ENDPOINT_MAP SWEEP_TEST_LOCK_PATH_DIR SWEEP_TEST_LAB_LOCK_WAIT \
  SWEEP_TEST_FLEET_WORKER SWEEP_TEST_FLEET_CALLS SWEEP_TEST_FLEET_BOX SWEEP_TEST_REGISTRY \
  SWEEP_TEST_REGISTRY_FROM SWEEP_TEST_REMOTE_DRIVER SWEEP_TEST_REMOTE_ROOT \
  SWEEP_TEST_REMOTE_CASE SWEEP_TEST_CREDENTIALS SWEEP_TEST_CREDENTIAL_PLAIN \
  SWEEP_TEST_SWITCH_CREDENTIALS SWEEP_TEST_OPAM_SELF SWEEP_TEST_SLOT_UNREACHABLE \
  SWEEP_TEST_TOKEN_WAIT SWEEP_TEST_UNIT_CAP
# And the directory the launching sweep collects its own actions' verdict records in
# (gh-ocannl-1114): the probe runs below are this harness's fixtures, and a skip they record
# there would reach the OUTER sweep's aggregation as a claim the suite left unexecuted. Unset
# here rather than only at `run_sweep_args`, because the probe also runs directly.
unset OCANNL_TOOL_VERDICT_RECORDS

# A direct, focused entrypoint for iterating on the local remote fixtures:
# bash sweep_harness.sh --remote-only SWEEP AGGREGATE VERDICT METAL HIP NVRTC
remote_only=0
if [ "${1:-}" = --remote-only ]; then remote_only=1; shift; fi
sweep=$1
aggregate=$2
verdict_probe=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
rendered_metal_options=$4
rendered_hip_options=$5
rendered_nvrtc_options=$6
tmp=$(mktemp -d "${TMPDIR:-/tmp}/ocannl-sweep-test.XXXXXX")
holder_pid=
wait_prefix=
cleanup() {
  [ -n "$wait_prefix" ] && touch "$wait_prefix.release"
  if [ -n "$holder_pid" ]; then
    kill "$holder_pid" 2>/dev/null || true
    wait "$holder_pid" 2>/dev/null || true
  fi
  rm -rf "$tmp"
}
trap cleanup EXIT

# Writer contract in isolation, using the actual function body. This fixture reads
# only the published JSON and holds its stable lock; it does not infer progress
# from logs or inspect staging files. Open-reader control rejects in-place writes,
# and a held-lock control rejects unserialized read/modify/write mutants.
manifest_writer_contract() (
  set -e
  local writer=$tmp/manifest-writer.sh
  sed -n '/^MANIFEST=$/,/^manifest_update() /p' "$sweep" >"$writer"
  grep -q '^manifest_update() ' "$writer"
  . "$writer"
  STATE=$tmp/writer-state
  mkdir -p "$STATE/runs"
  HISTORY=$STATE/history.tsv
  : >"$HISTORY"
  MANIFEST=$STATE/runs/probe.json
  stamp=probe full_sha=0123456789012345678901234567890123456789 REF=master
  SLOW=1 FORCE=1 TARGET='test/einsum' ONLY=(cc cuda)
  die() { echo "$*" >&2; exit 1; }
  manifest_update init local:cc: remote:cuda:host
  # Keep the old inode open across a replacement: an in-place writer changes it.
  exec 4<"$MANIFEST"
  manifest_update start local cc
  perl -MJSON::PP -e '
    local $/; my $old = decode_json(<STDIN>);
    die "publication overwrote an open reader" unless $old->{lanes}[0]{units}[0]{state} eq "queued";
  ' <&4
  exec 4<&-
  perl -MJSON::PP -e '
    local $/; my $v = decode_json(<>); my $u = $v->{lanes}[0]{units}[0];
    die "running transition" unless $u->{state} eq "running" && $u->{started_at};
    die "run metadata" unless $v->{slow} == 1 && $v->{force} == 1 && $v->{pid} > 0
      && $v->{target} eq "test/einsum" && @{$v->{only}} == 2 && length($v->{ref}) == 40;
  ' "$MANIFEST"
  # A writer must wait on the same stable lock across inode replacements.
  perl -e 'use Fcntl ":flock";
    open(my $l, ">>", $ARGV[0]) or die $!; flock($l, LOCK_EX) or die $!;
    open(my $r, ">", $ARGV[1]) or die $!; close $r;
    while (!-e $ARGV[2]) { select undef, undef, undef, .01; }
  ' "$MANIFEST.lock" "$STATE/locked" "$STATE/release" &
  local locker=$! ticks=0
  until [ -e "$STATE/locked" ]; do
    [ "$ticks" -lt 500 ]; sleep .01; ticks=$((ticks + 1))
  done
  (manifest_update lane remote gate; touch "$STATE/updated") &
  local updater=$!
  sleep .2
  local premature=0
  [ ! -e "$STATE/updated" ] || premature=1
  touch "$STATE/release"
  wait "$locker"
  wait "$updater"
  [ "$premature" = 0 ]
  # Both lanes modify a shared view concurrently; each history outcome survives.
  printf 'probe\tlocal\tcc\tsha\tpass\nprobe\tremote\tcuda\tsha\tgate\n' >"$HISTORY"
  manifest_update lane local done &
  local a=$!
  manifest_update row remote cuda &
  local b=$!
  wait "$a"; wait "$b"
  # A failed authoritative-record read must leave the view in flight.
  sed -n '/^write_run_record() /,/^# A unit.*summary lines/p' "$sweep" >"$STATE/record-writer.sh"
  . "$STATE/record-writer.sh"
  run_rows() { return 1; }
  RUN_RECORD=$STATE/unpublished-run.tsv
  if write_run_record complete; then
    echo "failed run-record read unexpectedly succeeded" >&2
    exit 1
  fi
  perl -MJSON::PP -e 'local $/; die "premature terminal view" if defined decode_json(<>)->{exit_kind}' "$MANIFEST"
  manifest_update end cancelled
  perl -MJSON::PP -e '
    local $/; my $v = decode_json(<>);
    die "lost lane update" unless $v->{lanes}[0]{state} eq "done" && $v->{lanes}[1]{state} eq "gate";
    die "lost outcomes" unless $v->{lanes}[0]{units}[0]{state} eq "done"
      && $v->{lanes}[0]{units}[0]{outcome} eq "pass"
      && $v->{lanes}[1]{units}[0]{state} eq "skipped"
      && $v->{lanes}[1]{units}[0]{outcome} eq "gate";
    die "cancelled" unless $v->{exit_kind} eq "cancelled";
  ' "$MANIFEST"
  # An unavailable view must not stop any operation or poison the record's status.
  (
    manifest() { return 1; }
    for op in init lane start row end; do manifest_update "$op" local cc; done
    UNITS=(local:cc:) run_sha=$full_sha execution=incremental
    LANE_DIR=$STATE
    wanted() { return 0; }
    unit_memory() { echo -; }
    run_rows() { return 0; }
    write_run_record complete
    [ -f "$RUN_RECORD" ]
  ) 2>"$STATE/view-errors"
  grep -qF "WARNING -- cannot publish view $MANIFEST" "$STATE/view-errors"
  [ "$(grep -cF "WARNING -- cannot publish view" "$STATE/view-errors")" -eq 6 ]
  [ "$(awk -F '\t' '$1 == "run" {print $8}' "$RUN_RECORD")" = complete ]
)
manifest_writer_contract
if [ "${SWEEP_MANIFEST_WRITER_ONLY:-0}" = 1 ]; then exit 0; fi

# Read the real path by the run record locator, without guessing a stamp.
manifest_for_record() { printf '%s/runs/%s.json' "$state" "$(basename "$1" -run.tsv)"; }
manifest_finished() { # record kind
  perl -MJSON::PP -e '
    my $path = shift; my $kind = shift; open(my $f, "<", $path) or die $!;
    local $/; my $v = decode_json(<$f>);
    die "exit kind" unless $v->{exit_kind} eq $kind;
    die "planned lanes absent" unless @{$v->{lanes}};
    for my $l (@{$v->{lanes}}) {
      die "unfinished lane" unless $l->{state} =~ /^(done|gate)$/;
      die "empty lane" unless @{$l->{units}};
      for my $u (@{$l->{units}}) {
        die "outcome missing" unless defined $u->{outcome};
        die "unfinished unit" unless $u->{state} =~ /^(done|skipped)$/;
      }
    }
  ' "$(manifest_for_record "$1")" "$2"
}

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
# Remote-only iteration exercises the remote command path with ordinary units.
if [ "$remote_only" = 0 ]; then
  cp "$(dirname "$0")/sweep_policy_inventory.sexp" "$main/test/operations/dune"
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
          1:* | prep:*" prep' "* | box-check:*" box-check' "*)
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
      *'"$HOME"'*) printf '%s\n%s\n%s\n' "$HOME" "$(date +%s)" "$SWEEP_TEST_BOOT_ID"; exit 0 ;;
      *boot_id*) printf '%s\n' "$SWEEP_TEST_BOOT_ID"; exit 0 ;;
    esac
    ;;
  hang-probe)
    # The reachability probe itself never answers, so a cancellation lands inside it.
    case $* in
      *'"$HOME"'*)
        : >"$SWEEP_TEST_WAIT_PREFIX.probing"
        waited=0
        while [ "$waited" -lt "$SWEEP_TEST_WAIT_TICKS" ]; do
          sleep 0.05
          waited=$((waited + 1))
        done
        ;;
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

# The lab's power script, as the sweep uses it for its one gated box (gh-ocannl-1035): `status tuf`,
# answered as the real script prints a box that is asleep (the default) or up at its Linux, and
# `sleep tuf`, which -- as the real one does before any power verb -- first takes the box's LANE lock
# and is refused while another holder has it. So a lane that asked for its own box's sleep while
# still holding its reservation is refused by itself here, exactly as it would be in the lab. The
# sleep's other outcomes are the real script's lines: done, refused by a block inhibitor, failed.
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
        ;;
      *) printf '%s\n' "$SWEEP_TEST_ENDPOINT_MAP" ;;
    esac
    exit 0
    ;;
  lock-path)
    printf '%s\n' "$*" >>"$SWEEP_TEST_WAKE_LAB_CALLS.contract"
    printf '%s/%s.lock\n' "${SWEEP_TEST_LOCK_PATH_DIR:-$WAKE_LAB_LOCK_DIR}" "$2"
    exit 0
    ;;
esac
printf '%s\n' "$*" >>"$SWEEP_TEST_WAKE_LAB_CALLS"
case $1 in
  status)
    echo 'box    router-active   reached OS and ssh endpoint'
    case ${SWEEP_TEST_TUF_STATUS:-down} in
      up) echo 'tuf    router-active=?  os=linux  linux=UP  sleep-blocks=0' ;;
      *) echo 'tuf    router-active=?  os=--  linux=--' ;;
    esac
    echo
    echo 'sleep-blocks counts a native Linux box logind block inhibitors on sleep (listed under it):'
    ;;
  sleep)
    mkdir -p "$WAKE_LAB_LOCK_DIR"
    if ! perl -e 'use Fcntl ":flock"; open(my $h, ">>", $ARGV[0]) or exit 1;
        exit(flock($h, LOCK_EX | LOCK_NB) ? 0 : 1)' "$WAKE_LAB_LOCK_DIR/$2.lock"; then
      echo "  sleep REFUSED on $2: $(head -1 "$WAKE_LAB_LOCK_DIR/$2.lock")"
      echo "sleep REFUSED on: $2 (a lab lock is held; wait for the holder, or --force to take the box anyway)"
      exit 1
    fi
    echo "$2: sleep"
    # `hang-once`: the FIRST request sits in its confirm-down until killed (a cancellation lands
    # there), and any later one completes.
    if [ "${SWEEP_TEST_TUF_SLEEP:-ok}" = hang-once ] && [ ! -e "$SWEEP_TEST_WAIT_PREFIX.slept-once" ]; then
      : >"$SWEEP_TEST_WAIT_PREFIX.slept-once"
      echo 'confirming...'
      waited=0
      while [ "$waited" -lt "$SWEEP_TEST_WAIT_TICKS" ]; do
        sleep 0.05
        waited=$((waited + 1))
      done
      exit 1
    fi
    case ${SWEEP_TEST_TUF_SLEEP:-ok} in
      ok | hang-once) echo 'confirming...'; echo "$2=DOWN (07:00:00)" ;;
      inhibited)
        echo '  Operation inhibited by "fleet-worker" (PID 4242 "python3", user lukstafi), reason is "a correctness slot".'
        echo "  sleep REFUSED on $2 by a block inhibitor (a run there holds it; see status)"
        exit 1
        ;;
      *) echo "  sleep FAILED on $2 (command exited 5)"; exit 1 ;;
    esac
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
# it of every box it acts on): Linux, the laptop's only boot the lab uses.
write_hosts() { # path kind-of-body
  cat >"$1" <<HOSTS
mac_of() { case "\$1" in rog|minix) echo 00:00:00:00:00:00 ;; *) return 1 ;; esac; }
eth_mac_of() { mac_of "\$1"; }
ip_of() { case "\$1" in rog|minix) echo 192.0.2.1 ;; *) return 1 ;; esac; }
echo 'a site table that prints while sourced'
$2
HOSTS
}
write_hosts "$tmp/hosts-linux.sh" 'kind_of() { case "$1" in rog|minix|tuf) echo linux ;; *) return 1 ;; esac; }'
write_hosts "$tmp/hosts-wsl.sh" 'kind_of() { case "$1" in rog|minix) echo wsl ;; tuf) echo linux ;; *) return 1 ;; esac; }'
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
  [ "$has_only" -eq 1 ] || args=(--only cc "${args[@]}")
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
    "HOME=$tmp/home" \
    "WAKE_LAB_LOCK_DIR=$tmp/lab-locks" \
    "WAKE_LAB_HOSTS=${SWEEP_TEST_HOSTS:-$tmp/hosts-linux.sh}" \
    "OCANNL_TOOL_SWEEP_DEST_ROG=${SWEEP_TEST_DEST_ROG:-}" \
    "OCANNL_TOOL_SWEEP_DEST_MINIX=${SWEEP_TEST_DEST_MINIX:-}" \
    "OCANNL_TOOL_SWEEP_DEST_TUF=${SWEEP_TEST_DEST_TUF:-}" \
    "OCANNL_TOOL_SWEEP_WAKE_LAB=${SWEEP_TEST_WAKE_LAB-$fake_bin/wake-lab.sh}" \
    "SWEEP_TEST_WAKE_LAB_CALLS=$wake_lab_calls" \
    "SWEEP_TEST_TUF_STATUS=${SWEEP_TEST_TUF_STATUS:-down}" \
    "SWEEP_TEST_TUF_SLEEP=${SWEEP_TEST_TUF_SLEEP:-ok}" \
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
    "SWEEP_TEST_BOOT_ID=${SWEEP_TEST_BOOT_ID:-fixture-boot}" \
    "SWEEP_TEST_WAIT_TICKS=$wait_ticks" \
    "OCANNL_TOOL_SWEEP_LOCAL_BOX=${SWEEP_TEST_LOCAL_BOX-m4-max}" \
    "OCANNL_TOOL_SWEEP_JOBS=${SWEEP_TEST_JOBS:-}" \
    "OCANNL_TOOL_SWEEP_CAP=${SWEEP_TEST_UNIT_CAP:-}" \
    "OCANNL_TOOL_SWEEP_TEST_CAP=${SWEEP_TEST_TEST_CAP:-}" \
    "OCANNL_TOOL_SWEEP_STREAK_MIN=${SWEEP_TEST_STREAK_MIN:-}" \
    "SWEEP_TEST_OPAM_HANG=${SWEEP_TEST_OPAM_HANG:-}" \
    "SWEEP_TEST_OPAM_HANG_PID=${SWEEP_TEST_OPAM_HANG_PID:-}" \
    "SWEEP_TEST_OPAM_HANG_SERIAL=${SWEEP_TEST_OPAM_HANG_SERIAL:-}" \
    "SWEEP_TEST_OPAM_HANG_SERIAL_SECS=${SWEEP_TEST_OPAM_HANG_SERIAL_SECS:-}" \
    "OCANNL_TOOL_SWEEP_DEVICE_PROBE=${SWEEP_TEST_DEVICE_PROBE-none}" \
    "OCANNL_TOOL_SWEEP_DEVICE_PROBE_CAP=${SWEEP_TEST_DEVICE_PROBE_CAP:-}" \
    "SWEEP_TEST_PROBE_CALLS=${SWEEP_TEST_PROBE_CALLS:-$tmp/probe.calls}" \
    "SWEEP_TEST_PROBE_HANG_AT=${SWEEP_TEST_PROBE_HANG_AT:-}" \
    "SWEEP_TEST_PROBE_SILENT=${SWEEP_TEST_PROBE_SILENT:-}" \
    "OCANNL_TOOL_SWEEP_REPO=$main" \
    "OCANNL_TOOL_SWEEP_STATE=$state")
  # The cancellation controls need the sweep's own pid, and a process group
  # that holds nothing but the sweep: `exec` makes the caller's `$!` name the
  # sweep itself, and perl's setpgrp gives it a group of its own to signal.
  if [ -n "${SWEEP_TEST_OWN_GROUP:-}" ]; then
    exec perl -e 'setpgrp(0, 0); exec @ARGV or exit 127' -- \
      env "${environment[@]}" "$sweep" "${args[@]}"
  fi
  env "${environment[@]}" "$sweep" "${args[@]}"
}

run_sweep_backend() {
  local backend=$1
  shift
  run_sweep_args --only "$backend" "$@"
}

run_sweep() { run_sweep_backend cc "$@"; }

if [ "$remote_only" = 1 ]; then
  . "$(cd "$(dirname "$sweep")" && pwd)/box-jobs.sh"
  . "$(cd "$(dirname "$sweep")" && pwd)/kernel-window.sh"
  . "$(dirname "$0")/sweep_remote_fixture.sh"
  printf 'local remote sweep command path: PASS\n'
  exit 0
fi

incremental=$(run_sweep)
forced=$(run_sweep --force)
slow_forced=$(run_sweep --slow --force)

# Pin the shared budget at the actual sweep launch, preserving the weekday cap.
. "$(dirname "$sweep")/per-test-cap.sh"
grep -qF 'unit cap: 5400s (0 disables)' <<<"$incremental"
grep -qF "unit cap: ${SLOW_RUN_CAP_DEFAULT}s (0 disables)" <<<"$slow_forced"

grep -q 'm4-max/cc: incremental-pass .*execution=incremental' <<<"$incremental"
grep -q 'm4-max/cc: pass .*execution=forced' <<<"$forced"

expected_header='when	machine	backend	ref	outcome	seconds	target	slow	log	execution'
[ "$(head -1 "$state/history.tsv")" = "$expected_header" ]
[ "$(awk -F '\t' 'NR == 2 { print $5 ":" $10 }' "$state/history.tsv")" = 'legacy-pass:unknown' ]
[ "$(awk -F '\t' 'NR == 3 { print $5 ":" $10 }' "$state/history.tsv")" = 'incremental-pass:incremental' ]
[ "$(awk -F '\t' 'NR == 4 { print $5 ":" $10 }' "$state/history.tsv")" = 'pass:forced' ]
[ "$(awk -F '\t' 'NR == 5 { print $5 ":" $8 ":" $10 }' "$state/history.tsv")" = 'pass:1:forced' ]

# A full-suite unit builds @runtest and @train together in one dune call
# (test/training/dune says why the tier exists); only a narrow --target run
# still spells `dune runtest <target>`.
[ "$(sed -n '1p' "$calls")" = 'exec -- dune build @runtest @train' ]
[ "$(sed -n '2p' "$calls")" = 'exec -- dune clean' ]
[ "$(sed -n '3p' "$calls")" = 'exec -- dune build --force @runtest @train' ]
[ "$(sed -n '4p' "$calls")" = 'exec -- dune clean' ]
[ "$(sed -n '5p' "$calls")" = 'exec -- dune build --force @runtest @train' ]
[ "$(sed -n '6p' "$calls")" = 'exec -- dune build --force @slow' ]

explicit_unit_cap=$(SWEEP_TEST_UNIT_CAP=17 run_sweep --slow)
lifted_unit_cap=$(SWEEP_TEST_UNIT_CAP=0 run_sweep)
grep -qF 'unit cap: 17s (0 disables)' <<<"$explicit_unit_cap"
grep -qF 'unit cap: 0s (0 disables)' <<<"$lifted_unit_cap"

# gh-ocannl-1778: the cc-outlined unit is the cc suite with outlining forced -- backend cc, the two
# outlining keys set, @runtest alone (no @train, and no @slow even under --slow) -- recorded under
# its own name. The plain cc unit, run the same way, is the negative control: neither key reaches
# its calls, so a mapping that leaked the configuration into every unit fails here.
outlined_env=$tmp/opam.env-calls-outlined
plain_env=$tmp/opam.env-calls-plain
outlined_run=$(SWEEP_TEST_ENV_CALLS=$outlined_env run_sweep_backend cc-outlined --slow)
SWEEP_TEST_ENV_CALLS=$plain_env run_sweep >/dev/null
grep -q 'm4-max/cc-outlined: incremental-pass ' <<<"$outlined_run"
[ "$(cat "$outlined_env")" = "$(printf 'cc|1|0|\texec -- dune build @runtest')" ]
[ "$(cat "$plain_env")" = "$(printf 'cc|||\texec -- dune build @runtest @train')" ]
[ "$(awk -F '\t' 'END { print $2 ":" $3 ":" $5 }' "$state/history.tsv")" = 'm4-max:cc:incremental-pass' ]
[ "$(awk -F '\t' '$3 == "cc-outlined" { n++ } END { print n }' "$state/history.tsv")" = 1 ]

# gh-ocannl-1964: the cc-oracle-widen unit is `virtual_inliner_oracle --widen` on cc -- one dune
# call building the oracle's widen alias alone (no @runtest, no @train, and no @slow even under
# --slow, which would build that same alias a second time), with no outlining key -- recorded under
# its own name, once.
widen_env=$tmp/opam.env-calls-widen
widen_run=$(SWEEP_TEST_ENV_CALLS=$widen_env run_sweep_backend cc-oracle-widen --slow)
grep -q 'm4-max/cc-oracle-widen: incremental-pass ' <<<"$widen_run"
[ "$(cat "$widen_env")" = \
  "$(printf 'cc|||\texec -- dune build @test/operations/slow-virtual_inliner_oracle-widen')" ]
[ "$(awk -F '\t' '$3 == "cc-oracle-widen" { n++ } END { print n }' "$state/history.tsv")" = 1 ]

# gh-ocannl-2062: GC stress covers the whole cc @runtest, even under --slow. It is its
# own variant, with no outlining keys, and the plain unit above proves the key does not leak.
gc_env=$tmp/opam.env-calls-gc
gc_run=$(SWEEP_TEST_ENV_CALLS=$gc_env run_sweep_backend cc-gc-backprop --slow)
grep -q 'm4-max/cc-gc-backprop: incremental-pass ' <<<"$gc_run"
[ "$(cat "$gc_env")" = "$(printf 'cc|||true\texec -- dune build @runtest')" ]
[ "$(awk -F '\t' '$3 == "cc-gc-backprop" { n++ } END { print n }' "$state/history.tsv")" = 1 ]

# gh-ocannl-1104: a policy unit is the `@policy-invariance` alias alone on its backend, under one
# non-default mode of one variable with the other pinned at `auto` -- no @runtest, no @train, and no @slow
# even under --slow -- recorded under its own name, once. The plain cc unit is the negative control:
# no mode reaches its calls, so a mapping that leaked a mode into every unit fails here. The Metal
# unit maps back to the metal backend (its suite line runs with OCANNL_BACKEND=metal) and to the
# Metal row's memory model.
policy_env=$tmp/opam.policy-calls-fp16
policy_plain=$tmp/opam.policy-calls-plain
policy_run=$(SWEEP_TEST_POLICY_CALLS=$policy_env run_sweep_backend cc-policy-fp16-prefer_narrow --slow)
SWEEP_TEST_POLICY_CALLS=$policy_plain run_sweep >/dev/null
grep -q 'm4-max/cc-policy-fp16-prefer_narrow: incremental-pass ' <<<"$policy_run"
[ "$(cat "$policy_env")" = "$(printf 'cc|prefer_narrow|auto\texec -- dune build @policy-invariance')" ]
[ "$(cat "$policy_plain")" = "$(printf 'cc||\texec -- dune build @runtest @train')" ]
[ "$(awk -F '\t' '$3 == "cc-policy-fp16-prefer_narrow" { n++ } END { print n }' "$state/history.tsv")" = 1 ]
metal_policy_env=$tmp/opam.policy-calls-metal
metal_policy_run=$(SWEEP_TEST_POLICY_CALLS=$metal_policy_env run_sweep_backend metal-policy-bf16-true --slow)
grep -q 'm4-max/metal-policy-bf16-true: incremental-pass ' <<<"$metal_policy_run"
[ "$(awk -F '\t' '$2 ~ / @policy-invariance$/ { print $1 }' "$metal_policy_env")" = 'metal|auto|true' ]
absent -e @runtest -e @train -e @slow "$metal_policy_env"
[ "$(awk -F '\t' '$3 == "metal-policy-bf16-true" { n++ } END { print n }' "$state/history.tsv")" = 1 ]

# ...and where a run cannot hold the units -- a --target run, whose suite would be the directory
# under a mode, or a ref from before the alias -- an explicit --only naming one is refused, exit 2,
# with the reason, rather than run as something else.
set +e
policy_target_error=$(run_sweep_backend cc-policy-fp16-true --target state-probe 2>&1)
policy_target_rc=$?
policy_ref_error=$(run_sweep_backend cc-policy-fp16-true --ref "$fixture_sha" 2>&1)
policy_ref_rc=$?
set -e
[ "$policy_target_rc" -eq 2 ]
grep -qF 'sweep: --only cc-policy-fp16-true: a --target run builds no @policy-invariance' \
  <<<"$policy_target_error"
# ...while the same pre-alias ref still sweeps the ordinary units: only the policy units are left
# out, said once (Codex P2 on #2241: a negated `git grep` once read its own status as 0 there and
# aborted the whole sweep).
pre_alias_cc=$(run_sweep_backend cc --ref "$fixture_sha")
grep -q 'm4-max/cc: incremental-pass' <<<"$pre_alias_cc"
grep -qF 'has no @policy-invariance alias' <<<"$pre_alias_cc"
[ "$policy_ref_rc" -eq 2 ]
grep -qF 'has no @policy-invariance alias' <<<"$policy_ref_error" ||
  { printf 'policy ref refusal said:\n%s\n' "$policy_ref_error" >&2; false; }

# One worktree per unit environment on a box (unit_worktree_name): a `_build` keeps only the last
# environment's test results, so two environments sharing one re-executed each other's suite on
# every incremental run. The box's first unit keeps `sweep`; cc-oracle-widen, cc's environment
# exactly, shares it (its alias is one cc's Sunday @slow builds); each other variant gets its own,
# except the policy units, which all share `sweep-policy` whatever their backend and mode.
wt_root=$tmp/home/ocannl-staging-worktrees
for wt_case in cc:sweep cc-oracle-widen:sweep cc-outlined:sweep-cc-outlined \
  cc-gc-backprop:sweep-cc-gc-backprop cc-policy-fp16-true:sweep-policy \
  metal-policy-bf16-false:sweep-policy; do
  wt_calls=$tmp/opam.cwd-calls-${wt_case%%:*}
  wt_run=$(SWEEP_TEST_CWD_CALLS=$wt_calls run_sweep_backend "${wt_case%%:*}")
  grep -q "m4-max/${wt_case%%:*}: incremental-pass " <<<"$wt_run"
  awk -F '\t' -v cwd="$wt_root/${wt_case#*:}" '$1 != cwd {exit 1} {n++} END {if (!n) exit 1}' \
    "$wt_calls"
  [ -z "$(git -C "$wt_root/${wt_case#*:}" status --porcelain)" ]
done

# Per-unit state distinguishes a standing red from two transitions that need an
# operator's attention: red after green, and red after the failing golden was
# edited. It also compares against the previous FAILURE across an intervening
# green, so a moving fingerprint is reported as nondeterminism rather than
# hidden by yesterday's verdict. Every absent assertion is a negative control:
# a sweep that shouts on the standing-red cases defeats the signal this state
# exists to add.
state_failure='File "test/dune", lines 1-4, characters 0-0:
1 | (rule
2 |  (alias runtest-state-probe)
......
FAILED: fixture state failure.
diff --git a/_build/default/test/unit.cc_expected.ml b/_build/default/test/unit.actual'
state_first=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$state_failure \
  run_sweep_args --target state-probe)
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$state_first"
absent 'fingerprint moved since the previous failure' <<<"$state_first"

# A passing diagnostic run of an explicitly requested ref is a separate
# experiment. Without REF in the cursor key it becomes origin/master's green
# predecessor and makes the unchanged standing failure below look regressive.
state_other_ref=$(run_sweep_args --ref "$fixture_sha" --target state-probe)
grep -q 'm4-max/cc: incremental-pass' <<<"$state_other_ref"

state_same=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$state_failure \
  run_sweep_args --target state-probe)
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$state_same"
absent 'fingerprint moved since the previous failure' <<<"$state_same"

# A run-then-diff progn that crashes in its producer never ran the diff. Its
# stanza contains a source-controlled expected operand, but without a unified
# diff header that operand is not proven to have failed and must not enter the
# cursor's golden provenance.
pre_diff_failure='File "test/dune", lines 5-8, characters 0-0:
5 | (rule
6 |  (alias runtest-pre-diff-probe)
......
Error: crashing.exe exited 2 before diff'
pre_diff_first=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$pre_diff_failure \
  run_sweep_args --target pre-diff-probe)
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$pre_diff_first"
printf 'changed without reaching diff\n' >"$main/test/pre_diff_expected.ml"
git -C "$main" add test/pre_diff_expected.ml
git -C "$main" commit -qm 'change expectation behind crashing producer'
git -C "$main" push -q origin master
pre_diff_second=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$pre_diff_failure \
  run_sweep_args --target pre-diff-probe)
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$pre_diff_second"

# Inline ppx_expect promotion compares the checked-in source directly with an
# _build .corrected file. That resolved unified-diff header is proof of the
# failed baseline even though the first operand is neither under _build nor
# named *.expected.
inline_failure='File "test/inline_expect.ml", line 1, characters 0-0:
diff --git a/test/inline_expect.ml b/_build/default/test/inline_expect.ml.corrected'
inline_first=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$inline_failure \
  run_sweep_args --target inline-expect-probe)
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$inline_first"
printf 'let%%expect_test _ = print_endline "new" [%%expect {| stale |}]\n' \
  >"$main/test/inline_expect.ml"
git -C "$main" add test/inline_expect.ml
git -C "$main" commit -qm 'attempt inline expectation fix'
git -C "$main" push -q origin master
inline_fix_sha=$(git -C "$main" rev-parse HEAD)
inline_second=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$inline_failure \
  run_sweep_args --target inline-expect-probe)
grep -q "m4-max/cc: REGRESSION OR FIX DID NOT TAKE -- test/inline_expect.ml last changed at $(printf '%s' "$inline_fix_sha" | cut -c1-8) (previous failing copy: $(printf '%s' "$fixture_sha" | cut -c1-8))" \
  <<<"$inline_second"

# An expected fixture merely listed in the failing stanza's deps is not the
# failed diff input. The old all-token extraction records it and makes this
# unrelated edit look like a failed fix on the next identical red.
printf 'changed unrelated fixture\n' >"$main/test/noise.expected"
git -C "$main" add test/noise.expected
git -C "$main" commit -qm 'change unrelated expected dependency'
git -C "$main" push -q origin master
state_after_noise=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$state_failure \
  run_sweep_args --target state-probe)
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$state_after_noise"
absent 'fingerprint moved since the previous failure' <<<"$state_after_noise"

state_green=$(run_sweep_args --target state-probe)
grep -q 'm4-max/cc: incremental-pass' <<<"$state_green"
# A timeout judged nothing and must not erase that green predecessor. This is
# the non-coverage shape that would otherwise make a real regression disappear.
state_unjudged=$(SWEEP_TEST_OPAM_RC=142 SWEEP_TEST_OPAM_OUT='fixture timeout' \
  run_sweep_args --target state-probe)
grep -q 'm4-max/cc: timeout' <<<"$state_unjudged"
state_regression=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$state_failure \
  run_sweep_args --target state-probe)
grep -q 'm4-max/cc: REGRESSION OR FIX DID NOT TAKE -- previous verdict was incremental-pass' \
  <<<"$state_regression"
absent 'fingerprint moved since the previous failure' <<<"$state_regression"
# The green was at this very commit, so there is no range to bisect (gh-ocannl-1375), and the line
# says so rather than print a bisect of one commit against itself.
grep -qx '  m4-max/cc: bisect: none -- the previous pass was at this same commit, so the test or its environment changed, not the code' \
  <<<"$state_regression"
absent 'tools/test-run.sh bisect' <<<"$state_regression"

# Land the exact kind of attempted fix #897 was about. The next sweep resolves
# the new origin/master, finds that the currently failing golden's last-touch
# commit moved, and prints both that commit and the previous failing copy's.
printf 'attempted fix\n' >"$main/test/unit.cc_expected.ml"
git -C "$main" add test/unit.cc_expected.ml
git -C "$main" commit -qm 'attempted golden fix'
git -C "$main" push -q origin master
fix_sha=$(git -C "$main" rev-parse HEAD)
state_after_fix=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$state_failure \
  run_sweep_args --target state-probe)
grep -q "m4-max/cc: REGRESSION OR FIX DID NOT TAKE -- test/unit.cc_expected.ml last changed at $(printf '%s' "$fix_sha" | cut -c1-8) (previous failing copy: $(printf '%s' "$fixture_sha" | cut -c1-8))" \
  <<<"$state_after_fix"
absent 'fingerprint moved since the previous failure' <<<"$state_after_fix"

moved_failure="$state_failure
Error: a different fixture state failure."
state_moved=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$moved_failure \
  run_sweep_args --target state-probe)
grep -q 'm4-max/cc: fingerprint moved since the previous failure at ' <<<"$state_moved"
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$state_moved"

unit_state=$(grep -l "$(printf '^last_verdict\tfail$')" \
  "$state"/unit-state/*state-probe*.state | head -1)
[ -n "$unit_state" ]
[ -f "$unit_state" ]
grep -q '^last_verdict.fail$' "$unit_state"
grep -q "^golden.$fix_sha.test/unit.cc_expected.ml$" "$unit_state"

# A red after a green at an EARLIER commit prints the ready bisect (gh-ocannl-1375): the green's
# commit, this one, and the failing stanzas -- an explicit rule's dune-file site, and a `(test)`
# stanza's golden diff, which names only its `.expected` and maps through its `.exe.output`
# operand. A site no stanza is found for is named as left out. Its own target scope, so the
# cursor above is not this case's predecessor.
bisect_green=$(run_sweep_args --target bisect-probe)
grep -q 'm4-max/cc: incremental-pass' <<<"$bisect_green"
bisect_good=$(git -C "$main" rev-parse HEAD)
printf 'after the green\n' >"$main/test/bisect_range.txt"
git -C "$main" add test/bisect_range.txt
git -C "$main" commit -qm 'a commit inside the bisect range'
git -C "$main" push -q origin master
bisect_bad=$(git -C "$main" rev-parse HEAD)
bisect_failure="$state_failure
File \"test/bisect_probe.expected\", line 1, characters 0-0:
diff --git a/_build/default/test/bisect_probe.expected b/_build/default/test/bisect_probe.exe.output
File \"test/bisect_elsewhere.ml\", line 3, characters 0-5:
Error: a site no stanza names"
bisect_red=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$bisect_failure \
  run_sweep_args --target bisect-probe)
grep -q 'm4-max/cc: REGRESSION OR FIX DID NOT TAKE -- previous verdict was incremental-pass' <<<"$bisect_red"
grep -qxF "  m4-max/cc: bisect on m4-max: OCANNL_BACKEND=cc tools/test-run.sh bisect $bisect_good $bisect_bad @test/runtest-bisect_probe @test/runtest-state-probe" \
  <<<"$bisect_red"
grep -qxF '  m4-max/cc: bisect: left out, no stanza found for: [File "test/bisect_elsewhere.ml", line 3]' \
  <<<"$bisect_red"
absent 'NEW-UNDER-CONFIG' <<<"$bisect_red"

# A stanza added after the green never ran there (gh-ocannl-2607): it is NEW-UNDER-CONFIG, a first
# run in this configuration rather than a regression, and stays out of the bisect, whose good end
# would lack it -- a `(test)` stanza by its dune declaration, whether or not its module is checked
# in (a `select` generates one); an inline expectation by its source. With every failing stanza
# new (the fresh scope), no bisect is offered at all. Beside stanzas the green did run (the mixed
# scope), only those are bisected, an existing inline module by its own alias where both ends
# declare it rather than by its directory's, which would also run the new module beside it. A
# source file declares no alias: late_inline.ml predates its alias's rule, so it is bisected by its
# directory's (#2503 review round 1). Its own directory, so the fixtures reading test/dune by line
# keep their lines.
mkdir -p "$main/test/fresh"
printf 'let%%expect_test _ = print_endline "old" [%%expect {| old |}]\n' \
  >"$main/test/fresh/old_inline.ml"
printf 'let%%expect_test _ = print_endline "late" [%%expect {| late |}]\n' \
  >"$main/test/fresh/late_inline.ml"
printf '(rule\n (alias runtest-old_inline)\n (action (progn)))\n' >"$main/test/fresh/dune"
git -C "$main" add test/fresh/old_inline.ml test/fresh/late_inline.ml test/fresh/dune
git -C "$main" commit -qm 'two inline modules, one with its own alias, before the greens'
git -C "$main" push -q origin master
fresh_green=$(run_sweep_args --target fresh-probe)
grep -q 'm4-max/cc: incremental-pass' <<<"$fresh_green"
mixed_green=$(run_sweep_args --target fresh-mixed-probe)
grep -q 'm4-max/cc: incremental-pass' <<<"$mixed_green"
fresh_good=$(git -C "$main" rev-parse HEAD)
fresh_good_short=$(printf '%s' "$fresh_good" | cut -c1-8)
printf 'let () = print_endline "fresh"\n' >"$main/test/fresh/fresh_probe.ml"
printf 'let%%expect_test _ = print_endline "new" [%%expect {| new |}]\n' \
  >"$main/test/fresh/fresh_inline.ml"
printf '(test\n (name fresh_probe))\n(test\n (name fresh_select))\n(rule\n (alias runtest-late_inline)\n (action (progn)))\n' \
  >>"$main/test/fresh/dune"
git -C "$main" add test/fresh/fresh_probe.ml test/fresh/fresh_inline.ml test/fresh/dune
git -C "$main" commit -qm 'add tests the green never ran'
git -C "$main" push -q origin master
fresh_bad=$(git -C "$main" rev-parse HEAD)
fresh_failure='File "test/fresh/fresh_probe.expected", line 1, characters 0-0:
diff --git a/_build/default/test/fresh/fresh_probe.expected b/_build/default/test/fresh/fresh_probe.exe.output
File "test/fresh/fresh_select.expected", line 1, characters 0-0:
diff --git a/_build/default/test/fresh/fresh_select.expected b/_build/default/test/fresh/fresh_select.exe.output
File "test/fresh/fresh_inline.ml", line 1, characters 0-0:
diff --git a/test/fresh/fresh_inline.ml b/_build/default/test/fresh/fresh_inline.ml.corrected'
fresh_new() { # what
  printf '  m4-max/cc: NEW-UNDER-CONFIG: %s -- absent at the previous pass %s, so this is its first run in this configuration, not a regression; no bisect range' \
    "$1" "$fresh_good_short"
}
fresh_red=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$fresh_failure \
  run_sweep_args --target fresh-probe)
grep -qxF "$(fresh_new @test/fresh/runtest-fresh_probe)" <<<"$fresh_red"
grep -qxF "$(fresh_new @test/fresh/runtest-fresh_select)" <<<"$fresh_red"
grep -qxF "$(fresh_new 'test/fresh/fresh_inline.ml (inline)')" <<<"$fresh_red"
grep -qxF '  m4-max/cc: bisect: none -- every failing stanza is NEW-UNDER-CONFIG, so the red is first runs, not a regression since the previous pass' \
  <<<"$fresh_red"
absent 'tools/test-run.sh bisect' <<<"$fresh_red"
mixed_red=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
$fresh_failure
File \"test/fresh/old_inline.ml\", line 1, characters 0-0:
diff --git a/test/fresh/old_inline.ml b/_build/default/test/fresh/old_inline.ml.corrected
File \"test/fresh/late_inline.ml\", line 1, characters 0-0:
diff --git a/test/fresh/late_inline.ml b/_build/default/test/fresh/late_inline.ml.corrected" \
  run_sweep_args --target fresh-mixed-probe)
grep -qxF "$(fresh_new @test/fresh/runtest-fresh_probe)" <<<"$mixed_red"
grep -qxF "$(fresh_new 'test/fresh/fresh_inline.ml (inline)')" <<<"$mixed_red"
grep -qxF "  m4-max/cc: bisect on m4-max: OCANNL_BACKEND=cc tools/test-run.sh bisect $fresh_good $fresh_bad @test/runtest-state-probe @test/fresh/runtest @test/fresh/runtest-old_inline" \
  <<<"$mixed_red"

# Two complete forced units expose only the INTERSECTION of their skip sets.
# The three absent backends keep this a potential finding rather than a failure:
# one of them may have evaluated the common claim. A per-backend-only marker
# must not leak into the report merely because it occurred somewhere. A skip
# whose gate belongs to the environment occurs in both logs too. These two
# backends share one box, so they prove no cross-box fact and environment
# aggregation stays explicitly insufficient. (cc and metal: multidev_cc runs on
# minix, which this harness never reaches.)
common=$'SKIPPED on fixture (vacuous): common unevaluated claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tcommon unevaluated claim'
cc_only=$'SKIPPED on fixture (vacuous): cc-only unevaluated claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tcc-only unevaluated claim'
metal_only=$'SKIPPED on fixture (vacuous): metal-only unevaluated claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tmetal-only unevaluated claim'
environment=$'SKIPPED on fixture gate (vacuous): environment-gated claim\nOCANNL_TOOL_VERDICT_SKIP\tenvironment\tfixture.exe\tenvironment-gated claim'
outside=$'SKIPPED on external matrix (vacuous): independently-covered claim\nOCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\tindependently-covered claim\tci-step:ci.yml:test/operations/runtest-fixture:Trace leg'
outside_job=$'SKIPPED on POSIX (vacuous): windows-only claim\nOCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\twindows-only claim\tci-job:ci.yml:run:windows-latest:runtest:test/operations/runtest-fixture'
cc_unit_log=$common$'\n'$cc_only$'\n'$environment$'\n'$outside$'\n'$outside_job
metal_unit_log=$common$'\n'$metal_only$'\n'$environment$'\n'$outside$'\n'$outside_job
coverage=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  run_sweep_args --force --only cc --only metal)
coverage_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$coverage" | tail -1)
[ -f "$coverage_report" ]
grep -q '^status: partial (2 of 5 known backends completed)$' "$coverage_report"
grep -q '^missing backends: cuda, hip, multidev_cc$' "$coverage_report"
grep -q '^POTENTIAL: skipped on every completed backend: fixture.exe: common unevaluated claim$' \
  "$coverage_report"
absent 'cc-only unevaluated claim' "$coverage_report"
absent 'metal-only unevaluated claim' "$coverage_report"
absent 'environment-gated claim' "$coverage_report"
# An outside-sweep claim joins neither finding set; the report names its owner
# (gh-ocannl-926), once however many units recorded it.
absent 'skipped on every completed backend: fixture.exe: independently-covered claim' "$coverage_report"
[ "$(grep -c 'independently-covered claim' "$coverage_report")" -eq 1 ]
grep -qxF 'outside the sweep: fixture.exe: independently-covered claim -- owned by ci-step:ci.yml:test/operations/runtest-fixture:Trace leg' \
  "$coverage_report"
absent 'skipped on every completed backend: fixture.exe: windows-only claim' "$coverage_report"
[ "$(grep -c 'windows-only claim' "$coverage_report")" -eq 1 ]
grep -qxF 'outside the sweep: fixture.exe: windows-only claim -- owned by ci-job:ci.yml:run:windows-latest:runtest:test/operations/runtest-fixture' \
  "$coverage_report"
grep -q '^completed boxes: m4-max$' "$coverage_report"
grep -q '^missing boxes: minix, rog-nv$' "$coverage_report"
grep -q '^environment status: insufficient (1 of 3 declared boxes completed; need at least 2 unless the matrix is complete)$' \
  "$coverage_report"
grep -q '^environment result: NOT AGGREGATED$' "$coverage_report"

# The verdict and each finding must reach the sweep's OWN summary, not only the
# report file: the scheduled routine's notification path quotes sweep output,
# and a zero-coverage claim that lives only behind the report path is one no
# human reads (gh-ocannl-792). Indented, so the `skip coverage:` pointer line
# stays the one line the path is extracted from -- which the extraction above
# already proved. Per-backend-only and environment-gated claims must not reach
# the summary either, for the same reason they stay out of the report.
grep -q '^  result: POTENTIAL -- 1 claim(s) skipped on every completed backend; absent backends remain unknown$' \
  <<<"$coverage"
grep -q '^  POTENTIAL: skipped on every completed backend: fixture.exe: common unevaluated claim$' \
  <<<"$coverage"
absent 'cc-only unevaluated claim' <<<"$coverage"
absent 'metal-only unevaluated claim' <<<"$coverage"
absent 'environment-gated claim' <<<"$coverage"
absent 'independently-covered claim' <<<"$coverage"

# The same fixture with a hostile backend in the AMBIENT environment. This is
# the harness's own running condition: the sweep runs a unit's tests as
# `OCANNL_BACKEND=<backend> opam exec -- dune build ...`, so the launcher's
# choice of backend is exported into every test action of that unit, this one
# included. It used to reach the nested sweep, whose forced-clean leg names no
# backend of its own -- so the fake opam answered the AMBIENT one and wrote the
# cc unit's skip records into the multidev_cc unit's log (both were local
# then), turning the intersection this exists to take into a union
# (gh-ocannl-893). The ambient
# value names a backend NEITHER selected unit runs, carrying a claim of its own:
# a leak then appears in both units' logs and grows the intersection, so what is
# pinned is that the nested sweep answers only the backends the SWEEP selected,
# not merely that these two particular ones survive.
#
# The aggregation is compared rather than restated: the clean run's findings are
# already pinned to their exact text above, and their extraction is an errexit
# assignment that fails loudly on no match -- so an empty pair cannot agree
# vacuously, which is the failure mode a comparison invites.
leaked=$'SKIPPED on fixture (vacuous): leaked-ambient claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tleaked-ambient claim'
coverage_findings=$(grep -E '^  (result|FAIL|POTENTIAL): ' <<<"$coverage")
hostile=$(OCANNL_BACKEND=multidev_cc \
  SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  SWEEP_TEST_OPAM_OUT_MULTIDEV_CC=$leaked \
  run_sweep_args --force --only cc --only metal)
[ "$(grep -E '^  (result|FAIL|POTENTIAL): ' <<<"$hostile")" = "$coverage_findings" ]


# A single-backend forced run cannot aggregate, and its summary says so through
# the same channel rather than staying silent about the report it wrote.
grep -q '^  result: NOT AGGREGATED$' <<<"$forced"

# Hatched claims' bypass rates (gh-ocannl-996). A claim that executed and took
# its run-time hatch prints the row a check prints; its BYPASS and CHECKED
# records, written by the real Verdict through the replaying fixture, are what
# the sweep turns into a rate per unit. The two units here reach the same two
# claims: one is bypassed on both -- the run checked it nowhere, an UNVERIFIED
# finding -- the other checked on cc and bypassed on metal. A record kind the
# skip aggregator does not judge must not move the skip coverage either, which
# the unchanged POTENTIAL finding of the run above pins.
hatch_bypass=$'BYPASSED (queued window contended): always-bypassed claim\nOCANNL_TOOL_VERDICT_BYPASS\tqueued window contended\tfixture.exe\talways-bypassed claim'
hatch_checked=$'OCANNL_TOOL_VERDICT_CHECKED\tqueued window contended\tfixture.exe\tsometimes-checked claim'
hatch_bypassed_too=$'BYPASSED (queued window dispersed): sometimes-checked claim\nOCANNL_TOOL_VERDICT_BYPASS\tqueued window dispersed\tfixture.exe\tsometimes-checked claim'
bypass_rates=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_sweep_args --force --only cc --only metal)
bypass_report=$(sed -n 's/^bypass rates: .* -- //p' <<<"$bypass_rates" | tail -1)
[ -f "$bypass_report" ]
grep -q '^bypass rates for [0-9a-f]* (forced execution)$' "$bypass_report"
grep -qxF 'm4-max/cc: 1 of 2 hatched claim reach(es) bypassed (50%), 1 checked' "$bypass_report"
grep -qxF '  bypassed 1 of 1 (100%): fixture.exe: always-bypassed claim [queued window contended]' \
  "$bypass_report"
absent 'bypassed [0-9]* of [0-9]* ([0-9]*%): fixture.exe: sometimes-checked claim \[queued window contended\]' \
  "$bypass_report"
grep -qxF 'm4-max/metal: 2 of 2 hatched claim reach(es) bypassed (100%), 0 checked' "$bypass_report"
grep -qxF '  bypassed 1 of 1 (100%): fixture.exe: sometimes-checked claim [queued window dispersed]' \
  "$bypass_report"
grep -qxF 'result: UNVERIFIED -- 1 hatched claim(s) bypassed on every unit that reached them' \
  "$bypass_report"
grep -qxF 'UNVERIFIED: bypassed on every unit that reached it: fixture.exe: always-bypassed claim (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  "$bypass_report"
absent 'UNVERIFIED: .*sometimes-checked claim' "$bypass_report"
# The verdict, every unit's rate and each finding reach the sweep's own summary,
# indented under the pointer line the path is extracted from.
grep -qxF "bypass rates: UNVERIFIED -- 1 hatched claim(s) bypassed on every unit that reached them -- $bypass_report" \
  <<<"$bypass_rates"
grep -qxF '  m4-max/metal: 2 of 2 hatched claim reach(es) bypassed (100%), 0 checked' <<<"$bypass_rates"
grep -qxF '  UNVERIFIED: bypassed on every unit that reached it: fixture.exe: always-bypassed claim (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$bypass_rates"
[ "$(grep -E '^  (result|FAIL|POTENTIAL): ' <<<"$bypass_rates")" = "$coverage_findings" ]

# An incremental unit is a rate over the actions it ran, so it is reported
# where the skip intersection refuses it; a run checking every hatched claim it
# reached reads CLEAR, and is told apart from the all-bypassed metal unit above
# by its own line, not by an absence.
bypass_incremental=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_sweep_args --only cc)
grep -q '^skip coverage: not aggregated (requires --force with no --target)$' <<<"$bypass_incremental"
grep -q '^bypass rates: CLEAR -- every hatched claim reached was checked on some unit -- ' \
  <<<"$bypass_incremental"
grep -qxF '  m4-max/cc: 0 of 1 hatched claim reach(es) bypassed (0%), 1 checked' <<<"$bypass_incremental"
grep -q '^bypass rates for [0-9a-f]* (incremental execution)$' \
  "$(sed -n 's/^bypass rates: .* -- //p' <<<"$bypass_incremental" | tail -1)"
# A unit that ran its actions but reached no hatched claim has a row of its own in
# the summary, told apart from a unit with no records at all: an incremental unit
# whose every action was cached wrote none, which is its ordinary state and is
# silent, never reported as lost evidence.
bypass_none=$(SWEEP_TEST_OPAM_OUT_CC=$common run_sweep_args --only cc)
grep -q '^bypass rates: CLEAR -- no hatched claim was reached -- ' <<<"$bypass_none"
grep -qxF '  m4-max/cc: no hatched claim reached' <<<"$bypass_none"
bypass_cached=$(SWEEP_TEST_OPAM_NO_RECORDS=1 SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_sweep_args --only cc)
grep -q "^bypass rates: not aggregated (no unit's verdict records were staged)$" <<<"$bypass_cached"
absent 'evidence unavailable' <<<"$bypass_cached"
# A scoped run stages no unit's records, and says so rather than staying silent.
grep -q '^bypass rates: not aggregated (requires no --target)$' <<<"$(run_sweep_args --target bypass-probe)"

# The aggregator's own contract, over records the real Verdict wrote. A unit
# with no hatched claim reached says so; a malformed hatched record, a record
# before any action header and an input with no header at all are refused
# (exit 2) rather than read as nothing bypassed, and so is a header truncated
# before its executable and directory; a newer record kind passes.
bypasses=$(dirname "$sweep")/aggregate-bypasses.sh
hatched_records() { # out text
  local dir
  dir=$(mktemp -d "$tmp/hatched.XXXXXX")
  printf '%s\n' "$2" | OCANNL_TOOL_VERDICT_RECORDS=$dir "$verdict_probe" replay >/dev/null 2>&1
  cat "$dir"/*.tsv >"$1"
}
hatched_records "$tmp/hatched-bypass.records" "$hatch_bypass"
hatched_records "$tmp/hatched-none.records" "$common"
grep -q "^OCANNL_TOOL_VERDICT_BYPASS$(printf '\t')queued window contended$(printf '\t')verdict_skip_probe.exe$(printf '\t')always-bypassed claim$" \
  "$tmp/hatched-bypass.records"
absent 'OCANNL_TOOL_VERDICT_EVALUATED' "$tmp/hatched-bypass.records"
direct_rates=$("$bypasses" --run a/cc "$tmp/hatched-bypass.records" --run b/cc "$tmp/hatched-none.records")
grep -qxF 'b/cc: no hatched claim reached' <<<"$direct_rates"
grep -qxF 'UNVERIFIED: bypassed on every unit that reached it: verdict_skip_probe.exe: always-bypassed claim (a/cc 1 of 1)' \
  <<<"$direct_rates"
# One claim taking two hatches in one unit joins them in the order taken: the
# second entry of the join, which mawk once rendered with a leading separator
# on the first (the in-test inside the assignment), on every box's awk.
hatched_records "$tmp/hatched-two.records" "$hatch_bypass"$'\n'$'OCANNL_TOOL_VERDICT_BYPASS\tqueued window dispersed\tfixture.exe\talways-bypassed claim'
grep -qxF '  bypassed 2 of 2 (100%): verdict_skip_probe.exe: always-bypassed claim [queued window contended; queued window dispersed]' \
  <<<"$("$bypasses" --run a/cc "$tmp/hatched-two.records")"
grep -qxF 'result: CLEAR -- no hatched claim was reached' \
  <<<"$("$bypasses" --run b/cc "$tmp/hatched-none.records")"
printf 'OCANNL_TOOL_VERDICT_FUTURE\tsomething\n' >>"$tmp/hatched-none.records"
"$bypasses" --run b/cc "$tmp/hatched-none.records" >/dev/null
cp "$tmp/hatched-bypass.records" "$tmp/hatched-short.records"
printf 'OCANNL_TOOL_VERDICT_BYPASS\tqueued window contended\tverdict_skip_probe.exe\n' \
  >>"$tmp/hatched-short.records"
grep -v '^OCANNL_TOOL_VERDICT_ACTION' "$tmp/hatched-bypass.records" >"$tmp/hatched-legacy.records"
{
  printf 'OCANNL_TOOL_VERDICT_ACTION\t\n'
  cat "$tmp/hatched-legacy.records"
} >"$tmp/hatched-truncated.records"
for refused in hatched-short hatched-legacy hatched-truncated; do
  set +e
  refused_err=$("$bypasses" --run a/cc "$tmp/$refused.records" 2>&1 >/dev/null)
  refused_rc=$?
  set -e
  [ "$refused_rc" -eq 2 ]
  grep -q '^aggregate-bypasses: cannot read compatible verdict records for a/cc from ' <<<"$refused_err"
done
set +e
"$bypasses" --run a/cc "$tmp/hatched-bypass.records" --run a/cc "$tmp/hatched-bypass.records" \
  >/dev/null 2>"$tmp/bypass-dup.err"
bypass_dup_rc=$?
set -e
[ "$bypass_dup_rc" -eq 2 ]
grep -q "^aggregate-bypasses: duplicate unit 'a/cc'$" "$tmp/bypass-dup.err"

# Cross-sweep streak detection (gh-ocannl-2424): tools/sweep-streaks.sh compares
# saved *-skip-coverage.txt and *-bypass-rates.txt reports and flags trailing
# consecutive streaks of (a) a claim skipped on every box (or every known
# backend), (b) a unit at 100% bypass (exact B == R && C == 0, never rounded %),
# and (c) an UNVERIFIED claim. Default threshold N = 3; single-night cases stay
# quiet.
streaks=$(dirname "$sweep")/sweep-streaks.sh
[ -x "$streaks" ]
mkdir -p "$tmp/streaks"

# Build real saved reports from aggregate-skips.sh and aggregate-bypasses.sh.
# Skip report with complete backend + box FAIL (every declared box):
records_of "$verdict_probe" "$tmp/streaks/cc-skip.records" cc
records_of "$verdict_probe" "$tmp/streaks/metal-skip.records" metal
records_of "$verdict_probe" "$tmp/streaks/cc-pass.records" cc execute-environment
set +e
"$aggregate" --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/streaks/cc-skip.records" \
  --run metal m4-max "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/skip-fail-1.txt"
[ "$?" -eq 1 ]
# Second FAIL report using --unswept-box wording ("every required sweep box") so
# streak continuity across gh-ocannl-1832's wording shift is pinned.
{
  printf 'skip coverage for deadbeef (@runtest + @train; forced execution)\n'
  "$aggregate" --known cc --known metal --known-box m4-max --unswept-box m4-pro \
    --run cc m4-max "$tmp/streaks/cc-skip.records" \
    --run metal m4-max "$tmp/streaks/metal-skip.records"
} >"$tmp/streaks/skip-fail-2.txt"
[ "$?" -eq 1 ]
set -e
cp "$tmp/streaks/skip-fail-2.txt" "$tmp/streaks/skip-fail-3.txt"

# Complete-matrix PASS skip report (environment executed on cc; backend claim still
# absent when metal does not skip it — build a clean PASS report for both).
"$aggregate" --known cc --known-box m4-max \
  --run cc m4-max "$tmp/streaks/cc-pass.records" \
  >"$tmp/streaks/skip-pass-box.txt"
# Partial skip report with POTENTIAL on the same box claim (missing rog-nv) and
# partial CLEAR skip report (box executed the env claim). Both complete the two
# known backends (cc, metal), so aggregate-skips exits 1 on the backend FAIL
# while reporting partial box status.
set +e
"$aggregate" --known cc --known metal --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/streaks/cc-skip.records" \
  --run metal minix "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/skip-partial-pot.txt"
[ "$?" -eq 1 ]
"$aggregate" --known cc --known metal --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/streaks/cc-pass.records" \
  --run metal minix "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/skip-partial-clear-box.txt"
[ "$?" -eq 1 ]
set -e
# Also a purely partial skip report (neither backend nor box complete -> exit 0)
# to pin that partial-only sequences never alert on either dimension.
"$aggregate" --known cc --known metal --known cuda --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/streaks/cc-skip.records" \
  --run metal minix "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/skip-partial-both.txt"
# Legacy pre-environment skip report (no completed boxes / environment section).
cat >"$tmp/streaks/skip-legacy-fail.txt" <<'LEGACY'
completed backends: cc, metal
missing backends: <none>
status: complete (2 of 2 known backends completed)
result: FAIL -- 1 claim(s) skipped on every known backend
FAIL: skipped on every known backend: verdict_skip_probe.exe: common unevaluated claim
LEGACY

# Bypass reports:
# 1) both a 100%-bypassed unit (m4-max/metal) and an UNVERIFIED claim (with parens
#    in its claim label, to pin reach-list stripping).
hatch_paren_bypass=$'BYPASSED (queued window contended): timing bound (median < 2x)\nOCANNL_TOOL_VERDICT_BYPASS\tqueued window contended\tfixture.exe\ttiming bound (median < 2x)'
hatched_records "$tmp/streaks/b-cc-half.records" "$hatch_paren_bypass"$'\n'"$hatch_checked"
hatched_records "$tmp/streaks/b-metal-full.records" "$hatch_paren_bypass"$'\n'"$hatch_bypassed_too"
hatched_records "$tmp/streaks/b-cc-clear.records" "$hatch_checked"
hatched_records "$tmp/streaks/b-none.records" "$common"
{
  printf 'bypass rates for deadbeef (forced execution)\n'
  "$bypasses" --run m4-max/cc "$tmp/streaks/b-cc-half.records" \
    --run m4-max/metal "$tmp/streaks/b-metal-full.records"
} >"$tmp/streaks/bypass-hit-1.txt"
cp "$tmp/streaks/bypass-hit-1.txt" "$tmp/streaks/bypass-hit-2.txt"
cp "$tmp/streaks/bypass-hit-1.txt" "$tmp/streaks/bypass-hit-3.txt"
"$bypasses" --run m4-max/cc "$tmp/streaks/b-cc-clear.records" \
  --run m4-max/metal "$tmp/streaks/b-cc-clear.records" \
  >"$tmp/streaks/bypass-clear.txt"
"$bypasses" --run m4-max/cc "$tmp/streaks/b-none.records" \
  --run m4-max/metal "$tmp/streaks/b-none.records" \
  >"$tmp/streaks/bypass-none.txt"
# Independent dimensions:
# - m4-max/metal at 100% bypass while every claim is checked on m4-max/cc (CLEAR, no UNVERIFIED)
hatched_records "$tmp/streaks/b-metal-only-sometimes.records" "$hatch_bypassed_too"
"$bypasses" --run m4-max/cc "$tmp/streaks/b-cc-clear.records" \
  --run m4-max/metal "$tmp/streaks/b-metal-only-sometimes.records" \
  >"$tmp/streaks/bypass-unit-only-1.txt"
cp "$tmp/streaks/bypass-unit-only-1.txt" "$tmp/streaks/bypass-unit-only-2.txt"
# - UNVERIFIED claim while every unit is at 50% (no unit at 100%)
"$bypasses" --run m4-max/cc "$tmp/streaks/b-cc-half.records" \
  --run m4-max/metal "$tmp/streaks/b-cc-half.records" \
  >"$tmp/streaks/bypass-unver-only-1.txt"
cp "$tmp/streaks/bypass-unver-only-1.txt" "$tmp/streaks/bypass-unver-only-2.txt"
# - Rounded 100% (199 of 200 bypassed, 1 checked): must clear, NOT advance 100% streak.
cat >"$tmp/streaks/bypass-rounded-100.txt" <<'ROUNDED'
units: m4-max/metal
m4-max/metal: 199 of 200 hatched claim reach(es) bypassed (100%), 1 checked
  bypassed 199 of 200 (100%): fixture.exe: noisy claim [queued window contended]
result: CLEAR -- every hatched claim reached was checked on some unit
ROUNDED

# Single-night skip + bypass report: never alerts (at --min-streak 2 or default 3).
single_streak=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt")
grep -qxF 'min-streak: 2' <<<"$single_streak"
grep -qxF 'skip reports: 1' <<<"$single_streak"
grep -qxF 'bypass reports: 1' <<<"$single_streak"
grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps' <<<"$single_streak"
absent '^STREAK:' <<<"$single_streak"

# Planted 2-night streak in two saved skip reports and two saved bypass reports
# (--min-streak 2): reports all 4 streak kinds and exits 1.
set +e
two_streak=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt")
two_streak_rc=$?
set -e
[ "$two_streak_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 4 streak(s) reached 2 consecutive sweeps' <<<"$two_streak"
grep -qxF 'STREAK: skipped on every box (2 consecutive sweeps): verdict_skip_probe.exe: common environment-gated claim' \
  <<<"$two_streak"
grep -qxF 'STREAK: skipped on every known backend (2 consecutive sweeps): verdict_skip_probe.exe: common unevaluated claim' \
  <<<"$two_streak"
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  <<<"$two_streak"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$two_streak"

# Default threshold N = 3: 2 consecutive nights stay CLEAR; 3 consecutive nights ALERT.
two_default=$("$streaks" \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt")
grep -qxF 'min-streak: 3' <<<"$two_default"
grep -qxF 'result: CLEAR -- no streak reached 3 consecutive sweeps' <<<"$two_default"
absent '^STREAK:' <<<"$two_default"

set +e
three_default=$("$streaks" \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt" \
  --skip-report "$tmp/streaks/skip-fail-3.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-3.txt")
three_default_rc=$?
set -e
[ "$three_default_rc" -eq 1 ]
grep -qxF 'min-streak: 3' <<<"$three_default"
grep -qxF 'result: ALERT -- 4 streak(s) reached 3 consecutive sweeps' <<<"$three_default"
grep -qxF 'STREAK: skipped on every box (3 consecutive sweeps): verdict_skip_probe.exe: common environment-gated claim' \
  <<<"$three_default"
grep -qxF 'STREAK: unit at 100% bypass (3 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  <<<"$three_default"

# Independent bypass dimensions: 100%-unit without UNVERIFIED, and UNVERIFIED without 100%-unit.
set +e
unit_only_out=$("$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-unit-only-1.txt" \
  --bypass-report "$tmp/streaks/bypass-unit-only-2.txt")
unit_only_rc=$?
unver_only_out=$("$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-unver-only-1.txt" \
  --bypass-report "$tmp/streaks/bypass-unver-only-2.txt")
unver_only_rc=$?
set -e
[ "$unit_only_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 1 streak(s) reached 2 consecutive sweeps' <<<"$unit_only_out"
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (1 of 1 bypassed, 0 checked)' \
  <<<"$unit_only_out"
absent 'UNVERIFIED' <<<"$unit_only_out"
[ "$unver_only_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 1 streak(s) reached 2 consecutive sweeps' <<<"$unver_only_out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$unver_only_out"
absent 'unit at 100% bypass' <<<"$unver_only_out"

# Reset and inconclusive controls:
# - Intervening rounded 100% (199/200, 1 checked) clears the 100% unit streak.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-rounded-100.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'
# - Intervening CLEAR breaks both unit-100% and UNVERIFIED streaks.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-clear.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'
# - Intervening no-hatched-reached is inconclusive: preserves streak without incrementing.
set +e
bypass_gap=$("$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-none.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt")
bypass_gap_rc=$?
set -e
[ "$bypass_gap_rc" -eq 1 ]
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  <<<"$bypass_gap"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$bypass_gap"
# - Trailing inconclusive report does NOT alert.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt" \
  --bypass-report "$tmp/streaks/bypass-none.txt" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'
# - Skip resets & partial rules:
#   PASS breaks box streak; partial(CLEAR on box) ALSO breaks box streak because a completed box evaluated it.
set +e
pass_box_check=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-pass-box.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt")
pass_box_rc=$?
set -e
[ "$pass_box_rc" -eq 1 ]
grep -qxF 'STREAK: skipped on every known backend (2 consecutive sweeps): verdict_skip_probe.exe: common unevaluated claim' \
  <<<"$pass_box_check"
absent 'skipped on every box' <<<"$pass_box_check"
set +e
partial_clear_check=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-partial-clear-box.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt")
partial_clear_rc=$?
set -e
[ "$partial_clear_rc" -eq 1 ]
absent 'skipped on every box' <<<"$partial_clear_check"
#   Intervening partial(POTENTIAL) preserves FAIL streak without incrementing; partial alone never alerts.
set +e
partial_gap=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-partial-pot.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt")
partial_gap_rc=$?
set -e
[ "$partial_gap_rc" -eq 1 ]
grep -qxF 'STREAK: skipped on every box (2 consecutive sweeps): verdict_skip_probe.exe: common environment-gated claim' \
  <<<"$partial_gap"
cp "$tmp/streaks/skip-partial-both.txt" "$tmp/streaks/skip-partial-both-2.txt"
"$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-partial-both.txt" \
  --skip-report "$tmp/streaks/skip-partial-both-2.txt" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'
#   Trailing partial(POTENTIAL) on both dimensions does not alert.
"$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt" \
  --skip-report "$tmp/streaks/skip-partial-both.txt" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'
#   Legacy pre-environment skip report accepted; backend dimension still participates.
set +e
legacy_out=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-legacy-fail.txt" \
  --skip-report "$tmp/streaks/skip-fail-1.txt")
legacy_rc=$?
set -e
[ "$legacy_rc" -eq 1 ]
grep -qxF 'STREAK: skipped on every known backend (2 consecutive sweeps): verdict_skip_probe.exe: common unevaluated claim' \
  <<<"$legacy_out"
absent 'skipped on every box' <<<"$legacy_out"

# Directory discovery (--logs-dir, --up-to) and ignoring non-stamp / stray files.
mkdir -p "$tmp/streaks/logs-dir"
cp "$tmp/streaks/skip-fail-1.txt" "$tmp/streaks/logs-dir/20261124T050000Z-skip-coverage.txt"
cp "$tmp/streaks/skip-fail-2.txt" "$tmp/streaks/logs-dir/20261125T050000Z-skip-coverage.txt"
cp "$tmp/streaks/skip-fail-3.txt" "$tmp/streaks/logs-dir/20261126T050000Z-skip-coverage.txt"
cp "$tmp/streaks/bypass-hit-1.txt" "$tmp/streaks/logs-dir/20261124T050000Z-bypass-rates.txt"
cp "$tmp/streaks/bypass-hit-2.txt" "$tmp/streaks/logs-dir/20261125T050000Z-bypass-rates.txt"
cp "$tmp/streaks/bypass-hit-3.txt" "$tmp/streaks/logs-dir/20261126T050000Z-bypass-rates.txt"
printf 'not a report\n' >"$tmp/streaks/logs-dir/not-a-stamp-skip-coverage.txt"
printf 'stage\n' >"$tmp/streaks/logs-dir/20261126T050000Z-skip-coverage.txt.stage.99"
"$streaks" --logs-dir "$tmp/streaks/logs-dir" --up-to 20261125T050000Z \
  | grep -qxF 'result: CLEAR -- no streak reached 3 consecutive sweeps'
set +e
dir_alert=$("$streaks" --logs-dir "$tmp/streaks/logs-dir" --up-to 20261126T050000Z)
dir_alert_rc=$?
set -e
[ "$dir_alert_rc" -eq 1 ]
grep -qxF 'skip reports: 3' <<<"$dir_alert"
grep -qxF 'bypass reports: 3' <<<"$dir_alert"
grep -qxF 'result: ALERT -- 4 streak(s) reached 3 consecutive sweeps' <<<"$dir_alert"
mkdir -p "$tmp/streaks/empty-dir"
"$streaks" --logs-dir "$tmp/streaks/empty-dir" \
  | grep -qxF 'result: NOT CHECKED -- no skip or bypass reports supplied'

# Fail-closed refusals (exit 2): bad CLI, malformed skip reports, malformed bypass reports, unwritable stdout.
printf '' >"$tmp/streaks/bad-empty.txt"
printf 'garbage line\n' >"$tmp/streaks/bad-garbage.txt"
grep -v '^FAIL:' "$tmp/streaks/skip-fail-1.txt" >"$tmp/streaks/bad-skip-count.txt"
sed '/^environment result:/,$d' "$tmp/streaks/skip-fail-1.txt" >"$tmp/streaks/bad-skip-trunc-env.txt"
sed 's/2 of 2 hatched/2 of 3 hatched/' "$tmp/streaks/bypass-hit-1.txt" >"$tmp/streaks/bad-bypass-math.txt"
sed 's/(100%)/(99%)/' "$tmp/streaks/bypass-hit-1.txt" >"$tmp/streaks/bad-bypass-pct.txt"
grep -v '^  bypassed ' "$tmp/streaks/bypass-hit-1.txt" >"$tmp/streaks/bad-bypass-detail.txt"
grep -v '^UNVERIFIED:' "$tmp/streaks/bypass-hit-1.txt" >"$tmp/streaks/bad-bypass-unver-count.txt"
for bad_skip in bad-empty bad-garbage bad-skip-count bad-skip-trunc-env; do
  set +e
  bad_err=$("$streaks" --skip-report "$tmp/streaks/$bad_skip.txt" 2>&1 >/dev/null)
  bad_rc=$?
  set -e
  [ "$bad_rc" -eq 2 ]
  grep -q '^sweep-streaks: malformed skip report ' <<<"$bad_err"
done
for bad_bypass in bad-empty bad-garbage bad-bypass-math bad-bypass-pct bad-bypass-detail bad-bypass-unver-count; do
  set +e
  bad_err=$("$streaks" --bypass-report "$tmp/streaks/$bad_bypass.txt" 2>&1 >/dev/null)
  bad_rc=$?
  set -e
  [ "$bad_rc" -eq 2 ]
  grep -q '^sweep-streaks: malformed bypass report ' <<<"$bad_err"
done
for bad_cli in "--min-streak 1" "--min-streak abc" "--up-to 20261125T050000Z" "--unknown"; do
  set +e
  # shellcheck disable=SC2086
  "$streaks" $bad_cli >/dev/null 2>"$tmp/streaks/cli.err"
  bad_cli_rc=$?
  set -e
  [ "$bad_cli_rc" -eq 2 ]
  grep -q '^sweep-streaks: ' "$tmp/streaks/cli.err"
done
set +e
"$streaks" --skip-report "$tmp/streaks/skip-fail-1.txt" --skip-report "$tmp/streaks/skip-fail-1.txt" \
  >/dev/null 2>"$tmp/streaks/dup.err"
[ "$?" -eq 2 ]
"$streaks" --logs-dir "$tmp/streaks/logs-dir" --skip-report "$tmp/streaks/skip-fail-1.txt" \
  >/dev/null 2>"$tmp/streaks/mix.err"
[ "$?" -eq 2 ]
# Unwritable stdout must exit 2 rather than silently succeeding.
"$streaks" --logs-dir "$tmp/streaks/empty-dir" >&- 2>"$tmp/streaks/stdout.err"
[ "$?" -eq 2 ]
# Unset-locale guard (gh-ocannl-2484).
env -u LANG -u LC_ALL LC_CTYPE=UTF-8 "$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt" >/dev/null
[ "$?" -eq 1 ]
set -e

# Historical vs current-stamp malformed handling under --up-to STAMP (gh-ocannl-2554):
# - malformed older report (< STAMP) is treated as inconclusive, emits WARNING:
#   malformed history in stdout + stderr diagnostic, and exits 3 when no streak alerts
# - directory runs without --up-to still fail closed with exit 2
# - malformed current STAMP report exits 2 with empty stdout even when an older
#   report is also malformed (current report validated first).
mkdir -p "$tmp/streaks/hist-err"
printf 'corrupted old report\n' >"$tmp/streaks/hist-err/20261124T050000Z-bypass-rates.txt"
cp "$tmp/streaks/bypass-hit-1.txt" "$tmp/streaks/hist-err/20261125T050000Z-bypass-rates.txt"
set +e
"$streaks" --bypass-logs-dir "$tmp/streaks/hist-err" --up-to 20261125T050000Z \
  >"$tmp/streaks/hist-err.out" 2>"$tmp/streaks/hist-err.err"
hist_rc=$?
set -e
[ "$hist_rc" -eq 3 ]
grep -q '^sweep-streaks: malformed historical bypass report ' "$tmp/streaks/hist-err.err"
grep -qxF 'bypass reports: 1' "$tmp/streaks/hist-err.out"
grep -qxF 'malformed historical reports: 1' "$tmp/streaks/hist-err.out"
grep -qxF 'result: CLEAR WITH WARNINGS -- no streak reached 3 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
  "$tmp/streaks/hist-err.out"
grep -q '^WARNING: malformed history .*20261124T050000Z-bypass-rates.txt (line 1: unexpected line before units)$' \
  "$tmp/streaks/hist-err.out"
set +e
no_upto_err=$("$streaks" --bypass-logs-dir "$tmp/streaks/hist-err" 2>&1 >/dev/null)
no_upto_rc=$?
set -e
[ "$no_upto_rc" -eq 2 ]
grep -q '^sweep-streaks: malformed bypass report .*20261124T050000Z-bypass-rates.txt' <<<"$no_upto_err"
printf 'corrupted current report\n' >"$tmp/streaks/hist-err/20261125T050000Z-bypass-rates.txt"
set +e
"$streaks" --bypass-logs-dir "$tmp/streaks/hist-err" --up-to 20261125T050000Z \
  >"$tmp/streaks/cur-err.out" 2>"$tmp/streaks/cur-err.err"
cur_rc=$?
set -e
[ "$cur_rc" -eq 2 ]
[ ! -s "$tmp/streaks/cur-err.out" ]
grep -q '^sweep-streaks: malformed bypass report .*20261125T050000Z-bypass-rates.txt' "$tmp/streaks/cur-err.err"

# Frozen-format snapshots of the real aggregate-skips.sh and aggregate-bypasses.sh
# report grammars (including rerun header, --unswept-box, outside-sweep owner,
# and UNVERIFIED): catches parser/aggregator grammar drift at test time.
cat >"$tmp/streaks/frozen-skip-1.txt" <<'FROZEN_SKIP'
skip coverage for a1b2c3d4 (@runtest + @train + @slow; forced execution)
red units counted after a clean serial rerun: minix/hip
completed backends: cc, multidev_cc, metal, cuda, hip
missing backends: <none>
status: complete (5 of 5 known backends completed)
result: PASS -- no claim was skipped on every known backend
completed boxes: m4-max, minix, rog-nv
missing boxes: <none>
unswept declared boxes (excluded from required matrix): m4-pro
undeclared boxes (their executions count, their absence does not): tuf
environment status: complete (3 of 3 required sweep boxes completed)
environment result: FAIL -- 1 claim(s) skipped on every required sweep box
FAIL: skipped on every required sweep box: cc_temp_library_sweep.exe: frozen env claim
outside the sweep: cc_backend_trace_name.exe: trace claim -- owned by ci-step:ci.yml:test/operations/runtest-cc_backend_trace_name:Compiler trace leg
FROZEN_SKIP
cp "$tmp/streaks/frozen-skip-1.txt" "$tmp/streaks/frozen-skip-2.txt"
cat >"$tmp/streaks/frozen-bypass-1.txt" <<'FROZEN_BYPASS'
bypass rates for a1b2c3d4 (incremental execution)
units: m4-max/cc, m4-max/metal
m4-max/cc: 1 of 2 hatched claim reach(es) bypassed (50%), 1 checked
  bypassed 1 of 1 (100%): autotune_timing_modes.exe: frozen claim (mode a) [queued window contended]
m4-max/metal: 2 of 2 hatched claim reach(es) bypassed (100%), 0 checked
  bypassed 1 of 1 (100%): autotune_timing_modes.exe: frozen claim (mode a) [queued window contended]
  bypassed 1 of 1 (100%): autotune_timing_modes.exe: other claim [queued window dispersed]
result: UNVERIFIED -- 1 hatched claim(s) bypassed on every unit that reached them
UNVERIFIED: bypassed on every unit that reached it: autotune_timing_modes.exe: frozen claim (mode a) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)
FROZEN_BYPASS
cp "$tmp/streaks/frozen-bypass-1.txt" "$tmp/streaks/frozen-bypass-2.txt"
set +e
frozen_out=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/frozen-skip-1.txt" \
  --skip-report "$tmp/streaks/frozen-skip-2.txt" \
  --bypass-report "$tmp/streaks/frozen-bypass-1.txt" \
  --bypass-report "$tmp/streaks/frozen-bypass-2.txt")
frozen_rc=$?
set -e
[ "$frozen_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 3 streak(s) reached 2 consecutive sweeps' <<<"$frozen_out"
grep -qxF 'STREAK: skipped on every box (2 consecutive sweeps): cc_temp_library_sweep.exe: frozen env claim' <<<"$frozen_out"
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' <<<"$frozen_out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): autotune_timing_modes.exe: frozen claim (mode a) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' <<<"$frozen_out"

# End-to-end sweep.sh integration in an isolated state directory:
# 1) Nights 1 & 2 stay CLEAR under default N = 3; Night 3 alerts on both 100%-bypass
#    unit and UNVERIFIED claim while sweep.sh still exits 0, and publishes .tsv
#    summaries beside both .txt reports.
# 2) Night 4 (--only cc with only sometimes-checked claim) stays CLEAR because
#    always-bypassed claim is cached-unreached (trailing inconclusive) and metal
#    is absent; Night 5 hitting always-bypassed claim again resumes its streak
#    at 4 (proving cached-unreached did not clear it); Night 6 checking
#    always-bypassed claim at 0% bypass clears the streak so Night 7 stays CLEAR
#    under --min-streak 2.
# 3) Scoped --target and cached-no-records sweeps report not checked; invalid
#    OCANNL_TOOL_SWEEP_STREAK_MIN=1 refuses at startup with no run record.

# Machine-readable TSV summaries (gh-ocannl-2553): both aggregators emit
# schema-1 TSV sidecars via --summary (including 0%-bypass checked claims in
# bypass-rates.tsv), sweep-streaks.sh prefers .tsv over .txt without falling
# back on corrupted .tsv, and distinguishes cached-unreached claims from
# 0%-bypass checked ones.
mkdir -p "$tmp/streaks/tsv"
rc=0
"$aggregate" --summary "$tmp/streaks/tsv/skip-fail-1.tsv" \
  --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/streaks/cc-skip.records" \
  --run metal m4-max "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/tsv/skip-fail-1.txt" || rc=$?
[ "$rc" -eq 1 ]
rc=0
"$aggregate" --summary "$tmp/streaks/tsv/skip-fail-2.tsv" \
  --known cc --known metal --known-box m4-max --unswept-box m4-pro \
  --run cc m4-max "$tmp/streaks/cc-skip.records" \
  --run metal m4-max "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/tsv/skip-fail-2.txt" || rc=$?
[ "$rc" -eq 1 ]
rc=0
"$aggregate" --summary "$tmp/streaks/tsv/skip-partial-pot.tsv" \
  --known cc --known metal --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/streaks/cc-skip.records" \
  --run metal minix "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/tsv/skip-partial-pot.txt" || rc=$?
[ "$rc" -eq 1 ]
rc=0
"$aggregate" --summary "$tmp/streaks/tsv/skip-partial-clear-box.tsv" \
  --known cc --known metal --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/streaks/cc-pass.records" \
  --run metal minix "$tmp/streaks/metal-skip.records" \
  >"$tmp/streaks/tsv/skip-partial-clear-box.txt" || rc=$?
[ "$rc" -eq 1 ]
"$aggregate" --summary "$tmp/streaks/tsv/skip-pass-box.tsv" \
  --known cc --known-box m4-max \
  --run cc m4-max "$tmp/streaks/cc-pass.records" \
  >"$tmp/streaks/tsv/skip-pass-box.txt"
"$aggregate" --summary "$tmp/streaks/tsv/skip-zero.tsv" \
  --known cc --known metal >"$tmp/streaks/tsv/skip-zero.txt"
grep -qxF "$(printf 'schema\t1')" "$tmp/streaks/tsv/skip-fail-1.tsv"
grep -qxF "$(printf 'kind\tskip-coverage')" "$tmp/streaks/tsv/skip-fail-1.tsv"
grep -qxF "$(printf 'dimension\tbackend\tcomplete\tFAIL\t2\t2\t1')" "$tmp/streaks/tsv/skip-fail-1.tsv"
grep -qxF "$(printf 'finding\tbackend\tFAIL\tverdict_skip_probe.exe\tcommon unevaluated claim')" "$tmp/streaks/tsv/skip-fail-1.tsv"
grep -qxF "$(printf 'dimension\tenvironment\tcomplete\tFAIL\t1\t1\t1')" "$tmp/streaks/tsv/skip-fail-1.tsv"
grep -qxF "$(printf 'finding\tenvironment\tFAIL\tverdict_skip_probe.exe\tcommon environment-gated claim')" "$tmp/streaks/tsv/skip-fail-1.tsv"
grep -qxF "$(printf 'dimension\tbackend\tinsufficient\tNOT_AGGREGATED\t0\t2\t0')" "$tmp/streaks/tsv/skip-zero.tsv"
grep -qxF "$(printf 'dimension\tenvironment\tunavailable\tNOT_AGGREGATED\t0\t0\t0')" "$tmp/streaks/tsv/skip-zero.tsv"
grep -qxF "$(printf 'evaluated-total\t0\t0')" "$tmp/streaks/tsv/skip-zero.tsv"

# Per-claim evaluation counts in skip-coverage.tsv (gh-ocannl-2553): when a
# second action evaluates the same claim, the skip verdict stays PASS while the
# recorded evaluation count changes from 1 to 2.
printf 'OCANNL_TOOL_VERDICT_ACTION\tcheck.exe\t/tmp\tdefault\nOCANNL_TOOL_VERDICT_EVALUATED\tcheck.exe\tsame claim\n' \
  >"$tmp/streaks/tsv/eval-cc-1.records"
printf 'OCANNL_TOOL_VERDICT_ACTION\tcheck.exe\t/tmp\tmetal\n' \
  >"$tmp/streaks/tsv/eval-metal-0.records"
cat "$tmp/streaks/tsv/eval-cc-1.records" >"$tmp/streaks/tsv/eval-cc-2.records"
printf 'OCANNL_TOOL_VERDICT_ACTION\tcheck.exe\t/tmp\tsecond-rule\nOCANNL_TOOL_VERDICT_EVALUATED\tcheck.exe\tsame claim\n' \
  >>"$tmp/streaks/tsv/eval-cc-2.records"
"$aggregate" --summary "$tmp/streaks/tsv/skip-eval-1.tsv" \
  --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/streaks/tsv/eval-cc-1.records" \
  --run metal m4-max "$tmp/streaks/tsv/eval-metal-0.records" \
  >"$tmp/streaks/tsv/skip-eval-1.txt"
"$aggregate" --summary "$tmp/streaks/tsv/skip-eval-2.tsv" \
  --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/streaks/tsv/eval-cc-2.records" \
  --run metal m4-max "$tmp/streaks/tsv/eval-metal-0.records" \
  >"$tmp/streaks/tsv/skip-eval-2.txt"
grep -qxF "$(printf 'dimension\tbackend\tcomplete\tPASS\t2\t2\t0')" "$tmp/streaks/tsv/skip-eval-1.tsv"
grep -qxF "$(printf 'dimension\tbackend\tcomplete\tPASS\t2\t2\t0')" "$tmp/streaks/tsv/skip-eval-2.tsv"
grep -qxF "$(printf 'evaluated-total\t1\t1')" "$tmp/streaks/tsv/skip-eval-1.tsv"
grep -qxF "$(printf 'evaluated\tcheck.exe\tsame claim\t1')" "$tmp/streaks/tsv/skip-eval-1.tsv"
grep -qxF "$(printf 'evaluated-total\t1\t2')" "$tmp/streaks/tsv/skip-eval-2.tsv"
grep -qxF "$(printf 'evaluated\tcheck.exe\tsame claim\t2')" "$tmp/streaks/tsv/skip-eval-2.tsv"
"$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/tsv/skip-eval-1.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-eval-2.tsv" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'

hatch_paren_checked=$'OCANNL_TOOL_VERDICT_CHECKED\tqueued window contended\tfixture.exe\ttiming bound (median < 2x)'
hatched_records "$tmp/streaks/b-cc-paren-checked.records" "$hatch_paren_checked"
"$bypasses" --summary "$tmp/streaks/tsv/bypass-hit-1.tsv" \
  --run m4-max/cc "$tmp/streaks/b-cc-half.records" \
  --run m4-max/metal "$tmp/streaks/b-metal-full.records" \
  >"$tmp/streaks/tsv/bypass-hit-1.txt"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/tsv/bypass-hit-2.tsv"
cp "$tmp/streaks/tsv/bypass-hit-1.txt" "$tmp/streaks/tsv/bypass-hit-2.txt"
# UNVERIFIED-only bypass reports (both units at 50%, no unit at 100%) to isolate
# the UNVERIFIED streak dimension for the cached-unreached vs 0%-bypass test.
"$bypasses" --summary "$tmp/streaks/tsv/bypass-unver-1.tsv" \
  --run m4-max/cc "$tmp/streaks/b-cc-half.records" \
  --run m4-max/metal "$tmp/streaks/b-cc-half.records" \
  >"$tmp/streaks/tsv/bypass-unver-1.txt"
cp "$tmp/streaks/tsv/bypass-unver-1.tsv" "$tmp/streaks/tsv/bypass-unver-2.tsv"
cp "$tmp/streaks/tsv/bypass-unver-1.txt" "$tmp/streaks/tsv/bypass-unver-2.txt"
# Night 2a (cached-unreached): only sometimes-checked claim runs at 0% bypass;
# timing bound (median < 2x) is absent (cached by Dune).
"$bypasses" --summary "$tmp/streaks/tsv/bypass-unreached.tsv" \
  --run m4-max/cc "$tmp/streaks/b-cc-clear.records" \
  >"$tmp/streaks/tsv/bypass-unreached.txt"
# Night 2b (0%-bypass checked): timing bound (median < 2x) runs with b=0, c=1
# (omitted from .txt detail lines, recorded in .tsv claim rows).
"$bypasses" --summary "$tmp/streaks/tsv/bypass-zero-checked.tsv" \
  --run m4-max/cc "$tmp/streaks/b-cc-paren-checked.records" \
  >"$tmp/streaks/tsv/bypass-zero-checked.txt"
"$bypasses" --summary "$tmp/streaks/tsv/bypass-none.tsv" \
  --run m4-max/cc "$tmp/streaks/b-none.records" \
  >"$tmp/streaks/tsv/bypass-none.txt"
"$bypasses" --summary "$tmp/streaks/tsv/bypass-zero.tsv" \
  >"$tmp/streaks/tsv/bypass-zero.txt"
grep -qxF "$(printf 'schema\t1')" "$tmp/streaks/tsv/bypass-zero-checked.tsv"
grep -qxF "$(printf 'kind\tbypass-rates')" "$tmp/streaks/tsv/bypass-zero-checked.tsv"
grep -qxF "$(printf 'result\tCLEAR_CHECKED\t1\t0')" "$tmp/streaks/tsv/bypass-zero-checked.tsv"
grep -qxF "$(printf 'unit\tm4-max/cc\t0\t1')" "$tmp/streaks/tsv/bypass-zero-checked.tsv"
grep -qxF "$(printf 'claim\tm4-max/cc\tverdict_skip_probe.exe\ttiming bound (median < 2x)\t0\t1')" \
  "$tmp/streaks/tsv/bypass-zero-checked.tsv"
absent '^  bypassed ' "$tmp/streaks/tsv/bypass-zero-checked.txt"
grep -qxF "$(printf 'result\tNOT_AGGREGATED\t0\t0')" "$tmp/streaks/tsv/bypass-zero.tsv"
grep -qxF "$(printf 'result\tCLEAR_NONE\t1\t0')" "$tmp/streaks/tsv/bypass-none.tsv"

# Core gh-ocannl-2553 distinction:
# 1) Cached-unreached night (only another claim checked at 0% bypass) is
#    inconclusive for the unreached UNVERIFIED claim, so the streak ALERTs.
set +e
tsv_unreached_out=$("$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-1.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-unreached.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-2.tsv")
tsv_unreached_rc=$?
set -e
[ "$tsv_unreached_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 1 streak(s) reached 2 consecutive sweeps' <<<"$tsv_unreached_out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$tsv_unreached_out"
# Negative control: the legacy .txt reports for the same 3 runs clear on
# omission because .txt lacks per-claim 0%-bypass rows.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-1.txt" \
  --bypass-report "$tmp/streaks/tsv/bypass-unreached.txt" \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-2.txt" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'
# 2) 0%-bypass checked night (b=0, c=1 for that claim) clears the streak.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-1.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-zero-checked.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-2.tsv" \
  | grep -qxF 'result: CLEAR -- no streak reached 2 consecutive sweeps'

# All 4 streak dimensions and skip partial/reset rules via TSV summaries.
set +e
tsv_all4=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/tsv/skip-fail-1.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-partial-pot.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-fail-2.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-hit-1.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-none.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-hit-2.tsv")
tsv_all4_rc=$?
set -e
[ "$tsv_all4_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 4 streak(s) reached 2 consecutive sweeps' <<<"$tsv_all4"
grep -qxF 'STREAK: skipped on every box (2 consecutive sweeps): verdict_skip_probe.exe: common environment-gated claim' \
  <<<"$tsv_all4"
grep -qxF 'STREAK: skipped on every known backend (3 consecutive sweeps): verdict_skip_probe.exe: common unevaluated claim' \
  <<<"$tsv_all4"
set +e
tsv_partial_clear_out=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/tsv/skip-fail-1.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-partial-clear-box.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-fail-2.tsv")
tsv_partial_clear_rc=$?
tsv_pass_box_out=$("$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/tsv/skip-fail-1.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-pass-box.tsv" \
  --skip-report "$tmp/streaks/tsv/skip-fail-2.tsv")
tsv_pass_box_rc=$?
set -e
[ "$tsv_partial_clear_rc" -eq 1 ]
absent 'skipped on every box' <<<"$tsv_partial_clear_out"
[ "$tsv_pass_box_rc" -eq 1 ]
grep -qxF 'STREAK: skipped on every known backend (2 consecutive sweeps): verdict_skip_probe.exe: common unevaluated claim' \
  <<<"$tsv_pass_box_out"
absent 'skipped on every box' <<<"$tsv_pass_box_out"

# Directory discovery prefers .tsv over .txt per stamp and bridges legacy .txt
# history into new .tsv summaries without splitting streaks or double-counting.
mkdir -p "$tmp/streaks/mixed-dir"
cp "$tmp/streaks/skip-fail-1.txt" "$tmp/streaks/mixed-dir/20261124T050000Z-skip-coverage.txt"
cp "$tmp/streaks/tsv/skip-fail-2.txt" "$tmp/streaks/mixed-dir/20261125T050000Z-skip-coverage.txt"
cp "$tmp/streaks/tsv/skip-fail-2.tsv" "$tmp/streaks/mixed-dir/20261125T050000Z-skip-coverage.tsv"
cp "$tmp/streaks/bypass-hit-1.txt" "$tmp/streaks/mixed-dir/20261124T050000Z-bypass-rates.txt"
# Night 2 has BOTH .txt (CLEAR_CHECKED) and .tsv (cached-unreached for timing bound):
# only reading .tsv preserves the UNVERIFIED streak across Night 2 to Night 3!
cp "$tmp/streaks/tsv/bypass-unreached.txt" "$tmp/streaks/mixed-dir/20261125T050000Z-bypass-rates.txt"
cp "$tmp/streaks/tsv/bypass-unreached.tsv" "$tmp/streaks/mixed-dir/20261125T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/tsv/bypass-hit-2.txt" "$tmp/streaks/mixed-dir/20261126T050000Z-bypass-rates.txt"
cp "$tmp/streaks/tsv/bypass-hit-2.tsv" "$tmp/streaks/mixed-dir/20261126T050000Z-bypass-rates.tsv"
printf 'stage\n' >"$tmp/streaks/mixed-dir/20261126T050000Z-bypass-rates.tsv.stage.99"
set +e
mixed_out=$("$streaks" --min-streak 2 --logs-dir "$tmp/streaks/mixed-dir" --up-to 20261126T050000Z)
mixed_rc=$?
set -e
[ "$mixed_rc" -eq 1 ]
grep -qxF 'skip reports: 2' <<<"$mixed_out"
grep -qxF 'bypass reports: 3' <<<"$mixed_out"
grep -qxF 'result: ALERT -- 4 streak(s) reached 2 consecutive sweeps' <<<"$mixed_out"

# No silent fallback from a corrupted .tsv to a sibling valid .txt:
# historical corrupted .tsv is warned and treated as inconclusive (exit 3 when
# no streak alerts); current-stamp corrupted .tsv exits 2 with empty stdout.
mkdir -p "$tmp/streaks/tsv-corrupt-dir"
cp "$tmp/streaks/tsv/bypass-hit-1.txt" "$tmp/streaks/tsv-corrupt-dir/20261124T050000Z-bypass-rates.txt"
printf 'schema\t99\n' >"$tmp/streaks/tsv-corrupt-dir/20261124T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/tsv/bypass-hit-2.txt" "$tmp/streaks/tsv-corrupt-dir/20261125T050000Z-bypass-rates.txt"
cp "$tmp/streaks/tsv/bypass-hit-2.tsv" "$tmp/streaks/tsv-corrupt-dir/20261125T050000Z-bypass-rates.tsv"
set +e
"$streaks" --bypass-logs-dir "$tmp/streaks/tsv-corrupt-dir" --up-to 20261125T050000Z \
  >"$tmp/streaks/tsv-hist.out" 2>"$tmp/streaks/tsv-hist.err"
tsv_hist_rc=$?
set -e
[ "$tsv_hist_rc" -eq 3 ]
grep -q '^sweep-streaks: malformed historical bypass report .*20261124T050000Z-bypass-rates.tsv' "$tmp/streaks/tsv-hist.err"
grep -qxF 'bypass reports: 1' "$tmp/streaks/tsv-hist.out"
grep -qxF 'malformed historical reports: 1' "$tmp/streaks/tsv-hist.out"
grep -q '^WARNING: malformed history .*20261124T050000Z-bypass-rates.tsv (' "$tmp/streaks/tsv-hist.out"
printf 'schema\t99\n' >"$tmp/streaks/tsv-corrupt-dir/20261125T050000Z-bypass-rates.tsv"
set +e
"$streaks" --bypass-logs-dir "$tmp/streaks/tsv-corrupt-dir" --up-to 20261125T050000Z \
  >"$tmp/streaks/tsv-cur.out" 2>"$tmp/streaks/tsv-cur.err"
tsv_cur_rc=$?
set -e
[ "$tsv_cur_rc" -eq 2 ]
[ ! -s "$tmp/streaks/tsv-cur.out" ]
grep -q '^sweep-streaks: malformed bypass report .*20261125T050000Z-bypass-rates.tsv' "$tmp/streaks/tsv-cur.err"

# Malformed-only and mixed valid+malformed log directories (gh-ocannl-2554):
# 1) Malformed-only older reports (< STAMP): exits 3 with NOT CHECKED and
#    WARNING: malformed history lines (never reports CLEAR when 0 valid reports).
mkdir -p "$tmp/streaks/malformed-only-dir"
printf 'corrupted old skip\n' >"$tmp/streaks/malformed-only-dir/20261123T050000Z-skip-coverage.txt"
printf 'schema\t99\n' >"$tmp/streaks/malformed-only-dir/20261124T050000Z-bypass-rates.tsv"
set +e
"$streaks" --logs-dir "$tmp/streaks/malformed-only-dir" --up-to 20261125T050000Z \
  >"$tmp/streaks/malformed-only.out" 2>"$tmp/streaks/malformed-only.err"
mo_rc=$?
set -e
[ "$mo_rc" -eq 3 ]
grep -qxF 'skip reports: 0' "$tmp/streaks/malformed-only.out"
grep -qxF 'bypass reports: 0' "$tmp/streaks/malformed-only.out"
grep -qxF 'malformed historical reports: 2' "$tmp/streaks/malformed-only.out"
grep -qxF 'result: NOT CHECKED -- no valid reports (2 malformed historical report(s))' "$tmp/streaks/malformed-only.out"
grep -q '^WARNING: malformed history .*20261123T050000Z-skip-coverage.txt (' "$tmp/streaks/malformed-only.out"
grep -q '^WARNING: malformed history .*20261124T050000Z-bypass-rates.tsv (' "$tmp/streaks/malformed-only.out"
grep -q '^sweep-streaks: malformed historical skip report .*20261123T050000Z-skip-coverage.txt' "$tmp/streaks/malformed-only.err"
grep -q '^sweep-streaks: malformed historical bypass report .*20261124T050000Z-bypass-rates.tsv' "$tmp/streaks/malformed-only.err"

# 2) Mixed valid + preceding malformed older report: streak detection still fires
#    (exit 1) with BOTH STREAK and WARNING: malformed history lines.
mkdir -p "$tmp/streaks/mixed-preceding-dir"
printf 'corrupted old bypass\n' >"$tmp/streaks/mixed-preceding-dir/20261124T050000Z-bypass-rates.txt"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/mixed-preceding-dir/20261125T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/tsv/bypass-hit-2.tsv" "$tmp/streaks/mixed-preceding-dir/20261126T050000Z-bypass-rates.tsv"
set +e
"$streaks" --min-streak 2 --bypass-logs-dir "$tmp/streaks/mixed-preceding-dir" --up-to 20261126T050000Z \
  >"$tmp/streaks/mixed-preceding.out" 2>"$tmp/streaks/mixed-preceding.err"
mp_rc=$?
set -e
[ "$mp_rc" -eq 1 ]
grep -qxF 'bypass reports: 2' "$tmp/streaks/mixed-preceding.out"
grep -qxF 'malformed historical reports: 1' "$tmp/streaks/mixed-preceding.out"
grep -qxF 'result: ALERT -- 2 streak(s) reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
  "$tmp/streaks/mixed-preceding.out"
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  "$tmp/streaks/mixed-preceding.out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  "$tmp/streaks/mixed-preceding.out"
grep -q '^WARNING: malformed history .*20261124T050000Z-bypass-rates.txt (' "$tmp/streaks/mixed-preceding.out"
grep -q '^sweep-streaks: malformed historical bypass report .*20261124T050000Z-bypass-rates.txt' "$tmp/streaks/mixed-preceding.err"

# 3) Intervening malformed older .tsv with a clearing sibling .txt:
#    treated as inconclusive (streak length is 2, neither incremented to 3 nor
#    cleared) and never falls back to the clearing .txt sibling.
mkdir -p "$tmp/streaks/mixed-intervening-dir"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/mixed-intervening-dir/20261124T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/bypass-clear.txt" "$tmp/streaks/mixed-intervening-dir/20261125T050000Z-bypass-rates.txt"
printf 'schema\t99\n' >"$tmp/streaks/mixed-intervening-dir/20261125T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/tsv/bypass-hit-2.tsv" "$tmp/streaks/mixed-intervening-dir/20261126T050000Z-bypass-rates.tsv"
set +e
"$streaks" --min-streak 2 --bypass-logs-dir "$tmp/streaks/mixed-intervening-dir" --up-to 20261126T050000Z \
  >"$tmp/streaks/mixed-intervening.out" 2>"$tmp/streaks/mixed-intervening.err"
mi_rc=$?
set -e
[ "$mi_rc" -eq 1 ]
grep -qxF 'bypass reports: 2' "$tmp/streaks/mixed-intervening.out"
grep -qxF 'malformed historical reports: 1' "$tmp/streaks/mixed-intervening.out"
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  "$tmp/streaks/mixed-intervening.out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  "$tmp/streaks/mixed-intervening.out"
grep -q '^WARNING: malformed history .*20261125T050000Z-bypass-rates.tsv (' "$tmp/streaks/mixed-intervening.out"

# 4) Trailing malformed older report (< STAMP, no report at STAMP):
#    treated as inconclusive, so it does NOT falsely alert on the earlier streak.
mkdir -p "$tmp/streaks/mixed-trailing-dir"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/mixed-trailing-dir/20261124T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/tsv/bypass-hit-2.tsv" "$tmp/streaks/mixed-trailing-dir/20261125T050000Z-bypass-rates.tsv"
printf 'schema\t99\n' >"$tmp/streaks/mixed-trailing-dir/20261126T050000Z-bypass-rates.tsv"
set +e
"$streaks" --min-streak 2 --bypass-logs-dir "$tmp/streaks/mixed-trailing-dir" --up-to 20261127T050000Z \
  >"$tmp/streaks/mixed-trailing.out" 2>"$tmp/streaks/mixed-trailing.err"
mt_rc=$?
set -e
[ "$mt_rc" -eq 3 ]
grep -qxF 'result: CLEAR WITH WARNINGS -- no streak reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
  "$tmp/streaks/mixed-trailing.out"
absent '^STREAK:' "$tmp/streaks/mixed-trailing.out"
grep -q '^WARNING: malformed history .*20261126T050000Z-bypass-rates.tsv (' "$tmp/streaks/mixed-trailing.out"

# 5) Cross-family isolation: a malformed-only skip family does not blind a valid
#    bypass streak in the same --logs-dir, and control / invalid-UTF-8 bytes
#    (CR, 0xff) in malformed tokens are escaped as \xHH in WARNING / stderr
#    diagnostics so GNU grep in UTF-8 locales never classifies the report as binary.
mkdir -p "$tmp/streaks/mixed-family-dir"
printf 'schema\t1\nkind\tskip-coverage\nbad\r\377tag\nline4\nline5\n' \
  >"$tmp/streaks/mixed-family-dir/20261124T050000Z-skip-coverage.tsv"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/mixed-family-dir/20261125T050000Z-bypass-rates.tsv"
cp "$tmp/streaks/tsv/bypass-hit-2.tsv" "$tmp/streaks/mixed-family-dir/20261126T050000Z-bypass-rates.tsv"
set +e
"$streaks" --min-streak 2 --logs-dir "$tmp/streaks/mixed-family-dir" --up-to 20261126T050000Z \
  >"$tmp/streaks/mixed-family.out" 2>"$tmp/streaks/mixed-family.err"
mf_rc=$?
set -e
[ "$mf_rc" -eq 1 ]
grep -qxF 'skip reports: 0' "$tmp/streaks/mixed-family.out"
grep -qxF 'bypass reports: 2' "$tmp/streaks/mixed-family.out"
grep -qxF 'malformed historical reports: 1' "$tmp/streaks/mixed-family.out"
grep -q '^STREAK: unit at 100% bypass (2 consecutive sweeps): ' "$tmp/streaks/mixed-family.out"
grep -q "^WARNING: malformed history .*/20261124T050000Z-skip-coverage\\.tsv (line 3: unknown summary record 'bad\\\\x0d\\\\xfftag')\$" \
  "$tmp/streaks/mixed-family.out"
grep -q "^sweep-streaks: malformed historical skip report .*/20261124T050000Z-skip-coverage\\.tsv:3: unknown summary record 'bad\\\\x0d\\\\xfftag'\$" \
  "$tmp/streaks/mixed-family.err"
perl -ne 'if (/^(?:WARNING: malformed history |sweep-streaks: malformed historical )/) { $n++; die "non-ASCII or control byte in diagnostic\n" if /[^\x20-\x7e\n]/ } END { die "expected 2 diagnostics, got $n\n" unless $n == 2 }' \
  "$tmp/streaks/mixed-family.out" "$tmp/streaks/mixed-family.err"

# Mixed-family current-stamp priority under --up-to STAMP:
# A malformed older skip report (< STAMP) must never mask a malformed current
# bypass summary (== STAMP) with exit 3; current reports in BOTH families are
# validated first (exit 2). Same symmetrically for old bypass + current skip.
mkdir -p "$tmp/streaks/mixed-corrupt-dir"
printf 'corrupted old skip report\n' >"$tmp/streaks/mixed-corrupt-dir/20261124T050000Z-skip-coverage.txt"
cp "$tmp/streaks/tsv/skip-eval-1.tsv" "$tmp/streaks/mixed-corrupt-dir/20261125T050000Z-skip-coverage.tsv"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/mixed-corrupt-dir/20261124T050000Z-bypass-rates.tsv"
printf 'schema\t99\n' >"$tmp/streaks/mixed-corrupt-dir/20261125T050000Z-bypass-rates.tsv"
set +e
mixed_cur_bypass_err=$("$streaks" --logs-dir "$tmp/streaks/mixed-corrupt-dir" --up-to 20261125T050000Z 2>&1 >/dev/null)
mixed_cur_bypass_rc=$?
set -e
[ "$mixed_cur_bypass_rc" -eq 2 ]
grep -q '^sweep-streaks: malformed bypass report .*20261125T050000Z-bypass-rates.tsv' <<<"$mixed_cur_bypass_err"
# Symmetric: valid current bypass, malformed older bypass, malformed current skip -> exit 2 on current skip.
mkdir -p "$tmp/streaks/mixed-corrupt-dir-2"
cp "$tmp/streaks/tsv/skip-eval-1.tsv" "$tmp/streaks/mixed-corrupt-dir-2/20261124T050000Z-skip-coverage.tsv"
printf 'schema\t99\n' >"$tmp/streaks/mixed-corrupt-dir-2/20261125T050000Z-skip-coverage.tsv"
printf 'corrupted old bypass report\n' >"$tmp/streaks/mixed-corrupt-dir-2/20261124T050000Z-bypass-rates.txt"
cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$tmp/streaks/mixed-corrupt-dir-2/20261125T050000Z-bypass-rates.tsv"
set +e
mixed_cur_skip_err=$("$streaks" --logs-dir "$tmp/streaks/mixed-corrupt-dir-2" --up-to 20261125T050000Z 2>&1 >/dev/null)
mixed_cur_skip_rc=$?
set -e
[ "$mixed_cur_skip_rc" -eq 2 ]
grep -q '^sweep-streaks: malformed skip report .*20261125T050000Z-skip-coverage.tsv' <<<"$mixed_cur_skip_err"

# Fail-closed TSV summary refusals (exit 2) and aggregator --summary CLI/I/O refusals.
printf '' >"$tmp/streaks/tsv/bad-empty.tsv"
printf 'schema\t2\nkind\tskip-coverage\ndimension\tbackend\tcomplete\tPASS\t2\t2\t0\ndimension\tenvironment\tunavailable\tNOT_AGGREGATED\t0\t0\t0\nevaluated-total\t0\t0\n' \
  >"$tmp/streaks/tsv/bad-skip-schema.tsv"
grep -v '^finding	backend' "$tmp/streaks/tsv/skip-fail-1.tsv" >"$tmp/streaks/tsv/bad-skip-count.tsv"
grep -v '^dimension	environment' "$tmp/streaks/tsv/skip-zero.tsv" >"$tmp/streaks/tsv/bad-skip-nodim.tsv"
grep -v '^evaluated-total	' "$tmp/streaks/tsv/skip-zero.tsv" >"$tmp/streaks/tsv/bad-skip-noeval-total.tsv"
sed 's/^evaluated-total	1	2$/evaluated-total	1	3/' "$tmp/streaks/tsv/skip-eval-2.tsv" \
  >"$tmp/streaks/tsv/bad-skip-eval-sum.tsv"
sed 's/^evaluated	check.exe	same claim	1$/evaluated	check.exe	same claim	0/' "$tmp/streaks/tsv/skip-eval-1.tsv" \
  >"$tmp/streaks/tsv/bad-skip-eval-zero.tsv"
printf '%s\nevaluated\tcheck.exe\tsame claim\t1\n' "$(sed 's/^evaluated-total	1	1$/evaluated-total	2	2/' "$tmp/streaks/tsv/skip-eval-1.tsv")" \
  >"$tmp/streaks/tsv/bad-skip-eval-dup.tsv"
sed 's/^evaluated-total	.*/evaluated-total	1	1/' "$tmp/streaks/tsv/skip-fail-1.tsv" \
  | awk 'BEGIN { FS = "\t" } $1 != "evaluated" { print } END { printf "evaluated\tverdict_skip_probe.exe\tcommon unevaluated claim\t1\n" }' \
  >"$tmp/streaks/tsv/bad-skip-eval-contradict.tsv"
# A one-backend insufficient summary with no declared boxes and one evaluation
# is valid, while changing only completed backends from 1 to 0 must fail closed
# (exit 2) because zero runs cannot carry evaluations.
"$aggregate" --summary "$tmp/streaks/tsv/skip-one-backend-eval.tsv" \
  --known cc --known metal \
  --run cc m4-max "$tmp/streaks/tsv/eval-cc-1.records" \
  >"$tmp/streaks/tsv/skip-one-backend-eval.txt"
"$streaks" --skip-report "$tmp/streaks/tsv/skip-one-backend-eval.tsv" \
  | grep -qxF 'result: CLEAR -- no streak reached 3 consecutive sweeps'
sed 's/^dimension	backend	insufficient	NOT_AGGREGATED	1	2	0$/dimension	backend	insufficient	NOT_AGGREGATED	0	2	0/' \
  "$tmp/streaks/tsv/skip-one-backend-eval.tsv" >"$tmp/streaks/tsv/bad-skip-zero-run-eval.tsv"
for bad_skip_tsv in bad-empty bad-skip-schema bad-skip-count bad-skip-nodim bad-skip-noeval-total bad-skip-eval-sum bad-skip-eval-zero bad-skip-eval-dup bad-skip-eval-contradict bad-skip-zero-run-eval bypass-hit-1; do
  set +e
  bad_err=$("$streaks" --skip-report "$tmp/streaks/tsv/$bad_skip_tsv.tsv" 2>&1 >/dev/null)
  bad_rc=$?
  set -e
  [ "$bad_rc" -eq 2 ]
  grep -q '^sweep-streaks: malformed skip report ' <<<"$bad_err"
done
printf 'schema\t2\nkind\tbypass-rates\nresult\tNOT_AGGREGATED\t0\t0\n' >"$tmp/streaks/tsv/bad-bypass-schema.tsv"
sed 's/^unit	m4-max\/cc	1	1$/unit	m4-max\/cc	2	1/' "$tmp/streaks/tsv/bypass-hit-1.tsv" \
  >"$tmp/streaks/tsv/bad-bypass-sum.tsv"
sed 's/^result	UNVERIFIED	2	1$/result	UNVERIFIED	2	2/' "$tmp/streaks/tsv/bypass-hit-1.tsv" \
  >"$tmp/streaks/tsv/bad-bypass-unver.tsv"
printf '%s\nclaim\tm4-max/cc\tfoo.exe\tzero\t0\t0\n' "$(cat "$tmp/streaks/tsv/bypass-zero-checked.tsv")" \
  >"$tmp/streaks/tsv/bad-bypass-zero-reach.tsv"
printf '%s\nunit\tlate/cc\t0\t0\n' "$(cat "$tmp/streaks/tsv/bypass-zero-checked.tsv")" \
  >"$tmp/streaks/tsv/bad-bypass-late-unit.tsv"
for bad_bypass_tsv in bad-empty bad-bypass-schema bad-bypass-sum bad-bypass-unver bad-bypass-zero-reach bad-bypass-late-unit skip-fail-1; do
  set +e
  bad_err=$("$streaks" --bypass-report "$tmp/streaks/tsv/$bad_bypass_tsv.tsv" 2>&1 >/dev/null)
  bad_rc=$?
  set -e
  [ "$bad_rc" -eq 2 ]
  grep -q '^sweep-streaks: malformed bypass report ' <<<"$bad_err"
done
# Aggregator --summary CLI/I/O refusals, control-char record refusals, atomic
# overwrite without stage residue, and no-write on malformed records.
expect_rc() { # expected_rc cmd...
  local want=$1 got=0
  shift
  "$@" >/dev/null 2>&1 || got=$?
  [ "$got" -eq "$want" ]
}
expect_rc 2 "$aggregate" --summary
expect_rc 2 "$aggregate" --summary '' --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/tsv/a.tsv" --summary "$tmp/streaks/tsv/b.tsv" --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/no-such-dir/out.tsv" --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/tsv" --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/tsv/uncreated-skip.tsv" --known cc --run cc m4-max "$tmp/hatched-legacy.records"
[ ! -e "$tmp/streaks/tsv/uncreated-skip.tsv" ]
expect_rc 2 "$bypasses" --summary
expect_rc 2 "$bypasses" --summary ''
expect_rc 2 "$bypasses" --summary "$tmp/streaks/tsv/a.tsv" --summary "$tmp/streaks/tsv/b.tsv"
expect_rc 2 "$bypasses" --summary "$tmp/streaks/no-such-dir/out.tsv"
expect_rc 2 "$bypasses" --summary "$tmp/streaks/tsv"
expect_rc 2 "$bypasses" --run 'bad unit' "$tmp/hatched-bypass.records"
expect_rc 2 "$bypasses" --summary "$tmp/streaks/tsv/uncreated-bypass.tsv" --run a/cc "$tmp/hatched-legacy.records"
[ ! -e "$tmp/streaks/tsv/uncreated-bypass.tsv" ]
# Records containing control characters (such as a literal CR) must be refused
# during aggregation rather than written into a summary the streak checker rejects.
printf 'OCANNL_TOOL_VERDICT_ACTION\tfoo.exe\t/tmp\t\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfoo.exe\tclaim\r\n' \
  >"$tmp/streaks/tsv/cr-skip.records"
printf 'OCANNL_TOOL_VERDICT_ACTION\tfoo.exe\t/tmp\t\nOCANNL_TOOL_VERDICT_CHECKED\thatch\tfoo.exe\tclaim\r\n' \
  >"$tmp/streaks/tsv/cr-bypass.records"
expect_rc 2 "$aggregate" --summary "$tmp/streaks/tsv/cr-skip.tsv" --known cc --run cc m4-max "$tmp/streaks/tsv/cr-skip.records"
[ ! -e "$tmp/streaks/tsv/cr-skip.tsv" ]
expect_rc 2 "$bypasses" --summary "$tmp/streaks/tsv/cr-bypass.tsv" --run m4-max/cc "$tmp/streaks/tsv/cr-bypass.records"
[ ! -e "$tmp/streaks/tsv/cr-bypass.tsv" ]
# Atomic standalone overwrite leaves no staging residue in the target directory.
mkdir -p "$tmp/streaks/tsv/atomic"
printf 'stale\n' >"$tmp/streaks/tsv/atomic/out.tsv"
"$bypasses" --summary "$tmp/streaks/tsv/atomic/out.tsv" >/dev/null
grep -qxF "$(printf 'result\tNOT_AGGREGATED\t0\t0')" "$tmp/streaks/tsv/atomic/out.tsv"
[ "$(ls -A "$tmp/streaks/tsv/atomic")" = "out.tsv" ]

streak_state=$tmp/streak-state
run_streak_sweep() {
  local saved_state=$state
  state=$streak_state
  run_sweep_args "$@"
  local rc=$?
  state=$saved_state
  return "$rc"
}
streak_r1=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_streak_sweep --force --only cc --only metal)
grep -q '^coverage streaks: CLEAR -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r1"
absent '^  STREAK:' <<<"$streak_r1"
streak_r1_skip=$(sed -n 's/^skip coverage: .* -- //p' <<<"$streak_r1" | tail -1)
streak_r1_bypass=$(sed -n 's/^bypass rates: .* -- //p' <<<"$streak_r1" | tail -1)
[ -f "${streak_r1_skip%.txt}.tsv" ]
[ -f "${streak_r1_bypass%.txt}.tsv" ]
streak_r2=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_streak_sweep --force --only cc --only metal)
grep -q '^coverage streaks: CLEAR -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r2"
absent '^  STREAK:' <<<"$streak_r2"
streak_r3=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_streak_sweep --force --only cc --only metal 2>&1)
streak_r3_report=$(sed -n 's/^coverage streaks: .* -- //p' <<<"$streak_r3" | tail -1)
[ -f "$streak_r3_report" ]
grep -qxF "coverage streaks: ALERT -- 2 streak(s) reached 3 consecutive sweeps -- $streak_r3_report" \
  <<<"$streak_r3"
grep -qxF "sweep: coverage streaks ALERT -- $streak_r3_report" <<<"$streak_r3"
grep -qxF '  STREAK: unit at 100% bypass (3 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  <<<"$streak_r3"
grep -qxF '  STREAK: UNVERIFIED bypassed claim (3 consecutive sweeps): fixture.exe: always-bypassed claim (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$streak_r3"
streak_r4=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_streak_sweep --only cc)
grep -q '^coverage streaks: CLEAR -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r4"
absent '^  STREAK:' <<<"$streak_r4"
# Night 4 only ran sometimes-checked claim (always-bypassed claim was
# cached-unreached), so hitting always-bypassed claim on Night 5 resumes its
# streak at 4 instead of resetting.
streak_r5=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep --only cc 2>&1)
grep -qxF '  STREAK: UNVERIFIED bypassed claim (4 consecutive sweeps): fixture.exe: always-bypassed claim (m4-max/cc 1 of 1)' \
  <<<"$streak_r5"
# Night 6 explicitly checks always-bypassed claim at 0% bypass (b=0, c=1):
# its .tsv claim row clears the streak, so hitting it again on Night 7 stays
# CLEAR even at --min-streak 2.
hatch_always_checked=$'OCANNL_TOOL_VERDICT_CHECKED\tqueued window contended\tfixture.exe\talways-bypassed claim'
streak_r6=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_always_checked run_streak_sweep --only cc)
grep -q '^coverage streaks: CLEAR -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r6"
streak_r7=$(SWEEP_TEST_STREAK_MIN=2 SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep --only cc)
grep -q '^coverage streaks: CLEAR -- no streak reached 2 consecutive sweeps -- ' <<<"$streak_r7"
absent '^  STREAK:' <<<"$streak_r7"
grep -q '^coverage streaks: not checked (requires no --target)$' \
  <<<"$(run_streak_sweep --target streak-probe)"
grep -q '^coverage streaks: not checked (no skip or bypass report written)$' \
  <<<"$(SWEEP_TEST_OPAM_NO_RECORDS=1 SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_streak_sweep --only cc)"
set +e
bad_streak_min=$(SWEEP_TEST_STREAK_MIN=1 run_streak_sweep --only cc 2>&1)
bad_streak_min_rc=$?
set -e
[ "$bad_streak_min_rc" -eq 2 ]
grep -q "OCANNL_TOOL_SWEEP_STREAK_MIN must be an integer >= 2" <<<"$bad_streak_min"
# A malformed OLDER historical report in $LOGS (including invalid UTF-8 byte
# 0xff in an unknown TSV record tag) is treated as inconclusive (gh-ocannl-2554):
# sweep.sh still publishes $stamp-streaks.txt, keeps the run record complete,
# surfaces escaped WARNING: malformed history on stdout (verified separately
# from stderr so GNU grep in UTF-8 locales cannot hide it as a binary notice),
# and continues detecting streaks across valid reports (both CLEAR WITH WARNINGS
# and ALERT + WARNING).
malformed_hist_tsv=$streak_state/logs/20200101T000000Z-bypass-rates.tsv
printf 'schema\t1\nkind\tbypass-rates\nresult\tNOT_AGGREGATED\t0\t0\nbad\377tag\n' \
  >"$malformed_hist_tsv"
SWEEP_TEST_OPAM_OUT_CC=$hatch_always_checked run_streak_sweep --only cc \
  >"$tmp/streaks/sweep-malformed.out" 2>"$tmp/streaks/sweep-malformed.err"
streak_malformed_report=$(sed -n 's/^coverage streaks: .* -- //p' "$tmp/streaks/sweep-malformed.out" | tail -1)
[ -f "$streak_malformed_report" ]
grep -qxF "coverage streaks: CLEAR WITH WARNINGS -- no streak reached 3 consecutive sweeps (1 malformed historical report(s) treated as inconclusive) -- $streak_malformed_report" \
  "$tmp/streaks/sweep-malformed.out"
grep -q "^  WARNING: malformed history .*/20200101T000000Z-bypass-rates\\.tsv (line 4: unknown summary record 'bad\\\\xfftag')\$" \
  "$tmp/streaks/sweep-malformed.out"
grep -q "^WARNING: malformed history .*/20200101T000000Z-bypass-rates\\.tsv (line 4: unknown summary record 'bad\\\\xfftag')\$" \
  "$streak_malformed_report"
grep -qxF "sweep: coverage streaks WARNING -- $streak_malformed_report" \
  "$tmp/streaks/sweep-malformed.err"
grep -q "^sweep-streaks: malformed historical bypass report .*/20200101T000000Z-bypass-rates\\.tsv:4: unknown summary record 'bad\\\\xfftag'\$" \
  "$tmp/streaks/sweep-malformed.err"
perl -ne 'if (/^(?:  )?WARNING: malformed history |^sweep-streaks: malformed historical /) { $n++; die "non-ASCII or control byte in diagnostic\n" if /[^\x20-\x7e\n]/ } END { die "expected 3 diagnostics, got $n\n" unless $n == 3 }' \
  "$streak_malformed_report" "$tmp/streaks/sweep-malformed.out" "$tmp/streaks/sweep-malformed.err"
streak_malformed_record=$(sed -n 's/^run:  *//p' "$tmp/streaks/sweep-malformed.out")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$streak_malformed_record")" = complete ]
# With the malformed older report STILL in $LOGS, two consecutive bypass sweeps
# at min-streak=2 still fire ALERT + STREAK alongside WARNING: malformed history
# on sweep stdout (captured separately from stderr).
SWEEP_TEST_STREAK_MIN=2 SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep --only cc \
  >"$tmp/streaks/sweep-malformed-hit1.out" 2>"$tmp/streaks/sweep-malformed-hit1.err"
grep -q '^coverage streaks: CLEAR WITH WARNINGS -- no streak reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive) -- ' \
  "$tmp/streaks/sweep-malformed-hit1.out"
SWEEP_TEST_STREAK_MIN=2 SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep --only cc \
  >"$tmp/streaks/sweep-malformed-hit2.out" 2>"$tmp/streaks/sweep-malformed-hit2.err"
streak_malformed_alert_report=$(sed -n 's/^coverage streaks: .* -- //p' "$tmp/streaks/sweep-malformed-hit2.out" | tail -1)
[ -f "$streak_malformed_alert_report" ]
grep -qxF "coverage streaks: ALERT -- 2 streak(s) reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive) -- $streak_malformed_alert_report" \
  "$tmp/streaks/sweep-malformed-hit2.out"
grep -qxF '  STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/cc (1 of 1 bypassed, 0 checked)' \
  "$tmp/streaks/sweep-malformed-hit2.out"
grep -qxF '  STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): fixture.exe: always-bypassed claim (m4-max/cc 1 of 1)' \
  "$tmp/streaks/sweep-malformed-hit2.out"
grep -q "^  WARNING: malformed history .*/20200101T000000Z-bypass-rates\\.tsv (line 4: unknown summary record 'bad\\\\xfftag')\$" \
  "$tmp/streaks/sweep-malformed-hit2.out"
grep -q "^WARNING: malformed history .*/20200101T000000Z-bypass-rates\\.tsv (line 4: unknown summary record 'bad\\\\xfftag')\$" \
  "$streak_malformed_alert_report"
grep -qxF "sweep: coverage streaks ALERT -- $streak_malformed_alert_report" \
  "$tmp/streaks/sweep-malformed-hit2.err"
grep -qxF "sweep: coverage streaks WARNING -- $streak_malformed_alert_report" \
  "$tmp/streaks/sweep-malformed-hit2.err"
grep -q "^sweep-streaks: malformed historical bypass report .*/20200101T000000Z-bypass-rates\\.tsv:4: unknown summary record 'bad\\\\xfftag'\$" \
  "$tmp/streaks/sweep-malformed-hit2.err"
perl -ne 'if (/^(?:  )?WARNING: malformed history |^sweep-streaks: malformed historical /) { $n++; die "non-ASCII or control byte in diagnostic\n" if /[^\x20-\x7e\n]/ } END { die "expected 3 diagnostics, got $n\n" unless $n == 3 }' \
  "$streak_malformed_alert_report" "$tmp/streaks/sweep-malformed-hit2.out" "$tmp/streaks/sweep-malformed-hit2.err"
streak_malformed_alert_record=$(sed -n 's/^run:  *//p' "$tmp/streaks/sweep-malformed-hit2.out")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$streak_malformed_alert_record")" = complete ]
rm -f "$malformed_hist_tsv"

# By contrast, a missing/broken streak checker (exit 2) still aborts post-run
# and rewrites the run record to post-run-failed.
streak_missing_tools=$(cd "$(dirname "$sweep")" && pwd)
mkdir -p "$tmp/no-streaks/tools" "$tmp/no-streaks/benchmarks"
ln -s "$streak_missing_tools/../scripts" "$tmp/no-streaks/scripts"
for s_sibling in "$streak_missing_tools"/*; do
  if [ "$(basename "$s_sibling")" = sweep-streaks.sh ]; then continue; fi
  ln -s "$s_sibling" "$tmp/no-streaks/tools/$(basename "$s_sibling")"
done
ln -s "$streak_missing_tools/../benchmarks/check-box.sh" "$tmp/no-streaks/benchmarks/check-box.sh"
ln -s "$streak_missing_tools/../benchmarks/fixture_digest.py" "$tmp/no-streaks/benchmarks/fixture_digest.py"
saved_sweep_for_streaks=$sweep
sweep=$tmp/no-streaks/tools/sweep.sh
set +e
streak_missing_out=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_streak_sweep --only cc 2>&1)
streak_missing_rc=$?
set -e
sweep=$saved_sweep_for_streaks
[ "$streak_missing_rc" -eq 2 ]
grep -q '^sweep: streak checker is not executable: ' <<<"$streak_missing_out"
streak_missing_record=$(sed -n 's/^run:  *//p' <<<"$streak_missing_out")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$streak_missing_record")" = post-run-failed ]

# The pure aggregator's complete-matrix control is the escalation seam the real
# sweep reaches only when both remote GPU boxes and all local units pass. All
# five logs sharing both claims is exit 1 with backend and environment FAIL
# lines. The environment matrix comes from DIGESTS in the nested sweep above;
# these arguments pin the aggregator's independent contract.
aggregate_args=()
for box in m4-max minix rog-nv; do aggregate_args+=(--known-box "$box"); done
for backend in cc multidev_cc metal cuda hip; do
  log=$tmp/$backend.log
  records_of "$verdict_probe" "$log" "$backend"
  aggregate_args+=(--known "$backend")
  case $backend in
    cc | metal) box=m4-max ;;
    cuda) box=rog-nv ;;
    hip | multidev_cc) box=minix ;;
  esac
  aggregate_args+=(--run "$backend" "$box" "$log")
done
set +e
complete_fail=$("$aggregate" "${aggregate_args[@]}" 2>&1)
complete_fail_rc=$?
set -e
[ "$complete_fail_rc" -eq 1 ]
grep -q '^status: complete (5 of 5 known backends completed)$' <<<"$complete_fail"
grep -q '^FAIL: skipped on every known backend: verdict_skip_probe.exe: common unevaluated claim$' \
  <<<"$complete_fail"
grep -q '^environment status: complete (3 of 3 declared boxes completed)$' <<<"$complete_fail"
grep -q '^environment result: FAIL -- 1 claim(s) skipped on every declared box$' \
  <<<"$complete_fail"
grep -q '^FAIL: skipped on every declared box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$complete_fail"

# Executing the environment-gated leg in ONE complete log removes it from the
# intersection even though the same box/backend claim remains skipped. The
# aggregator still exits 1 for that independent backend failure; its environment
# result must pass and must not carry the all-box finding.
records_of "$verdict_probe" "$tmp/hip.log" hip execute-environment
set +e
environment_executed=$("$aggregate" "${aggregate_args[@]}" 2>&1)
environment_executed_rc=$?
set -e
[ "$environment_executed_rc" -eq 1 ]
grep -q '^result: FAIL -- 1 claim(s) skipped on every known backend$' \
  <<<"$environment_executed"
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$environment_executed"
absent 'FAIL: skipped on every declared box:' <<<"$environment_executed"

records_of "$verdict_probe" "$tmp/hip.log" hip execute-all
complete_pass=$("$aggregate" "${aggregate_args[@]}")
grep -q '^result: PASS -- no claim was skipped on every known backend$' <<<"$complete_pass"
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$complete_pass"

# Two of three boxes make an all-observed environment skip POTENTIAL, never a
# FAIL: the absent box may execute it. This also proves completeness is counted
# by distinct box rather than by the number of logs (m4-max and minix each
# contribute two in the complete case above).
records_of "$verdict_probe" "$tmp/cc.log" cc
records_of "$verdict_probe" "$tmp/hip.log" hip
partial_matrix=$("$aggregate" \
  --known cc --known multidev_cc --known metal --known cuda --known hip \
  --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/cc.log" --run hip minix "$tmp/hip.log")
grep -q '^environment status: partial (2 of 3 declared boxes completed)$' <<<"$partial_matrix"
grep -q '^environment result: POTENTIAL -- 1 claim(s) skipped on every completed box; absent boxes remain unknown$' \
  <<<"$partial_matrix"
grep -q '^POTENTIAL: skipped on every completed box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$partial_matrix"

# One logical leg can have different reasons for being unevaluated: this is the
# real autotune_mma_companion shape, backend-scoped on cc/multidev_cc and
# configuration-scoped on default-config CUDA/HIP. With Metal red and therefore
# absent, every declared box is represented but no successful unit executed the
# claim. Filtering by scope first falsely reported PASS; claim-and-box evidence
# must report the complete environment matrix as FAIL.
records_of "$verdict_probe" "$tmp/mixed-cc.log" cc environment-as-backend
records_of "$verdict_probe" "$tmp/mixed-multidev.log" multidev_cc environment-as-backend
records_of "$verdict_probe" "$tmp/mixed-cuda.log" cuda
records_of "$verdict_probe" "$tmp/mixed-hip.log" hip
set +e
mixed_scope_fail=$("$aggregate" \
  --known cc --known multidev_cc --known metal --known cuda --known hip \
  --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/mixed-cc.log" \
  --run multidev_cc minix "$tmp/mixed-multidev.log" \
  --run cuda rog-nv "$tmp/mixed-cuda.log" --run hip minix "$tmp/mixed-hip.log" 2>&1)
mixed_scope_fail_rc=$?
set -e
[ "$mixed_scope_fail_rc" -eq 1 ]
grep -q '^environment result: FAIL -- 1 claim(s) skipped on every declared box$' \
  <<<"$mixed_scope_fail"
grep -q '^FAIL: skipped on every declared box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$mixed_scope_fail"

# The successful Metal leg is the execution that must clear the same mixed-scope
# claim. Its other backend-scoped fixture claim remains independent.
records_of "$verdict_probe" "$tmp/mixed-metal.log" metal execute-environment
set +e
mixed_scope_cleared=$("$aggregate" \
  --known cc --known multidev_cc --known metal --known cuda --known hip \
  --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/mixed-cc.log" \
  --run multidev_cc minix "$tmp/mixed-multidev.log" \
  --run metal m4-max "$tmp/mixed-metal.log" \
  --run cuda rog-nv "$tmp/mixed-cuda.log" --run hip minix "$tmp/mixed-hip.log" 2>&1)
mixed_scope_cleared_rc=$?
set -e
[ "$mixed_scope_cleared_rc" -eq 1 ]
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$mixed_scope_cleared"
absent 'FAIL: skipped on every declared box:' <<<"$mixed_scope_cleared"

# A backend may run on more than one declared box. It counts once toward backend
# completeness, but each box remains independent environment evidence.
records_of "$verdict_probe" "$tmp/repeated-m4.log" cc
records_of "$verdict_probe" "$tmp/repeated-minix.log" cc
set +e
repeated_backend_fail=$("$aggregate" \
  --known cc --known metal --known-box m4-max --known-box minix \
  --run cc m4-max "$tmp/repeated-m4.log" --run cc minix "$tmp/repeated-minix.log" 2>&1)
repeated_backend_fail_rc=$?
set -e
[ "$repeated_backend_fail_rc" -eq 1 ]
grep -q '^completed backends: cc$' <<<"$repeated_backend_fail"
grep -q '^status: insufficient (1 of 2 known backends completed; need at least 2)$' \
  <<<"$repeated_backend_fail"
grep -q '^environment status: complete (2 of 2 declared boxes completed)$' \
  <<<"$repeated_backend_fail"
grep -q '^environment result: FAIL -- 1 claim(s) skipped on every declared box$' \
  <<<"$repeated_backend_fail"
records_of "$verdict_probe" "$tmp/repeated-minix.log" cc execute-environment
repeated_backend_pass=$("$aggregate" \
  --known cc --known metal --known-box m4-max --known-box minix \
  --run cc m4-max "$tmp/repeated-m4.log" --run cc minix "$tmp/repeated-minix.log")
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$repeated_backend_pass"

# Completeness outranks the partial-matrix observation floor. A valid singleton
# declaration must still turn its one box's skip into FAIL, and execution in
# that same one log must turn it into PASS.
records_of "$verdict_probe" "$tmp/cc.log" cc
set +e
singleton_fail=$("$aggregate" \
  --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/cc.log" 2>&1)
singleton_fail_rc=$?
set -e
[ "$singleton_fail_rc" -eq 1 ]
grep -q '^environment status: complete (1 of 1 declared boxes completed)$' <<<"$singleton_fail"
grep -q '^FAIL: skipped on every declared box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$singleton_fail"
records_of "$verdict_probe" "$tmp/cc.log" cc execute-environment
singleton_pass=$("$aggregate" \
  --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/cc.log")
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$singleton_pass"

# One executable under two stanzas is two actions of one unit, and the unit's
# records are their files concatenated. The 2026-11-01 shape: a default run
# skips its configuration-gated leg (tf32 off) and a `-tf32` rule on the same
# box evaluates it. The sibling's EVALUATED records clear the skip, in both
# dimensions; a skip announcement is never itself an evaluation, and another
# executable's evaluation of an equal label clears nothing.
grep -q "^OCANNL_TOOL_VERDICT_EVALUATED$(printf '\t')verdict_skip_probe.exe$(printf '\t')common environment-gated claim$" \
  "$tmp/cc.log"
records_of "$verdict_probe" "$tmp/sibling-skip.records" cc
absent 'OCANNL_TOOL_VERDICT_EVALUATED' "$tmp/sibling-skip.records"
records_of "$verdict_probe" "$tmp/sibling-evaluate.records" cc execute-all
cat "$tmp/sibling-skip.records" "$tmp/sibling-evaluate.records" >"$tmp/sibling-cc.records"
cat "$tmp/sibling-skip.records" "$tmp/sibling-evaluate.records" >"$tmp/sibling-metal.records"
sibling_pass=$("$aggregate" \
  --known cc --known metal --known-box m4-max \
  --run cc m4-max "$tmp/sibling-cc.records" --run metal m4-max "$tmp/sibling-metal.records")
grep -q '^result: PASS -- no claim was skipped on every known backend$' <<<"$sibling_pass"
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$sibling_pass"
cp "$verdict_probe" "$tmp/sibling_other_probe.exe"
records_of "$tmp/sibling_other_probe.exe" "$tmp/sibling-other.records" cc execute-all
cat "$tmp/sibling-skip.records" "$tmp/sibling-other.records" >"$tmp/sibling-other-cc.records"
set +e
sibling_other=$("$aggregate" \
  --known cc --known-box m4-max \
  --run cc m4-max "$tmp/sibling-other-cc.records" 2>&1)
set -e
grep -q '^FAIL: skipped on every declared box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$sibling_other"

# A box outside the declared matrix is evidence without obligation. The
# 2026-09-27 shape: tuf ran hip beside the declared boxes and executed the
# environment-gated leg, so the leg was not skipped on every box.
for backend in cc cuda multidev_cc; do
  records_of "$verdict_probe" "$tmp/undeclared-$backend.log" "$backend"
done
records_of "$verdict_probe" "$tmp/undeclared-tuf.log" hip execute-environment
undeclared_matrix=(--known cc --known multidev_cc --known cuda --known hip
  --known-box m4-max --known-box minix --known-box rog-nv
  --run cc m4-max "$tmp/undeclared-cc.log"
  --run multidev_cc minix "$tmp/undeclared-multidev_cc.log"
  --run cuda rog-nv "$tmp/undeclared-cuda.log")
set +e
undeclared_cleared=$("$aggregate" "${undeclared_matrix[@]}" \
  --run hip tuf "$tmp/undeclared-tuf.log" 2>&1)
set -e
grep -q '^environment status: complete (3 of 3 declared boxes completed)$' \
  <<<"$undeclared_cleared"
grep -q '^undeclared boxes (their executions count, their absence does not): tuf$' \
  <<<"$undeclared_cleared"
grep -q '^environment result: PASS -- no claim was skipped on every declared box$' \
  <<<"$undeclared_cleared"
# ...while its skips add nothing: skipped there too, the complete matrix FAILs.
records_of "$verdict_probe" "$tmp/undeclared-tuf.log" hip
set +e
undeclared_skipped=$("$aggregate" "${undeclared_matrix[@]}" \
  --run hip tuf "$tmp/undeclared-tuf.log" 2>&1)
set -e
grep -q '^FAIL: skipped on every declared box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$undeclared_skipped"
# ...and it never stands in for a declared box: with minix and rog-nv absent,
# m4-max plus tuf is one declared box, too few to aggregate.
set +e
undeclared_only=$("$aggregate" --known cc --known hip \
  --known-box m4-max --known-box minix --known-box rog-nv \
  --run cc m4-max "$tmp/undeclared-cc.log" --run hip tuf "$tmp/undeclared-tuf.log" 2>&1)
set -e
grep -q '^missing boxes: minix, rog-nv$' <<<"$undeclared_only"
grep -q '^environment status: insufficient (1 of 3 declared boxes completed; need at least 2 unless the matrix is complete)$' \
  <<<"$undeclared_only"

# Equal human labels in two DIFFERENT executables are different test legs. Copy
# the real probe under another basename so this control reaches the production
# identity emission rather than restating its record format in the fixture.
other_probe=$tmp/other_skip_probe.exe
cp "$verdict_probe" "$other_probe"
records_of "$verdict_probe" "$tmp/identity-cc.log" cc
records_of "$other_probe" "$tmp/identity-metal.log" metal
identity_clear=$("$aggregate" \
  --known cc --known metal \
  --known-box m4-max \
  --run cc m4-max "$tmp/identity-cc.log" --run metal m4-max "$tmp/identity-metal.log")
grep -q '^result: PASS -- no claim was skipped on every known backend$' <<<"$identity_clear"

# Only an action's own process writes its records (gh-ocannl-1114). The probe
# skips a claim and then relaunches itself with the same arguments in the same
# directory -- its own record identity, the shape `cc_march_census` spawns. A
# child that inherited the records directory would truncate the parent's file on
# start and erase the skip already flushed to it, and the claim would read as
# executed.
records_of "$verdict_probe" "$tmp/relaunch.records" cc relaunch
grep -q "^OCANNL_TOOL_VERDICT_SKIP$(printf '\t')backend$(printf '\t')verdict_skip_probe.exe$(printf '\t')common unevaluated claim$" \
  "$tmp/relaunch.records"
[ "$(grep -c '^OCANNL_TOOL_VERDICT_ACTION' "$tmp/relaunch.records")" -eq 1 ]

# A historical target from before the declaration keeps its backend answer and
# says that environment aggregation is unavailable. Treating observed row/log
# origins as a declared matrix would turn this into invented completeness.
legacy_matrix=$("$aggregate" \
  --known cc --known metal \
  --run cc m4-max "$tmp/identity-cc.log" --run metal m4-max "$tmp/identity-metal.log")
grep -q '^result: PASS -- no claim was skipped on every known backend$' <<<"$legacy_matrix"
grep -q '^environment status: unavailable (target declares no measurement-box matrix)$' \
  <<<"$legacy_matrix"
grep -q '^environment result: NOT AGGREGATED$' <<<"$legacy_matrix"

# Zero successful units is routine when every selected backend is unavailable
# or red. This runs under macOS's stock Bash 3.2 in the local suite and pins the
# nounset-safe branch before any empty-array expansion.
empty=$("$aggregate" --known cc --known metal)
grep -q '^completed backends: <none>$' <<<"$empty"
grep -q '^result: NOT AGGREGATED$' <<<"$empty"

# Evidence-processing errors are harness failures (exit 2), never an empty set
# that can read as CLEAR/PASS. Fault-inject sort, the last command of the
# extraction pipeline, so pipefail must reach the explicit error conversion.
fail_bin=$tmp/fail-bin
mkdir -p "$fail_bin"
cat >"$fail_bin/sort" <<'EOF'
#!/bin/sh
exit 7
EOF
chmod +x "$fail_bin/sort"
set +e
extract_error=$(PATH=$fail_bin:$PATH "$aggregate" \
  --known cc --known metal \
  --known-box m4-max \
  --run cc m4-max "$tmp/identity-cc.log" --run metal m4-max "$tmp/identity-metal.log" 2>&1)
extract_error_rc=$?
set -e
[ "$extract_error_rc" -eq 2 ]
grep -q '^aggregate-skips: cannot extract compatible skip records from ' <<<"$extract_error"

# A supported `sweep.sh --ref` may target a commit from before Verdict wrote
# per-action records: its run holds no action at all, which is evidence of
# nothing, never of every claim executed. A log line, or a record no action
# header precedes, is not a records file either. Each makes the run
# incompatible.
# An outside-sweep record names its owner and no other scope carries one
# (gh-ocannl-926): an owner outside the grammar, one holding a control
# character, and a backend record carrying one are each malformed, not evidence.
for legacy in empty log orphan bad-owner bad-ci-job control-owner owned-backend; do
  case $legacy in
    empty) : >"$tmp/legacy-cc.records" ;;
    bad-owner)
      cat "$tmp/identity-cc.log" >"$tmp/legacy-cc.records"
      printf 'OCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\tbadly owned claim\tthe trace job\n' \
        >>"$tmp/legacy-cc.records"
      ;;
    bad-ci-job)
      cat "$tmp/identity-cc.log" >"$tmp/legacy-cc.records"
      printf 'OCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\tshort ci-job claim\tci-job:ci.yml:run:windows-latest:runtest\n' \
        >>"$tmp/legacy-cc.records"
      ;;
    control-owner)
      cat "$tmp/identity-cc.log" >"$tmp/legacy-cc.records"
      printf 'OCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\tcarriage claim\tci-step:ci.yml:t/runtest-x:Trace\rleg\n' \
        >>"$tmp/legacy-cc.records"
      ;;
    owned-backend)
      cat "$tmp/identity-cc.log" >"$tmp/legacy-cc.records"
      printf 'OCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\towned backend claim\tplain-run:t/runtest-x:--forced\n' \
        >>"$tmp/legacy-cc.records"
      ;;
    log)
      printf 'SKIPPED on cc (vacuous): common unevaluated claim\n' >"$tmp/legacy-cc.records"
      grep -v '^OCANNL_TOOL_VERDICT_ACTION' "$tmp/identity-cc.log" >>"$tmp/legacy-cc.records"
      ;;
    orphan)
      grep -v '^OCANNL_TOOL_VERDICT_ACTION' "$tmp/identity-cc.log" >"$tmp/legacy-cc.records"
      cat "$tmp/identity-cc.log" >>"$tmp/legacy-cc.records"
      ;;
  esac
  set +e
  legacy_error=$("$aggregate" \
    --known cc --known metal \
    --known-box m4-max \
    --run cc m4-max "$tmp/legacy-cc.records" --run metal m4-max "$tmp/identity-metal.log" 2>&1)
  legacy_error_rc=$?
  set -e
  [ "$legacy_error_rc" -eq 2 ]
  grep -q '^aggregate-skips: cannot extract compatible skip records from ' <<<"$legacy_error"
done
# An outside-sweep record with no owner field is a swept commit whose Verdict
# predates owners (today's refuses to write one): it still joins neither
# intersection, and the report says its owner went unrecorded.
cat "$tmp/identity-cc.log" >"$tmp/unowned-cc.records"
printf 'OCANNL_TOOL_VERDICT_SKIP\toutside-sweep\tfixture.exe\tunowned claim\n' >>"$tmp/unowned-cc.records"
unowned_report=$("$aggregate" \
  --known cc --known metal \
  --known-box m4-max \
  --run cc m4-max "$tmp/unowned-cc.records" --run metal m4-max "$tmp/identity-metal.log")
grep -q '^result: PASS -- no claim was skipped on every known backend$' <<<"$unowned_report"
grep -qxF 'outside the sweep: fixture.exe: unowned claim -- owner not recorded (a swept commit predating gh-ocannl-926)' \
  <<<"$unowned_report"
absent 'skipped on every .*unowned claim' <<<"$unowned_report"

# A record kind this aggregator does not judge -- the bypass record gh-ocannl-996
# proposes, from a newer swept commit -- passes through, so the same records
# still aggregate as they did.
cp "$tmp/identity-cc.log" "$tmp/future-cc.records"
printf 'OCANNL_TOOL_VERDICT_BYPASS\tcontended\tverdict_skip_probe.exe\ta hatched claim\n' \
  >>"$tmp/future-cc.records"
future_kind=$("$aggregate" \
  --known cc --known metal \
  --run cc m4-max "$tmp/future-cc.records" --run metal m4-max "$tmp/identity-metal.log")
grep -q '^result: PASS -- no claim was skipped on every known backend$' <<<"$future_kind"

# A successful analysis whose destination stops accepting bytes is still a
# harness failure. A read-only descriptor makes the first report write fail
# deterministically without relying on a device Dune's sandbox may deny; the
# explicit success exit below it must not erase that error.
: >"$tmp/read-only-report"
exec 8<"$tmp/read-only-report"
set +e
"$aggregate" "${aggregate_args[@]}" >&8 2>"$tmp/report-write.err"
report_write_rc=$?
set -e
exec 8<&-
[ "$report_write_rc" -eq 2 ]
grep -q '^aggregate-skips: cannot write report$' "$tmp/report-write.err"

# Standalone unset-locale guard (gh-ocannl-2484): aggregate-skips.sh runs
# sort/comm in subshells and pipelines. Verify via an awk PATH stub that unset
# or empty LANG/LC_ALL exports LANG=C while preserving LC_CTYPE, caller-supplied
# LANG/LC_ALL, and identical output.
agg_locale_bin="$tmp/agg-locale-bin"
mkdir -p "$agg_locale_bin"
real_awk=$(command -v awk)
cat >"$agg_locale_bin/awk" <<EOF
#!/bin/sh
if [ -n "\${AGG_LOCALE_OUT:-}" ] && [ ! -e "\$AGG_LOCALE_OUT" ]; then
  printf 'LANG=%s LC_ALL=%s LC_CTYPE=%s\n' "\${LANG-<unset>}" "\${LC_ALL-<unset>}" "\${LC_CTYPE-<unset>}" >"\$AGG_LOCALE_OUT"
fi
exec "$real_awk" "\$@"
EOF
chmod +x "$agg_locale_bin/awk"
agg_locale_out="$tmp/agg-locale-seen"
rm -f "$agg_locale_out"
unset_locale_report=$(env -u LANG -u LC_ALL LC_CTYPE=UTF-8 PATH="$agg_locale_bin:$PATH" \
  AGG_LOCALE_OUT="$agg_locale_out" "$aggregate" \
  --known cc --known metal \
  --run cc m4-max "$tmp/future-cc.records" --run metal m4-max "$tmp/identity-metal.log")
[ "$unset_locale_report" = "$future_kind" ]
[ "$(cat "$agg_locale_out" 2>/dev/null)" = 'LANG=C LC_ALL=<unset> LC_CTYPE=UTF-8' ]
rm -f "$agg_locale_out"
empty_locale_report=$(env LANG= LC_ALL= LC_CTYPE=UTF-8 PATH="$agg_locale_bin:$PATH" \
  AGG_LOCALE_OUT="$agg_locale_out" "$aggregate" \
  --known cc --known metal \
  --run cc m4-max "$tmp/future-cc.records" --run metal m4-max "$tmp/identity-metal.log")
[ "$empty_locale_report" = "$future_kind" ]
[ "$(cat "$agg_locale_out" 2>/dev/null)" = 'LANG=C LC_ALL= LC_CTYPE=UTF-8' ]
rm -f "$agg_locale_out"
lang_locale_report=$(env -u LC_ALL LANG=en_US.UTF-8 LC_CTYPE=UTF-8 PATH="$agg_locale_bin:$PATH" \
  AGG_LOCALE_OUT="$agg_locale_out" "$aggregate" \
  --known cc --known metal \
  --run cc m4-max "$tmp/future-cc.records" --run metal m4-max "$tmp/identity-metal.log")
[ "$lang_locale_report" = "$future_kind" ]
[ "$(cat "$agg_locale_out" 2>/dev/null)" = 'LANG=en_US.UTF-8 LC_ALL=<unset> LC_CTYPE=UTF-8' ]
rm -f "$agg_locale_out"
lcall_locale_report=$(env -u LANG LC_ALL=POSIX LC_CTYPE=UTF-8 PATH="$agg_locale_bin:$PATH" \
  AGG_LOCALE_OUT="$agg_locale_out" "$aggregate" \
  --known cc --known metal \
  --run cc m4-max "$tmp/future-cc.records" --run metal m4-max "$tmp/identity-metal.log")
[ "$lcall_locale_report" = "$future_kind" ]
[ "$(cat "$agg_locale_out" 2>/dev/null)" = 'LANG=<unset> LC_ALL=POSIX LC_CTYPE=UTF-8' ]

# Hold one run after it owns the worktree lock, then replace its history with
# the old schema. A competing launch must refuse at the lock without migrating
# that file; this deterministically pins migration behind serialization.
wait_prefix=$tmp/migration-lock
SWEEP_TEST_WAIT_PREFIX=$wait_prefix run_sweep >"$tmp/holder.out" 2>"$tmp/holder.err" &
holder_pid=$!
for ((waited = 0; waited < wait_ticks; waited++)); do
  [ -e "$wait_prefix.ready" ] && break
  sleep 0.05
done
[ -e "$wait_prefix.ready" ]
printf 'when\tmachine\tbackend\tref\toutcome\tseconds\ttarget\tslow\tlog\n' >"$state/history.tsv"
printf '20260820T000000Z\tlocal\tcc\tdeadbee\tpass\t1\t<all>\t0\t-\n' >>"$state/history.tsv"
set +e
SWEEP_TEST_WAIT_PREFIX= run_sweep >"$tmp/competitor.out" 2>"$tmp/competitor.err"
competitor_rc=$?
set -e
[ "$competitor_rc" -eq 2 ]
[ "$(head -1 "$state/history.tsv")" = "$(printf 'when\tmachine\tbackend\tref\toutcome\tseconds\ttarget\tslow\tlog')" ]
touch "$wait_prefix.release"
wait "$holder_pid"
holder_pid=

# A red GPU unit must carry its RTC context (gh-ocannl-784): the flags the
# kernels were compiled under and which toolkit did it, beside the failure rather
# than nowhere. `metal` is the case this can pin without hardware and without a
# reachable remote -- it is a LOCAL unit, and its context block is built only from
# `command -v` guards plus the pure option-builder alias, so on a machine with no
# macOS tooling it still prints the production property sequence and proves the
# block was emitted, reached the log, and was carried into the fingerprint. The
# cuda and hip arms differ from it only in which discovery commands they guard.
#
# A red unit, not a green one: this is diagnosis, and emitting it on a pass would
# run dune a second time on every sweep.
# The failure text the fake dune writes. Its remaining lines are the shapes
# the CUDA and HIP `compile_program` append to their compiler's message when a
# compile fails, and `compile_metal_source` appends to a Metal failure -- as
# opposed to the pure policy vectors the context block prints. `fingerprint` is
# backend-blind, so the local metal unit pins all three lines' extraction;
# producing them is separately covered on their hardware boxes. All three
# vectors come from their production renderers through the OCaml driver, so
# this fixture cannot drift from any source of truth (gh-ocannl-881,
# gh-ocannl-849); the nvrtc one carries the driver's sentinel include and
# architecture slots, which is what makes its line unmistakable below.
case $rendered_nvrtc_options in
  *sentinel*) ;;
  *)
    printf 'sweep_harness: nvrtc vector lost its sentinel: %s\n' "$rendered_nvrtc_options" >&2
    false
    ;;
esac
# The metal vector has no sentinel to lose: this arm pins the production
# property sequence itself, so there is nothing artificial in it to look for.
# What it must not silently become is EMPTY -- the whole-line check below would
# then hold against a bare `metal options: ` prefix, and its controls with it.
case $rendered_metal_options in
  '')
    printf 'sweep_harness: metal vector rendered empty\n' >&2
    false
    ;;
esac
rtc_failure='Fatal error: exception nvrtc_compile_program k.cu: nvrtc: error: no
nvrtc options: '"$rendered_nvrtc_options"
rtc_failure=$rtc_failure$'\nhiprtc options: '"$rendered_hip_options"
rtc_failure=$rtc_failure$'\nmetal options: '"$rendered_metal_options"
SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$rtc_failure \
  run_sweep_backend metal >"$tmp/metal.out" 2>&1
grep -q 'm4-max/metal: fail' "$tmp/metal.out"
# The recorded outcome is the column the collection must not be able to corrupt.
# Folded into the unit, the diagnostic shares the unit's CAP, and a red suite that
# ran the cap down would be filed as `timeout` -- coverage lost -- instead of as
# the failure it was (Codex P2 on PR #510). The structural guarantee is that
# collection happens strictly after `record`; this pins the column it protects.
[ "$(awk -F '\t' '$3 == "metal" { print $5 }' "$state/history.tsv" | tail -1)" = fail ]
metal_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
[ -n "$metal_log" ]
[ -f "$metal_log" ]
grep -q '^=== rtc-context (metal) ===$' "$metal_log"
grep -q '^=== end rtc-context ===$' "$metal_log"
grep -q 'rtc option policy from arrayjit/test/runtest-test_metal_compile_options' "$metal_log"
# The fingerprint is what a caller diffs against yesterday's, so the block has to
# reach it and not merely the log.
grep -q '^=== rtc-context (metal) ===$' "${metal_log%.log}.fingerprint"
# And so does the effective vector of a failed compile, which reaches the log as
# an ordinary line of the exception message: it begins neither at an error site
# nor at `Error`/`Fatal error`/`Exception`, so before its own selector existed it
# stopped at the log and never reached the file callers diff.
grep -Fxq "nvrtc options: $rendered_nvrtc_options" "${metal_log%.log}.fingerprint"
# Negative control for that extraction: the vector is required WHOLE, as one
# line. A selector that stopped at the first space, or a fingerprint that held
# the line under another prefix, would still satisfy a substring match; both
# the truncated vector and a deliberately altered one must fail the whole-line
# check the positive assertion relies on.
truncated_nvrtc_options=${rendered_nvrtc_options% *}
[ "$truncated_nvrtc_options" != "$rendered_nvrtc_options" ]
absent -Fx "nvrtc options: $truncated_nvrtc_options" "${metal_log%.log}.fingerprint"
altered_nvrtc_options=${rendered_nvrtc_options/sentinel/altered}
[ "$altered_nvrtc_options" != "$rendered_nvrtc_options" ]
absent -Fx "nvrtc options: $altered_nvrtc_options" "${metal_log%.log}.fingerprint"
grep -Fxq "hiprtc options: $rendered_hip_options" "${metal_log%.log}.fingerprint"
assert_metal_options() {
  if grep -Fxq "metal options: $1" "$2"; then return 0; fi
  echo 'metal fingerprint differs from rendered options' >&2
  return 1
}
assert_metal_options "$rendered_metal_options" "${metal_log%.log}.fingerprint"
printf 'metal options: %s-MUTANT\n' "$rendered_metal_options" >"$tmp/metal-mutant.fingerprint"
harness_rejected 1 '^metal fingerprint differs from rendered options$' \
  "$tmp/metal-mutant-rejection" assert_metal_options \
  "$rendered_metal_options" "$tmp/metal-mutant.fingerprint"
# And the same whole-line controls, for the same reason. With no sentinel to
# corrupt, the alteration rewrites the first property's VALUE -- a spelling no
# renderer output can produce -- rather than a slot the fixture invented.
truncated_metal_options=${rendered_metal_options% *}
[ "$truncated_metal_options" != "$rendered_metal_options" ]
absent -Fx "metal options: $truncated_metal_options" "${metal_log%.log}.fingerprint"
altered_metal_options=${rendered_metal_options/=/=altered-}
[ "$altered_metal_options" != "$rendered_metal_options" ]
absent -Fx "metal options: $altered_metal_options" "${metal_log%.log}.fingerprint"

# A historical GPU suite has only the targets declared at its pinned revision.
historical_metal_env=$tmp/opam.env-calls-historical-metal
SWEEP_TEST_ENV_CALLS=$historical_metal_env run_sweep_backend metal --ref "$fixture_sha" \
  >"$tmp/historical_metal.out" 2>&1
grep -q 'm4-max/metal: incremental-pass' "$tmp/historical_metal.out"
[ "$(cat "$historical_metal_env")" = "$(printf 'metal|||\texec -- dune build @runtest @train')" ]

# And a GREEN unit must NOT pay for it -- the same backend, so the only thing
# that differs is the outcome. The log path is derived from the sweep's timestamp
# and may well be the one above, rewritten: that is fine and is itself part of the
# check, since the assertions on the failing run have already read it.
metal_env=$tmp/opam.env-calls-metal
SWEEP_TEST_ENV_CALLS=$metal_env run_sweep_backend metal >"$tmp/metal_pass.out" 2>&1
[ "$(cat "$metal_env")" = "$(printf 'metal|||\texec -- dune build @runtest @train @bin/twin-tile-dry')" ]
grep -q 'm4-max/metal: incremental-pass' "$tmp/metal_pass.out"
metal_pass_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
[ -f "$metal_pass_log" ]
absent 'rtc-context' "$metal_pass_log"

# The per-test cap (gh-ocannl-1211), the watcher tools/test-run.sh runs, beside a GPU unit's
# suite leg: a test past it ends the unit as `timeout` naming the test, and the test does not
# survive the unit. A CPU unit, and a GPU unit with the cap lifted, wait the test out. Skipped
# where a `$0`-renamed process does not read back as `dune` in ps.
hang_probe=$(perl -e '$0 = "dune"; print qx{ps -o comm= -p $$}' 2>/dev/null)
case $hang_probe in
  *dune*)
    hang_pid=$tmp/hung-test.pid
    rm -f "$hang_pid"
    hung=$(SWEEP_TEST_OPAM_HANG=60 SWEEP_TEST_OPAM_HANG_PID=$hang_pid SWEEP_TEST_TEST_CAP=2 \
      run_sweep_backend metal 2>&1)
    grep -q 'm4-max/metal: timeout' <<<"$hung"
    grep -q "m4-max/metal: hung test, past the per-test cap: pid $(cat "$hang_pid") has run [0-9]*s, past the 2s cap: sleep 60" \
      <<<"$hung"
    if hung_test_survives "$hang_pid" local; then exit 1; fi
    hung_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
    grep -q 'Legitimately long? Rerun with OCANNL_TOOL_SWEEP_TEST_CAP=0, or a larger cap' "$hung_log"
    for hang_leg in cc:2 metal:0; do
      rm -f "$hang_pid"
      hang_waited=$(SWEEP_TEST_OPAM_HANG=4 SWEEP_TEST_OPAM_HANG_PID=$hang_pid SWEEP_TEST_TEST_CAP=${hang_leg#*:} \
        run_sweep_backend "${hang_leg%%:*}" 2>&1)
      grep -q "m4-max/${hang_leg%%:*}: incremental-pass" <<<"$hang_waited"
      absent 'per-test cap' <<<"$hang_waited"
    done
    ;;
  *) printf 'sweep harness: per-test cap legs skipped: ps does not read a renamed process as dune here\n' >&2 ;;
esac

# The device probe (gh-ocannl-1252), through the stand-in: a GPU unit asks its backend once, from
# the worktree's test/config, before any dune leg that runs a test; a query that does not answer
# ends the unit as `error` named DEVICE UNHEALTHY, with no suite started and the query killed, in
# a minute rather than at the first test's per-test cap. One that answers is in the log and the
# unit runs; a CPU unit asks nothing.
probe_calls=$tmp/probe.calls
: >"$probe_calls"
calls_before=$(awk 'END { print NR }' "$calls")
unhealthy=$(SWEEP_TEST_DEVICE_PROBE=$fake_bin/fake-device-probe SWEEP_TEST_DEVICE_PROBE_CAP=1 \
  SWEEP_TEST_PROBE_HANG_AT=1 run_sweep_backend metal 2>&1)
grep -q 'm4-max/metal: error ' <<<"$unhealthy"
grep -q '^  m4-max/metal: DEVICE UNHEALTHY, dune not started: a fresh device query for metal did not answer within 1s$' \
  <<<"$unhealthy"
[ "$(awk -F '\t' '$3 == "metal" { print $5 }' "$state/history.tsv" | tail -1)" = error ]
unhealthy_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^  metal: NO ANSWER within 1s; the query was killed$' "$unhealthy_log"
grep -q 'journalctl -k' "$unhealthy_log"
# Asked once (probe_queries: the stand-in's own record of the hung query is load-dependent); no
# test leg started after it.
[ "$(probe_queries "$unhealthy_log")" = 1 ]
absent '@runtest' < <(tail -n "+$((calls_before + 1))" "$calls")
# The wedged query was killed. Its pid is known only once the stand-in has run its first lines; one
# killed before that ran nothing that could outlive the bound (the bound KILLs the query's whole
# group), and the warm-up above keeps that the exception.
if [ -s "$probe_calls.pid" ]; then
  probe_query=$(cat "$probe_calls.pid")
  if pid_alive "$probe_query"; then
    kill -KILL "$probe_query" 2>/dev/null || true
    printf 'sweep_harness: the wedged query (pid %s) outlived its bound\n' "$probe_query" >&2
    exit 1
  fi
else
  printf 'sweep_harness: the wedged query was killed before its stand-in ran (a loaded box)\n' >&2
fi
rm -f "$probe_calls.pid"
# The same refusal when the query is killed before its first line, as a loaded box can make it
# (gh-ocannl-1807): the sweep's record still counts the one query, where the stand-in's own says
# nothing -- the control that the count above does not depend on the start-up.
: >"$probe_calls"
slow_start=$(SWEEP_TEST_DEVICE_PROBE=$fake_bin/fake-device-probe SWEEP_TEST_DEVICE_PROBE_CAP=1 \
  SWEEP_TEST_PROBE_SILENT=1 run_sweep_backend metal 2>&1)
grep -q '^  m4-max/metal: DEVICE UNHEALTHY, dune not started: a fresh device query for metal did not answer within 1s$' \
  <<<"$slow_start"
slow_start_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
[ "$(probe_queries "$slow_start_log")" = 1 ]
[ ! -s "$probe_calls" ]
[ ! -e "$probe_calls.pid" ]
: >"$probe_calls"
answered=$(SWEEP_TEST_DEVICE_PROBE=$fake_bin/fake-device-probe run_sweep_backend metal 2>&1)
grep -q 'm4-max/metal: incremental-pass' <<<"$answered"
absent 'DEVICE UNHEALTHY' <<<"$answered"
answered_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^sweep: device probe: metal: answered in ' "$answered_log"
[ "$(probe_queries "$answered_log")" = 1 ]
# The query that answered ran to its first line, so it says where it was asked from: the
# worktree's test/config.
[ "$(awk 'END { print NR }' "$probe_calls")" = 1 ]
grep -q '/test/config --ocannl_backend=metal$' "$probe_calls"
: >"$probe_calls"
cpu_unprobed=$(SWEEP_TEST_DEVICE_PROBE=$fake_bin/fake-device-probe SWEEP_TEST_PROBE_HANG_AT=1 \
  run_sweep_backend cc 2>&1)
grep -q 'm4-max/cc: incremental-pass' <<<"$cpu_unprobed"
[ ! -s "$probe_calls" ]

# Both of dune's location spellings must reach the fingerprint, and a dune
# location must reduce to the stanza it names. `lines N-M` is what a stanza
# whose action exited non-zero produces -- how every explicit-rule test in this
# repository fails -- and matching only the singular `line N` left such a unit
# with an EMPTY fingerprint, which compares equal to any other empty one: the
# consumer that diffs against the previous non-pass run filed a red suite as
# unchanged and said nothing. The excerpt below is a real dune stanza-error
# shape, elision marker included.
#
# The identifier is NOT reliably a bare word on its keyword's line, so the
# shapes this repository's dune files actually use are all present below: bare,
# quoted, wrapped so the keyword ends one line and its value begins the next,
# and nested as `(alias (name x))`. Reading only the same-line bare form leaves
# the others falling back to the shifting span -- the very thing this
# normalization exists to avoid -- while looking like it works, because the
# fallback is silent.
dune_failure='File "test/operations/dune", lines 4683-4700, characters 0-533:
4683 | (rule
4684 |  ; ocannl-backend: none -- a comment, not a name
4685 |  (alias runtest-fixture_stanza)
......
4700 |    %{dep:fixture.exe})))
File "test/operations/dune", lines 273-280, characters 0-100:
 273 | (rule
 274 |  (target "backend-0-0.log.actual")
 275 |  (package neural_nets_lib)
File "test/operations/dune", lines 669-676, characters 0-100:
 669 | (rule
 670 |  (targets
 671 |   zero_out_local_decl-unoptimized.ll.actual
 672 |   zero_out_local_decl.extension.actual)
File "test/operations/dune", lines 72-80, characters 0-100:
  72 | (alias
  73 |  (name slow)
  74 |  (deps
File "test/operations/dune", lines 990-999, characters 0-100:
 990 | (rule
......
 999 |    %{dep:whatever.exe})))
File "test/operations/fixture.expected", line 1, characters 0-0:
FAILED: 1 check did not hold.'
SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$dune_failure \
  run_sweep >"$tmp/dune_fail.out" 2>&1
grep -q 'm4-max/cc: fail' "$tmp/dune_fail.out"
dune_fail_fp=$(awk -F '\t' '$3 == "cc" { print $9 }' "$state/history.tsv" | tail -1)
dune_fail_fp=${dune_fail_fp%.log}.fingerprint
# The stanza name, not the span: line numbers in a dune file shift under any
# edit to that file, so a fingerprint keyed on them reports wholesale change
# when an unrelated stanza is inserted above -- overstating the very thing the
# diff is asked to measure.
grep -q '^File "test/operations/dune", alias runtest-fixture_stanza$' "$dune_fail_fp"
absent '4683' "$dune_fail_fp"
# A comment preceding the stanza field must not be mistaken for its name.
absent 'ocannl-backend' "$dune_fail_fp"
# A quoted identifier, and one dune wrapped onto the line after its keyword.
grep -q '^File "test/operations/dune", target "backend-0-0.log.actual"$' "$dune_fail_fp"
grep -q '^File "test/operations/dune", targets zero_out_local_decl-unoptimized.ll.actual$' \
  "$dune_fail_fp"
# `(alias (name x))` is named by the nested field, not by the outer keyword:
# a keyword left pending must be abandoned when the value turns out to be a form.
grep -q '^File "test/operations/dune", name slow$' "$dune_fail_fp"
absent 'alias name' "$dune_fail_fp"
# The one honest fallback: dune elided everything identifying, so the span is
# all there is. Silence here would be a stanza mis-attributed to a neighbour.
grep -q '^File "test/operations/dune", lines 990-999$' "$dune_fail_fp"
# A non-dune location keeps its line number, which is stable and is what a
# reader needs there.
grep -q '^File "test/operations/fixture.expected", line 1$' "$dune_fail_fp"

# A non-pass whose log yields nothing extractable is its own condition, not a
# fingerprint of zero failures. Left empty it compares equal to the previous
# empty one, so the diffing consumer reports no change; the sentinel makes the
# file differ from a real fingerprint in either direction, and the summary
# carries it to the human, the channel the scheduled routine actually quotes.
SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT='a red suite that named no error site' \
  run_sweep >"$tmp/blank_fail.out" 2>&1
grep -q 'm4-max/cc: fail' "$tmp/blank_fail.out"
grep -q '^  m4-max/cc: (no fingerprintable diagnostics -- read the log) -- ' \
  "$tmp/blank_fail.out"
blank_fail_fp=$(awk -F '\t' '$3 == "cc" { print $9 }' "$state/history.tsv" | tail -1)
blank_fail_fp=${blank_fail_fp%.log}.fingerprint
[ -s "$blank_fail_fp" ]
grep -q '^(no fingerprintable diagnostics -- read the log)$' "$blank_fail_fp"

# The launcher must bind the physical local host to its stable fleet ID. With
# that identity absent the sweep refuses before it can write a mislabeled row;
# a hard-coded m4-max local unit would make this control pass incorrectly.
set +e
local_identity_error=$(SWEEP_TEST_LOCAL_BOX= run_sweep 2>&1)
local_identity_error_rc=$?
set -e
[ "$local_identity_error_rc" -eq 2 ]
grep -q "^sweep: set OCANNL_TOOL_SWEEP_LOCAL_BOX to this host's portable measurement-box ID$" \
  <<<"$local_identity_error"

# A path separator in the local ID must be rejected before it becomes part of a
# per-unit log path. The DIGESTS parser applies the same portable-ID grammar to
# declared and recorded origins.
set +e
unsafe_identity_error=$(SWEEP_TEST_LOCAL_BOX='m4/max' run_sweep 2>&1)
unsafe_identity_error_rc=$?
set -e
[ "$unsafe_identity_error_rc" -eq 2 ]
grep -q "^sweep: set OCANNL_TOOL_SWEEP_LOCAL_BOX to this host's portable measurement-box ID$" \
  <<<"$unsafe_identity_error"

# An --only typo is refused, with the backends that would have been accepted:
# a selector that matches nothing would otherwise record nothing and exit 0
# (sweep.sh says so at the check). Every positive run of this harness goes
# through `--only cc`, the first backend the table lists -- the exact value the
# check once refused on the ubuntu CI leg (gh-ocannl-949) -- so this is the
# negative half of that control, not a restatement of it.
set +e
only_typo_error=$(run_sweep_backend cudaa 2>&1)
only_typo_error_rc=$?
set -e
[ "$only_typo_error_rc" -eq 2 ]
grep -q "^sweep: unknown backend 'cudaa'; known: cc metal cuda hip multidev_cc" <<<"$only_typo_error"

# A unit with a dune job cap -- the per-unit table names minix/hip, a unit this
# harness cannot reach, so the run-wide override stands in -- compiles at full
# width under `@check` and only then runs its tests under `-j`. The compile
# leg's status is dropped on purpose (test_cmd says why), so the verdict must
# still come from the capped call, and the cap must not reach the uncapped
# units: the run before this one recorded no `@check` and no `-j`.
capped=$(SWEEP_TEST_JOBS=2 run_sweep --force)
grep -q 'm4-max/cc: pass .*execution=forced' <<<"$capped"
[ "$(tail -3 "$calls" | sed -n '1p')" = 'exec -- dune clean' ]
[ "$(tail -3 "$calls" | sed -n '2p')" = 'exec -- dune build @check' ]
[ "$(tail -3 "$calls" | sed -n '3p')" = 'exec -- dune build -j 2 --force @runtest @train' ]
absent 'dune build \(-j\|@check\)' <<<"$(tail -4 "$calls" | sed -n '1p')"
# A capped --target run keeps its narrow meaning: the cap reaches the test call,
# and no workspace-wide `@check` runs ahead of it to eat the unit's deadline on
# code the target never reaches.
capped_target=$(SWEEP_TEST_JOBS=2 run_sweep_args --target state-probe)
[ "$(tail -1 "$calls")" = 'exec -- dune runtest -j 2 state-probe' ]
absent '@check' <<<"$(tail -2 "$calls" | sed -n '1p')"

# Every unqualified --target fixture above is scoped to cc by run_sweep_args;
# the recorder must still be empty after state-probe, pre-diff-probe and the
# capped target. Without that default these cases walk cuda and hip, coupling
# the harness to whether the real lab aliases happen to be awake.
[ ! -s "$ssh_calls" ]
# Explicit remote selection remains possible and reaches only the fake ssh.
# This is the opposing control for the default rather than a blanket removal
# of the remote units from nested sweeps.
remote_opt_in=$(run_sweep_args --only cuda --target state-probe)
grep -q 'rog-nv/cuda: skip (unreachable)' <<<"$remote_opt_in"
grep -q 'rog-nv-linux' "$ssh_calls"
absent 'minix-amd' "$ssh_calls"
absent -- '-wsl' "$ssh_calls"

# The GPU destinations follow the site's boot kind (gh-ocannl-1030). rog and minix are dual-boot,
# only the booted system answers, and the sweep once hard-coded the `-wsl` aliases -- so from the
# first native-Ubuntu boot every GPU unit and multidev_cc recorded `skip (unreachable)`, the same
# row a sleeping box writes. Each case below starts from an empty recorder, and each asks the fake
# ssh for exactly the aliases its table names and no other.
#
# WSL boot: both boxes through their WSL guests.
: >"$ssh_calls"
dest_wsl=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh \
  run_sweep_args --only cuda --only hip --only multidev_cc --target dest-wsl-probe)
grep -q '^destinations: rog-nv=rog-nv-wsl minix=minix-amd-wsl tuf=tuf-amd-linux$' <<<"$dest_wsl"
# The WSL table keeps tuf on its Linux -- and asleep (the fake's default), it is a gate that dials
# nothing, which is why no `-linux` alias reaches the recorder below.
grep -q '^  tuf/hip: gate (tuf not up: router-active=? os=-- linux=--)$' <<<"$dest_wsl"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$dest_wsl"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$dest_wsl"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$dest_wsl"
grep -q ' rog-nv-wsl ' "$ssh_calls"
grep -q ' minix-amd-wsl ' "$ssh_calls"
absent -- '-linux' "$ssh_calls"
# Native boot (the default table): both boxes through native Ubuntu, and each lane still reserves
# ITS box -- the lock is the box's, whichever system it booted, so a `-linux` alias must name the
# same lock file the `-wsl` one did. The lane locks earlier cases left behind are removed first, so
# the files' presence afterwards is this run's evidence.
: >"$ssh_calls"
rm -f "$tmp/lab-locks/rog.lock" "$tmp/lab-locks/minix.lock"
rm -f "$wake_lab_calls.contract"
dest_linux=$(run_sweep_args --only cuda --only hip --only multidev_cc --target dest-linux-probe)
grep -q '^destinations: rog-nv=rog-nv-linux minix=minix-amd-linux tuf=tuf-amd-linux$' <<<"$dest_linux"
# ...and wake-lab.sh agreed on every one of those boxes' locks, asked once per box (gh-ocannl-1025).
grep -qF "lab locks: agree with $fake_bin/wake-lab.sh for rog minix tuf" <<<"$dest_linux"
[ "$(cat "$wake_lab_calls.contract")" = \
  "$(printf '%s\n' endpoint-map 'lock-path rog' 'lock-path minix' 'lock-path tuf')" ]
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$dest_linux"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$dest_linux"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$dest_linux"
grep -q ' rog-nv-linux ' "$ssh_calls"
grep -q ' minix-amd-linux ' "$ssh_calls"
absent -- '-wsl' "$ssh_calls"
[ -e "$tmp/lab-locks/rog.lock" ]
[ -e "$tmp/lab-locks/minix.lock" ]
grep -q '^ocannl sweep ' "$tmp/lab-locks/rog.lock"
grep -q '^ocannl sweep ' "$tmp/lab-locks/minix.lock"
# An unreadable kind refuses the RUN at startup -- exit 2, nothing contacted, no history row and
# no run record -- rather than guessing an alias and filing the guess's failure as a sleeping box.
# The refusal says which table, which box, and what to set instead.
# Every check says what it saw and RETURNS rather than failing in place: errtrace would fire the
# trap on a bare predicate in here, but it names the predicate (and, on macOS's bash 3.2, only the
# function's first line), not which run it was checking; a nonzero return is caught at the call
# site, which names the run.
dest_refused() { # rc output target -- asserts the startup-refusal shape for that run
  if [ "$1" -ne 2 ]; then
    printf 'sweep_harness: %s exited %s, not the startup refusal 2:\n%s\n' "$3" "$1" "$2" >&2
    return 1
  fi
  if [ -s "$ssh_calls" ]; then
    printf 'sweep_harness: %s contacted ssh before refusing:\n' "$3" >&2
    cat "$ssh_calls" >&2
    return 1
  fi
  absent "$3" "$state/history.tsv" || return 1
  absent '^run: ' <<<"$2" || return 1
  absent '^lanes:' <<<"$2" || return 1
}
: >"$ssh_calls"
set +e
dest_missing=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh \
  run_sweep_args --only cuda --target dest-missing-probe 2>&1)
dest_missing_rc=$?
set -e
dest_refused "$dest_missing_rc" "$dest_missing" dest-missing-probe
grep -qF "sweep: cannot read the site host table $tmp/no-such-hosts.sh for rog's boot kind (set WAKE_LAB_HOSTS, or name the destination with OCANNL_TOOL_SWEEP_DEST_ROG)" \
  <<<"$dest_missing"
grep -q '^sweep: no ssh destination for rog-nv/cuda; refusing to guess one$' <<<"$dest_missing"
# ...and only a SELECTED remote unit needs one: a local-only run on a host with no site table (CI,
# a developer's machine) runs as before. The opposing control for the refusal above.
dest_local_only=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh run_sweep_args --target dest-local-probe)
grep -q '^  m4-max/cc: incremental-pass ' <<<"$dest_local_only"
absent '^destinations:' <<<"$dest_local_only"
absent '^lab locks:' <<<"$dest_local_only"
[ ! -s "$ssh_calls" ]
# A kind the sweep has no alias for.
set +e
dest_bogus=$(SWEEP_TEST_HOSTS=$tmp/hosts-bogus.sh \
  run_sweep_args --only hip --target dest-bogus-probe 2>&1)
dest_bogus_rc=$?
set -e
dest_refused "$dest_bogus_rc" "$dest_bogus" dest-bogus-probe
grep -qF "sweep: the site host table $tmp/hosts-bogus.sh gives no usable boot kind for minix (kind_of minix: 'win'; expected linux or wsl)" \
  <<<"$dest_bogus"
grep -q '^sweep: no ssh destination for minix/hip; refusing to guess one$' <<<"$dest_bogus"
# A table with no kind_of at all.
set +e
dest_no_kind_of=$(SWEEP_TEST_HOSTS=$tmp/hosts-no-kind-of.sh \
  run_sweep_args --only cuda --target dest-no-kind-of-probe 2>&1)
dest_no_kind_of_rc=$?
set -e
dest_refused "$dest_no_kind_of_rc" "$dest_no_kind_of" dest-no-kind-of-probe
grep -qF "gives no usable boot kind for rog (kind_of rog: '<none>'; expected linux or wsl)" \
  <<<"$dest_no_kind_of"
# ...even when the launcher exports a kind_of of its own: bash imports it into the sweep, and only
# the TABLE's function may answer. `env` passes the exported function through to the nested sweep.
kind_of() { echo linux; }
export -f kind_of
set +e
dest_inherited_kind_of=$(SWEEP_TEST_HOSTS=$tmp/hosts-no-kind-of.sh \
  run_sweep_args --only cuda --target dest-inherited-kind-of-probe 2>&1)
dest_inherited_kind_of_rc=$?
set -e
unset -f kind_of
dest_refused "$dest_inherited_kind_of_rc" "$dest_inherited_kind_of" dest-inherited-kind-of-probe
grep -qF "gives no usable boot kind for rog (kind_of rog: '<none>'; expected linux or wsl)" \
  <<<"$dest_inherited_kind_of"
# One box known and the other not: rog's lane must not have started, or the run would have swept
# the half it could reach and reported the rest in a row that reads like a sleeping box.
set +e
dest_half=$(SWEEP_TEST_HOSTS=$tmp/hosts-half.sh \
  run_sweep_args --only cuda --only hip --target dest-half-probe 2>&1)
dest_half_rc=$?
set -e
dest_refused "$dest_half_rc" "$dest_half" dest-half-probe
grep -q '^sweep: no ssh destination for minix/hip; refusing to guess one$' <<<"$dest_half"
# The per-run override names a destination outright, and needs no table for that box...
dest_override=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh SWEEP_TEST_DEST_ROG=rog-nv-linux \
  run_sweep_args --only cuda --target dest-override-probe)
grep -q '^destinations: rog-nv=rog-nv-linux$' <<<"$dest_override"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$dest_override"
grep -q ' rog-nv-linux ' "$ssh_calls"
# ...and wins over one that says otherwise, for its box only.
: >"$ssh_calls"
dest_override_wins=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_DEST_ROG=rog-nv-linux \
  run_sweep_args --only cuda --only hip --target dest-override-wins-probe)
grep -q '^destinations: rog-nv=rog-nv-linux minix=minix-amd-wsl tuf=tuf-amd-linux$' <<<"$dest_override_wins"
absent ' rog-nv-wsl ' "$ssh_calls"
absent ' minix-amd-linux ' "$ssh_calls"
# An override must be the `-linux` or `-wsl` alias on ITS box's row of the endpoint map, and
# anything else is refused: an alias of another box (the lane would reserve the wrong lock and leave
# this one open to a restart mid-unit), the box's own Windows sshd or LAN route (no Linux to run a
# suite on), an option-shaped word, a `user@` or a second `@` (the lock is derived from the same
# string ssh parses, and every `@` spelling makes those readings disagree), and a custom alias,
# whose boot kind the `-wsl` PATH test downstream could not see.
for dest_bad in minix-amd-linux rog-nv-win rog-lan -oProxyCommand=true alice@rog-nv-linux \
  a@rog-nv-linux@elsewhere rog-lab; do
  : >"$ssh_calls"
  set +e
  dest_bad_override=$(SWEEP_TEST_DEST_ROG=$dest_bad \
    run_sweep_args --only cuda --target dest-bad-override-probe 2>&1)
  dest_bad_override_rc=$?
  set -e
  dest_refused "$dest_bad_override_rc" "$dest_bad_override" dest-bad-override-probe
  grep -qF "sweep: OCANNL_TOOL_SWEEP_DEST_ROG='$dest_bad' is not the -linux or -wsl alias on rog's row (rog-nv-linux rog-nv-win rog-nv-wsl rog-lan)" \
    <<<"$dest_bad_override"
done

# An environment-red unit -- a red whose log carries a runtime-refusal signature
# from environment-refusals.sh's ENVIRONMENT_REFUSALS table -- reruns its failing stanzas one at
# a time at `-j 1` and records which stayed red (gh-ocannl-945). The fixture is
# the 2026-09-05 minix/hip shape: one stanza refused at hip_init, one that
# crashed after (no signature of its own, still a red stanza), a multi-name
# tests stanza, and an inline expectation located in a source file. Every name
# in the tests stanza gets its own generated alias; the one inline site gets a
# bounded directory fallback. The fake opam holds the first stanza red on its
# own and clears the others. One unit (`--only metal`, the local GPU unit: the
# log's refusal names are a GPU unit's evidence only, gh-ocannl-1039, and a cc
# unit with this log is the opposing control further down); the remote ones
# would reach for ssh. A red metal unit also collects its RTC context first,
# which is one more dune call between the suite and the rerun.
# ROCr's abort after a refused SDMA queue, as one log line (ENVIRONMENT_ASSERTIONS in environment-refusals.sh).
native_abort_fixture='schedule_conv_gemm.exe: ./runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp:2003: virtual void rocr::AMD::GpuAgent::ReleaseQueueMainScratch(rocr::AMD::ScratchInfo&): Assertion `scratch.main_queue_base'"'"' failed.'
environment_failure='File "test/dune", line 2, characters 7-28:
2 |  (alias runtest-serial-probe)
Fatal error: exception hip_init:
HIP_ERROR_INVALID_DEVICE
File "test/dune", lines 5-8, characters 0-0:
5 | (rule
6 |  (alias runtest-pre-diff-probe)
......
Command got signal SEGV.
File "test/dune", lines 9-12, characters 0-0:
9 | (tests
10 |  (names "serial-alpha"
11 |   serial-beta))
12 |  (libraries fixture))
File "test/inline_expect.ml", line 1, characters 0-0:
Error: inline expectation differs
diff --git a/test/inline_expect.ml b/_build/default/test/inline_expect.ml.corrected'
serial_red=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$environment_failure \
  SWEEP_TEST_OPAM_SERIAL_RED='@test/runtest-serial-probe' \
  SWEEP_TEST_OPAM_OUT_SERIAL='File "test/dune", line 2, characters 7-28:
2 |  (alias runtest-serial-probe)
Error: the claim itself' run_sweep_backend metal --target serial-probe)
grep -q 'm4-max/metal: fail ' <<<"$serial_red"
# One dune call per stanza, so each has its own verdict; sorted, after the unit and its RTC context.
[ "$(tail -7 "$calls" | sed -n '1p')" = 'exec -- dune runtest serial-probe' ]
[ "$(tail -7 "$calls" | sed -n '2p')" = 'exec -- dune build @arrayjit/test/runtest-test_metal_compile_options --force' ]
[ "$(tail -7 "$calls" | sed -n '3p')" = 'exec -- dune build -j 1 @test/runtest-pre-diff-probe' ]
[ "$(tail -7 "$calls" | sed -n '4p')" = 'exec -- dune build -j 1 @test/runtest-serial-probe' ]
[ "$(tail -7 "$calls" | sed -n '5p')" = 'exec -- dune build -j 1 @test/runtest-serial-alpha' ]
[ "$(tail -7 "$calls" | sed -n '6p')" = 'exec -- dune build -j 1 @test/runtest-serial-beta' ]
[ "$(tail -7 "$calls" | sed -n '7p')" = 'exec -- dune build -j 1 @test/runtest' ]
# The verdict reaches all three channels: the summary, the log, the fingerprint.
grep -q 'm4-max/metal: environment-red, 4 stanzas and 1 directory fallback rerun at -j 1' \
  <<<"$serial_red"
grep -q 'm4-max/metal: serial rerun: still red: @test/runtest-serial-probe$' <<<"$serial_red"
serial_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^serial rerun: still red: @test/runtest-serial-probe$' "$serial_log"
grep -q '^serial rerun: directory fallback (1 inline site): @test/runtest$' "$serial_log"
absent '^serial rerun: unmapped:' "$serial_log"
absent '^serial rerun: all clean' "$serial_log"
grep -q '^Error: the claim itself$' "$serial_log"
grep -q '^serial rerun: still red: @test/runtest-serial-probe$' "${serial_log%.log}.fingerprint"
grep -q '^serial rerun: directory fallback (1 inline site): @test/runtest$' \
  "${serial_log%.log}.fingerprint"
# The rerun's verdict must not replace the unit's: the row still says fail.
[ "$(awk -F '\t' '$3 == "metal" { print $5 }' "$state/history.tsv" | tail -1)" = fail ]

# The same red with every stanza clean on its own: the digest carries the
# difference, so the unit-state cursor reports the fingerprint as moved.
serial_clean=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$environment_failure \
  run_sweep_backend metal --target serial-probe)
grep -q 'm4-max/metal: serial rerun: all clean$' <<<"$serial_clean"
grep -q 'm4-max/metal: fingerprint moved since the previous failure at ' <<<"$serial_clean"
serial_clean_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^serial rerun: all clean$' "${serial_clean_log%.log}.fingerprint"
absent 'still red' "${serial_clean_log%.log}.fingerprint"

# Two inline sites are still a bounded fallback. They share one directory, so
# the directory alias runs once; the site count is the cap, not the number of
# distinct aliases it happens to produce.
two_inline_failure='Fatal error: exception hip_init:
HIP_ERROR_INVALID_DEVICE
File "test/inline_one.ml", line 1, characters 0-0:
Error: first inline expectation differs
diff --git a/test/inline_one.ml b/_build/default/test/inline_one.ml.corrected
File "test/inline_two.ml", line 1, characters 0-0:
Error: second inline expectation differs
diff --git a/test/inline_two.ml b/_build/default/test/inline_two.ml.corrected'
serial_two_inline=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$two_inline_failure \
  run_sweep_backend metal --target two-inline-probe)
[ "$(tail -3 "$calls" | sed -n '1p')" = 'exec -- dune runtest two-inline-probe' ]
[ "$(tail -3 "$calls" | sed -n '3p')" = 'exec -- dune build -j 1 @test/runtest' ]
grep -q 'm4-max/metal: environment-red, 0 stanzas and 1 directory fallback rerun at -j 1' \
  <<<"$serial_two_inline"
two_inline_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^serial rerun: directory fallback (2 inline sites): @test/runtest$' \
  "$two_inline_log"
absent '^serial rerun: unmapped:' "$two_inline_log"

# Three inline sites cross the bound: report each one and do not turn the retry
# into a directory-wide serial suite. This is the opposing control for the two
# cases above, and catches either an off-by-one cap or a cap accidentally
# applied to deduplicated directory aliases.
three_inline_failure="$two_inline_failure
File \"test/inline_three.ml\", line 1, characters 0-0:
Error: third inline expectation differs
diff --git a/test/inline_three.ml b/_build/default/test/inline_three.ml.corrected
File \"test/compile_error.ml\", line 1, characters 0-0:
Error: this source site has no expectation correction"
serial_many_inline=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$three_inline_failure \
  run_sweep_backend metal --target three-inline-probe)
[ "$(tail -2 "$calls" | sed -n '1p')" = 'exec -- dune runtest three-inline-probe' ]
[ "$(tail -1 "$calls")" = 'exec -- dune build @arrayjit/test/runtest-test_metal_compile_options --force' ]
grep -q 'm4-max/metal: environment-red, 0 stanzas and 0 directory fallbacks rerun at -j 1' \
  <<<"$serial_many_inline"
many_inline_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^serial rerun: nothing to rerun -- no site names a stanza$' "$many_inline_log"
grep -q '^serial rerun: unmapped: \[File "test/compile_error.ml", line 1\] \[File "test/inline_one.ml", line 1\] \[File "test/inline_three.ml", line 1\] \[File "test/inline_two.ml", line 1\]$' \
  "$many_inline_log"
absent '^serial rerun: directory fallback' "$many_inline_log"

# A `(test)` stanza's golden diff -- the commonest red, a site that names only its `.expected` --
# reruns as the stanza its resolved `diff --git` header's `.exe.output` operand names, as the
# bisect maps it (gh-ocannl-1464), rather than staying unmapped and blocking `rerun_cleared`.
# The same stanza's dune-file site names the same alias, which reruns once.
golden_failure='Fatal error: exception hip_init:
HIP_ERROR_INVALID_DEVICE
File "test/golden_probe.expected", line 1, characters 0-0:
diff --git a/_build/default/test/golden_probe.expected b/_build/default/test/golden_probe.exe.output
File "test/dune", lines 13-15, characters 0-0:
13 | (test
14 |  (name golden_probe)
15 |  (libraries fixture))'
serial_golden=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$golden_failure \
  run_sweep_backend metal --target golden-probe)
[ "$(tail -3 "$calls" | sed -n '1p')" = 'exec -- dune runtest golden-probe' ]
[ "$(tail -1 "$calls")" = 'exec -- dune build -j 1 @test/runtest-golden_probe' ]
grep -q 'm4-max/metal: environment-red, 1 stanzas and 0 directory fallbacks rerun at -j 1' \
  <<<"$serial_golden"
golden_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^serial rerun: all clean$' "$golden_log"
absent '^serial rerun: unmapped:' "$golden_log"

# A red unit whose every failure the serial rerun cleared is skip evidence like
# a pass: its failing stanzas ran again into the same log. The 2026-09-27 sweep
# dropped minix/hip that way -- red only from a ROCr scratch assertion at
# parallel width, `all clean` at -j 1 -- and reported its hip-only claims as
# skipped on every declared box. The GPU unit here fails with a runtime-refusal
# signature and clears serially (one stanza through the inline site's directory
# fallback) beside a cc unit that passes with the same text in its log, so the
# intersection is the two-unit one of the clean coverage run.
: >"$calls"
rerun_cleared=$(SWEEP_TEST_OPAM_RC=0 SWEEP_TEST_OPAM_RC_METAL=1 \
  SWEEP_TEST_OPAM_OUT_CC=$environment_failure$'\n'$cc_unit_log \
  SWEEP_TEST_OPAM_OUT_METAL=$environment_failure$'\n'$metal_unit_log \
  run_sweep_args --force --only cc --only metal)
grep -q 'm4-max/cc: pass ' <<<"$rerun_cleared"
grep -q 'm4-max/metal: serial rerun: all clean$' <<<"$rerun_cleared"
# A clean rerun of the red stanzas does not reach the actions a red
# prerequisite held back, so the unit then completes its whole suite
# incrementally before counting. The completion command retains the GPU geometry alias.
grep -q 'm4-max/metal: serial rerun: suite completed$' <<<"$rerun_cleared"
[ "$(grep -cx 'exec -- dune build -j 1 @runtest @train @bin/twin-tile-dry' "$calls")" -eq 1 ]
rerun_cleared_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$rerun_cleared" | tail -1)
[ -f "$rerun_cleared_report" ]
grep -q '^red units counted after a clean serial rerun: m4-max/metal$' \
  "$rerun_cleared_report"
grep -q '^status: partial (2 of 5 known backends completed)$' "$rerun_cleared_report"
[ "$(grep -E '^  (result|FAIL|POTENTIAL): ' <<<"$rerun_cleared")" = "$coverage_findings" ]

# Each action's FINAL attempt is the evidence, read from its own record file
# (gh-ocannl-1114). Here fixture.exe's own stanza (`runtest-fixture`) is the one
# the serial rerun re-runs. A retry that announces every skip its first attempt
# did changes nothing, and the unit counts (the real minix/hip shape: all ten
# schedule_conv_gemm records re-announced).
own_stanza_failure='File "test/dune", line 2, characters 7-28:
2 |  (alias runtest-fixture)
Fatal error: exception hip_init:
HIP_ERROR_INVALID_DEVICE'
retry_agrees=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT_RETRY=$metal_unit_log \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$own_stanza_failure \
  run_sweep_args --force --only metal)
grep -q 'm4-max/metal: serial rerun: suite completed$' <<<"$retry_agrees"
retry_agrees_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$retry_agrees" | tail -1)
grep -q '^completed backends: metal$' "$retry_agrees_report"

# The three cases below hold metal red-then-cleared beside a cc unit that passes
# and skips the cc-only claim, so metal's FINAL attempt alone decides whether
# that claim is skipped on every completed backend. Before the per-action
# records, the merged log could not attribute a first-attempt record the retry
# no longer announced, and dropped the whole unit instead
# (`first attempt disagrees`): the first and third cases fail there. The red
# unit is the GPU one because only a GPU unit's log buys a rerun (gh-ocannl-1039).
metal_with_cc_only=$metal_unit_log$'\n'$cc_only
# Sets final_report rather than printing it: called inside `$(...)`, these
# assertions would run without errexit and could not fail the harness.
final_attempt_report() { # sweep-output
  final_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$1" | tail -1)
  [ -f "$final_report" ]
  grep -q '^red units counted after a clean serial rerun: m4-max/metal$' "$final_report"
  grep -q '^completed backends: cc, metal$' "$final_report"
  grep -q '^POTENTIAL: skipped on every completed backend: fixture.exe: common unevaluated claim$' \
    "$final_report"
}
# A first attempt that skipped the claim, whose retry EXECUTED it: the retry
# rewrote the action's records, so the claim is not skipped on every backend --
# although the first attempt's record of it is still in the unit's log.
retry_executes=$(SWEEP_TEST_OPAM_RC=0 SWEEP_TEST_OPAM_RC_METAL=1 \
  SWEEP_TEST_OPAM_OUT_RETRY=$common \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_with_cc_only$'\n'$own_stanza_failure \
  SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  run_sweep_args --force --only cc --only metal)
grep -q 'm4-max/metal: serial rerun: suite completed$' <<<"$retry_executes"
grep -q 'm4-max/cc: pass ' <<<"$retry_executes"
final_attempt_report "$retry_executes"
retry_executes_report=$final_report
absent 'cc-only unevaluated claim' "$retry_executes_report"
retry_executes_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
grep -q "^OCANNL_TOOL_VERDICT_SKIP$(printf '\t')backend$(printf '\t')fixture.exe$(printf '\t')cc-only unevaluated claim$" \
  "$retry_executes_log"
absent 'cc-only unevaluated claim' "${retry_executes_log%.log}.verdict-records"
# The reverse: a first attempt that executed the claim, whose retry SKIPPED it.
retry_skips=$(SWEEP_TEST_OPAM_RC=0 SWEEP_TEST_OPAM_RC_METAL=1 \
  SWEEP_TEST_OPAM_OUT_RETRY=$common$'\n'$cc_only \
  SWEEP_TEST_OPAM_OUT_METAL=$common$'\n'$own_stanza_failure \
  SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  run_sweep_args --force --only cc --only metal)
final_attempt_report "$retry_skips"
retry_skips_report=$final_report
grep -q '^POTENTIAL: skipped on every completed backend: fixture.exe: cc-only unevaluated claim$' \
  "$retry_skips_report"
# An action the rerun never re-ran keeps its own records, even when it is the
# same executable as one that was: `fixture.exe replay bystander` skipped the
# claim in the first attempt and was not re-run, while `fixture.exe replay`,
# re-run, executed it. One executable under two stanzas (test_cse.exe under
# runtest-test_cse and runtest-test_cse-cse_d_fwd) is two actions.
bystander=$(SWEEP_TEST_OPAM_RC=0 SWEEP_TEST_OPAM_RC_METAL=1 \
  SWEEP_TEST_OPAM_OUT_RETRY=$common \
  SWEEP_TEST_OPAM_OUT_METAL=$common$'\n'$own_stanza_failure \
  SWEEP_TEST_OPAM_OUT_BYSTANDER=$cc_only \
  SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  run_sweep_args --force --only cc --only metal)
final_attempt_report "$bystander"
bystander_report=$final_report
grep -q '^POTENTIAL: skipped on every completed backend: fixture.exe: cc-only unevaluated claim$' \
  "$bystander_report"
bystander_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
[ "$(grep -c '^OCANNL_TOOL_VERDICT_ACTION' "${bystander_log%.log}.verdict-records")" -eq 2 ]

# A forced pass whose run left no per-action records -- a swept commit from
# before Verdict wrote them -- is no evidence, and says so: its silence would
# read as every claim executed. The suite here runs no Verdict at all.
no_records=$(SWEEP_TEST_OPAM_NO_RECORDS=1 SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log run_sweep_args --force --only cc --only metal)
grep -q '^  m4-max/cc: pass ' <<<"$no_records"
grep -q '^  m4-max/cc: skip evidence unavailable -- no per-action verdict records' <<<"$no_records"
grep -q '^  m4-max/metal: skip evidence unavailable -- no per-action verdict records' <<<"$no_records"
no_records_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$no_records" | tail -1)
grep -q '^completed backends: <none>$' "$no_records_report"
grep -q '^result: NOT AGGREGATED$' "$no_records_report"

# The opposing controls, in one run: a GPU red whose serial rerun stays red, and a
# CPU red never rerun although its log carries the same refusal names
# (gh-ocannl-1039: a CPU unit's log is its tests' output, not device evidence),
# both remain excluded.
rerun_red=$(SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_SERIAL_RED='@test/runtest-serial-probe' \
  SWEEP_TEST_OPAM_OUT_METAL=$environment_failure$'\n'$metal_unit_log \
  SWEEP_TEST_OPAM_OUT_CC=$environment_failure$'\n'$cc_unit_log \
  run_sweep_args --force --only cc --only metal)
grep -q 'm4-max/metal: serial rerun: still red: @test/runtest-serial-probe$' <<<"$rerun_red"
absent 'm4-max/cc: environment-red' <<<"$rerun_red"
absent 'm4-max/cc: serial rerun' <<<"$rerun_red"
rerun_red_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$rerun_red" | tail -1)
[ -f "$rerun_red_report" ]
grep -q '^completed backends: <none>$' "$rerun_red_report"
absent 'counted after a clean serial rerun' "$rerun_red_report"
absent 'suite completion' <<<"$rerun_red"

# A clean rerun whose completion pass is red stays excluded: an action the red
# had held back failed, so the suite is not known to have completed.
completion_red=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_SERIAL_RED=completion \
  SWEEP_TEST_OPAM_OUT_METAL=$two_inline_failure$'\n'$metal_unit_log \
  run_sweep_args --force --only metal)
grep -q 'm4-max/metal: serial rerun: all clean$' <<<"$completion_red"
grep -q 'm4-max/metal: serial rerun: suite completion red (exit 1)$' <<<"$completion_red"
completion_red_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$completion_red" | tail -1)
[ -f "$completion_red_report" ]
grep -q '^completed backends: <none>$' "$completion_red_report"

# The serial rerun of an environment-red GPU unit starts with the probe too: one the unit's probe
# answered and the rerun's did not leaves every stanza unjudged and none started, said in the
# summary.
: >"$probe_calls"
calls_before=$(awk 'END { print NR }' "$calls")
rerun_unhealthy=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$environment_failure \
  SWEEP_TEST_DEVICE_PROBE=$fake_bin/fake-device-probe SWEEP_TEST_DEVICE_PROBE_CAP=1 \
  SWEEP_TEST_PROBE_HANG_AT=2 run_sweep_backend metal --target serial-probe 2>&1)
grep -q 'm4-max/metal: fail ' <<<"$rerun_unhealthy"
grep -q '^  m4-max/metal: serial rerun: DEVICE UNHEALTHY, no stanza ran: a fresh device query for metal did not answer within 1s$' \
  <<<"$rerun_unhealthy"
grep -q '^  m4-max/metal: serial rerun: unjudged (exit 69): @test/runtest-pre-diff-probe @test/runtest-serial-probe @test/runtest-serial-alpha @test/runtest-serial-beta @test/runtest$' \
  <<<"$rerun_unhealthy"
absent -- '-j 1' < <(tail -n "+$((calls_before + 1))" "$calls")
# Asked twice, the unit's query and the rerun's, as the sweep recorded them (probe_queries); the
# wedged one killed, where its stand-in got far enough to say which it was (the first hang leg).
rerun_unhealthy_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
[ "$(probe_queries "$rerun_unhealthy_log")" = 2 ]
if [ -s "$probe_calls.pid" ]; then
  probe_query=$(cat "$probe_calls.pid")
  if pid_alive "$probe_query"; then
    kill -KILL "$probe_query" 2>/dev/null || true
    printf 'sweep_harness: the serial rerun'\''s wedged query (pid %s) outlived its bound\n' "$probe_query" >&2
    exit 1
  fi
else
  printf 'sweep_harness: the serial rerun'\''s wedged query was killed before its stand-in ran (a loaded box)\n' >&2
fi

# The per-test cap on the serial rerun and the completion pass (gh-ocannl-1252): a GPU unit's
# rerun stanza that hangs is killed at the cap, which ends the rerun -- the stanzas it did not
# reach unjudged, the hung test named in the summary -- long before the unit's CAP. The completion
# pass is capped the same way. (A CPU unit is never rerun from its log: the control below.)
case $hang_probe in
  *dune*)
    rm -f "$hang_pid"
    rerun_start=$SECONDS
    rerun_hung=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$environment_failure \
      SWEEP_TEST_OPAM_HANG_SERIAL='@test/runtest-serial-probe' SWEEP_TEST_OPAM_HANG_PID=$hang_pid \
      SWEEP_TEST_TEST_CAP=2 run_sweep_backend metal --target serial-probe 2>&1)
    [ $((SECONDS - rerun_start)) -lt 40 ]
    grep -q "^  m4-max/metal: serial rerun: hung test, past the per-test cap: pid $(cat "$hang_pid") has run [0-9]*s, past the 2s cap: sleep 60" \
      <<<"$rerun_hung"
    grep -q '^  m4-max/metal: serial rerun: unjudged (exit 142): @test/runtest-serial-probe @test/runtest-serial-alpha @test/runtest-serial-beta @test/runtest$' \
      <<<"$rerun_hung"
    if hung_test_survives "$hang_pid" 'serial rerun'; then exit 1; fi
    rm -f "$hang_pid"
    completion_hung=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$environment_failure \
      SWEEP_TEST_OPAM_HANG_SERIAL=completion SWEEP_TEST_OPAM_HANG_PID=$hang_pid \
      SWEEP_TEST_TEST_CAP=2 run_sweep_backend metal --force 2>&1)
    grep -q '^  m4-max/metal: serial rerun: all clean$' <<<"$completion_hung"
    grep -q '^  m4-max/metal: serial rerun: suite completion unjudged$' <<<"$completion_hung"
    grep -q "^  m4-max/metal: serial rerun: hung test, past the per-test cap: pid $(cat "$hang_pid") has run [0-9]*s" \
      <<<"$completion_hung"
    if hung_test_survives "$hang_pid" 'completion pass'; then exit 1; fi
    ;;
esac

# A CPU unit's log buys no rerun, whatever refusal names it carries (gh-ocannl-1039): the names are
# device evidence, a cc unit meets no device, and its log is whatever its tests printed -- this
# harness prints exactly these fixtures when it fails inside a sweep's cc unit. Red, reported, and
# never rerun; the metal unit above, with the same log, is the opposing case.
: >"$calls"
cpu_rerun=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$environment_failure
$native_abort_fixture
Fatal error: exception cu_launch_kernel:
CUDA_ERROR_OUT_OF_MEMORY" run_sweep_backend cc --target serial-probe 2>&1)
grep -q '^  m4-max/cc: fail ' <<<"$cpu_rerun"
absent 'environment-red' <<<"$cpu_rerun"
absent 'serial rerun' <<<"$cpu_rerun"
[ "$(cat "$calls")" = 'exec -- dune runtest serial-probe' ]

# The dxg window filter (gh-ocannl-979), driven directly: tools/kernel-window.sh is
# sourced by the sweep and by this harness for exactly that reason (after
# tools/box-jobs.sh, whose transport names pick a unit's window kind). The input is
# the 2026-09-15 evidence as the two boxes recorded it -- minix's benign boot
# lines at four different errnos, and one real lost message, which the bridge
# reports as a TRIPLE.
. "$(cd "$(dirname "$sweep")" && pwd)/box-jobs.sh"
. "$(cd "$(dirname "$sweep")" && pwd)/kernel-window.sh"
dxg_benign='Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_is_feature_enabled: Ioctl failed: -22
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -22
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -2
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -11
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -1'
dxg_burst='Sep 15 09:05:00 box kernel: misc dxg: dxgk: dxgvmb_send_sync_msg: vmbus_sendpacket failed: fffffff5
Sep 15 09:05:00 box kernel: misc dxg: dxgk: create_existing_sysmem: failed set existing pages: fffffff5
Sep 15 09:05:00 box kernel: misc dxg: dxgk: dxgkio_create_allocation: Ioctl failed: -11'
dxg_unrelated='Sep 15 09:05:01 box kernel: hv_balloon: Max. dynamic memory size: 32 GB'

# Benign-only, at every errno the boxes have shown: nothing kept, no burst. An
# errno-keyed filter would have kept four of these five.
dxg_clean=$(printf '%s\n%s\n' "$dxg_benign" "$dxg_unrelated" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z)
grep -q '^=== dxg window 20260915T090000Z..20260915T091000Z (utc) ===$' <<<"$dxg_clean"
grep -q '^=== dxg window: 0 vmbus_sendpacket failures ===$' <<<"$dxg_clean"
absent 'dxgkio_query_adapter_info' <<<"$dxg_clean"
absent 'dxgkio_is_feature_enabled' <<<"$dxg_clean"
absent 'hv_balloon' <<<"$dxg_clean"

# One lost message reported as three lines counts ONCE: keying on the fffffff5
# status instead would count the vmbus line and the sysmem line as two bursts.
# All three lines are kept and shown -- a new signature is what this exists to
# surface -- but only the vmbus one is counted.
dxg_red=$(printf '%s\n%s\n%s\n' "$dxg_benign" "$dxg_burst" "$dxg_unrelated" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z)
grep -q '^=== dxg window: 1 vmbus_sendpacket failures ===$' <<<"$dxg_red"
[ "$(grep 'misc dxg' <<<"$dxg_red" | grep -cv '^dxg signature: ')" -eq 3 ]
grep -q 'create_existing_sysmem: failed set existing pages: fffffff5' <<<"$dxg_red"
absent 'dxgkio_query_adapter_info' <<<"$dxg_red"
# and the block carries the distinct signatures, which is what a fingerprint reads
[ "$(grep -c '^dxg signature: ' <<<"$dxg_red")" -eq 3 ]

# Two lost messages are two bursts, and an empty window is zero rather than one
# (the `grep -c` of an empty line).
[ "$(printf '%s\n%s\n' "$dxg_burst" "$dxg_burst" |
  dxg_window_summary A B | sed -n 's/^=== dxg window: \([0-9]*\) .*/\1/p')" = 2 ]
[ "$(printf '' | dxg_window_summary A B |
  sed -n 's/^=== dxg window: \([0-9]*\) .*/\1/p')" = 0 ]

# And the count the rest of the sweep reads back out of a unit's log is the one
# the filter wrote: the block goes into a log, `window_count` takes it out.
# Evidence is read from the collector's SIDECAR beside a unit's log, never from
# the log: a log holds whatever the unit's tests printed.
printf '%s\n' "$dxg_red" >"$(window_sidecar "$tmp/dxg-probe.log")"
[ "$(window_count "$tmp/dxg-probe.log")" = 1 ]
[ -z "$(window_count "$tmp/absent.log")" ]
# A block sitting in the LOG is not evidence -- that is the whole point of the
# sidecar -- so it neither counts nor makes the unit red.
printf '%s\n' "$dxg_red" >"$tmp/log-only.log"
[ -z "$(window_count "$tmp/log-only.log")" ]
if window_red "$tmp/log-only.log"; then
  printf 'sweep_harness: a dxg block in a unit log was read as evidence\n' >&2
  exit 1
fi

# A guest REPLACED during the window (2026-09-16). The journal query spans boots on purpose, so a
# window covering a VM death collects both -- and a new VM that came up clean contributes no dxg
# lines at all, which is how both GPU units of sweep 20260916T074913Z recorded `0
# vmbus_sendpacket failures` over machines that had ceased to exist under them. That clean reading
# was then cited as evidence against the VM having been the problem. The replacement has to take
# the verdict, because the verdict is what every other reader keys on.
dxg_replaced=$(printf '%s\n%s\n' "$dxg_benign" "$dxg_unrelated" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z replaced)
grep -q '^=== dxg window: vm-replaced vmbus_sendpacket failures ===$' <<<"$dxg_replaced"
grep -q 'the guest was REPLACED during this window' <<<"$dxg_replaced"
# ...and a window that WOULD have read as a clean zero is exactly the case that must not.
absent '=== dxg window: 0 vmbus_sendpacket failures ===' <<<"$dxg_replaced"
# The lines and the count above it are still there to read: the replacement adds a finding, it does
# not throw the window away.
dxg_replaced_red=$(printf '%s\n%s\n' "$dxg_benign" "$dxg_burst" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z replaced)
grep -q 'vmbus_sendpacket failed: fffffff5' <<<"$dxg_replaced_red"

# A replaced guest is environment-red: the machine the unit ran on is gone, so whatever the unit
# reported is not a judgement about the code, which is what the serial rerun exists to establish.
printf '%s\n' "$dxg_replaced" >"$(window_sidecar "$tmp/dxg-replaced.log")"
[ "$(window_count "$tmp/dxg-replaced.log")" = vm-replaced ]
window_red "$tmp/dxg-replaced.log"
# ...and it is a stable fingerprint line, so a unit red for it twice does not read as `fingerprint
# moved` while a unit that starts or stops losing its guest does.
window_fingerprint_lines "$tmp/dxg-replaced.log" | grep -q '^dxg window: guest replaced mid-window$'

# A failed collection over a guest KNOWN to have been replaced keeps the replacement verdict. The
# two coincide often -- a VM that has just been destroyed and recreated is exactly the one whose
# journal query fails -- so letting `unavailable` win would drop the stronger evidence in the case
# it was collected for.
dxg_lost=$(window_unavailable dxg 20260915T090000Z 20260915T091000Z "kernel log unreadable" replaced)
grep -q '^=== dxg window: vm-replaced vmbus_sendpacket failures ===$' <<<"$dxg_lost"
grep -q 'the guest was REPLACED during this window' <<<"$dxg_lost"
# ...while a failed collection that establishes nothing about the guest still says so.
dxg_lost_plain=$(window_unavailable dxg 20260915T090000Z 20260915T091000Z "kernel log unreadable")
grep -q "^=== dxg window: $WINDOW_UNAVAILABLE vmbus_sendpacket failures ===\$" <<<"$dxg_lost_plain"
absent 'REPLACED' <<<"$dxg_lost_plain"
# ...and so does one whose guest was known to have SURVIVED: `unavailable` is the right verdict
# there, and only `replaced` may override it.
dxg_lost_same=$(window_unavailable dxg A B "kernel log unreadable" same)
grep -q "^=== dxg window: $WINDOW_UNAVAILABLE vmbus_sendpacket failures ===\$" <<<"$dxg_lost_same"
# The stronger verdict survives the round trip through the sidecar, so the record and the rerun
# trigger read it rather than the collection failure.
printf '%s\n' "$dxg_lost" >"$(window_sidecar "$tmp/dxg-lost.log")"
[ "$(window_count "$tmp/dxg-lost.log")" = vm-replaced ]
window_red "$tmp/dxg-lost.log"

# The replaced-guest predicate the `error` path reads, which is a different question from
# "does this unit earn a rerun": an error never reached dune, so serial_rerun has no stanza to run.
window_guest_replaced "$tmp/dxg-replaced.log"
printf '%s\n' "$dxg_red" >"$(window_sidecar "$tmp/dxg-burst-only.log")"
if window_guest_replaced "$tmp/dxg-burst-only.log"; then
  printf 'sweep_harness: a plain burst was read as a replaced guest\n' >&2
  exit 1
fi
if window_guest_replaced "$tmp/absent.log"; then
  printf 'sweep_harness: a unit with no window was read as a replaced guest\n' >&2
  exit 1
fi

# `same` is the ordinary case and changes nothing; `unknown` is the pre-existing state under a
# name, for a box whose kernel publishes no boot id -- it must not become an alarm.
dxg_same=$(printf '%s\n' "$dxg_unrelated" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z same)
grep -q '^=== dxg window: 0 vmbus_sendpacket failures ===$' <<<"$dxg_same"
absent 'REPLACED' <<<"$dxg_same"
dxg_unknown=$(printf '%s\n' "$dxg_unrelated" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z unknown)
grep -q '^=== dxg window: 0 vmbus_sendpacket failures ===$' <<<"$dxg_unknown"
grep -q 'boot id could not be read' <<<"$dxg_unknown"
# The two-argument form is what the collector used before the boot check existed and what this
# harness calls everywhere above: it must keep meaning "nothing known about the guest".
dxg_legacy=$(printf '%s\n' "$dxg_unrelated" | dxg_window_summary A B)
grep -q '^=== dxg window: 0 vmbus_sendpacket failures ===$' <<<"$dxg_legacy"
absent 'REPLACED' <<<"$dxg_legacy"

# The remote reports the guest it is running as, on the same round trip as the bounds -- there is
# no second ssh to lose, and nothing else in the answer can tell one VM from its replacement.
window_cmd dxg 1757980800 | grep -q 'window-boot'
window_cmd dxg 1757980800 | grep -q '/proc/sys/kernel/random/boot_id'

# Negative control: a GPU red whose failures are the tests' own gets no second run.
: >"$calls"
serial_control=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$state_failure \
  run_sweep_backend metal --target serial-probe)
grep -q 'm4-max/metal: fail ' <<<"$serial_control"
[ "$(sed -n 1p "$calls")" = 'exec -- dune runtest serial-probe' ]
absent -- '-j 1' "$calls"
absent 'serial rerun' <<<"$serial_control"
serial_control_log=$(awk -F '\t' '$3 == "metal" { print $9 }' "$state/history.tsv" | tail -1)
absent 'serial rerun' "${serial_control_log%.log}.fingerprint"

# Lanes (gh-ocannl-976): one per machine, concurrent across machines and
# sequential within one. The local cc unit holds until a REMOTE unit's probe
# releases it, which a serial loop -- every local unit ahead of every remote one
# -- can never do: there cc would time out red and the remote probes would
# arrive after the fact. The local metal unit follows cc in the same lane, and
# the fake opam's exclusivity marker turns any overlap of the two into a red
# unit. The lanes line is derived from the table's machine column.
lanes=$(SWEEP_TEST_WAIT_PREFIX=$tmp/lanes SWEEP_TEST_SSH_MODE=release \
  run_sweep_args --only cc --only metal --only cuda --only hip --only multidev_cc \
  --target lane-probe)
grep -q '^lanes:  m4-max(cc,metal)  rog-nv(cuda)  minix(hip,multidev_cc)  tuf(hip)$' <<<"$lanes"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$lanes"
grep -q '^  m4-max/metal: incremental-pass ' <<<"$lanes"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$lanes"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$lanes"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$lanes"
[ ! -e "$tmp/lanes.overlap" ]
manifest_finished "$(sed -n 's/^run:  *//p' <<<"$lanes")" complete
perl -MJSON::PP -e '
  local $/; my $v = decode_json(<>);
  my @gated = grep {$_->{box} eq "tuf"} @{$v->{lanes}};
  die "gated lane" unless @gated == 1 && $gated[0]{state} eq "gate";
' "$(manifest_for_record "$(sed -n 's/^run:  *//p' <<<"$lanes")")"


# The same ambient-leak control as the hostile backend above, for the lab lock directory, which is
# inherited the same way and fails far more quietly. A nested sweep that reached the REAL directory
# would reserve boxes a genuine sweep may be holding: its fake remote lanes would then wait out the
# lock budget and report `skip (box ... reserved by ...)` instead of the `skip (unreachable)` rows
# just asserted. $HOME above already moves the DEFAULT path, but an ambient WAKE_LAB_LOCK_DIR --
# the supported way to move that directory, and what the ludics-lite suite sets for its own
# hermeticity -- overrides the default, so two suites that are each hermetic alone would contend
# once run together.
#
# It has to select REMOTE units to prove anything: a lane reserves a box only when it has a host,
# so the same control over the two local units reserves nothing and passes whatever leaks. The
# ambient directory holds a genuinely HELD flock for both boxes, so a leak stops those lanes dead.
lab_leak=$tmp/ambient-lab-locks
mkdir -p "$lab_leak"
printf 'a genuine sweep (pid 1)\n' >"$lab_leak/rog.lock"
printf 'a genuine sweep (pid 1)\n' >"$lab_leak/minix.lock"
exec 6>>"$lab_leak/rog.lock"
exec 5>>"$lab_leak/minix.lock"
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&6
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&5
# Its OWN target: the history rows of this run are keyed by it, and reusing the lanes probe's
# target would add a second set of rows under that name and break the row assertion below.
lab_hostile=$(WAKE_LAB_LOCK_DIR=$lab_leak \
  SWEEP_TEST_WAIT_PREFIX=$tmp/lab-lanes SWEEP_TEST_SSH_MODE=release \
  run_sweep_args --only cc --only metal --only cuda --only hip --only multidev_cc \
  --target lab-lock-probe)
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$lab_hostile"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$lab_hostile"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$lab_hostile"
absent 'reserved by' <<<"$lab_hostile"
exec 6>&- 5>&-

# The OTHER lock file wake-lab keeps per box, and the lane must ignore it. `<box>.hold.lock` says
# "this box's VM must not be destroyed" -- what `wake-lab.sh --hold` takes and its Windows-side
# holder carries -- and it is deliberately not the lane's business: a hold keeps a VM alive FOR a
# lane, so a lane that waited on it would be waiting on its own caller. That is not hypothetical.
# Until 2026-09-18 both claims shared `<box>.lock`, and the cross-machine sweep routine -- which
# holds rog and minix with `--hold` and then runs this script in the same session -- reserved the
# boxes against its own sweep: every remote lane waited out LAB_LOCK_WAIT and skipped, and three of
# the five backends that routine is the only gate for got zero coverage (run 20260918T050903Z,
# ludics-lite#224). So: both hold locks genuinely HELD, and the lanes must still run to the point
# of probing their boxes -- `skip (unreachable)`, never `skip (box ... reserved by ...)`.
# The fixture goes in the lock directory `run_sweep_args` PINS, not one of its own: that helper
# builds the nested sweep's environment in full, so a `WAKE_LAB_LOCK_DIR=` prefix here would be
# discarded and the sweep would never see these files -- the case would then pass for the ordinary
# unreachable-box reason and pin nothing.
hold_locks=$tmp/lab-locks
mkdir -p "$hold_locks"
printf 'wake-lab --hold (pid 1, since 20260918T050814Z)\n' >"$hold_locks/rog.hold.lock"
printf 'wake-lab --hold (pid 1, since 20260918T050814Z)\n' >"$hold_locks/minix.hold.lock"
exec 6>>"$hold_locks/rog.hold.lock"
exec 5>>"$hold_locks/minix.hold.lock"
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&6
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&5
# Earlier cases in this file already reserved these boxes in this directory, so their lane locks
# are lying about. Remove them, or their mere presence afterwards would be evidence of nothing.
rm -f "$hold_locks/rog.lock" "$hold_locks/minix.lock"
hold_lock_ok=$(SWEEP_TEST_WAIT_PREFIX=$tmp/hold-lanes SWEEP_TEST_SSH_MODE=release \
  run_sweep_args --only cc --only metal --only cuda --only hip --only multidev_cc \
  --target hold-lock-probe)
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$hold_lock_ok"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$hold_lock_ok"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$hold_lock_ok"
absent 'reserved by' <<<"$hold_lock_ok"
# ...and the lane really did take its OWN lock while the hold lock was held, rather than reaching
# some other directory: the lane lock file is there, beside the hold lock nobody asked it about.
# One statement each: under errexit a failing LEFT side of an `&&` list is exempt, so the pair
# written as one AND-list would pass silently in exactly the case it exists to catch.
[ -e "$hold_locks/rog.lock" ]
[ -e "$hold_locks/minix.lock" ]
exec 6>&- 5>&-

# The endpoint map is the sweep's only table of ssh aliases (gh-ocannl-1121): each remote unit's
# destination is the `-<kind>` alias on its box's row of `wake-lab.sh endpoint-map`, and the box an
# alias reserves is the row that lists it. So a map that lacks what a run needs refuses the RUN
# before any lane starts -- the dest_refused shape, with a line naming what is missing -- and a map
# that renames an alias is followed with no edit to the sweep. First the refusals: a box with no
# row at all (renamed on wake-lab's side, so its lock would now be `<new name>.lock`)...
lab_map_row_minix='minix minix-amd-linux minix-amd-win minix-amd-wsl minix-lan'
lab_map_row_tuf='tuf tuf-amd-linux tuf-amd-win tuf-amd-wsl'
: >"$ssh_calls"
set +e
map_no_row=$(SWEEP_TEST_ENDPOINT_MAP="$(printf '%s\n' \
  'rognv rog-nv-linux rog-nv-win rog-nv-wsl rog-lan' "$lab_map_row_minix" "$lab_map_row_tuf")" \
  run_sweep_args --only cuda --target map-no-row-probe 2>&1)
map_no_row_rc=$?
set -e
dest_refused "$map_no_row_rc" "$map_no_row" map-no-row-probe
grep -qF "sweep: $fake_bin/wake-lab.sh endpoint-map has no row for rog" <<<"$map_no_row"
grep -q '^sweep: no ssh destination for rog-nv/cuda; refusing to guess one$' <<<"$map_no_row"
# ...a row with no alias for the boot the site table says the box is in today (a Linux-only row,
# valid by wake-lab's rules, under the WSL table)...
set +e
map_no_boot=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_ENDPOINT_MAP="$(printf '%s\n' \
  'rog rog-nv-linux' "$lab_map_row_minix" "$lab_map_row_tuf")" \
  run_sweep_args --only cuda --target map-no-boot-probe 2>&1)
map_no_boot_rc=$?
set -e
dest_refused "$map_no_boot_rc" "$map_no_boot" map-no-boot-probe
grep -qF "sweep: $fake_bin/wake-lab.sh endpoint-map lists no -wsl alias for rog, whose boot kind is wsl (its row: rog-nv-linux)" \
  <<<"$map_no_boot"
# ...a wake-lab.sh with no endpoint map to give (one from before the verb), and no wake-lab.sh at
# all: with no map there is no remote destination, and nothing to fall back on.
set +e
map_none=$(SWEEP_TEST_ENDPOINT_MAP=none run_sweep_args --only cuda --target map-none-probe 2>&1)
map_none_rc=$?
set -e
dest_refused "$map_none_rc" "$map_none" map-none-probe
grep -qF "sweep: $fake_bin/wake-lab.sh endpoint-map gave no map (a wake-lab.sh from before ludics-lite#395?), so no remote unit has an ssh alias" \
  <<<"$map_none"
: >"$wake_lab_calls"
rm -f "$wake_lab_calls.contract"
set +e
map_no_script=$(SWEEP_TEST_WAKE_LAB=$tmp/no-such-wake-lab.sh run_sweep_args --only hip \
  --target map-no-script-probe 2>&1)
map_no_script_rc=$?
set -e
dest_refused "$map_no_script_rc" "$map_no_script" map-no-script-probe
grep -qF "sweep: no wake-lab.sh at $tmp/no-such-wake-lab.sh, whose endpoint map names every remote unit's ssh aliases (set OCANNL_TOOL_SWEEP_WAKE_LAB)" \
  <<<"$map_no_script"
[ ! -s "$wake_lab_calls" ]
[ ! -e "$wake_lab_calls.contract" ]
# Only a SELECTED remote unit needs the map: a local-only run asks wake-lab.sh nothing, and a run
# whose lanes never reach the box with no row is not refused over it; the header names the boxes
# whose locks were checked.
dest_local_no_map=$(SWEEP_TEST_WAKE_LAB=$tmp/no-such-wake-lab.sh \
  run_sweep_args --target map-local-probe)
grep -q '^  m4-max/cc: incremental-pass ' <<<"$dest_local_no_map"
absent '^lab locks:' <<<"$dest_local_no_map"
[ ! -e "$wake_lab_calls.contract" ]
contract_scope=$(SWEEP_TEST_ENDPOINT_MAP="$(printf '%s\n' \
  'rognv rog-nv-linux rog-nv-win rog-nv-wsl rog-lan' "$lab_map_row_minix" "$lab_map_row_tuf")" \
  run_sweep_args --only hip --target contract-scope-probe)
grep -qF "lab locks: agree with $fake_bin/wake-lab.sh for minix tuf" <<<"$contract_scope"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$contract_scope"
# A renamed alias is honoured with no change to the sweep: rog's row now spells its boots
# `rog-rtx-*`, and each table reaches the new alias of today's boot, reserves rog's lock under it,
# and accepts it as an override. The stale spelling is refused as an override, since the map no
# longer lists it.
lab_map_renamed=$(printf '%s\n' 'rog rog-rtx-linux rog-rtx-win rog-rtx-wsl rog-lan' \
  "$lab_map_row_minix" "$lab_map_row_tuf")
: >"$ssh_calls"
rm -f "$tmp/lab-locks/rog.lock"
map_renamed=$(SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed \
  run_sweep_args --only cuda --target map-renamed-probe)
grep -q '^destinations: rog-nv=rog-rtx-linux$' <<<"$map_renamed"
grep -qF "lab locks: agree with $fake_bin/wake-lab.sh for rog" <<<"$map_renamed"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$map_renamed"
grep -q ' rog-rtx-linux ' "$ssh_calls"
absent rog-nv- "$ssh_calls"
grep -q '^ocannl sweep ' "$tmp/lab-locks/rog.lock"
: >"$ssh_calls"
map_renamed_wsl=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed \
  run_sweep_args --only cuda --target map-renamed-wsl-probe)
grep -q '^destinations: rog-nv=rog-rtx-wsl$' <<<"$map_renamed_wsl"
grep -q ' rog-rtx-wsl ' "$ssh_calls"
map_renamed_override=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh SWEEP_TEST_DEST_ROG=rog-rtx-wsl \
  SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed run_sweep_args --only cuda --target map-renamed-override-probe)
grep -q '^destinations: rog-nv=rog-rtx-wsl$' <<<"$map_renamed_override"
: >"$ssh_calls"
set +e
map_stale_override=$(SWEEP_TEST_DEST_ROG=rog-nv-linux SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed \
  run_sweep_args --only cuda --target map-stale-override-probe 2>&1)
map_stale_override_rc=$?
set -e
dest_refused "$map_stale_override_rc" "$map_stale_override" map-stale-override-probe
grep -qF "sweep: OCANNL_TOOL_SWEEP_DEST_ROG='rog-nv-linux' is not the -linux or -wsl alias on rog's row (rog-rtx-linux rog-rtx-win rog-rtx-wsl rog-lan)" \
  <<<"$map_stale_override"

# The lab lock contract, checked at startup against the wake-lab.sh the run will meet
# (gh-ocannl-1025): which box an alias reserves is the map's, so what is left to check is that
# `wake-lab.sh lock-path <box>` answers the file a lane opens. A lock directory the two sides no
# longer share refuses the RUN, naming what moved.
set +e
contract_lock_path=$(SWEEP_TEST_LOCK_PATH_DIR=$tmp/elsewhere-locks \
  run_sweep_args --only cuda --target contract-lock-path-probe 2>&1)
contract_lock_path_rc=$?
set -e
dest_refused "$contract_lock_path_rc" "$contract_lock_path" contract-lock-path-probe
grep -qF "sweep: the lab lock contract with $fake_bin/wake-lab.sh is broken: lock-path rog answers '$tmp/elsewhere-locks/rog.lock' where a lane locks $tmp/lab-locks/rog.lock; a lane would reserve a box no destroyer checks, so fix the side that moved" \
  <<<"$contract_lock_path"

# The lane's call site, which the ludics-lite side cannot see (it calls take_lab_lock as a
# function): under EITHER boot, the lane reserves the file `wake-lab.sh lock-path` answers for the
# box its destination belongs to. That file held, the lane refuses at once (a zero wait) with the
# holder named, and never dials the box. With the startup check above tying lock-path to the file
# a lane opens, this closes the chain from a destination to the lock every destroyer takes.
lane_lock_at=$(SWEEP_TEST_WAKE_LAB_CALLS=$wake_lab_calls WAKE_LAB_LOCK_DIR=$tmp/lab-locks \
  "$fake_bin/wake-lab.sh" lock-path rog)
mkdir -p "$(dirname "$lane_lock_at")"
printf 'another lane (pid 1)\n' >"$lane_lock_at"
exec 6>>"$lane_lock_at"
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&6
: >"$ssh_calls"
# While the real lane waits on this held lab lock, every planned unit is visible.
SWEEP_TEST_LAB_LOCK_WAIT=3 run_sweep_args --only cuda --target manifest-lock-probe \
  >"$tmp/manifest-lock.out" 2>"$tmp/manifest-lock.err" &
manifest_lock_pid=$!
holder_pid=$manifest_lock_pid
waited=0
until grep -q '^sweep ' "$tmp/manifest-lock.out" && ls "$state/runs/"*.json >/dev/null 2>&1; do
  [ "$waited" -lt "$wait_ticks" ]; sleep .05; waited=$((waited + 1))
done
manifest_lock_stamp=$(sed -n 's/^sweep \([0-9TZ]*\) .*/\1/p' "$tmp/manifest-lock.out")
# The header precedes publication; wait for this stamp, not an earlier manifest.
waited=0
until [ -f "$state/runs/$manifest_lock_stamp.json" ]; do
  [ "$waited" -lt "$wait_ticks" ]; sleep .01; waited=$((waited + 1))
done
perl -MJSON::PP -e '
  local $/; my $v = decode_json(<>); my $l = $v->{lanes}[0];
  die "waiting lock" unless $l->{state} eq "waiting-lock";
  die "queued" unless $l->{units}[0]{state} eq "queued" && !defined $l->{units}[0]{started_at};
' "$state/runs/$manifest_lock_stamp.json"
wait "$manifest_lock_pid"
holder_pid=
manifest_finished "$(sed -n 's/^run:  *//p' "$tmp/manifest-lock.out")" complete
lane_lock_linux=$(SWEEP_TEST_LAB_LOCK_WAIT=0 \
  run_sweep_args --only cuda --target lane-lock-linux-probe)
grep -q '^destinations: rog-nv=rog-nv-linux$' <<<"$lane_lock_linux"
grep -q '^  rog-nv/cuda: skip (box rog reserved by another lane (pid 1))$' <<<"$lane_lock_linux"
manifest_finished "$(sed -n 's/^run:  *//p' <<<"$lane_lock_linux")" complete
lane_lock_wsl=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_LAB_LOCK_WAIT=0 \
  run_sweep_args --only cuda --target lane-lock-wsl-probe)
grep -q '^destinations: rog-nv=rog-nv-wsl$' <<<"$lane_lock_wsl"
grep -q '^  rog-nv/cuda: skip (box rog reserved by another lane (pid 1))$' <<<"$lane_lock_wsl"
absent rog-nv "$ssh_calls"
exec 6>&-
rm -f "$lane_lock_at"

# The fleet's execution reservations (gh-ocannl-1097). Before each unit a lane asks the registry
# whether an outstanding `measurement` names its box, and skips the unit if one does. The registry
# below holds one on rog (the #719 shape: its Linux boot, running), a CORRECTNESS one on minix --
# which must not defer anything: correctness shares a box by the fleet's policy -- and a
# measurement on a host that is none of the lab's, which must not either.
registry=$tmp/registry.json
cat >"$registry" <<'JSON'
[
  {"request_id": "wave-719-rog-1", "state": "running",
   "request": {"kind": "measurement", "execution_host": "rog-nv-linux"}},
  {"request_id": "wave-900-minix-1", "state": "running",
   "request": {"kind": "correctness", "execution_host": "minix-amd-linux"}},
  {"request_id": "wave-901-elsewhere-1", "state": "launching",
   "request": {"kind": "measurement", "execution_host": "elsewhere-linux"}}
]
JSON
: >"$ssh_calls"
: >"$fleet_calls"
res_measured=$(SWEEP_TEST_REGISTRY=$registry \
  run_sweep_args --only cc --only cuda --only hip --only multidev_cc --target reservation-probe)
grep -qF "reservations: consulted before each unit through $fake_bin/fleet-worker.sh (this host is mac-studio)" \
  <<<"$res_measured"
grep -qF '  rog-nv/cuda: skip (box rog under an exclusive measurement: wave-719-rog-1 (running on rog-nv-linux))' \
  <<<"$res_measured"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$res_measured"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$res_measured"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$res_measured"
absent rog-nv "$ssh_calls"
grep -q minix-amd-linux "$ssh_calls"
[ "$(awk -F '\t' '$7 == "reservation-probe" { print $2 "/" $3 ":" $5 }' "$state/history.tsv" | sort)" = \
  "$(printf '%s\n' m4-max/cc:incremental-pass minix/hip:skip minix/multidev_cc:skip rog-nv/cuda:skip \
    tuf/hip:gate | sort)" ]
# One probe for the run, and one read per unit that ran its lane's loop -- four; the gated tuf lane
# stops before it. Exactly the registry's supervision read, and nothing that could mutate it.
[ "$(grep -c '^execution slot --probe$' "$fleet_calls")" -eq 1 ]
[ "$(grep -c '^execution list --active --compact$' "$fleet_calls")" -eq 4 ]
[ -z "$(awk '!/^execution (slot --probe|list --active --compact)$/' "$fleet_calls")" ]
# A measurement booked on the box's WINDOWS side -- a dual-boot verification reboot -- holds the box
# as surely as one on its Linux: every endpoint on the box's row of the endpoint map is its name.
res_windows_registry=$tmp/registry-windows.json
printf '%s\n' '[{"request_id": "wave-3-rog-win-1", "state": "launching",' \
  ' "request": {"kind": "measurement", "execution_host": "rog-nv-win"}}]' >"$res_windows_registry"
res_windows=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_REGISTRY=$res_windows_registry \
  run_sweep_args --only cuda --target reservation-windows-probe)
grep -qF '  rog-nv/cuda: skip (box rog under an exclusive measurement: wave-3-rog-win-1 (launching on rog-nv-win))' \
  <<<"$res_windows"
# ...under whatever spelling the map gives it: with rog's row renamed, a measurement booked on the
# new Windows alias holds the box too, with no edit to the sweep (gh-ocannl-1121).
res_renamed_registry=$tmp/registry-renamed.json
printf '%s\n' '[{"request_id": "wave-7-rog-rtx-1", "state": "running",' \
  ' "request": {"kind": "measurement", "execution_host": "rog-rtx-win"}}]' >"$res_renamed_registry"
res_renamed=$(SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed SWEEP_TEST_REGISTRY=$res_renamed_registry \
  run_sweep_args --only cuda --target reservation-renamed-probe)
grep -qF '  rog-nv/cuda: skip (box rog under an exclusive measurement: wave-7-rog-rtx-1 (running on rog-rtx-win))' \
  <<<"$res_renamed"
# ...including a boot the sweep never addresses: tuf's lane dials its Linux, but the lab's map lists
# its `-win` and `-wsl` too, and a measurement booked on either holds the box.
res_tuf_wsl_registry=$tmp/registry-tuf-wsl.json
printf '%s\n' '[{"request_id": "wave-6-tuf-1", "state": "running",' \
  ' "request": {"kind": "measurement", "execution_host": "tuf-amd-wsl"}}]' >"$res_tuf_wsl_registry"
res_tuf_wsl=$(SWEEP_TEST_TUF_STATUS=up \
  SWEEP_TEST_REGISTRY=$res_tuf_wsl_registry run_sweep_args --only hip --target reservation-tuf-wsl-probe)
grep -qF '  tuf/hip: skip (box tuf under an exclusive measurement: wave-6-tuf-1 (running on tuf-amd-wsl))' \
  <<<"$res_tuf_wsl"
# The local lane's name is the one the probe gives this host, not the history's `m4-max`: a
# measurement there skips the local unit before it builds anything...
res_local_registry=$tmp/registry-local.json
printf '%s\n' '[{"request_id": "wave-4-mac-1", "state": "running",' \
  ' "request": {"kind": "measurement", "execution_host": "mac-studio"}}]' >"$res_local_registry"
: >"$calls"
res_local=$(SWEEP_TEST_REGISTRY=$res_local_registry run_sweep_args --target reservation-local-probe)
grep -qF '  m4-max/cc: skip (box mac-studio under an exclusive measurement: wave-4-mac-1 (running on mac-studio))' \
  <<<"$res_local"
absent -e 'dune build' -e 'dune runtest' "$calls"
# ...and the same registry read on a host the fleet names otherwise skips nothing.
res_local_other=$(SWEEP_TEST_FLEET_BOX=another-box SWEEP_TEST_REGISTRY=$res_local_registry \
  run_sweep_args --target reservation-local-probe)
grep -q '^  m4-max/cc: incremental-pass ' <<<"$res_local_other"
# Asked before EACH unit, not once per lane: a measurement reserved on minix after its hip unit
# started still stops its multidev_cc unit (the fake's registry is empty for the first read).
res_between_registry=$tmp/registry-between.json
printf '%s\n' '[{"request_id": "wave-5-minix-1", "state": "running",' \
  ' "request": {"kind": "measurement", "execution_host": "minix-amd-linux"}}]' \
  >"$res_between_registry"
: >"$fleet_calls"
res_between=$(SWEEP_TEST_REGISTRY=$res_between_registry SWEEP_TEST_REGISTRY_FROM=2 \
  run_sweep_args --only hip --only multidev_cc --target reservation-between-probe)
grep -q '^  minix/hip: skip (unreachable)$' <<<"$res_between"
grep -qF '  minix/multidev_cc: skip (box minix under an exclusive measurement: wave-5-minix-1 (running on minix-amd-linux))' \
  <<<"$res_between"
# A registry that cannot be read fails OPEN and says so: the unit runs, under a WARNING.
res_unreadable=$(SWEEP_TEST_REGISTRY=unreadable run_sweep_args --target reservation-unreadable-probe)
grep -qF "  m4-max/cc: WARNING -- the fleet's execution registry could not be read (execution list exited 4: EXECUTION LIST FAILED: the anchor mac-studio did not answer); running without knowing whether a measurement holds the box" \
  <<<"$res_unreadable"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$res_unreadable"
printf 'not a registry\n' >"$tmp/registry-garbled.json"
res_garbled=$(SWEEP_TEST_REGISTRY=$tmp/registry-garbled.json \
  run_sweep_args --target reservation-garbled-probe)
grep -qF "  m4-max/cc: WARNING -- the fleet's execution registry could not be read (execution list printed no registry this could read)" \
  <<<"$res_garbled"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$res_garbled"
# Outside the fleet, or with the fleet turned off, nothing is asked and the header says which.
: >"$fleet_calls"
res_off=$(SWEEP_TEST_FLEET_WORKER=none SWEEP_TEST_REGISTRY=$res_local_registry \
  run_sweep_args --target reservation-off-probe)
grep -q '^reservations: NOT CONSULTED -- OCANNL_TOOL_FLEET_WORKER=none$' <<<"$res_off"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$res_off"
[ ! -s "$fleet_calls" ]
res_absent=$(SWEEP_TEST_FLEET_WORKER=$tmp/no-such-fleet-worker.sh \
  run_sweep_args --target reservation-off-probe)
grep -qF "reservations: NOT CONSULTED -- no fleet-worker.sh answered 'execution slot --probe' ($tmp/no-such-fleet-worker.sh)" \
  <<<"$res_absent"

# The rows are those of a serial run in everything but their order: one per
# unit, each under its own machine.
[ "$(awk -F '\t' '$7 == "lane-probe" { print $2 "/" $3 ":" $5 }' "$state/history.tsv" | sort)" = \
  "$(printf '%s\n' m4-max/cc:incremental-pass m4-max/metal:incremental-pass \
    minix/hip:skip minix/multidev_cc:skip rog-nv/cuda:skip tuf/hip:gate | sort)" ]

# The run record (gh-ocannl-977). A complete run's record names the exit kind,
# every selected unit's outcome with its lane's completion, and today's whole
# backend->box map -- the last one covering backends this run did not select, so
# a consumer can age a backend's staleness against the box that owns it now.
lanes_record=$(sed -n 's/^run:  *//p' <<<"$lanes")
[ -f "$lanes_record" ]
[ "$(head -1 "$lanes_record")" = "$(printf 'schema\t6')" ]
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$lanes_record")" = complete ]
[ "$(awk -F '\t' '$1 == "run" { print $5 "\t" $6 }' "$lanes_record")" = \
  "$(printf 'lane-probe\t0')" ]
[ "$(awk -F '\t' '$1 == "unit" { print $2 "/" $3 ":" $4 ":" $5 }' "$lanes_record" | sort)" = \
  "$(printf '%s\n' m4-max/cc:incremental-pass:0 m4-max/metal:incremental-pass:0 \
    minix/hip:skip:0 minix/multidev_cc:skip:0 rog-nv/cuda:skip:0 tuf/hip:gate:0 | sort)" ]
[ "$(awk -F '\t' '$1 == "backend" { print $2 ":" $3 }' "$lanes_record")" = \
  "$(printf '%s\n' cc:m4-max metal:m4-max cuda:rog-nv hip:minix multidev_cc:minix hip:tuf \
  cc-outlined:m4-max cc-gc-backprop:m4-max cc-policy-fp16-false:m4-max cc-policy-fp16-true:m4-max \
  cc-policy-fp16-prefer_narrow:m4-max cc-policy-bf16-false:m4-max cc-policy-bf16-true:m4-max \
  metal-policy-fp16-false:m4-max metal-policy-fp16-true:m4-max \
  metal-policy-fp16-prefer_narrow:m4-max metal-policy-bf16-false:m4-max \
  metal-policy-bf16-true:m4-max cc-oracle-widen:m4-max)" ]
# ...and the memory model each unit exercised: hip twice, once on each side of the unified/discrete
# line, which is what the second hip unit is for.
[ "$(awk -F '\t' '$1 == "unit" { print $2 "/" $3 ":" $11 }' "$lanes_record" | sort)" = \
  "$(printf '%s\n' m4-max/cc:- m4-max/metal:unified/apple minix/hip:unified/gfx1151 \
    minix/multidev_cc:- rog-nv/cuda:discrete/sm_120 tuf/hip:discrete/gfx1102 | sort)" ]
# ...and its GPU-token readings (gh-ocannl-1177): none here, so `-` -- the local units are on a
# host whose flocks cannot be read, and the remote ones never answered their probe.
[ "$(awk -F '\t' '$1 == "unit" { print $12 }' "$lanes_record" | sort -u)" = - ]
# The log column points at the unit's own log, so a consumer needs no second
# rule for reconstructing the path a row's diagnostics live in.
[ -f "$(awk -F '\t' '$1 == "unit" && $3 == "cc" { print $6 }' "$lanes_record")" ]

# A lane that stops before finishing (the exit-2 shape the consumer could not
# tell from a startup refusal): the record is written anyway, the rows the lane
# DID write are in it, the units it never reached are `no-row`, and both are
# marked as belonging to a lane that stopped -- while the other lane, which
# finished, is not. Provoked by corrupting the unit-state file of the first unit
# of the local lane, which kills that lane strictly AFTER its history row: the
# seeding run writes that file rather than the harness recomputing its keyed
# name, which would only restate what unit_state_path already says.
lane_stop_seed=$(run_sweep_args --only cc --only metal --only cuda --target lane-stop-probe)
grep -q '^  m4-max/cc: incremental-pass ' <<<"$lane_stop_seed"
lane_stop_state=$(ls "$state"/unit-state/m4-max-cc-lane-stop-probe-*.state)
[ -f "$lane_stop_state" ]
printf 'schema\t9\n' >"$lane_stop_state"
set +e
lane_stopped=$(run_sweep_args --only cc --only metal --only cuda --target lane-stop-probe 2>&1)
lane_stopped_rc=$?
set -e
[ "$lane_stopped_rc" -eq 2 ]
grep -q '^sweep: lane(s) stopped before finishing: m4-max (exit 2)$' <<<"$lane_stopped"
lane_stopped_record=$(sed -n 's/^run:  *//p' <<<"$lane_stopped")
[ -f "$lane_stopped_record" ]
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$lane_stopped_record")" = lane-stopped ]
[ "$(awk -F '\t' '$1 == "unit" { print $2 "/" $3 ":" $4 ":" $5 }' "$lane_stopped_record" | sort)" = \
  "$(printf '%s\n' m4-max/cc:incremental-pass:1 m4-max/metal:no-row:1 rog-nv/cuda:skip:0 | sort)" ]

# A post-lane harness failure rewrites the exit kind rather than leaving a record
# that claims `complete` over an exit 2. Provoked by running a copy of the sweep
# from a directory that holds no aggregate-skips.sh -- the aggregator is resolved
# beside the script -- on a forced unscoped run, which is the only shape that
# aggregates. The units all recorded, so their rows stay real; it is the run-level
# kind that has to tell the truth about how the process ended.
# Everything the script resolves beside itself is SYMLINKED in and only
# aggregate-skips.sh is withheld, so the run reaches the aggregation step instead
# of refusing at startup over some other sibling. Symlinked as a set rather than
# copied by name: sweep.sh reaches for its neighbours (box-jobs.sh, and the
# benchmarks fixture parser one level up) and a fixture naming them individually
# goes red the next time one is added -- which is exactly how this one first
# failed, on a base that had grown one.
lonely_tools=$(cd "$(dirname "$sweep")" && pwd)
mkdir -p "$tmp/lonely/tools" "$tmp/lonely/benchmarks"
ln -s "$lonely_tools/../scripts" "$tmp/lonely/scripts"
for lonely_sibling in "$lonely_tools"/*; do
  if [ "$(basename "$lonely_sibling")" = aggregate-skips.sh ]; then continue; fi
  ln -s "$lonely_sibling" "$tmp/lonely/tools/$(basename "$lonely_sibling")"
done
ln -s "$lonely_tools/../benchmarks/check-box.sh" "$tmp/lonely/benchmarks/check-box.sh"
ln -s "$lonely_tools/../benchmarks/fixture_digest.py" "$tmp/lonely/benchmarks/fixture_digest.py"
[ ! -e "$tmp/lonely/tools/aggregate-skips.sh" ]
sweep_with_aggregator=$sweep
sweep=$tmp/lonely/tools/sweep.sh
set +e
aggregator_missing=$(run_sweep --force 2>&1)
aggregator_missing_rc=$?
set -e
sweep=$sweep_with_aggregator
[ "$aggregator_missing_rc" -eq 2 ]
grep -q '^sweep: skip aggregator is not executable: ' <<<"$aggregator_missing"
aggregator_missing_record=$(sed -n 's/^run:  *//p' <<<"$aggregator_missing")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$aggregator_missing_record")" = post-run-failed ]
[ "$(awk -F '\t' '$1 == "unit" { print $2 "/" $3 ":" $4 ":" $5 }' "$aggregator_missing_record")" = \
  m4-max/cc:pass:0 ]

# The stamp names every per-run artifact, and two invocations a second apart can
# otherwise choose the same one -- a cancelled run releases the lock inside the
# second it ends, so its retry can land on top of its logs, fingerprints and
# record. Manifest-only seeds also cover death before any log or row. Seeding the next few seconds' stamps as taken forces the advance
# whichever second the sweep starts in, rather than relying on it being slow.
for seed_kind in log manifest; do
  seeded_stamps=$(perl -MPOSIX -e \
    'print join(" ", map { strftime("%Y%m%dT%H%M%SZ", gmtime(time + $_)) } 0 .. 5)')
  for seeded in $seeded_stamps; do
    if [ "$seed_kind" = log ]; then
      : >"$state/logs/$seeded-seed.log"
    else
      printf '{}\n' >"$state/runs/$seeded.json"
    fi
  done
  stamp_advance=$(run_sweep_args --target stamp-probe)
  advanced_record=$(sed -n 's/^run:  *//p' <<<"$stamp_advance")
  advanced_stamp=$(basename "$advanced_record" -run.tsv)
  for seeded in $seeded_stamps; do
    if [ "$advanced_stamp" = "$seeded" ]; then
      printf 'sweep_harness: run stamp %s collided with a seeded %s\n' "$advanced_stamp" "$seed_kind" >&2
      exit 1
    fi
  done
  [ -n "$(awk -F '\t' -v s="$advanced_stamp" '$1 == s && $7 == "stamp-probe"' "$state/history.tsv")" ]
  for seeded in $seeded_stamps; do
    if [ "$seed_kind" = log ]; then
      unlink "$state/logs/$seeded-seed.log"
    else
      unlink "$state/runs/$seeded.json"
    fi
  done
done

# The advance counts from ONE clock reading. Re-read per step, a second ticking
# mid-scan skipped a free stamp -- T taken, T+2 chosen -- and the next run,
# starting inside T+1, took T+1: older than its predecessor's, so the streak
# checker read the two sweeps' reports out of order and a sweep that cleared a
# streak no longer separated the hits around it. The shim makes every clock read one
# second later than the last, the tick on every step rather than by chance, and
# the run must take the earliest free stamp at or after its first reading. Its
# own state, a day ahead, so no other case's stamps or rows are in reach.
clock_bin=$tmp/clock-bin
clock_reads=$tmp/clock.reads
clock_state=$tmp/clock-state
clock_start=$(($(date +%s) + 86400))
mkdir -p "$clock_bin" "$clock_state/logs"
: >"$clock_reads"
cat >"$clock_bin/date" <<EOF
#!/usr/bin/env bash
case "\$*" in
  +%s | '-u +%Y%m%dT%H%M%SZ')
    reads=\$(wc -l <"$clock_reads")
    now=\$(($clock_start + reads))
    echo "\$now" >>"$clock_reads"
    if [ "\$1" = -u ]; then
      perl -MPOSIX -e 'print strftime("%Y%m%dT%H%M%SZ", gmtime(\$ARGV[0])), "\n"' "\$now"
    else
      echo "\$now"
    fi
    ;;
  *) exec "$(command -v date)" "\$@" ;;
esac
EOF
chmod +x "$clock_bin/date"
clock_utc() { perl -MPOSIX -e 'print strftime("%Y%m%dT%H%M%SZ", gmtime($ARGV[0]))' "$1"; }
: >"$clock_state/logs/$(clock_utc "$clock_start")-seed.log"
saved_state=$state
state=$clock_state
clock_advance=$(PATH=$clock_bin:$PATH run_sweep_args --target stamp-probe)
state=$saved_state
[ "$(head -1 "$clock_reads")" = "$clock_start" ]
clock_record=$(sed -n 's/^run:  *//p' <<<"$clock_advance")
[ "$(basename "$clock_record" -run.tsv)" = "$(clock_utc "$((clock_start + 1))")" ]

# The collection reads the journal ACROSS boots. `journalctl -k` is the same
# kernel match plus an implied `-b`, which truncates the answer at the current
# boot -- and a window spanning a VM death is the one case this collection exists
# for. Measured on minix (2026-09-15, three boots): `-k` returned 123 of the
# window's vmbus lines against 365 for the match, and the same implied `-b`
# reported zero dxg lines for rog-nv's 2026-09-13 window, which holds 255 and that
# unit's burst. Pinned on the emitted command because no fixture has a journal:
# this is the trap, not the spelling.
dxg_collection=$(window_cmd dxg 1757894400)
absent 'journalctl -k' <<<"$dxg_collection"
# The journal is selected only if it produces an ENTRY. A host with journalctl and
# no readable kernel journal exits 0 AND prints `-- No entries --` on stdout, so
# neither a status test nor a nonempty test falls back, and the burst still in the
# kernel ring is recorded as zero.
grep -q 'grep -qv "\^--"' <<<"$dxg_collection"
# Both ends bounded, on both branches: an event after the unit finished must not be
# attributed to it, and `dmesg -T` alone returns the whole current-boot ring, so an
# EARLIER unit's burst would buy this one a rerun it did not earn.
grep -q 'journalctl -q _TRANSPORT=kernel --since @\$window_start --until @\$window_end' \
  <<<"$dxg_collection"
grep -q 'dmesg -T --since @\$window_start --until @\$window_end' <<<"$dxg_collection"
# BOTH bounds belong to the clock that timestamps the log: the start is the
# instant the reachability probe read on that box when the unit began there, and
# the end is that box's clock at collection time. The controller and a WSL VM do
# not share a wall clock (these boxes resynchronise after host resumes), so a
# controller instant carried across -- or a start reconstructed by subtracting a
# locally measured duration, which assumes the remote clock advanced continuously
# meanwhile -- would put a terminal burst outside the window and lose the rerun.
# Evaluated by running the emitted command here, which is local shell and `date`.
# `|| true` on the capture, not on the command: the emitted command DELIBERATELY
# ends nonzero where it could not read a kernel log (this host has no journalctl
# and a dmesg that rejects the bounds), because collect_dxg_window reads that
# status as `unavailable` rather than as a clean window. Only the bounds line,
# printed before either branch runs, is under test here.
# Evaluated against FAKE kernel tools, never the host's own: on a box with a
# readable persistent journal -- either sweep box, and CI's Linux runner -- the
# emitted query would stream every kernel entry since the fixture's start epoch,
# which is a year-and-growing of them, to test two numbers printed before the
# query runs. The fakes also make the branch taken here independent of whatever
# the host happens to have.
cat >"$fake_bin/journalctl" <<'EOF'
#!/bin/sh
exit 0
EOF
cat >"$fake_bin/dmesg" <<'EOF'
#!/bin/sh
exit 0
EOF
chmod +x "$fake_bin/journalctl" "$fake_bin/dmesg"
dxg_now=$(date +%s)
dxg_bounds=$(PATH=$fake_bin:$PATH eval "$dxg_collection" 2>/dev/null |
  sed -n 's/^window-bounds \([0-9]*\) \([0-9]*\)$/\1 \2/p;/^window-bounds /q') || true
[ -n "$dxg_bounds" ]
# The start is the instant passed in, untouched -- not recomputed from anything.
[ "${dxg_bounds%% *}" = 1757894400 ]
# The end is the box's own clock plus the one second of slack that keeps a burst
# timestamped inside the collection's own second from falling outside the bound.
[ "$(( ${dxg_bounds##* } - dxg_now ))" -ge 1 ]
[ "$(( ${dxg_bounds##* } - dxg_now ))" -le 3 ]

# A window bigger than the shown cap still surfaces every distinct signature: the
# RAW lines are capped (496 in one minix boot, and the log is for reading) but the
# signature list is not, because a new kernel signature appearing at line 300 that
# neither shows nor moves the fingerprint is precisely the blindness this feature
# exists to remove.
dxg_many=$({ i=0; while [ "$i" -lt 60 ]; do printf '%s\n' "$dxg_burst"; i=$((i + 1)); done
  printf 'Sep 15 09:09:09 box kernel: misc dxg: dxgk: dxgkio_late_signature: Ioctl failed: -7\n'; } |
  dxg_window_summary 20260915T090000Z 20260915T091000Z)
[ "$(grep 'misc dxg' <<<"$dxg_many" | grep -cv '^dxg signature: ')" -eq 40 ]
grep -q '^(181 lines in the window; the first 40 are shown)$' <<<"$dxg_many"
grep -q '^dxg signature: misc dxg: dxgk: dxgkio_late_signature: Ioctl failed: -7$' <<<"$dxg_many"
[ "$(grep -c '^dxg signature: ' <<<"$dxg_many")" -eq 4 ]
grep -q '^=== dxg window: 60 vmbus_sendpacket failures ===$' <<<"$dxg_many"
# And that late signature moves the fingerprint, which is the point of keeping it.
printf '%s\n' "$dxg_many" >"$(window_sidecar "$tmp/dxg-many.log")"
printf '%s\n' "$({ i=0; while [ "$i" -lt 60 ]; do printf '%s\n' "$dxg_burst"; i=$((i + 1)); done; } |
  dxg_window_summary 20260915T090000Z 20260915T091000Z)" >"$(window_sidecar "$tmp/dxg-many-plain.log")"
[ "$(window_fingerprint_lines "$tmp/dxg-many.log")" != \
  "$(window_fingerprint_lines "$tmp/dxg-many-plain.log")" ]


# A collection that did not happen is not a clean window. `unavailable` is
# distinguishable from `0` everywhere it travels -- the block, the burst reader,
# and the run record -- because "nobody read the box" and "the bridge was fine"
# mean opposite things, and the second would lose the rerun.
dxg_unavailable=$(window_unavailable dxg 20260915T090000Z 20260915T091000Z 'ssh exit 255')
grep -q '^collection failed: ssh exit 255$' <<<"$dxg_unavailable"
grep -q '^=== dxg window: unavailable vmbus_sendpacket failures ===$' <<<"$dxg_unavailable"
printf '%s\n' "$dxg_unavailable" >"$(window_sidecar "$tmp/dxg-unavailable.log")"
[ "$(window_count "$tmp/dxg-unavailable.log")" = unavailable ]

# What the FINGERPRINT gets is the block's stable half. A fingerprint is compared
# bytewise against the previous failure's, and a standing environment red repeats:
# the window instants, the kernel timestamps and the count all differ between two
# equally broken runs (161 and 123 on minix within one hour), so the verbatim
# block would report `fingerprint moved` every time and cost the suppression that
# keeps sweep output actionable.
printf '%s\n' "$dxg_red" >"$(window_sidecar "$tmp/dxg-red-a.log")"
printf '%s\n' "$(printf '%s\n%s\n%s\n' "$dxg_benign" "$dxg_burst" "$dxg_burst" |
  dxg_window_summary 20260915T230000Z 20260915T234500Z)" >"$(window_sidecar "$tmp/dxg-red-b.log")"
[ "$(window_count "$tmp/dxg-red-a.log")" = 1 ]
[ "$(window_count "$tmp/dxg-red-b.log")" = 2 ]
# Different windows, different counts, same signatures: the fingerprint halves
# must be identical, or a standing red is reported as moving every run.
[ "$(window_fingerprint_lines "$tmp/dxg-red-a.log")" = \
  "$(window_fingerprint_lines "$tmp/dxg-red-b.log")" ]
grep -q '^dxg window: burst present$' <<<"$(window_fingerprint_lines "$tmp/dxg-red-a.log")"
absent '20260915T090000Z' <<<"$(window_fingerprint_lines "$tmp/dxg-red-a.log")"
# But a bridge that stops failing, or fails in a NEW way, still moves it.
printf '%s\n' "$dxg_clean" >"$(window_sidecar "$tmp/dxg-clean.log")"
[ "$(window_fingerprint_lines "$tmp/dxg-clean.log")" != \
  "$(window_fingerprint_lines "$tmp/dxg-red-a.log")" ]
grep -q '^dxg window: no burst$' <<<"$(window_fingerprint_lines "$tmp/dxg-clean.log")"
grep -q '^dxg window: collection unavailable$' \
  <<<"$(window_fingerprint_lines "$tmp/dxg-unavailable.log")"
printf '%s\n' "$(printf '%s\nSep 15 09:05:02 box kernel: misc dxg: dxgk: dxgkio_destroy_allocation: Ioctl failed: -9\n' \
  "$dxg_burst" | dxg_window_summary 20260915T090000Z 20260915T091000Z)" >"$(window_sidecar "$tmp/dxg-new-sig.log")"
[ "$(window_fingerprint_lines "$tmp/dxg-new-sig.log")" != \
  "$(window_fingerprint_lines "$tmp/dxg-red-a.log")" ]

# The kernel-evidence trigger (gh-ocannl-979), at the seam that decides it and in
# the one end-to-end direction a fixture can reach. A POSITIVE count only: a clean
# window is a finding the other way, an unavailable one establishes nothing in
# either direction, and absent evidence -- a local unit, or one that never ran --
# is not red. Without the negative legs the trigger would be "any unit that
# collected a window", which is not a trigger at all.
window_red "$tmp/dxg-probe.log"
for quiet in dxg-clean dxg-unavailable absent; do
  if window_red "$tmp/$quiet.log"; then
    printf 'sweep_harness: %s was read as environment-red\n' "$quiet" >&2
    exit 1
  fi
done

# End to end: a LOCAL unit whose test leg printed a complete burst block into its
# log gets no rerun, no dxg fingerprint lines and no record window. This harness
# itself dumps such fixtures on failure and runs as a test action inside a sweep
# unit, so the log of a local cc unit really can contain one; reading evidence out
# of the log would mark a unit that never touched /dev/dxg environment-red, buy it
# the expensive serial rerun, and report a bridge failure in its record row.
dxg_window_block=$(printf '%s\n%s\n' "$dxg_benign" "$dxg_burst" |
  dxg_window_summary 20260915T090000Z 20260915T091000Z)
dxg_no_trigger=$(SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$state_failure
$dxg_window_block" \
  run_sweep_backend cc --target state-probe)
grep -q 'm4-max/cc: fail ' <<<"$dxg_no_trigger"
absent 'serial rerun' <<<"$dxg_no_trigger"
absent 'environment-red' <<<"$dxg_no_trigger"
dxg_no_trigger_log=$(awk -F '\t' '$3 == "cc" { print $9 }' "$state/history.tsv" | tail -1)
grep -q '^=== dxg window: 1 vmbus_sendpacket failures ===$' "$dxg_no_trigger_log"
[ -z "$(window_count "$dxg_no_trigger_log")" ]
[ ! -e "$(window_sidecar "$dxg_no_trigger_log")" ]
absent '^dxg window: ' "${dxg_no_trigger_log%.log}.fingerprint"
absent '^dxg signature: ' "${dxg_no_trigger_log%.log}.fingerprint"
dxg_no_trigger_record=$(sed -n 's/^run:  *//p' <<<"$dxg_no_trigger")
[ "$(awk -F '\t' '$1 == "unit" && $3 == "cc" { print $7 "\t" $8 "\t" $9 "\t" $10 }' \
  "$dxg_no_trigger_record")" = "$(printf -- '-\t-\t-\t-')" ]

# What a collected window DOES put in the record and the fingerprint, driven
# through the same readers the sweep uses, with the sidecar a collection writes.
dxg_trigger_log=$tmp/collected-unit.log
printf 'fixture unit log\n' >"$dxg_trigger_log"
printf '%s\n' "$dxg_window_block" >"$(window_sidecar "$dxg_trigger_log")"
window_red "$dxg_trigger_log"
[ "$(window_count "$dxg_trigger_log")" = 1 ]
[ "$(window_bounds "$dxg_trigger_log")" = '20260915T090000Z 20260915T091000Z' ]
grep -q '^dxg window: burst present$' <<<"$(window_fingerprint_lines "$dxg_trigger_log")"
# A failed collection reaches the record as `unavailable` -- never as `-`, which
# is the unit nobody tried to read -- keeping the window it knows.
[ "$(window_bounds "$tmp/dxg-unavailable.log")" = '20260915T090000Z 20260915T091000Z' ]
[ "$(window_count "$tmp/dxg-unavailable.log")" = unavailable ]
# And where it failed before the box could report any bounds -- an unreachable
# probe, a box whose `date` said nothing -- the bounds are `-` and the count is
# still `unavailable`, which is what distinguishes it in the record from a unit
# that has no window because none was ever collected.
window_unavailable dxg - - 'no clock reading from rog-nv' \
  >"$(window_sidecar "$tmp/dxg-noclock.log")"
[ "$(window_bounds "$tmp/dxg-noclock.log")" = '- -' ]
[ "$(window_count "$tmp/dxg-noclock.log")" = unavailable ]
if window_red "$tmp/dxg-noclock.log"; then
  printf 'sweep_harness: a collection with no bounds was read as environment-red\n' >&2
  exit 1
fi

# ---- The native window (gh-ocannl-1034). A native boot has no bridge: its refusals are the GPU
# drivers' own, and the unit's TRANSPORT picks which window it reads -- the seam first. The kinds are
# the transports box_jobs_dest_transport names, so a destination is classified by its suffix alone,
# including a box the sweep's table does not have yet.
[ "$(window_kind_of rog-nv-wsl)" = dxg ]
[ "$(window_kind_of minix-amd-wsl)" = dxg ]
[ "$(window_kind_of rog-nv-linux)" = native ]
[ "$(window_kind_of minix-amd-linux)" = native ]
[ "$(window_kind_of tuf-amd-linux)" = native ]
# ...and one that names neither boot has NO window, which is `-` in the record, not `unavailable`.
[ -z "$(window_kind_of gpu-box)" ]
[ -z "$(window_kind_of '')" ]

# Real kernel lines, read from the native boots' journals (`journalctl _TRANSPORT=kernel`,
# 2026-09-23): minix's SDMA refusal pair from gh-ocannl-1029's ladder, and a quiet window's worth of
# what else a native kernel logs -- the nvme queue census and the amdgpu ring setup at every resume,
# a workqueue warning, rog-nv's NIC announcing its `XID 641` at boot, and the NVRM lines rog-nv
# logged in a driver upgrade's last minutes. The Xid event is the NVIDIA driver's documented form;
# no sweep box has logged one.
native_sdma='Sep 23 11:12:35 minix-amd-linux kernel: amdgpu 0000:c5:00.0: No more SDMA queue to allocate (8 total queues)'
native_dqm='Sep 23 11:12:35 minix-amd-linux kernel: amdgpu: process pid 85562 DQM create queue type 1 failed. ret -12'
native_xid='Sep 23 14:02:11 rog-nv-linux kernel: NVRM: Xid (PCI:0000:02:00): 79, pid=41234, name=tensor_puzzles.exe, GPU has fallen off the bus.'
native_quiet='Sep 23 10:54:54 minix-amd-linux kernel: nvme nvme0: 16/0/0 default/read/poll queues
Sep 23 10:54:54 minix-amd-linux kernel: amdgpu 0000:c5:00.0: ring sdma0 uses VM inv eng 12 on hub 0
Sep 23 21:23:55 minix-amd-linux kernel: workqueue: inode_switch_wbs_work_fn hogged CPU for >10000us 4 times, consider switching to WQ_UNBOUND
Sep 22 22:48:59 rog-nv-linux kernel: r8169 0000:82:00.0 eth0: RTL8125B, 48:21:0b:7c:5a:14, XID 641, IRQ 188
Sep 22 17:28:01 rog-nv-linux kernel: NVRM: VM: invalid mmap context'

# A quiet native window is a CLEAN one: zero, a positive finding -- not `unavailable`, which is what
# every native GPU unit recorded while it collected the dxg window. The drivers' own lines are kept
# and shown, the rest of the kernel log is not, and the words that merely LOOK like a refusal -- a
# ring named `sdma0`, a NIC's `XID` -- count for nothing.
native_quiet_block=$(printf '%s\n' "$native_quiet" |
  native_window_summary 20260923T111000Z 20260923T113000Z)
grep -q '^=== native window 20260923T111000Z..20260923T113000Z (utc) ===$' <<<"$native_quiet_block"
grep -q '^=== native window: 0 GPU queue refusals ===$' <<<"$native_quiet_block"
grep -q '^native signature: amdgpu 0000:c5:00.0: ring sdma0 uses VM inv eng 12 on hub 0$' \
  <<<"$native_quiet_block"
grep -q '^native signature: NVRM: VM: invalid mmap context$' <<<"$native_quiet_block"
absent 'nvme0' <<<"$native_quiet_block"
absent 'XID 641' <<<"$native_quiet_block"
absent 'workqueue' <<<"$native_quiet_block"
printf '%s\n' "$native_quiet_block" >"$(window_sidecar "$tmp/native-quiet.log")"
[ "$(window_count "$tmp/native-quiet.log")" = 0 ]
[ "$(window_kind "$tmp/native-quiet.log")" = native ]
grep -q '^native window: no refusal$' <<<"$(window_fingerprint_lines "$tmp/native-quiet.log")"
if window_red "$tmp/native-quiet.log"; then
  printf 'sweep_harness: a native window with no refusal was read as environment-red\n' >&2
  exit 1
fi

# Each refusal signature makes the unit environment-red. The SDMA pair is ONE refused queue -- the
# reason line, then KFD's refusal -- and counts once; either line alone still counts, so a driver
# that logs only one of them keeps the rerun. An Xid is one event.
native_count() { # kernel lines on stdin -> the count a native window records for them
  native_window_summary A B | sed -n 's/^=== native window: \([0-9]*\) .*/\1/p'
}
[ "$(printf '%s\n%s\n%s\n' "$native_quiet" "$native_sdma" "$native_dqm" | native_count)" = 1 ]
[ "$(printf '%s\n' "$native_dqm" | native_count)" = 1 ]
[ "$(printf '%s\n' "$native_sdma" | native_count)" = 1 ]
[ "$(printf '%s\n%s\n%s\n%s\n' "$native_sdma" "$native_dqm" "$native_sdma" "$native_dqm" |
  native_count)" = 2 ]
[ "$(printf '%s\n%s\n' "$native_quiet" "$native_xid" | native_count)" = 1 ]
[ "$(printf '%s\n%s\n%s\n' "$native_sdma" "$native_dqm" "$native_xid" | native_count)" = 2 ]
[ "$(printf '' | native_count)" = 0 ]
for native_case in sdma dqm xid; do
  native_line=native_$native_case
  printf '%s\n' "$(printf '%s\n%s\n' "$native_quiet" "${!native_line}" |
    native_window_summary 20260923T111000Z 20260923T113000Z)" \
    >"$(window_sidecar "$tmp/native-$native_case.log")"
  window_red "$tmp/native-$native_case.log"
  grep -q '^native window: refusal present$' \
    <<<"$(window_fingerprint_lines "$tmp/native-$native_case.log")"
done

# The fingerprint's half is stable across two equally refused runs: the window, the timestamps, the
# count and the PIDS all differ, and a pid in a signature would report `fingerprint moved` on every
# repeat of a standing SDMA red.
native_red_a=$(printf '%s\n%s\n' "$native_sdma" "$native_dqm" |
  native_window_summary 20260923T111000Z 20260923T113000Z)
native_red_b=$(printf '%s\n%s\n%s\n%s\n' "${native_sdma/11:12:35/15:40:02}" \
  "${native_dqm/85562/90210}" "$native_sdma" "${native_dqm/85562/90377}" |
  native_window_summary 20260923T153000Z 20260923T160000Z)
printf '%s\n' "$native_red_a" >"$(window_sidecar "$tmp/native-red-a.log")"
printf '%s\n' "$native_red_b" >"$(window_sidecar "$tmp/native-red-b.log")"
[ "$(window_count "$tmp/native-red-a.log")" = 1 ]
[ "$(window_count "$tmp/native-red-b.log")" = 2 ]
[ "$(window_fingerprint_lines "$tmp/native-red-a.log")" = \
  "$(window_fingerprint_lines "$tmp/native-red-b.log")" ]
grep -q '^native signature: amdgpu: process pid N DQM create queue type 1 failed. ret -12$' \
  <<<"$native_red_a"
absent '^native signature: .*85562' <<<"$native_red_a"
grep -q '^native signature: NVRM: Xid (PCI:0000:02:00): 79, pid=N, name=tensor_puzzles.exe, GPU has fallen off the bus.$' \
  <<<"$(printf '%s\n' "$native_xid" | native_window_summary A B)"
# `dmesg -T` stamps a line differently from the journal, and the signature is the same either way.
grep -q '^native signature: amdgpu: process pid N DQM create queue type 1 failed. ret -12$' \
  <<<"$(printf '[Wed Sep 23 11:12:35 2026] amdgpu: process pid 85562 DQM create queue type 1 failed. ret -12\n' |
    native_window_summary A B)"
# ...while a clean window and a refused one still differ.
[ "$(window_fingerprint_lines "$tmp/native-quiet.log")" != \
  "$(window_fingerprint_lines "$tmp/native-red-a.log")" ]

# Userspace segfault/trap lines and their immediately following `Code:` opcode dump (gh-ocannl-2460):
# surfaced in the native window's uncounted display tier (count stays 0, never triggers a GPU-refusal
# rerun), while benign lines, prose mentioning the words, and standalone kernel-warning `Code:` dumps
# (e.g. rog-nv's i915 `WARN_ON`) stay excluded. Real lines from rog-nv-linux's journal (gh-ocannl-2410).
native_segfault='Nov 19 17:06:23 rog-nv-linux kernel: autotune_candid[348243]: segfault at 6488f66170e0 ip 00006088b8c8980e sp 00007ffc560bcf40 error 6 in autotune_candidate_release.exe[d3780e,6088b8550000+75d000] likely on CPU 15 (core 15, socket 0)'
native_segfault_code='Nov 19 17:06:23 rog-nv-linux kernel: Code: 41 56 55 48 89 fd 53 48 89 f3 83 e6 01 0f 85 c1 00 00 00 48 8b 15 ca cd a2 00 48 8b 07 48 39 d3 72 1a a8 01 0f 85 c2 00 00 00 <48> 89 5d 00 5b 5d 41 5e c3 66 0f 1f 84 00 00 00 00 00 48 8b 0d a9'
native_trap_a='Nov 05 20:42:07 rog-nv-linux kernel: traps: localsearch-3[8233] general protection fault ip:77005b960bae sp:7ffdb4623560 error:0 in libgio-2.0.so.0.8800.0[60bae,77005b93d000+11e000]'
native_trap_b='Nov 22 17:37:21 rog-nv-linux kernel: traps: localsearch-3[22106] general protection fault ip:7eb4864b3bae sp:7fff468ec9a0 error:0 in libgio-2.0.so.0.8800.0[60bae,7eb486490000+11e000]'
native_i915_warn='Nov 24 08:00:40 rog-nv-linux kernel: RIP: 0010:print_ddi_port+0x3b0/0x3c0 [i915]
Nov 24 08:00:40 rog-nv-linux kernel: Code: 8b 3c 24 48 85 ff 74 04 48 8b 7f 08 <67> 48 0f b9 3a'
native_fault_noise='Nov 19 17:06:24 rog-nv-linux kernel: audit: type=1400 comm="segfault at 8" info="traps: benign"
Nov 19 17:06:25 rog-nv-linux kernel: traps: Missing ENDBR: some_kernel_sym+0x0/0x10
autotune_candid[348243]: segfault at 8 ip 0000000000001000 sp 00007ffc00001000 error 4'

native_segfault_block=$(printf '%s\n%s\n%s\n%s\n%s\n' \
  "$native_quiet" "$native_segfault" "$native_segfault_code" "$native_i915_warn" "$native_fault_noise" |
  native_window_summary 20261119T170000Z 20261119T171000Z)
grep -q '^=== native window: 0 GPU queue refusals ===$' <<<"$native_segfault_block"
grep -qF "$native_segfault" <<<"$native_segfault_block"
grep -qF "$native_segfault_code" <<<"$native_segfault_block"
grep -q '^native signature: autotune_candid\[N\]: segfault at ADDR ip ADDR sp ADDR error 6 in autotune_candidate_release.exe\[d3780e,ADDR+75d000\] likely on CPU N (core N, socket N)$' \
  <<<"$native_segfault_block"
grep -q '^native signature: Code: 41 56 55 .* <48> 89 5d 00 ' <<<"$native_segfault_block"
absent 'print_ddi_port' <<<"$native_segfault_block"
absent '<67> 48 0f b9 3a' <<<"$native_segfault_block"
absent 'Missing ENDBR' <<<"$native_segfault_block"
absent 'audit:' <<<"$native_segfault_block"
absent 'nvme0' <<<"$native_segfault_block"
absent 'workqueue' <<<"$native_segfault_block"
absent 'error 4' <<<"$native_segfault_block"
printf '%s\n' "$native_segfault_block" >"$(window_sidecar "$tmp/native-segfault.log")"
[ "$(window_count "$tmp/native-segfault.log")" = 0 ]
grep -q '^native window: no refusal$' <<<"$(window_fingerprint_lines "$tmp/native-segfault.log")"
grep -q '^native signature: autotune_candid\[N\]: segfault at ADDR ' \
  <<<"$(window_fingerprint_lines "$tmp/native-segfault.log")"
if window_red "$tmp/native-segfault.log"; then
  printf 'sweep_harness: a userspace segfault made the native window environment-red\n' >&2
  exit 1
fi

# Traps line: shown, count stays 0, and a `Code:` line separated by an intervening benign line does
# not attach to it. Two real runs across ASLR/PID changes produce identical fingerprints.
native_trap_block_a=$(printf '%s\n%s\n%s\n' "$native_trap_a" "$native_fault_noise" \
  'Nov 05 20:42:08 rog-nv-linux kernel: Code: aa bb <cc> dd' |
  native_window_summary 20261105T204000Z 20261105T205000Z)
native_trap_block_b=$(printf '%s\n' "$native_trap_b" |
  native_window_summary 20261122T173000Z 20261122T174000Z)
grep -q '^=== native window: 0 GPU queue refusals ===$' <<<"$native_trap_block_a"
grep -qF "$native_trap_a" <<<"$native_trap_block_a"
absent 'aa bb <cc> dd' <<<"$native_trap_block_a"
grep -q '^native signature: traps: localsearch-3\[N\] general protection fault ip:ADDR sp:ADDR error:0 in libgio-2.0.so.0.8800.0\[60bae,ADDR+11e000\]$' \
  <<<"$native_trap_block_a"
printf '%s\n' "$native_trap_block_a" >"$(window_sidecar "$tmp/native-trap-a.log")"
printf '%s\n' "$native_trap_block_b" >"$(window_sidecar "$tmp/native-trap-b.log")"
[ "$(window_count "$tmp/native-trap-a.log")" = 0 ]
if window_red "$tmp/native-trap-a.log"; then
  printf 'sweep_harness: a userspace trap made the native window environment-red\n' >&2
  exit 1
fi
[ "$(window_fingerprint_lines "$tmp/native-trap-a.log")" = \
  "$(window_fingerprint_lines "$tmp/native-trap-b.log")" ]

# Segfault fingerprint stability across PID, ASLR addresses, CPU/core/socket, and `dmesg -T` stamps;
# a different faulting offset or error code still moves the fingerprint.
native_segfault_dmesg=$(printf '%s\n%s\n' \
  '[Thu Nov 19 18:10:00 2026] autotune_candid[999111]: segfault at 7f1122334455 ip 0000555512345678 sp 00007fff11112222 error 6 in autotune_candidate_release.exe[d3780e,555511600000+75d000] likely on CPU 3 (core 3, socket 1)' \
  '[Thu Nov 19 18:10:00 2026] Code: 41 56 55 48 89 fd 53 48 89 f3 83 e6 01 0f 85 c1 00 00 00 48 8b 15 ca cd a2 00 48 8b 07 48 39 d3 72 1a a8 01 0f 85 c2 00 00 00 <48> 89 5d 00 5b 5d 41 5e c3 66 0f 1f 84 00 00 00 00 00 48 8b 0d a9' |
  native_window_summary 20261119T180000Z 20261119T182000Z)
native_segfault_only=$(printf '%s\n%s\n' "$native_segfault" "$native_segfault_code" |
  native_window_summary 20261119T170000Z 20261119T171000Z)
native_segfault_other=$(printf '%s\n%s\n' "${native_segfault/d3780e/e00000}" "$native_segfault_code" |
  native_window_summary 20261119T170000Z 20261119T171000Z)
printf '%s\n' "$native_segfault_only" >"$(window_sidecar "$tmp/native-segfault-only.log")"
printf '%s\n' "$native_segfault_dmesg" >"$(window_sidecar "$tmp/native-segfault-dmesg.log")"
printf '%s\n' "$native_segfault_other" >"$(window_sidecar "$tmp/native-segfault-other.log")"
[ "$(window_fingerprint_lines "$tmp/native-segfault-only.log")" = \
  "$(window_fingerprint_lines "$tmp/native-segfault-dmesg.log")" ]
[ "$(window_fingerprint_lines "$tmp/native-segfault-only.log")" != \
  "$(window_fingerprint_lines "$tmp/native-segfault-other.log")" ]

# Unreadable opcode bytes and older-kernel `[base+size]` VMA brackets normalize cleanly too.
native_segfault_old=$(printf '%s\n%s\n' \
  'Nov 19 17:06:23 rog-nv-linux kernel: hip_test[77]: segfault at 0 ip 00007f0000001000 sp 00007ffc00001000 error 4 in libdrm_amdgpu.so.1[7f0000000000+10000]' \
  'Nov 19 17:06:23 rog-nv-linux kernel: Code: Unable to access opcode bytes at 0x00007f0000000fd6.' |
  native_window_summary A B)
grep -q '^=== native window: 0 GPU queue refusals ===$' <<<"$native_segfault_old"
# A segfault inside `libdrm_amdgpu.so` matches `NATIVE_KEEP` too, yet appears once and normalizes as a fault.
[ "$(grep -c 'hip_test\[77\]: segfault at ' <<<"$native_segfault_old")" -eq 1 ]
grep -q '^native signature: hip_test\[N\]: segfault at ADDR ip ADDR sp ADDR error 4 in libdrm_amdgpu.so.1\[ADDR+10000\]$' \
  <<<"$native_segfault_old"
grep -q '^native signature: Code: Unable to access opcode bytes at 0xADDR\.$' <<<"$native_segfault_old"
# Suffix-free segfault/trap lines (ending right after the error code, with no VMA or CPU suffix)
# still normalize PID and addresses so repeated runs keep the same fingerprint.
printf '%s\n' \
  'Nov 19 17:06:23 rog-nv-linux kernel: bare_proc[111]: segfault at 0 ip 0000000000000000 sp 00007ffc00001111 error 14' \
  'Nov 19 17:06:23 rog-nv-linux kernel: traps: bare_trap[333] trap invalid opcode ip:555555551111 sp:7ffc00001111 error:0' |
  native_window_summary A B >"$(window_sidecar "$tmp/native-bare-a.log")"
printf '%s\n' \
  'Nov 19 17:06:24 rog-nv-linux kernel: bare_proc[222]: segfault at 10 ip 00007f0000001234 sp 00007fff00002222 error 14' \
  'Nov 19 17:06:24 rog-nv-linux kernel: traps: bare_trap[444] trap invalid opcode ip:555555552222 sp:7fff00002222 error:0' |
  native_window_summary C D >"$(window_sidecar "$tmp/native-bare-b.log")"
[ "$(window_fingerprint_lines "$tmp/native-bare-a.log")" = \
  "$(window_fingerprint_lines "$tmp/native-bare-b.log")" ]
grep -q '^native signature: bare_proc\[N\]: segfault at ADDR ip ADDR sp ADDR error 14$' \
  "$(window_sidecar "$tmp/native-bare-a.log")"
grep -q '^native signature: traps: bare_trap\[N\] trap invalid opcode ip:ADDR sp:ADDR error:0$' \
  "$(window_sidecar "$tmp/native-bare-a.log")"
# Coexisting with a counted GPU refusal: both surface, and only the refusal is counted.
native_mixed=$(printf '%s\n%s\n%s\n%s\n' "$native_sdma" "$native_dqm" "$native_segfault" "$native_segfault_code" |
  native_window_summary A B)
grep -q '^=== native window: 1 GPU queue refusals ===$' <<<"$native_mixed"
grep -qF "$native_segfault" <<<"$native_mixed"
grep -qF "$native_segfault_code" <<<"$native_mixed"

# The two signature sets are separate: a native window does not count a dxg burst -- nor keep it,
# since a bridge line cannot come from a native boot -- and a dxg window does not count an SDMA
# refusal or keep native userspace crash lines.
native_of_dxg=$(printf '%s\n%s\n' "$dxg_benign" "$dxg_burst" | native_window_summary A B)
grep -q '^=== native window: 0 GPU queue refusals ===$' <<<"$native_of_dxg"
absent 'misc dxg' <<<"$native_of_dxg"
dxg_of_native=$(printf '%s\n%s\n%s\n%s\n%s\n%s\n' \
  "$native_sdma" "$native_dqm" "$native_xid" "$native_segfault" "$native_segfault_code" "$native_trap_a" |
  dxg_window_summary A B)
grep -q '^=== dxg window: 0 vmbus_sendpacket failures ===$' <<<"$dxg_of_native"
absent 'amdgpu' <<<"$dxg_of_native"
absent 'segfault at' <<<"$dxg_of_native"
absent 'traps:' <<<"$dxg_of_native"

# A native collection that failed, and a native box that rebooted mid-unit, keep the verdicts the
# dxg kind has: `unavailable` establishes nothing, and `vm-replaced` -- the kernel's boot id, not the
# bridge's -- is environment-red.
window_unavailable native 20260923T111000Z 20260923T113000Z 'ssh exit 255' \
  >"$(window_sidecar "$tmp/native-unavailable.log")"
[ "$(window_count "$tmp/native-unavailable.log")" = unavailable ]
[ "$(window_kind "$tmp/native-unavailable.log")" = native ]
grep -q '^native window: collection unavailable$' \
  <<<"$(window_fingerprint_lines "$tmp/native-unavailable.log")"
if window_red "$tmp/native-unavailable.log"; then
  printf 'sweep_harness: an unavailable native window was read as environment-red\n' >&2
  exit 1
fi
printf '%s\n' "$native_quiet" | native_window_summary A B replaced \
  >"$(window_sidecar "$tmp/native-replaced.log")"
window_red "$tmp/native-replaced.log"
window_guest_replaced "$tmp/native-replaced.log"

# The no-window case: a unit with no sidecar has no kind, no bounds and no count, and the record
# writes `-` for all four. `unavailable` would claim a collection was tried.
printf 'fixture unit log\n' >"$tmp/no-window.log"
[ -z "$(window_kind "$tmp/no-window.log")" ]
[ -z "$(window_count "$tmp/no-window.log")" ]
[ -z "$(window_bounds "$tmp/no-window.log")" ]
[ -z "$(window_fingerprint_lines "$tmp/no-window.log")" ]

# The native QUERY. A native box restricts dmesg, so the dxg probe's fall-through for a window with
# no kernel entry -- the normal native window -- lands on a dmesg that refuses, and the collection
# fails: that is how every native GPU unit came to record `unavailable`. The native query judges the
# journal on the CURRENT BOOT instead, and then answers for the window whatever it holds. Run here
# against fakes shaped like a native box: a journal with this boot's kernel lines and none in the
# window, and a dmesg that refuses.
native_collection=$(window_cmd native 1758625800)
absent 'journalctl -k' <<<"$native_collection"
grep -q 'journalctl -q _TRANSPORT=kernel -b -n 1 --no-pager' <<<"$native_collection"
grep -q 'journalctl -q _TRANSPORT=kernel --since @\$window_start --until @\$window_end' \
  <<<"$native_collection"
grep -q 'dmesg -T --since @\$window_start --until @\$window_end' <<<"$native_collection"
native_box=$tmp/native-box-bin
mkdir -p "$native_box"
cat >"$native_box/journalctl" <<'EOF'
#!/bin/sh
case " $* " in
  *" -b "*) echo 'Sep 23 10:54:54 minix-amd-linux kernel: Linux version 6.17.0' ;;
esac
exit 0
EOF
cat >"$native_box/dmesg" <<'EOF'
#!/bin/sh
echo 'dmesg: read kernel buffer failed: Operation not permitted' >&2
exit 1
EOF
chmod +x "$native_box/journalctl" "$native_box/dmesg"
native_rc=0
PATH=$native_box:$PATH eval "$native_collection" >/dev/null 2>&1 || native_rc=$?
[ "$native_rc" -eq 0 ]
# ...where the dxg query, on the same box, fails -- the regression this replaces.
dxg_on_native_rc=0
PATH=$native_box:$PATH eval "$(window_cmd dxg 1758625800)" >/dev/null 2>&1 || dxg_on_native_rc=$?
[ "$dxg_on_native_rc" -ne 0 ]
# And a native box whose journal has no readable kernel log still falls back to dmesg, and a dmesg
# that refuses there fails the collection -- `unavailable`, never a clean zero.
cat >"$native_box/journalctl" <<'EOF'
#!/bin/sh
echo '-- No entries --'
exit 0
EOF
native_rc=0
PATH=$native_box:$PATH eval "$native_collection" >/dev/null 2>&1 || native_rc=$?
[ "$native_rc" -ne 0 ]

# End to end, through the sweep's own dispatch: a remote unit reached through a `-linux` alias
# collects the NATIVE window and records its kind, one reached through `-wsl` the dxg window, and a
# remote CPU unit none. The fake box answers the probes and the window query and refuses the
# preparation, so each unit ends as `error` -- a path that collects its window. Both kinds are fed
# the SAME kernel log, holding one refusal of each kind: each counts only its own.
native_kernel=$(printf '%s\n%s\n%s\n%s\n%s\n' "$native_quiet" "$dxg_benign" "$dxg_burst" \
  "$native_sdma" "$native_dqm")
: >"$ssh_calls"
native_unit_linux=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$native_kernel \
  run_sweep_args --only hip --target native-window-probe)
grep -q '^destinations: minix=minix-amd-linux tuf=tuf-amd-linux$' <<<"$native_unit_linux"
grep -q '^  minix/hip: error (cannot pin minix-amd-linux' <<<"$native_unit_linux"
native_unit_record=$(sed -n 's/^run:  *//p' <<<"$native_unit_linux")
[ "$(awk -F '\t' '$1 == "unit" && $2 == "minix" && $3 == "hip" { print $9 "\t" $10 }' "$native_unit_record")" = \
  "$(printf '1\tnative')" ]
native_unit_log=$(awk -F '\t' '$1 == "unit" && $2 == "minix" && $3 == "hip" { print $6 }' "$native_unit_record")
[ "$(window_kind "$native_unit_log")" = native ]
grep -q '^native signature: amdgpu: process pid N DQM create queue type 1 failed. ret -12$' \
  "$(window_sidecar "$native_unit_log")"
absent 'misc dxg' "$(window_sidecar "$native_unit_log")"
grep -q '^native window: refusal present$' "${native_unit_log%.log}.fingerprint"
grep -q -- '-b -n 1' "$ssh_calls"
# A native boot's work legs carry the sleep guard (gh-ocannl-1035): the preparation this fixture
# refuses went out as the supervisor's `--hold`, named for the run, the unit and the leg.
grep -qE -- "-- --hold 'ocannl sweep [0-9]{8}T[0-9]{6}Z minix/hip prep' 600 sh -c " "$ssh_calls"
: >"$ssh_calls"
native_unit_wsl=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$native_kernel \
  SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh run_sweep_args --only hip --target native-window-probe)
grep -q '^destinations: minix=minix-amd-wsl tuf=tuf-amd-linux$' <<<"$native_unit_wsl"
native_wsl_record=$(sed -n 's/^run:  *//p' <<<"$native_unit_wsl")
[ "$(awk -F '\t' '$1 == "unit" && $2 == "minix" && $3 == "hip" { print $9 "\t" $10 }' "$native_wsl_record")" = \
  "$(printf '1\tdxg')" ]
native_wsl_log=$(awk -F '\t' '$1 == "unit" && $2 == "minix" && $3 == "hip" { print $6 }' "$native_wsl_record")
absent 'amdgpu' "$(window_sidecar "$native_wsl_log")"
absent -- '-b -n 1' "$ssh_calls"
# ...and a WSL boot's do not: a guest's inhibitor cannot stop its Windows host sleeping, and the
# Windows-side holder is what keeps that lane alive. The opposing control for the native case.
absent -- "-- --hold '" "$ssh_calls"
# The remote CPU unit on the same native box: no window, so `-` in all four fields, and no window
# query sent at all.
: >"$ssh_calls"
native_unit_cpu=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$native_kernel \
  run_sweep_args --only multidev_cc --target native-window-probe)
grep -q '^  minix/multidev_cc: error ' <<<"$native_unit_cpu"
native_cpu_record=$(sed -n 's/^run:  *//p' <<<"$native_unit_cpu")
[ "$(awk -F '\t' '$1 == "unit" && $3 == "multidev_cc" { print $7 "\t" $8 "\t" $9 "\t" $10 }' \
  "$native_cpu_record")" = "$(printf -- '-\t-\t-\t-')" ]
absent 'window-bounds' "$ssh_calls"
# End-to-end native userspace segfault + Code: line (gh-ocannl-2460): surfaced in the unit's sidecar
# and fingerprint, while the run record stays `0\tnative` and triggers no spurious GPU-refusal rerun.
native_segfault_kernel=$(printf '%s\n%s\n%s\n%s\n' \
  "$native_segfault" "$native_segfault_code" "$native_i915_warn" "$native_fault_noise")
native_unit_segfault=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$native_segfault_kernel \
  run_sweep_args --only cuda --target native-segfault-probe)
grep -q '^  rog-nv/cuda: error (cannot pin rog-nv-linux' <<<"$native_unit_segfault"
absent 'serial rerun' <<<"$native_unit_segfault"
native_segfault_record=$(sed -n 's/^run:  *//p' <<<"$native_unit_segfault")
[ "$(awk -F '\t' '$1 == "unit" && $2 == "rog-nv" && $3 == "cuda" { print $9 "\t" $10 }' "$native_segfault_record")" = \
  "$(printf '0\tnative')" ]
native_segfault_log=$(awk -F '\t' '$1 == "unit" && $2 == "rog-nv" && $3 == "cuda" { print $6 }' "$native_segfault_record")
grep -qF "$native_segfault" "$(window_sidecar "$native_segfault_log")"
grep -qF "$native_segfault_code" "$(window_sidecar "$native_segfault_log")"
absent 'print_ddi_port' "$(window_sidecar "$native_segfault_log")"
grep -q '^native signature: autotune_candid\[N\]: segfault at ADDR ip ADDR sp ADDR error 6 in autotune_candidate_release.exe\[d3780e,ADDR+75d000\] likely on CPU N (core N, socket N)$' \
  "${native_segfault_log%.log}.fingerprint"
grep -q '^native signature: Code: 41 56 55 .* <48> 89 5d 00 ' "${native_segfault_log%.log}.fingerprint"
grep -q '^native window: no refusal$' "${native_segfault_log%.log}.fingerprint"

# The ROCr abort a refused SDMA queue ends in lands in the unit's LOG, and makes the unit
# environment-red there too -- the half that survives a window that could not be read. Driven
# through the local GPU unit's log with a failing fake, since this arm reads the log (a CPU
# unit's log is not read for it: the cpu_rerun control above); the `Fatal error: exception` arm
# is covered by the serial-rerun cases above.
native_abort=$native_abort_fixture
native_abort_run=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
$native_abort" run_sweep_backend metal --target state-probe)
grep -q 'm4-max/metal: fail ' <<<"$native_abort_run"
grep -q 'serial rerun' <<<"$native_abort_run"
# ...but an unrelated assertion in the same runtime is a test's own failure, not the environment's.
native_other_abort=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
${native_abort/ReleaseQueueMainScratch/AcquireQueueScratch}" run_sweep_backend metal --target state-probe)
grep -q 'm4-max/metal: fail ' <<<"$native_other_abort"
absent 'serial rerun' <<<"$native_other_abort"

# A status-qualified refusal: a kernel launch refused for device memory is the concurrent suite's
# pressure (the 2026-10-02 rog-nv/cuda shape, empty kernel window, green alone) and buys the
# rerun; the same launch failing for the kernel's own resources is a test's failure and does not.
launch_oom='Fatal error: exception cu_launch_kernel:
CUDA_ERROR_OUT_OF_MEMORY
Raised at Cuda.check in file "src/cuda.ml", line 119, characters 34-73'
launch_oom_run=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
$launch_oom" run_sweep_backend metal --target state-probe)
grep -q 'm4-max/metal: fail ' <<<"$launch_oom_run"
grep -q 'serial rerun' <<<"$launch_oom_run"
launch_resources_run=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
${launch_oom/OUT_OF_MEMORY/LAUNCH_OUT_OF_RESOURCES}" run_sweep_backend metal --target state-probe)
grep -q 'm4-max/metal: fail ' <<<"$launch_resources_run"
absent 'serial rerun' <<<"$launch_resources_run"
# HIP's launch takes the same qualification.
hip_launch_oom_run=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
Fatal error: exception hip_module_launch_kernel:
HIP_ERROR_OUT_OF_MEMORY" run_sweep_backend metal --target state-probe)
grep -q 'serial rerun' <<<"$hip_launch_oom_run"


# ---- The gated tuf lane and the sleep guard (gh-ocannl-1035). tuf is the fleet's discrete-memory
# hip box, a Wi-Fi laptop nothing the caller runs can wake: its lane runs only when `wake-lab.sh
# status tuf` reaches its Linux, records `gate` -- never `skip`, never `error` -- when it does not,
# and ends by asking wake-lab to sleep the box again. The fake wake-lab above answers both verbs.
#
# Asleep (the fake's default): a gate for its unit, with the status reading as the reason, and
# nothing else -- no ssh to the box, no reservation, no sleep. minix's hip unit beside it is the
# opposing control: an ungated box's unit is dialled as always.
: >"$ssh_calls"
: >"$wake_lab_calls"
rm -f "$tmp/lab-locks/tuf.lock"
tuf_asleep=$(SWEEP_TEST_SSH_MODE=window run_sweep_args --only hip --target tuf-asleep-probe)
grep -q '^lanes:  minix(hip)  tuf(hip)$' <<<"$tuf_asleep"
grep -q '^  tuf/hip: gate (tuf not up: router-active=? os=-- linux=--)$' <<<"$tuf_asleep"
grep -q '^  minix/hip: error (cannot pin minix-amd-linux' <<<"$tuf_asleep"
absent 'tuf-amd-linux' "$ssh_calls"
grep -q 'minix-amd-linux' "$ssh_calls"
[ "$(cat "$wake_lab_calls")" = 'status tuf' ]
[ ! -e "$tmp/lab-locks/tuf.lock" ]
tuf_asleep_record=$(sed -n 's/^run:  *//p' <<<"$tuf_asleep")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$tuf_asleep_record")" = complete ]
[ "$(awk -F '\t' '$1 == "unit" && $2 == "tuf" { print $3 ":" $4 ":" $6 ":" $10 ":" $11 }' \
  "$tuf_asleep_record")" = 'hip:gate:-:-:discrete/gfx1102' ]
[ "$(awk -F '\t' '$2 == "tuf" && $7 == "tuf-asleep-probe" { print $5 ":" $6 }' "$state/history.tsv")" = \
  'gate:0' ]
# Up: the unit is dialled at tuf's Linux alias, its window is the native kind by that alias alone,
# its record carries the memory model, every work leg carries the guard -- and when the lane is
# done the box is put back to sleep, which the fake grants only once the lane has let go of its
# own reservation.
: >"$ssh_calls"
: >"$wake_lab_calls"
tuf_up=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$native_quiet \
  run_sweep_args --only hip --target tuf-up-probe)
grep -q '^  tuf/hip: error (cannot pin tuf-amd-linux' <<<"$tuf_up"
grep -q '^  tuf: put back to sleep (wake-lab.sh sleep tuf)$' <<<"$tuf_up"
# The sleep comes after the lane's unit, never between units.
[ "$(grep -n '^  tuf/hip: ' <<<"$tuf_up" | head -1 | cut -d: -f1)" -lt \
  "$(grep -n '^  tuf: put back' <<<"$tuf_up" | cut -d: -f1)" ]
[ "$(cat "$wake_lab_calls")" = "$(printf 'status tuf\nsleep tuf')" ]
grep -q '^ocannl sweep ' "$tmp/lab-locks/tuf.lock"
grep -qE -- "-- --hold 'ocannl sweep [0-9]{8}T[0-9]{6}Z tuf/hip prep' 600 sh -c " "$ssh_calls"
tuf_up_record=$(sed -n 's/^run:  *//p' <<<"$tuf_up")
[ "$(awk -F '\t' '$1 == "unit" && $2 == "tuf" { print $3 ":" $4 ":" $10 ":" $11 }' \
  "$tuf_up_record")" = 'hip:error:native:discrete/gfx1102' ]
# The fake's refusal is real, so the grant above means something: with the box's lane lock held,
# as the lane held it until just before asking, the same call is refused.
exec 6>>"$tmp/lab-locks/tuf.lock"
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&6
set +e
tuf_self_refusal=$(SWEEP_TEST_WAKE_LAB_CALLS=$wake_lab_calls WAKE_LAB_LOCK_DIR=$tmp/lab-locks \
  "$fake_bin/wake-lab.sh" sleep tuf)
tuf_self_refusal_rc=$?
set -e
exec 6>&-
[ "$tuf_self_refusal_rc" -eq 1 ]
grep -q '^  sleep REFUSED on tuf: ' <<<"$tuf_self_refusal"

# Up at the status check but not answering the unit (its Wi-Fi dropped, it slept again): still a
# gate, not the `skip` that asks why a wake failed -- and no sleep, since nothing reached it.
: >"$wake_lab_calls"
tuf_unreachable=$(SWEEP_TEST_TUF_STATUS=up run_sweep_args --only hip --target tuf-up-probe)
grep -q '^  tuf/hip: gate (unreachable)$' <<<"$tuf_unreachable"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$tuf_unreachable"
absent '^  tuf: ' <<<"$tuf_unreachable"
[ "$(cat "$wake_lab_calls")" = 'status tuf' ]

# A sleep the box refuses -- a block inhibitor, another run there -- is the interlock working: the
# box stays up, the holder is named, and the run is as complete as it was.
tuf_inhibited=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_TUF_SLEEP=inhibited SWEEP_TEST_SSH_MODE=window \
  run_sweep_args --only hip --target tuf-up-probe)
grep -qF '  tuf: left awake, not a failure -- sleep REFUSED on tuf by a block inhibitor (a run there holds it; see status) (Operation inhibited by "fleet-worker" (PID 4242 "python3", user lukstafi), reason is "a correctness slot".)' \
  <<<"$tuf_inhibited"
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$(sed -n 's/^run:  *//p' <<<"$tuf_inhibited")")" = \
  complete ]
# ...and one that fails outright is a WARNING for the operator, still not a sweep failure.
tuf_sleep_fails=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_TUF_SLEEP=fail SWEEP_TEST_SSH_MODE=window \
  run_sweep_args --only hip --target tuf-up-probe)
grep -qF '  tuf: WARNING -- wake-lab.sh sleep tuf exited 1: sleep FAILED on tuf (command exited 5)' \
  <<<"$tuf_sleep_fails"
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$(sed -n 's/^run:  *//p' <<<"$tuf_sleep_fails")")" = \
  complete ]

# A native unit whose far side could not take the guard (no polkit grant) ran anyway, and says so
# on its summary line -- for each native unit, and for no WSL one, whose legs never ask.
tuf_unguarded=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_HOLD_DENIED=1 SWEEP_TEST_SSH_MODE=window \
  run_sweep_args --only hip --target tuf-up-probe)
grep -qF '  tuf/hip: ran WITHOUT a sleep guard -- fixture-inhibit refused: Access denied' \
  <<<"$tuf_unguarded"
grep -qF '  minix/hip: ran WITHOUT a sleep guard -- fixture-inhibit refused: Access denied' \
  <<<"$tuf_unguarded"
# Once per unit, however many of its legs were refused: a box without the grant refuses them all.
[ "$(grep -c '^  tuf/hip: ran WITHOUT a sleep guard' <<<"$tuf_unguarded")" -eq 1 ]
# A refusal to the PREPARATION alone is read before the suite's log replaces the preparation's.
tuf_unguarded_prep=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_HOLD_DENIED=prep SWEEP_TEST_PREP_OK=1 \
  SWEEP_TEST_SSH_MODE=window run_sweep_args --only hip --target tuf-up-probe)
grep -q '^  tuf/hip: fail ' <<<"$tuf_unguarded_prep"
grep -qF '  tuf/hip: ran WITHOUT a sleep guard -- fixture-inhibit refused: Access denied' \
  <<<"$tuf_unguarded_prep"
tuf_unguarded_prep_log=$(awk -F '\t' '$1 == "unit" && $2 == "tuf" { print $6 }' \
  "$(sed -n 's/^run:  *//p' <<<"$tuf_unguarded_prep")")
absent '^sweep-hold: WARNING' "$tuf_unguarded_prep_log"
# A refusal to the box check alone (gh-ocannl-1062) lands in its own log, and is said for the box.
tuf_unguarded_box=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_HOLD_DENIED=box-check SWEEP_TEST_PREP_OK=1 \
  SWEEP_TEST_SSH_MODE=window run_sweep_args --only hip --target tuf-up-probe)
grep -qF '  tuf: box check: ran WITHOUT a sleep guard -- fixture-inhibit refused: Access denied' \
  <<<"$tuf_unguarded_box"
absent '^  tuf/hip: ran WITHOUT a sleep guard' <<<"$tuf_unguarded_box"
tuf_unguarded_wsl=$(SWEEP_TEST_HOLD_DENIED=1 SWEEP_TEST_SSH_MODE=window \
  SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh run_sweep_args --only hip --target tuf-up-probe)
absent 'sleep guard' <<<"$tuf_unguarded_wsl"


# A lane that reached tuf and was then CANCELLED still asks for tuf's sleep -- detached, so the
# group TERM that cancelled the run does not take the request with it, and with the lane's box
# reservation already released, so the fake's lock check grants it. Both lanes are held in their
# preparation ssh (the `hang` fake) and the whole group is signalled, as a scheduler cancel does.
tuf_cancel_prefix=$tmp/tuf-cancel
wait_prefix=$tuf_cancel_prefix
: >"$wake_lab_calls"
SWEEP_TEST_OWN_GROUP=1 SWEEP_TEST_WAIT_PREFIX=$tuf_cancel_prefix SWEEP_TEST_SSH_MODE=hang \
  SWEEP_TEST_TUF_STATUS=up run_sweep_args --only hip --target tuf-cancel-probe \
  >"$tuf_cancel_prefix.out" 2>"$tuf_cancel_prefix.err" &
tuf_cancel_pid=$!
holder_pid=$tuf_cancel_pid
waited=0
# Silenced BEFORE the input redirection: redirections apply left to right, so a `2>/dev/null` after
# the `<` comes too late to quiet the "No such file" of the ticks before the first fake ssh starts.
until [ "$(wc -l 2>/dev/null <"$tuf_cancel_prefix.ssh-pids" || echo 0)" -ge 2 ]; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
[ "$(wc -l <"$tuf_cancel_prefix.ssh-pids")" -ge 2 ]
kill -TERM -- "-$tuf_cancel_pid"
set +e
wait "$tuf_cancel_pid"
tuf_cancel_rc=$?
set -e
holder_pid=
wait_prefix=
[ "$tuf_cancel_rc" -eq 143 ]
# The top level outlived its lanes (gh-ocannl-1039): nothing of the sweep's process group -- its
# lanes, their supervisors -- is left once it has exited. The early sleep request is detached into
# a session of its own, so it is not counted here.
if group_alive "$tuf_cancel_pid"; then
  printf 'sweep_harness: the cancelled sweep exited before its process group did\n' >&2
  ps -A -o pid=,pgid=,stat=,command= | awk -v g="$tuf_cancel_pid" '$2 == g' >&2 || true
  exit 1
fi
waited=0
until grep -q '^sleep tuf$' "$wake_lab_calls"; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
tuf_cancelled=$(cat "$tuf_cancel_prefix.out" "$tuf_cancel_prefix.err")
[ "$(cat "$wake_lab_calls")" = "$(printf 'status tuf\nsleep tuf')" ]
# The request's durable record is its own log beside the run's, named for the run's stamp, and the
# lane's line saying so reaches the sweep's OUTPUT, printed by the top level after the lane exited
# (publish_lane_buffers) -- never the unit's log, the stdout the lane's EXIT trap ran with while
# its preparation leg was redirected there, which is where it went before (gh-ocannl-1039).
tuf_cancel_stamp=$(sed -n 's/^sweep \([0-9TZ]*\) .*/\1/p' "$tuf_cancel_prefix.out")
tuf_cancel_sleep_log=$state/logs/$tuf_cancel_stamp-tuf-sleep.log
grep -qxF "  tuf: the lane stopped early, so its sleep was requested in the background (wake-lab.sh sleep tuf; output in $tuf_cancel_sleep_log)" \
  "$tuf_cancel_prefix.out"
absent 'the lane stopped early' "$state/logs/$tuf_cancel_stamp-tuf-hip.log"
# ...ahead of the record's locator, which is the cancelled run's last line.
[ "$(tail -1 "$tuf_cancel_prefix.out" | cut -c1-5)" = 'run: ' ]
waited=0
until grep -q '^tuf=DOWN' "$tuf_cancel_sleep_log" 2>/dev/null; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
grep -q '^tuf=DOWN' "$tuf_cancel_sleep_log"


# ...and one cancelled DURING the lane's own foreground sleep request (the fake's first request
# sits in its confirm-down) is not counted as slept: the EXIT path issues the detached request.
tuf_cancel_prefix=$tmp/tuf-cancel-sleep
wait_prefix=$tuf_cancel_prefix
: >"$wake_lab_calls"
SWEEP_TEST_OWN_GROUP=1 SWEEP_TEST_WAIT_PREFIX=$tuf_cancel_prefix SWEEP_TEST_SSH_MODE=window \
  SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_TUF_SLEEP=hang-once run_sweep_args --only hip \
  --target tuf-cancel-probe >"$tuf_cancel_prefix.out" 2>"$tuf_cancel_prefix.err" &
tuf_cancel_pid=$!
holder_pid=$tuf_cancel_pid
waited=0
until [ -e "$tuf_cancel_prefix.slept-once" ]; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
[ -e "$tuf_cancel_prefix.slept-once" ]
kill -TERM -- "-$tuf_cancel_pid"
set +e
wait "$tuf_cancel_pid"
tuf_cancel_rc=$?
set -e
holder_pid=
wait_prefix=
[ "$tuf_cancel_rc" -eq 143 ]
tuf_cancel_stamp=$(sed -n 's/^sweep \([0-9TZ]*\) .*/\1/p' "$tuf_cancel_prefix.out")
tuf_cancel_sleep_log=$state/logs/$tuf_cancel_stamp-tuf-sleep.log
waited=0
until grep -q '^tuf=DOWN' "$tuf_cancel_sleep_log" 2>/dev/null; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
grep -q '^tuf=DOWN' "$tuf_cancel_sleep_log"
[ "$(cat "$wake_lab_calls")" = "$(printf 'status tuf\nsleep tuf\nsleep tuf')" ]


# ...and one cancelled while the lane is still DIALLING tuf -- inside its reachability probe --
# owes the box its sleep just the same: the box was up at its status check, and a probe cut short
# says nothing to the contrary.
tuf_cancel_prefix=$tmp/tuf-cancel-probe
wait_prefix=$tuf_cancel_prefix
: >"$wake_lab_calls"
: >"$ssh_calls"
SWEEP_TEST_OWN_GROUP=1 SWEEP_TEST_WAIT_PREFIX=$tuf_cancel_prefix SWEEP_TEST_SSH_MODE=hang-probe \
  SWEEP_TEST_TUF_STATUS=up run_sweep_args --only hip --target tuf-cancel-probe \
  >"$tuf_cancel_prefix.out" 2>"$tuf_cancel_prefix.err" &
tuf_cancel_pid=$!
holder_pid=$tuf_cancel_pid
waited=0
until [ -e "$tuf_cancel_prefix.probing" ] && grep -q '^status tuf$' "$wake_lab_calls"; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
[ -e "$tuf_cancel_prefix.probing" ]
# The tuf lane's own probe, not only minix's: its status check comes first, so wait for a probe
# issued after it -- two lanes probing means both are inside the probe.
waited=0
until [ "$(grep -c 'kernel/random/boot_id' "$ssh_calls")" -ge 2 ]; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
[ "$(grep -c 'kernel/random/boot_id' "$ssh_calls")" -ge 2 ]
kill -TERM -- "-$tuf_cancel_pid"
set +e
wait "$tuf_cancel_pid"
tuf_cancel_rc=$?
set -e
holder_pid=
wait_prefix=
[ "$tuf_cancel_rc" -eq 143 ]
tuf_cancel_stamp=$(sed -n 's/^sweep \([0-9TZ]*\) .*/\1/p' "$tuf_cancel_prefix.out")
tuf_cancel_sleep_log=$state/logs/$tuf_cancel_stamp-tuf-sleep.log
waited=0
until grep -q '^tuf=DOWN' "$tuf_cancel_sleep_log" 2>/dev/null; do
  [ "$waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  waited=$((waited + 1))
done
grep -q '^tuf=DOWN' "$tuf_cancel_sleep_log"
[ "$(cat "$wake_lab_calls")" = "$(printf 'status tuf\nsleep tuf')" ]

# The guard itself: the far-side supervisor's `--hold`, run here against fake inhibitors. The
# program is the sweep's own, from the helper the sweep sources (gh-ocannl-1380), asserted to be
# the one that defines the guard.
supervisor=$tmp/supervisor.pl
(. "$(cd "$(dirname "$sweep")" && pwd)/sweep-supervisor.sh" && printf '%s' "$capped_perl") >"$supervisor"
grep -q 'sub hold_sleep' "$supervisor"
guard_bin=$tmp/guard-bin
mkdir -p "$guard_bin" "$tmp/guard-empty"
cat >"$guard_bin/systemd-inhibit" <<EOF
#!/bin/sh
printf '%s\n' "\$*" >"$tmp/inhibit.args"
echo "\$\$" >"$tmp/inhibit.pid"
while [ "\$1" != -- ]; do shift; done
shift
exec "\$@"
EOF
chmod +x "$guard_bin/systemd-inhibit"
# Held: the inhibitor is taken before the unit starts and is alive while it runs (the unit checks),
# with the logind fields the lab reads; the unit's own exit status is the supervisor's; and the
# inhibitor ends with the unit's tree, not after some timeout.
set +e
guard_held=$(PATH=$guard_bin:$PATH perl "$supervisor" --hold 'ocannl sweep S tuf/hip suite' 30 \
  sh -c "kill -0 \$(cat '$tmp/inhibit.pid') && echo inhibitor-alive-during-unit; exit 7" 2>&1)
guard_held_rc=$?
set -e
[ "$guard_held_rc" -eq 7 ]
grep -q '^inhibitor-alive-during-unit$' <<<"$guard_held"
grep -q '^sweep-hold: sleep:idle block inhibitor held for: ocannl sweep S tuf/hip suite$' <<<"$guard_held"
[ "$(cat "$tmp/inhibit.args")" = \
  '--what=sleep:idle --mode=block --who=ocannl-sweep --why=ocannl sweep S tuf/hip suite -- sh -c echo HELD; exec cat >/dev/null' ]
guard_waited=0
while pid_alive "$(cat "$tmp/inhibit.pid")"; do
  [ "$guard_waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  guard_waited=$((guard_waited + 1))
done
if pid_alive "$(cat "$tmp/inhibit.pid")"; then
  printf 'sweep_harness: the sleep inhibitor outlived its unit\n' >&2
  exit 1
fi
# Refused (the polkit grant missing): loud, and the unit still runs with its own status.
cat >"$guard_bin/systemd-inhibit" <<'EOF'
#!/bin/sh
echo 'Failed to inhibit: Access denied' >&2
exit 1
EOF
set +e
guard_refused=$(PATH=$guard_bin:$PATH perl "$supervisor" --hold why 30 sh -c 'echo unit-ran; exit 3' 2>&1)
guard_refused_rc=$?
set -e
[ "$guard_refused_rc" -eq 3 ]
grep -q '^unit-ran$' <<<"$guard_refused"
grep -q '^sweep-hold: WARNING: running WITHOUT a sleep guard, .* -- .*/systemd-inhibit refused: Failed to inhibit: Access denied$' \
  <<<"$guard_refused"
# No systemd-inhibit at all: the same, said differently. A PATH holding nothing, so a host that has
# one (a Linux CI runner) cannot answer for the fixture.
set +e
guard_absent=$(PATH=$tmp/guard-empty "$(command -v perl)" "$supervisor" --hold why 30 \
  /bin/sh -c 'echo unit-ran; exit 4' 2>&1)
guard_absent_rc=$?
set -e
[ "$guard_absent_rc" -eq 4 ]
grep -q '^sweep-hold: WARNING: running WITHOUT a sleep guard, .* -- no systemd-inhibit on PATH$' \
  <<<"$guard_absent"
# An inhibitor that never answers (logind or D-Bus wedged) is given up on after the wait, and KILLED
# by the pid its double-forked helper reported: guarded legs must not accumulate stalled helpers.
cat >"$guard_bin/systemd-inhibit" <<EOF
#!/bin/sh
echo "\$\$" >"$tmp/inhibit.pid"
exec sleep 600
EOF
rm -f "$tmp/inhibit.pid"
set +e
guard_stalled=$(OCANNL_TOOL_SWEEP_HOLD_WAIT=1 PATH=$guard_bin:$PATH perl "$supervisor" --hold why 30   sh -c 'echo unit-ran; exit 6' 2>&1)
guard_stalled_rc=$?
set -e
[ "$guard_stalled_rc" -eq 6 ]
grep -q '^unit-ran$' <<<"$guard_stalled"
grep -q '^sweep-hold: WARNING: running WITHOUT a sleep guard, .* -- .*/systemd-inhibit refused: no answer after 1s$'   <<<"$guard_stalled"
[ -s "$tmp/inhibit.pid" ]
guard_waited=0
while pid_alive "$(cat "$tmp/inhibit.pid")"; do
  [ "$guard_waited" -lt "$wait_ticks" ] || break
  sleep 0.05
  guard_waited=$((guard_waited + 1))
done
if pid_alive "$(cat "$tmp/inhibit.pid")"; then
  printf 'sweep_harness: a stalled inhibitor helper outlived its give-up
' >&2
  exit 1
fi
# And without `--hold` -- every local unit, every WSL leg -- nothing is asked for at all, with an
# inhibitor right there on PATH.
rm -f "$tmp/inhibit.args"
cat >"$guard_bin/systemd-inhibit" <<EOF
#!/bin/sh
printf '%s\n' "\$*" >"$tmp/inhibit.args"
exit 1
EOF
set +e
guard_none=$(PATH=$guard_bin:$PATH perl "$supervisor" 30 sh -c 'exit 5' 2>&1)
guard_none_rc=$?
set -e
[ "$guard_none_rc" -eq 5 ]
[ -z "$guard_none" ]
[ ! -e "$tmp/inhibit.args" ]

# Cancelling a sweep stops EVERY lane: here the local lane's unit is held in its
# test leg and the rog-nv lane's in its preparation ssh, both under supervisors.
# TERM to the sweep's pid must be relayed through each lane to its supervisor,
# and a TERM to the process group reaches them directly; either way the sweep
# returns only after every unit process is gone, which the pids and the lock
# (taken again by the follow-up run) witness.
cancel_sweep() { # pid|group
  local how=$1 prefix=$tmp/cancel-$1 pid rc
  wait_prefix=$prefix
  SWEEP_TEST_OWN_GROUP=1 SWEEP_TEST_WAIT_PREFIX=$prefix SWEEP_TEST_SSH_MODE=hang \
    run_sweep_args --only cc --only cuda --target cancel-probe \
    >"$prefix.out" 2>"$prefix.err" &
  pid=$!
  holder_pid=$pid
  waited=0
  until [ -e "$prefix.ready" ] && [ -e "$prefix.ssh-running" ]; do
    [ "$waited" -lt "$wait_ticks" ] || break
    sleep 0.05
    waited=$((waited + 1))
  done
  # One per statement, per the rule at the top: this is the assertion that the loop above ended
  # because both files appeared rather than because it ran out of ticks, and as an `&&` list a
  # missing `.ready` -- the left operand -- was exempt from errexit, so a sweep that never got
  # ready was cancelled anyway and whatever the cancel then observed was read as the real thing.
  [ -e "$prefix.ready" ]
  [ -e "$prefix.ssh-running" ]
  local live_stamp
  live_stamp=$(sed -n 's/^sweep \([0-9TZ]*\) .*/\1/p' "$prefix.out")
  perl -MJSON::PP -e '
    local $/; my $v = decode_json(<>);
    die "premature end" if defined $v->{exit_kind};
    for my $l (@{$v->{lanes}}) {
      die "lane not running" unless $l->{state} eq "running";
      die "unit not running" unless $l->{units}[0]{state} eq "running" && $l->{units}[0]{started_at};
    }
  ' "$state/runs/$live_stamp.json"
  case $how in
    pid) kill -TERM "$pid" ;;
    group) kill -TERM -- "-$pid" ;;
  esac
  rc=0
  wait "$pid" || rc=$?
  holder_pid=
  wait_prefix=
  if [ "$rc" -ne 143 ]; then
    printf 'sweep_harness: sweep cancelled by %s TERM exited %s\n' "$how" "$rc" >&2
    cat "$prefix.out" "$prefix.err" >&2
    return 1
  fi
  # Nothing of its process group outlives the cancelled sweep (gh-ocannl-1039): it waited for every
  # lane, and each lane for its supervisor.
  if group_alive "$pid"; then
    printf 'sweep_harness: the sweep cancelled by %s TERM exited before its process group did\n' "$how" >&2
    ps -A -o pid=,pgid=,stat=,command= | awk -v g="$pid" '$2 == g' >&2 || true
    return 1
  fi
  while IFS= read -r pid; do
    if pid_alive "$pid"; then
      printf 'sweep_harness: unit process %s outlived the cancelled sweep\n' "$pid" >&2
      ps -o pid=,ppid=,pgid=,stat=,etime=,command= -p "$pid" >&2 || true
      return 1
    fi
  done < <(cat "$prefix.opam-pids" "$prefix.ssh-pids")
  [ ! -e "$prefix.busy" ]
  # A cancelled run ended, so it owes a record too: the rows its lanes wrote
  # before the signal are real, and the exit kind says why the rest are missing.
  # Located through the sweep's OWN `run:` line, not by scanning the log
  # directory: a cancelled run ends before the summary block, so that locator is
  # the only thing standing between an operator and its record.
  cancel_record=$(sed -n 's/^run:  *//p' "$prefix.out")
  [ -f "$cancel_record" ]
  [ "$(awk -F '\t' '$1 == "run" { print $8 }' "$cancel_record")" = cancelled ]
  perl -MJSON::PP -e 'local $/; die "cancelled manifest" unless decode_json(<>)->{exit_kind} eq "cancelled"' \
    "$(manifest_for_record "$cancel_record")"
}
# Called directly, not captured: errexit does not reach inside a command
# substitution, and the assertions are in the function.
cancel_sweep pid
cancel_sweep group
after_cancel=$(run_sweep_args --target cancel-probe)
grep -q '^  m4-max/cc: incremental-pass ' <<<"$after_cancel"

# A pruner beside the worktree add (gh-ocannl-1532): another session's fetch in the same clone
# starts git's auto maintenance, whose `worktree prune` deletes the entry an add has just created
# and not yet locked, and the add dies on git's own message. The shim fails the first add exactly
# so, on a worktree the preparation must create; the unit still pins and passes.
prune_shim=$tmp/prune-shim
mkdir -p "$prune_shim"
real_git=$(command -v git)
cat >"$prune_shim/git" <<EOF
#!/bin/sh
case " \$* " in
  *" worktree add "*)
    if [ ! -e "$prune_shim/raced" ]; then
      : >"$prune_shim/raced"
      echo "fatal: could not open '.git/worktrees/sweep/locked' for writing: No such file or directory" >&2
      exit 128
    fi
    ;;
esac
exec "$real_git" "\$@"
EOF
chmod +x "$prune_shim/git"
rm -rf "$tmp/home/ocannl-staging-worktrees/sweep"
prune_raced=$(PATH=$prune_shim:$PATH run_sweep_args --target cancel-probe)
[ -e "$prune_shim/raced" ]
grep -q '^  m4-max/cc: incremental-pass ' <<<"$prune_raced"

# Credentials never reach a local unit's dune (gh-ocannl-1280): the forced clean and the suite run
# from the unit's own shell text, which scrubs the deny-list of tools/credential-env.sh inside
# `opam exec`. The sweep is handed a fake GH_TOKEN and FOO_API_KEY beside a plain variable; the
# remote legs -- where the switch sets them too, and which also run the serial rerun, the
# completion pass and the RTC context -- are in sweep_remote_fixture.sh.
local_credentials=$(GH_TOKEN=fixture-not-a-token FOO_API_KEY=fixture-not-a-key \
  SWEEP_TEST_CREDENTIAL_PLAIN=kept SWEEP_TEST_CREDENTIALS=$tmp/local-credentials \
  run_sweep_args --force --target credential-probe)
grep -q '^  m4-max/cc: pass ' <<<"$local_credentials"
credential_free "$tmp/local-credentials" 2
grep -q '^exec -- dune clean	' "$tmp/local-credentials"

# The per-lane box check (gh-ocannl-1062). Every case above swept a ref without
# benchmarks/check-box.sh, and its lane said so. Here the fixture repository gains a stand-in that
# records its arguments and answers SWEEP_TEST_BOX_CHECK_RC: on a two-unit lane it runs ONCE, its
# GAP is the box's line, relayed with the GAP item, and both units keep the rows the suite gave.
grep -q '^  m4-max: box check: not at ' <<<"$incremental"
cat >"$main/benchmarks/check-box.sh" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$SWEEP_TEST_BOX_CHECK_CALLS"
echo 'check-box: venv: ok -- the venv'
echo 'check-box: fixture lenet: GAP -- absent from the store'
echo '  repair: copy it in'
echo 'check-box: m4-max: GAP (1 of 2 items)'
exit "${SWEEP_TEST_BOX_CHECK_RC:-1}"
EOF
git -C "$main" add benchmarks/check-box.sh
git -C "$main" commit -qm 'stand-in box check'
git -C "$main" push -q origin master
box_gap=$(SWEEP_TEST_BOX_CHECK_CALLS=$tmp/box-check.calls run_sweep_args --only cc --only metal)
[ "$(grep -c 'box check' <<<"$box_gap")" -eq 1 ]
grep -q "^  m4-max: box check: ENVIRONMENT GAP (not a test failure) -- $state/logs/[^ ]*-m4-max-box-check.log\$" \
  <<<"$box_gap"
grep -qx '    check-box: fixture lenet: GAP -- absent from the store' <<<"$box_gap"
[ "$(grep -c '^    check-box: ' <<<"$box_gap")" -eq 1 ]
grep -q '^  m4-max/cc: incremental-pass ' <<<"$box_gap"
grep -q '^  m4-max/metal: incremental-pass ' <<<"$box_gap"
[ "$(wc -l <"$tmp/box-check.calls")" -eq 1 ]
[ "$(cat "$tmp/box-check.calls")" = "--box m4-max --box-only --fixture-dir $main/benchmarks/fixtures" ]
box_ready=$(SWEEP_TEST_BOX_CHECK_CALLS=$tmp/box-check.calls SWEEP_TEST_BOX_CHECK_RC=0 run_sweep)
grep -q '^  m4-max: box check: ready -- ' <<<"$box_ready"
box_broken=$(SWEEP_TEST_BOX_CHECK_CALLS=$tmp/box-check.calls SWEEP_TEST_BOX_CHECK_RC=2 run_sweep)
grep -q '^  m4-max: box check: could not run (exit 2) -- ' <<<"$box_broken"
git -C "$main" rm -q benchmarks/check-box.sh
git -C "$main" commit -qm 'drop the stand-in box check'
git -C "$main" push -q origin master

. "$(dirname "$0")/sweep_remote_fixture.sh"

# A historical target may declare fewer boxes than today's execution map. The
# extra local unit still proves backend facts, but cannot be counted as a member
# of that target's environment matrix.
printf '# measurement-boxes: minix rog-nv\n' >"$main/benchmarks/fixtures/DIGESTS.txt"
git -C "$main" add benchmarks/fixtures/DIGESTS.txt
git -C "$main" commit -qm 'historical two-box matrix'
git -C "$main" push -q origin master
historical_matrix=$(run_sweep --force)
historical_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$historical_matrix" | tail -1)
grep -q '^completed boxes: <none>$' "$historical_report"
grep -q '^missing boxes: minix, rog-nv$' "$historical_report"
grep -q '^environment status: insufficient (0 of 2 declared boxes completed; need at least 2 unless the matrix is complete)$' \
  "$historical_report"
grep -q '^environment result: NOT AGGREGATED$' "$historical_report"

# A declared Mac peer box (m4-pro on an m4-max sweep, and reciprocally m4-max on
# an m4-pro sweep; gh-ocannl-1832) is accepted without a remote sweep unit, named
# as unswept in the skip-coverage report, and excluded from the required sweep
# box count so the report never claims coverage over an excluded box.
printf '# measurement-boxes: m4-max m4-pro minix rog-nv\n' \
  >"$main/benchmarks/fixtures/DIGESTS.txt"
git -C "$main" add benchmarks/fixtures/DIGESTS.txt
git -C "$main" commit -qm 'add unswept declared box m4-pro'
git -C "$main" push -q origin master
unswept_matrix=$(run_sweep --force)
unswept_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$unswept_matrix" | tail -1)
grep -q '^completed boxes: m4-max$' "$unswept_report"
grep -q '^missing boxes: minix, rog-nv$' "$unswept_report"
grep -q '^unswept declared boxes (excluded from required matrix): m4-pro$' "$unswept_report"
grep -q '^environment status: insufficient (1 of 3 required sweep boxes completed; need at least 2 unless the matrix is complete)$' \
  "$unswept_report"

# Reciprocal: running locally on m4-pro exempts its Mac peer m4-max and reports
# m4-max as unswept.
unswept_pro=$(SWEEP_TEST_LOCAL_BOX=m4-pro run_sweep --force)
unswept_pro_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$unswept_pro" | tail -1)
grep -q '^completed boxes: m4-pro$' "$unswept_pro_report"
grep -q '^missing boxes: minix, rog-nv$' "$unswept_pro_report"
grep -q '^unswept declared boxes (excluded from required matrix): m4-max$' "$unswept_pro_report"
grep -q '^environment status: insufficient (1 of 3 required sweep boxes completed; need at least 2 unless the matrix is complete)$' \
  "$unswept_pro_report"

# Negative control for Mac-peer scoping: an unrecognized local box exempts
# neither Mac, so m4-max is still refused as having no sweep unit.
set +e
unswept_bogus=$(SWEEP_TEST_LOCAL_BOX=bogus run_sweep 2>&1)
unswept_bogus_rc=$?
set -e
[ "$unswept_bogus_rc" -eq 2 ]
grep -q "^sweep: declared measurement box 'm4-max' has no sweep unit$" <<<"$unswept_bogus"

# Complete-matrix wording with --unswept-box: aggregate-skips reports the
# excluded box and scopes its complete/FAIL/PASS wording to required sweep boxes.
records_of "$verdict_probe" "$tmp/unswept-cc.log" cc
set +e
unswept_complete_fail=$("$aggregate" --known cc --known metal \
  --known-box m4-max --unswept-box m4-pro \
  --run cc m4-max "$tmp/unswept-cc.log" 2>&1)
unswept_complete_fail_rc=$?
set -e
[ "$unswept_complete_fail_rc" -eq 1 ]
grep -q '^unswept declared boxes (excluded from required matrix): m4-pro$' <<<"$unswept_complete_fail"
grep -q '^environment status: complete (1 of 1 required sweep boxes completed)$' <<<"$unswept_complete_fail"
grep -q '^environment result: FAIL -- 1 claim(s) skipped on every required sweep box$' <<<"$unswept_complete_fail"
grep -q '^FAIL: skipped on every required sweep box: verdict_skip_probe.exe: common environment-gated claim$' \
  <<<"$unswept_complete_fail"
records_of "$verdict_probe" "$tmp/unswept-cc.log" cc execute-environment
unswept_complete_pass=$("$aggregate" --known cc --known metal \
  --known-box m4-max --unswept-box m4-pro \
  --run cc m4-max "$tmp/unswept-cc.log")
grep -q '^unswept declared boxes (excluded from required matrix): m4-pro$' <<<"$unswept_complete_pass"
grep -q '^environment result: PASS -- no claim was skipped on every required sweep box$' <<<"$unswept_complete_pass"
set +e
unswept_overlap=$("$aggregate" --known cc --known-box m4-max --unswept-box m4-max \
  --run cc m4-max "$tmp/unswept-cc.log" 2>&1)
unswept_overlap_rc=$?
set -e
[ "$unswept_overlap_rc" -eq 2 ]
grep -q "cannot be both known and unswept" <<<"$unswept_overlap"

# End-to-end box-skip streak through sweep.sh (gh-ocannl-2424): on a single-box
# declared matrix, two consecutive forced local sweeps whose environment claim
# skips on m4-max produce a complete-matrix FAIL each time; run 1 stays CLEAR
# and run 2 alerts on the planted 2-sweep streak (SWEEP_TEST_STREAK_MIN=2) while
# sweep.sh still exits 0.
printf '# measurement-boxes: m4-max\n' >"$main/benchmarks/fixtures/DIGESTS.txt"
git -C "$main" add benchmarks/fixtures/DIGESTS.txt
git -C "$main" commit -qm 'single-box matrix for skip streak'
git -C "$main" push -q origin master
box_streak_state=$tmp/box-streak-state
run_box_streak_sweep() {
  local saved_state=$state
  state=$box_streak_state
  SWEEP_TEST_STREAK_MIN=2 run_sweep_args --force --only cc --only metal "$@"
  local rc=$?
  state=$saved_state
  return "$rc"
}
box_s1=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  run_box_streak_sweep)
grep -q '^coverage streaks: CLEAR -- no streak reached 2 consecutive sweeps -- ' <<<"$box_s1"
absent '^  STREAK:' <<<"$box_s1"
box_s2=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  run_box_streak_sweep 2>&1)
grep -q '^coverage streaks: ALERT -- 1 streak(s) reached 2 consecutive sweeps -- ' <<<"$box_s2"
grep -qxF '  STREAK: skipped on every box (2 consecutive sweeps): fixture.exe: environment-gated claim' \
  <<<"$box_s2"
# A weekday incremental run does not write a skip-coverage report, so it must
# not re-alert on the earlier forced skip-coverage streak.
run_box_streak_inc() {
  local saved_state=$state
  state=$box_streak_state
  SWEEP_TEST_STREAK_MIN=2 run_sweep_args --only cc
  local rc=$?
  state=$saved_state
  return "$rc"
}
box_s3=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_box_streak_inc)
grep -q '^coverage streaks: CLEAR -- no streak reached 2 consecutive sweeps -- ' <<<"$box_s3"
absent '^  STREAK:' <<<"$box_s3"

# Negative control for the one-list contract: changing only the declaration to
# add a box with no execution unit makes the sweep refuse before claiming any
# matrix result. A second hard-coded box census in sweep.sh would stay green.
printf '# measurement-boxes: m4-max minix rog-nv spare\n' \
  >"$main/benchmarks/fixtures/DIGESTS.txt"
git -C "$main" add benchmarks/fixtures/DIGESTS.txt
git -C "$main" commit -qm 'add unscheduled declared box'
git -C "$main" push -q origin master
records_before=$(ls "$state"/logs/*-run.tsv | wc -l)
set +e
matrix_error=$(run_sweep 2>&1)
matrix_error_rc=$?
set -e
[ "$matrix_error_rc" -eq 2 ]
grep -q "^sweep: declared measurement box 'spare' has no sweep unit$" <<<"$matrix_error"
# A startup refusal swept nothing and writes NO record: that absence is the
# signal, and it is what distinguishes this exit 2 from a lane-stopped one.
[ "$(ls "$state"/logs/*-run.tsv | wc -l)" -eq "$records_before" ]

printf 'sweep execution accounting, RTC context, dxg window evidence, fingerprinting, run record and skip aggregation: PASS\n'
