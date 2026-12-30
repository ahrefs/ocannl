#!/usr/bin/env bash
# Integration coverage for tools/sweep.sh's execution-accounting contract. The
# fake opam keeps the test small; real git/worktree operations exercise the
# history migration and the reused-worktree path that made cached GPU passes
# ambiguous in the first place.
#
# Run `dune build @test/operations/runtest-sweep_harness`, which runs every group of cases, or
#   bash test/operations/sweep_harness.sh --only '^cancel$'    # the groups whose name matches
#   bash test/operations/sweep_harness.sh --list-legs          # the groups there are
# over the sources as they are; an --only that matches no group is refused (exit 2), and a run of
# some groups ends with `FILTERED RUN, not a full pass`. --keep leaves the fixture and its logs
# behind and names where. Options come first. After them, all or none
# of SWEEP AGGREGATE VERDICT [METAL HIP NVRTC]: VERDICT is a built verdict_skip_probe.exe beside
# sweep_policy_inventory.sexp, looked for in _build by default, and the last three are the rendered
# compiler options, which sweep_harness_driver.ml passes and for which texts of the same shape stand
# in by default.
#
# A group is one `if harness_leg` gate (scripts/harness-support.sh), its body left unindented. It
# may read what precedes the first gate and nothing another group made, so that it passes alone:
#   tools/harness-legs-alone.sh test/operations/sweep_harness.sh
#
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
# The aggregators' own contracts are sweep_aggregators.sh's, the remote command path
# sweep_remote.sh's (gh-ocannl-2994); the three share sweep_harness_common.sh.
set -Eeuo pipefail
. "$(dirname "$0")/sweep_harness_common.sh"
harness_options=()
while [ $# -gt 0 ]; do
  case $1 in
    --only) harness_options+=("${@:1:2}"); shift "$(($# > 1 ? 2 : 1))" ;;
    -*) harness_options+=("$1"); shift ;;
    *) break ;;
  esac
done
harness_args ${harness_options[@]+"${harness_options[@]}"}
here=$(cd "$(dirname "$0")" && pwd)
if [ $# -eq 0 ]; then
  built=$here
  [ -e "$built/verdict_skip_probe.exe" ] || built=$here/../../_build/default/test/operations
  set -- "$here/../../tools/sweep.sh" "$here/../../tools/aggregate-skips.sh" "$built/verdict_skip_probe.exe"
fi
if [ $# -eq 3 ]; then
  set -- "$@" 'stand-in-metal a=1 b=2' 'stand-in-hip a=1' 'stand-in-nvrtc sentinel a=1'
fi
[ $# -eq 6 ] ||
  { echo "${0##*/}: expected SWEEP AGGREGATE VERDICT [METAL HIP NVRTC] after the options, or none of them" >&2; exit 2; }
policy_inventory=$(dirname "$3")/sweep_policy_inventory.sexp
for built in "$3" "$policy_inventory"; do
  [ -e "$built" ] ||
    { echo "${0##*/}: no $built: run dune build test/operations/${built##*/}" >&2; exit 2; }
done
. "$(dirname "$0")/sweep_harness_fixture.sh"
. "$(cd "$(dirname "$sweep")" && pwd)/box-jobs.sh"
. "$(cd "$(dirname "$sweep")" && pwd)/kernel-window.sh"

# The sweep checks out linked worktrees under a different HOME from the harness
# that checks their status. Share the LF policy through the fixture repository.
git -C "$main" config core.autocrlf false
git -C "$main" config core.eol lf
# The fakes' records, there before the first sweep.
: >"$calls"
: >"$ssh_calls"
: >"$wake_lab_calls"
: >"$fleet_calls"

# What more than one group reads.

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

# A red whose diff header proves which golden failed.
state_failure='File "test/dune", lines 1-4, characters 0-0:
1 | (rule
2 |  (alias runtest-state-probe)
......
FAILED: fixture state failure.
diff --git a/_build/default/test/unit.cc_expected.ml b/_build/default/test/unit.actual'

# What two completed units with cc_unit_log and metal_unit_log aggregate to.
coverage_findings='  result: POTENTIAL -- 1 claim(s) skipped on every completed backend; absent backends remain unknown
  POTENTIAL: skipped on every completed backend: fixture.exe: common unevaluated claim'

streak_ref() {
  local parent
  parent=$(git -C "$main" rev-parse origin/master)
  git -C "$main" commit-tree "${parent}^{tree}" -p "$parent" -m "sweep fixture $1"
}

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

# A runtime-refusal red: a stanza refused at hip_init and four more red sites (`serial-rerun`).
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

# The same with two inline sites and no stanza.
two_inline_failure='Fatal error: exception hip_init:
HIP_ERROR_INVALID_DEVICE
File "test/inline_one.ml", line 1, characters 0-0:
Error: first inline expectation differs
diff --git a/test/inline_one.ml b/_build/default/test/inline_one.ml.corrected
File "test/inline_two.ml", line 1, characters 0-0:
Error: second inline expectation differs
diff --git a/test/inline_two.ml b/_build/default/test/inline_two.ml.corrected'

# ROCr's abort after a refused SDMA queue, as one log line (ENVIRONMENT_ASSERTIONS in environment-refusals.sh).
native_abort_fixture='schedule_conv_gemm.exe: ./runtime/hsa-runtime/core/runtime/amd_gpu_agent.cpp:2003: virtual void rocr::AMD::GpuAgent::ReleaseQueueMainScratch(rocr::AMD::ScratchInfo&): Assertion `scratch.main_queue_base'"'"' failed.'

# Whether a `$0`-renamed process reads back as `dune` in ps, as the per-test cap's watcher needs.
hang_probe=$(perl -e '$0 = "dune"; print qx{ps -o comm= -p $$}' 2>/dev/null)
hang_unread='ps does not read a renamed process as dune here'
hang_pid=$tmp/hung-test.pid
probe_calls=$tmp/probe.calls

# The lab's endpoint map: two rows as they are, and a map whose rog row spells its boots anew.
lab_map_row_minix='minix minix-amd-linux minix-amd-win minix-amd-wsl minix-lan'
lab_map_row_tuf='tuf tuf-amd-linux tuf-amd-win tuf-amd-wsl'
lab_map_renamed=$(printf '%s\n' 'rog rog-rtx-linux rog-rtx-win rog-rtx-wsl rog-lan' \
  "$lab_map_row_minix" "$lab_map_row_tuf")

# Kernel log lines of a WSL boot, as the two boxes recorded them (`dxg-window`).
dxg_benign='Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_is_feature_enabled: Ioctl failed: -22
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -22
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -2
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -11
Sep 15 09:00:01 box kernel: misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -1'
dxg_burst='Sep 15 09:05:00 box kernel: misc dxg: dxgk: dxgvmb_send_sync_msg: vmbus_sendpacket failed: fffffff5
Sep 15 09:05:00 box kernel: misc dxg: dxgk: create_existing_sysmem: failed set existing pages: fffffff5
Sep 15 09:05:00 box kernel: misc dxg: dxgk: dxgkio_create_allocation: Ioctl failed: -11'

# And of a native one with no refusal (`native-window`).
native_quiet='Sep 23 10:54:54 minix-amd-linux kernel: nvme nvme0: 16/0/0 default/read/poll queues
Sep 23 10:54:54 minix-amd-linux kernel: amdgpu 0000:c5:00.0: ring sdma0 uses VM inv eng 12 on hub 0
Sep 23 21:23:55 minix-amd-linux kernel: workqueue: inode_switch_wbs_work_fn hogged CPU for >10000us 4 times, consider switching to WQ_UNBOUND
Sep 22 22:48:59 rog-nv-linux kernel: r8169 0000:82:00.0 eth0: RTL8125B, 48:21:0b:7c:5a:14, XID 641, IRQ 188
Sep 22 17:28:01 rog-nv-linux kernel: NVRM: VM: invalid mmap context'

if harness_leg 'error-report'; then
# A command that fails with its stderr sent to a file is still reported on the harness's own stderr
# (gh-ocannl-3189): a nested sweep that refuses, in a harness of its own over the same parts.
set +e
error_report=$("$BASH" -c '
  . "$(dirname "$0")/sweep_harness_common.sh"
  . "$(dirname "$0")/sweep_harness_fixture.sh"
  run_sweep_backend cudaa 2>"$7"' "$here/error_report.sh" "$@" "$tmp/refusal" 2>&1 >/dev/null)
error_report_rc=$?
set -e
[ "$error_report_rc" -eq 2 ]
grep -q "^sweep: unknown backend 'cudaa'" "$tmp/refusal"
grep -q '^error_report: line [0-9]* failed (exit 2, in sweep_harness_fixture.sh): ' <<<"$error_report"
fi

if harness_leg 'manifest-writer'; then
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
fi

if harness_leg 'execution'; then
incremental=$(run_sweep)
forced=$(run_sweep --force)
slow_forced=$(run_sweep --slow --force)

# Pin the shared budget at the actual sweep launch, including the cap without --slow.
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
# A single-backend forced run cannot aggregate, and its summary says so through
# the same channel rather than staying silent about the report it wrote.
grep -q '^  result: NOT AGGREGATED$' <<<"$forced"
# The swept ref has no benchmarks/check-box.sh, and the lane says so (`box-check` has the others).
grep -q '^  m4-max: box check: not at ' <<<"$incremental"
# Nor tools/switch-floors.pl (`switch-check` has the others).
grep -q '^  m4-max: switch check: not at ' <<<"$incremental"
fi

if harness_leg 'unit-variants'; then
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
# exactly, shares it (its alias is one cc's weekly @slow builds); each other variant gets its own,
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
  wt_dir=$wt_root/${wt_case#*:}
  wt_status=$(git -C "$wt_dir" status --porcelain)
  if [ -n "$wt_status" ]; then
    printf 'dirty worktree for %s after sweep:\n' "$wt_case" >&2
    replayed <<<"$wt_status" >&2
    git -C "$wt_dir" ls-files --eol -- test/operations/dune >&2
    git -C "$wt_dir" diff --stat >&2
    false
  fi
done
fi

if harness_leg 'unit-state'; then
# Per-unit state distinguishes a standing red from two transitions that need an
# operator's attention: red after green, and red after the failing golden was
# edited. It also compares against the previous FAILURE across an intervening
# green, so a moving fingerprint is reported as nondeterminism rather than
# hidden by yesterday's verdict. Every absent assertion is a negative control:
# a sweep that shouts on the standing-red cases defeats the signal this state
# exists to add.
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
fi

if harness_leg 'bisect'; then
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

# A host toolchain replaced during the unit (sweep 20261215T094426Z: Xcode 27.3 landing under the cc
# suite): the two readings differ, so the red -- a CPU unit's too -- gets its serial rerun and is
# called neither a regression nor bisected, whether the rerun clears it or not. Nor does it move the
# cursor: the next red under ONE toolchain still has the green as its predecessor and its bisect
# range. That last red also prints a reading of its own, which is the suite's text and not the
# sweep's. A green across a replacement says nothing. Its own target scope, as above.
toolchain_green=$(SWEEP_TEST_CC_REPLACED=$tmp/cc-replaced-green run_sweep_args --target toolchain-probe)
grep -q 'm4-max/cc: incremental-pass' <<<"$toolchain_green"
absent 'HOST TOOLCHAIN CHANGED' <<<"$toolchain_green"
toolchain_good=$(git -C "$main" rev-parse HEAD)
printf 'after the toolchain green\n' >"$main/test/bisect_range.txt"
git -C "$main" add test/bisect_range.txt
git -C "$main" commit -qm 'a commit after the toolchain green'
git -C "$main" push -q origin master
toolchain_bad=$(git -C "$main" rev-parse HEAD)
: >"$calls"
toolchain_cleared=$(SWEEP_TEST_CC_REPLACED=$tmp/cc-replaced-cleared SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT=$state_failure run_sweep_args --target toolchain-probe)
grep -q '^  m4-max/cc: fail ' <<<"$toolchain_cleared"
grep -q '^  m4-max/cc: environment-red, 1 stanzas and 0 directory fallbacks rerun at -j 1' \
  <<<"$toolchain_cleared"
grep -qx '  m4-max/cc: serial rerun: all clean' <<<"$toolchain_cleared"
grep -q '^  m4-max/cc: HOST TOOLCHAIN CHANGED during the unit -- not judged as a regression, no bisect' \
  <<<"$toolchain_cleared"
grep -q '^    was: cc=.*(fixture cc 1\.0)' <<<"$toolchain_cleared"
grep -q '^    now: cc=.*(fixture cc 2\.0)' <<<"$toolchain_cleared"
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$toolchain_cleared"
absent 'bisect on ' <<<"$toolchain_cleared"
# Once: the suite, then the one failing stanza.
[ "$(cat "$calls")" = 'exec -- dune runtest toolchain-probe
exec -- dune build -j 1 @test/runtest-state-probe' ]
toolchain_still=$(SWEEP_TEST_CC_REPLACED=$tmp/cc-replaced-still SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT=$state_failure SWEEP_TEST_OPAM_SERIAL_RED='@test/runtest-state-probe' \
  run_sweep_args --target toolchain-probe)
grep -qx '  m4-max/cc: serial rerun: still red: @test/runtest-state-probe' <<<"$toolchain_still"
grep -q '^  m4-max/cc: HOST TOOLCHAIN CHANGED' <<<"$toolchain_still"
absent 'REGRESSION OR FIX DID NOT TAKE' <<<"$toolchain_still"
absent 'bisect on ' <<<"$toolchain_still"
toolchain_steady=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$state_failure
host-toolchain before: a line of the suite
host-toolchain after: another" run_sweep_args --target toolchain-probe)
absent 'HOST TOOLCHAIN CHANGED' <<<"$toolchain_steady"
absent 'serial rerun' <<<"$toolchain_steady"
grep -q 'm4-max/cc: REGRESSION OR FIX DID NOT TAKE -- previous verdict was incremental-pass' \
  <<<"$toolchain_steady"
grep -qxF "  m4-max/cc: bisect on m4-max: OCANNL_BACKEND=cc tools/test-run.sh bisect $toolchain_good $toolchain_bad @test/runtest-state-probe" \
  <<<"$toolchain_steady"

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
fi

if harness_leg 'coverage'; then
# Two complete forced units expose only the INTERSECTION of their skip sets.
# The three absent backends keep this a potential finding rather than a failure:
# one of them may have evaluated the common claim. A per-backend-only marker
# must not leak into the report merely because it occurred somewhere. A skip
# whose gate belongs to the environment occurs in both logs too. These two
# backends share one box, so they prove no cross-box fact and environment
# aggregation stays explicitly insufficient. (cc and metal: multidev_cc runs on
# minix, which this harness never reaches.)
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
# report file: the weekly sweep's notification quotes sweep output,
# and a zero-coverage claim that lives only behind the report path is one no
# human reads (gh-ocannl-792). Indented, so the `skip coverage:` pointer line
# stays the one line the path is extracted from -- which the extraction above
# already proved. Per-backend-only and environment-gated claims must not reach
# the summary either, for the same reason they stay out of the report.
[ "$(grep -E '^  (result|FAIL|POTENTIAL): ' <<<"$coverage")" = "$coverage_findings" ]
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
leaked=$'SKIPPED on fixture (vacuous): leaked-ambient claim\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfixture.exe\tleaked-ambient claim'
hostile=$(OCANNL_BACKEND=multidev_cc \
  SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  SWEEP_TEST_OPAM_OUT_MULTIDEV_CC=$leaked \
  run_sweep_args --force --only cc --only metal)
[ "$(grep -E '^  (result|FAIL|POTENTIAL): ' <<<"$hostile")" = "$coverage_findings" ]


# Hatched claims' bypass rates (gh-ocannl-996). A claim that executed and took
# its run-time hatch prints the row a check prints; its BYPASS and CHECKED
# records, written by the real Verdict through the replaying fixture, are what
# the sweep turns into a rate per unit. The two units here reach the same two
# claims: one is bypassed on both -- the run checked it nowhere, an UNVERIFIED
# finding -- the other checked on cc and bypassed on metal. A record kind the
# skip aggregator does not judge must not move the skip coverage either, which
# the unchanged POTENTIAL finding of the run above pins.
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
fi

if harness_leg 'streaks'; then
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

streak_state=$tmp/streak-state
mkdir -p "$tmp/streaks"
run_streak_sweep() {
  local saved_state=$state label=$1 ref rc
  shift
  ref=$(streak_ref "$label") || return
  state=$streak_state
  run_sweep_args --ref "$ref" "$@"
  rc=$?
  state=$saved_state
  return "$rc"
}
streak_r1=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_streak_sweep 1 --force --only cc --only metal)
grep -q '^coverage streaks: CLEAR -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r1"
absent '^  STREAK:' <<<"$streak_r1"
streak_r1_skip=$(sed -n 's/^skip coverage: .* -- //p' <<<"$streak_r1" | tail -1)
streak_r1_bypass=$(sed -n 's/^bypass rates: .* -- //p' <<<"$streak_r1" | tail -1)
[ -f "${streak_r1_skip%.txt}.tsv" ]
[ -f "${streak_r1_bypass%.txt}.tsv" ]
# What a later part of this sweep needs to complete it (gh-ocannl-3145).
grep -qxF "$(printf 'member\tbackend\tmetal\tcompleted')" "${streak_r1_skip%.txt}.tsv"
grep -qxF "$(printf 'member\tbackend\thip\tmissing')" "${streak_r1_skip%.txt}.tsv"
streak_r1_sha=$(sed -n 's/^sweep [^ ]*  ref=\([^ ]*\) .*/\1/p' <<<"$streak_r1")
for summary in "$streak_r1_skip" "$streak_r1_bypass"; do
  grep -qxF "$(printf 'commit\t%s' "$streak_r1_sha")" "${summary%.txt}.tsv"
done
streak_r2=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_streak_sweep 2 --force --only cc --only metal)
grep -q '^coverage streaks: CLEAR -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r2"
absent '^  STREAK:' <<<"$streak_r2"
streak_r3=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log$'\n'$hatch_bypass$'\n'$hatch_checked \
  SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log$'\n'$hatch_bypass$'\n'$hatch_bypassed_too \
  run_streak_sweep 3 --force --only cc --only metal 2>&1)
streak_r3_report=$(sed -n 's/^coverage streaks: .* -- //p' <<<"$streak_r3" | tail -1)
[ -f "$streak_r3_report" ]
grep -qxF "coverage streaks: ALERT -- 2 streak(s) reached 3 consecutive sweeps -- $streak_r3_report" \
  <<<"$streak_r3"
grep -qxF "sweep: coverage streaks ALERT -- $streak_r3_report" <<<"$streak_r3"
grep -qxF '  STREAK: unit at 100% bypass (3 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
  <<<"$streak_r3"
grep -qxF '  STREAK: UNVERIFIED bypassed claim (3 consecutive sweeps): fixture.exe: always-bypassed claim (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$streak_r3"
# A forced part at the same commit with no completed unit writes only skip
# coverage, so the earlier bypass streak is outside this part's verdict.
streak_r3_sha=$(sed -n 's/^sweep [^ ]*  ref=\([^ ]*\) .*/\1/p' <<<"$streak_r3")
streak_r3_skip_only=$(state=$streak_state SWEEP_TEST_OPAM_RC=142 SWEEP_TEST_OPAM_NO_RECORDS=1 \
  run_sweep_args --ref "$streak_r3_sha" --force --only cc --only metal)
streak_r3_skip_report=$(sed -n 's/^coverage streaks: .* -- //p' <<<"$streak_r3_skip_only")
grep -qxF "coverage streaks: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 3 consecutive sweeps -- $streak_r3_skip_report" \
  <<<"$streak_r3_skip_only"
streak_r3_skip_coverage=$(sed -n 's/^skip coverage: .* -- //p' <<<"$streak_r3_skip_only")
grep -qxF 'completed backends: <none>' "$streak_r3_skip_coverage"
grep -qxF "$(printf 'commit\t%s' "$streak_r3_sha")" "${streak_r3_skip_coverage%.txt}.tsv"
grep -qxF "bypass rates: not aggregated (no unit's verdict records were staged)" \
  <<<"$streak_r3_skip_only"
grep -qxF 'bypass reports: 0' "$streak_r3_skip_report"
absent '^  STREAK:' <<<"$streak_r3_skip_only"
# That part's own verdict is NOT AGGREGATED; the sweep's findings stand (gh-ocannl-3207).
grep -qxF '  result: NOT AGGREGATED' <<<"$streak_r3_skip_only"
[ "$(sed -n 's/^  joined /  /p' <<<"$streak_r3_skip_only" | sed -n 2,3p)" = "$coverage_findings" ]
streak_r4=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_streak_sweep 4 --only cc)
grep -q '^coverage streaks: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r4"
absent '^  STREAK:' <<<"$streak_r4"
absent '^  joined ' <<<"$streak_r4"
# Night 4 only ran sometimes-checked claim (always-bypassed claim was
# cached-unreached), so hitting always-bypassed claim on Night 5 resumes its
# streak at 4 instead of resetting.
streak_r5=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep 5 --only cc 2>&1)
grep -qxF '  STREAK: UNVERIFIED bypassed claim (4 consecutive sweeps): fixture.exe: always-bypassed claim (m4-max/cc 1 of 1)' \
  <<<"$streak_r5"
# Night 6 explicitly checks always-bypassed claim at 0% bypass (b=0, c=1):
# its .tsv claim row clears the streak, so hitting it again on Night 7 stays
# CLEAR even at --min-streak 2.
hatch_always_checked=$'OCANNL_TOOL_VERDICT_CHECKED\tqueued window contended\tfixture.exe\talways-bypassed claim'
streak_r6=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_always_checked run_streak_sweep 6 --only cc)
grep -q '^coverage streaks: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 3 consecutive sweeps -- ' <<<"$streak_r6"
streak_r7=$(SWEEP_TEST_STREAK_MIN=2 SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep 7 --only cc)
grep -q '^coverage streaks: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps -- ' <<<"$streak_r7"
absent '^  STREAK:' <<<"$streak_r7"
grep -q '^coverage streaks: not checked (requires no --target)$' \
  <<<"$(run_streak_sweep 8 --target streak-probe)"
grep -q '^coverage streaks: not checked (no skip or bypass report written)$' \
  <<<"$(SWEEP_TEST_OPAM_NO_RECORDS=1 SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_streak_sweep 9 --only cc)"
# A sweep in two parts of one backend each: neither part has findings of its own.
# The last quotes those of both, without the claim cc skips and metal checks
# (gh-ocannl-3207).
split_ref=$(streak_ref split)
split_cc=$(state=$tmp/split-state SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log \
  run_sweep_args --ref "$split_ref" --force --only cc)
grep -qxF '  joined result: NOT AGGREGATED' <<<"$split_cc"
split_metal=$(state=$tmp/split-state SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  run_sweep_args --ref "$split_ref" --force --only metal)
grep -qxF '  result: NOT AGGREGATED' <<<"$split_metal"
grep -qE '^  joined skip reports: 2 \([0-9TZ]+-skip-coverage\.tsv, [0-9TZ]+-skip-coverage\.tsv\)$' \
  <<<"$split_metal"
[ "$(sed -n 's/^  joined /  /p' <<<"$split_metal" | sed 1d)" = "$coverage_findings
  environment result: NOT AGGREGATED" ]
set +e
bad_streak_min=$(SWEEP_TEST_STREAK_MIN=1 run_streak_sweep 10 --only cc 2>&1)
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
SWEEP_TEST_OPAM_OUT_CC=$hatch_always_checked run_streak_sweep 11 --only cc \
  >"$tmp/streaks/sweep-malformed.out" 2>"$tmp/streaks/sweep-malformed.err"
streak_malformed_report=$(sed -n 's/^coverage streaks: .* -- //p' "$tmp/streaks/sweep-malformed.out" | tail -1)
[ -f "$streak_malformed_report" ]
grep -qxF "coverage streaks: CLEAR WITH WARNINGS FOR BYPASS REPORTS ONLY -- no streak reached 3 consecutive sweeps (1 malformed historical report(s) treated as inconclusive) -- $streak_malformed_report" \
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
SWEEP_TEST_STREAK_MIN=2 SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep 12 --only cc \
  >"$tmp/streaks/sweep-malformed-hit1.out" 2>"$tmp/streaks/sweep-malformed-hit1.err"
grep -q '^coverage streaks: CLEAR WITH WARNINGS FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive) -- ' \
  "$tmp/streaks/sweep-malformed-hit1.out"
SWEEP_TEST_STREAK_MIN=2 SWEEP_TEST_OPAM_OUT_CC=$hatch_bypass run_streak_sweep 13 --only cc \
  >"$tmp/streaks/sweep-malformed-hit2.out" 2>"$tmp/streaks/sweep-malformed-hit2.err"
streak_malformed_alert_report=$(sed -n 's/^coverage streaks: .* -- //p' "$tmp/streaks/sweep-malformed-hit2.out" | tail -1)
[ -f "$streak_malformed_alert_report" ]
grep -qxF "coverage streaks: ALERT FOR BYPASS REPORTS ONLY -- 2 streak(s) reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive) -- $streak_malformed_alert_report" \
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
streak_missing_out=$(SWEEP_TEST_OPAM_OUT_CC=$hatch_checked run_streak_sweep 14 --only cc 2>&1)
streak_missing_rc=$?
set -e
sweep=$saved_sweep_for_streaks
[ "$streak_missing_rc" -eq 2 ]
grep -q '^sweep: streak checker is not executable: ' <<<"$streak_missing_out"
streak_missing_record=$(sed -n 's/^run:  *//p' <<<"$streak_missing_out")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$streak_missing_record")" = post-run-failed ]
fi

if harness_leg 'migration'; then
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
fi

if harness_leg 'rtc-context'; then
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
fi

if harness_leg 'test-cap'; then
# The per-test cap (gh-ocannl-1211), the watcher tools/test-run.sh runs, beside a GPU unit's
# suite leg: a test past it ends the unit as `timeout` naming the test, and the test does not
# survive the unit. A CPU unit, and a GPU unit with the cap lifted, wait the test out. Skipped
# where a `$0`-renamed process does not read back as `dune` in ps.
case $hang_probe in
  *dune*)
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
  *) skip 'the per-test cap on a unit' "$hang_unread" ;;
esac
fi

if harness_leg 'device-probe'; then
# The device probe (gh-ocannl-1252), through the stand-in: a GPU unit asks its backend once, from
# the worktree's test/config, before any dune leg that runs a test; a query that does not answer
# ends the unit as `error` named DEVICE UNHEALTHY, with no suite started and the query killed, in
# a minute rather than at the first test's per-test cap. One that answers is in the log and the
# unit runs; a CPU unit asks nothing.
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
  skip 'the wedged query is killed' 'it was killed before its stand-in ran (a loaded box)'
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
fi

if harness_leg 'fingerprint'; then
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
# carries it to the human, the channel the weekly sweep quotes.
SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT='a red suite that named no error site' \
  run_sweep >"$tmp/blank_fail.out" 2>&1
grep -q 'm4-max/cc: fail' "$tmp/blank_fail.out"
grep -q '^  m4-max/cc: (no fingerprintable diagnostics -- read the log) -- ' \
  "$tmp/blank_fail.out"
blank_fail_fp=$(awk -F '\t' '$3 == "cc" { print $9 }' "$state/history.tsv" | tail -1)
blank_fail_fp=${blank_fail_fp%.log}.fingerprint
[ -s "$blank_fail_fp" ]
grep -q '^(no fingerprintable diagnostics -- read the log)$' "$blank_fail_fp"
fi

if harness_leg 'selection'; then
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
# units: the run before it records the one build, no `@check` and no `-j`.
: >"$calls"
run_sweep >/dev/null
[ "$(cat "$calls")" = 'exec -- dune build @runtest @train' ]
capped=$(SWEEP_TEST_JOBS=2 run_sweep --force)
grep -q 'm4-max/cc: pass .*execution=forced' <<<"$capped"
[ "$(tail -3 "$calls" | sed -n '1p')" = 'exec -- dune clean' ]
[ "$(tail -3 "$calls" | sed -n '2p')" = 'exec -- dune build @check' ]
[ "$(tail -3 "$calls" | sed -n '3p')" = 'exec -- dune build -j 2 --force @runtest @train' ]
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
remote_opt_in=$(run_sweep_args --only rog-nv:cuda --target state-probe)
grep -q 'rog-nv/cuda: skip (unreachable)' <<<"$remote_opt_in"
grep -q 'rog-nv-linux' "$ssh_calls"
absent 'minix-amd' "$ssh_calls"
absent -- '-wsl' "$ssh_calls"
fi

if harness_leg 'destinations'; then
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
grep -q '^destinations: rog-nv=rog-nv-wsl minix=minix-amd-wsl tuf=tuf-amd-linux elite=elite-nv-wsl$' <<<"$dest_wsl"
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
grep -q '^destinations: rog-nv=rog-nv-linux minix=minix-amd-linux tuf=tuf-amd-linux elite=elite-nv-wsl$' <<<"$dest_linux"
# ...and wake-lab.sh agreed on every one of those boxes' locks, asked once per box (gh-ocannl-1025).
grep -qF "lab locks: agree with $fake_bin/wake-lab.sh for rog minix tuf elite" <<<"$dest_linux"
[ "$(cat "$wake_lab_calls.contract")" = \
  "$(printf '%s\n' endpoint-map 'lock-path rog' 'lock-path minix' 'lock-path tuf' \
    'lock-path elite')" ]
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
: >"$ssh_calls"
set +e
dest_missing=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh \
  run_sweep_args --only rog-nv:cuda --target dest-missing-probe 2>&1)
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
  run_sweep_args --only rog-nv:cuda --target dest-no-kind-of-probe 2>&1)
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
  run_sweep_args --only rog-nv:cuda --target dest-inherited-kind-of-probe 2>&1)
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
  run_sweep_args --only rog-nv:cuda --only hip --target dest-half-probe 2>&1)
dest_half_rc=$?
set -e
dest_refused "$dest_half_rc" "$dest_half" dest-half-probe
grep -q '^sweep: no ssh destination for minix/hip; refusing to guess one$' <<<"$dest_half"
# The per-run override names a destination outright, and needs no table for that box...
dest_override=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh SWEEP_TEST_DEST_ROG=rog-nv-linux \
  run_sweep_args --only rog-nv:cuda --target dest-override-probe)
grep -q '^destinations: rog-nv=rog-nv-linux$' <<<"$dest_override"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$dest_override"
grep -q ' rog-nv-linux ' "$ssh_calls"
# ...and wins over one that says otherwise, for its box only.
: >"$ssh_calls"
dest_override_wins=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_DEST_ROG=rog-nv-linux \
  run_sweep_args --only rog-nv:cuda --only hip --target dest-override-wins-probe)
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
    run_sweep_args --only rog-nv:cuda --target dest-bad-override-probe 2>&1)
  dest_bad_override_rc=$?
  set -e
  dest_refused "$dest_bad_override_rc" "$dest_bad_override" dest-bad-override-probe
  grep -qF "sweep: OCANNL_TOOL_SWEEP_DEST_ROG='$dest_bad' is not the -linux or -wsl alias on rog's row (rog-nv-linux rog-nv-win rog-nv-wsl rog-lan)" \
    <<<"$dest_bad_override"
done
fi

if harness_leg 'serial-rerun'; then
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
serial_red=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT=$environment_failure \
  SWEEP_TEST_OPAM_SERIAL_RED='@test/runtest-serial-probe' \
  SWEEP_TEST_OPAM_OUT_SERIAL='File "test/dune", line 2, characters 7-28:
2 |  (alias runtest-serial-probe)
Error: the claim itself
host-toolchain after: a line of the rerun' run_sweep_backend metal --target serial-probe)
grep -q 'm4-max/metal: fail ' <<<"$serial_red"
# The toolchain's readings are the suite's, so a line the rerun appends is neither of them.
absent 'HOST TOOLCHAIN CHANGED' <<<"$serial_red"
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
fi

if harness_leg 'rerun-evidence'; then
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
fi

if harness_leg 'rerun-device'; then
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
  skip "the serial rerun's wedged query is killed" 'it was killed before its stand-in ran (a loaded box)'
fi

# The per-test cap on the serial rerun and the completion pass (gh-ocannl-1252): a GPU unit's
# rerun stanza that hangs is killed at the cap, which ends the rerun -- the stanzas it did not
# reach unjudged, the hung test named in the summary -- long before the unit's CAP. The completion
# pass is capped the same way. (A CPU unit is never rerun from its log: `serial-rerun`.)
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
  *) skip 'the per-test cap on the serial rerun and the completion pass' "$hang_unread" ;;
esac
fi

if harness_leg 'lanes'; then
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
grep -q '^lanes:  m4-max(cc,metal)  rog-nv(cuda)  minix(hip,multidev_cc)  tuf(hip)  elite(cuda)$' <<<"$lanes"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$lanes"
grep -q '^  m4-max/metal: incremental-pass ' <<<"$lanes"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$lanes"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$lanes"
grep -q '^  minix/multidev_cc: skip (unreachable)$' <<<"$lanes"
[ ! -e "$tmp/lanes.overlap" ]
manifest_finished "$(sed -n 's/^run:  *//p' <<<"$lanes")" complete
perl -MJSON::PP -e '
  local $/; my $v = decode_json(<>);
  my @gated = grep {$_->{box} =~ /^(tuf|elite)$/} @{$v->{lanes}};
  die "gated lanes" unless @gated == 2 && !grep {$_->{state} ne "gate"} @gated;
' "$(manifest_for_record "$(sed -n 's/^run:  *//p' <<<"$lanes")")"


# The rows are those of a serial run in everything but their order: one per
# unit, each under its own machine.
[ "$(awk -F '\t' '$7 == "lane-probe" { print $2 "/" $3 ":" $5 }' "$state/history.tsv" | sort)" = \
  "$(printf '%s\n' m4-max/cc:incremental-pass m4-max/metal:incremental-pass \
    minix/hip:skip minix/multidev_cc:skip rog-nv/cuda:skip tuf/hip:gate elite/cuda:gate | sort)" ]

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
    minix/hip:skip:0 minix/multidev_cc:skip:0 rog-nv/cuda:skip:0 tuf/hip:gate:0 \
    elite/cuda:gate:0 | sort)" ]
[ "$(awk -F '\t' '$1 == "backend" { print $2 ":" $3 }' "$lanes_record")" = \
  "$(printf '%s\n' cc:m4-max metal:m4-max cuda:rog-nv hip:minix multidev_cc:minix hip:tuf cuda:elite \
  cc-outlined:m4-max cc-gc-backprop:m4-max cc-policy-fp16-false:m4-max cc-policy-fp16-true:m4-max \
  cc-policy-fp16-prefer_narrow:m4-max cc-policy-bf16-false:m4-max cc-policy-bf16-true:m4-max \
  metal-policy-fp16-false:m4-max metal-policy-fp16-true:m4-max \
  metal-policy-fp16-prefer_narrow:m4-max metal-policy-bf16-false:m4-max \
  metal-policy-bf16-true:m4-max cc-oracle-widen:m4-max)" ]
# ...and the memory model each unit exercised: hip twice, once on each side of the unified/discrete
# line, which is what the second hip unit is for.
[ "$(awk -F '\t' '$1 == "unit" { print $2 "/" $3 ":" $11 }' "$lanes_record" | sort)" = \
  "$(printf '%s\n' m4-max/cc:- m4-max/metal:unified/apple minix/hip:unified/gfx1151 \
    minix/multidev_cc:- rog-nv/cuda:discrete/sm_120 tuf/hip:discrete/gfx1102 \
    elite/cuda:discrete/sm_86 | sort)" ]
# ...and its GPU-token readings (gh-ocannl-1177): none here, so `-` -- the local units are on a
# host whose flocks cannot be read, and the remote ones never answered their probe.
[ "$(awk -F '\t' '$1 == "unit" { print $12 }' "$lanes_record" | sort -u)" = - ]
# The log column points at the unit's own log, so a consumer needs no second
# rule for reconstructing the path a row's diagnostics live in.
[ -f "$(awk -F '\t' '$1 == "unit" && $3 == "cc" { print $6 }' "$lanes_record")" ]
fi

if harness_leg 'lab-locks'; then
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
# Its OWN target: `lanes` reads its history rows by theirs.
lab_hostile=$(WAKE_LAB_LOCK_DIR=$lab_leak \
  SWEEP_TEST_WAIT_PREFIX=$tmp/lab-lanes SWEEP_TEST_SSH_MODE=release \
  run_sweep_args --only cc --only metal --only rog-nv:cuda --only hip --only multidev_cc \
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
# Until 2026-09-18 both claims shared `<box>.lock`, and the sweep launcher -- which
# holds rog and minix with `--hold` and then runs this script in the same session -- reserved the
# boxes against its own sweep: every remote lane waited out LAB_LOCK_WAIT and skipped, and three of
# the five backends that the sweep is the only gate for got zero coverage (run 20260918T050903Z,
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
  run_sweep_args --only cc --only metal --only rog-nv:cuda --only hip --only multidev_cc \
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
fi

if harness_leg 'endpoint-map'; then
# The endpoint map is the sweep's only table of ssh aliases (gh-ocannl-1121): each remote unit's
# destination is the `-<kind>` alias on its box's row of `wake-lab.sh endpoint-map`, and the box an
# alias reserves is the row that lists it. So a map that lacks what a run needs refuses the RUN
# before any lane starts -- the dest_refused shape, with a line naming what is missing -- and a map
# that renames an alias is followed with no edit to the sweep. First the refusals: a box with no
# row at all (renamed on wake-lab's side, so its lock would now be `<new name>.lock`)...
: >"$ssh_calls"
set +e
map_no_row=$(SWEEP_TEST_ENDPOINT_MAP="$(printf '%s\n' \
  'rognv rog-nv-linux rog-nv-win rog-nv-wsl rog-lan' "$lab_map_row_minix" "$lab_map_row_tuf")" \
  run_sweep_args --only rog-nv:cuda --target map-no-row-probe 2>&1)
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
  run_sweep_args --only rog-nv:cuda --target map-no-boot-probe 2>&1)
map_no_boot_rc=$?
set -e
dest_refused "$map_no_boot_rc" "$map_no_boot" map-no-boot-probe
grep -qF "sweep: $fake_bin/wake-lab.sh endpoint-map lists no -wsl alias for rog, whose boot kind is wsl (its row: rog-nv-linux)" \
  <<<"$map_no_boot"
# ...a wake-lab.sh with no endpoint map to give (one from before the verb), and no wake-lab.sh at
# all: with no map there is no remote destination, and nothing to fall back on.
set +e
map_none=$(SWEEP_TEST_ENDPOINT_MAP=none run_sweep_args --only rog-nv:cuda --target map-none-probe 2>&1)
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
: >"$ssh_calls"
rm -f "$tmp/lab-locks/rog.lock"
map_renamed=$(SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed \
  run_sweep_args --only rog-nv:cuda --target map-renamed-probe)
grep -q '^destinations: rog-nv=rog-rtx-linux$' <<<"$map_renamed"
grep -qF "lab locks: agree with $fake_bin/wake-lab.sh for rog" <<<"$map_renamed"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$map_renamed"
grep -q ' rog-rtx-linux ' "$ssh_calls"
absent rog-nv- "$ssh_calls"
grep -q '^ocannl sweep ' "$tmp/lab-locks/rog.lock"
: >"$ssh_calls"
map_renamed_wsl=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed \
  run_sweep_args --only rog-nv:cuda --target map-renamed-wsl-probe)
grep -q '^destinations: rog-nv=rog-rtx-wsl$' <<<"$map_renamed_wsl"
grep -q ' rog-rtx-wsl ' "$ssh_calls"
map_renamed_override=$(SWEEP_TEST_HOSTS=$tmp/no-such-hosts.sh SWEEP_TEST_DEST_ROG=rog-rtx-wsl \
  SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed run_sweep_args --only rog-nv:cuda --target map-renamed-override-probe)
grep -q '^destinations: rog-nv=rog-rtx-wsl$' <<<"$map_renamed_override"
: >"$ssh_calls"
set +e
map_stale_override=$(SWEEP_TEST_DEST_ROG=rog-nv-linux SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed \
  run_sweep_args --only rog-nv:cuda --target map-stale-override-probe 2>&1)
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
  run_sweep_args --only rog-nv:cuda --target contract-lock-path-probe 2>&1)
contract_lock_path_rc=$?
set -e
dest_refused "$contract_lock_path_rc" "$contract_lock_path" contract-lock-path-probe
grep -qF "sweep: the lab lock contract with $fake_bin/wake-lab.sh is broken: lock-path rog answers '$tmp/elsewhere-locks/rog.lock' where a lane locks $tmp/lab-locks/rog.lock; a lane would reserve a box no destroyer checks, so fix the side that moved" \
  <<<"$contract_lock_path"

set +e
contract_refused=$(SWEEP_TEST_LOCK_PATH_REFUSE=rog run_sweep_backend rog-nv:cuda --target contract-refusal-probe 2>&1)
contract_refused_rc=$?
set -e
dest_refused "$contract_refused_rc" "$contract_refused" contract-refusal-probe
grep -qxF "sweep: $fake_bin/wake-lab.sh lock-path rog refused (exit 17): wake-lab.sh: lock-path requires the lab host" \
  <<<"$contract_refused"
grep -qxF 'wake-lab.sh: check FLEET_LOCAL_BOX' <<<"$contract_refused"
absent 'fix the side that moved' <<<"$contract_refused"

# A gated box needs its row like any other: a map without elite's refuses a run that selects its unit.
set +e
elite_no_row=$(SWEEP_TEST_ENDPOINT_MAP="$(printf '%s\n' \
  'rog rog-nv-linux rog-nv-win rog-nv-wsl rog-lan')" \
  run_sweep_args --only cuda --target elite-no-row-probe 2>&1)
elite_no_row_rc=$?
set -e
[ "$elite_no_row_rc" -eq 2 ]
grep -qF "sweep: $fake_bin/wake-lab.sh endpoint-map has no row for elite" <<<"$elite_no_row"

# A qualified selector resolves only its own destination and schedules one HIP
# unit. The unqualified selector still schedules both machines.
split_hip=$(SWEEP_TEST_TUF_STATUS=up wake_lab_calls=$tmp/tuf-only.calls \
  run_sweep_backend tuf:hip --target split-hip-probe)
grep -qxF 'lanes:  tuf(hip)' <<<"$split_hip"
[ "$(cat "$tmp/tuf-only.calls.contract")" = "$(printf '%s\n' endpoint-map 'lock-path tuf')" ]
both_hip=$(run_sweep_backend hip --target split-hip-probe)
grep -qxF 'lanes:  minix(hip)  tuf(hip)' <<<"$both_hip"
: >"$ssh_calls"
set +e
unknown_unit=$(run_sweep_backend rog-nv:hip --target split-unknown-probe 2>&1)
unknown_unit_rc=$?
set -e
dest_refused "$unknown_unit_rc" "$unknown_unit" split-unknown-probe
grep -q "^sweep: unknown unit 'rog-nv:hip'; known: .*minix:hip .*tuf:hip " <<<"$unknown_unit"

all_units=$(state=$tmp/unfiltered SWEEP_TEST_ALL_UNITS=1 run_sweep_args --slow --force)
grep -qE '^lanes:  m4-max\(cc,metal,.*cc-oracle-widen\)  rog-nv\(cuda\)  minix\(hip,multidev_cc\)  tuf\(hip\)  elite\(cuda\)$' \
  <<<"$all_units"
# elite is gated (gh-ocannl-3034), so no coverage the run was required to have is missing for its sake.
elite_coverage=$(sed -n 's/^skip coverage: .* -- //p' <<<"$all_units")
grep -q '^missing boxes: ' "$elite_coverage"
absent elite "$elite_coverage"
fi

if harness_leg 'lane-lock'; then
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
SWEEP_TEST_LAB_LOCK_WAIT=3 run_sweep_args --only rog-nv:cuda --target manifest-lock-probe \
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
  run_sweep_args --only rog-nv:cuda --target lane-lock-linux-probe)
grep -q '^destinations: rog-nv=rog-nv-linux$' <<<"$lane_lock_linux"
grep -q '^  rog-nv/cuda: skip (box rog reserved by another lane (pid 1))$' <<<"$lane_lock_linux"
manifest_finished "$(sed -n 's/^run:  *//p' <<<"$lane_lock_linux")" complete
lane_lock_wsl=$(SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh SWEEP_TEST_LAB_LOCK_WAIT=0 \
  run_sweep_args --only rog-nv:cuda --target lane-lock-wsl-probe)
grep -q '^destinations: rog-nv=rog-nv-wsl$' <<<"$lane_lock_wsl"
grep -q '^  rog-nv/cuda: skip (box rog reserved by another lane (pid 1))$' <<<"$lane_lock_wsl"
absent rog-nv "$ssh_calls"
exec 6>&-
rm -f "$lane_lock_at"
fi

if harness_leg 'reservations'; then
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
  run_sweep_args --only cc --only rog-nv:cuda --only hip --only multidev_cc --target reservation-probe)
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
  run_sweep_args --only rog-nv:cuda --target reservation-windows-probe)
grep -qF '  rog-nv/cuda: skip (box rog under an exclusive measurement: wave-3-rog-win-1 (launching on rog-nv-win))' \
  <<<"$res_windows"
# ...under whatever spelling the map gives it: with rog's row renamed, a measurement booked on the
# new Windows alias holds the box too, with no edit to the sweep (gh-ocannl-1121).
res_renamed_registry=$tmp/registry-renamed.json
printf '%s\n' '[{"request_id": "wave-7-rog-rtx-1", "state": "running",' \
  ' "request": {"kind": "measurement", "execution_host": "rog-rtx-win"}}]' >"$res_renamed_registry"
res_renamed=$(SWEEP_TEST_ENDPOINT_MAP=$lab_map_renamed SWEEP_TEST_REGISTRY=$res_renamed_registry \
  run_sweep_args --only rog-nv:cuda --target reservation-renamed-probe)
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
fi

if harness_leg 'run-record'; then
# A lane that stops before finishing (the exit-2 shape the consumer could not
# tell from a startup refusal): the record is written anyway, the rows the lane
# DID write are in it, the units it never reached are `no-row`, and both are
# marked as belonging to a lane that stopped -- while the other lane, which
# finished, is not. Provoked by corrupting the unit-state file of the first unit
# of the local lane, which kills that lane strictly AFTER its history row: the
# seeding run writes that file rather than the harness recomputing its keyed
# name, which would only restate what unit_state_path already says.
lane_stop_seed=$(run_sweep_args --only cc --only metal --only rog-nv:cuda --target lane-stop-probe)
grep -q '^  m4-max/cc: incremental-pass ' <<<"$lane_stop_seed"
lane_stop_state=$(ls "$state"/unit-state/m4-max-cc-lane-stop-probe-*.state)
[ -f "$lane_stop_state" ]
printf 'schema\t9\n' >"$lane_stop_state"
set +e
lane_stopped=$(run_sweep_args --only cc --only metal --only rog-nv:cuda --target lane-stop-probe 2>&1)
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

# Exit zero alone does not give the sweep a staged summary to publish.
cat >"$tmp/lonely/tools/aggregate-skips.sh" <<'EOF'
#!/bin/sh
exit 0
EOF
chmod +x "$tmp/lonely/tools/aggregate-skips.sh"
set +e
aggregator_no_summary=$(sweep=$tmp/lonely/tools/sweep.sh run_sweep --force 2>&1)
aggregator_no_summary_rc=$?
set -e
[ "$aggregator_no_summary_rc" -eq 2 ]
grep -q '^sweep: skip aggregator did not write .*skip-coverage\.tsv\.stage\.' <<<"$aggregator_no_summary"
aggregator_no_summary_record=$(sed -n 's/^run:  *//p' <<<"$aggregator_no_summary")
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$aggregator_no_summary_record")" = post-run-failed ]
fi

if harness_leg 'stamps'; then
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
# Run a sweep whose first clock reading is $clock_start again, whatever ran before.
clock_sweep() {
  : >"$clock_reads"
  state=$clock_state PATH=$clock_bin:$PATH run_sweep_args --target stamp-probe \
    >"$tmp/clock.out" 2>"$tmp/clock.err"
}
clock_takes() { # offset -- the next run's stamp is that many seconds past its clock reading
  if ! clock_sweep; then
    printf 'sweep_harness: the run that takes the stamp %s s past the clock failed:\n' "$1" >&2
    replayed <"$tmp/clock.err" >&2
    exit 1
  fi
  [ "$(head -1 "$clock_reads")" = "$clock_start" ]
  local record
  record=$(sed -n 's/^run:  *//p' "$tmp/clock.out")
  if [ "$(basename "$record" -run.tsv)" != "$(clock_utc "$((clock_start + $1))")" ]; then
    printf 'sweep_harness: run stamp %s is not %s s past the clock %s\n' \
      "$(basename "$record" -run.tsv)" "$1" "$(clock_utc "$clock_start")" >&2
    exit 1
  fi
}
: >"$clock_state/logs/$(clock_utc "$clock_start")-seed.log"
clock_takes 1

# A free stamp OLDER than an existing one is not taken either: the clock was set
# back a little, and the run must still sort after every run before it. Each kind
# of evidence a run leaves counts, with free seconds below the seeded one.
: >"$clock_state/logs/$(clock_utc "$((clock_start + 5))")-seed.log"
clock_takes 6
printf '{}\n' >"$clock_state/runs/$(clock_utc "$((clock_start + 10))").json"
clock_takes 11
printf '%s\tlocal\tcc\tdeadbee\tskip\t1\t<all>\t0\t-\tunknown\n' \
  "$(clock_utc "$((clock_start + 15))")" >>"$clock_state/history.tsv"
clock_takes 16
absent '^sweep: WARNING -- a previous run is stamped' <"$tmp/clock.err"

# A clock set back further than the bound neither locks the sweep out nor drags
# its stamps along: the run keeps to its own clock and says why the order broke.
clock_far=$(clock_utc "$((clock_start + 3600))")
: >"$clock_state/logs/$clock_far-seed.log"
clock_takes 17
grep -qF "sweep: WARNING -- a previous run is stamped $clock_far, 600 s or more ahead of this box's clock ($(clock_utc "$clock_start"))" \
  "$tmp/clock.err"
unlink "$clock_state/logs/$clock_far-seed.log"

# The bound itself: its last second is taken. Past it, with stamps that run on
# across the bound, the run falls back to the first free second (2: the cases
# above hold 0 and 1) and warns.
: >"$clock_state/logs/$(clock_utc "$((clock_start + 599))")-seed.log"
clock_takes 600
clock_far=$(clock_utc "$((clock_start + 601))")
: >"$clock_state/logs/$clock_far-seed.log"
clock_takes 2
grep -qF "sweep: WARNING -- a previous run is stamped $clock_far, " "$tmp/clock.err"

# Only a window with no free second at all refuses, with the reason.
for seeded in $(perl -MPOSIX -e \
  'print join(" ", map { strftime("%Y%m%dT%H%M%SZ", gmtime($ARGV[0] + $_)) } 0 .. 600)' "$clock_start"); do
  : >"$clock_state/logs/$seeded-seed.log"
done
set +e
clock_sweep
clock_refused_rc=$?
set -e
[ "$clock_refused_rc" -eq 2 ]
grep -qF "hold every second from this box's clock ($(clock_utc "$clock_start")) to 600 s ahead of it, and stamps up to $clock_far; the clock was probably set back" \
  "$tmp/clock.err"
fi

if harness_leg 'dxg-window'; then
# The dxg window filter (gh-ocannl-979), driven directly: tools/kernel-window.sh is
# sourced by the sweep and by this harness for exactly that reason (after
# tools/box-jobs.sh, whose transport names pick a unit's window kind). The input is
# the 2026-09-15 evidence as the two boxes recorded it -- minix's benign boot
# lines at four different errnos, and one real lost message, which the bridge
# reports as a TRIPLE.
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
fi

if harness_leg 'native-window'; then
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
# refuses went out as the supervisor's `--hold`, named for the run, the unit and the leg. Its quotes
# are quoted once more, for the leg's own `sh -c` (remote_leg).
grep -qE -- "-- --hold '\\\\''ocannl sweep [0-9]{8}T[0-9]{6}Z minix/hip prep'\\\\'' 600 sh -c " "$ssh_calls"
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
  run_sweep_args --only rog-nv:cuda --target native-segfault-probe)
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
fi

if harness_leg 'box-state'; then
# ---- The box's own state (gh-ocannl-1039): kernel dumps and thermal throttle counts, read at both
# ends of the unit. The emitted text first, against a box's directories: kdump's own directory is a
# dump, while apport's userspace report beside it (written for any crashed program), kdump's
# bookkeeping file and a stamp that is no directory are not.
box_dirs=$tmp/box-state
mkdir -p "$box_dirs/crash/202610311828" "$box_dirs/cpu/cpu0/thermal_throttle" \
  "$box_dirs/cpu/cpu12/thermal_throttle" "$box_dirs/empty"
: >"$box_dirs/crash/_usr_bin_python3.14.1000.crash"
: >"$box_dirs/crash/kexec_cmd"
: >"$box_dirs/crash/202610311829"
echo 3000000000 >"$box_dirs/cpu/cpu0/thermal_throttle/core_throttle_count"
echo 5 >"$box_dirs/cpu/cpu12/thermal_throttle/core_throttle_count"
echo 7 >"$box_dirs/cpu/cpu0/thermal_throttle/package_throttle_count"
echo 8 >"$box_dirs/cpu/cpu12/thermal_throttle/package_throttle_count"
[ "$(sh -c "$(box_state_cmd "$box_dirs/crash" "$box_dirs/cpu")")" = \
  "$(printf 'box-crashes 202610311828\nbox-throttle 3000000005 15')" ]
[ "$(sh -c "$(box_state_cmd "$box_dirs/empty" "$box_dirs/cpu")" | head -1)" = 'box-crashes none' ]
# A box with neither directory answers, with status 0: the start probe's status is the unit's
# reachability.
box_bare=$(sh -c "$(box_state_cmd "$box_dirs/absent" "$box_dirs/absent")")
[ "$box_bare" = "$(printf 'box-crashes unavailable\nbox-throttle unavailable unavailable')" ]
# Both ends of the unit carry the reading.
grep -q 'box-crashes' <<<"$(window_cmd native 1758625800)"

# The evidence line. A dump both readings have is an old one, a missing reading is said to be
# missing, and counts taken across a reboot are not subtracted.
box_start=$(printf 'box-crashes 202610010101\nbox-throttle 5 100')
box_end=$(printf 'box-crashes 202610010101\nbox-throttle 7 130')
box_end_crashed=$(printf 'box-crashes 202610010101 202610311828\nbox-throttle 7 130')
native_dmar='Oct 31 18:27:42 rog-nv-linux kernel: DMAR: DRHD: handling fault status reg 3
Oct 31 18:27:42 rog-nv-linux kernel: DMAR: [DMA Write NO_PASID] Request device [02:00.0] fault addr 0xf7eff000 [fault reason 0x71] SM: Present bit in first-level paging entry is clear'
[ -z "$(box_new_dumps "$box_start" "$box_end")" ]
[ "$(box_new_dumps "$box_start" "$box_end_crashed")" = 202610311828 ]
[ "$(box_new_dumps 'box-crashes none' "$box_end")" = 202610010101 ]
[ -z "$(box_new_dumps "$box_start" 'box-crashes none')" ]
[ "$(box_new_dumps '' "$box_end")" = unavailable ]
[ "$(box_new_dumps "$box_bare" "$box_bare")" = unavailable ]
[ "$(printf '%s\n%s\n' "$native_quiet" "$native_dmar" | box_evidence '' "$box_start" "$box_end" same 0)" = \
  'box evidence: new kernel crash dumps: none; thermal throttle events (summed over CPUs): core 2, package 30; kernel lines: NVRM 1, DMAR 2' ]
[ "$(box_evidence unavailable "$box_bare" "$box_bare" same 1 </dev/null)" = \
  'box evidence: new kernel crash dumps: not available; thermal throttle events (summed over CPUs): not available; kernel lines: not available' ]
grep -q 'summed over CPUs): not available;' \
  <<<"$(box_evidence '' "$box_start" "$box_end" replaced 0 </dev/null)"
grep -q 'summed over CPUs): not available;' \
  <<<"$(box_evidence '' "$box_end" "$box_start" unknown 0 </dev/null)"

# DMAR lines are shown and signed like the drivers' own, count for nothing, and two faults that
# differ in their address alone share a signature.
printf '%s\n%s\n' "$native_dmar" "${native_dmar/0xf7eff000/0xf7efe000}" | native_window_summary A B same \
  >"$(window_sidecar "$tmp/native-dmar.log")"
[ "$(window_count "$tmp/native-dmar.log")" = 0 ]
grep -qF 'fault addr 0xf7eff000' "$(window_sidecar "$tmp/native-dmar.log")"
[ "$(grep -c '^native signature: DMAR: \[DMA Write NO_PASID\] Request device \[02:00.0\] fault addr ADDR ' \
  "$(window_sidecar "$tmp/native-dmar.log")")" = 1 ]

# End to end. A dump that appeared inside the window is the box's failure on its own, here with the
# boot id unchanged: the record reads `vm-replaced`, and the unit's summary names the dump.
box_crash_run=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_START_STATE=$box_start \
  SWEEP_TEST_KERNEL_LINES=$box_end_crashed run_sweep_args --only rog-nv:cuda --target box-crash-probe)
grep -q '^  rog-nv/cuda: the guest was REPLACED mid-unit' <<<"$box_crash_run"
grep -q '^  rog-nv/cuda: box evidence: new kernel crash dumps: 202610311828; ' <<<"$box_crash_run"
[ "$(awk -F '\t' '$1 == "unit" && $3 == "cuda" { print $9 "\t" $10 }' \
  "$(sed -n 's/^run:  *//p' <<<"$box_crash_run")")" = "$(printf 'vm-replaced\tnative')" ]
# The same unit with that dump there from the start: throttle counts, NVRM and DMAR lines are in its
# block and on its summary, and its verdict is the clean window's.
box_quiet_run=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_START_STATE=$box_start \
  SWEEP_TEST_KERNEL_LINES=$(printf '%s\n%s\n%s' "$box_end" "$native_quiet" "$native_dmar") \
  run_sweep_args --only rog-nv:cuda --target box-quiet-probe)
box_quiet_line='box evidence: new kernel crash dumps: none; thermal throttle events (summed over CPUs): core 2, package 30; kernel lines: NVRM 1, DMAR 2'
grep -qxF "  rog-nv/cuda: $box_quiet_line" <<<"$box_quiet_run"
absent 'REPLACED' <<<"$box_quiet_run"
box_quiet_record=$(sed -n 's/^run:  *//p' <<<"$box_quiet_run")
[ "$(awk -F '\t' '$1 == "unit" && $3 == "cuda" { print $9 "\t" $10 }' "$box_quiet_record")" = \
  "$(printf '0\tnative')" ]
box_quiet_log=$(awk -F '\t' '$1 == "unit" && $3 == "cuda" { print $6 }' "$box_quiet_record")
grep -qxF "$box_quiet_line" "$(window_sidecar "$box_quiet_log")"
# The counts stay out of the fingerprint, where they would move it on every run.
absent 'box evidence' "${box_quiet_log%.log}.fingerprint"
# A box that reports neither: said to be not available, and not a finding.
box_bare_run=$(SWEEP_TEST_SSH_MODE=window SWEEP_TEST_START_STATE=$box_bare \
  SWEEP_TEST_KERNEL_LINES=$box_bare run_sweep_args --only rog-nv:cuda --target box-bare-probe)
grep -qxF '  rog-nv/cuda: box evidence: new kernel crash dumps: not available; thermal throttle events (summed over CPUs): not available; kernel lines: NVRM 0, DMAR 0' \
  <<<"$box_bare_run"
absent 'REPLACED' <<<"$box_bare_run"
fi

if harness_leg 'refusals'; then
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
fi

if harness_leg 'gated-boxes'; then
# ---- The gated tuf lane and the sleep guard (gh-ocannl-1035). tuf is the fleet's discrete-memory
# hip box, a laptop nothing the caller runs can wake: its lane runs only when `wake-lab.sh
# status tuf` reaches its Linux, records `gate` -- never `skip`, never `error` -- when it does not,
# and leaves the box up when it is done. The fake wake-lab above answers the status verb.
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
# done the box is left up: status is the only thing wake-lab is asked.
: >"$ssh_calls"
: >"$wake_lab_calls"
tuf_up=$(SWEEP_TEST_TUF_STATUS=up SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$native_quiet \
  run_sweep_args --only hip --target tuf-up-probe)
grep -q '^  tuf/hip: error (cannot pin tuf-amd-linux' <<<"$tuf_up"
absent '^  tuf: ' <<<"$tuf_up"
[ "$(cat "$wake_lab_calls")" = 'status tuf' ]
grep -q '^ocannl sweep ' "$tmp/lab-locks/tuf.lock"
grep -qE -- "-- --hold '\\\\''ocannl sweep [0-9]{8}T[0-9]{6}Z tuf/hip prep'\\\\'' 600 sh -c " "$ssh_calls"
tuf_up_record=$(sed -n 's/^run:  *//p' <<<"$tuf_up")
[ "$(awk -F '\t' '$1 == "unit" && $2 == "tuf" { print $3 ":" $4 ":" $10 ":" $11 }' \
  "$tuf_up_record")" = 'hip:error:native:discrete/gfx1102' ]

# Up at the status check but not answering the unit (its Wi-Fi dropped, it slept again): still a
# gate, not the `skip` that asks why a wake failed.
: >"$wake_lab_calls"
tuf_unreachable=$(SWEEP_TEST_TUF_STATUS=up run_sweep_args --only hip --target tuf-up-probe)
grep -q '^  tuf/hip: gate (unreachable)$' <<<"$tuf_unreachable"
grep -q '^  minix/hip: skip (unreachable)$' <<<"$tuf_unreachable"
absent '^  tuf: ' <<<"$tuf_unreachable"
[ "$(cat "$wake_lab_calls")" = 'status tuf' ]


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


# ---- The second CUDA unit, on elite (gh-ocannl-3034): gated like tuf, but on the boot it is dialled
# at. elite runs Linux as a WSL guest alone, so its status line never holds `linux=UP`, and its gate
# reads `wsl=UP`.
#
# Off, and up in Windows with no guest running: a gate either way, dialling and reserving nothing,
# with rog's cuda unit beside it dialled as always. The run is complete (`endpoint-map` holds the
# coverage a forced run of every unit requires).
for elite_down in down windows; do
  : >"$ssh_calls"
  : >"$wake_lab_calls"
  rm -f "$tmp/lab-locks/elite.lock"
  elite_gated=$(SWEEP_TEST_ELITE_STATUS=$elite_down SWEEP_TEST_SSH_MODE=window \
    run_sweep_args --only cuda --target "elite-$elite_down-probe")
  grep -q '^lanes:  rog-nv(cuda)  elite(cuda)$' <<<"$elite_gated"
  grep -q '^  elite/cuda: gate (elite not up: router-active=? .* wsl=-- ' <<<"$elite_gated"
  grep -q '^  rog-nv/cuda: error (cannot pin rog-nv-linux' <<<"$elite_gated"
  absent 'elite-nv' "$ssh_calls"
  [ "$(cat "$wake_lab_calls")" = 'status elite' ]
  [ ! -e "$tmp/lab-locks/elite.lock" ]
  elite_record=$(sed -n 's/^run:  *//p' <<<"$elite_gated")
  [ "$(awk -F '\t' '$1 == "run" { print $8 }' "$elite_record")" = complete ]
  [ "$(awk -F '\t' '$1 == "unit" && $2 == "elite" { print $3 ":" $4 ":" $6 ":" $10 ":" $11 }' \
    "$elite_record")" = 'cuda:gate:-:-:discrete/sm_86' ]
done
# Up: dialled at the guest, its window the bridge's, its lane reserved, the box left as it was.
# sweep_remote.sh runs its suite.
: >"$ssh_calls"
: >"$wake_lab_calls"
elite_up=$(SWEEP_TEST_ELITE_STATUS=up SWEEP_TEST_SSH_MODE=window SWEEP_TEST_KERNEL_LINES=$dxg_benign \
  run_sweep_args --only elite:cuda --target elite-up-probe)
grep -q '^destinations: elite=elite-nv-wsl$' <<<"$elite_up"
grep -q '^  elite/cuda: error (cannot pin elite-nv-wsl' <<<"$elite_up"
[ "$(cat "$wake_lab_calls")" = 'status elite' ]
grep -q '^ocannl sweep ' "$tmp/lab-locks/elite.lock"
absent -- "-- --hold '" "$ssh_calls"
[ "$(awk -F '\t' '$1 == "unit" { print $2 ":" $4 ":" $10 ":" $11 }' \
  "$(sed -n 's/^run:  *//p' <<<"$elite_up")")" = 'elite:error:dxg:discrete/sm_86' ]
# Up at the status check and gone at the unit's: still a gate.
elite_unreachable=$(SWEEP_TEST_ELITE_STATUS=up run_sweep_args --only cuda --target elite-up-probe)
grep -q '^  elite/cuda: gate (unreachable)$' <<<"$elite_unreachable"
grep -q '^  rog-nv/cuda: skip (unreachable)$' <<<"$elite_unreachable"


# A lane that reached tuf and was then CANCELLED leaves the box as it is, too. Both lanes are held
# in their preparation ssh (the `hang` fake) and the whole group is signalled, as a scheduler
# cancel does.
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
# lanes, their supervisors -- is left once it has exited.
if group_alive "$tuf_cancel_pid"; then
  printf 'sweep_harness: the cancelled sweep exited before its process group did\n' >&2
  ps -A -o pid=,pgid=,stat=,command= | awk -v g="$tuf_cancel_pid" '$2 == g' >&2 || true
  exit 1
fi
tuf_cancelled=$(cat "$tuf_cancel_prefix.out" "$tuf_cancel_prefix.err")
[ "$(cat "$wake_lab_calls")" = 'status tuf' ]
# A sleep request detached into its own session could reach the fake after the check above; the
# sweep side of one, the `<stamp>-tuf-sleep.log` it opened before detaching, would already exist.
[ -z "$(ls "$state/logs" 2>/dev/null | grep -e '-tuf-sleep\.log$' || true)" ]
# The record's locator is the cancelled run's last line.
[ "$(tail -1 "$tuf_cancel_prefix.out" | cut -c1-5)" = 'run: ' ]
# Neither box answers the request to end the lane's legs (gh-ocannl-3173), so each is named on stderr.
for far_silent in tuf-amd-linux minix-amd-linux; do
  grep -qF "sweep: WARNING -- $far_silent may still be running what this run started there (exit 255)" \
    "$tuf_cancel_prefix.err"
done
fi

if harness_leg 'sleep-guard'; then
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
fi

if harness_leg 'cancel'; then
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
    run_sweep_args --only cc --only rog-nv:cuda --target cancel-probe \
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
fi

# ---- The far side of a cancelled lane (gh-ocannl-3173). The leg's own text runs here, in a fixture
# home per box, behind an ssh that behaves as a real one does without a terminal: the far side is a
# session of its own, no signal reaches it when the client dies, and what it writes from then on
# breaks its pipe. Its dune starts one test as dune does, leading its own process group, and dies of
# that broken pipe without ending it. The test inherits the worktree lock, the GPU token's slot and
# the sleep guard's lifetime pipe, so the three are free only once it is gone; and it runs as the
# children of Fresh_process do, without a single OCANNL_ variable. Beside it, in the same worktree
# and on the same box, runs somebody else's process, whose token differs by one character. A second
# lane loses its connection (ssh's own 255) and is over before the cancellation.
# Linux alone: a leg's box is Linux, and what is selected is read from its /proc.
#
# No process here outlives the harness, and none is ended by its pid: each runs only while its
# case's marker file is there (bin/lasting), so removing $tmp ends it, whenever it started and
# whatever it ignores, and a leg's own shells and its guard end with it. The records under $tmp/own
# (bin/own: a pid and its start time) only answer whether a process is still there. A harness that
# is itself SIGKILLed leaves them to their limit.
proc_start() { # pid
  local stat
  { read -r stat <"/proc/$1/stat"; } 2>/dev/null || return 1
  printf '%s\n' "${stat##*) }" | cut -d ' ' -f 20
}
proc_identity_matches() { # pid-file start-file
  [ -s "$1" ] && [ -s "$2" ] && [ "$(proc_start "$(cat "$1")")" = "$(cat "$2")" ]
}
far_alive() { proc_identity_matches "$tmp/own/$1.pid" "$tmp/own/$1.start" && pid_alive "$(cat "$tmp/own/$1.pid")"; }
far_gone() { ! far_alive "$1"; }
far_is_lasting() { [ "$(cat "/proc/$1/comm" 2>/dev/null)" = lasting ]; }
far_lasting() { far_alive "$1" && far_is_lasting "$(cat "$tmp/own/$1.pid")"; }
far_until() { # command...
  local waited=0
  until "$@"; do
    [ "$waited" -lt "$wait_ticks" ] || return 1
    sleep 0.05
    waited=$((waited + 1))
  done
}
far_tool() { (. "$(dirname "$sweep")/sweep-supervisor.sh" && "$@"); }
far_sh() { TMPDIR=$tmp/far/tmp PATH=$tmp/far/bin:$PATH sh -c "$1"; }
far_over() { # marker -- its case's processes end, and are waited for
  local f
  rm -f "$1"
  for f in "$tmp"/own/*.pid; do
    f=${f##*/}
    far_until far_gone "${f%.pid}"
  done
}
flock_free() { perl -e 'use Fcntl ":flock"; open(my $h, "<", $ARGV[0]) or exit 2; exit(flock($h, LOCK_EX | LOCK_NB) ? 0 : 1)' "$1"; }
far_setup() {
  local far=$tmp/far host
  mkdir -p "$far/bin" "$far/tmp" "$tmp/own"
  for host in rog-nv-linux minix-amd-linux; do git clone -q "$origin" "$far/$host/ocannl-staging"; done
  cat >"$far/ssh" <<'EOF_SSH'
#!/usr/bin/env perl
use POSIX ();
my ($host, $cmd) = @ARGV[-2, -1];
my $far = $ENV{SWEEP_TEST_REMOTE_ROOT};
pipe(my $r, my $w) or die "pipe: $!";
my $pid = fork() // die "fork: $!";
if (!$pid) {
  POSIX::setsid();
  $SIG{PIPE} = "DEFAULT";
  POSIX::dup2(fileno($w), 1);
  @ENV{qw(HOME TMPDIR PATH SWEEP_TEST_REMOTE_HOST)} = ("$far/$host", "$far/tmp", "$far/bin:$ENV{PATH}", $host);
  exec "/bin/sh", "-c", $cmd;
  POSIX::_exit(127);
}
close $w;
while (sysread($r, my $chunk, 65536)) {
  # The rerun whose connection is to be lost has said nothing by the time its test runs.
  my $mute = -e "$far/mute" && $cmd =~ /=\$\(cat\)/;
  syswrite(STDOUT, $chunk) unless $mute;
  # The connection to minix is lost once, when its test runs, in the group of its own it leads.
  next if ($host !~ /^minix/ && !$mute) || -d "$far/lost";
  open(my $f, "<", "$far/../own/test.$host.pid") or next;
  chomp(my $test = <$f>);
  open(my $c, "<", "/proc/$test/comm") or next;
  exit 255 if <$c> eq "lasting\n" && mkdir("$far/lost");
}
waitpid($pid, 0);
exit($? & 127 ? 255 : $? >> 8);
EOF_SSH
  cat >"$far/bin/own" <<EOF_OWN
#!/bin/sh
# own NAME COMMAND...: the command, on record before it starts.
f=$tmp/own/\$1
shift
read -r stat <"/proc/\$\$/stat"
printf '%s\n' "\${stat##*) }" | cut -d ' ' -f 20 >"\$f.start"
echo "\$\$" >"\$f.tmp"
mv "\$f.tmp" "\$f.pid"
exec "\$@"
EOF_OWN
  # The interpreter by its path, so that the process is named after the script.
  cat >"$far/bin/lasting" <<EOF_LASTING
#!$(command -v perl)
# lasting MARKER [LIMIT]: runs while MARKER is there, LIMIT seconds (300) at most.
my (\$marker, \$limit) = (@ARGV, 300);
my \$end = time + \$limit;
select(undef, undef, undef, 0.05) while -e \$marker && time < \$end;
EOF_LASTING
  cat >"$far/bin/fresh" <<'EOF_FRESH'
#!/usr/bin/env perl
# fresh MARKER: lasting, as a child of Fresh_process is started and in a group of its own.
setpgrp(0, 0);
delete @ENV{grep { /^ocannl_/i } keys %ENV};
exec "lasting", @ARGV;
EOF_FRESH
  cat >"$far/bin/opam" <<'EOF_OPAM'
#!/bin/sh
live=$SWEEP_TEST_REMOTE_ROOT/live
# Where the case wants a serial rerun in flight, every dune before it is red for the environment.
case $* in
  *' -j 1 '*) ;;
  *) if [ -e "$SWEEP_TEST_REMOTE_ROOT/red" ]; then cat "$SWEEP_TEST_REMOTE_ROOT/red"; exit 1; fi ;;
esac
own "test.$SWEEP_TEST_REMOTE_HOST" fresh "$live" &
while [ -e "$live" ] && echo running; do sleep 0.05; done
EOF_OPAM
  cat >"$far/bin/systemd-inhibit" <<'EOF_INHIBIT'
#!/bin/sh
while [ "$1" != -- ]; do shift; done
shift
exec own "guard.$SWEEP_TEST_REMOTE_HOST" "$@"
EOF_INHIBIT
  chmod +x "$far/ssh" "$far/bin/"*
}
# What ends the processes of the two cases below: one that ignores TERM and is on no record ends
# when the directory of its marker is removed, and one that starts after that ends at once. Beside
# each, the same process whose marker is still there runs on.
far_marker() {
  local far=$tmp/far marker deaf_gone deaf_kept late_gone late_kept bad=
  mkdir "$far/gone" "$far/kept"
  for marker in gone kept; do
    : >"$far/$marker/live"
    sh -c 'trap "" TERM; exec "$@"' sh "$far/bin/lasting" "$far/$marker/live" 60 &
    eval "deaf_$marker=\$!"
    far_until far_is_lasting "$!"
    kill -TERM "$!"
  done
  sleep 0.2
  pid_alive "$deaf_gone" || bad="$bad; the process that is to ignore TERM did not"
  rm -rf "$far/gone"
  "$far/bin/lasting" "$far/gone/live" 60 &
  late_gone=$!
  "$far/bin/lasting" "$far/kept/live" 60 &
  late_kept=$!
  far_exited() { ! pid_alive "$1"; }
  wait_ticks=200 far_until far_exited "$deaf_gone" || bad="$bad; a TERM-deaf process on no record outlived its marker"
  wait_ticks=200 far_until far_exited "$late_gone" || bad="$bad; a process started after the clean-up ran on"
  pid_alive "$deaf_kept" || bad="$bad; a TERM-deaf process ended though its marker is there"
  pid_alive "$late_kept" || bad="$bad; a process ended though its marker is there"
  rm -f "$far/kept/live"
  wait "$deaf_gone" "$deaf_kept" "$late_gone" "$late_kept"
  [ -z "$bad" ] || printf 'sweep_harness: the marker the far side runs by%s\n' "$bad" >&2
  [ -z "$bad" ]
}
far_cancel() {
  local far=$tmp/far prefix=$tmp/far-cancel host pid rc=0 wt slots test_pid other_pid mark left bad=
  wt=$far/rog-nv-linux/ocannl-staging-worktrees/sweep
  slots=$far/rog-nv-linux/.local/state/fleet-execution-slots/rog-nv-linux
  : >"$far/live"
  SWEEP_TEST_OWN_GROUP=1 SWEEP_TEST_SSH_MODE=local SWEEP_TEST_REMOTE_DRIVER=$far/ssh \
    SWEEP_TEST_REMOTE_ROOT=$far run_sweep_args --only rog-nv:cuda --only multidev_cc --target far-cancel-probe \
    >"$prefix.out" 2>"$prefix.err" &
  pid=$!
  holder_pid=$pid
  far_until far_lasting test.rog-nv-linux
  test_pid=$(cat "$tmp/own/test.rog-nv-linux.pid")
  # The lane's own entry: under a sweep that runs this harness, that one's are in every process here.
  env | grep '^SWEEP_LEG_' >"$prefix.outer" || true
  mark=$(tr '\0' '\n' <"/proc/$test_pid/environ" | grep '^SWEEP_LEG_' | grep -vxF -f "$prefix.outer" || true)
  mark=${mark:-SWEEP_LEG_none=} # none is a red of its own below, in what is still running
  (cd "$wt" && exec env "${mark}1" "$far/bin/own" other sh -c 'exec 9>>"$1"; flock -n 9 && exec "$2" "$3"' \
    sh "$slots/slot.2" "$far/bin/lasting" "$far/live") &
  other_pid=$!
  far_until far_lasting other
  # What the case rests on: the test leads a group of its own, and the leg holds all three.
  ps -o pid=,ppid=,pgid=,sid=,args= -p "$test_pid" >"$prefix.before"
  [ "$(awk '{ print $3 }' "$prefix.before")" = "$test_pid" ]
  if flock_free "$slots/slot.1"; then false; fi
  if flock_free "$wt.lock"; then false; fi
  far_alive guard.rog-nv-linux
  far_until test -d "$far/lost"
  wait_ticks=600 far_until far_gone test.minix-amd-linux || bad="$bad; the test of a lost connection outlived its lane"

  kill -TERM "$pid"
  wait "$pid" || rc=$?
  holder_pid=
  # Every fact first, then the fixture's own processes ended, then the verdict: a red leaves nothing.
  if far_alive test.rog-nv-linux; then bad="$bad; the test outlived the sweep"; fi
  if far_alive guard.rog-nv-linux; then bad="$bad; the sleep guard outlived the sweep"; fi
  flock_free "$slots/slot.1" || bad="$bad; the GPU token is still held"
  flock_free "$wt.lock" || bad="$bad; the worktree lock is still held"
  left=$(grep -lzxF "$mark" /proc/[0-9]*/environ 2>/dev/null || true)
  [ -z "$left" ] || bad="$bad; still carrying the token: $left"
  far_alive other || bad="$bad; somebody else's process was ended"
  if flock_free "$slots/slot.2"; then bad="$bad; somebody else's slot was freed"; fi
  for host in rog-nv minix-amd; do
    grep -q "^  ${host%-amd}: what it left on $host-linux: processes ended: [1-9][0-9]*\$" "$prefix.out" ||
      bad="$bad; the sweep did not say what it ended on $host-linux"
  done
  absent 'may still be running' "$prefix.err" || bad="$bad; a box was named as unanswered"
  [ "$rc" -eq 143 ] || bad="$bad; the sweep exited $rc"
  if [ -n "$bad" ]; then
    printf 'sweep_harness: far side of a cancelled lane%s\n' "$bad" >&2
    ps -A -o pid=,ppid=,pgid=,sid=,args= | awk -v s="$(awk '{ print $4 }' "$prefix.before")" '$4 == s' |
      cut -c1-150 >&2
    replayed <"$prefix.before" >&2
    cat "$prefix.out" "$prefix.err" | replayed >&2
  fi
  far_over "$far/live"
  wait "$other_pid" || true
  [ -z "$bad" ]
}
# The same for a serial rerun in flight, whose script came on standard input (gh-ocannl-3176): what it
# started carries the leg's token as any other leg's does, and is ended with it.
far_red='File "test/dune", lines 1-4, characters 0-0:
1 | (rule
2 | (alias runtest-far-rerun)
Fatal error: exception cu_launch_kernel:
CUDA_ERROR_OUT_OF_MEMORY'
far_cancel_rerun() {
  local far=$tmp/far prefix=$tmp/far-cancel-rerun pid rc=0 wt slot bad=
  wt=$far/rog-nv-linux/ocannl-staging-worktrees/sweep
  slot=$far/rog-nv-linux/.local/state/fleet-execution-slots/rog-nv-linux/slot.1
  : >"$far/live"
  rm -f "$tmp"/own/*
  printf '%s\n' "$far_red" >"$far/red"
  SWEEP_TEST_OWN_GROUP=1 SWEEP_TEST_SSH_MODE=local SWEEP_TEST_REMOTE_DRIVER=$far/ssh \
    SWEEP_TEST_REMOTE_ROOT=$far run_sweep_args --only rog-nv:cuda --target far-rerun-probe \
    >"$prefix.out" 2>"$prefix.err" &
  pid=$!
  holder_pid=$pid
  far_until far_lasting test.rog-nv-linux || bad="$bad; the rerun's test never ran"
  if flock_free "$slot"; then bad="$bad; the rerun held no GPU token"; fi
  if flock_free "$wt.lock"; then bad="$bad; the rerun held no worktree lock"; fi
  kill -TERM "$pid"
  wait "$pid" || rc=$?
  holder_pid=
  if far_alive test.rog-nv-linux; then bad="$bad; the test outlived the sweep"; fi
  if far_alive guard.rog-nv-linux; then bad="$bad; the sleep guard outlived the sweep"; fi
  flock_free "$slot" || bad="$bad; the GPU token is still held"
  flock_free "$wt.lock" || bad="$bad; the worktree lock is still held"
  grep -q '^  rog-nv: what it left on rog-nv-linux: processes ended: [1-9][0-9]*$' "$prefix.out" ||
    bad="$bad; the sweep did not say what it ended"
  [ "$rc" -eq 143 ] || bad="$bad; the sweep exited $rc"
  if [ -n "$bad" ]; then
    printf 'sweep_harness: far side of a cancelled serial rerun%s\n' "$bad" >&2
    cat "$prefix.out" "$prefix.err" | replayed >&2
  fi
  rm -f "$far/red"
  far_over "$far/live"
  [ -z "$bad" ]
}
# A rerun whose connection is lost before it said anything may have run, so it is not reported as one
# that did not start; and its lane, on its own way out, ends what it left.
far_lost_rerun() {
  local far=$tmp/far prefix=$tmp/far-lost-rerun rc=0 bad=
  : >"$far/live"
  : >"$far/mute"
  rm -rf "$tmp"/own/* "$far/lost"
  printf '%s\n' "$far_red" >"$far/red"
  SWEEP_TEST_SSH_MODE=local SWEEP_TEST_REMOTE_DRIVER=$far/ssh SWEEP_TEST_REMOTE_ROOT=$far \
    run_sweep_args --only rog-nv:cuda --target far-rerun-probe >"$prefix.out" 2>"$prefix.err" || rc=$?
  [ -s "$tmp/own/test.rog-nv-linux.pid" ] || bad="$bad; the rerun's test never ran"
  if far_alive test.rog-nv-linux; then bad="$bad; the test outlived its lane"; fi
  grep -qx '  rog-nv/cuda: serial rerun: start not confirmed (exit 255), a stanza may have run' "$prefix.out" ||
    bad="$bad; the lost start was not reported"
  absent 'did not start' "$prefix.out" || bad="$bad; the rerun was said not to have started"
  [ "$rc" -eq 0 ] || bad="$bad; the sweep exited $rc"
  if [ -n "$bad" ]; then
    printf 'sweep_harness: a serial rerun whose connection was lost%s\n' "$bad" >&2
    cat "$prefix.out" "$prefix.err" | replayed >&2
  fi
  rm -f "$far/red" "$far/mute"
  far_over "$far/live"
  [ -z "$bad" ]
}
# The rule itself, on legs started here. Two legs run inside another, as this harness's own do in a
# sweep's suite, beside a child without OCANNL_ variables: an inner token ends its own leg alone,
# and the outer one ends the rest. A process that ignores TERM is ended too, once the grace is over.
# And a leg whose far shell comes to it only after its token was ended runs nothing, while another
# token's runs.
far_rule() {
  local token=far.${tmp##*.} legs outer_pid deaf_pid inner outer deaf late bad=
  local live=$tmp/far/rule-live
  : >"$live"
  legs="own stripped fresh $live & sh -c $(far_tool sq "$(far_tool remote_leg "$token.a" "exec own inner-a lasting $live")") &
    $(far_tool remote_leg "$token.b" "exec own inner-b lasting $live")"
  { far_sh "$(far_tool remote_leg "$token" "$legs")" || :; } 2>/dev/null & # its "Terminated" notice
  outer_pid=$!
  { far_sh "$(far_tool remote_leg "$token.deaf" "trap '' TERM; exec own deaf lasting $live")" || :; } 2>/dev/null &
  deaf_pid=$!
  for late in stripped inner-a inner-b deaf; do far_until far_lasting "$late"; done
  inner=$(far_sh "$(far_tool remote_leg_stop "$token.a" 10 10)") || true
  if far_alive inner-a || ! far_alive stripped || ! far_alive inner-b; then
    bad="$bad; an inner token did not end its own leg alone"
  fi
  outer=$(far_sh "$(far_tool remote_leg_stop "$token" 10 10)") || true
  if far_alive stripped || far_alive inner-b; then bad="$bad; the outer token missed what ran inside its leg"; fi
  deaf=$(far_sh "$(far_tool remote_leg_stop "$token.deaf" 1 10)") || true
  if far_alive deaf; then bad="$bad; a process that ignores TERM was left"; fi
  late=$(far_sh "$(far_tool remote_leg "$token.deaf" 'echo late')" || :
    far_sh "$(far_tool remote_leg "$token.other" 'echo other')")
  [ "$late" = other ] || bad="$bad; an ended token's leg ran, or another's did not: $late"
  far_over "$live"
  wait "$outer_pid" "$deaf_pid"
  case "$inner,$deaf" in
    'processes ended: 1,processes ended: 1') ;;
    *) bad="$bad; the stops said: $inner,$outer,$deaf" ;;
  esac
  [ -z "$bad" ] || printf 'sweep_harness: the rule for ending a leg%s\n' "$bad" >&2
  [ -z "$bad" ]
}
far_side() {
  case $(uname -s) in
    Linux) ;;
    *) harness_not_applicable 'a box of the sweep is Linux'; return ;;
  esac
  far_setup
  far_marker
  far_cancel
  far_cancel_rerun
  far_lost_rerun
  far_rule
}
harness_leg_run 'far-side' far_side

if harness_leg 'prune-race'; then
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
fi

if harness_leg 'credentials'; then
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
fi

if harness_leg 'box-check'; then
# The per-lane box check (gh-ocannl-1062). Every other group sweeps a ref without
# benchmarks/check-box.sh, and its lane says so. Here the fixture repository gains a stand-in that
# records its arguments and answers SWEEP_TEST_BOX_CHECK_RC: on a two-unit lane it runs ONCE, its
# GAP is the box's line, relayed with the GAP item, and both units keep the rows the suite gave.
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
fi

if harness_leg 'switch-check'; then
# The box's switch check before its first build (gh-ocannl-3208), by the live tools/switch-floors.pl
# over planted switches. The far side's, and a box behind beside one that is not, are in
# sweep_remote_fixture.sh.
commit_switch_check
plant_switch "$tmp/switch-behind" behind
plant_switch "$tmp/switch-at" at
# Behind: the box's line names the package and both commits, neither unit starts dune, and both are
# recorded as not judged, with the check's log.
: >"$calls"
switch_behind=$(SWEEP_TEST_SWITCH=$tmp/switch-behind run_sweep_args --slow --force --only cc --only metal)
switch_log=$(sed -n "s/^  m4-max: switch check: OPAM SWITCH BEHIND the swept commit -- this box's failure, not a test's; no unit runs on it -- //p" \
  <<<"$switch_behind")
[ -f "$switch_log" ]
[ "$(grep -c "^    switch-floors: binding: switch switch-behind was built from ${switch_old:0:7}, which does not contain the pinned ${switch_pinned:0:7}, and this tree needs it; " \
  <<<"$switch_behind")" -eq 1 ]
[ "$(cat "$calls")" = 'exec -- perl tools/switch-floors.pl .' ]
[ "$(grep -c "^  m4-max/[a-z]*: error (the box's opam switch is behind the swept commit; dune not started)\$" \
  <<<"$switch_behind")" -eq 2 ]
switch_record=$(sed -n 's/^run:  *//p' <<<"$switch_behind")
[ "$(awk -F '\t' '$1 == "unit" { print $3 ":" $4 ":" $5 ":" $6 }' "$switch_record")" = \
  "$(printf 'cc:error:0:%s\nmetal:error:0:%s' "$switch_log" "$switch_log")" ]
[ "$(awk -F '\t' '$1 == "run" { print $8 }' "$switch_record")" = complete ]
manifest_finished "$switch_record" complete
# At the pin: said once for the lane, ahead of the first build, and both units run.
: >"$calls"
switch_at=$(SWEEP_TEST_SWITCH=$tmp/switch-at run_sweep_args --only cc --only metal)
[ "$(grep -c 'switch check' <<<"$switch_at")" -eq 1 ]
grep -q '^  m4-max: switch check: no package behind -- ' <<<"$switch_at"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$switch_at"
grep -q '^  m4-max/metal: incremental-pass ' <<<"$switch_at"
[ "$(sed -n 1p "$calls")" = 'exec -- perl tools/switch-floors.pl .' ]
[ "$(grep -c 'switch-floors' "$calls")" -eq 1 ]
# A check that cannot run loses no unit: no opam or perl, an exit 1 that names no package, one that
# never ends, and a switch it cannot read.
for switch_case in 127:127: 1:1: hang:142:1; do
  IFS=: read -r switch_answer switch_rc switch_cap <<<"$switch_case"
  switch_unasked=$(SWEEP_TEST_SWITCH_CHECK=$switch_answer SWEEP_TEST_SWITCH_CAP=$switch_cap run_sweep)
  grep -q "^  m4-max: switch check: could not run (exit $switch_rc), units run unchecked -- " <<<"$switch_unasked"
  grep -q '^  m4-max/cc: incremental-pass ' <<<"$switch_unasked"
done
# A bound that would lift itself, or that the shell reads as octal, is refused at the start.
for switch_cap in 00 08; do
  set +e
  switch_unasked=$(SWEEP_TEST_SWITCH_CAP=$switch_cap run_sweep 2>&1)
  switch_rc=$?
  set -e
  [ "$switch_rc" -eq 2 ]
  grep -qx "sweep: OCANNL_TOOL_SWEEP_SWITCH_CAP must be a positive number of seconds, not '$switch_cap'" \
    <<<"$switch_unasked"
done
rm "$tmp/switch-at/.opam-switch/switch-state"
switch_unread=$(SWEEP_TEST_SWITCH=$tmp/switch-at run_sweep)
grep -q '^  m4-max: switch check: compared nothing, units run unchecked: no opam switch with a readable switch-state is active' \
  <<<"$switch_unread"
grep -q '^  m4-max/cc: incremental-pass ' <<<"$switch_unread"
drop_switch_check
fi

if harness_leg 'matrix'; then
# The last group: it leaves the fixture's declared boxes at a set the sweep refuses.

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
  local saved_state=$state ref
  ref=$(streak_ref "$1") || return
  shift
  state=$box_streak_state
  SWEEP_TEST_STREAK_MIN=2 run_sweep_args --ref "$ref" --force --only cc --only metal "$@"
  local rc=$?
  state=$saved_state
  return "$rc"
}
box_s1=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  run_box_streak_sweep box-1)
grep -q '^coverage streaks: CLEAR -- no streak reached 2 consecutive sweeps -- ' <<<"$box_s1"
absent '^  STREAK:' <<<"$box_s1"
box_s2=$(SWEEP_TEST_OPAM_OUT_CC=$cc_unit_log SWEEP_TEST_OPAM_OUT_METAL=$metal_unit_log \
  run_box_streak_sweep box-2 2>&1)
grep -q '^coverage streaks: ALERT -- 1 streak(s) reached 2 consecutive sweeps -- ' <<<"$box_s2"
grep -qxF '  STREAK: skipped on every box (2 consecutive sweeps): fixture.exe: environment-gated claim' \
  <<<"$box_s2"
# An incremental run does not write a skip-coverage report, so it must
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
grep -q '^coverage streaks: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps -- ' <<<"$box_s3"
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
fi

finish
