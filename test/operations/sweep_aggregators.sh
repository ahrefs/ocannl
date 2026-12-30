#!/usr/bin/env bash
# tools/aggregate-skips.sh, tools/aggregate-bypasses.sh and tools/sweep-streaks.sh by themselves,
# over records the real Verdict wrote (gh-ocannl-2603): no sweep runs and no repository is built,
# so an edit of one of the three is judged here in seconds. What tools/sweep.sh hands them, and
# what it prints of their answers, is sweep_harness.sh's.
# Run `dune build @test/operations/runtest-sweep_aggregators`, or
# `bash test/operations/sweep_aggregators.sh VERDICT_PROBE` with a built verdict_skip_probe.exe.
set -Eeuo pipefail
. "$(dirname "$0")/sweep_harness_common.sh"
here=$(cd "$(dirname "$0")" && pwd)
verdict_probe=${1:-$here/verdict_skip_probe.exe}
aggregate=$here/../../tools/aggregate-skips.sh
bypasses=$here/../../tools/aggregate-bypasses.sh
streaks=$here/../../tools/sweep-streaks.sh

# The aggregator's own contract, over records the real Verdict wrote. A unit
# with no hatched claim reached says so; a malformed hatched record, a record
# before any action header and an input with no header at all are refused
# (exit 2) rather than read as nothing bypassed, and so is a header truncated
# before its executable and directory; a newer record kind passes.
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
grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 1 streak(s) reached 2 consecutive sweeps' <<<"$unit_only_out"
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (1 of 1 bypassed, 0 checked)' \
  <<<"$unit_only_out"
absent 'UNVERIFIED' <<<"$unit_only_out"
[ "$unver_only_rc" -eq 1 ]
grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 1 streak(s) reached 2 consecutive sweeps' <<<"$unver_only_out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$unver_only_out"
absent 'unit at 100% bypass' <<<"$unver_only_out"

# Reset and inconclusive controls:
# - Intervening rounded 100% (199/200, 1 checked) clears the 100% unit streak.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-rounded-100.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt" \
  | grep -qxF 'result: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps'
# - Intervening CLEAR breaks both unit-100% and UNVERIFIED streaks.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/bypass-hit-1.txt" \
  --bypass-report "$tmp/streaks/bypass-clear.txt" \
  --bypass-report "$tmp/streaks/bypass-hit-2.txt" \
  | grep -qxF 'result: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps'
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
  | grep -qxF 'result: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps'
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
  | grep -qxF 'result: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 2 consecutive sweeps'
#   Trailing partial(POTENTIAL) on both dimensions does not alert.
"$streaks" --min-streak 2 \
  --skip-report "$tmp/streaks/skip-fail-1.txt" \
  --skip-report "$tmp/streaks/skip-fail-2.txt" \
  --skip-report "$tmp/streaks/skip-partial-both.txt" \
  | grep -qxF 'result: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 2 consecutive sweeps'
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
grep -qxF 'result: CLEAR WITH WARNINGS FOR BYPASS REPORTS ONLY -- no streak reached 3 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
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

# Machine-readable TSV summaries (gh-ocannl-2553): both aggregators emit
# TSV sidecars via --summary (including 0%-bypass checked claims in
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
grep -qxF "$(printf 'schema\t2')" "$tmp/streaks/tsv/skip-fail-1.tsv"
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
  | grep -qxF 'result: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 2 consecutive sweeps'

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
grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 1 streak(s) reached 2 consecutive sweeps' <<<"$tsv_unreached_out"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 1 of 1, m4-max/metal 1 of 1)' \
  <<<"$tsv_unreached_out"
# Negative control: the legacy .txt reports for the same 3 runs clear on
# omission because .txt lacks per-claim 0%-bypass rows.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-1.txt" \
  --bypass-report "$tmp/streaks/tsv/bypass-unreached.txt" \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-2.txt" \
  | grep -qxF 'result: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps'
# 2) 0%-bypass checked night (b=0, c=1 for that claim) clears the streak.
"$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-1.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-zero-checked.tsv" \
  --bypass-report "$tmp/streaks/tsv/bypass-unver-2.tsv" \
  | grep -qxF 'result: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps'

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

# Three parts of one commit advance each streak only once. The same reports
# before the commit row was introduced alerted on the third part.
part_dir=$tmp/streaks/parts
mkdir "$part_dir"
for i in 1 2 3; do
  part_stamp=20261226T00000${i}Z
  cp "$tmp/streaks/tsv/skip-fail-1.tsv" "$part_dir/$part_stamp-skip-coverage.tsv"
  cp "$tmp/streaks/tsv/bypass-hit-1.tsv" "$part_dir/$part_stamp-bypass-rates.tsv"
done
part_rc=0
parts_legacy=$("$streaks" --logs-dir "$part_dir") || part_rc=$?
[ "$part_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 4 streak(s) reached 3 consecutive sweeps' <<<"$parts_legacy"
for report in "$part_dir"/*.tsv; do
  printf 'commit\t%040x\n' 1 >>"$report"
done
parts_one=$("$streaks" --logs-dir "$part_dir")
grep -qxF 'result: CLEAR -- no streak reached 3 consecutive sweeps' <<<"$parts_one"

# A unit reached again in a later part contributes both parts' counts to
# the evidence, while the parts together add one to the streak.
part_rc=0
parts_combined=$("$streaks" --min-streak 2 \
  --bypass-report "$tmp/streaks/tsv/bypass-hit-1.tsv" \
  --bypass-report "$part_dir/20261226T000001Z-bypass-rates.tsv" \
  --bypass-report "$part_dir/20261226T000002Z-bypass-rates.tsv") || part_rc=$?
[ "$part_rc" -eq 1 ]
grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (4 of 4 bypassed, 0 checked)' \
  <<<"$parts_combined"
grep -qxF 'STREAK: UNVERIFIED bypassed claim (2 consecutive sweeps): verdict_skip_probe.exe: timing bound (median < 2x) (m4-max/cc 2 of 2, m4-max/metal 2 of 2)' \
  <<<"$parts_combined"

for i in 1 2; do
  { cat "$tmp/streaks/tsv/skip-zero.tsv"; printf 'commit\t%040x\n' 1; } >"$part_dir/insufficient-$i.tsv"
done
parts_insufficient=$("$streaks" --skip-report "$part_dir/insufficient-1.tsv" \
  --skip-report "$part_dir/insufficient-2.tsv" 2>"$part_dir/insufficient.err")
grep -qxF 'result: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 3 consecutive sweeps' <<<"$parts_insufficient"
[ ! -s "$part_dir/insufficient.err" ]

for i in 3 2; do
  for family in skip-coverage bypass-rates; do
    report=$part_dir/20261226T00000${i}Z-$family.tsv
    sed '$d' "$report" >"$part_dir/records"
    { cat "$part_dir/records"; printf 'commit\t%040x\n' "$i"; } >"$report"
  done
  if [ "$i" -eq 3 ]; then
    part_rc=0
    parts_two=$("$streaks" --min-streak 2 --logs-dir "$part_dir") || part_rc=$?
    [ "$part_rc" -eq 1 ]
    grep -qxF 'result: ALERT -- 4 streak(s) reached 2 consecutive sweeps' <<<"$parts_two"
    [ "$(grep -c '(2 consecutive sweeps)' <<<"$parts_two")" -eq 4 ]
  fi
done
part_rc=0
parts_three=$("$streaks" --logs-dir "$part_dir") || part_rc=$?
[ "$part_rc" -eq 1 ]
grep -qxF 'result: ALERT -- 4 streak(s) reached 3 consecutive sweeps' <<<"$parts_three"

# The parts of a split sweep are judged together (gh-ocannl-3145): each part below
# completes one of two backends on one of two boxes, so neither its backend nor
# its box matrix is complete, and it lists no finding of its own.
split_dir=$tmp/streaks/split
mkdir "$split_dir"
records_of "$verdict_probe" "$split_dir/cc-as-backend.records" cc environment-as-backend
records_of "$verdict_probe" "$split_dir/metal-pass.records" metal execute-all
split_part() { # name commit-number aggregate-args...
  local out=$split_dir/$1.tsv commit=$2 part_rc=0
  shift 2
  "$aggregate" --summary "$out" --known cc --known metal --known-box m4-max --known-box minix \
    "$@" >/dev/null || part_rc=$?
  [ "$part_rc" -le 1 ]
  printf 'commit\t%040x\n' "$commit" >>"$out"
}
# A summary as written before gh-ocannl-3145.
without_names() { # name
  awk -F '\t' '
    $1 == "schema" { print "schema\t1"; next }
    $1 != "member" && $1 != "skipped-total" && $1 != "skipped"
  ' "$split_dir/$1.tsv" >"$split_dir/$1-old.tsv"
}
split_streaks() { # min-streak name...
  local min=$1 name args=()
  shift
  for name in "$@"; do args+=(--skip-report "$split_dir/$name.tsv"); done
  split_rc=0
  split_out=$("$streaks" --min-streak "$min" "${args[@]}") || split_rc=$?
}
expect_split_alert() { # length
  [ "$split_rc" -eq 1 ]
  [ "$(grep '^STREAK:' <<<"$split_out")" = "STREAK: skipped on every box ($1 consecutive sweeps): verdict_skip_probe.exe: common environment-gated claim
STREAK: skipped on every known backend ($1 consecutive sweeps): verdict_skip_probe.exe: common unevaluated claim" ]
}
expect_split_clear() {
  [ "$split_rc" -eq 0 ]
  grep -q '^result: CLEAR FOR SKIP REPORTS ONLY -- ' <<<"$split_out"
}
cc_skip=(--run cc m4-max "$tmp/streaks/cc-skip.records")
metal_skip=(--run metal minix "$tmp/streaks/metal-skip.records")
for i in 1 2 3; do
  split_part "whole-$i" "$i" "${cc_skip[@]}" "${metal_skip[@]}"
  split_part "cc-$i" "$i" "${cc_skip[@]}"
  split_part "metal-$i" "$i" "${metal_skip[@]}"
  for name in whole cc metal; do without_names "$name-$i"; done
done
for row in 'member\tbackend\tcc\tcompleted' 'member\tbackend\tmetal\tmissing' \
  'member\tenvironment\tm4-max\tcompleted' 'member\tenvironment\tminix\tmissing' \
  'skipped-total\t2' \
  'skipped\tbackend\tverdict_skip_probe.exe\tcommon unevaluated claim' \
  'skipped\tenvironment\tverdict_skip_probe.exe\tcommon environment-gated claim'; do
  grep -qxF "$(printf "$row")" "$split_dir/cc-1.tsv"
done
absent '^finding' "$split_dir/cc-1.tsv"

# A full set of parts advances the streaks as the same runs in one sweep do.
split_streaks 3 whole-1 whole-2 whole-3
expect_split_alert 3
split_streaks 3 cc-1 metal-1 metal-2 cc-2 cc-3 metal-3
expect_split_alert 3
# With a part missing it does not, and neither does a second part over the same
# backend and box: the names decide, not the number of parts.
split_streaks 3 cc-1 metal-1 cc-2 metal-2 cc-3
expect_split_clear
cp "$split_dir/cc-3.tsv" "$split_dir/cc-3-again.tsv"
split_streaks 3 cc-1 metal-1 cc-2 metal-2 cc-3 cc-3-again
expect_split_clear
# A sweep with a missing part is inconclusive: it neither adds nor clears.
split_streaks 2 whole-1 cc-2 whole-3
expect_split_alert 2
# A part that evaluated the claims clears them, whichever part it is.
split_part metal-pass-2 2 --run metal minix "$split_dir/metal-pass.records"
split_streaks 2 whole-1 cc-2 metal-pass-2 whole-3
expect_split_clear
split_streaks 2 whole-1 metal-pass-2 cc-2 whole-3
expect_split_clear
# A box claim is environment-scoped in one part's record and backend-scoped in
# the other's. One such record is enough across parts, as it is across runs.
split_part cc-as-backend-2 2 --run cc m4-max "$split_dir/cc-as-backend.records"
split_streaks 2 whole-1 cc-as-backend-2 metal-2
expect_split_alert 2

# Old summaries and new: an old one that judged its whole matrix counts with
# split new parts. An old one without names is not known to supply the missing
# part, while new parts that cover the matrix do so beside it.
split_streaks 3 whole-1-old whole-2-old cc-3 metal-3
expect_split_alert 3
split_streaks 3 whole-1-old whole-2 cc-3 metal-3-old
expect_split_clear
split_streaks 3 whole-1-old whole-2 cc-3 metal-3-old metal-3
expect_split_alert 3
split_streaks 3 whole-1 whole-2 cc-3 whole-3-old
expect_split_alert 3
split_streaks 3 cc-1-old metal-1-old whole-2 whole-3
expect_split_clear

# Parts that disagree on what is required do not pool, even where the union of
# what they completed covers both requirements. A part that covers its own
# requirement counts, unless a part under the other evaluated the claim.
split_part metal-wider-3 3 --known hip --known-box rog-nv "${metal_skip[@]}"
split_streaks 3 whole-1 whole-2 cc-3 metal-wider-3
expect_split_clear
split_streaks 3 whole-1 whole-2 whole-3 metal-wider-3
expect_split_alert 3
split_part hip-wider-pass-3 3 --known hip --known-box rog-nv \
  --run hip rog-nv "$split_dir/metal-pass.records"
split_streaks 3 whole-1 whole-2 whole-3 hip-wider-pass-3
expect_split_clear
# So does a part that requires no box at all, which completes no box matrix.
rc=0
"$aggregate" --summary "$split_dir/no-boxes-3.tsv" --known cc --known metal \
  --run metal minix "$split_dir/metal-pass.records" >/dev/null || rc=$?
[ "$rc" -eq 0 ]
printf 'commit\t%040x\n' 3 >>"$split_dir/no-boxes-3.tsv"
split_streaks 3 whole-1 whole-2 whole-3 no-boxes-3
expect_split_clear

# The joined verdict of the latest sweep (gh-ocannl-3207) says of a sweep's parts
# what aggregate-skips.sh says of all their runs at once.
records_of "$verdict_probe" "$split_dir/metal-environment.records" metal execute-environment
split_joined() { sed -n 's/^joined //p' <<<"$split_out"; }
joined_as_whole() { # name [backend box records]...
  local name=$1 runs=() parts=() rc=0 whole joined
  shift
  while [ $# -gt 0 ]; do
    split_part "$name-$1" 9 "${required[@]}" --run "$1" "$2" "$3"
    parts+=("$name-$1")
    runs+=(--run "$1" "$2" "$3")
    shift 3
  done
  whole=$("$aggregate" --known cc --known metal --known-box m4-max --known-box minix \
    "${required[@]}" "${runs[@]}") || rc=$?
  [ "$rc" -le 1 ]
  whole=$(grep -E '^(result|environment result|FAIL|POTENTIAL): ' <<<"$whole")
  # The report of an earlier sweep, whose findings are not this one's.
  split_streaks 3 whole-1 "${parts[@]}"
  joined=$(split_joined | sed 1d)
  if [ "$joined" != "$whole" ]; then
    printf 'FAIL: %s: joined\n%s\nbut in one run\n%s\n' "$name" "$joined" "$whole" >&2
    return 1
  fi
}
cc_skips=(cc m4-max "$tmp/streaks/cc-skip.records")
metal_skips=(metal minix "$tmp/streaks/metal-skip.records")
metal_checks_one=(metal minix "$split_dir/metal-environment.records")
metal_checks_all=(metal minix "$split_dir/metal-pass.records")
# An unswept box gives the aggregator the wording the joined lines use.
required=(--unswept-box m4-pro)
joined_as_whole join-fail "${cc_skips[@]}" "${metal_skips[@]}"
# One claim every part skips; the other one part skips and the other checks.
joined_as_whole join-one "${cc_skips[@]}" "${metal_checks_one[@]}"
[ "$(split_joined)" = "skip reports: 2 (join-one-cc.tsv, join-one-metal.tsv)
result: FAIL -- 1 claim(s) skipped on every known backend
FAIL: skipped on every known backend: verdict_skip_probe.exe: common unevaluated claim
environment result: PASS -- no claim was skipped on every required sweep box" ]
[ "$split_rc" -eq 0 ]
joined_as_whole join-one-reversed "${metal_checks_one[@]}" "${cc_skips[@]}"
joined_as_whole join-pass "${cc_skips[@]}" "${metal_checks_all[@]}"
joined_as_whole join-alone "${cc_skips[@]}"
required+=(--known hip --known-box rog-nv)
joined_as_whole join-potential "${cc_skips[@]}" "${metal_skips[@]}"
joined_as_whole join-partial-one "${cc_skips[@]}" "${metal_checks_one[@]}"
joined_as_whole join-clear "${cc_skips[@]}" "${metal_checks_all[@]}"
# A part with no completed run takes nothing from what the others found.
split_part none-1 1
split_streaks 3 cc-1 metal-1 none-1
grep -qxF 'joined result: FAIL -- 1 claim(s) skipped on every known backend' <<<"$split_out"
# A sweep in one part, and one saved before the commit row, have the same lines.
split_streaks 3 cc-1 metal-1 whole-2
[ "$(split_joined | sed 1d | grep -c '^FAIL: ')" -eq 2 ]
"$streaks" --skip-report "$tmp/streaks/skip-legacy-fail.txt" >"$split_dir/legacy.out"
[ "$(sed -n 's/^joined //p' "$split_dir/legacy.out")" = "skip reports: 1 (skip-legacy-fail.txt)
result: FAIL -- 1 claim(s) skipped on every known backend
FAIL: skipped on every known backend: verdict_skip_probe.exe: common unevaluated claim
environment result: NOT AGGREGATED" ]
# Malformed history as the latest report is no verdict.
mkdir "$split_dir/malformed-latest"
cp "$split_dir/whole-1.tsv" "$split_dir/malformed-latest/20261124T050000Z-skip-coverage.tsv"
printf 'schema\t99\n' >"$split_dir/malformed-latest/20261125T050000Z-skip-coverage.tsv"
split_rc=0
split_out=$("$streaks" --logs-dir "$split_dir/malformed-latest" --up-to 20261126T050000Z \
  2>/dev/null) || split_rc=$?
[ "$split_rc" -eq 3 ]
[ "$(split_joined)" = "skip reports: 1 (20261125T050000Z-skip-coverage.tsv)
result: NOT CHECKED -- the latest skip report is malformed" ]

# A later part of the same commit can write only one kind of report. Its
# verdict must say which history it judged even when the other kind had a streak.
skip_only_dir=$tmp/streaks/skip-only-part
bypass_only_dir=$tmp/streaks/bypass-only-part
mkdir "$skip_only_dir" "$bypass_only_dir"
cp "$part_dir/"*-bypass-rates.tsv "$skip_only_dir/"
cp "$part_dir/"*-skip-coverage.tsv "$bypass_only_dir/"
{ cat "$tmp/streaks/tsv/skip-zero.tsv"; printf 'commit\t%040x\n' 3; } \
  >"$skip_only_dir/20261226T000004Z-skip-coverage.tsv"
{ cat "$tmp/streaks/tsv/bypass-zero.tsv"; printf 'commit\t%040x\n' 3; } \
  >"$bypass_only_dir/20261226T000004Z-bypass-rates.tsv"

skip_only=$("$streaks" --skip-logs-dir "$skip_only_dir" --up-to 20261226T000004Z)
if ! grep -qxF 'result: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 3 consecutive sweeps' <<<"$skip_only"; then
  printf 'FAIL: expected a skip-only verdict, got\n%s\n' "$skip_only" >&2
  exit 1
fi
grep -qxF 'bypass reports: 0' <<<"$skip_only"
absent '^STREAK:' <<<"$skip_only"
bypass_only=$("$streaks" --bypass-logs-dir "$bypass_only_dir" --up-to 20261226T000004Z)
grep -qxF 'result: CLEAR FOR BYPASS REPORTS ONLY -- no streak reached 3 consecutive sweeps' <<<"$bypass_only"
grep -qxF 'skip reports: 0' <<<"$bypass_only"
absent '^STREAK:' <<<"$bypass_only"
absent '^joined ' <<<"$bypass_only"

# The selected skip directory can contain no skip report.
part_rc=0
parts_no_skip=$("$streaks" --skip-logs-dir "$tmp/streaks/empty-dir" \
  --bypass-logs-dir "$skip_only_dir" --up-to 20261226T000003Z) || part_rc=$?
[ "$part_rc" -eq 1 ]
grep -qxF 'skip reports: 0' <<<"$parts_no_skip"
grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 2 streak(s) reached 3 consecutive sweeps' <<<"$parts_no_skip"

# A checked claim clears regardless of part order. The checked unit and hit
# unit differ here, so the unit streak survives the claim clearing.
checked_part=$part_dir/bypass-checked.tsv
{ cat "$tmp/streaks/tsv/bypass-zero-checked.tsv"; printf 'commit\t%040x\n' 3; } >"$checked_part"
first_hit=$part_dir/20261226T000001Z-bypass-rates.tsv
last_hit=$part_dir/20261226T000003Z-bypass-rates.tsv
for order in before after; do
  current_parts=(--bypass-report "$checked_part" --bypass-report "$last_hit")
  if [ "$order" = after ]; then
    current_parts=(--bypass-report "$last_hit" --bypass-report "$checked_part")
  fi
  part_rc=0
  parts_checked=$("$streaks" --min-streak 2 --bypass-report "$first_hit" "${current_parts[@]}") ||
    part_rc=$?
  [ "$part_rc" -eq 1 ]
  grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 1 streak(s) reached 2 consecutive sweeps' <<<"$parts_checked"
  grep -qxF 'STREAK: unit at 100% bypass (2 consecutive sweeps): m4-max/metal (2 of 2 bypassed, 0 checked)' \
    <<<"$parts_checked"
done

bad_commit=$part_dir/20261226T000004Z-bypass-rates.tsv
{ sed '$d' "$last_hit"; printf 'commit\tshort\n'; } >"$bad_commit"
cp "$tmp/streaks/tsv/bypass-hit-1.txt" "${bad_commit%.tsv}.txt"
part_rc=0
"$streaks" --logs-dir "$part_dir" --up-to 20261226T000004Z \
  >"$part_dir/bad.out" 2>"$part_dir/bad.err" || part_rc=$?
[ "$part_rc" -eq 2 ]
[ ! -s "$part_dir/bad.out" ]
grep -q 'expected a full commit SHA' "$part_dir/bad.err"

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
grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 2 streak(s) reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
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
grep -qxF 'result: CLEAR WITH WARNINGS FOR BYPASS REPORTS ONLY -- no streak reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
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
grep -qxF 'result: ALERT FOR BYPASS REPORTS ONLY -- 2 streak(s) reached 2 consecutive sweeps (1 malformed historical report(s) treated as inconclusive)' \
  "$tmp/streaks/mixed-family.out"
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
printf 'schema\t99\nkind\tskip-coverage\ndimension\tbackend\tcomplete\tPASS\t2\t2\t0\ndimension\tenvironment\tunavailable\tNOT_AGGREGATED\t0\t0\t0\nevaluated-total\t0\t0\n' \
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
  | awk 'BEGIN { FS = "\t" } $1 == "schema" { print "schema\t1"; next }
      $1 != "evaluated" && $1 != "member" && $1 !~ /^skipped/ { print }
      END { printf "evaluated\tverdict_skip_probe.exe\tcommon unevaluated claim\t1\n" }' \
  >"$tmp/streaks/tsv/bad-skip-eval-contradict.tsv"
# A one-backend insufficient summary with no declared boxes and one evaluation
# is valid, while changing only completed backends from 1 to 0 must fail closed
# (exit 2) because zero runs cannot carry evaluations.
"$aggregate" --summary "$tmp/streaks/tsv/skip-one-backend-eval.tsv" \
  --known cc --known metal \
  --run cc m4-max "$tmp/streaks/tsv/eval-cc-1.records" \
  >"$tmp/streaks/tsv/skip-one-backend-eval.txt"
"$streaks" --skip-report "$tmp/streaks/tsv/skip-one-backend-eval.tsv" \
  | grep -qxF 'result: CLEAR FOR SKIP REPORTS ONLY -- no streak reached 3 consecutive sweeps'
sed -e 's/^dimension	backend	insufficient	NOT_AGGREGATED	1	2	0$/dimension	backend	insufficient	NOT_AGGREGATED	0	2	0/' \
  -e 's/^member	backend	cc	completed$/member	backend	cc	missing/' \
  "$tmp/streaks/tsv/skip-one-backend-eval.tsv" >"$tmp/streaks/tsv/bad-skip-zero-run-eval.tsv"
# Several guards read the same rows, so an exit 2 alone would not say which one
# refused: each fixture is held to its own diagnostic.
expect_skip_refusal() { # fixture reason
  local file=$tmp/streaks/tsv/$1.tsv err rc=0
  err=$("$streaks" --skip-report "$file" 2>&1 >/dev/null) || rc=$?
  case "$rc $err" in
    "2 sweep-streaks: malformed skip report $file"*"$2"*) ;;
    *)
      printf 'FAIL: refusal of %s: expected exit 2 and "%s", got exit %s and:\n%s\n' "$1" "$2" "$rc" "$err" >&2
      exit 1
      ;;
  esac
}
expect_skip_refusal bad-empty 'empty file'
expect_skip_refusal bad-skip-schema 'expected schema 1 or 2 header'
expect_skip_refusal bad-skip-count 'backend finding count mismatch (expected 1, got 0)'
expect_skip_refusal bad-skip-nodim 'evaluated-total before environment dimension'
expect_skip_refusal bad-skip-noeval-total 'missing evaluated-total row'
expect_skip_refusal bad-skip-eval-sum 'evaluated count mismatch (expected 1/3, got 1/2)'
expect_skip_refusal bad-skip-eval-zero 'evaluated count must be >= 1'
expect_skip_refusal bad-skip-eval-dup "duplicate evaluated claim 'check.exe: same claim'"
expect_skip_refusal bad-skip-eval-contradict 'contradicts skip finding'
expect_skip_refusal bad-skip-zero-run-eval 'zero completed backends cannot have evaluated claims'
expect_skip_refusal bypass-hit-1 'expected kind skip-coverage'
# The rows of schema 2 are neither optional nor free to contradict the others,
# and a schema-1 summary has none of them. `whole` lists findings; `part`, one
# backend and one box of two, has only its skipped rows to say what it skipped.
cp "$split_dir/whole-1.tsv" "$tmp/streaks/tsv/whole.tsv"
cp "$split_dir/cc-1.tsv" "$tmp/streaks/tsv/part.tsv"
refuse_edited() { # name whole|part awk-program reason
  awk -F '\t' "$3" "$tmp/streaks/tsv/$2.tsv" >"$tmp/streaks/tsv/bad-$1.tsv"
  expect_skip_refusal "bad-$1" "$4"
}
refuse_edited old-schema part '$1 == "schema" { print "schema\t1"; next } { print }' \
  "unknown summary record 'member'"
refuse_edited no-member part '$1 != "member" || $3 != "metal"' \
  'backend member rows mismatch the dimension row'
refuse_edited member-state part '$1 == "member" && $3 == "metal" { sub(/missing$/, "completed") } { print }' \
  'backend member rows mismatch the dimension row'
refuse_edited twice-member part '{ print } $1 == "member" && $3 == "cc"' "duplicate backend member 'cc'"
refuse_edited unknown-state part '$3 == "metal" { sub(/missing$/, "absent") } { print }' \
  'invalid member name or state'
refuse_edited empty-member part '$3 == "metal" { sub(/metal/, "") } { print }' 'invalid member name or state'
refuse_edited late-member whole \
  '$1 == "member" && $3 == "cc" { held = $0; next } { print } $1 == "finding" && $2 == "backend" { print held }' \
  "member of 'backend' outside its dimension"
refuse_edited no-skipped-section part '$1 !~ /^skipped/' 'skipped count mismatch (expected a skipped-total row, got 0)'
refuse_edited no-skipped-total part '$1 != "skipped-total"' 'skipped row outside its section'
refuse_edited twice-skipped-total part '{ print } $1 == "skipped-total"' 'misplaced skipped-total row'
refuse_edited bad-skipped-total part '$1 == "skipped-total" { print "skipped-total\tx"; next } { print }' \
  'skipped-total row must have one integer'
refuse_edited short-skipped part '$1 != "skipped" || $2 != "backend"' 'skipped count mismatch (expected 2, got 1)'
refuse_edited twice-skipped part '{ print } $1 == "skipped" && $2 == "backend"' 'duplicate skipped claim'
refuse_edited unknown-scope part '$1 == "skipped" { sub(/\tbackend\t/, "\tsweep\t") } { print }' \
  "unknown skipped scope 'sweep'"
refuse_edited other-scope whole '$1 == "skipped" { sub(/\tbackend\t/, "\tenvironment\t") } { print }' \
  'backend findings mismatch the skipped rows'
refuse_edited other-claim whole '$1 == "skipped" && $2 == "environment" { sub(/claim$/, "clause") } { print }' \
  'environment findings mismatch the skipped rows'
refuse_edited skipped-evaluated part \
  '$1 == "evaluated-total" { print "evaluated-total\t1\t1"; print "evaluated\tverdict_skip_probe.exe\tcommon unevaluated claim\t1"; next } { print }' \
  "evaluated claim 'verdict_skip_probe.exe: common unevaluated claim' contradicts skip finding"
refuse_edited zero-run-skipped part \
  '$1 == "dimension" { sub(/\t1\t2\t0$/, "\t0\t2\t0") } $1 == "member" { sub(/completed$/, "missing") } { print }' \
  'zero completed backends cannot have skipped claims'
refuse_edited late-finding whole \
  '$1 == "finding" && $2 == "environment" { held = $0; next } { print } $1 == "skipped-total" { print held }' \
  'finding row after skipped or evaluated section'
refuse_edited late-dimension part '{ print } $1 == "dimension" { held = $0 } $1 == "skipped-total" { print held }' \
  'dimension row after skipped or evaluated section'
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
  local want=$1 got=0 output
  shift
  output=$("$@" 2>&1) || got=$?
  if [ "$got" -ne "$want" ]; then
    printf 'expect_rc: expected exit %s, got %s for' "$want" "$got" >&2
    printf ' %q' "$@" >&2
    printf '\n' >&2
    replayed <<<"$output" >&2
    return 1
  fi
}
expect_rc 2 "$aggregate" --summary
expect_rc 2 "$aggregate" --summary '' --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/tsv/a.tsv" --summary "$tmp/streaks/tsv/b.tsv" --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/no-such-dir/out.tsv" --known cc
expect_rc 2 "$aggregate" --summary "$tmp/streaks/tsv" --known cc
for bad_name in '' $'m4\tmax' $'m4\nmax'; do
  for bad_option in --known --known-box; do
    rc=0
    bad_err=$("$aggregate" --known cc "$bad_option" "$bad_name" 2>&1) || rc=$?
    if [ "$rc" -ne 2 ] ||
      [ "$bad_err" != "aggregate-skips: $bad_option needs a non-empty name without control characters" ]; then
      printf 'FAIL: refusal of %s %q: exit %s and:\n%s\n' "$bad_option" "$bad_name" "$rc" "$bad_err" >&2
      exit 1
    fi
  done
done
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
# Embed the forbidden CR inside the claim. At the end of the field it forms
# a CRLF line ending, which Windows awk can consume before checking the field.
printf 'OCANNL_TOOL_VERDICT_ACTION\tfoo.exe\t/tmp\t\nOCANNL_TOOL_VERDICT_SKIP\tbackend\tfoo.exe\tbad\rclaim\n' \
  >"$tmp/streaks/tsv/cr-skip.records"
printf 'OCANNL_TOOL_VERDICT_ACTION\tfoo.exe\t/tmp\t\nOCANNL_TOOL_VERDICT_CHECKED\thatch\tfoo.exe\tbad\rclaim\n' \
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


printf 'sweep record aggregators and streak checker: PASS\n'
