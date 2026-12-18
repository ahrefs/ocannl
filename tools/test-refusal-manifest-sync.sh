#!/usr/bin/env bash
# Hermetic tests for tools/refusal-manifest-sync.sh's run-and-promote loop and its offers
# (gh-ocannl-1571).
#
#   tools/test-refusal-manifest-sync.sh          # run every leg
#   tools/test-refusal-manifest-sync.sh --keep   # keep the scratch directory
#   tools/test-refusal-manifest-sync.sh --only '^2:'
#
# The subject is copied into a scratch repository of each leg's own -- it resolves its repository
# as `dirname $0/..` -- beside stand-ins for everything it calls: a `dune` on PATH whose engine
# prints a canned plan and records the `--offers` call, a tools/test-run.sh that "runs" goldens
# by computing each one's output from the scratch tree and records dune's promotion list as a real
# run directory does, and a tools/promote.sh that copies a correction over its golden. So the loop
# is pinned on the shapes it must handle -- a chain whose second correction appears only after the
# first is promoted, a diff that never settles, a failure no promotion settles, a correction
# outside its goldens -- without a dune build, and with nothing of this repository touched. The
# engine's own planning and the offer lines it reads are the OCaml tests'
# (refusal_manifest_sync_cases, refusal_control_scan_cases).
#
# Legs:
#   1. a two-step correction chain converges in ONE invocation: both goldens promoted, a round
#      each, and the third run passes (exit 0).
#   2. the negative control: the same chain under `--rounds 2` -- the loop before gh-ocannl-1571,
#      run, promote, run -- is STALE (exit 3), naming the golden still corrected.
#   3. a diff that never settles stops at the bound, five runs by default, STALE.
#   4. a failure with no correction to promote is explained, exits with the run's status, and
#      promotes nothing.
#   5. a correction dune lists outside the sync's goldens is named and never promoted.
#   6. the first run is forced and the later ones are not, and every run's log reaches the offers,
#      through a `dune exec --no-build`: a build there would replace dune's promotion list.
#   7. --rounds refuses anything but a number of at least 2, before anything runs.
#   8. a plan naming no golden runs nothing and hands nothing to the offers.
#   9. --accept-offer hands the engine its KEY=CLAIM as ONE argument, spaces and `=` in the claim
#      and all, and refuses a missing one before anything runs (gh-ocannl-1840).
#   10. a scanner with two goldens (including an alias whose name differs from `runtest-<stem>`,
#      and two goldens under one alias) runs each alias once and promotes every golden.
#   11. engine usage refusals (exit 64) are distinguished from engine crashes (exit 2) for both the
#      plan step and `--offers`.
#   1b. leg 1 under the host's /bin/bash, which on macOS is Bash 3.2: an empty array expanded under
#      `set -u` is an unbound variable there, which ended the second round. Not applicable
#      (gh-ocannl-1839) where the probe sees that /bin/bash expand one, as Bash 4.4 on does (CI's
#      Ubuntu): the failure it pins cannot occur there, and a skip would be coverage lost.
#   1c. the negative control of that probe: only a bash that expanded the empty array makes 1b not
#      applicable; one that refused it, answered otherwise or is missing leaves 1b to run.

set -u

. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/refusal-manifest-sync.sh"
[ -f "$SRC" ] || { echo "no $SRC" >&2; exit 2; }
harness_require git
harness_scratch "test-refusal-manifest-sync"

echo "testing $SRC"

# A scratch repository REPO with the subject, what it sources, and the stand-ins. SCENARIO is the
# body of `outputs`, sourced by the stand-in runner on each run with ROUND set: it writes each
# golden's output to out/<golden path>.
fixture() { # REPO SCENARIO PLAN
  local repo=$1
  mkdir -p "$repo/tools" "$repo/stubs" "$repo/test/support" "$repo/test/operations" "$repo/runs" \
    "$repo/out/test/operations"
  cp "$SRC" "$repo/tools/refusal-manifest-sync.sh"
  cp "$HERE/credential-env.sh" "$repo/tools/credential-env.sh"
  echo '(* manifest *)' >"$repo/test/support/refusal_control_manifest.ml"
  printf '%s\n' "$2" >"$repo/scenario"
  printf '%s' "$3" >"$repo/plan"
  echo 0 >"$repo/round"
  cat >"$repo/stubs/dune" <<'STUB'
#!/usr/bin/env bash
repo=$(cd "$(dirname "$0")/.." && pwd)
echo "dune $*" >>"$repo/calls"
case $1 in
  build) exit 0 ;;
  exec)
    shift
    while [ "$1" != -- ]; do shift; done
    shift
    if [ "${1-}" = --offers ]; then
      shift; echo "offers $*" >>"$repo/calls"
      [ -z "${OFFERS_STDERR-}" ] || printf '%s\n' "$OFFERS_STDERR" >&2
      exit "${OFFERS_RC:-0}"
    fi
    printf '%s\n' "$@" >"$repo/engine-args"
    [ -z "${ENGINE_STDERR-}" ] || printf '%s\n' "$ENGINE_STDERR" >&2
    if [ "${ENGINE_RC:-0}" != 0 ]; then exit "$ENGINE_RC"; fi
    cat "$repo/plan" ;;
esac
STUB
  cat >"$repo/tools/test-run.sh" <<'STUB'
#!/usr/bin/env bash
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo" || exit 2
if [ "$1" = paths ]; then echo "$repo/runs/$(cat round)"; exit 0; fi
echo "test-run $*" >>calls
ROUND=$(($(cat round) + 1))
echo "$ROUND" >round
run=runs/$ROUND
mkdir -p "$run"
echo "run $ROUND" >"$run/log"
. ./scenario
: >"$run/promotions"
rc=0
for out in $(cd out && find . -type f | LC_ALL=C sort); do
  path=${out#./}
  cmp -s "out/$path" "$path" 2>/dev/null && continue
  echo "$path" >>"$run/promotions"
  rc=1
done
[ -f "$run/fail" ] && rc=1
exit $rc
STUB
  cat >"$repo/tools/promote.sh" <<'STUB'
#!/usr/bin/env bash
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo" || exit 2
echo "promote $*" >>calls
for path; do cp "out/$path" "$path"; done
STUB
  chmod +x "$repo/stubs/dune" "$repo/tools/test-run.sh" "$repo/tools/promote.sh"
}

sync() { # REPO [ARGS...] -- runs the subject, its output in REPO/stdout, status in REPO/rc
  local repo=$1
  shift
  (cd "$repo" && PATH="$repo/stubs:$PATH" ${SUBJECT_BASH:-bash} tools/refusal-manifest-sync.sh "$@" >stdout 2>&1)
  echo $? >"$repo/rc"
}

two_goldens='rerun: @test/operations/runtest-scanner
rerun: @test/operations/runtest-audit
'
# The scanner's golden gains a marker; the audit's output is what it reads of the scanner's golden,
# so its correction appears only once the scanner's is promoted.
chain='echo "marker: new" >out/test/operations/scanner.expected
{ echo "audit saw:"; cat test/operations/scanner.expected; } >out/test/operations/audit.expected'
seed_chain() { # REPO
  echo "marker: old" >"$1/test/operations/scanner.expected"
  printf 'audit saw:\nmarker: old\n' >"$1/test/operations/audit.expected"
}

leg_1() {
  local r=$TMP/1${SUBJECT_BASH:+b} label="1${SUBJECT_BASH:+b}: a two-step correction chain converges in one invocation${SUBJECT_BASH:+ under $SUBJECT_BASH}"
  fixture "$r" "$chain" "$two_goldens"
  seed_chain "$r"
  sync "$r"
  if [ "$(cat "$r/rc")" = 0 ] && [ "$(cat "$r/round")" = 3 ] &&
    grep -qx 'promote test/operations/scanner.expected' "$r/calls" &&
    grep -qx 'promote test/operations/audit.expected' "$r/calls" &&
    grep -q 'round 1: promoting test/operations/scanner.expected' "$r/stdout" &&
    grep -q 'round 2: promoting test/operations/audit.expected' "$r/stdout" &&
    printf 'audit saw:\nmarker: new\n' | cmp -s - "$r/test/operations/audit.expected"; then
    report 0 "$label"
  else
    report 1 "$label" "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '1: a two-step correction chain converges in one invocation' leg_1

# Whether BASH can show what leg 1b pins: prints `expands` when it expanded an empty array under
# `set -u`, which Bash before 4.4 refuses as an unbound variable. That answer alone makes 1b not
# applicable; any other -- the refusal, a missing BASH, a crash -- leaves 1b to run, so a probe that
# cannot tell never drops the leg.
empty_array_probe() { # BASH
  "$1" -uc 'a=(); : "${a[@]}"; echo expands' 2>/dev/null
}
leg_1b() {
  local version
  if [ "$(empty_array_probe /bin/bash)" = expands ]; then
    version=$(/bin/bash -c 'echo "$BASH_VERSION"' 2>/dev/null)
    harness_not_applicable "the host's /bin/bash (Bash ${version:-of unknown version}) expands an empty array under set -u, so the Bash 3.2 failure this leg pins cannot occur here"
    return
  fi
  SUBJECT_BASH=/bin/bash leg_1
}
harness_leg_run "1b: the chain converges under the host's /bin/bash" leg_1b

leg_1c() {
  local d=$TMP/1c ok=1 want=
  mkdir -p "$d"
  # Stand-ins for the answers a /bin/bash gives: Bash 3.2's refusal, an answer of nothing.
  printf '#!/bin/sh\necho "sh: a[@]: unbound variable" >&2\nexit 1\n' >"$d/refuses"
  printf '#!/bin/sh\nexit 0\n' >"$d/silent"
  chmod +x "$d/refuses" "$d/silent"
  for stand_in in "$d/refuses" "$d/silent" "$d/missing"; do
    [ "$(empty_array_probe "$stand_in")" != expands ] || ok=0
  done
  # And the bash running this harness, whose version says what the probe must answer.
  if [ "${BASH_VERSINFO[0]}" -gt 4 ] || { [ "${BASH_VERSINFO[0]}" = 4 ] && [ "${BASH_VERSINFO[1]}" -ge 4 ]; }; then
    want=expands
  fi
  [ "$(empty_array_probe "$BASH")" = "$want" ] || ok=0
  if [ "$ok" = 1 ]; then
    report 0 "1c: only a bash that expanded the empty array makes 1b not applicable (negative control)"
  else
    report 1 "1c: only a bash that expanded the empty array makes 1b not applicable (negative control)" \
      "the probe answered a refusing, silent or missing bash, or $BASH ($BASH_VERSION), wrongly"
  fi
}
harness_leg_run '1c: only a bash that expanded the empty array makes 1b not applicable' leg_1c

leg_2() {
  local r=$TMP/2
  fixture "$r" "$chain" "$two_goldens"
  seed_chain "$r"
  sync "$r" --rounds 2
  if [ "$(cat "$r/rc")" = 3 ] && [ "$(cat "$r/round")" = 2 ] &&
    grep -q 'STALE: after 2 runs' "$r/stdout" && grep -qx '  test/operations/audit.expected' "$r/stdout" &&
    ! grep -qx 'promote test/operations/audit.expected' "$r/calls"; then
    report 0 "2: the same chain run, promoted and run once more is left stale (negative control)"
  else
    report 1 "2: the same chain run, promoted and run once more is left stale (negative control)" \
      "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '2: the same chain run, promoted and run once more is left stale' leg_2

leg_3() {
  local r=$TMP/3
  fixture "$r" 'echo "run $ROUND" >out/test/operations/scanner.expected' \
    'rerun: @test/operations/runtest-scanner
'
  echo seed >"$r/test/operations/scanner.expected"
  sync "$r"
  if [ "$(cat "$r/rc")" = 3 ] && [ "$(cat "$r/round")" = 5 ] &&
    [ "$(grep -c '^promote ' "$r/calls")" = 4 ] && grep -q 'STALE: after 5 runs' "$r/stdout"; then
    report 0 "3: a diff that never settles stops at five runs, stale"
  else
    report 1 "3: a diff that never settles stops at five runs, stale" "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '3: a diff that never settles stops at the bound' leg_3

leg_4() {
  local r=$TMP/4
  fixture "$r" 'touch "$run/fail"' "$two_goldens"
  sync "$r"
  if [ "$(cat "$r/rc")" = 1 ] && [ "$(cat "$r/round")" = 1 ] && ! grep -q '^promote' "$r/calls" &&
    grep -q 'round 1 failed with no correction of its goldens to promote' "$r/stdout"; then
    report 0 "4: a failure no promotion settles is explained, with the run's status"
  else
    report 1 "4: a failure no promotion settles is explained, with the run's status" \
      "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '4: a failure no promotion settles is explained' leg_4

leg_5() {
  local r=$TMP/5
  fixture "$r" 'echo corrected >out/test/operations/other.expected' "$two_goldens"
  echo stale >"$r/test/operations/other.expected"
  sync "$r"
  if [ "$(cat "$r/rc")" = 1 ] && ! grep -q '^promote' "$r/calls" &&
    grep -q 'correction of test/operations/other.expected, outside the goldens' "$r/stdout" &&
    [ "$(cat "$r/test/operations/other.expected")" = stale ]; then
    report 0 "5: a correction outside the sync's goldens is named, never promoted"
  else
    report 1 "5: a correction outside the sync's goldens is named, never promoted" \
      "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '5: a correction outside the goldens is named, never promoted' leg_5

leg_6() {
  local r=$TMP/6
  fixture "$r" "$chain" "$two_goldens"
  seed_chain "$r"
  sync "$r"
  local runs logs
  # The subject names its runs by the stand-in's `pwd`, which normalizes the scratch path.
  logs=$(cd "$r/runs" && pwd)
  runs=$(grep '^test-run run build' "$r/calls")
  if [ "$(printf '%s\n' "$runs" | grep -c -- ' --force ')" = 1 ] &&
    printf '%s\n' "$runs" | head -1 | grep -q -- 'build --force @test/operations/runtest-scanner' &&
    grep -qx "offers $logs/1/log $logs/2/log $logs/3/log" "$r/calls" &&
    grep -q '^dune exec --no-build .* -- --offers ' "$r/calls"; then
    report 0 "6: the first run alone is forced, and every run's log reaches the offers"
  else
    report 1 "6: the first run alone is forced, and every run's log reaches the offers" "see $r"
  fi
}
harness_leg_run '6: the first run alone is forced, every log reaches the offers' leg_6

leg_7() {
  local r=$TMP/7 bad ok=1
  fixture "$r" "$chain" "$two_goldens"
  for bad in 1 0 x ''; do
    rm -f "$r/calls"
    sync "$r" --rounds "$bad"
    [ "$(cat "$r/rc")" = 2 ] && [ ! -e "$r/calls" ] || ok=0
  done
  rm -f "$r/calls"
  sync "$r" --rounds
  [ "$(cat "$r/rc")" = 2 ] && [ ! -e "$r/calls" ] || ok=0
  if [ "$ok" = 1 ]; then
    report 0 "7: --rounds refuses anything but a number of at least 2, before anything runs"
  else
    report 1 "7: --rounds refuses anything but a number of at least 2, before anything runs" "see $r"
  fi
}
harness_leg_run '7: --rounds refuses a bad bound before anything runs' leg_7

leg_8() {
  local r=$TMP/8
  fixture "$r" "$chain" 'nothing to sync
'
  sync "$r"
  if [ "$(cat "$r/rc")" = 0 ] && ! grep -q '^test-run\|^offers' "$r/calls"; then
    report 0 "8: a plan naming no golden runs nothing"
  else
    report 1 "8: a plan naming no golden runs nothing" "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '8: a plan naming no golden runs nothing' leg_8

leg_9() {
  local r=$TMP/9 offer='scan.ml:0123=a claim, with spaces = and more' ok=1
  fixture "$r" "$chain" 'nothing to sync
'
  sync "$r" --dry-run --accept-offer "$offer"
  [ "$(cat "$r/rc")" = 0 ] &&
    printf -- '--dry-run\n--accept-offer\n%s\n' "$offer" | cmp -s - "$r/engine-args" || ok=0
  rm -f "$r/calls" "$r/engine-args"
  sync "$r" --accept-offer
  [ "$(cat "$r/rc")" = 2 ] && [ ! -e "$r/calls" ] && grep -q 'needs KEY=CLAIM' "$r/stdout" || ok=0
  if [ "$ok" = 1 ]; then
    report 0 "9: --accept-offer reaches the engine as one argument, and a missing one refuses"
  else
    report 1 "9: --accept-offer reaches the engine as one argument, and a missing one refuses" "see $r"
  fi
}
harness_leg_run '9: --accept-offer reaches the engine as one argument' leg_9

leg_10() {
  local r=$TMP/10 plan scenario runs
  plan='rerun: @test/operations/runtest-scanner
rerun: @test/operations/runtest-scanner-drifted test/operations/scanner_drifted.expected
rerun: @test/operations/runtest-scanner-drifted test/operations/scanner_extra.expected
rerun: @test/operations/runtest-audit
'
  scenario='echo "primary: new" >out/test/operations/scanner.expected
echo "drifted: new" >out/test/operations/scanner_drifted.expected
echo "extra: new" >out/test/operations/scanner_extra.expected
{ echo "audit saw:"; cat test/operations/scanner.expected; } >out/test/operations/audit.expected'
  fixture "$r" "$scenario" "$plan"
  echo "primary: old" >"$r/test/operations/scanner.expected"
  echo "drifted: old" >"$r/test/operations/scanner_drifted.expected"
  echo "extra: old" >"$r/test/operations/scanner_extra.expected"
  printf 'audit saw:\nprimary: old\n' >"$r/test/operations/audit.expected"
  sync "$r"
  runs=$(grep '^test-run run build' "$r/calls")
  if [ "$(cat "$r/rc")" = 0 ] && [ "$(cat "$r/round")" = 3 ] &&
    grep -q 'refusal-manifest-sync.sh: running 3 alias(es) for 4 golden(s)' "$r/stdout" &&
    printf '%s\n' "$runs" | head -1 |
      grep -qx 'test-run run build --force @test/operations/runtest-scanner @test/operations/runtest-scanner-drifted @test/operations/runtest-audit' &&
    grep -q '^promote .*test/operations/scanner\.expected' "$r/calls" &&
    grep -q '^promote .*test/operations/scanner_drifted\.expected' "$r/calls" &&
    grep -q '^promote .*test/operations/scanner_extra\.expected' "$r/calls" &&
    grep -qx 'promote test/operations/audit.expected' "$r/calls" &&
    ! grep -q 'outside the goldens' "$r/stdout" &&
    [ "$(cat "$r/test/operations/scanner_drifted.expected")" = "drifted: new" ] &&
    [ "$(cat "$r/test/operations/scanner_extra.expected")" = "extra: new" ] &&
    printf 'audit saw:\nprimary: new\n' | cmp -s - "$r/test/operations/audit.expected"; then
    report 0 "10: a scanner with two goldens runs every diff alias once and promotes every golden"
  else
    report 1 "10: a scanner with two goldens runs every diff alias once and promotes every golden" \
      "see $r (rc $(cat "$r/rc"))"
  fi
}
harness_leg_run '10: a scanner with two goldens runs and promotes every golden' leg_10

leg_11() {
  local r=$TMP/11 ok=1
  fixture "$r" "$chain" "$two_goldens"
  seed_chain "$r"
  ENGINE_RC=64 ENGINE_STDERR='refusal-manifest-sync: unknown argument --bogus' sync "$r" --bogus
  [ "$(cat "$r/rc")" = 64 ] && grep -qF 'unknown argument --bogus' "$r/stdout" &&
    ! grep -qF 'engine failed unexpectedly' "$r/stdout" && ! grep -q '^test-run' "$r/calls" || ok=0
  rm -f "$r/calls"
  ENGINE_RC=2 ENGINE_STDERR='Fatal error: exception Failure("boom")' sync "$r"
  [ "$(cat "$r/rc")" = 2 ] && grep -qF 'refusal-manifest-sync.sh: engine failed unexpectedly (exit 2)' "$r/stdout" &&
    ! grep -q '^test-run' "$r/calls" || ok=0
  fixture "$r/offers-64" "$chain" "$two_goldens"
  seed_chain "$r/offers-64"
  OFFERS_RC=64 OFFERS_STDERR='refusal-manifest-sync: no run log /missing' sync "$r/offers-64"
  [ "$(cat "$r/offers-64/rc")" = 64 ] && grep -qF 'no run log /missing' "$r/offers-64/stdout" &&
    ! grep -qF 'engine failed unexpectedly' "$r/offers-64/stdout" || ok=0
  fixture "$r/offers-2" "$chain" "$two_goldens"
  seed_chain "$r/offers-2"
  OFFERS_RC=2 OFFERS_STDERR='Fatal error: exception Failure("boom")' sync "$r/offers-2"
  [ "$(cat "$r/offers-2/rc")" = 2 ] &&
    grep -qF 'refusal-manifest-sync.sh: --offers engine failed unexpectedly (exit 2)' "$r/offers-2/stdout" || ok=0
  if [ "$ok" = 1 ]; then
    report 0 "11: wrapper distinguishes engine usage refusal (64) from engine crash (2) on plan and --offers"
  else
    report 1 "11: wrapper distinguishes engine usage refusal (64) from engine crash (2) on plan and --offers" "see $r"
  fi
}
harness_leg_run '11: wrapper distinguishes engine usage refusal (64) from engine crash (2)' leg_11

finish
