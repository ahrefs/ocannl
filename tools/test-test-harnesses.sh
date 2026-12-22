#!/usr/bin/env bash
# Opposing controls for the aggregate: run all selected members, preserve
# failures, select the CI groups, hold a strict run to its list of expected
# skips, run the CI shell job's own check (--ci-shell) with that job's
# absences, hold its hidden-dune list to the skips the hidden dune caused,
# run the real-dune job's check (--ci-real-dune) on the selected legs alone,
# pass a leg declared not applicable with no list naming it while an unlisted
# skip beside it is still refused,
# refuse arguments (or a malformed list) before executing work, take the
# fleet's run-time slot through the shared probe (gh-ocannl-1576), and run
# exactly what a change reaches (--affected, with the real `affected
# --harnesses` on a fixture change reaching two members).
# --jobs runs members beside one another and prints each one's output whole,
# in the manifest's order (gh-ocannl-2002).
# Bash missing-command diagnostics fail the member at either width.
# The timing file is checked against only complete rows for the commands the
# fixture selects, with decimal elapsed seconds and the member's exit status.
# Serial relays are owned directly by the dispatcher, drain within a bound
# after ordinary completion, and leave no relay behind on TERM to the
# dispatcher PID alone, in both ordinary serial and --ci-real-dune runs.
# Automatic mutant-anchor self-check (gh-ocannl-2967): under --affected
# --since BASE, edits to mutant anchors in tools/test-affected-tests.sh or
# anchored lines in tools/affected-tests.sh add a targeted --self-check --only
# leg, while unrelated edits add nothing extra.
# The modern-PATH witness is gated separately; aggregate controls remain ungated.
# Usage: tools/test-test-harnesses.sh [--keep|--help]
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
. "$here/../scripts/harness-support.sh"
. "$here/../scripts/process-group.sh"
harness_args "$@"
harness_require python3 perl git
harness_scratch test-harnesses
# No run reaches this host's fleet: the subject's slot (gh-ocannl-1576) is
# driven by the fake fleet-worker.sh below, in the slot legs alone.
export OCANNL_TOOL_FLEET_WORKER=none
fixture="$TMP/repository with spaces"
mkdir -p "$fixture/tools"
fixture=$(CDPATH= cd -- "$fixture" && pwd)
cp "$here/test-harnesses.sh" "$here/fleet-worker-candidates.sh" "$fixture/tools/"
subject="$fixture/tools/test-harnesses.sh"
# The fixture runs its env shebang through PATH, independently of our Bash.
subject_bash=$(command -v bash)
expected_member_bash=$subject_bash
system_bash_version=$(/bin/bash -c 'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"' 2>/dev/null)
if [ "$system_bash_version" = 3.2 ]; then
  expected_member_bash=/bin/bash
fi
expected_member_version=$("$expected_member_bash" -c 'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"')
# Derive the subject's Darwin fallback list once rather than restating it.
eval "$(sed -n '/^darwin_mawk_fallbacks=/p' "$subject")"
host_mawk_path=$(type -P mawk 2>/dev/null || :)
host_mawk=
if [ -n "$host_mawk_path" ] && [ -f "$host_mawk_path" ] && [ -x "$host_mawk_path" ]; then
  case $host_mawk_path in
    /*) host_mawk=$host_mawk_path ;;
    *) host_mawk=$(CDPATH= cd -- "$(dirname -- "$host_mawk_path")" && pwd)/${host_mawk_path##*/} ;;
  esac
else
  for cand in ${darwin_mawk_fallbacks[@]+"${darwin_mawk_fallbacks[@]}"}; do
    if [ -f "$cand" ] && [ -x "$cand" ]; then host_mawk=$cand; break; fi
  done
fi
expected_member_awk=
if [ "$(uname -s 2>/dev/null)" = Darwin ]; then
  expected_member_awk=$host_mawk
  case $host_mawk_path in
    ''|/*) ;;
    *)
      # Keep a relative-PATH mawk reachable after `run()` changes cwd to `$TMP`.
      mkdir -p "$TMP/host-mawk-bin"
      host_mawk_bin=$(CDPATH= cd -- "$TMP/host-mawk-bin" && pwd)
      ln -s "$host_mawk" "$host_mawk_bin/mawk"
      export PATH="$host_mawk_bin:$PATH"
      expected_member_awk=$host_mawk_bin/mawk ;;
  esac
fi
expected_member_banner="$expected_member_version $expected_member_bash${expected_member_awk:+; awk $expected_member_awk}"
# Empty arrays under nounset changed at 4.4, independently of the 3.2 leg.
empty_array_expands() { # MAJOR.MINOR
  case $1 in [0-3].*|4.[0-3]) return 1 ;; *) return 0 ;; esac
}
empty_array_rc=0
empty_array_expands "$expected_member_version" || empty_array_rc=1
# Derive fixture membership through the public interface, rather than keeping
# another list that would go stale as CI gains a harness.
"$subject" --list >"$TMP/all" || exit 2
"$subject" --shell --list >"$TMP/shell" || exit 2
"$subject" --toolchain --list >"$TMP/toolchain" || exit 2
"$subject" --promotion --list >"$TMP/promotion" || exit 2
[ -s "$TMP/shell" ] && [ -s "$TMP/toolchain" ] && [ -s "$TMP/promotion" ] || exit 2
cat "$TMP/shell" "$TMP/toolchain" "$TMP/promotion" | sort >"$TMP/groups"
sort "$TMP/all" >"$TMP/sorted"
if cmp -s "$TMP/groups" "$TMP/sorted" \
   && [ "$(sort -u "$TMP/all" | wc -l)" -eq "$(wc -l <"$TMP/all")" ]; then
  report 0 'groups partition the complete list without duplicates'
else report 1 'groups partition the complete list without duplicates'; fi
while IFS= read -r script; do
  mkdir -p "$fixture/$(dirname "$script")"
  cat >"$fixture/$script" <<'STUB'
#!/usr/bin/env bash
name=${0#"$FIXTURE/"}
printf '%s\n' "$name" >>"$RECORD"
[ "$PWD" = "$FIXTURE" ] || exit 90
[ -z "${OCANNL_TOOL_HARNESS_SUBJECT+x}" ] || exit 91
[ -z "${OCANNL_TOOL_HARNESS_TIMINGS_FILE+x}" ] || exit 92
[ "$name" != "${DELAY_MEMBER:-}" ] || sleep 1
if [ -n "${BARRIER:-}" ]; then
  # Passed only beside another member: two of them here at once, ever.
  : >"$BARRIER/$$"
  i=0
  while [ "$(ls "$BARRIER" | wc -l)" -lt 2 ]; do
    i=$((i + 1))
    [ "$i" -lt 60 ] || exit 9
    sleep 0.05
  done
fi
[ -z "${ECHO_NAME:-}" ] || echo "ran $name"
# Held until stopped: a TERM ends it as a harness's cleanup trap would.
if [ "$name" = "${HOLD_MEMBER:-}" ]; then trap 'exit 143' TERM; while :; do sleep 0.1; done; fi
[ "$name" != "${TERM_DISPATCHER_MEMBER:-}" ] || kill -TERM "$PPID"
[ -z "${SLOT_RECORD:-}" ] || printf '%s slot=%s\n' "$name" "${FAKE_SLOT_HELD-none}" >>"$SLOT_RECORD"
if [ -n "${ENV_RECORD:-}" ]; then
  wake=unset
  [ -z "${OCANNL_TOOL_SWEEP_WAKE_LAB+x}" ] || { wake=present; [ -e "$OCANNL_TOOL_SWEEP_WAKE_LAB" ] || wake=absent; }
  printf '%s no-dune=%s fleet=%s wake-lab=%s\n' "$name" "${OCANNL_TOOL_HARNESS_NO_DUNE-unset}" \
    "${FLEET_BOXES-unset}" "$wake" >>"$ENV_RECORD"
fi
[ -z "${ARGS_RECORD:-}" ] ||
  printf '%s strict=%s args=%s\n' "$name" "${OCANNL_TOOL_HARNESS_STRICT-unset}" "$*" >>"$ARGS_RECORD"
[ -z "${ARGV_RECORD:-}" ] || { printf '%s' "$name"; printf ' [%s]' "$@"; echo; } >>"$ARGV_RECORD"
[ "$name" != "${PASS_MEMBER:-}" ] || printf 'PASS  %s\n' "$PASS_LABEL"
if [ "$name" = "${FAIL_MEMBER:-}" ]; then
  if [ -n "${FAIL_SIGNAL:-}" ]; then
    # Background launchers can inherit ignored INT; reset the member itself
    # before the real signal so the oracle is independent of that parent.
    exec perl -e '$SIG{$ARGV[0]} = "DEFAULT"; kill $ARGV[0], $$;' "$FAIL_SIGNAL"
  fi
  exit 7
fi
if [ "$name" = "${SKIP_MEMBER:-}" ]; then
  . "$SUPPORT"
  harness_args
  if [ -n "${SKIP_DUNE:-}" ]; then
    harness_real_dune || skip "$SKIP_LABEL" "$harness_dune_absent"
  else
    skip "$SKIP_LABEL" 'not on the fixture platform'
  fi
  finish
fi
if [ "$name" = "${NA_MEMBER:-}" ]; then
  . "$SUPPORT"
  harness_args
  na_leg() { harness_not_applicable 'its subject is absent from the fixture platform'; return; }
  harness_leg_run "$NA_LEG" na_leg
  [ -z "${NA_SKIP:-}" ] || skip "$SKIP_LABEL" 'not on the fixture platform'
  finish
fi
exit 0
STUB
  chmod +x "$fixture/$script"
done <"$TMP/all"
export FIXTURE="$fixture" RECORD="$TMP/record"
run() {
  : >"$RECORD"
  got=0
  (cd "$TMP" && "$subject" "$@") >"$TMP/out" 2>&1 || got=$?
}
for group in all shell toolchain promotion; do
  case $group in all) run ;; *) run "--$group" ;; esac
  if [ "$got" = 0 ] && cmp -s "$TMP/$group" "$RECORD"; then
    report 0 "$group executes every selected member from the repository root"
  else report 1 "$group executes every selected member from the repository root"; fi
done
# --member selects explicit manifest members in manifest order (gh-ocannl-2414).
mem_first=$(sed -n '1p' "$TMP/shell")
mem_second=$(sed -n '1p' "$TMP/promotion")
printf '%s\n%s\n' "$mem_first" "$mem_second" >"$TMP/want-members"
run --member "$mem_second" --member "$mem_first" --list
if [ "$got" = 0 ] && [ ! -s "$RECORD" ] && cmp -s "$TMP/want-members" "$TMP/out"; then
  report 0 '--member --list prints selected members in manifest order without running them'
else report 1 '--member --list prints selected members in manifest order without running them' "exit $got; $(cat "$TMP/out")"; fi
for width in 1 4; do
  run --member "$mem_second" --member "$mem_first" --jobs "$width"
  if [ "$width" = 1 ]; then
    cmp -s "$TMP/want-members" "$RECORD" && rec_ok=1 || rec_ok=0
  else
    diff -u <(LC_ALL=C sort "$TMP/want-members") <(LC_ALL=C sort "$RECORD") >/dev/null 2>&1 && rec_ok=1 || rec_ok=0
  fi
  awk '/^HARNESS / && $NF != "exit:" && $(NF-1) != "exit:" { print $2 }' "$TMP/out" >"$TMP/out-members"
  if [ "$got" = 0 ] && [ "$rec_ok" = 1 ] && cmp -s "$TMP/want-members" "$TMP/out-members" &&
     grep -q '^harnesses: 2 run, 0 failed$' "$TMP/out"; then
    report 0 "--member --jobs $width runs only the selected members and reports them in manifest order"
  else report 1 "--member --jobs $width runs only the selected members and reports them in manifest order" \
    "exit $got; ran $(cat "$RECORD"); headers $(cat "$TMP/out-members"); $(tail -n 3 "$TMP/out")"; fi
done
member_bad=
for bad_args in \
  '--member' \
  '--member tools/not-a-member.sh' \
  "--member $mem_first --member $mem_first" \
  "--shell --member $mem_first" \
  "--ci-shell --member $mem_first" \
  "--affected --files $mem_first --member $mem_first"; do
  # shellcheck disable=SC2086 # fixed argument probes
  run $bad_args
  { [ "$got" = 2 ] && [ ! -s "$RECORD" ]; } || member_bad="$member_bad [$bad_args: exit $got]"
done
if [ -z "$member_bad" ]; then
  report 0 '--member refuses missing, unknown, duplicate or incompatible arguments before running any member'
else report 1 '--member refuses missing, unknown, duplicate or incompatible arguments before running any member' "$member_bad"; fi
export FAIL_MEMBER
FAIL_MEMBER=$(head -n 1 "$TMP/all")
run
if [ "$got" = 1 ] && cmp -s "$TMP/all" "$RECORD" \
   && grep -q 'exit: 7' "$TMP/out" && grep -q '1 failed$' "$TMP/out"; then
  report 0 'a failing first harness stays red while every later harness runs'
else report 1 'a failing first harness stays red while every later harness runs'; fi
# A real support user with a malformed later function, rather than a stub's
# explicit failure: both dispatcher paths must count its unfinished run as red.
unset FAIL_MEMBER
malformed_member=$(head -n 1 "$TMP/shell")
cp "$fixture/$malformed_member" "$TMP/member-before-abort"
cp "$here/../scripts/harness-support.sh" "$TMP/abort-support.sh"
export ABORT_SUPPORT="$TMP/abort-support.sh"
cat >"$fixture/$malformed_member" <<'MALFORMED'
#!/usr/bin/env bash
. "$ABORT_SUPPORT"
harness_args "$@"
harness_scratch dispatcher-abort
report 0 'a leg before the abort'
broken() {
  )
}
finish
MALFORMED
for ending in malformed exit-zero; do
  if [ "$ending" = exit-zero ]; then
    sed '/broken()/,$d' "$fixture/$malformed_member" >"$TMP/early-exit-member"
    printf 'exit 0\n' >>"$TMP/early-exit-member"
    cat "$TMP/early-exit-member" >"$fixture/$malformed_member"
  fi
  for width in 1 4; do
    run --shell --jobs "$width"
    if [ "$got" = 1 ] && grep -qx 'PASS  a leg before the abort' "$TMP/out" \
       && grep -q '^aborted before finish (rc=[1-9][0-9]*)$' "$TMP/out" \
       && grep -q "^HARNESS $malformed_member exit: [1-9][0-9]*$" "$TMP/out" \
       && grep -q ' run, 1 failed$' "$TMP/out"; then
      report 0 "--jobs $width counts an $ending unfinished member as failed and shows its abort"
    else report 1 "--jobs $width counts an $ending unfinished member as failed and shows its abort" "exit $got; $(tail -n 5 "$TMP/out")"; fi
  done
done
cp "$TMP/member-before-abort" "$fixture/$malformed_member"
export FAIL_MEMBER
FAIL_MEMBER=$(head -n 1 "$TMP/all")
# A fail-fast twin must lose the continuation property, proving the oracle
# above sees the defect instead of merely observing a failing command.
head -n 1 "$TMP/all" >"$TMP/first"
python3 - "$subject" "$TMP/fail-fast.sh" <<'PY_CONTROL' || exit 2
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
anchor = '[ "$rc" = 0 ] || failures=$((failures + 1))'
assert text.count(anchor) == 1
Path(sys.argv[2]).write_text(text.replace(anchor, '[ "$rc" = 0 ] || exit 1'))
PY_CONTROL
# Keep the twin at the same tools/ depth so root resolution stays identical.
cp "$TMP/fail-fast.sh" "$fixture/tools/fail-fast.sh"
chmod +x "$fixture/tools/fail-fast.sh"
: >"$RECORD"
twin_rc=0
"$fixture/tools/fail-fast.sh" >"$TMP/twin-out" 2>&1 || twin_rc=$?
if [ "$twin_rc" = 1 ] && cmp -s "$TMP/first" "$RECORD"; then
  report 0 'the fail-fast twin loses the all-members oracle'
else report 1 'the fail-fast twin loses the all-members oracle'; fi
# Actual signals on the member preserve cancellation and suppress later work.
export FAIL_SIGNAL FAIL_MEMBER
FAIL_MEMBER=$(head -n 1 "$TMP/all")
python3 - "$subject" "$fixture/tools/continue.sh" <<'PY_INTERRUPT'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
assert '129|130|143)' in text
Path(sys.argv[2]).write_text(text.replace('129|130|143)', '250)'))
PY_INTERRUPT
chmod +x "$fixture/tools/continue.sh"
for signal in HUP INT TERM; do
  case $signal in HUP) want=129 ;; INT) want=130 ;; TERM) want=143 ;; esac
  FAIL_SIGNAL=$signal
  run
  if [ "$got" = "$want" ] && cmp -s "$TMP/first" "$RECORD" \
     && grep -q "^harnesses: interrupted (exit $want)$" "$TMP/out"; then
    report 0 "$signal stops after the interrupted member and preserves exit $want"
  else report 1 "$signal stops after the interrupted member and preserves exit $want"; fi
  : >"$RECORD"
  continuation_rc=0
  "$fixture/tools/continue.sh" >"$TMP/continuation-out" 2>&1 || continuation_rc=$?
  if [ "$continuation_rc" = 1 ] && cmp -s "$TMP/all" "$RECORD"; then
    report 0 "$signal continuation twin launches the later members and loses the interrupt oracle"
  else report 1 "$signal continuation twin launches the later members and loses the interrupt oracle"; fi
done
unset FAIL_MEMBER FAIL_SIGNAL
subject_rc=0
( export OCANNL_TOOL_HARNESS_SUBJECT=$TMP/ambient-subject
  run --shell
  exit "$got"
) || subject_rc=$?
if [ "${subject_rc:-0}" = 0 ] && cmp -s "$TMP/shell" "$RECORD"; then
  report 0 'an ambient subject cannot replace the checkout in an aggregate run'
else report 1 'an ambient subject cannot replace the checkout in an aggregate run' "exit ${subject_rc:-0}"; fi
# --expected-skips (gh-ocannl-1236): one shell member skips through the real
# harness-support.sh. Listed, the run is green and the skip counted; unlisted,
# the member is red; listed but not skipped, the tier is red; a list the
# aggregator inherited rather than was given relaxes nothing.
export SUPPORT="$here/../scripts/harness-support.sh" SKIP_MEMBER SKIP_LABEL
SKIP_MEMBER=$(head -n 1 "$TMP/shell")
SKIP_LABEL='queries: a fixture platform check'
printf '# expected\n\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$TMP/expected-listed"
printf '# nothing expected\n' >"$TMP/expected-none"
run --shell --expected-skips expected-listed
if [ "$got" = 0 ] && cmp -s "$TMP/shell" "$RECORD" \
   && grep -qxF "SKIP  $SKIP_LABEL" "$TMP/out" \
   && grep -qxF '      not on the fixture platform (expected: listed in expected-listed)' "$TMP/out" \
   && grep -q '^harnesses: [0-9]* run, 0 failed; 0 expected skip(s) did not occur$' "$TMP/out"; then
  report 0 'a listed skip is counted, from a list named relative to the caller'
else report 1 'a listed skip is counted, from a list named relative to the caller' "exit $got; $(cat "$TMP/out")"; fi
run --shell --expected-skips "$TMP/expected-none"
if [ "$got" = 1 ] && cmp -s "$TMP/shell" "$RECORD" && grep -qxF "FAIL  $SKIP_LABEL" "$TMP/out" \
   && grep -qxF "HARNESS $SKIP_MEMBER exit: 1" "$TMP/out"; then
  report 0 'an unlisted skip fails its member and the tier, every member still run'
else report 1 'an unlisted skip fails its member and the tier, every member still run' "exit $got; $(cat "$TMP/out")"; fi
(OCANNL_TOOL_HARNESS_STRICT=1 OCANNL_TOOL_HARNESS_EXPECTED_SKIPS=$TMP/expected-listed \
  OCANNL_TOOL_HARNESS_SKIP_RECORD=$TMP/ambient-record; export OCANNL_TOOL_HARNESS_STRICT \
  OCANNL_TOOL_HARNESS_EXPECTED_SKIPS OCANNL_TOOL_HARNESS_SKIP_RECORD; run --shell; exit "$got") || got=$?
if [ "$got" = 1 ] && grep -qxF "FAIL  $SKIP_LABEL" "$TMP/out"; then
  report 0 'an inherited list relaxes no strict run'
else report 1 'an inherited list relaxes no strict run' "exit $got; $(cat "$TMP/out")"; fi
SKIP_MEMBER=
run --shell --expected-skips "$TMP/expected-listed"
if [ "$got" = 1 ] && cmp -s "$TMP/shell" "$RECORD" \
   && grep -qxF "harnesses: expected skip did not occur: $(head -n 1 "$TMP/shell"): $SKIP_LABEL" "$TMP/out" \
   && grep -q '^harnesses: [0-9]* run, 0 failed; 1 expected skip(s) did not occur$' "$TMP/out"; then
  report 0 'a listed skip that no longer occurs fails the tier'
else report 1 'a listed skip that no longer occurs fails the tier' "exit $got; $(cat "$TMP/out")"; fi
# The list's three line forms are an allowlist: each other shape refuses the
# run before a member starts, naming the line.
first=$(head -n 1 "$TMP/shell")
for bad in space cr tabs empty unknown group twice; do
  case $bad in
    space) printf '%s %s\n' "$first" "$SKIP_LABEL" ;;
    cr) printf '%s\t%s\r\n' "$first" "$SKIP_LABEL" ;;
    tabs) printf '%s\t%s\tmore\n' "$first" "$SKIP_LABEL" ;;
    empty) printf '%s\t\n' "$first" ;;
    unknown) printf 'tools/no-such-harness.sh\t%s\n' "$SKIP_LABEL" ;;
    group) printf '%s\t%s\n' "$(head -n 1 "$TMP/toolchain")" "$SKIP_LABEL" ;;
    twice) printf '%s\t%s\n%s\t%s\n' "$first" "$SKIP_LABEL" "$first" "$SKIP_LABEL" ;;
  esac >"$TMP/expected-bad"
  case $bad in twice) want_line=2 ;; *) want_line=1 ;; esac
  run --shell --expected-skips "$TMP/expected-bad"
  if [ "$got" = 2 ] && [ ! -s "$RECORD" ] && grep -q "expected-bad:$want_line: " "$TMP/out"; then
    report 0 "a list line with $bad is refused before any harness executes"
  else report 1 "a list line with $bad is refused before any harness executes" "exit $got; $(cat "$TMP/out")"; fi
done
for missing in '' "$TMP/no-such-list"; do
  run --shell --expected-skips "$missing"
  if [ "$got" = 2 ] && [ ! -s "$RECORD" ]; then
    report 0 "--expected-skips '${missing##*/}' is refused before any harness executes"
  else report 1 "--expected-skips '${missing##*/}' is refused before any harness executes" "exit $got; $(cat "$TMP/out")"; fi
done
# --ci-shell (gh-ocannl-1593): the job's list from the repository, on macOS
# with the Darwin list joined to it, and every member run with dune hidden,
# FLEET_BOXES unset and the wake-lab script pointed at nothing. A stand-in
# `uname` says which platform the run is on.
mkdir -p "$TMP/uname-Linux" "$TMP/uname-Darwin"
for os in Linux Darwin; do
  printf '#!/bin/sh\necho %s\n' "$os" >"$TMP/uname-$os/uname"
  chmod +x "$TMP/uname-$os/uname"
done
# Keep fake-Darwin --ci-shell legs host-independent on Linux boxes without mawk.
if [ -z "$host_mawk" ]; then
  host_awk=$(type -P awk 2>/dev/null || echo /usr/bin/awk)
  printf '#!/bin/sh\nexec "%s" "$@"\n' "$host_awk" >"$TMP/uname-Darwin/mawk"
  chmod +x "$TMP/uname-Darwin/mawk"
fi
SKIP_MEMBER=$first
ci_list=$fixture/tools/harness-skips-ci-shell.txt darwin_list=$fixture/tools/harness-skips-ci-shell-darwin.txt
dune_list=$fixture/tools/harness-skips-ci-shell-dune.txt
printf '# dune\n' >"$dune_list"
ci_run() { # OS ARGS...: --ci-shell run from TMP on that platform, the fleet's facts ambient
  local os=$1
  shift
  : >"$TMP/env-record"
  got=0
  (PATH=$TMP/uname-$os:$PATH FLEET_BOXES='box-a box-b' OCANNL_TOOL_SWEEP_WAKE_LAB=$TMP/out \
    ENV_RECORD=$TMP/env-record; export PATH FLEET_BOXES OCANNL_TOOL_SWEEP_WAKE_LAB ENV_RECORD; run "$@"
   exit "$got") || got=$?
}
env_all() { # WANT: every member ran, each with exactly these facts
  [ "$(sed 's/ .*//' "$TMP/env-record")" = "$(cat "$TMP/shell")" ] &&
    [ "$(sed 's/^[^ ]* //' "$TMP/env-record" | sort -u)" = "$1" ]
}
printf '# job\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$ci_list"
printf '# darwin\n' >"$darwin_list"
for os in Linux Darwin; do
  ci_run "$os" --ci-shell
  if [ "$got" = 0 ] && cmp -s "$TMP/shell" "$RECORD" && env_all 'no-dune=1 fleet=unset wake-lab=absent' \
     && grep -qxF "SKIP  $SKIP_LABEL" "$TMP/out" \
     && grep -q '^harnesses: [0-9]* run, 0 failed; 0 expected skip(s) did not occur; 0 hidden-dune skip(s) misfiled$' "$TMP/out"; then
    report 0 "--ci-shell on $os runs the shell tier against the job's list with dune and the fleet tables hidden"
  else report 1 "--ci-shell on $os runs the shell tier against the job's list with dune and the fleet tables hidden" \
    "exit $got; $(cat "$TMP/out" "$TMP/env-record")"; fi
done
# The Darwin list is read on macOS alone: a skip only it lists passes there
# and fails its member on Linux.
printf '# job\n' >"$ci_list"
printf '# darwin\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$darwin_list"
ci_run Darwin --ci-shell
darwin_rc=$got
darwin_out=$(cat "$TMP/out")
ci_run Linux --ci-shell
if [ "$darwin_rc" = 0 ] && grep -qxF "SKIP  $SKIP_LABEL" <<<"$darwin_out" \
   && [ "$got" = 1 ] && grep -qxF "FAIL  $SKIP_LABEL" "$TMP/out"; then
  report 0 '--ci-shell expects the Darwin list on macOS alone'
else report 1 '--ci-shell expects the Darwin list on macOS alone' "Darwin exit $darwin_rc; Linux exit $got; $darwin_out; $(cat "$TMP/out")"; fi
# Its entries are held like the job's: one that no longer occurs on macOS
# fails the tier there.
SKIP_MEMBER=
ci_run Darwin --ci-shell
if [ "$got" = 1 ] && grep -qxF "harnesses: expected skip did not occur: $first: $SKIP_LABEL" "$TMP/out"; then
  report 0 '--ci-shell on macOS fails on a Darwin-listed skip that no longer occurs'
else report 1 '--ci-shell on macOS fails on a Darwin-listed skip that no longer occurs' "exit $got; $(cat "$TMP/out")"; fi
SKIP_MEMBER=$first
# Without --ci-shell nothing is hidden: an ambient switch is cleared, and the
# fleet's facts pass through.
got=0
(OCANNL_TOOL_HARNESS_NO_DUNE=1; export OCANNL_TOOL_HARNESS_NO_DUNE; SKIP_MEMBER=; ci_run Darwin --shell; exit "$got") || got=$?
if [ "$got" = 0 ] && env_all "no-dune=unset fleet=box-a box-b wake-lab=present"; then
  report 0 'without --ci-shell an ambient OCANNL_TOOL_HARNESS_NO_DUNE is cleared and the fleet facts kept'
else report 1 'without --ci-shell an ambient OCANNL_TOOL_HARNESS_NO_DUNE is cleared and the fleet facts kept' \
  "exit $got; $(cat "$TMP/out" "$TMP/env-record")"; fi
# The hidden-dune list (gh-ocannl-1650) is read on every platform, and holds
# exactly the skips the hidden dune caused, told by their reason: listed
# there, such a skip passes; listed in the job's list, it fails the tier, as
# does a dune-list skip whose reason is another.
export SKIP_DUNE
printf '# job\n' >"$ci_list"
printf '# darwin\n' >"$darwin_list"
printf '# dune\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$dune_list"
for os in Linux Darwin; do
  SKIP_DUNE=1 ci_run "$os" --ci-shell
  if [ "$got" = 0 ] && grep -qxF "SKIP  $SKIP_LABEL" "$TMP/out" \
     && grep -qF 'dune hidden by OCANNL_TOOL_HARNESS_NO_DUNE=1' "$TMP/out" \
     && grep -q '; 0 hidden-dune skip(s) misfiled$' "$TMP/out"; then
    report 0 "--ci-shell on $os expects a hidden dune's skip from the dune list"
  else report 1 "--ci-shell on $os expects a hidden dune's skip from the dune list" "exit $got; $(cat "$TMP/out")"; fi
done
printf '# job\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$ci_list"
printf '# dune\n' >"$dune_list"
SKIP_DUNE=1 ci_run Linux --ci-shell
if [ "$got" = 1 ] && grep -qxF "harnesses: a skip of the hidden dune, listed outside harness-skips-ci-shell-dune.txt: $SKIP_MEMBER: $SKIP_LABEL" "$TMP/out" \
   && grep -q '^harnesses: [0-9]* run, 0 failed; 0 expected skip(s) did not occur; 1 hidden-dune skip(s) misfiled$' "$TMP/out"; then
  report 0 "--ci-shell fails a hidden dune's skip listed in the job's list"
else report 1 "--ci-shell fails a hidden dune's skip listed in the job's list" "exit $got; $(cat "$TMP/out")"; fi
printf '# job\n' >"$ci_list"
printf '# dune\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$dune_list"
SKIP_DUNE= ci_run Linux --ci-shell
if [ "$got" = 1 ] && grep -qxF "harnesses: listed in harness-skips-ci-shell-dune.txt, and skipped for another reason than the hidden dune: $SKIP_MEMBER: $SKIP_LABEL" "$TMP/out" \
   && grep -q '; 1 hidden-dune skip(s) misfiled$' "$TMP/out"; then
  report 0 '--ci-shell fails a dune-list skip whose reason is not the hidden dune'
else report 1 '--ci-shell fails a dune-list skip whose reason is not the hidden dune' "exit $got; $(cat "$TMP/out")"; fi
SKIP_DUNE=
# A leg declared not applicable (gh-ocannl-1839) is no skip: --ci-shell passes
# it with no list naming it, on either platform, and the same member's
# undeclared skip beside it is still refused -- the N/A relaxes nothing.
export NA_MEMBER NA_LEG='1: a leg whose subject the fixture platform lacks' NA_SKIP
NA_MEMBER=$first SKIP_MEMBER=
printf '# job\n' >"$ci_list"
printf '# dune\n' >"$dune_list"
for os in Linux Darwin; do
  NA_SKIP= ci_run "$os" --ci-shell
  if [ "$got" = 0 ] && grep -qxF "N/A   $NA_LEG" "$TMP/out" \
     && grep -qxF 'all legs passed (0 skipped, 1 leg(s) not applicable)' "$TMP/out" \
     && grep -q '^harnesses: [0-9]* run, 0 failed; 0 expected skip(s) did not occur; 0 hidden-dune skip(s) misfiled$' "$TMP/out"; then
    report 0 "--ci-shell on $os passes a leg declared not applicable, with no list naming it"
  else report 1 "--ci-shell on $os passes a leg declared not applicable, with no list naming it" "exit $got; $(cat "$TMP/out")"; fi
done
NA_SKIP=1 ci_run Linux --ci-shell
if [ "$got" = 1 ] && grep -qxF "N/A   $NA_LEG" "$TMP/out" && grep -qxF "FAIL  $SKIP_LABEL" "$TMP/out" \
   && grep -qxF "HARNESS $first exit: 1" "$TMP/out"; then
  report 0 '--ci-shell still refuses an undeclared skip beside a leg declared not applicable (negative control)'
else report 1 '--ci-shell still refuses an undeclared skip beside a leg declared not applicable (negative control)' "exit $got; $(cat "$TMP/out")"; fi
NA_MEMBER= NA_SKIP= SKIP_MEMBER=$first
printf '# job\n%s\t%s\n' "$SKIP_MEMBER" "$SKIP_LABEL" >"$ci_list"
printf '# dune\n' >"$dune_list"
for args in group expected missing missing-dune; do
  case $args in
    group) ci_run Linux --ci-shell --shell ;;
    expected) ci_run Linux --expected-skips "$ci_list" --ci-shell ;;
    missing) rm -f "$darwin_list"; ci_run Darwin --ci-shell ;;
    missing-dune) printf '# darwin\n' >"$darwin_list"; rm -f "$dune_list"; ci_run Linux --ci-shell ;;
  esac
  if [ "$got" = 2 ] && [ ! -s "$RECORD" ]; then
    report 0 "--ci-shell with $args is refused before any harness executes"
  else report 1 "--ci-shell with $args is refused before any harness executes" "exit $got; $(cat "$TMP/out")"; fi
done
unset SKIP_MEMBER SKIP_LABEL SKIP_DUNE
# --ci-real-dune (gh-ocannl-1650): only the members with a leg selector run,
# each strict and given its selector as --only, and the tier is green only
# when every check the dune list names printed PASS. The members it runs are
# read through --list, the selectors from the subject's own table.
printf '# dune\n' >"$dune_list"
"$subject" --ci-real-dune --list >"$TMP/real-dune" || exit 2
[ -s "$TMP/real-dune" ] || exit 2
rd_member=$(head -n 1 "$TMP/real-dune")
# The selector table is the subject's own function, defined here from its text.
eval "$(sed -n '/^real_dune_legs() {$/,/^}$/p' "$subject")"
rd_selector=$(real_dune_legs | awk -F '\t' -v m="$rd_member" '$1 == m { print $2 }')
[ -n "$rd_selector" ] || report 1 '--ci-real-dune: the fixture reads the selector of its first member' "$rd_member"
rd_other=$(grep -vxF -f "$TMP/real-dune" "$TMP/shell" | head -n 1)
export ARGS_RECORD=$TMP/args-record PASS_MEMBER PASS_LABEL
rd_label='against a real dune: a fixture check'
rd_run() { : >"$ARGS_RECORD"; run "$@"; }
printf '# dune\n%s\t%s\n' "$rd_member" "$rd_label" >"$dune_list"
PASS_MEMBER=$rd_member PASS_LABEL=$rd_label
rd_run --ci-real-dune
if [ "$got" = 0 ] && cmp -s "$TMP/real-dune" "$RECORD" \
   && [ "$(cat "$ARGS_RECORD")" = "$(real_dune_legs | awk -F '\t' '{ print $1 " strict=1 args=--only " $2 }')" ] \
   && grep -q '^harnesses: [0-9]* run, 0 failed; 0 real-dune check(s) did not pass$' "$TMP/out"; then
  report 0 '--ci-real-dune runs only the selected members, strict with their selectors, and passes on every listed PASS'
else report 1 '--ci-real-dune runs only the selected members, strict with their selectors, and passes on every listed PASS' \
  "exit $got; $(cat "$TMP/out" "$ARGS_RECORD")"; fi
# Negative controls: a listed check that printed no PASS (its leg left out
# of the selector, or skipped), and a red member.
PASS_LABEL='a different check'
rd_run --ci-real-dune
if [ "$got" = 1 ] && grep -qxF "harnesses: a real-dune check did not PASS (unreached by its selector, skipped or red): $rd_member: $rd_label" "$TMP/out" \
   && grep -q '; 1 real-dune check(s) did not pass$' "$TMP/out"; then
  report 0 '--ci-real-dune fails a listed check that printed no PASS'
else report 1 '--ci-real-dune fails a listed check that printed no PASS' "exit $got; $(cat "$TMP/out")"; fi
PASS_LABEL=$rd_label
FAIL_MEMBER=$rd_member
export FAIL_MEMBER
rd_run --ci-real-dune
if [ "$got" = 1 ] && grep -qxF "HARNESS $rd_member exit: 7" "$TMP/out"; then
  report 0 '--ci-real-dune fails a red member'
else report 1 '--ci-real-dune fails a red member' "exit $got; $(cat "$TMP/out")"; fi
unset FAIL_MEMBER
for args in group expected both unselected missing; do
  printf '# dune\n%s\t%s\n' "$rd_member" "$rd_label" >"$dune_list"
  case $args in
    group) rd_run --ci-real-dune --shell ;;
    expected) rd_run --ci-real-dune --expected-skips "$dune_list" ;;
    both) rd_run --ci-real-dune --ci-shell ;;
    unselected)
      if [ -z "$rd_other" ]; then report 1 '--ci-real-dune: the fixture finds a member with no selector'; continue; fi
      printf '%s\t%s\n' "$rd_other" "$rd_label" >>"$dune_list"
      rd_run --ci-real-dune ;;
    missing) rm -f "$dune_list"; rd_run --ci-real-dune ;;
  esac
  if [ "$got" = 2 ] && [ ! -s "$RECORD" ]; then
    report 0 "--ci-real-dune with $args is refused before any harness executes"
  else report 1 "--ci-real-dune with $args is refused before any harness executes" "exit $got; $(cat "$TMP/out")"; fi
done
unset ARGS_RECORD PASS_MEMBER PASS_LABEL
# Empty membership is an invocation error, never a vacuous green tier.
python3 - "$subject" "$fixture/tools/empty.sh" <<'PY_EMPTY'
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
head, tail = text.split("cat <<'HARNESS_LIST'\n", 1)
_, tail = tail.split('HARNESS_LIST\n', 1)
Path(sys.argv[2]).write_text(head + "cat <<'HARNESS_LIST'\nHARNESS_LIST\n" + tail)
PY_EMPTY
chmod +x "$fixture/tools/empty.sh"
empty_rc=0
"$fixture/tools/empty.sh" --list >"$TMP/empty-out" 2>&1 || empty_rc=$?
if [ "$empty_rc" = 2 ] && grep -q '^no harnesses selected$' "$TMP/empty-out"; then
  report 0 'empty membership is refused even for read-only listing'
else report 1 'empty membership is refused even for read-only listing'; fi
for args in unknown conflicting; do
  case $args in unknown) run --unknown ;; conflicting) run --shell --toolchain ;; esac
  if [ "$got" = 2 ] && [ ! -s "$RECORD" ]; then
    report 0 "$args arguments refuse before any harness executes"
  else report 1 "$args arguments refuse before any harness executes"; fi
done
run --list
if [ "$got" = 0 ] && [ ! -s "$RECORD" ] && cmp -s "$TMP/all" "$TMP/out"; then
  report 0 'listing membership executes no harness'
else report 1 'listing membership executes no harness'; fi
# The fleet's run-time slot (gh-ocannl-1576): on a box whose fleet-worker.sh
# answers the probe, the whole run happens inside ONE `execution slot --cpu`,
# taken after every refusal and never for --list; a refused slot is SLOT
# REFUSED (exit 75) with no member run; the run's own status wins over the
# wrapper's. The fake records each call and, holding the slot, marks the
# command's environment (FAKE_SLOT_HELD) for the member stubs to record.
fake_fw=$TMP/fake-fleet-worker.sh
cat >"$fake_fw" <<'FAKE_FW'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$FAKE_FW_CALLS"
if [ "$1 $2 $3" = "execution slot --probe" ]; then
  [ "${FAKE_FW_MODE:-}" = noprobe ] && { echo "fleet-worker.sh: execution slot [--wait <seconds>] ..." >&2; exit 2; }
  echo "EXECUTION SLOT PROBE fakebox 4 1"
  exit 0
fi
while [ $# -gt 0 ] && [ "$1" != -- ]; do shift; done
shift
case ${FAKE_FW_MODE:-} in
  refuse) echo "EXECUTION SLOT REFUSED fakebox: all 4 slots busy after 0s"; exit 1 ;;
  unreachable) echo "EXECUTION SLOT UNREACHABLE anchor: registry unread, no slot taken"; exit 4 ;;
  # The command started, then was killed before it could record its status.
  killed) : >"$OCANNL_TOOL_HARNESSES_IN_SLOT"; exit 137 ;;
esac
rc=0
FLEET_SLOT_HELD=1 FAKE_SLOT_HELD=1 "$@" || rc=$?
[ "${FAKE_FW_MODE:-}" != wrapfail ] || exit 3
exit "$rc"
FAKE_FW
chmod +x "$fake_fw"
export SLOT_RECORD=$TMP/slot-record FAKE_FW_CALLS=$TMP/fw-calls
unset FAIL_MEMBER FAIL_SIGNAL SKIP_MEMBER
# The default-wait legs need an unset value. The override leg supplies its own.
unset OCANNL_TOOL_SLOT_WAIT
slot_run() { # [VAR=VALUE...] -- SUBJECT_ARG...
  local env_args=()
  while [ "$1" != -- ]; do env_args+=("$1"); shift; done
  shift
  : >"$SLOT_RECORD"
  : >"$FAKE_FW_CALLS"
  : >"$RECORD"
  got=0
  (cd "$TMP" && env OCANNL_TOOL_FLEET_WORKER="$fake_fw" ${env_args[@]+"${env_args[@]}"} \
    "$subject" "$@") >"$TMP/out" 2>&1 || got=$?
  slot_calls=$(grep -v -- '--probe' "$FAKE_FW_CALLS" | sed 's/ -- .*//')
  probes=$(grep -c -- '--probe' "$FAKE_FW_CALLS")
}
# Every member of the group ran, each with the slot held (WANT: 1) or not (none).
members_ran_in() { # GROUP WANT
  [ -s "$TMP/$1" ] && cmp -s "$TMP/$1" "$RECORD" &&
    [ "$(sed "s/\$/ slot=$2/" "$TMP/$1")" = "$(cat "$SLOT_RECORD")" ]
}
slot_run -- --shell
if [ "$got" = 0 ] && [ "$probes" = 1 ] && [ "$slot_calls" = "execution slot --wait 600 --cpu" ] &&
   grep -qxF -- "execution slot --wait 600 --cpu -- $subject_bash $subject --shell" "$FAKE_FW_CALLS" &&
   members_ran_in shell 1 &&
   grep -Fq "harnesses: taking one of fakebox's 4 fleet correctness slots" "$TMP/out"; then
  report 0 'on a fleet box the run takes one --cpu slot, probed once, every member inside it'
else report 1 'on a fleet box the run takes one --cpu slot, probed once, every member inside it' \
  "exit $got; probes $probes; calls: $(tr '\n' '|' <"$FAKE_FW_CALLS"); members: $(tr '\n' '|' <"$SLOT_RECORD")"; fi
slot_run OCANNL_TOOL_SLOT_WAIT=7 -- --promotion
if [ "$got" = 0 ] && [ "$slot_calls" = "execution slot --wait 7 --cpu" ] && members_ran_in promotion 1; then
  report 0 "OCANNL_TOOL_SLOT_WAIT bounds the slot's wait"
else report 1 "OCANNL_TOOL_SLOT_WAIT bounds the slot's wait" "exit $got; calls: $(tr '\n' '|' <"$FAKE_FW_CALLS")"; fi
slot_run FAIL_MEMBER="$(head -n 1 "$TMP/shell")" -- --shell
if [ "$got" = 1 ] && [ -n "$slot_calls" ] && members_ran_in shell 1 && grep -q '1 failed$' "$TMP/out"; then
  report 0 'a failing member in the slot keeps the run red, every member run'
else report 1 'a failing member in the slot keeps the run red, every member run' "exit $got; $(tail -n 3 "$TMP/out")"; fi
for mode in refused unreachable; do
  slot_run FAKE_FW_MODE=${mode%d} -- --shell
  if [ "$got" = 75 ] && [ ! -s "$RECORD" ] && grep -q '^harnesses: FAILED (exit 75): SLOT REFUSED' "$TMP/out"; then
    report 0 "a slot $mode is SLOT REFUSED (exit 75), and no member ran"
  else report 1 "a slot $mode is SLOT REFUSED (exit 75), and no member ran" "exit $got; $(tail -n 3 "$TMP/out")"; fi
done
slot_run FAKE_FW_MODE=killed -- --shell
if [ "$got" = 137 ] && grep -q '^harnesses: FAILED (exit 137): the harnesses under the fleet slot ended without a status' "$TMP/out"; then
  report 0 'a run killed in the slot is told apart from a refused slot'
else report 1 'a run killed in the slot is told apart from a refused slot' "exit $got; $(tail -n 3 "$TMP/out")"; fi
slot_run FAKE_FW_MODE=wrapfail -- --shell
if [ "$got" = 0 ] && members_ran_in shell 1; then
  report 0 "the run's recorded status wins over the wrapper's own failure after it"
else report 1 "the run's recorded status wins over the wrapper's own failure after it" "exit $got"; fi
# The negative control of the slot oracle: a fleet-worker.sh without the
# probe (or the slot turned off) runs the members directly, outside any slot.
# Scope the silence check to `harnesses:` lines so a member filename containing
# `slot` does not trigger a false red.
has_slot_chatter() { grep -qiE '^harnesses:.*slot' "$1"; }
slot_run FAKE_FW_MODE=noprobe -- --shell
if [ "$got" = 0 ] && [ "$probes" = 1 ] && [ -z "$slot_calls" ] && members_ran_in shell none &&
   ! has_slot_chatter "$TMP/out"; then
  report 0 'a fleet-worker.sh without the probe runs the members directly, silently'
else report 1 'a fleet-worker.sh without the probe runs the members directly, silently' \
  "exit $got; calls: $(tr '\n' '|' <"$FAKE_FW_CALLS"); members: $(tr '\n' '|' <"$SLOT_RECORD")"; fi
# Positive + negative control for has_slot_chatter: a member whose filename
# holds `slot` passes the silence check under noprobe (whereas an unscoped grep
# fails on its `HARNESS ...` line), while a real slot run still trips it.
slot_name_fx=$TMP/slot-name-fixture
mkdir -p "$slot_name_fx/tools"
cp "$here/fleet-worker-candidates.sh" "$slot_name_fx/tools/" || exit 2
awk '
  /^manifest\(\) \{/ {
    print "manifest() {"
    print "  cat <<'\''HARNESS_LIST'\''"
    print "shell fixture-slot-member.sh"
    print "HARNESS_LIST"
    print "}"
    skip = 1; next
  }
  skip && /^\}$/ { skip = 0; next }
  !skip { print }
' "$here/test-harnesses.sh" >"$slot_name_fx/tools/test-harnesses.sh" && chmod +x "$slot_name_fx/tools/test-harnesses.sh" || exit 2
printf '#!/usr/bin/env bash\necho ok\n' >"$slot_name_fx/fixture-slot-member.sh"
chmod +x "$slot_name_fx/fixture-slot-member.sh"
sn_rc=0
(cd "$TMP" && env OCANNL_TOOL_FLEET_WORKER="$fake_fw" FAKE_FW_MODE=noprobe \
  "$slot_name_fx/tools/test-harnesses.sh" --shell) >"$TMP/sn-noprobe.out" 2>&1 || sn_rc=$?
sn_slot_rc=0
(cd "$TMP" && env OCANNL_TOOL_FLEET_WORKER="$fake_fw" \
  "$slot_name_fx/tools/test-harnesses.sh" --shell) >"$TMP/sn-slot.out" 2>&1 || sn_slot_rc=$?
if [ "$sn_rc" = 0 ] && grep -qi 'slot' "$TMP/sn-noprobe.out" &&
   ! has_slot_chatter "$TMP/sn-noprobe.out" &&
   [ "$sn_slot_rc" = 0 ] && has_slot_chatter "$TMP/sn-slot.out"; then
  report 0 'a member filename containing slot passes the harnesses:-scoped silence check while real slot messages still match'
else report 1 'a member filename containing slot passes the harnesses:-scoped silence check while real slot messages still match' \
  "noprobe rc=$sn_rc out=$(tr '\n' '|' <"$TMP/sn-noprobe.out"); slot rc=$sn_slot_rc out=$(tr '\n' '|' <"$TMP/sn-slot.out")"; fi
for args in --list --unknown expected-skips; do
  case $args in
    expected-skips)
      printf 'not a list line\n' >"$TMP/malformed-list"
      slot_run -- --shell --expected-skips "$TMP/malformed-list" ;;
    *) slot_run -- "$args" ;;
  esac
  want=2
  [ "$args" != --list ] || want=0
  if [ "$got" = "$want" ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ]; then
    report 0 "$args asks the fleet nothing and runs no member"
  else report 1 "$args asks the fleet nothing and runs no member" "exit $got; calls: $(tr '\n' '|' <"$FAKE_FW_CALLS")"; fi
done
# --affected --since BASE: the real `affected --harnesses`, this fixture being
# a git checkout whose last commit changes one file two members reach -- the
# first of the shell tier by its text, whole, and the first of the promotion
# tier by a declaration, through an --only whose ERE holds a space, so it is
# seen to reach the member as one word. The rest of the tier stays unrun.
cp "$here/test-run.sh" "$here/affected-tests.sh" "$fixture/tools/" || exit 2
# Whatever test-run.sh sources, derived from it rather than listed here.
af_staged=0
while IFS= read -r rel; do
  mkdir -p "$fixture/$(dirname "$rel")" && cp "$here/../$rel" "$fixture/$rel" || exit 2
  af_staged=$((af_staged + 1))
done < <(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$here/test-run.sh")
[ "$af_staged" -ge 3 ] || exit 2
af_whole=$(head -n 1 "$TMP/shell") af_leg=$(head -n 1 "$TMP/promotion") af_path=tools/fixture-reached.tbl
af_ere='^2 b:'
printf ': %s\n' "$af_path" >>"$fixture/$af_whole"
{ head -n 1 "$fixture/$af_leg"; printf "# affected-reads: %s --only '%s'\n" "$af_path" "$af_ere"
  sed 1d "$fixture/$af_leg"; } >"$TMP/af-stub" && cat "$TMP/af-stub" >"$fixture/$af_leg" || exit 2
af_git() { git -C "$fixture" -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
printf 'before\n' >"$fixture/$af_path"
af_git init -q && af_git add -A && af_git commit -qm base || exit 2
printf 'after\n' >"$fixture/$af_path"
af_git commit -qam change || exit 2
printf '%s\n' "$af_whole" "$af_leg" >"$TMP/af-names"
printf '%s\n' "$af_whole" "$af_leg --only '$af_ere'" >"$TMP/af-commands"
printf '%s []\n%s [--only] [%s]\n' "$af_whole" "$af_leg" "$af_ere" >"$TMP/af-argv"
export ARGV_RECORD=$TMP/argv-record
# Ran exactly the two commands, each once with its own argv.
af_ran() { cmp -s "$TMP/af-names" "$RECORD" && cmp -s "$TMP/af-argv" "$ARGV_RECORD"; }
af_slot() { : >"$ARGV_RECORD"; slot_run "$@"; }
af_detail() { echo "exit $got; calls: $(tr '\n' '|' <"$FAKE_FW_CALLS"); ran: $(tr '\n' '|' <"$RECORD"); argv: $(tr '\n' '|' <"$ARGV_RECORD"); $(tail -n 5 "$TMP/out")"; }
bash "$fixture/tools/test-run.sh" affected --harnesses --since HEAD~1 >"$TMP/af-real" 2>"$TMP/af-real-err" ||
  report 1 '--affected: the fixture change is asked of the real affected --harnesses' "$(cat "$TMP/af-real-err")"
if [ "$(sort "$TMP/af-real")" = "$(sort "$TMP/af-commands")" ]; then
  report 0 '--affected: the fixture change reaches two members, one whole and one by --only'
else report 1 '--affected: the fixture change reaches two members, one whole and one by --only' "$(cat "$TMP/af-real" "$TMP/af-real-err")"; fi
af_slot -- --affected --since HEAD~1 --list
if [ "$got" = 0 ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ] &&
   [ "$(grep -v '^affected: ' "$TMP/out" | sort)" = "$(sort "$TMP/af-real")" ]; then
  report 0 '--affected --list prints the commands affected --harnesses prints and takes no slot'
else report 1 '--affected --list prints the commands affected --harnesses prints and takes no slot' "$(af_detail)"; fi
af_slot -- --affected --since HEAD~1
if [ "$got" = 0 ] && af_ran && [ "$probes" = 1 ] && [ "$slot_calls" = "execution slot --wait 600 --cpu" ] &&
   grep -qxF -- "execution slot --wait 600 --cpu -- $subject_bash $subject --affected --since HEAD~1" "$FAKE_FW_CALLS" &&
   [ "$(sed 's/.* //' "$SLOT_RECORD" | sort -u)" = slot=1 ] &&
   [ "$(grep -c '^harnesses: ' "$TMP/out")" = 2 ] && [ "$(tail -n 1 "$TMP/out")" = 'harnesses: 2 run, 0 failed' ] &&
   [ "$(grep -c '^affected: 2 harness command(s)' "$TMP/out")" = 1 ]; then
  report 0 '--affected runs exactly the two commands, in one --cpu slot under one footer'
else report 1 '--affected runs exactly the two commands, in one --cpu slot under one footer' "$(af_detail)"; fi
af_slot FAIL_MEMBER="$af_whole" -- --affected --since HEAD~1
if [ "$got" = 1 ] && af_ran && [ "$(tail -n 1 "$TMP/out")" = 'harnesses: 2 run, 1 failed' ]; then
  report 0 '--affected: a failing member keeps the run red, the other command still run'
else report 1 '--affected: a failing member keeps the run red, the other command still run' "$(af_detail)"; fi
af_slot FAKE_FW_MODE=noprobe -- --affected --since HEAD~1
if [ "$got" = 0 ] && af_ran && [ -z "$slot_calls" ] && [ "$(sed 's/.* //' "$SLOT_RECORD" | sort -u)" = slot=none ]; then
  report 0 '--affected off the fleet runs the same commands directly'
else report 1 '--affected off the fleet runs the same commands directly' "$(af_detail)"; fi
# The one command prepush closes with: the form prepush-rewrite.sh prints, run as it
# stands, so the two tools cannot drift apart on its spelling.
af_form=$(sed -n '/test-run: prepush: run them/s/.*: tools\/test-harnesses\.sh \([^%]*\)%s.*/\1/p' "$here/prepush-rewrite.sh")
# shellcheck disable=SC2086 # the printed form's words, split on purpose
af_slot -- $af_form HEAD~1
if [ -n "$af_form" ] && [ "$got" = 0 ] && af_ran; then
  report 0 "the command prepush closes with runs what the change reaches"
else report 1 "the command prepush closes with runs what the change reaches" "form [$af_form]; $(af_detail)"; fi
# A change reaching no harness is a result: green, no slot, nothing run.
af_slot -- --affected --since HEAD
if [ "$got" = 0 ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ] &&
   [ "$(tail -n 1 "$TMP/out")" = 'harnesses: 0 run, 0 failed (this change reaches no harness)' ]; then
  report 0 '--affected on a change reaching no harness is green, with no slot and no member run'
else report 1 '--affected on a change reaching no harness is green, with no slot and no member run' "$(af_detail)"; fi
# --files asks the same of named paths, and a group keeps its own members of
# what the paths reach: one shell member here, one promotion member, no
# toolchain one, which is a result like any change reaching nothing.
af_slot -- --affected --files "$af_path"
if [ "$got" = 0 ] && af_ran; then
  report 0 '--affected --files runs what those paths reach, as --since runs a diff'
else report 1 '--affected --files runs what those paths reach, as --since runs a diff' "$(af_detail)"; fi
af_slot -- --affected --files no/such/path.sh
if [ "$got" = 0 ] && [ ! -s "$RECORD" ] && [ ! -s "$FAKE_FW_CALLS" ]; then
  report 0 '--affected --files on a path no harness reaches runs nothing, with no slot'
else report 1 '--affected --files on a path no harness reaches runs nothing, with no slot' "$(af_detail)"; fi
af_slot -- --shell --affected --list --files "$af_path"
if [ "$got" = 0 ] && [ "$(grep -v '^affected: ' "$TMP/out")" = "$af_whole" ]; then
  report 0 '--shell --affected --list keeps the shell member, leaving out the promotion one'
else report 1 '--shell --affected --list keeps the shell member, leaving out the promotion one' "$(af_detail)"; fi
af_slot -- --promotion --affected --since HEAD~1
if [ "$got" = 0 ] && [ "$(cat "$RECORD")" = "$af_leg" ] && [ "$(cat "$ARGV_RECORD")" = "$af_leg [--only] [$af_ere]" ]; then
  report 0 '--promotion --affected runs the promotion member alone, with its --only'
else report 1 '--promotion --affected runs the promotion member alone, with its --only' "$(af_detail)"; fi
af_slot -- --toolchain --affected --since HEAD~1
if [ "$got" = 0 ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ] &&
   [ "$(tail -n 1 "$TMP/out")" = 'harnesses: 0 run, 0 failed (this change reaches no harness of the toolchain group)' ]; then
  report 0 'a group the change does not reach is green, with no slot and no member run'
else report 1 'a group the change does not reach is green, with no slot and no member run' "$(af_detail)"; fi
for args in no-since since-alone files-alone no-files both-asks option-path expected ci-shell ci-real-dune bad-base; do
  case $args in
    no-since) af_slot -- --affected ;;
    since-alone) af_slot -- --since HEAD~1 ;;
    files-alone) af_slot -- --files "$af_path" ;;
    no-files) af_slot -- --affected --files ;;
    both-asks) af_slot -- --affected --since HEAD~1 --files "$af_path" ;;
    option-path) af_slot -- --affected --files "$af_path" --list ;;
    expected) af_slot -- --affected --since HEAD~1 --expected-skips "$TMP/expected-none" ;;
    ci-shell) af_slot -- --affected --since HEAD~1 --ci-shell ;;
    ci-real-dune) af_slot -- --affected --since HEAD~1 --ci-real-dune ;;
    bad-base) af_slot -- --affected --since no-such-revision ;;
  esac
  if [ "$got" = 2 ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ] &&
     { [ "$args" != bad-base ] || grep -qF 'not a revision: no-such-revision' "$TMP/out"; }; then
    report 0 "--affected with $args is refused before a slot or any harness"
  else report 1 "--affected with $args is refused before a slot or any harness" "$(af_detail)"; fi
done
# The commands are read through an allowlist, never evaluated: a stand-in for
# the ask prints each shape; only the two forms pass, the --only form as one
# word again. The first case is the control: the stand-in itself runs members.
mv "$fixture/tools/test-run.sh" "$TMP/test-run.aside" || exit 2
printf '#!/usr/bin/env bash\ncat "$AF_COMMANDS"\nexit "${AF_RC:-0}"\n' >"$fixture/tools/test-run.sh"
export AF_COMMANDS=$TMP/af-standin
printf "%s --only '^1 a:'\n" "$af_leg" >"$AF_COMMANDS"
af_slot -- --affected --since HEAD~1
if [ "$got" = 0 ] && [ "$(cat "$RECORD")" = "$af_leg" ] && [ "$(cat "$ARGV_RECORD")" = "$af_leg [--only] [^1 a:]" ]; then
  report 0 '--affected: a stand-in printing the --only form runs that member alone'
else report 1 '--affected: a stand-in printing the --only form runs that member alone' "$(af_detail)"; fi
for bad in unknown evaluated option double-quoted two-selectors twice failed-ask; do
  case $bad in
    unknown) echo tools/no-such-harness.sh ;;
    evaluated) printf '%s; touch %s\n' "$af_whole" "$TMP/af-evaluated" ;;
    option) printf '%s --keep\n' "$af_whole" ;;
    double-quoted) printf '%s --only "^1:"\n' "$af_whole" ;;
    two-selectors) printf "%s --only '^1:' --only '^2:'\n" "$af_whole" ;;
    twice) printf '%s\n%s\n' "$af_whole" "$af_whole" ;;
    failed-ask) echo "$af_whole" ;;
  esac >"$AF_COMMANDS"
  case $bad in failed-ask) rc_var=AF_RC=3 ;; *) rc_var=AF_RC=0 ;; esac
  af_slot "$rc_var" -- --affected --since HEAD~1
  if [ "$got" = 2 ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ] && [ ! -e "$TMP/af-evaluated" ] &&
     grep -q '^test-harnesses.sh: --affected: ' "$TMP/out"; then
    report 0 "--affected refuses $bad before a slot or any harness"
  else report 1 "--affected refuses $bad before a slot or any harness" "$(af_detail)"; fi
done
# A group narrows what the allowlist passes, not what it reads: a good line of
# another group is left out, a line naming no member still refuses.
{ echo "$af_leg"; echo tools/no-such-harness.sh; } >"$AF_COMMANDS"
af_slot -- --shell --affected --since HEAD~1
if [ "$got" = 2 ] && [ ! -s "$FAKE_FW_CALLS" ] && [ ! -s "$RECORD" ] && grep -q '^test-harnesses.sh: --affected: ' "$TMP/out"; then
  report 0 '--shell --affected still refuses a line naming no member'
else report 1 '--shell --affected still refuses a line naming no member' "$(af_detail)"; fi
mv "$TMP/test-run.aside" "$fixture/tools/test-run.sh" || exit 2
unset AF_COMMANDS
# Negative controls of the run's oracle: a twin at the same tools/ depth that
# ignores the selection, and one that drops the selector, each lose it.
for mutant in every-member no-selector; do
  case $mutant in
    every-member) af_from='[ -n "$reached" ] || continue' af_to=':' ;;
    no-selector) af_from='[ -z "${run_selectors[$1]}" ] || args+=(--only "${run_selectors[$1]}")' af_to=':' ;;
  esac
  af_twin=$fixture/tools/affected-twin.sh
  if ! AF_FROM=$af_from AF_TO=$af_to perl -0pe 'BEGIN { $n = 0 } $n += s/\Q$ENV{AF_FROM}\E/$ENV{AF_TO}/g; END { exit($n == 1 ? 0 : 1) }' \
      "$subject" >"$af_twin"; then
    report 1 "negative control: an --affected twin ($mutant)" 'the mutation anchor does not occur exactly once'
    continue
  fi
  chmod +x "$af_twin"
  : >"$RECORD"
  : >"$ARGV_RECORD"
  twin_rc=0
  (cd "$TMP" && "$af_twin" --affected --since HEAD~1) >"$TMP/twin-out" 2>&1 || twin_rc=$?
  if [ "$twin_rc" = 0 ] && ! af_ran; then
    report 0 "negative control: an --affected twin ($mutant) loses the exactly-these-commands oracle"
  else report 1 "negative control: an --affected twin ($mutant) loses the exactly-these-commands oracle" "exit $twin_rc; $(tr '\n' '|' <"$ARGV_RECORD")"; fi
  rm -f "$af_twin"
done
unset ARGV_RECORD
unset SLOT_RECORD FAKE_FW_CALLS
# One probe for every fleet asker, one rerun helper for the two tools that run
# themselves again inside the slot (gh-ocannl-1576, gh-ocannl-1841): the
# slot-takers call fleet_slot_probe (test-run.sh) or fleet_slot_rerun
# (fmt-check.sh, test-harnesses.sh), the sweep's registry reader calls
# fleet_slot_probe, and the GPU-token reading ships fleet_slot_probe to the box;
# outside tools/fleet-worker-candidates.sh no code line of a tool asks
# `execution slot --probe` itself (comments, and the `answered 'execution slot
# --probe'` of a message saying none did, may name it), and neither rerunning
# tool runs `execution slot` itself. The tools' own harnesses (test-*.sh), whose
# fakes answer the verbs, are not askers.
probe_copies=
for asker in test-run.sh:'fleet_slot_probe ' fmt-check.sh:'fleet_slot_rerun ' \
  test-harnesses.sh:'fleet_slot_rerun ' fleet-registry.sh:'fleet_slot_probe ' \
  gpu-tokens.sh:'declare -f fleet_slot_alarm fleet_slot_count fleet_slot_probe'; do
  grep -qF -- "${asker#*:}" "$here/${asker%%:*}" || probe_copies="$probe_copies ${asker%%:*}:no-call"
done
for tool in "$here"/*.sh; do
  case ${tool##*/} in test-*.sh | fleet-worker-candidates.sh) continue ;; esac
  ! grep -v '^[[:space:]]*#' "$tool" | grep -v 'answered [^ ]*execution slot --probe' |
    grep -q 'slot --probe' || probe_copies="$probe_copies ${tool##*/}:own-probe"
done
for taker in fmt-check.sh test-harnesses.sh; do
  ! grep -v '^[[:space:]]*#' "$here/$taker" | grep -q 'execution slot' || probe_copies="$probe_copies $taker:own-rerun"
done
if [ -z "$probe_copies" ] && grep -q 'slot --probe' "$here/fleet-worker-candidates.sh" &&
   grep -q 'execution slot --wait' "$here/fleet-worker-candidates.sh"; then
  report 0 'the fleet askers share one probe and one rerun helper'
else report 1 'the fleet askers share one probe and one rerun helper' "${probe_copies# }"; fi
# --jobs N (gh-ocannl-2002): members beside one another. Each stub passes only
# once two of them have been running at once, so one at a time fails them all:
# the control.
unset FAIL_MEMBER FAIL_SIGNAL
export BARRIER="$TMP/barrier" ECHO_NAME=1
rm -rf "$BARRIER"; mkdir "$BARRIER"
run --shell --jobs 3
# What a run of one at a time prints, member by member, in the manifest's order.
while IFS= read -r script; do
  printf '\nHARNESS %s (shell; bash %s)\nran %s\nHARNESS %s exit: 0\n' "$script" "$expected_member_banner" "$script" "$script"
done <"$TMP/shell" >"$TMP/jobs-want"
printf '\nharnesses: %s run, 0 failed\n' "$(wc -l <"$TMP/shell" | tr -d ' ')" >>"$TMP/jobs-want"
if [ "$got" = 0 ] && cmp -s "$TMP/jobs-want" "$TMP/out" && cmp -s <(sort "$TMP/shell") <(sort "$RECORD"); then
  report 0 '--jobs 3 runs members beside one another, each output whole and in the manifest order'
else
  report 1 '--jobs 3 runs members beside one another, each output whole and in the manifest order' \
    "exit $got: $(diff "$TMP/jobs-want" "$TMP/out" | head -n 8 | tr '\n' '|')"
fi
# Time the selected command, including its selector, without changing the dispatcher's log.
for width in 1 2; do
  : >"$TMP/timings"
  OCANNL_TOOL_HARNESS_TIMINGS_FILE=$TMP/timings DELAY_MEMBER=$af_leg FAIL_MEMBER=$af_leg \
    run --jobs "$width" --affected --since HEAD~1
  if [ "$got" = 1 ] &&
     [ "$(sed -E 's/ in [0-9]+s \(exit / in SECONDSs (exit /' "$TMP/timings")" = \
       "HARNESS $af_whole finished in SECONDSs (exit 0)
HARNESS $af_leg --only '$af_ere' finished in SECONDSs (exit 7)" ] &&
     grep -Eq ' finished in [1-9][0-9]*s \(exit 7\)$' "$TMP/timings" &&
     ! grep -q ' finished in ' "$TMP/out"; then
    report 0 "width $width records elapsed seconds for just the selected harness commands"
  else report 1 "width $width records elapsed seconds for just the selected harness commands" \
    "exit $got; $(cat "$TMP/timings"); $(tail -n 8 "$TMP/out")"; fi
done
cp "$TMP/out" "$TMP/timed-out"
OCANNL_TOOL_HARNESS_TIMINGS_FILE=$TMP/no-timing-directory/timings DELAY_MEMBER=$af_leg FAIL_MEMBER=$af_leg \
  run --jobs 2 --affected --since HEAD~1
if [ "$got" = 1 ] && cmp -s "$TMP/timed-out" "$TMP/out"; then
  report 0 'an unavailable timing file leaves the verdict and compared log intact'
else report 1 'an unavailable timing file leaves the verdict and compared log intact' \
  "exit $got; $(diff "$TMP/timed-out" "$TMP/out")"; fi
# --timings prints the per-member timing table on stdout before the footer, in
# manifest order, at both widths, while keeping --list and empty --affected clean.
for width in 1 2; do
  DELAY_MEMBER=$af_leg FAIL_MEMBER=$af_leg \
    run --timings --jobs "$width" --affected --since HEAD~1
  timings_block=$(awk '/^harnesses: timings:$/{f=1; next} f && /^$/{exit} f{print}' "$TMP/out")
  if [ "$got" = 1 ] &&
     [ "$(printf '%s\n' "$timings_block" | sed -E 's/ in [0-9]+s \(exit / in SECONDSs (exit /')" = \
       "  HARNESS $af_whole finished in SECONDSs (exit 0)
  HARNESS $af_leg --only '$af_ere' finished in SECONDSs (exit 7)" ] &&
     printf '%s\n' "$timings_block" | grep -Eq ' finished in [1-9][0-9]*s \(exit 7\)$' &&
     [ "$(tail -n 1 "$TMP/out")" = 'harnesses: 2 run, 1 failed' ] &&
     [ "$(grep -c '^harnesses: timings:$' "$TMP/out")" = 1 ]; then
    report 0 "--timings (width $width) prints per-member timings before the closing footer"
  else report 1 "--timings (width $width) prints per-member timings before the closing footer" \
    "exit $got; block=[$timings_block]; $(tail -n 10 "$TMP/out")"; fi
done
run --timings --promotion --list
if [ "$got" = 0 ] && [ ! -s "$RECORD" ] && cmp -s "$TMP/promotion" "$TMP/out"; then
  report 0 '--timings --list prints only the member list with no timing summary'
else report 1 '--timings --list prints only the member list with no timing summary' "exit $got; $(cat "$TMP/out")"; fi
run --timings --affected --since HEAD
if [ "$got" = 0 ] && [ ! -s "$RECORD" ] && ! grep -q '^harnesses: timings:$' "$TMP/out" &&
   [ "$(tail -n 1 "$TMP/out")" = 'harnesses: 0 run, 0 failed (this change reaches no harness)' ]; then
  report 0 '--timings with empty --affected prints no empty timing block'
else report 1 '--timings with empty --affected prints no empty timing block' "exit $got; $(cat "$TMP/out")"; fi


rm -rf "$BARRIER"; mkdir "$BARRIER"
head -n 2 "$TMP/shell" >"$TMP/jobs-two"
run --shell --jobs 1
if [ "$got" = 1 ] && grep -qxF "HARNESS $(head -n 1 "$TMP/shell") exit: 9" "$TMP/out"; then
  report 0 'negative control: one at a time, no member ever runs beside another'
else report 1 'negative control: one at a time, no member ever runs beside another' "exit $got: $(tail -n 3 "$TMP/out" | tr '\n' '|')"; fi
unset BARRIER
export FAIL_MEMBER
FAIL_MEMBER=$(sed -n 2p "$TMP/shell")
run --shell --jobs 4
if [ "$got" = 1 ] && cmp -s <(sort "$TMP/shell") <(sort "$RECORD") &&
   grep -qxF "HARNESS $FAIL_MEMBER exit: 7" "$TMP/out" && grep -q ' run, 1 failed$' "$TMP/out"; then
  report 0 '--jobs: a failing member stays red while every other member runs'
else report 1 '--jobs: a failing member stays red while every other member runs' "exit $got: $(tail -n 3 "$TMP/out" | tr '\n' '|')"; fi
# The third member can signal only once the second was observed to finish.
# The first is still blocking manifest-order output at that point.
first=$(sed -n '1p' "$TMP/shell")
second=$(sed -n '2p' "$TMP/shell")
: >"$TMP/timings"
OCANNL_TOOL_HARNESS_TIMINGS_FILE=$TMP/timings HOLD_MEMBER=$first FAIL_MEMBER= \
  TERM_DISPATCHER_MEMBER=$(sed -n '3p' "$TMP/shell") run --shell --jobs 2
if [ "$got" = 143 ] &&
   [ "$(sed -nE '1,2s/ in [0-9]+s \(exit / in SECONDSs (exit /p' "$TMP/timings")" = \
     "HARNESS $first finished in SECONDSs (exit 143)
HARNESS $second finished in SECONDSs (exit 0)" ] &&
   ! grep -qF "HARNESS $second exit:" "$TMP/out"; then
  report 0 'TERM to the parallel dispatcher records timings still waiting for manifest-order output'
else report 1 'TERM to the parallel dispatcher records timings still waiting for manifest-order output' \
  "exit $got; $(cat "$TMP/timings"); $(tail -n 8 "$TMP/out")"; fi
HOLD_MEMBER=$first FAIL_MEMBER= TERM_DISPATCHER_MEMBER=$(sed -n '3p' "$TMP/shell") \
  run --timings --shell --jobs 2
timings_block=$(awk '/^harnesses: timings:$/{f=1; next} f && /^$/{exit} f{print}' "$TMP/out")
if [ "$got" = 143 ] &&
   [ "$(printf '%s\n' "$timings_block" | sed -nE '1,2s/ in [0-9]+s \(exit / in SECONDSs (exit /p')" = \
     "  HARNESS $first finished in SECONDSs (exit 143)
  HARNESS $second finished in SECONDSs (exit 0)" ]; then
  report 0 '--timings prints completed and stopped parallel member timings on TERM to dispatcher'
else report 1 '--timings prints completed and stopped parallel member timings on TERM to dispatcher' \
  "exit $got; block=[$timings_block]; $(tail -n 8 "$TMP/out")"; fi

# A member that ends on a signal ends the run with that status as soon as it
# is seen to have ended: the first member, still running, is stopped, and the
# third, whose turn its slot was, never starts -- though the second's output
# comes after the first's in the log.
export FAIL_SIGNAL=TERM HOLD_MEMBER
HOLD_MEMBER=$(head -n 1 "$TMP/shell")
run --shell --jobs 2
if [ "$got" = 143 ] && grep -q '^harnesses: interrupted (exit 143)$' "$TMP/out" &&
   [ "$(head -n 2 "$TMP/shell" | sort)" = "$(sort "$RECORD")" ] && ! grep -q ' run, ' "$TMP/out" &&
   grep -qxF "HARNESS $HOLD_MEMBER exit: 143" "$TMP/out" && grep -qxF "HARNESS $FAIL_MEMBER exit: 143" "$TMP/out"; then
  report 0 '--jobs: an interrupted member ends the run with its status at once, stopping the member beside it and starting no further one'
else report 1 '--jobs: an interrupted member ends the run with its status at once, stopping the member beside it and starting no further one' "exit $got: ran $(tr '\n' ' ' <"$RECORD"); $(tail -n 4 "$TMP/out" | tr '\n' '|')"; fi
unset HOLD_MEMBER
unset FAIL_MEMBER FAIL_SIGNAL ECHO_NAME
jobs_bad=
for jobs_argv in '--jobs' '--jobs 0' '--jobs x' '--jobs -1' '--jobs 2x'; do
  # shellcheck disable=SC2086
  run --shell $jobs_argv
  { [ "$got" = 2 ] && [ ! -s "$RECORD" ] && grep -q 'needs a positive integer' "$TMP/out"; } ||
    jobs_bad="$jobs_bad [$jobs_argv: exit $got]"
done
if [ -z "$jobs_bad" ]; then report 0 '--jobs refuses anything but a positive integer before a member starts'
else report 1 '--jobs refuses anything but a positive integer before a member starts' "$jobs_bad"; fi

# A planted nounset empty array must redden the 3.2 leg, even when it is
# inside a nested subject selected by env shebang or by a bare bash command.
control_member=$(head -n 1 "$TMP/shell")
cp "$fixture/$control_member" "$TMP/member-before-bash-control"
cat >"$TMP/empty-array.sh" <<'EMPTY_ARRAY'
#!/usr/bin/env bash
set -u
a=()
printf '%s' "${a[@]}"
EMPTY_ARRAY
chmod +x "$TMP/empty-array.sh"
export EMPTY_ARRAY_SUBJECT="$TMP/empty-array.sh"
for control in member bash shebang; do
  case $control in
    member) cp "$TMP/empty-array.sh" "$fixture/$control_member" ;;
    bash) printf '#!/usr/bin/env bash\nbash "$EMPTY_ARRAY_SUBJECT"\n' >"$fixture/$control_member" ;;
    shebang) printf '#!/usr/bin/env bash\n"$EMPTY_ARRAY_SUBJECT"\n' >"$fixture/$control_member" ;;
  esac
  for width in 1 4; do
    run --shell --jobs "$width"
    want=$empty_array_rc
    if [ "$got" = "$want" ] &&
       grep -qF "(shell; bash $expected_member_banner)" "$TMP/out" &&
       { [ "$want" = 0 ] || { grep -q 'unbound variable' "$TMP/out" && grep -q ' run, 1 failed$' "$TMP/out"; }; }; then
      report 0 "Bash interpreter: $control empty-array control under --jobs $width exits $want"
    else report 1 "Bash interpreter: $control empty-array control under --jobs $width exits $want" "exit $got; $(tail -n 5 "$TMP/out")"; fi
  done
done
cp "$TMP/member-before-bash-control" "$fixture/$control_member"

cat >"$fixture/$control_member" <<'MISSING_COMMAND'
#!/usr/bin/env bash
export LC_ALL=C
. "$ABORT_SUPPORT"
harness_args "$@"
harness_scratch dispatcher-missing-command
exercise() {
  case $MISSING_FORM in
    script) ocannl_fixture_undefined_function ;;
    bash-c)
      printf '%s' 'checking with partial stdout... '
      bash -c 'ocannl_fixture_undefined_function; true'
      printf '\n' ;;
    named-bash-c) bash -c 'ocannl_fixture_undefined_function; true' 'named fixture' ;;
    command-substitution) printf '%s' "$(ocannl_fixture_undefined_function)" ;;
    prose)
      printf '%s\n' 'the expected fixture text says command not found' >&2
      printf '%s\n' 'assertion: command not found' 'fixture.sh: line 2: sample: command not found (example)' >&2
      printf '%s\n' 'example: command: command not found' ;;
    interrupted)
      sleep 15 >/dev/null &
      printf '%s\n' "$!" >"$LINGER_PID"
      kill -TERM "$$" ;;
    linger-missing)
      sleep 15 >/dev/null &
      printf '%s\n' "$!" >"$LINGER_PID"
      ocannl_fixture_undefined_function ;;
    linger-pass)
      sleep 15 >/dev/null &
      printf '%s\n' "$!" >"$LINGER_PID" ;;
    stalled-downstream)
      # The 512 KiB payload saturates the stalled-reader socket's 16 KiB send buffer.
      perl -e 'print STDERR (("x" x 63) . "\n") x 8192'
      ocannl_fixture_undefined_function
      [ -z "${STALL_DONE:-}" ] || : >"$STALL_DONE" ;;
  esac
  report 0 'the fixture leg finished'
}
harness_leg_run '1: missing command' exercise
finish
MISSING_COMMAND
export MISSING_MEMBER="$control_member" MISSING_FORM
mv "$fixture/tools/test-run.sh" "$TMP/test-run.before-missing" || exit 2
cat >"$fixture/tools/test-run.sh" <<'AFFECTED'
printf '%s\n' "$MISSING_MEMBER"
AFFECTED
missing_cases() { # SUBJECT EXPECTED-BASH BRANCH
  local subject=$1 version=$2 branch=$3 width form want
  for width in 1 4; do
    for form in script bash-c named-bash-c command-substitution prose; do
      MISSING_FORM=$form
      run --affected --since HEAD --jobs "$width"
      want=0
      if [ "$branch" != no-check ] && [ "$form" != prose ]; then want=1; fi
      if [ "$got" = "$want" ] &&
         grep -qF "(shell; bash $version " "$TMP/out" &&
         grep -qxF 'PASS  the fixture leg finished' "$TMP/out" &&
         grep -qxF "HARNESS $control_member exit: $want" "$TMP/out" &&
         grep -qxF "harnesses: 1 run, $want failed" "$TMP/out" &&
         { [ "$form" = prose ] ||
           grep -q '^.*: ocannl_fixture_undefined_function: command not found$' "$TMP/out"; } &&
         { [ "$want" = 0 ] ||
           grep -q "^harnesses: $control_member: missing command: .*: ocannl_fixture_undefined_function: command not found$" "$TMP/out"; }; then
        report 0 "missing command ($branch Bash $version, --jobs $width, $form): member exits $want"
      else
        report 1 "missing command ($branch Bash $version, --jobs $width, $form): member exits $want" \
          "exit $got; $(tr '\n' '|' <"$TMP/out")"
      fi
    done
  done
}
missing_cases "$subject" "$expected_member_version" default
no_check=$fixture/tools/no-command-check.sh
sed '/^command_not_found=/s/=.*/="^ocannl_no_check_control$"/' "$subject" >"$no_check" || exit 2
chmod +x "$no_check"
missing_cases "$no_check" "$expected_member_version" no-check

# The serial dispatcher must return while a descendant still owns stderr.
# The sleep bounds the failure case, and a live (non-zombie) PID is the witness.
export LINGER_PID=$TMP/linger.pid
MISSING_FORM=interrupted
run --affected --since HEAD --jobs 1
if [ "$got" = 143 ] && [ -s "$LINGER_PID" ] &&
   pid_alive "$(cat "$LINGER_PID")" &&
   grep -qxF 'harnesses: interrupted (exit 143)' "$TMP/out"; then
  report 0 'a serial interruption returns while a descendant still holds stderr'
else
  report 1 'a serial interruption returns while a descendant still holds stderr' "exit $got; $(tr '\n' '|' <"$TMP/out")"
fi
if [ -s "$LINGER_PID" ]; then kill -TERM "$(cat "$LINGER_PID")" 2>/dev/null || :; fi

# Ordinary serial completion bounds the drain after the member exits: a
# background descendant holding stderr open must not stall completion, while
# preserving a missing-command diagnostic and not failing a clean member.
rm -f "$LINGER_PID"
MISSING_FORM=linger-missing
run --affected --since HEAD --jobs 1
if [ "$got" = 1 ] && [ -s "$LINGER_PID" ] &&
   pid_alive "$(cat "$LINGER_PID")" &&
   ! grep -q 'could not relay member output' "$TMP/out" &&
   grep -q "^harnesses: $control_member: missing command: .*: ocannl_fixture_undefined_function: command not found$" "$TMP/out"; then
  report 0 'ordinary serial completion bounds stderr drain and preserves missing-command diagnostic'
else
  report 1 'ordinary serial completion bounds stderr drain and preserves missing-command diagnostic' \
    "exit $got; linger_alive=$([ -s "$LINGER_PID" ] && pid_alive "$(cat "$LINGER_PID")" && echo yes || echo no); $(tr '\n' '|' <"$TMP/out")"
fi
if [ -s "$LINGER_PID" ]; then kill -TERM "$(cat "$LINGER_PID")" 2>/dev/null || :; fi

rm -f "$LINGER_PID"
MISSING_FORM=linger-pass
run --affected --since HEAD --jobs 1
if [ "$got" = 0 ] && [ -s "$LINGER_PID" ] &&
   pid_alive "$(cat "$LINGER_PID")" &&
   ! grep -q 'could not relay member output' "$TMP/out" &&
   grep -qxF "HARNESS $control_member exit: 0" "$TMP/out"; then
  report 0 'ordinary serial bounded drain does not fail a clean member with a lingering stderr descendant'
else
  report 1 'ordinary serial bounded drain does not fail a clean member with a lingering stderr descendant' \
    "exit $got; linger_alive=$([ -s "$LINGER_PID" ] && pid_alive "$(cat "$LINGER_PID")" && echo yes || echo no); $(tr '\n' '|' <"$TMP/out")"
fi
if [ -s "$LINGER_PID" ]; then kill -TERM "$(cat "$LINGER_PID")" 2>/dev/null || :; fi

# Even when downstream stderr stops reading past the drain bound (filling the
# socket buffer), verdict capture still reads the complete stderr file and catches
# the trailing missing-command diagnostic. Synchronize on member progress and
# live-relay teardown rather than a fixed startup delay. Read PID, parent PID
# and state as process rows, then read each live dispatcher child's command
# as a whole for the private capture path. Command text may contain newlines.
MISSING_FORM=stalled-downstream
stall_tmp="$TMP/stall-tmp"
mkdir -p "$stall_tmp"
rm -f "$TMP/stall-done"
stall_rc=0
TMPDIR="$stall_tmp" STALL_DONE="$TMP/stall-done" \
  python3 - "$TMP" "$subject" "$TMP/stall.out" "$TMP/stall.err" "$stall_tmp" "$TMP/stall-done" <<'PY_STALL' || stall_rc=$?
import os, select, socket, subprocess, sys, time
cwd, subj, out_path, err_path, stall_tmp, done_path = sys.argv[1:7]
needle = stall_tmp + "/test-harnesses-output."
def relay_live():
    out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,stat="], text=True)
    for line in out.splitlines():
        pid, ppid, stat = line.split()
        if int(ppid) != proc.pid or stat.startswith(("Z", "z")):
            continue
        # The child can exit between the two ps calls.
        cmd = subprocess.run(["ps", "-ww", "-p", pid, "-o", "command="],
                             stdout=subprocess.PIPE, text=True)
        if cmd.returncode == 0 and needle in cmd.stdout:
            return True
    return False
def stderr_ready():
    return bool(select.select([reader], [], [], 0)[0])
# A child can enlarge a Linux pipe enough to absorb the entire fixture.
reader, writer = socket.socketpair()
writer.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16384)
with writer, open(out_path, "wb") as out_f:
    proc = subprocess.Popen([subj, "--affected", "--since", "HEAD", "--jobs", "1"],
                            cwd=cwd, stdout=out_f, stderr=writer)
deadline = time.monotonic() + 20.0
while time.monotonic() < deadline and not (os.path.exists(done_path) and stderr_ready()) and proc.poll() is None:
    time.sleep(0.05)
while time.monotonic() < deadline and relay_live() and proc.poll() is None:
    time.sleep(0.05)
chunks = []
while True:
    data = reader.recv(65536)
    if not data:
        break
    chunks.append(data)
reader.close()
rc = proc.wait(timeout=10)
with open(err_path, "wb") as err_f:
    err_f.write(b"".join(chunks))
sys.exit(rc)
PY_STALL
if [ "$stall_rc" = 1 ] &&
   grep -qxF "HARNESS $control_member exit: 1" "$TMP/stall.out" &&
   grep -qxF "harnesses: $control_member: live output cut after the drain bound; the verdict read the full capture" "$TMP/stall.err" &&
   grep -q "^harnesses: $control_member: missing command: .*: ocannl_fixture_undefined_function: command not found$" "$TMP/stall.err"; then
  report 0 'a stalled downstream stderr reader does not truncate verdict capture'
else
  report 1 'a stalled downstream stderr reader does not truncate verdict capture' \
    "exit $stall_rc; out=$(tr '\n' '|' <"$TMP/stall.out"); err_tail=$(tail -c 300 "$TMP/stall.err" | tr '\n' '|')"
fi

# --ci-real-dune owns both relays directly and bounds both drains as well.
cp "$fixture/$rd_member" "$TMP/rd-member-before-relay"
cat >"$fixture/$rd_member" <<'RD_LINGER'
#!/usr/bin/env bash
export LC_ALL=C
case $MISSING_FORM in
  linger-missing)
    sleep 15 >/dev/null &
    printf '%s\n' "$!" >"$LINGER_PID"
    ocannl_fixture_undefined_function ;;
  linger-both)
    sleep 15 &
    printf '%s\n' "$!" >"$LINGER_PID" ;;
esac
printf 'PASS  %s\n' "$EXTRA_PASS_LABEL"
exit 0
RD_LINGER
chmod +x "$fixture/$rd_member"
printf '# dune\n%s\t%s\n' "$rd_member" "$rd_label" >"$dune_list"
export EXTRA_PASS_LABEL=$rd_label
rm -f "$LINGER_PID"
MISSING_FORM=linger-missing
run --ci-real-dune --jobs 1
if [ "$got" = 1 ] && [ -s "$LINGER_PID" ] &&
   pid_alive "$(cat "$LINGER_PID")" &&
   ! grep -q 'could not relay member output' "$TMP/out" &&
   grep -q "^harnesses: $rd_member: missing command: .*: ocannl_fixture_undefined_function: command not found$" "$TMP/out" &&
   grep -q '; 0 real-dune check(s) did not pass$' "$TMP/out"; then
  report 0 '--ci-real-dune bounds stderr drain and preserves missing-command diagnostic and PASS check'
else
  report 1 '--ci-real-dune bounds stderr drain and preserves missing-command diagnostic and PASS check' \
    "exit $got; linger_alive=$([ -s "$LINGER_PID" ] && pid_alive "$(cat "$LINGER_PID")" && echo yes || echo no); $(tr '\n' '|' <"$TMP/out")"
fi
if [ -s "$LINGER_PID" ]; then kill -TERM "$(cat "$LINGER_PID")" 2>/dev/null || :; fi

rm -f "$LINGER_PID"
MISSING_FORM=linger-both
run --ci-real-dune --jobs 1
if [ "$got" = 0 ] && [ -s "$LINGER_PID" ] &&
   pid_alive "$(cat "$LINGER_PID")" &&
   ! grep -q 'could not relay member output' "$TMP/out" &&
   grep -q '; 0 real-dune check(s) did not pass$' "$TMP/out"; then
  report 0 '--ci-real-dune bounds stdout and stderr drains on a clean member and preserves PASS check'
else
  report 1 '--ci-real-dune bounds stdout and stderr drains on a clean member and preserves PASS check' \
    "exit $got; linger_alive=$([ -s "$LINGER_PID" ] && pid_alive "$(cat "$LINGER_PID")" && echo yes || echo no); $(tr '\n' '|' <"$TMP/out")"
fi
if [ -s "$LINGER_PID" ]; then kill -TERM "$(cat "$LINGER_PID")" 2>/dev/null || :; fi
unset EXTRA_PASS_LABEL LINGER_PID

# A TERM sent only to the dispatcher's PID must leave no relay process behind,
# in both ordinary serial mode (stderr relay) and --ci-real-dune (both relays),
# and each relay must be a direct child of the dispatcher (PPID = dispatcher PID).
cat >"$TMP/relay-hold-member" <<'RELAY_HOLD'
#!/usr/bin/env bash
printf '%s\n' "$$" >"$RELAY_MEMBER_PID"
: >"$RELAY_READY"
exec sleep 15
RELAY_HOLD
chmod +x "$TMP/relay-hold-member"
cp "$fixture/$control_member" "$TMP/control-before-term"
cp "$TMP/relay-hold-member" "$fixture/$control_member"
cp "$TMP/relay-hold-member" "$fixture/$rd_member"
relay_rows_for() { # TMPDIR_PREFIX -> prints `PID PPID` per live relay
  ps -ww -eo pid=,ppid=,stat=,command= 2>/dev/null |
    awk -v dir="$1" -v tag="test-harnesses-output." '
      $3 !~ /^[Zz]/ && index($0, dir "/" tag) > 0 { print $1 " " $2 }'
}
for term_mode in ordinary ci-real-dune; do
  relay_tmp="$TMP/relay-term-$term_mode"
  mkdir -p "$relay_tmp"
  rm -f "$TMP/relay-ready" "$TMP/relay-member.pid"
  case $term_mode in
    ordinary)
      want_relays=1
      term_args=(--affected --since HEAD --jobs 1) ;;
    ci-real-dune)
      want_relays=2
      term_args=(--ci-real-dune --jobs 1) ;;
  esac
  (cd "$TMP" && TMPDIR="$relay_tmp" RELAY_READY="$TMP/relay-ready" RELAY_MEMBER_PID="$TMP/relay-member.pid" \
    exec perl -e '$SIG{TERM} = "DEFAULT"; exec @ARGV;' "$subject" "${term_args[@]}") >"$TMP/term-$term_mode.out" 2>&1 &
  term_dpid=$!
  before_rows=
  term_ticks=0
  while [ "$term_ticks" -lt 100 ]; do
    if [ -e "$TMP/relay-ready" ]; then
      before_rows=$(relay_rows_for "$relay_tmp")
      before_count=$(printf '%s\n' "$before_rows" | awk 'NF { n++ } END { print n + 0 }')
      [ "$before_count" -ge "$want_relays" ] && break
    fi
    term_ticks=$((term_ticks + 1))
    sleep 0.05
  done
  before_count=$(printf '%s\n' "$before_rows" | awk 'NF { n++ } END { print n + 0 }')
  before_relays=$(printf '%s\n' "$before_rows" | awk 'NF { print $1 }')
  wrong_ppid=$(printf '%s\n' "$before_rows" | awk -v d="$term_dpid" 'NF && $2 != d { print $1 ":" $2 }')
  kill -TERM "$term_dpid" 2>/dev/null || :
  wait_ticks=0
  while pid_alive "$term_dpid" && [ "$wait_ticks" -lt 100 ]; do
    wait_ticks=$((wait_ticks + 1))
    sleep 0.05
  done
  if pid_alive "$term_dpid"; then
    kill -KILL "$term_dpid" 2>/dev/null || :
  fi
  term_rc=0
  wait "$term_dpid" 2>/dev/null || term_rc=$?
  after_rows=$(relay_rows_for "$relay_tmp")
  still_alive=
  for rpid in $before_relays; do
    if pid_alive "$rpid"; then
      still_alive="$still_alive $rpid"
    fi
  done
  if [ "$before_count" = "$want_relays" ] && [ -z "$wrong_ppid" ] && [ "$term_rc" = 143 ] &&
     [ -z "$after_rows" ] && [ -z "$still_alive" ]; then
    report 0 "TERM to dispatcher PID alone ($term_mode) exits 143 and leaves no relay process"
  else
    report 1 "TERM to dispatcher PID alone ($term_mode) exits 143 and leaves no relay process" \
      "rc=$term_rc dpid=$term_dpid before=$before_count (want $want_relays) wrong_ppid=[$wrong_ppid] after=[$after_rows] alive=[${still_alive# }]"
  fi
  for rpid in $before_relays $(printf '%s\n' "$after_rows" | awk 'NF { print $1 }'); do
    kill -TERM "$rpid" 2>/dev/null || :
  done
  if [ -s "$TMP/relay-member.pid" ]; then
    kill -TERM "$(cat "$TMP/relay-member.pid")" 2>/dev/null || :
  fi
done

# Through fleet_slot_rerun (gh-ocannl-2450): an untrapped TERM or HUP sent to
# the inner dispatcher PID must propagate 143/129 (never exit 0 or a stale $?)
# in both ordinary serial mode and --ci-real-dune, leave no relay process
# behind, and leave $slot_record empty when test-harnesses.sh itself dies on
# the signal.
slot_sig_fw=$TMP/slot-sig-fw.sh
cat >"$slot_sig_fw" <<'SLOT_SIG_FW'
#!/usr/bin/env bash
if [ "$1 $2 $3" = "execution slot --probe" ]; then
  echo "EXECUTION SLOT PROBE fakebox 4 1"
  exit 0
fi
while [ $# -gt 0 ] && [ "$1" != -- ]; do shift; done
shift
case ${SLOT_SIG_FW_MODE:-} in
  supervision-255)
    rc=0
    "$@" || rc=$?
    exit 255 ;;
esac
exec perl -e '
  $SIG{TERM} = "DEFAULT";
  $SIG{HUP} = "DEFAULT";
  if (defined $ENV{SLOT_INNER_PID} && length $ENV{SLOT_INNER_PID}) {
    my $tmp = "$ENV{SLOT_INNER_PID}.tmp.$$";
    open my $fh, ">", $tmp or die $!;
    print $fh "$$\n";
    close $fh or die $!;
    rename $tmp, $ENV{SLOT_INNER_PID} or die $!;
  }
  exec @ARGV or exit 127;
' "$@"
SLOT_SIG_FW
chmod +x "$slot_sig_fw"
for sig in TERM HUP; do
  case $sig in TERM) want=143 ;; HUP) want=129 ;; esac
  for term_mode in ordinary ci-real-dune; do
    relay_tmp="$TMP/slot-sig-$sig-$term_mode"
    mkdir -p "$relay_tmp"
    rm -f "$TMP/relay-ready" "$TMP/relay-member.pid" "$TMP/slot-inner.pid"
    case $term_mode in
      ordinary)
        want_relays=1
        term_args=(--affected --since HEAD --jobs 1) ;;
      ci-real-dune)
        want_relays=2
        term_args=(--ci-real-dune --jobs 1) ;;
    esac
    (cd "$TMP" && OCANNL_TOOL_FLEET_WORKER="$slot_sig_fw" SLOT_INNER_PID="$TMP/slot-inner.pid" \
      TMPDIR="$relay_tmp" RELAY_READY="$TMP/relay-ready" RELAY_MEMBER_PID="$TMP/relay-member.pid" \
      "$subject" "${term_args[@]}") >"$TMP/slot-sig-$sig-$term_mode.out" 2>&1 &
    outer_pid=$!
    before_rows=
    term_ticks=0
    while [ "$term_ticks" -lt 100 ]; do
      if [ -e "$TMP/relay-ready" ] && [ -s "$TMP/slot-inner.pid" ]; then
        before_rows=$(relay_rows_for "$relay_tmp")
        before_count=$(printf '%s\n' "$before_rows" | awk 'NF { n++ } END { print n + 0 }')
        [ "$before_count" -ge "$want_relays" ] && break
      fi
      term_ticks=$((term_ticks + 1))
      sleep 0.05
    done
    before_count=$(printf '%s\n' "$before_rows" | awk 'NF { n++ } END { print n + 0 }')
    before_relays=$(printf '%s\n' "$before_rows" | awk 'NF { print $1 }')
    inner_pid=$(cat "$TMP/slot-inner.pid" 2>/dev/null)
    [ -z "$inner_pid" ] || kill "-$sig" "$inner_pid" 2>/dev/null || :
    wait_ticks=0
    while pid_alive "$outer_pid" && [ "$wait_ticks" -lt 100 ]; do
      wait_ticks=$((wait_ticks + 1))
      sleep 0.05
    done
    if pid_alive "$outer_pid"; then
      kill -KILL "$outer_pid" 2>/dev/null || :
    fi
    outer_rc=0
    wait "$outer_pid" 2>/dev/null || outer_rc=$?
    after_rows=$(relay_rows_for "$relay_tmp")
    still_alive=
    for rpid in $before_relays; do
      if pid_alive "$rpid"; then
        still_alive="$still_alive $rpid"
      fi
    done
    if [ "$before_count" = "$want_relays" ] && [ "$outer_rc" = "$want" ] &&
       grep -qxF "harnesses: FAILED (exit $want): the harnesses under the fleet slot ended without a status" "$TMP/slot-sig-$sig-$term_mode.out" &&
       [ -z "$after_rows" ] && [ -z "$still_alive" ]; then
      report 0 "fleet_slot_rerun: $sig to inner dispatcher PID ($term_mode) exits $want and leaves no relay"
    else
      report 1 "fleet_slot_rerun: $sig to inner dispatcher PID ($term_mode) exits $want and leaves no relay" \
        "rc=$outer_rc inner=${inner_pid:-none} before=$before_count after=[$after_rows] alive=[${still_alive# }] out=$(tail -n 3 "$TMP/slot-sig-$sig-$term_mode.out" | tr '\n' '|')"
    fi
    for rpid in $before_relays $(printf '%s\n' "$after_rows" | awk 'NF { print $1 }'); do
      kill -TERM "$rpid" 2>/dev/null || :
    done
    if [ -s "$TMP/relay-member.pid" ]; then
      kill -TERM "$(cat "$TMP/relay-member.pid")" 2>/dev/null || :
    fi
  done
  # Independent pin of test-harnesses.sh's own record handling: untrapped TERM/HUP
  # must leave $slot_record empty rather than writing the EXIT trap's stale $?.
  direct_rec=$TMP/direct-slot-$sig.rec
  direct_tmp=$TMP/direct-slot-$sig
  mkdir -p "$direct_tmp"
  rm -f "$direct_rec" "$TMP/relay-ready" "$TMP/relay-member.pid"
  (cd "$TMP" && OCANNL_TOOL_HARNESSES_IN_SLOT="$direct_rec" TMPDIR="$direct_tmp" \
    RELAY_READY="$TMP/relay-ready" RELAY_MEMBER_PID="$TMP/relay-member.pid" \
    exec perl -e '$SIG{TERM} = "DEFAULT"; $SIG{HUP} = "DEFAULT"; exec @ARGV or exit 127;' \
      "$subject" --ci-real-dune --jobs 1) >"$TMP/direct-slot-$sig.out" 2>&1 &
  direct_pid=$!
  term_ticks=0
  while [ "$term_ticks" -lt 100 ] && [ ! -e "$TMP/relay-ready" ]; do
    term_ticks=$((term_ticks + 1))
    sleep 0.05
  done
  kill "-$sig" "$direct_pid" 2>/dev/null || :
  wait_ticks=0
  while pid_alive "$direct_pid" && [ "$wait_ticks" -lt 100 ]; do
    wait_ticks=$((wait_ticks + 1))
    sleep 0.05
  done
  if pid_alive "$direct_pid"; then kill -KILL "$direct_pid" 2>/dev/null || :; fi
  direct_rc=0
  wait "$direct_pid" 2>/dev/null || direct_rc=$?
  if [ "$direct_rc" = "$want" ] && [ -e "$direct_rec" ] && [ ! -s "$direct_rec" ]; then
    report 0 "test-harnesses.sh leaves slot_record empty on untrapped $sig (exit $want)"
  else
    report 1 "test-harnesses.sh leaves slot_record empty on untrapped $sig (exit $want)" \
      "rc=$direct_rc rec=[$(cat "$direct_rec" 2>/dev/null || echo missing)]"
  fi
  if [ -s "$TMP/relay-member.pid" ]; then
    kill -TERM "$(cat "$TMP/relay-member.pid")" 2>/dev/null || :
  fi
done
# Under --timings, an untrapped TERM to the serial dispatcher PID still leaves
# slot_record empty and prints the in-flight member's elapsed seconds.
direct_rec=$TMP/direct-slot-timings.rec
direct_tmp=$TMP/direct-slot-timings
mkdir -p "$direct_tmp"
rm -f "$direct_rec" "$TMP/relay-ready" "$TMP/relay-member.pid"
(cd "$TMP" && OCANNL_TOOL_HARNESSES_IN_SLOT="$direct_rec" TMPDIR="$direct_tmp" \
  RELAY_READY="$TMP/relay-ready" RELAY_MEMBER_PID="$TMP/relay-member.pid" \
  exec perl -e '$SIG{TERM} = "DEFAULT"; exec @ARGV or exit 127;' \
    "$subject" --timings --affected --since HEAD --jobs 1) >"$TMP/direct-slot-timings.out" 2>&1 &
direct_pid=$!
term_ticks=0
while [ "$term_ticks" -lt 100 ] && [ ! -e "$TMP/relay-ready" ]; do
  term_ticks=$((term_ticks + 1))
  sleep 0.05
done
kill -TERM "$direct_pid" 2>/dev/null || :
wait_ticks=0
while pid_alive "$direct_pid" && [ "$wait_ticks" -lt 100 ]; do
  wait_ticks=$((wait_ticks + 1))
  sleep 0.05
done
if pid_alive "$direct_pid"; then kill -KILL "$direct_pid" 2>/dev/null || :; fi
direct_rc=0
wait "$direct_pid" 2>/dev/null || direct_rc=$?
if [ "$direct_rc" = 143 ] && [ -e "$direct_rec" ] && [ ! -s "$direct_rec" ] &&
   grep -qxF 'harnesses: timings:' "$TMP/direct-slot-timings.out" &&
   grep -Eq "^  HARNESS $control_member interrupted after [0-9]+s \(in flight\)$" "$TMP/direct-slot-timings.out"; then
  report 0 '--timings prints in-flight serial member time on untrapped TERM while leaving slot_record empty'
else
  report 1 '--timings prints in-flight serial member time on untrapped TERM while leaving slot_record empty' \
    "rc=$direct_rc rec=[$(cat "$direct_rec" 2>/dev/null || echo missing)] out=$(tail -n 6 "$TMP/direct-slot-timings.out" | tr '\n' '|')"
fi
if [ -s "$TMP/relay-member.pid" ]; then
  kill -TERM "$(cat "$TMP/relay-member.pid")" 2>/dev/null || :
fi

# Independent pin of fleet_slot_rerun's signal-exit guard (gh-ocannl-2450):
# even if a caller's EXIT trap writes 0 or a stale non-zero status on untrapped
# TERM/HUP, fleet_slot_rerun refuses to override the signal exit (129..192);
# meanwhile a supervision exit 255 still yields to a clean recorded 0, and an
# inner tool that explicitly recorded 143 keeps its own verdict cleanly.
exit_trap_inner=$TMP/exit-trap-inner.sh
cat >"$exit_trap_inner" <<'EXIT_TRAP_INNER'
#!/usr/bin/env bash
set -u
slot_record=${TEST_PROBE_IN_SLOT-}
unset TEST_PROBE_IN_SLOT
[ -z "$slot_record" ] || : >"$slot_record" || exit 2
trap '' HUP INT TERM
trap - HUP INT TERM
trap 'status=$?; [ -z "$slot_record" ] || echo "$status" >"$slot_record"' EXIT
case ${INNER_MODE:-} in
  normal-zero) exit 0 ;;
  caught-term) exit 143 ;;
  stale-zero)
    true
    "$HOLD_CHILD" ;;
  stale-one)
    if true; then false; fi
    "$HOLD_CHILD" ;;
esac
EXIT_TRAP_INNER
chmod +x "$exit_trap_inner"
for sig in TERM HUP; do
  case $sig in TERM) want=143 signum=15 ;; HUP) want=129 signum=1 ;; esac
  for stale in zero one; do
    case $stale in zero) stale_val=0 ;; one) stale_val=1 ;; esac
    probe_dir=$TMP/rerun-guard-$sig-$stale
    rm -rf "$probe_dir"; mkdir -p "$probe_dir"
    rm -f "$TMP/inner.ready" "$TMP/inner-hold.pid" "$TMP/slot-inner.pid"
    (
      . "$fixture/tools/fleet-worker-candidates.sh"
      OCANNL_TOOL_FLEET_WORKER="$slot_sig_fw" SLOT_INNER_PID="$TMP/slot-inner.pid" \
        INNER_MODE="stale-$stale" HOLD_CHILD="$TMP/relay-hold-member" \
        RELAY_READY="$TMP/inner.ready" RELAY_MEMBER_PID="$TMP/inner-hold.pid" \
        fleet_slot_rerun TEST_PROBE_IN_SLOT "$probe_dir" probe "the probe" -- \
          "$subject_bash" "$exit_trap_inner"
    ) >"$TMP/rerun-guard-$sig-$stale.out" 2>&1 &
    guard_pid=$!
    term_ticks=0
    while [ "$term_ticks" -lt 100 ] && { [ ! -e "$TMP/inner.ready" ] || [ ! -s "$TMP/slot-inner.pid" ]; }; do
      term_ticks=$((term_ticks + 1))
      sleep 0.05
    done
    inner_pid=$(cat "$TMP/slot-inner.pid" 2>/dev/null)
    [ -z "$inner_pid" ] || kill "-$sig" "$inner_pid" 2>/dev/null || :
    wait_ticks=0
    while pid_alive "$guard_pid" && [ "$wait_ticks" -lt 100 ]; do
      wait_ticks=$((wait_ticks + 1))
      sleep 0.05
    done
    if pid_alive "$guard_pid"; then
      kill -KILL "$guard_pid" 2>/dev/null || :
    fi
    guard_rc=0
    wait "$guard_pid" 2>/dev/null || guard_rc=$?
    if [ -s "$TMP/inner-hold.pid" ]; then
      kill -TERM "$(cat "$TMP/inner-hold.pid")" 2>/dev/null || :
    fi
    want_line="probe: FAILED (exit $want): the probe under the fleet slot died on signal $signum (recorded $stale_val ignored)"
    if [ "$guard_rc" = "$want" ] && [ "$(tail -n 1 "$TMP/rerun-guard-$sig-$stale.out")" = "$want_line" ]; then
      report 0 "fleet_slot_rerun refuses stale recorded $stale_val on untrapped $sig (exit $want)"
    else
      report 1 "fleet_slot_rerun refuses stale recorded $stale_val on untrapped $sig (exit $want)" \
        "rc=$guard_rc last=[$(tail -n 1 "$TMP/rerun-guard-$sig-$stale.out")]"
    fi
  done
done
probe_dir=$TMP/rerun-guard-255
rm -rf "$probe_dir"; mkdir -p "$probe_dir"
guard_rc=0
(
  . "$fixture/tools/fleet-worker-candidates.sh"
  OCANNL_TOOL_FLEET_WORKER="$slot_sig_fw" SLOT_SIG_FW_MODE=supervision-255 INNER_MODE=normal-zero \
    fleet_slot_rerun TEST_PROBE_IN_SLOT "$probe_dir" probe "the probe" -- \
      "$subject_bash" "$exit_trap_inner"
) >"$TMP/rerun-guard-255.out" 2>&1 || guard_rc=$?
if [ "$guard_rc" = 0 ]; then
  report 0 'fleet_slot_rerun keeps recorded 0 when wrapper supervision exits 255'
else
  report 1 'fleet_slot_rerun keeps recorded 0 when wrapper supervision exits 255' "rc=$guard_rc; $(cat "$TMP/rerun-guard-255.out")"
fi
probe_dir=$TMP/rerun-guard-caught-term
rm -rf "$probe_dir"; mkdir -p "$probe_dir"
guard_rc=0
(
  . "$fixture/tools/fleet-worker-candidates.sh"
  OCANNL_TOOL_FLEET_WORKER="$slot_sig_fw" INNER_MODE=caught-term \
    fleet_slot_rerun TEST_PROBE_IN_SLOT "$probe_dir" probe "the probe" -- \
      "$subject_bash" "$exit_trap_inner"
) >"$TMP/rerun-guard-caught-term.out" 2>&1 || guard_rc=$?
if [ "$guard_rc" = 143 ] && ! grep -q 'ignored' "$TMP/rerun-guard-caught-term.out"; then
  report 0 'fleet_slot_rerun preserves an explicit recorded 143 without a spurious ignored line'
else
  report 1 'fleet_slot_rerun preserves an explicit recorded 143 without a spurious ignored line' \
    "rc=$guard_rc; $(cat "$TMP/rerun-guard-caught-term.out")"
fi

cp "$TMP/control-before-term" "$fixture/$control_member"
cp "$TMP/rd-member-before-relay" "$fixture/$rd_member"

modern_version=$("$subject_bash" -c 'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"')
if [ "$system_bash_version" = 3.2 ] && [ "$modern_version" != 3.2 ]; then
  # The production Mac pin takes precedence over PATH. Exercise the same
  # dispatcher with that one decision bypassed to cover its other branch.
  modern_subject=$fixture/tools/modern-command-check.sh
  sed 's|^if /bin/bash -c |if false \&\& /bin/bash -c |' "$subject" >"$modern_subject" || exit 2
  chmod +x "$modern_subject"
  missing_cases "$modern_subject" "$modern_version" modern
fi
mv "$TMP/test-run.before-missing" "$fixture/tools/test-run.sh" || exit 2
cp "$TMP/member-before-bash-control" "$fixture/$control_member"
unset MISSING_MEMBER MISSING_FORM

# The same planted expansion passes under a modern Bash when one is on PATH.
modern_empty_array() {
  local version control_rc=0
  version=$("$subject_bash" -c 'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"')
  if ! empty_array_expands "$version"; then
    harness_not_applicable "PATH Bash $subject_bash ($version) predates 4.4; no modern Bash witness here"
    return
  fi
  "$subject_bash" "$TMP/empty-array.sh" >"$TMP/modern-control" 2>&1 || control_rc=$?
  report "$control_rc" 'Bash interpreter: empty-array control passes under the modern PATH Bash'
}
harness_leg_run '1: modern PATH Bash expands nounset empty arrays' modern_empty_array

# macOS mawk pin (gh-ocannl-2414): on Darwin, tools/test-harnesses.sh pins `awk`
# to `mawk` inside its private interpreter directory (searching PATH then
# standard Homebrew fallbacks), refuses with `brew install mawk` before taking a
# fleet slot or running any member when mawk is absent (never falling back to
# BWK awk), leaves `--list` interpreter-independent, and leaves Linux untouched.
mawk_member=$(head -n 1 "$TMP/shell")
cp "$fixture/$mawk_member" "$TMP/member-before-mawk"
# A minimal PATH holding every standard tool the dispatcher needs, without mawk
# (even on Debian/Ubuntu where /usr/bin/mawk lives beside /usr/bin/awk).
mawk_clean_bin=$TMP/mawk-clean-bin
mkdir -p "$mawk_clean_bin"
(
  export MSYS=winsymlinks:sys
  for tool in bash sh env uname mktemp ln rm cat sed grep tr wc sort head tail cut dirname basename chmod perl awk sleep; do
    tool_path=$(type -P "$tool" 2>/dev/null || :)
    [ -n "$tool_path" ] && ln -s "$tool_path" "$mawk_clean_bin/$tool"
  done
)
mawk_darwin_bin=$TMP/mawk-darwin-bin
mawk_linux_bin=$TMP/mawk-linux-bin
mkdir -p "$mawk_darwin_bin" "$mawk_linux_bin"
printf '#!/bin/sh\necho Darwin\n' >"$mawk_darwin_bin/uname"
printf '#!/bin/sh\necho Linux\n' >"$mawk_linux_bin/uname"
chmod +x "$mawk_darwin_bin/uname" "$mawk_linux_bin/uname"

# Remove Homebrew fallbacks in a fixture copy so the missing-mawk refusal is
# deterministic even on Macs with /opt/homebrew/bin/mawk installed.
mawk_no_fallback=$fixture/tools/test-harnesses-no-fallback.sh
python3 - "$subject" "$mawk_no_fallback" <<'PY_MAWK_NO_FB' || exit 2
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
anchor = 'darwin_mawk_fallbacks=(/opt/homebrew/bin/mawk /usr/local/bin/mawk)'
assert text.count(anchor) == 1
Path(sys.argv[2]).write_text(text.replace(anchor, 'darwin_mawk_fallbacks=()'))
PY_MAWK_NO_FB
chmod +x "$mawk_no_fallback"

# Missing mawk on Darwin: refuses with exit 2 naming `brew install mawk`, takes
# no fleet slot, and executes no member.
: >"$RECORD"
: >"$TMP/mawk-fw-calls"
mawk_missing_rc=0
(cd "$TMP" && env PATH="$mawk_darwin_bin:$mawk_clean_bin" OCANNL_TOOL_FLEET_WORKER="$fake_fw" \
  FAKE_FW_CALLS="$TMP/mawk-fw-calls" "$mawk_no_fallback" --member "$mawk_member") >"$TMP/mawk-missing.out" 2>&1 || mawk_missing_rc=$?
if [ "$mawk_missing_rc" = 2 ] && [ ! -s "$RECORD" ] && [ ! -s "$TMP/mawk-fw-calls" ] &&
   grep -qF 'brew install mawk' "$TMP/mawk-missing.out" &&
   grep -qF 'no fallback' "$TMP/mawk-missing.out"; then
  report 0 'macOS mawk pin: missing mawk refuses (exit 2) naming brew install mawk before fleet slot or member'
else
  report 1 'macOS mawk pin: missing mawk refuses (exit 2) naming brew install mawk before fleet slot or member' \
    "exit $mawk_missing_rc; calls=$(cat "$TMP/mawk-fw-calls"); out=$(cat "$TMP/mawk-missing.out")"
fi

# --list on Darwin stays interpreter-independent even when mawk is absent.
: >"$RECORD"
mawk_list_rc=0
(cd "$TMP" && env PATH="$mawk_darwin_bin:$mawk_clean_bin" "$mawk_no_fallback" --member "$mawk_member" --list) \
  >"$TMP/mawk-list.out" 2>&1 || mawk_list_rc=$?
if [ "$mawk_list_rc" = 0 ] && [ ! -s "$RECORD" ] && [ "$(cat "$TMP/mawk-list.out")" = "$mawk_member" ]; then
  report 0 'macOS mawk pin: --list stays interpreter-independent when mawk is absent'
else
  report 1 'macOS mawk pin: --list stays interpreter-independent when mawk is absent' \
    "exit $mawk_list_rc; out=$(cat "$TMP/mawk-list.out")"
fi

# Linux with no mawk anywhere runs unaffected and keeps the HARNESS line free of `; awk`.
cat >"$fixture/$mawk_member" <<'MAWK_PROBE_LINUX'
#!/usr/bin/env bash
printf 'awk_path=%s\n' "$(type -P awk)"
MAWK_PROBE_LINUX
chmod +x "$fixture/$mawk_member"
mawk_linux_rc=0
(cd "$TMP" && env PATH="$mawk_linux_bin:$mawk_clean_bin" "$mawk_no_fallback" --member "$mawk_member") \
  >"$TMP/mawk-linux.out" 2>&1 || mawk_linux_rc=$?
if [ "$mawk_linux_rc" = 0 ] &&
   grep -qxF "awk_path=$mawk_clean_bin/awk" "$TMP/mawk-linux.out" &&
   ! grep -qF '; awk ' "$TMP/mawk-linux.out"; then
  report 0 'macOS mawk pin: Linux is unaffected when mawk is absent and leaves awk unpinned'
else
  report 1 'macOS mawk pin: Linux is unaffected when mawk is absent and leaves awk unpinned' \
    "exit $mawk_linux_rc; out=$(cat "$TMP/mawk-linux.out")"
fi

# Present mawk on Darwin: pins `awk` for direct, nested bash, and env-shebang
# calls at both --jobs 1 and --jobs 4, absolutizing a relative PATH entry and
# honoring a fallback path when PATH has no mawk.
mkdir -p "$TMP/mawk-stub-dir"
mawk_stub_dir=$(CDPATH= cd -- "$TMP/mawk-stub-dir" && pwd)
cat >"$mawk_stub_dir/mawk" <<'MAWK_STUB'
#!/bin/sh
printf 'STUB_MAWK:%s\n' "$*"
MAWK_STUB
chmod +x "$mawk_stub_dir/mawk"
cat >"$TMP/awk-shebang.awk" <<'AWK_SHEBANG'
#!/usr/bin/env awk
BEGIN { print "unused" }
AWK_SHEBANG
chmod +x "$TMP/awk-shebang.awk"
export AWK_SHEBANG_SUBJECT="$TMP/awk-shebang.awk"
cat >"$fixture/$mawk_member" <<'MAWK_PROBE_DARWIN'
#!/usr/bin/env bash
printf 'direct=%s\n' "$(awk probe-direct)"
printf 'nested=%s\n' "$(bash -c 'awk probe-nested')"
printf 'shebang=%s\n' "$("$AWK_SHEBANG_SUBJECT")"
MAWK_PROBE_DARWIN
chmod +x "$fixture/$mawk_member"

for width in 1 4; do
  mawk_pin_rc=0
  (cd "$TMP" && env PATH="mawk-stub-dir:$mawk_darwin_bin:$mawk_clean_bin" \
    "$mawk_no_fallback" --member "$mawk_member" --jobs "$width") >"$TMP/mawk-pin-$width.out" 2>&1 || mawk_pin_rc=$?
  if [ "$mawk_pin_rc" = 0 ] &&
     grep -qF "; awk $mawk_stub_dir/mawk)" "$TMP/mawk-pin-$width.out" &&
     grep -qxF 'direct=STUB_MAWK:probe-direct' "$TMP/mawk-pin-$width.out" &&
     grep -qxF 'nested=STUB_MAWK:probe-nested' "$TMP/mawk-pin-$width.out" &&
     grep -qxF "shebang=STUB_MAWK:$TMP/awk-shebang.awk" "$TMP/mawk-pin-$width.out"; then
    report 0 "macOS mawk pin: Darwin pins direct, nested and env-shebang awk via relative PATH (--jobs $width)"
  else
    report 1 "macOS mawk pin: Darwin pins direct, nested and env-shebang awk via relative PATH (--jobs $width)" \
      "exit $mawk_pin_rc; out=$(cat "$TMP/mawk-pin-$width.out")"
  fi
done

# Fallback lookup when PATH lacks mawk.
mawk_with_fb=$fixture/tools/test-harnesses-with-fb.sh
python3 - "$subject" "$mawk_with_fb" "$mawk_stub_dir/mawk" <<'PY_MAWK_FB' || exit 2
from pathlib import Path
import sys
text = Path(sys.argv[1]).read_text()
anchor = 'darwin_mawk_fallbacks=(/opt/homebrew/bin/mawk /usr/local/bin/mawk)'
assert text.count(anchor) == 1
Path(sys.argv[2]).write_text(text.replace(anchor, f'darwin_mawk_fallbacks=("{sys.argv[3]}")'))
PY_MAWK_FB
chmod +x "$mawk_with_fb"
mawk_fb_rc=0
(cd "$TMP" && env PATH="$mawk_darwin_bin:$mawk_clean_bin" "$mawk_with_fb" --member "$mawk_member") \
  >"$TMP/mawk-fb.out" 2>&1 || mawk_fb_rc=$?
if [ "$mawk_fb_rc" = 0 ] &&
   grep -qF "; awk $mawk_stub_dir/mawk)" "$TMP/mawk-fb.out" &&
   grep -qxF 'direct=STUB_MAWK:probe-direct' "$TMP/mawk-fb.out"; then
  report 0 'macOS mawk pin: Darwin falls back to configured mawk path when PATH lacks mawk'
else
  report 1 'macOS mawk pin: Darwin falls back to configured mawk path when PATH lacks mawk' \
    "exit $mawk_fb_rc; out=$(cat "$TMP/mawk-fb.out")"
fi

# Planted #2244 control with real mawk: `in`-inside-assignment yields `[; x]`
# under mawk (failing the pinned Darwin run) while macOS BWK `/usr/bin/awk`
# yields `[x]` (passing unpinned).
planted_2244_leg() {
  if [ -z "$host_mawk" ]; then
    harness_not_applicable 'no real mawk installed on this host for the #2244 control'
    return
  fi
  local real_mawk_dir=$TMP/real-mawk-bin
  rm -rf "$real_mawk_dir"; mkdir -p "$real_mawk_dir"
  ln -s "$host_mawk" "$real_mawk_dir/mawk"
  cat >"$fixture/$mawk_member" <<'PLANTED_2244'
#!/usr/bin/env bash
out=$(awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }')
printf '%s\n' "$out"
[ "$out" = 'got=[x]' ]
PLANTED_2244
  chmod +x "$fixture/$mawk_member"
  local pinned_rc=0
  (cd "$TMP" && env PATH="$real_mawk_dir:$mawk_darwin_bin:$mawk_clean_bin" \
    "$mawk_no_fallback" --member "$mawk_member") >"$TMP/mawk-2244-pinned.out" 2>&1 || pinned_rc=$?
  if [ "$pinned_rc" = 1 ] && grep -qxF 'got=[; x]' "$TMP/mawk-2244-pinned.out"; then
    report 0 'macOS mawk pin: planted #2244 in-inside-assignment fails under pinned mawk (got=[; x])'
  else
    report 1 'macOS mawk pin: planted #2244 in-inside-assignment fails under pinned mawk (got=[; x])' \
      "exit $pinned_rc; out=$(cat "$TMP/mawk-2244-pinned.out")"
  fi
  if [ "$(uname -s 2>/dev/null)" = Darwin ] && [ -x /usr/bin/awk ]; then
    local unpinned_rc=0
    (cd "$TMP" && env PATH="/usr/bin:/bin" "$fixture/$mawk_member") >"$TMP/mawk-2244-unpinned.out" 2>&1 || unpinned_rc=$?
    if [ "$unpinned_rc" = 0 ] && grep -qxF 'got=[x]' "$TMP/mawk-2244-unpinned.out"; then
      report 0 'macOS mawk pin: same planted #2244 script passes unpinned under macOS BWK /usr/bin/awk (got=[x])'
    else
      report 1 'macOS mawk pin: same planted #2244 script passes unpinned under macOS BWK /usr/bin/awk (got=[x])' \
        "exit $unpinned_rc; out=$(cat "$TMP/mawk-2244-unpinned.out")"
    fi
  fi
}
harness_leg_run '2: planted #2244 control fails under pinned mawk' planted_2244_leg

# Automatic mutant-anchor self-check (gh-ocannl-2967): under --affected
# --since BASE, editing a mutant control/anchor in tools/test-affected-tests.sh
# or an anchored line in tools/affected-tests.sh appends one targeted
# `tools/test-affected-tests.sh --self-check --only '...'` run; unrelated edits
# trigger nothing extra.
affected_mutant_self_check_leg() {
  local sc_repo=$TMP/self-check-repo real_repo=$TMP/real-anchor-repo
  local sc_rc sc_argv_dir=$TMP/sc-argv-dir sc_argv=$TMP/sc-argv
  local real_helper=$TMP/real-run-affected-mutant.sh real_rank mutant_path
  rm -rf "$sc_repo" "$real_repo" "$sc_argv_dir" "$real_helper"

  sc_stage_repo() { # DIR
    local dst=$1 rel script
    mkdir -p "$dst/tools" || return 1
    cp "$here/test-harnesses.sh" "$here/fleet-worker-candidates.sh" \
      "$here/test-run.sh" "$dst/tools/" || return 1
    while IFS= read -r rel; do
      mkdir -p "$dst/$(dirname "$rel")" && cp "$here/../$rel" "$dst/$rel" || return 1
    done < <(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$here/test-run.sh")
    while IFS= read -r script; do
      [ "$script" = tools/test-affected-tests.sh ] && continue
      mkdir -p "$dst/$(dirname "$script")" || return 1
      printf '#!/usr/bin/env bash\nexit 0\n' >"$dst/$script" || return 1
      chmod +x "$dst/$script" || return 1
    done <"$TMP/all"
  }
  sc_git_in() { # DIR GIT-ARGS...
    local dir=$1; shift
    git -C "$dir" -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"
  }
  # Extract the real run_affected_mutant body verbatim from tools/test-affected-tests.sh
  # so executable regression controls pin the shipping helper without requiring dune.
  awk '/^run_affected_mutant\(\) \{/,/^\}/' "$here/test-affected-tests.sh" >"$real_helper" || {
    harness_abandon 'could not extract run_affected_mutant from tools/test-affected-tests.sh'; return
  }
  [ -s "$real_helper" ] || {
    harness_abandon 'extracted run_affected_mutant body was empty'; return
  }
  mkdir -p "$sc_argv_dir" || { harness_abandon 'could not create sc_argv_dir'; return; }
  sc_stage_repo "$sc_repo" || { harness_abandon 'could not stage synthetic self-check fixture'; return; }

  # Fixture-owned reader for synthetic controls (no production affected-tests.sh literals).
  cat >"$sc_repo/tools/affected-tests.sh" <<'SC_AFF' || { harness_abandon 'could not write synthetic affected-tests.sh'; return; }
#!/usr/bin/env bash
[ "${OCANNL_TOOL_AFFECTED_NEEDS_DUNE:-0}" != 1 ] || exit 3
printf 'tools/test-affected-tests.sh\n'
printf 'affected: 1 harness command(s) from 1 changed path(s)\n' >&2
exit 0
# Fixture-owned anchor lines:
my %fx_rank = (main => 4, guess => 3);
for (@{$fx_rule{$t}}) { $fx_hit{$_} = 1; }
if ($fx_multi_a) {
if ($fx_multi_b) {
next unless $fx_wrap > $now;
return 0 unless $fx_shared;
my $fx_cont_prefix = 1;
my $fx_cont_scalar = "ab";
my $fx_wrapped_hctl = 1;
SC_AFF
  chmod +x "$sc_repo/tools/affected-tests.sh" || { harness_abandon 'could not chmod synthetic affected-tests.sh'; return; }

  # Synthetic tools/test-affected-tests.sh exercising every recognised form with
  # fixture-owned anchors: control (with '\'' escape), scalar variables, continued
  # command prefixes, continued scalar values, --edit with ERE metacharacters,
  # harness_leg_run functions (including a local hctl wrapper), shared multi-assignment
  # between closed legs, and a decoy heredoc inside an unrelated leg.
  cat >"$sc_repo/tools/test-affected-tests.sh" <<'SC_TEST' || { harness_abandon 'could not write synthetic test-affected-tests.sh'; return; }
#!/usr/bin/env bash
: tools/affected-tests.sh
if [ -n "${SC_ARGV_DIR:-}" ]; then
  line='argv:'
  for a in "$@"; do line="$line [$a]"; done
  printf '%s\n' "$line" >"$SC_ARGV_DIR/$$"
fi
control() {
  local label="negative control: $1" from=$2 to=$3
  shift 3
  run_affected_mutant "$label" "$from" "$to" --files x || exit 1
}
if [ "${1:-}" = --self-check ]; then
  printf 'OUT_SELF_CHECK %s\n' "$*"
  [ "${SC_EXEC_REAL_HELPER:-0}" = 1 ] || exit 0
  repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 2
  out=$TMP/sc-helper-out err=$TMP/sc-helper-err self_check=1 pending_mutant=
  failures=0 harness_checks=0
  git_q() { git -C "$repo" "$@"; }
  # shellcheck disable=SC1090
  . "$SC_HARNESS_SUPPORT"
  harness_leg() { [ "$1" = 'negative controls' ]; }
  harness_leg_run() { :; }
  # shellcheck disable=SC1090
  . "$SC_REAL_HELPER"
else
  printf 'OUT_NORMAL %s\n' "$*"
  exit 0
fi
# Fixture declarations below are read statically by test-harnesses.sh's
# mutant-anchor detector, and executed on --self-check when SC_EXEC_REAL_HELPER=1.
if harness_leg 'negative controls'; then
  control 'the fx_rank'"'"'s tier control' \
    'my %fx_rank = (main => 4, guess => 3);' \
    'my %fx_rank = (main => 4);' \
    --files docs/other.md -- @t1/runtest-a
fi
shared_between_from='return 0 unless $fx_shared;' shared_between_to='return 0;'
if harness_leg 'link_deps reach control'; then
  link_loop='for (@{$fx_rule{$t}}) {'
  link_assignment='$fx_hit{$_} = 1; }'
  if run_affected_mutant 'link_deps' "$link_loop $link_assignment" "$link_loop" HEAD; then
    expect_mutant 'link_deps' 0
  fi
fi
if harness_leg 'shared multi assign'; then
  if run_affected_mutant 'shared' "$shared_between_from" "$shared_between_to" HEAD; then
    expect_mutant 'shared' 0
  fi
fi
if harness_leg 'continued prefix'; then
  if FX_ENV=1 \
      run_affected_mutant 'cont_prefix' \
      'my $fx_cont_prefix = 1;' 'my $fx_cont_prefix = 0;' HEAD; then
    expect_mutant 'cont_prefix' 0
  fi
fi
if harness_leg 'continued scalar'; then
  cont_s='my $fx_cont_'\
'scalar = "ab";'
  if run_affected_mutant 'cont_scalar' "$cont_s" 'my $fx_cont_scalar = "";' HEAD; then
    expect_mutant 'cont_scalar' 0
  fi
fi
if harness_leg 'with .dot (parens)'; then
  if run_affected_mutant 'multi' \
      'if ($fx_multi_a) {' 'if (0) {' \
      --edit 'if ($fx_multi_b) {' 'if (0) {' \
      HEAD; then
    report_mutant 0 'multi'
  fi
fi
leg_wrapped() {
  reach_control 'wrapped reach' \
    'next unless $fx_wrap > $now;' 'next;' \
    HEAD -- @t1/a -- @t1/b
}
harness_leg_run 'wrapped leg' leg_wrapped
leg_hctl_wrapped() {
  hctl() {
    if run_affected_mutant "negative control: $1" "$2" "$3" --files x; then
      report_mutant 0 "negative control: $1"
    fi
  }
  hctl 'wrapped hctl check' 'my $fx_wrapped_hctl = 1;' 'my $fx_wrapped_hctl = 0;'
}
harness_leg_run 'wrapped hctl leg' leg_hctl_wrapped
if harness_leg 'unrelated leg'; then
  cat >/dev/null <<'DECOY'
control 'decoy inside heredoc' 'my %fx_rank = (main => 4, guess => 3);' 'x' --files a -- b
DECOY
  report 0 'plain check'
fi
SC_TEST
  chmod +x "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'could not chmod synthetic test-affected-tests.sh'; return; }
  { sc_git_in "$sc_repo" init -q &&
    mkdir -p "$sc_repo/.git/info" &&
    printf '%s\n' '/tools/affected-mutant.sh' >>"$sc_repo/.git/info/exclude" &&
    sc_git_in "$sc_repo" add -A &&
    sc_git_in "$sc_repo" commit -qm base; } || { harness_abandon 'could not initialize synthetic git repo'; return; }

  sc_run() {
    sc_rc=0
    rm -rf "$sc_argv_dir" && mkdir -p "$sc_argv_dir" || return 1
    : >"$sc_argv" || return 1
    (cd "$TMP" && env TMP="$TMP" SC_ARGV_DIR="$sc_argv_dir" SC_REAL_HELPER="$real_helper" \
      SC_HARNESS_SUPPORT="$here/../scripts/harness-support.sh" "$@" \
      "$subject_bash" "$sc_repo/tools/test-harnesses.sh" "${sc_args[@]}") \
      >"$TMP/sc-out" 2>&1 || sc_rc=$?
    local f
    for f in "$sc_argv_dir"/*; do
      [ -f "$f" ] || continue
      cat "$f" >>"$sc_argv" || return 1
    done
  }

  # 1. staging#2872 shape: editing the anchored `%fx_rank` line in tools/affected-tests.sh
  #    automatically appends `--self-check --only '^negative controls$'`.
  perl -0777 -pi -e 's/\Qmy %fx_rank = (main => 4, guess => 3);\E/my %fx_rank = (main => 5, guess => 3);/' \
    "$sc_repo/tools/affected-tests.sh" || { harness_abandon 'could not mutate synthetic %fx_rank'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed on %fx_rank --list'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF 'tools/test-affected-tests.sh' "$TMP/sc-out" &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^negative controls\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing anchored %fx_rank line adds --self-check --only for negative controls'
  else
    report 1 'mutant self-check: editing anchored %fx_rank line adds --self-check --only for negative controls' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi

  # Running serial (--jobs 1) and parallel (--jobs 2) runs both legs without clobbering outputs.
  local width
  for width in 1 2; do
    sc_args=(--affected --since HEAD --jobs "$width")
    sc_run || { harness_abandon "sc_run failed on --jobs $width"; return; }
    if [ "$sc_rc" = 0 ] &&
       grep -qxF 'argv:' "$sc_argv" &&
       grep -qxF 'argv: [--self-check] [--only] [^negative controls$]' "$sc_argv" &&
       grep -qxF 'OUT_NORMAL ' "$TMP/sc-out" &&
       grep -qxF 'OUT_SELF_CHECK --self-check --only ^negative controls$' "$TMP/sc-out" &&
       grep -qxF 'harnesses: 2 run, 0 failed' "$TMP/sc-out"; then
      report 0 "mutant self-check: runs normal and self-check legs cleanly (--jobs $width)"
    else
      report 1 "mutant self-check: runs normal and self-check legs cleanly (--jobs $width)" \
        "exit $sc_rc; argv=$(tr '\n' '|' <"$sc_argv"); out=$(tail -n 12 "$TMP/sc-out" | tr '\n' '|')"
    fi
  done

  # End-to-end executable failure: automatic self-check invokes the REAL run_affected_mutant
  # helper on the broken anchor, fails (exit 1), and names both the control and the anchor.
  sc_args=(--affected --since HEAD)
  sc_run SC_EXEC_REAL_HELPER=1 || { harness_abandon 'sc_run failed on SC_EXEC_REAL_HELPER=1'; return; }
  if [ "$sc_rc" = 1 ] &&
     grep -qxF 'harnesses: 2 run, 1 failed' "$TMP/sc-out" &&
     grep -qF "FAIL  negative control: the fx_rank's tier control" "$TMP/sc-out" &&
     grep -qF 'could not construct the scratch mutant: expected one match for [my %fx_rank = (main => 4, guess => 3);], got 0' "$TMP/sc-out" &&
     [ ! -e "$sc_repo/tools/affected-mutant.sh" ]; then
    report 0 'mutant self-check: broken anchor fails automatic self-check via real run_affected_mutant naming control and anchor'
  else
    report 1 'mutant self-check: broken anchor fails automatic self-check via real run_affected_mutant naming control and anchor' \
      "exit $sc_rc; $(tail -n 14 "$TMP/sc-out" | tr '\n' '|')"
  fi

  # Group filter (--shell) excludes promotion member tools/test-affected-tests.sh and its self-check.
  sc_args=(--shell --affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed on --shell filter'; return; }
  if [ "$sc_rc" = 0 ] && ! grep -v '^affected: ' "$TMP/sc-out" | grep -q .; then
    report 0 'mutant self-check: --shell group filter does not add promotion self-check leg'
  else
    report 1 'mutant self-check: --shell group filter does not add promotion self-check leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi

  # Stated boundary: --affected --files has no diff base and adds no self-check leg.
  sc_args=(--affected --list --files tools/affected-tests.sh)
  sc_run || { harness_abandon 'sc_run failed on --files boundary'; return; }
  if [ "$sc_rc" = 0 ] && ! grep -qF -- '--self-check' "$TMP/sc-out"; then
    report 0 'mutant self-check: --affected --files adds no self-check leg (stated boundary)'
  else
    report 1 'mutant self-check: --affected --files adds no self-check leg (stated boundary)' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/affected-tests.sh || { harness_abandon 'could not restore synthetic affected-tests.sh'; return; }

  # 2. Negative control: an unanchored edit in tools/affected-tests.sh triggers nothing extra.
  printf '\n# unanchored comment edit\n' >>"$sc_repo/tools/affected-tests.sh" || { harness_abandon 'could not append unanchored edit'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed on unanchored edit'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF 'tools/test-affected-tests.sh' "$TMP/sc-out" &&
     ! grep -qF -- '--self-check' "$TMP/sc-out"; then
    report 0 'mutant self-check (negative control): unanchored affected-tests.sh edit triggers nothing extra'
  else
    report 1 'mutant self-check (negative control): unanchored affected-tests.sh edit triggers nothing extra' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/affected-tests.sh || { harness_abandon 'could not restore synthetic affected-tests.sh'; return; }

  # 3. Anchor collision: duplicating an anchored line elsewhere in affected-tests.sh triggers its leg.
  printf '\n# duplicate: my %%fx_rank = (main => 4, guess => 3);\n' >>"$sc_repo/tools/affected-tests.sh" || {
    harness_abandon 'could not append anchor duplicate'; return
  }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed on anchor collision'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^negative controls\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: duplicating an anchored line in affected-tests.sh triggers its leg'
  else
    report 1 'mutant self-check: duplicating an anchored line in affected-tests.sh triggers its leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/affected-tests.sh || { harness_abandon 'could not restore synthetic affected-tests.sh'; return; }

  # 4. Supported control and scalar forms in tools/test-affected-tests.sh:
  #    feeding scalar, continued command prefix, continued scalar value, --edit with ERE
  #    metacharacters, harness_leg_run control, wrapper inside harness_leg_run, and shared
  #    multi-assignment between closed legs.
  perl -pi -e 's/\$fx_rule\{\$t\}/\$fx_rule{\$u}/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (link_loop)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (link_loop)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^link_deps reach control\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing a scalar variable feeding FROM selects its leg'
  else
    report 1 'mutant self-check: editing a scalar variable feeding FROM selects its leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (link_loop)'; return; }

  perl -pi -e 's/\$fx_cont_prefix = 0;/\$fx_cont_prefix = 2;/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (continued prefix)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (continued prefix)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^continued prefix\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing a control after a continued env prefix selects its leg'
  else
    report 1 'mutant self-check: editing a control after a continued env prefix selects its leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (continued prefix)'; return; }

  perl -pi -e 's/scalar = "ab";/scalar = "ac";/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (continued scalar)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (continued scalar)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^continued scalar\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing a backslash-newline continued scalar value selects its leg'
  else
    report 1 'mutant self-check: editing a backslash-newline continued scalar value selects its leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (continued scalar)'; return; }

  perl -pi -e 's/\$fx_multi_b/\$fx_multi_c/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (--edit)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (--edit)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^with \\.dot \\(parens\\)\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing an --edit anchor ERE-escapes metacharacters in the leg name'
  else
    report 1 'mutant self-check: editing an --edit anchor ERE-escapes metacharacters in the leg name' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (--edit)'; return; }

  perl -pi -e 's/wrapped reach/wrapped reach edited/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (wrapped leg)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (wrapped leg)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^wrapped leg\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing a control inside a harness_leg_run function selects its leg'
  else
    report 1 'mutant self-check: editing a control inside a harness_leg_run function selects its leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi

  # Also touch negative controls simultaneously: both legs combined in file order.
  perl -pi -e 's/guess => 3/guess => 9/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (multi leg)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (multi leg)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^(negative controls|wrapped leg)\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: multiple touched legs combine in file order'
  else
    report 1 'mutant self-check: multiple touched legs combine in file order' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (multi leg)'; return; }

  # Editing the run_affected_mutant call inside a local hctl wrapper inside a harness_leg_run function.
  perl -pi -e 's/--files x/--files y/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (wrapped hctl)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (wrapped hctl)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^wrapped hctl leg\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing a local wrapper inside a harness_leg_run function selects its leg'
  else
    report 1 'mutant self-check: editing a local wrapper inside a harness_leg_run function selects its leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (wrapped hctl)'; return; }

  # 5. Negative control: editing a non-control line inside an unrelated leg triggers nothing extra.
  perl -pi -e 's/plain check/plain check updated/' "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (non-control)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (non-control)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF 'tools/test-affected-tests.sh' "$TMP/sc-out" &&
     ! grep -qF -- '--self-check' "$TMP/sc-out"; then
    report 0 'mutant self-check (negative control): editing a non-control line in test-affected-tests.sh triggers nothing extra'
  else
    report 1 'mutant self-check (negative control): editing a non-control line in test-affected-tests.sh triggers nothing extra' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (non-control)'; return; }

  # 6. Shared multi-assignment between two closed legs: editing it selects the downstream leg.
  perl -pi -e 's/shared_between_to=\x27return 0;\x27/shared_between_to=\x27return 1;\x27/' \
    "$sc_repo/tools/test-affected-tests.sh" || { harness_abandon 'edit failed (shared multi assign)'; return; }
  sc_args=(--affected --since HEAD --list)
  sc_run || { harness_abandon 'sc_run failed (shared multi assign)'; return; }
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^shared multi assign\$'" "$TMP/sc-out"; then
    report 0 'mutant self-check: editing a multi-assignment scalar between closed legs selects the downstream leg'
  else
    report 1 'mutant self-check: editing a multi-assignment scalar between closed legs selects the downstream leg' \
      "exit $sc_rc; $(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (shared multi assign)'; return; }

  # 7. Fail-closed: a mutant control after a closed leg refuses (exit 2) before running.
  printf "\ncontrol 'orphan after closed leg' 'a' 'b' HEAD -- x\n" >>"$sc_repo/tools/test-affected-tests.sh" || {
    harness_abandon 'could not append orphan control'; return
  }
  sc_args=(--affected --since HEAD)
  sc_run || { harness_abandon 'sc_run failed (orphan control)'; return; }
  if [ "$sc_rc" = 2 ] && [ ! -s "$sc_argv" ] &&
     grep -qF 'outside any recognised harness_leg' "$TMP/sc-out"; then
    report 0 'mutant self-check: control after a closed leg refuses (exit 2) before running'
  else
    report 1 'mutant self-check: control after a closed leg refuses (exit 2) before running' \
      "exit $sc_rc; argv=$(cat "$sc_argv"); out=$(cat "$TMP/sc-out")"
  fi
  sc_git_in "$sc_repo" checkout -q -- tools/test-affected-tests.sh || { harness_abandon 'restore failed (orphan control)'; return; }

  # 8. Real repository integration (no dune): stage the shipping test-affected-tests.sh and
  #    affected-tests.sh via the shared helper, derive the live %rank line rather than restating
  #    it, verify automatic selection + negative control, and exercise the real run_affected_mutant
  #    helper directly against broken %rank, empty FROM, and identical FROM == TO.
  sc_stage_repo "$real_repo" || { harness_abandon 'could not stage real-harness fixture'; return; }
  cp "$here/affected-tests.sh" "$here/test-affected-tests.sh" "$real_repo/tools/" || {
    harness_abandon 'could not copy shipping affected-tests scripts'; return
  }
  { sc_git_in "$real_repo" init -q &&
    mkdir -p "$real_repo/.git/info" &&
    printf '%s\n' '/tools/affected-mutant.sh' >>"$real_repo/.git/info/exclude" &&
    sc_git_in "$real_repo" add -A &&
    sc_git_in "$real_repo" commit -qm base; } || { harness_abandon 'could not initialize real-harness git repo'; return; }

  real_rank=$(grep -m1 '^my %rank = ' "$real_repo/tools/affected-tests.sh")
  [ -n "$real_rank" ] || { harness_abandon 'could not locate my %rank line in shipping affected-tests.sh'; return; }

  # Helper to invoke the real run_affected_mutant against $real_repo using the
  # shared harness-support.sh report() inside a subshell (so outer $failures stays intact).
  run_real_helper_case() { # SELF_CHECK LABEL FROM TO -> $TMP/rh-report, $rh_rc
    local sc_mode=$1 lbl=$2 from=$3 to=$4
    rh_rc=0
    (
      repo=$real_repo out=$TMP/rh-out err=$TMP/rh-err self_check=$sc_mode pending_mutant=
      failures=0 harness_checks=0
      git_q() { git -C "$repo" "$@"; }
      # shellcheck disable=SC1090
      . "$real_helper"
      run_affected_mutant "$lbl" "$from" "$to" --files docs/other.md
    ) >"$TMP/rh-report" 2>&1 || rh_rc=$?
  }

  # 8a. Empty FROM and identical FROM == TO are statically rejected by the real helper
  #     under both normal and --self-check runs, cleaning up tools/affected-mutant.sh.
  mutant_path=$real_repo/tools/affected-mutant.sh
  run_real_helper_case 0 'negative control: empty anchor probe' '' 'x'
  if [ "$rh_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
     grep -qxF 'FAIL  negative control: empty anchor probe' "$TMP/rh-report" &&
     grep -qxF '      could not construct the scratch mutant: empty mutant anchor' "$TMP/rh-report"; then
    report 0 'real run_affected_mutant: empty FROM anchor is rejected naming control and reason'
  else
    report 1 'real run_affected_mutant: empty FROM anchor is rejected naming control and reason' \
      "exit $rh_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/rh-report")"
  fi

  local sc_m
  for sc_m in 0 1; do
    run_real_helper_case "$sc_m" 'negative control: identical anchor probe' "$real_rank" "$real_rank"
    if [ "$rh_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
       grep -qxF 'FAIL  negative control: identical anchor probe' "$TMP/rh-report" &&
       grep -qxF "      could not construct the scratch mutant: no-op mutant edit: FROM and TO are identical [$real_rank]" "$TMP/rh-report"; then
      report 0 "real run_affected_mutant: identical FROM == TO is rejected (self_check=$sc_m) naming control and anchor"
    else
      report 1 "real run_affected_mutant: identical FROM == TO is rejected (self_check=$sc_m) naming control and anchor" \
        "exit $rh_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/rh-report")"
    fi
  done

  # 8b. Mutate the live %rank line in shipping affected-tests.sh: automatic selection picks only
  #     negative controls, and the real run_affected_mutant rejects the broken anchor naming
  #     both the control and the anchor.
  REAL_RANK=$real_rank perl -0777 -pi -e '
    my $r = $ENV{REAL_RANK};
    my $m = $r;
    $m =~ s/=> 4/=> 5/ or die "cannot mutate rank";
    s/\Q$r\E/$m/ or die "rank not found";
  ' "$real_repo/tools/affected-tests.sh" || { harness_abandon 'could not mutate real %rank line'; return; }

  sc_rc=0
  (cd "$TMP" && "$subject_bash" "$real_repo/tools/test-harnesses.sh" --affected --since HEAD --list) \
    >"$TMP/real-out" 2>&1 || sc_rc=$?
  if [ "$sc_rc" = 0 ] &&
     grep -qxF "tools/test-affected-tests.sh --self-check --only '^negative controls\$'" "$TMP/real-out"; then
    report 0 'mutant self-check (real harness): %rank edit selects only negative controls'
  else
    report 1 'mutant self-check (real harness): %rank edit selects only negative controls' \
      "exit $sc_rc; $(cat "$TMP/real-out")"
  fi

  run_real_helper_case 1 "negative control: the guess tier's rank is what lists an alias needing one listed blind" "$real_rank" 'my %rank = ();'
  if [ "$rh_rc" = 1 ] && [ ! -e "$mutant_path" ] &&
     grep -qxF "FAIL  negative control: the guess tier's rank is what lists an alias needing one listed blind" "$TMP/rh-report" &&
     grep -qxF "      could not construct the scratch mutant: expected one match for [$real_rank], got 0" "$TMP/rh-report"; then
    report 0 'real run_affected_mutant: broken %rank anchor fails naming control and anchor'
  else
    report 1 'real run_affected_mutant: broken %rank anchor fails naming control and anchor' \
      "exit $rh_rc; exists=$([ -e "$mutant_path" ] && echo yes || echo no); out=$(cat "$TMP/rh-report")"
  fi
  sc_git_in "$real_repo" checkout -q -- tools/affected-tests.sh || { harness_abandon 'could not restore real affected-tests.sh'; return; }

  # 8c. Negative control on real harness: unanchored edit triggers nothing extra.
  printf '\n# unanchored real affected-tests.sh edit\n' >>"$real_repo/tools/affected-tests.sh" || {
    harness_abandon 'could not append unanchored real edit'; return
  }
  sc_rc=0
  (cd "$TMP" && "$subject_bash" "$real_repo/tools/test-harnesses.sh" --affected --since HEAD --list) \
    >"$TMP/real-out" 2>&1 || sc_rc=$?
  if [ "$sc_rc" = 0 ] &&
     grep -qxF 'tools/test-affected-tests.sh' "$TMP/real-out" &&
     ! grep -qF -- '--self-check' "$TMP/real-out"; then
    report 0 'mutant self-check (real harness negative control): unanchored affected-tests.sh edit triggers nothing extra'
  else
    report 1 'mutant self-check (real harness negative control): unanchored affected-tests.sh edit triggers nothing extra' \
      "exit $sc_rc; $(cat "$TMP/real-out")"
  fi
}
harness_leg_run '3: affected mutant anchor self-check' affected_mutant_self_check_leg

cp "$TMP/member-before-mawk" "$fixture/$mawk_member"
rm -f "$mawk_no_fallback" "$mawk_with_fb"
unset AWK_SHEBANG_SUBJECT

finish
