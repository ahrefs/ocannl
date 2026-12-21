#!/usr/bin/env bash
# Exercise shared harness lifecycle, counted skips (and a strict run's list of
# expected ones), the shared real-dune probe and its hiding switch, the --only
# leg filter with its coverage account, the leg clock, function leg bodies that abandon
# themselves or are abandoned at a failed errexit check, legs that declare
# themselves not applicable (and the shapes of that declaration it refuses),
# a scratch directory removed inside a leg, the default TERM its subshells
# take, top-level clearing of enclosing FLEET_LEG_* receipt variables, the
# shared fake-dune argv prelude, harness_has/harness_lacks word assertions, and
# reason-specific rejection.
# Also audits standalone Bash scripts under `tools/*.sh` for the unset-locale
# startup guard (gh-ocannl-2484). Closed boundary: scans non-comment lines of
# `tools/*.sh` files whose first line invokes Bash (`#!/usr/bin/env bash` or
# `#!/bin/bash`). A script initialized at top level before its first locale
# assignment via `test-test-run-common.sh` or via `harness-support.sh` plus
# `harness_args` is covered by `harness_args`. Any other Bash script under
# `tools/*.sh` containing a locale assignment token (`LC_ALL=`, `LC_CTYPE=`,
# `LC_COLLATE=`, `LC_NUMERIC=`, `LC_TIME=`, `LC_MESSAGES=`, `LANG=`) must carry
# either `[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C` or an
# unconditional top-level `export LC_ALL=C` / `export LANG=C` at column 0
# before its first non-comment subshell (`$(`, `(`, backtick), unclosed `{`
# block, conditional/loop keyword (`if`/`elif`/`else`/`case`/`for`/`while`/
# `until`/`select`), or earlier locale assignment. Full shell quoting/heredocs,
# indirect `eval`/`printf -v` assignments, non-Bash (`#!/bin/sh`) scripts, and
# files outside `tools/*.sh` are outside this check.
# affected-reads: tools/*.sh
# Usage: scripts/test-harness-support.sh [--keep] [--help]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/harness-support.sh"
harness_args "$@"
harness_scratch harness-support
cat >"$TMP/probe.sh" <<'PROBE'
#!/usr/bin/env bash
# Shared support fixture help.
# Last help line.
. "$SUPPORT"
harness_args "$@"
harness_scratch contract
printf '%s\n' "$TMP" >"$RECORD"
case $MODE in
  skip) harness_require definitely_missing_harness_tool ;;
  skips) skip 'first platform check' 'no first platform'; skip 'second platform check' 'no second platform' ;;
  fail) report 1 'injected failure' ;;
  signal) kill -TERM "$$" ;;
  abort) exit 50 ;;
  errexit) set -e; (exit 7) ;;
  unfinished) exit 0 ;;
  abandon-run)
    report 0 'a check decided before the refusal'
    report 1 'a failure decided before the refusal'
    skip 'a skip decided before the refusal' 'no such platform'
    lock_leg() { harness_abandon_run 'the host refused the subject'; }
    harness_leg_run '1: a leg that meets the refusal' lock_leg
    harness_leg_run '2: a leg after it' false
    report 1 'a check after the refusal' ;;
  dune)
    # Asked twice, as several legs of one harness ask it.
    for asked in 1 2; do
      if harness_real_dune; then echo "FOUND $harness_dune"; else echo "ABSENT $harness_dune_absent"; fi
    done
    echo "PATH $PATH" ;;
  dune_skips)
    # A check skipped for the hidden dune beside one skipped for another reason.
    harness_real_dune || skip 'hidden check' "$harness_dune_absent"
    skip 'other check' 'no other host' ;;
  legs)
    # Each body leaves a trace, so a filtered leg is seen not to have run.
    # harness_args took the leg clock's file out of the environment.
    [ -z "${OCANNL_TOOL_HARNESS_LEG_TIMES+x}" ] || echo 'the leg clock is still exported'
    if harness_leg 'alpha leg #odd'; then echo alpha >>"$RECORD.ran"; report 0 'alpha body'; fi
    if harness_leg 'beta leg #even'; then
      echo beta >>"$RECORD.ran"; report 0 'beta body'
      [ -z "${BETA_SKIP:-}" ] || skip 'beta check' 'no beta host'
    fi
    if harness_leg 'gamma leg #odd'; then echo gamma >>"$RECORD.ran"; report "${GAMMA_RC:-0}" 'gamma body'; fi ;;
  abandon)
    # Function bodies (harness_leg_run): delta gives up partway, epsilon's last
    # command fails after its verdict, and zeta, when asked, exits mid-leg.
    delta() { echo delta >>"$RECORD.ran"; harness_abandon 'the fixture is not there'; return; echo late >>"$RECORD.ran"; }
    epsilon() { echo epsilon >>"$RECORD.ran"; report 0 'epsilon body'; false; }
    zeta() { echo zeta >>"$RECORD.ran"; exit 9; }
    harness_leg_run 'delta leg #odd' delta
    harness_leg_run 'epsilon leg #even' epsilon
    [ -z "${ZETA:-}" ] || harness_leg_run 'zeta leg #odd' zeta ;;
  errexit_legs)
    # Bodies checked under errexit (harness_leg_run_errexit), in a harness that
    # itself runs under errexit: a check failing in a nested function, a body
    # that passes and leaves state behind in its own shell, an exit (after a
    # command that failed harmlessly inside a substitution), an unbound
    # variable, a report 1, a skip, a harness_abandon -- and a call inside a
    # condition.
    set -e
    check() { grep -q never-there "$RECORD"; }
    eta() { echo eta >>"$RECORD.ran"; check; echo late >>"$RECORD.ran"; }
    theta() { echo theta >>"$RECORD.ran"; report 0 'theta body'; export THETA_LEAK=1; cd /; }
    iota() {
      echo "iota ${THETA_LEAK:-unset} $([ "$PWD" = "$PROBE_DIR" ] && echo home)" >>"$RECORD.ran"
      harmless=$(false; echo fine)
      exit 9
    }
    kappa() { echo kappa >>"$RECORD.ran"; set -u; : "$kappa_unbound"; echo late >>"$RECORD.ran"; }
    lambda() { echo lambda >>"$RECORD.ran"; report 1 'lambda label' 'lambda detail'; echo late >>"$RECORD.ran"; }
    mu() { echo mu >>"$RECORD.ran"; skip 'mu check' 'no mu host'; echo late >>"$RECORD.ran"; }
    nu() { echo nu >>"$RECORD.ran"; harness_abandon 'nu gave up'; echo late >>"$RECORD.ran"; }
    xi() { echo xi >>"$RECORD.ran"; false; echo late >>"$RECORD.ran"; }
    harness_leg_restore() { echo restore >>"$RECORD.ran"; [ -z "${RESTORE_FAILS:-}" ]; }
    PROBE_DIR=$PWD
    harness_leg_run_errexit 'eta leg #odd' eta
    harness_leg_run_errexit 'theta leg #even' theta
    for leg in iota kappa lambda mu nu; do harness_leg_run_errexit "$leg leg" "$leg"; done
    if harness_leg_run_errexit 'xi leg' xi; then :; fi ;;
  vanish)
    # A leg body whose child removes the scratch directory, then a leg that
    # writes there, then the first again under errexit, where the removal
    # also takes the body's status files and abandons it (gh-ocannl-2242).
    vanish() { report 0 'vanish body'; ( rm -rf "$TMP" ); }
    after() { if : >"$TMP/after"; then report 0 'after body'; else report 1 'after body'; fi; }
    harness_leg_run '1: a leg whose child removes the scratch directory' vanish
    harness_leg_run '2: a leg after it' after
    harness_leg_run_errexit '3: an errexit leg whose child removes it' vanish ;;
  subshell-term)
    # A subshell TERMs itself, then a witness, in one kill builtin (gh-ocannl-2242).
    # At its default, TERM ends the subshell inside its first kill(2), and the
    # witness is spared; deferred, Bash finishes the builtin first, and the
    # witness records the TERM it then gets. The subshell sets no trap of its
    # own: bash 5.3 re-arms its deferring handler for one that does.
    sh -c 'trap ": >\"\$1.got\"; exit 0" TERM; : >"$1.ready"; while :; do sleep 0.1; done' _ "$RECORD.witness" &
    witness=$!
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      [ -e "$RECORD.witness.ready" ] && break; sleep 0.1
    done
    rc=0
    ( kill -TERM "$(exec sh -c 'echo "$PPID"')" "$witness" ) 2>/dev/null || rc=$?
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      [ -e "$RECORD.witness.got" ] && break; sleep 0.1
    done
    kill -KILL "$witness" 2>/dev/null; wait "$witness" 2>/dev/null
    if [ ! -e "$RECORD.witness.ready" ]; then w=unready
    elif [ -e "$RECORD.witness.got" ]; then w=signalled
    else w=spared; fi
    printf '%s %s\n' "$rc" "$w" >"$RECORD.subshell-rc" ;;
  na)
    # Legs that declare themselves not applicable (gh-ocannl-1839): omicron, a
    # function body, and pi, an errexit one, each as its first decision, no
    # `late` line past it; NA_SKIP adds a plain skip beside them, and NA_BAD
    # the shapes refused: a declaration outside every leg and in an
    # `if harness_leg` gate, after a check (rho; phi under errexit), with a
    # check after it (sigma), with no reason (tau; psi under errexit), twice
    # (upsilon), and in a subshell of the body, a function one (omega) and an
    # errexit one whose next check then failed (chi).
    omicron() { echo omicron >>"$RECORD.ran"; harness_not_applicable 'no omicron here'; return; echo late >>"$RECORD.ran"; }
    pi() { echo pi >>"$RECORD.ran"; harness_not_applicable 'no pi here'; echo late >>"$RECORD.ran"; }
    rho() { report 0 'rho body'; harness_not_applicable 'rho after a check'; }
    sigma() { harness_not_applicable 'sigma first'; report 0 'sigma body'; }
    tau() { harness_not_applicable ''; }
    upsilon() { harness_not_applicable 'upsilon once'; harness_not_applicable 'upsilon again'; }
    phi() { report 0 'phi body'; harness_not_applicable 'phi after a check'; echo late >>"$RECORD.ran"; }
    psi() { harness_not_applicable ''; echo late >>"$RECORD.ran"; }
    chi() { inner=$(harness_not_applicable 'chi inner') || :; false; }
    omega() { inner=$(harness_not_applicable 'omega inner'); }
    harness_leg_run 'omicron leg #odd' omicron
    harness_leg_run_errexit 'pi leg #even' pi
    [ -z "${NA_SKIP:-}" ] || skip 'na check' 'no na host'
    if [ -n "${NA_BAD:-}" ]; then
      harness_not_applicable 'outside every leg'
      if harness_leg 'gated leg'; then harness_not_applicable 'in an if gate'; fi
      harness_leg_run 'rho leg' rho
      harness_leg_run 'sigma leg' sigma
      harness_leg_run 'tau leg' tau
      harness_leg_run 'upsilon leg' upsilon
      harness_leg_run_errexit 'phi leg' phi
      harness_leg_run_errexit 'psi leg' psi
      harness_leg_run_errexit 'chi leg' chi
      harness_leg_run 'omega leg' omega
    fi ;;
  fleet-env)
    # Record both the harness's own view and a child process's view of the
    # enclosing FLEET_LEG_* receipt variables (gh-ocannl-2531). If they leak,
    # the child writes a portable pointer file at the decoy receipt path
    # naming $TMP (which vanishes when the probe cleans its scratch directory).
    printf 'self=%s|%s|%s\n' "${FLEET_LEG_RUN_RECORD-unset}" "${FLEET_LEG_RECEIPT_LINK-unset}" "${FLEET_LEG_RECEIPT_DIR-unset}" >"$RECORD.fleet-env"
    sh -c '
      printf "child=%s|%s|%s\n" "${FLEET_LEG_RUN_RECORD-unset}" "${FLEET_LEG_RECEIPT_LINK-unset}" "${FLEET_LEG_RECEIPT_DIR-unset}" >>"$1"
      if [ -n "${FLEET_LEG_RUN_RECORD:-}" ] && [ -n "${FLEET_LEG_RECEIPT_LINK:-}" ] &&
         [ ! -e "$FLEET_LEG_RECEIPT_LINK" ] && [ ! -L "$FLEET_LEG_RECEIPT_LINK" ]; then
        printf "%s\n" "$2" >"$FLEET_LEG_RECEIPT_LINK"
      fi
    ' _ "$RECORD.fleet-env" "$TMP" ;;
  scrub-ocannl)
    harness_scrub_ocannl_env
    printf 'self=%s|%s|%s|%s|%s\n' \
      "${OCANNL_BACKEND-unset}" "${ocannl_default_prec-unset}" \
      "${OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE-unset}" \
      "${OCANNL_TOOL_HARNESS_NAME-unset}" "${UNRELATED_KEEP-unset}" >"$RECORD.scrub-env"
    sh -c 'printf "child=%s|%s|%s|%s|%s\n" \
      "${OCANNL_BACKEND-unset}" "${ocannl_default_prec-unset}" \
      "${OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE-unset}" \
      "${OCANNL_TOOL_HARNESS_NAME-unset}" "${UNRELATED_KEEP-unset}" >>"$1"' _ "$RECORD.scrub-env" ;;
esac
finish
PROBE
export SUPPORT=$HERE/harness-support.sh RECORD=$TMP/record MODE=pass
# The probes' skip verdict is the subject; an ambient strict mode, or an
# ambient list of expected skips, is not.
unset OCANNL_TOOL_HARNESS_STRICT OCANNL_TOOL_HARNESS_EXPECTED_SKIPS \
  OCANNL_TOOL_HARNESS_NAME OCANNL_TOOL_HARNESS_SKIP_RECORD OCANNL_TOOL_HARNESS_NO_DUNE \
  OCANNL_TOOL_HARNESS_DUNE_SKIP_RECORD
probe() {
  local rc=0
  bash "$TMP/probe.sh" "$@" >"$TMP/out" 2>&1 || rc=$?
  return "$rc"
}
probe; rc=$?
path=$(cat "$RECORD")
if [ "$rc" = 0 ] && [ ! -d "$path" ] && grep -q 'all legs passed (0 skipped)' "$TMP/out" && ! grep -q 'aborted before finish' "$TMP/out"; then
  report 0 'success cleans scratch and counts zero skips'
else report 1 'success cleans scratch and counts zero skips'; fi
MODE=skip probe; rc=$?
if [ "$rc" = 0 ] && grep -q '^SKIP ' "$TMP/out" && grep -q 'all legs passed (1 skipped)' "$TMP/out"; then
  report 0 'missing host capability counts a skip'
else report 1 'missing host capability counts a skip'; fi
OCANNL_TOOL_HARNESS_STRICT=1 MODE=skip probe; rc=$?
if [ "$rc" = 1 ] && grep -q '^FAIL  every leg requiring definitely_missing_harness_tool$' "$TMP/out" \
   && grep -q '1 leg(s) failed (0 skipped)' "$TMP/out"; then
  report 0 'strict mode turns an undecided leg into a failure'
else report 1 'strict mode turns an undecided leg into a failure'; fi
# A strict run's list of expected platform skips (gh-ocannl-1236): the one
# exact HARNESS<TAB>LABEL line it names is a counted, recorded skip; the
# other skip of the same member stays red, and so does the listed one when
# the harness name, or the record the aggregator reads back, is missing.
printf '# comment\nprobe\tfirst platform check\nprobe first platform check\n' >"$TMP/expected"
expected_probe() { # NAME RECORD
  : >"$TMP/skip-record"
  OCANNL_TOOL_HARNESS_STRICT=1 OCANNL_TOOL_HARNESS_EXPECTED_SKIPS=$TMP/expected \
    OCANNL_TOOL_HARNESS_NAME=$1 OCANNL_TOOL_HARNESS_SKIP_RECORD=$2 MODE=skips probe
}
expected_probe probe "$TMP/skip-record"; rc=$?
if [ "$rc" = 1 ] && grep -q '^SKIP  first platform check$' "$TMP/out" \
   && grep -q '^      no first platform (expected: listed in expected)$' "$TMP/out" \
   && grep -q '^FAIL  second platform check$' "$TMP/out" \
   && grep -q '1 leg(s) failed (1 skipped)' "$TMP/out" \
   && [ "$(cat "$TMP/skip-record")" = "probe	first platform check" ]; then
  report 0 'strict mode counts and records only the skip its list names'
else report 1 'strict mode counts and records only the skip its list names' "exit $rc; $(cat "$TMP/out")"; fi
for control in name record; do
  case $control in
    name) expected_probe other "$TMP/skip-record"; rc=$? ;;
    record) expected_probe probe ''; rc=$? ;;
  esac
  if [ "$rc" = 1 ] && grep -q '^FAIL  first platform check$' "$TMP/out" \
     && grep -q '2 leg(s) failed (0 skipped)' "$TMP/out" && [ ! -s "$TMP/skip-record" ]; then
    report 0 "strict mode lists nothing without the matching $control"
  else report 1 "strict mode lists nothing without the matching $control" "exit $rc; $(cat "$TMP/out")"; fi
done
# The shared real-dune probe (gh-ocannl-1593), on a copy of the support file
# whose tools/opam-env.sh puts a stand-in dune on PATH: found through that
# environment, the caller's PATH left its own; hidden by
# OCANNL_TOOL_HARNESS_NO_DUNE=1 with the reason a skip prints; any other value
# one FAIL however often the probe is asked; and a twin that never reads the
# switch finds the dune it should hide, so the hidden check sees the switch.
# The probes' PATH is a directory of links to the few tools a harness runs,
# so no dune the host has in its system directories decides any of this.
dune_repo=$TMP/dune-repo dune_tools=$TMP/dune-tools dune_tools_missing=
mkdir -p "$dune_repo/scripts" "$dune_repo/tools" "$dune_repo/opam-bin" "$TMP/dune-twin/scripts" "$dune_tools"
for tool in mktemp sed awk tr rm dirname cat grep; do
  tool_path=$(command -v "$tool") && [ "${tool_path#/}" != "$tool_path" ] &&
    ln -s "$tool_path" "$dune_tools/$tool" || dune_tools_missing="$dune_tools_missing $tool"
done
cp "$HERE/harness-support.sh" "$dune_repo/scripts/harness-support.sh"
printf '#!/bin/sh\nexit 0\n' >"$dune_repo/opam-bin/dune"
chmod +x "$dune_repo/opam-bin/dune"
printf 'PATH="%s:$PATH"\n' "$dune_repo/opam-bin" >"$dune_repo/tools/opam-env.sh"
cp -R "$dune_repo/tools" "$TMP/dune-twin/" # its environment finds the same stand-in
sed 's/case ${OCANNL_TOOL_HARNESS_NO_DUNE-} in/case "" in/' "$HERE/harness-support.sh" \
  >"$TMP/dune-twin/scripts/harness-support.sh"
dune_probe() { # SUPPORT_ROOT [SWITCH_VALUE]
  local rc=0
  (
    [ $# -lt 2 ] || export OCANNL_TOOL_HARNESS_NO_DUNE="$2"
    SUPPORT=$1/scripts/harness-support.sh PATH=$dune_tools MODE=dune "$BASH" "$TMP/probe.sh"
  ) >"$TMP/out" 2>&1 || rc=$?
  return "$rc"
}
found="FOUND $dune_repo/opam-bin/dune"
hidden='ABSENT dune hidden by OCANNL_TOOL_HARNESS_NO_DUNE=1, as on the toolchain-free CI job'
if [ -n "$dune_tools_missing" ]; then
  report 1 'the real-dune probe: its fixture PATH' "no executable for:$dune_tools_missing"
elif cmp -s "$HERE/harness-support.sh" "$TMP/dune-twin/scripts/harness-support.sh"; then
  report 1 'the real-dune probe: its switch-blind twin' 'the switch could not be cut out of harness-support.sh'
else
  for value in unset 0; do
    case $value in unset) dune_probe "$dune_repo" ;; *) dune_probe "$dune_repo" "$value" ;; esac; rc=$?
    if [ "$rc" = 0 ] && [ "$(grep -cxF -- "$found" "$TMP/out")" = 2 ] \
       && grep -qxF "PATH $dune_tools" "$TMP/out" && grep -q 'all legs passed (0 skipped)' "$TMP/out"; then
      report 0 "the real-dune probe finds a dune through the opam environment, the switch $value"
    else report 1 "the real-dune probe finds a dune through the opam environment, the switch $value" "exit $rc; $(cat "$TMP/out")"; fi
  done
  dune_probe "$dune_repo" 1; rc=$?
  if [ "$rc" = 0 ] && [ "$(grep -cxF -- "$hidden" "$TMP/out")" = 2 ] && ! grep -q '^FOUND' "$TMP/out" \
     && grep -q 'all legs passed (0 skipped)' "$TMP/out"; then
    report 0 'OCANNL_TOOL_HARNESS_NO_DUNE=1 hides the dune, naming itself as the reason'
  else report 1 'OCANNL_TOOL_HARNESS_NO_DUNE=1 hides the dune, naming itself as the reason' "exit $rc; $(cat "$TMP/out")"; fi
  dune_probe "$dune_repo" yes; rc=$?
  if [ "$rc" = 1 ] && [ "$(grep -c '^FAIL  ' "$TMP/out")" = 1 ] \
     && grep -qxF 'FAIL  the real-dune probe: OCANNL_TOOL_HARNESS_NO_DUNE is 0 or 1' "$TMP/out" \
     && [ "$(grep -cxF "ABSENT OCANNL_TOOL_HARNESS_NO_DUNE='yes' is neither 0 nor 1" "$TMP/out")" = 2 ] \
     && grep -q '1 leg(s) failed (0 skipped)' "$TMP/out"; then
    report 0 'a switch neither 0 nor 1 is one FAIL however often the probe is asked, and hides the dune'
  else report 1 'a switch neither 0 nor 1 is one FAIL however often the probe is asked, and hides the dune' "exit $rc; $(cat "$TMP/out")"; fi
  dune_probe "$TMP/dune-twin" 1; rc=$?
  if [ "$rc" = 0 ] && [ "$(grep -cxF -- "$found" "$TMP/out")" = 2 ] && ! grep -qxF -- "$hidden" "$TMP/out"; then
    report 0 'negative control: a probe blind to the switch finds the dune it should hide'
  else report 1 'negative control: a probe blind to the switch finds the dune it should hide' "exit $rc; $(cat "$TMP/out")"; fi
  # The skips the hiding caused are told by their reason (gh-ocannl-1650):
  # OCANNL_TOOL_HARNESS_DUNE_SKIP_RECORD gets the one skipped for it, under the
  # harness's name, and not the one skipped for another reason.
  : >"$TMP/dune-skips"
  rc=0
  (OCANNL_TOOL_HARNESS_NO_DUNE=1 OCANNL_TOOL_HARNESS_NAME=probe OCANNL_TOOL_HARNESS_DUNE_SKIP_RECORD=$TMP/dune-skips \
    SUPPORT=$dune_repo/scripts/harness-support.sh PATH=$dune_tools MODE=dune_skips "$BASH" "$TMP/probe.sh"
  ) >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/dune-skips")" = "probe"$'\t'"hidden check" ] \
     && grep -q 'all legs passed (2 skipped)' "$TMP/out"; then
    report 0 "a skip for the hidden dune, and no other, is recorded as the hiding's"
  else report 1 "a skip for the hidden dune, and no other, is recorded as the hiding's" \
    "exit $rc; record: $(cat "$TMP/dune-skips"); $(cat "$TMP/out")"; fi
fi
MODE=fail probe; rc=$?
if [ "$rc" = 1 ] && grep -q '1 leg(s) failed (0 skipped)' "$TMP/out" && ! grep -q 'aborted before finish' "$TMP/out"; then
  report 0 'failure controls exit and footer'
else report 1 'failure controls exit and footer'; fi
probe --keep; rc=$?
path=$(cat "$RECORD")
if [ "$rc" = 0 ] && [ -d "$path" ] && grep -q '^kept ' "$TMP/out"; then
  report 0 '--keep retains and identifies scratch'
else report 1 '--keep retains and identifies scratch'; fi
rm -rf "$path"
probe --help; rc=$?
if [ "$rc" = 0 ] && grep -q '^Last help line.$' "$TMP/out"; then
  report 0 '--help reads the full header'
else report 1 '--help reads the full header'; fi
probe --unknown; rc=$?
report "$([ "$rc" = 2 ]; echo $?)" 'unknown arguments exit 2'
MODE=signal probe; rc=$?
path=$(cat "$RECORD")
if [ "$rc" = 143 ] && [ ! -d "$path" ] && grep -q '^aborted before finish (rc=143)$' "$TMP/out"; then report 0 'TERM exits 143 and cleans scratch'
else report 1 'TERM exits 143 and cleans scratch'; fi
for mode in abort errexit unfinished; do
  case $mode in abort) want=50 ;; errexit) want=7 ;; unfinished) want=1 ;; esac
  MODE=$mode probe; rc=$?
  path=$(cat "$RECORD")
  if [ "$rc" = "$want" ] && [ ! -d "$path" ] \
     && grep -q "^aborted before finish (rc=$want)$" "$TMP/out" \
     && ! grep -q 'legs passed\|leg(s) failed' "$TMP/out"; then
    report 0 "$mode reports unfinished harness and preserves exit $want"
  else report 1 "$mode reports unfinished harness and preserves exit $want" "exit $rc; $(cat "$TMP/out")"; fi
done
# Bash parses and executes complete top-level commands in turn. A malformed
# later command (including a function definition) reaches the installed EXIT
# trap. All unfinished paths must be red, even after a failed leg.
for ending in function top-level exit-zero fallthrough failed-abort; do
  cat >"$TMP/malformed.sh" <<'ABORT_HEADER'
. "$SUPPORT"
harness_args
harness_scratch abort-control
printf '%s\n' "$TMP" >"$RECORD"
report 0 'a leg before the abort'
ABORT_HEADER
  case $ending in
    function) printf 'broken() {\n  )\n}\n' >>"$TMP/malformed.sh" ;;
    top-level) printf ')\n' >>"$TMP/malformed.sh" ;;
    exit-zero) printf 'exit 0\n' >>"$TMP/malformed.sh" ;;
    fallthrough) printf ':\n' >>"$TMP/malformed.sh" ;;
    failed-abort) printf "report 1 'a failed leg before the abort'\nexit 0\n" >>"$TMP/malformed.sh" ;;
  esac
  rc=0
  "$BASH" "$TMP/malformed.sh" >"$TMP/out" 2>&1 || rc=$?
  path=$(cat "$RECORD")
  if [ "$rc" != 0 ] && [ ! -d "$path" ] \
     && grep -qx 'PASS  a leg before the abort' "$TMP/out" \
     && grep -q '^aborted before finish (rc=[1-9][0-9]*)$' "$TMP/out"; then
    report 0 "$ending before finish exits nonzero, reports the abort and cleans scratch"
  else report 1 "$ending before finish exits nonzero, reports the abort and cleans scratch" "exit $rc; $(cat "$TMP/out")"; fi
  if [ "$ending" = failed-abort ]; then
    grep -qx 'FAIL  a failed leg before the abort' "$TMP/out"
    report "$?" 'the failed-abort control reached its failed leg'
  fi
done
# An error in the first compound command prevents initialization itself. No
# trap can run: Bash must supply the nonzero status without our diagnostic.
printf 'if true; then\n. "$SUPPORT"\nharness_args\nharness_scratch never-created\n)\nfi\n' >"$TMP/unparsed.sh"
rc=0
"$BASH" "$TMP/unparsed.sh" >"$TMP/out" 2>&1 || rc=$?
if [ "$rc" = 2 ] && ! grep -q 'aborted before finish' "$TMP/out"; then
  report 0 'a parse error before initialization exits 2 without an installed EXIT trap'
else report 1 'a parse error before initialization exits 2 without an installed EXIT trap' "exit $rc; $(cat "$TMP/out")"; fi
# A run the host refuses as a whole (gh-ocannl-1940): one ABANDONED line, the
# checks decided before it counted, nothing after it run, and exit 75 -- no
# green footer, no failure footer, and no "aborted before finish".
MODE=abandon-run probe; rc=$?
path=$(cat "$RECORD")
if [ "$rc" = 75 ] && [ ! -d "$path" ] \
   && [ "$(grep -c '^ABANDONED  ' "$TMP/out")" = 1 ] \
   && grep -qxF 'ABANDONED  the host refused the subject' "$TMP/out" \
   && grep -qxF 'run abandoned inside leg: 1: a leg that meets the refusal; 1 failure(s) before it (1 skipped); no later check ran' "$TMP/out" \
   && [ "$(grep -c '^FAIL  ' "$TMP/out")" = 1 ] \
   && ! grep -q 'a leg after it\|a check after the refusal\|legs passed\|leg(s) failed\|aborted before finish' "$TMP/out"; then
  report 0 'an abandoned run says so once, counts what it decided, runs nothing more and exits 75'
else report 1 'an abandoned run says so once, counts what it decided, runs nothing more and exits 75' \
  "exit $rc; $(tr '\n' '|' <"$TMP/out")"; fi
MODE=abort probe --keep; rc=$?
path=$(cat "$RECORD")
if [ "$rc" = 50 ] && [ -d "$path" ] && grep -q '^aborted before finish (rc=50)$' "$TMP/out"; then
  report 0 'aborted --keep retains scratch and reports the original status'
else report 1 'aborted --keep retains scratch and reports the original status'; fi
rm -rf "$path"
# The leg filter: unfiltered, every leg runs and the full-pass line is earned;
# filtered, only matching bodies run, the rest say FILTERED, and the footer is
# never the full-pass line; a filter that selects nothing exits 2.
legs_probe() { # expected bodies run (space-separated), then probe arguments
  local want=$1 rc=0
  shift
  rm -f "$RECORD.ran"
  MODE=legs probe "$@" || rc=$?
  ran=
  [ ! -f "$RECORD.ran" ] || ran=$(tr '\n' ' ' <"$RECORD.ran" | sed 's/ $//')
  [ "$ran" = "$want" ] || { printf 'bodies run: "%s", wanted "%s"\n' "$ran" "$want" >>"$TMP/out"; rc=99; }
  return "$rc"
}
legs_probe 'alpha beta gamma'; rc=$?
if [ "$rc" = 0 ] && grep -q 'all legs passed (0 skipped)' "$TMP/out" && ! grep -q '^FILTERED' "$TMP/out" \
   && [ "$(grep -c '^PASS  .* body$' "$TMP/out")" = 3 ]; then
  report 0 'unfiltered: every leg runs and earns the full-pass line'
else report 1 'unfiltered: every leg runs and earns the full-pass line' "exit $rc; $(cat "$TMP/out")"; fi
# The leg clock (gh-ocannl-2002): one line per stretch, charged to the gate
# that opened it, in a filtered run as in a full one; no file unasked.
clock_want=$(printf 'N\tfixture\t%s\n' '(before any gate)' 'alpha leg #odd' 'beta leg #even' 'gamma leg #odd')
clock_bad=
for clock_argv in '' "--only #even\$"; do
  rm -f "$TMP/clock"
  # shellcheck disable=SC2086
  OCANNL_TOOL_HARNESS_LEG_TIMES=$TMP/clock OCANNL_TOOL_HARNESS_NAME=fixture MODE=legs probe $clock_argv
  [ "$(sed 's/^[0-9][0-9]*/N/' "$TMP/clock" 2>/dev/null)" = "$clock_want" ] && ! grep -q 'still exported' "$TMP/out" ||
    clock_bad="$clock_bad [${clock_argv:-full}: $(tr '\n\t' '| ' <"$TMP/clock" 2>&1); $(grep 'still exported' "$TMP/out")]"
done
rm -f "$TMP/clock"
MODE=legs probe
[ ! -e "$TMP/clock" ] || clock_bad="$clock_bad [a file with no variable]"
if [ -z "$clock_bad" ]; then report 0 'the leg clock charges each stretch to the gate that opened it, and is kept from a nested harness'
else report 1 'the leg clock charges each stretch to the gate that opened it, and is kept from a nested harness' "$clock_bad"; fi
legs_probe 'alpha' --only alpha; rc=$?
if [ "$rc" = 0 ] && grep -q '^PASS  alpha body$' "$TMP/out" \
   && grep -q '^FILTERED  beta leg #even$' "$TMP/out" && grep -q '^FILTERED  gamma leg #odd$' "$TMP/out" \
   && ! grep -q 'all legs passed' "$TMP/out" \
   && grep -q "^FILTERED RUN, not a full pass: 1 leg(s) selected, 2 filtered out by --only 'alpha'; no failure (0 skipped)$" "$TMP/out"; then
  report 0 '--only runs the matching leg alone and never prints the full-pass line'
else report 1 '--only runs the matching leg alone and never prints the full-pass line' "exit $rc; $(cat "$TMP/out")"; fi
legs_probe 'alpha gamma' '--only=^(alpha|gamma) leg'; rc=$?
if [ "$rc" = 0 ] && grep -q '^FILTERED  beta leg #even$' "$TMP/out" && ! grep -q 'all legs passed' "$TMP/out" \
   && grep -q 'FILTERED RUN, not a full pass: 2 leg(s) selected, 1 filtered out' "$TMP/out"; then
  report 0 '--only=REGEX is an extended regular expression over leg names'
else report 1 '--only=REGEX is an extended regular expression over leg names' "exit $rc; $(cat "$TMP/out")"; fi
GAMMA_RC=1 legs_probe 'gamma' --only gamma; rc=$?
if [ "$rc" = 1 ] && grep -q '^FAIL  gamma body$' "$TMP/out" \
   && grep -q "^1 leg(s) failed (0 skipped); FILTERED RUN: 1 leg(s) selected, 2 filtered out by --only 'gamma'$" "$TMP/out"; then
  report 0 'a failing selected leg exits 1 and its footer says the run was filtered'
else report 1 'a failing selected leg exits 1 and its footer says the run was filtered' "exit $rc; $(cat "$TMP/out")"; fi
# A `#group` tag closing a leg's name selects the group through the same
# filter, and a filtered run accounts for its coverage before the footer:
# each leg that ran, then each skipped check with its reason.
BETA_SKIP=1 legs_probe 'alpha beta gamma' --only '#odd|#even'; rc=$?
account=$(sed -n '/^ran 3 leg(s):$/,$p' "$TMP/out")
want_account="ran 3 leg(s):
  RAN   alpha leg #odd
  RAN   beta leg #even
  RAN   gamma leg #odd
skipped 1 check(s):
  SKIP  beta check -- no beta host
FILTERED RUN, not a full pass: 3 leg(s) selected, 0 filtered out by --only '#odd|#even'; no failure (1 skipped)"
if [ "$rc" = 0 ] && [ "$account" = "$want_account" ]; then
  report 0 'a filtered run accounts for each leg it ran and each check it skipped'
else report 1 'a filtered run accounts for each leg it ran and each check it skipped' "exit $rc; $(cat "$TMP/out")"; fi
legs_probe 'alpha gamma' --only '#odd'; rc=$?
if [ "$rc" = 0 ] && grep -q '^FILTERED  beta leg #even$' "$TMP/out" \
   && grep -q '^  RAN   alpha leg #odd$' "$TMP/out" && grep -q '^  RAN   gamma leg #odd$' "$TMP/out" \
   && ! grep -q '^skipped ' "$TMP/out"; then
  report 0 'a #group tag selects its legs whole'
else report 1 'a #group tag selects its legs whole' "exit $rc; $(cat "$TMP/out")"; fi
BETA_SKIP=1 legs_probe 'alpha beta gamma'; rc=$?
if [ "$rc" = 0 ] && grep -q 'all legs passed (1 skipped)' "$TMP/out" \
   && ! grep -q '^ran \|^  RAN \|^skipped ' "$TMP/out"; then
  report 0 'an unfiltered run keeps its output: no coverage account'
else report 1 'an unfiltered run keeps its output: no coverage account' "exit $rc; $(cat "$TMP/out")"; fi
OCANNL_TOOL_HARNESS_STRICT=1 legs_probe 'beta' --only beta; rc=$?
if [ "$rc" = 0 ] && grep -q 'FILTERED RUN, not a full pass: 1 leg(s) selected, 2 filtered out' "$TMP/out" \
   && ! grep -q '^FAIL' "$TMP/out"; then
  report 0 'a filtered leg is not a capability skip, so strict mode leaves it alone'
else report 1 'a filtered leg is not a capability skip, so strict mode leaves it alone' "exit $rc; $(cat "$TMP/out")"; fi
legs_probe '' --only 'no such leg'; rc=$?
if [ "$rc" = 2 ] && [ "$(grep -c '^FILTERED  ' "$TMP/out")" = 3 ] \
   && grep -q "^--only 'no such leg' selected no leg (3 filtered out): nothing was tested$" "$TMP/out" \
   && ! grep -q 'legs passed\|leg(s) failed\|FILTERED RUN\|aborted before finish' "$TMP/out"; then
  report 0 'a filter matching no leg fails loudly with exit 2'
else report 1 'a filter matching no leg fails loudly with exit 2' "exit $rc; $(cat "$TMP/out")"; fi
probe --only pass; rc=$?
if [ "$rc" = 2 ] && grep -q "^--only 'pass': this run reached no leg gate" "$TMP/out" \
   && ! grep -q 'legs passed\|FILTERED RUN' "$TMP/out"; then
  report 0 'a filter over a harness that declares no legs fails loudly'
else report 1 'a filter over a harness that declares no legs fails loudly' "exit $rc; $(cat "$TMP/out")"; fi
for bad in "--only" "--only=" "--only=("; do
  legs_probe '' $bad; rc=$?
  if [ "$rc" = 2 ] && grep -q -- '--only' "$TMP/out" && ! grep -q '^PASS\|^FILTERED' "$TMP/out"; then
    report 0 "'$bad' is refused before any leg runs"
  else report 1 "'$bad' is refused before any leg runs" "exit $rc; $(cat "$TMP/out")"; fi
done
# A leg whose body is a function (gh-ocannl-1374): giving up through
# harness_abandon fails that leg alone, named, and the next leg still runs; the
# body's own last status is no verdict; a filtered body does not run; and an
# exit inside a body still aborts, naming the leg it was in.
abandon_probe() { # expected bodies run, then probe arguments
  local want=$1 rc=0
  shift
  rm -f "$RECORD.ran"
  MODE=abandon probe "$@" || rc=$?
  ran=
  [ ! -f "$RECORD.ran" ] || ran=$(tr '\n' ' ' <"$RECORD.ran" | sed 's/ $//')
  [ "$ran" = "$want" ] || { printf 'bodies run: "%s", wanted "%s"\n' "$ran" "$want" >>"$TMP/out"; rc=99; }
  return "$rc"
}
abandon_probe 'delta epsilon'; rc=$?
if [ "$rc" = 1 ] && grep -qx 'FAIL  delta leg #odd: abandoned, its later checks did not run' "$TMP/out" \
   && grep -qx '      the fixture is not there' "$TMP/out" && grep -qx 'PASS  epsilon body' "$TMP/out" \
   && grep -qx '1 leg(s) failed (0 skipped)' "$TMP/out" && ! grep -q 'aborted before finish' "$TMP/out"; then
  report 0 'an abandoned leg fails alone, and the leg after it runs; a body'"'"'s last status is no verdict'
else report 1 'an abandoned leg fails alone, and the leg after it runs; a body'"'"'s last status is no verdict' "exit $rc; $(cat "$TMP/out")"; fi
abandon_probe 'epsilon' --only '#even'; rc=$?
if [ "$rc" = 0 ] && grep -qx 'FILTERED  delta leg #odd' "$TMP/out" && grep -qx '  RAN   epsilon leg #even' "$TMP/out"; then
  report 0 'harness_leg_run gates a function body as harness_leg does'
else report 1 'harness_leg_run gates a function body as harness_leg does' "exit $rc; $(cat "$TMP/out")"; fi
ZETA=1 abandon_probe 'delta epsilon zeta'; rc=$?
if [ "$rc" = 9 ] && grep -qx 'aborted before finish (rc=9) inside leg: zeta leg #odd' "$TMP/out" \
   && ! grep -q 'legs passed\|leg(s) failed' "$TMP/out"; then
  report 0 'an exit inside a leg body still aborts, naming the leg'
else report 1 'an exit inside a leg body still aborts, naming the leg' "exit $rc; $(cat "$TMP/out")"; fi
# A body checked under errexit (gh-ocannl-1539): each failing shape abandons
# its leg alone, named with why -- the failed command and the function it ran
# in, the exit status, the report/skip/abandon text -- and every later leg runs;
# no `late` line means no body went on past its failure; restoration runs after
# each abandoned leg that ran, not after the passing one nor the one called
# inside a condition, which never runs; the passing body's export and `cd` stay
# its own. A restoration that fails is a FAIL of its own.
errexit_probe() { # expected bodies run, then probe arguments
  local want=$1 rc=0
  shift
  rm -f "$RECORD.ran"
  MODE=errexit_legs probe "$@" || rc=$?
  ran=
  [ ! -f "$RECORD.ran" ] || ran=$(tr '\n' '|' <"$RECORD.ran" | sed 's/|$//')
  [ "$ran" = "$want" ] || { printf 'bodies run: "%s", wanted "%s"\n' "$ran" "$want" >>"$TMP/out"; rc=99; }
  return "$rc"
}
errexit_probe 'eta|restore|theta|iota unset home|restore|kappa|restore|lambda|restore|mu|restore|nu|restore'; rc=$?
abandoned() { grep -qx "FAIL  $1 leg: abandoned, its later checks did not run" "$TMP/out" && grep -qxF "      $2" "$TMP/out"; }
if [ "$rc" = 1 ] && grep -qx 'FAIL  eta leg #odd: abandoned, its later checks did not run' "$TMP/out" \
   && grep -qxF '      a check failed in check: grep -q never-there "$RECORD"' "$TMP/out" \
   && grep -qx 'PASS  theta body' "$TMP/out" \
   && abandoned iota 'it ended with status 9 before its end: an exit, or an unbound variable under set -u (the lines above say which)' \
   && grep -qx 'FAIL  kappa leg: abandoned, its later checks did not run' "$TMP/out" \
   && grep -q 'kappa_unbound' "$TMP/out" \
   && abandoned lambda 'report 1 inside the body: lambda label -- lambda detail' \
   && abandoned mu 'skip inside the body: mu check -- no mu host' \
   && abandoned nu 'nu gave up' \
   && abandoned xi 'it was not run: called inside a condition (if, &&, || or !), where bash ignores errexit in the whole body, no check of it could fail' \
   && grep -qx '7 leg(s) failed (0 skipped)' "$TMP/out" && ! grep -q 'aborted before finish\|^SKIP' "$TMP/out"; then
  report 0 'an errexit body abandons its leg alone at its first failed check, named, and is restored after'
else report 1 'an errexit body abandons its leg alone at its first failed check, named, and is restored after' "exit $rc; $(cat "$TMP/out")"; fi
RESTORE_FAILS=1 errexit_probe 'eta|restore|theta|iota unset home|restore|kappa|restore|lambda|restore|mu|restore|nu|restore'; rc=$?
if [ "$rc" = 1 ] && grep -q '^FAIL  eta leg #odd: the shared state it left was not restored; a later leg may fail for it$' "$TMP/out" \
   && grep -qxF '      a check failed in harness_leg_restore: [ -z "${RESTORE_FAILS:-}" ]' "$TMP/out" \
   && grep -qx '13 leg(s) failed (0 skipped)' "$TMP/out"; then
  report 0 'a restoration that fails is a FAIL of its own'
else report 1 'a restoration that fails is a FAIL of its own' "exit $rc; $(cat "$TMP/out")"; fi
errexit_probe 'theta' --only '#even'; rc=$?
if [ "$rc" = 0 ] && grep -qx 'FILTERED  eta leg #odd' "$TMP/out" && grep -qx '  RAN   theta leg #even' "$TMP/out"; then
  report 0 'harness_leg_run_errexit gates a body as harness_leg does'
else report 1 'harness_leg_run_errexit gates a body as harness_leg does' "exit $rc; $(cat "$TMP/out")"; fi
# A leg that declares itself not applicable (gh-ocannl-1839) is counted
# apart from skips, printed with its reason, and ends its body; a strict run
# with no list passes it, while the plain skip beside it is still refused --
# and with a list naming that skip, only the skip is recorded: no list names
# or needs an N/A. A filtered run accounts for it, and each refused shape is a
# FAIL of its leg, never counted.
na_probe() { # expected bodies run, then probe arguments
  local want=$1 rc=0
  shift
  rm -f "$RECORD.ran"
  MODE=na probe "$@" || rc=$?
  ran=
  [ ! -f "$RECORD.ran" ] || ran=$(tr '\n' ' ' <"$RECORD.ran" | sed 's/ $//')
  [ "$ran" = "$want" ] || { printf 'bodies run: "%s", wanted "%s"\n' "$ran" "$want" >>"$TMP/out"; rc=99; }
  return "$rc"
}
na_both() { # both legs printed N/A with their reasons, and nothing else of them
  grep -qx 'N/A   omicron leg #odd' "$TMP/out" && grep -qx '      no omicron here' "$TMP/out" \
    && grep -qx 'N/A   pi leg #even' "$TMP/out" && grep -qx '      no pi here' "$TMP/out" \
    && [ "$(grep -c '^N/A ' "$TMP/out")" = 2 ] && ! grep -q '^[A-Z]*  \(omicron\|pi\) leg' "$TMP/out"
}
na_probe 'omicron pi'; rc=$?
if [ "$rc" = 0 ] && na_both && grep -qx 'all legs passed (0 skipped, 2 leg(s) not applicable)' "$TMP/out" \
   && ! grep -q '^SKIP' "$TMP/out"; then
  report 0 'a leg declared not applicable is counted apart from skips, and ends its body'
else report 1 'a leg declared not applicable is counted apart from skips, and ends its body' "exit $rc; $(cat "$TMP/out")"; fi
OCANNL_TOOL_HARNESS_STRICT=1 NA_SKIP=1 na_probe 'omicron pi'; rc=$?
if [ "$rc" = 1 ] && na_both && grep -qx 'FAIL  na check' "$TMP/out" \
   && grep -qx '1 leg(s) failed (0 skipped, 2 leg(s) not applicable)' "$TMP/out"; then
  report 0 'negative control: strict mode passes the not-applicable legs and still refuses the unlisted skip beside them'
else report 1 'negative control: strict mode passes the not-applicable legs and still refuses the unlisted skip beside them' "exit $rc; $(cat "$TMP/out")"; fi
printf 'probe\tna check\n' >"$TMP/expected-na"
: >"$TMP/skip-record"
OCANNL_TOOL_HARNESS_STRICT=1 OCANNL_TOOL_HARNESS_EXPECTED_SKIPS=$TMP/expected-na OCANNL_TOOL_HARNESS_NAME=probe \
  OCANNL_TOOL_HARNESS_SKIP_RECORD=$TMP/skip-record NA_SKIP=1 na_probe 'omicron pi'; rc=$?
if [ "$rc" = 0 ] && na_both && grep -qx 'all legs passed (1 skipped, 2 leg(s) not applicable)' "$TMP/out" \
   && [ "$(cat "$TMP/skip-record")" = "probe	na check" ]; then
  report 0 'a strict list names the skip alone: no not-applicable leg is recorded as one'
else report 1 'a strict list names the skip alone: no not-applicable leg is recorded as one' "exit $rc; $(cat "$TMP/out")"; fi
na_probe 'pi' --only '#even'; rc=$?
if [ "$rc" = 0 ] && grep -qx 'not applicable here, 1 leg(s):' "$TMP/out" \
   && grep -qx '  N/A   pi leg #even -- no pi here' "$TMP/out" \
   && grep -qx "FILTERED RUN, not a full pass: 1 leg(s) selected, 1 filtered out by --only '#even'; no failure (0 skipped, 1 leg(s) not applicable)" "$TMP/out"; then
  report 0 'a filtered run accounts for the legs not applicable'
else report 1 'a filtered run accounts for the legs not applicable' "exit $rc; $(cat "$TMP/out")"; fi
NA_BAD=1 na_probe 'omicron pi'; rc=$?
if [ "$rc" = 1 ] && na_both \
   && grep -qx 'FAIL  not applicable outside a leg: outside every leg' "$TMP/out" \
   && grep -qx 'FAIL  not applicable outside a leg: in an if gate' "$TMP/out" \
   && grep -qx 'FAIL  rho leg: declared not applicable after it decided a check' "$TMP/out" \
   && grep -qx 'PASS  sigma body' "$TMP/out" \
   && grep -qx 'FAIL  sigma leg: decided checks after declaring itself not applicable' "$TMP/out" \
   && grep -qx 'FAIL  tau leg: declared not applicable with no reason' "$TMP/out" \
   && grep -qx 'FAIL  upsilon leg: declared not applicable twice' "$TMP/out" \
   && grep -qx '      upsilon once; then: upsilon again' "$TMP/out" \
   && abandoned phi 'declared not applicable after it decided a check: phi after a check' \
   && abandoned psi 'declared not applicable with no reason' \
   && abandoned chi 'it declared itself not applicable in a subshell of its own, which cannot end the leg: chi inner' \
   && grep -qx 'FAIL  omega leg: declared not applicable in a subshell of its own, which cannot end the leg' "$TMP/out" \
   && grep -qx '      omega inner' "$TMP/out" \
   && grep -qx '10 leg(s) failed (0 skipped, 2 leg(s) not applicable)' "$TMP/out"; then
  report 0 'a not-applicable declaration outside a leg body or in a subshell of one, after or before a check, without a reason or twice is a FAIL, never counted'
else report 1 'a not-applicable declaration outside a leg body or in a subshell of one, after or before a check, without a reason or twice is a FAIL, never counted' "exit $rc; $(cat "$TMP/out")"; fi
# Leg naming (gh-ocannl-1367), on a probe whose header declares its groups:
# #odd lists legs 1, 3 and 5, #even 2 and 4, #free none. Each case gates the
# legs LEGS names, one per line; every gate is checked, selected or not.
cat >"$TMP/grouped.sh" <<'PROBE'
#!/usr/bin/env bash
# Grouped fixture: #odd (1, 3, 5: the odd legs), #even (2,
# 4) and #free (no numbers).
. "$SUPPORT"
harness_args "$@"
harness_scratch grouped
while IFS= read -r name; do
  if harness_leg "$name"; then echo "$name" >>"$RECORD.ran"; report 0 "$name body"; fi
done <<<"$LEGS"
finish
PROBE
good_legs='1: one #odd
2: two #even
3: three #odd
3b: beside three #odd
4: four #even
5: five #odd
free leg #free'
grouped() { # LEGS, then probe arguments
  local legs=$1 rc=0
  shift
  rm -f "$RECORD.ran"
  LEGS=$legs bash "$TMP/grouped.sh" "$@" >"$TMP/out" 2>&1 || rc=$?
  return "$rc"
}
grouped "$good_legs"; rc=$?
if [ "$rc" = 0 ] && grep -q 'all legs passed (0 skipped)' "$TMP/out" && ! grep -q 'leg naming' "$TMP/out"; then
  report 0 'naming: declared groups, listed numbers and a suffixed leg pass'
else report 1 'naming: declared groups, listed numbers and a suffixed leg pass' "exit $rc; $(cat "$TMP/out")"; fi
naming_case() { # LABEL LEGS EXPECTED-FAIL-LINE [probe arguments]
  local label=$1 legs=$2 want=$3 rc=0
  shift 3
  grouped "$legs" "$@" || rc=$?
  if [ "$rc" = 1 ] && grep -qxF -- "FAIL  $want" "$TMP/out" \
     && [ "$(grep -c '^FAIL  leg naming' "$TMP/out")" = 1 ]; then
    report 0 "naming: $label"
  else report 1 "naming: $label" "exit $rc; $(cat "$TMP/out")"; fi
}
naming_case 'a name that gates two legs fails' "$good_legs
2: two #even" "leg naming: two legs are named '2: two #even'"
naming_case 'a leg number that numbers two legs fails' "$good_legs
3: again #odd" "leg naming: '3: again #odd' numbers leg 3, as '3: three #odd' does"
naming_case 'a leg closing with no group fails' "$good_legs
untagged leg" "leg naming: 'untagged leg' does not close with a group its header declares"
naming_case 'a leg closing with an undeclared group fails' "$good_legs
stray leg #nope" "leg naming: 'stray leg #nope' does not close with a group its header declares"
naming_case 'a number its group does not list fails' "$good_legs
6: six #odd" "leg naming: '6: six #odd' numbers leg 6, which the header does not list under #odd"
naming_case 'a listed number no leg carries fails' "$(printf '%s\n' "$good_legs" | grep -v '^5: ')" \
  "leg naming: the header lists leg 5 under #odd, and no leg of #odd numbers it"
naming_case 'the naming checks every gate, a filtered one too' "$good_legs
3: again #odd" "leg naming: '3: again #odd' numbers leg 3, as '3: three #odd' does" --only '^1:'
# --list-legs: every gate printed in order, no body run, the naming checked.
grouped "$good_legs" --list-legs; rc=$?
if [ "$rc" = 0 ] && [ "$(sed -n 's/^LEG  //p' "$TMP/out")" = "$good_legs" ] && [ ! -f "$RECORD.ran" ] \
   && grep -qx 'listed 7 leg(s); no leg ran (0 failure(s) outside the legs, 0 skipped)' "$TMP/out"; then
  report 0 '--list-legs prints every gate in order and runs no leg body'
else report 1 '--list-legs prints every gate in order and runs no leg body' "exit $rc; $(cat "$TMP/out")"; fi
naming_case '--list-legs fails on a naming defect' "$good_legs
2: two #even" "leg naming: two legs are named '2: two #even'" --list-legs
grouped "$good_legs" --list-legs --only one; rc=$?
if [ "$rc" = 2 ] && grep -q -- '--list-legs lists every leg; it takes no --only' "$TMP/out" && [ ! -f "$RECORD.ran" ]; then
  report 0 '--list-legs refuses --only'
else report 1 '--list-legs refuses --only' "exit $rc; $(cat "$TMP/out")"; fi
reason() { echo 'claimed defect'; return 1; }
wrong_reason() { echo 'unrelated defect'; return 1; }
wrong_status() { echo 'claimed defect'; return 127; }
accepted() { echo 'claimed defect'; return 0; }
if harness_rejected 1 '^claimed defect$' "$TMP/rejection" reason; then
  report 0 'in-process twin rejects for its claimed reason'
else report 1 'in-process twin rejects for its claimed reason'; fi
for control in wrong_reason wrong_status accepted; do
  if harness_rejected 1 '^claimed defect$' "$TMP/rejection" "$control"; then
    report 1 "rejection refuses $control"
  else report 0 "rejection refuses $control"; fi
done
# The positive lifetime test owns an unreaped child. The independent timeout
# must kill/reap it and record exactly one failure, rather than hang on wait.
( sleep 30 ) & child=$!
never_dead() { return 1; }
before=$failures
harness_wait_child "$child" never_dead 'injected deadline' 1 >"$TMP/deadline"
if [ "$failures" = "$((before + 1))" ] && [ "$harness_child_rc" = 137 ]; then
  failures=$before
  report 0 'owned-child deadline kills and reaps the timed-out child'
else report 1 'owned-child deadline kills and reaps the timed-out child'; fi
# The CI presentation belongs to the fixture command, including a shell
# function, with its streams and failure status intact and no caller leak.
colour_probe() { printf '%s\n' "$CLICOLOR_FORCE"; printf 'diagnostic\n' >&2; return 7; }
(
  CLICOLOR_FORCE=0
  rc=0
  harness_dune_colour colour_probe >"$TMP/colour.out" 2>"$TMP/colour.err" || rc=$?
  [ "$rc" = 7 ] && [ "$CLICOLOR_FORCE" = 0 ] &&
    [ "$(cat "$TMP/colour.out")" = 1 ] && [ "$(cat "$TMP/colour.err")" = diagnostic ]
)
report $? 'forced dune colour preserves command streams, status and caller setting'
# A scratch directory removed while a leg runs FAILs that leg, by name, and the
# leg after it gets a directory back (gh-ocannl-2242); without the check (the
# control) the removing leg passes and the next one fails in its stead.
SRC=$HERE/harness-support.sh
for variant in checked unchecked; do
  support=$SRC
  if [ "$variant" = unchecked ]; then
    support=$(mutant no-scratch-check '/^  harness_scratch_check "\$1"$/ { next } { print }') ||
      { report 1 'the scratch-check control builds' 'awk or bash -n refused the mutant'; continue; }
    cmp -s "$support" "$SRC" && { report 1 'the scratch-check control builds' 'the mutant removed no call'; continue; }
  fi
  rc=0
  SUPPORT=$support MODE=vanish bash "$TMP/probe.sh" >"$TMP/out" 2>&1 || rc=$?
  removed="the harness's scratch directory was removed while this leg ran"
  case $variant in
    checked)
      if [ "$rc" = 1 ] && grep -qx "FAIL  1: a leg whose child removes the scratch directory: $removed" "$TMP/out" \
         && grep -qx "FAIL  3: an errexit leg whose child removes it: $removed" "$TMP/out" \
         && grep -qx 'PASS  after body' "$TMP/out"; then
        report 0 'a removed scratch directory fails the leg that removed it, and the next leg has one'
      else report 1 'a removed scratch directory fails the leg that removed it, and the next leg has one' "exit $rc; $(cat "$TMP/out")"; fi ;;
    unchecked)
      if grep -qx 'FAIL  after body' "$TMP/out" && ! grep -q "$removed" "$TMP/out"; then
        report 0 'control: without the check, the next leg fails for the removal instead'
      else report 1 'control: without the check, the next leg fails for the removal instead' "exit $rc; $(cat "$TMP/out")"; fi ;;
  esac
done
# A subshell of a harness takes TERM at its default, because harness_scratch
# traps TERM before EXIT (gh-ocannl-2242): TERMed, it dies on delivery, before
# its kill builtin reaches the next pid. The control installs the traps in
# the former order, EXIT first; Bash then defers the subshell's TERM, which is
# what let bounded's watchdog run the harness's EXIT trap and fork past it.
for variant in term-first exit-first; do
  support=$SRC
  if [ "$variant" = exit-first ]; then
    support=$(mutant exit-first '/^  trap harness_cleanup EXIT$/ { next }
      /^  trap .exit 130. INT$/ { print "  trap harness_cleanup EXIT" } { print }') ||
      { report 1 'the trap-order control builds' 'awk or bash -n refused the mutant'; continue; }
    [ "$(grep -n 'trap harness_cleanup EXIT' "$support" | cut -d: -f1)" -lt "$(grep -n "trap 'exit 143' TERM" "$support" | cut -d: -f1)" ] ||
      { report 1 'the trap-order control builds' 'the mutant did not move the EXIT trap first'; continue; }
  fi
  rm -f "$RECORD.subshell-rc" "$RECORD.witness.ready" "$RECORD.witness.got"
  rc=0
  SUPPORT=$support MODE=subshell-term bash "$TMP/probe.sh" >"$TMP/out" 2>&1 || rc=$?
  seen=$(cat "$RECORD.subshell-rc" 2>/dev/null)
  case $variant in
    term-first)
      if [ "$rc" = 0 ] && [ "$seen" = '143 spared' ]; then
        report 0 'a TERMed subshell of a harness dies on delivery, before its next command'
      else report 1 'a TERMed subshell of a harness dies on delivery, before its next command' \
        "probe exit $rc; subshell exit and witness: ${seen:-none} (want '143 spared'); $(cat "$TMP/out")"; fi ;;
    exit-first)
      if [ "${seen#* }" = signalled ]; then
        report 0 'control: with EXIT trapped before TERM, the TERMed subshell runs on to its next pid'
      else report 1 'control: with EXIT trapped before TERM, the TERMed subshell runs on to its next pid' \
        "subshell exit and witness: ${seen:-none} (want the witness signalled): the oracle saw nothing to catch; $(cat "$TMP/out")"; fi ;;
  esac
done
# Sourcing harness-support.sh clears enclosing FLEET_LEG_* receipt variables
# at top level (outside any function, for Bash 3.2, gh-ocannl-2531) so no
# shell harness or child process can write into an outer leg's receipt link
# or inherit its receipt directory.
decoy_record=$TMP/decoy-fleet-record decoy_link=$TMP/decoy-fleet-link decoy_dir=$TMP/decoy-fleet-dir
mkdir -p "$decoy_dir"
printf 'outer-record\n' >"$decoy_record"
printf 'outer-dir\n' >"$decoy_dir/marker"
cat >"$TMP/source-only-fleet.sh" <<'EOF'
#!/usr/bin/env bash
set -eu
. "$SUPPORT"
printf 'self=%s|%s|%s\n' "${FLEET_LEG_RUN_RECORD-unset}" "${FLEET_LEG_RECEIPT_LINK-unset}" "${FLEET_LEG_RECEIPT_DIR-unset}"
sh -c 'printf "child=%s|%s|%s\n" "${FLEET_LEG_RUN_RECORD-unset}" "${FLEET_LEG_RECEIPT_LINK-unset}" "${FLEET_LEG_RECEIPT_DIR-unset}"'
EOF
rc=0
(
  export FLEET_LEG_RUN_RECORD=$decoy_record FLEET_LEG_RECEIPT_LINK=$decoy_link FLEET_LEG_RECEIPT_DIR=$decoy_dir
  SUPPORT=$SRC "$BASH" "$TMP/source-only-fleet.sh"
) >"$TMP/fleet-source-only.out" 2>&1 || rc=$?
rc_clean=0
(
  unset FLEET_LEG_RUN_RECORD FLEET_LEG_RECEIPT_LINK FLEET_LEG_RECEIPT_DIR
  SUPPORT=$SRC "$BASH" "$TMP/source-only-fleet.sh"
) >"$TMP/fleet-source-clean.out" 2>&1 || rc_clean=$?
want_unset=$'self=unset|unset|unset\nchild=unset|unset|unset'
if [ "$rc" = 0 ] && [ "$rc_clean" = 0 ] &&
   [ "$(cat "$TMP/fleet-source-only.out")" = "$want_unset" ] &&
   [ "$(cat "$TMP/fleet-source-clean.out")" = "$want_unset" ]; then
  report 0 'sourcing harness-support.sh clears FLEET_LEG_* at top level before harness_args and succeeds when already unset'
else
  report 1 'sourcing harness-support.sh clears FLEET_LEG_* at top level before harness_args and succeeds when already unset' \
    "decoy_rc=$rc clean_rc=$rc_clean decoy=$(tr '\n' '|' <"$TMP/fleet-source-only.out") clean=$(tr '\n' '|' <"$TMP/fleet-source-clean.out")"
fi
for variant in cleared leaked; do
  support=$SRC
  if [ "$variant" = leaked ]; then
    support=$(mutant no-fleet-unset '/^unset FLEET_LEG_RUN_RECORD FLEET_LEG_RECEIPT_LINK FLEET_LEG_RECEIPT_DIR$/ { next } { print }') ||
      { report 1 'the fleet-env control builds' 'awk or bash -n refused the mutant'; continue; }
    cmp -s "$support" "$SRC" && { report 1 'the fleet-env control builds' 'the mutant removed no unset'; continue; }
  fi
  rm -f "$RECORD.fleet-env" "$decoy_link"
  rc=0
  (
    export FLEET_LEG_RUN_RECORD=$decoy_record FLEET_LEG_RECEIPT_LINK=$decoy_link FLEET_LEG_RECEIPT_DIR=$decoy_dir
    SUPPORT=$support MODE=fleet-env "$BASH" "$TMP/probe.sh"
  ) >"$TMP/out" 2>&1 || rc=$?
  seen=$(cat "$RECORD.fleet-env" 2>/dev/null)
  case $variant in
    cleared)
      if [ "$rc" = 0 ] && [ "$seen" = "$want_unset" ] &&
         [ ! -e "$decoy_link" ] && [ ! -L "$decoy_link" ] &&
         [ "$(cat "$decoy_record")" = 'outer-record' ] &&
         [ "$(cat "$decoy_dir/marker")" = 'outer-dir' ]; then
        report 0 'a harness started under decoy FLEET_LEG_* values clears them before child execution and leaves decoy paths untouched'
      else
        report 1 'a harness started under decoy FLEET_LEG_* values clears them before child execution and leaves decoy paths untouched' \
          "exit $rc; seen=$(printf '%s' "$seen" | tr '\n' ' '); link=$(ls -ld "$decoy_link" 2>/dev/null || echo absent); $(cat "$TMP/out")"
      fi ;;
    leaked)
      want_leaked=$(printf 'self=%s|%s|%s\nchild=%s|%s|%s' "$decoy_record" "$decoy_link" "$decoy_dir" "$decoy_record" "$decoy_link" "$decoy_dir")
      leaked_target=$(cat "$decoy_link" 2>/dev/null)
      if [ "$rc" = 0 ] && [ "$seen" = "$want_leaked" ] &&
         [ -f "$decoy_link" ] && [ -n "$leaked_target" ] && [ ! -e "$leaked_target" ]; then
        report 0 'control: without the top-level unset, the child inherits decoy FLEET_LEG_* values and writes a stale decoy receipt path'
      else
        report 1 'control: without the top-level unset, the child inherits decoy FLEET_LEG_* values and writes a stale decoy receipt path' \
          "exit $rc; seen=$(printf '%s' "$seen" | tr '\n' ' '); link=$(ls -ld "$decoy_link" 2>/dev/null || echo absent); target=${leaked_target:-none}; $(cat "$TMP/out")"
      fi
      rm -f "$decoy_link" ;;
  esac
done
# harness_scrub_ocannl_env clears ambient OCANNL_* (case-insensitively,
# including non-harness OCANNL_TOOL_*) while preserving OCANNL_TOOL_HARNESS_*
# and unrelated variables (lukstafi/ocannl-staging#2816).
for variant in scrubbed leaked; do
  support=$SRC
  if [ "$variant" = leaked ]; then
    support=$(mutant no-ocannl-scrub '
      /^harness_scrub_ocannl_env\(\) \{/ { in_fn = 1; print "harness_scrub_ocannl_env() { :; }"; next }
      in_fn && /^\}$/ { in_fn = 0; next }
      !in_fn { print }') ||
      { report 1 'the ocannl-scrub control builds' 'awk or bash -n refused the mutant'; continue; }
    cmp -s "$support" "$SRC" && { report 1 'the ocannl-scrub control builds' 'the mutant did not disable harness_scrub_ocannl_env'; continue; }
  fi
  rm -f "$RECORD.scrub-env"
  rc=0
  (
    export OCANNL_BACKEND=cuda ocannl_default_prec=double \
      OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE=1 OCANNL_TOOL_HARNESS_NAME=probe UNRELATED_KEEP=stay
    SUPPORT=$support MODE=scrub-ocannl "$BASH" "$TMP/probe.sh"
  ) >"$TMP/out" 2>&1 || rc=$?
  seen=$(cat "$RECORD.scrub-env" 2>/dev/null)
  case $variant in
    scrubbed)
      want_scrubbed=$'self=unset|unset|unset|probe|stay\nchild=unset|unset|unset|probe|stay'
      if [ "$rc" = 0 ] && [ "$seen" = "$want_scrubbed" ]; then
        report 0 'harness_scrub_ocannl_env clears ambient OCANNL_* (case-insensitively) and preserves OCANNL_TOOL_HARNESS_* and unrelated vars'
      else
        report 1 'harness_scrub_ocannl_env clears ambient OCANNL_* (case-insensitively) and preserves OCANNL_TOOL_HARNESS_* and unrelated vars' \
          "exit $rc; seen=$(printf '%s' "$seen" | tr '\n' ' '); $(cat "$TMP/out")"
      fi ;;
    leaked)
      want_leaked=$'self=cuda|double|1|probe|stay\nchild=cuda|double|1|probe|stay'
      if [ "$rc" = 0 ] && [ "$seen" = "$want_leaked" ]; then
        report 0 'control: disabling harness_scrub_ocannl_env leaks ambient OCANNL_* into self and child'
      else
        report 1 'control: disabling harness_scrub_ocannl_env leaks ambient OCANNL_* into self and child' \
          "exit $rc; seen=$(printf '%s' "$seen" | tr '\n' ' '); $(cat "$TMP/out")"
      fi ;;
  esac
done
printf '\033[1mFile "dune"\033[0m\n\033[31mError\033[0m: missing\n' >"$TMP/ansi"
[ "$(harness_plain "$TMP/ansi")" = 'File "dune"
Error: missing' ]
report $? 'plain matching removes dune ANSI while retaining diagnostic text'

# Shared fake-dune argv prelude (TL-7): harness_fake_dune_prelude writes the
# prelude into a scratch file, exports HARNESS_FAKE_DUNE_PRELUDE, refuses
# non-regular destinations, and strips only the runner's own trace and boundary
# words at their exact positions.
prelude_dir=$TMP/fake-dune-prelude
mkdir -p "$prelude_dir/run" "$prelude_dir/partial" "$prelude_dir/other" "$prelude_dir/dest-dir"
: >"$prelude_dir/run/wt"
: >"$prelude_dir/run/cap"
: >"$prelude_dir/run/log"
: >"$prelude_dir/partial/wt"
: >"$prelude_dir/partial/cap"
own_trace_file=$prelude_dir/run/trace.csexp
partial_trace_file=$prelude_dir/partial/trace.csexp
other_trace_file=$prelude_dir/other/trace.csexp
wrong_name_file=$prelude_dir/run/other.csexp

# Destination boundary: absent path and regular non-symlink file succeed;
# symlink, directory, FIFO and descriptor path are refused without writing.
printf 'keep-target\n' >"$prelude_dir/sym-target"
ln -s "$prelude_dir/sym-target" "$prelude_dir/dest-sym"
mkfifo "$prelude_dir/dest-fifo"
dest_detail=
if ! (harness_fake_dune_prelude "$prelude_dir/fresh.sh" && [ -f "$prelude_dir/fresh.sh" ]); then
  dest_detail='refused absent path'
elif ! (harness_fake_dune_prelude "$prelude_dir/fresh.sh" && [ -f "$prelude_dir/fresh.sh" ]); then
  dest_detail='refused existing regular file'
elif (harness_fake_dune_prelude "$prelude_dir/dest-sym" 2>/dev/null); then
  dest_detail='accepted symlink destination'
elif [ "$(cat "$prelude_dir/sym-target")" != 'keep-target' ]; then
  dest_detail='overwrote symlink target'
elif (harness_fake_dune_prelude "$prelude_dir/dest-dir" 2>/dev/null); then
  dest_detail='accepted directory destination'
elif (exec 3<>"$prelude_dir/dest-fifo"; harness_fake_dune_prelude "$prelude_dir/dest-fifo" 2>/dev/null); then
  dest_detail='accepted FIFO destination'
elif (harness_fake_dune_prelude /dev/fd/1 2>/dev/null); then
  dest_detail='accepted descriptor destination'
elif ! (cd "$prelude_dir" && harness_fake_dune_prelude rel-prelude.sh &&
        case $HARNESS_FAKE_DUNE_PRELUDE in /*) ;; *) exit 1 ;; esac &&
        cd / && [ -f "$HARNESS_FAKE_DUNE_PRELUDE" ]); then
  dest_detail='did not export absolute path for relative destination'
fi
report "$([ -z "$dest_detail" ]; echo $?)" \
  'harness_fake_dune_prelude writes absent/regular paths and refuses symlink, dir, FIFO and descriptor paths' \
  "$dest_detail"

# Fake dune and wrapper scripts sourcing the prelude in separate processes.
cat >"$prelude_dir/fake-dune.sh" <<'EOF'
#!/usr/bin/env bash
set -eu
. "$HARNESS_FAKE_DUNE_PRELUDE"
if [ -n "${KEEP_BOUNDARY:-}" ]; then
  harness_fake_dune_strip --keep-boundary -- "$@"
else
  harness_fake_dune_strip -- "$@"
fi
set -- ${harness_fake_dune_argv[@]+"${harness_fake_dune_argv[@]}"}
printf 'trace=%s|argv=%s\n' "$harness_fake_dune_trace" "$*"
EOF
cat >"$prelude_dir/fake-wrapper.sh" <<'EOF'
#!/usr/bin/env bash
set -eu
. "$HARNESS_FAKE_DUNE_PRELUDE"
harness_fake_dune_strip_wrapped -- "$@"
printf 'trace=%s|argv=%s\n' "$harness_fake_dune_trace" "${harness_fake_dune_argv[*]-}"
EOF
chmod +x "$prelude_dir/fake-dune.sh" "$prelude_dir/fake-wrapper.sh"

prelude_detail=
(
  harness_fake_dune_prelude "$prelude_dir/prelude.sh"
  check_fake() { # prog expected [args...]
    local prog=$1 want=$2 got
    shift 2
    got=$("$BASH" "$prog" "$@") || { printf 'exit nonzero for %s' "$*"; return 1; }
    [ "$got" = "$want" ] || { printf 'got [%s] want [%s] for (%s)' "$got" "$want" "$*"; return 1; }
  }
  # Recognises own_trace at $2 and optional --always-show-command-line at the next $2.
  check_fake "$prelude_dir/fake-dune.sh" "trace=$own_trace_file|argv=build @cheap" \
    build "--trace-file=$own_trace_file" --always-show-command-line @cheap &&
  check_fake "$prelude_dir/fake-dune.sh" "trace=$own_trace_file|argv=runtest" \
    runtest "--trace-file=$own_trace_file" --always-show-command-line &&
  KEEP_BOUNDARY=1 check_fake "$prelude_dir/fake-dune.sh" \
    "trace=$own_trace_file|argv=build --always-show-command-line @cheap" \
    build "--trace-file=$own_trace_file" --always-show-command-line @cheap &&
  # Rejects a second copy of own_trace (only the first is stripped).
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=$own_trace_file|argv=build --trace-file=$own_trace_file @cheap" \
    build "--trace-file=$own_trace_file" "--trace-file=$own_trace_file" @cheap &&
  # Rejects own_trace placed elsewhere: at $3, after boundary flag, past --, or after describe.
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=build --display=short --trace-file=$own_trace_file @cheap" \
    build --display=short "--trace-file=$own_trace_file" @cheap &&
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=build --trace-file=$own_trace_file @cheap" \
    build --always-show-command-line "--trace-file=$own_trace_file" @cheap &&
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=exec ./prog.exe -- --trace-file=$own_trace_file" \
    exec ./prog.exe -- "--trace-file=$own_trace_file" &&
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=describe --trace-file=$own_trace_file @cheap" \
    describe "--trace-file=$own_trace_file" @cheap &&
  # Rejects non-runner --trace-file= at $2 (incomplete run dir, arbitrary dir, wrong filename).
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=build --trace-file=$partial_trace_file @cheap" \
    build "--trace-file=$partial_trace_file" @cheap &&
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=build --trace-file=$other_trace_file @cheap" \
    build "--trace-file=$other_trace_file" @cheap &&
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=build --trace-file=$wrong_name_file @cheap" \
    build "--trace-file=$wrong_name_file" @cheap &&
  # Rejects doubled or misplaced --always-show-command-line.
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=build --always-show-command-line @cheap" \
    build --always-show-command-line --always-show-command-line @cheap &&
  check_fake "$prelude_dir/fake-dune.sh" \
    "trace=|argv=exec ./prog.exe -- --always-show-command-line" \
    exec --always-show-command-line ./prog.exe -- --always-show-command-line &&
  # Handles empty argv and leading -- safely under set -eu.
  check_fake "$prelude_dir/fake-dune.sh" "trace=|argv=" &&
  check_fake "$prelude_dir/fake-dune.sh" "trace=|argv=-- --display=short build @cheap" \
    -- --display=short build @cheap &&
  # Wrapper form strips after */dune <subcommand> and leaves non-dune calls intact.
  (cd "$prelude_dir" && harness_fake_dune_prelude rel-from-other-dir.sh &&
   cd / && check_fake "$prelude_dir/fake-dune.sh" "trace=$own_trace_file|argv=build @cheap" \
     build "--trace-file=$own_trace_file" @cheap) &&
  check_fake "$prelude_dir/fake-wrapper.sh" \
    "trace=$own_trace_file|argv=execution slot --wait 600 --cpu -- /tmp/fake-bin/dune build @cheap" \
    execution slot --wait 600 --cpu -- /tmp/fake-bin/dune build "--trace-file=$own_trace_file" --always-show-command-line @cheap &&
  check_fake "$prelude_dir/fake-wrapper.sh" \
    "trace=$own_trace_file|argv=execution slot -- /tmp/fake-bin/dune build --trace-file=$own_trace_file @cheap" \
    execution slot -- /tmp/fake-bin/dune build "--trace-file=$own_trace_file" "--trace-file=$own_trace_file" @cheap &&
  check_fake "$prelude_dir/fake-wrapper.sh" \
    "trace=|argv=execution slot -- /tmp/fake-bin/dune build --trace-file=$other_trace_file @cheap" \
    execution slot -- /tmp/fake-bin/dune build "--trace-file=$other_trace_file" @cheap &&
  check_fake "$prelude_dir/fake-wrapper.sh" \
    "trace=|argv=execution slot --probe" \
    execution slot --probe
) >"$prelude_dir/check.err" 2>&1 || prelude_detail=$(cat "$prelude_dir/check.err")
report "$([ -z "$prelude_detail" ]; echo $?)" \
  'fake-dune prelude recognises runner own_trace/boundary words and rejects copies or non-runner traces' \
  "$prelude_detail"

# Negative control: mutating own_trace in harness-support.sh to accept any
# --trace-file= causes the fake to falsely strip a non-runner trace at $2.
loose_support=$(mutant loose-own-trace '
  /^own_trace\(\) \{/ { in_fn = 1; print "own_trace() { case ${1:-} in --trace-file=*) return 0 ;; *) return 1 ;; esac; }"; next }
  in_fn && /^\}$/ { in_fn = 0; next }
  !in_fn { print }') || loose_support=
if [ -z "$loose_support" ] || cmp -s "$loose_support" "$SRC"; then
  report 1 'control: loose own_trace mutant builds' 'mutant did not rewrite own_trace'
else
  loose_got=$( (
    . "$loose_support"
    harness_fake_dune_prelude "$prelude_dir/loose-prelude.sh"
    "$BASH" "$prelude_dir/fake-dune.sh" build "--trace-file=$other_trace_file" @cheap
  ) 2>&1 )
  if [ "$loose_got" = "trace=$other_trace_file|argv=build @cheap" ]; then
    report 0 'control: accepting any --trace-file= in own_trace falsely strips a non-runner trace'
  else
    report 1 'control: accepting any --trace-file= in own_trace falsely strips a non-runner trace' "got: $loose_got"
  fi
fi

# harness_has / harness_lacks: exact literal word assertions on recorded argvs,
# reporting the failing argv in the message, and failing closed on invalid words.
cat >"$TMP/argv-assert.sh" <<'EOF'
#!/usr/bin/env bash
set -u
. "$SUPPORT"
harness_args "$@"
harness_scratch argv-assert
sample=$'build -j 2 --trace-file=/a/b * [x] @cheap\nruntest --only=foo\r\nexec\v--vt\f--ff'
# Passing cases
harness_has 'has first word' "$sample" 'build'
harness_has 'has middle flag' "$sample" '-j'
harness_has 'has glob literal' "$sample" '*'
harness_has 'has bracket literal' "$sample" '[x]'
harness_has 'has second-line word (CRLF)' "$sample" '--only=foo'
harness_has 'has word after VT/FF' "$sample" '--ff'
harness_lacks 'lacks absent word' "$sample" '--release'
harness_lacks 'lacks substring only (-j2 vs -j 2)' "$sample" '-j2'
harness_lacks 'lacks flag prefix only (--trace-file)' "$sample" '--trace-file'
harness_lacks 'lacks glob match (a*)' "$sample" 'a*'
harness_lacks 'lacks word in empty argv' '' 'build'
# Failing cases (must include the failing argv in detail)
harness_has 'fail has missing' 'build -j4 @cheap' '-j'
harness_has 'fail has empty argv' '' 'build'
harness_lacks 'fail lacks present' 'build -j 2 @cheap' '-j'
harness_lacks 'fail lacks present on CRLF line' $'build --release\r\n' '--release'
# Fail-closed on empty or whitespace-containing WORD in both directions
harness_has 'fail has empty word' 'build @cheap' ''
harness_has 'fail has multi-word' 'build -j 2 @cheap' '-j 2'
harness_has 'fail has vertical-tab word' 'build @cheap' $'a\vb'
harness_lacks 'fail lacks empty word' 'build @cheap' ''
harness_lacks 'fail lacks multi-word' 'build -j 2 @cheap' '-j 2'
harness_lacks 'fail lacks form-feed word' 'build @cheap' $'a\fb'
# Works inside harness_leg_run_errexit: passing stays green, mismatch abandons with argv
errexit_pass() { harness_has 'errexit has ok' 'build @cheap' '@cheap'; }
errexit_fail() { harness_lacks 'errexit lacks bad' 'build --oops @cheap' '--oops'; }
harness_leg_run_errexit 'errexit pass leg' errexit_pass
harness_leg_run_errexit 'errexit fail leg' errexit_fail
finish
EOF
argv_rc=0
SUPPORT=$SRC "$BASH" "$TMP/argv-assert.sh" >"$TMP/argv-assert.out" 2>&1 || argv_rc=$?
argv_detail=
if [ "$argv_rc" != 1 ]; then
  argv_detail="expected exit 1, got $argv_rc"
elif [ "$(grep -c '^PASS  ' "$TMP/argv-assert.out")" != 12 ]; then
  argv_detail="expected 12 PASS lines, got $(grep -c '^PASS  ' "$TMP/argv-assert.out")"
elif [ "$(grep -c '^FAIL  ' "$TMP/argv-assert.out")" != 11 ]; then
  argv_detail="expected 11 FAIL lines, got $(grep -c '^FAIL  ' "$TMP/argv-assert.out")"
elif ! grep -qxF "      expected word '-j' in argv: build -j4 @cheap" "$TMP/argv-assert.out"; then
  argv_detail='missing failing argv in harness_has detail'
elif ! grep -qxF "      expected word 'build' in argv: <empty>" "$TMP/argv-assert.out"; then
  argv_detail='missing <empty> in empty-argv harness_has detail'
elif ! grep -qxF "      unexpected word '-j' in argv: build -j 2 @cheap" "$TMP/argv-assert.out"; then
  argv_detail='missing failing argv in harness_lacks detail'
elif ! grep -qxF "FAIL  fail lacks present on CRLF line" "$TMP/argv-assert.out"; then
  argv_detail='harness_lacks missed word before CR in CRLF recording'
elif ! grep -qxF "      harness_lacks requires one non-empty word without whitespace, got '-j 2'" "$TMP/argv-assert.out"; then
  argv_detail='multi-word harness_lacks did not fail closed with diagnostic'
elif ! grep -qxF "FAIL  fail has vertical-tab word" "$TMP/argv-assert.out" ||
     ! grep -qxF "FAIL  fail lacks form-feed word" "$TMP/argv-assert.out"; then
  argv_detail='VT/FF whitespace words did not fail closed'
elif ! grep -qF "report 1 inside the body: errexit lacks bad -- unexpected word '--oops' in argv: build --oops @cheap" "$TMP/argv-assert.out"; then
  argv_detail='harness_leg_run_errexit abandonment missed failing argv'
fi
report "$([ -z "$argv_detail" ]; echo $?)" \
  'harness_has and harness_lacks match exact literal words, report failing argvs and fail closed on invalid words' \
  "$argv_detail${argv_detail:+; $(cat "$TMP/argv-assert.out")}"

# Audit standalone Bash scripts under tools/*.sh for the unset-locale startup
# guard (gh-ocannl-2484). Prints one line per offending file and returns the
# count of offending files (capped at 1); sets audit_checked to the number of
# in-scope standalone scripts that assign a locale variable.
audit_standalone_locale_guards() { # FILE...
  local out
  out=$(awk '
    function flush_file() {
      if (fname == "") return
      if (is_bash && !harness_init && has_locale) {
        checked++
        if (!guarded_ok) {
          if (!saw_guard) reason = "missing startup locale guard"
          printf "%s: %s\n", fname, reason
          bad++
        }
      }
    }
    FNR == 1 {
      flush_file()
      fname = FILENAME
      is_bash = 0; sourced_hs = 0; harness_init = 0; has_locale = 0
      guarded_ok = 0; saw_guard = 0; bad_before_guard = 0; cond_seen = 0; brace_depth = 0
      reason = "missing startup locale guard"
      line = $0; sub(/\r$/, "", line)
      if (line ~ /^#!\/(usr\/bin\/env[ \t]+bash|bin\/bash)([ \t]|$)/) is_bash = 1
      next
    }
    !is_bash { next }
    {
      raw = $0; sub(/\r$/, "", raw)
      trimmed = raw; sub(/^[ \t]+/, "", trimmed); sub(/[ \t]+$/, "", trimmed)
      if (trimmed == "" || trimmed ~ /^#/) next
      if (brace_depth == 0 && !cond_seen && !has_locale) {
        if (raw ~ /^(\.|source)[ \t]+.*test-test-run-common\.sh/) {
          harness_init = 1
        } else if (raw ~ /^(\.|source)[ \t]+.*harness-support\.sh/) {
          sourced_hs = 1
        } else if (sourced_hs && raw ~ /^harness_args([ \t]|$)/) {
          harness_init = 1
        }
      }
      is_guard = (raw ~ /^(\[ -n "\$\{LANG:-\}" \] \|\| \[ -n "\$\{LC_ALL:-\}" \] \|\| export LANG=C|export LC_ALL=C|export LANG=C)[ \t]*$/)
      if (is_guard && !saw_guard) {
        saw_guard = 1
        has_locale = 1
        if (brace_depth == 0 && !cond_seen && !bad_before_guard) {
          guarded_ok = 1
        } else if (brace_depth > 0) {
          reason = "startup locale guard sits inside an open block"
        } else if (cond_seen) {
          reason = "conditional or loop precedes startup locale guard"
        }
        next
      }
      if (trimmed ~ /(^|[^A-Za-z0-9_])(LC_ALL|LC_CTYPE|LC_COLLATE|LC_NUMERIC|LC_TIME|LC_MESSAGES|LANG)=/) {
        has_locale = 1
        if (!saw_guard && !bad_before_guard) {
          bad_before_guard = 1
          reason = "locale assignment precedes startup locale guard"
        }
      }
      if (!saw_guard || !harness_init) {
        if (trimmed ~ /^(if|elif|else|case|for|while|until|select)([ \t;(]|$)/) {
          cond_seen = 1
        }
        scan = trimmed
        sub(/^[A-Za-z_][A-Za-z0-9_]*[ \t]*\(\)/, "", scan)
        if (!saw_guard && (index(scan, "$(") > 0 || index(scan, "`") > 0 || index(scan, "(") > 0)) {
          if (!bad_before_guard) {
            bad_before_guard = 1
            reason = "subshell precedes startup locale guard"
          }
        }
        s = scan
        while (match(s, /[{}]/)) {
          ch = substr(s, RSTART, 1)
          if (ch == "{") brace_depth++
          else if (brace_depth > 0) brace_depth--
          s = substr(s, RSTART + 1)
        }
      }
    }
    END {
      flush_file()
      printf "CHECKED %d\n", checked + 0
      exit (bad > 0 ? 1 : 0)
    }
  ' "$@")
  audit_rc=$?
  audit_checked=$(printf '%s\n' "$out" | sed -n 's/^CHECKED //p' | tail -n 1)
  audit_findings=$(printf '%s\n' "$out" | grep -v '^CHECKED ' || true)
}

repo_tools_sh=()
for f in "$HERE/../tools/"*.sh; do
  [ -f "$f" ] && repo_tools_sh+=("$f")
done
audit_standalone_locale_guards "${repo_tools_sh[@]}"
if [ "$audit_rc" = 0 ] && [ "${audit_checked:-0}" -ge 8 ] && [ -z "$audit_findings" ]; then
  report 0 "every standalone tools/*.sh with locale assignments carries the startup guard ($audit_checked scripts checked)"
else
  report 1 "every standalone tools/*.sh with locale assignments carries the startup guard" \
    "rc=$audit_rc checked=${audit_checked:-0}; $audit_findings"
fi

# Positive and negative synthetic controls for the standalone locale-guard audit.
mkdir -p "$TMP/locale-audit"
cat >"$TMP/locale-audit/ok-guard.sh" <<'EOF'
#!/usr/bin/env bash
set -u
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
root=$(pwd)
f() { local LC_ALL=C; :; }
EOF
cat >"$TMP/locale-audit/ok-export.sh" <<'EOF'
#!/usr/bin/env bash
set -u
die() { echo "$*" >&2; exit 2; }
export LC_ALL=C
root=$(pwd)
EOF
cat >"$TMP/locale-audit/ok-harness.sh" <<'EOF'
#!/usr/bin/env bash
. "$HERE/harness-support.sh"
harness_args "$@"
LC_ALL=C sort /dev/null
EOF
cat >"$TMP/locale-audit/ok-common.sh" <<'EOF'
#!/usr/bin/env bash
. "$HERE/test-test-run-common.sh"
LC_ALL=C sort /dev/null
EOF
cat >"$TMP/locale-audit/ok-no-locale.sh" <<'EOF'
#!/usr/bin/env bash
set -u
echo ok
EOF
cat >"$TMP/locale-audit/ok-posix-sh.sh" <<'EOF'
#!/bin/sh
LC_ALL=C sort /dev/null
EOF
audit_standalone_locale_guards "$TMP/locale-audit"/ok-*.sh
if [ "$audit_rc" = 0 ] && [ "${audit_checked:-0}" = 2 ] && [ -z "$audit_findings" ]; then
  report 0 'locale-guard audit accepts guarded standalone scripts, harness scripts, sh scripts and locale-free scripts'
else
  report 1 'locale-guard audit accepts valid synthetic scripts' "rc=$audit_rc checked=${audit_checked:-0}; $audit_findings"
fi

cat >"$TMP/locale-audit/bad-local.sh" <<'EOF'
#!/usr/bin/env bash
set -u
f() { local LC_ALL=C; :; }
EOF
cat >"$TMP/locale-audit/bad-prefix.sh" <<'EOF'
#!/usr/bin/env bash
set -u
LC_ALL=C sort /dev/null
EOF
cat >"$TMP/locale-audit/bad-comment.sh" <<'EOF'
#!/usr/bin/env bash
set -u
# [ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
LC_ALL=C awk '{print}'
EOF
cat >"$TMP/locale-audit/bad-after-subshell.sh" <<'EOF'
#!/usr/bin/env bash
set -u
root=$(pwd)
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
LC_ALL=C sort /dev/null
EOF
cat >"$TMP/locale-audit/bad-in-func.sh" <<'EOF'
#!/usr/bin/env bash
set -u
init() {
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
}
LC_ALL=C sort /dev/null
EOF
cat >"$TMP/locale-audit/bad-before-guard.sh" <<'EOF'
#!/usr/bin/env bash
set -u
LC_ALL=C true
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
EOF
cat >"$TMP/locale-audit/bad-in-if.sh" <<'EOF'
#!/usr/bin/env bash
set -u
if false; then
export LANG=C
fi
f() { local LC_ALL=C; :; }
EOF
cat >"$TMP/locale-audit/bad-harness-no-init.sh" <<'EOF'
#!/usr/bin/env bash
. "$HERE/harness-support.sh"
LC_ALL=C sort /dev/null
EOF
cat >"$TMP/locale-audit/bad-harness-after-locale.sh" <<'EOF'
#!/usr/bin/env bash
. "$HERE/harness-support.sh"
LC_ALL=C true
harness_args "$@"
EOF
bad_ok=1
bad_detail=
for bad_f in "$TMP/locale-audit"/bad-*.sh; do
  audit_standalone_locale_guards "$bad_f"
  if [ "$audit_rc" != 1 ] || [ -z "$audit_findings" ]; then
    bad_ok=0
    bad_detail="$bad_detail $(basename "$bad_f")(rc=$audit_rc)"
  fi
done
if [ "$bad_ok" = 1 ]; then
  report 0 'negative controls: locale-guard audit refuses unguarded, commented, late-subshell, block-nested, conditional, pre-assigned and uninitialized-harness scripts'
else
  report 1 'negative controls: locale-guard audit refuses unguarded scripts' "accepted:$bad_detail"
fi
finish
