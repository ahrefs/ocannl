#!/usr/bin/env bash
# Opposing controls for fmt-check.sh: clean output, a soft odoc warning, and a
# formatter failure must remain three different outcomes, each ending in a
# verdict line. With opam, dune and ocamlformat available, a real project
# leg checks the default command after `dune fmt` already ran: the cached
# `@fmt` action must not hide the warning (gh-ocannl-1155). A fake
# fleet-worker.sh drives the default command's run-time slot (gh-ocannl-1519),
# and an option is refused with the usage rather than run as the command.
# Usage: tools/test-fmt-check.sh [--keep|--list-legs|--only REGEX]

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/fmt-check.sh"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
harness_require perl
harness_scratch fmt-check
fixture_dir=$TMP
unset DUNE_BUILD_DIR
# No leg reaches this host's fleet: the default command's slot (gh-ocannl-1519) is driven by
# the fake fleet-worker.sh below, and every other leg runs with the fleet turned off.
export OCANNL_TOOL_FLEET_WORKER=none

fixture="$fixture_dir/formatter"
cat >"$fixture" <<'EOF'
#!/usr/bin/env bash
case "$1" in
  clean)
    echo "Formatting is clean"
    ;;
  warning)
    echo "Warning: Invalid documentation comment:" >&2
    echo 'File "fixture.ml", line 1, characters 0-0:' >&2
    echo "End of text is not allowed in '[...]' (code)." >&2
    ;;
  failure)
    echo "Warning: Invalid documentation comment:" >&2
    echo "Formatter diff" >&2
    exit 7
    ;;
  credentials)
    # gh-ocannl-1280: the formatter command runs without the caller's credentials, and with
    # its plain variables.
    [ -z "${GH_TOKEN+x}${FOO_API_KEY+x}" ] || { echo "credentials reached the formatter" >&2; exit 3; }
    [ "${FMT_CHECK_PLAIN:-}" = kept ] || { echo "the plain variable did not reach it" >&2; exit 4; }
    echo "Formatting is clean"
    ;;
  *)
    exit 2
    ;;
esac
EOF
chmod +x "$fixture"


check() {
  local want=$1 label=$2 output got=0 verdict last
  shift 2
  # Capture the subject status without changing the caller's errexit state.
  output=$("$subject" "$fixture" "$@" 2>&1) || got=$?
  if [ "$got" -ne "$want" ]; then
    echo "FAIL: $label exited $got, expected $want" >&2
    printf '%s\n' "$output" >&2
    report 1 "$label exits $want"
  else
    report 0 "$label exits $want"
  fi
  case $want in 0) verdict="fmt-check: PASSED" ;; *) verdict="fmt-check: FAILED (exit $want)" ;; esac
  last=$(printf '%s\n' "$output" | sed -n '$p')
  case $last in
    "$verdict"*) report 0 "$label ends with its verdict" ;;
    *) report 1 "$label ends with its verdict" "last line: $last" ;;
  esac
}

# Not a function: it sets and clears this shell's own errexit.
if harness_leg 'formatter outcomes'; then
  for errexit in off on; do
    for outcome in clean warning failure; do
      case $errexit in off) set +e ;; on) set -e ;; esac
      case $outcome in clean) want=0 ;; warning) want=1 ;; failure) want=7 ;; esac
      before=$-
      check "$want" "$outcome formatter output (errexit $errexit)" "$outcome"
      if [ "$-" = "$before" ]; then
        report 0 "$outcome preserves errexit $errexit"
      else
        report 1 "$outcome preserves errexit $errexit"
      fi
    done
  done
  set +e
fi

# What the mutated copies of the subject, several legs' controls, source beside themselves.
cp "$script_dir/credential-env.sh" "$fixture_dir/credential-env.sh"
cp "$script_dir/fleet-worker-candidates.sh" "$fixture_dir/fleet-worker-candidates.sh"

# Credentials never reach the formatter command (gh-ocannl-1280): a fake GH_TOKEN and FOO_API_KEY
# are exported beside a plain variable. The negative control is a copy with the scrub cut out,
# which must hand the command both.
export GH_TOKEN=fixture-not-a-token FOO_API_KEY=fixture-not-a-key FMT_CHECK_PLAIN=kept
leg_credentials() {
  check 0 "a formatter run with credentials exported, which must not see them," credentials
  awk '/^eval "\$\(credential_env_scrub_text\)" \|\| \{$/ { skip = 1 } skip { if ($0 == "}") skip = 0; next } { print }' \
    "$subject" >"$fixture_dir/fmt-check.sh"
  chmod +x "$fixture_dir/fmt-check.sh"
  got=0
  if cmp -s "$subject" "$fixture_dir/fmt-check.sh"; then
    report 1 "negative control: fmt-check without the scrub hands the formatter both credentials" \
      "the scrub could not be cut out of $subject"
  else
    "$fixture_dir/fmt-check.sh" "$fixture" credentials >"$fixture_dir/no-scrub.log" 2>&1 || got=$?
    if [ "$got" -eq 3 ]; then
      report 0 "negative control: fmt-check without the scrub hands the formatter both credentials"
    else
      report 1 "negative control: fmt-check without the scrub hands the formatter both credentials" \
        "exited $got; see $fixture_dir/no-scrub.log"
    fi
  fi
}
harness_leg_run 'credentials' leg_credentials
# The default command scrubs again inside `opam exec`, whose switch updates could set one: a fake
# opam that sets both before running its command, and a fake dune that refuses them. The negative
# control is a copy whose default command is the bare `opam exec -- dune ...` it replaced.
fake_switch="$fixture_dir/fake-switch"
mkdir -p "$fake_switch"
cat >"$fake_switch/opam" <<'EOF'
#!/usr/bin/env bash
[ "${1:-}" = exec ] && [ "${2:-}" = -- ] || exit 9
shift 2
export GH_TOKEN=fixture-switch-token FOO_API_KEY=fixture-switch-key
exec "$@"
EOF
# The default command's three dune builds -- formatter, arrayjit odoc (gh-ocannl-2703),
# and repository scans (gh-ocannl-1321) -- each recorded in FAKE_DUNE_LOG (with `@slot`
# when it ran inside the fake fleet slot below); FAKE_FMT_EXIT, FAKE_ODOC_BUILD_EXIT and
# FAKE_SCANS_EXIT make any one fail, and FAKE_DUNE_KILL_CHECK kills the fmt-check that
# started it, which is dune's parent.
fake_repo="$fixture_dir/fake-repo"
mkdir -p "$fake_repo/_build/default/arrayjit/lib/.demo.objs/byte" \
  "$fake_repo/_build/default/test/support/.support_demo.objs/byte" "$fake_repo/test/support" \
  "$fake_repo/_build/default/context/.context.objs/byte" \
  "$fake_repo/_build/default/_doc/_odocls/arrayjit" "$fake_repo/_build/default/_doc/_odocls/neural_nets_lib" \
  "$fake_switch/lib/ocaml" "$fake_switch/lib/base"
printf '(library\n (name support_demo)\n (public_name arrayjit.support_demo))\n' >"$fake_repo/test/support/dune"
: >"$fake_repo/_build/default/arrayjit/lib/.demo.objs/byte/demo.odoc"
: >"$fake_repo/_build/default/_doc/_odocls/arrayjit/demo.odocl"
: >"$fake_repo/_build/default/context/.context.objs/byte/context_demo.odoc"
: >"$fake_repo/_build/default/_doc/_odocls/neural_nets_lib/context_demo.odocl"
: >"$fake_repo/_build/default/test/support/.support_demo.objs/byte/support_demo.odoc"
: >"$fake_repo/_build/default/_doc/_odocls/arrayjit/support_demo.odocl"
: >"$fake_switch/lib/ocaml/stdlib.cmi"
: >"$fake_switch/lib/ocaml/stdlib__Bigarray.cmi"
: >"$fake_switch/lib/base/base.cmi"
cat >"$fake_switch/ocamlc" <<EOF
#!/usr/bin/env bash
[ "\${1:-}" = -where ] || exit 9
echo "$fake_switch/lib/ocaml"
EOF
cat >"$fake_switch/odoc" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  --version) echo "3.2.1-fake" ;;
  errors)
    case "${FAKE_ODOC_ERRORS_MODE:-clean}" in
      clean) ;;
      stdlib)
        case "$2" in
          *.odocl)
            echo 'File "arrayjit/lib/demo.mli", line 1, characters 4-28:'
            echo 'Failed to resolve reference unresolvedroot(Stdlib).Gc.full_major Couldn'\''t find "Stdlib"'
            echo 'File "arrayjit/lib/demo.mli", line 2, characters 4-20:'
            echo 'Failed to resolve reference unresolvedroot(Base).List.map Couldn'\''t find "Base"'
            ;;
        esac
        ;;
      unresolved)
        case "$2" in
          *.odocl)
            echo 'File "arrayjit/lib/demo.mli", line 1, characters 4-11:'
            echo 'Failed to resolve reference unresolvedroot(X).y Couldn'\''t find "X"'
            ;;
        esac
        ;;
      fail)
        echo "odoc: internal fixture error" >&2
        exit 123
        ;;
    esac
    ;;
  *) exit 9 ;;
esac
EOF
cat >"$fake_switch/dune" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  "build @fmt --force") step=fmt status=${FAKE_FMT_EXIT:-0} ;;
  "build -p arrayjit,neural_nets_lib @doc") step=odoc status=${FAKE_ODOC_BUILD_EXIT:-0} ;;
  "describe external-lib-deps -p arrayjit,neural_nets_lib")
    [ -z "${GH_TOKEN+x}${FOO_API_KEY+x}" ] || { echo "credentials reached dune" >&2; exit 3; }
    cat <<'SEXP'
(default
 ((library
   ((names (arrayjit.demo))
    (extensions ())
    (package (arrayjit))
    (source_dir arrayjit/lib)
    (external_deps ((base required)))
    (internal_deps ())))))
SEXP
    exit 0
    ;;
  "build @test/operations/scans") step=scans status=${FAKE_SCANS_EXIT:-0} ;;
  *) echo "unexpected dune argv: $*" >&2; exit 5 ;;
esac
[ -z "${GH_TOKEN+x}${FOO_API_KEY+x}" ] || { echo "credentials reached dune" >&2; exit 3; }
[ "${FMT_CHECK_PLAIN:-}" = kept ] || { echo "the plain variable did not reach dune" >&2; exit 4; }
[ -z "${FAKE_DUNE_LOG:-}" ] || echo "$step${FAKE_SLOT_HELD:+@slot}" >>"$FAKE_DUNE_LOG"
case ${FAKE_DUNE_KILL_CHECK:-} in
  '') ;;
  1) kill -KILL "$PPID" ;;
  *) kill "-$FAKE_DUNE_KILL_CHECK" "$PPID" ;;
esac
exit "$status"
EOF
chmod +x "$fake_switch/opam" "$fake_switch/dune" "$fake_switch/odoc" "$fake_switch/ocamlc"
# A second fake switch without odoc, to test the named refusal when odoc is absent.
fake_switch_no_odoc="$fixture_dir/fake-switch-no-odoc"
mkdir -p "$fake_switch_no_odoc"
cp "$fake_switch/opam" "$fake_switch/dune" "$fake_switch/ocamlc" "$fake_switch_no_odoc/"
leg_switch_credentials() {
  awk '/^  scrubbed_command=\(opam exec -- sh -c / { print "  scrubbed_command=(opam exec -- \"$@\")"; getline; next } { print }' \
    "$subject" >"$fixture_dir/fmt-check-bare.sh"
  chmod +x "$fixture_dir/fmt-check-bare.sh"
  got=0
  (cd "$fake_repo" && OCANNL_TOOL_FMT_CHECK_SCANS=1 FMT_CHECK_PLAIN=kept PATH="$fake_switch:$PATH" "$subject") \
    >"$fixture_dir/switch.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ]; then
    report 0 "the default command's dune runs without credentials the opam switch sets"
  else
    report 1 "the default command's dune runs without credentials the opam switch sets" \
      "exited $got; see $fixture_dir/switch.log"
  fi
  got=0
  if cmp -s "$subject" "$fixture_dir/fmt-check-bare.sh"; then
    report 1 "negative control: a bare opam exec hands dune the switch's credentials" \
      "the default command could not be replaced in $subject"
  else
    (cd "$fake_repo" && OCANNL_TOOL_FMT_CHECK_SCANS=1 FMT_CHECK_PLAIN=kept PATH="$fake_switch:$PATH" \
      "$fixture_dir/fmt-check-bare.sh") >"$fixture_dir/switch-bare.log" 2>&1 || got=$?
    if [ "$got" -eq 3 ]; then
      report 0 "negative control: a bare opam exec hands dune the switch's credentials"
    else
      report 1 "negative control: a bare opam exec hands dune the switch's credentials" \
        "exited $got; see $fixture_dir/switch-bare.log"
    fi
  fi
}
harness_leg_run 'credentials the switch sets' leg_switch_credentials

# The arrayjit odoc gate (gh-ocannl-2703) and repository scans (gh-ocannl-1321) are the default
# command's second and third steps: built after a clean formatter run, either failure is the
# verdict, OCANNL_TOOL_FMT_CHECK_ODOC=0 / OCANNL_TOOL_FMT_CHECK_SCANS=0 skip their step and say
# so, any other value is refused, missing odoc refuses loudly (never silently skips), a formatter
# failure stops before both, and a command given as arguments runs alone. FAKE_DUNE_LOG records
# which builds ran, in order.
scans_leg() { # LABEL WANT_RC WANT_STEPS VERDICT_PREFIX [env ARG...] -- runs the default command
  local label=$1 want=$2 steps=$3 prefix=$4 got=0 ran last
  shift 4
  : >"$fixture_dir/dune-steps.log"
  # The caller's words first: `env` reads its `-u` options only before the first assignment.
  (cd "$fake_repo" && env "$@" FMT_CHECK_PLAIN=kept PATH="$fake_switch:$PATH" \
    FAKE_DUNE_LOG="$fixture_dir/dune-steps.log" "$subject") >"$fixture_dir/scans-leg.log" 2>&1 \
    || got=$?
  ran=$(tr '\n' ' ' <"$fixture_dir/dune-steps.log")
  last=$(sed -n '$p' "$fixture_dir/scans-leg.log")
  if [ "$got" -eq "$want" ] && [ "$ran" = "$steps" ]; then
    case $last in
      "$prefix"*) report 0 "$label" ;;
      *) report 1 "$label" "last line: $last" ;;
    esac
  else
    report 1 "$label" \
      "exited $got (want $want), dune ran [$ran] (want [$steps]); see $fixture_dir/scans-leg.log"
  fi
}
leg_steps() {
  scans_leg "the default command builds odoc and the scans after the formatter, and passes" \
    0 "fmt odoc scans " "fmt-check: PASSED" OCANNL_TOOL_FMT_CHECK_SCANS=1
  if grep -Eq '^fmt-check: the repository scans took [0-9]+ s$' "$fixture_dir/scans-leg.log"; then
    report 0 "the scans step reports its cost"
  else
    report 1 "the scans step reports its cost" "see $fixture_dir/scans-leg.log"
  fi
  if grep -Eq '^fmt-check: the arrayjit odoc check took [0-9]+ s$' "$fixture_dir/scans-leg.log"; then
    report 0 "the odoc step reports its cost"
  else
    report 1 "the odoc step reports its cost" "see $fixture_dir/scans-leg.log"
  fi
  scans_leg "unset, the odoc and scans settings default to running both" \
    0 "fmt odoc scans " "fmt-check: PASSED" -u OCANNL_TOOL_FMT_CHECK_SCANS -u OCANNL_TOOL_FMT_CHECK_ODOC
  scans_leg "a scan failure is the verdict" \
    1 "fmt odoc scans " "fmt-check: FAILED (exit 1): the repository scans failed" \
    OCANNL_TOOL_FMT_CHECK_SCANS=1 FAKE_SCANS_EXIT=1
  scans_leg "OCANNL_TOOL_FMT_CHECK_SCANS=0 skips the scans while still running odoc" \
    0 "fmt odoc " "fmt-check: PASSED (repository scans skipped" \
    OCANNL_TOOL_FMT_CHECK_SCANS=0 FAKE_SCANS_EXIT=1
  scans_leg "OCANNL_TOOL_FMT_CHECK_ODOC=0 skips odoc and says so" \
    0 "fmt scans " "fmt-check: PASSED (arrayjit odoc check skipped: OCANNL_TOOL_FMT_CHECK_ODOC=0)" \
    OCANNL_TOOL_FMT_CHECK_ODOC=0 FAKE_ODOC_BUILD_EXIT=1
  scans_leg "both OCANNL_TOOL_FMT_CHECK_ODOC=0 and OCANNL_TOOL_FMT_CHECK_SCANS=0 skip both and say so" \
    0 "fmt " "fmt-check: PASSED (arrayjit odoc check skipped: OCANNL_TOOL_FMT_CHECK_ODOC=0; repository scans skipped: OCANNL_TOOL_FMT_CHECK_SCANS=0)" \
    OCANNL_TOOL_FMT_CHECK_ODOC=0 OCANNL_TOOL_FMT_CHECK_SCANS=0
  scans_leg "any other scans setting is refused before dune runs" \
    2 "" "fmt-check: FAILED (exit 2): OCANNL_TOOL_FMT_CHECK_SCANS is 0" OCANNL_TOOL_FMT_CHECK_SCANS=yes
  scans_leg "any other odoc setting is refused before dune runs" \
    2 "" "fmt-check: FAILED (exit 2): OCANNL_TOOL_FMT_CHECK_ODOC is 0" OCANNL_TOOL_FMT_CHECK_ODOC=yes
  scans_leg "a formatter failure stops before odoc and the scans" \
    7 "fmt " "fmt-check: FAILED (exit 7): the formatter command failed" \
    OCANNL_TOOL_FMT_CHECK_SCANS=1 FAKE_FMT_EXIT=7
}
harness_leg_run 'default command steps' leg_steps
leg_fake_odoc() {
  scans_leg "fake odoc: stdlib and external targets pass" \
    0 "fmt odoc " "fmt-check: PASSED (repository scans skipped" \
    OCANNL_TOOL_FMT_CHECK_SCANS=0 FAKE_ODOC_ERRORS_MODE=stdlib
  scans_leg "fake odoc: an unresolved intra-package target fails before scans" \
    1 "fmt odoc " "fmt-check: FAILED (exit 1): unresolved or ambiguous odoc references in arrayjit/lib" \
    OCANNL_TOOL_FMT_CHECK_SCANS=1 FAKE_ODOC_ERRORS_MODE=unresolved
  scans_leg "fake odoc: odoc errors non-zero exit fails with its status" \
    123 "fmt odoc " "fmt-check: FAILED (exit 123): odoc errors failed" \
    OCANNL_TOOL_FMT_CHECK_SCANS=0 FAKE_ODOC_ERRORS_MODE=fail
  mv "$fake_repo/_build/default/test/support/.support_demo.objs" "$fixture_dir/support_demo.objs"
  scans_leg "fake odoc: missing public support objects fail before scans" \
    2 "fmt odoc " "fmt-check: FAILED (exit 2): no .odoc artifacts found under _build/default/test/support/.support_demo.objs/byte" \
    OCANNL_TOOL_FMT_CHECK_SCANS=1
  mv "$fixture_dir/support_demo.objs" "$fake_repo/_build/default/test/support/.support_demo.objs"
  mv "$fake_repo/_build/default/arrayjit/lib/.demo.objs/byte/demo.odoc" "$fixture_dir/demo.odoc"
  scans_leg "fake odoc: public support objects cannot cover missing core objects" \
    2 "fmt odoc " "fmt-check: FAILED (exit 2): no .odoc artifacts found under _build/default/arrayjit/lib/" \
    OCANNL_TOOL_FMT_CHECK_SCANS=1
  mv "$fixture_dir/demo.odoc" "$fake_repo/_build/default/arrayjit/lib/.demo.objs/byte/demo.odoc"
  mv "$fake_repo/_build/default/context/.context.objs" "$fixture_dir/context.objs"
  scans_leg "fake odoc: missing context objects fail before scans" \
    2 "fmt odoc " "fmt-check: FAILED (exit 2): no .odoc artifacts found under _build/default/context/.context.objs/byte" \
    OCANNL_TOOL_FMT_CHECK_SCANS=1
  mv "$fixture_dir/context.objs" "$fake_repo/_build/default/context/.context.objs"
}
harness_leg_run 'fake odoc' leg_fake_odoc

leg_no_odoc() {
  # Missing odoc in the switch must refuse with a named message, never silently pass.
  # Build a minimal utility bin dir excluding any system-installed `odoc` (e.g. /usr/bin/odoc).
  no_odoc_bin="$fixture_dir/no-odoc-bin"
  mkdir -p "$no_odoc_bin"
  for util in sh bash awk grep cat sed tr mktemp rm dirname basename find env; do
    util_path=$(command -v "$util" 2>/dev/null || true)
    [ -n "$util_path" ] && ln -s "$util_path" "$no_odoc_bin/$util"
  done
  got=0
  : >"$fixture_dir/dune-steps.log"
  (cd "$fake_repo" && env OCANNL_TOOL_FMT_CHECK_SCANS=0 FMT_CHECK_PLAIN=kept \
    PATH="$fake_switch_no_odoc:$no_odoc_bin" \
    FAKE_DUNE_LOG="$fixture_dir/dune-steps.log" "$subject") >"$fixture_dir/no-odoc.log" 2>&1 || got=$?
  last=$(sed -n '$p' "$fixture_dir/no-odoc.log")
  if [ "$got" -eq 2 ] \
     && [ "$(tr '\n' ' ' <"$fixture_dir/dune-steps.log")" = "fmt " ] \
     && case $last in "fmt-check: FAILED (exit 2): odoc is not installed in the opam switch"*) true ;; *) false ;; esac; then
    report 0 "missing odoc refuses with a named message instead of silently passing"
  else
    report 1 "missing odoc refuses with a named message instead of silently passing" \
      "exited $got, last line: $last; see $fixture_dir/no-odoc.log"
  fi
}
harness_leg_run 'no odoc in the switch' leg_no_odoc

leg_explicit() {
  got=0
  : >"$fixture_dir/dune-steps.log"
  env OCANNL_TOOL_FMT_CHECK_SCANS=1 FMT_CHECK_PLAIN=kept PATH="$fake_switch:$PATH" \
    FAKE_DUNE_LOG="$fixture_dir/dune-steps.log" "$subject" dune build @fmt --force \
    >"$fixture_dir/explicit.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ] && [ "$(tr '\n' ' ' <"$fixture_dir/dune-steps.log")" = "fmt " ]; then
    report 0 "a command given as arguments runs alone, without odoc or the scans"
  else
    report 1 "a command given as arguments runs alone, without odoc or the scans" \
      "exited $got; see $fixture_dir/explicit.log"
  fi
}
harness_leg_run 'explicit command' leg_explicit

# The fleet's run-time correctness slot (gh-ocannl-1519): on a box whose fleet-worker.sh answers
# the probe, the default command runs both builds inside one `execution slot --cpu`, as
# tools/test-run.sh runs its batches; a refused slot is SLOT REFUSED (exit 75) with nothing run, a
# check the slot ran keeps its own verdict, and a command given as arguments, or a fleet-worker.sh
# that does not answer the probe, takes none. The fake records its calls in FAKE_FW_CALLS and, in
# the slot, marks the command's environment (FAKE_SLOT_HELD) for the fake dune to record.
fake_fw="$fixture_dir/fake-fleet-worker.sh"
cat >"$fake_fw" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$FAKE_FW_CALLS"
if [ "$1 $2 $3" = "execution slot --probe" ]; then
  [ "${FAKE_FW_MODE:-}" = noprobe ] && { echo "fleet-worker.sh: execution slot [--wait <seconds>] ..." >&2; exit 2; }
  echo "EXECUTION SLOT PROBE fakebox 4 2"
  exit 0
fi
shift 2
while [ "$1" != -- ]; do shift; done
shift
case ${FAKE_FW_MODE:-} in
  refuse) echo "EXECUTION SLOT REFUSED fakebox: all 4 slots busy after 0s"; exit 1 ;;
  unreachable) echo "EXECUTION SLOT UNREACHABLE anchor: registry unread, no slot taken"; exit 4 ;;
  # The check runs, and then the wrapper's own supervision fails.
  wrapfail) FAKE_SLOT_HELD=1 "$@"; exit 9 ;;
  # Simulate an inner tool whose EXIT trap writes 0 before dying on an untrapped signal (gh-ocannl-2450).
  exit-trap-TERM | exit-trap-HUP)
    sig=${FAKE_FW_MODE#exit-trap-}
    exec perl -e '$SIG{TERM} = "DEFAULT"; $SIG{HUP} = "DEFAULT"; exec @ARGV or exit 127;' \
      "${BASH:-bash}" -c '
        slot_record=$OCANNL_TOOL_FMT_CHECK_IN_SLOT
        : >"$slot_record"
        trap "" HUP INT TERM
        trap - HUP INT TERM
        trap '\''status=$?; echo "$status" >"$slot_record"'\'' EXIT
        true
        kill "-$1" "$$"
      ' _ "$sig" ;;
esac
echo "EXECUTION SLOT fakebox: slot 1 of 4 held for: $*" >&2
FAKE_SLOT_HELD=1 exec perl -e '$SIG{TERM} = "DEFAULT"; $SIG{HUP} = "DEFAULT"; exec @ARGV or exit 127;' "$@"
EOF
chmod +x "$fake_fw"
slot_leg() { # LABEL WANT_RC WANT_STEPS WANT_SLOT VERDICT_PREFIX [env ARG...] [-- SUBJECT_ARG...]
  # WANT_SLOT: the slot call's words before `--`, `-` for a probe and no slot call, or `none`
  # for no fleet-worker.sh call at all.
  local label=$1 want=$2 steps=$3 want_slot=$4 prefix=$5 got=0 ran last calls slot_call env_args=()
  shift 5
  while [ "$#" -gt 0 ] && [ "$1" != -- ]; do env_args+=("$1"); shift; done
  [ "$#" -eq 0 ] || shift
  : >"$fixture_dir/dune-steps.log"
  : >"$fixture_dir/fw-calls.log"
  (cd "$fake_repo" && env OCANNL_TOOL_FMT_CHECK_SCANS=1 ${env_args[@]+"${env_args[@]}"} FMT_CHECK_PLAIN=kept PATH="$fake_switch:$PATH" \
    OCANNL_TOOL_FLEET_WORKER="$fake_fw" FAKE_FW_CALLS="$fixture_dir/fw-calls.log" \
    FAKE_DUNE_LOG="$fixture_dir/dune-steps.log" "$subject" "$@") >"$fixture_dir/slot-leg.log" 2>&1 \
    || got=$?
  ran=$(tr '\n' ' ' <"$fixture_dir/dune-steps.log")
  last=$(sed -n '$p' "$fixture_dir/slot-leg.log")
  calls=$(tr '\n' '|' <"$fixture_dir/fw-calls.log")
  slot_call=$(grep -v -- '--probe' "$fixture_dir/fw-calls.log" | sed 's/ -- .*//')
  case $want_slot in
    none) [ -z "$calls" ] || { report 1 "$label" "fleet-worker.sh was called: $calls"; return; } ;;
    -) [ "$calls" = "execution slot --probe|" ] ||
         { report 1 "$label" "want only the probe, got: $calls"; return; } ;;
    *) [ "$slot_call" = "$want_slot" ] ||
         { report 1 "$label" "slot call [$slot_call], want [$want_slot]; calls: $calls"; return; } ;;
  esac
  if [ "$got" -eq "$want" ] && [ "$ran" = "$steps" ]; then
    case $last in
      "$prefix"*) report 0 "$label" ;;
      *) report 1 "$label" "last line: $last" ;;
    esac
  else
    report 1 "$label" \
      "exited $got (want $want), dune ran [$ran] (want [$steps]); see $fixture_dir/slot-leg.log"
  fi
}
leg_slot() {
  slot_leg "on a fleet box the default command runs all three builds in one --cpu slot, and passes" \
    0 "fmt@slot odoc@slot scans@slot " "execution slot --wait 600 --cpu" "fmt-check: PASSED"
  if grep -Fq "fmt-check: taking one of fakebox's 4 fleet correctness slots" "$fixture_dir/slot-leg.log"; then
    report 0 "the slot is announced before it is waited for"
  else
    report 1 "the slot is announced before it is waited for" "see $fixture_dir/slot-leg.log"
  fi
  slot_leg "OCANNL_TOOL_SLOT_WAIT bounds the slot's wait" \
    0 "fmt@slot odoc@slot scans@slot " "execution slot --wait 7 --cpu" "fmt-check: PASSED" OCANNL_TOOL_SLOT_WAIT=7
  slot_leg "with the scans skipped, the formatter and odoc builds still run in the slot" \
    0 "fmt@slot odoc@slot " "execution slot --wait 600 --cpu" "fmt-check: PASSED (repository scans skipped" \
    OCANNL_TOOL_FMT_CHECK_SCANS=0
  slot_leg "a scan failure in the slot keeps its own verdict and status" \
    1 "fmt@slot odoc@slot scans@slot " "execution slot --wait 600 --cpu" \
    "fmt-check: FAILED (exit 1): the repository scans failed" FAKE_SCANS_EXIT=1
  slot_leg "a refused slot is SLOT REFUSED (exit 75), and nothing ran" \
    75 "" "execution slot --wait 600 --cpu" "fmt-check: FAILED (exit 75): SLOT REFUSED" FAKE_FW_MODE=refuse
  slot_leg "an unreachable registry is SLOT REFUSED (exit 75), and nothing ran" \
    75 "" "execution slot --wait 600 --cpu" "fmt-check: FAILED (exit 75): SLOT REFUSED" \
    FAKE_FW_MODE=unreachable
  slot_leg "a check killed in the slot still ends in a verdict" \
    137 "fmt@slot " "execution slot --wait 600 --cpu" \
    "fmt-check: FAILED (exit 137): the check under the fleet slot ended without a status" \
    FAKE_DUNE_KILL_CHECK=1
  slot_leg "a check killed by TERM in the slot still ends in a verdict" \
    143 "fmt@slot " "execution slot --wait 600 --cpu" \
    "fmt-check: FAILED (exit 143): the check under the fleet slot ended without a status" \
    FAKE_DUNE_KILL_CHECK=TERM
  slot_leg "a check killed by HUP in the slot still ends in a verdict" \
    129 "fmt@slot " "execution slot --wait 600 --cpu" \
    "fmt-check: FAILED (exit 129): the check under the fleet slot ended without a status" \
    FAKE_DUNE_KILL_CHECK=HUP
  slot_leg "an inner EXIT trap writing 0 on untrapped TERM does not produce a false green" \
    143 "" "execution slot --wait 600 --cpu" \
    "fmt-check: FAILED (exit 143): the check under the fleet slot died on signal 15 (recorded 0 ignored)" \
    FAKE_FW_MODE=exit-trap-TERM
  slot_leg "an inner EXIT trap writing 0 on untrapped HUP does not produce a false green" \
    129 "" "execution slot --wait 600 --cpu" \
    "fmt-check: FAILED (exit 129): the check under the fleet slot died on signal 1 (recorded 0 ignored)" \
    FAKE_FW_MODE=exit-trap-HUP
  slot_leg "the check's recorded status wins over the wrapper's own failure after it" \
    0 "fmt@slot odoc@slot scans@slot " "execution slot --wait 600 --cpu" "fmt-check: PASSED" FAKE_FW_MODE=wrapfail
  slot_leg "a fleet-worker.sh that does not answer the probe runs the builds directly" \
    0 "fmt odoc scans " - "fmt-check: PASSED" FAKE_FW_MODE=noprobe
  slot_leg "a command given as arguments takes no slot" \
    0 "fmt " none "fmt-check: PASSED" -- dune build @fmt --force
}
harness_leg_run 'fleet slot' leg_slot

leg_cdpath() {
  # Invoked by its relative path under an exported CDPATH that resolves the script's directory,
  # whose `cd` then prints that directory: the path the slot reruns must still be the script alone.
  got=0
  : >"$fixture_dir/dune-steps.log"
  : >"$fixture_dir/fw-calls.log"
  (cd "$script_dir/.." && env OCANNL_TOOL_FMT_CHECK_SCANS=1 OCANNL_TOOL_FMT_CHECK_ODOC=0 CDPATH="$script_dir/.." FMT_CHECK_PLAIN=kept \
    PATH="$fake_switch:$PATH" OCANNL_TOOL_FLEET_WORKER="$fake_fw" FAKE_FW_CALLS="$fixture_dir/fw-calls.log" \
    FAKE_DUNE_LOG="$fixture_dir/dune-steps.log" "${BASH:-bash}" "tools/$(basename "$subject")") \
    >"$fixture_dir/cdpath.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ] && [ "$(tr '\n' ' ' <"$fixture_dir/dune-steps.log")" = "fmt@slot scans@slot " ]; then
    report 0 "a relative invocation under an exported CDPATH reruns the script in the slot"
  else
    report 1 "a relative invocation under an exported CDPATH reruns the script in the slot" \
      "exited $got; see $fixture_dir/cdpath.log"
  fi
}
harness_leg_run 'relative invocation under CDPATH' leg_cdpath

leg_option() {
  # The script takes no options: `-j 4` used to run `-j` as the formatter command (exit 127).
  slot_leg "an option is refused with the usage, before any probe or build" \
    2 "" none "fmt-check: FAILED (exit 2): '-j' is not an option" -- -j 4
  if grep -Fq "usage: tools/fmt-check.sh" "$fixture_dir/slot-leg.log"; then
    report 0 "the refusal prints the usage"
  else
    report 1 "the refusal prints the usage" "see $fixture_dir/slot-leg.log"
  fi
}
harness_leg_run 'option refused' leg_option

# The legs over real projects need a switch with dune and ocamlformat. A
# fixture lives outside the repository, so name the switch the repository
# resolves: setup-ocaml's is a local one, which `opam exec` finds only from
# inside the checkout (outside it, opam exits 50).
switch=
need_switch() { # skips the leg and returns 1 where there is none
  [ -z "$switch" ] || return 0
  switch=$(cd "$script_dir/.." && opam switch show 2>/dev/null) || switch=
  if [ -z "$switch" ] \
     || ! OPAMSWITCH=$switch opam exec -- dune --version >/dev/null 2>&1 \
     || ! OPAMSWITCH=$switch opam exec -- ocamlformat --version >/dev/null 2>&1; then
    switch=
    skip "the legs after dune fmt" "no opam switch with dune and ocamlformat"
    return 1
  fi
  export OPAMSWITCH="$switch" DUNE_CACHE=disabled
}
# A real project whose only fault is an invalid doc comment in otherwise
# formatted code: `dune fmt` prints the warning once, promotes nothing, and
# leaves the file's ocamlformat action up to date.
leg_after_dune_fmt() {
  need_switch || return
  project="$fixture_dir/project"
  mkdir -p "$project"
  printf '(lang dune 3.20)\n' >"$project/dune-project"
  printf '(library\n (name broken))\n' >"$project/dune"
  # The repository's options without its version pin: this leg is about the
  # cache, so a drifted local ocamlformat must not turn into its failure.
  grep -v '^version' "$script_dir/../.ocamlformat" >"$project/.ocamlformat"
  printf '(** Unclosed code span: [x *)\nlet x = 1\n' >"$project/broken.ml"
  # Its status is not the point (a promotion would make it 1); its output is.
  (cd "$project" && harness_dune_colour opam exec -- dune fmt) >"$fixture_dir/dune-fmt.log" 2>&1 || true
  if harness_plain "$fixture_dir/dune-fmt.log" | grep -Fq "Warning: Invalid documentation comment:"; then
    report 0 "fixture: forced-colour dune fmt reports the invalid doc comment"
  else
    report 1 "fixture: forced-colour dune fmt reports the invalid doc comment" "see $fixture_dir/dune-fmt.log"
  fi
  # Negative control: an unforced @fmt replays nothing and passes the tree, the
  # trap the default command has to defeat. If dune ever replays the warning,
  # this leg says the next one no longer tests anything.
  got=0
  (cd "$project" && harness_dune_colour "$subject" opam exec -- dune build @fmt) >"$fixture_dir/unforced.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ]; then
    report 0 "negative control: unforced @fmt after dune fmt passes"
  else
    report 1 "negative control: unforced @fmt after dune fmt passes" "exited $got; see $fixture_dir/unforced.log"
  fi
  got=0
  (cd "$project" && harness_dune_colour "$subject") >"$fixture_dir/default.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && harness_plain "$fixture_dir/default.log" | grep -Fq "Warning: Invalid documentation comment:"; then
    report 0 "default command after dune fmt rejects the invalid doc comment"
  else
    report 1 "default command after dune fmt rejects the invalid doc comment" "exited $got; see $fixture_dir/default.log"
  fi
}
harness_leg_run 'after dune fmt' leg_after_dune_fmt

# Real-odoc legs (gh-ocannl-2703): a minimal arrayjit package checked end to end with real
# dune + odoc. Skipped only when the active switch has no odoc (CI's `fmt` job expects this
# skip in tools/harness-skips-ci-toolchain.txt).
need_odoc() {
  need_switch || return
  if ! OPAMSWITCH=$switch opam exec -- odoc --version >/dev/null 2>&1; then
    skip "the real-odoc legs" "no odoc in switch"
    return 1
  fi
}

# Each project also holds a clean unwrapped neural_nets_lib.context in context/, as the repository
# does: the gate checks one linked file per module of it (gh-ocannl-852).
add_context_library() { # PROJECT
  mkdir -p "$1/context"
  printf '(library\n (name context)\n (public_name neural_nets_lib.context)\n (wrapped false))\n' >"$1/context/dune"
  printf 'let foo = 1\n' >"$1/context/context.ml"
  printf 'val foo : int\n(** Clean {!Tier.bar}. *)\n' >"$1/context/context.mli"
  printf 'let bar = 1\n' >"$1/context/tier.ml"
  printf 'val bar : int\n(** Clean {!Context.foo}. *)\n' >"$1/context/tier.mli"
}

# A formatted arrayjit project of that shape, its references all good, in $odoc_project.
new_odoc_project() { # NAME
  odoc_project="$fixture_dir/$1"
  mkdir -p "$odoc_project/arrayjit/lib"
  printf '(lang dune 3.20)\n(package (name arrayjit))\n(package (name neural_nets_lib))\n' >"$odoc_project/dune-project"
  add_context_library "$odoc_project"
  grep -v '^version' "$script_dir/../.ocamlformat" >"$odoc_project/.ocamlformat"

  # Include `base` when installed so the real fixture exercises both stdlib and external targets.
  has_base=0
  if [ -d "$(dirname "$(OPAMSWITCH=$switch opam exec -- ocamlc -where)")/base" ]; then
    has_base=1
    printf '(library\n (name demo)\n (public_name arrayjit.demo)\n (libraries base))\n' >"$odoc_project/arrayjit/lib/dune"
    cat >"$odoc_project/arrayjit/lib/demo.mli" <<'EOF'
(** Stdlib {!Stdlib.Gc.full_major}, {!Bigarray.reshape}, and external {!Base.List.map} targets. *)
type rec_t = { bar : int }
val foo : rec_t -> int
EOF
  else
    printf '(library\n (name demo)\n (public_name arrayjit.demo))\n' >"$odoc_project/arrayjit/lib/dune"
    cat >"$odoc_project/arrayjit/lib/demo.mli" <<'EOF'
(** Stdlib {!Stdlib.Gc.full_major} and {!Bigarray.reshape} targets. *)
type rec_t = { bar : int }
val foo : rec_t -> int
EOF
  fi
  cat >"$odoc_project/arrayjit/lib/demo.ml" <<'EOF'
type rec_t = { bar : int }
let foo r = r.bar
EOF
  (cd "$odoc_project" && OPAMSWITCH=$switch opam exec -- dune fmt) >/dev/null 2>&1 || true
}
# Plant an unresolved intra-package reference {!X.y} in it.
plant_unresolved() {
  cat >"$odoc_project/arrayjit/lib/demo.mli" <<'EOF'
(** Broken intra-package ref {!X.y} beside stdlib {!Stdlib.Gc.full_major}. *)
type rec_t = { bar : int }
val foo : rec_t -> int
EOF
  (cd "$odoc_project" && OPAMSWITCH=$switch opam exec -- dune fmt) >/dev/null 2>&1 || true
}

leg_odoc_targets() {
  need_odoc || return
  new_odoc_project odoc-targets
  got=0
  (cd "$odoc_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") >"$fixture_dir/odoc-stdlib.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ]; then
    if [ "$has_base" -eq 1 ]; then
      report 0 "real odoc: stdlib ({!Stdlib.Gc.full_major}) and external ({!Base.List.map}) targets pass"
    else
      report 0 "real odoc: stdlib ({!Stdlib.Gc.full_major}) targets pass"
    fi
  else
    report 1 "real odoc: stdlib and external targets pass" "exited $got; see $fixture_dir/odoc-stdlib.log"
  fi

  plant_unresolved
  # Alternate DUNE_BUILD_DIR with stale clean _build/ beside it: must read the alternate build
  # directory rather than passing against the stale clean _build/ artifacts.
  got=0
  (cd "$odoc_project" && DUNE_BUILD_DIR="$fixture_dir/odoc-alt-build" OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") \
    >"$fixture_dir/odoc-alt-broken.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && grep -Fq 'unresolvedroot(X).y' "$fixture_dir/odoc-alt-broken.log"; then
    report 0 "real odoc: DUNE_BUILD_DIR with stale clean _build rejects planted {!X.y}"
  else
    report 1 "real odoc: DUNE_BUILD_DIR with stale clean _build rejects planted {!X.y}" \
      "exited $got; see $fixture_dir/odoc-alt-broken.log"
  fi
}
harness_leg_run 'real odoc: targets and a stale build' leg_odoc_targets

leg_odoc_context() {
  need_odoc || return
  # Alternate DUNE_BUILD_DIR with no default _build/ present at all must succeed on a clean tree.
  odoc_alt_only="$fixture_dir/odoc-alt-only"
  mkdir -p "$odoc_alt_only/arrayjit/lib"
  printf '(lang dune 3.20)\n(package (name arrayjit))\n(package (name neural_nets_lib))\n' >"$odoc_alt_only/dune-project"
  add_context_library "$odoc_alt_only"
  grep -v '^version' "$script_dir/../.ocamlformat" >"$odoc_alt_only/.ocamlformat"
  printf '(library\n (name demo)\n (public_name arrayjit.demo))\n' >"$odoc_alt_only/arrayjit/lib/dune"
  cat >"$odoc_alt_only/arrayjit/lib/demo.mli" <<'EOF'
(** Stdlib {!Stdlib.Gc.full_major} target under alternate DUNE_BUILD_DIR. *)
val foo : int
EOF
  cat >"$odoc_alt_only/arrayjit/lib/demo.ml" <<'EOF'
let foo = 1
EOF
  (cd "$odoc_alt_only" && DUNE_BUILD_DIR="$fixture_dir/odoc-alt-only-build" OPAMSWITCH=$switch opam exec -- dune fmt) >/dev/null 2>&1 || true
  got=0
  (cd "$odoc_alt_only" && DUNE_BUILD_DIR="$fixture_dir/odoc-alt-only-build" OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") \
    >"$fixture_dir/odoc-alt-clean.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ] && [ ! -e "$odoc_alt_only/_build" ]; then
    report 0 "real odoc: DUNE_BUILD_DIR without default _build passes on clean tree"
  else
    report 1 "real odoc: DUNE_BUILD_DIR without default _build passes on clean tree" \
      "exited $got; see $fixture_dir/odoc-alt-clean.log"
  fi

  # A broken reference in a module of context/ that is not the library's namesake fails too.
  printf 'val bar : int\n(** Broken {!Context.gone}. *)\n' >"$odoc_alt_only/context/tier.mli"
  got=0
  (cd "$odoc_alt_only" && DUNE_BUILD_DIR="$fixture_dir/odoc-alt-only-build" OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") \
    >"$fixture_dir/odoc-context.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && grep -Fq 'File "context/tier.mli"' "$fixture_dir/odoc-context.log"; then
    report 0 "real odoc: planted broken reference in context/ fails"
  else
    report 1 "real odoc: planted broken reference in context/ fails" \
      "exited $got; see $fixture_dir/odoc-context.log"
  fi
  printf 'val bar : int\n(** Clean {!Context.foo}. *)\n' >"$odoc_alt_only/context/tier.mli"
}
harness_leg_run 'real odoc: build directory and context' leg_odoc_context

leg_odoc_support() {
  need_odoc || return
  new_odoc_project odoc-support
  # Use the same bad reference on each side of the public-library boundary.
  support_project="$odoc_project"
  mkdir -p "$support_project/test/support"
  cat >"$support_project/test/support/dune" <<'EOF'
(library
 (name support_demo)
 (public_name arrayjit.support_demo)
 (modules support_demo))

(library
 (name private_demo)
 (modules private_demo))
EOF
  printf 'let foo = 1\n' >"$support_project/test/support/support_demo.ml"
  printf 'let foo = 1\n' >"$support_project/test/support/private_demo.ml"
  cat >"$support_project/test/support/private_demo.mli" <<'EOF'
val foo : int
(** Broken support reference {!X.y}. *)
EOF

  got=0
  (cd "$support_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") \
    >"$fixture_dir/odoc-private-support.log" 2>&1 || got=$?
  if [ "$got" -eq 0 ]; then
    report 0 "real odoc: planted private support reference passes"
  else
    report 1 "real odoc: planted private support reference passes" \
      "exited $got; see $fixture_dir/odoc-private-support.log"
  fi

  cp "$support_project/test/support/private_demo.mli" "$support_project/test/support/support_demo.mli"
  for cache in cold warm; do
    got=0
    log="$fixture_dir/odoc-public-support-$cache.log"
    (cd "$support_project" && DUNE_BUILD_DIR="$fixture_dir/odoc-public-support-build" \
      OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") >"$log" 2>&1 || got=$?
    if [ "$got" -eq 1 ] && grep -Fq 'File "test/support/support_demo.mli"' "$log" \
      && grep -Fq 'unresolvedroot(X).y' "$log"; then
      report 0 "real odoc: planted public support reference fails ($cache)"
    else
      report 1 "real odoc: planted public support reference fails ($cache)" \
        "exited $got; see $log"
    fi
  done
}
harness_leg_run 'real odoc: support libraries' leg_odoc_support

leg_odoc_unresolved() {
  need_odoc || return
  new_odoc_project odoc-unresolved
  plant_unresolved
  got=0
  (cd "$odoc_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") >"$fixture_dir/odoc-broken.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && grep -Fq 'unresolvedroot(X).y' "$fixture_dir/odoc-broken.log"; then
    report 0 "real odoc: planted unresolved intra-package {!X.y} fails"
  else
    report 1 "real odoc: planted unresolved intra-package {!X.y} fails" \
      "exited $got; see $fixture_dir/odoc-broken.log"
  fi

  # Warm-cache persistence: a second run on the already-built tree must still reject {!X.y}.
  got=0
  (cd "$odoc_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") >"$fixture_dir/odoc-broken-warm.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && grep -Fq 'unresolvedroot(X).y' "$fixture_dir/odoc-broken-warm.log"; then
    report 0 "real odoc: warm cached tree still rejects planted {!X.y}"
  else
    report 1 "real odoc: warm cached tree still rejects planted {!X.y}" \
      "exited $got; see $fixture_dir/odoc-broken-warm.log"
  fi

  # Negative control: with the odoc gate cut out of fmt-check.sh, the planted {!X.y} passes.
  awk '/^if \[ "\$odoc_check" = yes \]; then$/ { skip = 1 } skip { if ($0 == "fi") skip = 0; next } { print }' \
    "$subject" >"$fixture_dir/fmt-check-no-odoc-gate.sh"
  chmod +x "$fixture_dir/fmt-check-no-odoc-gate.sh"
  got=0
  if cmp -s "$subject" "$fixture_dir/fmt-check-no-odoc-gate.sh"; then
    report 1 "negative control: fmt-check without the odoc gate passes planted {!X.y}" \
      "the odoc gate could not be cut out of $subject"
  else
    (cd "$odoc_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$fixture_dir/fmt-check-no-odoc-gate.sh") \
      >"$fixture_dir/odoc-neg-control.log" 2>&1 || got=$?
    if [ "$got" -eq 0 ]; then
      report 0 "negative control: fmt-check without the odoc gate passes planted {!X.y}"
    else
      report 1 "negative control: fmt-check without the odoc gate passes planted {!X.y}" \
        "exited $got; see $fixture_dir/odoc-neg-control.log"
    fi
  fi
}
harness_leg_run 'real odoc: unresolved reference' leg_odoc_unresolved

leg_odoc_ambiguous() {
  need_odoc || return
  new_odoc_project odoc-ambiguous
  # Plant an ambiguous reference (type foo and val foo).
  cat >"$odoc_project/arrayjit/lib/demo.mli" <<'EOF'
(** Ambiguous ref {!foo}. *)
type foo = int
val foo : foo -> foo
EOF
  cat >"$odoc_project/arrayjit/lib/demo.ml" <<'EOF'
type foo = int
let foo x = x
EOF
  (cd "$odoc_project" && OPAMSWITCH=$switch opam exec -- dune fmt) >/dev/null 2>&1 || true

  got=0
  (cd "$odoc_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") >"$fixture_dir/odoc-ambig.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && grep -Fq "Reference to 'foo' is ambiguous" "$fixture_dir/odoc-ambig.log"; then
    report 0 "real odoc: planted ambiguous {!foo} fails"
  else
    report 1 "real odoc: planted ambiguous {!foo} fails" \
      "exited $got; see $fixture_dir/odoc-ambig.log"
  fi
}
harness_leg_run 'real odoc: ambiguous reference' leg_odoc_ambiguous

leg_odoc_malformed() {
  need_odoc || return
  new_odoc_project odoc-malformed
  # Plant a malformed field qualifier {!field-rec_t.bar} (caught in compile-time .odoc errors).
  cat >"$odoc_project/arrayjit/lib/demo.mli" <<'EOF'
(** Malformed ref {!field-rec_t.bar}. *)
type rec_t = { bar : int }
val foo : rec_t -> int
EOF
  cat >"$odoc_project/arrayjit/lib/demo.ml" <<'EOF'
type rec_t = { bar : int }
let foo r = r.bar
EOF
  (cd "$odoc_project" && OPAMSWITCH=$switch opam exec -- dune fmt) >/dev/null 2>&1 || true

  got=0
  (cd "$odoc_project" && OCANNL_TOOL_FMT_CHECK_SCANS=0 "$subject") >"$fixture_dir/odoc-malformed.log" 2>&1 || got=$?
  if [ "$got" -eq 1 ] && grep -Fq "Expected 'module-'" "$fixture_dir/odoc-malformed.log"; then
    report 0 "real odoc: planted malformed qualifier {!field-rec_t.bar} fails"
  else
    report 1 "real odoc: planted malformed qualifier {!field-rec_t.bar} fails" \
      "exited $got; see $fixture_dir/odoc-malformed.log"
  fi
}
harness_leg_run 'real odoc: malformed qualifier' leg_odoc_malformed

finish
