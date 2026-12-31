#!/usr/bin/env bash
# Tests for tools/test-run.sh: what a finished run says -- the digest's verdicts, its fingerprint
# and promotion.
#
#   tools/test-test-run-digest.sh          # run every leg of this member
#   tools/test-test-run-digest.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-digest.sh --only '^71:'   # only the legs whose names match
#   tools/test-test-run-digest.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-digest.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
# affected-reads: tools/action-durations.py tools/dune_trace_csexp.py
# affected-reads: docs/agent-notes/build-and-test.md --only '^36[fg]:'
#
# Groups: #digest (35, 36, 36b-36g, 87, 68, 69, 71, 72, 73), #hermetic (70).
#
# Legs:
#  35. an invocation dune's own parser refuses -- unknown option, unknown
#      subcommand, malformed operand -- digests as INVOCATION REFUSED quoting
#      dune's complaint: `run`/`wait` exit 2 over a RECORDED exit 1, `status`
#      keeps its publication 0, and dune was invoked exactly once; the
#      launch's own prelude in the log (backends, width) does not hide it.
#      Readers select that recorded run by identity; queued/unpublished
#      launches and `last` following are outside this classification leg.
#  36. controls: a red run (`Error:`/`File` lines, exit 1) still digests as
#      FAIL with exit 1 and that fingerprint, also where dune is made to
#      color them (CLICOLOR_FORCE=1) -- including one whose output opens with
#      a `dune:` line, and one that prints a complete nested dune refusal and
#      then goes on (the shape must be alone in the log, not merely first).
#  36b. a passing action's diagnostic, a chained dependency error and unmarked
#      output stay in batch context. Short, verbose and redirected command
#      reports give the failed action ownership of its diagnostic lines.
#  36c. managed quiet runs inject `--always-show-command-line` once before `--`
#      (never in `cmd` or `plan`), skipping explicit short/verbose displays,
#      existing/implied boundary flags (`--always-show-command-line`, `--release`,
#      `-p`/`--for-release-of-packages` and prefixes) and unknown subcommands;
#      mutants doubling or misplacing it are caught.
#  36d. against a real dune, a managed quiet run (default and explicit
#      `--display=quiet`, plus multiline bash commands) records `(cd ... && ...)`
#      action boundaries so a failing claim stays in `fingerprint:` while a
#      passing action's stderr stays in batch context; `--release`, `-p` and
#      explicit `--always-show-command-line` stay accepted, and a mutant without
#      the injection reproduces the boundary-free failure.
#  36e. `failure_diagnostics()` captures column-0 Python `AssertionError` lines
#      (`AssertionError: ...`, space-delimited `AssertionError ...`, and bare
#      `AssertionError`) under their failed action in `fingerprint:` without
#      tripping the short-display boundary detector, keeps a passing action's
#      `AssertionError` in batch context, and ignores indented traceback lines
#      and prefix-colliding identifiers (`AssertionErrorHelper:`).
#  36f. `failure_diagnostics()` keeps golden-diff paths (`.expected` sites and
#      confirmed `--- `/`------ ` diff headers, including non-`.expected` goldens)
#      and script-rule failure lines (`<name>: line <N> failed`, `<name>: FAIL`,
#      and `FAIL  <label>`) while excluding benign `<name>:` lines, non-diff
#      `--- ` banners and indented quotes; every kill matches the documented
#      `RUN_AGAINST_BASE_RED` pattern in `docs/agent-notes/build-and-test.md`,
#      while a compile error (`BUILD FAILED` / `Error:`) does not (gh-ocannl-2964).
#  36g. failed claims have a separate display budget in both sections, and
#      keep their action header even when ordinary lines exhaust their budget.
#      Both limits count distinct omissions, the notice is outside the
#      documented --red pattern, and a passing run has no digest.
#  84 sits after leg 36: a red run carrying, at a line's start, the line a
#      GPU backend's device-init deadline writes before its process dies by
#      SIGALRM is WEDGED DEVICE (exit 1) quoting it; indented, it is FAIL
#      (gh-ocannl-1281).
#  68-69 sit after leg 36: promotion is offered only on a diff dune printed
#      (gh-ocannl-1055).
#  68. a rule whose action failed, its quoted stanza naming a `.corrected`
#      file, digests as `action failed (no diff)` with its fingerprint, and is
#      never sent to `dune promote`.
#  69. a real diff hunk, plain or colored, still offers promotion; a green run
#      offers neither. A run that chose its own diff command (patdiff's
#      doubled headers still count; `-`, on the command line or in
#      DUNE_DIFF_COMMAND, prints none) is told promotion is possible, never
#      "no diff" -- unless the option sits past dune's own `--` -- whatever
#      its log names (an inline-expect rule's names only its `.ml`). A log
#      longer than the digest's scan window is never "nothing to promote",
#      and a repeat set red on drift alone is not called a failed action.
#      Since gh-ocannl-1087 these read the log only as the fallback, for a run
#      that recorded no promotion list (legs 71-73).
#  71-73 sit after leg 69: the run's last phase records dune's own promotion
#      list, and the digest reads it (gh-ocannl-1087).
#  71. the record decides whatever the log shows: a listed file under a
#      suppressed diff is promotion, named; a hunk over an empty list is not;
#      a green run says nothing; `status`/`wait` read the same record; the
#      list's stream follows dune's version (stderr before 3.22), CRs are
#      dropped, a long list is cut only in the digest, and a dune killed by a
#      signal keeps the status an exec'd one would have.
#  72. no record, and the log decides, where the list cannot be taken
#      faithfully: it fails, a line is not a path here, the version is
#      unreadable, the argv names another build directory or root (dune not
#      asked), or the cap is nearly spent; a missing build directory, also
#      under DUNE_BUILD_DIR's name, is an empty record asked of nobody.
#  73. a refused slot or a cancelled run never reads a recorded list.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through native
# ---------------------------------------------------------------------------
# Legs 35-38: an invocation dune's own parser refused is a verdict of its own
# ---------------------------------------------------------------------------
# The guard above knows two words. Everything else dune's CLI refuses -- an
# unknown option, an unknown subcommand, a malformed operand -- prints
# `dune: <complaint>` then `Usage: dune ...`, exits 1 and runs nothing, and the
# digest used to read that 1 as `FAIL (exit 1)` with no error lines: the verdict
# of a red suite, at the moment the reader decides between reading failures and
# fixing the command line (gh-ocannl-944). Each shape is driven through the
# real `run` path against the fixture dune emitting dune's exact stderr, and
# the assertions are the halves of the contract: the distinct verdict quoting
# dune's own complaint (the wrapped operand complaint WHOLE, continuation line
# included), `run`'s status 2 -- the usage code, so a caller branches without
# reading the log -- over a RECORDED status that stays dune's 1, the same two
# readings from `wait` (2) and `status` (0: it reports publication), and dune
# invoked exactly once -- what tells this refusal from the guard's, which
# shares its exit code.
leg_35() {
refused_label="a dune-refused invocation is INVOCATION REFUSED: run/wait exit 2, recorded exit 1"
refused_detail=
for probe in "usage_option|build @cheap --frobnicate" \
             "usage_command|frobnicate" \
             "usage_operand|build -j x"; do
  mode=${probe%%|*}
  case $mode in
    usage_option) want1="dune: unknown option '--frobnicate'." want2= ;;
    usage_command) want1="dune: unknown command 'frobnicate', must be one of" want2= ;;
    usage_operand) want1="dune: option '-j': invalid concurrency value" want2="        number" ;;
  esac
  argv_mode=$mode argv_probe "refused-$mode" run ${probe#*|}
  refused_runs=$TMP/argv-runs-refused-$mode
  case $argv_rc in
    2) ;;
    *) refused_detail="$mode: run exited $argv_rc (want 2); stdout: $argv_out"; break ;;
  esac
  case $argv_out in
    *"$refused_verdict"*"dune said:"*"  $want1"*"$want2"*) ;;
    *) refused_detail="$mode: verdict or quoted complaint missing: $argv_out"; break ;;
  esac
  case $argv_out in
    *"no Error/File lines matched"* | *"fingerprint:"*)
      refused_detail="$mode: the red-run digest still printed: $argv_out"; break ;;
  esac
  if [ "$argv_calls" != "${probe#*|}" ]; then
    refused_detail="$mode: dune calls (want exactly the argv): ${argv_calls:-<none>}"; break
  fi
  if [ -z "$argv_dir" ] || [ "$(cat "$argv_dir/exit" 2>/dev/null)" != 1 ] \
     || [ "$(tail -n 1 "$argv_dir/log" 2>/dev/null)" != "exit: 1" ]; then
    refused_detail="$mode: recorded status is not dune's 1: $(cat "$argv_dir/exit" 2>/dev/null; tail -n 1 "$argv_dir/log" 2>/dev/null)"
    break
  fi
  # This leg asks about the invocation it just recorded, not a queued
  # launch. A last-reader can observe its own refused child's tail as a
  # later launch (gh-ocannl-2140); select the recorded run by identity.
  refused_dir=$argv_dir
  argv_runs=$refused_runs argv_probe "refused-$mode-status" status "$refused_dir"
  if [ "$argv_rc" != 0 ] || [ "$argv_calls" != "" ]; then
    refused_detail="$mode: status by identity exited $argv_rc (want 0: publication, not the verdict); calls: $argv_calls"; break
  fi
  case $argv_out in
    *"$refused_verdict"*) ;;
    *) refused_detail="$mode: status by identity lost the verdict: $argv_out"; break ;;
  esac
  argv_runs=$refused_runs argv_probe "refused-$mode-wait" wait "$refused_dir"
  if [ "$argv_rc" != 2 ] || [ "$argv_calls" != "" ]; then
    refused_detail="$mode: wait by identity exited $argv_rc (want 2); calls: $argv_calls"; break
  fi
  case $argv_out in
    *"$refused_verdict"*"  $want1"*) ;;
    *) refused_detail="$mode: wait by identity lost the verdict: $argv_out"; break ;;
  esac
done
argv_mode= argv_runs=
# The launch's own prelude -- the batch's backends, the width announcement and
# the fleet slot's admission line, all in the log before dune starts -- does
# not hide the refusal (Codex review round 1 on PR #832).
if [ -z "$refused_detail" ]; then
  argv_mode=usage_option
  dxg_probe refused-prelude "$dxg_present" cuda run build @cheap --frobnicate
  argv_mode=
  { [ "$argv_rc" = 2 ] && grep -qF "$refused_verdict" <<<"$argv_out" &&
    grep -q '^test-run: batch: ' "$argv_dir/log" && grep -q '^test-run: capping dune at -j 2' "$argv_dir/log"; } ||
    refused_detail="under the launch prelude: exit $argv_rc (want 2): $argv_out"
fi
# ...but only the launcher's prelude, found by the offset it recorded: a
# program's own `test-run: ` line before a nested refusal is output, and the
# run is an ordinary red one.
if [ -z "$refused_detail" ]; then
  argv_mode=prefixed_refusal
  dxg_probe refused-prefixed "$dxg_present" cuda run build @cheap
  argv_mode=
  { [ "$argv_rc" = 1 ] && grep -q "verdict: FAIL" <<<"$argv_out"; } ||
    refused_detail="a program's own test-run: line: exit $argv_rc (want 1, FAIL): $argv_out"
fi
if [ -z "$refused_detail" ]; then
  report 0 "$refused_label"
else
  report 1 "$refused_label" "$refused_detail"
fi
}
harness_leg_run '35: a dune-refused invocation is INVOCATION REFUSED #digest' leg_35

# The controls: a run that FAILED still says so, with dune's status and the
# fingerprint -- a recogniser that fired on `dune:` alone would turn a test
# whose output opens on that word into "nothing ran", and one that stopped
# reading at `Usage:` would do the same to a `dune exec` program that printed
# a nested dune refusal and then failed (Codex review round 1, P2): both are
# the inverse misreading, so the shape must also be ALONE in the log.
leg_36() {
red_label="a red run still digests as FAIL (exit 1) with its fingerprint"
red_detail=
for mode in red red_color red_line_only red_warning_error red_alert_error dune_prefixed_red nested_usage_red nested_usage_output; do
  argv_mode=$mode argv_probe "red-$mode" run build @cheap
  case $argv_rc in
    1) ;;
    *) red_detail="$mode: run exited $argv_rc (want 1); stdout: $argv_out"; break ;;
  esac
  case $argv_out in
    *"verdict: FAIL (exit 1)"*) ;;
    *) red_detail="$mode: FAIL verdict missing: $argv_out"; break ;;
  esac
  case $argv_out in
    *"INVOCATION REFUSED"*) red_detail="$mode: a red run read as refused: $argv_out"; break ;;
  esac
  if [ "$mode" = nested_usage_output ]; then
    # No located error to fingerprint: the digest falls through to the log
    # tail, which is the trailing evidence itself.
    case $argv_out in
      *"no Error/File lines matched"*"the program went on to print this"*) ;;
      *) red_detail="$mode: log tail missing: $argv_out"; break ;;
    esac
    argv_runs=$TMP/argv-runs-red-$mode argv_probe "red-$mode-wait" wait last
    if [ "$argv_rc" != 1 ]; then
      red_detail="$mode: wait last exited $argv_rc (want 1)"; break
    fi
    continue
  fi
  # Check the location and its compiler diagnostic together.
  local error
  case $mode in
    red_line_only) error='Error: The implementation does not match the interface' ;;
    red_warning_error) error='Error (warning 32 [unused-value-declaration]): unused value fixture.' ;;
    red_alert_error) error='Error (alert deprecated): Fixture.legacy' ;;
    *) error='Error: This expression has type int' ;;
  esac
  case $argv_out in
    *$'fingerprint:\n  File "test/operations/fixture.ml", line 3\n    '"$error"*) ;;
    *) red_detail="$mode: located compiler error missing from fingerprint: $argv_out"; break ;;
  esac
  argv_runs=$TMP/argv-runs-red-$mode argv_probe "red-$mode-wait" wait last
  if [ "$argv_rc" != 1 ]; then
    red_detail="$mode: wait last exited $argv_rc (want 1)"; break
  fi
done
argv_mode= argv_runs=
if [ -z "$red_detail" ]; then
  report 0 "$red_label"
else
  report 1 "$red_label" "$red_detail"
fi
}
harness_leg_run '36: a red run still digests as FAIL #digest' leg_36

leg_36_attribution() {
  local label="the failure fingerprint attributes only diagnostics owned by its failed action"
  local mode expected actual failed=0
  for mode in short verbose command quiet chain; do
    argv_mode=attribution_$mode argv_probe "attribution-$mode" run build @cheap
    expected=$(printf 'fingerprint:\n  File "fixture/attribution/dune", lines 1-3\n')
    if [ "$mode" != quiet ]; then
      expected=$expected$'\n    Error: fixture error from failed action\n    FAIL: fixture failure'
    fi
    expected=$expected$'\nbatch context (outside recognized failed actions):\n  Error: unmarked batch prelude'
    if [ "$mode" = quiet ]; then
      expected=$expected$'\n  Error: fixture error from failed action\n  FAIL: fixture failure'
    elif [ "$mode" = chain ]; then
      expected=$expected$'\n  Error: No rule found for fixture-missing-target'
    fi
    expected=$expected$'\n  Fatal error: fixture refusal caught by passing action'
    actual=$(sed -n '/^fingerprint:$/,$p' <<<"$argv_out")
    if [ "$argv_rc" != 1 ] || [ "$actual" != "$expected" ]; then
      report 1 "$label ($mode)" "exit $argv_rc; $argv_out"
      failed=1
    fi
  done
  [ "$failed" = 1 ] || report 0 "$label"
}
harness_leg_run '36b: only a failed action owns its diagnostics #digest' leg_36_attribution

# Leg 36c (gh-ocannl-2442): managed quiet runs inject `--always-show-command-line`
# once before `--`, after recording `cmd` (so `cmd` and `plan` stay the caller's),
# and skip injection when the argv already requests a bounded display or
# carries/implies `--always-show-command-line`.
leg_36_quiet_boundaries() {
  local label="managed quiet runs inject --always-show-command-line once before -- and skip explicit or conflicting flags"
  local bargs=$TMP/boundary-args bdetail= probe want cmd_argv expected_calls
  # Inject cases: format is "probe_args|want_boundary_args|want_raw_calls"
  for probe in \
    "build @cheap|3 before|build --always-show-command-line @cheap" \
    "runtest|3 before|runtest --always-show-command-line" \
    "test|3 before|test --always-show-command-line" \
    "build --display=quiet @cheap|3 before|build --always-show-command-line --display=quiet @cheap" \
    "build --display quiet @cheap|3 before|build --always-show-command-line --display quiet @cheap" \
    "build --display=progress @cheap|3 before|build --always-show-command-line --display=progress @cheap" \
    "build --display=tui @cheap|3 before|build --always-show-command-line --display=tui @cheap" \
    "build --diff-command -p @cheap|3 before|build --always-show-command-line --diff-command -p @cheap" \
    "build -fj 4 @cheap|3 before|build --always-show-command-line -fj 4 @cheap" \
    "build --trace-file=$TMP/bt.csexp @cheap|2 before|build --always-show-command-line --trace-file=$TMP/bt.csexp @cheap" \
    "exec ./prog.exe -- --display=short|3 before|exec --always-show-command-line ./prog.exe -- --display=short" \
    "exec ./prog.exe -- --always-show-command-line|3 before;6 after|exec --always-show-command-line ./prog.exe -- --always-show-command-line" \
    "build --display=short @cheap||build --display=short @cheap" \
    "build --display short @cheap||build --display short @cheap" \
    "build --display=s @cheap||build --display=s @cheap" \
    "build --display=verbose @cheap||build --display=verbose @cheap" \
    "build --display verbose @cheap||build --display verbose @cheap" \
    "build --display=v @cheap||build --display=v @cheap" \
    "build --verbose @cheap||build --verbose @cheap" \
    "build --verb @cheap||build --verb @cheap" \
    "build --always-show-command-line @cheap|3 before|build --always-show-command-line @cheap" \
    "build --always @cheap||build --always @cheap" \
    "build --release @cheap||build --release @cheap" \
    "build --rel @cheap||build --rel @cheap" \
    "build -p foo @cheap||build -p foo @cheap" \
    "build -pfoo @cheap||build -pfoo @cheap" \
    "build -fp foo @cheap||build -fp foo @cheap" \
    "build --for-release-of-packages=foo @cheap||build --for-release-of-packages=foo @cheap" \
    "build --for-r=foo @cheap||build --for-r=foo @cheap" \
    "describe @cheap||describe @cheap" \
    "-- --display=short build @cheap||--display=short build @cheap"; do
    cmd_argv=${probe%%|*}
    want=${probe#*|}
    expected_calls=${want#*|}
    want=${want%%|*}
    : >"$bargs"
    # shellcheck disable=SC2086
    REPEAT_TEST_KEEP_BOUNDARY=1 REPEAT_TEST_BOUNDARY_ARGS=$bargs argv_probe qb run $cmd_argv
    local got_args
    got_args=$(tr '\n' ';' <"$bargs")
    got_args=${got_args%;}
    if [ "$argv_rc" != 0 ] || [ "$got_args" != "$want" ] || [ "$argv_calls" != "$expected_calls" ]; then
      bdetail="$cmd_argv: exit $argv_rc; boundary args '${got_args:-none}' (want '${want:-none}'); calls '$argv_calls' (want '$expected_calls')"
      break
    fi
    if [ "$cmd_argv" = "build @cheap" ] && grep -q -- '--always-show-command-line' "$argv_dir/cmd"; then
      bdetail="build @cheap: --always-show-command-line leaked into recorded cmd: $(cat "$argv_dir/cmd")"
      break
    fi
  done
  if [ -z "$bdetail" ]; then
    argv_probe qb-plan plan build @cheap
    if [ "$argv_rc" != 0 ] || grep -q -- '--always-show-command-line' <<<"$argv_out"; then
      bdetail="plan leaked --always-show-command-line: exit $argv_rc; $argv_out"
    fi
  fi
  # Mutants: doubling the injected flag or placing it after `--` must be caught.
  local qb_inject='set -- "$boundary_sub" --always-show-command-line "$@" ;;'
  qb_mutant() {
    local tag=$1
    QB_FROM=$2 QB_TO=$3 perl -pe 's/\Q$ENV{QB_FROM}\E/$ENV{QB_TO}/' "$SRC" >"$repeat_root/tools/test-run.sh"
    shift 3
    if cmp -s "$SRC" "$repeat_root/tools/test-run.sh"; then
      bdetail="mutant $tag: substitution matched nothing in $SRC"
      cp "$SRC" "$repeat_root/tools/test-run.sh"
      return 1
    fi
    : >"$bargs"
    REPEAT_TEST_KEEP_BOUNDARY=1 REPEAT_TEST_BOUNDARY_ARGS=$bargs argv_probe "$tag" "$@"
    cp "$SRC" "$repeat_root/tools/test-run.sh"
  }
  if [ -z "$bdetail" ]; then
    qb_mutant qb-mutant-twice "$qb_inject" \
      'set -- "$boundary_sub" --always-show-command-line --always-show-command-line "$@" ;;' run build @cheap
    [ -n "$bdetail" ] || [ "$(grep -c '' "$bargs")" = 2 ] ||
      bdetail="a doubled boundary flag went unseen: $(tr '\n' ';' <"$bargs"); calls: $argv_calls"
  fi
  if [ -z "$bdetail" ]; then
    qb_mutant qb-mutant-after "$qb_inject" \
      'set -- "$boundary_sub" "$@" --always-show-command-line ;;' run exec ./prog.exe -- x
    [ -n "$bdetail" ] || grep -q ' after$' "$bargs" ||
      bdetail="a boundary flag past -- went unseen: $(tr '\n' ';' <"$bargs"); calls: $argv_calls"
  fi
  if [ -z "$bdetail" ]; then report 0 "$label"; else report 1 "$label" "$bdetail"; fi
}
harness_leg_run '36c: managed quiet runs inject --always-show-command-line #digest' leg_36_quiet_boundaries

# Leg 36d (gh-ocannl-2442): real Dune quiet run attribution and negative control.
leg_36_quiet_boundaries_real() {
  local label="a real quiet run keeps a failing claim with its action beside passing stderr (real dune)"
  local dune_path qroot qruns qout qrc qdir qfp qctx qdetail=
  if ! harness_real_dune; then
    skip "$label" "$harness_dune_absent"
    return
  fi
  dune_path=$harness_dune
  qroot=$TMP/quiet-boundaries-real
  qruns=$TMP/quiet-boundaries-runs
  mkdir -p "$qroot/tools" "$qroot/t/sub dir" "$qruns"
  cp "$SRC" "$qroot/tools/test-run.sh"
  stage_sourced "$qroot" || { harness_abandon "$stage_error"; return; }
  stage_tool_script "$qroot" action-durations.sh || { harness_abandon "$stage_error"; return; }
  chmod +x "$qroot/tools/test-run.sh"
  printf '(lang dune 3.20)\n(package (name quiet_fixture))\n' >"$qroot/dune-project"
  : >"$qroot/quiet_fixture.opam"
  cat >"$qroot/t/dune" <<'DUNE'
(test (name fail_claim) (modules fail_claim))
(test (name pass_stderr) (modules pass_stderr))
(test (name quiet_ok) (modules quiet_ok))
(rule
 (alias runtest-multi-fail)
 (action
  (chdir "sub dir"
   (bash "echo \"can't open\" >&2\n# don't retry\necho 'FAILED: multiline failing claim' >&2\nexit 1 # won't pass"))))
(rule
 (alias runtest-multi-pass)
 (action
  (chdir "sub dir"
   (bash "echo \"it's ok\" >&2\n# don't fail\necho 'Fatal error: multiline passing stderr' >&2"))))
DUNE
  cat >"$qroot/t/fail_claim.ml" <<'ML'
let () =
  prerr_endline "FAILED: 1 check did not hold: \"wall time\".";
  exit 1
ML
  printf 'ok\n' >"$qroot/t/fail_claim.expected"
  cat >"$qroot/t/pass_stderr.ml" <<'ML'
let () =
  prerr_endline "Fatal error: archive refusal caught by passing action";
  print_endline "ok"
ML
  printf 'ok\n' >"$qroot/t/pass_stderr.expected"
  cat >"$qroot/t/quiet_ok.ml" <<'ML'
let () = print_endline "ok"
ML
  printf 'ok\n' >"$qroot/t/quiet_ok.expected"
  qrun() { # tag args...
    local tag=$1
    shift
    # Unset CI so Dune does not implicitly print command lines on CI runners
    # (which would mask both the positive default-quiet path and the negative control).
    (cd "$qroot" && env -u CI PATH=$(dirname "$dune_path"):$PATH OCANNL_TOOL_TEST_RUNS=$qruns \
      "$qroot/tools/test-run.sh" "$@") >"$TMP/qb-real-$tag.out" 2>&1
    qrc=$?
    qout=$(cat "$TMP/qb-real-$tag.out")
    qdir=$(cd "$qroot" && env -u CI PATH=$(dirname "$dune_path"):$PATH OCANNL_TOOL_TEST_RUNS=$qruns \
      "$qroot/tools/test-run.sh" paths run last 2>/dev/null)
  }
  qcheck_split() { # label_tag expected_fail_line expected_pass_line
    local tag=$1 fail_line=$2 pass_line=$3
    qfp=$(awk '/^fingerprint:$/ { s=1; next } /^batch context / { s=0 } s { print }' <<<"$qout")
    qctx=$(awk '/^batch context / { s=1; next } s { print }' <<<"$qout")
    if [ "$qrc" != 1 ]; then
      qdetail="$tag: exit $qrc (want 1): $qout"
    elif ! grep -qF "    $fail_line" <<<"$qfp" || grep -qF "$pass_line" <<<"$qfp"; then
      qdetail="$tag: fingerprint misattributed: fp=[$qfp] ctx=[$qctx]"
    elif ! grep -qF "  $pass_line" <<<"$qctx" || grep -qF "$fail_line" <<<"$qctx"; then
      qdetail="$tag: batch context misattributed: fp=[$qfp] ctx=[$qctx]"
    fi
  }
  # 1. Default managed quiet run: fail_claim, pass_stderr and silent quiet_ok in one batch.
  qrun default run build --build-dir=_b_default --cache=disabled -j 1 @t/runtest-fail_claim @t/runtest-pass_stderr @t/runtest-quiet_ok
  qcheck_split default 'FAILED: 1 check did not hold: "wall time".' 'Fatal error: archive refusal caught by passing action'
  if [ -z "$qdetail" ] && { ! grep -qF './fail_claim.exe' "$qdir/log" || ! grep -qF './pass_stderr.exe' "$qdir/log"; }; then
    qdetail="default: raw log missing action command boundaries: $(cat "$qdir/log")"
  fi
  if [ -z "$qdetail" ] && grep -qF 'quiet_ok.exe' "$qdir/log"; then
    qdetail="default: silent passing action unexpectedly appeared in log: $(cat "$qdir/log")"
  fi
  # 2. Explicit --display=quiet still records action boundaries.
  if [ -z "$qdetail" ]; then
    qrun explicit-quiet run build --display=quiet --build-dir=_b_quiet --cache=disabled -j 1 @t/runtest-fail_claim @t/runtest-pass_stderr
    qcheck_split explicit-quiet 'FAILED: 1 check did not hold: "wall time".' 'Fatal error: archive refusal caught by passing action'
  fi
  # 3. Multiline single-quoted bash actions in a space-containing directory stay bounded too.
  if [ -z "$qdetail" ]; then
    qrun multiline run build --build-dir=_b_multi --cache=disabled -j 1 @t/runtest-multi-fail @t/runtest-multi-pass
    qcheck_split multiline 'FAILED: multiline failing claim' 'Fatal error: multiline passing stderr'
    if [ -z "$qdetail" ] && ! grep -qF "cd '_b_multi/default/t/sub dir' && " "$qdir/log"; then
      qdetail="multiline: expected shell-quoted working directory boundary in log: $(cat "$qdir/log")"
    fi
  fi
  # 4. Compatibility controls: explicit --always-show-command-line, --release, -p, and plan_aliases.
  if [ -z "$qdetail" ]; then
    qrun explicit-flag run build --always-show-command-line --build-dir=_b_eflag --cache=disabled @t/runtest-pass_stderr
    [ "$qrc" = 0 ] || qdetail="explicit --always-show-command-line failed (exit $qrc): $qout"
  fi
  if [ -z "$qdetail" ]; then
    qrun release-flag run build --release --cache=disabled @t/runtest-pass_stderr
    [ "$qrc" = 0 ] || qdetail="--release failed (exit $qrc): $qout"
  fi
  if [ -z "$qdetail" ]; then
    qrun pkg-flag run build -p quiet_fixture --cache=disabled @t/runtest-pass_stderr
    [ "$qrc" = 0 ] || qdetail="-p quiet_fixture failed (exit $qrc): $qout"
  fi
  if [ -z "$qdetail" ]; then
    qrun alias-check run build --always-show-command-line @t/runtest-no_such
    case $qrc:$qout in
      2:*"ALIAS REFUSED"*) ;;
      *) qdetail="plan_aliases with --always-show-command-line: exit $qrc (want 2 ALIAS REFUSED): $qout" ;;
    esac
  fi
  # 5. Negative control: without the --always-show-command-line injection,
  # Dune's quiet log has no boundary and the failing claim lands in batch context
  # beside the passing action's fatal error.
  if [ -z "$qdetail" ]; then
    QB_FROM='set -- "$boundary_sub" --always-show-command-line "$@" ;;' \
      perl -pe 's/\Q$ENV{QB_FROM}\E/set -- "\$boundary_sub" "\$@" ;;/' "$SRC" >"$qroot/tools/test-run.sh"
    if cmp -s "$SRC" "$qroot/tools/test-run.sh"; then
      qdetail="negative control: substitution matched nothing in $SRC"
    else
      qrun control-no-boundaries run build --display=quiet --build-dir=_b_ctrl --cache=disabled -j 1 @t/runtest-fail_claim @t/runtest-pass_stderr
      qfp=$(awk '/^fingerprint:$/ { s=1; next } /^batch context / { s=0 } s { print }' <<<"$qout")
      qctx=$(awk '/^batch context / { s=1; next } s { print }' <<<"$qout")
      if [ "$qrc" != 1 ] || grep -qF 'FAILED: 1 check did not hold' <<<"$qfp" ||
         ! grep -qF 'FAILED: 1 check did not hold' <<<"$qctx" ||
         ! grep -qF 'Fatal error: archive refusal caught by passing action' <<<"$qctx"; then
        qdetail="negative control did not reproduce unmarked quiet loss: exit $qrc; fp=[$qfp] ctx=[$qctx]"
      fi
    fi
    cp "$SRC" "$qroot/tools/test-run.sh"
  fi
  if [ -z "$qdetail" ]; then report 0 "$label"; else report 1 "$label" "$qdetail"; fi
}
harness_leg_run '36d: a real quiet run keeps a failing claim with its action beside passing stderr #digest' leg_36_quiet_boundaries_real

leg_36_assertion_error() {
  local label="the failure fingerprint captures AssertionError lines and keeps passing-action ones in batch context"
  local abin=$TMP/assertion-bin aruns=$TMP/assertion-runs mode aout arc actual expected failed=0
  mkdir -p "$abin" "$aruns"
  cat >"$abin/dune" <<'DUNE'
#!/usr/bin/env bash
case $1 in
  --version) echo 3.24.0; exit 0 ;;
  promotion) exit 0 ;;
  show) exit 2 ;;
esac
case ${ASSERTION_TEST_MODE:-} in
  unittest)
    printf 'File "fixture/assertion/dune", lines 10-14, characters 0-90:\n10 | (rule\n11 |  (alias runtest-test_orchestrate)\n12 |  (action (run python3 test_orchestrate.py)))\n' >&2
    printf '(cd _fixture/default/assertion && python3 test_orchestrate.py)\n' >&2
    printf '======================================================================\n' >&2
    printf 'FAIL: test_parity_flag (test_orchestrate.ParityCheckTest.test_parity_flag)\n' >&2
    printf -- '----------------------------------------------------------------------\n' >&2
    printf 'Traceback (most recent call last):\n' >&2
    printf '  File "/fixture/test_orchestrate.py", line 84, in test_parity_flag\n' >&2
    printf '    self.assertEqual(flat["parity"], "FAIL")\n' >&2
    printf "AssertionError: 'PASS' != 'FAIL'\n" >&2
    printf '(cd _fixture/default/assertion && python3 test_pass.py)\n' >&2
    printf 'AssertionError: caught inside passing negative control\n' >&2
    exit 1 ;;
  bare_and_controls)
    printf 'File "fixture/assertion/dune", lines 20-23, characters 0-70:\n20 | (rule\n21 |  (alias runtest-bare_assert)\n22 |  (action (run python3 bare_assert.py)))\n' >&2
    printf '(cd _fixture/default/assertion && python3 bare_assert.py)\n' >&2
    printf 'Traceback (most recent call last):\n' >&2
    printf '  File "/fixture/bare_assert.py", line 4, in <module>\n' >&2
    printf "    raise AssertionError('source line in traceback')\n" >&2
    printf 'AssertionErrorHelper: not a bare AssertionError\n' >&2
    printf 'AssertionError mismatch\n' >&2
    printf 'AssertionError\n' >&2
    exit 1 ;;
esac
exit 0
DUNE
  chmod +x "$abin/dune"
  for mode in unittest bare_and_controls; do
    mkdir -p "$aruns/$mode"
    aout=$(ASSERTION_TEST_MODE=$mode OCANNL_TOOL_TEST_RUNS=$aruns/$mode PATH=$abin:$PATH \
      "$repeat_root/tools/test-run.sh" run build @cheap 2>&1)
    arc=$?
    case $mode in
      unittest)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/assertion/dune", lines 10-14' \
          '    FAIL: test_parity_flag (test_orchestrate.ParityCheckTest.test_parity_flag)' \
          "    AssertionError: 'PASS' != 'FAIL'" \
          'batch context (outside recognized failed actions):' \
          '  AssertionError: caught inside passing negative control')
        ;;
      bare_and_controls)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/assertion/dune", lines 20-23' \
          '    AssertionError mismatch' \
          '    AssertionError')
        ;;
    esac
    actual=$(sed -n '/^fingerprint:$/,$p' <<<"$aout")
    if [ "$arc" != 1 ] || [ "$actual" != "$expected" ]; then
      report 1 "$label ($mode)" "exit $arc; $aout"
      failed=1
    fi
  done
  [ "$failed" = 1 ] || report 0 "$label"
}
harness_leg_run '36e: AssertionError lines are captured in the failure fingerprint #digest' leg_36_assertion_error

documented_digest_red() {
  local doc=$HERE/../docs/agent-notes/build-and-'test.md'
  LC_ALL=C awk '
    BEGIN { open = "`--red " sprintf("%c", 39); close_tok = sprintf("%c", 39) "`" }
    index($0, open) {
      i = index($0, open)
      rest = substr($0, i + length(open))
      j = index(rest, close_tok)
      if (j > 1) {
        count++
        pat = substr(rest, 1, j - 1)
      }
    }
    END {
      if (count != 1 || pat == "") exit 1
      print pat
    }
  ' "$doc"
}

# Leg 36f (gh-ocannl-2964): golden-diff-only kills and script-rule kills stay in
# the failure fingerprint and match the documented RUN_AGAINST_BASE_RED pattern,
# while compile errors (BUILD FAILED / Error:) do not match.
leg_36_golden_and_script_kills() {
  local label="golden-diff and script-rule kills stay in the fingerprint and match RUN_AGAINST_BASE_RED; compile errors do not"
  local doc_red
  doc_red=$(documented_digest_red) || { harness_abandon "could not extract unique documented --red pattern"; return; }
  local kbin=$TMP/kill-bin kruns=$TMP/kill-runs mode kout krc actual expected red_hits failed=0
  mkdir -p "$kbin" "$kruns"
  cat >"$kbin/dune" <<'DUNE'
#!/usr/bin/env bash
case $1 in
  --version) echo 3.24.0; exit 0 ;;
  promotion) exit 0 ;;
  show) exit 2 ;;
esac
case ${KILL_TEST_MODE:-} in
  golden_expected)
    printf 'File "fixture/golden/scheme_fixture.expected", line 1, characters 0-0:\n' >&2
    printf '/usr/bin/git --no-pager diff --no-index -u _build/default/fixture/golden/scheme_fixture.expected _build/default/fixture/golden/scheme_fixture.exe.output\n' >&2
    printf 'diff --git a/_build/default/fixture/golden/scheme_fixture.expected b/_build/default/fixture/golden/scheme_fixture.exe.output\n' >&2
    printf -- '--- a/_build/default/fixture/golden/scheme_fixture.expected\n' >&2
    printf '+++ b/_build/default/fixture/golden/scheme_fixture.exe.output\n' >&2
    printf '@@ -1 +1 @@\n-old\n+new\n' >&2
    exit 1 ;;
  golden_ppx_ml)
    printf 'File "fixture/ppx/ppx_fixture_expected.ml", line 1, characters 0-0:\n' >&2
    printf -- '--- a/_build/default/fixture/ppx/ppx_fixture_expected.ml\n' >&2
    printf '+++ b/_build/default/fixture/ppx/ppx_fixture_actual.ml\n' >&2
    printf '@@ -1 +1 @@\n-let x = 1\n+let x = 2\n' >&2
    exit 1 ;;
  golden_nobuffer_ml)
    printf 'diff --git a/_build/default/fixture/ppx/ppx_fixture_expected.ml b/_build/default/fixture/ppx/ppx_fixture_actual.ml\n' >&2
    printf -- '--- a/_build/default/fixture/ppx/ppx_fixture_expected.ml\n' >&2
    printf '+++ b/_build/default/fixture/ppx/ppx_fixture_actual.ml\n' >&2
    printf '@@ -1 +1 @@\n-let x = 1\n+let x = 2\n' >&2
    printf 'File "fixture/ppx/ppx_fixture_expected.ml", line 1, characters 0-0:\n' >&2
    printf '/usr/bin/git --no-pager diff --no-index -u _build/default/fixture/ppx/ppx_fixture_expected.ml _build/default/fixture/ppx/ppx_fixture_actual.ml\n' >&2
    printf 'Command exited with code 1.\n' >&2
    exit 1 ;;
  golden_patdiff)
    printf 'File "fixture/golden/patdiff_fixture.expected", line 1, characters 0-0:\n' >&2
    printf -- '------ _build/default/fixture/golden/patdiff_fixture.expected\n' >&2
    printf '++++++ _build/default/fixture/golden/patdiff_fixture.exe.output\n' >&2
    printf '@|-1,1 +1,1 ====\n-|old\n+|new\n' >&2
    exit 1 ;;
  golden_suppressed)
    printf 'File "fixture/golden/suppressed_fixture.expected", line 1, characters 0-0:\n' >&2
    printf 'Warning: concurrent warning line must not drop an .expected site\n' >&2
    exit 1 ;;
  script_rule)
    printf 'File "fixture/script/dune", lines 10-14, characters 0-90:\n10 | (rule\n11 |  (alias runtest-sweep_leg_scripts))\n' >&2
    printf '(cd _build/default/fixture/script && ./sweep_harness_driver.exe sweep_leg_scripts.sh)\n' >&2
    printf 'info: starting fixture check\n' >&2
    printf 'AssertionErrorHelper: not a bare AssertionError\n' >&2
    printf -- '--- stage 2 ---\n' >&2
    printf 'not a diff\n' >&2
    printf '  sweep_leg_scripts: FAIL indented quoted child\n' >&2
    printf 'sweep_leg_scripts: line 77 failed: [ "$leg_rc" -eq 64 ]\n' >&2
    printf 'sweep_leg_scripts: FAIL vendor_idents exit code: got 2, want 64\n' >&2
    printf 'sweep_harness: line 123 failed (exit 1): absent bad_pattern\n' >&2
    printf 'FAIL  lab: an alias from another box is refused\n' >&2
    printf '      got 0; wanted 2\n' >&2
    printf '(cd _build/default/fixture/script && ./sweep_harness_driver.exe passing.sh)\n' >&2
    printf 'sweep_leg_scripts: line 5 failed: negative control in passing action\n' >&2
    exit 1 ;;
  script_nobuffer)
    printf 'sweep_leg_scripts: line 78 failed: [ "$leg_rc" -eq 64 ]\n' >&2
    printf 'File "fixture/script/dune", lines 10-14, characters 0-90:\n10 | (rule\n11 |  (alias runtest-sweep_leg_scripts))\n' >&2
    printf '(cd _build/default/fixture/script && ./sweep_harness_driver.exe sweep_leg_scripts.sh)\n' >&2
    printf 'Command exited with code 1.\n' >&2
    exit 1 ;;
  error_then_diff)
    printf 'File "fixture/script/dune", lines 20-23, characters 0-70:\n20 | (rule\n21 |  (alias runtest-snapshot_diff))\n' >&2
    printf '(cd _build/default/fixture/script && ./check_snapshot.sh)\n' >&2
    printf 'Error: snapshot mismatch\n' >&2
    printf -- '--- a/_build/default/fixture/ppx/ppx_fixture_expected.ml\n' >&2
    printf '+++ b/_build/default/fixture/ppx/ppx_fixture_actual.ml\n' >&2
    printf '@@ -1 +1 @@\n-let x = 1\n+let x = 2\n' >&2
    exit 1 ;;
  compile_error)
    printf 'File "fixture/compile/shape_fixture.ml", line 42, characters 4-10:\n' >&2
    printf 'Error: Unbound value broken_ident\n' >&2
    printf 'File "fixture/compile/shape_fixture.ml", line 45, characters 0-5:\n' >&2
    printf 'Error: FAIL: fixture_name\n' >&2
    printf 'File "fixture/compile/shape_fixture.ml", line 48, characters 0-5:\n' >&2
    printf 'Error: line 3 failed: syntax\n' >&2
    printf 'File "fixture/compile/shape_fixture.ml", line 50, characters 0-5:\n' >&2
    printf 'Error (warning 32 [unused-value-declaration]): unused value x.\n' >&2
    exit 1 ;;
esac
exit 0
DUNE
  chmod +x "$kbin/dune"
  for mode in golden_expected golden_ppx_ml golden_nobuffer_ml golden_patdiff golden_suppressed script_rule script_nobuffer error_then_diff compile_error; do
    mkdir -p "$kruns/$mode"
    kout=$(KILL_TEST_MODE=$mode OCANNL_TOOL_TEST_RUNS=$kruns/$mode PATH=$kbin:$PATH \
      "$repeat_root/tools/test-run.sh" run build @cheap 2>&1)
    krc=$?
    actual=$(sed -n '/^fingerprint:$/,$p' <<<"$kout")
    red_hits=$(grep -a -E -e "$doc_red" <<<"$kout" || true)
    case $mode in
      golden_expected)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/golden/scheme_fixture.expected", line 1' \
          '    --- a/_build/default/fixture/golden/scheme_fixture.expected')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'scheme_fixture.expected' <<<"$red_hits" ||
           grep -q '^verdict:' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      golden_ppx_ml)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/ppx/ppx_fixture_expected.ml", line 1' \
          '    --- a/_build/default/fixture/ppx/ppx_fixture_expected.ml')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'ppx_fixture_expected.ml' <<<"$red_hits" ||
           grep -qF 'File "fixture/ppx/ppx_fixture_expected.ml"' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      golden_nobuffer_ml)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/ppx/ppx_fixture_expected.ml", line 1' \
          'batch context (outside recognized failed actions):' \
          '  --- a/_build/default/fixture/ppx/ppx_fixture_expected.ml')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'ppx_fixture_expected.ml' <<<"$red_hits" ||
           grep -qF 'File "fixture/ppx/ppx_fixture_expected.ml"' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      golden_patdiff)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/golden/patdiff_fixture.expected", line 1' \
          '    ------ _build/default/fixture/golden/patdiff_fixture.expected')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF -- '------ _build/default/fixture/golden/patdiff_fixture.expected' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      golden_suppressed)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/golden/suppressed_fixture.expected", line 1')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'suppressed_fixture.expected' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      script_rule)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/script/dune", lines 10-14' \
          '    sweep_leg_scripts: line 77 failed: [ "$leg_rc" -eq 64 ]' \
          '    sweep_leg_scripts: FAIL vendor_idents exit code: got 2, want 64' \
          '    sweep_harness: line 123 failed (exit 1): absent bad_pattern' \
          '    FAIL  lab: an alias from another box is refused' \
          'batch context (outside recognized failed actions):' \
          '  sweep_leg_scripts: line 5 failed: negative control in passing action')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'sweep_leg_scripts: line 77 failed:' <<<"$red_hits" ||
           ! grep -qF 'sweep_leg_scripts: FAIL vendor_idents' <<<"$red_hits" ||
           ! grep -qF 'sweep_harness: line 123 failed (exit 1):' <<<"$red_hits" ||
           ! grep -qF 'FAIL  lab: an alias from another box is refused' <<<"$red_hits" ||
           grep -q '^verdict:' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      script_nobuffer)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/script/dune", lines 10-14' \
          'batch context (outside recognized failed actions):' \
          '  sweep_leg_scripts: line 78 failed: [ "$leg_rc" -eq 64 ]')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'sweep_leg_scripts: line 78 failed:' <<<"$red_hits" ||
           grep -q '^verdict:' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      error_then_diff)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/script/dune", lines 20-23' \
          '    Error: snapshot mismatch' \
          '    --- a/_build/default/fixture/ppx/ppx_fixture_expected.ml')
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] ||
           ! grep -qF 'ppx_fixture_expected.ml' <<<"$red_hits" ||
           grep -qF 'Error: snapshot mismatch' <<<"$red_hits"; then
          report 1 "$label ($mode)" "exit $krc; actual=[$actual]; red=[$red_hits]"
          failed=1
        fi ;;
      compile_error)
        expected=$(printf '%s\n' \
          'fingerprint:' \
          '  File "fixture/compile/shape_fixture.ml", line 42' \
          '    Error: Unbound value broken_ident' \
          '  File "fixture/compile/shape_fixture.ml", line 45' \
          '    Error: FAIL: fixture_name' \
          '  File "fixture/compile/shape_fixture.ml", line 48' \
          '    Error: line 3 failed: syntax' \
          '  File "fixture/compile/shape_fixture.ml", line 50' \
          '    Error (warning 32 [unused-value-declaration]): unused value x.')
        local bf_sample bf_hits
        bf_sample=$(printf '%s\n' \
          'verdict: BUILD FAILED (a compile step failed: the tests needing it never ran, not judged) (exit 65)' \
          'build steps that failed (this run'\''s dune trace: nonzero exits producing only compile artifacts):' \
          '  ocamlopt.opt   t/.bad.eobjs/native/dune__exe__Bad.cmx')
        bf_hits=$(grep -a -E -e "$doc_red" <<<"$bf_sample" || true)
        if [ "$krc" != 1 ] || [ "$actual" != "$expected" ] || [ -n "$red_hits" ] || [ -n "$bf_hits" ]; then
          report 1 "$label ($mode)" "compile error matched RUN_AGAINST_BASE_RED or lost fingerprint: exit $krc; actual=[$actual]; red=[$red_hits]; bf=[$bf_hits]"
          failed=1
        fi ;;
    esac
  done
  [ "$failed" = 1 ] || report 0 "$label"
}
harness_leg_run '36f: golden-diff and script-rule kills match RUN_AGAINST_BASE_RED #digest' leg_36_golden_and_script_kills

leg_36_claim_budget() {
  local claim_tools=$TMP/claim-budget-bin mode rc out actual expected doc_red notice
  local expected_output=$TMP/claim-budget-expected
  local site='  File "fixture/claims/dune", line 1'
  local later_site='  File "fixture/claims/dune", line 9'
  local fingerprint='fingerprint:'
  local context='batch context (outside recognized failed actions):'
  local omitted='  Omitted %s distinct lines. See the full log.\n'
  doc_red=$(documented_digest_red) || { harness_abandon "could not extract unique documented --red pattern"; return; }
  mkdir -p "$claim_tools"
  cat >"$claim_tools/dune" <<'DUNE'
#!/usr/bin/env bash
case $1 in
  --version) echo 3.24.0; exit 0 ;;
  promotion) exit 0 ;;
  show) exit 2 ;;
esac
claims() {
  awk -v count="$1" 'BEGIN {
    for (i = 1; i <= count; i++) printf "%s: claim %d\n", i % 2 ? "FAIL" : "FAILED", i
  }'
}
site() {
  printf 'File "fixture/claims/dune", line %s:\n(cd _build/default/fixture/claims && ./claims.sh)\n' "$1"
}
{
  case $CLAIM_BUDGET_MODE in
    fingerprint)
      site 1
      claims 60
      site 9
      printf 'FAIL: later site\n' ;;
    context|pass)
      claims 60 ;;
    ordinary)
      awk 'BEGIN {
        for (i = 1; i <= 60; i++) printf "Exception: diagnostic %d\n", i
        print "Exception: diagnostic 60"
      }' ;;
    runaway)
      claims 2002
      printf 'FAILED: claim 2002\n' ;;
    full-site-budget)
      site 1
      awk 'BEGIN { for (i = 1; i <= 39; i++) printf "Exception: diagnostic %d\n", i }'
      site 9
      printf 'FAIL: later site\n'
      site 10
      printf 'Exception: omitted with site\n' ;;
  esac
} >&2
[ "$CLAIM_BUDGET_MODE" = pass ]
DUNE
  chmod +x "$claim_tools/dune"
  for mode in fingerprint context ordinary runaway full-site-budget pass; do
    rc=0
    out=$(CLAIM_BUDGET_MODE=$mode OCANNL_TOOL_TEST_RUNS=$TMP/claim-budget-$mode PATH=$claim_tools:$PATH \
      "$repeat_root/tools/test-run.sh" run build @cheap 2>&1) || rc=$?
    actual=$(awk '/^fingerprint:$|^batch context / { section = 1 } section' <<<"$out")
    case $mode in
      fingerprint)
        printf '%s\n' "$fingerprint" "$site"
        awk 'BEGIN { for (i = 1; i <= 60; i++) printf "    %s: claim %d\n", i % 2 ? "FAIL" : "FAILED", i }'
        printf '%s\n' "$later_site" '    FAIL: later site' ;;
      context|runaway)
        printf '%s\n' "$context"
        awk -v mode="$mode" 'BEGIN {
          count = mode == "context" ? 60 : 2000
          for (i = 1; i <= count; i++) printf "  %s: claim %d\n", i % 2 ? "FAIL" : "FAILED", i
        }'
        if [ "$mode" = runaway ]; then printf "$omitted" 2; fi ;;
      ordinary)
        printf '%s\n' "$context"
        awk 'BEGIN { for (i = 1; i <= 40; i++) printf "  Exception: diagnostic %d\n", i }'
        printf "$omitted" 20 ;;
      full-site-budget)
        printf '%s\n' "$fingerprint" "$site"
        awk 'BEGIN { for (i = 1; i <= 39; i++) printf "    Exception: diagnostic %d\n", i }'
        printf '%s\n' "$later_site" '    FAIL: later site'
        printf "$omitted" 2 ;;
      pass) ;;
    esac >"$expected_output"
    expected=$(cat "$expected_output")
    if { [ "$mode" = pass ] && [ "$rc" = 0 ]; } || { [ "$mode" != pass ] && [ "$rc" = 1 ]; }; then
      if [ "$actual" = "$expected" ]; then
        report 0 "digest display budgets ($mode)"
        if [ "$mode" = ordinary ]; then
          notice=$(tail -n 1 <<<"$actual")
          rc=0
          grep -a -E -e "$doc_red" >/dev/null <<<"$notice" || rc=$?
          if [ "$rc" = 1 ]; then
            report 0 "digest omission notice is outside the documented --red pattern"
          else
            report 1 "digest omission notice is outside the documented --red pattern" "grep exit $rc: $notice"
          fi
        fi
        continue
      fi
    fi
    report 1 "digest display budgets ($mode)" "exit $rc; first differences: $(diff -u <(printf '%s\n' "$expected") <(printf '%s\n' "$actual") | sed -n '1,12p')"
  done
}
harness_leg_run '36g: failed claims stay visible beyond the ordinary diagnostic limit #digest' leg_36_claim_budget

# Leg 87 (gh-ocannl-1281): a red run whose log carries, at a line's start, the
# line a GPU backend's device-init deadline writes before its process dies by
# SIGALRM is WEDGED DEVICE, keeping dune's 1 and quoting the line -- also when
# 11MB of output follows it, past the digest's 10MB tail; the same
# line indented (a test quoting a child's stderr) leaves the run an ordinary
# FAIL.
if harness_leg '87: a device-init deadline death is WEDGED DEVICE #digest'; then
wedged_label="a red run carrying the device-init deadline's line is WEDGED DEVICE (exit 1), an indented one is FAIL"
wedged_detail=
argv_mode=wedged_init argv_probe wedged-init run build @cheap
case $argv_rc:$argv_out in
  1:*"verdict: WEDGED DEVICE ("*"(exit 1)"*"wedged device (the device_init_deadline's own line):"*"  OCANNL device_init_deadline: hip device initialization"*"journalctl -k"*) ;;
  *) wedged_detail="wedged_init: exit $argv_rc (want 1) or verdict/quote missing: $argv_out" ;;
esac
if [ -z "$wedged_detail" ]; then
  argv_mode=wedged_long argv_probe wedged-long run build @cheap
  case $argv_rc:$argv_out in
    1:*"verdict: WEDGED DEVICE ("*"  OCANNL device_init_deadline: hip device initialization"*) ;;
    *) wedged_detail="wedged_long: the line before 11MB of output was missed: exit $argv_rc: $(printf '%s' "$argv_out" | head -c 2000)" ;;
  esac
fi
if [ -z "$wedged_detail" ]; then
  argv_mode=wedged_quoted argv_probe wedged-quoted run build @cheap
  case $argv_rc:$argv_out in
    *WEDGED* | *"wedged device"*) wedged_detail="wedged_quoted: an indented quote read as a death: $argv_out" ;;
    1:*"verdict: FAIL (exit 1)"*) ;;
    *) wedged_detail="wedged_quoted: exit $argv_rc (want 1) or FAIL missing: $argv_out" ;;
  esac
fi
argv_mode=
if [ -z "$wedged_detail" ]; then
  report 0 "$wedged_label"
else
  report 1 "$wedged_label" "$wedged_detail"
fi
fi # leg 87

# Legs 68-69 (gh-ocannl-1055): promotion is offered only on a diff dune printed.
# A rule whose action failed names its `.corrected` file in the quoted stanza,
# and the digest used to send that reader to `dune promote`; it must instead say
# the action failed with no diff, and still show the fingerprint. The other
# half: a real hunk, plain or colored, is still promotion -- and a green run is
# neither.
leg_68() {
nodiff_label="a failed action with no diff hunk is 'action failed (no diff)', never promotion"
argv_mode=action_no_diff argv_probe nodiff-action run build @cheap
nodiff_detail=
[ "$argv_rc" = 1 ] || nodiff_detail="run exited $argv_rc (want 1)"
[ -n "$nodiff_detail" ] || case $argv_out in
  *"verdict: FAIL (exit 1)"*"action failed (no diff)"*) ;;
  *) nodiff_detail="no 'action failed (no diff)' under a FAIL verdict" ;;
esac
[ -n "$nodiff_detail" ] || case $argv_out in
  *"promotion diffs present"*) nodiff_detail="promotion offered without a diff" ;;
esac
[ -n "$nodiff_detail" ] || case $argv_out in
  *"fingerprint:"*'File "fixture/surjection/dune", lines 197-217'*) ;;
  *) nodiff_detail="the stanza's location is not fingerprinted" ;;
esac
if [ -z "$nodiff_detail" ]; then
  report 0 "$nodiff_label"
else
  report 1 "$nodiff_label" "$nodiff_detail; stdout: $argv_out"
fi
}
harness_leg_run '68: a failed action with no diff is never promotion #digest' leg_68
leg_69() {
hunk_label="a printed diff hunk, plain or colored, is still promotion; a green run is neither"
hunk_detail=
for mode in diff_hunk diff_hunk_color stable; do
  argv_mode=$mode argv_probe "hunk-$mode" run build @cheap
  case $mode:$argv_rc:$argv_out in
    stable:0:*"promotion diffs present"* | stable:0:*"no diff)"*)
      hunk_detail="$mode: a green run was told about promotion" ;;
    stable:0:*) ;;
    diff_hunk*:1:*"action failed (no diff)"*)
      hunk_detail="$mode: a diff read as no diff" ;;
    diff_hunk*:1:*"promotion diffs present"*) ;;
    *) hunk_detail="$mode: exit $argv_rc; no promotion line" ;;
  esac
  [ -z "$hunk_detail" ] || { hunk_detail="$hunk_detail; stdout: $argv_out"; break; }
done
argv_mode=
if [ -z "$hunk_detail" ]; then
  report 0 "$hunk_label"
else
  report 1 "$hunk_label" "$hunk_detail"
fi
# A run that chose its own diff presentation: patdiff's doubled headers are
# still a hunk; `--diff-command -` (or DUNE_DIFF_COMMAND=- at launch) prints
# none for a real promotion, and the digest says promotion is POSSIBLE rather
# than "no diff" -- which the same log without the choice does say.
custom_label="a run that chose its own diff command is never told 'no diff' over a pending promotion"
custom_detail=
for probe in "patdiff_hunk|present|build --diff-command patdiff @cheap" \
             "diff_suppressed|possible|build --diff-command - @cheap" \
             "diff_suppressed|possible|build --diff-command=- @cheap" \
             "diff_suppressed|possible|build --diff - @cheap" \
             "diff_suppressed|env|build @cheap" \
             "diff_suppressed|nodiff|build @cheap" \
             "inline_suppressed|possible|build --diff-command - @cheap" \
             "action_no_diff|possible|build --diff-command - @cheap" \
             "diff_suppressed|nodiff|exec ./prog.exe -- --diff-command -"; do
  mode=${probe%%|*}; rest=${probe#*|}; want=${rest%%|*}
  if [ "$want" = env ]; then export DUNE_DIFF_COMMAND=-; want=possible; fi
  # shellcheck disable=SC2086
  argv_mode=$mode argv_probe "custom-$mode-$want" run ${rest#*|}
  unset DUNE_DIFF_COMMAND
  case $want:$argv_out in
    present:*"promotion diffs present"*) ;;
    possible:*"promotion diffs possible"*) ;;
    nodiff:*"action failed (no diff)"*) ;;
    *) custom_detail="$mode (${rest#*|}): want $want: $argv_out"; break ;;
  esac
  case $want:$argv_out in
    possible:*"no diff)"* | present:*"no diff)"*)
      custom_detail="$mode (${rest#*|}): also said no diff: $argv_out"; break ;;
  esac
done
argv_mode=
if [ -z "$custom_detail" ]; then
  report 0 "$custom_label"
else
  report 1 "$custom_label" "$custom_detail"
fi
# A log longer than the digest's scan window may hold a hunk above it: the
# digest must say it did not look there, never "nothing to promote".
argv_mode=diff_then_noise argv_probe noise-hunk run build @cheap
argv_mode=
noise_label="a log past the scanned tail is never told 'nothing to promote'"
if [ "$argv_rc" = 1 ] \
   && case $argv_out in *"the log is longer"*) true ;; *) false ;; esac \
   && case $argv_out in *"(no diff)"* | *"nothing to promote;"*) false ;; *) true ;; esac; then
  report 0 "$noise_label"
else
  report 1 "$noise_label" "exit $argv_rc: $(printf '%s' "$argv_out" | head -c 2000)"
fi
# A repeat set's red can be drift between iterations that each passed: its
# digest must not blame a failed action.
repeat_probe repeat-drift-nodiff stdout 2 build @cheap
argv_runs=$TMP/repeat-runs-repeat-drift-nodiff argv_probe repeat-drift-nodiff-wait wait last
argv_runs=
drift_label="a repeat set's drift is not called a failed action"
if [ "$repeat_rc" = 1 ] && [ "$argv_rc" = 1 ] \
   && case $argv_out in *"verdict: FAIL"*) true ;; *) false ;; esac \
   && case $repeat_out$argv_out in *"no diff)"*) false ;; *) true ;; esac; then
  report 0 "$drift_label"
else
  report 1 "$drift_label" "repeat exit $repeat_rc: $repeat_out; wait exit $argv_rc: $argv_out"
fi
}
harness_leg_run '69: a printed or possible diff is promotion; a long log or drift is not no-diff #digest' leg_69

# Legs 71-73 (gh-ocannl-1087): the run's last phase records dune's own
# promotion list (`dune promotion list`) as `promotions`, and the digest reads
# that record in place of the log -- the log inference of legs 68-69 is only
# the fallback for runs that recorded none. The fixture dune answers the list
# from a file (REPEAT_TEST_PROMOTIONS), on the stream its faked version uses.
promo_lists=$TMP/promotion-lists
mkdir -p "$promo_lists" "$repeat_root/test/operations"
printf 'test/operations/fixture.expected\n' >"$promo_lists/one"
: >"$promo_lists/empty"
printf 'test/operations/fixture.expected\r\ntest/operations/other.expected\r\n' >"$promo_lists/crlf"
printf 'test/operations/fixture.expected\ntest/operations/other.expected\n' >"$promo_lists/crlf-want"
for ((i = 1; i <= 23; i++)); do printf 'test/operations/f%02d.expected\n' "$i"; done >"$promo_lists/many"
printf 'no/such/dir/fixture.expected\n' >"$promo_lists/absent-dir"
printf 'test/operations/fixture.expected\n/abs/elsewhere.expected\n' >"$promo_lists/absolute"
promo_present="promotion diffs present -- dune's promotion list at the run's end names"
promo_empty="dune's promotion list at the run's end is empty, nothing to promote"
promo_calls=$TMP/promotion-calls
promo_any() { # <run dir>; 0 iff the record, or any scratch file of its, is there
  local f
  for f in "$1"/promotions*; do [ -e "$f" ] && return 0; done
  return 1
}
promo_probe() { # tag list-name mode subcommand [argv...]; the list file may be "unset"
  local tag=$1 list=$2 mode=$3
  shift 3
  : >"$promo_calls"
  if [ "$list" = unset ]; then
    REPEAT_TEST_PROMOTION_CALLS=$promo_calls argv_mode=$mode argv_probe "$tag" "$@"
  else
    REPEAT_TEST_PROMOTIONS=$promo_lists/$list REPEAT_TEST_PROMOTION_CALLS=$promo_calls \
      argv_mode=$mode argv_probe "$tag" "$@"
  fi
  argv_mode=
}

# Leg 71: the record decides, whatever the log shows. A log with no hunk (a
# suppressed diff, on the command line too) over a nonempty list is promotion,
# listed file by file, never "possible" or "no diff"; a hunk over an empty list
# is not promotion; a green run with an empty list says nothing. `status` and
# `wait` read the same record. dune before 3.22 prints the list on stderr, and
# a line on the other stream is not part of it either way; CRs are dropped; a
# long list is cut at 20 in the digest, never in the record. A dune killed by
# a signal leaves the status an exec'd one would have, and that verdict does
# not read the record.
leg_71() {
rec_label="dune's recorded promotion list decides the digest, whatever the log shows"
rec_detail=
promo_probe rec-suppressed one diff_suppressed run build @cheap
case $argv_rc:$argv_out in
  1:*"$promo_present 1 file(s)"*"  test/operations/fixture.expected"*) ;;
  *) rec_detail="suppressed diff over a listed file: exit $argv_rc: $argv_out" ;;
esac
[ -n "$rec_detail" ] || case $argv_out in
  *"no diff)"* | *"promotions possible"* | *"diffs possible"* | *"$promo_empty"*)
    rec_detail="suppressed diff: the log was read as well: $argv_out" ;;
esac
[ -n "$rec_detail" ] || cmp -s "$argv_dir/promotions" "$promo_lists/one" ||
  rec_detail="suppressed diff: the record is not dune's list: $(cat "$argv_dir/promotions" 2>&1)"
[ -n "$rec_detail" ] || [ "$(cat "$promo_calls")" = "promotion list --diff-command=diff --trace-file=$argv_dir/promotions.trace" ] ||
  rec_detail="the list was not asked for once, with its own trace file: $(cat "$promo_calls")"
[ -n "$rec_detail" ] || { [ ! -e "$argv_dir/promotions.trace" ] && [ ! -e "$argv_dir/promotions.tmp" ] &&
                          [ ! -e "$argv_dir/promotions.list" ]; } ||
  rec_detail="the recorder left its scratch files: $(ls "$argv_dir" | tr '\n' ' ')"
if [ -z "$rec_detail" ]; then
  argv_runs=$TMP/argv-runs-rec-suppressed argv_probe rec-suppressed-status status last
  case $argv_rc:$argv_out in
    0:*"$promo_present 1 file(s)"*) ;;
    *) rec_detail="status last: exit $argv_rc: $argv_out" ;;
  esac
  argv_runs=$TMP/argv-runs-rec-suppressed argv_probe rec-suppressed-wait wait last
  case $argv_rc:$argv_out in
    1:*"$promo_present 1 file(s)"*) ;;
    *) rec_detail="${rec_detail:+$rec_detail; }wait last: exit $argv_rc: $argv_out" ;;
  esac
  argv_runs=
fi
if [ -z "$rec_detail" ]; then
  promo_probe rec-diff-command one diff_suppressed run build --diff-command - @cheap
  case $argv_out in
    *"$promo_present 1 file(s)"*) ;;
    *) rec_detail="a chosen diff command over a listed file: $argv_out" ;;
  esac
fi
if [ -z "$rec_detail" ]; then
  promo_probe rec-hunk-empty empty diff_hunk run build @cheap
  case $argv_rc:$argv_out in
    *"promotion diffs present"*) rec_detail="a hunk over an empty list offered promotion: $argv_out" ;;
    1:*"action failed -- $promo_empty"*) ;;
    *) rec_detail="a hunk over an empty list: exit $argv_rc: $argv_out" ;;
  esac
  [ -n "$rec_detail" ] || { [ -f "$argv_dir/promotions" ] && [ ! -s "$argv_dir/promotions" ]; } ||
    rec_detail="an empty list is not recorded as an empty file"
fi
if [ -z "$rec_detail" ]; then
  promo_probe rec-green empty stable run build @cheap
  case $argv_rc:$argv_out in
    0:*promot*) rec_detail="a green run with an empty list mentioned promotion: $argv_out" ;;
    0:*) ;;
    *) rec_detail="a green run: exit $argv_rc: $argv_out" ;;
  esac
fi
if [ -z "$rec_detail" ]; then
  REPEAT_TEST_DUNE_VERSION=3.20.2 REPEAT_TEST_PROMOTION_NOISE='chatter on stdout' \
    promo_probe rec-old-stream one diff_suppressed run build @cheap
  cmp -s "$argv_dir/promotions" "$promo_lists/one" ||
    rec_detail="dune 3.20 (stderr): recorded $(cat "$argv_dir/promotions" 2>&1)"
  REPEAT_TEST_PROMOTION_NOISE='Warning: chatter on stderr' \
    promo_probe rec-new-stream one diff_suppressed run build @cheap
  cmp -s "$argv_dir/promotions" "$promo_lists/one" ||
    rec_detail="${rec_detail:+$rec_detail; }dune 3.24 (stdout): recorded $(cat "$argv_dir/promotions" 2>&1)"
  promo_probe rec-crlf crlf diff_suppressed run build @cheap
  cmp -s "$argv_dir/promotions" "$promo_lists/crlf-want" ||
    rec_detail="${rec_detail:+$rec_detail; }CRLF list: recorded $(od -c "$argv_dir/promotions" 2>&1 | head -3)"
fi
if [ -z "$rec_detail" ]; then
  promo_probe rec-many many diff_suppressed run build @cheap
  case $argv_out in
    *"$promo_present 23 file(s)"*"  test/operations/f20.expected"*"  ... and 3 more, in $argv_dir/promotions"*) ;;
    *) rec_detail="a long list: $argv_out" ;;
  esac
  case $argv_out in
    *f21.expected*) rec_detail="a long list is not cut at 20: $argv_out" ;;
  esac
  [ -n "$rec_detail" ] || cmp -s "$argv_dir/promotions" "$promo_lists/many" ||
    rec_detail="a long list is cut in the record itself"
fi
if [ -z "$rec_detail" ]; then
  promo_probe rec-self-kill one self_kill run build @cheap
  case $argv_rc:$argv_out in
    *"promotion diffs present"*) rec_detail="a KILLED run read the record: $argv_out" ;;
    137:*"verdict: KILLED"*) ;;
    *) rec_detail="a dune killed by SIGKILL: exit $argv_rc (want 137): $argv_out" ;;
  esac
  [ -n "$rec_detail" ] || [ "$(cat "$argv_dir/exit" 2>/dev/null)" = 137 ] ||
    rec_detail="a dune killed by SIGKILL: recorded $(cat "$argv_dir/exit" 2>&1)"
fi
if [ -z "$rec_detail" ]; then
  report 0 "$rec_label"
else
  report 1 "$rec_label" "$rec_detail"
fi
}
harness_leg_run '71: dune'\''s recorded promotion list decides the digest #digest' leg_71

# Leg 72: no record where the list cannot be taken faithfully, and the log
# decides as before: the list failing, a line that is not a path here (a
# directory this worktree lacks, an absolute path), an unreadable version, an
# argv naming another build directory or root (dune not even asked; past
# dune's own `--` the words are a program's, and the list is taken), and a cap
# too nearly spent to ask. A missing build directory is an empty record,
# asked of nobody -- under DUNE_BUILD_DIR's name too.
leg_72() {
norec_label="no record where dune's list cannot be taken faithfully; the log decides as before"
norec_detail=
for probe in "unset|diff_hunk|present|" \
             "absent-dir|diff_suppressed|nodiff|" \
             "absolute|diff_suppressed|nodiff|" \
             "one|diff_suppressed|nodiff|fail"; do
  IFS='|' read -r list mode want version <<<"$probe"
  REPEAT_TEST_DUNE_VERSION=$version promo_probe "norec-$list-$mode" "$list" "$mode" run build @cheap
  case $want:$argv_out in
    present:*"promotion diffs present -- inspect the log"*) ;;
    nodiff:*"action failed (no diff)"*) ;;
    *) norec_detail="$list/$mode/${version:-default}: want the log's $want: $argv_out"; break ;;
  esac
  if promo_any "$argv_dir"; then
    norec_detail="$list/$mode/${version:-default}: recorded anyway: $(ls "$argv_dir" | tr '\n' ' ')"; break
  fi
done
if [ -z "$norec_detail" ]; then
  for argv in "build --build-dir=elsewhere @cheap" "build --bu elsewhere @cheap" "build --root . @cheap"; do
    # shellcheck disable=SC2086
    promo_probe norec-build-root one diff_suppressed run $argv
    if [ -e "$argv_dir/promotions" ] || [ -s "$promo_calls" ]; then
      norec_detail="$argv: recorded or asked: $(cat "$promo_calls")"; break
    fi
    case $argv_out in
      *"action failed (no diff)"*) ;;
      *) norec_detail="$argv: the log did not decide: $argv_out"; break ;;
    esac
  done
fi
if [ -z "$norec_detail" ]; then
  promo_probe norec-past-separator one stable run exec ./prog.exe -- --build-dir=elsewhere
  cmp -s "$argv_dir/promotions" "$promo_lists/one" ||
    norec_detail="--build-dir past dune's own --: not recorded ($(cat "$promo_calls"))"
fi
if [ -z "$norec_detail" ]; then
  promo_probe norec-cap-spent one stable run --cap 5 build @cheap
  if [ "$argv_rc" != 0 ] || [ -e "$argv_dir/promotions" ] || [ -s "$promo_calls" ]; then
    norec_detail="a nearly spent cap: exit $argv_rc; asked: $(cat "$promo_calls"); $(ls "$argv_dir" | tr '\n' ' ')"
  fi
fi
if [ -z "$norec_detail" ]; then
  mv "$repeat_root/_build" "$repeat_root/_build.away"
  promo_probe norec-no-build-dir one diff_suppressed run build @cheap
  mv "$repeat_root/_build.away" "$repeat_root/_build"
  { [ -f "$argv_dir/promotions" ] && [ ! -s "$argv_dir/promotions" ] && [ ! -s "$promo_calls" ] \
    && [ ! -e "$repeat_root/_build.away" ]; } ||
    norec_detail="no build directory: asked $(cat "$promo_calls"); record: $(cat "$argv_dir/promotions" 2>&1)"
  case $argv_out in
    *"action failed -- $promo_empty"*) ;;
    *) norec_detail="${norec_detail:+$norec_detail; }no build directory: $argv_out" ;;
  esac
fi
if [ -z "$norec_detail" ]; then
  DUNE_BUILD_DIR=$TMP/no-such-build-dir promo_probe norec-env-absent one stable run build @cheap
  { [ -f "$argv_dir/promotions" ] && [ ! -s "$argv_dir/promotions" ] && [ ! -s "$promo_calls" ]; } ||
    norec_detail="DUNE_BUILD_DIR naming no directory: asked $(cat "$promo_calls")"
  mkdir -p "$TMP/other-build-dir"
  mv "$repeat_root/_build" "$repeat_root/_build.away"
  DUNE_BUILD_DIR=$TMP/other-build-dir promo_probe norec-env-present one stable run build @cheap
  mv "$repeat_root/_build.away" "$repeat_root/_build"
  cmp -s "$argv_dir/promotions" "$promo_lists/one" ||
    norec_detail="${norec_detail:+$norec_detail; }DUNE_BUILD_DIR naming a directory, _build absent: not asked"
fi
if [ -z "$norec_detail" ]; then
  report 0 "$norec_label"
else
  report 1 "$norec_label" "$norec_detail"
fi
}
harness_leg_run '72: no record where the list cannot be taken faithfully #digest' leg_72

# Leg 73: a verdict dune did not give never reads the record -- the list a run
# that ran nothing finds is an older build's. Forged from a recorded run with
# a stale list: a refused slot (exit 1 under a `slot` record and the slot's
# refusal line) and a cancellation (143).
leg_73() {
stale_label="a refused slot or a cancelled run never reads a recorded list"
stale_detail=
promo_probe stale-source one diff_suppressed run build @cheap
stale_src=$argv_dir
stale_runs=$(dirname "$stale_src")
for probe in "slot|1|SLOT REFUSED|1" "cancel|143|CANCELLED|2"; do
  IFS='|' read -r kind code want n <<<"$probe"
  forged=$stale_runs/20000101T00000${n}Z-99$n
  rm -rf "$forged"
  cp -R "$stale_src" "$forged"
  printf '%s\n' "$code" >"$forged/exit"
  if [ "$kind" = slot ]; then
    printf '%s\n' "$TMP/no-fleet-worker.sh" >"$forged/slot"
    printf 'EXECUTION SLOT REFUSED fixture: no slot before the deadline\nexit: 1\n' >"$forged/log"
  else
    printf 'exit: 143\n' >"$forged/log"
  fi
  out=$(OCANNL_TOOL_TEST_RUNS=$stale_runs "$repeat_root/tools/test-run.sh" status "$forged" 2>&1)
  case $out in
    *promot*) stale_detail="$kind: the record was read: $out"; break ;;
    *"verdict: $want"*) ;;
    *) stale_detail="$kind: want $want: $out"; break ;;
  esac
done
if [ -z "$stale_detail" ]; then
  report 0 "$stale_label"
else
  report 1 "$stale_label" "$stale_detail"
fi
}
harness_leg_run '73: a refused slot or a cancelled run never reads a recorded list #digest' leg_73

test_run_close
