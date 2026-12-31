#!/usr/bin/env bash
# Tests for tools/test-run.sh: `repeat`, its bounds, its reaping and `--direct`.
#
#   tools/test-test-run-repeat.sh          # run every leg of this member
#   tools/test-test-run-repeat.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-repeat.sh --only '^84:'   # only the legs whose names match
#   tools/test-test-run-repeat.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-repeat.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
# affected-reads: tools/replay-rules.py tools/action-durations.py tools/dune_trace_csexp.py tools/dune_sexp.py
#
# Groups: #repeat (9-25, 38, 83, 85-85e, 84-84c), #hermetic (70).
#
# Legs:
#   9. `repeat` forces and preserves three identical dune runs while holding the
#      worktree lock for every iteration.
#  10. stdout drift is a distinct red result, with one diff per distinct content
#      against the reference and none between two others (gh-ocannl-3201); the
#      reference is the commonest behaviour, not the first iteration.
#  11. stderr-only drift is reported separately and remains a green diagnostic.
#  12. a red dune iteration keeps its nonzero exit code even when repeatable,
#      and the set counts the iterations each test failed in, or says that a
#      failed one named none.
#  13. `--alone` serializes dune with `-j 1` on every iteration.
#  14. an active repeat is `last`, and `stop last` cancels the whole set after
#      the current iteration rather than launching the remaining ones.
#  15. cancellation during post-loop comparison still publishes a verdict.
#  16. `wait`'s default bounded deadline covers every repeat iteration.
#  17. repeat cancellation state and traps precede publication as `last`.
#  18. cancellation is checked on both sides of supervisor launch.
#  19. cancelling a later iteration preserves an earlier test failure.
#  20. a supervisor killed without its Dune group cannot overlap the next run.
#  21. the dead supervisor pid is cleared before orphan-group reaping.
#  22. orphan cleanup gates on reachability and revalidates identity for KILL.
#  23. a zombie retains its recorded identity while remaining non-live.
#  24. a setsid descendant cannot escape into the next repeat build context.
#  25. repeat isolation flags precede `dune exec`'s argument separator.
#  38. `repeat` stops after a refused first iteration and exits 2 under the
#      same verdict, while a merely red iteration is still repeated in full.
#  83. `repeat` has both bounds (gh-ocannl-1252): a test past the per-test cap
#      ends the set as TIMEOUT (142) naming it, killed; a GPU batch's wedged
#      device ends it as DEVICE UNHEALTHY (69) before any dune; the default is
#      run's (1500s on a GPU batch, none on a CPU one), and a test inside the
#      cap or an answering device lets every iteration run.
#  84. `repeat --direct` (gh-ocannl-1377), against a real dune: one build,
#      then each named test's own rules replayed once per iteration -- a
#      `(test)` stanza's run and a target rule counted, the environment and
#      output dune's own run had, an alias action left to dune's --force, no
#      iteration compiling -- with DIFFERING for an output that moves, REPLAY
#      DIVERGED when the replay can be told from dune, a sandboxed rule and an
#      unreplayable action refused before any iteration, BUILD FAILED for a
#      test that does not build, the per-test cap timing and killing a
#      replayed test, a replayed test's session-escaped child refusing the
#      build tree's reuse, and non-alias operands refused; the iterations each
#      test failed in are counted by golden, status and alias action, for tests
#      that share a golden or a producing rule, under a colored and a patdiff
#      presentation and a trace that names actions by digest, and as a
#      lower bound where dune does not say whose a failure is (gh-ocannl-3201);
#      a mutant without the replay shows dune alone does not re-run a target-producing test,
#      and one closing the replay's inherited descriptors that the escaped
#      child then goes unseen. Its tests see no step directory either: the
#      environment it compares leaves out none of the runner's own variables.
# 84b. `repeat --direct --load N` (gh-ocannl-2604) is refused past the slot's
#      share of the CPUs, naming it, and without --direct, a count or a value.
# 84c. its load, against a real dune: the stated workers are busy during every
#      iteration and none during the build phase, and none is left after a green
#      set, a red one, a TERM and a SIGKILL of the coordinator; the record names
#      them, each gaining CPU time; a set that lost one is LOAD LOST. Controls:
#      workers that do not watch their parent outlive the SIGKILL, sleeping ones
#      are not busy, and the harness's deadline ends a set whose coordinator is late.
#  85 sits after leg 83 (not applicable off Linux, gh-ocannl-1930: the
#      stand-in is a Linux facility, and so is the PID 1 it stands in for;
#      85b checks the kernel probe, 85c checks missing-capability diagnostics,
#      85d checks cleanup after a new adoption, and 85e checks the drain deadline): under a stand-in
#      for a PID 1 that reaps no orphans -- a child subreaper that waits for its own child only --
#      the zombie-only groups `repeat` and `run` leave are read as gone, not
#      refused: a capped set keeps TIMEOUT, a GPU set passes through the
#      resolution's inert-zombie branch, and `run` keeps its verdict, while
#      the stand-in must have held a zombie and nothing live (gh-ocannl-1376).
#      The negative controls take out the iteration shell's reaping trap and
#      that branch: each set is then refused, exit 2.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through fixture_dune

# This is an ordering invariant, not a timing lottery: once publish_run writes
# `last`, an external stop may arrive on the next instruction. Pin all three
# prerequisites above that line so a future refactor cannot reopen the gap.
leg_9_25() {
stage_tool_script "$repeat_root" ci-failed-rules.sh || { harness_abandon "$stage_error"; return; }
repeat_src=${SRC%/*}/repeat-steps.sh
[ -r "$repeat_src" ] || {
  harness_abandon "repeat-steps.sh is not staged beside $SRC; cannot inspect leg 9-25 repeat structure"
  return
}
completed_line=$(grep -n '^  completed=0$' "$repeat_src" | cut -d: -f1)
signal_trap_line=$(grep -n "^  trap 'repeat_signal TERM' TERM$" "$repeat_src" | cut -d: -f1)
exit_trap_line=$(grep -n '^  trap repeat_exit EXIT$' "$repeat_src" | cut -d: -f1)
publish_line=$(grep -n '^  publish_run || die "cannot publish repeat run ' "$repeat_src" | cut -d: -f1)
if [ -n "$completed_line" ] && [ -n "$signal_trap_line" ] \
   && [ -n "$exit_trap_line" ] && [ -n "$publish_line" ] \
   && [ "$completed_line" -lt "$publish_line" ] \
   && [ "$signal_trap_line" -lt "$publish_line" ] \
   && [ "$exit_trap_line" -lt "$publish_line" ]; then
  report 0 "repeat: cancellation lifecycle is armed before publication"
else
  report 1 "repeat: cancellation lifecycle is armed before publication" \
    "completed=${completed_line:-missing} signal=${signal_trap_line:-missing} exit=${exit_trap_line:-missing} publish=${publish_line:-missing}"
fi

# A real red remains the useful verdict when a later iteration is cancelled.
# Block only iteration two, stop the managed set there, and prove both the
# retained exit 7 and the cancellation annotation.
repeat_red_cancel_runs=$TMP/repeat-runs-red-cancel
repeat_red_cancel_prefix=$TMP/repeat-red-cancel
mkdir -p "$repeat_red_cancel_runs"
: >"$TMP/repeat-red-cancel.counter"
: >"$TMP/repeat-red-cancel.calls"
REPEAT_TEST_MODE=fail_first \
REPEAT_TEST_COUNTER=$TMP/repeat-red-cancel.counter \
REPEAT_TEST_CALLS=$TMP/repeat-red-cancel.calls \
REPEAT_TEST_WAIT_PREFIX=$repeat_red_cancel_prefix \
REPEAT_TEST_WAIT_AT=2 \
REPEAT_TEST_DIFF_WAIT_PREFIX= \
REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
REPEAT_TEST_ORPHAN_PID= \
REPEAT_TEST_ORPHAN_REAPED= \
OCANNL_TOOL_TEST_RUNS=$repeat_red_cancel_runs \
PATH=$repeat_bin:$PATH \
  "$repeat_root/tools/test-run.sh" repeat 3 build @cheap \
  >"$TMP/repeat-red-cancel.out" 2>"$TMP/repeat-red-cancel.err" &
repeat_pid=$!
if ! await_fixture_ready "$repeat_red_cancel_prefix.ready"; then
  report 1 "repeat: earlier failure survives later cancellation" \
    "setup timeout waiting for iteration two's readiness marker"
  repeat_abandon "$repeat_red_cancel_prefix"
  harness_abandon "a repeat fixture never became ready"
  return
fi
red_cancel_stop=$(OCANNL_TOOL_TEST_RUNS=$repeat_red_cancel_runs \
  "$repeat_root/tools/test-run.sh" stop last 2>"$TMP/repeat-red-cancel-stop.err")
red_cancel_stop_rc=$?
touch "$repeat_red_cancel_prefix.release"
wait "$repeat_pid"
repeat_red_cancel_rc=$?
repeat_pid=
repeat_red_cancel_dir=$(OCANNL_TOOL_TEST_RUNS="$repeat_red_cancel_runs" "$repeat_root/tools/test-run.sh" paths run last 2>/dev/null)
if [ "$red_cancel_stop_rc" = 0 ] \
   && grep -q '^sent TERM to the repeat coordinator; ' <<<"$red_cancel_stop" \
   && [ "$repeat_red_cancel_rc" = 7 ] \
   && [ "$(cat "$repeat_red_cancel_dir/exit" 2>/dev/null)" = 7 ] \
   && grep -q '^repeat result: CANCELLED -- completed 2 of 3 iterations$' "$TMP/repeat-red-cancel.out"; then
  report 0 "repeat: earlier failure survives later cancellation"
else
  report 1 "repeat: earlier failure survives later cancellation" \
    "stop $red_cancel_stop_rc; repeat $repeat_red_cancel_rc: $(cat "$TMP/repeat-red-cancel.out")"
fi

# Kill the first capped supervisor from inside its Dune child, leaving that
# child/group alive. Iteration two refuses to pass unless the coordinator's
# identity-verified reap completed first.
repeat_orphan_runs=$TMP/repeat-runs-orphan
repeat_orphan_marker=$TMP/repeat-orphan-reaped
repeat_orphan_pid_file=$TMP/repeat-orphan-pid
mkdir -p "$repeat_orphan_runs"
: >"$TMP/repeat-orphan.counter"
: >"$TMP/repeat-orphan.calls"
REPEAT_TEST_MODE=orphan_first \
REPEAT_TEST_COUNTER=$TMP/repeat-orphan.counter \
REPEAT_TEST_CALLS=$TMP/repeat-orphan.calls \
REPEAT_TEST_WAIT_PREFIX= \
REPEAT_TEST_WAIT_AT= \
REPEAT_TEST_DIFF_WAIT_PREFIX= \
REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
REPEAT_TEST_ORPHAN_PID=$repeat_orphan_pid_file \
REPEAT_TEST_ORPHAN_REAPED=$repeat_orphan_marker \
OCANNL_TOOL_TEST_RUNS=$repeat_orphan_runs \
PATH=$repeat_bin:$PATH \
  "$repeat_root/tools/test-run.sh" repeat 2 build @cheap \
  >"$TMP/repeat-orphan.out" 2>"$TMP/repeat-orphan.err"
repeat_orphan_rc=$?
repeat_orphan_dir=$(OCANNL_TOOL_TEST_RUNS="$repeat_orphan_runs" "$repeat_root/tools/test-run.sh" paths run last 2>/dev/null)
orphan_pid=$(cat "$repeat_orphan_pid_file" 2>/dev/null)
if [ "$repeat_orphan_rc" = 137 ] \
   && [ -e "$repeat_orphan_marker" ] \
   && [ "$(cat "$repeat_orphan_dir/iteration-2/exit" 2>/dev/null)" = 0 ] \
   && grep -q '^repeat: iteration group .* survived its supervisor; reaping before reuse$' "$TMP/repeat-orphan.out"; then
  report 0 "repeat: surviving iteration group is reaped before reuse"
else
  report 1 "repeat: surviving iteration group is reaped before reuse" \
    "exit $repeat_orphan_rc; marker=$([ -e "$repeat_orphan_marker" ] && echo yes || echo no); output: $(cat "$TMP/repeat-orphan.out")"
fi
if [ -n "$orphan_pid" ] && kill -0 "$orphan_pid" 2>/dev/null; then
  kill -KILL -- "-$orphan_pid" 2>/dev/null
  kill -KILL "$orphan_pid" 2>/dev/null
fi

# A Dune action can leave its recorded process group with setsid. The FIFO
# writer inherited from the launch must still expose that survivor and refuse
# the shared build before iteration two, even though the group reap sees no
# reachable original group. Releasing the fixture afterwards also proves the
# refusal retained (rather than deleted) its build context while it was live.
repeat_escape_runs=$TMP/repeat-runs-session-escape
escape_release=$TMP/repeat-session-escape.release
escape_pid_file=$TMP/repeat-session-escape.pid
mkdir -p "$repeat_escape_runs"
: >"$TMP/repeat-session-escape.counter"
: >"$TMP/repeat-session-escape.calls"
if REPEAT_TEST_MODE=session_escape \
   REPEAT_TEST_COUNTER=$TMP/repeat-session-escape.counter \
   REPEAT_TEST_CALLS=$TMP/repeat-session-escape.calls \
   REPEAT_TEST_WAIT_PREFIX= \
   REPEAT_TEST_WAIT_AT= \
   REPEAT_TEST_DIFF_WAIT_PREFIX= \
   REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
   REPEAT_TEST_ORPHAN_PID= \
   REPEAT_TEST_ORPHAN_REAPED= \
   REPEAT_TEST_ESCAPE_PID=$escape_pid_file \
   REPEAT_TEST_ESCAPE_RELEASE=$escape_release \
   OCANNL_TOOL_TEST_RUNS=$repeat_escape_runs \
   PATH=$repeat_bin:$PATH \
     "$repeat_root/tools/test-run.sh" repeat 2 build @cheap \
     >"$TMP/repeat-session-escape.out" 2>"$TMP/repeat-session-escape.err"; then
  repeat_escape_rc=0
else
  repeat_escape_rc=$?
fi
repeat_escape_dir=$(OCANNL_TOOL_TEST_RUNS="$repeat_escape_runs" "$repeat_root/tools/test-run.sh" paths run last 2>/dev/null)
escape_pid=$(cat "$escape_pid_file" 2>/dev/null)
escape_pgid=$(ppgid "$escape_pid")
recorded_pgid=$(cat "$repeat_escape_dir/iteration-1/pgid" 2>/dev/null)
if [ "$repeat_escape_rc" = 2 ] \
   && [ -n "$escape_pid" ] && kill -0 "$escape_pid" 2>/dev/null \
   && [ -n "$escape_pgid" ] && [ "$escape_pgid" != "$recorded_pgid" ] \
   && [ -d "$repeat_escape_dir/build" ] \
   && [ ! -d "$repeat_escape_dir/iteration-2" ] \
   && grep -q 'left a session-escaped descendant; refusing to reuse' \
        "$TMP/repeat-session-escape.err"; then
  report 0 "repeat: a session-escaped descendant blocks build reuse"
else
  report 1 "repeat: a session-escaped descendant blocks build reuse" \
    "exit $repeat_escape_rc; pid=${escape_pid:-missing}; escaped-pgid=${escape_pgid:-missing}; recorded-pgid=${recorded_pgid:-missing}; stderr=$(cat "$TMP/repeat-session-escape.err")"
fi
touch "$escape_release"
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
  kill -0 "$escape_pid" 2>/dev/null || break
  sleep 0.1
done
if kill -0 "$escape_pid" 2>/dev/null; then kill -KILL "$escape_pid" 2>/dev/null; fi
escape_pid=
escape_release=

# Every step is one launch (repeat_launch), so the bracket is: the loop refuses a cancelled
# launch right before calling it, and the launch rechecks right after starting the supervisor.
sed -n '/^  repeat_launch() {/,/^  }/p' "$repeat_src" >"$TMP/repeat-launch.sh"
call_line=$(grep -n '^    repeat_launch "$iter" "iteration $i"$' "$repeat_src" | head -1 | cut -d: -f1)
pre_launch_line=$(grep -n '^    \[ -z "$repeat_cancelled" \] || break$' "$repeat_src" | cut -d: -f1 |
  awk -v call="${call_line:-0}" '$1 < call { last = $1 } END { if (last) print last }')
launch_line=$(grep -n '^      perl -e "$supervisor_perl" -- "$cap" "${step_cmd\[@\]}" \\$' "$TMP/repeat-launch.sh" | head -1 | cut -d: -f1)
supervisor_line=$(grep -n '^    repeat_sup=\$!$' "$TMP/repeat-launch.sh" | cut -d: -f1)
post_launch_line=$(grep -n '^    \[ -z "$repeat_cancelled" \] || kill "-\$repeat_cancelled" "\$repeat_sup" 2>/dev/null$' "$TMP/repeat-launch.sh" | cut -d: -f1)
if [ -n "$pre_launch_line" ] && [ -n "$call_line" ] && [ -n "$launch_line" ] \
   && [ -n "$supervisor_line" ] && [ -n "$post_launch_line" ] \
   && [ "$pre_launch_line" -lt "$call_line" ] \
   && [ "$launch_line" -lt "$supervisor_line" ] \
   && [ "$supervisor_line" -lt "$post_launch_line" ]; then
  report 0 "repeat: cancellation brackets supervisor launch"
else
  report 1 "repeat: cancellation brackets supervisor launch" \
    "pre=${pre_launch_line:-missing} call=${call_line:-missing} launch=${launch_line:-missing} supervisor=${supervisor_line:-missing} post=${post_launch_line:-missing}"
fi

clear_supervisor_line=$(grep -n '^    repeat_sup=$' "$TMP/repeat-launch.sh" | tail -1 | cut -d: -f1)
reap_group_line=$(grep -n '^    reap_repeat_group "$sdir"$' "$TMP/repeat-launch.sh" | cut -d: -f1)
if [ -n "$clear_supervisor_line" ] && [ -n "$reap_group_line" ] \
   && [ "$clear_supervisor_line" -lt "$reap_group_line" ]; then
  report 0 "repeat: dead supervisor pid is cleared before group reap"
else
  report 1 "repeat: dead supervisor pid is cleared before group reap" \
    "clear=${clear_supervisor_line:-missing} reap=${reap_group_line:-missing}"
fi

sed -n '/^  reap_repeat_group() {/,/^  }/p' "$repeat_src" >"$TMP/reap-repeat-group.sh"
sed -n '/^    if ! group_identity_matches "$iter_dir"; then$/,/^    kill -KILL/p' \
  "$TMP/reap-repeat-group.sh" >"$TMP/reap-before-kill.sh"
if grep -q 'kill -0 -- "-\$pg"' "$TMP/reap-repeat-group.sh" \
   && grep -q 'group_alive "$pg" || return 0' "$TMP/reap-repeat-group.sh" \
   && ! grep -q 'group_alive' "$TMP/reap-before-kill.sh" \
   && grep -B6 'kill -KILL -- "-\$pg"' "$TMP/reap-repeat-group.sh" \
        | grep -q 'leaderless iteration group \$pg survived TERM' \
   && grep -q 'leaderless iteration group \$pg survived KILL' "$TMP/reap-repeat-group.sh"; then
  report 0 "repeat: orphan reap fails closed after TERM and accepts post-KILL zombies"
else
  report 1 "repeat: orphan reap fails closed after TERM and accepts post-KILL zombies" \
    "$(tr '\n' ';' <"$TMP/reap-repeat-group.sh")"
fi

repeat_probe repeat-identical stable 3 build @cheap
repeat_elapsed=$(cat "$repeat_dir/elapsed" 2>/dev/null)
if [[ $repeat_elapsed =~ ^[0-9]+$ ]]; then
  report 0 "repeat: the set publishes elapsed seconds"
else
  report 1 "repeat: the set publishes elapsed seconds" "elapsed='$repeat_elapsed' in $repeat_dir"
fi
if [ "$repeat_rc" = 0 ] && grep -q '^repeat result: IDENTICAL -- ' <<<"$repeat_out" \
   && [ "$(cat "$TMP/repeat-identical.counter")" = 3 ] \
   && [ "$(grep -c '^clean ' "$TMP/repeat-identical.calls")" = 3 ] \
   && [ "$(grep -c -- '--force' "$TMP/repeat-identical.calls")" = 3 ] \
   && [ "$(grep -c -- '--cache=disabled' "$TMP/repeat-identical.calls")" = 3 ] \
   && [ "$(grep -c -- '--build-dir=' "$TMP/repeat-identical.calls")" = 6 ] \
   && [ -n "$repeat_dir" ] \
   && [ ! -e "$repeat_dir/build" ] \
   && [ "$(find "$repeat_dir" \( -name stdout -o -name stderr \) | wc -l | tr -d ' ')" = 6 ]; then
  report 0 "repeat: identical forced runs retain every stdout/stderr"
else
  report 1 "repeat: identical forced runs retain every stdout/stderr" \
    "exit $repeat_rc; output: ${repeat_out:-<nothing>}; stderr: $(cat "$TMP/repeat-identical.err")"
fi

repeat_probe repeat-stdout stdout 3 build @cheap
if [ "$repeat_rc" = 1 ] && grep -q '^repeat result: DIFFERING -- ' <<<"$repeat_out" \
   && grep -qxF 'repeat: stdout: 3 version(s); 2 of 3 iterations differ from iteration 1' <<<"$repeat_out" \
   && grep -qxF 'repeat: failures: 0 of 3 iteration(s) exited nonzero' <<<"$repeat_out" \
   && [ "$(cd "$repeat_dir/diffs" && echo *)" = '1-2.stdout 1-3.stdout' ] \
   && grep -qxF '+stdout 3' "$repeat_dir/diffs/1-3.stdout"; then
  report 0 "repeat: stdout drift is red, each distinct content diffed once"
else
  report 1 "repeat: stdout drift is red, each distinct content diffed once" \
    "exit $repeat_rc; diffs: $(ls "$repeat_dir/diffs" 2>&1 | tr '\n' ' '); output: ${repeat_out:-<nothing>}"
fi

repeat_probe repeat-minority fail_first 4 build @cheap
if [ "$repeat_rc" = 7 ] \
   && grep -qF 'repeat result: DIFFERING -- stdout or exit status moved: 1 of 4 iterations differ from iteration 2' <<<"$repeat_out" \
   && [ "$(cd "$repeat_dir/diffs" && echo *)" = '2-1.exit 2-1.stderr 2-1.stdout' ] \
   && [ "$(cat "$repeat_dir/versions")" = "$(printf '%s\t%s\t%s\t%s\n' stdout 1 1 1 stdout 2 3 '2 3 4' \
        exit 1 1 1 exit 2 3 '2 3 4' stderr 1 1 1 stderr 2 3 '2 3 4')" ]; then
  report 0 "repeat: the reference is the first iteration of the commonest behaviour"
else
  report 1 "repeat: the reference is the first iteration of the commonest behaviour" \
    "exit $repeat_rc; versions: $(cat "$repeat_dir/versions" 2>&1); output: ${repeat_out:-<nothing>}"
fi

repeat_probe repeat-stderr stderr 3 build @cheap
if [ "$repeat_rc" = 0 ] && grep -q '^repeat result: STDERR-ONLY -- ' <<<"$repeat_out" \
   && [ -s "$repeat_dir/diffs/1-2.stderr" ]; then
  report 0 "repeat: stderr-only drift is distinct and diagnostic-green"
else
  report 1 "repeat: stderr-only drift is distinct and diagnostic-green" \
    "exit $repeat_rc; output: ${repeat_out:-<nothing>}"
fi

repeat_probe repeat-red fail 2 build @cheap
if [ "$repeat_rc" = 7 ] && grep -q '^repeat result: IDENTICAL -- ' <<<"$repeat_out" \
   && grep -q '^repeat:   (no test named; .*): 2 of 2$' <<<"$repeat_out"; then
  report 0 "repeat: a repeatable red dune leg keeps its exit code"
else
  report 1 "repeat: a repeatable red dune leg keeps its exit code" \
    "expected exit 7; got $repeat_rc; output: ${repeat_out:-<nothing>}"
fi

repeat_probe repeat-alone stable --alone 2 build @cheap
if [ "$repeat_rc" = 0 ] && [ "$(grep -c -- '-j 1' "$TMP/repeat-alone.calls")" = 2 ] \
   && grep -q 'iteration 1/2 -- dune (alone, -j 1)' <<<"$repeat_out"; then
  report 0 "repeat: --alone serializes every dune iteration"
else
  report 1 "repeat: --alone serializes every dune iteration" \
    "exit $repeat_rc; calls: $(tr '\n' ';' <"$TMP/repeat-alone.calls"); output: ${repeat_out:-<nothing>}"
fi

# The first `--` belongs to Dune, not to repeat. The trailing --force is a
# program argument on purpose: this fails if isolation flags are appended at
# the end or if the splice mistakes a later option-looking argument for Dune's.
repeat_probe repeat-separator stable 2 exec ./prog.exe -- alpha --force
if [ "$repeat_rc" = 0 ] \
   && [ "$(grep -c '^exec ./prog.exe --force --cache=disabled --build-dir=.* -- alpha --force$' \
          "$TMP/repeat-separator.calls")" = 2 ]; then
  report 0 "repeat: isolation flags precede Dune's argument separator"
else
  report 1 "repeat: isolation flags precede Dune's argument separator" \
    "exit $repeat_rc; calls: $(tr '\n' ';' <"$TMP/repeat-separator.calls")"
fi

# An active repeat must replace `last`, and stop must signal the OUTER
# coordinator so it records cancellation and refuses to start iteration two.
repeat_stop_runs=$TMP/repeat-runs-stop
repeat_stop_prefix=$TMP/repeat-stop
mkdir -p "$repeat_stop_runs"
: >"$TMP/repeat-stop.counter"
: >"$TMP/repeat-stop.calls"
REPEAT_TEST_MODE=stable \
REPEAT_TEST_COUNTER=$TMP/repeat-stop.counter \
REPEAT_TEST_CALLS=$TMP/repeat-stop.calls \
REPEAT_TEST_WAIT_PREFIX=$repeat_stop_prefix \
OCANNL_TOOL_TEST_RUNS=$repeat_stop_runs \
PATH=$repeat_bin:$PATH \
  "$repeat_root/tools/test-run.sh" repeat 3 build @cheap \
  >"$TMP/repeat-stop.out" 2>"$TMP/repeat-stop.err" &
repeat_pid=$!
if ! await_fixture_ready "$repeat_stop_prefix.ready"; then
  report 1 "repeat: last resolves active state and stop cancels the whole set" \
    "setup timeout waiting for iteration one's readiness marker"
  repeat_abandon "$repeat_stop_prefix"
  harness_abandon "a repeat fixture never became ready"
  return
fi
status_out=$(OCANNL_TOOL_TEST_RUNS=$repeat_stop_runs \
  "$repeat_root/tools/test-run.sh" status last 2>"$TMP/repeat-stop-status.err")
status_rc=$?
stop_out=$(OCANNL_TOOL_TEST_RUNS=$repeat_stop_runs \
  "$repeat_root/tools/test-run.sh" stop last 2>"$TMP/repeat-stop-stop.err")
stop_rc=$?
touch "$repeat_stop_prefix.release"
wait "$repeat_pid"
repeat_stop_rc=$?
repeat_pid=
if [ "$status_rc" = 3 ] && grep -q '^running: ' <<<"$status_out" \
   && [ "$stop_rc" = 0 ] && grep -q '^sent TERM to the repeat coordinator; ' <<<"$stop_out" \
   && [ "$repeat_stop_rc" = 143 ] \
   && [ "$(cat "$TMP/repeat-stop.counter")" = 1 ] \
   && grep -q '^repeat result: CANCELLED -- completed 1 of 3 iterations$' "$TMP/repeat-stop.out"; then
  report 0 "repeat: last resolves active state and stop cancels the whole set"
else
  report 1 "repeat: last resolves active state and stop cancels the whole set" \
    "status $status_rc: ${status_out:-<nothing>}; stop $stop_rc: ${stop_out:-<nothing>}; repeat $repeat_stop_rc: $(cat "$TMP/repeat-stop.out")"
fi

# Keep the signal traps armed after the iteration loop: this fixture gives the
# repeat its own process group, blocks inside the first diff, then
# sends TERM to the WHOLE group. The diff dies from that same signal; the exit
# finalizer must still turn the coordinator's trapped cancellation into an
# atomic verdict.
repeat_finalize_runs=$TMP/repeat-runs-finalize
repeat_finalize_prefix=$TMP/repeat-finalize
mkdir -p "$repeat_finalize_runs"
: >"$TMP/repeat-finalize.counter"
: >"$TMP/repeat-finalize.calls"
REPEAT_TEST_MODE=stdout \
REPEAT_TEST_COUNTER=$TMP/repeat-finalize.counter \
REPEAT_TEST_CALLS=$TMP/repeat-finalize.calls \
REPEAT_TEST_WAIT_PREFIX= \
REPEAT_TEST_DIFF_WAIT_PREFIX=$repeat_finalize_prefix \
REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
OCANNL_TOOL_TEST_RUNS=$repeat_finalize_runs \
PATH=$repeat_bin:$PATH \
  perl -MPOSIX -e 'POSIX::setpgid(0, 0); exec @ARGV' \
  "$repeat_root/tools/test-run.sh" repeat 2 build @cheap \
  >"$TMP/repeat-finalize.out" 2>"$TMP/repeat-finalize.err" &
repeat_pid=$!
if ! await_fixture_ready "$repeat_finalize_prefix.ready"; then
  report 1 "repeat: cancellation during finalization still publishes a verdict" \
    "setup timeout waiting for the comparison readiness marker"
  repeat_abandon "$repeat_finalize_prefix"
  harness_abandon "a repeat fixture never became ready"
  return
fi
kill -TERM -- "-$repeat_pid" 2>"$TMP/repeat-finalize-kill.err"
finalize_kill_rc=$?
wait "$repeat_pid"
repeat_finalize_rc=$?
repeat_pid=
repeat_finalize_dir=$(OCANNL_TOOL_TEST_RUNS="$repeat_finalize_runs" "$repeat_root/tools/test-run.sh" paths run last 2>/dev/null)
if [ "$finalize_kill_rc" = 0 ] \
   && [ "$repeat_finalize_rc" = 143 ] \
   && [ -n "$repeat_finalize_dir" ] \
   && [ "$(cat "$repeat_finalize_dir/exit" 2>/dev/null)" = 143 ] \
   && grep -q '^repeat result: CANCELLED -- completed 2 of 2 iterations$' "$TMP/repeat-finalize.out"; then
  report 0 "repeat: cancellation during finalization still publishes a verdict"
else
  report 1 "repeat: cancellation during finalization still publishes a verdict" \
    "group kill $finalize_kill_rc: $(cat "$TMP/repeat-finalize-kill.err"); repeat $repeat_finalize_rc: $(cat "$TMP/repeat-finalize.out")"
fi

# The stored cap belongs to ONE iteration. Drive `wait` against a fabricated
# live coordinator and a no-op sleep until its default deadline expires: cap 2
# across 3 iterations must report 126 seconds, not the old single-cap 122.
wait_runs=$TMP/repeat-runs-wait-budget
wait_dir=$wait_runs/20000101T000000Z-1
mkdir -p "$wait_dir" "$TMP/wait-bin"
wait_dir_real=$(cd "$wait_dir" && pwd -P)
printf 'build @cheap\n' >"$wait_dir/cmd"
printf '2\n' >"$wait_dir/cap"
printf 'repeat\n' >"$wait_dir/mode"
printf '3\n' >"$wait_dir/repeats"
printf '%s\n' "$$" >"$wait_dir/pid"
ps_token "$$" >"$wait_dir/ptoken"
: >"$wait_dir/log"
cat >"$TMP/wait-bin/sleep" <<'EOF'
#!/bin/sh
printf '%s\n' "$1" >>"$REPEAT_TEST_SLEEP_CALLS"
EOF
chmod +x "$TMP/wait-bin/sleep"
: >"$TMP/repeat-wait-sleeps"
wait_out=$(REPEAT_TEST_SLEEP_CALLS=$TMP/repeat-wait-sleeps \
  OCANNL_TOOL_TEST_RUNS=$wait_runs PATH=$TMP/wait-bin:$PATH \
  "$repeat_root/tools/test-run.sh" wait "$wait_dir" 2>"$TMP/repeat-wait.err")
wait_rc=$?
if [ "$wait_rc" = 124 ] \
   && grep -q "^wait timed out after 126s: $wait_dir_real$" <<<"$wait_out" \
   && [ "$(wc -l <"$TMP/repeat-wait-sleeps" | tr -d ' ')" = 26 ]; then
  report 0 "repeat: wait default covers every per-iteration cap"
else
  report 1 "repeat: wait default covers every per-iteration cap" \
    "exit $wait_rc; sleeps $(tr '\n' ',' <"$TMP/repeat-wait-sleeps"); output: ${wait_out:-<nothing>}"
fi
}
harness_leg_run '9-25: repeat mode #repeat' leg_9_25

shared_through native

# `repeat` has its own vocabulary and the same trap: N refused iterations are
# byte-identical, so an unguarded set would report IDENTICAL over nothing.
# One iteration decides it (every iteration runs the same argv), the set stops
# there, the coordinator exits 2 over a recorded 1, and `wait` on the set
# digests it under the same verdict. The control: a merely red iteration is
# still repeated in full, with dune's status.
leg_38() {
repeat_probe repeat-refused usage_option 3 build @cheap
repeat_refused_label="repeat stops after a refused first iteration and exits 2 over a recorded 1"
if [ "$repeat_rc" = 2 ] && [ "$(cat "$TMP/repeat-refused.counter")" = 1 ] \
   && [ "$(cat "$repeat_dir/exit" 2>/dev/null)" = 1 ] \
   && case $repeat_out in
        *"repeat result: INVOCATION REFUSED"*"dune said:"*"  dune: unknown option '--frobnicate'."*) true ;;
        *) false ;;
      esac; then
  argv_runs=$TMP/repeat-runs-repeat-refused argv_probe repeat-refused-wait wait last
  argv_runs=
  if [ "$argv_rc" = 2 ] && case $argv_out in *"$refused_verdict"*) true ;; *) false ;; esac; then
    report 0 "$repeat_refused_label"
  else
    report 1 "$repeat_refused_label" "wait last on the set: exit $argv_rc; stdout: $argv_out"
  fi
else
  report 1 "$repeat_refused_label" \
    "exit $repeat_rc; iterations $(cat "$TMP/repeat-refused.counter"); recorded $(cat "$repeat_dir/exit" 2>/dev/null); stdout: $repeat_out"
fi
stage_tool_script "$repeat_root" ci-failed-rules.sh || { harness_abandon "$stage_error"; return; }
repeat_probe repeat-red-error red 2 build @cheap
if [ "$repeat_rc" = 1 ] && [ "$(cat "$TMP/repeat-red-error.counter")" = 2 ] \
   && case $repeat_out in
        *"INVOCATION REFUSED"*) false ;;
        *"repeat:   test/operations/fixture.ml:3  compile error: 2 of 2"$'\n'*"repeat result: IDENTICAL"*) true ;;
        *) false ;;
      esac; then
  report 0 "repeat: a red iteration is repeated in full and keeps dune's status"
else
  report 1 "repeat: a red iteration is repeated in full and keeps dune's status" \
    "exit $repeat_rc; iterations $(cat "$TMP/repeat-red-error.counter"); stdout: $repeat_out"
fi
}
harness_leg_run '38: repeat stops after a refused first iteration #repeat' leg_38

shared_through renamed_dune
leg_83() {
rb_label="repeat bounds: a test past the per-test cap ends the set as TIMEOUT naming it, a wedged device ends it as DEVICE UNHEALTHY; inside the cap, an answering device and a CPU batch's default do not"
renamed_dune_readable
rb_detail=
if [ -z "${test_cap_named_ok:-}" ]; then
  skip "$rb_label" "a process renamed through \$0 does not read back as dune in ps here"
else
  export REPEAT_TEST_ACTION_PID=$TMP/rb-action.pid
  rb_start=$SECONDS
  argv_mode=action argv_probe rb-hung repeat --test-cap 2 3 build @cheap
  rb_took=$((SECONDS - rb_start))
  rb_action=$(cat "$REPEAT_TEST_ACTION_PID" 2>/dev/null)
  { [ "$argv_rc" = 142 ] &&
    grep -qF "repeat result: TIMEOUT -- in iteration 1 a test outlived the per-test cap (sleep 60), and the set stopped there (1 of 3 iterations started)" <<<"$argv_out"; } ||
    rb_detail="hung: exit $argv_rc (want 142): $argv_out"
  [ -n "$rb_detail" ] || [ "$rb_took" -lt 20 ] || rb_detail="hung: the set took ${rb_took}s under a 2s test cap"
  [ -n "$rb_detail" ] || [ "$(grep -c '^clean ' "$TMP/rb-hung.calls")" = 1 ] ||
    rb_detail="hung: the set went on past the hung iteration: $(cat "$TMP/rb-hung.calls")"
  [ -n "$rb_detail" ] || [ -n "$rb_action" ] || rb_detail="hung: the test never started"
  if [ -z "$rb_detail" ]; then
    case $(pstate "$rb_action") in
      '' | Z) ;;
      *) rb_detail="hung: the test (pid $rb_action) survived the set"; kill -KILL "$rb_action" 2>/dev/null ;;
    esac
  fi
  [ -n "$rb_detail" ] || grep -q "^test-run: per-test cap: pid $rb_action has run" "$argv_dir/iteration-1/stdout" ||
    rb_detail="hung: the iteration's output does not name the test: $(cat "$argv_dir/iteration-1/stdout")"
  # The run's digest reads the record the iteration left, as for a run's own.
  if [ -z "$rb_detail" ]; then
    rb_status=$(OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-rb-hung "$repeat_root/tools/test-run.sh" status last 2>&1)
    case $rb_status in
      *"verdict: TIMEOUT (a test outlived the per-test cap; run was killed, not judged) (exit 142)"*"hung test: sleep 60"*) ;;
      *) rb_detail="hung: the digest does not read the record: $rb_status" ;;
    esac
  fi
  [ -n "$rb_detail" ] ||
    OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-rb-hung "$repeat_root/tools/test-run.sh" idle >/dev/null 2>&1 ||
    rb_detail="hung: the worktree is not idle after the set"
  # Inside the cap, every iteration runs and the set compares as before.
  if [ -z "$rb_detail" ]; then
    REPEAT_TEST_ACTION_SECS=1 argv_mode=action argv_probe rb-inside repeat --test-cap 4 2 build @cheap
    { [ "$argv_rc" = 0 ] && grep -q '^repeat result: IDENTICAL -- ' <<<"$argv_out" &&
      [ ! -e "$argv_dir/test-cap" ]; } || rb_detail="inside: exit $argv_rc: $argv_out"
  fi
  # The default is run's: 1500s for a GPU batch (resolved here under the fake slot), said in the
  # log; none for a CPU one. OCANNL_TOOL_PER_TEST_CAP is explicit, and on a GPU batch the hung test
  # is blamed on the device.
  if [ -z "$rb_detail" ]; then
    REPEAT_TEST_ACTION_SECS=1 argv_mode=action slot_probe rb-gpu-default hold hip cc repeat 2 build @cheap
    { [ "$argv_rc" = 0 ] && [ -z "$slot_calls" ] &&
      grep -qF "test-run: repeat: per-test cap: 1500s for each process dune starts (the default for a GPU batch)" "$argv_dir/log"; } ||
      rb_detail="gpu default: exit $argv_rc; slot calls: ${slot_calls:-<none>}; log: $(cat "$argv_dir/log")"
  fi
  if [ -z "$rb_detail" ]; then
    REPEAT_TEST_ACTION_SECS=1 argv_mode=action slot_probe rb-cpu-default hold cc cc repeat 2 build @cheap
    { [ "$argv_rc" = 0 ] && grep -qF "test-run: repeat: per-test cap: none (no default: a CPU batch)" "$argv_dir/log"; } ||
      rb_detail="cpu default: exit $argv_rc; log: $(cat "$argv_dir/log")"
  fi
  if [ -z "$rb_detail" ]; then
    OCANNL_TOOL_PER_TEST_CAP=2 argv_mode=action slot_probe rb-gpu-hung hold hip cc repeat 2 build @cheap
    { [ "$argv_rc" = 142 ] && grep -q "a wedged device hangs every test after it" "$argv_dir/iteration-1/stdout"; } ||
      rb_detail="gpu hung: exit $argv_rc: $argv_out"
    rb_action=$(cat "$REPEAT_TEST_ACTION_PID" 2>/dev/null)
    case $(pstate "${rb_action:-0}") in
      '' | Z) ;;
      *) kill -KILL "$rb_action" 2>/dev/null
         [ -n "$rb_detail" ] || rb_detail="gpu hung: the test (pid $rb_action) survived the set" ;;
    esac
  fi
  unset REPEAT_TEST_ACTION_PID
  # The device probe: a query that never answers ends the set before the first iteration's dune
  # -- its clean included -- and one that answers lets each iteration run, asked once each.
  if [ -z "$rb_detail" ]; then
    probe_hang_run pid rb-probe-hang hip cc hip "" repeat 3 build @cheap
    { [ "$argv_rc" = 69 ] && [ -z "$argv_calls" ] && [ "$(grep -c . "$TMP/rb-probe-hang.probe")" = 1 ] &&
      grep -qF "repeat result: DEVICE UNHEALTHY -- iteration 1's device probe got no answer, and the set stopped there (1 of 3 iterations started)" <<<"$argv_out" &&
      grep -qF "hip: NO ANSWER within ${probe_cap}s" "$argv_dir/device-probe"; } ||
      rb_detail="probe hang: exit $argv_rc; dune calls: ${argv_calls:-<none>}; probes: $probe_calls; output: $argv_out"
    rb_probe_pid=$(cat "$TMP/rb-probe-hang.probe.pid" 2>/dev/null)
    [ -n "$rb_detail" ] || [ -n "$rb_probe_pid" ] ||
      rb_detail="probe hang: the stand-in recorded no pid within ${probe_cap}s"
    case ${rb_probe_pid:+$(pstate "$rb_probe_pid")} in
      '' | Z) ;;
      *) kill -KILL "$rb_probe_pid" 2>/dev/null
         [ -n "$rb_detail" ] || rb_detail="probe hang: the query (pid $rb_probe_pid) survived its bound" ;;
    esac
  fi
  if [ -z "$rb_detail" ]; then
    probe_run rb-probe-answer hip cc "" "" repeat 2 build @cheap
    { [ "$argv_rc" = 0 ] && grep -q '^repeat result: IDENTICAL -- ' <<<"$argv_out" &&
      [ "$(grep -c '^clean ' "$TMP/rb-probe-answer.calls")" = 2 ] &&
      [ "$(grep -c . "$TMP/rb-probe-answer.probe")" = 2 ] &&
      grep -qF "hip: answered in" "$argv_dir/iteration-2/device-probe"; } ||
      rb_detail="probe answer: exit $argv_rc; dune calls: ${argv_calls:-<none>}; probes: $probe_calls; output: $argv_out"
  fi
  # A resolution the cap cuts short runs no iteration and keeps the cap's status: TIMEOUT, 142,
  # never a usage error (local Codex review).
  if [ -z "$rb_detail" ]; then
    FAKE_REACH_SLEEP=5 slot_probe rb-resolve-cap hold hip cc repeat --cap 1 2 build @cheap
    rb_status=$(OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-rb-resolve-cap "$repeat_root/tools/test-run.sh" status last 2>&1)
    { [ "$argv_rc" = 142 ] && [ -z "$argv_calls" ] &&
      grep -qF "the bounds were not resolved (exit 142" <<<"$argv_out" &&
      grep -qF "verdict: TIMEOUT (cap expired; run was killed, not judged) (exit 142)" <<<"$rb_status"; } ||
      rb_detail="resolution past the cap: exit $argv_rc; dune calls: ${argv_calls:-<none>}; output: $argv_out; status: $rb_status"
  fi
  if [ -z "$rb_detail" ]; then report 0 "$rb_label"; else report 1 "$rb_label" "$rb_detail"; fi
fi
}
harness_leg_run '83: repeat has both bounds #repeat' leg_83

# ---------------------------------------------------------------------------
# Leg 85: zombie-only groups under a parent that reaps no orphans (gh-ocannl-1376)
# ---------------------------------------------------------------------------
# Three review rounds of staging#1172 each found a process group holding nothing
# but zombies, left behind by a `repeat` whose members outlived their parents,
# that reap_repeat_group refused (exit 2) where the set should have kept its
# verdict: the iteration shell dying on the supervisor's TERM before its
# per-test-cap watcher, and the bounds resolution's process-substitution child,
# which its shell never reaps. Each reproduced only in the reviewer's container,
# whose PID 1 never reaps orphans; macOS and the Ubuntu runners do, and the
# zombie is gone before anything looks. So these runs go through a stand-in for
# that PID 1: a Linux child subreaper (prctl PR_SET_CHILD_SUBREAPER) that waits
# for its own child only, so every orphan handed to it stays a zombie in the
# group it left. When its child exits it records what it holds, KILLs
# anything still live (a leak, which fails the case), and only then reaps all
# of it, so its zombies never outlive the harness. Under it, `repeat` past
# the per-test cap keeps TIMEOUT (142), a GPU batch's set (resolved bounds, the
# default cap) passes, and `run` keeps its verdict both ways: nothing is
# refused, and across the cases the stand-in must have held a zombie, or it
# reproduced nothing. The negative controls take out the two fixes -- the
# iteration shell's reaping trap, the resolution's inert-zombie branch -- and
# each set must then be refused, exit 2, under the same stand-in.
#
# Off Linux the leg is not applicable (gh-ocannl-1930): the stand-in is a
# Linux prctl read back through Linux's /proc, and what it stands in for -- a
# container's PID 1 that reaps nothing -- is a Linux arrangement; macOS's PID 1
# reaps every orphan, so no zombie-only group outlives its parent there and no
# coverage is lost. subreaper_kernel_probe prints `absent` when UNAME named a
# kernel other than Linux, and that answer alone makes the leg not applicable:
# a uname that is missing or says nothing leaves the leg to run, or to skip
# (leg 85b is the probe's control). On Linux a missing python3 or a refused
# prctl is still a skip: coverage that host lost.
reap_label="zombie-only groups under a parent that reaps no orphans: repeat keeps TIMEOUT and a GPU set passes, run keeps its verdict, nothing refused"
reap_nc_trap_label="negative control: without the iteration shell's reaping trap, a capped repeat under that parent is refused"
reap_nc_resolve_label="negative control: without the resolution's inert-zombie branch, a GPU set under that parent is refused"
reap_stub=$TMP/subreaper.py
subreaper_write "$reap_stub"
reap_held= reap_got=
reap_case() { # tag want-exit -- argv_probe/slot_probe call...: under the stand-in; 0 iff kept and nothing leaked
  local tag=$1 want=$2
  shift 3
  : >"$TMP/$tag.held"
  fixture_launcher=(python3 "$reap_stub")
  SUBREAPER_RECORD=$TMP/$tag.held "$@"
  fixture_launcher=()
  reap_held="$reap_held$(cat "$TMP/$tag.held")"$'\n'
  reap_got="exit $argv_rc (want $want); held (pid state pgid): $(tr '\n' ';' <"$TMP/$tag.held"); output: $argv_out $argv_err"
  [ "$argv_rc" = "$want" ] || return 1
  if grep -q 'refusing to reuse' <<<"$argv_out$argv_err"; then return 1; fi
  if grep -q ' [^Z] ' "$TMP/$tag.held"; then return 1; fi
}
reap_replace_line() { # INPUT OUTPUT FROM TO
  FROM=$3 TO=$4 perl -ne 'if (index($_, $ENV{FROM}) >= 0) { $n++; print "$ENV{TO}\n"; next }
    print; END { exit($n == 1 ? 0 : 1) }' "$1" >"$2" || return 1
  ! cmp -s "$1" "$2"
}
reap_swap() { # FROM TO: repeat_root's repeat sibling is the shipping one with its one line holding FROM made TO
  reap_replace_line "${SRC%/*}/repeat-steps.sh" "$repeat_root/tools/repeat-steps.sh" "$1" "$2" || return 1
  bash -n "$repeat_root/tools/repeat-steps.sh"
}
reap_refused() { # label: the last case was refused, exit 2, as reap_repeat_group refuses
  if [ "$argv_rc" = 2 ] && grep -q 'refusing to reuse' <<<"$argv_out$argv_err"; then
    report 0 "$1"
  else
    report 1 "$1" "$reap_got"
  fi
}
leg_85() {
local why= detail=
if [ "$(subreaper_kernel_probe uname)" = absent ]; then
  harness_not_applicable "this kernel is $(uname -s), not Linux: it has no child subreaper (prctl PR_SET_CHILD_SUBREAPER) to stand in for a PID 1 that reaps no orphans, the Linux container case this leg pins"
  return
fi
renamed_dune_readable
why=$(subreaper_skip_reason "$(command -v python3 || :)" "$reap_stub")
if [ -z "$why" ] && { [ -z "${test_cap_named_ok:-}" ] || [ "$have_state" != 1 ]; }; then
  why="a process renamed through \$0 does not read back as dune in ps here, or no state reader"
fi
if [ -n "$why" ]; then
  skip "$reap_label" "$why"
  skip "$reap_nc_trap_label" "$why"
  skip "$reap_nc_resolve_label" "$why"
  return
fi
[ -r "${SRC%/*}/repeat-steps.sh" ] || {
  harness_abandon "repeat-steps.sh is not staged beside $SRC; cannot cut leg 85 mutants"
  return
}
reap_held=
export REPEAT_TEST_ACTION_PID=$TMP/reap-action.pid
argv_mode=action reap_case reap-repeat-hung 142 -- argv_probe reap-repeat-hung repeat --test-cap 2 2 build @cheap ||
  detail="repeat past the cap: $reap_got"
if [ -z "$detail" ]; then
  argv_mode=action REPEAT_TEST_ACTION_SECS=1 reap_case reap-repeat-gpu 0 -- \
    slot_probe reap-repeat-gpu hold hip cc repeat 2 build @cheap ||
    detail="a GPU set: $reap_got"
  # ...through the resolution's inert-zombie branch, the shape round 3 found.
  [ -n "$detail" ] || grep -q '^repeat: the resolution left only zombies in group [0-9]*: inert, not reaped$' "$argv_dir/log" ||
    detail="a GPU set: its log does not say the resolution left only zombies: $(cat "$argv_dir/log")"
fi
if [ -z "$detail" ]; then
  argv_mode=action reap_case reap-run-hung 142 -- argv_probe reap-run-hung run --test-cap 2 build @cheap ||
    detail="run past the cap: $reap_got"
fi
if [ -z "$detail" ]; then
  argv_mode=action REPEAT_TEST_ACTION_SECS=1 reap_case reap-run-gpu 0 -- \
    slot_probe reap-run-gpu hold hip cc run build @cheap ||
    detail="a GPU run: $reap_got"
fi
# The stand-in reproduced the shape only if it was handed something to keep.
if [ -z "$detail" ] && ! grep -q ' Z ' <<<"$reap_held"; then
  detail="the stand-in held no zombie in any case: no case met a parent that reaps no orphans"
fi
if [ -z "$detail" ]; then report 0 "$reap_label"; else report 1 "$reap_label" "$detail"; fi
# The controls: the shipping script with one fix taken out, put back after.
if reap_swap '{ kill "$watcher"; wait "$watcher"; } 2>/dev/null; exit 143' '      :'; then
  argv_mode=action reap_case reap-nc-trap 2 -- argv_probe reap-nc-trap repeat --test-cap 2 2 build @cheap
  reap_refused "$reap_nc_trap_label"
else
  report 1 "$reap_nc_trap_label" "the iteration shell's trap could not be taken out of ${SRC%/*}/repeat-steps.sh"
fi
if reap_swap '! group_identity_matches "$resolve_dir" && ! group_alive "$resolve_pg"; then' '     false; then'; then
  argv_mode=action REPEAT_TEST_ACTION_SECS=1 reap_case reap-nc-resolve 2 -- \
    slot_probe reap-nc-resolve hold hip cc repeat 2 build @cheap
  reap_refused "$reap_nc_resolve_label"
else
  report 1 "$reap_nc_resolve_label" "the resolution's inert-zombie branch could not be taken out of ${SRC%/*}/repeat-steps.sh"
fi
cp "${SRC%/*}/repeat-steps.sh" "$repeat_root/tools/repeat-steps.sh"
unset REPEAT_TEST_ACTION_PID
}
harness_leg_run '85: zombie-only groups under a parent that reaps no orphans #repeat' leg_85

leg_85b() {
  local d=$TMP/85b ok=1
  mkdir -p "$d"
  # Stand-ins for the answers a uname gives: Linux, another kernel, nothing, a failure.
  printf '#!/bin/sh\necho Linux\n' >"$d/linux"
  printf '#!/bin/sh\necho Darwin\n' >"$d/darwin"
  printf '#!/bin/sh\nexit 0\n' >"$d/silent"
  printf '#!/bin/sh\necho Darwin\nexit 1\n' >"$d/failing"
  chmod +x "$d/linux" "$d/darwin" "$d/silent" "$d/failing"
  for stand_in in "$d/linux" "$d/silent" "$d/failing" "$d/missing"; do
    [ "$(subreaper_kernel_probe "$stand_in")" != absent ] || ok=0
  done
  [ "$(subreaper_kernel_probe "$d/darwin")" = absent ] || ok=0
  if [ "$ok" = 1 ]; then
    report 0 "85b: only a kernel that named itself, and not as Linux, makes 85 not applicable (negative control)"
  else
    report 1 "85b: only a kernel that named itself, and not as Linux, makes 85 not applicable (negative control)" \
      "the probe answered a Linux, silent, failing or missing uname as absent, or a Darwin one as present"
  fi
}
harness_leg_run '85b: only a kernel that named itself, and not as Linux, makes 85 not applicable #repeat' leg_85b

leg_85c() {
  local d=$TMP/85c missing refused failed available
  mkdir -p "$d"
  printf '#!/bin/sh\nexit 97\n' >"$d/refused"
  printf '#!/bin/sh\nexit 1\n' >"$d/failed"
  printf '#!/bin/sh\nexit 0\n' >"$d/available"
  chmod +x "$d/refused" "$d/failed" "$d/available"
  missing=$(subreaper_skip_reason "" "$reap_stub")
  refused=$(subreaper_skip_reason "$d/refused" "$reap_stub")
  failed=$(subreaper_skip_reason "$d/failed" "$reap_stub")
  available=$(subreaper_skip_reason "$d/available" "$reap_stub")
  report "$([ "$missing" = 'no python3 on PATH (the child subreaper probe needs it)' ] &&
    [ "$refused" = 'python3 is available, but prctl PR_SET_CHILD_SUBREAPER refused the child subreaper' ] &&
    [ "$failed" = 'python3 is available, but the child subreaper probe exited 1' ] &&
    [ -z "$available" ]; echo $?)" \
    '85c: the skip names the missing capability, and a successful probe needs no skip' \
    "missing=$missing; refused=$refused; failed=$failed; available=$available"
}
harness_leg_run '85c: subreaper skip diagnostics name the missing capability #repeat' leg_85c

reap_drain_python=$(command -v python3 || :)
reap_drain_require() { # LABEL
  local why
  if [ "$(subreaper_kernel_probe uname)" = absent ]; then
    harness_not_applicable "this kernel is $(uname -s), not Linux: no child subreaper"
    return 1
  fi
  why=$(subreaper_skip_reason "$reap_drain_python" "$reap_stub")
  if [ -n "$why" ]; then
    skip "$1" "$why"
    return 1
  fi
}
# Readiness precedes the subject's exit so the first census can see the
# adopted parent while the leaf is still its child. Both have a fallback exit.
reap_drain_tree_write() { # FILE
  cat >"$1" <<'TREE'
import os, subprocess, sys, time

prefix, bash, token_reader = sys.argv[1:]

def identity(pid):
    token = subprocess.check_output(
        [bash, '-c', '. "$1" && ps_token "$2"', '85d-token', token_reader, str(pid)]
    ).decode('ascii').strip()
    if not token:
        raise RuntimeError('no start token for PID %d' % pid)
    return pid, token

read, write = os.pipe()
if os.fork() == 0:
    os.close(read)
    leaf = os.fork()
    if leaf == 0:
        with open(prefix + '.pids', 'w') as f:
            print(*identity(os.getppid()), *identity(os.getpid()), file=f)
        os.write(write, b'1')
        os.close(write)
        # Give the stand-in time to drain; leave evidence and exit if it stalls.
        time.sleep(10)
        with open(prefix + '.expired', 'w'):
            pass
        os._exit(0)
    os.close(write)
    os.waitpid(leaf, 0)
    os._exit(0)
os.close(write)
sys.exit(23 if os.read(read, 1) == b'1' else 1)
TREE
}
reap_drain_run() { # PREFIX [MUTANT]
  local prefix=$1 python=$reap_drain_python record=$1.held cap_runner
  cap_runner='import subprocess, sys
sys.exit(subprocess.run(sys.argv[2:], timeout=int(sys.argv[1])).returncode)'
  local subject=("$python" "$prefix.py" "$prefix" "$BASH" "$TMP/ps_token.sh")
  local command=("$python" "$reap_stub" "${subject[@]}")
  if [ "$#" = 2 ]; then
    # The outer stand-in owns cleanup even if the mutant is killed by the
    # independent cap, which expires before the leaf's 10-second fallback.
    record=$prefix.outer-held
    command=("$python" "$reap_stub" "$BASH" -c '
      prefix=$1
      shift
      SUBREAPER_RECORD=$prefix.held "$@" >"$prefix.mutant.log" 2>&1
      rc=$?
      printf "%s\n" "$rc" >"$prefix.mutant-rc"
      exit "$rc"
    ' 85e-cap "$prefix" "$python" -c "$cap_runner" 8 "$python" "$2" "${subject[@]}")
  fi
  : >"$prefix.held"
  SUBREAPER_RECORD=$record "$python" -c "$cap_runner" 15 "${command[@]}" >"$prefix.log" 2>&1
}
leg_85d() {
  local label='subreaper drains a live descendant adopted during cleanup'
  local prefix=$TMP/85d rc=0 parent parent_token leaf leaf_token
  reap_drain_require "$label" || return
  reap_drain_tree_write "$prefix.py" || { harness_abandon "cannot write $prefix.py"; return; }
  reap_drain_run "$prefix" || rc=$?
  if ! read -r parent parent_token leaf leaf_token <"$prefix.pids" ||
     [ -z "$parent_token" ] || [ -z "$leaf_token" ]; then
    report 1 "$label" "the tree did not report both identities (exit $rc): $(cat "$prefix.log")"
  elif [ "$rc" = 23 ] && [ ! -e "$prefix.expired" ] &&
       grep -Eq "^$parent [^Z] [0-9]+$" "$prefix.held" &&
       ! grep -q "^$leaf " "$prefix.held" &&
       [ "$(ps_token "$parent")" != "$parent_token" ] &&
       [ "$(ps_token "$leaf")" != "$leaf_token" ]; then
    report 0 "$label"
  else
    report 1 "$label" "exit $rc, parent $parent, leaf $leaf, held: $(cat "$prefix.held"); leaf expiry: $([ -e "$prefix.expired" ] && echo yes || echo no); $(cat "$prefix.log")"
  fi
}
harness_leg_run '85d: subreaper drains new adoptees after killing their parent #repeat' leg_85d

leg_85e() {
  local label='subreaper reports a drain deadline when it cannot signal an adopted child'
  local prefix=$TMP/85e rc=0 parent parent_token leaf leaf_token
  reap_drain_require "$label" || return
  reap_drain_tree_write "$prefix.py" || { harness_abandon "cannot write $prefix.py"; return; }
  if ! reap_replace_line "$reap_stub" "$prefix-mutant.py" 'os.kill(p, signal.SIGKILL)' \
      "                raise PermissionError('fixture: adopted child cannot be signaled')"; then
    harness_abandon 'could not replace the stand-in kill with a permission refusal'
    return
  fi
  reap_drain_run "$prefix" "$prefix-mutant.py" || rc=$?
  if [ "$rc" = 98 ] && [ ! -e "$prefix.expired" ] &&
     read -r parent parent_token leaf leaf_token <"$prefix.pids" &&
     [ -n "$parent_token" ] && [ -n "$leaf_token" ] &&
     grep -Eq "^$parent [^Z] [0-9]+$" "$prefix.held" &&
     grep -Fxq 98 "$prefix.mutant-rc" &&
     grep -Fxq 'subreaper: timed out draining adopted children' "$prefix.mutant.log" &&
     [ "$(ps_token "$parent")" != "$parent_token" ] &&
     [ "$(ps_token "$leaf")" != "$leaf_token" ]; then
    report 0 "$label"
  else
    report 1 "$label" "exit $rc, held: $(cat "$prefix.held"), leaf expiry: $([ -e "$prefix.expired" ] && echo yes || echo no)
      $(cat "$prefix.mutant.log" "$prefix.log")"
  fi
}
harness_leg_run '85e: subreaper bounds a drain that cannot kill its adoptee #repeat' leg_85e

# ---------------------------------------------------------------------------
# Leg 84: repeat --direct builds once and replays the rules (gh-ocannl-1377)
# ---------------------------------------------------------------------------
# Against a real dune, since what a replay owes is dune's own execution of the
# same rules: a fixture project whose one program counts its runs in a file
# outside the build tree, and prints the environment it was given. A direct set
# builds once and re-executes each named test once per iteration (the counts --
# which dune's --force alone never moves for a target-producing rule, the
# negative control below), with the environment, directory and output dune's
# own run had (the build phase's snapshot equals the first replay's outputs); an
# alias action is dune's to re-run; no iteration's dune compiles anything. A test
# whose output moves is DIFFERING; one whose output tells the replay from dune
# (an action's DUNE_ACTION_TRACE_DIR, which dune alone sets) is REPLAY DIVERGED
# -- the witness's own negative control; a sandboxed rule and an action form
# outside the replayed subset are refused before any iteration, a test the
# build phase could not build is BUILD FAILED, a replayed test past the
# per-test cap ends the set as TIMEOUT and is killed, and operands other than
# per-test aliases are refused. A host with no dune or no python3 skips it.
leg_84() {
direct_label="repeat --direct: one build, then each test's own rules replayed as dune ran them (real dune)"
direct_nc_label="negative control: with the replay cut out, dune's --force alone runs no target-producing test again (real dune)"
direct_fd_label="negative control: with the replay's inherited descriptors closed, a session-escaped descendant goes unseen (real dune)"
direct_real=
! harness_real_dune || direct_real=$harness_dune
if [ -z "$direct_real" ] || ! command -v python3 >/dev/null 2>&1; then
  skip "$direct_label" "${harness_dune_absent:-no python3 on PATH}"
  skip "$direct_nc_label" "${harness_dune_absent:-no python3 on PATH}"
  skip "$direct_fd_label" "${harness_dune_absent:-no python3 on PATH}"
else
  direct_root=$TMP/direct-repo
  mkdir -p "$direct_root/tools" "$direct_root/scripts" "$direct_root/t"
  cp "$SRC" "$direct_root/tools/test-run.sh"
  stage_sourced "$direct_root" || { harness_abandon "$stage_error"; return; }
  stage_tool_script "$direct_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
  stage_tool_script "$direct_root" replay-rules.sh || { harness_abandon "$stage_error"; return; }
  chmod +x "$direct_root/tools/test-run.sh"
  printf '(lang dune 3.20)\n' >"$direct_root/dune-project"
  cat >"$direct_root/t/dune" <<'DUNE'
(test
 (name det)
 (modules det)
 (deps cfg)
 (libraries unix))
(rule
 (target envp.actual)
 (deps cfg)
 (action (with-stdout-to envp.actual (progn (echo "a" "b\n") (run %{dep:det.exe} env)))))
(rule (alias runtest-envp) (action (diff envp.actual envp.actual)))
(rule (alias runtest-inalias) (action (run %{dep:det.exe} inalias)))
(rule (target flaky.actual) (action (with-stdout-to flaky.actual (run %{dep:det.exe} flaky))))
(rule (alias runtest-flaky) (action (diff flaky.actual flaky.actual)))
(rule (target tally-gold.actual) (action (with-stdout-to tally-gold.actual (run %{dep:det.exe} tally gold 3 0))))
(rule (alias runtest-tally-gold) (action (diff tally.expected tally-gold.actual)))
(rule (target tally-exit.actual) (action (with-stdout-to tally-exit.actual (run %{dep:det.exe} tally exit 5 4))))
(rule (alias runtest-tally-exit) (action (diff tally.expected tally-exit.actual)))
(rule (alias runtest-tally-act) (action (run %{dep:det.exe} tally act 0 3)))
(rule
 (targets pair.actual pair_drift.actual)
 (action
  (progn
   (with-stdout-to pair.actual (echo "ok\n"))
   (with-stdout-to pair_drift.actual (run %{dep:det.exe} tally pair 3 0)))))
(rule (alias runtest-pair) (action (diff tally.expected pair.actual)))
(rule (alias runtest-pair_drift) (action (diff tally.expected pair_drift.actual)))
(rule
 (targets var.actual var.extension.actual)
 (action
  (progn
   (with-stdout-to var.actual (echo "ok\n"))
   (with-stdout-to var.extension.actual (run %{dep:det.exe} tally var 3 0)))))
(rule (alias runtest-var) (action (diff tally.expected var.actual)))
(rule (alias runtest-var-extension) (action (diff tally.expected var.extension.actual)))
(rule (alias runtest-tally-own) (action (progn (run %{dep:det.exe} tally own 0 0) (diff tally.expected cfg))))
(rule (target leak.actual) (action (with-stdout-to leak.actual (run %{dep:det.exe} leak))))
(rule (alias runtest-leak) (action (diff leak.actual leak.actual)))
(rule (target slow.actual) (action (with-stdout-to slow.actual (run %{dep:det.exe} slow))))
(rule (alias runtest-slow) (action (diff slow.actual slow.actual)))
(rule
 (target sb.actual)
 (deps (sandbox always))
 (action (with-stdout-to sb.actual (run %{dep:det.exe} sb))))
(rule (alias runtest-sb) (action (diff sb.actual sb.actual)))
(rule (target sys.actual) (action (with-stdout-to sys.actual (system "echo sys"))))
(rule (alias runtest-sys) (action (diff sys.actual sys.actual)))
(rule (target escape.actual) (action (with-stdout-to escape.actual (run %{dep:det.exe} escape))))
(rule (alias runtest-escape) (action (diff escape.actual escape.actual)))
(executable (name broken) (modules broken))
(rule (target broken.actual) (action (with-stdout-to broken.actual (run %{dep:broken.exe}))))
(rule (alias runtest-broken) (action (diff broken.actual broken.actual)))
DUNE
  # The counter lives outside the build tree, so a run is counted wherever it happens.
  cat >"$direct_root/t/det.ml" <<'ML'
let count tag =
  let f = Sys.getenv "DIRECT_COUNTER" ^ "." ^ tag in
  let n = try List.length (In_channel.with_open_text f In_channel.input_lines) with Sys_error _ -> 0 in
  Out_channel.with_open_gen [ Open_append; Open_creat ] 0o644 f (fun oc -> output_string oc "run\n");
  n + 1

let () =
  match Sys.argv with
  | [| _ |] -> ignore (count "det"); print_endline "det"
  | [| _; "env" |] ->
    ignore (count "env");
    (* Dune gives each action a TMPDIR and a trace directory of its own: everything else is what
       the replay owes -- and a step's own directory (OCANNL_TOOL_TESTRUN_RD), which differs
       between the build phase and every replay, reaches neither (gh-ocannl-1448). *)
    let mine k = List.mem k [ "TMPDIR"; "DUNE_ACTION_TRACE_DIR" ] in
    Unix.environment () |> Array.to_list
    |> List.filter (fun kv -> not (mine (List.hd (String.split_on_char '=' kv))))
    |> List.sort compare |> List.iter print_endline;
    print_endline (Sys.getcwd ())
  | [| _; "inalias" |] -> ignore (count "inalias")
  | [| _; "flaky" |] -> Printf.printf "run %d\n" (count "flaky")
  | [| _; "tally"; tag; bad; exits |] ->
    (* Prints the wrong line in its run number BAD, and exits 3 in its run number EXITS. *)
    let n = count tag in
    print_endline (if n = int_of_string bad then "bad" else "ok");
    if n = int_of_string exits then exit 3
  | [| _; "leak" |] ->
    print_endline (if Sys.getenv_opt "DUNE_ACTION_TRACE_DIR" = None then "replayed" else "dune")
  | [| _; "slow" |] -> if count "slow" > 1 then Unix.sleep 60; print_endline "slow"
  | [| _; "escape" |] ->
    (* Replayed (not the build phase's run): a child leaves the session and outlives the test. *)
    if count "escape" > 1 then begin
      flush stdout;
      if Unix.fork () = 0 then begin
        ignore (Unix.setsid ());
        Out_channel.with_open_text (Sys.getenv "DIRECT_COUNTER" ^ ".escape-pid") (fun oc ->
          output_string oc (string_of_int (Unix.getpid ())));
        let release = Sys.getenv "DIRECT_COUNTER" ^ ".escape-release" in
        let t0 = Unix.gettimeofday () in
        while (not (Sys.file_exists release)) && Unix.gettimeofday () -. t0 < 30. do Unix.sleepf 0.1 done;
        Unix._exit 0
      end
    end;
    print_endline "escape"
  | _ -> print_endline "sb"
ML
  printf 'let () = print_endline (1 + "broken")\n' >"$direct_root/t/broken.ml"
  printf 'det\n' >"$direct_root/t/det.expected"
  printf 'ok\n' >"$direct_root/t/tally.expected"
  printf 'cfg\n' >"$direct_root/t/cfg"
  direct_detail=
  direct_probe() { # tag script repeat-args... -> direct_rc, direct_out, direct_dir
    local tag=$1 script=$2
    shift 2
    rm -rf "$TMP/direct-runs-$tag"
    direct_out=$(cd "$direct_root" && PATH=$(dirname "$direct_real"):$PATH \
      DIRECT_COUNTER=$TMP/direct-count-$tag OCANNL_TOOL_TEST_RUNS=$TMP/direct-runs-$tag \
      "${BASH:-bash}" "$script" repeat "$@" 2>&1)
    direct_rc=$?
    direct_dir=$(ls -d "$TMP/direct-runs-$tag"/2*/ 2>/dev/null | head -n 1)
    direct_dir=${direct_dir%/}
  }
  direct_count() { grep -c . "$TMP/direct-count-$1.$2" 2>/dev/null || echo 0; }
  # Three iterations of a (test) stanza's run, a target rule reading the environment, and an
  # alias action: each test ran in the build phase and once per iteration, the replay did what
  # dune's own run did, and no iteration's dune compiled anything.
  direct_probe green "$direct_root/tools/test-run.sh" --direct 3 @t/runtest-det @t/runtest-envp @t/runtest-inalias
  { [ "$direct_rc" = 0 ] &&
    grep -qF "repeat: dune's own run vs replay 1: identical" <<<"$direct_out" &&
    grep -q '^repeat result: IDENTICAL -- the replayed outputs' <<<"$direct_out"; } ||
    direct_detail="green: exit $direct_rc: $direct_out"
  for direct_tag in det env inalias; do
    [ -n "$direct_detail" ] || [ "$(direct_count green "$direct_tag")" = 4 ] ||
      direct_detail="green: $direct_tag ran $(direct_count green "$direct_tag") times, not once in the build and once per iteration"
  done
  [ -n "$direct_detail" ] || { grep -q '^== t/envp.actual' "$direct_dir/iteration-3/outputs" &&
    grep -q '^a b$' "$direct_dir/iteration-3/outputs" && grep -q '^INSIDE_DUNE=' "$direct_dir/iteration-3/outputs" &&
    grep -q '^== t/det.exe.output' "$direct_dir/iteration-3/outputs"; } ||
    direct_detail="green: the replayed outputs are not recorded: $(head -c 400 "$direct_dir/iteration-3/outputs" 2>&1)"
  [ -n "$direct_detail" ] || ! grep -qF 'inalias' "$direct_dir/plan.json" ||
    direct_detail="green: the alias action was planned for a replay, not left to dune: $(cat "$direct_dir/plan.json")"
  # A compile is a process making a compile artifact (`ocamlc.opt (in .)` is dune asking the
  # compiler for its configuration, which every dune invocation does).
  [ -n "$direct_detail" ] || ! cut -f2 "$direct_dir/iteration-2/dune-processes" | grep -qE '\.(cm[a-z]*|o|a|exe)( \+[0-9]+)?$' ||
    direct_detail="green: an iteration's dune compiled: $(cat "$direct_dir/iteration-2/dune-processes")"
  [ -n "$direct_detail" ] || [ ! -e "$direct_dir/build" ] ||
    direct_detail="green: the build directory survived the set"
  # An output that moves between runs.
  if [ -z "$direct_detail" ]; then
    direct_probe flaky "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-flaky
    { [ "$direct_rc" = 1 ] && grep -q '^repeat result: DIFFERING -- ' <<<"$direct_out" &&
      grep -q '^+run 3$' "$direct_dir/diffs/1-2.outputs"; } || direct_detail="flaky: exit $direct_rc: $direct_out"
  fi
  # The iterations each test failed in, by a golden two tests share, a replayed rule's status and
  # an alias action (run 1 is the build phase's, so run N is iteration N-1).
  if [ -z "$direct_detail" ]; then
    direct_probe tally "$direct_root/tools/test-run.sh" --direct 4 \
      @t/runtest-tally-gold @t/runtest-tally-exit @t/runtest-tally-act @t/runtest-det
    { [ "$direct_rc" = 1 ] &&
      [ "$(sed -n '/^repeat: failures: /,/^repeat result: /p' <<<"$direct_out" | sed '$d')" = \
"repeat: failures: 3 of 4 iteration(s) exited nonzero
repeat:   @t/runtest-tally-gold: 1 of 4 (iteration 2)
repeat:   @t/runtest-tally-exit: 2 of 4 (iterations 3 4)
repeat:   @t/runtest-tally-act: 1 of 4 (iteration 2)
repeat:   @t/runtest-det: 0 of 4" ]; } || direct_detail="tally: exit $direct_rc: $direct_out"
  fi
  # TAG WANT ALIAS...: a set of two whose counts, one `NAME COUNT` a line, are WANT.
  direct_tally() {
    local tag=$1 want=$2 got
    shift 2
    [ -z "$direct_detail" ] || return 0
    direct_probe "$tag" "$direct_root/tools/test-run.sh" --direct 2 "$@"
    got=$(sed -n 's/^repeat:   @t\/runtest-//p; s/^repeat:   \([^@]\)/\1/p' <<<"$direct_out")
    [ "$got" = "$want" ] || direct_detail="$tag: want: $want; got: $got; exit $direct_rc: $direct_out"
  }
  # One rule makes both tests' outputs, and only the second one's moves.
  direct_tally shared $'pair: 0 of 2\npair_drift: 1 of 2 (iteration 2)\nvar: 0 of 2\nvar-extension: 1 of 2 (iteration 2)' \
    @t/runtest-pair @t/runtest-pair_drift @t/runtest-var @t/runtest-var-extension
  # The two tests of one golden, told apart in every presentation of the diff.
  printf '#!/bin/sh\nprintf -- "------ %%s\\n++++++ %%s\\n@|-1,1 +1,1 ====\\n" "$1" "$2"\nexit 1\n' >"$TMP/direct-patdiff"
  chmod +x "$TMP/direct-patdiff"
  direct_want=$'tally-gold: 1 of 2 (iteration 2)\ntally-exit: 0 of 2'
  DUNE_DIFF_COMMAND=$TMP/direct-patdiff direct_tally patdiff "$direct_want" @t/runtest-tally-gold @t/runtest-tally-exit
  [ -n "$direct_detail" ] || grep -q '^++++++ .*tally-gold.actual$' "$direct_dir/iteration-2/stderr" ||
    direct_detail="patdiff: dune ran another diff: $(cat "$direct_dir/iteration-2/stderr")"
  harness_dune_colour direct_tally color "$direct_want" @t/runtest-tally-gold @t/runtest-tally-exit
  [ -n "$direct_detail" ] || grep -q $'\033\\[[0-9;]*m+++ ' "$direct_dir/iteration-2/stderr" ||
    direct_detail="color: dune printed no colored header: $(cat "$direct_dir/iteration-2/stderr")"
  # dune >= 3.25 names an alias action by its digest, which an older one is given here: the program of that action is also the
  # program of `det`, whose own process no iteration's dune has.
  mv "$direct_root/tools/action-durations.sh" "$direct_root/tools/action-durations-named.sh"
  printf '#!/usr/bin/env bash\nset -o pipefail\nbash "$(dirname "$0")/action-durations-named.sh" "$@" | sed "s|@t/runtest-tally-act|@t/(anonymous-0abc1)|g"\n' \
    >"$direct_root/tools/action-durations.sh"
  direct_tally anonymous $'tally-act: 1 of 2 (iteration 2)\ndet: 0 of 2' @t/runtest-tally-act @t/runtest-det
  [ -n "$direct_detail" ] || awk -F '\t' '$1 == "@t/runtest-tally-act" && $6 ~ /^@t\/\(anonymous-[0-9a-f]+\)$/ { n++ }
      END { exit !n }' "$direct_dir/plan/rows" ||
    direct_detail="anonymous: the plan's row of tally-act names no digest: $(cat "$direct_dir/plan/rows")"
  mv "$direct_root/tools/action-durations-named.sh" "$direct_root/tools/action-durations.sh"
  # An alias action diffing an output of its own: placed when the set has one test only.
  if [ -z "$direct_detail" ]; then
    direct_probe tally-one "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-tally-own
    { [ "$direct_rc" = 1 ] && grep -qx 'repeat:   @t/runtest-tally-own: 2 of 2' <<<"$direct_out" &&
      ! grep -q '^repeat:   t/' <<<"$direct_out"; } || direct_detail="tally-one: exit $direct_rc: $direct_out"
  fi
  if [ -z "$direct_detail" ]; then
    direct_probe tally-two "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-tally-own @t/runtest-det
    { [ "$direct_rc" = 1 ] && grep -qx 'repeat:   t/tally.expected: 2 of 2' <<<"$direct_out" &&
      grep -qx 'repeat:   @t/runtest-tally-own: at least 0 of 2' <<<"$direct_out" &&
      grep -qx 'repeat:   @t/runtest-det: at least 0 of 2' <<<"$direct_out"; } ||
      direct_detail="tally-two: exit $direct_rc: $direct_out"
  fi
  # The witness's negative control: replays that agree with each other but not with dune.
  if [ -z "$direct_detail" ]; then
    direct_probe leak "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-leak
    { [ "$direct_rc" = 1 ] && grep -q '^repeat result: REPLAY DIVERGED -- ' <<<"$direct_out" &&
      grep -q '^-dune$' "$direct_dir/diffs/build-1.outputs"; } || direct_detail="leak: exit $direct_rc: $direct_out"
  fi
  # What a replay cannot reproduce is refused before any iteration.
  if [ -z "$direct_detail" ]; then
    direct_probe sb "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-sb
    { [ "$direct_rc" = 2 ] && grep -q '^repeat result: DIRECT REFUSED -- @t/runtest-sb runs t/sb.actual in a dune sandbox' <<<"$direct_out" &&
      [ ! -e "$direct_dir/iteration-1" ]; } || direct_detail="sandbox: exit $direct_rc: $direct_out"
  fi
  if [ -z "$direct_detail" ]; then
    direct_probe sys "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-sys
    { [ "$direct_rc" = 2 ] && grep -q '^repeat result: DIRECT REFUSED -- the rule for t/sys.actual uses `system`' <<<"$direct_out" &&
      [ ! -e "$direct_dir/iteration-1" ]; } || direct_detail="system: exit $direct_rc: $direct_out"
  fi
  if [ -z "$direct_detail" ]; then
    direct_probe broken "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-broken
    { [ "$direct_rc" = 1 ] && grep -q '^repeat result: BUILD FAILED -- the build phase exited 1, and no process' <<<"$direct_out" &&
      [ ! -e "$direct_dir/iteration-1" ]; } || direct_detail="broken: exit $direct_rc: $direct_out"
  fi
  # A replayed test past the per-test cap ends the set, killed (the watcher times the replay's
  # processes as it times dune's).
  if [ -z "$direct_detail" ]; then
    direct_start=$SECONDS
    direct_probe slow "$direct_root/tools/test-run.sh" --direct --test-cap 2 2 @t/runtest-slow
    { [ "$direct_rc" = 142 ] && [ $((SECONDS - direct_start)) -lt 40 ] &&
      grep -q '^repeat result: TIMEOUT -- in iteration 1 a test outlived the per-test cap (.*det.exe slow)' <<<"$direct_out"; } ||
      direct_detail="slow: exit $direct_rc after $((SECONDS - direct_start))s: $direct_out"
    direct_left=$(ps -A -o pid= -o args= 2>/dev/null | grep -F 'det.exe slow' | grep -v grep)
    [ -z "$direct_left" ] || { direct_detail="slow: the test survived the set: $direct_left"
      kill -KILL $(awk '{print $1}' <<<"$direct_left") 2>/dev/null; }
  fi
  # A replayed test's child that leaves the session holds the descendant witness as dune's
  # actions do, so the set refuses to reuse the build tree under it.
  direct_escape() { # tag script -> sets direct_escaped (the escaped pid, released and gone)
    direct_probe "$1" "$2" --direct 2 @t/runtest-escape
    direct_escaped=$(cat "$TMP/direct-count-$1.escape-pid" 2>/dev/null)
    : >"$TMP/direct-count-$1.escape-release"
    if [ -n "$direct_escaped" ]; then
      for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        kill -0 "$direct_escaped" 2>/dev/null || break
        sleep 0.2
      done
      kill -KILL "$direct_escaped" 2>/dev/null
    fi
  }
  if [ -z "$direct_detail" ]; then
    direct_escape escape "$direct_root/tools/test-run.sh"
    { [ "$direct_rc" = 2 ] && [ -n "$direct_escaped" ] &&
      grep -qF 'iteration 1 left a session-escaped descendant; refusing to reuse' <<<"$direct_out" &&
      [ ! -e "$direct_dir/iteration-2" ]; } || direct_detail="escape: exit $direct_rc, escaped pid ${direct_escaped:-none}: $direct_out"
  fi
  if [ -z "$direct_detail" ]; then
    direct_probe usage "$direct_root/tools/test-run.sh" --direct 2 runtest
    { [ "$direct_rc" = 2 ] && grep -qF 'repeat --direct takes per-test aliases and -j N only, not: runtest' <<<"$direct_out"; } ||
      direct_detail="usage: exit $direct_rc: $direct_out"
  fi
  if [ -z "$direct_detail" ]; then
    direct_probe misplaced "$direct_root/tools/test-run.sh" 2 @t/runtest-det --direct
    { [ "$direct_rc" = 2 ] && grep -qF -- '--direct belongs before the dune arguments' <<<"$direct_out"; } ||
      direct_detail="misplaced: exit $direct_rc: $direct_out"
  fi
  if [ -z "$direct_detail" ]; then report 0 "$direct_label"; else report 1 "$direct_label" "$direct_detail"; fi
  # The counts are what an iteration re-executing the test means: with the replay cut out of the
  # step, the iterations' dune --force re-runs the alias action alone, and the test stanza's run
  # and the target rule stay at their build-phase run.
  [ -r "${SRC%/*}/repeat-steps.sh" ] || {
    harness_abandon "repeat-steps.sh is not staged beside $SRC; cannot cut leg 84 mutant"
    return
  }
  direct_mutant=$TMP/no-direct-replay.sh
  if ! cut_mutant repeat-steps.sh "${SRC%/*}/repeat-steps.sh" "$direct_mutant" awk '
    /^      if \[ "\$pre" = replay \]; then$/ && !done { sub(/"\$pre" = replay/, "\"$pre\" = none"); done = 1 }
    { print }'; then
    report 1 "$direct_nc_label" "the mutant was not made: $cut_why"
  else
    cp "$direct_mutant" "$direct_root/tools/repeat-steps.sh"
    direct_probe mutant "$direct_root/tools/test-run.sh" --direct 2 @t/runtest-det @t/runtest-envp @t/runtest-inalias
    cp "${SRC%/*}/repeat-steps.sh" "$direct_root/tools/repeat-steps.sh"
    if [ "$(direct_count mutant det)" = 1 ] && [ "$(direct_count mutant env)" = 1 ] &&
       [ "$(direct_count mutant inalias)" = 3 ]; then
      report 0 "$direct_nc_label"
    else
      report 1 "$direct_nc_label" "counts det=$(direct_count mutant det) env=$(direct_count mutant env) inalias=$(direct_count mutant inalias): $direct_out"
    fi
  fi
  # The witness reaches a replayed action only because the replay passes on what it inherited.
  direct_fd_root=$TMP/direct-repo-fd
  rm -rf "$direct_fd_root"
  mkdir -p "$direct_fd_root"
  cp -R "$direct_root/tools" "$direct_root/scripts" "$direct_root/t" "$direct_root/dune-project" "$direct_fd_root/"
  if ! cut_mutant replay-rules.py "$HERE/replay-rules.py" "$direct_fd_root/tools/replay-rules.py" \
         perl -0pe 's/stderr=err,\s*pass_fds=INHERITED\)/stderr=err)/' ||
     { grep -q 'pass_fds=INHERITED' "$direct_fd_root/tools/replay-rules.py" &&
       cut_why="grep: replay-rules.py still holds pass_fds=INHERITED"; }; then
    report 1 "$direct_fd_label" "the mutant was not made: $cut_why"
  else
    direct_escape escape-fd "$direct_fd_root/tools/test-run.sh"
    if [ -n "$direct_escaped" ] && [ "$direct_rc" != 2 ] &&
       ! grep -qF 'session-escaped descendant' <<<"$direct_out"; then
      report 0 "$direct_fd_label"
    else
      report 1 "$direct_fd_label" "exit $direct_rc, escaped pid ${direct_escaped:-none}: $direct_out"
    fi
  fi
fi
}
harness_leg_run '84: repeat --direct builds once and replays the rules #repeat' leg_84

# ---------------------------------------------------------------------------
# Leg 84b: what --load refuses (gh-ocannl-2604)
# ---------------------------------------------------------------------------
leg_84b() {
local cpus detail='' probe held want args
cpus=$(getconf _NPROCESSORS_ONLN)
# HELD|WANT|ARGV: the slot marker, words of the refusal, and the command.
for probe in "fakebox 2 1 cpu|share of the box, $cpus ($cpus CPUs over 1 slots, in slot 2 of fakebox (cpu))|--direct --load $((cpus + 1)) 2 @x/runtest-a" \
             "fakebox 2 $cpus cpu|share of the box, 1 (|--direct --load=2 2 @x/runtest-a" \
             "fakebox 2 $((cpus * 2)) cpu|share of the box, 1 (|--direct --load=2 2 @x/runtest-a" \
             "|share of the box, $cpus ($cpus CPUs, in no fleet slot)|--direct --load $((cpus + 1)) 2 @x/runtest-a" \
             "fakebox|cannot read the slot's share|--direct --load 1 2 @x/runtest-a" \
             "|--load is an option of repeat --direct|--load 1 2 build @cheap" \
             "|there is no --load|--direct --load-low 2 @x/runtest-a" \
             "|must be a positive integer|--direct --load 0 2 @x/runtest-a" \
             "|must be a positive integer|--direct --load two 2 @x/runtest-a" \
             "|--load requires a number of CPUs|--direct --load= 2 @x/runtest-a" \
             "|--load-low is a flag and takes no value|--direct --load 1 --load-low=5 2 @x/runtest-a" \
             "|--load belongs before the dune arguments|--direct 2 @x/runtest-a --load 1"; do
  held=${probe%%|*} args=${probe##*|} want=${probe#*|} want=${want%|*}
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  FLEET_SLOT_HELD=$held argv_probe load-refused repeat $args
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && grep -qF -- "$want" <<<"$argv_err"; } || {
    detail="slot '$held', repeat $args: exit $argv_rc (want 2, '$want'); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
    break; }
done
report "$([ -z "$detail" ] && echo 0 || echo 1)" \
  "repeat --load: past the slot's share, without --direct or malformed, it is refused before dune" "$detail"
}
harness_leg_run '84b: repeat --load refuses more than the slot'\''s share #repeat' leg_84b

# ---------------------------------------------------------------------------
# Leg 84c: the load runs while the repetitions do, and never after (gh-ocannl-2604)
# ---------------------------------------------------------------------------
# The census reads the process table for workers whose argv names this leg's runs
# directory, from inside each run of the test and after each set, so it depends on
# neither the runner's own record nor its idea of what it started. It only observes: no
# signal is aimed at a pid it printed. A worker that must go early, or outlive its
# coordinator, is a mutant's, and a file of this fixture's (under LOAD_PREFIX) ends it.
load_dead() { case $(pstate "$1") in '' | Z) return 0 ;; *) return 1 ;; esac; }
load_root_with() { # NAME AWK: load_mroot, a copy of the fixture with that mutant of repeat-steps.sh; 1 with cut_why
  load_mroot=$TMP/load-repo-$1
  cp -R "$load_root" "$load_mroot" || { cut_why="cp: $load_mroot"; return 1; }
  cut_mutant repeat-steps.sh "${SRC%/*}/repeat-steps.sh" "$load_mroot/tools/repeat-steps.sh" awk "$2"
}
load_start() { # TAG MODE ROOT OPTION...: a set of two iterations, the leg's active repeat (cleanup_fixture)
  local tag=$1 mode=$2 root=$3
  shift 3
  (cd "$root" && exec env PATH="$(dirname "$harness_dune"):$PATH" FLEET_SLOT_HELD="fakebox 1 1 cpu" \
    LOAD_PREFIX="$TMP/load-$tag" LOAD_MODE="$mode" LOAD_TAG="$tag" LOAD_N="$load_n" \
    LOAD_CENSUS="$TMP/load-census.sh" OCANNL_TOOL_TEST_RUNS="$TMP/load-runs-$tag" \
    "${BASH:-bash}" tools/test-run.sh repeat --direct --load "$load_n" "$@" 2 @t/runtest-l) \
    </dev/null >"$TMP/load-$tag.out" 2>&1 &
  repeat_pid=$!
}
load_finish() { # TAG [POLLS]: load_rc, load_dir, load_seen (the census of each run of the test); bounded
  harness_wait_child "$repeat_pid" load_dead "repeat --load: the $1 set ends within its deadline (real dune)" "${2:-2400}"
  load_rc=$harness_child_rc repeat_pid=
  load_dir=$(ls -d "$TMP/load-runs-$1"/2*/ 2>/dev/null | head -n 1)
  load_dir=${load_dir%/}
  load_seen=$(tr '\n' ' ' <"$TMP/load-$1.seen" 2>/dev/null)
}
load_left() { bash "$TMP/load-census.sh" "$1" | grep -c .; }
load_falls_to() { # TAG COUNT: 0 iff the census says COUNT within 15 seconds
  local i
  for ((i = 0; i < 60; i++)); do
    [ "$(load_left "$1")" != "$2" ] || return 0
    sleep 0.25
  done
  return 1
}
load_released() { # TAG ROOT: a killed set's orphans finish and give the lock back
  local i
  : >"$TMP/load-$1.release"
  for ((i = 0; i < 120; i++)); do
    (cd "$2" && OCANNL_TOOL_TEST_RUNS="$TMP/load-runs-$1" "${BASH:-bash}" tools/test-run.sh idle >/dev/null 2>&1) && return 0
    sleep 0.25
  done
  return 1
}
load_seconds() { # TAG: `PID SECONDS` of CPU time per worker
  local pids
  pids=$(bash "$TMP/load-census.sh" "$1" | paste -s -d, -)
  [ -z "$pids" ] || ps -o pid= -o time= -p "$pids" |
    awk '{ n = split($2, part, ":"); t = 0; for (i = 1; i <= n; i++) t = t * 60 + part[i]; print $1, t }'
}
load_busy() { # TAG POLLS: 0 iff each worker gains a second of CPU time within POLLS quarter-seconds
  local first i
  first=$(load_seconds "$1")
  for ((i = 0; i < $2; i++)); do
    sleep 0.25
    { printf '%s\n' "$first"; echo now; load_seconds "$1"; } | awk -v want="$load_n" '
      $1 == "now" { now = 1; next }
      !now { if (NF == 2) { was[$1] = $2; n++ }; next }
      ($1 in was) && $2 - was[$1] >= 1 { gained++ }
      END { exit !(n == want && gained == n) }' && return 0
  done
  return 1
}
leg_84c() {
load_label="repeat --load: the stated workers run during the iterations and none is left after a green, red, cancelled or killed set (real dune)"
load_lost_label="repeat --load: a set that lost a worker is LOAD LOST, not identical (real dune)"
load_nc_label="negative control: workers that do not watch their parent outlive its SIGKILL (real dune)"
load_idle_label="negative control: workers that sleep between looks at their parent are not busy (real dune)"
load_late_label="negative control: a set whose coordinator is late to kill its workers is ended by the harness's deadline (real dune)"
if ! harness_real_dune || ! command -v python3 >/dev/null 2>&1; then
  local label
  for label in "$load_label" "$load_lost_label" "$load_nc_label" "$load_idle_label" "$load_late_label"; do
    skip "$label" "${harness_dune_absent:-no python3 on PATH}"
  done
  return
fi
local load_n=2 load_detail='' load_rc load_dir load_seen load_mroot tag n
# harness_wait_child would read every child as dead where the state reader says nothing.
[ -n "$(pstate "$$")" ] || { report 1 "$load_label" "no process-state reader on this host"; return; }
[ "$(getconf _NPROCESSORS_ONLN)" -ge 2 ] || load_n=1
load_root=$TMP/load-repo
mkdir -p "$load_root/tools" "$load_root/scripts" "$load_root/t"
cp "$SRC" "$load_root/tools/test-run.sh"
stage_sourced "$load_root" || { harness_abandon "$stage_error"; return; }
stage_tool_script "$load_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
stage_tool_script "$load_root" replay-rules.sh || { harness_abandon "$stage_error"; return; }
printf '(lang dune 3.20)\n' >"$load_root/dune-project"
cat >"$load_root/t/dune" <<'DUNE'
(rule (target l.actual) (action (with-stdout-to l.actual (run bash %{dep:probe.sh}))))
(rule (alias runtest-l) (action (diff l.actual l.actual)))
DUNE
# TMP's own name is in the match: a harness running beside this one has workers too.
cat >"$TMP/load-census.sh" <<CENSUS
# TAG: the pids of the load workers of this harness's set whose runs directory is load-runs-TAG
ps -A -ww -o pid= -o args= | grep 'repeat-load [0-9][0-9]* ' |
  awk -v runs="/${TMP##*/}/load-runs-\$1/" 'index(\$0, runs) { print \$1 }'
CENSUS
# Its first run is the build phase's. It polls for the count it wants, since it cannot know
# when the last worker's perl has started.
cat >"$load_root/t/probe.sh" <<'PROBE'
echo run >>"$LOAD_PREFIX.runs"
n=$(grep -c . "$LOAD_PREFIX.runs")
want=$LOAD_N
[ "$n" -gt 1 ] || want=0
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
  seen=$(bash "$LOAD_CENSUS" "$LOAD_TAG" | grep -c .)
  [ "$seen" != "$want" ] || break
  sleep 0.25
done
echo "$seen" >>"$LOAD_PREFIX.seen"
if [ "$n" -gt 1 ]; then
  case $LOAD_MODE in
    fail) exit 3 ;;
    hold)
      : >"$LOAD_PREFIX.ready"
      i=0
      while [ ! -e "$LOAD_PREFIX.release" ] && [ "$i" -lt 600 ]; do sleep 0.1; i=$((i + 1)); done ;;
  esac
fi
echo probed
PROBE

load_start green plain "$load_root" --load-low
load_finish green
n=$(load_left green)
{ [ "$load_rc" = 0 ] && [ "$n" = 0 ] && [ "$load_seen" = "0 $load_n $load_n " ] &&
  grep -q '^repeat result: IDENTICAL' "$TMP/load-green.out" &&
  grep -q "^repeat: load: $load_n busy worker(s) at low (nice 19) priority" "$load_dir/load" &&
  grep -q "^repeat: load: $load_n of $load_n worker(s) ran until the repetitions ended; load average" "$load_dir/load" &&
  [ "$(awk '$2 == 19 && NF == 3' "$load_dir/load" | grep -c .)" = "$load_n" ] &&
  grep -qF "$(tail -n 1 "$load_dir/load")" "$load_dir/log"; } ||
  load_detail="green: exit $load_rc, $n left, census per run: $load_seen; record: $(cat "$load_dir/load" 2>&1); output: $(cat "$TMP/load-green.out")"
if [ -z "$load_detail" ]; then
  load_start red fail "$load_root"
  load_finish red
  n=$(load_left red)
  { [ "$load_rc" != 0 ] && [ "$n" = 0 ] && [ "$load_seen" = "0 $load_n $load_n " ] &&
    grep -q "at the caller's priority" "$load_dir/load"; } ||
    load_detail="red: exit $load_rc, $n left, census per run: $load_seen; output: $(cat "$TMP/load-red.out")"
fi
for tag in TERM KILL; do
  [ -z "$load_detail" ] || break
  load_start "$tag" hold "$load_root"
  if ! await_fixture_ready "$TMP/load-$tag.ready" 900; then
    load_detail="$tag: the first iteration was never reached: $(cat "$TMP/load-$tag.out")"
    kill -TERM "$repeat_pid" 2>/dev/null
  else
    [ "$tag" != TERM ] || load_busy "$tag" 120 || load_detail="$tag: a worker gained no second of CPU time in 30: $(load_seconds "$tag")"
    kill "-$tag" "$repeat_pid"
  fi
  load_finish "$tag"
  # Only a set that could not reap its workers is given time for them to notice.
  [ "$tag" != KILL ] || load_falls_to "$tag" 0
  n=$(load_left "$tag")
  load_released "$tag" "$load_root" || load_detail="${load_detail:+$load_detail; }$tag: the set's orphans kept the worktree lock"
  [ -n "$load_detail" ] ||
    { [ "$load_rc" = "$([ "$tag" = TERM ] && echo 143 || echo 137)" ] && [ "$n" = 0 ] && [ "$load_seen" = "0 $load_n " ]; } ||
    load_detail="$tag: exit $load_rc, $n left, census per run: $load_seen; output: $(cat "$TMP/load-$tag.out")"
done
report "$([ -z "$load_detail" ] && echo 0 || echo 1)" "$load_label" "$load_detail"

# One worker leaves early: whichever unlinks the file, and unlink succeeds once.
if ! load_root_with lost '{ sub(/getppid\(\) == \$parent/, "getppid() == $parent \\&\\& !unlink(\"$ENV{LOAD_PREFIX}.end-one\")"); print }'; then
  report 1 "$load_lost_label" "the mutant was not made: $cut_why"
else
  load_start lost hold "$load_mroot"
  if await_fixture_ready "$TMP/load-lost.ready" 900; then
    : >"$TMP/load-lost.end-one"
    load_falls_to lost $((load_n - 1))
  fi
  : >"$TMP/load-lost.release"
  load_finish lost
  n=$(load_left lost)
  if [ "$load_rc" = 1 ] && [ "$n" = 0 ] && grep -q "^repeat result: LOAD LOST -- .* 1 of the $load_n load worker" "$TMP/load-lost.out"; then
    report 0 "$load_lost_label"
  else
    report 1 "$load_lost_label" "exit $load_rc, $n left: $(cat "$TMP/load-lost.out")"
  fi
fi

# The clock is for this harness's own death: its mutant must not be the leftover it tests for.
if ! load_root_with orphans '{ sub(/getppid\(\) == \$parent/, "!-e \"$ENV{LOAD_PREFIX}.end-all\" \\&\\& time() - $^T < 90"); print }'; then
  report 1 "$load_nc_label" "the mutant was not made: $cut_why"
else
  load_start orphans hold "$load_mroot"
  if await_fixture_ready "$TMP/load-orphans.ready" 900; then kill -KILL "$repeat_pid"; else kill -TERM "$repeat_pid"; fi
  load_finish orphans
  sleep 2
  n=$(load_left orphans)
  : >"$TMP/load-orphans.end-all"
  load_released orphans "$load_mroot"
  if [ "$load_rc" = 137 ] && [ "$n" = "$load_n" ] && load_falls_to orphans 0; then
    report 0 "$load_nc_label"
  else
    report 1 "$load_nc_label" "exit $load_rc, $n left (want $load_n), $(load_left orphans) after their release: $(cat "$TMP/load-orphans.out")"
  fi
fi

if ! load_root_with idle '{ sub(/\$x = \(.* for 1 \.\. 200_000/, "select(undef, undef, undef, 0.05)"); print }'; then
  report 1 "$load_idle_label" "the mutant was not made: $cut_why"
else
  load_start idle hold "$load_mroot"
  n=
  if await_fixture_ready "$TMP/load-idle.ready" 900; then
    n=$(load_left idle)
    ! load_busy idle 16 || n="$n, all busy"
  fi
  : >"$TMP/load-idle.release"
  load_finish idle
  if [ "$load_rc" = 0 ] && [ "$n" = "$load_n" ]; then
    report 0 "$load_idle_label"
  else
    report 1 "$load_idle_label" "exit $load_rc, workers: ${n:-never ready}: $(cat "$TMP/load-idle.out")"
  fi
fi

# Late, not never: were load_finish to lose its deadline, this set would still end, without the
# deadline's FAIL, and the control would be red rather than hang.
if ! load_root_with late '{ sub(/kill -KILL "\$\{left\[@\]\}"/, "{ sleep 20; &; }"); print }'; then
  report 1 "$load_late_label" "the mutant was not made: $cut_why"
else
  load_start late plain "$load_mroot"
  tag=
  for ((n = 0; n < 900; n++)); do
    ! grep -q '^repeat: iteration 2/2 exit ' "$TMP/load-late.out" || { tag=iterated; break; }
    ! load_dead "$repeat_pid" || break
    sleep 0.1
  done
  if [ -z "$tag" ]; then
    load_finish late
    report 1 "$load_late_label" "the iterations never completed: $(cat "$TMP/load-late.out")"
  else
    n=$(load_left late)
    # The deadline's own FAIL is the evidence here, not a verdict: taken back once read.
    local before=$failures
    load_finish late 40 >"$TMP/load-late.deadline"
    tag=$((failures - before)) failures=$before
    if [ "$tag" = 1 ] && [ "$load_rc" = 137 ] && [ "$n" = "$load_n" ] &&
       grep -qxF "FAIL  repeat --load: the late set ends within its deadline (real dune)" "$TMP/load-late.deadline" &&
       load_falls_to late 0; then
      report 0 "$load_late_label"
    else
      report 1 "$load_late_label" "exit $load_rc (want 137), $tag deadline failure(s) (want 1), $n worker(s) (want $load_n), $(load_left late) after: $(cat "$TMP/load-late.deadline" "$TMP/load-late.out")"
    fi
  fi
fi
}
harness_leg_run '84c: repeat --load runs with the repetitions and ends with them #repeat' leg_84c

test_run_close
