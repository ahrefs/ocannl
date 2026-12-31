#!/usr/bin/env bash
# Tests for tools/test-run.sh: a `stop` or a signal while the backends resolve or dune runs, and
# how soon the run then settles.
#
#   tools/test-test-run-cancel.sh          # run every leg of this member
#   tools/test-test-run-cancel.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-cancel.sh --only '^97:'   # only the legs whose names match
#   tools/test-test-run-cancel.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-cancel.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Groups: #lifecycle (65, 97), #hermetic (70).
#
# Legs:
#  65. a `stop`, or a signal to the launcher alone, while the backends
#      resolve (the published run's first phase) cancels the run: exit 143,
#      dune never started and the log says so, the worktree idle; a hung
#      reader is cut off by the cap, a reader's leftover reaped with the run.
#  97 sits after leg 65: a TERM to the supervisor, while the backends resolve
#      or while a TERM-ignoring dune runs, each leaving a session-escaped
#      descendant holding the lock, settles inside the fleet wrappers' 10 s
#      grace (gh-ocannl-1808): verdict 143, the log ending `exit: 143`, the
#      escapee and the group gone, the lock idle; the slowest-actions reader
#      runs after, bounded to 3 s; a `fresh` run's own build directory goes
#      with it all the same. A HUP to the attached launcher of a `run`
#      in the foreground, relayed as TERM, settles the same way and the
#      launcher returns 143, CANCELLED (gh-ocannl-1906). Mutation controls:
#      no lock census leaves the escapee holding the lock; the reader before
#      the verdict misses the 10 s.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through native

# Leg 65: the run's first phase. The backends resolve in the supervisor's
# child, after the run is published (gh-ocannl-1106), so a `stop` of the run
# reaches its supervisor as for any run: the child and the reader it waits on
# are reaped, the launch exits 143 with the verdict recorded, dune never
# started and the log says so, and the worktree is idle again. A reader held
# asleep stands for a slow build.
leg_65() {
plan_stop_runs=$TMP/argv-runs-plan-stop
plan_stop_detail=
mkdir -p "$plan_stop_runs"
: >"$TMP/plan-stop.counter"
: >"$TMP/plan-stop.calls"
: >"$TMP/plan-stop.reach"
FAKE_REACH_CALLS=$TMP/plan-stop.reach FAKE_REACH_SLEEP=30 \
REPEAT_TEST_MODE=stable REPEAT_TEST_COUNTER=$TMP/plan-stop.counter REPEAT_TEST_CALLS=$TMP/plan-stop.calls \
REPEAT_TEST_WAIT_PREFIX= REPEAT_TEST_WAIT_AT= REPEAT_TEST_ORPHAN_PID= REPEAT_TEST_ORPHAN_REAPED= \
REPEAT_TEST_DIFF_WAIT_PREFIX= REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
OCANNL_TOOL_TEST_RUNS=$plan_stop_runs OCANNL_TOOL_DXG_DEVICE=$dxg_present OCANNL_BACKEND=cuda \
OCANNL_TOOL_KFD_TOPOLOGY=$kfd_absent OCANNL_TOOL_NVIDIA_DEVICE=$nv_absent PATH=$repeat_bin:$PATH \
  "$repeat_root/tools/test-run.sh" run build @cheap >"$TMP/plan-stop.out" 2>"$TMP/plan-stop.err" &
plan_stop_pid=$!
plan_stop_marker=
for _ in $(seq 1 100); do
  plan_stop_marker=$(ls "$plan_stop_runs"/2*/pid 2>/dev/null | head -n 1)
  [ -n "$plan_stop_marker" ] && [ -s "$TMP/plan-stop.reach" ] && break
  sleep 0.1
done
if [ -z "$plan_stop_marker" ] || [ ! -s "$TMP/plan-stop.reach" ]; then
  plan_stop_detail="the launch never recorded its supervisor: $(cat "$TMP/plan-stop.err")"
  kill -TERM "$plan_stop_pid" 2>/dev/null
  wait "$plan_stop_pid" 2>/dev/null
else
  plan_stop_run=$(dirname "$plan_stop_marker")
  plan_stop_out=$(OCANNL_TOOL_TEST_RUNS=$plan_stop_runs "$repeat_root/tools/test-run.sh" stop "$plan_stop_run" 2>&1)
  wait "$plan_stop_pid"
  plan_stop_rc=$?
  [ "$plan_stop_rc" = 143 ] || plan_stop_detail="the launch exited $plan_stop_rc (want 143): $(cat "$TMP/plan-stop.err")"
  [ -n "$plan_stop_detail" ] || case $plan_stop_out in
    *"sent TERM; confirm with"*) ;;
    *) plan_stop_detail="stop said: $plan_stop_out" ;;
  esac
  [ -n "$plan_stop_detail" ] || { [ "$(cat "$plan_stop_run/exit" 2>/dev/null)" = 143 ] &&
    grep -q "cancelled while the launch resolved the batch's backends; dune was not started" "$plan_stop_run/log"; } ||
    plan_stop_detail="the cancelled run's verdict or log does not say so: $(cat "$plan_stop_run/log" 2>/dev/null)"
  [ -n "$plan_stop_detail" ] || [ ! -s "$TMP/plan-stop.calls" ] ||
    plan_stop_detail="dune ran: $(cat "$TMP/plan-stop.calls")"
  [ -n "$plan_stop_detail" ] ||
    OCANNL_TOOL_TEST_RUNS=$plan_stop_runs "$repeat_root/tools/test-run.sh" idle 2>/dev/null ||
    plan_stop_detail="the worktree is not idle after the stop"
fi
# The resolution shares the run's cap: a reader that hangs is cut off, the
# batch reads as unread (every backend, so the dxg cap), and the launch goes
# on instead of stranding (Codex review round 1 on PR #832). The suite's own
# verdict under what is left of a 3-second cap is not the point here.
if [ -z "$plan_stop_detail" ]; then
  plan_hang_start=$SECONDS
  export FAKE_REACH_SLEEP=30
  dxg_probe plan-hang "$dxg_present" cc run --cap 3 build @cheap
  unset FAKE_REACH_SLEEP
  plan_hang_took=$((SECONDS - plan_hang_start))
  [ "$plan_hang_took" -lt 20 ] ||
    plan_stop_detail="a hung reader held the launch ${plan_hang_took}s under --cap 3"
  # The resolution spent the whole cap, so the verdict is the cap's and dune
  # never starts on a fresh budget (Codex review round 2 on PR #832).
  [ -n "$plan_stop_detail" ] || { [ "$argv_rc" = 142 ] && [ -z "$argv_calls" ] &&
    grep -q "verdict: TIMEOUT" <<<"$argv_out"; } ||
    plan_stop_detail="a hung reader spending the cap: exit $argv_rc (want 142); calls: ${argv_calls:-<none>}; stdout: $argv_out"
  [ -n "$plan_stop_detail" ] || { grep -q "the cap expired while the launch resolved the batch's backends; dune was not started" "$argv_dir/log" &&
    [ "$(cat "$argv_dir/exit" 2>/dev/null)" = 142 ]; } ||
    plan_stop_detail="a hung reader: the log or the verdict does not say so: $(cat "$argv_dir/log" 2>/dev/null)"
fi
# A reader that exits leaving a background descendant behind does not leave it
# holding the worktree lock: it is in the run's process group, which the
# supervisor reaps with dune's (Codex review round 5 on PR #832).
if [ -z "$plan_stop_detail" ]; then
  export FAKE_REACH_LEAVE=30
  argv_runs=$TMP/argv-runs-plan-leave dxg_probe plan-leave "$dxg_present" cuda run build @cheap
  unset FAKE_REACH_LEAVE
  argv_runs=
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build -j 2 @cheap" ] &&
    OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-plan-leave "$repeat_root/tools/test-run.sh" idle 2>/dev/null; } ||
    plan_stop_detail="a reader's leftover descendant: exit $argv_rc; calls: ${argv_calls:-<none>}; or the worktree is not idle after the run"
fi
# A signal to the launcher alone -- not the terminal's group, not a stop --
# ends the resolution at once: the launcher relays it to the supervisor, as it
# does while dune runs (Codex review round 2 on PR #832). A reader that
# ignores TERM gets the supervisor's grace and then KILL, so it cannot keep
# the worktree locked after the run was cancelled (Codex review round 3).
for plan_sig_kind in plain stubborn; do
  [ -z "$plan_stop_detail" ] || break
  plan_sig_ignore=
  [ "$plan_sig_kind" = plain ] || plan_sig_ignore=1
  plan_sig_runs=$TMP/argv-runs-plan-sig-$plan_sig_kind
  mkdir -p "$plan_sig_runs"
  : >"$TMP/plan-sig.counter"
  : >"$TMP/plan-sig.calls"
  plan_sig_start=$SECONDS
  : >"$TMP/plan-sig.reach"
  FAKE_REACH_CALLS=$TMP/plan-sig.reach FAKE_REACH_SLEEP=30 FAKE_REACH_IGNORE_TERM=$plan_sig_ignore \
  REPEAT_TEST_MODE=stable REPEAT_TEST_COUNTER=$TMP/plan-sig.counter REPEAT_TEST_CALLS=$TMP/plan-sig.calls \
  REPEAT_TEST_WAIT_PREFIX= REPEAT_TEST_WAIT_AT= REPEAT_TEST_ORPHAN_PID= REPEAT_TEST_ORPHAN_REAPED= \
  REPEAT_TEST_DIFF_WAIT_PREFIX= REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
  OCANNL_TOOL_TEST_RUNS=$plan_sig_runs OCANNL_TOOL_DXG_DEVICE=$dxg_present OCANNL_BACKEND=cuda \
  OCANNL_TOOL_KFD_TOPOLOGY=$kfd_absent OCANNL_TOOL_NVIDIA_DEVICE=$nv_absent PATH=$repeat_bin:$PATH \
    "$repeat_root/tools/test-run.sh" run build @cheap >"$TMP/plan-sig.out" 2>"$TMP/plan-sig.err" &
  plan_sig_pid=$!
  plan_sig_marker=
  for _ in $(seq 1 100); do
    plan_sig_marker=$(ls "$plan_sig_runs"/2*/pid 2>/dev/null | head -n 1)
    [ -n "$plan_sig_marker" ] && [ -s "$TMP/plan-sig.reach" ] && break
    sleep 0.1
  done
  if [ -z "$plan_sig_marker" ] || [ ! -s "$TMP/plan-sig.reach" ]; then
    plan_stop_detail="the signalled launch never recorded its supervisor: $(cat "$TMP/plan-sig.err")"
    kill -TERM "$plan_sig_pid" 2>/dev/null
    wait "$plan_sig_pid" 2>/dev/null
  else
    kill -TERM "$plan_sig_pid"
    wait "$plan_sig_pid"
    plan_sig_rc=$?
    plan_sig_took=$((SECONDS - plan_sig_start))
    { [ "$plan_sig_rc" = 143 ] && [ "$plan_sig_took" -lt 15 ] && [ ! -s "$TMP/plan-sig.calls" ] &&
      [ "$(cat "$(dirname "$plan_sig_marker")/exit" 2>/dev/null)" = 143 ] &&
      grep -q "dune was not started" "$(dirname "$plan_sig_marker")/log" &&
      OCANNL_TOOL_TEST_RUNS=$plan_sig_runs "$repeat_root/tools/test-run.sh" idle 2>/dev/null; } ||
      plan_stop_detail="a TERM to the launcher alone ($plan_sig_kind reader): not idle, or exit $plan_sig_rc (want 143) after ${plan_sig_took}s; calls: $(cat "$TMP/plan-sig.calls"); stderr: $(cat "$TMP/plan-sig.err")"
  fi
done
if [ -z "$plan_stop_detail" ]; then
  report 0 "plan: a stop or a signal while the backends resolve cancels the run before dune, and the worktree is idle"
else
  report 1 "plan: a stop or a signal while the backends resolve cancels the run before dune, and the worktree is idle" "$plan_stop_detail"
fi
}
harness_leg_run '65: a stop while the backends resolve cancels the run #lifecycle' leg_65

# Leg 97: a cancellation fits the fleet wrappers' grace (gh-ocannl-1808).
# `execution slot` and `bg-run.sh stop` KILL ten seconds after their TERM, so
# the supervisor, TERMed, publishes its verdict and frees the worktree lock
# inside that: the run's group reaped on a short grace, then every other
# holder of the lock -- here a session-escaped descendant, TERM ignored,
# still holding inherited fd 9 -- found by the census and KILLed, then the
# verdict, then the lock, and only after them the slowest-actions reader,
# bounded (a stuck one stands in). The phases: TERM while the batch's
# backends resolve (the reader that spawned the escapee asleep), while a
# TERM-ignoring dune runs, and while a `fresh` one does; and a HUP to the
# launcher of a `run` started in the foreground while that dune runs -- a
# closed terminal, which the launcher relays to the supervisor as TERM
# (gh-ocannl-1906), so the same census has to reap the escapee there. Within
# ten seconds of the signal: the verdict is 143, the log ends with `exit:
# 143`, the escapee and the group are gone, the lock is idle; the HUPed
# launcher itself returns 143 with the cancellation. Two mutation controls,
# each one line of the shipping supervisor replaced: a census cut out leaves
# the escapee holding the lock in every phase but `fresh`'s, and the
# cancellation finished in the old order (reader before verdict) publishes no
# verdict within ten seconds of a TERM to dune.
leg_97() {
local label="a TERMed run publishes its verdict and frees the lock within ten seconds, the reader after"
local nc_census="negative control: a supervisor without the lock census leaves the escapee holding the lock"
local nc_order="negative control: the reader before the verdict misses the ten seconds"
local skip_why= census_line order_line
case $(uname -s) in MSYS* | MINGW*) skip_why="POSIX sessions and process groups (setsid) are not native here" ;; esac
if [ -z "$skip_why" ] && [ "$have_state" = 0 ]; then
  skip_why="no way to read a process's state, so a reaped escapee cannot be told from a live one"
elif [ -z "$skip_why" ] && [ ! -d /proc/self/fdinfo ] && ! command -v lsof >/dev/null 2>&1; then
  skip_why="neither /proc fdinfo nor lsof here: the supervisor has no lock census"
fi
if [ -n "$skip_why" ]; then
  skip "$label" "$skip_why"; skip "$nc_census" "$skip_why"; skip "$nc_order" "$skip_why"
  return
fi
census_line='    $reap_holders->() if $cancel;'
order_line='    $finish->($code, $cancel);'
local slow_reader=$TMP/term-grace-reader.sh
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$$" >"$TERM_GRACE_READER_PID"\nexec sleep 120\n' >"$slow_reader"
local trace=$TMP/term-grace-trace.csexp
printf 'not a trace; the stand-in reader never reads it\n' >"$trace"
local detail= census_detail= order_detail=
local phase variant tag runs pre esc run_dir pg sup t0 i ok took last launcher launch_rc
for variant in fix census order; do
  for phase in resolve dune fresh hup; do
    case $variant/$phase in order/resolve | order/hup | census/fresh | order/fresh) continue ;; esac
    tag=term-grace-$variant-$phase
    runs=$TMP/argv-runs-$tag
    pre=$TMP/$tag
    esc=$pre.escape
    rm -rf "$runs"; mkdir -p "$runs"
    rm -f "$esc" "$pre".* 2>/dev/null
    : >"$pre.calls"; : >"$pre.counter"; : >"$pre.reach"
    cp "$SRC" "$repeat_root/tools/test-run.sh"
    case $variant in
      census | order)
        [ "$variant" = census ] && last=$census_line || last=$order_line
        awk -v line="$last" -v v="$variant" '
          $0 == line { n++; print (v == "census" ? "    1;" : "    $finish->($code, 0);"); next }
          { print }
          END { exit n == 1 ? 0 : 1 }' "$SRC" >"$repeat_root/tools/test-run.sh" ||
          { report 1 "$label" "the $variant control line was not found once in $SRC"; cp "$SRC" "$repeat_root/tools/test-run.sh"; return; }
        ;;
    esac
    local mode=stable reach_sleep= reach_escape= launch=(start build @cheap) attach=()
    if [ "$phase" = resolve ]; then reach_sleep=30 reach_escape=$esc; else mode=term_escape; fi
    [ "$phase" != fresh ] || launch=(fresh @test/operations/runtest-alpha)
    # The foreground launcher traps HUP only if it did not start with HUP
    # ignored, which a harness under nohup or bg-run.sh would hand it.
    [ "$phase" != hup ] || { launch=(run build @cheap); attach=(perl -e '$SIG{HUP} = "DEFAULT"; exec @ARGV'); }
    FAKE_REACH_CALLS=$pre.reach FAKE_REACH_SLEEP=$reach_sleep FAKE_REACH_ESCAPE=$reach_escape \
    REPEAT_TEST_MODE=$mode REPEAT_TEST_COUNTER=$pre.counter REPEAT_TEST_CALLS=$pre.calls \
    REPEAT_TEST_ESCAPE_PID=$esc REPEAT_TEST_ESCAPE_READY=$pre.ready REPEAT_TEST_TRACE=$trace \
    REPEAT_TEST_WAIT_PREFIX= REPEAT_TEST_WAIT_AT= REPEAT_TEST_ORPHAN_PID= REPEAT_TEST_ORPHAN_REAPED= \
    REPEAT_TEST_DIFF_WAIT_PREFIX= REPEAT_TEST_REAL_DIFF="$(command -v diff)" \
    TERM_GRACE_READER_PID=$pre.reader OCANNL_TOOL_SLOWEST_READER=$slow_reader REPEAT_TEST_MKBUILD=1 \
    OCANNL_TOOL_TEST_RUNS=$runs OCANNL_TOOL_DXG_DEVICE=$dxg_present OCANNL_BACKEND=cuda \
    OCANNL_TOOL_KFD_TOPOLOGY=$kfd_absent OCANNL_TOOL_NVIDIA_DEVICE=$nv_absent PATH=$repeat_bin:$PATH \
      ${attach[@]+"${attach[@]}"} "$repeat_root/tools/test-run.sh" "${launch[@]}" >"$pre.out" 2>"$pre.err" &
    launcher=$!
    # A `start` returns once the batch has resolved, and a `run` stays
    # attached, so neither is waited on here: the run is found by its
    # supervisor's record.
    ok= run_dir=
    for ((i = 0; i < 300; i++)); do
      run_dir=$(ls -d "$runs"/2*/ 2>/dev/null | head -n 1)
      run_dir=${run_dir%/}
      if [ -n "$run_dir" ] && [ -s "$esc" ] && [ -s "$run_dir/pid" ] &&
         { [ "$phase" = resolve ] && [ -s "$pre.reach" ] || [ -e "$pre.ready" ]; } &&
         { [ "$phase" != fresh ] || [ -d "$run_dir/build" ]; }; then ok=1; break; fi
      sleep 0.05
    done
    [ -s "$esc" ] && ps_token "$(cat "$esc")" >"$esc.token"
    if [ -z "$ok" ] || [ -z "$run_dir" ]; then
      detail="$variant/$phase: the fixture never got ready: $(cat "$pre.out" "$pre.err" "$run_dir/log" 2>/dev/null)"
      term_grace_cleanup "$run_dir" "$esc" "$pre.reader"
      kill -KILL "$launcher" 2>/dev/null; wait "$launcher" 2>/dev/null
      break 2
    fi
    sup=$(cat "$run_dir/pid")
    pg=$(cat "$run_dir/pgid" 2>/dev/null)
    t0=$SECONDS
    if [ "$phase" = hup ]; then kill -HUP "$launcher"; else kill -TERM "$sup"; fi
    took=
    # Ten seconds, measured from the TERM: 100 polls, each at least 0.1s.
    for ((i = 0; i < 100; i++)); do
      if [ -f "$run_dir/exit" ] && term_grace_dead "$(cat "$esc")" &&
         { [ -z "$pg" ] || ! group_alive "$pg"; } &&
         [ "$(OCANNL_TOOL_TEST_RUNS=$runs "$repeat_root/tools/test-run.sh" lock-status 2>/dev/null)" = idle ]; then
        took=$((SECONDS - t0)); break
      fi
      sleep 0.1
    done
    [ -n "$took" ] && [ $((SECONDS - t0)) -gt 10 ] && took=
    # The attached launcher returns once the supervisor has gone, digesting
    # its verdict.
    launch_rc=
    if [ "$phase" = hup ]; then
      for ((i = 0; i < 100; i++)); do term_grace_dead "$launcher" && break; sleep 0.1; done
      if term_grace_dead "$launcher"; then wait "$launcher"; launch_rc=$?; fi
    fi
    case $variant in
      fix)
        if [ -z "$took" ]; then
          detail="$variant/$phase: not settled 10s after the TERM: exit=$(cat "$run_dir/exit" 2>/dev/null || echo none) escapee=$(pstate "$(cat "$esc")") group=$(group_alive "$pg" && echo alive || echo gone) lock=$(OCANNL_TOOL_TEST_RUNS=$runs "$repeat_root/tools/test-run.sh" lock-status 2>&1); log: $(tail -n 5 "$run_dir/log")"
        elif [ "$(cat "$run_dir/exit")" != 143 ] || [ "$(tail -n 1 "$run_dir/log")" != "exit: 143" ]; then
          detail="$variant/$phase: verdict $(cat "$run_dir/exit"), log ends: $(tail -n 1 "$run_dir/log")"
        elif [ "$phase" = resolve ] && { [ -s "$pre.calls" ] || ! grep -q "dune was not started" "$run_dir/log"; }; then
          detail="$variant/$phase: dune ran, or the log does not say it did not: calls $(cat "$pre.calls"); $(cat "$run_dir/log")"
        elif [ "$phase" = hup ] && { [ "$launch_rc" != 143 ] || ! grep -q 'verdict: CANCELLED' "$pre.out"; }; then
          detail="$variant/$phase: the HUPed launcher returned ${launch_rc:-nothing within ten seconds} (want 143, CANCELLED): $(tail -n 3 "$pre.out" "$pre.err" 2>/dev/null)"
        fi
        # The supervisor itself outlives the verdict only by its bounded tail:
        # the stuck reader is KILLed past three seconds, and says so.
        for ((i = 0; i < 100; i++)); do term_grace_dead "$sup" && break; sleep 0.1; done
        if [ -z "$detail" ] && ! term_grace_dead "$sup"; then
          detail="$variant/$phase: the supervisor outlived its verdict by more than ten seconds"
        elif [ -z "$detail" ] && [ "$phase" = fresh ] &&
             { [ -e "$run_dir/build" ] || [ -e "$run_dir/build.discard" ]; }; then
          detail="$variant/$phase: the fresh build directory outlived the supervisor: $(ls "$run_dir" | tr '\n' ' ')"
        elif [ -z "$detail" ] && [ "$phase" != resolve ]; then
          { [ "$(cat "$run_dir/slowest-skipped" 2>/dev/null)" = "the reader did not finish within 3s" ] &&
            term_grace_dead "$(cat "$pre.reader" 2>/dev/null)" && [ ! -e "$run_dir/trace.csexp" ]; } ||
            detail="$variant/$phase: the reader's tail: skip record '$(cat "$run_dir/slowest-skipped" 2>&1)', reader $(pstate "$(cat "$pre.reader" 2>/dev/null)")"
        fi
        ;;
      census)
        if [ -n "$took" ]; then
          census_detail="$census_detail $phase: settled in ${took}s without the census, so the leg cannot tell it;"
        elif term_grace_dead "$(cat "$esc")"; then
          census_detail="$census_detail $phase: the escapee died without the census;"
        fi ;;
      order)
        [ -f "$run_dir/exit" ] && [ "$((SECONDS - t0))" -le 10 ] &&
          order_detail="the verdict published within ten seconds with the reader first"
        [ -n "$order_detail" ] || [ -f "$run_dir/exit" ] || [ -s "$pre.reader" ] ||
          order_detail="the stand-in reader never ran, so the control proves nothing"
        ;;
    esac
    term_grace_cleanup "$run_dir" "$esc" "$pre.reader"
    kill -KILL "$launcher" 2>/dev/null; wait "$launcher" 2>/dev/null
    [ -z "$detail" ] || break 2
  done
done
cp "$SRC" "$repeat_root/tools/test-run.sh"
if [ -z "$detail" ]; then report 0 "$label"; else report 1 "$label" "$detail"; fi
if [ -n "$detail" ]; then
  skip "$nc_census" "the leg itself failed"; skip "$nc_order" "the leg itself failed"
  return
fi
if [ -z "$census_detail" ]; then report 0 "$nc_census"; else report 1 "$nc_census" "$census_detail"; fi
if [ -z "$order_detail" ]; then report 0 "$nc_order"; else report 1 "$nc_order" "$order_detail"; fi
}
term_grace_dead() { # <pid>: 0 iff gone (or a zombie no one here can reap)
  [ -n "$1" ] || return 0
  case $(pstate "$1") in '' | Z*) return 0 ;; *) return 1 ;; esac
}
term_grace_cleanup() { # <run dir> <escapee pid file> <reader pid file>
  local i
  harness_kill_recorded "$2" "$2.token"
  [ -s "$3" ] && kill -KILL "$(cat "$3")" 2>/dev/null
  [ -n "$1" ] || return 0
  harness_kill_recorded "$1/pgid" "$1/gtoken" group
  for ((i = 0; i < 100; i++)); do
    [ -s "$1/pid" ] && ! term_grace_dead "$(cat "$1/pid")" || break
    sleep 0.1
  done
  harness_kill_recorded "$1/pid" "$1/ptoken"
}
harness_leg_run '97: a TERMed run publishes its verdict and frees the lock inside the wrappers grace #lifecycle' leg_97

test_run_close
