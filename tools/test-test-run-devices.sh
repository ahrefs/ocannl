#!/usr/bin/env bash
# Tests for tools/test-run.sh: the device probe, the per-test cap and the builds of the backend
# readers.
#
#   tools/test-test-run-devices.sh          # run every leg of this member
#   tools/test-test-run-devices.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-devices.sh --only '^75:'   # only the legs whose names match
#   tools/test-test-run-devices.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-devices.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
# affected-reads: tools/action-durations.py tools/dune_trace_csexp.py
#
# Groups: #slot (130), #device (75, 76, 77, 91, 106, 128), #hermetic (70).
#
# Legs:
#  75-77 sit just before leg 70: a wedged device cannot hold a batch
#      (gh-ocannl-1211).
#  75. a test past --test-cap ends the run as TIMEOUT (142) naming it, the test
#      killed and the worktree idle, blaming a device only on a GPU batch; a
#      test inside the cap, a lifted cap, a slow dune and the slot's long-lived
#      holder do not (skipped where a $0-renamed fixture dune does not read
#      back as `dune` in ps); a ps serving a skewed etime (a resume from
#      suspend, gh-ocannl-1319) neither ends a run nor spares a hung test, and
#      a test that execs under new names is still capped.
#  76. a GPU batch whose device query does not answer is DEVICE UNHEALTHY (69),
#      the probe being the slot's command ahead of dune and dune never started;
#      an answer or a fast failure starts dune once; an unread batch asks every
#      GPU backend, a CPU batch none; the real probe is bin/device_props, built
#      inside the slot from DUNE_BUILD_DIR's tree.
# 106. slow aliases receive a four-hour run cap before launch, including files,
#      fresh and repeat; plan states the cap source, explicit caps win,
#      and the classifier reads dune's build targets (gh-ocannl-2340): an alias
#      after `build --` and an `--alias`/`--alias-rec` operand raise the
#      default, an `exec` argument, `runtest DIR` and `test` do not; and
#      tools/sweep.sh's test_cap_start_cmd reads the same argv at every call.
#  77. `plan` reports the probe and the per-test cap as `run` would apply them
#      (GPU batches only, not @slow, not where run resolves nothing), and asks
#      no device.
#  91 sits after leg 84: the per-test cap keys a test on its start token too
#      (gh-ocannl-1448) -- a stub ps and the watcher's /proc seam advance a 7 s
#      test's starttime at every listing, and it is never capped under 4 s;
#      held steady, the same test is capped.
# 130. only a located compiler error building the backend readers ends a
#      run before the slot. A lock or signal still requires a GPU token.
#      Neither a plan nor a repeat takes a slot, so both continue. With
#      --expect-backend a held build lock is the verdict's own cause, where a
#      reader that failed otherwise says it did not build.
# 128. the constructor probe's OCAMLPARAM reaches the batch's build and the
#      reachability tool only; the backend readers and device probe build
#      with it unset, and a helper the probe's edit breaks is rebuilt once
#      with warnings non-fatal, a failed reader attempt's output kept out of
#      the run's log.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through slot

# ---------------------------------------------------------------------------
# Legs 75-77: a wedged device cannot hold a batch (gh-ocannl-1211)
# ---------------------------------------------------------------------------
# A GPU fault on tuf left every later test of a HIP batch spinning in device
# init, eight at once, for 32 minutes, under a run cap with half an hour to
# go. Two bounds answer it: the per-test cap ends the run once a test outlives
# it (75), and a GPU batch's device probe refuses to start dune when a fresh
# device query does not answer (76); `plan` reports both (77).
#
# Leg 75: the per-test cap. A test past it ends the run as the run's cap
# would -- TIMEOUT, 142, the test named -- long before the test would end, the
# test killed and the worktree idle. Controls: a test inside the cap passes;
# OCANNL_TOOL_PER_TEST_CAP is the default, and --test-cap 0 lifts it; and
# neither a slow dune nor the slot's own long-lived holder, which is no child
# of dune, is taken for a test (a watcher counting every process group of the
# run would end both runs). The message blames a device only on a GPU batch,
# and always names the remedy. Tests are timed on the watcher's own clock:
# a stub ps serving every etime as 1.2 million years, as minix's procps did
# after a resume (gh-ocannl-1319), neither ends a run nor spares a hung test,
# and the stub's log shows it served the watcher. A bad value is refused
# before dune runs. The fixture's dune is perl renamed through $0, which Linux
# (prctl) and macOS (the argv area BSD ps reads) both show as the process
# name; the leg skips only where a renamed process does not read back as
# `dune` (Git Bash, say).
leg_75() {
test_cap_label="test cap: a test past --test-cap ends the run as TIMEOUT naming it; a test inside it, a skewed ps etime, a slow dune and the slot's holder do not"
perl -e '$0 = "dune"; sleep 10' </dev/null >/dev/null 2>&1 &
test_cap_named=$!
sleep 0.3
test_cap_named_ok=
ps -A -o pid= -o comm= 2>/dev/null | grep -Eq "^ *$test_cap_named +(.*/)?dune$" && test_cap_named_ok=1
kill "$test_cap_named" 2>/dev/null
wait "$test_cap_named" 2>/dev/null
if [ -z "${test_cap_named_ok:-}" ]; then
  skip "$test_cap_label" "a process renamed through \$0 does not read back as dune in ps here"
else
  test_cap_detail=
  test_cap_n=0
  test_cap_start=$SECONDS
  test_cap_n=$((test_cap_n + 1))
  export REPEAT_TEST_ACTION_PID=$TMP/test-cap-action-$test_cap_n.pid
  argv_mode=action argv_probe test-cap-hung run --test-cap 2 build @cheap
  test_cap_took=$((SECONDS - test_cap_start))
  test_cap_action=$(cat "$REPEAT_TEST_ACTION_PID" 2>/dev/null)
  case $argv_out in
    *"verdict: TIMEOUT (a test outlived the per-test cap; run was killed, not judged) (exit 142)"*"hung test: sleep 60"*"past the 2s per-test cap"*) ;;
    *) test_cap_detail="hung: digest: $argv_out" ;;
  esac
  [ -n "$test_cap_detail" ] || [ "$argv_rc" = 142 ] || test_cap_detail="hung: exit $argv_rc (want 142)"
  [ -n "$test_cap_detail" ] || [ "$test_cap_took" -lt 20 ] ||
    test_cap_detail="hung: the run took ${test_cap_took}s under a 2s test cap"
  [ -n "$test_cap_detail" ] || [ -n "$test_cap_action" ] || test_cap_detail="hung: the test never started"
  if [ -z "$test_cap_detail" ]; then
    case $(pstate "$test_cap_action") in
      '' | Z) ;;
      *) test_cap_detail="hung: the test (pid $test_cap_action) survived the run"
         kill -KILL "$test_cap_action" 2>/dev/null ;;
    esac
  fi
  [ -n "$test_cap_detail" ] || grep -q "^test-run: per-test cap: pid $test_cap_action has run" "$argv_dir/log" ||
    test_cap_detail="hung: the log does not name the test: $(cat "$argv_dir/log")"
  # A CPU batch is told the remedy and never sent looking for a GPU fault.
  [ -n "$test_cap_detail" ] || grep -qF "rerun with --test-cap 0" <<<"$argv_out" ||
    test_cap_detail="hung: the digest names no remedy: $argv_out"
  if [ -z "$test_cap_detail" ] &&
     { cat "$argv_dir/log"; printf '%s\n' "$argv_out"; } | grep -qi "wedged device\|kernel journal"; then
    test_cap_detail="hung: a CPU batch's run blames a device: $argv_out $(cat "$argv_dir/log")"
  fi
  [ -n "$test_cap_detail" ] ||
    OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-test-cap-hung "$repeat_root/tools/test-run.sh" idle >/dev/null 2>&1 ||
    test_cap_detail="hung: the worktree is not idle after the run"
  for probe in "inside:3:1:0" "env-default:1:4:142" "lifted:1:3:0"; do
    [ -z "$test_cap_detail" ] || break
    IFS=: read -r tag cap_s secs want <<<"$probe"
    test_cap_n=$((test_cap_n + 1))
    REPEAT_TEST_ACTION_PID=$TMP/test-cap-action-$test_cap_n.pid
    case $tag in
      inside) REPEAT_TEST_ACTION_SECS=$secs argv_mode=action \
                argv_probe "test-cap-$tag" run --test-cap "$cap_s" build @cheap ;;
      lifted) OCANNL_TOOL_PER_TEST_CAP=$cap_s REPEAT_TEST_ACTION_SECS=$secs argv_mode=action \
                argv_probe "test-cap-$tag" run --test-cap 0 build @cheap ;;
      *) OCANNL_TOOL_PER_TEST_CAP=$cap_s REPEAT_TEST_ACTION_SECS=$secs argv_mode=action \
           argv_probe "test-cap-$tag" run build @cheap ;;
    esac
    [ "$argv_rc" = "$want" ] || { test_cap_detail="$tag: exit $argv_rc (want $want): $argv_out"; break; }
    if [ "$want" = 0 ] && [ -e "$argv_dir/test-cap" ]; then
      test_cap_detail="$tag: a passing run left a test-cap record"
    fi
  done
  # A skewed ps clock (gh-ocannl-1319): after a resume from suspend, minix's
  # procps reported a test a minute old as 38109073018720s old, and the cap
  # ended the run. A ps on PATH that serves every etime as that age: a test
  # inside the cap still passes, a hung one is still capped, and the stub's
  # log proves the watcher was served the skewed etime.
  if [ -z "$test_cap_detail" ]; then
    skew_bin=$TMP/test-cap-skew-bin
    mkdir -p "$skew_bin"
    : >"$TMP/test-cap-skew.served"
    cat >"$skew_bin/ps" <<EOF
#!/usr/bin/env perl
# The real ps, with every etime column replaced by 441077234-07:58:40.
my @cols;
for (my \$i = 0; \$i < \$#ARGV; \$i++) { push @cols, \$ARGV[\$i + 1] if \$ARGV[\$i] eq "-o" }
my (\$at) = grep { \$cols[\$_] =~ /^etime=?\$/ } 0 .. \$#cols;
open my \$ps, "-|", "$(command -v ps)", @ARGV or exit 1;
while (my \$line = <\$ps>) {
  if (defined \$at) {
    chomp \$line;
    my @f = split " ", \$line, scalar @cols;
    if (@f == @cols) {
      \$f[\$at] = "441077234-07:58:40";
      \$line = join(" ", @f);
      if (open my \$log, ">>", "$TMP/test-cap-skew.served") { print \$log "\$line\n"; close \$log }
    }
    \$line .= "\n";
  }
  print \$line;
}
close \$ps;
exit(\$? >> 8);
EOF
    chmod +x "$skew_bin/ps"
    for probe in "skew-inside:4:2:0" "skew-hung:2:60:142"; do
      [ -z "$test_cap_detail" ] || break
      IFS=: read -r tag cap_s secs want <<<"$probe"
      test_cap_n=$((test_cap_n + 1))
      REPEAT_TEST_ACTION_PID=$TMP/test-cap-action-$test_cap_n.pid
      : >"$TMP/test-cap-skew.served"
      PATH=$skew_bin:$PATH REPEAT_TEST_ACTION_SECS=$secs argv_mode=action \
        argv_probe "test-cap-$tag" run --test-cap "$cap_s" build @cheap
      test_cap_action=$(cat "$REPEAT_TEST_ACTION_PID" 2>/dev/null)
      [ "$argv_rc" = "$want" ] || { test_cap_detail="$tag: exit $argv_rc (want $want): $argv_out $(cat "$argv_dir/log")"; break; }
      grep -q "^ *$test_cap_action .*441077234-07:58:40" "$TMP/test-cap-skew.served" ||
        { test_cap_detail="$tag: the watcher was never served the test's skewed etime: $(head -c 2000 "$TMP/test-cap-skew.served")"; break; }
      if [ "$want" = 0 ]; then
        [ ! -e "$argv_dir/test-cap" ] || test_cap_detail="$tag: a passing run left a test-cap record"
      else
        grep -Eq "^test-run: per-test cap: pid $test_cap_action has run [0-9]{1,2}s, past the 2s cap" "$argv_dir/log" ||
          test_cap_detail="$tag: the log does not name the test at its own age: $(cat "$argv_dir/log")"
        case $(pstate "$test_cap_action") in
          '' | Z) ;;
          *) test_cap_detail="$tag: the test (pid $test_cap_action) survived the run"
             kill -KILL "$test_cap_action" 2>/dev/null ;;
        esac
      fi
    done
  fi
  # A test that execs keeps its pid and changes its name: a wrapper handing
  # over to the real program, here a chain of ten 1.2s hops, each renamed. Its
  # age runs on across the renames, so a 4s cap ends the run long before the
  # chain would; a watcher restarting the age at each rename never would.
  if [ -z "$test_cap_detail" ]; then
    cat >"$TMP/test-cap-hops.pl" <<'EOF'
my $n = shift;
$0 = "hop$n";
select undef, undef, undef, 1.2;
exit 0 if $n >= 10;
exec $^X, __FILE__, $n + 1;
EOF
    test_cap_n=$((test_cap_n + 1))
    REPEAT_TEST_ACTION_PID=$TMP/test-cap-action-$test_cap_n.pid
    REPEAT_TEST_ACTION_HOPS=$TMP/test-cap-hops.pl argv_mode=action \
      argv_probe test-cap-renamed run --test-cap 4 build @cheap
    test_cap_action=$(cat "$REPEAT_TEST_ACTION_PID" 2>/dev/null)
    { [ "$argv_rc" = 142 ] && [ -n "$test_cap_action" ] &&
      grep -q "^test-run: per-test cap: pid $test_cap_action has run" "$argv_dir/log"; } ||
      test_cap_detail="renamed: exit $argv_rc (want 142, the test pid ${test_cap_action:-unknown} named): $argv_out $(cat "$argv_dir/log")"
    case $(pstate "$test_cap_action") in
      '' | Z) ;;
      *) [ -n "$test_cap_detail" ] || test_cap_detail="renamed: the test (pid $test_cap_action) survived the run"
         kill -KILL "$test_cap_action" 2>/dev/null ;;
    esac
  fi
  if [ -z "$test_cap_detail" ]; then
    : >"$TMP/test-cap-holder.fw"
    FAKE_FW_CALLS=$TMP/test-cap-holder.fw FAKE_FW_MODE=holder OCANNL_TOOL_FLEET_WORKER=$slot_fake \
    REPEAT_TEST_ACTION_SECS=4 argv_mode=slow_dune argv_probe test-cap-holder run --test-cap 1 build @cheap
    { [ "$argv_rc" = 0 ] && [ "$(grep -c -- '--probe' "$TMP/test-cap-holder.fw")" = 1 ] &&
      [ "$(grep -vc -- '--probe' "$TMP/test-cap-holder.fw")" = 1 ]; } ||
      test_cap_detail="slow dune beside the slot's holder: exit $argv_rc (want 0; slot calls: $(cat "$TMP/test-cap-holder.fw")): $argv_out"
  fi
  # ...and a GPU batch's hung test is pointed at the kernel journal.
  if [ -z "$test_cap_detail" ]; then
    test_cap_n=$((test_cap_n + 1))
    REPEAT_TEST_ACTION_PID=$TMP/test-cap-action-$test_cap_n.pid
    argv_mode=action slot_probe test-cap-gpu hold hip cc run --test-cap 2 build @cheap
    { [ "$argv_rc" = 142 ] && grep -qF "read the kernel journal" <<<"$argv_out" &&
      grep -q "a wedged device hangs every test after it" "$argv_dir/log"; } ||
      test_cap_detail="a GPU batch's hung test: exit $argv_rc; digest: $argv_out"
  fi
  if [ -z "$test_cap_detail" ]; then
    argv_probe test-cap-bad run --test-cap 2x build @cheap
    { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && grep -q -- "--test-cap must be a nonnegative integer" <<<"$argv_err"; } ||
      test_cap_detail="a bad value: exit $argv_rc; dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
  fi
  unset REPEAT_TEST_ACTION_PID
  if [ -z "$test_cap_detail" ]; then report 0 "$test_cap_label"; else report 1 "$test_cap_label" "$test_cap_detail"; fi
fi
}
harness_leg_run '75: the per-test cap #device' leg_75

shared_through device_probe
leg_76() {
probe_label="device probe: a GPU batch whose fresh device query does not answer is DEVICE UNHEALTHY, dune never started"
probe_detail=
probe_root=$(cd "$repeat_root" && pwd -P)
probe_hang_run pid probe-hang hip cc hip "" run build @cheap
case $argv_out in
  *"verdict: DEVICE UNHEALTHY (a fresh device query did not answer; nothing ran) (exit 69)"*"hip: NO ANSWER within ${probe_cap}s"*) ;;
  *) probe_detail="hang: digest: $argv_out" ;;
esac
[ -n "$probe_detail" ] || { [ "$argv_rc" = 69 ] && [ -z "$argv_calls" ]; } ||
  probe_detail="hang: exit $argv_rc (want 69); dune calls: ${argv_calls:-<none>}"
[ -n "$probe_detail" ] || [ "$probe_hang_took" -lt $((probe_cap + 14)) ] ||
  probe_detail="hang: the refusal took ${probe_hang_took}s under a ${probe_cap}s bound"
case $slot_calls in
  "execution slot --wait 600 --gpu -- "*" $probe_root/tools/test-run.sh _probe dune $probe_fake $probe_cap hip -- dune build @cheap") ;;
  *) [ -n "$probe_detail" ] || probe_detail="hang: the probe is not the slot's command, ahead of dune: $slot_calls" ;;
esac
[ -n "$probe_detail" ] || [ "$probe_calls" = "$probe_root/test/config --ocannl_backend=hip" ] ||
  probe_detail="hang: the query was not asked once, for hip, from test/config: $probe_calls"
[ -n "$probe_detail" ] || grep -q "did not answer within ${probe_cap}s" "$argv_dir/log" ||
  probe_detail="hang: the log does not say why dune never started: $(cat "$argv_dir/log")"
if [ -z "$probe_detail" ]; then
  probe_pid=$(cat "$TMP/probe-hang.probe.pid" 2>/dev/null)
  if [ -z "$probe_pid" ]; then
    probe_detail="hang: the stand-in recorded its call but no pid within ${probe_cap}s"
  else
    case $(pstate "$probe_pid") in
      '' | Z) ;;
      *) probe_detail="hang: the query (pid $probe_pid) survived its bound"; kill -KILL "$probe_pid" 2>/dev/null ;;
    esac
  fi
fi
# A stand-in KILLed before it recorded its start -- as one was on a loaded box (gh-ocannl-1366) --
# does not fail the leg: its run is repeated under a wider bound, and that run is judged. The
# first run's stand-in records nothing by construction (the marker), not by a race with the
# bound, so the judged run is exactly the second, bounded at 3s.
if [ -z "$probe_detail" ]; then
  : >"$TMP/probe-late.probe.unstarted"
  probe_hang_late=1 probe_hang_run pid probe-late hip cc hip "" run build @cheap
  probe_pid=$(cat "$TMP/probe-late.probe.pid" 2>/dev/null)
  { [ "$probe_cap" = 3 ] && [ ! -e "$TMP/probe-late.probe.unstarted" ] && [ "$argv_rc" = 69 ] &&
    [ -z "$argv_calls" ] && [ -n "$probe_pid" ] &&
    [ "$probe_calls" = "$probe_root/test/config --ocannl_backend=hip" ] &&
    grep -qF "hip: NO ANSWER within 3s" "$argv_dir/device-probe"; } ||
    probe_detail="unstarted: judged under ${probe_cap}s (want 3s); exit $argv_rc (want 69); dune calls: ${argv_calls:-<none>}; probes: ${probe_calls:-<none>}"
  case ${probe_pid:+$(pstate "$probe_pid")} in
    '' | Z) ;;
    *) kill -KILL "$probe_pid" 2>/dev/null
       [ -n "$probe_detail" ] || probe_detail="unstarted: the query (pid $probe_pid) survived its bound" ;;
  esac
fi
# A query a forking stand-in left behind is killed with it: the bound KILLs the query's whole
# process group (Codex review round 2 on PR #1172).
if [ -z "$probe_detail" ]; then
  FAKE_PROBE_FORK=1 probe_hang_run child probe-fork hip cc hip "" run build @cheap
  probe_child=$(cat "$TMP/probe-fork.probe.child" 2>/dev/null)
  if [ "$argv_rc" != 69 ] || [ -z "$probe_child" ]; then
    probe_detail="fork: exit $argv_rc (want 69); forked query: ${probe_child:-none recorded}"
  else
    case $(pstate "$probe_child") in
      '' | Z) ;;
      *) probe_detail="fork: the forked query (pid $probe_child) outlived the bound"
         kill -KILL "$probe_child" 2>/dev/null ;;
    esac
  fi
fi
# An answer, and a fast failure, start dune once under the same slot call.
for probe in "answer::hip: answered in" "absent:hip:hip: failed fast (exit 2"; do
  [ -z "$probe_detail" ] || break
  IFS=: read -r tag absent want <<<"$probe"
  probe_run "probe-$tag" hip cc "" "$absent" run build @cheap
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build @cheap" ] && grep -qF -- "$want" <<<"$argv_out" &&
    [ "$probe_calls" = "$probe_root/test/config --ocannl_backend=hip" ]; } ||
    probe_detail="$tag: exit $argv_rc; dune calls: ${argv_calls:-<none>}; probes: $probe_calls; digest: $argv_out"
done
# An unread batch holds any backend: every GPU one is asked, in order.
if [ -z "$probe_detail" ]; then
  probe_run probe-unread cc fail "" "cuda metal" run build @cheap
  probe_asked=$(sed 's/.*--ocannl_backend=//' <<<"$probe_calls" | paste -s -d ' ' -)
  { [ "$argv_rc" = 0 ] && [ "$probe_asked" = "cuda hip metal" ]; } ||
    probe_detail="unread: exit $argv_rc; asked: $probe_asked (want cuda hip metal)"
fi
# A CPU batch asks nothing, and its slot call is the bare one.
if [ -z "$probe_detail" ]; then
  probe_run probe-cpu cc cc hip "" run build @cheap
  { [ "$argv_rc" = 0 ] && [ -z "$probe_calls" ] &&
    [ "$slot_calls" = "execution slot --wait 600 --cpu -- dune build @cheap" ]; } ||
    probe_detail="cpu: exit $argv_rc; probes: ${probe_calls:-<none>}; slot call: $slot_calls"
fi
# Without a stand-in the probe is bin/device_props, built by `_probe` inside
# the slot -- after the slot call, before the batch's own dune -- from the
# tree dune is pointed at. The fixture dune builds nothing, so the batch is
# recorded as not probed and still starts.
if [ -z "$probe_detail" ] && [ "$(uname -s)" != Darwin ]; then
  for build_dir in "" elsewhere; do
    : >"$TMP/probe-build.probe"
    FAKE_PROBE_CALLS=$TMP/probe-build.probe OCANNL_TOOL_DEVICE_PROBE= DUNE_BUILD_DIR=$build_dir \
      slot_probe "probe-build${build_dir:+-$build_dir}" hold hip cc run build @cheap
    want_exe=$probe_root/${build_dir:-_build}/default/bin/device_props.exe
    { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build ./bin/device_props.exe
build @cheap" ] && grep -qF "not probed: $want_exe did not build" "$argv_dir/device-probe" &&
      [ ! -s "$TMP/probe-build.probe" ]; } ||
      { probe_detail="the real probe (DUNE_BUILD_DIR=${build_dir:-unset}): exit $argv_rc; dune calls: $argv_calls; record: $(cat "$argv_dir/device-probe" 2>/dev/null)"; break; }
  done
fi
if [ -z "$probe_detail" ]; then report 0 "$probe_label"; else report 1 "$probe_label" "$probe_detail"; fi
}
harness_leg_run '76: the device probe #device' leg_76

leg_130() {
  local failure label="backend reader build" readers="build ./test/config/ocannl_read_config.exe ./test/config/ocannl_slot_kind.exe"
  local OCANNL_TOOL_READ_CONFIG= OCANNL_TOOL_SLOT_KIND= FLEET_SLOT_HELD="fakebox 4 4 cpu"
  # The caller's would move the build directory named below, and retry the build.
  local DUNE_BUILD_DIR= OCAMLPARAM=
  export OCANNL_TOOL_READ_CONFIG OCANNL_TOOL_SLOT_KIND FLEET_SLOT_HELD DUNE_BUILD_DIR OCAMLPARAM
  for failure in compile lock config signal; do
    REPEAT_TEST_READER_FAILURE=$failure slot_probe "reader-$failure" hold cc cc run build @cheap
    if [ "$failure" = compile ]; then
      if [ "$argv_rc" = 65 ] && [ -z "$slot_calls" ] && [ "$argv_calls" = "$readers" ] &&
         grep -q 'verdict: BUILD FAILED.*backend readers' <<<"$argv_out" &&
         grep -qF 'Error: Unbound value y' <<<"$argv_out"; then
        report 0 "$label: compile error before the slot"
      else
        report 1 "$label: compile error before the slot" "exit $argv_rc; slot: $slot_calls; dune: $argv_calls; digest: $argv_out"
      fi
    elif [ "$argv_rc" = 75 ] && [ "$slot_calls" = "execution slot --wait 600 --gpu -- dune build @cheap" ]; then
      report 0 "$label: $failure still needs a GPU token"
    else
      report 1 "$label: $failure still needs a GPU token" "exit $argv_rc; slot: $slot_calls; digest: $argv_out"
    fi
  done
  local lock want fails held="another dune holds the lock of "
  for lock in lock forwarded relocated config; do
    fails=$lock DUNE_BUILD_DIR=
    [ "$lock" != relocated ] || fails=lock DUNE_BUILD_DIR=elsewhere
    REPEAT_TEST_READER_FAILURE=$fails slot_probe "reader-expect-$lock" hold cc cc run --expect-backend cc build @cheap
    case $lock in
      config) want="verdict: BACKEND REFUSED (the batch's backends are unread: the backend readers did not build " ;;
      *) want="verdict: BACKEND REFUSED (the batch's backends are unread: $held$(cd "$repeat_root" && pwd -P)/${DUNE_BUILD_DIR:-_build}; " ;;
    esac
    if [ "$argv_rc" = 2 ] && [ -z "$slot_calls" ] && [ "$argv_calls" = "$readers" ] && grep -qF -- "$want" <<<"$argv_out" &&
       { [ "$lock" != config ] || ! grep -qF -- "$held" <<<"$argv_out"; }; then
      report 0 "$label: --expect-backend names the cause in its verdict ($lock)"
    else
      report 1 "$label: --expect-backend names the cause in its verdict ($lock)" "exit $argv_rc; slot: $slot_calls; dune: $argv_calls; digest: $argv_out"
    fi
  done
  DUNE_BUILD_DIR=
  # The wordings are one set, which the harnesses of the other two tools hold
  # against a real dune.
  want=$(grep -hoE "grep -qE 'Another Dune instance[^']*'" "$subject_root/tools/batch-backends.sh" \
    "$HERE/typecheck-scan-cases.sh" "$HERE/comment-only-check.sh")
  if [ "$(grep -c '' <<<"$want")" = 3 ] && [ "$(sort -u <<<"$want" | grep -c '')" = 1 ]; then
    report 0 "$label: the lock's wordings are those the other tools match"
  else report 1 "$label: the lock's wordings are those the other tools match" "$want"; fi
  REPEAT_TEST_READER_FAILURE=compile slot_probe reader-plan hold cc cc plan build @cheap
  if [ "$argv_rc" = 0 ] && [ -z "$slot_calls" ] &&
     grep -q 'backends: any backend .*backend readers did not build' <<<"$argv_out"; then
    report 0 "$label: plan remains conservative"
  else
    report 1 "$label: plan remains conservative" "exit $argv_rc; slot: $slot_calls; plan: $argv_out"
  fi
  REPEAT_TEST_READER_FAILURE=compile slot_probe reader-repeat hold cc cc repeat 2 build @cheap
  if [ "$argv_rc" = 0 ] && [ -z "$slot_calls" ] && grep -qxF "$readers" <<<"$argv_calls" &&
     [ "$(grep -c '^build .*@cheap' <<<"$argv_calls")" = 2 ]; then
    report 0 "$label: repeat still runs both iterations"
  else
    report 1 "$label: repeat still runs both iterations" "exit $argv_rc; slot: $slot_calls; dune: $argv_calls; output: $argv_out"
  fi
}
harness_leg_run '130: backend reader build failures #slot' leg_130

# The fixture stands in for Dune's build products so the runner must issue
# its helper builds. Slot_kind's own cases pin its diagnostic allowlist, so
# here the reachability stand-in records the OCAMLPARAM it ran under: the
# caller's, which it classifies, not the helpers' scrubbed one.
leg_128() {
  local label="OCAMLPARAM reaches the requested build and stays out of helper builds"
  local param='_,warn-error=-a,error-style=short' calls=$TMP/ocamlparam.calls
  local reach_env=$TMP/ocamlparam.reach-env
  local build=$TMP/ocamlparam-build readers=./test/config/ocannl_read_config.exe
  readers="$readers ./test/config/ocannl_slot_kind.exe"
  mkdir -p "$build/default/test/config"
  cp "$batch_reader" "$build/default/test/config/ocannl_read_config.exe"
  cp "$batch_reach" "$build/default/test/config/ocannl_slot_kind.exe"

  : >"$calls"
  : >"$reach_env"
  OCAMLPARAM=$param REPEAT_TEST_OCAMLPARAM_CALLS=$calls FAKE_REACH_OCAMLPARAM=$reach_env \
    DUNE_BUILD_DIR=$build OCANNL_TOOL_READ_CONFIG= OCANNL_TOOL_SLOT_KIND= FAKE_REACH=end \
    slot_probe ocamlparam-cpu hold cc cc run build @check
  if [ "$argv_rc" = 0 ] &&
     [ "$slot_calls" = "execution slot --wait 600 --cpu -- dune build @check" ] &&
     [ "$(cat "$calls")" = "build $readers: <unset>
build @check: $param" ] &&
     [ "$(cat "$reach_env")" = "$param" ]; then
    report 0 "$label (CPU)"
  else
    report 1 "$label (CPU)" \
      "exit $argv_rc; slot: $slot_calls; dune: $(cat "$calls"); reach saw: $(cat "$reach_env")"
  fi

  # A probe's edit breaks the scrubbed reader build: the retry relaxes warnings
  # alone, the reachability tool still classifies the caller's OCAMLPARAM, and
  # the run's log never sees the failed attempt.
  : >"$calls"
  : >"$reach_env"
  OCAMLPARAM=$param REPEAT_TEST_OCAMLPARAM_CALLS=$calls FAKE_REACH_OCAMLPARAM=$reach_env \
    REPEAT_TEST_HELPERS_NEED_OCAMLPARAM=1 \
    DUNE_BUILD_DIR=$build OCANNL_TOOL_READ_CONFIG= OCANNL_TOOL_SLOT_KIND= FAKE_REACH=end \
    slot_probe ocamlparam-retry hold cc cc run build @check
  if [ "$argv_rc" = 0 ] &&
     [ "$slot_calls" = "execution slot --wait 600 --cpu -- dune build @check" ] &&
     [ "$(cat "$calls")" = "build $readers: <unset>
build $readers: _,warn-error=-a
build @check: $param" ] &&
     [ "$(cat "$reach_env")" = "$param" ] &&
     [ -f "$argv_dir/log" ] && ! grep -q 'fixture probe constructor' "$argv_dir/log"; then
    report 0 "$label (reader retry)"
  else
    report 1 "$label (reader retry)" \
      "exit $argv_rc; slot: $slot_calls; dune: $(cat "$calls"); reach saw: $(cat "$reach_env"); log: ${argv_dir:-<none>}/log"
  fi

  # The GPU path reaches the device probe's build under its slot, which the
  # probe's edit breaks as it breaks the readers: each is retried once. The
  # fixture supplies no probe binary, so the runner starts the batch after it.
  if [ "$(uname -s)" != Darwin ]; then
    : >"$calls"
    OCAMLPARAM=$param REPEAT_TEST_OCAMLPARAM_CALLS=$calls REPEAT_TEST_HELPERS_NEED_OCAMLPARAM=1 \
      DUNE_BUILD_DIR=$build OCANNL_TOOL_READ_CONFIG= OCANNL_TOOL_SLOT_KIND= OCANNL_TOOL_DEVICE_PROBE= \
      slot_probe ocamlparam-gpu hold hip cc run build @cheap
    if [ "$argv_rc" = 0 ] &&
       [ "$(cat "$calls")" = "build $readers: <unset>
build $readers: _,warn-error=-a
build ./bin/device_props.exe: <unset>
build ./bin/device_props.exe: _,warn-error=-a
build @cheap: $param" ]; then
      report 0 "$label (GPU fixture)"
    else
      report 1 "$label (GPU fixture)" "exit $argv_rc; dune: $(cat "$calls")"
    fi
  fi
}
harness_leg_run '128: OCAMLPARAM is isolated from helper builds #device' leg_128

# Leg 77: `plan` reports the probe and the per-test cap, and asks no device.
leg_77() {
plan_probe_detail=
probe_run probe-plan hip cc "" "" plan build @cheap
{ [ "$argv_rc" = 0 ] && [ -z "$argv_calls" ] && [ -z "$probe_calls" ] &&
  grep -qF "device probe: hip, bounded at ${probe_answer_cap}s" <<<"$argv_out" &&
  grep -qF "test cap: 1500s for each process dune starts, the default for a GPU batch" <<<"$argv_out"; } ||
  plan_probe_detail="gpu: exit $argv_rc; probes: ${probe_calls:-<none>}; plan: $argv_out"
# Training and slow targets rely on the batch cap by default, even when
# combined with regular GPU tests. An explicit per-test cap still applies.
for probe in "cpu|cc|build @cheap|test cap: none (no default: a CPU batch)" \
             "slow|hip|build @test/training/slow-fixture_conv|test cap: none (no default: the targets reach the slow tests (@test/training/slow-fixture_conv); a wedged device" \
             "train-combined|hip|build @runtest @train|test cap: none (no default: the targets reach the training tests (@train)" \
             "train-member|hip|build @test/training/train-mlp_names|test cap: none (no default: the targets reach the training tests (@test/training/train-mlp_names)" \
             "train-asked|hip|--test-cap 1800 build @train|test cap: 1800s for each process dune starts, asked for" \
             "slow-asked|hip|--test-cap 9000 build @slow|test cap: 9000s for each process dune starts, asked for" \
             "cpu-lifted|cc|--test-cap 0 build @cheap|test cap: none (--test-cap 0)"; do
  [ -z "$plan_probe_detail" ] || break
  IFS='|' read -r tag bt argv want <<<"$probe"
  # shellcheck disable=SC2086  # the argv is word-split on purpose
  probe_run "probe-plan-$tag" "$bt" cc "" "" plan $argv
  { [ "$argv_rc" = 0 ] && grep -qF -- "$want" <<<"$argv_out"; } ||
    plan_probe_detail="$tag: exit $argv_rc; want '$want'; plan: $argv_out"
done
# Where run resolves no backends (no fleet slot, no width hazard), plan
# reports neither bound, however its own resolution reads the batch.
if [ -z "$plan_probe_detail" ]; then
  FAKE_BACKEND_TEST=hip OCANNL_TOOL_DEVICE_PROBE=$probe_fake argv_probe probe-plan-unread plan build @cheap
  { [ "$argv_rc" = 0 ] && grep -qF "device probe: none" <<<"$argv_out" &&
    grep -qF "test cap: none (no default: run does not resolve" <<<"$argv_out"; } ||
    plan_probe_detail="no slot, no hazard: exit $argv_rc; plan: $argv_out"
fi
if [ -z "$plan_probe_detail" ]; then
  report 0 "plan: reports the device probe and the per-test cap, asking no device"
else
  report 1 "plan: reports the device probe and the per-test cap, asking no device" "$plan_probe_detail"
fi
}
harness_leg_run '77: plan reports the probe and the per-test cap #device' leg_77
# The cap must be selected before launching the supervisor: checking only the
# plan text would miss a run still cut at the old bound. Fixture actions return
# immediately; their recorded cap proves the budget without waiting four hours.
leg_106() {
  local OCANNL_TOOL_TEST_CAP= d= probe tag argv want source sweep_calls sweep_argv_calls fn
  local SLOW_RUN_CAP_DEFAULT TRAIN_RUN_CAP_DEFAULT
  local cap_helper=$subject_root/tools/per-test-cap.sh
  local cap_label="slow and training run caps and their sources"
  if [ -z "$subject_rev" ]; then
    cap_helper=$HERE/per-test-cap.sh
  elif [ ! -r "$cap_helper" ]; then
    skip "$cap_label" "revision $subject_commit does not stage tools/per-test-cap.sh"
    return
  fi
  . "$cap_helper"
  if [ -n "$subject_rev" ] &&
    { [ -z "${SLOW_RUN_CAP_DEFAULT+x}" ] || [ -z "${TRAIN_RUN_CAP_DEFAULT+x}" ]; }; then
    skip "$cap_label" "revision $subject_commit does not define both the slow and training cap defaults"
    return
  fi
  for probe in "ordinary|plan build @cheap|3600" \
               "slow|plan build @slow|$SLOW_RUN_CAP_DEFAULT" \
               "member|plan build @@test/training/slow-fixture_conv|$SLOW_RUN_CAP_DEFAULT" \
               "short|plan --cap 9 build @slow|9" \
               "lifted|plan --cap 0 build @slow|0" \
               "separator|plan exec prog -- @slow|3600" \
               "train|plan build @train|$TRAIN_RUN_CAP_DEFAULT" \
               "combined|plan build @runtest @train|$TRAIN_RUN_CAP_DEFAULT" \
               "train-member|plan build @test/training/train-mlp_names|$TRAIN_RUN_CAP_DEFAULT" \
               "train-slow|plan build @train @slow|$SLOW_RUN_CAP_DEFAULT" \
               "train-short|plan --cap 9 build @runtest @train|9" \
               "train-separator|plan exec prog -- @train|3600" \
               "train-dashdash|plan build -- @runtest @train|$TRAIN_RUN_CAP_DEFAULT" \
               "train-alias-rec|plan build @runtest --alias-rec train|$TRAIN_RUN_CAP_DEFAULT" \
               "train-exec|plan exec /bin/echo @train|3600" \
               "slow-dashdash|plan build -j 2 -- @slow|$SLOW_RUN_CAP_DEFAULT" \
               "slow-alias|plan build --alias=test/training/slow-fixture_conv|$SLOW_RUN_CAP_DEFAULT" \
               "slow-slash|plan build @test/training/slow-fixture_conv/|$SLOW_RUN_CAP_DEFAULT" \
               "runtest-dir|plan runtest test/training|3600" \
               "test-sub|plan test|3600"; do
    IFS='|' read -r tag argv want <<<"$probe"
    # shellcheck disable=SC2086  # fixture argv deliberately split
    probe_run "slow-cap-$tag" hip cc "" "" $argv
    { [ "$argv_rc" = 0 ] && grep -qF "run cap: ${want}s (" <<<"$argv_out"; } ||
      d="$tag: exit $argv_rc; plan: $argv_out"
    [ -z "$d" ] || break
    case $tag in
      slow | member | train-slow | slow-dashdash | slow-alias | slow-slash) source="the slow default" ;;
      train | combined | train-member | train-dashdash | train-alias-rec) source="the training default" ;;
      short | lifted | train-short) source="asked for" ;;
      *) source="the default" ;;
    esac
    grep -qF "run cap: ${want}s ($source" <<<"$argv_out" ||
      d="the plan lacks its cap source: $argv_out"
  done
  printf '%s\n' '@test/training/slow-fixture_conv' >"$TMP/slow-cap-targets"
  for probe in "run|run build @slow|$SLOW_RUN_CAP_DEFAULT" \
               "file|run --targets-file $TMP/slow-cap-targets build|$SLOW_RUN_CAP_DEFAULT" \
               "fresh|fresh @test/training/slow-fixture_conv|$SLOW_RUN_CAP_DEFAULT" \
               "repeat|repeat 2 build @slow|$SLOW_RUN_CAP_DEFAULT" \
               "override|run --cap 0 build @slow|0" \
               "train-run|run build @runtest @train|$TRAIN_RUN_CAP_DEFAULT" \
               "train-override|run --cap 0 build @runtest @train|0"; do
    [ -z "$d" ] || break
    IFS='|' read -r tag argv want <<<"$probe"
    # shellcheck disable=SC2086  # fixture argv deliberately split
    if [ "$tag" = fresh ]; then
      if ! command -v python3 >/dev/null 2>&1; then
        skip "fresh slow cap" "no python3 for the fixture action trace"
        continue
      fi
      stage_tool_script "$repeat_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
      synthetic_trace "$TMP/slow-cap.trace" /fake/build 'fixture_conv.exe|0|test/training/fixture_conv.exe.output'
      # shellcheck disable=SC2086  # fixture argv deliberately split
      REPEAT_TEST_TRACE=$TMP/slow-cap.trace REPEAT_TEST_MKBUILD=1 probe_run "slow-cap-$tag" hip cc "" "" $argv
    else
      # shellcheck disable=SC2086  # fixture argv deliberately split
      probe_run "slow-cap-$tag" hip cc "" "" $argv
    fi
    { [ "$argv_rc" = 0 ] && [ -n "$argv_calls" ] &&
      [ "$(cat "$argv_dir/cap" 2>/dev/null)" = "$want" ]; } ||
      d="$tag: exit $argv_rc; calls: $argv_calls; recorded cap: $(cat "$argv_dir/cap" 2>/dev/null)"
  done
  if [ -z "$d" ]; then
    OCANNL_TOOL_TEST_CAP=17 probe_run slow-cap-env hip cc "" "" run build @slow
    { [ "$argv_rc" = 0 ] && [ "$(cat "$argv_dir/cap" 2>/dev/null)" = 17 ]; } ||
      d="the environment cap was not kept: exit $argv_rc; cap: $(cat "$argv_dir/cap" 2>/dev/null)"
  fi
  # tools/sweep.sh's caller (gh-ocannl-2340): test_cap_start_cmd, extracted from the shipping
  # sweep with its helpers stubbed, hands the classifier the leg's dune argv, and every call site
  # passes one, its subcommand first -- a bare target list would read as no `build` at all. The
  # completion pass, extracted too, gets its watcher exactly when the dune line it emits does not
  # name `@slow`: the classifier's argv and the emitted command stay one.
  if [ -n "$subject_rev" ]; then
    skip "sweep: the cap classifier agrees with the emitted dune commands" \
      "--subject-rev stages per-test-cap.sh without the checkout's sweep.sh"
  elif [ -z "$d" ]; then
    : >"$TMP/sweep-test-cap.sh"
    for fn in test_cap_start_cmd suite_completion_cmd; do
      sed -n "/^$fn() {/,/^}/p" "$SWEEP_SRC" >"$TMP/sweep-fn.sh"
      case $(head -n 1 "$TMP/sweep-fn.sh") in
        "$fn() {"*) cat "$TMP/sweep-fn.sh" >>"$TMP/sweep-test-cap.sh" ;;
        *) d="sweep: cannot extract $fn from $SWEEP_SRC" ;;
      esac
    done
  fi
  if [ -z "$subject_rev" ] && [ -z "$d" ]; then
    (
      TEST_CAP=1500
      box_jobs_cpu_backend() { [ "$1" = cc ]; }
      unit_backend() { printf '%s' "$1"; }
      test_cap_dir() { printf '%s.test-cap' "$1"; }
      sq() { printf "'%s'" "$1"; }
      # shellcheck disable=SC1091  # extracted above
      . "$TMP/sweep-test-cap.sh"
      for probe in "watch|build @runtest @train" "watch|runtest test/training" \
                   "watch|build -j 1 @test/operations/runtest-x" \
                   "none|build -- @runtest @slow" "none|build @runtest --alias-rec slow" \
                   "none|build --alias=test/training/slow-fixture_conv"; do
        IFS='|' read -r want argv <<<"$probe"
        # shellcheck disable=SC2086  # fixture argv deliberately split
        if test_cap_start_cmd hip "$TMP/sweep-wt" $argv >/dev/null; then got=watch; else got=none; fi
        [ "$got" = "$want" ] || { echo "sweep: test_cap_start_cmd hip wt $argv: $got, not $want"; exit 1; }
      done
      unit_takes_slow() { [ "$SLOW" = 1 ]; }
      unit_suite() { printf '@runtest @train'; }
      verdict_records_env() { :; }
      unit_dune_env() { printf 'ENV'; }
      switch_dune_cmd() { printf 'dune'; }
      test_cap_stop_cmd() { printf 'STOP; '; }
      for probe in "0|watch|ENV dune build -j 1 @runtest @train;" \
                   "1|none|ENV dune build -j 1 @runtest @train @slow;"; do
        IFS='|' read -r SLOW want line <<<"$probe"
        out=$(suite_completion_cmd hip "$TMP/sweep-wt")
        case $out in *"perl -e "*) got=watch ;; *) got=none ;; esac
        case $out in *"$line"*) ;; *) echo "sweep: completion pass (SLOW=$SLOW) lacks '$line': $out"; exit 1 ;; esac
        [ "$got" = "$want" ] || { echo "sweep: completion pass (SLOW=$SLOW): $got, not $want"; exit 1; }
      done
    ) >"$TMP/sweep-test-cap.out" 2>&1 || d=$(cat "$TMP/sweep-test-cap.out")
  fi
  if [ -z "$subject_rev" ] && [ -z "$d" ]; then
    sweep_calls=$(grep -c 'test_cap_start_cmd "[^"]*" "[^"]*" ' "$SWEEP_SRC")
    sweep_argv_calls=$(grep -cE 'test_cap_start_cmd "[^"]*" "[^"]*" (build|runtest) ' "$SWEEP_SRC")
    [ "$sweep_calls" -gt 0 ] && [ "$sweep_calls" = "$sweep_argv_calls" ] ||
      d="sweep: $sweep_argv_calls of $sweep_calls test_cap_start_cmd call sites pass a dune subcommand first"
  fi
  if [ -z "$d" ]; then
    report 0 "slow and training targets get their default caps before launch; plan states the cap source; explicit caps win"
  else
    report 1 "slow and training targets get their default caps before launch; plan states the cap source; explicit caps win" "$d"
  fi
}
harness_leg_run '106: slow and training run caps and their sources #device' leg_106
shared_through renamed_dune

# ---------------------------------------------------------------------------
# Leg 91: the per-test cap tells a test from a process that took its pid (gh-ocannl-1448)
# ---------------------------------------------------------------------------
# The watcher keyed a test on its pid and its parent, so a process the system
# gave the same pid under the same dune within one poll inherited the first
# one's age and could be capped early (the residual staging#1254 left). It now
# also keys on the start token: /proc/<pid>/stat's starttime on Linux, ps's
# lstart elsewhere. A recycled pid cannot be arranged on demand, so a stub ps
# serves the watcher's listing unchanged and, through the watcher's seam
# (OCANNL_TOOL_TEST_CAP_PROC, a directory read ahead of /proc), a stat for the
# test whose starttime it advances on every listing: a 7 s test under a 4 s cap
# is then a new process at every poll and is never capped (on the base, which
# reads no token, it is). The control serves one starttime throughout, and the
# same test is capped: the seam's token is read, not ignored, and a token that
# stays the same keeps the test's age -- as the real readers' must, or leg 75's
# hung test would never be capped.
leg_91() {
tok_label="per-test cap: a test whose start token changes is a new process (never capped); one whose token stays is capped"
renamed_dune_readable
if [ -z "${test_cap_named_ok:-}" ]; then
  skip "$tok_label" "a process renamed through \$0 does not read back as dune in ps here"
  return
fi
tok_bin=$TMP/test-cap-token-bin
tok_proc=$TMP/test-cap-token-proc
mkdir -p "$tok_bin"
cat >"$tok_bin/ps" <<EOF
#!/usr/bin/env bash
# The real ps; on the watcher's listing (an etime column), a stat for the test
# under TOK_PROC first, its starttime the listing's number when TOK_ADVANCE is
# set and 4242 otherwise. Each one served is logged to TOK_SERVED.
case " \$* " in
  *" etime= "*)
    pid=\$(cat "\$REPEAT_TEST_ACTION_PID" 2>/dev/null)
    if [ -n "\$pid" ]; then
      n=\$(( \$(wc -l <"\$TOK_SERVED" 2>/dev/null || echo 0) + 1 ))
      start=4242
      [ -z "\${TOK_ADVANCE:-}" ] || start=\$((100000 + n))
      mkdir -p "\$TOK_PROC/\$pid"
      # The name holds ") " and numbers, as a native name may: only the LAST
      # ") " ends it, and a reader stopping at the first one reads a
      # constant field as the token.
      printf '%s (sl) 9 9) S 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 %s 0 0\n' "\$pid" "\$start" >"\$TOK_PROC/\$pid/stat.tmp"
      mv -f "\$TOK_PROC/\$pid/stat.tmp" "\$TOK_PROC/\$pid/stat"
      printf '%s %s\n' "\$pid" "\$start" >>"\$TOK_SERVED"
    fi ;;
esac
exec "$(command -v ps)" "\$@"
EOF
chmod +x "$tok_bin/ps"
tok_detail=
for probe in "advance:1:0" "stable::142"; do
  IFS=: read -r tag advance want <<<"$probe"
  rm -rf "$tok_proc"
  : >"$TMP/test-cap-token-$tag.served"
  REPEAT_TEST_ACTION_PID=$TMP/test-cap-token-$tag.pid
  rm -f "$REPEAT_TEST_ACTION_PID"
  PATH=$tok_bin:$PATH TOK_PROC=$tok_proc TOK_ADVANCE=$advance TOK_SERVED=$TMP/test-cap-token-$tag.served \
    OCANNL_TOOL_TEST_CAP_PROC=$tok_proc REPEAT_TEST_ACTION_PID=$REPEAT_TEST_ACTION_PID \
    REPEAT_TEST_ACTION_SECS=7 argv_mode=action argv_probe "test-cap-token-$tag" run --test-cap 4 build @cheap
  tok_action=$(cat "$REPEAT_TEST_ACTION_PID" 2>/dev/null)
  tok_served=$(grep -c "^$tok_action " "$TMP/test-cap-token-$tag.served" 2>/dev/null)
  if [ "$argv_rc" != "$want" ]; then
    tok_detail="$tag: exit $argv_rc (want $want): $argv_out $(cat "$argv_dir/log")"
  elif [ -z "$tok_action" ] || [ "${tok_served:-0}" -lt 3 ]; then
    tok_detail="$tag: the stub served the test's stat ${tok_served:-0} time(s) (want 3 or more; test pid ${tok_action:-unknown})"
  elif [ "$want" = 0 ] && [ -e "$argv_dir/test-cap" ]; then
    tok_detail="$tag: a passing run left a test-cap record"
  elif [ "$want" = 142 ] && ! grep -q "^test-run: per-test cap: pid $tok_action has run" "$argv_dir/log"; then
    tok_detail="$tag: the log does not name the test: $(cat "$argv_dir/log")"
  fi
  case ${tok_action:+$(pstate "$tok_action")} in
    '' | Z) ;;
    *) kill -KILL "$tok_action" 2>/dev/null ;;
  esac
  [ -z "$tok_detail" ] || break
done
unset REPEAT_TEST_ACTION_PID
if [ -z "$tok_detail" ]; then report 0 "$tok_label"; else report 1 "$tok_label" "$tok_detail"; fi
}
harness_leg_run '91: the per-test cap tells a test from a process that took its pid #device' leg_91

test_run_close
