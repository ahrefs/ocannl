#!/usr/bin/env bash
# Tests for tools/test-run.sh: what a finished run reads from its own dune trace -- the slowest
# actions, the tests that ran, BUILD FAILED -- and `fresh`.
#
#   tools/test-test-run-actions.sh          # run every leg of this member
#   tools/test-test-run-actions.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-actions.sh --only '^81:'   # only the legs whose names match
#   tools/test-test-run-actions.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-actions.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
# affected-reads: tools/action-durations.py tools/dune_trace_csexp.py tools/leg-run-report.sh tools/leg-hook-lib.sh
#
# Groups: #digest (80-80c, 92), #fresh (81), #hermetic (70).
#
# Legs:
#  80 sits after leg 73: the run hands its dune a trace file of its own in
#      the run directory, records the five slowest processes of that trace
#      (a synthetic one), and the digest names them with their seconds,
#      longest first, an unfinished one as `open` -- on a green run and on
#      one the cap killed; the trace is deleted once read. The worktree's
#      shared `_build/trace.csexp` is never read nor touched. Nothing is
#      recorded from a trace the reader cannot read, where the argv names its
#      own trace file, or where the first word is not a subcommand known to
#      take one; the runner's option reaches dune exactly once, before its
#      `--` (mutants doubling it or moving it past `--` show in the pinned
#      calls). A reader past its bound is KILLed -- an ambient bound hook can
#      only shorten it -- and one KILL cannot reap (a mutant) is abandoned:
#      either way the verdict publishes, the lock clears, and no record is
#      left. A refused slot or device probe and a setup error never
#      print a record, a cancellation does. Beside it, against a real dune: a
#      manual build running beside a managed run keeps its live trace.
#  80c. A cold batch lists its two test processes and no compiler, a warm
#      batch lists none, and --force still reuses a target-producing test.
#      A cold run with process tracing disabled leaves inventory unavailable.
#      All four publish elapsed seconds with their verdict (real dune).
#  92 sits after leg 80b: a red run whose own trace holds a failed build step
#      (a nonzero exit producing only compile artifacts) is BUILD FAILED,
#      exit 65 over a recorded 1 (`wait` too), naming the step and the output
#      an earlier run left for a named test this run never wrote, never one
#      this run's trace produced; a red test, a failed source generator and
#      an unfinished compile stay FAIL (exit 1); an argv naming its own build
#      directory looks in no worktree `_build` (gh-ocannl-1547). 92b: the same
#      against a real dune, a type error beside a red and a passing test.
#  81 sits after leg 80: `fresh` hands dune exactly `build --build-dir=<the
#      run's own> --force --cache=disabled` and the named aliases, records that
#      command, and removes the build directory with the run (the fixture dune
#      makes it, a control shows); its digest gives each named test the
#      seconds of the processes that are its action -- the alias action, also
#      in a subdirectory under a recursive `@` and not under `@@`, a producer
#      of NAME.exe.output, NAME.actual, NAME.ll.actual, NAME.coverage or (for
#      NAME BASE-VARIANT) BASE.VARIANT.actual, as any target of its process,
#      never a compile artifact (NAME.exe, NAME.pp.ml), or else an unclaimed
#      NAME.exe in its directory -- from a synthetic trace; a dune that exits
#      with the cap nearly spent is UNTIMED, not a TIMEOUT. A named test with no such process
#      is NOT RUN (exit 2), the others still timed, also when the trace holds
#      no process at all; a red run is FAIL with its times and not promotable;
#      an unreadable trace is UNTIMED (exit 1); operands other than per-test
#      aliases and -j N are refused before dune runs.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through native


# Leg 80: the run records its slowest actions from its own dune trace, and the
# digest names them. The trace is synthetic -- a real one records dune's
# environment (gh-ocannl-1280) -- with seven processes, one never finished, so
# the five kept are known exactly and the open one is a lower bound up to the
# trace's last timestamp. The reader is the shipping tools/action-durations.sh,
# staged beside the fixture's copy of the script.
leg_80() {
slow_label="the digest names the batch's five slowest actions from its own dune trace"
if ! command -v python3 >/dev/null 2>&1; then
  skip "$slow_label" "no python3 on PATH (tools/action-durations.sh needs it)"
else
  stage_tool_script "$repeat_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
  slow_trace=$TMP/slowest-trace.csexp
  slow_empty_trace=$TMP/slowest-empty-trace.csexp
  python3 - "$slow_trace" "$slow_empty_trace" "$repeat_root/_build" <<'PY'
import sys
path, empty_path, build = sys.argv[1:4]
S, T0 = 1_000_000_000, 1_791_291_000 * 1_000_000_000
def atom(s):
    s = str(s).encode()
    return str(len(s)).encode() + b':' + s
def sexp(x):
    return b'(' + b''.join(sexp(e) if isinstance(e, list) else atom(e) for e in x) + b')'
out = [sexp(['config', 'init', str(T0), ['build_dir', build]])]
with open(empty_path, 'wb') as empty:
    empty.write(out[0] + sexp(['config', 'exit', str(T0 + S)]))
for pid, start, dur, prog, target in [
        (11, 1, 21.5, 'fixture_trainer.exe', 'test/training/fixture_trainer.actual'),
        (12, 2, 6.72, 'fixture_scan.exe', 'test/operations/fixture_scan.actual'),
        (13, 3, 1.96, 'small.exe', 'test/operations/small.actual'),
        (14, 4, 3.25, 'ocamlopt.opt', 'arrayjit/lib/x.cmx'),
        (15, 5, 5.43, 'sh', 'test/operations/sh.actual'),
        (16, 10, None, 'hung_probe.exe', 'test/operations/hung_probe.exe.output'),
        (17, 6, 0.5, 'ppx.exe', 'tensor/y.pp.ml')]:
    t = T0 + start * S
    f = [['pid', str(pid)], ['prog', '/opt/bin/' + prog], ['dir', build + '/default'],
         ['target_files', [build + '/default/' + target]]]
    out.append(sexp(['process', 'start', str(t)] + f))
    if dur is not None:
        out.append(sexp(['process', 'finish', [str(t), str(int(round(dur * S)))]] + f + [['exit', '0']]))
open(path, 'wb').write(b''.join(out))
PY
  # The seconds and program of each row the digest prints, in its order.
  slow_rows() {
    printf '%s\n' "$1" | awk '/^slowest actions/ { f = 1; next }
      f && /^  / { if ($1 ~ /^[0-9]+\.[0-9][0-9]$/) print $1, $2, $3; next }
      f { exit }'
  }
  slow_want='21.50 0 fixture_trainer.exe
12.50 open hung_probe.exe
6.72 0 fixture_scan.exe
5.43 0 sh
3.25 0 ocamlopt.opt'
  slow_detail=
  slow_args=$TMP/slowest-trace-args
  slow_physical() { (cd "$(dirname "$1")" 2>/dev/null && printf '%s/%s\n' "$(pwd -P)" "$(basename "$1")"); }
  : >"$slow_args"
  REPEAT_TEST_TRACE=$slow_trace REPEAT_TEST_TRACE_ARGS=$slow_args argv_probe slow-pass run build @cheap
  case $argv_rc:$argv_out in
    0:*"slowest actions (this run's dune trace, by tools/action-durations.sh):"*"  processes=7  open=1"*) ;;
    *) slow_detail="a green run: exit $argv_rc, no slowest-actions table: $argv_out" ;;
  esac
  [ -n "$slow_detail" ] || [ "$(slow_rows "$argv_out")" = "$slow_want" ] ||
    slow_detail="a green run: rows $(slow_rows "$argv_out" | tr '\n' ';') (want the five slowest, longest first)"
  # The trace was the run's own file, handed to dune once, as the second word,
  # and is gone once read; no other trace option reached dune.
  [ -n "$slow_detail" ] || [ "$(cat "$slow_args")" = "2 before $(slow_physical "$argv_dir/trace.csexp")" ] ||
    slow_detail="a green run: dune was not handed exactly the run's own trace file, once: $(cat "$slow_args")"
  [ -n "$slow_detail" ] || [ "$argv_calls" = "build @cheap" ] ||
    slow_detail="a green run: dune's other words changed: $argv_calls"
  [ -n "$slow_detail" ] || { [ -s "$argv_dir/slowest" ] && [ ! -e "$argv_dir/slowest.tmp" ] &&
    [ ! -e "$argv_dir/trace.csexp" ] && [ ! -e "$argv_dir/slowest.err" ] &&
    [ ! -e "$argv_dir/slowest-skipped" ]; } ||
    slow_detail="a green run: the record is not published cleanly: $(ls "$argv_dir" | tr '\n' ' ')"
  if [ -z "$slow_detail" ] && ! (
    unset DUNE_TRACE
    REPEAT_TEST_TRACE=$slow_empty_trace argv_probe slow-empty run build @cheap
    [ "$argv_rc" = 0 ] && [ -f "$argv_dir/executed" ] && [ ! -s "$argv_dir/executed" ] &&
      [ ! -e "$argv_dir/slowest" ] && grep -Fq 'a cached build starts none' "$argv_dir/slowest-skipped" &&
      grep -q '^no slowest-actions record: ' <<<"$argv_out"
  ); then
    slow_detail="the complete no-process trace did not leave an empty inventory and a slowest diagnostic (see $TMP/argv-runs-slow-empty)"
  fi
  # A run the cap kills records it too: the TIMEOUT digest shows how far the rest got.
  if [ -z "$slow_detail" ]; then
    REPEAT_TEST_TRACE=$slow_trace REPEAT_TEST_ACTION_SECS=30 argv_mode=slow_dune \
      argv_probe slow-timeout run --cap 2 build @cheap
    argv_mode=
    case $argv_rc:$argv_out in
      142:*"verdict: TIMEOUT"*"slowest actions"*) ;;
      *) slow_detail="a capped run: exit $argv_rc (want 142 with the table): $argv_out" ;;
    esac
    [ -n "$slow_detail" ] || [ "$(slow_rows "$argv_out")" = "$slow_want" ] ||
      slow_detail="a capped run: rows $(slow_rows "$argv_out" | tr '\n' ';')"
    if [ -z "$slow_detail" ]; then
      slow_elapsed=$(cat "$argv_dir/elapsed" 2>/dev/null)
      if [[ ! $slow_elapsed =~ ^[0-9]+$ ]] || [ "$slow_elapsed" -lt 2 ]; then
        slow_detail="a capped run: elapsed is '$slow_elapsed' (want at least the 2s cap)"
      fi
    fi
  fi
  # The worktree's shared trace -- which a concurrent manual dune may be
  # writing, under a build lock the launch does not hold -- is never read and
  # never touched: a run whose dune writes no trace records nothing, and the
  # shared one keeps every byte.
  if [ -z "$slow_detail" ]; then
    cp "$slow_trace" "$repeat_root/_build/trace.csexp"
    argv_probe slow-shared run build @cheap
    case $argv_out in
      *"slowest actions"*) slow_detail="the shared trace was read: $argv_out" ;;
    esac
    [ -n "$slow_detail" ] || { [ ! -e "$argv_dir/slowest" ] && [ ! -e "$argv_dir/slowest-skipped" ] &&
      cmp -s "$slow_trace" "$repeat_root/_build/trace.csexp"; } ||
      slow_detail="the shared trace: recorded from, or not left as it was"
    rm -f "$repeat_root/_build/trace.csexp"
  fi
  # A trace the reader cannot read publishes nothing, scratch file included.
  if [ -z "$slow_detail" ]; then
    printf 'not a trace\n' >"$TMP/slowest-garbage.csexp"
    REPEAT_TEST_TRACE=$TMP/slowest-garbage.csexp argv_probe slow-garbage run build @cheap
    case $argv_rc:$argv_out in
      0:*"slowest actions"*) slow_detail="an unreadable trace printed a table: $argv_out" ;;
      0:*"no slowest-actions record: action-durations.sh: "*"is not a canonical-S-expression dune trace"*) ;;
      0:*) slow_detail="an unreadable trace: the digest does not say why there is no record: $argv_out" ;;
      *) slow_detail="an unreadable trace: exit $argv_rc: $argv_out" ;;
    esac
    [ -n "$slow_detail" ] || { [ ! -e "$argv_dir/slowest" ] && [ ! -e "$argv_dir/slowest.tmp" ] &&
      [ ! -e "$argv_dir/trace.csexp" ]; } ||
      slow_detail="an unreadable trace left a record: $(ls "$argv_dir" | tr '\n' ' ')"
  fi
  # Where the argv names a trace file of its own -- either spelling -- or its
  # first word is not a subcommand known to take one (a global option ahead of
  # it included, which reaches dune only past the runner's own `--`: a leading
  # option is refused before dune, gh-ocannl-1797), dune is handed none: the caller's option is the only one,
  # verbatim, and nothing is recorded. Past dune's own `--` the word is a
  # program's argument: the runner's own still goes before the separator, once,
  # and the program's reaches it untouched.
  if [ -z "$slow_detail" ]; then
    # Positions include the runner's injected `--always-show-command-line` on
    # quiet `build`/`exec` invocations (before caller options and `--`).
    for probe in "build --trace-file $TMP/t.csexp @cheap|3 before --trace-file" \
                 "build --trace-file=$TMP/t.csexp @cheap|3 before $TMP/t.csexp" \
                 "build --trace-file=$TMP/t.csexp --display=short @cheap|2 before $TMP/t.csexp" \
                 "describe @cheap|" "-- --display=short build @cheap|" \
                 "exec ./prog.exe -- --trace-file=$TMP/p.csexp|OWN
6 after $TMP/p.csexp"; do
      want=${probe#*|} probe=${probe%%|*}
      : >"$slow_args"
      # shellcheck disable=SC2086
      REPEAT_TEST_TRACE_ARGS=$slow_args argv_probe slow-elsewhere run $probe
      want=${want/OWN/2 before $(slow_physical "$argv_dir/trace.csexp")}
      if [ "$(cat "$slow_args")" != "$want" ] || [ "$argv_calls" != "${probe#-- }" ] || [ -e "$argv_dir/slowest" ]; then
        slow_detail="$probe: trace options $(tr '\n' ';' <"$slow_args") (want ${want:-none}); calls: $argv_calls"
        break
      fi
    done
  fi
  # The observer above is not normalizing a defect away: a runner that hands
  # dune its option twice, or past the separator, shows in the calls the legs
  # pin and in the observed options. Each mutant replaces the shipping copy in
  # the fixture root for one run.
  slow_mutant() { # tag from to run-argv... -> runs, once, the script with FROM replaced by TO
    local tag=$1
    SLOW_FROM=$2 SLOW_TO=$3 perl -pe 's/\Q$ENV{SLOW_FROM}\E/$ENV{SLOW_TO}/' "$SRC" >"$repeat_root/tools/test-run.sh"
    shift 3
    if cmp -s "$SRC" "$repeat_root/tools/test-run.sh"; then
      slow_detail="mutant $tag: the substitution matched nothing in $SRC"
      cp "$SRC" "$repeat_root/tools/test-run.sh"
      return 1
    fi
    argv_probe "$tag" "$@"
    cp "$SRC" "$repeat_root/tools/test-run.sh"
  }
  slow_inject='set -- "$trace_sub" "--trace-file=$trace_file" "$@" ;;'
  if [ -z "$slow_detail" ]; then
    : >"$slow_args"
    REPEAT_TEST_TRACE_ARGS=$slow_args slow_mutant slow-mutant-twice "$slow_inject" \
      'set -- "$trace_sub" "--trace-file=$trace_file" "--trace-file=$trace_file" "$@" ;;' run build @cheap
    [ -n "$slow_detail" ] || { [ "$(grep -c '' "$slow_args")" = 2 ] && [ "$argv_calls" != "build @cheap" ]; } ||
      slow_detail="a doubled option went unseen: options $(tr '\n' ';' <"$slow_args"); calls: $argv_calls"
  fi
  if [ -z "$slow_detail" ]; then
    : >"$slow_args"
    REPEAT_TEST_TRACE_ARGS=$slow_args slow_mutant slow-mutant-after "$slow_inject" \
      'set -- "$trace_sub" "$@" "--trace-file=$trace_file" ;;' run exec ./prog.exe -- x
    [ -n "$slow_detail" ] || { grep -q '^6 after ' "$slow_args" && [ "$argv_calls" != "exec ./prog.exe -- x" ]; } ||
      slow_detail="an option past the separator went unseen: options $(tr '\n' ';' <"$slow_args"); calls: $argv_calls"
  fi
  # A reader past its bound is KILLed and the verdict still publishes, even
  # when the caller's environment carries an out-of-range bound (an ambient
  # hook can only shorten it) and a retired escalation knob: the verdict is
  # never later than the 30-second bound plus the reap. A reader KILL cannot
  # reap -- stood in for by a mutant whose escalation signals nothing -- is
  # abandoned after the bounded reap: the verdict publishes, the worktree
  # lock clears, and no record is left.
  if [ -z "$slow_detail" ]; then
    slow_reader=$TMP/slowest-stuck-reader.sh
    printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$$" >"$SLOW_READER_PID"\nexec sleep 120\n' >"$slow_reader"
    for kind in bounded ambient unreapable; do
      rm -f "$TMP/slowest-reader.pid"
      case $kind in
        bounded) slow_cap=1 slow_limit=20 ;;
        ambient) slow_cap=99999 slow_limit=50 ;;
        unreapable) slow_cap=1 slow_limit=20 ;;
      esac
      slow_t0=$SECONDS
      if [ "$kind" = unreapable ]; then
        SLOW_READER_PID=$TMP/slowest-reader.pid OCANNL_TOOL_SLOWEST_READER=$slow_reader \
          OCANNL_TOOL_SLOWEST_CAP=$slow_cap REPEAT_TEST_TRACE=$slow_trace \
          slow_mutant "slow-stuck-$kind" 'kill("KILL", -$c) or kill("KILL", $c);' 'kill(0, -$c) or kill(0, $c);' \
          run build @cheap
      else
        SLOW_READER_PID=$TMP/slowest-reader.pid OCANNL_TOOL_SLOWEST_READER=$slow_reader \
          OCANNL_TOOL_SLOWEST_CAP=$slow_cap OCANNL_TOOL_SLOWEST_KILL=0 REPEAT_TEST_TRACE=$slow_trace \
          argv_probe "slow-stuck-$kind" run build @cheap
      fi
      [ -z "$slow_detail" ] || break
      slow_secs=$((SECONDS - slow_t0))
      slow_pid=$(cat "$TMP/slowest-reader.pid" 2>/dev/null)
      slow_lock=$(OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-slow-stuck-$kind "$repeat_root/tools/test-run.sh" lock-status 2>&1)
      slow_alive=no
      [ -n "$slow_pid" ] && kill -0 "$slow_pid" 2>/dev/null && slow_alive=yes
      [ -z "$slow_pid" ] || kill -KILL "$slow_pid" 2>/dev/null
      case $kind:$slow_alive in
        bounded:yes | ambient:yes) slow_detail="$kind: the reader survived its bound" ;;
        unreapable:no) slow_detail="unreapable: the stand-in reader died, so the unreapable path was not taken" ;;
      esac
      [ -n "$slow_detail" ] || [ -n "$slow_pid" ] || slow_detail="$kind: the stand-in reader never ran"
      [ -n "$slow_detail" ] || case $argv_rc:$argv_out in
        0:*"verdict: pass"*"slowest actions"*) slow_detail="$kind: a stuck reader left a table: $argv_out" ;;
        0:*"verdict: pass"*"no slowest-actions record: the reader did not finish within "*s) ;;
        0:*"verdict: pass"*) slow_detail="$kind: the digest does not say the reader timed out: $argv_out" ;;
        *) slow_detail="$kind: exit $argv_rc (want the run's own 0): $argv_out" ;;
      esac
      [ -n "$slow_detail" ] || [ "$(cat "$argv_dir/exit" 2>/dev/null)" = 0 ] ||
        slow_detail="$kind: the verdict was not published"
      [ -n "$slow_detail" ] || [ "$slow_lock" = idle ] ||
        slow_detail="$kind: the worktree lock is still held: $slow_lock"
      [ -n "$slow_detail" ] || [ "$slow_secs" -le "$slow_limit" ] ||
        slow_detail="$kind: took ${slow_secs}s (limit ${slow_limit}s)"
      [ -n "$slow_detail" ] || { [ ! -e "$argv_dir/slowest" ] && [ ! -e "$argv_dir/trace.csexp" ] &&
        [ ! -e "$argv_dir/slowest.err" ]; } ||
        slow_detail="$kind: left $(ls "$argv_dir" | tr '\n' ' ')"
      [ -n "$slow_detail" ] || case $kind:$(cat "$argv_dir/slowest-skipped" 2>/dev/null) in
        ambient:"the reader did not finish within 30s" | bounded:"the reader did not finish within 1s" | \
          unreapable:"the reader did not finish within 1s") ;;
        *) slow_detail="$kind: the skip record says: $(cat "$argv_dir/slowest-skipped" 2>&1)" ;;
      esac
      [ -z "$slow_detail" ] || break
    done
  fi
  # A verdict no batch produced never prints a record: forged from the green
  # run's, a refused slot, a refused device probe (whose trace is its own
  # build's) and a setup error; a cancellation still prints it.
  if [ -z "$slow_detail" ]; then
    slow_src=$TMP/argv-runs-slow-pass
    slow_from=$(OCANNL_TOOL_TEST_RUNS=$slow_src "$repeat_root/tools/test-run.sh" paths run last)
    for probe in "slot|1|SLOT REFUSED|1|no" "probe|69|DEVICE UNHEALTHY|2|no" \
                 "setup|127|ERROR|3|no" "cancel|143|CANCELLED|4|yes"; do
      IFS='|' read -r kind code want n shown <<<"$probe"
      forged=$slow_src/20000101T00000${n}Z-98$n
      rm -rf "$forged"
      cp -R "$slow_from" "$forged"
      printf '%s\n' "$code" >"$forged/exit"
      if [ "$kind" = slot ]; then
        printf '%s\n' "$TMP/no-fleet-worker.sh" >"$forged/slot"
        printf 'EXECUTION SLOT REFUSED fixture: no slot before the deadline\nexit: 1\n' >"$forged/log"
      else
        printf 'exit: %s\n' "$code" >"$forged/log"
      fi
      out=$(OCANNL_TOOL_TEST_RUNS=$slow_src "$repeat_root/tools/test-run.sh" status "$forged" 2>&1)
      case $shown:$out in
        *:*"verdict: $want"*) ;;
        *) slow_detail="$kind: want $want: $out"; break ;;
      esac
      case $shown:$out in
        yes:*"slowest actions"* | no:*) ;;
        *) slow_detail="$kind: the record was not printed: $out"; break ;;
      esac
      case $shown:$out in
        no:*"slowest actions"*) slow_detail="$kind: the record was printed: $out"; break ;;
      esac
    done
  fi
  if [ -z "$slow_detail" ]; then
    report 0 "$slow_label"
  else
    report 1 "$slow_label" "$slow_detail"
  fi
fi
}
harness_leg_run '80: the digest names the batch'\''s slowest actions #digest' leg_80

# Leg 81: `fresh` runs the named per-test aliases once, in a build directory of
# the run's own, forced and uncached, and the digest gives each its wall time
# from the run's dune trace -- or refuses it as NOT RUN where no process of the
# trace is its action. The trace is synthetic, as in leg 80; the reader takes
# the build directory from the trace's own `config init`, so a made-up one
# serves whatever directory the run hands dune. alpha is a `(test)` stanza's
# producer (`DIR/NAME.exe.output`) plus, under the recursive `@`, the same
# alias's action in a subdirectory; beta is an alias action named with `@@`,
# its directory alone, so the subdirectory twin planted for it does not count;
# gamma's producer is `NAME.actual` under a program of another name, which
# therefore no other test may claim by that program; epsilon-c_fwd writes
# `NAME.ll.actual` and zeta-extension `zeta.extension.actual`, both from a
# program of another name; theta-extension's output is the SECOND target of
# its process; iota's producer writes `iota.ml` and `iota.coverage`, while
# its link (`iota.exe`) and preprocessing (`iota.pp.ml`) are compile
# artifacts and count for nobody; delta writes an output of another name, so
# only its program finds it; the compile and a bystander test count for
# nobody either. The fleet report reads the bound record's tagged diagnostics
# and final verdict, with no owed receipt or fleet environment in the action.
leg_81() {
fresh_label="fresh: forced, uncached, own build directory; per-test times; NOT RUN refused"
if ! command -v python3 >/dev/null 2>&1; then
  skip "$fresh_label" "no python3 on PATH (tools/action-durations.sh needs it)"
else
  stage_tool_script "$repeat_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
  cat >"$TMP/fresh-trace.py" <<'PY'
import sys
path, build, skip = sys.argv[1], sys.argv[2], sys.argv[3]
S, T0 = 1_000_000_000, 1_791_291_000 * 1_000_000_000
def atom(s):
    s = str(s).encode()
    return str(len(s)).encode() + b':' + s
def sexp(x):
    return b'(' + b''.join(sexp(e) if isinstance(e, list) else atom(e) for e in x) + b')'
out = [sexp(['config', 'init', str(T0), ['build_dir', build]])]
act = build + '/.actions/default/'
for pid, start, dur, prog, target, owner in [
        (11, 1, 12.34, 'alpha.exe', build + '/default/test/operations/alpha.exe.output', 'alpha'),
        (12, 2, 1.5, 'sh', act + 'test/operations/sub/runtest-alpha-' + 'a' * 32, 'alpha'),
        (13, 3, 3.25, 'beta.exe', act + 'test/einsum/slow-beta-' + 'b' * 32, 'beta'),
        (14, 4, 7.0, 'beta.exe', act + 'test/einsum/deeper/slow-beta-' + 'c' * 32, 'twin'),
        (15, 5, 4.5, 'shared.exe', build + '/default/test/operations/gamma.actual', 'gamma'),
        (16, 6, 9.75, 'bystander.exe', build + '/default/test/operations/bystander.exe.output', 'other'),
        (17, 7, 2.0, 'ocamlopt.opt', build + '/default/tensor/x.cmx', 'other'),
        (18, 8, 2.25, 'delta.exe', build + '/default/test/operations/backend-0-0.log.actual', 'delta'),
        (19, 9, 1.75, 'epsilon.exe', build + '/default/test/operations/epsilon-c_fwd.ll.actual', 'epsilon'),
        (20, 10, 0.5, 'zeta.exe', build + '/default/test/operations/zeta.extension.actual', 'zeta'),
        (21, 11, 1.25, 'theta.exe', [build + '/default/test/operations/theta-unoptimized.ll.actual',
                                     build + '/default/test/operations/theta.extension.actual'], 'theta'),
        (22, 12, 0.75, 'iota_extract.exe', [build + '/default/test/operations/iota.ml',
                                            build + '/default/test/operations/iota.coverage'], 'iota'),
        (23, 13, 5.0, 'ocamlopt.opt', build + '/default/test/operations/iota.exe', 'other'),
        (24, 14, 5.0, 'ppx.exe', build + '/default/test/operations/iota.pp.ml', 'other'),
        # Dune >= 3.25 names an alias action by its digest alone: two processes of one action.
        (25, 15, 0.25, 'sh', act + 'test/training/' + 'd' * 32, 'kappa'),
        (26, 16, 0.5, 'kappa_gate.exe', act + 'test/training/' + 'd' * 32, 'kappa'),
        # One anonymous action whose program names runtest-mu, and its helper process.
        (27, 17, 0.5, 'mu.exe', act + 'test/mu/' + 'e' * 32, 'mu'),
        (28, 18, 0.25, 'sh', act + 'test/mu/' + 'e' * 32, 'mu')]:
    if skip in (owner, 'all'):
        continue
    t = T0 + start * S
    f = [['pid', str(pid)], ['prog', '/opt/bin/' + prog], ['dir', build + '/default'],
         ['target_files', target if isinstance(target, list) else [target]]]
    out.append(sexp(['process', 'start', str(t)] + f))
    out.append(sexp(['process', 'finish', [str(t), str(int(round(dur * S)))]] + f + [['exit', '0']]))
open(path, 'wb').write(b''.join(out))
PY
  for fresh_skip in '' beta all; do
    python3 "$TMP/fresh-trace.py" "$TMP/fresh-${fresh_skip:-full}.trace" /fake/build "$fresh_skip"
  done
  fresh_probe() { # tag [argv...]: `fresh` through the fixture dune, its trace FRESH_TRACE's
    local tag=$1
    shift
    REPEAT_TEST_TRACE=${FRESH_TRACE:-$TMP/fresh-full.trace} REPEAT_TEST_MKBUILD=1 \
      argv_probe "$tag" fresh "$@"
  }
  fresh_rows() { # digest -> its per-test rows, one line each, blanks squeezed
    printf '%s\n' "$1" | awk '/^per-test wall time/ { f = 1; next }
      f && /^  / { if ($1 != "seconds") print; next }
      f { exit }' | sed 's/^ *//; s/  */ /g'
  }
  fresh_detail=
  fresh_aliases='@test/operations/runtest-alpha @@test/einsum/slow-beta @test/operations/runtest-gamma @test/operations/runtest-delta @test/operations/runtest-epsilon-c_fwd @test/operations/runtest-zeta-extension @test/operations/runtest-theta-extension @test/operations/runtest-iota @test/training/runtest-kappa'
  # 1. Every named test ran: exit 0, the times attributed, the command forced,
  # uncached and in the run's own build directory -- recorded as such -- and
  # that directory gone with the run.
  # shellcheck disable=SC2086  # the aliases are word-split on purpose
  fresh_probe fresh-pass $fresh_aliases -j 4
  case $argv_rc:$argv_out in
    0:*"verdict: pass (exit 0)"*"per-test wall time (fresh: own build directory, --force, --cache=disabled; this run's dune trace):"*) ;;
    *) fresh_detail="all ran: exit $argv_rc (want 0 with the table): $argv_out" ;;
  esac
  fresh_want='13.84 2 0 action @test/operations/runtest-alpha
3.25 1 0 action @@test/einsum/slow-beta
4.50 1 0 action @test/operations/runtest-gamma
2.25 1 0 program @test/operations/runtest-delta
1.75 1 0 action @test/operations/runtest-epsilon-c_fwd
0.50 1 0 action @test/operations/runtest-zeta-extension
1.25 1 0 action @test/operations/runtest-theta-extension
0.75 1 0 action @test/operations/runtest-iota
0.75 2 0 anonymous @test/training/runtest-kappa'
  [ -n "$fresh_detail" ] || [ "$(fresh_rows "$argv_out")" = "$fresh_want" ] ||
    fresh_detail="all ran: rows $(fresh_rows "$argv_out" | tr '\n' ';') (want $(printf '%s' "$fresh_want" | tr '\n' ';'))"
  [ -n "$fresh_detail" ] ||
    [ "$argv_calls" = "build --build-dir=$argv_dir/build --force --cache=disabled $fresh_aliases -j 4" ] ||
    fresh_detail="all ran: dune was not handed the fresh argv: $argv_calls"
  case $fresh_detail:$argv_out in
    :*"command: dune build --build-dir=$argv_dir/build --force --cache=disabled $fresh_aliases -j 4"*) ;;
    :*) fresh_detail="all ran: the recorded command does not name the build directory: $argv_out" ;;
  esac
  [ -n "$fresh_detail" ] || { [ ! -e "$argv_dir/build" ] && [ -s "$argv_dir/timings" ] &&
    [ "$(cat "$argv_dir/mode")" = fresh ] && [ ! -e "$argv_dir/trace.csexp" ] &&
    [ ! -e "$argv_dir/fresh-processes.tsv" ] && [ ! -e "$argv_dir/timings-skipped" ]; } ||
    fresh_detail="all ran: the run directory is not as left: $(ls "$argv_dir" | tr '\n' ' ')"
  # The negative control for the build directory's removal: the fixture made
  # it, so its absence is the supervisor's doing.
  if [ -z "$fresh_detail" ]; then
    REPEAT_TEST_MKBUILD=1 argv_probe fresh-mk-control run build --build-dir="$TMP/fresh-mk-control" @x
    [ -d "$TMP/fresh-mk-control/default" ] ||
      fresh_detail="control: the fixture dune made no build directory, so its removal proves nothing"
  fi
  # 2. A named test no process is the action of is NOT RUN, exit 2, while the
  # others keep their times -- a green dune is not a fresh time.
  if [ -z "$fresh_detail" ]; then
    # shellcheck disable=SC2086
    FRESH_TRACE=$TMP/fresh-beta.trace fresh_probe fresh-skip $fresh_aliases
    case $argv_rc:$argv_out in
      2:*"verdict: NOT RUN (no process of this run is the action of 1 named test(s): no fresh time for them) (exit 2)"*"a test NOT RUN"*) ;;
      *) fresh_detail="one skipped: exit $argv_rc (want 2, NOT RUN): $argv_out" ;;
    esac
    [ -n "$fresh_detail" ] || [ "$(fresh_rows "$argv_out" | tr '\n' ';')" = \
      "13.84 2 0 action @test/operations/runtest-alpha;NOT RUN 0 - - @@test/einsum/slow-beta;4.50 1 0 action @test/operations/runtest-gamma;2.25 1 0 program @test/operations/runtest-delta;1.75 1 0 action @test/operations/runtest-epsilon-c_fwd;0.50 1 0 action @test/operations/runtest-zeta-extension;1.25 1 0 action @test/operations/runtest-theta-extension;0.75 1 0 action @test/operations/runtest-iota;0.75 2 0 anonymous @test/training/runtest-kappa;" ] ||
      fresh_detail="one skipped: rows $(fresh_rows "$argv_out" | tr '\n' ';')"
  fi
  # A program another named test's action already claimed is not a second
  # test's: shared.exe is gamma's producer, so runtest-shared is NOT RUN.
  if [ -z "$fresh_detail" ]; then
    fresh_probe fresh-claimed @test/operations/runtest-gamma @test/operations/runtest-shared
    case $argv_rc:$(fresh_rows "$argv_out" | tr '\n' ';') in
      "2:4.50 1 0 action @test/operations/runtest-gamma;NOT RUN 0 - - @test/operations/runtest-shared;") ;;
      *) fresh_detail="a claimed program: exit $argv_rc (want 2, shared NOT RUN): $argv_out" ;;
    esac
  fi
  # A digest a test claimed one process of by its program is that test's:
  # its helper process is not credited to another test of the directory.
  if [ -z "$fresh_detail" ]; then
    fresh_probe fresh-anonymous-owned @test/mu/runtest-mu @test/mu/runtest-nu
    case $argv_rc:$(fresh_rows "$argv_out" | tr '\n' ';') in
      "2:0.50 1 0 program @test/mu/runtest-mu;NOT RUN 0 - - @test/mu/runtest-nu;") ;;
      *) fresh_detail="an owned anonymous action: exit $argv_rc (want 2, nu NOT RUN): $argv_out" ;;
    esac
  fi
  # An alias action named by its digest alone is no test's when two named
  # tests of its directory are still without a process: both are NOT RUN.
  if [ -z "$fresh_detail" ]; then
    fresh_probe fresh-anonymous-two @test/training/runtest-kappa @test/training/runtest-lambda
    case $argv_rc:$(fresh_rows "$argv_out" | tr '\n' ';') in
      "2:NOT RUN 0 - - @test/training/runtest-kappa;NOT RUN 0 - - @test/training/runtest-lambda;") ;;
      *) fresh_detail="an anonymous action, two candidates: exit $argv_rc (want 2, both NOT RUN): $argv_out" ;;
    esac
  fi
  # 3. A trace with no process at all (all served from elsewhere): NOT RUN,
  # not UNTIMED.
  if [ -z "$fresh_detail" ]; then
    FRESH_TRACE=$TMP/fresh-all.trace fresh_probe fresh-none @test/operations/runtest-alpha
    case $argv_rc:$argv_out in
      2:*"verdict: NOT RUN (no process of this run is the action of 1 named test(s)"*"NOT RUN"*"@test/operations/runtest-alpha"*) ;;
      *) fresh_detail="no process: exit $argv_rc (want 2, NOT RUN): $argv_out" ;;
    esac
  fi
  # 4. A red run is FAIL, exit 1, with its times, and never sent to promote
  # from the worktree; a trace the reader refuses is UNTIMED, exit 1.
  if [ -z "$fresh_detail" ]; then
    # shellcheck disable=SC2086
    argv_mode=red fresh_probe fresh-red $fresh_aliases
    argv_mode=
    case $argv_rc:$argv_out in
      1:*"verdict: FAIL (exit 1)"*"per-test wall time"*"not promotable"*) ;;
      *) fresh_detail="a red run: exit $argv_rc (want 1, FAIL, times, not promotable): $argv_out" ;;
    esac
  fi
  if [ -z "$fresh_detail" ]; then
    printf 'not a trace\n' >"$TMP/fresh-garbage.trace"
    FRESH_TRACE=$TMP/fresh-garbage.trace fresh_probe fresh-untimed @test/operations/runtest-alpha
    case $argv_rc:$argv_out in
      1:*"verdict: UNTIMED"*"no per-test times: action-durations.sh: "*"is not a canonical-S-expression dune trace"*) ;;
      *) fresh_detail="an unreadable trace: exit $argv_rc (want 1, UNTIMED): $argv_out" ;;
    esac
  fi
  # A dune that exits with the run's cap nearly spent leaves no time to read
  # the trace in: UNTIMED, never a TIMEOUT over a dune that passed.
  if [ -z "$fresh_detail" ]; then
    REPEAT_TEST_ACTION_SECS=5 argv_mode=slow_dune fresh_probe fresh-nearcap --cap 10 @test/operations/runtest-alpha
    argv_mode=
    case $argv_rc:$argv_out in
      1:*"verdict: UNTIMED"*"no per-test times: the run's cap was nearly spent when dune exited"*) ;;
      *) fresh_detail="near the cap: exit $argv_rc (want 1, UNTIMED): $argv_out" ;;
    esac
  fi
  # 5. Operands that are not per-test aliases are refused before dune runs,
  # with the usage code.
  if [ -z "$fresh_detail" ]; then
    for probe in "none:" "aggregate:@test/operations/slow" "rootless:@runtest-alpha" \
                 "dotdot:@test/../x/runtest-alpha" "dot:@./test/runtest-alpha" \
                 "twice:@test/operations/runtest-alpha @test/operations/runtest-alpha" \
                 "option:--force @test/operations/runtest-alpha" "word:build @test/operations/runtest-alpha" \
                 "zero-width:@test/operations/runtest-alpha -j 0" \
                 "after:@test/operations/runtest-alpha --cap 900"; do
      # shellcheck disable=SC2086  # the operands are word-split on purpose
      fresh_probe "fresh-refuse-${probe%%:*}" ${probe#*:}
      if [ "$argv_rc" != 2 ] || [ -n "$argv_calls" ]; then
        fresh_detail="'${probe#*:}': exit $argv_rc, calls '$argv_calls' (want 2, dune never run): $argv_err"
        break
      fi
    done
  fi
  # The control: the other spelling of the width reaches dune as -j N.
  if [ -z "$fresh_detail" ]; then
    fresh_probe fresh-jcompact @test/operations/runtest-alpha -j2
    case $argv_rc:$argv_calls in
      0:"build --build-dir=$argv_dir/build --force --cache=disabled @test/operations/runtest-alpha -j 2") ;;
      *) fresh_detail="-j2: exit $argv_rc, calls $argv_calls" ;;
    esac
  fi
  if [ -z "$fresh_detail" ]; then
    report 0 "$fresh_label"
  else
    report 1 "$fresh_label" "$fresh_detail"
  fi
  fresh_fleet_reports
fi
}

fresh_fleet_reports() {
  local label='fresh fleet reports bind the run, its verdict and tagged stderr'
  local wt=$repeat_root fleet_bin=$TMP/fresh-fleet-bin head record out rc variant expect verdict
  local repeat_root=$TMP/fresh-fleet-repo
  local FLEET_LEG_RUN_RECORD FLEET_LEG_RECEIPT_LINK FLEET_LEG_RECEIPT_DIR
  local git_env_names name
  local -a fixture_launcher=(env)
  # A caller inside a Git hook can export repository paths even when we cd to the fixture.
  git_env_names=$(git rev-parse --local-env-vars) ||
    { harness_abandon "cannot list Git's repository-local environment"; return; }
  while IFS= read -r name; do fixture_launcher+=(-u "$name"); done <<<"$git_env_names"
  fixture_launcher+=(GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
    GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid
    GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid)
  fresh_fixture_git() { "${fixture_launcher[@]}" git -C "$wt" "$@"; }
  export FLEET_LEG_RECEIPT_LINK="$TMP/fresh leg/receipt"
  export FLEET_LEG_RECEIPT_DIR="$TMP/inherited-receipt"
  local tagged='(not part of the golden) fleet probe'
  mkdir -p "$fleet_bin" "$TMP/fresh leg" &&
    cp -R "$wt" "$repeat_root" &&
    wt=$repeat_root &&
    cp "$HERE"/{leg-run-report,leg-hook-lib}.sh "$wt/tools/" &&
    fresh_fixture_git init -q --template= &&
    fresh_fixture_git add -A &&
    fresh_fixture_git commit -q -m fixture &&
    head=$(fresh_fixture_git rev-parse HEAD) ||
    { harness_abandon "cannot set up the fresh fleet fixture"; return; }
  cat >"$fleet_bin/dune" <<EOF
#!/usr/bin/env bash
if [ "\${1-}" = build ]; then
  printf '%s|%s|%s\n' "\${FLEET_LEG_RUN_RECORD-unset}" "\${FLEET_LEG_RECEIPT_LINK-unset}" "\${FLEET_LEG_RECEIPT_DIR-unset}" >"\$REPEAT_TEST_CALLS.fleet"
  printf '%s\n' '$tagged' >&2
fi
exec "$repeat_bin/dune" "\$@"
EOF
  chmod +x "$fleet_bin/dune"
  local repeat_bin=$fleet_bin
  local argv_runs=$TMP/fresh-fleet-runs
  local alias=@test/operations/runtest-alpha child_env
  local -a runner=(tools/test-run.sh fresh --expect-backend cc "$alias")
  for variant in pass red absent; do
    local FRESH_TRACE=$TMP/fresh-full.trace argv_mode=stable
    case $variant in
      pass) expect=0 verdict=pass ;;
      red) expect=1 verdict=FAIL argv_mode=red ;;
      absent) expect=2 verdict='NOT RUN' FRESH_TRACE=$TMP/fresh-all.trace ;;
    esac
    export FLEET_LEG_RUN_RECORD="$TMP/fresh leg/$variant"
    fresh_probe "fresh-fleet-$variant" --expect-backend cc "$alias"
    record=$argv_dir
    rc=0
    if [ "$variant" = red ]; then
      out=$(cd "$wt" && OCANNL_TOOL_TEST_RUNS=$argv_runs "${fixture_launcher[@]}" \
        tools/leg-run-report.sh "${runner[@]}" 2>&1) || rc=$?
    else
      out=$(cd "$wt" && "${fixture_launcher[@]}" tools/leg-run-report.sh env \
        "OCANNL_TOOL_TEST_RUNS=$argv_runs" "${runner[@]}" 2>&1) || rc=$?
    fi
    if [ "$argv_rc" = "$expect" ] && [ "$rc" = 0 ] &&
       grep -qxF "leg-run-report: record $record" <<<"$out" &&
       grep -qF "leg-run-report: head $head; command: " <<<"$out" &&
       [[ $out == *"verdict: $verdict"*"(exit $expect)"* ]] &&
       grep -qxF "$tagged" <<<"$out"; then
      report 0 "$label ($variant)"
    else
      report 1 "$label ($variant)" "fresh exit $argv_rc, report exit $rc: $out"
    fi
    if [ -n "$record" ] && [ ! -e "$record/fleet-leg-command" ] &&
       [ ! -e "$record/fleet-leg-ineligible" ] &&
       [ ! -e "$FLEET_LEG_RECEIPT_LINK" ] && [ ! -L "$FLEET_LEG_RECEIPT_LINK" ]; then
      report 0 "fresh fleet $variant leaves no owed receipt or owed metadata"
    else
      report 1 "fresh fleet $variant leaves no owed receipt or owed metadata" "record: $record"
    fi
    child_env=$(cat "$TMP/fresh-fleet-$variant.calls.fleet" 2>/dev/null)
    if [ "$child_env" = 'unset|unset|unset' ]; then
      report 0 "fresh fleet $variant does not pass fleet variables to Dune"
    else
      report 1 "fresh fleet $variant does not pass fleet variables to Dune" "child saw: $child_env"
    fi
  done
  rc=0
  out=$(cd "$wt" && FLEET_LEG_RUN_RECORD="$TMP/fresh leg/pass" "${fixture_launcher[@]}" tools/leg-run-report.sh env \
    "OCANNL_TOOL_TEST_RUNS=$argv_runs" "${runner[@]}" 2>&1) || rc=$?
  if [ "$rc" = 1 ] && [[ $out == *"belongs to another leg"* && $out != *"$tagged"* ]]; then
    report 0 'fresh fleet reports withhold a different invocation at the same head'
  else
    report 1 'fresh fleet reports withhold a different invocation at the same head' "report exit $rc: $out"
  fi

  fresh_fixture_git commit -q --allow-empty -m next ||
    { harness_abandon "cannot advance the fresh fleet fixture's HEAD"; return; }
  rc=0
  out=$(cd "$wt" && "${fixture_launcher[@]}" tools/leg-run-report.sh env \
    "OCANNL_TOOL_TEST_RUNS=$argv_runs" "${runner[@]}" 2>&1) || rc=$?
  if [ "$rc" = 1 ] && [[ $out == *"ran at $head, not at HEAD "* && $out != *"$tagged"* ]]; then
    report 0 'fresh fleet reports withhold a matching invocation at another head'
  else
    report 1 'fresh fleet reports withhold a matching invocation at another head' "report exit $rc: $out"
  fi
}
harness_leg_run '81: fresh runs per-test aliases forced, uncached and timed #fresh' leg_81

# The same contract against a real dune, where the shared trace is live: a
# manual `dune build` is mid-rule, holding dune's build lock, when a managed
# run starts in the same tree. The manual build must end with its own trace
# whole -- readable, naming its slow rule -- whatever the managed run's dune
# made of the lock. (Deleting the shared trace at launch, as this record's
# first version did, left the manual build writing into an unlinked file.)
# A host with no dune skips it, as leg 79's trace leg does.
leg_80_live() {
live_label="a manual dune running beside a managed run keeps its live trace (real dune)"
live_real=
! harness_real_dune || live_real=$harness_dune
if [ -z "$live_real" ] || ! command -v python3 >/dev/null 2>&1; then
  skip "$live_label" "${harness_dune_absent:-no python3 on PATH}"
else
  live_root=$TMP/live-trace
  mkdir -p "$live_root/tools" "$live_root/scripts"
  cp "$SRC" "$live_root/tools/test-run.sh"
  stage_sourced "$live_root" || { harness_abandon "$stage_error"; return; }
  stage_tool_script "$live_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
  chmod +x "$live_root/tools/test-run.sh"
  printf '(lang dune 3.20)\n' >"$live_root/dune-project"
  printf '(rule\n (with-stdout-to slow.txt (run sh -c "touch %s; sleep 4; echo slow")))\n(rule\n (with-stdout-to quick.txt (run sh -c "echo quick")))\n' \
    "$TMP/live-trace.started" >"$live_root/dune"
  live_detail=
  # Both builds get dune's own directory first on PATH: a dune found only
  # through tools/opam-env.sh finds its switch's ocamlc there and nowhere else.
  (cd "$live_root" && PATH=$(dirname "$live_real"):$PATH exec "$live_real" build --cache=disabled ./slow.txt) \
    >"$TMP/live-manual.out" 2>&1 &
  live_pid=$!
  if ! await_fixture_ready "$TMP/live-trace.started" 300; then
    live_detail="the manual build never started its slow rule: $(tail -5 "$TMP/live-manual.out")"
  else
    (cd "$live_root" && PATH=$(dirname "$live_real"):$PATH OCANNL_TOOL_TEST_RUNS=$TMP/live-runs \
      "$live_root/tools/test-run.sh" run build --cache=disabled ./quick.txt) >"$TMP/live-managed.out" 2>&1
  fi
  wait "$live_pid"
  live_rc=$?
  if [ -z "$live_detail" ] && [ "$live_rc" != 0 ]; then
    live_detail="the manual build exited $live_rc: $(tail -5 "$TMP/live-manual.out")"
  fi
  if [ -z "$live_detail" ]; then
    live_table=$("$HERE/action-durations.sh" -n 0 "$live_root/_build/trace.csexp" 2>&1)
    case $live_table in
      *slow.txt*) ;;
      *) live_detail="the manual build's trace lost its slow rule: $live_table; managed run: $(tail -8 "$TMP/live-managed.out")" ;;
    esac
  fi
  if [ -z "$live_detail" ]; then
    report 0 "$live_label"
  else
    report 1 "$live_label" "$live_detail"
  fi
fi
}
harness_leg_run '80b: a manual dune beside a managed run keeps its live trace #digest' leg_80_live

leg_80_receipt() {
  local label="finished records give elapsed seconds and distinguish executed from reused test actions (real dune)"
  local dune_path root phase build_dir receipt inventory elapsed started expected detail=
  if ! harness_real_dune; then
    skip "$label" "$harness_dune_absent"
    return
  fi
  dune_path=$harness_dune
  if ! command -v python3 >/dev/null 2>&1; then
    skip "$label" "no python3 on PATH"
    return
  fi
  root=$TMP/executed-receipt
  mkdir -p "$root/tools" "$root/test/alternate"
  cp "$SRC" "$root/tools/test-run.sh"
  stage_sourced "$root" || { harness_abandon "$stage_error"; return; }
  stage_tool_script "$root" action-durations.sh || { harness_abandon "$stage_error"; return; }
  printf '(lang dune 3.20)\n(accept_alternative_dune_file_name)\n' >"$root/dune-project"
  cat >"$root/test/dune" <<'DUNE'
(test (name baseline) (modules baseline))
(executable (name ordinary) (modules ordinary))
(rule (target ordinary.actual) (action (with-stdout-to %{target} (run ./ordinary.exe))))
(rule (alias runtest-ordinary) (action (diff ordinary.expected ordinary.actual)))
(executable (name capture) (modules capture))
(executable (name generator) (modules generator))
(rule (target generated.raw) (action (with-stdout-to %{target} (run ./generator.exe))))
(rule
 (alias runtest-capture)
 (targets capture.raw capture.raw.log)
 (deps generated.raw)
 (action (with-stdout-to capture.raw (with-stderr-to capture.raw.log (run ./capture.exe)))))
(rule (alias runtest-capture) (action (diff capture.expected capture.raw)))
DUNE
  cat >"$root/test/alternate/dune" <<'DUNE'
(rule
 (alias runtest-alternate)
 (target inactive.raw)
 (action (with-stdout-to %{target} (run ./generator.exe))))
DUNE
  cat >"$root/test/alternate/dune-file" <<'DUNE'
(executable (name generator))
(rule (target inactive.raw) (action (with-stdout-to %{target} (run ./generator.exe))))
(alias (name runtest-alternate) (deps inactive.raw))
DUNE
  printf 'let () = print_endline "ordinary"\n' >"$root/test/ordinary.ml"
  printf 'ordinary\n' >"$root/test/ordinary.expected"
  cat >"$root/test/capture.ml" <<'ML'
let () =
  set_binary_mode_out stdout true;
  set_binary_mode_out stderr true;
  print_endline "capture";
  prerr_endline "captured stderr"
ML
  printf 'capture\n' >"$root/test/capture.expected"
  printf 'let () = set_binary_mode_out stdout true; print_endline "generated"\n' >"$root/test/generator.ml"
  cp "$root/test/generator.ml" "$root/test/alternate/generator.ml"
  cat >"$root/test/baseline.ml" <<'ML'
let () =
  Out_channel.with_open_text (Sys.getenv "RECEIPT_WITNESS") (fun f -> output_string f "ran\n");
  print_endline "baseline"
ML
  printf 'baseline\n' >"$root/test/baseline.expected"
  receipt_run() (
    cd "$root" || exit
    unset DUNE_TRACE DUNE_ROOT DUNE_BUILD_DIR
    if [ "$phase" = filtered ]; then export DUNE_TRACE=-process; fi
    PATH=$(dirname "$dune_path"):$PATH OCANNL_TOOL_TEST_RUNS=$TMP/receipt-runs \
      RECEIPT_WITNESS=$TMP/receipt-witness bash tools/test-run.sh "$@"
  )
  for phase in cold warm forced filtered rooted; do
    build_dir=$root/_build
    set -- @test/runtest-baseline @test/runtest-ordinary @test/runtest-capture @test/alternate/runtest-alternate
    case $phase in
      forced) set -- --force @test/runtest-baseline ;;
      filtered) set -- --build-dir="$root/filtered-build" @test/runtest-baseline ;;
      rooted) build_dir=$root/rooted-build; set -- --root . --build-dir="$build_dir" "$@" ;;
    esac
    started=$SECONDS
    if ! receipt_run run build --cache=disabled "$@" >"$TMP/receipt-$phase.log" 2>&1; then
      harness_abandon "$phase: the fixture run failed: $(tail -12 "$TMP/receipt-$phase.log")"; return
    fi
    receipt=$(receipt_run paths run last) ||
      { harness_abandon "$phase: could not find the run record"; return; }
    if [ "$phase" = cold ] || [ "$phase" = filtered ] || [ "$phase" = rooted ]; then
      if [ ! -s "$TMP/receipt-witness" ]; then
        harness_abandon "$phase: baseline did not execute"; return
      fi
      mv "$TMP/receipt-witness" "$TMP/receipt-witness.$phase"
      expected=$(printf 'baseline.exe\ttest/baseline.exe.output\nordinary.exe\ttest/ordinary.actual')
      if [ "$phase" != filtered ]; then
        if [ "$(cat "$build_dir/default/test/generated.raw")" != generated ] ||
           [ "$(cat "$build_dir/default/test/alternate/inactive.raw")" != generated ] ||
           [ "$(cat "$build_dir/default/test/capture.raw.log")" != 'captured stderr' ]; then
          harness_abandon "$phase: the generators and capture did not produce their named outputs"; return
        fi
        expected=$(printf '%s\ncapture.exe\ttest/capture.raw\n' "$expected" | env LC_ALL=C sort)
      fi
    else
      if [ -e "$TMP/receipt-witness" ]; then
        harness_abandon "$phase: baseline unexpectedly executed"; return
      fi
      expected=
    fi
    elapsed=$(cat "$receipt/elapsed" 2>/dev/null)
    if [[ ! $elapsed =~ ^[0-9]+$ ]] || ! [ "$elapsed" -le "$((SECONDS - started + 1))" ]; then
      detail="$detail $phase: missing or invalid elapsed '$elapsed' in $receipt;"
    fi
    if [ "$phase" = filtered ]; then
      if ! harness_rejected 2 'no executed-action inventory' "$TMP/receipt-filtered-query.log" \
           receipt_run paths executed "$receipt" || [ -e "$receipt/executed" ]; then
        detail="$detail $phase: filtered trace should leave inventory unavailable in $receipt;"
      fi
      continue
    fi
    if ! inventory=$(receipt_run paths executed "$receipt" 2>/dev/null); then
      detail="$detail $phase: no executed-action inventory in $receipt;"
    elif [ "$inventory" != "$receipt/executed" ] || [ ! -f "$inventory" ] ||
         [ "$(LC_ALL=C sort "$inventory")" != "$expected" ]; then
      detail="$detail $phase: unexpected inventory in $receipt: $(cat "$inventory" 2>/dev/null);"
    fi
  done
  if [ -n "$detail" ]; then report 1 "$label" "$detail"; else report 0 "$label"; fi
}
harness_leg_run '80c: elapsed and the executed-action inventory distinguish reused tests #digest' leg_80_receipt

shared_through synthetic_trace

# Leg 92: a build failure is not a failed test (gh-ocannl-1547). dune exits 1
# for both; a red run whose own trace holds a failed build step -- a nonzero
# exit producing only compile artifacts -- is BUILD FAILED, exit 65 (the
# recorded status stays dune's 1), naming the step, and an output an earlier
# run left for a named test that this run never wrote is named as not this
# run's -- while one this run's trace produced is not. Controls: a red run
# whose failed processes are a test's action, a source generator and an
# unfinished compile stays FAIL (exit 1) and names no stale output; an argv
# naming its own build directory is still BUILD FAILED but looks in no
# worktree `_build`. Against a real dune too (92b, below).
leg_92() {
bf_label="a red run whose own trace holds a failed build step is BUILD FAILED (exit 65), not FAIL"
if ! command -v python3 >/dev/null 2>&1; then
  skip "$bf_label" "no python3 on PATH (tools/action-durations.sh needs it)"
  return
fi
stage_tool_script "$repeat_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
bf_build=$repeat_root/_build
mkdir -p "$bf_build/default/t"
synthetic_trace "$TMP/bf-broken.csexp" "$bf_build" \
  'ocamlopt.opt|2|t/.bad.eobjs/native/dune__exe__Bad.cmx,t/.bad.eobjs/native/dune__exe__Bad.o' \
  'ocamlopt.opt|0|t/good.exe' 'good.exe|0|t/good.exe.output' 'red.exe|1|@t/runtest-red'
synthetic_trace "$TMP/bf-red.csexp" "$bf_build" \
  'ocamlopt.opt|0|t/bad.exe' 'red.exe|1|@t/runtest-red' 'bad.exe|3|t/bad.exe.output' \
  'gen.exe|1|t/gen_out.ml' 'ocamlopt.opt|open|t/.slow.eobjs/native/dune__exe__Slow.cmx'
# What an earlier run left: bad's output, which the broken build never rewrote,
# and good's, which this run's trace says it wrote.
printf 'earlier\n' >"$bf_build/default/t/bad.exe.output"
printf 'earlier\n' >"$bf_build/default/t/good.exe.output"
bf_detail=
REPEAT_TEST_TRACE=$TMP/bf-broken.csexp argv_mode=red argv_probe bf-broken run build @t/runtest-bad @t/runtest-good
argv_mode=
case $argv_rc:$argv_out in
  65:*"verdict: BUILD FAILED (a compile step failed: the tests needing it never ran, not judged) (exit 65)"*) ;;
  *) bf_detail="a broken build: exit $argv_rc (want 65 under BUILD FAILED): $argv_out" ;;
esac
bf_steps=$(printf '%s\n' "$argv_out" | awk '/^build steps that failed/ { f = 1; next } f && /^  / { print; next } f { exit }')
[ -n "$bf_detail" ] || [ "$bf_steps" = "  ocamlopt.opt   t/.bad.eobjs/native/dune__exe__Bad.cmx" ] ||
  bf_detail="a broken build: the failed steps listed are not the compile alone: ${bf_steps:-<none>}"
bf_stale=$(printf '%s\n' "$argv_out" | awk '/^NOT this run.s output/ { f = 1; next } f && /^  / { print; next } f { exit }')
case $bf_stale in
  "  "*/_build/default/t/bad.exe.output) ;;
  *) [ -n "$bf_detail" ] || bf_detail="a broken build: the stale outputs named are not bad's alone: ${bf_stale:-<none>}" ;;
esac
[ -n "$bf_detail" ] || [ "$(cat "$argv_dir/exit" 2>/dev/null)" = 1 ] ||
  bf_detail="a broken build: the recorded status is not dune's own 1: $(cat "$argv_dir/exit" 2>/dev/null)"
# The fingerprint still shows the compiler's error.
case $bf_detail:$argv_out in
  :*"fingerprint:"*"Error: This expression has type int"*) ;;
  :*) bf_detail="a broken build: the compiler's error is not in the fingerprint: $argv_out" ;;
esac
# `wait` exits with the same substitution; `status` with its publication 0.
if [ -z "$bf_detail" ]; then
  bf_wait=$(OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-bf-broken "$repeat_root/tools/test-run.sh" wait last 2>&1)
  bf_wait_rc=$?
  OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-bf-broken "$repeat_root/tools/test-run.sh" status last >/dev/null 2>&1
  bf_status_rc=$?
  case $bf_wait_rc:$bf_status_rc:$bf_wait in
    65:0:*"verdict: BUILD FAILED"*) ;;
    *) bf_detail="wait/status: exits $bf_wait_rc/$bf_status_rc (want 65/0): $bf_wait" ;;
  esac
fi
if [ -z "$bf_detail" ]; then
  REPEAT_TEST_TRACE=$TMP/bf-red.csexp argv_mode=red argv_probe bf-red run build @t/runtest-bad @t/runtest-red
  argv_mode=
  case $argv_rc:$argv_out in
    1:*"verdict: FAIL (exit 1)"*) ;;
    *) bf_detail="a red test, generator and unfinished compile: exit $argv_rc (want 1 under FAIL): $argv_out" ;;
  esac
  case $argv_out in
    *"build steps that failed"* | *"NOT this run"*)
      [ -n "$bf_detail" ] || bf_detail="a red test named build steps or stale outputs: $argv_out" ;;
  esac
  [ -n "$bf_detail" ] || [ ! -e "$argv_dir/build-failures" ] ||
    bf_detail="a red test recorded build failures: $(cat "$argv_dir/build-failures")"
fi
if [ -z "$bf_detail" ]; then
  REPEAT_TEST_TRACE=$TMP/bf-broken.csexp argv_mode=red \
    argv_probe bf-elsewhere run build --build-dir=$TMP/bf-elsewhere @t/runtest-bad
  argv_mode=
  case $argv_rc:$argv_out in
    65:*"NOT this run"*) bf_detail="a build directory of its own: the worktree's _build was read: $argv_out" ;;
    65:*"verdict: BUILD FAILED"*) ;;
    *) bf_detail="a build directory of its own: exit $argv_rc (want 65): $argv_out" ;;
  esac
fi
rm -f "$bf_build/default/t/bad.exe.output" "$bf_build/default/t/good.exe.output"
if [ -z "$bf_detail" ]; then report 0 "$bf_label"; else report 1 "$bf_label" "$bf_detail"; fi
}
harness_leg_run '92: a build failure is BUILD FAILED, not a failed test #digest' leg_92

# The same against a real dune: a test whose source does not type-check beside
# one that fails and one that passes. A first, green run leaves the broken
# test's output; the broken run names it, and not the passing test's, which
# this run rewrote. A host with no dune skips it, as leg 80b does.
leg_92_real() {
bfr_label="a real type error is BUILD FAILED naming the stale output; a red test alone stays FAIL (real dune)"
bfr_real=
! harness_real_dune || bfr_real=$harness_dune
if [ -z "$bfr_real" ] || ! command -v python3 >/dev/null 2>&1; then
  skip "$bfr_label" "${harness_dune_absent:-no python3 on PATH}"
  return
fi
bfr_root=$TMP/build-failed-real
mkdir -p "$bfr_root/tools" "$bfr_root/scripts" "$bfr_root/t"
cp "$SRC" "$bfr_root/tools/test-run.sh"
stage_sourced "$bfr_root" || { harness_abandon "$stage_error"; return; }
stage_tool_script "$bfr_root" action-durations.sh || { harness_abandon "$stage_error"; return; }
chmod +x "$bfr_root/tools/test-run.sh"
printf '(lang dune 3.20)\n' >"$bfr_root/dune-project"
printf '(test (name bad) (modules bad))\n(test (name good) (modules good))\n(test (name red) (modules red))\n' \
  >"$bfr_root/t/dune"
printf 'let () = print_endline "one"\n' >"$bfr_root/t/bad.ml"
printf 'one\n' >"$bfr_root/t/bad.expected"
printf 'let () = print_endline "v1"\n' >"$bfr_root/t/good.ml"
printf 'v1\n' >"$bfr_root/t/good.expected"
printf 'let () = exit 1\n' >"$bfr_root/t/red.ml"
bfr_run() { # tag dune-args...
  local tag=$1
  shift
  (cd "$bfr_root" && PATH=$(dirname "$bfr_real"):$PATH OCANNL_TOOL_TEST_RUNS=$TMP/bfr-runs \
    harness_dune_colour "$bfr_root/tools/test-run.sh" run build --cache=disabled "$@") >"$TMP/bfr-$tag.out" 2>&1
  bfr_rc=$?
  bfr_out=$(cat "$TMP/bfr-$tag.out")
}
bfr_detail=
bfr_run green @t/runtest-bad @t/runtest-good
[ "$bfr_rc" = 0 ] || bfr_detail="the first, green run: exit $bfr_rc: $bfr_out"
if [ -z "$bfr_detail" ]; then
  printf 'let () = print_endline 1\n' >"$bfr_root/t/bad.ml"
  printf 'let () = print_endline "v2"\n' >"$bfr_root/t/good.ml"
  printf 'v2\n' >"$bfr_root/t/good.expected"
  bfr_run broken @t/runtest-bad @t/runtest-good @t/runtest-red
  case $bfr_rc:$bfr_out in
    65:*"verdict: BUILD FAILED"*"build steps that failed"*"dune__exe__Bad"*"NOT this run's output"*/_build/default/t/bad.exe.output*) ;;
    *) bfr_detail="a type error: exit $bfr_rc (want 65 naming the step and bad's stale output): $bfr_out" ;;
  esac
  bfr_dir=$(OCANNL_TOOL_TEST_RUNS=$TMP/bfr-runs "$bfr_root/tools/test-run.sh" paths run last)
  if [ -z "$bfr_detail" ] && ! LC_ALL=C grep -q "$(printf '\033')\[" "$bfr_dir/log"; then
    bfr_detail="the real build failure log did not carry forced colour: $bfr_dir/log"
  fi
  bfr_stale=$(printf '%s\n' "$bfr_out" | awk '/^NOT this run.s output/ { f = 1; next } f && /^  / { print; next } f { exit }')
  case $bfr_detail:$bfr_stale in
    :*good.exe.output*) bfr_detail="a type error: the rewritten good.exe.output was named stale: $bfr_out" ;;
  esac
fi
if [ -z "$bfr_detail" ]; then
  printf 'let () = print_endline "one"\n' >"$bfr_root/t/bad.ml"
  bfr_run red @t/runtest-bad @t/runtest-red
  case $bfr_rc:$bfr_out in
    1:*"verdict: FAIL (exit 1)"*) ;;
    *) bfr_detail="a red test alone: exit $bfr_rc (want 1 under FAIL): $bfr_out" ;;
  esac
fi
if [ -z "$bfr_detail" ]; then report 0 "$bfr_label"; else report 1 "$bfr_label" "$bfr_detail"; fi
}
harness_leg_run '92b: a real build failure is BUILD FAILED, not a failed test #digest' leg_92_real

test_run_close
