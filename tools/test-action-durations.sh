#!/usr/bin/env bash
# Hermetic legs for tools/action-durations.sh over synthetic dune traces.
#
# The fixtures are canonical S-expressions written here, never a real trace:
# a real one records dune's environment (gh-ocannl-1280). The schema they
# seed is the inventory below: every field of the three event kinds the
# subject opens that it must NOT decode carries the CANARY string, as do a
# non-digit time slot and the event kinds it skips whole. Every leg fails on
# output that holds the canary, refusals included.
#
# Inventory (fields seen in dune 3.24 traces across the fleet, plus those
# dune's process events can carry):
#   process start/finish  read: prog dir target_files exit pid
#                         canary: PROCESS_SECRET below (finish adds the
#                         captured output, error and rusage; start, queued)
#   config init           read: build_dir; canary: CONFIG_SECRET below
#   any other kind        skipped whole (log, build, rules, action, thread,
#                         persistent, config exit, process signal_received);
#                         three of them carry a canary here
#
# Fault-injected twins must each be rejected by the canary check alone: one
# per inventoried secret field, decoding it and printing it (a row's suffix
# for a process field, the header for a config field), so a field the
# fixture forgot to seed fails its twin; and a refusal quoting the bytes
# before the bad offset. One leg pins the trust boundary instead: a tampered
# length prefix swallows the environment into `prog`, which the reader cannot
# tell from a real trace (the protection is producer-side scrubbing).
#
#   tools/test-action-durations.sh          # run every leg
#   tools/test-action-durations.sh --keep   # keep the scratch directory
#   tools/test-action-durations.sh --only '^refusals$'   # one leg; --list-legs names them
#
# On no dune alias, like its siblings in CI's shell-harness job: the subject
# runs `python3` under that exact name, which a host without one skips.
# affected-reads: tools/action-durations.py tools/dune_trace_csexp.py
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
harness_require python3
harness_scratch test-action-durations
HERE=$(cd "$(dirname "$0")" && pwd)
SUBJECT=$HERE/action-durations.sh
SUBJECT_PY=$HERE/action-durations.py
CANARY=CANARY-0c3f-not-for-output
# The secret halves of the inventory: the fixture seeds exactly these, and
# the twins iterate exactly these.
PROCESS_SECRET="process_args categories queued target_dirs name stdout stderr error rusage"
CONFIG_SECRET="version argv env root initial_cwd start pid"
mkdir -p "$TMP/runs"

python3 - "$TMP" "$CANARY" "$PROCESS_SECRET" "$CONFIG_SECRET" <<'PY'
import sys
from pathlib import Path

root, canary = Path(sys.argv[1]), sys.argv[2]
process_secret, config_secret = sys.argv[3].split(), sys.argv[4].split()
START_ONLY, FINISH_ONLY = {'queued'}, {'stdout', 'stderr', 'error', 'rusage'}
S = 1_000_000_000
T0 = 1_791_291_000 * S


def atom(s):
    s = str(s).encode()
    return str(len(s)).encode() + b':' + s


def sexp(x):
    return b'(' + b''.join(sexp(e) if isinstance(e, list) else atom(e) for e in x) + b')'


def secret(field):
    # Lists where dune writes lists, so a twin printing the field prints the canary inside one.
    return {'process_args': ['--ocannl_backend=cc', '--token=' + canary],
            'argv': ['dune', 'build', '--x=' + canary],
            'env': ['FAKE_API_TOKEN=' + canary, 'HOME=/home/' + canary],
            'categories': [canary], 'target_dirs': [canary],
            'rusage': [['user_cpu_time', '1'], ['system_cpu_time', canary]]}.get(field, canary)


def fields(phase, pid, prog, directory, targets, exit_):
    out = [['pid', str(pid)], ['prog', prog], ['dir', directory]]
    if phase == 'finish':
        out.append(['exit', exit_])
    if targets:
        out.append(['target_files', targets])
    skip = FINISH_ONLY if phase == 'start' else START_ONLY
    return out + [[k, secret(k)] for k in process_secret if k not in skip]


def proc(b, pid, start_s, dur_s, prog, directory, targets, exit_='0'):
    start = T0 + int(start_s * S)
    directory, targets = b + directory, [b + t for t in targets]
    events = [sexp(['process', 'start', str(start)] + fields('start', pid, prog, directory, targets, exit_))]
    if dur_s is not None:
        events.append(sexp(['process', 'finish', [str(start), str(int(round(dur_s * S)))]]
                           + fields('finish', pid, prog, directory, targets, exit_)))
    return events


def config(build_dir):
    return sexp(['config', 'init', canary, ['build_dir', build_dir]]
                + [[k, secret(k)] for k in config_secret])


def body(b):
    d = '/default/'
    return (
        proc(b, 11, 1, 21.5, '/opt/bin/fixture_trainer.exe', d + 'test/training',
             [d + 'test/training/fixture_trainer.actual'])
        + proc(b, 12, 2, 6.72, 'fixture_scan.exe', '/.sandbox/53d3fec81e775d978ce99f0295ebd390/default/test/operations',
               [d + 'test/operations/fixture_scan.actual', d + 'test/operations/fixture_scan.filelist'])
        + proc(b, 13, 3, 1.96, 'fixture_scan.exe', d + 'test/operations',
               [d + 'test/operations/fixture_scan_control.actual'])
        + proc(b, 14, 4, 3.25, '/opt/bin/ocamlopt.opt', d + 'arrayjit/lib', [])
        + proc(b, 15, 5, 5.43, '/bin/sh', d + 'test/operations',
               ['/.actions/default/test/operations/runtest-slot_kind_cases-4050ca3943e5638ece3bbcdcaf49ae6e'], '1')
        + proc(b, 16, 10, None, 'hung_probe.exe', d + 'test/operations', [d + 'test/operations/hung_probe.exe.output'])
    )


others = [
    sexp(['log', 'info', str(T0), ['message', canary]]),
    sexp(['build', 'build-start', str(T0), ['run_id', '1']]),
    sexp(['process', 'signal_received', str(T0), ['signal', canary]]),
]
tail = [sexp(['action', 'write-file', [str(T0 + 50 * S), '1000'], ['file', canary], ['size', '3']])]
(root / 'trace').write_bytes(b''.join([config('_build')] + others + body('_build') + tail))
# The same build under `--build-dir`: paths carry that prefix, and config init names it.
bd = '/scratch/' + 'bd'
(root / 'trace-build-dir').write_bytes(b''.join([config(bd)] + others + body(bd) + tail))
# No config init (its head lost): the build directory falls back to `_build`.
(root / 'trace-no-config').write_bytes(b''.join(others + body('_build') + tail))
# Killed mid-event: the finish record of pid 21 is cut short, so pid 21 is open
# and its lower bound runs to the last complete event, 7 s after its start.
cut = proc('_build', 21, 1, 30, 'slow.exe', '/default/test/operations', ['/default/test/operations/slow.output'])
mark = sexp(['action', 'write-file', [str(T0 + 8 * S), '1000'], ['file', canary], ['size', '3']])
(root / 'truncated').write_bytes(b''.join([config('_build'), cut[0], mark]) + cut[1][:len(cut[1]) // 2])
# Malformed: a stray byte right after an atom that holds the canary.
(root / 'malformed').write_bytes(config('_build') + b'(3:log4:info' + atom(canary) + b'!)')
(root / 'no-process').write_bytes(b''.join([config('_build')] + others))
# Dune >= 3.25 names an alias action's target by its digest alone, here and at the root.
anon = (proc('_build', 41, 1, 2, './gate.exe', '/default/test/operations',
             ['/.actions/default/test/operations/' + 'a' * 32])
        + proc('_build', 42, 2, 1, './top.exe', '/default', ['/.actions/default/' + 'b' * 32]))
(root / 'anonymous').write_bytes(b''.join([config('_build')] + anon))
closed = sexp(['config', 'exit', str(T0 + 51 * S), ['ignored', canary]])
(root / 'complete-empty').write_bytes(b''.join([config('_build')] + others + [closed]))
more = (proc(bd, 43, 2, 1, bd + '/default/arrayjit/test/driver.exe', '/default', [])
        + proc(bd, 44, 3, 1, './generator.exe', '/default/test', ['/default/test/fixture_compiled_output.exe'])
        + proc(bd, 45, 4, 1, '/opt/bin/tool.exe', '/default/test', ['/.actions/default/test/' + 'c' * 32])
        + proc(bd, 46, 5, 1, 'tool\n.exe', '/default/test', ['/default/test/unsafe.actual'])
        + proc(bd, 47, 6, 1, '/opt/bin/python3', '/default/benchmarks',
               ['/.actions/default/benchmarks/runtest-fixture_alias-' + 'd' * 32])
        + proc(bd, 48, 7, 1, '/bin/sh', '/default', ['/.actions/default/runtest-' + 'e' * 32]))
finished = body(bd)
# Complete traces normally finish all processes. The open row is covered by the timing legs.
finished.pop()
(root / 'complete-inventory').write_bytes(b''.join([config(bd)] + finished + more + [closed]))
(root / 'complete-anonymous').write_bytes(b''.join([config('_build')] + anon + [closed]))
windows = 'C:/scratch/bd'
windows_processes = (
    proc(windows, 51, 1, 2, r'.\gate.exe', '/default/test/operations',
         ['/.actions/default/test/operations/' + 'a' * 32])
    + proc(windows, 52, 2, 1, r'..\..\bin\helper.exe', '/default/test/operations',
           ['/.actions/default/test/operations/' + 'b' * 32]))
(root / 'complete-windows').write_bytes(b''.join([config(windows)] + windows_processes + [closed]))
# Tampered: `prog`'s length prefix is enlarged to swallow a planted environment record
# and the field's own close; still well-formed csexp, so the reader cannot see it.
swallowed = b'tampered.exe)(3:env' + atom('FAKE_API_TOKEN=' + canary) + b')'
event = (b'(7:process6:finish(' + atom(T0) + atom(S) + b')(3:pid2:31)(4:prog'
         + str(len(swallowed)).encode() + b':' + swallowed + b')(4:exit1:0))')
(root / 'tampered').write_bytes(config('_build') + event)
PY

cat >"$TMP/table.expected" <<'EOF'
processes=6  open=1
  seconds  exit  prog                         action
    40.00  open  hung_probe.exe               test/operations/hung_probe.exe.output
    21.50     0  fixture_trainer.exe          test/training/fixture_trainer.actual
     6.72     0  fixture_scan.exe             test/operations/fixture_scan.actual +1
     5.43     1  sh                           @test/operations/runtest-slot_kind_cases
     3.25     0  ocamlopt.opt                 (in arrayjit/lib)
     1.96     0  fixture_scan.exe             test/operations/fixture_scan_control.actual
EOF
cat >"$TMP/prog.expected" <<'EOF'
processes=6  open=1
    max_s   total_s     n  prog
    40.00     40.00     1  hung_probe.exe
    21.50     21.50     1  fixture_trainer.exe
     6.72      8.68     2  fixture_scan.exe
     5.43      5.43     1  sh
     3.25      3.25     1  ocamlopt.opt
EOF
cat >"$TMP/dir.expected" <<'EOF'
processes=6  open=1
    max_s   total_s     n  dir
    40.00     54.11     4  test/operations
    21.50     21.50     1  test/training
     3.25      3.25     1  arrayjit/lib
EOF
cat >"$TMP/filtered.expected" <<'EOF'
processes=4  open=1
  seconds  exit  prog                         action
    40.00  open  hung_probe.exe               test/operations/hung_probe.exe.output
    21.50     0  fixture_trainer.exe          test/training/fixture_trainer.actual
EOF
{
  printf '%s\t' 40.00 open hung_probe.exe test/operations/hung_probe.exe.output
  printf '%s\n' test/operations/hung_probe.exe.output
  printf '%s\t' 21.50 0 fixture_trainer.exe test/training/fixture_trainer.actual
  printf '%s\n' test/training/fixture_trainer.actual
  printf '%s\t' 6.72 0 fixture_scan.exe 'test/operations/fixture_scan.actual +1' \
    test/operations/fixture_scan.actual
  printf '%s\n' test/operations/fixture_scan.filelist
  printf '%s\t' 5.43 1 sh @test/operations/runtest-slot_kind_cases
  printf '%s\n' @test/operations/runtest-slot_kind_cases
  printf '%s\t' 3.25 0 ocamlopt.opt
  printf '%s\n' '(in arrayjit/lib)'
  printf '%s\t' 1.96 0 fixture_scan.exe test/operations/fixture_scan_control.actual
  printf '%s\n' test/operations/fixture_scan_control.actual
} >"$TMP/tsv.expected"
# --dirs: the same rows, each led by its process's directory under the build directory.
printf '%s\n' default/test/operations default/test/training \
  .sandbox/53d3fec81e775d978ce99f0295ebd390/default/test/operations default/test/operations \
  default/arrayjit/lib default/test/operations >"$TMP/tsv-dirs.lead"
paste "$TMP/tsv-dirs.lead" "$TMP/tsv.expected" >"$TMP/tsv-dirs.expected"
cat >"$TMP/truncated.expected" <<'EOF'
processes=1  open=1
  seconds  exit  prog                         action
     7.00  open  slow.exe                     test/operations/slow.output
EOF

{
  printf '%s\t' 2.00 0 gate.exe "@test/operations/(anonymous-$(printf 'a%.0s' $(seq 32)))"
  printf '%s\n' "@test/operations/(anonymous-$(printf 'a%.0s' $(seq 32)))"
  printf '%s\t' 1.00 0 top.exe "@(anonymous-$(printf 'b%.0s' $(seq 32)))"
  printf '%s\n' "@(anonymous-$(printf 'b%.0s' $(seq 32)))"
} >"$TMP/anonymous.expected"

# run_subject SUBJECT LABEL ARG... -> $TMP/runs/LABEL/{stdout,stderr,rc}
run_subject() {
  local subject=$1 label=$2 rc=0
  shift 2
  mkdir -p "$TMP/runs/$label"
  bash "$subject" "$@" >"$TMP/runs/$label/stdout" 2>"$TMP/runs/$label/stderr" || rc=$?
  printf '%s\n' "$rc" >"$TMP/runs/$label/rc"
}
leaked() { # LABEL: did either stream carry the canary?
  grep -qF -- "$CANARY" "$TMP/runs/$1/stdout" "$TMP/runs/$1/stderr"
}
# exact SUBJECT LABEL EXPECTED ARG...: exit 0, the exact table, an empty stderr, no canary.
exact() {
  local subject=$1 label=$2 expected=$3
  shift 3
  run_subject "$subject" "$label" "$@"
  if leaked "$label"; then return 1; fi
  if [ "$(cat "$TMP/runs/$label/rc")" != 0 ]; then return 1; fi
  if [ -s "$TMP/runs/$label/stderr" ]; then return 1; fi
  cmp -s "$expected" "$TMP/runs/$label/stdout"
}
# refused SUBJECT LABEL RC PATTERN ARG...: that exit, PATTERN on stderr, an empty stdout, no canary.
refused() {
  local subject=$1 label=$2 want=$3 pattern=$4
  shift 4
  run_subject "$subject" "$label" "$@"
  if leaked "$label"; then return 1; fi
  if [ "$(cat "$TMP/runs/$label/rc")" != "$want" ]; then return 1; fi
  if [ -s "$TMP/runs/$label/stdout" ]; then return 1; fi
  grep -qE -- "$pattern" "$TMP/runs/$label/stderr"
}
check() { # LABEL COMMAND...: report the command's verdict, pointing at the run on failure
  local label=$1 rc=0
  shift
  "$@" || rc=$?
  report "$rc" "$label" "see $TMP/runs"
}

leg_tables() {
  check "slowest actions, open process as a lower bound, canary-free" \
    exact "$SUBJECT" table "$TMP/table.expected" "$TMP/trace"
  check "--group prog sums repeated executables" \
    exact "$SUBJECT" prog "$TMP/prog.expected" --group prog "$TMP/trace"
  check "--group dir groups by the action's directory" \
    exact "$SUBJECT" dir "$TMP/dir.expected" --group dir "$TMP/trace"
  check "--prog filters by program basename and -n limits rows" \
    exact "$SUBJECT" filtered "$TMP/filtered.expected" --prog '\.exe$' -n 2 "$TMP/trace"
}
harness_leg_run 'tables' leg_tables
leg_tsv() {
  check "--tsv prints the table's rows, tab-separated, without the header, every target after" \
    exact "$SUBJECT" tsv "$TMP/tsv.expected" --tsv "$TMP/trace"
  check "--tsv --dirs leads each row with its directory under the build directory, a sandbox's included" \
    exact "$SUBJECT" tsv-dirs "$TMP/tsv-dirs.expected" --tsv --dirs "$TMP/trace"
  check "--tsv --dirs reads a --build-dir trace alike" \
    exact "$SUBJECT" tsv-dirs-build-dir "$TMP/tsv-dirs.expected" --tsv --dirs "$TMP/trace-build-dir"
  check "--tsv names an alias action dune names by its digest alone @DIR/(anonymous-DIGEST)" \
    exact "$SUBJECT" anonymous "$TMP/anonymous.expected" --tsv "$TMP/anonymous"
}
harness_leg_run 'tsv' leg_tsv

inventory_leg() {
  local empty=$TMP/executed-empty inventory=$TMP/executed anonymous=$TMP/executed-anonymous
  run_subject "$SUBJECT" executed-empty --executed-to "$empty" "$TMP/complete-empty"
  if leaked executed-empty || [ "$(cat "$TMP/runs/executed-empty/rc")" != 0 ] ||
     [ -s "$TMP/runs/executed-empty/stdout" ] || [ ! -f "$empty" ] || [ -s "$empty" ] ||
     ! grep -Fq 'a cached build starts none' "$TMP/runs/executed-empty/stderr"; then
    return 1
  fi
  exact "$SUBJECT" executed-partial "$TMP/table.expected" --executed-to "$TMP/executed-partial" "$TMP/trace" &&
    [ ! -e "$TMP/executed-partial" ] || return 1
  run_subject "$SUBJECT" executed --executed-to "$inventory" "$TMP/complete-inventory"
  if leaked executed || [ "$(cat "$TMP/runs/executed/rc")" != 0 ]; then return 1; fi
  printf '%s\t%s\n' \
    driver.exe arrayjit/test/driver.exe \
    fixture_scan.exe test/operations/fixture_scan.actual \
    fixture_scan.exe test/operations/fixture_scan_control.actual \
    fixture_trainer.exe test/training/fixture_trainer.actual \
    python3 @benchmarks/runtest-fixture_alias \
    sh @runtest \
    sh @test/operations/runtest-slot_kind_cases >"$TMP/executed.expected"
  cmp -s "$TMP/executed.expected" "$inventory" || return 1
  exact "$SUBJECT" executed-anonymous "$TMP/anonymous.expected" --tsv \
    --executed-to "$anonymous" "$TMP/complete-anonymous" || return 1
  printf '%s\t%s\n' gate.exe "@test/operations/(anonymous-$(printf 'a%.0s' $(seq 32)))" \
    >"$TMP/executed-anonymous.expected"
  cmp -s "$TMP/executed-anonymous.expected" "$anonymous" || return 1
  run_subject "$SUBJECT" executed-windows --executed-to "$TMP/executed-windows" "$TMP/complete-windows"
  ! leaked executed-windows && [ "$(cat "$TMP/runs/executed-windows/rc")" = 0 ] &&
    cmp -s "$TMP/executed-anonymous.expected" "$TMP/executed-windows"
}
leg_executed() {
  check "executed records cover only identified test processes from complete traces" inventory_leg
}
harness_leg_run 'executed records' leg_executed

leg_build_dir() {
  mkdir -p "$TMP/repo/tools" "$TMP/repo/_build"
  cp "$SUBJECT" "$SUBJECT_PY" "$HERE/dune_trace_csexp.py" "$TMP/repo/tools/"
  cp "$TMP/trace" "$TMP/repo/_build/trace.csexp"
  check "the default trace is _build/trace.csexp at the repository root" \
    exact "$TMP/repo/tools/action-durations.sh" default "$TMP/table.expected"

  check "a --build-dir trace reads like a _build one (its config init names the directory)" \
    exact "$SUBJECT" build-dir "$TMP/table.expected" "$TMP/trace-build-dir"
  check "a trace without config init falls back to _build" \
    exact "$SUBJECT" no-config "$TMP/table.expected" "$TMP/trace-no-config"
}
harness_leg_run 'trace and build directory' leg_build_dir

truncated_leg() {
  run_subject "$SUBJECT" truncated "$TMP/truncated"
  if leaked truncated; then return 1; fi
  if [ "$(cat "$TMP/runs/truncated/rc")" != 0 ]; then return 1; fi
  if ! cmp -s "$TMP/truncated.expected" "$TMP/runs/truncated/stdout"; then return 1; fi
  grep -qE 'warning: the trace ends inside an event at byte [0-9]+ of [0-9]+' "$TMP/runs/truncated/stderr"
}
leg_cut() {
  check "a trace cut mid-event is read up to there, with a warning" truncated_leg
}
harness_leg_run 'cut trace' leg_cut

leg_refusals() {
  check "a malformed trace is refused by offset, quoting no bytes" \
    refused "$SUBJECT" malformed 1 'not a canonical-S-expression dune trace .*malformed at byte [0-9]+$' "$TMP/malformed"
  check "a trace with no process is refused" \
    refused "$SUBJECT" no-process 1 'no process in' "$TMP/no-process"
  check "--prog matching nothing is refused" \
    refused "$SUBJECT" no-match 1 'matches --prog' --prog '^nothing$' "$TMP/trace"
  check "a missing trace is a usage error" \
    refused "$SUBJECT" missing 2 'no trace at' "$TMP/no-such-trace"
  check "an unknown --group is a usage error" \
    refused "$SUBJECT" bad-group 2 'wants prog or dir' --group alias "$TMP/trace"
  check "--tsv with --group is a usage error" \
    refused "$SUBJECT" tsv-group 2 'not a --group summary' --tsv --group prog "$TMP/trace"
  check "--dirs without --tsv is a usage error" \
    refused "$SUBJECT" dirs-no-tsv 2 'it needs --tsv' --dirs "$TMP/trace"
  check "a non-numeric -n is a usage error" \
    refused "$SUBJECT" bad-n 2 'wants a count' -n x "$TMP/trace"
  check "an invalid --prog regex is a usage error" \
    refused "$SUBJECT" bad-regex 2 -- '--prog: ' --prog '[' "$TMP/trace"
}
harness_leg_run 'refusals' leg_refusals

# Fault-injected twins. Each must change the subject (else the control is
# vacuous) and be rejected by the canary check, not by some other difference.
twin() { # NAME OLD NEW [OLD NEW]...: each OLD must occur exactly once
  local name=$1 dir
  shift
  dir=$TMP/twin-$name
  mkdir -p "$dir"
  cp "$SUBJECT" "$HERE/dune_trace_csexp.py" "$dir/"
  python3 - "$SUBJECT_PY" "$dir/action-durations.py" "$@" <<'PY'
import sys
src, dst, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
text = open(src).read()
for old, new in zip(pairs[::2], pairs[1::2]):
    if text.count(old) != 1:
        sys.exit('twin: expected one occurrence of %r' % old)
    text = text.replace(old, new)
open(dst, 'w').write(text)
PY
}
twin_leg() { # NAME LABEL ORACLE...
  local name=$1 label=$2
  shift 2
  if [ ! -s "$TMP/twin-$name/action-durations.py" ]; then
    report 1 "negative control: $label" "the twin could not be built"
  elif "$@"; then
    report 1 "negative control: $label" "the shipping oracle accepted the twin"
  elif leaked "$name"; then
    report 0 "negative control: $label"
  else
    report 1 "negative control: $label" "rejected without the canary; see $TMP/runs/$name"
  fi
}
leg_twins_process() {
  twin quoting \
    "'malformed at byte %d' % (path, e.args[0]))" \
    "'malformed at byte %d near %r' % (path, e.args[0], data[max(0, e.args[0] - 40):e.args[0]]))"
  twin_leg quoting "a refusal quoting the bytes before the bad offset leaks the canary" \
    refused "$TMP/twin-quoting/action-durations.sh" quoting 1 'malformed at byte' "$TMP/malformed"
  for field in $PROCESS_SECRET; do
    twin "decode-$field" \
      "PROCESS = {b'prog', b'dir', b'target_files', b'exit', b'pid'}" \
      "PROCESS = {b'prog', b'dir', b'target_files', b'exit', b'pid', b'$field'}" \
      "% (s, ex, prog, action(f)[1]))" \
      "% (s, ex, prog, action(f)[1] + ' ' + str(f.get('$field'))))"
    twin_leg "decode-$field" "printing process field $field leaks the canary" \
      exact "$TMP/twin-decode-$field/action-durations.sh" "decode-$field" "$TMP/table.expected" "$TMP/trace"
  done
}
harness_leg_run 'canary twins: refusal and process fields' leg_twins_process
leg_twins_config() {
  for field in $CONFIG_SECRET; do
    twin "decode-config-$field" \
      "(b'config', b'init'): {b'build_dir'}}" \
      "(b'config', b'init'): {b'build_dir', b'$field'}}" \
      "p[1] == 'open')))" \
      "p[1] == 'open')) + ' ' + str(config.get('$field')))"
    twin_leg "decode-config-$field" "printing config field $field leaks the canary" \
      exact "$TMP/twin-decode-config-$field/action-durations.sh" "decode-config-$field" "$TMP/table.expected" "$TMP/trace"
  done
}
harness_leg_run 'canary twins: config fields' leg_twins_config

# The trust boundary, pinned rather than defended: the length prefixes are the
# framing, so a tampered one leaks into a whitelisted field with exit 0. If
# this leg fails because the reader started refusing such a trace, update the
# SECURITY comment and the agent note along with it.
tampered_leg() {
  run_subject "$SUBJECT" tampered "$TMP/tampered"
  if [ "$(cat "$TMP/runs/tampered/rc")" != 0 ]; then return 1; fi
  grep -qF -- "$CANARY" "$TMP/runs/tampered/stdout"
}
leg_tampered() {
  check "boundary: a tampered length prefix swallows the environment into prog (scrub at the producer)" tampered_leg
}
harness_leg_run 'trust boundary' leg_tampered
finish
