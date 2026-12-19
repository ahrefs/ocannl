#!/usr/bin/env bash
# Which dune actions took longest? Reads a dune trace -- `_build/trace.csexp`,
# which every dune >= 3.24 invocation rewrites, or a `--trace-file` -- and
# prints the slowest processes dune started, longest first, so a per-action
# bound (test-run.sh's `--test-cap`, a slot's cap) is set from data rather
# than from memory. Each process dune starts is one action: a test executable,
# a compiler call, a formatter run. Durations are the trace's wall-clock
# nanoseconds from start to exit; under a loaded box they include the load.
#
# Usage: tools/action-durations.sh [options] [TRACE]
#   TRACE              the trace to read (default: _build/trace.csexp at the
#                      repository root, a bare dune's; `tools/test-run.sh run`
#                      hands its batch a trace file in the run directory and
#                      keeps this tool's five slowest rows as `slowest`)
#   -n N               print the N slowest rows (default: 20; 0 prints all)
#   --prog REGEX       keep processes whose program basename matches (Python
#                      regular expression search), e.g. '\.exe$' for tests
#   --group prog|dir   summarize instead: per program basename (one test
#                      executable is one unit) or per directory of the
#                      action, as max/total seconds and count, by max
#   --tsv              the table's rows for a program to read: no header,
#                      `SECONDS<TAB>EXIT<TAB>PROG<TAB>ACTION[<TAB>TARGET]...`
#                      per process, in the table's order, then each of its
#                      targets named as ACTION names the first (`@dir/alias`
#                      or a path relative to the build context), so none is
#                      lost to `+k` (tools/test-run.sh `fresh` reads its
#                      per-test times from them); not with --group
#   --dirs             with --tsv: each row led by one more field, the
#                      process's directory relative to the build directory
#                      (`default/test/operations`, a sandbox's
#                      `.sandbox/<hash>/default/...`), the rows otherwise
#                      the same and in the same order (`repeat --direct`
#                      refuses a rule dune ran in a sandbox)
#   --processes-json   all process rows with PID and trace timestamps, plus trace
#                      completeness, including when there are no process rows.
#                      Takes no row selection or table options.
#   --processes-json-to PATH
#                      also write that JSON to PATH. The timing table keeps its
#                      own selection, output and exit status.
#   --executed-to PATH
#                      also write the executed test-action inventory, including
#                      an empty file for a complete trace with no matching rows.
#                      The caller must know the trace includes process events.
#                      A complete trace with no processes is successful in this mode.
#   --test-rule-targets PATH
#                      with --executed-to, a local Dune rule census from
#                      test-run.sh, one context-relative target path per line.
#   -h, --help         this header
#
# The trace records no alias membership, so a row names its action by what it
# produces: `@dir/alias` for an alias action (`@dir/(anonymous-<digest>)` from a
# dune >= 3.25, whose trace no longer names the alias), else its first target relative
# to the build context (`+k` more), else the directory it ran in. A process
# the trace saw start but never finish (a run killed hard, or a trace read
# while dune runs) prints `open` for its exit, and its seconds are a lower
# bound: up to the trace's last timestamp. A trace that ends mid-event is read
# up to there, with a warning. Exit 0 on a table, 1 when the trace is
# malformed or holds no (matching) process (empty JSON coverage succeeds),
# 2 on a usage error.
#
# Paths are shown relative to the build context: the build directory is the
# trace's own `build_dir` (so `--build-dir`/DUNE_BUILD_DIR traces read alike),
# `_build` when the trace lacks one.
#
# SECURITY (gh-ocannl-1280): a trace also records dune's environment, argv,
# and each process's arguments and captured stdout/stderr, any of which can
# hold a credential. tools/action-durations.py decodes only event kinds, the
# time slot (kept only when it is all decimal digits), `build_dir` of `config
# init`, and five fields of process events -- prog, dir, target_files, exit,
# pid (WANTED in tools/action-durations.py). Everything else is skipped by its length prefixes without being
# decoded, and no diagnostic quotes trace bytes (only offsets). Keep it that
# way: tools/test-action-durations.sh plants a canary in every other field of
# the schema it inventories and fails on any output that carries it.
# The boundary assumes producer-framed csexp, as dune writes it: the length
# prefixes are what separate a field from the next record, so a corrupted or
# tampered prefix can swallow a neighbouring record (the environment
# included) into a whitelisted field, and that prints with exit 0. Nesting
# checks cannot catch it, since the result is still well-formed csexp.
# Protection against tampered traces is producer-side scrubbing
# (ahrefs/ocannl#1280), not this reader; the harness pins the boundary.
#
# The executed inventory uses only process records from a complete trace.
# It accepts named Dune runtest, slow and train alias actions in any directory,
# and .exe.output, .actual and .coverage targets under test/ or arrayjit/test/.
# Other file targets in those trees must match the literal targets of a Dune
# rule with an explicit per-test alias, as supplied by --test-rule-targets.
# The census cannot add rows for processes absent from the trace. Anonymous
# alias actions and targetless processes must run a built .exe in one of the
# test trees. The TSV holds distinct program and action pairs with tabs and line
# breaks excluded from fields. Dependency closure, shell argv, subprocesses
# Dune did not trace, and incomplete traces are outside this inventory.

set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
rows=
prog_re=
group=
tsv=
dirs=
processes_json=
json_to=
executed_to=
test_rule_targets=
trace=

die() {
  echo "action-durations.sh: $*" >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
  -n)
    [ $# -ge 2 ] || die "-n needs a value"
    case $2 in '' | *[!0-9]*) die "-n wants a count, got: $2" ;; esac
    rows=$2
    shift 2
    ;;
  --prog)
    [ $# -ge 2 ] || die "--prog needs a value"
    prog_re=$2
    shift 2
    ;;
  --group)
    [ $# -ge 2 ] || die "--group needs a value"
    group=$2
    shift 2
    ;;
  --tsv)
    tsv=1
    shift
    ;;
  --dirs)
    dirs=1
    shift
    ;;
  --processes-json)
    processes_json=1
    shift
    ;;
  --processes-json-to)
    [ $# -ge 2 ] && [ -n "$2" ] || die "--processes-json-to needs a path"
    json_to=$2
    shift 2
    ;;
  --executed-to)
    [ $# -ge 2 ] && [ -n "$2" ] || die "--executed-to needs a path"
    executed_to=$2
    shift 2
    ;;
  --test-rule-targets)
    [ $# -ge 2 ] && [ -n "$2" ] || die "--test-rule-targets needs a path"
    test_rule_targets=$2
    shift 2
    ;;
  -h | --help)
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  -*) die "unknown option: $1 (try --help)" ;;
  *)
    [ -z "$trace" ] || die "one trace at a time (got '$trace' and '$1')"
    trace=$1
    shift
    ;;
  esac
done
case "$group" in '' | prog | dir) ;; *) die "--group wants prog or dir, got: $group" ;; esac
[ -z "$tsv" ] || [ -z "$group" ] || die "--tsv prints rows, not a --group summary"
[ -z "$dirs" ] || [ -n "$tsv" ] || die "--dirs leads --tsv rows; it needs --tsv"
[ -z "$processes_json" ] || [ -z "$rows$prog_re$group$tsv$json_to$executed_to" ] ||
  die "--processes-json takes no row selection or table options"
[ -z "$test_rule_targets" ] || [ -n "$executed_to" ] || die "--test-rule-targets needs --executed-to"
rows=${rows:-20}
trace=${trace:-$root/_build/trace.csexp}
[ -f "$trace" ] || die "no trace at $trace (build something first, or name one)"

# exec, so the reader is ONE process: tools/test-run.sh bounds it with a KILL
# that must reach the parse itself where a process group cannot be signalled
# (Git Bash), not just a shell whose python would outlive it.
exec python3 -B "$(dirname -- "$0")/action-durations.py" "$trace" "$rows" "$prog_re" "$group" "$tsv" "$dirs" "$processes_json" "$json_to" \
    "$executed_to" "$test_rule_targets"
