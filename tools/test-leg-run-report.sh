#!/usr/bin/env bash
# Controls for tools/leg-run-report.sh, the fleet leg's `run-report` hook (.github/fleet-leg), over
# a planted worktree: a git checkout holding a copy of the hook beside a stand-in for the test
# runner, which answers `paths run last` with a planted record (head, cmd, exit, log and the leg
# binding `fleet-leg-run-record`) -- the one under `$OCANNL_TOOL_TEST_RUNS` when that is set -- and
# records any other call. A planted leg run file stands for the one the fleet leg keeps while it
# runs. Leg 1: a bound `run` leg's report carries the record, its head, command and exit, its log's
# `(not part of the golden)` lines and the log's tail, for each spelling of the runner. Leg 2: a
# record at another head, one no leg made, one whose leg run file is gone and one whose run file
# names another commit are each refused, none of their log printed, and a mutant without the
# binding check prints an earlier leg's record. Leg 3: no record is refused. Leg 4: any other
# runner, or a runner verb that binds no record, reports nothing and never asks the runner. Leg 5:
# past 140 such lines the cut is said. Leg 6: .github/fleet-leg names the hook, and the hook is
# executable. Leg 7: a state root the runner's `env` names is where the record is read, and a
# mutant that drops the assignment reads the default root's record.
# affected-reads: tools/leg-run-report.sh .github/fleet-leg
# Usage: tools/test-leg-run-report.sh [--keep] [--only REGEX]
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
harness_require git
harness_scratch test-leg-run-report
HERE=$(cd "$(dirname "$0")" && pwd)
subject=$HERE/leg-run-report.sh
# The fixture's own git: no ambient configuration, identity or repository selection.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES OCANNL_TOOL_TEST_RUNS
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

# The runner's path by its stem, so tools/affected-tests.sh does not take this harness for a
# reader of the real runner, which it never runs.
runner=tools/test-run
runner=$runner.sh
W=$TMP/wt REC=$TMP/record PRIV=$TMP/private-runs CALLS=$TMP/calls LEG=$TMP/leg/record
mkdir -p "$W/tools" "$REC" "$PRIV" "$TMP/leg"
cp "$subject" "$W/tools/leg-run-report.sh"
cat >"$W/$runner" <<EOF
#!/usr/bin/env bash
if [ "\$*" = 'paths run last' ] && [ -n "\${OCANNL_TOOL_TEST_RUNS:-}" ]; then printf '%s\n' "\$OCANNL_TOOL_TEST_RUNS/rec"; exit 0; fi
if [ "\$*" = 'paths run last' ] && [ -n "\${STUB_RECORD:-}" ]; then printf '%s\n' "\$STUB_RECORD"; exit 0; fi
if [ "\$*" = 'paths run last' ]; then echo 'no run in this worktree' >&2; exit 2; fi
printf '%s\n' "\$*" >>"$CALLS"
exit 9
EOF
chmod +x "$W/$runner" "$W/tools/leg-run-report.sh"
fixture_ok=1
{ git -C "$W" init -q && git -C "$W" add -A && git -C "$W" commit -q -m fixture; } || fixture_ok=0
HEAD_SHA=$(git -C "$W" rev-parse HEAD 2>/dev/null) || fixture_ok=0
OTHER_SHA=0123456789abcdef0123456789abcdef01234567

leg_file() { # SHA: the running leg's run file, as the fleet leg writes it
  printf 'request=fixture-request\nobserved_sha=%s\n' "$1" >"$LEG"
}
plant_at() { # DIR HEAD BINDING LOG-LINE...: a record; BINDING `-` for a run no leg made
  rm -rf "$1" && mkdir -p "$1" || return 1
  printf '%s\n' "$2" >"$1/head"
  printf 'build -j 4 @test/operations/runtest-probe\n' >"$1/cmd"
  printf '0\n' >"$1/exit"
  [ "$3" = - ] || printf '%s\n' "$3" >"$1/fleet-leg-run-record"
  local d=$1
  shift 3
  printf '%s\n' "$@" >"$d/log"
}
plant() { plant_at "$REC" "$@"; } # HEAD BINDING LOG-LINE...: the record the stand-in names
out=$TMP/out
hook() { # SCRIPT ARG...: run from the planted worktree, as the leg does
  local s=$1
  shift
  rc=0
  rm -f "$CALLS"
  (cd "$W" && STUB_RECORD=$REC "$s" "$@") >"$out" 2>&1 || rc=$?
}
has() { # LABEL FIXED-LINE
  if grep -qxF -- "$2" "$out"; then report 0 "$1"
  else report 1 "$1" "exit $rc; no line '$2' in: $(head -n 20 "$out" | tr '\n' '|')"
  fi
}
lacks() { # LABEL FIXED-TEXT
  if grep -qF -- "$2" "$out"; then report 1 "$1" "exit $rc; a line carries '$2': $(head -n 20 "$out" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
status() { # LABEL WANT
  if [ "$rc" = "$2" ]; then report 0 "$1 exits $2"
  else report 1 "$1 exits $2" "exited $rc: $(head -n 20 "$out" | tr '\n' '|')"
  fi
}
not_asked() { # LABEL
  if [ -e "$CALLS" ]; then report 1 "$1" "the runner was called: $(tr '\n' '|' <"$CALLS")"
  else report 0 "$1"
  fi
}
fixture() {
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted worktree could not be built"; return 1; }
}
# A copy of the hook with one line rewritten, beside the stand-in runner it asks.
hook_mutant() { # NAME FROM TO
  harness_line_mutant "$subject" "$W/tools/$1" "$2" "$3" && chmod +x "$W/tools/$1"
}

leg1() {
  fixture || return
  leg_file "$HEAD_SHA" &&
    plant "$HEAD_SHA" "$LEG" 'runner: batch: holds cuda' '(not part of the golden) backend: cuda' \
      'a line between' '(not part of the golden) seed 7: 16 distinct of 16' 'filler 1' 'filler 2' \
      'runner: PASSED' || { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh env OCANNL_BACKEND=cuda "$runner" run --expect-backend cuda build @x
  status "a cuda run leg's report" 0
  has "names the record" "leg-run-report: record $REC"
  has "its head, command and exit" \
    "leg-run-report: head $HEAD_SHA; command: build -j 4 @test/operations/runtest-probe; exit 0"
  has "counts the not-golden lines" 'leg-run-report: 2 line(s) of the log are (not part of the golden):'
  has "carries the backend line" '(not part of the golden) backend: cuda'
  has "and the other not-golden line" '(not part of the golden) seed 7: 16 distinct of 16'
  has "and the log's tail" 'runner: PASSED'
  local spelling
  for spelling in "./$runner" "$runner"; do
    hook ./tools/leg-run-report.sh "$spelling" run build @x
    status "the runner spelled $spelling, unpinned" 0
    has "still reports the backend line" '(not part of the golden) backend: cuda'
  done
  not_asked "the runner is only asked for its last record"
}
harness_leg_run '1: a run leg reports its record, the not-golden lines and the log tail' leg1

leg2() {
  fixture || return
  local why
  refused() { # LABEL REASON
    hook ./tools/leg-run-report.sh "$runner" run build @x
    status "$1" 1
    has "says why" "leg-run-report: the last record, $REC, $2: not this run's, nothing reported"
    lacks "prints none of its log" 'backend: cc'
    lacks "nor its tail" 'stale tail'
  }
  leg_file "$HEAD_SHA" && plant "$OTHER_SHA" "$LEG" '(not part of the golden) backend: cc' 'stale tail' ||
    { harness_abandon "cannot plant the record"; return; }
  refused "a record at another head" "ran at $OTHER_SHA, not at HEAD $HEAD_SHA"
  plant "$HEAD_SHA" - '(not part of the golden) backend: cc' 'stale tail' ||
    { harness_abandon "cannot plant the record"; return; }
  refused "a record no leg's main run made (a control run, a run outside a leg)" "was made by no leg's main run"
  plant "$HEAD_SHA" "$TMP/gone/record" '(not part of the golden) backend: cc' 'stale tail' ||
    { harness_abandon "cannot plant the record"; return; }
  refused "an earlier leg's record at the same head" "belongs to an earlier leg, whose run file $TMP/gone/record is gone"
  leg_file "$OTHER_SHA" && plant "$HEAD_SHA" "$LEG" '(not part of the golden) backend: cc' 'stale tail' ||
    { harness_abandon "cannot plant the record"; return; }
  refused "a record bound to a leg at another commit" "belongs to a leg whose run file $LEG names another commit"
  # Negative control: without the binding check, an earlier leg's record at this head is reported.
  plant "$HEAD_SHA" "$TMP/gone/record" '(not part of the golden) backend: cc' 'stale tail' ||
    { harness_abandon "cannot plant the record"; return; }
  hook_mutant leg-run-report-unbound.sh 'if [ -n "$unbound" ]; then' 'if false; then' ||
    { harness_abandon "cannot write the mutant without the binding check"; return; }
  hook ./tools/leg-run-report-unbound.sh "$runner" run build @x
  if [ "$rc" = 0 ] && grep -qxF '(not part of the golden) backend: cc' "$out"; then
    report 0 "the mutant without the binding check reports the earlier leg's record"
  else report 1 "the mutant without the binding check reports the earlier leg's record" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
  rm -f "$W/tools/leg-run-report-unbound.sh"
}
harness_leg_run '2: a record not bound to this leg at this HEAD is refused, none of its log printed' leg2

leg3() {
  fixture || return
  rc=0
  (cd "$W" && "./tools/leg-run-report.sh" "$runner" run build @x) >"$out" 2>&1 || rc=$?
  status "no record in the worktree" 1
  has "says so, with the runner's reason" 'leg-run-report: no run record in this worktree: no run in this worktree'
}
harness_leg_run '3: no record is refused' leg3

leg4() {
  fixture || return
  leg_file "$HEAD_SHA" && plant "$HEAD_SHA" "$LEG" '(not part of the golden) backend: cc' ||
    { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script
  status "a shipped script" 0
  has "reports nothing, naming the runner" \
    "leg-run-report: the runner is not $runner, so no record of this run is reported: env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script"
  lacks "prints no record's lines" 'backend: cc'
  not_asked "never asks the runner"
  local verb
  for verb in fresh prepush bisect repeat start; do
    hook ./tools/leg-run-report.sh "$runner" "$verb" build @x
    status "$runner $verb" 0
    has "reports nothing for $verb" "leg-run-report: $runner $verb binds no record to the leg: nothing reported"
    not_asked "never asks the runner for $verb's record"
  done
  hook ./tools/leg-run-report.sh env -u OCANNL_BACKEND "$runner" run build @x
  status "an env option before the runner" 0
  lacks "is not read as the runner (fail-closed)" 'backend: cc'
}
harness_leg_run '4: other runners and verbs report nothing and never ask the runner' leg4

leg5() {
  fixture || return
  local lines=() k
  for ((k = 1; k <= 150; k++)); do lines+=("(not part of the golden) probe $k"); done
  leg_file "$HEAD_SHA" && plant "$HEAD_SHA" "$LEG" "${lines[@]}" 'the closing line' ||
    { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh "$runner" run build @x
  status "150 not-golden lines" 0
  has "counts all of them" 'leg-run-report: 150 line(s) of the log are (not part of the golden):'
  has "prints the 140th" '(not part of the golden) probe 140'
  has "says the cut and where the rest is" "leg-run-report: ... 10 more, in $REC/log"
  has "still ends on the tail" 'the closing line'
  if [ "$(grep -c '' "$out")" -le 200 ]; then report 0 "the report fits the leg's 200 lines"
  else report 1 "the report fits the leg's 200 lines" "$(grep -c '' "$out") lines"
  fi
}
harness_leg_run '5: past 140 not-golden lines the cut is said' leg5

leg6() {
  local spec=$HERE/../.github/fleet-leg
  if [ "$(grep -c '^run-report ' "$spec")" = 1 ] && grep -qxF 'run-report tools/leg-run-report.sh' "$spec"; then
    report 0 ".github/fleet-leg names the hook once"
  else report 1 ".github/fleet-leg names the hook once" "$(grep -n 'run-report' "$spec" | tr '\n' '|')"
  fi
  if [ -f "$subject" ] && [ -x "$subject" ]; then report 0 "the hook is an executable file"
  else report 1 "the hook is an executable file" "$(ls -l "$subject" 2>&1)"
  fi
}
harness_leg_run '6: .github/fleet-leg names the hook, and it is executable' leg6

leg7() {
  fixture || return
  leg_file "$HEAD_SHA" &&
    plant "$HEAD_SHA" "$LEG" '(not part of the golden) backend: cc' 'the default root' &&
    plant_at "$PRIV/rec" "$HEAD_SHA" "$LEG" '(not part of the golden) backend: hip' 'the private root' ||
    { harness_abandon "cannot plant the records"; return; }
  hook ./tools/leg-run-report.sh env "OCANNL_TOOL_TEST_RUNS=$PRIV" OCANNL_BACKEND=hip "$runner" run build @x
  status "a run whose env names a private state root" 0
  has "reports the record under that root" "leg-run-report: record $PRIV/rec"
  has "with its backend line" '(not part of the golden) backend: hip'
  lacks "and not the default root's" 'backend: cc'
  hook_mutant leg-run-report-noenv.sh \
    '  while [ $# -gt 0 ] && [[ $1 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do assigns+=("$1"); shift; done' \
    '  while [ $# -gt 0 ] && [[ $1 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do shift; done' ||
    { harness_abandon "cannot write the mutant that drops the assignments"; return; }
  hook ./tools/leg-run-report-noenv.sh env "OCANNL_TOOL_TEST_RUNS=$PRIV" OCANNL_BACKEND=hip "$runner" run build @x
  if grep -qxF '(not part of the golden) backend: cc' "$out"; then
    report 0 "the mutant that drops the assignments reads the default root's record"
  else report 1 "the mutant that drops the assignments reads the default root's record" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
  rm -f "$W/tools/leg-run-report-noenv.sh"
}
harness_leg_run "7: the runner's env assignments reach the record query" leg7

finish
