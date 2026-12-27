#!/usr/bin/env bash
# Controls for tools/leg-run-report.sh, the fleet leg's `run-report` hook (.github/fleet-leg), over
# planted worktrees: git checkouts holding copies of the hook and tools/leg-hook-lib.sh beside a
# stand-in for the test runner, which logs every call it gets (its argument count and each
# argument), then answers `paths run last`, given as three arguments, with a planted record (head,
# cmd, exit, log and the leg binding `fleet-leg-run-record`) -- the one under
# `$OCANNL_TOOL_TEST_RUNS` when that is set. Leg 1: a bound `run` leg's report carries the record,
# its head, command and exit, exactly its log's `(not part of the golden)` lines, which lie
# outside the tail, and the log's tail, for each spelling of the runner, asking the runner
# `paths run last` once, and succeeds when `paths run last` emits diagnostics on stderr alongside
# its stdout path. Leg 2: unset or empty `FLEET_LEG_RUN_RECORD` withholds the log without calling
# the runner; a record at another head, one no leg made, and a killed earlier leg's record at the
# same SHA are each refused, none of their log printed; two same-SHA legs in separate worktrees
# each get their own record; a bound record whose run file is gone from disk is still reported;
# mutants without the identity check, the unbound gate, or the empty-identity gate fail their
# controls. Leg 3: no record is refused. Leg 4: any other runner, or a runner verb that binds no
# record, reports nothing and never calls the runner. Leg 5: past 140 such lines the cut is said,
# the 141st withheld. Leg 6: .github/fleet-leg names the hook, and the hook is executable. Leg 7:
# a state root the runner's `env` names is where the record is read, and a mutant that drops the
# assignment reads the default root's record. Leg 8: a foreground `prepush` reports its bound
# record (even with its run file gone), and a `prepush --list`, which makes none, reports nothing
# of the earlier leg's record it finds.
# affected-reads: tools/leg-run-report.sh tools/leg-hook-lib.sh .github/fleet-leg
# Usage: tools/test-leg-run-report.sh [--keep] [--only REGEX]
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
harness_require git
harness_scratch test-leg-run-report
HERE=$(cd "$(dirname "$0")" && pwd)
subject=$HERE/leg-run-report.sh
lib=$HERE/leg-hook-lib.sh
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
W=$TMP/wt W2=$TMP/wt2 REC=$TMP/record REC2=$TMP/record2 PRIV=$TMP/private-runs CALLS=$TMP/calls
LEGS=$TMP/legtmp
LEG=$LEGS/fleet-leg-run.current/record
LEG2=$LEGS/fleet-leg-run.peer/record
OLD=$LEGS/fleet-leg-run.killed/record
mkdir -p "$W/tools" "$REC" "$REC2" "$PRIV" "$LEGS/fleet-leg-run.current" "$LEGS/fleet-leg-run.peer" "$LEGS/fleet-leg-run.killed"
cp "$subject" "$W/tools/leg-run-report.sh"
cp "$lib" "$W/tools/leg-hook-lib.sh"
cat >"$W/$runner" <<EOF
#!/usr/bin/env bash
# Each call logged as its argument count, then one argument per line, before any dispatch.
{ printf 'call %d\n' "\$#"; printf 'arg %s\n' "\$@"; } >>"$CALLS"
[ "\$#" = 3 ] && [ "\$1" = paths ] && [ "\$2" = run ] && [ "\$3" = last ] || exit 9
if [ -n "\${STUB_STDERR:-}" ]; then printf '%s\n' "\$STUB_STDERR" >&2; fi
if [ -n "\${OCANNL_TOOL_TEST_RUNS:-}" ]; then printf '%s\n' "\$OCANNL_TOOL_TEST_RUNS/rec"; exit 0; fi
if [ -n "\${STUB_RECORD:-}" ]; then printf '%s\n' "\$STUB_RECORD"; exit 0; fi
echo 'no run in this worktree' >&2
exit 2
EOF
chmod +x "$W/$runner" "$W/tools/leg-run-report.sh"
fixture_ok=1
{ git -C "$W" init -q && git -C "$W" add -A && git -C "$W" commit -q -m fixture; } || fixture_ok=0
HEAD_SHA=$(git -C "$W" rev-parse HEAD 2>/dev/null) || fixture_ok=0
# A second worktree at the exact same commit, for the two-legs-one-SHA control.
{ [ "$fixture_ok" = 1 ] && git -C "$W" worktree add -q --detach "$W2" "$HEAD_SHA" &&
  chmod +x "$W2/$runner" "$W2/tools/leg-run-report.sh"; } || fixture_ok=0
OTHER_SHA=0123456789abcdef0123456789abcdef01234567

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
hook_in() { # WORKTREE RECORD IDENTITY SCRIPT ARG...: run from WORKTREE with FLEET_LEG_RUN_RECORD=IDENTITY (unset if `-`)
  local wt=$1 rec=$2 id=$3 s=$4
  shift 4
  rc=0
  rm -f "$CALLS"
  if [ "$id" = - ]; then
    (cd "$wt" && unset FLEET_LEG_RUN_RECORD && STUB_RECORD=$rec "$s" "$@") >"$out" 2>&1 || rc=$?
  else
    (cd "$wt" && FLEET_LEG_RUN_RECORD=$id STUB_RECORD=$rec "$s" "$@") >"$out" 2>&1 || rc=$?
  fi
}
hook() { hook_in "$W" "$REC" "$LEG" "$@"; } # SCRIPT ARG...: run in $W with default record and identity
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
asked_once() { # LABEL: the runner got exactly one call, `paths run last` as three arguments
  printf 'call 3\narg paths\narg run\narg last\n' >"$TMP/one-call"
  if cmp -s "$TMP/one-call" "$CALLS"; then report 0 "$1"
  else report 1 "$1" "calls: $(tr '\n' '|' <"$CALLS" 2>/dev/null)"
  fi
}
filtered() { # LABEL EXPECTED-LINE...: the not-golden section of the report is exactly these lines
  local want=$TMP/want got=$TMP/got
  printf '%s\n' "${@:2}" >"$want"
  awk '/^leg-run-report: the log.s last / { on = 0 } on { print }
    /^leg-run-report: [0-9]+ line\(s\) of the log are \(not part of the golden\):$/ { on = 1 }' "$out" >"$got"
  if cmp -s "$want" "$got"; then report 0 "$1"
  else report 1 "$1" "want $(tr '\n' '|' <"$want") got $(tr '\n' '|' <"$got")"
  fi
}
fillers() { # N: N plain log lines
  local k
  for ((k = 1; k <= $1; k++)); do printf 'filler-%d\n' "$k"; done
}
fixture() {
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted worktree could not be built"; return 1; }
}
# A copy of the hook with one line rewritten, beside the stand-in runner it asks.
hook_mutant() { # NAME FROM TO
  harness_line_mutant "$subject" "$W/tools/$1" "$2" "$3" && chmod +x "$W/tools/$1"
}
# Mutate the shared library inside the scratch worktree $W, then restore from $lib.
lib_mutant_apply() { # FROM TO
  harness_line_mutant "$lib" "$W/tools/leg-hook-lib.sh" "$1" "$2"
}
lib_mutant_restore() { cp "$lib" "$W/tools/leg-hook-lib.sh"; }

leg1() {
  fixture || return
  # The evidence lies before 45 plain lines, so the log's 40-line tail cannot carry it.
  # shellcheck disable=SC2046 # fillers prints one word per line
  plant "$HEAD_SHA" "$LEG" 'runner: batch: holds cuda' '(not part of the golden) backend: cuda' \
    'a line between' '(not part of the golden) seed 7: 16 distinct of 16' $(fillers 45) \
    'runner: PASSED' || { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh env OCANNL_BACKEND=cuda "$runner" run --expect-backend cuda build @x
  status "a cuda run leg's report" 0
  has "names the record" "leg-run-report: record $REC"
  has "its head, command and exit" \
    "leg-run-report: head $HEAD_SHA; command: build -j 4 @test/operations/runtest-probe; exit 0"
  has "counts the not-golden lines" 'leg-run-report: 2 line(s) of the log are (not part of the golden):'
  filtered "its not-golden section is exactly the log's two tagged lines, in order" \
    '(not part of the golden) backend: cuda' '(not part of the golden) seed 7: 16 distinct of 16'
  has "the tail starts 40 lines from the end" 'filler-7'
  lacks "and no earlier" 'filler-6'
  has "and ends on the log's last line" 'runner: PASSED'
  asked_once "the runner is asked once, for its last record"
  local spelling
  for spelling in "./$runner" "$runner"; do
    hook ./tools/leg-run-report.sh "$spelling" run build @x
    status "the runner spelled $spelling, unpinned" 0
    filtered "still reports the tagged lines" \
      '(not part of the golden) backend: cuda' '(not part of the golden) seed 7: 16 distinct of 16'
  done
  # Diagnostics on stderr of a successful `paths run last` (e.g. SHELLOPTS=xtrace) must not
  # corrupt the captured record path.
  STUB_STDERR='+ xtrace diagnostic warning' \
    hook ./tools/leg-run-report.sh env OCANNL_BACKEND=cuda SHELLOPTS=xtrace "$runner" run build @x
  status "paths run last with stderr warning" 0
  has "keeps the exact stdout record path" "leg-run-report: record $REC"
  filtered "still reports the tagged lines despite stderr diagnostics" \
    '(not part of the golden) backend: cuda' '(not part of the golden) seed 7: 16 distinct of 16'
  lib_mutant_apply \
    '  leg_record=$(cd "$root" && env ${leg_assigns[@]+"${leg_assigns[@]}"} "$runner_bin" paths run last 2>"$err_file") || rc=$?' \
    '  leg_record=$(cd "$root" && env ${leg_assigns[@]+"${leg_assigns[@]}"} "$runner_bin" paths run last 2>&1) || rc=$?' ||
    { harness_abandon "cannot write the stderr-merge mutant"; return; }
  STUB_STDERR='+ xtrace diagnostic warning' \
    hook ./tools/leg-run-report.sh env OCANNL_BACKEND=cuda SHELLOPTS=xtrace "$runner" run build @x
  lib_mutant_restore
  if [ "$rc" != 0 ]; then
    report 0 "the mutant merging stderr into stdout fails when paths run last warns on stderr"
  else report 1 "the mutant merging stderr into stdout fails when paths run last warns on stderr" "exit $rc: $(head -n 10 "$out" | tr '\n' '|')"
  fi
}
harness_leg_run '1: a run leg reports its record, the not-golden lines and the log tail' leg1

leg2() {
  fixture || return
  refused() { # LABEL REASON
    hook ./tools/leg-run-report.sh "$runner" run build @x
    status "$1" 1
    has "says why" "leg-run-report: the last record, $REC, $2: not this run's, nothing reported"
    lacks "prints none of its log" 'backend: cc'
    lacks "nor its tail" 'stale tail'
  }
  stale() { plant "$HEAD_SHA" "$1" '(not part of the golden) backend: cc' 'stale tail'; }
  # 1. Unset or empty FLEET_LEG_RUN_RECORD (control run, caller older than ludics#1768, outside a leg).
  stale "$LEG" || { harness_abandon "cannot plant the record"; return; }
  hook_in "$W" "$REC" - ./tools/leg-run-report.sh "$runner" run build @x
  status "unset FLEET_LEG_RUN_RECORD" 1
  has "says why when unset" \
    'leg-run-report: FLEET_LEG_RUN_RECORD is unset or empty (a control run, an older caller, or outside a leg): cannot bind a record to this leg, nothing reported'
  lacks "unset prints none of the log" 'backend: cc'
  not_asked "unset never calls the runner"
  hook_in "$W" "$REC" "" ./tools/leg-run-report.sh "$runner" run build @x
  status "empty FLEET_LEG_RUN_RECORD" 1
  has "says why when empty" \
    'leg-run-report: FLEET_LEG_RUN_RECORD is unset or empty (a control run, an older caller, or outside a leg): cannot bind a record to this leg, nothing reported'
  lacks "empty prints none of the log" 'backend: cc'
  not_asked "empty never calls the runner"
  # 2. Record at another head, or made by no leg's main run.
  plant "$OTHER_SHA" "$LEG" '(not part of the golden) backend: cc' 'stale tail' ||
    { harness_abandon "cannot plant the record"; return; }
  refused "a record at another head" "ran at $OTHER_SHA, not at HEAD $HEAD_SHA"
  stale - || { harness_abandon "cannot plant the record"; return; }
  refused "a record no leg's main run made (a control run, a run outside a leg)" "was made by no leg's main run"
  # 3. A killed earlier leg's record at the same SHA is refused even when its run file survives
  #    on disk and has a newer mtime than the current leg's file (a clock step).
  printf 'request=cur\nobserved_sha=%s\n' "$HEAD_SHA" >"$LEG" && touch -t 202601010000 "$LEG" &&
    printf 'request=old\nobserved_sha=%s\n' "$HEAD_SHA" >"$OLD" &&
    stale "$OLD" || { harness_abandon "cannot plant the killed leg"; return; }
  refused "a killed earlier leg's record at the same SHA" "belongs to another leg ($OLD, not $LEG)"
  # 4. Two same-SHA legs in separate worktrees each get their own record, even when the peer's
  #    run file is newer on disk.
  printf 'request=peer\nobserved_sha=%s\n' "$HEAD_SHA" >"$LEG2" &&
    plant_at "$REC" "$HEAD_SHA" "$LEG" '(not part of the golden) backend: cuda' 'wt1 tail' &&
    plant_at "$REC2" "$HEAD_SHA" "$LEG2" '(not part of the golden) backend: hip' 'wt2 tail' ||
    { harness_abandon "cannot plant the two worktrees' records"; return; }
  hook_in "$W" "$REC" "$LEG" ./tools/leg-run-report.sh "$runner" run build @x
  status "worktree 1 at the shared SHA" 0
  filtered "worktree 1 gets its own record" '(not part of the golden) backend: cuda'
  lacks "worktree 1 does not get worktree 2's log" 'backend: hip'
  hook_in "$W2" "$REC2" "$LEG2" ./tools/leg-run-report.sh "$runner" run build @x
  status "worktree 2 at the shared SHA" 0
  filtered "worktree 2 gets its own record" '(not part of the golden) backend: hip'
  lacks "worktree 2 does not get worktree 1's log" 'backend: cuda'
  hook_in "$W" "$REC" "$LEG2" ./tools/leg-run-report.sh "$runner" run build @x
  status "worktree 1 with worktree 2's identity" 1
  lacks "refuses the mismatched identity" 'backend: cuda'
  # 5. A bound record whose run file is gone (removed by owed-record) is still reported.
  local gone=$TMP/removed-by-owed/record
  rm -rf "$TMP/removed-by-owed"
  plant "$HEAD_SHA" "$gone" '(not part of the golden) backend: metal' 'gone-file tail' ||
    { harness_abandon "cannot plant the gone-file record"; return; }
  hook_in "$W" "$REC" "$gone" ./tools/leg-run-report.sh "$runner" run build @x
  status "a bound record whose run file is gone" 0
  filtered "still reports its tagged line" '(not part of the golden) backend: metal'
  has "and its tail" 'gone-file tail'
  # 6. Negative controls (mutants): each removed check fails its control.
  local m from
  for m in identity unbound; do
    case $m in
      identity) stale "$OLD"; from='elif ! cmp -s "$record/fleet-leg-run-record" <(printf '\''%s\n'\'' "$leg_identity"); then' ;;
      unbound) stale "$OLD"; from='if [ -n "$unbound" ]; then' ;;
    esac
    hook_mutant "leg-run-report-$m.sh" "$from" \
      "$(printf '%s' "$from" | sed 's/^elif ! /elif false \&\& ! /; s/^if \[/if false \&\& [/')" ||
      { harness_abandon "cannot write the $m mutant"; return; }
    hook "./tools/leg-run-report-$m.sh" "$runner" run build @x
    if [ "$rc" = 0 ] && grep -qxF '(not part of the golden) backend: cc' "$out"; then
      report 0 "the mutant without the $m check reports the killed earlier leg's record"
    else report 1 "the mutant without the $m check reports the killed earlier leg's record" "exit $rc: $(tr '\n' '|' <"$out")"
    fi
    rm -f "$W/tools/leg-run-report-$m.sh"
  done
  hook_mutant leg-run-report-nounset.sh \
    'if [ -z "$leg_identity" ]; then' \
    'if false && [ -z "$leg_identity" ]; then' ||
    { harness_abandon "cannot write the nounset mutant"; return; }
  stale "$LEG" || { harness_abandon "cannot plant the record"; return; }
  hook_in "$W" "$REC" - ./tools/leg-run-report-nounset.sh "$runner" run build @x
  if [ -e "$CALLS" ] && ! grep -qF 'FLEET_LEG_RUN_RECORD is unset or empty' "$out"; then
    report 0 "the mutant without the empty-identity gate calls the runner on unset FLEET_LEG_RUN_RECORD"
  else report 1 "the mutant without the empty-identity gate calls the runner on unset FLEET_LEG_RUN_RECORD" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
  rm -f "$W/tools/leg-run-report-nounset.sh"
}
harness_leg_run '2: identity binding refuses stale/killed/unset legs and keeps peer and gone-file legs' leg2

leg3() {
  fixture || return
  rc=0
  (cd "$W" && FLEET_LEG_RUN_RECORD=$LEG "./tools/leg-run-report.sh" "$runner" run build @x) >"$out" 2>&1 || rc=$?
  status "no record in the worktree" 1
  has "says so, with the runner's reason" 'leg-run-report: no run record in this worktree: no run in this worktree'
}
harness_leg_run '3: no record is refused' leg3

leg4() {
  fixture || return
  plant "$HEAD_SHA" "$LEG" '(not part of the golden) backend: cc' ||
    { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script
  status "a shipped script" 0
  has "reports nothing, naming the runner" \
    "leg-run-report: the runner is not $runner, so no record of this run is reported: env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script"
  lacks "prints no record's lines" 'backend: cc'
  not_asked "never calls the runner"
  local verb
  for verb in bisect repeat start plan; do
    hook ./tools/leg-run-report.sh "$runner" "$verb" build @x
    status "$runner $verb" 0
    has "reports nothing for $verb" \
      "leg-run-report: only a run, fresh or prepush main run leaves one record bound to the leg, not $runner $verb: nothing reported"
    not_asked "never calls the runner for $verb"
  done
  hook ./tools/leg-run-report.sh env -u OCANNL_BACKEND "$runner" run build @x
  status "an env option before the runner" 0
  lacks "is not read as the runner (fail-closed)" 'backend: cc'
  not_asked "and never calls the runner"
}
harness_leg_run '4: other runners and verbs report nothing and never call the runner' leg4

leg5() {
  fixture || return
  local lines=() k
  for ((k = 1; k <= 150; k++)); do lines+=("(not part of the golden) probe $k"); done
  # shellcheck disable=SC2046 # fillers prints one word per line
  plant "$HEAD_SHA" "$LEG" "${lines[@]}" $(fillers 45) 'the closing line' ||
    { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh "$runner" run build @x
  status "150 not-golden lines" 0
  has "counts all of them" 'leg-run-report: 150 line(s) of the log are (not part of the golden):'
  filtered "its not-golden section is probes 1 to 140, in order, then the cut" \
    "${lines[@]:0:140}" "leg-run-report: ... 10 more, in $REC/log"
  lacks "withholds the 141st" '(not part of the golden) probe 141'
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
  plant "$HEAD_SHA" "$LEG" '(not part of the golden) backend: cc' 'the default root' &&
    plant_at "$PRIV/rec" "$HEAD_SHA" "$LEG" '(not part of the golden) backend: hip' 'the private root' ||
    { harness_abandon "cannot plant the records"; return; }
  hook ./tools/leg-run-report.sh env "OCANNL_TOOL_TEST_RUNS=$PRIV" OCANNL_BACKEND=hip "$runner" run build @x
  status "a run whose env names a private state root" 0
  has "reports the record under that root" "leg-run-report: record $PRIV/rec"
  has "with its backend line" '(not part of the golden) backend: hip'
  lacks "and not the default root's" 'backend: cc'
  lib_mutant_apply \
    '      leg_assigns+=("$1")' \
    '      :' ||
    { harness_abandon "cannot write the mutant that drops the assignments"; return; }
  hook ./tools/leg-run-report.sh env "OCANNL_TOOL_TEST_RUNS=$PRIV" OCANNL_BACKEND=hip "$runner" run build @x
  lib_mutant_restore
  if grep -qxF '(not part of the golden) backend: cc' "$out"; then
    report 0 "the mutant that drops the assignments reads the default root's record"
  else report 1 "the mutant that drops the assignments reads the default root's record" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
}
harness_leg_run "7: the runner's env assignments reach the record query" leg7

leg8() {
  fixture || return
  local gone=$TMP/prepush-gone/record
  rm -rf "$TMP/prepush-gone"
  plant "$HEAD_SHA" "$gone" '(not part of the golden) backend: cc' 'prepush tail' ||
    { harness_abandon "cannot plant the record"; return; }
  hook_in "$W" "$REC" "$gone" ./tools/leg-run-report.sh "$runner" prepush --since origin/master build -j 4
  status "a foreground prepush leg (run file already removed)" 0
  filtered "reports its bound record's tagged line" '(not part of the golden) backend: cc'
  asked_once "asking the runner once, for its last record"
  # `prepush --list` makes no record: the last one is an earlier leg's at the same SHA.
  plant "$HEAD_SHA" "$OLD" '(not part of the golden) backend: hip' 'earlier tail' ||
    { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-run-report.sh "$runner" prepush --since origin/master --list
  status "a prepush --list leg, which makes no record" 1
  has "says it belongs to another leg" \
    "leg-run-report: the last record, $REC, belongs to another leg ($OLD, not $LEG): not this run's, nothing reported"
  lacks "reports nothing of the earlier leg's record" 'backend: hip'
  lacks "nor its tail" 'earlier tail'
}
harness_leg_run '8: a foreground prepush reports its bound record; prepush --list reports none' leg8

finish
