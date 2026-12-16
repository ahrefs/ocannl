#!/usr/bin/env bash
# Controls for tools/leg-fail-lines.sh, the fleet leg's `fail-lines` hook (.github/fleet-leg),
# over a planted worktree: a git checkout holding a copy of the hook and tools/leg-hook-lib.sh
# beside a stand-in for the test runner, which logs every call it gets (argument count and each
# argument) and answers `paths run last`, given as three arguments, with a planted record (`head`
# and `log`). Leg 1: a failed `run`, foreground `prepush`, or `fresh` at HEAD prints the record's
# path and head first, then only the `FAIL:` and `: false` lines of its log (and exits 1 with only
# the header when none match), asking `paths run last` once, and succeeds when `paths run last`
# emits diagnostics on stderr alongside its stdout path. Leg 2: a record whose head is not HEAD
# (another SHA, or missing) prints ONLY its path and head line and nothing more, exiting 1; a
# mutant without the head check leaks the stale failing lines. Leg 3: no record is refused.
# Leg 4: other runners, other verbs, `env` options, and non-foreground `prepush` modes (`--list`,
# `--start`, missing `--since`, unknown options) report nothing and never call the runner even
# with a same-HEAD failure planted; a mutant without the prepush gate leaks that failure. Leg 5:
# leading `env NAME=VALUE...` reaches `paths run last`, and a mutant that drops it reads the
# default root. Leg 6: .github/fleet-leg names the fail-lines command once and the script is
# executable.
# affected-reads: tools/leg-fail-lines.sh tools/leg-hook-lib.sh .github/fleet-leg
# Usage: tools/test-leg-fail-lines.sh [--keep] [--only REGEX]
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
harness_require git
harness_scratch test-leg-fail-lines
HERE=$(cd "$(dirname "$0")" && pwd)
subject=$HERE/leg-fail-lines.sh
lib=$HERE/leg-hook-lib.sh
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES OCANNL_TOOL_TEST_RUNS
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

# The runner's path by its stem, so tools/affected-tests.sh does not take this harness for a
# reader of the real runner, which it never runs.
runner=tools/test-run
runner=$runner.sh
W=$TMP/wt REC=$TMP/record PRIV=$TMP/private-runs CALLS=$TMP/calls
mkdir -p "$W/tools" "$REC" "$PRIV"
cp "$subject" "$W/tools/leg-fail-lines.sh"
cp "$lib" "$W/tools/leg-hook-lib.sh"
cat >"$W/$runner" <<EOF
#!/usr/bin/env bash
{ printf 'call %d\n' "\$#"; printf 'arg %s\n' "\$@"; } >>"$CALLS"
[ "\$#" = 3 ] && [ "\$1" = paths ] && [ "\$2" = run ] && [ "\$3" = last ] || exit 9
if [ -n "\${STUB_STDERR:-}" ]; then printf '%s\n' "\$STUB_STDERR" >&2; fi
if [ -n "\${OCANNL_TOOL_TEST_RUNS:-}" ]; then printf '%s\n' "\$OCANNL_TOOL_TEST_RUNS/rec"; exit 0; fi
if [ -n "\${STUB_RECORD:-}" ]; then printf '%s\n' "\$STUB_RECORD"; exit 0; fi
echo 'no run in this worktree' >&2
exit 2
EOF
chmod +x "$W/$runner" "$W/tools/leg-fail-lines.sh"
fixture_ok=1
{ git -C "$W" init -q && git -C "$W" add -A && git -C "$W" commit -q -m fixture; } || fixture_ok=0
HEAD_SHA=$(git -C "$W" rev-parse HEAD 2>/dev/null) || fixture_ok=0
OTHER_SHA=0123456789abcdef0123456789abcdef01234567

plant_at() { # DIR HEAD LOG-LINE...: HEAD `-` omits the head file
  rm -rf "$1" && mkdir -p "$1" || return 1
  [ "$2" = - ] || printf '%s\n' "$2" >"$1/head"
  local d=$1
  shift 2
  printf '%s\n' "$@" >"$d/log"
}
plant() { plant_at "$REC" "$@"; }
out=$TMP/out
hook() { # SCRIPT ARG...
  local s=$1
  shift
  rc=0
  rm -f "$CALLS"
  (cd "$W" && STUB_RECORD=$REC "$s" "$@") >"$out" 2>&1 || rc=$?
}
exact_out() { # LABEL EXPECTED-LINE...
  local label=$1 want=$TMP/want
  shift
  printf '%s\n' "$@" >"$want"
  if cmp -s "$want" "$out"; then report 0 "$label"
  else report 1 "$label" "exit $rc; want $(tr '\n' '|' <"$want") got $(tr '\n' '|' <"$out")"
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
asked_once() { # LABEL
  printf 'call 3\narg paths\narg run\narg last\n' >"$TMP/one-call"
  if cmp -s "$TMP/one-call" "$CALLS"; then report 0 "$1"
  else report 1 "$1" "calls: $(tr '\n' '|' <"$CALLS" 2>/dev/null)"
  fi
}
fixture() {
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted worktree could not be built"; return 1; }
}
hook_mutant() { # NAME FROM TO
  harness_line_mutant "$subject" "$W/tools/$1" "$2" "$3" && chmod +x "$W/tools/$1"
}
lib_mutant_apply() { # FROM TO
  harness_line_mutant "$lib" "$W/tools/leg-hook-lib.sh" "$1" "$2"
}
lib_mutant_restore() { cp "$lib" "$W/tools/leg-hook-lib.sh"; }

leg1() {
  fixture || return
  plant "$HEAD_SHA" \
    'runner: starting' \
    'claim A: true' \
    'FAIL: cuda kernel mismatch' \
    'unrelated output' \
    '  claim B: false' \
    'runner: FAILED' || { harness_abandon "cannot plant the record"; return; }
  local spelling verb
  for spelling in "$runner" "./$runner"; do
    for verb in run fresh; do
      hook ./tools/leg-fail-lines.sh env OCANNL_BACKEND=cuda "$spelling" "$verb" build @x
      status "$spelling $verb at HEAD" 0
      exact_out "$spelling $verb prints record+head first then only FAIL: and : false lines" \
        "leg-fail-lines: record $REC; head $HEAD_SHA (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)" \
        'FAIL: cuda kernel mismatch' \
        '  claim B: false'
      asked_once "$spelling $verb asks runner once"
    done
    hook ./tools/leg-fail-lines.sh env OCANNL_BACKEND=cuda "$spelling" prepush --since origin/master --referenced-only build -j 4
    status "$spelling foreground prepush at HEAD" 0
    exact_out "$spelling foreground prepush prints record+head first then failing lines" \
      "leg-fail-lines: record $REC; head $HEAD_SHA (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)" \
      'FAIL: cuda kernel mismatch' \
      '  claim B: false'
    asked_once "$spelling foreground prepush asks runner once"
  done
  # A `--since` value literally named `--list` is a revision, not the `--list` flag.
  hook ./tools/leg-fail-lines.sh "$runner" prepush --since --list build -j 4
  status "prepush with --since value literally named --list" 0
  asked_once "queries runner when --list is the --since argument"
  # Diagnostics on stderr of a successful `paths run last` (e.g. SHELLOPTS=xtrace) must not
  # corrupt the captured record path.
  STUB_STDERR='+ xtrace diagnostic warning' \
    hook ./tools/leg-fail-lines.sh env OCANNL_BACKEND=cuda SHELLOPTS=xtrace "$runner" run build @x
  status "paths run last with stderr warning" 0
  exact_out "keeps exact stdout record path despite stderr diagnostics" \
    "leg-fail-lines: record $REC; head $HEAD_SHA (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)" \
    'FAIL: cuda kernel mismatch' \
    '  claim B: false'
  lib_mutant_apply \
    '  leg_record=$(cd "$root" && env ${leg_assigns[@]+"${leg_assigns[@]}"} "$runner_bin" paths run last 2>"$err_file") || rc=$?' \
    '  leg_record=$(cd "$root" && env ${leg_assigns[@]+"${leg_assigns[@]}"} "$runner_bin" paths run last 2>&1) || rc=$?' ||
    { harness_abandon "cannot write the stderr-merge mutant"; return; }
  STUB_STDERR='+ xtrace diagnostic warning' \
    hook ./tools/leg-fail-lines.sh env OCANNL_BACKEND=cuda SHELLOPTS=xtrace "$runner" run build @x
  lib_mutant_restore
  if [ "$rc" != 0 ]; then
    report 0 "the mutant merging stderr into stdout fails when paths run last warns on stderr"
  else report 1 "the mutant merging stderr into stdout fails when paths run last warns on stderr" "exit $rc: $(head -n 10 "$out" | tr '\n' '|')"
  fi
  # Log with no matching failing lines: prints only the header line and exits 1.
  plant "$HEAD_SHA" 'runner: starting' 'claim A: true' 'exit 2' ||
    { harness_abandon "cannot plant the clean log"; return; }
  hook ./tools/leg-fail-lines.sh "$runner" run build @x
  status "matching head with no failing lines" 1
  exact_out "prints only the record+head line when no failing lines match" \
    "leg-fail-lines: record $REC; head $HEAD_SHA (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)"
}
harness_leg_run '1: failed run/prepush/fresh at HEAD prints record+head first then FAIL: and : false lines' leg1

leg2() {
  fixture || return
  plant "$OTHER_SHA" 'FAIL: stale failure' '  stale claim: false' ||
    { harness_abandon "cannot plant the stale record"; return; }
  hook ./tools/leg-fail-lines.sh "$runner" run build @x
  status "record at another head" 1
  exact_out "prints ONLY record+head and nothing more when head != HEAD" \
    "leg-fail-lines: record $REC; head $OTHER_SHA (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)"
  plant - 'FAIL: unrecorded head failure' '  claim: false' ||
    { harness_abandon "cannot plant the headless record"; return; }
  hook ./tools/leg-fail-lines.sh "$runner" run build @x
  status "record with missing head" 1
  exact_out "prints ONLY record+unrecorded head and nothing more when head is missing" \
    "leg-fail-lines: record $REC; head unrecorded (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)"
  # Negative control (mutant): removing the head check leaks stale failing lines.
  plant "$OTHER_SHA" 'FAIL: stale failure' '  stale claim: false' ||
    { harness_abandon "cannot plant the stale record"; return; }
  hook_mutant leg-fail-lines-nohead.sh \
    'if [ "$rec_head" != "$head_now" ]; then' \
    'if false && [ "$rec_head" != "$head_now" ]; then' ||
    { harness_abandon "cannot write the nohead mutant"; return; }
  hook ./tools/leg-fail-lines-nohead.sh "$runner" run build @x
  if [ "$rc" = 0 ] && grep -qxF 'FAIL: stale failure' "$out"; then
    report 0 "the mutant without the head check leaks stale failing lines"
  else report 1 "the mutant without the head check leaks stale failing lines" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
  rm -f "$W/tools/leg-fail-lines-nohead.sh"
}
harness_leg_run '2: wrong or missing head prints only record+head and nothing more, with mutant' leg2

leg3() {
  fixture || return
  rc=0
  (cd "$W" && "./tools/leg-fail-lines.sh" "$runner" run build @x) >"$out" 2>&1 || rc=$?
  status "no record in the worktree" 1
  if grep -qxF 'leg-fail-lines: no run record in this worktree: no run in this worktree' "$out"; then
    report 0 "says no run record in this worktree"
  else report 1 "says no run record in this worktree" "$(tr '\n' '|' <"$out")"
  fi
}
harness_leg_run '3: no record is refused' leg3

leg4() {
  fixture || return
  plant "$HEAD_SHA" 'FAIL: should not print' '  stale claim: false' ||
    { harness_abandon "cannot plant the record"; return; }
  hook ./tools/leg-fail-lines.sh env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script
  status "a shipped script" 0
  not_asked "never calls the runner for a shipped script"
  if grep -qF 'should not print' "$out"; then report 1 "prints no failing lines" "$(cat "$out")"
  else report 0 "prints no failing lines"
  fi
  local verb
  for verb in bisect repeat start plan; do
    hook ./tools/leg-fail-lines.sh "$runner" "$verb" build @x
    status "$runner $verb" 0
    not_asked "never calls the runner for $verb"
  done
  hook ./tools/leg-fail-lines.sh env -u OCANNL_BACKEND "$runner" run build @x
  status "an env option before the runner" 0
  not_asked "never calls the runner for env -u"
  # Non-foreground prepush modes (`--list`, `--start`, missing `--since`, unknown options) cannot
  # supply a foreground record and must never query a previous same-HEAD failure.
  check_prepush_excluded() { # LABEL ARG...
    local label=$1
    shift
    hook ./tools/leg-fail-lines.sh "$runner" prepush "$@"
    status "$label" 0
    not_asked "$label never calls the runner"
    if grep -qF 'should not print' "$out"; then report 1 "$label prints no stale failing lines" "$(cat "$out")"
    else report 0 "$label prints no stale failing lines"
    fi
  }
  check_prepush_excluded "prepush --list" --since origin/master --list
  check_prepush_excluded "prepush --list=1" --since origin/master --list=1
  check_prepush_excluded "prepush --start" --since origin/master --start build -j 4
  check_prepush_excluded "prepush --start=1" --since origin/master --start=1 build -j 4
  check_prepush_excluded "prepush without --since" build -j 4
  check_prepush_excluded "prepush with refused --targets-file" --since origin/master --targets-file /tmp/list
  # Negative control (mutant): removing the prepush foreground gate leaks the same-HEAD failure.
  hook_mutant leg-fail-lines-noprepush.sh \
    '    if ! prepush_is_foreground ${leg_rest[@]+"${leg_rest[@]}"}; then' \
    '    if false && ! prepush_is_foreground ${leg_rest[@]+"${leg_rest[@]}"}; then' ||
    { harness_abandon "cannot write the noprepush mutant"; return; }
  hook ./tools/leg-fail-lines-noprepush.sh "$runner" prepush --since origin/master --list
  if [ "$rc" = 0 ] && grep -qxF 'FAIL: should not print' "$out"; then
    report 0 "the mutant without the prepush gate leaks stale same-HEAD failures on prepush --list"
  else report 1 "the mutant without the prepush gate leaks stale same-HEAD failures on prepush --list" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
  rm -f "$W/tools/leg-fail-lines-noprepush.sh"
}
harness_leg_run '4: other runners, verbs, env options and non-foreground prepush report nothing and never call the runner' leg4

leg5() {
  fixture || return
  plant "$HEAD_SHA" 'FAIL: default root' &&
    plant_at "$PRIV/rec" "$HEAD_SHA" 'FAIL: private root' ||
    { harness_abandon "cannot plant the records"; return; }
  hook ./tools/leg-fail-lines.sh env "OCANNL_TOOL_TEST_RUNS=$PRIV" OCANNL_BACKEND=hip "$runner" run build @x
  status "private OCANNL_TOOL_TEST_RUNS" 0
  exact_out "reads the private root's failing line" \
    "leg-fail-lines: record $PRIV/rec; head $HEAD_SHA (unbound: fail-lines receives no FLEET_LEG_RUN_RECORD)" \
    'FAIL: private root'
  lib_mutant_apply \
    '      leg_assigns+=("$1")' \
    '      :' ||
    { harness_abandon "cannot write the noenv mutant"; return; }
  hook ./tools/leg-fail-lines.sh env "OCANNL_TOOL_TEST_RUNS=$PRIV" OCANNL_BACKEND=hip "$runner" run build @x
  lib_mutant_restore
  if grep -qxF 'FAIL: default root' "$out"; then
    report 0 "the mutant that drops env assignments reads the default root's record"
  else report 1 "the mutant that drops env assignments reads the default root's record" "exit $rc: $(tr '\n' '|' <"$out")"
  fi
}
harness_leg_run "5: the runner's env assignments reach the record query" leg5

leg6() {
  local spec=$HERE/../.github/fleet-leg
  if [ "$(grep -c '^fail-lines ' "$spec")" = 1 ] && grep -qxF 'fail-lines tools/leg-fail-lines.sh "$@"' "$spec"; then
    report 0 ".github/fleet-leg names the fail-lines command once"
  else report 1 ".github/fleet-leg names the fail-lines command once" "$(grep -n 'fail-lines' "$spec" | tr '\n' '|')"
  fi
  if [ -f "$subject" ] && [ -x "$subject" ]; then report 0 "the fail-lines hook is an executable file"
  else report 1 "the fail-lines hook is an executable file" "$(ls -l "$subject" 2>&1)"
  fi
}
harness_leg_run '6: .github/fleet-leg names the fail-lines hook, and it is executable' leg6

finish
