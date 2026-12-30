#!/usr/bin/env bash
# Controls for tools/leg-slot-plan.sh, the fleet leg's `slot-plan` hook (.github/fleet-leg), over
# a planted worktree: a git checkout holding a copy of the hook and tools/leg-hook-lib.sh beside
# a stand-in for the test runner, which logs every call it gets (argument count and each argument)
# and answers `plan ...` according to test fixtures. Leg 1: `tools/test-run.sh run` (both
# spellings, with or without args) prints `cpu` last when `plan` exits 0 with `slot: --cpu`,
# forwards the exact arguments with boundaries preserved, and leaves the worktree clean. Leg 2:
# `slot: --gpu`, `slot: none`, missing/duplicate `slot:` lines, and nonzero `plan` exits all print
# `gpu` last; mutants without the `slot: --cpu` check or without the `plan_rc` check fail their
# controls. Leg 3: other runners, other verbs (including `prepush`, `start`, `bisect`,
# `repeat`), and `env` options print `gpu` last and never call the runner. Leg 4: leading
# `env NAME=VALUE...` assignments reach `plan`, and a mutant that drops them fails. Leg 5:
# .github/fleet-leg names the hook once and it is executable. Leg 6: `fresh` translates its
# per-test operands, accepts a CPU plan only without refusals or disabled aliases, and skips
# the planner for unsupported input. Mutants show the refusal and operand checks matter.
# Leg 7: the `merge-check cc-full` line, read from .github/fleet-leg and run as the fleet runs it
# over copies of the two scripts it calls, accepts, refuses and declines to judge by exit status.
# affected-reads: tools/leg-slot-plan.sh tools/leg-hook-lib.sh tools/owed-run.sh .github/fleet-leg
# Usage: tools/test-leg-plan.sh [--keep] [--only REGEX]
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
harness_require git
harness_scratch test-leg-plan
HERE=$(cd "$(dirname "$0")" && pwd)
subject=$HERE/leg-slot-plan.sh
lib=$HERE/leg-hook-lib.sh
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES OCANNL_TOOL_TEST_RUNS OCANNL_BACKEND
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

# The runner's path by its stem, so tools/affected-tests.sh does not take this harness for a
# reader of the real runner, which it never runs.
runner=tools/test-run
runner=$runner.sh
W=$TMP/wt CALLS=$TMP/calls
mkdir -p "$W/tools"
cp "$subject" "$W/tools/leg-slot-plan.sh"
cp "$lib" "$W/tools/leg-hook-lib.sh"
cat >"$W/$runner" <<EOF
#!/usr/bin/env bash
{ printf 'call %d\n' "\$#"; printf 'arg %s\n' "\$@"; } >>"$CALLS"
[ "\${1:-}" = plan ] || exit 9
if [ -n "\${STUB_PLAN_STDERR:-}" ]; then printf '%s\n' "\$STUB_PLAN_STDERR" >&2; fi
if [ -n "\${STUB_PLAN_OUT:-}" ]; then
  printf '%s\n' "\$STUB_PLAN_OUT"
elif [ "\${OCANNL_BACKEND:-}" = cc ]; then
  printf 'command: dune build @x\nbackends: cc\nslot: --cpu\n  requesting --cpu\n'
else
  printf 'command: dune build @x\nbackends: cuda\nslot: --gpu\n  requesting --gpu\n'
fi
exit "\${STUB_PLAN_RC:-0}"
EOF
chmod +x "$W/$runner" "$W/tools/leg-slot-plan.sh"
fixture_ok=1
{ git -C "$W" init -q && git -C "$W" add -A && git -C "$W" commit -q -m fixture; } || fixture_ok=0

out=$TMP/out err=$TMP/err
hook() { # SCRIPT ARG...: run from the planted worktree, as the leg does
  local s=$1
  shift
  rc=0
  rm -f "$CALLS"
  (cd "$W" && "$s" "$@") >"$out" 2>"$err" || rc=$?
}
last_line() { sed '/^[[:space:]]*$/d' "$out" | tail -n 1; }
want_kind() { # LABEL EXPECTED_KIND
  local got
  got=$(last_line)
  if [ "$rc" = 0 ] && [ "$got" = "$2" ]; then report 0 "$1 -> $2"
  else report 1 "$1 -> $2" "exit $rc, last='$got', out=$(head -n 10 "$out" | tr '\n' '|')"
  fi
}
not_asked() { # LABEL
  if [ -e "$CALLS" ]; then report 1 "$1" "the runner was called: $(tr '\n' '|' <"$CALLS")"
  else report 0 "$1"
  fi
}
asked_args() { # LABEL ARG...
  local label=$1
  shift
  { printf 'call %d\n' "$#"; printf 'arg %s\n' "$@"; } >"$TMP/want-calls"
  if cmp -s "$TMP/want-calls" "$CALLS"; then report 0 "$label"
  else report 1 "$label" "want $(tr '\n' '|' <"$TMP/want-calls") got $(tr '\n' '|' <"$CALLS" 2>/dev/null)"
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
  local spelling
  for spelling in "$runner" "./$runner"; do
    hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$spelling" run --expect-backend cc --targets-file /tmp/list build -j 4
    want_kind "$spelling run with slot: --cpu" cpu
    asked_args "$spelling forwards plan and exact args" \
      plan --expect-backend cc --targets-file /tmp/list build -j 4
  done
  # Zero trailing arguments after `run` (defaults to runtest, Bash 3.2 set -u safe).
  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" run
  want_kind "run with no trailing args" cpu
  asked_args "forwards bare plan" plan
  # Worktree remains clean after the plan.
  local dirt
  dirt=$(git -C "$W" status --porcelain --untracked-files=all --ignore-submodules=none)
  if [ -z "$dirt" ]; then report 0 "worktree remains clean after slot-plan"
  else report 1 "worktree remains clean after slot-plan" "dirty: $dirt"
  fi
}
harness_leg_run '1: a cpu plan prints cpu last, preserves argument boundaries and leaves worktree clean' leg1

leg2() {
  fixture || return
  STUB_PLAN_OUT=$'command: dune build @x\nslot: --gpu\n' hook ./tools/leg-slot-plan.sh "$runner" run build @x
  want_kind "slot: --gpu plan" gpu
  STUB_PLAN_OUT=$'command: dune build @x\nslot: none (not a fleet box)\n' hook ./tools/leg-slot-plan.sh "$runner" run build @x
  want_kind "slot: none plan" gpu
  STUB_PLAN_OUT=$'command: dune build @x\n' hook ./tools/leg-slot-plan.sh "$runner" run build @x
  want_kind "plan with no slot line" gpu
  STUB_PLAN_OUT=$'command: dune build @x\nslot: --cpu\nslot: --gpu\n' hook ./tools/leg-slot-plan.sh "$runner" run build @x
  want_kind "plan with duplicate slot lines" gpu
  # Stderr containing `slot: --cpu` must not be read as a cpu plan.
  STUB_PLAN_STDERR='slot: --cpu' STUB_PLAN_OUT=$'command: dune build @x\nslot: --gpu\n' \
    hook ./tools/leg-slot-plan.sh "$runner" run build @x
  want_kind "slot: --cpu on stderr only" gpu
  # Nonzero exit from plan falls back to gpu even if stdout carried `slot: --cpu`.
  STUB_PLAN_RC=2 STUB_PLAN_OUT=$'slot: --cpu\n' hook ./tools/leg-slot-plan.sh "$runner" run build @x
  want_kind "failing plan (exit 2) with slot: --cpu on stdout" gpu
  # Negative controls (mutants).
  hook_mutant leg-slot-plan-norc.sh \
    'if [ "$plan_rc" -ne 0 ]; then' \
    'if false && [ "$plan_rc" -ne 0 ]; then' ||
    { harness_abandon "cannot write the norc mutant"; return; }
  STUB_PLAN_RC=2 STUB_PLAN_OUT=$'slot: --cpu\n' hook ./tools/leg-slot-plan-norc.sh "$runner" run build @x
  if [ "$(last_line)" = cpu ]; then
    report 0 "the mutant without the plan_rc check prints cpu on a failed plan"
  else report 1 "the mutant without the plan_rc check prints cpu on a failed plan" "exit $rc, last='$(last_line)'"
  fi
  rm -f "$W/tools/leg-slot-plan-norc.sh"
  hook_mutant leg-slot-plan-nocpu.sh \
    'if [ "$slot_lines" = '\''slot: --cpu'\'' ]; then' \
    'if [ -n "$slot_lines" ]; then' ||
    { harness_abandon "cannot write the nocpu mutant"; return; }
  STUB_PLAN_OUT=$'slot: --gpu\n' hook ./tools/leg-slot-plan-nocpu.sh "$runner" run build @x
  if [ "$(last_line)" = cpu ]; then
    report 0 "the mutant without the exact slot: --cpu check prints cpu on slot: --gpu"
  else report 1 "the mutant without the exact slot: --cpu check prints cpu on slot: --gpu" "exit $rc, last='$(last_line)'"
  fi
  rm -f "$W/tools/leg-slot-plan-nocpu.sh"
}
harness_leg_run '2: non-cpu plans and plan failures print gpu last, with mutants' leg2

leg3() {
  fixture || return
  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script
  want_kind "shipped script runner" gpu
  not_asked "never calls the runner for a shipped script"
  local verb
  for verb in prepush start bisect repeat plan; do
    hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" "$verb" build @x
    want_kind "$runner $verb" gpu
    not_asked "never calls the runner for $verb"
  done
  hook ./tools/leg-slot-plan.sh env -u OCANNL_BACKEND "$runner" run build @x
  want_kind "env option before runner" gpu
  not_asked "never calls the runner for env -u"
  hook ./tools/leg-slot-plan.sh
  want_kind "empty argv" gpu
  not_asked "never calls the runner on empty argv"
}
harness_leg_run '3: other runners, verbs and env options print gpu without calling the runner' leg3

leg4() {
  fixture || return
  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" run build @x
  want_kind "env OCANNL_BACKEND=cc reaches plan" cpu
  lib_mutant_apply \
    '      leg_assigns+=("$1")' \
    '      :' ||
    { harness_abandon "cannot write the noenv mutant"; return; }
  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" run build @x
  lib_mutant_restore
  if [ "$(last_line)" = gpu ]; then
    report 0 "the mutant that drops env assignments misses OCANNL_BACKEND=cc and prints gpu"
  else report 1 "the mutant that drops env assignments misses OCANNL_BACKEND=cc and prints gpu" "exit $rc, last='$(last_line)'"
  fi
}
harness_leg_run "4: the runner's env assignments reach the plan query" leg4

leg5() {
  local spec=$HERE/../.github/fleet-leg
  if [ "$(grep -c '^slot-plan ' "$spec")" = 1 ] && grep -qxF 'slot-plan tools/leg-slot-plan.sh' "$spec"; then
    report 0 ".github/fleet-leg names the slot-plan hook once"
  else report 1 ".github/fleet-leg names the slot-plan hook once" "$(grep -n 'slot-plan' "$spec" | tr '\n' '|')"
  fi
  if [ -f "$subject" ] && [ -x "$subject" ]; then report 0 "the slot-plan hook is an executable file"
  else report 1 "the slot-plan hook is an executable file" "$(ls -l "$subject" 2>&1)"
  fi
}
harness_leg_run '5: .github/fleet-leg names the slot-plan hook, and it is executable' leg5

leg6() {
  fixture || return
  local alias=@test/operations/runtest-agents_md_size other=@@test/training/slow-example
  local refusal unknown='aliases: run would refuse this batch (ALIAS REFUSED, exit 2)'

  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "./$runner" fresh --cap 60 --test-cap=10 "$alias"
  want_kind "fresh CPU batch" cpu
  asked_args "fresh passes options before build" plan --cap 60 --test-cap=10 build "$alias"
  hook ./tools/leg-slot-plan.sh "$runner" fresh "$alias"
  want_kind "fresh GPU batch" gpu
  asked_args "fresh consults the planner for a GPU batch" plan build "$alias"

  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" fresh -j 4 "$alias" "$other"
  want_kind "fresh with a leading width" cpu
  asked_args "leading width goes after the aliases" plan build "$alias" "$other" -j 4
  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" fresh "$alias" -j 4
  want_kind "fresh with a trailing width" cpu
  asked_args "trailing width goes after the alias" plan build "$alias" -j 4
  hook ./tools/leg-slot-plan.sh env OCANNL_BACKEND=cc "$runner" fresh --targets-file '/tmp/test list' -j4
  want_kind "fresh with a targets file and compact width" cpu
  asked_args "targets file stays before build and compact width is translated" \
    plan --targets-file '/tmp/test list' build -j 4

  STUB_PLAN_RC=2 STUB_PLAN_OUT='slot: --cpu' hook ./tools/leg-slot-plan.sh "$runner" fresh "$alias"
  want_kind "fresh with a failed plan" gpu
  STUB_PLAN_OUT='command: dune build @x' hook ./tools/leg-slot-plan.sh "$runner" fresh "$alias"
  want_kind "fresh without a slot line" gpu
  STUB_PLAN_OUT=$'slot: --cpu\nslot: --gpu' hook ./tools/leg-slot-plan.sh "$runner" fresh "$alias"
  want_kind "fresh with two slot lines" gpu
  for refusal in "$unknown" 'unmerged: run would refuse this checkout (UNMERGED REFUSED, exit 2)' \
    'markers: run would refuse this batch (MARKER REFUSED, exit 2)' \
    'expect-backend: run would refuse this batch (BACKEND REFUSED, exit 2)' 'disabled aliases skipped: 1'; do
    STUB_PLAN_OUT="$refusal"$'\nslot: --cpu' hook ./tools/leg-slot-plan.sh "$runner" fresh "$alias"
    want_kind "fresh with $refusal and a CPU slot" gpu
  done
  STUB_PLAN_OUT="$unknown"$'\nslot: --cpu' hook ./tools/leg-slot-plan.sh "$runner" run build "$alias"
  want_kind "run keeps its slot choice on an alias refusal" cpu

  hook ./tools/leg-slot-plan.sh "$runner" fresh @test/operations/runtest
  want_kind "fresh with an aggregate alias" gpu
  not_asked "fresh aggregate alias never reaches plan"
  hook ./tools/leg-slot-plan.sh "$runner" fresh "$alias" stray
  want_kind "fresh with a stray word" gpu
  not_asked "fresh stray word never reaches plan"
  hook ./tools/leg-slot-plan.sh "$runner" fresh --targets-file
  want_kind "fresh missing an option value" gpu
  not_asked "fresh missing option value never reaches plan"
  hook ./tools/leg-slot-plan.sh "$runner" fresh --targets-file= "$alias"
  want_kind "fresh with an empty option value" gpu
  not_asked "fresh empty option value never reaches plan"

  hook_mutant leg-slot-plan-ignore-refusal.sh \
    'if [ "$leg_verb" = fresh ] && grep -Eq '\''^((unmerged|aliases|markers|expect-backend): run would refuse |disabled aliases skipped: |  disabled alias skipped: )'\'' <<<"$plan_out"; then' \
    'if false; then' || { harness_abandon "cannot write the ignore-refusal mutant"; return; }
  STUB_PLAN_OUT="$unknown"$'\nslot: --cpu' hook ./tools/leg-slot-plan-ignore-refusal.sh "$runner" fresh "$alias"
  want_kind "the mutant without the refusal check accepts an unknown alias" cpu
  rm -f "$W/tools/leg-slot-plan-ignore-refusal.sh"

  hook_mutant leg-slot-plan-allow-word.sh \
    '      *) return 1 ;;' '      *) aliases+=("$arg") ;;' || \
    { harness_abandon "cannot write the allow-word mutant"; return; }
  hook ./tools/leg-slot-plan-allow-word.sh "$runner" fresh "$alias" stray
  asked_args "the mutant without the operand check passes a stray word to plan" plan build "$alias" stray
  rm -f "$W/tools/leg-slot-plan-allow-word.sh"

  local dirt
  dirt=$(git -C "$W" status --porcelain --untracked-files=all --ignore-submodules=none)
  if [ -z "$dirt" ]; then report 0 "worktree remains clean after fresh slot plans"
  else report 1 "worktree remains clean after fresh slot plans" "dirty: $dirt"
  fi
}
harness_leg_run '6: fresh translates per-test operands and requires a plan without refusals' leg6

leg7() {
  local spec=$HERE/../.github/fleet-leg tree=$TMP/merge-check line
  line=$(sed -n 's/^merge-check cc-full //p' "$spec")
  if [ -z "$line" ] || [[ $line = *$'\n'* ]]; then
    report 1 ".github/fleet-leg declares merge-check cc-full once" "$(grep -n '^merge-check' "$spec" | tr '\n' '|')"
    return
  fi
  mkdir -p "$tree/tools" && cp "$lib" "$HERE/owed-run.sh" "$tree/tools/" ||
    { harness_abandon "cannot copy the scripts the merge-check line calls"; return; }
  # As ludics' mergecheck.py runs it: the requested commit's files without a repository, stdin
  # closed, a short environment, stdout and stderr read together.
  merge_check() { # LABEL WANT_EXIT WANT_TEXT RUNNER_WORD... (WANT_TEXT '': it prints nothing)
    local label=$1 want=$2 text=$3 said=0
    shift 3
    rc=0
    (cd "$tree" && env -i PATH="$PATH" HOME="$HOME" TMPDIR="$TMP" \
      bash -c "$line" merge-check "$@") >"$out" 2>&1 </dev/null || rc=$?
    if [ -z "$text" ]; then [ ! -s "$out" ] || said=1
    else grep -qF -- "$text" "$out" || said=1
    fi
    if [ "$rc/$said" = "$want/0" ]; then report 0 "merge-check $label"
    else report 1 "merge-check $label" "exit $rc (want $want, saying '$text'): $(tr '\n' '|' <"$out")"
    fi
  }
  merge_check "accepts a full cc run" 0 runtest \
    env OCANNL_BACKEND=cc "$runner" run --expect-backend cc build @runtest -j 4
  # The text tells preflight's refusal from a crash with status 1, and silence the line's own
  # exit 2 from a usage error of preflight's.
  local refusal='owed-run: preflight: '
  merge_check "refuses a run that names no backend" 1 "$refusal" "$runner" run runtest
  merge_check "refuses a run that names no target" 1 "$refusal" "$runner" run --expect-backend cc
  merge_check "refuses a run of one test" 1 "$refusal" \
    "$runner" run --expect-backend cc build @test/operations/runtest-agents_md_size
  merge_check "cannot say for a prepush leg" 2 '' "$runner" prepush --since origin/master build -j 4
  merge_check "cannot say for a shipped script" 2 '' env OCANNL_BACKEND=cc /bin/bash /tmp/shipped-script
}
harness_leg_run '7: the merge-check line in .github/fleet-leg accepts, refuses and declines to judge' leg7

finish
