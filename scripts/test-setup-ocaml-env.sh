#!/usr/bin/env bash
# Tests for the "staleness against origin/master" section of
# scripts/setup-ocaml-env.sh (the SessionStart hook), for the hand-off that
# keeps a shell sourcing it alive, which checkout it acts on, and hook wiring.
#
#   scripts/test-setup-ocaml-env.sh          # run every leg
#   scripts/test-setup-ocaml-env.sh --keep   # keep the temp dir for inspection
#   scripts/test-setup-ocaml-env.sh --only '^2:'   # only the legs whose names match
#
# Each leg below is a function run by `harness_leg_run 'N: ...' leg_N`
# (scripts/harness-support.sh), and passes run alone: what a leg needs is
# either its own or a shared fixture built outside the legs.
#
# Run it after editing that section. It takes about 90 seconds, nearly all of it
# spent sitting out watchdog timeouts. It is deliberately not a dune test
# because it spawns and kills process groups; the Ubuntu CI leg runs it directly
# so its Linux-specific zombie-group facts are exercised (gh-ocannl-795).
#
# It tests the WORKING-TREE copy of the hook, not the committed one: the script
# next to this file is copied into every throwaway clone. During the six review
# rounds of PR #430 an ad-hoc harness silently tested the committed script after
# cloning the repo, and a `run` helper executed its own label as a command — so
# this harness prints the source path and digest it is testing, and every hook
# run asserts it actually reached the section under test.
#
# Nothing here touches the real repository: the clones live under a `mktemp -d`
# directory, run with `env -i` and a sanitised PATH (no opam, so the hook stops
# right after the section under test), and see neither the user's global nor the
# system gitconfig.
#
# Legs:
#   1. `bounded` — the watchdog: TERM at the bound, KILL 5s later, process-group
#      kill, rc preservation, no orphans.
#   1b. `bounded` (f) — a group holding only a zombie reads as empty rather
#      than as work. Not applicable where the kernel's killpg already answers
#      dead for such a group (macOS): the misreading cannot occur there
#      (gh-ocannl-1930).
#   1c. `bounded` (g), (h), (i) — a watchdog that acts on TERM (forks, or
#      removes a directory), or whose sleep a KILL missed, leaves no effect
#      behind; each with the control that does (gh-ocannl-2242).
#   2. counting — behind/ahead wording and recovery command, offline fallback,
#      ref-ambiguity, FETCH_HEAD untouched, no-origin silence.
#   3. SSH launcher gating — which program git ends up invoking and whether the
#      OpenSSH options were appended to it.
#   4. sourcing — sourced from bash or zsh (or executed by zsh), the hook runs
#      in a bash child: the caller survives its exit and no read-only `status`
#      error appears; mutants without the hand-off are the negative controls.
#   5. which checkout — run from a worktree nested under `.claude/worktrees/`
#      with the project dir naming the outer checkout, the hook counts and
#      roots the worktree; from the outer checkout, from outside any
#      repository or from another repository it acts on the outer one.
#   6. hook wiring — dispatch configured startup/resume, directory-change and
#      worktree-tool hooks; switches persist env without fetching shared refs.
#   7. curl DLLs — inspect the known missing import and test repair/re-probe
#      against an isolated Cygwin directory with stub executables.
#   8. dev tools — a switch lacking odoc reports it through `dev_missing`; a
#      switch with all three dev tools (ocamlformat, ocaml-lsp-server, odoc)
#      does not; a mutant with odoc removed from the list fails the check.

set -u

. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"

HERE="$(cd "$(dirname "$0")" && pwd)"
HOOK_SRC="$HERE/setup-ocaml-env.sh"
GROUP_SRC="$HERE/process-group.sh"
[ -f "$HOOK_SRC" ] || { echo "no $HOOK_SRC" >&2; exit 2; }
[ -f "$GROUP_SRC" ] || { echo "no $GROUP_SRC" >&2; exit 2; }
BASH_BIN="$(command -v bash)"


echo "testing $HOOK_SRC and $GROUP_SRC"
printf '  digest %s\n' "$( (cksum <"$HOOK_SRC") 2>/dev/null || echo '?')"
printf '  group digest %s\n' "$( (cksum <"$GROUP_SRC") 2>/dev/null || echo '?')"

# The header and the agent-note both tell people to run this as
# `scripts/test-setup-ocaml-env.sh`, which needs the bit to survive in git and
# through a fresh clone; it has been lost once already.
if [ -x "$0" ]; then
  report 0 "harness: this script is executable, as its documented invocation needs"
else
  report 1 "harness: this script is executable, as its documented invocation needs" \
    "$0 is not executable — 'scripts/test-setup-ocaml-env.sh' would fail with Permission denied"
fi

# Checked, not assumed: nothing here uses `set -e`, so a `mktemp` that fails —
# TMPDIR missing, unwritable, full — would leave TMP empty and every path below
# would resolve against the ROOT: `$TMP/bin` becomes /bin, and the symlink
# farm would be installed there. Refuse rather than continue.
zparent=""   # leg (f)'s self-stopping zombie maker; cleanup must resume it
harness_scratch "test-setup-ocaml-env"
# Stage every direct source from the hook's literal "$script_dir/<path>"
# directives. Refuse an unrecognised source form instead of silently omitting
# it, and retain a floor so a broken extractor cannot stage nothing.
stage_sourced() { # HOOK FIXTURE_ROOT
  local hook=$1 dest=$2 rel staged=0 directives
  directives=$(grep -Ec '^[[:space:]]*(\.|source)[[:space:]]' "$hook") || directives=0
  while IFS= read -r rel; do
    mkdir -p "$dest/scripts/$(dirname "$rel")" || return 2
    cp "$HERE/$rel" "$dest/scripts/$rel" || return 2
    staged=$((staged + 1))
  done < <(sed -n 's@^\. "\$script_dir/\([A-Za-z0-9_./-]*\)"$@\1@p' "$hook")
  [ "$staged" -ge 1 ] && [ "$staged" -eq "$directives" ] || {
    echo "cannot stage hook sources: $staged recognised of $directives directives" >&2
    return 2
  }
}
# A newly sourced helper must be copied without updating a fixture file list.
# Place the injected helper beside a scratch copy of the shipping helpers.
source_here="$HERE"
mkdir -p "$TMP/source-fixture/scripts"
stage_sourced "$HOOK_SRC" "$TMP/source-input" || exit 2
printf 'fixture_helper_loaded=1\n' >"$TMP/source-input/scripts/injected.sh"
sed '/^\. "\$script_dir\//a\
. "$script_dir/injected.sh"
' "$HOOK_SRC" >"$TMP/source-input/scripts/hook.sh"
HERE="$TMP/source-input/scripts"
source_rc=0
stage_sourced "$HERE/hook.sh" "$TMP/source-fixture" || source_rc=$?
HERE="$source_here"
if [ "$source_rc" = 0 ] && [ -f "$TMP/source-fixture/scripts/injected.sh" ]; then
  report 0 'hook fixtures derive and stage an additional sourced helper'
else report 1 'hook fixtures derive and stage an additional sourced helper'; fi
# The former fixed-list fixture demonstrably cannot load that extra helper.
mkdir -p "$TMP/fixed-fixture/scripts"
cp "$GROUP_SRC" "$TMP/fixed-fixture/scripts/process-group.sh"
load_fixture() {
  bash -c 'script_dir=$1; . "$script_dir/process-group.sh"; . "$script_dir/injected.sh"' bash "$1/scripts"
}
if load_fixture "$TMP/source-fixture" >"$TMP/source-good" 2>&1; then
  report 0 'derived source fixture loads the injected helper'
else report 1 'derived source fixture loads the injected helper'; fi
if harness_rejected 1 'injected.sh: No such file or directory' "$TMP/source-bad" \
   load_fixture "$TMP/fixed-fixture"; then
  report 0 'the former fixed-list fixture fails to load the injected helper'
else report 1 'the former fixed-list fixture fails to load the injected helper'; fi
# Neither an empty extraction nor an unsupported source spelling may silently
# discard a dependency. Capture the refusal before any hook gets executed.
printf '# no source directives\n' >"$TMP/no-sources.sh"
printf 'source "$script_dir/process-group.sh"\n' >"$TMP/unknown-source.sh"
for control in no-sources unknown-source; do
  if harness_rejected 2 '^cannot stage hook sources:' "$TMP/$control.out" \
     stage_sourced "$TMP/$control.sh" "$TMP/$control-fixture"; then
    report 0 "source staging refuses $control"
  else report 1 "source staging refuses $control"; fi
done
cleanup_fixture() {
  # Leg (f)'s zombie maker STOPS ITSELF and is resumed at the end of the leg.
  # Interrupted in between, nothing else would ever resume it: it would be
  # reparented to PID 1 still stopped, still holding its zombie child. Killing
  # it is not the answer either — that orphans the zombie. Resume it so it reaps
  # its own child, and only insist if it will not go.
  local waited
  if [ -n "${zparent:-}" ] && kill -0 "$zparent" 2>/dev/null; then
    kill -CONT "$zparent" 2>/dev/null
    for waited in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$zparent" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL "$zparent" 2>/dev/null
    wait "$zparent" 2>/dev/null
  fi
  # A hook broken in the way leg 1 probes for can leave orphans behind. They
  # carry this run's pid in their duration (see D_* below), so they are
  # unambiguously ours to reap and no concurrent run is disturbed.
  # Everything below is written to survive running BEFORE leg 1 defined any of
  # it: an EXIT trap that itself fails under `set -u` is the worst place to
  # learn about ordering.
  local orphans d
  orphans=""
  if command -v sleep_pids >/dev/null 2>&1; then
    for d in "${D_TERM:-}" "${D_IGN_CHILD:-}" "${D_IGN_PARENT:-}" "${D_IGN_ALL:-}" \
             "${D_DAEMON:-}" "${D_WATCHDOG:-}" "${D_SELFTEST:-}" "${D_PROBE:-}" \
             "${D_FENCE:-}" "${D_LATE:-}"; do
      [ -n "$d" ] || continue
      orphans="$orphans $(sleep_pids "$d")"
    done
  fi
  # shellcheck disable=SC2086
  [ -n "${orphans// /}" ] && kill -KILL $orphans 2>/dev/null
  # Belt and braces on the same hazard: never hand `rm -rf` anything but the
  # directory this run actually made.
  if [ -n "${LAUNCH_ROOT:-}" ] && [ "${LAUNCH_ROOT#"${TMP:-/nonexistent}"}" = "$LAUNCH_ROOT" ] \
     && [ -d "$LAUNCH_ROOT" ] && [ "$KEEP" != 1 ]; then
    rm -rf "$LAUNCH_ROOT"     # only when it was made outside TMP
  fi
  return 0
}
# Without these, a TERM or a Ctrl-C kills the shell outright and the EXIT trap
# never runs — which is how an interrupted run left a stopped zombie maker
# behind. Exiting from the handler is what gets EXIT to fire.

# Survivors are counted by EXACT duration: matching `sleep` alone would also
# catch the watchdog's own `sleep 3` / `sleep 1`, and a substring match would
# additionally catch this harness's command line. The durations also carry this
# run's pid, so a second copy of this script (or a leftover from a crashed one)
# cannot be miscounted as this run's orphan.
#
# Not listed with `pgrep -a`: `-a` is not the same option on both platforms —
# procps prints the command line, while on macOS it means "include process
# ancestors in the match list" and prints no arguments at all. A counter that
# finds no duration to match reports zero forever, and every no-orphan assertion
# below then passes without testing anything, which is why the prerequisite
# check makes the counter count something known before use.
#
# /proc is tried first and `ps -A -o pid=,args=` second, in that order because
# Cygwin has the former but a `ps` without `-o`: a ps-only lister leaves the
# harness skipping every bounded leg on a shell the hook explicitly supports.
# The /proc read is also fork-free — `read -d ""` per NUL-separated argument
# rather than a `tr` per process.
D_TERM="91.$$"      # (a) honours TERM
D_IGN_CHILD="92.$$" # (b) the child that ignores TERM
D_IGN_PARENT="93.$$" # (b) the parent that does not
D_IGN_ALL="94.$$"   # (c) everything ignores TERM
D_DAEMON="95.$$"    # (d) the daemon left behind by an exit-0 command
D_WATCHDOG="97.$$"  # (e) the bound, i.e. the watchdog's own sleep
D_SELFTEST="96.$$"  # the prerequisite check's own known-live sleep
D_PROBE="98.$$"     # the job-control probe's sleep
D_FENCE="87.$$"     # 1c: the bound, i.e. the acting watchdog's own sleep
D_LATE="88.$$"      # 1c (g): the sleep the acting watchdog forks on TERM
sleep_pids() { # sleep_pids DURATION -> pids of live `sleep DURATION`
  local d="$1" f pid a0 a1 a2
  if [ -r /proc/self/cmdline ]; then
    for f in /proc/[0-9]*/cmdline; do
      a0=""; a1=""; a2=""
      # Nested, as in pgid_of: a group's own `<"$f"` fails before its
      # `2>/dev/null` applies, and a process listed here may exit before its
      # cmdline is read.
      { { IFS= read -r -d '' a0; IFS= read -r -d '' a1; IFS= read -r -d '' a2; } \
          <"$f"; } 2>/dev/null
      [ "${a0##*/}" = sleep ] || continue   # argv[0] may carry a directory
      [ "$a1" = "$d" ] || continue
      [ -z "$a2" ] || continue              # exactly one argument
      pid="${f#/proc/}"
      printf '%s\n' "${pid%/cmdline}"
    done
    return 0
  fi
  ps -A -o pid=,args= 2>/dev/null | awk -v d="$d" '
    NF == 3 {
      cmd = $2; sub(/^.*\//, "", cmd)
      if (cmd == "sleep" && $3 == d) print $1
    }'
}
pgid_of() { # pgid_of PID -> its process group id, or nothing if unreadable
  # Same /proc-then-ps ladder as the survivor lister, for the same reason: a
  # `ps` without `-o` (Cygwin) answers nothing, and what this value guards is
  # too important to guess at.
  local pid="$1" line
  if [ -r "/proc/$pid/stat" ]; then
    # Grouped: a failed redirection is reported by the shell before the
    # command's own 2>/dev/null applies, and this is asked about pids that are
    # expected to be gone.
    { read -r line <"/proc/$pid/stat"; } 2>/dev/null || return 0
    line="${line##*) }"                 # comm may itself hold ") "
    # shellcheck disable=SC2086
    set -- $line                        # $1 state, $2 ppid, $3 pgrp
    printf '%s\n' "${3:-}"
    return 0
  fi
  ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' '
}

survivors() { # survivors DURATION -> count of live `sleep DURATION`
  sleep_pids "$1" | awk 'END { print NR + 0 }'
}
settled_survivors() { # settled_survivors DURATION -- allow for asynchronous reaping
  local i n
  n=0
  for i in 1 2 3 4 5; do
    n="$(survivors "$1")"
    [ "$n" = 0 ] && break
    sleep 0.2
  done
  printf '%s\n' "$n"
}

BOUND=3

# A leg's fixture file under the scratch directory is created before anything
# is extracted into it, and a failure says what happened to the directory: a
# scratch directory removed mid-run once reached the reader as "sed did not
# capture group_alive" (gh-ocannl-2242).
fixture_create() { # PATH -- create PATH empty; on failure print why, return 1
  local dir=${1%/*}
  { : >"$1"; } 2>/dev/null && return 0
  if [ ! -e "$dir" ]; then printf 'cannot create %s: the directory %s is gone' "$1" "$dir"
  elif [ ! -d "$dir" ]; then printf 'cannot create %s: %s is not a directory' "$1" "$dir"
  elif [ ! -w "$dir" ]; then printf 'cannot create %s: the directory %s is not writable' "$1" "$dir"
  else printf 'cannot create %s, though its directory %s is present and writable' "$1" "$dir"; fi
  return 1
}

# ---------------------------------------------------------------------------
# Leg 1: bounded
# ---------------------------------------------------------------------------
leg_1() {
local why
# Extract the predicate from the working-tree shared helper and the bound from
# the working-tree hook, then source that exact pair.
why=$(fixture_create "$TMP/bounded.sh") || { harness_abandon "$why"; return; }
sed -n '/^group_alive() {/,/^}/p' "$GROUP_SRC" >"$TMP/bounded.sh"
sed -n '/^bounded() {/,/^}/p' "$HOOK_SRC" >>"$TMP/bounded.sh"
# Checked structurally — opens with the header, closes with the brace, has a
# body — rather than by grepping for one line of it: this guard exists to catch
# a sed that matched nothing, and must still hold while a leg under test is
# being mutated to see the assertion fail.
b_lines="$(wc -l <"$TMP/bounded.sh" | tr -d ' ')"
case "$(head -n1 "$TMP/bounded.sh")" in
  "group_alive() {"*) group_head_ok=1 ;;
  *) group_head_ok=0 ;;
esac
if [ "$group_head_ok" = 0 ] || ! grep -qx 'bounded() {' "$TMP/bounded.sh" \
   || [ "$(tail -n1 "$TMP/bounded.sh")" != "}" ] || [ "$b_lines" -lt 10 ]; then
  report 1 "bounded: extracted" \
    "sed did not capture group_alive from $GROUP_SRC and bounded from $HOOK_SRC"
else
  report 0 "bounded: extracted ($b_lines lines)"
fi
# shellcheck disable=SC1090
. "$TMP/bounded.sh"

# Not "is there a `ps`" but "does this `ps`, parsed this way, actually find a
# process we know is running" — the macOS `pgrep -a` trap was invisible exactly
# because the tool was present and the parse silently matched nothing.
sleep "$D_SELFTEST" >/dev/null 2>&1 </dev/null &
selftest_pid=$!
selftest_found="$(survivors "$D_SELFTEST")"
kill -KILL "$selftest_pid" 2>/dev/null
wait "$selftest_pid" 2>/dev/null
if [ "$selftest_found" != 1 ]; then
  report 1 "bounded: prerequisites — the survivor counter can count" \
    "counted $selftest_found live 'sleep $D_SELFTEST', expected 1; every no-orphan leg below would pass vacuously"
else
  report 0 "bounded: prerequisites — the survivor counter can count"
  # Guard: `bounded` signals the process GROUP. If `set -m` did not give the
  # child a group of its own, that group is OURS and the first leg would kill
  # this harness. Check before running any of them.
  self_pgid="$(pgid_of $$)"
  set -m
  sleep "$D_PROBE" >/dev/null 2>&1 </dev/null & probe=$!
  set +m
  probe_pgid="$(pgid_of "$probe")"
  # Fails CLOSED. This guard is the only thing standing between a broken
  # `set -m` and a `kill -- -PGID` aimed at this shell's own group, so "could
  # not tell" must not take the same branch as "told, and they differ" — which
  # is what an `[ -n "$self_pgid" ] &&` test did when BOTH were empty.
  if [ -z "$self_pgid" ] || [ -z "$probe_pgid" ]; then
    kill -KILL "$probe" 2>/dev/null
    wait "$probe" 2>/dev/null
    report 1 "bounded: job control gives the child its own process group" \
      "process group ids are unreadable here (self='$self_pgid' probe='$probe_pgid'); refusing to run legs that signal process groups"
  elif [ "$self_pgid" = "$probe_pgid" ]; then
    kill "$probe" 2>/dev/null
    report 1 "bounded: job control gives the child its own process group" \
      "pgid $probe_pgid == harness pgid; skipping the bounded legs rather than killing this shell"
  else
    kill -KILL -- -"$probe" 2>/dev/null
    wait "$probe" 2>/dev/null
    report 0 "bounded: job control gives the child its own process group"

    # (a) The command honours TERM: return at the bound, rc=143, nothing left.
    t0=$SECONDS
    bounded "$BOUND" sleep "$D_TERM" >/dev/null 2>&1; rc=$?
    el=$((SECONDS - t0)); left="$(settled_survivors "$D_TERM")"
    if [ "$rc" = 143 ] && [ "$el" -ge "$BOUND" ] && [ "$el" -le $((BOUND + 2)) ] && [ "$left" = 0 ]; then
      report 0 "bounded (a): TERM-honouring command returns at the bound, rc=143, no orphans"
    else
      report 1 "bounded (a): TERM-honouring command returns at the bound, rc=143, no orphans" \
        "rc=$rc elapsed=${el}s (want ${BOUND}s) survivors=$left"
    fi

    # (b) Parent dies on TERM, a child ignores it: the group is not empty, so
    #     `bounded` must stay until the KILL escalation rather than returning
    #     with an orphan still running.
    t0=$SECONDS
    bounded "$BOUND" bash -c '(trap "" TERM; exec sleep "$1") & sleep "$2"' _ \
      "$D_IGN_CHILD" "$D_IGN_PARENT" >/dev/null 2>&1; rc=$?
    el=$((SECONDS - t0)); left="$(settled_survivors "$D_IGN_CHILD")"; left2="$(settled_survivors "$D_IGN_PARENT")"
    if [ "$el" -ge $((BOUND + 4)) ] && [ "$el" -le $((BOUND + 7)) ] && [ "$left" = 0 ] && [ "$left2" = 0 ]; then
      report 0 "bounded (b): TERM-ignoring child holds the return until KILL, no orphans"
    else
      report 1 "bounded (b): TERM-ignoring child holds the return until KILL, no orphans" \
        "rc=$rc elapsed=${el}s (want $((BOUND + 5))s) survivors=$left/$left2"
    fi

    # (c) Everything ignores TERM: killed at bound+5, rc=137.
    t0=$SECONDS
    bounded "$BOUND" bash -c 'trap "" TERM; exec sleep "$1"' _ "$D_IGN_ALL" >/dev/null 2>&1; rc=$?
    el=$((SECONDS - t0)); left="$(settled_survivors "$D_IGN_ALL")"
    if [ "$rc" = 137 ] && [ "$el" -ge $((BOUND + 4)) ] && [ "$el" -le $((BOUND + 7)) ] && [ "$left" = 0 ]; then
      report 0 "bounded (c): TERM-ignoring command is KILLed at bound+5s, rc=137"
    else
      report 1 "bounded (c): TERM-ignoring command is KILLed at bound+5s, rc=137" \
        "rc=$rc elapsed=${el}s (want $((BOUND + 5))s) survivors=$left"
    fi

    # (d) The command exits 0 early but leaves a daemon in the group: the
    #     contract is that nothing of the group survives the return.
    t0=$SECONDS
    bounded "$BOUND" bash -c 'sleep "$1" >/dev/null 2>&1 </dev/null & exit 0' _ \
      "$D_DAEMON" >/dev/null 2>&1; rc=$?
    el=$((SECONDS - t0)); left="$(settled_survivors "$D_DAEMON")"
    if [ "$rc" = 0 ] && [ "$el" -ge "$BOUND" ] && [ "$el" -le $((BOUND + 2)) ] && [ "$left" = 0 ]; then
      report 0 "bounded (d): daemon left by an exit-0 command is cleaned up at the bound"
    else
      report 1 "bounded (d): daemon left by an exit-0 command is cleaned up at the bound" \
        "rc=$rc elapsed=${el}s (want ${BOUND}s) survivors=$left"
    fi

    # (e) A fast exit preserves the command's status and cancels the watchdog
    #     (no `sleep 97` left behind).
    t0=$SECONDS
    bounded "$D_WATCHDOG" bash -c 'exit 42' >/dev/null 2>&1; rc=$?
    el=$((SECONDS - t0)); left="$(settled_survivors "$D_WATCHDOG")"
    if [ "$rc" = 42 ] && [ "$el" -le 3 ] && [ "$left" = 0 ]; then
      report 0 "bounded (e): fast exit preserves rc and reaps the watchdog"
    else
      report 1 "bounded (e): fast exit preserves rc and reaps the watchdog" \
        "rc=$rc elapsed=${el}s (want ~0s) watchdog-sleeps=$left"
    fi
  fi
fi
}
harness_leg_run '1: bounded, the watchdog' leg_1

# ---------------------------------------------------------------------------
# Leg 1b: bounded (f), a zombie-only group
# ---------------------------------------------------------------------------
leg_1b() {
local zlabel="bounded (f): a group holding nothing but a zombie reads as empty"
local zreap_label="bounded (f): the leg reaps its own zombie, leaving no process-table entry"
local zkillpg="" zgroup="" zleft="" why
# The predicate alone, from the working-tree shared helper as leg 1 takes it.
why=$(fixture_create "$TMP/group-alive.sh") || { harness_abandon "$why"; return; }
sed -n '/^group_alive() {/,/^}/p' "$GROUP_SRC" >"$TMP/group-alive.sh"
case "$(head -n1 "$TMP/group-alive.sh")" in
  "group_alive() {"*) ;;
  *) harness_abandon "sed did not capture group_alive from $GROUP_SRC"; return ;;
esac
# shellcheck disable=SC1090
. "$TMP/group-alive.sh"

# A group holding nothing but a zombie must read as EMPTY. This is the
# misreading that cost the hook 30s on every failed ssh fetch: `kill -0`
# answers yes for a zombie exactly as for a live process. Under a PID 1
# that reaps, such a zombie is transient and the old check merely lost a
# race with it; under one that does not — the common container case — it
# is PERMANENT, so no amount of waiting would have cleared it. Leg 1's (d)
# is the other side of the question — a group that really is occupied
# still waits — and ssh (15) is the end-to-end symptom.
#
# Making a zombie that is reliably still a zombie when looked at, and
# that leaves nothing behind afterwards, takes some care. The parent
# puts the child in a process group of ITS OWN (so the group holds the
# zombie and nothing else), then STOPs itself before the child exits: a
# stopped shell runs no SIGCHLD handler, so it cannot reap, and the
# child stays a zombie for as long as we need. Killing that parent would
# orphan the zombie onto a PID 1 that — in the very environment this leg
# is for — never reaps it, leaking a process-table entry per run. So it
# is CONTinued instead, and reaps its own child on the way out.
zpidfile="$TMP/zombie.pid"; rm -f "$zpidfile"
bash -c 'set -m
         sleep 0.5 >/dev/null 2>&1 </dev/null &
         echo $! >"$1"
         set +m
         kill -STOP $$
         wait' _ "$zpidfile" >/dev/null 2>&1 </dev/null &
zparent=$!
zpid=""
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  [ -s "$zpidfile" ] && zpid="$(cat "$zpidfile")" && break
  sleep 0.1
done
# Wait for real zombiehood rather than guessing at it, and read the state
# with `ps -p`, independently of the `group_alive` under test.
zstate=""
if [ -n "$zpid" ]; then
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
    zstate="$(ps -o stat= -p "$zpid" 2>/dev/null | tr -d ' ')"
    case "$zstate" in Z*) break ;; esac
    sleep 0.1
  done
fi
# What the kernel's bare signal probe and the predicate under test each say of
# the group, taken while the zombie is one. The verdict waits for the zombie's
# parent to reap it: where killpg already answers dead the leg is not
# applicable, and that is the first thing a leg decides.
case "$zstate" in
  Z*)
    if kill -0 -- -"$zpid" 2>/dev/null; then zkillpg=alive; else zkillpg=dead; fi
    if group_alive "$zpid"; then zgroup=alive; else zgroup=empty; fi
    ;;
esac
# Let the parent reap its own child, rather than orphaning the zombie onto
# a PID 1 that may never reap it; then check we really left nothing behind.
kill -CONT "$zparent" 2>/dev/null
wait "$zparent" 2>/dev/null
if [ -n "$zpid" ]; then
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    zleft="$(ps -o stat= -p "$zpid" 2>/dev/null | tr -d ' ')"
    [ -z "$zleft" ] && break
    sleep 0.1
  done
fi
# Not applicable (gh-ocannl-1930) where this kernel's killpg was SEEN to answer
# dead for the zombie-only group (macOS): the misreading (f) pins -- `kill -0`
# answering yes for a zombie as for a live process -- does not occur there, so
# the predicate's state reader has nothing to be told apart from and no
# coverage is lost. Any other answer runs the checks: a child that never
# reached state Z is a FAIL below, never a reason. A zombie left behind is a
# FAIL here too, before the declaration.
if [ "$zkillpg" = dead ] && [ -z "$zleft" ]; then
  harness_not_applicable "this kernel's killpg answers dead for a group holding only a zombie (pid $zpid, state $zstate), so the bare signal probe cannot misread one as work here and the state reader has nothing to be told from"
  return
fi
if [ -z "$zpid" ]; then
  report 1 "$zlabel" "could not start the zombie maker"
elif [ -z "$zkillpg" ]; then
  report 1 "$zlabel" "the child never reached state Z (saw '${zstate:-gone}'), so the leg tested nothing"
elif [ "$zkillpg" = alive ] && [ "$zgroup" = alive ]; then
  report 1 "$zlabel" "group_alive counted a zombie as work — bounded would wait out the whole bound"
elif [ "$zkillpg" = alive ]; then
  report 0 "$zlabel"
fi
if [ -z "$zleft" ]; then
  report 0 "$zreap_label"
else
  report 1 "$zreap_label" "pid $zpid is still present as '$zleft'"
fi
}
harness_leg_run '1b: a group holding nothing but a zombie reads as empty' leg_1b

# ---------------------------------------------------------------------------
# Leg 1c: bounded (g), (h), (i), a watchdog that a signal does not simply end
# ---------------------------------------------------------------------------
# What signalling bounded's watchdog left behind on CI (gh-ocannl-2242), forced
# rather than raced for. The harness's Bash deferred TERM in subshells (its
# EXIT trap was set before its TERM trap, until harness_scratch swapped them).
# A watchdog TERMed just before it forked its `sleep` finished the fork and
# left the sleep behind: (e)'s `elapsed=0s watchdog-sleeps=1`. One TERMed in
# its first instructions ran the harness's own EXIT trap, whose harness_cleanup
# removed the scratch directory, and 1b then found it gone. Neither window can
# be hit on demand, so here the watchdog gets a TERM trap doing what each did:
# (g) forks a sleep and exits, (h) removes a directory and exits. (i) is
# macOS's own way to the first: a child forked as the group's KILL goes out
# can miss it, which the fixture stands in for by KILLing the watchdog's pid
# alone, sparing its sleep. bounded leaves no effect of any; the controls, the
# former bounded (TERM, no second KILL) for (g) and (h) and bounded without
# its second KILL for (i), leave each, so every oracle is seen to catch its
# event rather than pass for want of one.
leg_1c() {
local why sedf ready victim t0 rc el left fence
local g_label="bounded (g): a watchdog that forks on TERM leaves nothing behind"
local h_label="bounded (h): a watchdog that removes a directory on TERM removes nothing"
local i_label="bounded (i): a member the watchdog's KILL missed is KILLed before the return"
why=$(fixture_create "$TMP/acting-watchdog.sh") || { harness_abandon "$why"; return; }
sedf="$TMP/acting-watchdog.sed"
# Every copy: the watchdog, which opens `( sleep "$secs"; ...`, first stands
# its TERM trap up and then a ready file, so no signal lands before the trap.
printf '%s\n' 's/^\( *( \)sleep "\$secs";/\1trap "$WATCHDOG_ON_TERM" TERM; : >"$WATCHDOG_READY"; sleep "$secs";/' >"$sedf.ready"
# The former bounded's TERM of its watchdog; the pid-only KILL that spares
# the watchdog's group; and no second KILL.
printf '%s\n' 's/kill -KILL -- -"\$watchdog" 2>\/dev\/null; wait/kill -TERM -- -"$watchdog" 2>\/dev\/null; wait/' >"$sedf.term"
printf '%s\n' 's/kill -KILL -- -"\$watchdog" 2>\/dev\/null; wait/kill -KILL "$watchdog" 2>\/dev\/null; wait/' >"$sedf.spare"
printf '%s\n' '/while group_alive "\$watchdog"/,/^ *done$/d' >"$sedf.once"
variant() { # NAME SED_FILE...: bounded renamed NAME, with SED_FILEs applied
  local name=$1 f args=()
  shift
  for f in "$@"; do args+=(-f "$f"); done
  sed -n '/^bounded() {/,/^}/p' "$HOOK_SRC" | sed -e "s/^bounded() {/$name() {/" "${args[@]}"
}
{ sed -n '/^group_alive() {/,/^}/p' "$GROUP_SRC"
  variant acting_bounded "$sedf.ready"
  variant acting_former "$sedf.ready" "$sedf.term" "$sedf.once"
  variant acting_spared "$sedf.ready" "$sedf.spare"
  variant acting_spared_once "$sedf.ready" "$sedf.spare" "$sedf.once"
} >"$TMP/acting-watchdog.sh"
# Each edit took where it should, and only there.
fn_count() { sed -n "/^$1() {/,/^}/p" "$TMP/acting-watchdog.sh" | grep -cF -- "$2"; }
if ! head -n1 "$TMP/acting-watchdog.sh" | grep -qF 'group_alive() {' \
   || [ "$(grep -c 'WATCHDOG_READY' "$TMP/acting-watchdog.sh")" != 4 ] \
   || [ "$(fn_count acting_bounded 'kill -KILL -- -"$watchdog"')" != 2 ] \
   || [ "$(fn_count acting_former 'kill -TERM -- -"$watchdog"')" != 1 ] \
   || [ "$(fn_count acting_former 'group_alive "$watchdog"')" != 0 ] \
   || [ "$(fn_count acting_spared 'kill -KILL "$watchdog"')" != 1 ] \
   || [ "$(fn_count acting_spared 'group_alive "$watchdog"')" != 1 ] \
   || [ "$(fn_count acting_spared_once 'group_alive "$watchdog"')" != 0 ]; then
  harness_abandon "the acting-watchdog fixture did not take on bounded in $HOOK_SRC: its watchdog no longer opens with \`( sleep \"\$secs\";\`, or it no longer KILLs the watchdog's group and then KILLs again \`while group_alive \"\$watchdog\"\`"
  return
fi
# shellcheck disable=SC1090
. "$TMP/acting-watchdog.sh"
ready="$TMP/watchdog-ready"
victim="$TMP/watchdog-victim"
acting_command() { # the command bounded runs: returns once the watchdog's sleep is up
  # The ready file says the TERM trap stands; the watchdog's own `sleep` then
  # has to be seen exec'd, or a pid-only KILL could land before there is a
  # child to spare. 43: no trap, 44: no sleep, either way nothing was tested.
  local i=0
  while [ ! -e "$ready" ] && [ "$i" -lt 200 ]; do sleep 0.05; i=$((i + 1)); done
  [ -e "$ready" ] || return 43
  i=0
  while [ "$(survivors "$D_FENCE")" = 0 ] && [ "$i" -lt 200 ]; do sleep 0.05; i=$((i + 1)); done
  [ "$(survivors "$D_FENCE")" != 0 ] || return 44
  return 42
}
acting_run() { # FUNCTION ON_TERM: rc, el
  rm -f "$ready"
  t0=$SECONDS
  WATCHDOG_ON_TERM=$2 WATCHDOG_READY=$ready WATCHDOG_VICTIM=$victim \
    "$1" "$D_FENCE" acting_command >/dev/null 2>&1
  rc=$?; el=$((SECONDS - t0))
}
acting_detail() { # what one run left, for a FAIL's detail
  case $rc in
    43) printf 'the watchdog never stood its TERM trap up (no %s), so nothing was tested' "$ready" ;;
    44) printf 'the watchdog never ran its sleep %s, so nothing was tested' "$D_FENCE" ;;
    *) printf 'rc=%s elapsed=%ss (want 42, ~0s); %s' "$rc" "$el" "$1" ;;
  esac
}
reap_left() { # kill what a case left, so the next one starts from an empty census
  local d
  for d in "$D_LATE" "$D_FENCE"; do
    # shellcheck disable=SC2046
    kill -KILL $(sleep_pids "$d") 2>/dev/null
    [ "$(settled_survivors "$d")" = 0 ] ||
      report 1 "bounded (g)-(i): a case's leftover sleep $d could not be reaped" "the next case's census would count it"
  done
}
appeared() { # DURATION: the count of live `sleep DURATION`, waiting up to 2s for one
  local i n
  for i in 1 2 3 4 5 6 7 8 9 10; do
    n="$(survivors "$1")"
    [ "$n" = 0 ] || break
    sleep 0.2
  done
  printf '%s\n' "$n"
}
late="sleep $D_LATE >/dev/null 2>&1 </dev/null & exit 0"
# (g): the sleep a TERMed watchdog forks.
acting_run acting_bounded "$late"
left="$(settled_survivors "$D_LATE")"; fence="$(settled_survivors "$D_FENCE")"
if [ "$rc" = 42 ] && [ "$el" -le 3 ] && [ "$left" = 0 ] && [ "$fence" = 0 ]; then
  report 0 "$g_label"
else
  report 1 "$g_label" "$(acting_detail "late sleeps=$left watchdog sleeps=$fence")"
fi
reap_left
acting_run acting_former "$late"
left="$(appeared "$D_LATE")"   # the trap's child may not have exec'd yet
if [ "$rc" = 42 ] && [ "$left" = 1 ]; then
  report 0 "$g_label -- control: the former bounded leaves the late sleep"
else
  report 1 "$g_label -- control: the former bounded leaves the late sleep" \
    "$(acting_detail "late sleeps=$left (want 1): the oracle saw nothing to catch")"
fi
reap_left
# (h): the directory a TERMed watchdog removes, standing in for the scratch.
mkdir -p "$victim"
acting_run acting_bounded 'rm -rf "$WATCHDOG_VICTIM"; exit 0'
if [ "$rc" = 42 ] && [ -d "$victim" ]; then
  report 0 "$h_label"
else
  report 1 "$h_label" "$(acting_detail "$victim $([ -d "$victim" ] && echo present || echo removed)")"
fi
mkdir -p "$victim"
acting_run acting_former 'rm -rf "$WATCHDOG_VICTIM"; exit 0'
if [ "$rc" = 42 ] && [ ! -d "$victim" ]; then
  report 0 "$h_label -- control: the former bounded lets it go"
else
  report 1 "$h_label -- control: the former bounded lets it go" \
    "$(acting_detail "$victim still present (want removed): the oracle saw nothing to catch")"
fi
reap_left
# (i): the watchdog's own sleep, spared by the first KILL.
acting_run acting_spared ':'
fence="$(settled_survivors "$D_FENCE")"
if [ "$rc" = 42 ] && [ "$el" -le 3 ] && [ "$fence" = 0 ]; then
  report 0 "$i_label"
else
  report 1 "$i_label" "$(acting_detail "watchdog sleeps=$fence")"
fi
reap_left
acting_run acting_spared_once ':'
fence="$(settled_survivors "$D_FENCE")"
if [ "$rc" = 42 ] && [ "$fence" = 1 ]; then
  report 0 "$i_label -- control: without the second KILL it survives"
else
  report 1 "$i_label -- control: without the second KILL it survives" \
    "$(acting_detail "watchdog sleeps=$fence (want 1): the oracle saw nothing to catch")"
fi
reap_left
}
harness_leg_run '1c: a watchdog that a signal does not simply end leaves nothing behind' leg_1c

# ---------------------------------------------------------------------------
# Shared machinery for the hook-invoking legs
# ---------------------------------------------------------------------------
# A PATH with no opam on it: the hook then stops right after the section under
# test ("=== stopped: opam required ==="), so no run of it can pin packages or
# otherwise disturb this machine's opam state.
# Everything the hook can REACH before that stop, not merely enough to get it
# started: `group_alive` shells out to `ps` and `awk` wherever there is no
# /proc, so a farm without them would send every hook run on this PATH down the
# bare-signal fallback and quietly stop exercising the code this change adds.
# A missing tool is fatal rather than skipped, for the same reason.
BIN="$TMP/bin"
mkdir -p "$BIN"
missing_tools=""
for tool in git env sh sleep basename dirname tr grep sed cat ps awk; do
  p="$(command -v "$tool" 2>/dev/null)" || { missing_tools="$missing_tools $tool"; continue; }
  ln -sf "$p" "$BIN/$tool"
done
if [ -n "$missing_tools" ]; then
  echo "these tools the hook can reach are not on PATH:$missing_tools" >&2; exit 2
fi
if PATH="$BIN" command -v opam >/dev/null 2>&1; then
  echo "sanitised PATH still resolves opam; refusing to run the hook" >&2; exit 2
fi

FAKEHOME="$TMP/home"; mkdir -p "$FAKEHOME"
RUN_ENV=()
RUN_PATH="$BIN"

# run_hook CLONE OUTFILE [HOOK]: run HOOK (default: CLONE's own copy) with CLONE
# as the current directory, as a session starting there runs it (extra env
# comes from the RUN_ENV array).
run_hook() {
  local clone="$1" out="$2" hook="${3:-$1/scripts/setup-ocaml-env.sh}"
  ( cd "$clone" && env -i \
      HOME="$FAKEHOME" PATH="$RUN_PATH" \
      GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null \
      ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
      "$BASH_BIN" "$hook" ) >"$out" 2>&1
  # Every run must have reached (and passed) the section under test. Without
  # this, a hook that died earlier would make the absence assertions pass.
  if ! grep -qF 'stopped: opam required' "$out"; then
    report 1 "harness: hook run in $(basename "$clone") reached the opam stop" \
      "output was: $(tr '\n' '|' <"$out")"
  fi
  RUN_ENV=()
  RUN_PATH="$BIN"
}

has() { grep -qF -- "$2" "$1"; }

# The setup commands need the same isolation as the hook runs, not just the
# same identity: a global `protocol.file.allow=never` would fail every local
# clone below, and a global `core.hooksPath` could reject or rewrite the
# synthetic commits — either way the harness would fail somewhere upstream of
# the thing it is testing, and say so misleadingly.
# The setup commands run in a CLEAN environment, the same way the hook runs do,
# rather than with known-bad variables subtracted one at a time. Subtraction was
# tried twice and was wrong twice: first the config files alone, which left
# GIT_DIR and its kin pointing git at a real repository REGARDLESS of `-C`
# (verified: with GIT_DIR exported, `git -C other config user.name X` writes
# into the GIT_DIR repo); then `git rev-parse --local-env-vars`, which does not
# list GIT_ALLOW_PROTOCOL, so an inherited transport policy without `file` still
# failed every local clone below. The set of variables git reads is not a list
# this harness can keep, so it keeps none of them: `env -i`, plus exactly what
# the commands need. PATH must survive for `env` to find git at all.
git_q() { env -i PATH="$PATH" HOME="$FAKEHOME" TMPDIR="$TMP" \
              GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null \
          git -c advice.detachedHead=false -c init.defaultBranch=master \
              -c user.name=test -c user.email=test@example.invalid \
              -c commit.gpgsign=false "$@"; }

# ---------------------------------------------------------------------------
# Leg 2: counting
# ---------------------------------------------------------------------------
leg_2() {
ORIGIN="$TMP/origin"
mkdir -p "$ORIGIN"
git_q -C "$ORIGIN" init -q
for n in 1 2 3 4 5 6 7 8 9 10; do
  echo "$n" >"$ORIGIN/f"
  git_q -C "$ORIGIN" add f
  git_q -C "$ORIGIN" commit -q -m "c$n"
done
# A second branch at a different commit, for leg (f) to seed FETCH_HEAD from.
git_q -C "$ORIGIN" branch side master~7

new_clone() { # new_clone NAME -> path of a fresh clone carrying the working-tree hook
  local d="$TMP/$1"
  rm -rf "$d"
  git_q clone -q "$ORIGIN" "$d"
  git_q -C "$d" config advice.detachedHead false
  git_q -C "$d" config user.name test
  git_q -C "$d" config user.email test@example.invalid
  mkdir -p "$d/scripts"
  cp "$HOOK_SRC" "$d/scripts/setup-ocaml-env.sh"
  stage_sourced "$HOOK_SRC" "$d" || exit 2
  printf '%s\n' "$d"
}

# (a) behind only -> the merge --ff-only recovery.
c="$(new_clone c-behind)"
git_q -C "$c" checkout -q --detach refs/remotes/origin/master~5
run_hook "$c" "$TMP/out-behind"
if has "$TMP/out-behind" 'WARNING HEAD is 5 commit(s) behind origin/master' \
   && has "$TMP/out-behind" 'recover with: git merge --ff-only refs/remotes/origin/master'; then
  report 0 "count (a): 5 behind, 0 ahead -> WARNING + merge --ff-only recovery"
else
  report 1 "count (a): 5 behind, 0 ahead -> WARNING + merge --ff-only recovery" \
    "$(tr '\n' '|' <"$TMP/out-behind")"
fi

# (b) behind and ahead -> the rebase recovery, with the replay count.
c="$(new_clone c-diverged)"
git_q -C "$c" checkout -q --detach refs/remotes/origin/master~5
git_q -C "$c" commit -q --allow-empty -m local1
git_q -C "$c" commit -q --allow-empty -m local2
run_hook "$c" "$TMP/out-diverged"
if has "$TMP/out-diverged" 'WARNING HEAD is 5 commit(s) behind origin/master' \
   && has "$TMP/out-diverged" 'recover with: git rebase refs/remotes/origin/master  (2 local commit(s) to replay)'; then
  report 0 "count (b): 5 behind, 2 ahead -> rebase recovery naming the 2 local commits"
else
  report 1 "count (b): 5 behind, 2 ahead -> rebase recovery naming the 2 local commits" \
    "$(tr '\n' '|' <"$TMP/out-diverged")"
fi

# (c) up to date.
c="$(new_clone c-current)"
run_hook "$c" "$TMP/out-current"
if has "$TMP/out-current" '  ok    up to date with origin/master' \
   && ! has "$TMP/out-current" 'WARNING'; then
  report 0 "count (c): up to date -> 'ok    up to date with origin/master'"
else
  report 1 "count (c): up to date -> 'ok    up to date with origin/master'" \
    "$(tr '\n' '|' <"$TMP/out-current")"
fi

# (d) fetch failure still counts, against the last successful fetch. The clone
#     already holds an origin/master from cloning; the origin URL is then
#     switched to https and pointed at a dead proxy.
c="$(new_clone c-offline)"
git_q -C "$c" checkout -q --detach refs/remotes/origin/master~5
git_q -C "$c" remote set-url origin https://example.invalid/ocannl.git
RUN_ENV=(https_proxy=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 ALL_PROXY=http://127.0.0.1:9)
run_hook "$c" "$TMP/out-offline"
if has "$TMP/out-offline" '  skip  fetching origin/master failed (offline?)' \
   && has "$TMP/out-offline" 'WARNING HEAD is 5 commit(s) behind origin/master (as of the last successful fetch)'; then
  report 0 "count (d): failed fetch -> skip, then the count as of the last successful fetch"
else
  report 1 "count (d): failed fetch -> skip, then the count as of the last successful fetch" \
    "$(tr '\n' '|' <"$TMP/out-offline")"
fi

# (e) a local branch AND a tag both called `origin/master`, at a different
#     commit, must not be read in place of the tracking ref.
c="$(new_clone c-ambiguous)"
git_q -C "$c" checkout -q --detach refs/remotes/origin/master~5
git_q -C "$c" branch origin/master refs/remotes/origin/master~3
git_q -C "$c" tag origin/master refs/remotes/origin/master~3
run_hook "$c" "$TMP/out-ambiguous"
if has "$TMP/out-ambiguous" 'WARNING HEAD is 5 commit(s) behind origin/master' \
   && ! has "$TMP/out-ambiguous" 'HEAD is 3 commit(s) behind'; then
  report 0 "count (e): a branch and a tag named origin/master do not change the count"
else
  report 1 "count (e): a branch and a tag named origin/master do not change the count" \
    "$(tr '\n' '|' <"$TMP/out-ambiguous")"
fi

# (f) the probe must leave FETCH_HEAD byte-identical (--no-write-fetch-head):
#     someone may be keeping it for a later `git merge FETCH_HEAD`.
#     FETCH_HEAD is seeded from `side`, NOT from master: seeded from master the
#     hook's own fetch would write back the very same line, and the comparison
#     could not tell "did not write" from "wrote the same thing" — which is
#     exactly how this leg first shipped, passing against a hook with
#     `--no-write-fetch-head` removed.
c="$(new_clone c-fetchhead)"
git_q -C "$c" fetch -q origin side
master_sha="$(git_q -C "$c" rev-parse refs/remotes/origin/master 2>/dev/null || true)"
seeded_sha="$(head -n1 "$c/.git/FETCH_HEAD" 2>/dev/null | cut -f1)"
if [ ! -s "$c/.git/FETCH_HEAD" ]; then
  report 1 "count (f): FETCH_HEAD is byte-identical across a run" \
    "the setup fetch wrote no FETCH_HEAD, so there is nothing to compare"
elif [ -z "$master_sha" ] || [ "$seeded_sha" = "$master_sha" ]; then
  report 1 "count (f): FETCH_HEAD is byte-identical across a run" \
    "seeded FETCH_HEAD already names master ($seeded_sha) — the leg cannot discriminate"
else
  cp "$c/.git/FETCH_HEAD" "$TMP/fetch-head.before"
  run_hook "$c" "$TMP/out-fetchhead"
  if cmp -s "$TMP/fetch-head.before" "$c/.git/FETCH_HEAD"; then
    report 0 "count (f): FETCH_HEAD is byte-identical across a run"
  else
    report 1 "count (f): FETCH_HEAD is byte-identical across a run" \
      "before: $(cat "$TMP/fetch-head.before") / after: $(cat "$c/.git/FETCH_HEAD")"
  fi
fi

# (g) no `origin` remote: the section prints nothing at all.
c="$(new_clone c-noremote)"
git_q -C "$c" remote remove origin
run_hook "$c" "$TMP/out-noremote"
if ! grep -q 'origin/master' "$TMP/out-noremote"; then
  report 0 "count (g): no origin remote -> the section prints nothing"
else
  report 1 "count (g): no origin remote -> the section prints nothing" \
    "$(tr '\n' '|' <"$TMP/out-noremote")"
fi
}
harness_leg_run '2: counting behind and ahead of origin/master' leg_2

# ---------------------------------------------------------------------------
# Leg 3: SSH launcher gating
# ---------------------------------------------------------------------------
leg_3() {
# A logging fake launcher over an ssh:// origin answers two questions per case:
# WHICH program git ended up invoking, and whether the OpenSSH options were
# appended to it. The options are only correct where OpenSSH is certain.
#
# The cases are launched concurrently and joined once: each has its own clone,
# log, launcher directory and output file, so nothing is shared but the machine.
# They used to have no choice — every one of them cost the full 30s bound,
# because git's ssh child was still a zombie in the process group when `bounded`
# tested it for emptiness. `bounded` now waits for the group to drain, which
# leg 1 (f) pins, and these are quick; running them together is just cheap.
# Spelled out here rather than read from the hook: a harness that took the list
# from the thing under test would follow a regression instead of catching it.
# The hook's own spelling is pinned by the leg below, so adding or removing an
# option there fails loudly instead of silently narrowing what these legs check.
SSH_OPT_BUNDLE="BatchMode=yes ConnectTimeout=10 ServerAliveInterval=5 ServerAliveCountMax=2"
ssh_opts_line=""
for opt in $SSH_OPT_BUNDLE; do ssh_opts_line="$ssh_opts_line -o $opt"; done
if grep -qF -- "ssh_opts=\"${ssh_opts_line# }\"" "$HOOK_SRC"; then
  report 0 "ssh (0): the hook appends exactly the bundle these legs assert on"
else
  report 1 "ssh (0): the hook appends exactly the bundle these legs assert on" \
    "hook has: $(grep -n 'ssh_opts=' "$HOOK_SRC" | tr -d '\n')"
fi

# The fake launchers must sit at a SHELL-SAFE path — no whitespace, and nothing
# a shell would rewrite ($ ` \ ' " ; & | etc). GIT_SSH_COMMAND and
# core.sshCommand are shell COMMAND STRINGS, so git splits them on whitespace,
# and the hook reads the first word to decide whether the program is OpenSSH.
# Quoting the path would satisfy git and defeat that read — the hook would see
# `'"'"'/tmp/ocannl` and decline to append, which is its documented, deliberate
# behaviour for a launcher it cannot identify, not something for the harness to
# work around. So with a TMPDIR containing spaces the fakes go somewhere else,
# and if there is nowhere, these legs say so once instead of failing fifteen
# times over while appearing to test launcher gating.
# Whitespace was only the first way this bites: TMPDIR='/tmp/ocannl-$x' has none
# and still breaks, because `$x` is expanded by the shell git runs the launcher
# through. So the test is a WHITELIST of characters that survive a shell
# unchanged, not a blacklist of the ones already seen to fail.
shell_safe_path() { # shell_safe_path PATH -> 0 if a shell leaves it alone
  case "$1" in
    ""|*[!A-Za-z0-9._/+-]*) return 1 ;;
    *) return 0 ;;
  esac
}
LAUNCH_ROOT="$TMP/launchers"
if ! shell_safe_path "$LAUNCH_ROOT"; then
  LAUNCH_ROOT="$(mktemp -d /tmp/ocannl-ssh-launchers.XXXXXX 2>/dev/null)" || LAUNCH_ROOT=""
  shell_safe_path "$LAUNCH_ROOT" || LAUNCH_ROOT=""
fi
if [ -z "$LAUNCH_ROOT" ]; then
  SKIP_SSH=1
  report 1 "ssh: the launcher-gating legs need a shell-safe directory for the fakes" \
    "TMPDIR holds characters a shell would rewrite and /tmp is unusable; these legs did not run"
else
  SKIP_SSH=0
fi

SSH_BASE="$TMP/ssh-base"
mkdir -p "$SSH_BASE/scripts"
stage_sourced "$HOOK_SRC" "$SSH_BASE" ||
  { harness_abandon "cannot stage the hook's sources into $SSH_BASE"; return; }
git_q -C "$SSH_BASE" init -q
git_q -C "$SSH_BASE" commit -q --allow-empty -m base
git_q -C "$SSH_BASE" remote add origin ssh://git@example.invalid/x.git

CASEDIR=""; CASELOG=""; LAUNCHER=""
ssh_prepare() { # ssh_prepare SLUG LAUNCHER_BASENAME -- sets CASEDIR/CASELOG/LAUNCHER
  [ "$SKIP_SSH" = 0 ] || return 0
  CASEDIR="$TMP/ssh-$1"
  CASELOG="$TMP/ssh-$1.log"
  rm -rf "$CASEDIR"
  cp -r "$SSH_BASE" "$CASEDIR"
  cp "$HOOK_SRC" "$CASEDIR/scripts/setup-ocaml-env.sh"
  : >"$CASELOG"
  mkdir -p "$LAUNCH_ROOT/$1"
  LAUNCHER="$(ssh_launcher "$1" "$2")"
}

sq() { # sq WORD -> WORD as a single-quoted shell literal, safe to embed in source
  local w="$1"
  w="${w//\'/\'\\\'\'}"
  printf "'%s'" "$w"
}

ssh_launcher() { # ssh_launcher SLUG BASENAME -> path of a fake logging into that case's log
  local p="$LAUNCH_ROOT/$1/$2"
  # Program and arguments are logged as two TAB-separated fields, not as one
  # space-joined line: a TMPDIR containing whitespace makes "$0 $*" ambiguous,
  # and the reader would take the first word of the PATH as the program.
  #
  # The log path is embedded as a single-quoted shell LITERAL, not interpolated
  # into double quotes: this is generated shell source, so a `$` or a backtick
  # in TMPDIR would otherwise be expanded when the launcher runs and every log
  # would come out empty. (The launcher's own path cannot be quoted the same
  # way — see the LAUNCH_ROOT note above for why that one is solved by choosing
  # a safe path instead.)
  { printf '#!/bin/sh\n'
    printf 'printf "%%s\\t%%s\\n" "$0" "$*" >> %s\n' "$(sq "$TMP/ssh-$1.log")"
    printf 'exit 255\n'
  } >"$p"
  chmod +x "$p"
  printf '%s\n' "$p"
}


SSH_SLUGS=(); SSH_LABELS=(); SSH_PROGS=(); SSH_OPTS=()
ssh_launch() { # ssh_launch SLUG LABEL EXPECTED_PROGRAM_BASENAME yes|no
  if [ "$SKIP_SSH" != 0 ]; then RUN_ENV=(); RUN_PATH="$BIN"; return 0; fi
  SSH_SLUGS+=("$1"); SSH_LABELS+=("$2"); SSH_PROGS+=("$3"); SSH_OPTS+=("$4")
  local clone="$TMP/ssh-$1"
  ( cd "$clone" && env -i \
      HOME="$FAKEHOME" PATH="$RUN_PATH" \
      GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null \
      ${RUN_ENV[@]+"${RUN_ENV[@]}"} \
      "$BASH_BIN" "$clone/scripts/setup-ocaml-env.sh" ) >"$TMP/out-ssh-$1" 2>&1 &
  RUN_ENV=()
  RUN_PATH="$BIN"
}

# Options appended: GIT_SSH_COMMAND whose program is `ssh`.
ssh_prepare cmd-ssh ssh
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cmd-ssh "ssh (1): GIT_SSH_COMMAND named ssh -> options appended" ssh yes

# Options appended: core.sshCommand whose program is `ssh`.
ssh_prepare cfg-ssh ssh
git_q -C "$CASEDIR" config core.sshCommand "$LAUNCHER"
ssh_launch cfg-ssh "ssh (2): core.sshCommand named ssh -> options appended" ssh yes

# Options appended: nothing configured, so git's default `ssh` off PATH.
ssh_prepare path-ssh ssh
RUN_PATH="$LAUNCH_ROOT/path-ssh:$BIN"
ssh_launch path-ssh "ssh (3): PATH default ssh -> options appended" ssh yes

# Options appended: an `ssh.exe` basename is OpenSSH too (Git for Windows).
ssh_prepare cmd-sshexe ssh.exe
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cmd-sshexe "ssh (4): GIT_SSH_COMMAND named ssh.exe -> options appended" ssh.exe yes

# Options NOT appended: a custom wrapper name, variant unknown.
ssh_prepare cmd-wrapper my-ssh-wrapper
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cmd-wrapper "ssh (5): custom wrapper name -> options NOT appended" my-ssh-wrapper no

# Options NOT appended: plink and its kin.
ssh_prepare cmd-plink plink
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cmd-plink "ssh (6): plink -> options NOT appended" plink no

ssh_prepare cmd-tortoise tortoiseplink
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cmd-tortoise "ssh (7): tortoiseplink -> options NOT appended" tortoiseplink no

ssh_prepare cmd-putty putty
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cmd-putty "ssh (8): putty -> options NOT appended" putty no

# Options NOT appended: ssh.variant=simple, even for a launcher named ssh.
ssh_prepare cfg-simple ssh
git_q -C "$CASEDIR" config ssh.variant simple
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
ssh_launch cfg-simple "ssh (9): ssh.variant=simple -> options NOT appended" ssh no

# Options NOT appended: GIT_SSH is a program, not a shell string — declined on
# the mechanism, not the name, so this fake is deliberately called `ssh`.
ssh_prepare env-gitssh ssh
RUN_ENV=(GIT_SSH="$LAUNCHER")
ssh_launch env-gitssh "ssh (10): GIT_SSH program named ssh -> options NOT appended" ssh no

# GIT_SSH_VARIANT outranks ssh.variant, and an explicit `ssh` variant is enough
# even for a custom program name.
ssh_prepare variant-override my-ssh-wrapper
git_q -C "$CASEDIR" config ssh.variant simple
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER" GIT_SSH_VARIANT=ssh)
ssh_launch variant-override \
  "ssh (11): GIT_SSH_VARIANT=ssh outranks ssh.variant=simple -> options appended" my-ssh-wrapper yes

# Git's own precedence GIT_SSH_COMMAND > core.sshCommand > GIT_SSH survives the
# probe: three launchers with distinct names, one dropped per case. Custom names
# throughout, so the script appends nothing and cannot itself be the reason a
# given launcher won.
ssh_prepare prec-cmd ssh-a
git_q -C "$CASEDIR" config core.sshCommand "$(ssh_launcher prec-cmd ssh-b)"
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER" GIT_SSH="$(ssh_launcher prec-cmd ssh-c)")
ssh_launch prec-cmd "ssh (12): GIT_SSH_COMMAND beats core.sshCommand and GIT_SSH" ssh-a no

ssh_prepare prec-cfg ssh-b
git_q -C "$CASEDIR" config core.sshCommand "$LAUNCHER"
RUN_ENV=(GIT_SSH="$(ssh_launcher prec-cfg ssh-c)")
ssh_launch prec-cfg "ssh (13): core.sshCommand beats GIT_SSH" ssh-b no

ssh_prepare prec-env ssh-c
RUN_ENV=(GIT_SSH="$LAUNCHER")
ssh_launch prec-env "ssh (14): GIT_SSH is used when nothing outranks it" ssh-c no

wait

i=0
while [ "$i" -lt "${#SSH_SLUGS[@]}" ]; do
  slug="${SSH_SLUGS[$i]}"; label="${SSH_LABELS[$i]}"
  want_prog="${SSH_PROGS[$i]}"; want_opts="${SSH_OPTS[$i]}"
  log="$TMP/ssh-$slug.log"; out="$TMP/out-ssh-$slug"
  i=$((i + 1))
  if ! grep -qF 'stopped: opam required' "$out"; then
    report 1 "$label" "the hook did not reach the opam stop: $(tr '\n' '|' <"$out")"
    continue
  fi
  # Git probes an unrecognised launcher with `-G` to detect its variant; that
  # line is not the fetch invocation, so it is filtered out.
  line="$(grep -vE '(^|[ 	])-G([ 	]|$)' "$log" | head -n1)"
  if [ -z "$line" ]; then
    report 1 "$label" "no ssh launcher invocation logged (raw log: $(tr '\n' '|' <"$log"))"
    continue
  fi
  prog="${line%%	*}"          # first TAB-separated field: the program
  prog="$(basename "$prog")"
  line="${line#*	}"             # the rest: the arguments as git passed them
  # Classified on the WHOLE bundle, not on BatchMode alone: an option silently
  # dropped from the hook, or one leaking onto a launcher that must not get it,
  # is exactly the regression that puts the long startup stalls back.
  seen=""; absent=""
  for opt in $SSH_OPT_BUNDLE; do
    case "$line" in
      *"-o $opt"*) seen="$seen $opt" ;;
      *) absent="$absent $opt" ;;
    esac
  done
  if [ "$want_opts" = yes ]; then opts_ok="$absent"; else opts_ok="$seen"; fi
  if [ "$prog" = "$want_prog" ] && [ -z "$opts_ok" ]; then
    report 0 "$label"
  elif [ "$prog" != "$want_prog" ]; then
    report 1 "$label" "invoked '$prog', wanted '$want_prog'; line: $line"
  elif [ "$want_opts" = yes ]; then
    report 1 "$label" "options missing:$absent; line: $line"
  else
    report 1 "$label" "options wrongly appended:$seen; line: $line"
  fi
done

# The symptom all of that is for, measured end to end: a failing ssh fetch must
# come back promptly. Run serially and timed — the cases above run concurrently,
# which is exactly what makes their wall clock unusable as evidence.
#
# Weaker than leg 1 (f) on purpose, and it does not replace it. Where the ssh
# child's zombie is reaped promptly this is a RACE: degrading `group_alive` back
# to a bare `kill -0` was measured passing here, the few microseconds of the
# function call being enough to win it, while leg (f) reddened. So a pass here
# is not evidence the group check is sound; a failure is evidence it is not, and
# on a PID 1 that does not reap — where the misreading is permanent rather than
# raced — this is the leg that reports the 30s stall as a stall.
if [ "$SKIP_SSH" = 0 ]; then
ssh_prepare timing ssh
RUN_ENV=(GIT_SSH_COMMAND="$LAUNCHER")
t0=$SECONDS
run_hook "$CASEDIR" "$TMP/out-ssh-timing"
el=$((SECONDS - t0))
if [ "$el" -le 10 ]; then
  report 0 "ssh (15): a failing ssh fetch returns well inside the 30s bound (${el}s)"
else
  report 1 "ssh (15): a failing ssh fetch returns well inside the 30s bound" \
    "took ${el}s — the group check is counting the ssh child's zombie as work again"
fi
fi
}
harness_leg_run '3: SSH launcher gating' leg_3

# ---------------------------------------------------------------------------
# Leg 4: sourcing
# ---------------------------------------------------------------------------
# Workers `source` the hook from zsh, where `status` is a read-only special
# parameter, and a sourced `exit` closes the caller's shell. The hook hands
# itself to a bash child whenever bash is not executing it; this leg sources it
# from zsh and bash and executes it with zsh, each time on the opam-free PATH,
# so the run ends at the opam stop -- `exit 0`, the very exit that would close a
# sourcing shell -- and asserts that the caller ran on, saw that status, and
# printed no read-only error. Two mutants of the hook, with the hand-off
# removed and with `status` also restored, are the negative controls: each
# fails the same check the shipping hook passes. zsh runs with -f, so the
# fake home's absent startup files are not what the leg depends on.
leg_4() {
local SRC_BIN="$TMP/bin-source" zsh_bin control
mkdir -p "$SRC_BIN"
cp -R "$BIN/." "$SRC_BIN/"
# The hand-off finds bash on PATH, as it would anywhere.
ln -sf "$BASH_BIN" "$SRC_BIN/bash"
zsh_bin="$(command -v zsh 2>/dev/null || true)"
[ -z "$zsh_bin" ] || ln -sf "$zsh_bin" "$SRC_BIN/zsh"

# One fixture per hook variant: an origin-less repository, so the staleness
# section fetches nothing, holding the variant and the helpers it sources.
src_fixture() { # NAME HOOK_FILE -> path
  local d="$TMP/src-$1"
  rm -rf "$d"; mkdir -p "$d/scripts"
  git_q -C "$d" init -q
  cp "$2" "$d/scripts/setup-ocaml-env.sh"
  stage_sourced "$2" "$d" || exit 2
  printf '%s\n' "$d"
}
# src_run FIXTURE OUTFILE SHELL_ARGV... -- run in FIXTURE with the sanitised
# environment; OUTFILE gets stdout+stderr and then `outer rc=N`.
src_run() {
  local d="$1" out="$2" rc=0
  shift 2
  ( cd "$d" && env -i HOME="$FAKEHOME" PATH="$SRC_BIN" \
      GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null \
      "$@" ) >"$out" 2>&1 || rc=$?
  printf 'outer rc=%s\n' "$rc" >>"$out"
}
SURVIVE='source scripts/setup-ocaml-env.sh; echo "survived rc=$?"'
# src_ok OUTFILE -> 0 when the caller survived, saw the opam stop's status 0,
# and nothing complained of a read-only variable.
src_ok() {
  has "$1" '=== stopped: opam required ===' && has "$1" 'survived rc=0' &&
    ! grep -qi 'read-only variable\|readonly variable' "$1"
}
src_report() { # LABEL OUTFILE
  if src_ok "$2"; then report 0 "$1"
  else report 1 "$1" "output was: $(tr '\n' '|' <"$2")"; fi
}
# src_control LABEL OUTFILE EXTRA_GREP -- a mutant must fail src_ok, and for
# the reason named (EXTRA_GREP present in its output; empty: no `survived`).
src_control() {
  if src_ok "$2"; then
    report 1 "negative control: $1" "the mutant passed: $(tr '\n' '|' <"$2")"
  elif [ -n "$3" ] && ! grep -qi -- "$3" "$2"; then
    report 1 "negative control: $1" "failed without printing /$3/: $(tr '\n' '|' <"$2")"
  elif [ -z "$3" ] && grep -qF 'survived' "$2"; then
    report 1 "negative control: $1" "failed, but the caller survived: $(tr '\n' '|' <"$2")"
  else
    report 0 "negative control: $1"
  fi
}

ship="$(src_fixture ship "$HOOK_SRC")"
# The mutants. Each must really differ from the hook, or its control would
# pass vacuously.
sed '/^# --- sourced, or read by zsh/,/^fi$/d' "$HOOK_SRC" >"$TMP/hook-noguard.sh"
sed 's/setup_status/status/g' "$TMP/hook-noguard.sh" >"$TMP/hook-status.sh"
if grep -q 'ZSH_EVAL_CONTEXT' "$TMP/hook-noguard.sh" || ! grep -q 'ZSH_EVAL_CONTEXT' "$HOOK_SRC" ||
   ! grep -q '^status=0$' "$TMP/hook-status.sh"; then
  report 1 "sourcing: the mutants remove the hand-off (and restore \`status\`)" \
    "the hook's hand-off block or its setup_status counter is no longer spelled as this leg expects"
  return 0
fi
noguard="$(src_fixture noguard "$TMP/hook-noguard.sh")"
statusv="$(src_fixture status "$TMP/hook-status.sh")"

src_run "$ship" "$TMP/out-src-bash" bash -c "$SURVIVE"
src_report "sourcing (a): sourced from bash, the caller survives the hook's exit" "$TMP/out-src-bash"
src_run "$noguard" "$TMP/out-src-bash-noguard" bash -c "$SURVIVE"
src_control "sourcing (a): without the hand-off, bash's caller dies" "$TMP/out-src-bash-noguard" ""

if [ -z "$zsh_bin" ]; then
  skip "sourcing (b-d): zsh legs" "no zsh on PATH"
  return 0
fi
src_run "$ship" "$TMP/out-src-zsh" zsh -f -c "$SURVIVE"
src_report "sourcing (b): sourced from zsh, the caller survives with no read-only error" "$TMP/out-src-zsh"
src_run "$noguard" "$TMP/out-src-zsh-noguard" zsh -f -c "$SURVIVE"
src_control "sourcing (b): without the hand-off, zsh's caller dies" "$TMP/out-src-zsh-noguard" ""
src_run "$statusv" "$TMP/out-src-zsh-status" zsh -f -c "$SURVIVE"
src_control "sourcing (b): with \`status\` restored too, zsh reports a read-only variable" \
  "$TMP/out-src-zsh-status" 'read-only variable'
# Sourced from inside a function, the other context zsh can source in.
src_run "$ship" "$TMP/out-src-zsh-fn" zsh -f -c "f() { $SURVIVE; }; f"
src_report "sourcing (c): sourced from a zsh function, the caller survives" "$TMP/out-src-zsh-fn"
# Executed by zsh: no caller to keep alive, but the run must be bash's.
src_run "$ship" "$TMP/out-src-zsh-exec" zsh -f scripts/setup-ocaml-env.sh
if has "$TMP/out-src-zsh-exec" '=== stopped: opam required ===' && has "$TMP/out-src-zsh-exec" 'outer rc=0' &&
   ! grep -qi 'read-only variable' "$TMP/out-src-zsh-exec"; then
  report 0 "sourcing (d): executed by zsh, it runs as bash and keeps the hook's status"
else
  report 1 "sourcing (d): executed by zsh, it runs as bash and keeps the hook's status" \
    "output was: $(tr '\n' '|' <"$TMP/out-src-zsh-exec")"
fi
}
harness_leg_run '4: sourcing from zsh and bash' leg_4

# ---------------------------------------------------------------------------
# Leg 5: which checkout
# ---------------------------------------------------------------------------
# The hook runs as "$CLAUDE_PROJECT_DIR"/scripts/setup-ocaml-env.sh, and in a
# desktop-app session in a nested worktree (`.claude/worktrees/<name>`) that
# variable names the OUTER checkout, while the session's directory is the
# worktree (gh-ocannl-1812). The fixture is exactly that: an outer clone left 5
# commits behind origin/master, holding the hook, with a worktree at
# origin/master nested under its `.claude/worktrees/`. Run from the worktree,
# the hook must report the worktree's staleness (none) and write the
# worktree's `dune-workspace`; run from the outer checkout, from a directory
# outside any repository, or from ANOTHER repository nested in the same place,
# it must act on the outer checkout as before. A mutant that never adopts the
# current directory's checkout is the negative control: it fails (a).
leg_5() {
local o5="$TMP/origin5" outer="$TMP/w-outer" hook wt other mutant n
mkdir -p "$o5"
git_q -C "$o5" init -q
printf '(lang dune 3.18)\n' >"$o5/dune-project"
git_q -C "$o5" add dune-project
for n in 1 2 3 4 5 6; do
  echo "$n" >"$o5/f"
  git_q -C "$o5" add f
  git_q -C "$o5" commit -q -m "w$n"
done
git_q clone -q "$o5" "$outer"
mkdir -p "$outer/scripts"
cp "$HOOK_SRC" "$outer/scripts/setup-ocaml-env.sh"
stage_sourced "$HOOK_SRC" "$outer" || { harness_abandon "cannot stage the hook into $outer"; return; }
git_q -C "$outer" checkout -q --detach refs/remotes/origin/master~5
hook="$outer/scripts/setup-ocaml-env.sh"
wt="$outer/.claude/worktrees/wt"
git_q -C "$outer" worktree add -q --detach "$wt" refs/remotes/origin/master \
  || { harness_abandon "git worktree add $wt failed"; return; }
mkdir -p "$wt/sub"
# Session-like: the project dir names the outer checkout, as the desktop app does.
session_env() { RUN_ENV=(CLAUDE_PROJECT_DIR="$outer"); }
# acts_on_outer OUTFILE: the outer checkout's count, and no adoption line.
acts_on_outer() {
  has "$1" 'WARNING HEAD is 5 commit(s) behind origin/master' \
    && ! has "$1" '  ok    checkout ' && [ ! -e "$outer/dune-workspace" ]
}

# (a) from the nested worktree: its own count, its own dune-workspace.
session_env; run_hook "$wt" "$TMP/out-wt" "$hook"
if has "$TMP/out-wt" '  ok    up to date with origin/master' && ! has "$TMP/out-wt" 'WARNING' \
   && has "$TMP/out-wt" "  ok    checkout " \
   && has "$TMP/out-wt" '  fixed worktree dune root' && [ -s "$wt/dune-workspace" ] \
   && [ ! -e "$outer/dune-workspace" ]; then
  report 0 "checkout (a): from a nested worktree, the hook acts on the worktree, not the project dir"
else
  report 1 "checkout (a): from a nested worktree, the hook acts on the worktree, not the project dir" \
    "$(tr '\n' '|' <"$TMP/out-wt")"
fi

# (b) from a subdirectory of the worktree: the same checkout, now rooted.
session_env; run_hook "$wt/sub" "$TMP/out-wt-sub" "$hook"
if has "$TMP/out-wt-sub" '  ok    up to date with origin/master' && ! has "$TMP/out-wt-sub" 'WARNING' \
   && has "$TMP/out-wt-sub" '  ok    worktree dune root' && [ ! -e "$wt/sub/dune-workspace" ]; then
  report 0 "checkout (b): from a worktree subdirectory, the same worktree, already rooted"
else
  report 1 "checkout (b): from a worktree subdirectory, the same worktree, already rooted" \
    "$(tr '\n' '|' <"$TMP/out-wt-sub")"
fi

# (c) from the outer checkout itself: today's behaviour, unchanged.
session_env; run_hook "$outer" "$TMP/out-outer" "$hook"
if acts_on_outer "$TMP/out-outer"; then
  report 0 "checkout (c): from the main checkout, its own count and no dune-workspace"
else
  report 1 "checkout (c): from the main checkout, its own count and no dune-workspace" \
    "$(tr '\n' '|' <"$TMP/out-outer")"
fi

# (d) from outside any repository: the script's own checkout.
mkdir -p "$TMP/w-elsewhere"
session_env; run_hook "$TMP/w-elsewhere" "$TMP/out-elsewhere" "$hook"
if acts_on_outer "$TMP/out-elsewhere"; then
  report 0 "checkout (d): from outside any repository, the script's own checkout"
else
  report 1 "checkout (d): from outside any repository, the script's own checkout" \
    "$(tr '\n' '|' <"$TMP/out-elsewhere")"
fi

# (e) from ANOTHER repository with a dune-project, nested where a worktree
#     would be: not adopted, and nothing written into it.
other="$outer/.claude/worktrees/other"
mkdir -p "$other"
git_q -C "$other" init -q
printf '(lang dune 3.18)\n' >"$other/dune-project"
session_env; run_hook "$other" "$TMP/out-other" "$hook"
if acts_on_outer "$TMP/out-other" && [ ! -e "$other/dune-workspace" ]; then
  report 0 "checkout (e): another repository's checkout is not adopted"
else
  report 1 "checkout (e): another repository's checkout is not adopted" \
    "$(tr '\n' '|' <"$TMP/out-other")"
fi

# (f) negative control: the mutant drops the adoption, and (a)'s check fails
#     on a fresh nested worktree.
mutant="$outer/scripts/setup-ocaml-env-mutant.sh"
sed '/^    wt_top="\$here_top"$/d' "$hook" >"$mutant"
if cmp -s "$hook" "$mutant"; then
  report 1 "checkout (f): the non-adopting mutant fails (a)" \
    "the mutation matched nothing in the hook, so the control tests nothing"
else
  git_q -C "$outer" worktree add -q --detach "$outer/.claude/worktrees/wt2" refs/remotes/origin/master
  session_env; run_hook "$outer/.claude/worktrees/wt2" "$TMP/out-mutant" "$mutant"
  if has "$TMP/out-mutant" 'WARNING HEAD is 5 commit(s) behind origin/master' \
     && [ ! -e "$outer/.claude/worktrees/wt2/dune-workspace" ]; then
    report 0 "checkout (f): the non-adopting mutant fails (a)"
  else
    report 1 "checkout (f): the non-adopting mutant fails (a)" \
      "$(tr '\n' '|' <"$TMP/out-mutant")"
  fi
fi
}
harness_leg_run '5: which checkout, from a nested worktree' leg_5

# ---------------------------------------------------------------------------
# Leg 6: configured hook dispatch (not an interactive Claude Code probe)
# ---------------------------------------------------------------------------
leg_6() {
harness_require python3 || return
local outer="$TMP/hook project" wt
# Configured commands execute the hook's /usr/bin/env bash shebang; unlike
# run_hook, they do not pass its path directly to the interpreter.
ln -s "$BASH_BIN" "$BIN/bash"
mkdir -p "$outer/scripts"
git_q -C "$outer" init -q
printf '(lang dune 3.18)\n' >"$outer/dune-project"
git_q -C "$outer" add dune-project
git_q -C "$outer" commit -q -m fixture
git_q -C "$outer" remote add origin "$outer"
git_q -C "$outer" update-ref refs/remotes/origin/master HEAD
git_q -C "$outer" commit -q --allow-empty -m newer
cp "$HOOK_SRC" "$outer/scripts/setup-ocaml-env.sh"
stage_sourced "$HOOK_SRC" "$outer" || { harness_abandon "cannot stage hook"; return; }
wt="$outer/.claude/worktrees/target"
git_q -C "$outer" worktree add -q --detach "$wt" HEAD || return 1
# Interpret the documented event/matcher contract, then execute the actual
# configured shell commands. Leg 5 independently exercises checkout selection.
if python3 - "$HERE/../.claude/settings.json" "$outer" "$wt" "$BIN" "$FAKEHOME" "$BASH_BIN" <<'PY'
import json
import os
from pathlib import Path
import copy
import subprocess
import sys

settings, project, worktree, path, home, bash = sys.argv[1:]
hooks = json.loads(Path(settings).read_text())["hooks"]
env = dict(HOME=home, PATH=path, CLAUDE_PROJECT_DIR=project,
           GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
           GIT_CONFIG_SYSTEM=os.devnull)

def git(*args):
    return subprocess.check_output(["git", "-C", project, *args], env=env, text=True).strip()

old_ref, new_ref = git("rev-parse", "HEAD~"), git("rev-parse", "HEAD")
# Only opam env is permitted in switch mode; every other opam query is recorded
# and fails. Full session setup uses the original no-opam PATH instead.
opam_bin = Path(project) / "opam-bin"
opam_bin.mkdir()
opam = opam_bin / "opam"
opam.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >>"$OPAM_CALLS"\n'
                '[ "$*" = "env --shell=sh" ] || exit 42\n'
                'echo "export SETUP_SWITCH_FIXTURE=1"\n')
opam.chmod(0o755)
calls, env_file = Path(project) / "opam-calls", Path(project) / "hook-env"

def check(config, event, match, with_opam=True):
    cwd = worktree
    switching = event != "SessionStart"
    workspace = Path(worktree) / "dune-workspace"
    for file in (workspace, calls, env_file):
        file.unlink(missing_ok=True)
    # A real local origin has a newer master. Full setup must fetch it;
    # switch setup must leave the old shared ref and FETCH_HEAD untouched.
    git("update-ref", "refs/remotes/origin/master", old_ref)
    fetch_head = Path(git("rev-parse", "--git-common-dir")) / "FETCH_HEAD"
    if not fetch_head.is_absolute():
        fetch_head = Path(project) / fetch_head
    fetch_head.write_text("fixture sentinel\n")
    run_env = dict(env)
    if switching and with_opam:
        run_env.update(PATH=str(opam_bin) + os.pathsep + path, OPAM_CALLS=str(calls))
        if event == "CwdChanged":
            run_env["CLAUDE_ENV_FILE"] = str(env_file)
    payload = dict(hook_event_name=event, cwd=cwd)
    if event == "SessionStart":
        payload["source"] = match
    elif event == "PostToolUse":
        payload.update(tool_name=match, tool_input={}, tool_response={})
    else:
        payload.update(old_cwd=project, new_cwd=cwd)
    outputs = []
    for group in config.get(event, []):
        if "matcher" in group and match not in group["matcher"].split("|"):
            continue
        for hook in group["hooks"]:
            assert hook["type"] == "command"
            result = subprocess.run([bash, "-c", hook["command"]], cwd=cwd,
                                    env=run_env, input=json.dumps(payload), text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=20)
            assert result.returncode == 0, result.stdout
            outputs.append(result.stdout)
    assert len(outputs) == 1, (event, match, "expected one setup command", outputs)
    assert workspace.is_file() and workspace.stat().st_size > 0, outputs
    assert "fixed worktree dune root" in outputs[0], outputs
    if switching:
        assert git("rev-parse", "refs/remotes/origin/master") == old_ref, "switch fetched origin/master"
        assert fetch_head.read_text() == "fixture sentinel\n", "switch changed FETCH_HEAD"
        if with_opam and event == "CwdChanged":
            assert calls.read_text().splitlines() == ["env --shell=sh"], outputs
            assert env_file.read_text() == "export SETUP_SWITCH_FIXTURE=1\n", outputs
        else:
            assert not calls.exists() and not env_file.exists(), outputs
    else:
        assert git("rev-parse", "refs/remotes/origin/master") == new_ref, "full setup did not fetch"
        assert "stopped: opam required" in outputs[0], outputs

cases = [("SessionStart", "startup"), ("SessionStart", "resume"),
         ("SessionStart", "fork"), ("CwdChanged", ""),
         ("PostToolUse", "EnterWorktree")]
for case in cases:
    check(hooks, *case)
    print("configured hook:", *case, "passed")
for case in cases[3:]:
    check(hooks, *case, with_opam=False)
    print("switch without opam:", *case, "passed")

# Negative control: removing --switch from either configured switch command
# still repairs the dune root, but wrongly fetches the shared tracking ref.
for event, match in cases[3:]:
    expensive = copy.deepcopy(hooks)
    for group in expensive[event]:
        for hook in group["hooks"]:
            hook["command"] = hook["command"].replace(" --switch", "")
    try:
        check(expensive, event, match, with_opam=False)
    except AssertionError as error:
        assert str(error) == "switch fetched origin/master", error
        print("full-setup-on-switch control rejected:", event)
    else:
        raise AssertionError(("expensive switch control unexpectedly passed", event))

PY
then
  report 0 "hook wiring: full session setup; switches root the worktree and persist env without fetching; full-setup control fails"
else
  report 1 "hook wiring: full session setup; switches root the worktree and persist env without fetching; full-setup control fails"
fi
}
harness_leg_run '6: configured hook dispatch' leg_6

leg_7() {
  local fixture="$TMP/curl fixture" cygwin probe dll_dir log rc
  cygwin="$fixture/.cygwin"
  probe="$HERE/windows-curl-dlls.sh"
  dll_dir="$cygwin/root/usr/x86_64-w64-mingw32/sys-root/mingw/bin"
  log="$fixture/probe.log"
  mkdir -p "$fixture/bin" "$cygwin/root/bin" "$dll_dir"
  cat >"$fixture/bin/cygpath" <<'EOF'
#!/usr/bin/env bash
case "$1" in -am|-aw) printf '%s\n' "$2" ;; *) exit 2 ;; esac
EOF
  cat >"$cygwin/root/bin/x86_64-w64-mingw32-objdump.exe" <<'EOF'
#!/usr/bin/env bash
[ "$1" = -p ] && cat "$2"
EOF
  cat >"$cygwin/setup-x86_64.exe" <<'EOF'
#!/usr/bin/env bash
set -eu
[ "$1" = --root ] && [ "$2" = "$FIXTURE_CYGWIN/root" ] || exit 2
printf '%s\n' "$@" >"$FIXTURE_CYGWIN/installer-args"
[ "${*: -2}" = '--packages mingw64-x86_64-libidn2=2.3.8-2' ] || exit 2
cp "$FIXTURE_CYGWIN/rebuilt" "$FIXTURE_DLL_DIR/libidn2-0.dll"
EOF
  chmod +x "$fixture/bin/cygpath" "$cygwin/root/bin/"*.exe "$cygwin/setup-x86_64.exe"
  printf '\tDLL Name: LIBIDN2-0.DLL\r\n' >"$dll_dir/libcurl-4.dll"
  cat >"$cygwin/broken" <<'EOF'
        DLL Name: libintl-8.dll
        vma:     Ordinal  Hint  Member-Name  Bound-To
        0001     <none>    0001  DllMain
        0002     <none>    0063  libintl_dgettext
EOF
  cat >"$cygwin/rebuilt" <<'EOF'
        DLL Name: libintl-8.dll
        0002     0063  libintl_dgettext

        DLL Name: other.dll
        0003     0001  DllMain
EOF
  cat >"$cygwin/libintl-without-dllmain" <<'EOF'
        DLL Name: other.dll
        0001     0001  DllMain

[Ordinal/Name Pointer] Table -- Ordinal Base 1
                  Ordinal   Hint Name
        [  0] +base[   1]  0000 libintl_dgettext
EOF
  run_curl_probe() {
    env PATH="$fixture/bin:$PATH" FIXTURE_CYGWIN="$cygwin" FIXTURE_DLL_DIR="$dll_dir" \
      "$BASH_BIN" "$probe" "$cygwin" "$@" >"$log" 2>&1
  }
  cp "$cygwin/broken" "$dll_dir/libidn2-0.dll"
  cp "$cygwin/libintl-without-dllmain" "$dll_dir/libintl-8.dll"
  printf '        [  1] +base[   2]  0001 DllMain\n' >>"$dll_dir/libintl-8.dll"
  if run_curl_probe --repair && [ ! -s "$log" ] && [ ! -e "$cygwin/installer-args" ]; then
    report 0 "curl DLLs: gettext that exports DllMain needs no repair"
  else
    report 1 "curl DLLs: gettext that exports DllMain needs no repair" "$(cat "$log")"
  fi
  cp "$cygwin/libintl-without-dllmain" "$dll_dir/libintl-8.dll"
  cp "$cygwin/broken" "$dll_dir/libidn2-0.dll"
  rc=0
  run_curl_probe || rc=$?
  if [ "$rc" = 1 ] && [ ! -e "$cygwin/installer-args" ] &&
     grep -Fq 'libidn2-0.dll imports DllMain from libintl-8.dll' "$log"; then
    report 0 "curl DLLs: missing export names the import and leaves the root untouched"
  else
    report 1 "curl DLLs: missing export names the import and leaves the root untouched" "exit $rc: $(cat "$log")"
  fi
  if run_curl_probe --repair && [ -s "$cygwin/installer-args" ] &&
     cmp -s "$cygwin/rebuilt" "$dll_dir/libidn2-0.dll" &&
     run_curl_probe --repair && [ ! -s "$log" ]; then
    report 0 "curl DLLs: repair selects libidn2, then the rebuilt pair is quiet"
  else
    report 1 "curl DLLs: repair selects libidn2, then the rebuilt pair is quiet" "$(cat "$log")"
  fi
  printf 'unknown import table\n' >"$dll_dir/libidn2-0.dll"
  rc=0
  run_curl_probe --repair || rc=$?
  if [ "$rc" = 2 ] && grep -Fq 'could not inspect' "$log"; then
    report 0 "curl DLLs: unreadable import table refuses repair"
  else
    report 1 "curl DLLs: unreadable import table refuses repair" "exit $rc: $(cat "$log")"
  fi
}
harness_leg_run '7: Windows curl DLL probe and repair' leg_7

# ---------------------------------------------------------------------------
# Leg 8: dev tools reporting (odoc)
# ---------------------------------------------------------------------------
leg_8() {
  local repo="$TMP/dev-tools" dev_bin="$TMP/dev-bin" mutant
  local out_missing="$TMP/out-dev-missing" out_all="$TMP/out-dev-all" out_mutant="$TMP/out-dev-mutant"
  local rc=0
  mkdir -p "$repo/scripts" "$dev_bin"
  git_q -C "$repo" init -q
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  printf 'version = 0.29.0\n' >"$repo/.ocamlformat"
  cp "$HOOK_SRC" "$repo/scripts/setup-ocaml-env.sh"
  stage_sourced "$HOOK_SRC" "$repo" || { harness_abandon "cannot stage hook into $repo"; return; }
  cat >"$dev_bin/opam" <<'FAKE_OPAM'
#!/usr/bin/env sh
set -u
case "$*" in
  "--version") printf '2.3.0\n' ;;
  "var root") printf '%s\n' "$FAKE_OPAM_ROOT" ;;
  "exec -- ocamlopt -version") printf '5.5.1\n' ;;
  "pin list --short") printf 'printbox-text\npcre\ndataprep\n' ;;
  "list --installed --short") printf '%s\n' $FAKE_OPAM_INSTALLED ;;
  "exec -- ocamlformat --version") printf '0.29.0\n' ;;
  "exec -- dune --version") printf '3.20.0\n' ;;
  *) echo "unexpected fake opam call: $*" >&2; exit 64 ;;
esac
FAKE_OPAM
  chmod +x "$dev_bin/opam"

  dev_run() { # HOOK INSTALLED OUTFILE
    local hook="$1" installed="$2" out="$3"
    rc=0
    ( cd "$repo" && env -i \
        HOME="$FAKEHOME" PATH="$dev_bin:$BIN" \
        GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null \
        FAKE_OPAM_ROOT="$TMP/dev-opam-root" \
        FAKE_OPAM_INSTALLED="$installed" \
        "$BASH_BIN" "$hook" ) >"$out" 2>&1 || rc=$?
  }

  local base_pkgs="base ppxlib ppx_minidebug dataprep ocamlformat ocaml-lsp-server"

  # (a) Switch without odoc reports it as a missing dev tool.
  dev_run "$repo/scripts/setup-ocaml-env.sh" "$base_pkgs" "$out_missing"
  if [ "$rc" = 0 ] \
     && has "$out_missing" '  todo  dev tools missing: odoc — re-run with --deps, or: opam install . --deps-only --with-dev-setup' \
     && has "$out_missing" "=== incomplete (see 'todo' above) ==="; then
    report 0 "dev tools (a): switch without odoc reports odoc in dev_missing"
  else
    report 1 "dev tools (a): switch without odoc reports odoc in dev_missing" \
      "rc=$rc output=$(tr '\n' '|' <"$out_missing")"
  fi

  # (b) Switch with all three dev tools reports ready and no missing dev tools.
  dev_run "$repo/scripts/setup-ocaml-env.sh" "$base_pkgs odoc" "$out_all"
  if [ "$rc" = 0 ] \
     && ! has "$out_all" 'dev tools missing:' \
     && has "$out_all" '  ok    dependencies present' \
     && has "$out_all" '=== ready ==='; then
    report 0 "dev tools (b): switch with ocamlformat, ocaml-lsp-server and odoc reports ready"
  else
    report 1 "dev tools (b): switch with ocamlformat, ocaml-lsp-server and odoc reports ready" \
      "rc=$rc output=$(tr '\n' '|' <"$out_all")"
  fi

  # (c) Negative control: removing odoc from the dev_missing loop misses the absence.
  mutant="$repo/scripts/setup-ocaml-env-mutant.sh"
  sed 's/^for pkg in ocamlformat ocaml-lsp-server odoc; do$/for pkg in ocamlformat ocaml-lsp-server; do/' \
    "$repo/scripts/setup-ocaml-env.sh" >"$mutant"
  if cmp -s "$repo/scripts/setup-ocaml-env.sh" "$mutant"; then
    report 1 "dev tools (c): mutant without odoc in dev_missing fails (a)" \
      "the mutation matched nothing in the hook, so the control tests nothing"
  else
    dev_run "$mutant" "$base_pkgs" "$out_mutant"
    if [ "$rc" = 0 ] && ! has "$out_mutant" 'dev tools missing:' && has "$out_mutant" '=== ready ==='; then
      report 0 "dev tools (c): mutant without odoc in dev_missing misses absent odoc"
    else
      report 1 "dev tools (c): mutant without odoc in dev_missing misses absent odoc" \
        "rc=$rc output=$(tr '\n' '|' <"$out_mutant")"
    fi
  fi
}
harness_leg_run '8: dev tools reporting (odoc)' leg_8

# ---------------------------------------------------------------------------
finish
