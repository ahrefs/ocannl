#!/usr/bin/env bash
# Tests for tools/test-run.sh: which worktree a launch still queued behind a wrapper belongs to.
#
#   tools/test-test-run-queued.sh          # run every leg of this member
#   tools/test-test-run-queued.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-queued.sh --only '^105:'   # only the legs whose names match
#   tools/test-test-run-queued.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-queued.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Groups: #lifecycle (105), #hermetic (70).
#
# Legs:
# 105. the residuals of following a queued launch (gh-ocannl-1913; those of
#      its state root are leg 105d's): a
#      relative script word behind `env -C DIR` (`--chdir=DIR`, a relative
#      DIR, a nested env's `-C`, the last of two `-C` in one env, BSD env's
#      `-P` operand, a `-S STRING` holding the command) is DIR's worktree's,
#      not the wrapper's directory's,
#      and released, the moved launch is followed to its own verdict; a launch
#      a shell's own control flow still holds (`run A; <wait>; run B` in one
#      `-c` string) is seen once its own process runs it, `last` being A till
#      then (the stated boundary, pinned).
#      Provenance pins read the one queued line through status, naming script
#      path, env -C, cwd, unknown directory and known/unknown state roots;
#      the same cross-worktree/root status matrix pins classification. They
#      interpret neither process environments nor shell control flow.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through renamed_dune
shared_queued

# ---------------------------------------------------------------------------
# Leg 105: the residuals of following a queued launch (gh-ocannl-1913)
# ---------------------------------------------------------------------------
# The fixtures are leg 99's (q_root, q_sib, the wrappers). Two forms the
# reader missed or over-read: a relative script word behind `env -C DIR` is
# DIR's, not the wrapper's directory's; a launch a shell's own control flow
# still holds is seen once its own process runs it (the stated boundary,
# pinned).
leg_105() {
q_cd_label="a launch queued behind env -C DIR is DIR's worktree's, not the wrapper's directory's"
q_held_label="a launch a shell's own control flow holds is seen once its own process runs it, not before"
queued_cases || return
# One queued line per ground, alongside the unchanged classification matrix.
# Only exec-argv assignments name a known root; exported values stay unknown.
q_provenance_root=$(cd "$q_root" && pwd -P)
q_provenance() {
  local label=$1
  shift
  q_detail=
  if q_case "$@"; then report 0 "queued provenance: $label"
  else report 1 "queued provenance: $label" "$q_detail"; fi
}
Q_WHY="[worktree: $q_provenance_root (script path); state root: $q_runs (env assignment)]" \
  q_provenance 'script path and explicit state root' 3 0 0 "$TMP" env "OCANNL_TOOL_TEST_RUNS=$q_runs" "$q_root/tools/test-run.sh" run build @red
Q_WHY="[worktree: $q_provenance_root (env -C); state root: $q_runs (env assignment)]" \
  q_provenance 'env -C' 3 0 0 "$TMP" env -C "$q_root" "OCANNL_TOOL_TEST_RUNS=$q_runs" tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); state root: $q_runs (env assignment)]" \
  q_provenance 'cwd' 3 0 0 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_runs" tools/test-run.sh run build @red
q_unknown_chdir "$q_runs"
Q_WHY="[unknown directory (shell text in env -C); state root: $q_runs (env assignment)]" \
  q_provenance 'unknown directory' 3 3 0 "$TMP" "${q_unknown[@]}"
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (default HOME not named in exec argv)]" \
  q_provenance 'unknown default HOME' 3 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (shell text in OCANNL_TOOL_TEST_RUNS)]" \
  q_provenance 'shell text in state root' 3 0 3 "$q_root" env -S 'OCANNL_TOOL_TEST_RUNS=${HOME}/queued-unread tools/test-run.sh run build @red'
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (not named in exec argv)]" \
  q_provenance 'exported root stays unknown' 3 0 3 "$q_root" tools/test-run.sh run build @red
Q_OTHER_WHY="[worktree: $q_provenance_root (cwd); state root: $q_other (env assignment)]" \
  q_provenance 'explicit other root excludes this reader' 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other" tools/test-run.sh run build @red
Q_OTHER_RUNS=$q_home/.ocannl-test-runs \
Q_OTHER_WHY="[worktree: $q_provenance_root (cwd); state root: $q_home/.ocannl-test-runs (default under argv HOME)]" \
  q_provenance 'default under argv HOME' 0 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS "HOME=$q_home" tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (default HOME cleared in exec argv)]" \
  q_provenance 'cleared default HOME' 3 0 3 "$q_root" env -i tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (default HOME holds shell text)]" \
  q_provenance 'shell text in default HOME' 3 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS -S 'HOME=${QUEUED_HOME} tools/test-run.sh run build @red'
q_detail=
# A wrapper outside any worktree, its command moved into this one; one in
# this worktree, its command moved into the sibling (over-read before: the
# relative word resolved against the wrapper's directory); a `--chdir=DIR`
# relative to the wrapper's directory; a nested env's `-C`, relative to the
# outer one's; two `-C` in one env, the last winning, relative to the
# directory env was entered in (as GNU env does); BSD env's `-P` operand; a
# `-S STRING` whose string is the command, spaced or attached.
q_case 3 0 - "$TMP" env -C "$q_root" tools/test-run.sh run build @red &&
  q_case 0 3 - "$q_root" env -C "$q_sib" tools/test-run.sh run build @red &&
  q_case 3 0 - "$TMP" env --chdir=queued-repo tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_sib" env -C "$TMP" env -C queued-repo tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_root" env -C "$TMP" -C . tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_root" env -P /usr/bin tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_root" env -S 'tools/test-run.sh run build @red' &&
  q_case 3 0 - "$q_root" env '-Stools/test-run.sh run build @red' || :
# Released, the moved launch publishes its run in this worktree, and the
# wait that followed it ends with that run's verdict.
if [ -z "$q_detail" ]; then
  q_before=$(q_last "$q_root")
  (cd "$TMP" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
    exec bash "$q_slot" "$TMP/queued.release14" exec -- env -C "$q_root" tools/test-run.sh run build @red) >/dev/null 2>&1 &
  q_wraps+=("$!:$TMP/queued.release14")
  sleep .5
  q "$q_root" wait last --timeout 60 >"$TMP/queued-follow.out" 2>&1 &
  q_follow=$!
  sleep 1
  touch "$TMP/queued.release14"
  wait "$q_follow"
  q_rc=$?
  q_follow=
  q_out=$(cat "$TMP/queued-follow.out")
  q_red=$(q_last "$q_root")
  { [ "$q_rc" = 1 ] && [ -n "$q_red" ] && [ "$q_red" != "$q_before" ] && grep -qF "$q_red" <<<"$q_out"; } ||
    q_detail="wait last across the release of an env -C launch: exit $q_rc (want 1, its own); last: ${q_red:-none}: $q_out"
  q_release_all
fi
if [ -z "$q_detail" ]; then report 0 "$q_cd_label"; else report 1 "$q_cd_label" "$q_detail"; fi

# A shell running `run A; <wait>; run B` from one `-c` string: once A has its
# verdict and B is still the shell's text, `last` is A and its verdict is the
# answer (a `-c` string is never parsed); once B's own process runs, `wait
# last` follows it to B's verdict.
q_detail=
q_before=$(q_last "$q_root")
(cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH exec bash -c '
  tools/test-run.sh run build @ok >/dev/null 2>&1
  while [ ! -e "$1" ]; do sleep .1; done
  tools/test-run.sh run build @red' q-held "$TMP/queued.release15") >/dev/null 2>&1 &
q_wraps+=("$!:$TMP/queued.release15")
if ! q_until 30 q_finished "$q_root" "$q_before"; then
  q_detail="the held shell's first run never finished: last: $(q_last "$q_root")"
else
  q_capture "$q_root" status last
  { [ "$q_rc" = 0 ] && grep -qF 'verdict: pass' <<<"$q_out"; } ||
    q_detail="status last while the shell holds its second launch: exit $q_rc (want 0, the first run's): $q_out"
  if [ -z "$q_detail" ]; then
    q_capture "$q_root" wait last --timeout 1
    [ "$q_rc" = 0 ] || q_detail="wait last while the shell holds its second launch: exit $q_rc (want 0, the first run's): $q_out"
  fi
fi
q_green=$(q_last "$q_root")
q_release_all
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  { [ "$q_rc" = 1 ] && [ "$(q_last "$q_root")" != "$q_green" ]; } ||
    q_detail="wait last once the held launch ran: exit $q_rc (want 1, its own): $q_out"
fi
if [ -z "$q_detail" ]; then report 0 "$q_held_label"; else report 1 "$q_held_label" "$q_detail"; fi
}
harness_leg_run '105: the residuals of following a queued launch: env -C, a shell-held launch #lifecycle' leg_105

test_run_close
