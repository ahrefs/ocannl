#!/usr/bin/env bash
# Tests for tools/test-run.sh: which state root a launch still queued behind a wrapper belongs to.
#
#   tools/test-test-run-roots.sh          # run every leg of this member
#   tools/test-test-run-roots.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-roots.sh --only '^105d:'   # only the legs whose names match
#   tools/test-test-run-roots.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-roots.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Groups: #lifecycle (105d), #hermetic (70).
#
# Legs:
# 105d. the residuals of following a queued launch (gh-ocannl-1913), the state
#      root's: a launch under another
#      OCANNL_TOOL_TEST_RUNS named by an `env` assignment in its argv (a `--`
#      or an interpreter's `--` after it; a symlink then `..` in it, read as
#      a logical cd does and as a physical one, a launch under either) is no
#      launch under this root and
#      one under that, an `env -i` (or a bare `-`) clears an exported root,
#      `-u` (spaced or attached, or in a cluster) with a HOME assignment is a
#      launch under that HOME's default root, `-u` alone one under every
#      root asked (its root is unknown), a `~` in a root is literal, a value
#      or `-C` operand still holding shell text (`${HOME}` in an `-S` string)
#      is unknown and so here, a root holding whitespace is read exact from
#      /proc and never excludes a launch elsewhere, and one exported alone is
#      the loud over-read on every host (environments are never read).

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through renamed_dune
shared_queued

leg_105d() {
q_root_label="a launch under another OCANNL_TOOL_TEST_RUNS named in its argv is no launch here; one exported alone is the loud over-read"
# A launch of this worktree under another state root: named by an `env`
# assignment in its argv (a trailing slash, an `-u` before it, a `--` after
# it, an interpreter and its `--` after it, a symlink then `..` in it, which
# the launch shell's logical cd resolves beside the link, or, the logical
# destination absent, beside the link's target: a launch is one under either
# reading) it is no launch under this root
# and one under that (the control); an `env -i` clears the exported root (the
# default root: none of these); the default root is under the launch's HOME,
# so `-u OCANNL_TOOL_TEST_RUNS HOME=DIR` is a launch under DIR's default
# root and none here, spaced or attached (`-uNAME`), and so is the cluster
# `-iC WORKTREE HOME=DIR` from outside the worktree and `env - HOME=DIR`
# (a bare `-` is `-i`); `-u` with no HOME named is a launch under an unknown
# root, so it is one everywhere it could be asked about; a root is read
# literally, so `~/queued-tilde` is the directory `~` of the worktree, as the
# script's own `cd "$RUNS"` reads it; the harness's own default root is never
# read, so the `-i` case is checked under the two roots that are not it.
# A root holding whitespace (a trailing space) is read exact where /proc
# gives the words, and where the table flattens them a reader whose own root
# holds whitespace excludes no launch by its root: either way the launch is
# one under that root and none under the harness roots.
# A value still holding shell text (`${HOME}/...` inside an `-S` string,
# which env expands and the reader does not) names an unknown root, and an
# unknown `-C` operand an unknown directory: the launch is here, in every
# worktree asked. Exported alone, the root is over-read: environments are never read
# (/proc/PID/environ is the exec-time one, stale under a wrapper that exports
# before it runs its command), so the launch is in flight here, loud: a wait
# that times out and then `unpublished:`, as stated.
queued_cases || return
q_detail=
mkdir -p "$TMP/queued-actual/child"
ln -sfn "$TMP/queued-actual/child" "$TMP/queued-link"
q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other" tools/test-run.sh run build @red &&
  q_case 0 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS "OCANNL_TOOL_TEST_RUNS=$q_other/" -- tools/test-run.sh run build @red &&
  q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$TMP/queued-link/../${q_other##*/}" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$TMP/queued-actual/queued-absent q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$TMP/queued-link/../queued-absent" tools/test-run.sh run build @red &&
  q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other" bash -- tools/test-run.sh run build @red &&
  q_case 0 0 0 "$q_root" env -i "HOME=$HOME" "PATH=$PATH" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS "HOME=$q_home" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$q_root" env -uOCANNL_TOOL_TEST_RUNS "HOME=$q_home" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$TMP" env -iC "$q_root" "HOME=$q_home" "PATH=$PATH" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$q_root" env - "HOME=$q_home" "PATH=$PATH" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 3 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS tools/test-run.sh run build @red &&
  Q_OTHER_RUNS="$q_root/~/queued-tilde" q_case 0 0 3 "$q_root" env 'OCANNL_TOOL_TEST_RUNS=~/queued-tilde' tools/test-run.sh run build @red &&
  Q_OTHER_RUNS="$q_other " q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other " tools/test-run.sh run build @red &&
  q_case 3 0 3 "$q_root" env -S 'OCANNL_TOOL_TEST_RUNS=${HOME}/queued-unread tools/test-run.sh run build @red' &&
  q_unknown_chdir "$q_runs" && q_case 3 3 - "$TMP" "${q_unknown[@]}" &&
  Q_ENV_RUNS=$q_other q_case 3 0 3 "$q_root" tools/test-run.sh run build @red || :
if [ -z "$q_detail" ]; then report 0 "$q_root_label"; else report 1 "$q_root_label" "$q_detail"; fi
}
harness_leg_run '105d: the residuals of following a queued launch: another state root #lifecycle' leg_105d

test_run_close
