#!/usr/bin/env bash
# The leg the harnesses of tools/scratch-worktree.sh's four callers share (gh-ocannl-3214): where a
# tool puts its scratch directory, and that neither it nor the worktree's registration outlives a
# signal. Sourced by each harness, which has defined $subject, $R (its planted repository), $TMP,
# $out, $err, expect_rc and untouched, and has made $TMP/subject-tmp, empty. It creates its stand-ins
# and records at fixed paths under $TMP, the harness's own scratch, and writes nowhere else.
#
# No run here builds anything: each is ended by a SIGTERM to the subject's own pid, sent by a
# stand-in for the program that makes something to remove, as that program returns. TERM alone: a
# caller may have started the harness with INT or HUP ignored, which no child can undo.

scratch_worktree_run() { # STEP TMPDIR ARG...: end the subject at STEP; an empty TMPDIR is unset
  local step=$1 dir=$2
  shift 2
  rm -f "$TMP/scratch-made"
  rc=0
  (
    if [ -n "$dir" ]; then export TMPDIR="$dir"; else unset TMPDIR; fi
    PATH="$TMP/scratch-stub/$step:$TMP/scratch-stub/all:$PATH" \
      exec "$TMP/scratch-stub/subject" -C "$R" "$@"
  ) >"$out" 2>"$err" || rc=$?
}

scratch_worktree_is_under() { # LABEL PARENT: the last run made, and removed, a directory of its own there
  local made
  made=$(cat "$TMP/scratch-made" 2>/dev/null) || made=
  case $made in
    "$2/$(basename "$subject" .sh)".*)
      if [ -e "$made" ]; then report 1 "$1" "left: $made"; else report 0 "$1"; fi ;;
    *) report 1 "$1" "scratch directory: '$made'" ;;
  esac
}

scratch_worktree_leg() { # ARG...: arguments that take the subject to its first build
  local stub="$TMP/scratch-stub" bystander="$R/.git/worktrees/bystander" step term git mktemp
  git=$(command -v git) mktemp=$(command -v mktemp)
  term="kill -TERM \"\$(cat \"$TMP/scratch-pid\")\""
  mkdir -p "$stub/all" "$stub/mktemp" "$stub/worktree" "$stub/dune" "$stub/nogit" "$stub/noadmin"
  printf '#!/bin/sh\necho $$ >"%s"\nexec "%s" "$@"\n' "$TMP/scratch-pid" "$subject" >"$stub/subject"
  printf '#!/bin/sh\n"%s" "$@" | tee "%s"\n' "$mktemp" "$TMP/scratch-made" >"$stub/all/mktemp"
  printf '#!/bin/sh\n"%s" "$@"\n%s\n' "$stub/all/mktemp" "$term" >"$stub/mktemp/mktemp"
  printf '#!/bin/sh\n"%s" "$@" || exit\ncase " $* " in *" worktree add "*) %s ;; esac\n' "$git" "$term" >"$stub/worktree/git"
  printf '#!/bin/sh\n%s\n' "$term" >"$stub/dune/dune"
  printf '#!/bin/sh\ncase " $* " in *" --git-common-dir "*) exit 1 ;; esac\nexec "%s" "$@"\n' "$git" >"$stub/nogit/git"
  printf '#!/bin/sh\ncase " $* " in *" --absolute-git-dir "* | *" worktree remove "*) exit 1 ;; esac\nexec "%s" "$@"\n' \
    "$git" >"$stub/noadmin/git"
  cp "$stub/dune/dune" "$stub/noadmin/dune"
  chmod +x "$stub/subject" "$stub"/*/*
  if [ -d /var/tmp ] && [ -w /var/tmp ]; then
    scratch_worktree_run dune '' "$@"
    expect_rc "a SIGTERM during a build, without TMPDIR" 143
    scratch_worktree_is_under "without TMPDIR the scratch directory is under /var/tmp, and removed" /var/tmp
    untouched
  else
    skip "the /var/tmp default: this host has no writable /var/tmp"
  fi
  for step in mktemp worktree dune; do
    scratch_worktree_run "$step" "$TMP/subject-tmp" "$@"
    expect_rc "a SIGTERM during $step" 143
    scratch_worktree_is_under "the scratch directory is under TMPDIR, and removed after a SIGTERM during $step" "$TMP/subject-tmp"
    untouched
  done
  # A `git rev-parse` that fails to name a git directory, which Bash 3.2 can take for the current
  # one (gh-ocannl-3255).
  scratch_worktree_run nogit "$TMP/subject-tmp" "$@"
  expect_rc "a repository whose git directory cannot be read" 2 "cannot find $(git -C "$R" rev-parse --show-toplevel)'s git directory"
  untouched
  # Run from inside another worktree's registration: the current directory, taken for the
  # unreadable one of this run's worktree, would be removed as its registration.
  mkdir -p "$bystander"
  rc=$(cd "$bystander" && scratch_worktree_run noadmin "$TMP/subject-tmp" "$@" && echo "$rc")
  expect_rc "a SIGTERM with a worktree whose git directory cannot be read" 143
  if [ -d "$bystander" ]; then report 0 "the registration the caller stands in is kept"
  else report 1 "the registration the caller stands in is kept" "removed: $bystander"
  fi
  # The run's own registration stays, for git to prune: nothing names it.
  git -C "$R" worktree prune
  untouched
}
