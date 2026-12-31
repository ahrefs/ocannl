#!/usr/bin/env bash
# The leg the harnesses of tools/scratch-worktree.sh's four callers share (gh-ocannl-3214): where a
# tool puts its scratch directory, and that neither it nor the worktree's registration outlives a
# signal; and that git reads the throwaway worktree there, whatever repository a hook exported
# (gh-ocannl-3268). Sourced by each harness, which has defined $subject, $R (its planted
# repository), $TMP, $out, $err, expect_rc and untouched, and has made $TMP/subject-tmp, empty. It
# creates its stand-ins and records at fixed paths under $TMP, the harness's own scratch, and
# writes nowhere else.
#
# Each run is ended by a SIGTERM that a stand-in for a program the subject starts sends as that
# program makes, or removes, something: to the subject's own pid as the program returns, or, in the
# steps named group-*, to the process group before the program is done. Only the steps ended at a
# removal, group-remove and retaken, build first.
# TERM alone: a caller may have started the harness with INT or HUP ignored, which no child can undo.

scratch_worktree_run() { # STEP TMPDIR ARG...: end the subject at STEP; an empty TMPDIR is unset
  local step=$1 dir=$2 lead=()
  shift 2
  rm -f "$TMP/scratch-made"
  # A group of the subject's own, so that the signal does not reach this harness.
  case $step in group-*) lead=(perl -e 'setpgrp(0, 0) or die; exec @ARGV; die') ;; esac
  rc=0
  (
    if [ -n "$dir" ]; then export TMPDIR="$dir"; else unset TMPDIR; fi
    PATH="$TMP/scratch-stub/$step:$TMP/scratch-stub/all:$PATH" \
      harness_dune_colour ${lead[@]+"${lead[@]}"} "$TMP/scratch-stub/subject" -C "$R" "$@"
  ) >"$out" 2>"$err" || rc=$?
}

scratch_worktree_is_under() { # LABEL PARENT: the last run made, and removed, a directory of its own there
  local made
  made=$(cat "$TMP/scratch-made" 2>/dev/null) || made=
  case $made in
    [!/]*) report 1 "$1" "not absolute: '$made'" ;;
    */"$(basename "$subject" .sh)".*)
      # By identity: a TMPDIR ending in a slash, as macOS sets it, has more than one spelling.
      if ! [ "$(dirname "$made")" -ef "$2" ]; then report 1 "$1" "scratch directory: '$made'"
      elif [ -e "$made" ]; then report 1 "$1" "left: $made"
      else report 0 "$1"
      fi ;;
    *) report 1 "$1" "scratch directory: '$made'" ;;
  esac
}

scratch_worktree_leg() { # ARG...: arguments that take the subject to its first build
  local stub="$TMP/scratch-stub" bystander="$R/.git/worktrees/bystander" step term git mktemp other admin made
  git=$(command -v git) mktemp=$(command -v mktemp)
  term="kill -TERM \"\$(cat \"$TMP/scratch-pid\")\""
  mkdir -p "$stub/all" "$stub/mktemp" "$stub/worktree" "$stub/dune" "$stub/nogit" "$stub/noadmin" "$stub/hooked" \
    "$stub/group-mktemp" "$stub/group-remove" \
    "$stub/retaken" "$TMP/other-tmp"
  printf '#!/bin/sh\necho $$ >"%s"\nexec "%s" "$@"\n' "$TMP/scratch-pid" "$subject" >"$stub/subject"
  printf '#!/bin/sh\n"%s" "$@" | tee "%s"\n' "$mktemp" "$TMP/scratch-made" >"$stub/all/mktemp"
  printf '#!/bin/sh\n"%s" "$@"\n%s\n' "$stub/all/mktemp" "$term" >"$stub/mktemp/mktemp"
  printf '#!/bin/sh\n"%s" "$@" || exit\ncase " $* " in *" worktree add "*) %s ;; esac\n' "$git" "$term" >"$stub/worktree/git"
  printf '#!/bin/sh\n%s\n' "$term" >"$stub/dune/dune"
  # The git directory and the configuration that the subject's environment gives the tree it asks dune
  # to build, and what `git -c` left in that environment.
  printf '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" != --root ] || root=$2; shift; done\n"%s" -C "$root" rev-parse --absolute-git-dir >"%s"\n"%s" config planted.kept >"%s"\necho "${GIT_CONFIG_PARAMETERS-unset}" >"%s"\n%s\n' \
    "$git" "$TMP/hooked-git-dir" "$git" "$TMP/hooked-config" "$TMP/hooked-parameters" "$term" >"$stub/hooked/dune"
  printf '#!/bin/sh\ncase " $* " in *" --git-common-dir "*) exit 1 ;; esac\nexec "%s" "$@"\n' "$git" >"$stub/nogit/git"
  printf '#!/bin/sh\ncase " $* " in *" --absolute-git-dir "* | *" worktree remove "*) exit 1 ;; esac\nexec "%s" "$@"\n' \
    "$git" >"$stub/noadmin/git"
  cp "$stub/dune/dune" "$stub/noadmin/dune"
  printf '#!/bin/sh\nmade=$("%s" "$@") || exit\nkill -TERM 0\necho "$made"\n' "$stub/all/mktemp" >"$stub/group-mktemp/mktemp"
  # Ended with the tree no longer one git recognizes, as part way through its own removal.
  printf '#!/bin/sh\ncase " $* " in *" worktree remove "*) for tree; do :; done; rm -f "$tree/.git"; kill -TERM 0 ;; esac\nexec "%s" "$@"\n' \
    "$git" >"$stub/group-remove/git"
  # The removal completes, and before the subject hears of it another run of the same tool, made by
  # the helper itself, registers its own worktree in the repository.
  printf '%s\n' '#!/usr/bin/env bash' 'git=$1 path=$2 helper=$3 me=$4 repo=$5 tmpdir=$6 record=$7 pid=$8; shift 8' \
    'case " $* " in *" worktree remove "*) ;; *) exec "$git" "$@" ;; esac' \
    '[ ! -e "$record" ] || exec "$git" "$@"' \
    '"$git" "$@" || exit' \
    'PATH=$path TMPDIR=$tmpdir; die() { echo "$*" >&2; exit 2; }; . "$helper"' \
    'scratch_worktree_open; scratch_worktree_checkout other HEAD; trap - EXIT' \
    'printf "%s\n" "$wt" >"$record"; kill -TERM "$(cat "$pid")"' >"$stub/second-run"
  printf '#!/bin/sh\nexec bash "%s" "%s" "%s" "%s" "%s" "%s" "%s" "%s" "%s" "$@"\n' "$stub/second-run" "$git" "$PATH" \
    "$(dirname "$subject")/scratch-worktree.sh" "$(basename "$subject" .sh)" "$R" "$TMP/other-tmp" "$TMP/other-run" \
    "$TMP/scratch-pid" >"$stub/retaken/git"
  chmod +x "$stub/subject" "$stub"/*/*
  if [ -d /var/tmp ] && [ -w /var/tmp ]; then
    scratch_worktree_run dune '' "$@"
    expect_rc "a SIGTERM during a build, without TMPDIR" 143
    scratch_worktree_is_under "without TMPDIR the scratch directory is under /var/tmp, and removed" /var/tmp
    untouched
  else
    skip "the /var/tmp default: this host has no writable /var/tmp"
  fi
  for step in mktemp worktree dune group-mktemp group-remove; do
    scratch_worktree_run "$step" "$TMP/subject-tmp" "$@"
    expect_rc "a SIGTERM during $step" 143
    scratch_worktree_is_under "the scratch directory is under TMPDIR, and removed after a SIGTERM during $step" "$TMP/subject-tmp"
    untouched
  done
  # As a git hook of the caller's checkout runs it.
  rm -f "$TMP/hooked-git-dir" "$TMP/hooked-config" "$TMP/hooked-parameters"
  GIT_DIR="$R/.git" GIT_WORK_TREE="$R" GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=planted.kept GIT_CONFIG_VALUE_0=yes \
    GIT_CONFIG_PARAMETERS="'http.extraheader'='Authorization: planted'" \
    scratch_worktree_run hooked "$TMP/subject-tmp" "$@"
  expect_rc "a SIGTERM during a build under a hook's GIT_DIR and GIT_WORK_TREE" 143
  made=$(cat "$TMP/scratch-made" 2>/dev/null) || made=
  admin=$(cat "$TMP/hooked-git-dir" 2>/dev/null) || admin=
  case $admin in
    */.git/worktrees/"${made##*/}") report 0 "under a hook's variables git reads the throwaway worktree, not the caller's checkout" ;;
    *) report 1 "under a hook's variables git reads the throwaway worktree, not the caller's checkout" "git directory '$admin' for '$made'" ;;
  esac
  if [ "$(cat "$TMP/hooked-config" 2>/dev/null)" = yes ]; then report 0 "configuration passed by GIT_CONFIG_COUNT is kept"
  else report 1 "configuration passed by GIT_CONFIG_COUNT is kept" "planted.kept: '$(cat "$TMP/hooked-config" 2>/dev/null)'"
  fi
  if [ "$(cat "$TMP/hooked-parameters" 2>/dev/null)" = unset ]; then report 0 "an authorization header passed by git -c does not reach dune"
  else report 1 "an authorization header passed by git -c does not reach dune" "GIT_CONFIG_PARAMETERS: '$(cat "$TMP/hooked-parameters" 2>/dev/null)'"
  fi
  untouched
  rm -f "$TMP/other-run"
  scratch_worktree_run retaken "$TMP/subject-tmp" "$@"
  expect_rc "a SIGTERM as a removal completes and another run registers its worktree" 143
  other=$(cat "$TMP/other-run" 2>/dev/null) || other=
  admin=$(git -C "${other:-/nonexistent}" rev-parse --absolute-git-dir 2>/dev/null) || admin=
  if [ -n "$admin" ]; then report 0 "the other run's registration is kept"
  else report 1 "the other run's registration is kept" "worktree '$other' has none"
  fi
  if [ -n "$other" ] && [ "$(basename "$admin")" = "$(basename "$(dirname "$other")")" ]; then
    report 0 "a registration has the unique name of its run's directory"
  else report 1 "a registration has the unique name of its run's directory" "'$admin' for '$other'"
  fi
  [ -z "$other" ] || { git -C "$R" worktree remove --force "$other" 2>/dev/null; rm -rf "$(dirname "$other")"; }
  git -C "$R" worktree prune
  untouched
  # An absolute TMPDIR is the filesystem's to read: `..` after a symbolic link leaves the link's target.
  # The shell reads it as $TMP/beside, and where that is absent as the filesystem does.
  mkdir -p "$TMP/target/below" "$TMP/target/beside" "$TMP/beside" && ln -s target/below "$TMP/link"
  if [ -L "$TMP/link" ]; then
    scratch_worktree_run dune "$TMP/link/../beside" "$@"
    expect_rc "a SIGTERM during a build under a TMPDIR through a symbolic link" 143
    scratch_worktree_is_under "a TMPDIR through a symbolic link is taken as it is" "$TMP/target/beside"
    untouched
  else
    skip "a TMPDIR through a symbolic link: this host made none"
  fi
  # A relative TMPDIR is the caller's directory's, also where git and dune run in another one: this
  # run is ended only once a build has passed.
  rc=$(cd "$TMP" && scratch_worktree_run group-remove subject-tmp "$@" && echo "$rc")
  expect_rc "a SIGTERM after a build under a relative TMPDIR" 143
  scratch_worktree_is_under "a relative TMPDIR is the caller's directory's" "$TMP/subject-tmp"
  untouched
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
