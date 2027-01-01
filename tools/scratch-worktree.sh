#!/usr/bin/env bash
# The scratch directory and throwaway worktree of the tools that build two revisions and compare
# them: codegen-corpus-diff.sh, draw-pins-diff.sh, ppx-output-diff.sh and tuner-trace-parity.sh
# (gh-ocannl-3214); and of dependency-candidate.sh, which builds two against one package. Sourced,
# never executed. The caller has defined `die`, $me (its name) and $repo (the repository's top
# level), and calls from its main shell:
#   scratch_worktree_open               make the directory $tmp, name the tree's path $wt, arm the
#                                       traps that remove both
#   scratch_worktree_checkout ROLE SHA  check SHA out at $wt: a new worktree, or the one there moved
#   scratch_worktree_remove             remove the worktree, so the next checkout starts a new one
#   scratch_worktree_close [COMMAND]    the EXIT trap; a caller with more to undo arms it again after
#                                       the open, with the command to run first
#
# Sourcing it unsets git's repository-local variables (`git rev-parse --local-env-vars`) in the
# caller, which therefore sources it before its first git call (gh-ocannl-3268). Configuration
# passed by GIT_CONFIG_COUNT stays; what `git -c` passed goes.
#
# The directory is a fresh `mktemp -d` under TMPDIR when that is set, else under /var/tmp, else (no
# such writable directory) under /tmp. An absolute TMPDIR is taken as it is; a relative one gets the
# caller's working directory in front, for the programs a tool runs elsewhere too. The room there is
# not checked, so a TMPDIR in memory is the caller's to size; each tool's header says what it was
# measured to need.
#
# Boundary: directory and worktree are removed on exit and after INT, TERM or HUP, sent to the tool
# or to its process group, from the open on. A signal during that removal is ignored. After a SIGKILL
# they stay, and under /var/tmp they outlive a reboot. Nothing but what this run made is removed, whatever the signal.

# A hook's GIT_DIR/GIT_WORK_TREE override every `git -C`: a tool would list, or move, its caller's
# checkout instead of the throwaway one, and could report no difference it never looked for.
# GIT_CONFIG_COUNT selects no repository, and forces LF checkouts on Windows (build-and-test.md).
# GIT_CONFIG_PARAMETERS goes: `git -c http.extraHeader=...` puts a credential there, which dune
# would record.
scratch_worktree_git_vars=$(git rev-parse --local-env-vars 2>/dev/null | grep -vx GIT_CONFIG_COUNT) ||
  die "cannot list git's repository-local variables"
# shellcheck disable=SC2086 # a list of variable names, split on purpose
unset $scratch_worktree_git_vars

scratch_worktree_open() {
  local parent
  tmp= wt= scratch_worktree_added=0 scratch_worktree_admin=
  # `dir=$(...) &&`, not `cd "$(...)"`: Bash 3.2 takes `cd ""` as a success, so a failing
  # rev-parse would name the current directory.
  scratch_worktree_common=$(cd "$repo" && dir=$(git rev-parse --git-common-dir) && cd "$dir" && pwd -P) ||
    die "cannot find $repo's git directory"
  # /tmp is a tmpfs on a systemd box, shared with every other program there; /var/tmp is on disk.
  if [ -n "${TMPDIR:-}" ]; then
    case $TMPDIR in /* | [A-Za-z]:[\\/]*) ;; *) TMPDIR=$PWD/$TMPDIR ;; esac
    parent=$TMPDIR
  elif [ -d /var/tmp ] && [ -w /var/tmp ]; then
    parent=/var/tmp
  else
    parent=/tmp
  fi
  # Armed before there is anything to remove. A trapped signal waits for the command in the
  # foreground, so $tmp is assigned by the time one that arrives during mktemp is acted on; and
  # mktemp ignores one sent to the group, which could end it between making and naming the directory.
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap scratch_worktree_close EXIT
  tmp=$(trap '' HUP INT TERM; mktemp -d "$parent/$me.XXXXXX") || die "cannot create a temporary directory in $parent"
  # Git names a registration after the last component, and frees the name as it removes one: this one
  # no other run takes, so removing it a second time cannot reach another run's.
  wt=$tmp/${tmp##*/}
}

scratch_worktree_checkout() { # ROLE SHA
  if [ "$scratch_worktree_added" = 1 ]; then
    git -C "$wt" -c core.hooksPath=/dev/null checkout --detach --quiet "$2" >"$tmp/log" 2>&1 ||
      { cat "$tmp/log" >&2; die "$1: cannot check $2 out in the worktree"; }
    return
  fi
  # Before the command: a signal during it is acted on as soon as it returns.
  scratch_worktree_added=1 scratch_worktree_admin=
  git -C "$repo" -c core.hooksPath=/dev/null worktree add --detach --quiet "$wt" "$2" \
    >"$tmp/log" 2>&1 || { cat "$tmp/log" >&2; die "$1: cannot check $2 out in a worktree"; }
  scratch_worktree_admin=$(dir=$(git -C "$wt" rev-parse --absolute-git-dir) && cd "$dir" && pwd -P) 2>/dev/null ||
    scratch_worktree_admin=
}

scratch_worktree_remove() {
  [ "$scratch_worktree_added" = 1 ] || return 0
  # The mark goes last: a signal that ends git part way leaves the rest to the EXIT trap.
  # Only this invocation's registration goes: never a repository-wide `worktree prune`, which
  # could unregister another worktree whose path is unavailable for the moment.
  if ! git -C "$repo" worktree remove --force "$wt" >/dev/null 2>&1; then
    rm -rf "${wt:?}"
    case $scratch_worktree_admin in
      "$scratch_worktree_common"/worktrees/?*) rm -rf "${scratch_worktree_admin:?}" ;;
    esac
  fi
  scratch_worktree_added=0
}

scratch_worktree_close() { # [COMMAND]
  trap '' HUP INT TERM
  [ $# = 0 ] || "$1"
  scratch_worktree_remove
  [ -z "$tmp" ] || rm -rf "${tmp:?}"
}
