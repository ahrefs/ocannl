# shellcheck shell=bash
# The source a run tested, recorded and reported: sourced by tools/test-run.sh
# (a run directory's `head` and `dirty`) and tools/test-harnesses.sh (its
# `source:` lines). Sourcing defines functions only; each reads the checkout of
# the current directory, which the caller has made its root.

# The revision a run tests, as a launch-time fact (gh-ocannl-992): `head` holds
# the checkout's HEAD commit and `dirty` its `git status --porcelain` -- empty
# for a clean tree, otherwise one line per uncommitted path, untracked ones
# included. Without them a run directory said what ran and how it ended but not
# on which source, and a reader had to infer it: from the worktree's HEAD now
# (which a reset or a later commit moves, and a commit-time guard cannot tell
# apart), or from a worker's transcript. Written in that order, so `head`'s
# presence means both are on record; they are optional for every reader, since
# a run outside a Git checkout, or one git cannot describe, records neither and
# launches as before. What they cannot say: an edit made after the launch --
# during a fleet slot's wait, or while dune runs -- is not in them; nor is
# anything git does not track or would not: an ignored file (a root
# `ocannl_config`, whose settings a test can pick up through the ancestor
# search) and the environment (`OCANNL_*`) are configuration, not source, and
# a report that depends on them states them itself.
#
# Recorded only where this script's root IS the checkout's top level: a copy
# sitting inside some other repository (a harness fixture under a checkout)
# would otherwise record that repository's HEAD for a tree it does not
# describe. The repository-selecting environment (GIT_DIR, GIT_WORK_TREE,
# GIT_INDEX_FILE, ...: git's own --local-env-vars list) is dropped for the
# same reason -- a launch from inside a git hook inherits them. Untracked files
# are listed whatever `status.showUntrackedFiles` says: a new test source is
# exactly the edit a dirty record exists to show. And the status takes no
# optional lock: git would otherwise rewrite the index to refresh its stat
# cache, which is a write into the checkout (and a transient index.lock that
# can fail the caller's own concurrent `git commit`).
#
# HEAD is read on both sides of the status, and the pair retaken while it
# moved: a commit or reset landing in between would otherwise pair the OLD
# commit with the NEW tree's clean status -- a record certifying a revision
# that did not run. Three attempts, then neither file (a checkout committing
# that fast is not one a launch-time fact can describe).
record_checkout() { # <directory>
  (
    command -v git >/dev/null 2>&1 || exit 0
    # shellcheck disable=SC2046 # a list of variable names, split on purpose
    unset $(git rev-parse --local-env-vars 2>/dev/null)
    [ "$(git rev-parse --is-inside-work-tree --show-prefix 2>/dev/null)" = true ] || exit 0
    attempt=1
    while :; do
      head=$(git rev-parse --verify --quiet HEAD 2>/dev/null) || exit 0
      case $head in '' | *[!0-9a-f]*) exit 0 ;; esac
      if ! GIT_OPTIONAL_LOCKS=0 git status --porcelain=v1 --untracked-files=normal \
           >"$1/dirty" 2>/dev/null; then
        rm -f "$1/dirty"
        exit 0
      fi
      [ "$(git rev-parse --verify --quiet HEAD 2>/dev/null)" = "$head" ] && break
      [ "$attempt" -lt 3 ] || { rm -f "$1/dirty"; exit 0; }
      attempt=$((attempt + 1))
    done
    printf '%s\n' "$head" >"$1/head"
  )
}

# The unmerged paths of the launch-time record above, as its own lines (`UU
# docs/notes.md`): the seven XY pairs porcelain v1 gives an unmerged entry and
# no other. A launch that found any is refused in `_resolve`, before anything
# is built (gh-ocannl-1991, UNMERGED REFUSED, exit 2): mid-merge or mid-rebase
# HEAD is one side of an operation still in progress, so the `source:` commit
# of a verdict would name a tree that is not the one that ran -- and `dune
# build @check` passing says nothing, when the conflict sits in a file no rule
# compiles (the case that filed this: a Markdown file, a GPU run launched
# mid-rebase). It reads the record, not the checkout again, so the refusal and
# the digest's `source:` line state one launch-time fact, and it has the
# record's scope: no refusal where none was taken (outside Git, a root that is
# not the checkout's top level). A conflict resolved and staged is no longer
# unmerged, and that launch runs with its paths counted as uncommitted.
#
# OCANNL_TOOL_TEST_UNMERGED=allow runs the batch anyway, for the one drill
# that needs it: regenerating a golden that is itself the conflict, which
# tools/promote.sh then promotes and deliberately leaves unstaged. The digest
# of such a run counts the unmerged paths on its `source:` line, so the
# verdict cannot be quoted as a commit's.
unmerged_paths() { # <run dir>
  [ -s "$1/head" ] && [ -s "$1/dirty" ] || return 0
  sed -n -E '/^(DD|AU|UD|UA|DU|AA|UU) /p' "$1/dirty"
}

# The record of DIR as the one line a report carries, so evidence quoted from it
# names its revision. Nothing for a DIR that records none.
source_line() { # <directory>
  local head n unmerged
  [ -s "$1/head" ] || return 0
  head=$(sed -n 1p "$1/head")
  if [ ! -f "$1/dirty" ]; then
    echo "source:  $head (uncommitted state not recorded)"
  elif [ ! -s "$1/dirty" ]; then
    echo "source:  $head (clean)"
  else
    n=$(grep -c '' "$1/dirty")
    # An unmerged path is said so: this tree is no commit's (unmerged_paths).
    unmerged=$(unmerged_paths "$1" | grep -c '')
    [ "$unmerged" != 0 ] && unmerged=", $unmerged of them unmerged" || unmerged=
    if [ "$n" = 1 ]; then
      echo "source:  $head + 1 uncommitted path${unmerged:+, unmerged}"
    else
      echo "source:  $head + $n uncommitted paths$unmerged"
    fi
  fi
}
