#!/usr/bin/env bash
# Diff the draw-variation pins and the shape-program sweep's listing between two revisions: the
# evidence docs/agent-notes/shape-inference.md ("Solver deletion experiments") asks of every solver
# change, as one command (gh-ocannl-2799).
# Usage: tools/draw-pins-diff.sh [-C REPO] [-j N] [--out DIR] [--merge-base | --allow-non-ancestor] --base REV [--head REV]
#
# Each revision is checked out in ONE throwaway `git worktree add --detach` (no checkout of REPO
# moves, and no hook runs): the base first, then the head checked out over it, so the head's build
# is incremental and both sides run at the same path. On each side dune builds the three pins, the
# test directory's `ocannl_config` and the configuration reader, and the pins run from
# `_build/default/test/operations`, the directory a `dune test` runs them in:
#   dropout_mask_varies             (stdout claims, stderr distinct-draw counts)
#   row_glb_reach_executed          (stdout claims, stderr draw probes and the backend it ran on)
#   shape_program_sweep --list-known (stdout claims, stderr counts and the KNOWN/SHAPES/REFUSED
#                                    listing, gh-ocannl-2256)
# HEAD defaults to the checkout's HEAD commit, and a checkout with uncommitted changes to tracked
# files is refused unless --head is given: a comparison of the commit would silently leave the
# edits out. REPO defaults to the repository holding this script.
#
# Revision ancestry boundary (closed):
#   - Default: BASE must be an ancestor of HEAD (`git merge-base --is-ancestor BASE HEAD`). A
#     non-ancestor BASE (such as a moved `origin/master` ahead of a PR's merge base) is refused
#     with exit 2 before building anything, naming the merge base when one exists.
#   - `--merge-base`: resolves BASE to `git merge-base BASE HEAD` (refused with exit 2 if they
#     share no common ancestor) and reports the resolved commit on stderr when it differs from BASE.
#   - `--allow-non-ancestor`: skips the ancestry guard to compare arbitrary/diverged commits directly.
#   - `--merge-base` and `--allow-non-ancestor` are mutually exclusive (exit 2).
#
# The configuration is pinned on both sides alike (gh-ocannl-2799: one hand-rolled base side found
# no `ocannl_config` and `Context.auto` picked CUDA while the head ran cc): every ambient `OCANNL_*`
# variable, in any letter case, is removed (each but `OCANNL_BACKEND` named on stderr),
# `OCANNL_BACKEND=cc` is set, a side whose build leaves no `test/operations/ocannl_config` is
# refused, and so is one whose configuration reader (`test/config/ocannl_read_config.exe
# --read=backend`, run where the pins run, under the same environment) resolves another backend.
# The backend is cc and nothing else because the sweep executes its sample on `Context.cpu ()`
# whatever is configured: a GPU setting would reach two of the three pins, and a verdict naming it
# would claim coverage the sweep never had. The pins hold no device, so on a fleet box run the
# tool under `fleet-worker.sh execution slot --cpu --`. -j N is passed to dune. Both
# sides together take about 2.5 minutes on tuf-amd-linux with a warm dune cache, most of it the
# sweep.
#
# What is compared, per pin: its stdout, its stderr and its exit status (a pin whose claims fail
# still prints its probes and listing, and a status that changes is a difference). Nothing is
# normalized. A stderr line a pin opens with the tag `(timing, not compared) ` (the sweep's wall
# time, which varies between identical runs) is left out of the comparison whole, by that tag and
# never by the wording of another line; every other line is compared as printed, so a new
# nondeterministic field is a difference until its pin moves it onto a tagged line, never a
# silent pass. A revision from before the sweep moved its wall time onto such a line prints it
# inside the summary, so a comparison involving one reports the sweep as DIFFERS on that line,
# loudly; rebase onto a master that has the tagged line before comparing. stdout is `diff -ru base head` over the two sides' files, without the mtime headers;
# stderr carries the pinned settings, one SAME/DIFFERS line per pin and a closing `draw-pins-diff:`
# verdict line. --out DIR keeps both sides' files and the diff (DIR/base, DIR/head, DIR/pins.diff);
# DIR must not exist yet.
#
# Boundary: the three pins are the draw-variation evidence the recipe names, nothing more. They do
# not see forcing-order or memo side effects (the recipe's own caveat), the rest of the suite, or
# any configuration but the test directory's own with the cc backend pinned.
#
# Exit status: 0 every pin's output is identical, 1 some differ, 2 a usage error, an unresolvable
# revision, a refusal under the ancestry rules above, a dirty checkout without --head,
# or a side that does not build, lacks its `ocannl_config` or resolves another backend.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=draw-pins-diff
die() { echo "$me: $*" >&2; exit 2; }
usage="usage: tools/draw-pins-diff.sh [-C REPO] [-j N] [--out DIR] [--merge-base | --allow-non-ancestor] --base REV [--head REV]"
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 2
jobs= out= base_rev= head_rev= backend=cc merge_base=0 allow_non_ancestor=0
while [ $# -gt 0 ]; do
  case $1 in
    -C) [ $# -ge 2 ] && [ -n "$2" ] || die "-C needs a repository"; repo=$2; shift ;;
    -j) [ $# -ge 2 ] || die "-j needs a count"
        case $2 in '' | *[!0-9]* | 0) die "-j needs a positive count, not '$2'" ;; esac
        jobs=$2; shift ;;
    --out) [ $# -ge 2 ] && [ -n "$2" ] || die "--out needs a directory"; out=$2; shift ;;
    --merge-base) merge_base=1 ;;
    --allow-non-ancestor) allow_non_ancestor=1 ;;
    --base) [ $# -ge 2 ] && [ -n "$2" ] || die "--base needs a revision"; base_rev=$2; shift ;;
    --head) [ $# -ge 2 ] && [ -n "$2" ] || die "--head needs a revision"; head_rev=$2; shift ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unexpected argument '$1'; $usage" ;;
  esac
  shift
done
if [ "$merge_base" = 1 ] && [ "$allow_non_ancestor" = 1 ]; then
  die "--merge-base and --allow-non-ancestor are mutually exclusive"
fi
[ -n "$base_rev" ] || die "$usage"
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null
for tool in git dune diff; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on PATH"
done
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies, after the opam
# environment above, whose updates could set one.
# shellcheck source=credential-env.sh
. "$here/credential-env.sh" || die "cannot read $here/credential-env.sh"
eval "$(credential_env_scrub_text)" || die "cannot remove credential variables:$credential_env_left"
# Both builds go to the throwaway worktree's own `_build`, where the pins are run from.
unset DUNE_BUILD_DIR
# A hook's GIT_DIR/GIT_WORK_TREE override every `git -C` below: the head's checkout would move the
# caller's checkout instead of the throwaway tree, which would build the base twice and report SAME.
git_local_vars=$(git rev-parse --local-env-vars 2>/dev/null) || die "cannot list git's repository-local variables"
# shellcheck disable=SC2086 # a list of variable names, split on purpose
unset $git_local_vars
repo=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die "not a git repository: $repo"
base=$(git -C "$repo" rev-parse --verify --quiet "${base_rev}^{commit}") || die "--base does not resolve to a commit: $base_rev"
if [ -z "$head_rev" ]; then
  [ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ] ||
    die "$repo has uncommitted changes, which a comparison of its HEAD commit would leave out: commit them, or pass --head HEAD to compare the commit as it is"
  head_rev=HEAD
fi
head=$(git -C "$repo" rev-parse --verify --quiet "${head_rev}^{commit}") || die "--head does not resolve to a commit: $head_rev"
if [ "$merge_base" = 1 ]; then
  mb=$(git -C "$repo" merge-base "$base" "$head" 2>/dev/null) ||
    die "--merge-base: $base_rev (${base:0:12}) and $head_rev (${head:0:12}) share no common ancestor"
  if [ "$mb" != "$base" ]; then
    echo "$me: --merge-base: comparing with merge-base ${mb:0:12} (of $base_rev ${base:0:12} and $head_rev ${head:0:12})" >&2
  fi
  base=$mb
elif [ "$allow_non_ancestor" = 0 ]; then
  anc_rc=0
  git -C "$repo" merge-base --is-ancestor "$base" "$head" 2>/dev/null || anc_rc=$?
  if [ "$anc_rc" = 1 ]; then
    mb=$(git -C "$repo" merge-base "$base" "$head" 2>/dev/null) || mb=
    if [ -n "$mb" ]; then
      die "BASE $base_rev (${base:0:12}) is not an ancestor of HEAD $head_rev (${head:0:12}); pass --merge-base to compare against their merge-base ${mb:0:12}, or --allow-non-ancestor to compare directly"
    else
      die "BASE $base_rev (${base:0:12}) is not an ancestor of HEAD $head_rev (${head:0:12}) (no common ancestor); pass --allow-non-ancestor to compare directly"
    fi
  elif [ "$anc_rc" != 0 ]; then
    die "git merge-base --is-ancestor failed (exit $anc_rc) for ${base:0:12} and ${head:0:12}"
  fi
fi
if [ -n "$out" ]; then
  [ ! -e "$out" ] || die "--out $out already exists"
  mkdir -p "$out" || die "cannot create $out"
  # The pins run from inside the build tree, where a relative --out would name another directory.
  out=$(CDPATH= cd -- "$out" && pwd) || die "cannot resolve $out"
fi

# The pinned configuration: no ambient OCANNL_* setting, in any spelling, reaches either side.
dropped=
while IFS= read -r name; do
  case $name in [Oo][Cc][Aa][Nn][Nn][Ll]_*) ;; *) continue ;; esac
  [ "$name" = OCANNL_BACKEND ] || dropped="$dropped $name"
  unset "$name"
done < <(compgen -e)
[ -z "$dropped" ] || echo "$me: ambient settings removed:$dropped" >&2
export OCANNL_BACKEND=$backend

# `dir=$(...) &&`, not `cd "$(...)"`: Bash 3.2 takes `cd ""` as a success, so a failing
# rev-parse would name the current directory.
git_common=$(cd "$repo" && dir=$(git rev-parse --git-common-dir) && cd "$dir" && pwd -P) || die "cannot find $repo's git directory"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/$me.XXXXXX") || die "cannot create a temporary directory"
[ -n "$out" ] || out=$tmp/out
mkdir -p "$out" || die "cannot create $out"
wt=$tmp/tree
wt_added=0 wt_admin=
remove_tree() {
  [ "$wt_added" = 1 ] || return 0
  wt_added=0
  # Only this invocation's registration goes: never a repository-wide `worktree prune`, which
  # could unregister another worktree whose path is unavailable for the moment.
  git -C "$repo" worktree remove --force "$wt" >/dev/null 2>&1 && return 0
  rm -rf "${wt:?}"
  case $wt_admin in
    "$git_common"/worktrees/?*) rm -rf "${wt_admin:?}" ;;
  esac
}
cleanup() {
  remove_tree
  rm -rf "${tmp:?}"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

pins=(dropout_mask_varies row_glb_reach_executed shape_program_sweep)
pin_args() { # PIN: the pin's arguments
  case $1 in shape_program_sweep) echo --list-known ;; esac
}

# side ROLE SHA: check SHA out in the worktree, build it, and run the pins into $out/ROLE.
side() {
  local role=$1 sha=$2 dir pin resolved targets=() st
  if [ "$wt_added" = 0 ]; then
    git -C "$repo" -c core.hooksPath=/dev/null worktree add --detach --quiet "$wt" "$sha" \
      >"$tmp/log" 2>&1 || { cat "$tmp/log" >&2; die "$role: cannot check $sha out in a worktree"; }
    wt_added=1
    wt_admin=$(dir=$(git -C "$wt" rev-parse --absolute-git-dir) && cd "$dir" && pwd -P) 2>/dev/null || wt_admin=
  else
    git -C "$wt" -c core.hooksPath=/dev/null checkout --detach --quiet "$sha" >"$tmp/log" 2>&1 ||
      { cat "$tmp/log" >&2; die "$role: cannot check $sha out in the worktree"; }
  fi
  targets=(./test/operations/ocannl_config ./test/config/ocannl_read_config.exe)
  for pin in "${pins[@]}"; do targets+=("./test/operations/$pin.exe"); done
  dune build --root "$wt" --build-dir "$wt/_build" --no-print-directory ${jobs:+-j "$jobs"} \
    "${targets[@]}" >"$tmp/log" 2>&1 || {
    tail -n 40 "$tmp/log" >&2; die "$role: dune failed to build the pins, test/operations/ocannl_config or the configuration reader of ${sha:0:12}"; }
  dir=$wt/_build/default/test/operations
  [ -f "$dir/ocannl_config" ] ||
    die "$role: ${sha:0:12} leaves no test/operations/ocannl_config: its pins would run on whatever backend Context.auto finds"
  resolved=$(cd "$dir" && ../config/ocannl_read_config.exe --read=backend --output=stdout 2>"$tmp/reader.err") || {
    cat "$tmp/reader.err" >&2; die "$role: the configuration reader of ${sha:0:12} failed"; }
  [ "$resolved" = "$backend" ] ||
    die "$role: ${sha:0:12}'s configuration resolves backend '$resolved' where '$backend' was pinned"
  mkdir -p "$out/$role" || die "cannot create $out/$role"
  for pin in "${pins[@]}"; do
    st=0
    # shellcheck disable=SC2046 # pin_args prints whole words
    (cd "$dir" && "./$pin.exe" $(pin_args "$pin") </dev/null >"$out/$role/$pin.stdout" 2>"$tmp/$pin.stderr") || st=$?
    echo "$st" >"$out/$role/$pin.status"
    untimed <"$tmp/$pin.stderr" >"$out/$role/$pin.stderr" || die "cannot filter $pin's stderr"
  done
  echo "$me: $role ${sha:0:12} built and run (backend $resolved)" >&2
}

# untimed: a pin's stderr without its `(timing, not compared) ` lines.
untimed() {
  sed '/^(timing, not compared) /d'
}

side base "$base"
side head "$head"
remove_tree

rc=0
(cd "$out" && diff -ru base head) >"$tmp/diff" || rc=$?
[ "$rc" -le 1 ] || { cat "$tmp/diff" >&2; die "diff failed (exit $rc)"; }
# The two header lines after each `diff -ru` line carry the files' mtimes: drop them, so the same
# two revisions always give the same text.
awk 'hdr > 0 { sub(/\t.*/, ""); hdr-- } /^diff -ru / { hdr = 2 } { print }' "$tmp/diff" >"$out/pins.diff" ||
  die "cannot write $out/pins.diff"
cat "$out/pins.diff"
differ=0
for pin in "${pins[@]}"; do
  if diff -q "$out/base/$pin.stdout" "$out/head/$pin.stdout" >/dev/null &&
    diff -q "$out/base/$pin.stderr" "$out/head/$pin.stderr" >/dev/null &&
    diff -q "$out/base/$pin.status" "$out/head/$pin.status" >/dev/null; then
    echo "$me: SAME     $pin (exit $(cat "$out/head/$pin.status"))" >&2
  else
    echo "$me: DIFFERS  $pin (exit $(cat "$out/base/$pin.status") at base, $(cat "$out/head/$pin.status") at head)" >&2
    differ=$((differ + 1))
  fi
done
if [ "$rc" = 0 ] && [ "$differ" = 0 ]; then
  echo "$me: no difference between ${base:0:12} and ${head:0:12} over ${#pins[@]} pins (backend $backend)" >&2
elif [ "$rc" = 1 ] && [ "$differ" -gt 0 ]; then
  echo "$me: $differ of ${#pins[@]} pins differ between ${base:0:12} and ${head:0:12} (backend $backend)" >&2
else
  die "diff (exit $rc) and the per-pin comparison ($differ differing) disagree"
fi
exit "$rc"
