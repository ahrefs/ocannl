#!/usr/bin/env bash
# Compare the code the backends emit at two revisions (gh-ocannl-2798): the evidence a
# behaviour-preserving codegen refactor owes that emitted text did not move, beyond the sample the
# goldens pin.
# Usage: tools/codegen-corpus-diff.sh [-C REPO] [-j N] [--out DIR] [--base-corpus DIR]
#                                     [--targets FILE]
#                                     [(--logged | --logged-only) [--allow-gpu-logged]]
#                                     BASE [HEAD]
#        tools/codegen-corpus-diff.sh [-C REPO] [--targets FILE] --list BASE [HEAD]
#
# Each revision is checked out in a throwaway `git worktree add --detach` (no checkout of REPO
# moves, no hook runs), both at the SAME path one after the other, so a path the emitters embed
# reads the same on both sides. There each alias is built by its own `dune build`, with
# `output_debug_files_in_build_directory=true` and `autotune_search=false` in the environment, and
# the files it leaves under a `build_files/` directory are moved out before the next alias runs:
# variants running one executable write one `build_files/<exe>/` directory, and harvested together
# the last writer would hide the others. The aliases are the inventory's codegen list: the lines
# of `test/operations/codegen_text_inventory.expected`'s section `== the aliases a codegen change
# runs ==`, read at BASE and at HEAD each on its own (a revision without the file, the section or
# an alias in it refuses the run) and then united. --targets FILE replaces the inventory with its
# `@ALIAS` lines (blank and `#` lines skipped). Every alias is built as dune builds it (recursive
# aliases, aliases of directories dune creates and aliases enabled only under a mode's settings
# included). Every alias's exit status is compared on every row, so an alias one side does not
# define, or a build killed on one side, is a STATUS; an alias the inventory lists at one revision
# only is an INVENTORY difference. A build that did not run to its end (exit 126 or more: not
# executable, not found, a signal) refuses the run.
# Equal statuses are no difference; an alias failing alike on both sides with no file contributes
# no corpus and is named NO CORPUS on stderr and counted in the verdict line. Named by --targets,
# an `unlogged-golden` alias with equal nonzero exit on both sides is tolerated by default (named on
# its own NO CORPUS (unlogged-golden) line and counted in the verdict); every other fileless failure
# (`empty-alias`, `test-failure`, unclassified `NO CORPUS`, or differing nonzero statuses) refuses
# the run naming each alias and its kind. Because --targets still refuses any `empty-alias` (for
# example, a CUDA-only alias such as @test/operations/runtest-cuda_wmma_floor on cc), filter
# backend-specific aliases out of a --targets list for the selected backend.
#
# NO CORPUS kind classification (closed allowlist over the dune build logs): logs are read ONLY
# for aliases with nonzero exit and 0 harvested files on both sides, to name a kind; classification
# never alters byte comparisons or recorded build statuses, and under --targets determines only
# whether an equal-status fileless failure is tolerated (`unlogged-golden`) or refuses (exit 2). After stripping ANSI escapes, optional dune
# `Entering/Leaving directory` banners, and leading/trailing blank lines, each side's log is
# matched against four closed forms:
#   empty-alias      the entire normalized log is dune's empty-alias diagnostic for that exact
#                    alias name and directory (`Error: Alias "<name>" specified on the command
#                    line is empty. It is not defined in <dir> or any of its descendants.`,
#                    with an optional `Hint: did you mean ...` line);
#   unlogged-golden  in `logged` mode only, when either `plain` also ran (`--logged`) and the alias
#                    exited 0 in `plain` mode on both sides, OR `plain` did not run (`--logged-only`,
#                    where an identically broken plain golden cannot be separated without running
#                    plain), and the normalized log starts with a dune `.expected` golden diff
#                    (`File "...expected", line ...:` followed optionally by dune's echoed
#                    `git --no-pager diff --no-index` / `diff -u` command line under `CI=true` or
#                    `--always-show-command-line`, then `diff --git ` or `--- `, with no
#                    top-level `Error:`) or a dune test-stanza failure (`File "...dune",
#                    line(s) ...:` with numbered stanza snippet and optional `^` underline, and no
#                    top-level `Error:` line anywhere in the log, plus a `FAIL:`/`FAILED:` line)
#                    -- covering tests whose goldens or in-memory claims are taken without routine
#                    logging (such as arrayjit's in-memory codegen goldens);
#   test-failure     a golden diff or dune test/rule action failure (same closed header forms, no
#                    top-level `Error:` line anywhere in the log) that is not `unlogged-golden`;
#   plain NO CORPUS  any other log (missing log, compile/parse `Error:`, unrecognised output, or
#                    base and head logs disagreeing on kind): stays plain NO CORPUS without a
#                    fabricated kind.
#
# --logged repeats every alias in a second build directory with routine logging on
# (`debug_log_from_routines=true`, `log_level=2`, `debug_log_to_stream_files=true`), the emitters'
# logging paths. --logged-only runs only that logged pass (`modes: logged`), skipping the plain
# build when plain has already been verified on the same revision pair; it is mutually exclusive
# with --logged. On a GPU backend (cuda, hip, metal, or unresolved auto from ocannl_config),
# routine logging through device printf costs 13 to 22 minutes per alias (hours for the full
# corpus), so --logged and --logged-only are refused on GPU backends (exit 2) unless
# --allow-gpu-logged is passed; run them on cc (`OCANNL_BACKEND=cc`), where the shared logging
# emitters are covered.
#
# --base-corpus DIR reuses a kept base side from an earlier `--out DIR` run read-only (never
# modifying DIR and never silently rebuilding base). DIR must hold `base/`, `base.status`,
# `base.key`, and `logs/base.<k>.log`, and `--out` must not lie inside DIR (accounting for
# symlinks and equivalent paths through existing parent directories). `base.key` keys the base
# side by format version, full base SHA, resolved canonical backend (unresolved `auto` is refused
# for reuse because `Context.auto` probes hardware availability per host), modes, whether any base
# corpus file embedded its worktree path (`worktree_path_embedded=no` is required so reusing base
# at another worktree path cannot introduce spurious diffs), every `OCANNL_*` environment variable
# that reached the build (case-insensitive `ocannl_*`, including build-reaching `OCANNL_TOOL_*`
# hooks such as `OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE`, excluding only the two settings this
# script always overwrites: `OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY` and
# `OCANNL_AUTOTUNE_SEARCH`), and the exact sorted alias list. Because shared dune rules run under
# the first alias in sorted order, a head whose inventory adds or drops an alias changes the union
# list and is refused on `aliases` (exit 2) rather than partially rebuilt. Any key mismatch,
# missing key/status/log file, or per-row/total file count differing from `base.status` refuses
# with exit 2 naming the offending field before building head. Boundary: a retained corpus is for
# reuse by the same person on the same box within a piece of work. The key guards against honest
# mismatches, and the tool does not defend against a corpus edited by hand or a path built to
# defeat the check.
#
# HEAD defaults to the commit checked out in REPO; REPO to the repository holding this script.
# OCANNL_BACKEND and any other OCANNL_* setting in the caller's environment reach both sides
# alike; unset, the backend is the one test/config/ocannl_config names. --list prints the
# aliases, one per line, and builds nothing.
#
# The search is off because a tuned schedule is the winner of a timed search, so the code a search
# emits moves from run to run; with it off every `Autotune.tune` compiles the untuned default,
# deterministically. What only a search emits (its candidates, its winner) is outside the corpus.
#
# The corpus is every emitted source an alias leaves under `build_files/`: `.c`, `.h`, `.cu`,
# `.hip`, `.metal` (kernels), `.ll` and `.cd` (the lowered and assignment IR). Any other file there
# is counted by extension on stderr and not compared. A file a process names after itself
# (Utils.owned_artifact_name: `<kernel>_pid<N>_n<nonce>_run<K>.<ext>`) is harvested with the pid
# and the nonce, which no two runs share, written `_pidX_nX_`. Two files of one alias left with one
# name (two processes compiling one kernel at one run id) are all renamed by their content's
# object id (`git hash-object`), `.<hash>`, so they pair by content whatever order they were found
# in; equal hashes are confirmed byte for byte.
#
# The verdict is byte identity: exit 0 says every corpus file has a byte-identical counterpart on
# the other side (paired by alias, mode and path), every alias's build status agrees, and the
# number of files compared is the number each side harvested. Every file that is not identical is
# a difference, and stderr labels it to help the reader:
#   RENUMBERED  equal to the other side's once the counters the lowering mints are renamed by first
#               appearance in each file -- loop symbols `i<N>` (plus their emitter derivations
#               `i<N>_chunk`, `i<N>_lo`, `i<N>_hi`, `lred_v_i<N>__`, `lred_partials_i<N>__`,
#               `wred_v_i<N>__`, `wred_partials_i<N>__`, `vred_total_i<N>__`, and
#               `vred_i<N>_<r>_<c>__`) and scope-local ids (`v<N>_` and `ocannl_acc_touched_<N>`),
#               each a counter the code outside string literals and comments names, spelled without
#               a leading zero. The renaming is textual: a label printed verbatim that happens to
#               spell a counter (an `Embed_dim` label, a tensor label) is renamed with it, so
#               RENUMBERED is a hint for reading the diff, never a pass;
#   DIFFERS     every other difference;
#   ADDED / REMOVED  a file one side alone emits;
#   STATUS      an alias whose `dune build` exit status differs between the sides (a test
#               failing on one side only, an alias one side does not define), followed by the last
#               20 lines of each failing side's dune log on stderr (with or without --out);
#   INVENTORY   an alias the inventory lists at one revision only;
# then a closing `codegen-corpus-diff:` verdict line with the counts. stdout is `diff -u` of every
# file that is not identical (its raw text, labelled base/PATH and head/PATH) and an `Only in
# base|head: PATH` line for each file one side lacks. PATH is `MODE/ALIAS/PATH-UNDER-_build/default`
# (MODE `plain` or `logged`). A test's own verdict is otherwise not read: the environment above can
# fail a golden on both sides alike. A rule two aliases share (a target both depend on) runs once,
# under the first alias in sorted order, so its files are that alias's on both sides; a change to
# the dune rules themselves that moves them shows as REMOVED and ADDED, never as silence. A tensor
# node's id (`n<N>`) is the model's, not a counter the lowering mints, and is never renamed.
# --out DIR keeps both trees (DIR/base, DIR/head), each side's per-alias statuses
# (DIR/base.status, DIR/head.status: `MODE ALIAS EXIT FILES`), base's reuse key (DIR/base.key),
# its dune logs (DIR/logs) and the diff (DIR/corpus.diff); DIR must not exist yet. Combined with
# --base-corpus BDIR, --out DIR keeps DIR/head, DIR/head.status, DIR/logs (head logs) and
# DIR/corpus.diff while reading base read-only from BDIR.
#
# Each alias is a dune invocation of its own, so the run costs the aliases' tests plus a dune start
# per alias, on each side, twice with --logged; it takes no fleet slot itself: on a fleet box run
# it under `fleet-worker.sh execution slot` (with `--cpu` when the backend holds no GPU). -j N is
# passed to dune. It drives dune directly, without tools/test-run.sh's device-health probe or
# per-test and width caps: the corpus the rows owe is cc's, and a GPU backend's run in a GPU slot
# stalls on a hung device as a bare dune would. Library builds are shared through the dune cache;
# `--cache=enabled-except-user-rules` keeps a rule running a test from being restored from it
# instead of run.
#
# Exit status: 0 the corpora are byte-identical, as above; 1 some file is RENUMBERED, DIFFERS, is
# ADDED or REMOVED, some STATUS differs, or the inventories differ; 2 a usage error, --logged or
# --logged-only on a GPU backend without --allow-gpu-logged, a --base-corpus mismatch or
# missing/corrupt file or count discrepancy, an unresolvable revision, a failed worktree, an
# inventory that cannot be read or lists no alias at either revision, a --targets alias built at
# neither revision other than a tolerated `unlogged-golden` (a nonzero exit and no file on both
# sides, whatever the two statuses), a build that did not run to its end (exit 126 or more), a
# mode whose corpus is empty on a side (a corpus that went blind is no verdict), or a step of the
# comparison that failed (cmp, comm, sort, find included) or accounted for fewer files than were
# harvested.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=codegen-corpus-diff
die() { echo "$me: $*" >&2; exit 2; }
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 2
jobs= out= base_corpus= targets= logged=0 logged_only=0 allow_gpu_logged=0 list=0 revs=()
while [ $# -gt 0 ]; do
  case $1 in
    -C) [ $# -ge 2 ] && [ -n "$2" ] || die "-C needs a repository"; repo=$2; shift ;;
    -j) [ $# -ge 2 ] || die "-j needs a count"
        case $2 in '' | *[!0-9]* | 0) die "-j needs a positive count, not '$2'" ;; esac
        jobs=$2; shift ;;
    --out) [ $# -ge 2 ] && [ -n "$2" ] || die "--out needs a directory"; out=$2; shift ;;
    --base-corpus) [ $# -ge 2 ] && [ -n "$2" ] || die "--base-corpus needs a directory"; base_corpus=$2; shift ;;
    --targets) [ $# -ge 2 ] && [ -n "$2" ] || die "--targets needs a file"; targets=$2; shift ;;
    --logged) logged=1 ;;
    --logged-only) logged_only=1 ;;
    --allow-gpu-logged) allow_gpu_logged=1 ;;
    --list) list=1 ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option '$1'" ;;
    *) revs+=("$1") ;;
  esac
  shift
done
[ "${#revs[@]}" -ge 1 ] && [ "${#revs[@]}" -le 2 ] ||
  die "usage: tools/codegen-corpus-diff.sh [-C REPO] [-j N] [--out DIR] [--base-corpus DIR] [--targets FILE] [(--logged | --logged-only) [--allow-gpu-logged] | --list] BASE [HEAD]"
[ "${#revs[@]}" = 2 ] || revs+=(HEAD)
[ "$logged" = 0 ] || [ "$logged_only" = 0 ] || die "--logged and --logged-only are mutually exclusive"
[ "$allow_gpu_logged" = 0 ] || [ "$logged" = 1 ] || [ "$logged_only" = 1 ] ||
  die "--allow-gpu-logged requires --logged or --logged-only"
[ "$list" = 0 ] || [ "$allow_gpu_logged" = 0 ] || die "--list builds nothing: --allow-gpu-logged has nothing to run"
[ "$list" = 0 ] || [ -z "$base_corpus" ] || die "--list builds nothing: --base-corpus has nothing to reuse"
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null
for tool in git dune diff perl; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on PATH"
done
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies, after the opam
# environment above, whose updates could set one.
# shellcheck source=credential-env.sh
. "$here/credential-env.sh" || die "cannot read $here/credential-env.sh"
eval "$(credential_env_scrub_text)" || die "cannot remove credential variables:$credential_env_left"
# Every build goes to the throwaway worktree's own build directories, which is where the corpus is
# read: an exported DUNE_BUILD_DIR would send it elsewhere.
unset DUNE_BUILD_DIR
repo=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die "not a git repository: $repo"
base=$(git -C "$repo" rev-parse --verify --quiet "${revs[0]}^{commit}") || die "BASE does not resolve to a commit: ${revs[0]}"
head=$(git -C "$repo" rev-parse --verify --quiet "${revs[1]}^{commit}") || die "HEAD does not resolve to a commit: ${revs[1]}"
if [ -n "$targets" ]; then
  [ -f "$targets" ] || die "--targets $targets is not a file"
fi
if [ -n "$out" ]; then
  [ "$list" = 0 ] || die "--list builds nothing: --out has nothing to keep"
  [ ! -e "$out" ] || die "--out $out already exists"
fi
if [ -n "$base_corpus" ]; then
  [ -d "$base_corpus" ] || die "--base-corpus $base_corpus is not a directory"
  if [ -n "$out" ]; then
    out_real=$(perl -MCwd=abs_path -MFile::Spec -e '
      use strict; use warnings;
      my ($bc, $out_path) = @ARGV;
      my $bc_real = abs_path($bc);
      die "cannot resolve --base-corpus '\''$bc'\''\n" unless defined $bc_real;
      $bc_real =~ s{/+$}{} unless $bc_real eq "/";
      my $abs = File::Spec->rel2abs($out_path);
      my $cur = "/";
      for my $c (split m{/}, $abs) {
        next if $c eq "" || $c eq ".";
        if ($c eq "..") {
          if (-e $cur) {
            my $up = abs_path("$cur/..");
            die "cannot resolve parent of --out '\''$out_path'\''\n" unless defined $up;
            $cur = $up;
          } else {
            $cur =~ s{/[^/]+$}{};
            $cur = "/" if $cur eq "";
          }
        } else {
          my $next = ($cur eq "/" ? "" : $cur) . "/$c";
          if (-e $next || -l $next) {
            my $res = abs_path($next);
            $cur = defined $res ? $res : $next;
          } else {
            $cur = $next;
          }
        }
      }
      $cur =~ s{/+$}{} unless $cur eq "/";
      if ($cur eq $bc_real || ($bc_real eq "/" ? 1 : index($cur, "$bc_real/") == 0)) {
        die "--out '\''$out_path'\'' lies inside --base-corpus '\''$bc'\'' (read-only base cannot hold --out)\n";
      }
      print "$cur\n";
    ' "$base_corpus" "$out" 2>&1) || die "$out_real"
    [ ! -e "$out_real" ] || die "--out $out already exists ($out_real)"
    out=$out_real
  fi
fi

# resolve_backend SHA: resolve the canonical backend for SHA from OCANNL_BACKEND or, unset,
# SHA:test/config/ocannl_config (`auto` when OCANNL_NO_CONFIG_FILE is enabled, the file is absent,
# or the file names no backend -- matching OCANNL's Context.auto GPU-first probe order).
resolve_backend() {
  local sha=$1 raw='' cfg=''
  if [ -n "${OCANNL_BACKEND:-}" ]; then
    raw=$OCANNL_BACKEND
  elif [ -n "${OCANNL_NO_CONFIG_FILE:-}" ] && [ "$OCANNL_NO_CONFIG_FILE" != false ]; then
    raw=auto
  elif git -C "$repo" cat-file -e "$sha:test/config/ocannl_config" 2>/dev/null; then
    cfg=$(git -C "$repo" show "$sha:test/config/ocannl_config" 2>/dev/null) ||
      die "cannot read test/config/ocannl_config at ${sha:0:12}"
    raw=$(printf '%s\n' "$cfg" | awk -F= '
      /^[[:space:]]*(#|$)/ { next }
      {
        k = $1; gsub(/^[[:space:]]+|[[:space:]]+$/, "", k)
        if (tolower(k) == "backend") {
          v = substr($0, index($0, "=") + 1)
          gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
          val = v
        }
      }
      END { print val }
    ')
    [ -n "$raw" ] || raw=auto
  else
    raw=auto
  fi
  raw=$(printf '%s' "$raw" | tr '[:upper:]' '[:lower:]')
  case $raw in
    sync_cc) printf 'cc' ;;
    multicore_cc) printf 'multidev_cc' ;;
    *) printf '%s' "$raw" ;;
  esac
}

base_backend=$(resolve_backend "$base") || exit 2
head_backend=$(resolve_backend "$head") || exit 2
if [ "$list" = 0 ] && { [ "$logged" = 1 ] || [ "$logged_only" = 1 ]; } && [ "$allow_gpu_logged" = 0 ]; then
  logged_flag=--logged
  [ "$logged_only" = 0 ] || logged_flag=--logged-only
  for b in "$base_backend" "$head_backend"; do
    case $b in
      cuda | hip | metal | auto)
        die "$logged_flag with GPU backend '$b' is refused (routine logging through device printf costs 13 to 22 minutes per alias -- hours for the corpus); run $logged_flag on cc instead (OCANNL_BACKEND=cc), or pass --allow-gpu-logged to override" ;;
    esac
  done
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/$me.XXXXXX") || die "cannot create a temporary directory"
wt=$tmp/tree
wt_added=0 wt_admin=
git_common=$(cd "$repo" && cd "$(git rev-parse --git-common-dir)" && pwd -P) || die "cannot find $repo's git directory"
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

nl='
'
inventory=test/operations/codegen_text_inventory.expected
section='== the aliases a codegen change runs =='
# inventory_aliases SHA: the section's alias lines at SHA. Read fail-closed, each revision on its
# own before the union: the section runs to its first empty line, prose first, then nothing but
# aliases. A revision without the file, without the section, with a section listing no alias or of
# any other shape refuses the run -- one side's list never stands in for the other's.
inventory_aliases() {
  git -C "$repo" cat-file -e "$1:$inventory" 2>/dev/null || die "no $inventory at ${1:0:12}"
  git -C "$repo" show "$1:$inventory" >"$tmp/inventory" 2>"$tmp/err" || {
    cat "$tmp/err" >&2; die "cannot read $inventory at $1"; }
  awk -v section="$section" '
    $0 == section { found = 1; inside = 1; next }
    inside && $0 == "" { inside = 0; next }
    inside && /^@/ { seen = 1; print; next }
    inside && seen { bad = $0; exit }
    END {
      if (bad != "") { print "BAD " bad; exit 1 }
      if (!found) { print "NO SECTION"; exit 1 }
      if (!seen) { print "NO ALIAS"; exit 1 }
    }
  ' "$tmp/inventory" >"$tmp/section" || die "cannot read the alias section of $inventory at ${1:0:12}: $(tail -n 1 "$tmp/section")"
  cat "$tmp/section"
}
if [ -n "$targets" ]; then
  awk '/^[[:space:]]*(#|$)/ { next } { print }' "$targets" >"$tmp/aliases.raw" || die "cannot read $targets"
  source_desc="--targets $targets"
else
  inventory_aliases "$base" >"$tmp/inventory.base" || exit 2
  inventory_aliases "$head" >"$tmp/inventory.head" || exit 2
  cat "$tmp/inventory.base" "$tmp/inventory.head" >"$tmp/aliases.raw" || die "cannot unite the inventories"
  source_desc="$inventory at both revisions"
fi
env LC_ALL=C sort -u "$tmp/aliases.raw" >"$tmp/aliases" || die "cannot sort the aliases"
while IFS= read -r alias; do
  case $alias in
    @[A-Za-z0-9_]*) case ${alias#@} in *[!A-Za-z0-9_./-]* | *..* | /*) die "not an alias: '$alias' ($source_desc)" ;; esac ;;
    *) die "not an alias: '$alias' ($source_desc)" ;;
  esac
done <"$tmp/aliases"
n_aliases=$(wc -l <"$tmp/aliases" | tr -d ' ')
[ "$n_aliases" -gt 0 ] || die "no alias to build ($source_desc)"
if [ "$list" = 1 ]; then
  cat "$tmp/aliases"
  exit 0
fi
modes=plain
if [ "$logged_only" = 1 ]; then
  modes=logged
elif [ "$logged" = 1 ]; then
  modes="plain logged"
fi
expected_rows=$((n_aliases * $(printf '%s\n' $modes | wc -l | tr -d ' ')))

# capture_ocannl_env: every OCANNL_* (case-insensitive) variable that reaches the build, sorted,
# escaped as `env NAME=VALUE`. Excludes only the two settings build() unconditionally overwrites
# in every mode; build-reaching OCANNL_TOOL_* hooks (e.g. OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE)
# stay in the key.
capture_ocannl_env() {
  perl -e '
    for my $k (sort keys %ENV) {
      next unless $k =~ /^ocannl_/i;
      next if $k eq "OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY" || $k eq "OCANNL_AUTOTUNE_SEARCH";
      my $v = $ENV{$k};
      $v =~ s/\\/\\\\/g;
      $v =~ s/\n/\\n/g;
      $v =~ s/\r/\\r/g;
      $v =~ s/\0/\\0/g;
      print "env $k=$v\n";
    }
  '
}
capture_ocannl_env >"$tmp/current.env" || die "cannot capture OCANNL_* environment"

# check_worktree_path_embedded DIR WT WT_REAL: print `yes` if any file under DIR contains WT or
# WT_REAL, else `no`.
check_worktree_path_embedded() {
  local dir=$1 p1=$2 p2=$3
  perl -MFile::Find -e '
    use strict; use warnings;
    my ($dir, $p1, $p2) = @ARGV;
    my $found = 0;
    find({ no_chdir => 1, wanted => sub {
      return if $found || !-f $_;
      open my $fh, "<:raw", $_ or die "cannot read $_: $!\n";
      local $/;
      my $buf = <$fh>;
      close $fh;
      if (defined $buf && (
            ($p1 ne "" && index($buf, $p1) >= 0) ||
            ($p2 ne "" && index($buf, $p2) >= 0))) {
        $found = 1;
      }
    }}, $dir);
    print $found ? "yes\n" : "no\n";
  ' "$dir" "$p1" "$p2" || die "cannot scan $dir for worktree path"
}

# write_base_key FILE WT_EMBEDDED: write the reuse key for the base corpus just built.
write_base_key() {
  local file=$1 wt_emb=$2 env_n
  env_n=$(wc -l <"$tmp/current.env" | tr -d ' ')
  {
    printf 'format=2\n'
    printf 'base_sha=%s\n' "$base"
    printf 'backend=%s\n' "$base_backend"
    printf 'modes=%s\n' "$modes"
    printf 'worktree_path_embedded=%s\n' "$wt_emb"
    printf 'env_count=%s\n' "$env_n"
    cat "$tmp/current.env"
    printf 'alias_count=%s\n' "$n_aliases"
    sed 's/^/alias /' "$tmp/aliases"
  } >"$file" || die "cannot write $file"
}

# validate_base_corpus DIR: fail-closed check of base.key, base.status, logs, and file counts.
validate_base_corpus() {
  local dir=$1
  [ -f "$dir/base.key" ] || die "--base-corpus $dir: missing base.key"
  [ -f "$dir/base.status" ] || die "--base-corpus $dir: missing base.status"
  [ -d "$dir/base" ] || die "--base-corpus $dir: missing base directory"
  [ -d "$dir/logs" ] || die "--base-corpus $dir: missing logs directory"
  perl -e '
    use strict; use warnings;
    my ($key_file, $want_sha, $want_backend, $want_modes, $env_file, $alias_file) = @ARGV;
    sub slurp {
      open my $fh, "<", $_[0] or die "cannot read $_[0]: $!\n";
      my @l = <$fh>; close $fh; chomp @l; return @l;
    }
    my @lines = slurp($key_file);
    my (%seen, %scalar, %seen_env, %seen_alias, @got_env, @got_aliases);
    my $state = "scalars";
    my ($expect_env, $expect_aliases);
    for my $i (0 .. $#lines) {
      my $l = $lines[$i];
      if ($state eq "env") {
        if (@got_env < $expect_env) {
          $l =~ /^env ([^=]+)=(.*)$/ or die "corrupt base.key: expected env line at line " . ($i + 1) . "\n";
          die "corrupt base.key: duplicate env $1\n" if $seen_env{$1}++;
          push @got_env, $l;
          next;
        }
        $state = "after_env";
      }
      if ($state eq "aliases") {
        if (@got_aliases < $expect_aliases) {
          $l =~ /^alias (\@.+)$/ or die "corrupt base.key: expected alias line at line " . ($i + 1) . "\n";
          die "corrupt base.key: duplicate alias $1\n" if $seen_alias{$1}++;
          push @got_aliases, $1;
          next;
        }
        die "corrupt base.key: trailing line at line " . ($i + 1) . "\n";
      }
      $l =~ /^([a-z_]+)=(.*)$/ or die "corrupt base.key: malformed line " . ($i + 1) . "\n";
      my ($k, $v) = ($1, $2);
      die "corrupt base.key: duplicate field $k\n" if $seen{$k}++;
      if ($k =~ /^(?:format|base_sha|backend|modes|worktree_path_embedded)$/) {
        $state eq "scalars" or die "corrupt base.key: out-of-order field $k\n";
        $scalar{$k} = $v;
      } elsif ($k eq "env_count") {
        $state eq "scalars" or die "corrupt base.key: out-of-order field env_count\n";
        $v =~ /^(?:0|[1-9][0-9]*)$/ or die "corrupt base.key: invalid env_count '\''$v'\''\n";
        $expect_env = $v;
        $state = $v > 0 ? "env" : "after_env";
      } elsif ($k eq "alias_count") {
        ($state eq "after_env" || ($state eq "env" && @got_env == $expect_env))
          or die "corrupt base.key: out-of-order field alias_count\n";
        $v =~ /^(?:0|[1-9][0-9]*)$/ or die "corrupt base.key: invalid alias_count '\''$v'\''\n";
        $expect_aliases = $v;
        $state = "aliases";
      } else {
        die "corrupt base.key: unknown field $k\n";
      }
    }
    for my $req (qw(format base_sha backend modes worktree_path_embedded env_count alias_count)) {
      die "corrupt base.key: missing field $req\n" unless $seen{$req};
    }
    die "corrupt base.key: env_count=$expect_env but found " . scalar(@got_env) . " env line(s)\n"
      unless @got_env == $expect_env;
    die "corrupt base.key: alias_count=$expect_aliases but found " . scalar(@got_aliases) . " alias line(s)\n"
      unless @got_aliases == $expect_aliases;
    die "format mismatch: base corpus has format=$scalar{format}, expected 2\n"
      unless $scalar{format} eq "2";
    die "base_sha mismatch: base corpus has $scalar{base_sha}, current run has $want_sha\n"
      unless $scalar{base_sha} eq $want_sha;
    die "backend mismatch: base corpus has $scalar{backend}, current run has $want_backend\n"
      unless $scalar{backend} eq $want_backend;
    die "backend unresolved (auto): pin OCANNL_BACKEND or supply test/config/ocannl_config to reuse a base corpus\n"
      if $scalar{backend} eq "auto" || $want_backend eq "auto";
    die "modes mismatch: base corpus has '\''$scalar{modes}'\'', current run has '\''$want_modes'\''\n"
      unless $scalar{modes} eq $want_modes;
    die "worktree_path_embedded mismatch: base corpus has worktree_path_embedded=$scalar{worktree_path_embedded} (cannot reuse a base corpus that embeds its worktree path at another path)\n"
      unless $scalar{worktree_path_embedded} eq "no";
    my @want_env = slurp($env_file);
    my %ge = map { /^env ([^=]+)=(.*)$/ ? ($1 => $2) : () } @got_env;
    my %we = map { /^env ([^=]+)=(.*)$/ ? ($1 => $2) : () } @want_env;
    my %all_env = map { $_ => 1 } (keys %ge, keys %we);
    for my $k (sort keys %all_env) {
      my $gv = exists $ge{$k} ? "'\''$ge{$k}'\''" : "<unset>";
      my $wv = exists $we{$k} ? "'\''$we{$k}'\''" : "<unset>";
      die "ocannl_env mismatch ($k): base corpus had $gv, current run has $wv\n"
        if $gv ne $wv;
    }
    my @want_aliases = slurp($alias_file);
    my %ga = map { $_ => 1 } @got_aliases;
    my %wa = map { $_ => 1 } @want_aliases;
    my @only_cur = grep { !$ga{$_} } @want_aliases;
    my @only_base = grep { !$wa{$_} } @got_aliases;
    if (@only_cur || @only_base) {
      my @parts;
      if (@only_cur) {
        my $sample = join(", ", @only_cur[0 .. ($#only_cur < 2 ? $#only_cur : 2)]);
        $sample .= ", ..." if @only_cur > 3;
        push @parts, scalar(@only_cur) . " added in current run ($sample)";
      }
      if (@only_base) {
        my $sample = join(", ", @only_base[0 .. ($#only_base < 2 ? $#only_base : 2)]);
        $sample .= ", ..." if @only_base > 3;
        push @parts, scalar(@only_base) . " only in base corpus ($sample)";
      }
      die "aliases mismatch: " . join("; ", @parts) . "\n";
    }
  ' "$dir/base.key" "$base" "$base_backend" "$modes" "$tmp/current.env" "$tmp/aliases" 2>"$tmp/key.err" ||
    die "--base-corpus $dir: $(cat "$tmp/key.err")"

  # Validate base.status rows, logs, and per-row + total file counts under base/.
  local rows k=0 mode alias r_mode r_alias r_rc r_n per_mode total=0 actual_n total_found
  rows=$(wc -l <"$dir/base.status" | tr -d ' ') || die "--base-corpus $dir: cannot read base.status"
  [ "$rows" = "$expected_rows" ] ||
    die "--base-corpus $dir: base.status has $rows row(s), expected $expected_rows"
  exec 3<"$dir/base.status"
  for mode in $modes; do
    per_mode=0
    while IFS= read -r alias; do
      k=$((k + 1))
      IFS=' ' read -r r_mode r_alias r_rc r_n <&3 ||
        die "--base-corpus $dir: base.status truncated at row $k"
      [ "$r_mode" = "$mode" ] && [ "$r_alias" = "$alias" ] ||
        die "--base-corpus $dir: base.status row $k is '$r_mode $r_alias', expected '$mode $alias'"
      case $r_rc in '' | *[!0-9]*) die "--base-corpus $dir: base.status row $k has invalid exit status '$r_rc'" ;; esac
      case $r_n in '' | *[!0-9]*) die "--base-corpus $dir: base.status row $k has invalid file count '$r_n'" ;; esac
      [ "$r_rc" -lt 126 ] ||
        die "--base-corpus $dir: base.status row $k ($mode $alias) did not run to its end (exit $r_rc)"
      [ -f "$dir/logs/base.$k.log" ] ||
        die "--base-corpus $dir: missing logs/base.$k.log (for $mode $alias)"
      if [ -d "$dir/base/$mode/${alias#@}" ]; then
        actual_n=$(find "$dir/base/$mode/${alias#@}" -type f | wc -l | tr -d ' ') ||
          die "--base-corpus $dir: cannot count files for $mode $alias"
      else
        actual_n=0
      fi
      [ "$actual_n" = "$r_n" ] ||
        die "--base-corpus $dir: file count mismatch for $mode $alias (base.status says $r_n, found $actual_n)"
      per_mode=$((per_mode + r_n))
    done <"$tmp/aliases"
    [ "$per_mode" -gt 0 ] ||
      die "--base-corpus $dir: base.status records 0 emitted file(s) in the $mode build: nothing to compare"
    total=$((total + per_mode))
  done
  exec 3<&-
  total_found=$(find "$dir/base" -type f | wc -l | tr -d ' ') ||
    die "--base-corpus $dir: cannot count files under $dir/base"
  [ "$total_found" = "$total" ] ||
    die "--base-corpus $dir: total file count mismatch under base/ (base.status says $total, found $total_found)"
  echo "$me: base ${base:0:12}: reused $total file(s) from $n_aliases alias(es), modes: $modes (--base-corpus $dir)" >&2
}

if [ -n "$base_corpus" ]; then
  validate_base_corpus "$base_corpus"
fi
[ -n "$out" ] || out=$tmp/out
mkdir -p "$out/logs" || die "cannot create $out"

# canon FILE: FILE with the minted counters renamed canonically, by first appearance.
# Covers both counter families emitted by C_syntax (arrayjit/lib/c_syntax.ml):
#   - loop symbols `i<N>`, plus grid-chunk (`i<N>_chunk|_lo|_hi`), lane/warp/vectorized reduction
#     (`lred_v_i<N>__`, `lred_partials_i<N>__`, `wred_v_i<N>__`, `wred_partials_i<N>__`,
#     `vred_total_i<N>__`, `vred_i<N>_<r>_<c>__`) derivations;
#   - scope-local ids `v<N>_` and guarded-accumulator flags `ocannl_acc_touched_<N>`.
canon() {
  perl -0777 -ne 'my (%i, %v, $n);
    my $re_i = qr/\b(?|()i(0|[1-9]\d*)(?=\b|_(?:chunk|lo|hi)\b)|((?:[lw]red_(?:v|partials)|vred_total)_)i(0|[1-9]\d*)(?=__\b)|(vred_)i(0|[1-9]\d*)(?=_(?:0|[1-9]\d*)_(?:0|[1-9]\d*)__\b))/;
    my $re_v = qr/\b(?|(v)(0|[1-9]\d*)(?=_)|(ocannl_acc_touched_)(0|[1-9]\d*)\b)/;
    (my $code = $_) =~ s{"(?:\\.|[^"\\\n])*"|/\*.*?\*/|//[^\n]*}{ }gs;
    $n = 0; $i{$2} //= $n++ while $code =~ /$re_i/g;
    $n = 0; $v{$2} //= $n++ while $code =~ /$re_v/g;
    s/$re_i/exists $i{$2} ? "$1\0i$i{$2}" : "$1i$2"/ge;
    s/$re_v/exists $v{$2} ? "\0$1$v{$2}" : "$1$2"/ge;
    print' "$1"
}

# harvest BUILD-DEFAULT DEST: move every file under a build_files directory of BUILD-DEFAULT into
# DEST (path-preserving) when its extension is in the corpus, delete the others after counting
# them in $tmp/other; print how many moved.
harvest() {
  local src=$1 dest=$2 f rel to n=0
  : >"$tmp/found"
  if [ -d "$src" ]; then
    find "$src" -path '*/build_files/*' -type f -print0 >"$tmp/found" 2>"$tmp/find.err" || {
      cat "$tmp/find.err" >&2; die "cannot list the files under $src"; }
  fi
  : >"$tmp/clashes"
  while IFS= read -r -d '' f; do
    rel=${f#"$src"/}
    case $rel in *"$nl"*) die "a harvested path holds a newline: $rel" ;; esac
    case $f in
      *.c | *.h | *.cu | *.hip | *.metal | *.ll | *.cd)
        case $rel in
          *_pid[0-9]*_n*_run[0-9]*)
            rel=$(printf '%s\n' "$rel" | sed -E 's/_pid[0-9]+_n[0-9a-f]+_run([0-9]+)/_pidX_nX_run\1/g') ||
              die "cannot rename $f" ;;
        esac
        to=$rel
        if [ -e "$dest/$rel" ] || [ -e "$dest/$rel.clash" ]; then
          # Two processes left one name: every file of the name is renamed below by its content.
          [ -e "$dest/$rel.clash" ] || { mv "$dest/$rel" "$dest/$rel.clash.0" && : >"$dest/$rel.clash" &&
            printf '%s\n' "$rel" >>"$tmp/clashes"; } || die "cannot set $rel aside"
          to=$rel.clash.$n
        fi
        mkdir -p "$dest/$(dirname -- "$to")" && mv "$f" "$dest/$to" || die "cannot move $f"
        n=$((n + 1)) ;;
      *) case ${f##*/} in *.*) echo "${f##*.}" ;; *) echo "(none)" ;; esac >>"$tmp/other" ;;
    esac
  done <"$tmp/found"
  # A name several processes left: each of its files is named by its content's object id (git's
  # hash of its bytes), so the same multiset of contents gets the same names whatever order the
  # files were found in. Files sharing an id are compared byte for byte: equal, they are one
  # content several times, numbered `+` whichever is which; unequal (a hash collision) refuses.
  local sum st
  while IFS= read -r rel; do
    rm -f "$dest/$rel.clash" || die "cannot clear $rel"
    for f in "$dest/$rel".clash.*; do
      git hash-object --no-filters -- "$f" >"$tmp/clash.sum" 2>"$tmp/clash.err" || {
        cat "$tmp/clash.err" >&2; die "cannot hash $f"; }
      read -r sum <"$tmp/clash.sum" || die "cannot hash $f"
      case $sum in *[!0-9a-f]* | '') die "cannot read the hash of $f: '$sum'" ;; esac
      to=$rel.$sum
      while [ -e "$dest/$to" ]; do
        st=0
        cmp -s "$f" "$dest/$to" || st=$?
        [ "$st" -le 1 ] || die "cmp failed (exit $st) on $f and $dest/$to"
        [ "$st" = 0 ] || die "$f and $dest/$to share the hash $sum but differ"
        to=$to+
      done
      mv "$f" "$dest/$to" || die "cannot rename $f"
    done
  done <"$tmp/clashes"
  if [ -d "$src" ]; then
    find "$src" -type d -name build_files -prune -exec rm -rf {} + || die "cannot clear the build_files/ under $src"
  fi
  echo "$n"
}

# build ROLE SHA: build every alias of every mode at SHA, harvesting each into $out/ROLE/MODE/ALIAS.
build() {
  local role=$1 sha=$2 mode alias bdir rc n total=0 k=0 per_mode
  git -C "$repo" -c core.hooksPath=/dev/null worktree add --detach --quiet "$wt" "$sha" \
    >"$tmp/log" 2>&1 || { cat "$tmp/log" >&2; die "$role: cannot check $sha out in a worktree"; }
  wt_added=1
  wt_admin=$(cd "$(git -C "$wt" rev-parse --absolute-git-dir)" && pwd -P) 2>/dev/null || wt_admin=
  : >"$out/$role.status"
  for mode in $modes; do
    bdir=$wt/_build_$mode
    per_mode=0
    while IFS= read -r alias; do
      k=$((k + 1))
      rc=0
      if [ "$mode" = logged ]; then
        env OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=true OCANNL_AUTOTUNE_SEARCH=false \
          OCANNL_DEBUG_LOG_FROM_ROUTINES=true OCANNL_LOG_LEVEL=2 OCANNL_DEBUG_LOG_TO_STREAM_FILES=true \
          dune build --root "$wt" --build-dir "$bdir" --cache=enabled-except-user-rules \
          ${jobs:+-j "$jobs"} "$alias" >"$out/logs/$role.$k.log" 2>&1 || rc=$?
      else
        env OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=true OCANNL_AUTOTUNE_SEARCH=false \
          dune build --root "$wt" --build-dir "$bdir" --cache=enabled-except-user-rules \
          ${jobs:+-j "$jobs"} "$alias" >"$out/logs/$role.$k.log" 2>&1 || rc=$?
      fi
      n=$(harvest "$bdir/default" "$out/$role/$mode/${alias#@}") || exit 2
      printf '%s %s %s %s\n' "$mode" "$alias" "$rc" "$n" >>"$out/$role.status" || die "cannot write $out/$role.status"
      per_mode=$((per_mode + n))
    done <"$tmp/aliases"
    # Each mode asked for is a corpus of its own: one that went blind is no verdict, whatever the
    # other mode found. For --targets, defer this refusal until both sides' statuses and logs are
    # classified, so a --targets list whose aliases all fail/are empty names each alias and kind.
    if [ -z "$targets" ] && [ "$per_mode" -eq 0 ]; then
      tail -n 30 "$out/logs/$role.$k.log" >&2
      die "$role ($sha): no emitted source under any build_files/ of $n_aliases alias(es) in the $mode build: nothing to compare"
    fi
    total=$((total + per_mode))
  done
  if [ "$role" = base ]; then
    local wt_real wt_emb
    wt_real=$(cd "$wt" && pwd -P) 2>/dev/null || wt_real=
    if [ -d "$out/base" ]; then
      wt_emb=$(check_worktree_path_embedded "$out/base" "$wt" "$wt_real") || exit 2
    else
      wt_emb=no
    fi
    write_base_key "$out/base.key" "$wt_emb"
  fi
  echo "$me: $role ${sha:0:12}: $total file(s) from $n_aliases alias(es), modes: $modes" >&2
  remove_tree
}

: >"$tmp/other"
if [ -n "$base_corpus" ]; then
  base_root=$base_corpus/base
  base_status=$base_corpus/base.status
  base_logs=$base_corpus/logs
else
  base_root=$out/base
  base_status=$out/base.status
  base_logs=$out/logs
  build base "$base"
fi
build head "$head"

# Every alias of every mode has one status line per side, and every row's exit status is
# compared, whatever it is: a difference is a STATUS. A build whose exit status the shell reserves
# for one that did not run to its end -- 126 (not executable), 127 (not found), 128 or more (a
# signal) -- on either side refuses the run: it says nothing of what that alias would have emitted.
for role in base head; do
  sfile=$out/$role.status
  [ "$role" != base ] || sfile=$base_status
  rows=$(wc -l <"$sfile" | tr -d ' ') || die "cannot read $sfile"
  [ "$rows" = "$expected_rows" ] || die "$sfile has $rows row(s), not $expected_rows"
  awk '$3 >= 126 { print $1, $2, $3 }' "$sfile" >"$tmp/$role.killed" || die "cannot read $sfile"
  [ ! -s "$tmp/$role.killed" ] ||
    die "$role: a build did not run to its end (exit 126 or more: not executable, not found, a signal): $(awk '{ printf "%s%s %s exit %s", (NR > 1 ? ", " : ""), $1, $2, $3 }' "$tmp/$role.killed")"
done
status_tail_lines=20
# print_status_log_tail ROLE LOG: print the last $status_tail_lines lines of a failing side's dune
# log on stderr (ANSI escapes stripped; the saved raw log under --out/logs is untouched).
print_status_log_tail() {
  local role=$1 log=$2
  if [ ! -f "$log" ]; then
    echo "$me:   $role log: (missing)" >&2
    return 0
  fi
  if [ ! -s "$log" ]; then
    echo "$me:   $role log: (empty)" >&2
    return 0
  fi
  perl -e '
    use strict; use warnings;
    my ($me, $role, $log, $max) = @ARGV;
    open my $fh, "<", $log or do { print STDERR "$me:   $role log: (unreadable: $!)\n"; exit 0; };
    my @ring;
    my $total = 0;
    while (my $l = <$fh>) {
      $l =~ s/\e\[[0-9;]*[A-Za-z]//g;
      $l =~ s/\r?\n\z//;
      $total++;
      push @ring, $l;
      shift @ring if @ring > $max;
    }
    close $fh;
    if ($total == 0) {
      print STDERR "$me:   $role log: (empty)\n";
      exit 0;
    }
    if ($total > $max) {
      print STDERR "$me:   $role log (last $max of $total line(s)):\n";
    } else {
      print STDERR "$me:   $role log ($total line(s)):\n";
    }
    for my $l (@ring) {
      print STDERR "$me:     | $l\n";
    }
  ' "$me" "$role" "$log" "$status_tail_lines"
}
statuses=0
awk 'FNR == NR { b[$1 " " $2] = $3; next } { k = $1 " " $2; if (b[k] != $3) print FNR, k, b[k], $3 }' \
  "$base_status" "$out/head.status" >"$tmp/statuses" || die "cannot compare the statuses"
while read -r row mode alias bs hs; do
  echo "$me: STATUS     $mode $alias: base exit $bs, head exit $hs" >&2
  [ "$bs" = 0 ] || print_status_log_tail base "$base_logs/base.$row.log"
  [ "$hs" = 0 ] || print_status_log_tail head "$out/logs/head.$row.log"
  statuses=$((statuses + 1))
done <"$tmp/statuses"
# An alias one revision's inventory lists and the other's does not is a difference of its own,
# whatever its builds did: the union builds it on both sides, and two failures alike would say
# nothing about the alias the change added or dropped.
inventory=0
if [ -z "$targets" ]; then
  env LC_ALL=C sort -u "$tmp/inventory.base" >"$tmp/inventory.base.sorted" &&
    env LC_ALL=C sort -u "$tmp/inventory.head" >"$tmp/inventory.head.sorted" ||
    die "cannot sort the inventories"
  env LC_ALL=C comm -3 "$tmp/inventory.base.sorted" "$tmp/inventory.head.sorted" >"$tmp/inventory.diff" ||
    die "comm failed"
  while IFS= read -r line; do
    case $line in
      "$(printf '\t')"*) echo "$me: INVENTORY  ${line#?}: listed at head only" >&2 ;;
      *) echo "$me: INVENTORY  $line: listed at base only" >&2 ;;
    esac
    inventory=$((inventory + 1))
  done <"$tmp/inventory.diff"
fi

# classify_nocorpus MODE ALIAS ROW PLAIN_OK: classify a NO CORPUS (rc != 0, n == 0 on both sides)
# build from its two dune logs against the closed allowlist in the header. Prints one of:
# `empty-alias`, `unlogged-golden`, `test-failure`, or `unclassified`.
classify_nocorpus() {
  local mode=$1 alias=$2 row=$3 plain_ok=$4
  local blog="$base_logs/base.$row.log" hlog="$out/logs/head.$row.log"
  perl -e '
    use strict; use warnings;
    my ($mode, $alias, $plain_ok, $blog, $hlog) = @ARGV;
    my $bare = $alias; $bare =~ s/^\@//;
    my ($dir, $base);
    if ($bare =~ m{^(.*)/([^/]+)$}) { ($dir, $base) = ($1, $2); }
    else { ($dir, $base) = (".", $bare); }
    sub classify_one {
      my ($path) = @_;
      open my $fh, "<", $path or return "unclassified";
      local $/;
      my $txt = <$fh>;
      close $fh;
      return "unclassified" unless defined $txt;
      $txt =~ s/\e\[[0-9;]*[A-Za-z]//g;
      $txt =~ s/\r//g;
      $txt =~ s/\A(?:Entering directory '\''[^'\'']*'\''\n)+//;
      $txt =~ s/(?:\nLeaving directory '\''[^'\'']*'\'')+\s*\z//;
      $txt =~ s/\A\s+//;
      $txt =~ s/\s+\z//;
      return "unclassified" if $txt eq "";
      if ($txt =~ /\AError:\s+Alias\s+"\Q$base\E"\s+specified\s+on\s+the\s+command\s+line\s+is\s+empty\.\s+It\s+is\s+not\s+defined\s+in\s+\Q$dir\E\s+or\s+any\s+of\s+its\s+descendants\.(?:\s+Hint:\s+did\s+you\s+mean[^\n]*)?\z/s) {
        return "empty-alias";
      }
      if ($txt =~ /\AFile "[^"]+\.expected", line [0-9]+, characters [0-9]+-[0-9]+:\n(?:(?:(?:\(cd (?:\x27[^\x27\n]+\x27|[^\s\x27\n]+) && )?(?:\x27(?:[^\x27\n]*\/)?git\x27|(?:[^\s\x27\n]*\/)?git) --no-pager diff --no-index [^\n]*\n)|(?:\(cd (?:\x27[^\x27\n]+\x27|[^\s\x27\n]+) && (?:\x27(?:[^\x27\n]*\/)?diff\x27|(?:[^\s\x27\n]*\/)?diff) -u [^\n]*\)\n)|(?:(?:\x27(?:[^\x27\n]*\/)?diff\x27|(?:[^\s\x27\n]*\/)?diff) -u [^\n]*\n))?(?:diff --git |--- )/s
          && $txt !~ /^Error:/m) {
        return $plain_ok ? "unlogged-golden" : "test-failure";
      }
      if ($txt =~ /\AFile "(?:[^"]*\/)?dune", lines? [0-9]+(?:-[0-9]+)?, characters [0-9]+-[0-9]+:\n(?:[0-9]+ \|[^\n]*\n)+(?:[ \t]*\^+\n)?/s
          && $txt !~ /^Error:/m) {
        if ($plain_ok && $txt =~ /^(?:FAIL|FAILED):/m) {
          return "unlogged-golden";
        }
        return "test-failure";
      }
      return "unclassified";
    }
    my $bk = classify_one($blog);
    my $hk = classify_one($hlog);
    print((($bk eq $hk && $bk ne "unclassified") ? $bk : "unclassified"), "\n");
  ' "$mode" "$alias" "$plain_ok" "$blog" "$hlog"
}

# An alias whose build fails alike on both sides and leaves no file contributes no corpus: its logs
# are read only against the closed allowlist above to name its kind. Named by --targets, an
# `unlogged-golden` alias with equal nonzero exit on both sides is tolerated (named on stderr and
# counted in the verdict), while every other fileless failure refuses the run naming the alias and
# its kind; listed by the inventory, each equal-status failure is named on stderr as NO CORPUS
# (with its kind, or plain NO CORPUS if unrecognised) and counted in the verdict.
# One shared pass selects every row with nonzero exit and 0 files on both sides, carrying both
# exit statuses and whether unlogged-golden classification is eligible (logged mode with plain
# exiting 0 on both sides, or --logged-only where plain did not run).
plain_ran=1
[ "$logged_only" = 0 ] || plain_ran=0
awk -v plain_ran="$plain_ran" 'FNR == NR { b[$1 " " $2] = $3 " " $4; if ($1 == "plain" && $3 == 0) pb[$2] = 1; next }
  {
    if ($1 == "plain" && $3 == 0) ph[$2] = 1
    k = $1 " " $2; split(b[k], o, " ")
    if (o[1] != 0 && o[2] == 0 && $3 != 0 && $4 == 0) {
      pok = ($1 == "logged" && (!plain_ran || (pb[$2] && ph[$2]))) ? 1 : 0
      print FNR, k, o[1], $3, pok
    }
  }' "$base_status" "$out/head.status" >"$tmp/nocorpus.rows" || die "cannot compare the statuses"
: >"$tmp/nocorpus.classified"
if [ -s "$tmp/nocorpus.rows" ]; then
  while read -r row mode alias bs hs pok; do
    kind=$(classify_nocorpus "$mode" "$alias" "$row" "$pok") || die "cannot classify $mode $alias"
    printf '%s %s %s %s %s %s\n' "$row" "$mode" "$alias" "$bs" "$hs" "$kind" >>"$tmp/nocorpus.classified" ||
      die "cannot record classification for $mode $alias"
  done <"$tmp/nocorpus.rows"
fi
nocorpus=0 nc_empty=0 nc_unlogged=0 nc_testfail=0 nc_plain=0
# --targets: tolerate equal-status `unlogged-golden` aliases; refuse every other fileless failure.
if [ -n "$targets" ]; then
  if [ -s "$tmp/nocorpus.classified" ]; then
    refuse_list=
    while read -r row mode alias bs hs kind; do
      if [ "$kind" = unlogged-golden ] && [ "$bs" = "$hs" ]; then
        nc_unlogged=$((nc_unlogged + 1))
        nocorpus=$((nocorpus + 1))
        echo "$me: NO CORPUS ($kind) $mode $alias: exit $hs on both sides, no file" >&2
      else
        if [ "$kind" = unclassified ]; then
          item="$mode $alias (NO CORPUS)"
        else
          item="$mode $alias ($kind)"
        fi
        refuse_list="${refuse_list:+$refuse_list, }$item"
      fi
    done <"$tmp/nocorpus.classified"
    [ -z "$refuse_list" ] ||
      die "built at neither revision (a nonzero exit and no file on both sides): $refuse_list"
  fi
  # Deferred per-mode blind-corpus check for --targets (after classifying any failing targets).
  for role in base head; do
    sfile=$out/$role.status
    rsha=$head
    rlogs=$out/logs
    if [ "$role" = base ]; then sfile=$base_status rsha=$base rlogs=$base_logs; fi
    for mode in $modes; do
      per_mode=$(awk -v m="$mode" '$1 == m { n += $4 } END { print n + 0 }' "$sfile") || die "cannot read $sfile"
      if [ "$per_mode" -eq 0 ]; then
        last_row=$(awk -v m="$mode" '$1 == m { r = NR } END { print r + 0 }' "$sfile")
        [ "$last_row" -eq 0 ] || [ ! -f "$rlogs/$role.$last_row.log" ] || tail -n 30 "$rlogs/$role.$last_row.log" >&2
        die "$role ($rsha): no emitted source under any build_files/ of $n_aliases alias(es) in the $mode build: nothing to compare"
      fi
    done
  done
else
  # The inventory: the same nonzero status and no file on both sides (a differing status is a STATUS).
  if [ -s "$tmp/nocorpus.classified" ]; then
    while read -r row mode alias bs hs kind; do
      [ "$bs" = "$hs" ] || continue
      case $kind in
        empty-alias)
          nc_empty=$((nc_empty + 1))
          echo "$me: NO CORPUS ($kind) $mode $alias: exit $hs on both sides, no file" >&2 ;;
        unlogged-golden)
          nc_unlogged=$((nc_unlogged + 1))
          echo "$me: NO CORPUS ($kind) $mode $alias: exit $hs on both sides, no file" >&2 ;;
        test-failure)
          nc_testfail=$((nc_testfail + 1))
          echo "$me: NO CORPUS ($kind) $mode $alias: exit $hs on both sides, no file" >&2 ;;
        *)
          nc_plain=$((nc_plain + 1))
          echo "$me: NO CORPUS  $mode $alias: exit $hs on both sides, no file" >&2 ;;
      esac
      nocorpus=$((nocorpus + 1))
    done <"$tmp/nocorpus.classified"
  fi
fi

# list ROLE: the harvested files of a side, sorted; every producer's status is checked, and the
# count must be what the harvests reported.
list() {
  local role=$1 dir=$out/$1 sfile=$out/$1.status want
  if [ "$role" = base ]; then dir=$base_root sfile=$base_status; fi
  (cd "$dir" && find . -type f) >"$tmp/$role.found" || die "cannot list $dir"
  sed 's|^\./||' "$tmp/$role.found" >"$tmp/$role.rel" || die "cannot list $dir"
  env LC_ALL=C sort "$tmp/$role.rel" >"$tmp/$role.files" || die "cannot sort the files of $dir"
  want=$(awk '{ n += $4 } END { print n + 0 }' "$sfile") || die "cannot read $sfile"
  [ "$(wc -l <"$tmp/$role.files" | tr -d ' ')" = "$want" ] ||
    die "$role: $(wc -l <"$tmp/$role.files" | tr -d ' ') file(s) listed, $want harvested"
}
list base
list head
env LC_ALL=C comm -23 "$tmp/base.files" "$tmp/head.files" >"$tmp/removed" || die "comm failed"
env LC_ALL=C comm -13 "$tmp/base.files" "$tmp/head.files" >"$tmp/added" || die "comm failed"
env LC_ALL=C comm -12 "$tmp/base.files" "$tmp/head.files" >"$tmp/both" || die "comm failed"
nbase=$(wc -l <"$tmp/base.files" | tr -d ' ') nhead=$(wc -l <"$tmp/head.files" | tr -d ' ')
nboth=$(wc -l <"$tmp/both" | tr -d ' ')
removed=$(wc -l <"$tmp/removed" | tr -d ' ') added=$(wc -l <"$tmp/added" | tr -d ' ')
[ $((nboth + removed)) = "$nbase" ] && [ $((nboth + added)) = "$nhead" ] ||
  die "the file lists do not add up: $nboth common, $removed base-only of $nbase, $added head-only of $nhead"
same=0 renumbered=0 differs=0
: >"$out/corpus.diff"
# same FILE FILE: 0 equal bytes, 1 different, and any other status of cmp (a file it could not
# read) refuses the run rather than reading as either.
same_bytes() {
  local st=0
  cmp -s "$1" "$2" || st=$?
  [ "$st" -le 1 ] || die "cmp failed (exit $st) on $1 and $2"
  return "$st"
}
while IFS= read -r p; do
  if same_bytes "$base_root/$p" "$out/head/$p"; then same=$((same + 1)); continue; fi
  canon "$base_root/$p" >"$tmp/cb" && canon "$out/head/$p" >"$tmp/ch" || die "cannot canonicalize $p"
  if same_bytes "$tmp/cb" "$tmp/ch"; then
    echo "$me: RENUMBERED $p" >&2
    renumbered=$((renumbered + 1))
  else
    echo "$me: DIFFERS    $p" >&2
    differs=$((differs + 1))
  fi
  diff -u --label "base/$p" --label "head/$p" "$base_root/$p" "$out/head/$p" >>"$out/corpus.diff"
  [ $? -le 1 ] || die "diff failed on $p"
done <"$tmp/both"
[ $((same + renumbered + differs)) = "$nboth" ] ||
  die "compared $((same + renumbered + differs)) of $nboth common file(s)"
while IFS= read -r p; do
  echo "$me: REMOVED    $p" >&2
  echo "Only in base: $p" >>"$out/corpus.diff"
done <"$tmp/removed"
while IFS= read -r p; do
  echo "$me: ADDED      $p" >&2
  echo "Only in head: $p" >>"$out/corpus.diff"
done <"$tmp/added"
cat "$out/corpus.diff"
if [ -s "$tmp/other" ]; then
  echo "$me: not compared (outside the corpus's extensions): $(env LC_ALL=C sort "$tmp/other" | uniq -c | awk '{ printf "%s%s .%s", (NR > 1 ? ", " : ""), $1, $2 }')" >&2
fi
counts="$same identical, $renumbered RENUMBERED, $differs DIFFERS, $added ADDED, $removed REMOVED, $statuses STATUS"
[ "$inventory" = 0 ] || counts="$counts, $inventory INVENTORY"
if [ "$nocorpus" -gt 0 ]; then
  nc_parts=
  [ "$nc_empty" = 0 ] || nc_parts="${nc_parts:+$nc_parts, }$nc_empty empty-alias"
  [ "$nc_unlogged" = 0 ] || nc_parts="${nc_parts:+$nc_parts, }$nc_unlogged unlogged-golden"
  [ "$nc_testfail" = 0 ] || nc_parts="${nc_parts:+$nc_parts, }$nc_testfail test-failure"
  if [ -n "$nc_parts" ]; then
    [ "$nc_plain" = 0 ] || nc_parts="$nc_parts, $nc_plain unclassified"
    counts="$counts; $nocorpus alias build(s) with NO CORPUS ($nc_parts)"
  else
    counts="$counts; $nocorpus alias build(s) with NO CORPUS"
  fi
fi
if [ $((renumbered + differs + added + removed + statuses + inventory)) = 0 ]; then
  echo "$me: no difference between ${base:0:12} and ${head:0:12} over $same file(s) from $n_aliases alias(es) ($source_desc), modes: $modes: $counts" >&2
  exit 0
fi
echo "$me: emitted code differs between ${base:0:12} and ${head:0:12} over $n_aliases alias(es) ($source_desc), modes: $modes: $counts" >&2
exit 1
