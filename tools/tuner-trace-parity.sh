#!/usr/bin/env bash
# Compare the autotuner's diagnostic traces across the scripted tuner tests between two revisions:
# the behaviour-parity evidence tuner refactors (such as rows G12 and G13 of ahrefs/ocannl#2666)
# owe when goldens only sample the search (gh-ocannl-2881).
# Usage: tools/tuner-trace-parity.sh [-C REPO] [-j N] [--out DIR] [--tests FILE] [--list]
#                                    [--merge-base | --allow-non-ancestor] BASE [HEAD]
#
# Each revision is checked out in ONE throwaway `git worktree add --detach` (no checkout of REPO
# moves, and no hook runs): BASE first, then HEAD checked out over it, so HEAD's build is
# incremental and both sides build at the same path. On each side dune builds the revision's
# derived scripted tuner tests, `test/operations/ocannl_config` and
# `test/config/ocannl_read_config.exe`. Each test runs in its own fresh working directory holding
# that side's `ocannl_config` (so per-test schedule-cache directories never collide across runs or
# parallel workers), with `OCANNL_BACKEND=cc`, `OCANNL_AUTOTUNE_LOG=true` and
# `OCANNL_AUTOTUNE_PROGRESS=true` pinned and every other ambient `OCANNL_*` variable (in any letter
# case) removed. Fixture-specific `(setenv ...)` bindings and literal CLI arguments from each
# test's primary Dune action are preserved per test, omitting only flags/vars that conflict with
# the three parity-pinned keys (`backend`, `autotune_log`, `autotune_progress`). Both revisions
# must leave `test/operations/ocannl_config` and resolve `backend=cc`, `autotune_log=true` and
# `autotune_progress=true` through `ocannl_read_config.exe`.
#
# Test derivation (closed, fail-closed):
#   At each revision, `test/operations/dune` is parsed as balanced s-expressions (handling `;`
#   comments, `"\|`/`"\>` Dune block strings, and `"..."` strings; unbalanced parens or missing
#   file refuse the run). Every `(test)`, `(tests)`, `(executable)` or `(executables)` stanza stem
#   `<name>` is inspected regardless of which libraries it links (linking `scripted_search` is no
#   longer a gate; `scripted_search` linkage is tracked solely to report `HELPER_ONLY` skips).
#   Each stanza's source file(s) are read from the revision's git tree: `(select <name>.ml from
#   (... -> <src>) ...)` inside `(libraries ...)` resolves to all `<src>` arms, top-level
#   `(copy_files (files ...))` / `(copy_files# (files ...))` and `(rule ... (action ... (copy
#   <src> <name>.ml)))` / `(copy# ...)` resolve to their normalized source paths, and all other
#   stanzas resolve to `test/operations/<name>.ml` (absent file, non-blob entry, or unterminated
#   OCaml comment, regular string, or quoted string/extension refuses the run with exit 2).
#   Recognised scripted forms (closed allowlist): after stripping OCaml nested `(* ... *)` comments
#   (tracking regular strings, quoted strings, quoted extensions and char literals inside
#   comments), `"..."` strings, `{id|...|id}` quoted strings, `{%ext|...|}` / `{%%ext id|...|id}`
#   quoted extensions, and `'...'` char literals, at least one backing source file must contain:
#     - a qualified reference `Scripted_search.scripted` or `Scripted_search.search`, OR
#     - a scripted batch-clock installation `Autotune.Seam.with_value Autotune.on_batch_wall` or
#       `Autotune.Seam.set Autotune.on_batch_wall`
#   (allowing whitespace/comments around `.` and between tokens, bounded against adjacent
#   identifier characters and a preceding `.` across whitespace or comments).
#   Derived silenced-stream expected noise (closed, fail-closed toward comparing): among matched
#   stanzas not in the named expected-noise table below, a stanza is automatically derived as
#   expected noise when EVERY matching backing source file satisfies all of:
#     - contains at least one direct search/tune call (`Scripted_search.search` or a qualified
#       `<ModulePath>.tune`, `<ModulePath>.tune_deferred`, or `<ModulePath>.tune_placements`, in
#       callee position — preceded by start-of-file or an expression-starting delimiter/operator/
#       keyword, never `.`, a label `:`, or a preceding caller expression such as `run
#       Scripted_search.search ~log:false ~progress:false`);
#     - every such call passes both literal `~log:false` and literal `~progress:false` at delimiter
#       depth 0 of its own application arguments (tracking `()`, `[]`, `{}`, `begin ... end`);
#     - contains no `Autotune.Seam.set Autotune.on_batch_wall` (imperative mutation has no lexical
#       body boundary);
#     - every `Scripted_search.scripted` and `Autotune.Seam.with_value Autotune.on_batch_wall` call
#       has an explicit inline body (its final unlabelled `(...)` argument or `@@ fun ... -> ...`)
#       that directly encloses at least one of those silenced search/tune calls.
#   Deliberately NOT covered: `open Scripted_search`, `open Autotune`, local opens, module aliases
#   (`module S = Scripted_search`), secondary modules in multi-module stanzas, bare
#   `Autotune.Seam.get Autotune.on_batch_wall`; and for silenced-stream derivation, boolean
#   variables/puns (`~log ~progress`), optional forwarding (`?log ?progress`), computed booleans
#   (`~log:(not true)`), indirect wrapper helpers called inside `Scripted_search.scripted`, and
#   `~tune:Mod.tune` indirection (all fail closed into the compared set, where the empty-trace
#   exit-2 guard catches genuinely silent runs). Stanzas linking `scripted_search` whose backing
#   source(s) do not match the scripted allowlist (e.g. linked only for `with_observed_identity`,
#   `Driver`, or `with_settings`) are excluded from that revision's compared set; any stem excluded
#   on both sides (not compared on either side) is named in one `HELPER_ONLY` line on stderr.
#   An empty union across BASE and HEAD refuses the run; when only one revision has tests, the
#   comparison reports them as ADDED or REMOVED (exit 1).
#   `--tests FILE` replaces derivation with the test stems in FILE (blank and `#` lines skipped;
#   stems must match `[A-Za-z0-9_]+`), built on both sides without expected-noise or helper-only
#   filtering.
#   `--list` prints the derived tests on stdout and expected-noise/helper-only entries on stderr,
#   and builds nothing.
#
# Expected noise (named table in `expected_noise_reason`, plus derived silenced-stream tests;
# reported on stderr whenever the stanza exists at BASE or HEAD and is not compared on either side):
#   autotune_dispersion_attribution -- uses Autotune.on_batch_wall for scripted legs, but also runs
#                                      a real Host_load.read counter leg with non-deterministic stderr
#   autotune_fission_sketch    -- unscripted @slow test; times searches for real across backends
#                                 (covered by its fast scripted cc twin autotune_fission_sketch_scripted)
#   autotune_seeded_seed       -- search legs are GPU-gated (CUDA/HIP seeded untuned plan); on cc
#                                 only structural checks run, no search
#   autotune_seeded_singles    -- search legs are GPU-gated (CUDA/HIP seeded untuned plan); on cc
#                                 only structural checks run, no search
#   autotune_timing_modes      -- uses Autotune.on_batch_wall only to test Autotune.time_routine
#                                 (no Autotune.tune search) and also runs real wall-clock timing legs
#   bench_line_samples         -- multi-mode CLI helper for bench_line_readers (requires a
#                                 subcommand; trace modes run unscripted searches)
#   (plus any scripted test derived as passing ~log:false ~progress:false to every search call)
#
# Comparison and narrow normalization boundary:
#   - `stdout` and exit status are compared raw, byte for byte, with no normalization. (A test's
#     own claims may fail alike on both sides under `OCANNL_AUTOTUNE_LOG=true`; an exit status that
#     changes between revisions is a difference, and exit >= 126 refuses the run.)
#   - `stderr` is compared after dropping host-contention lines and applying only narrow
#     normalizations that preserve candidate labels, parent/segment identity relationships, tile/
#     sketch specs, deterministic counts (including `timings_retried`, which cc disables), attempt
#     order, stages, verdicts, outcomes, non-contention control refusals, and scripted
#     `best_ms`/`budget_s`:
#       * dropped lines:
#           `^autotune: admitted a dispersed window (spread `
#           `^autotune: a dispersed window (spread `
#           `^autotune: queued timing retry: contention refused the first window `
#           `^autotune-host-load: `
#       * durations:
#           `autotune-progress:` key=value fields `wall_s`, `elapsed_s`, `compile_s`, `timing_s`,
#           `took_s`, `lower_s`, `transform_s`, `codegen_s`, `device_s` (numeric only; `none` is
#           kept), `link_s` -> `=<S>`
#           `autotune:` compile breakdown `in <f> s (lower <f>, transform <f>, codegen <f>, device
#           <f|none>, link <f>;` -> `<S>` (`device none` kept)
#           `autotune:` plan-derivation wall times: `seeded untuned plan derived in <f> s:`,
#           `seeded_default: plan derived in <f> s`, `seeded split: ...: re-derived in <f> s as `
#           -> `<S> s` (retaining the derived plan text)
#           `autotune: untuned-default in-process control: (<f> ms|refused (host contention made
#           the sample window unusable))` -> `<CONTROL>` (non-contention refusals such as
#           unbatched calibration or unusable clock remain visible)
#       * host readings:
#           `autotune: census after ... | device <f> MiB` -> `| device <MIB> MiB`
#           `autotune-progress:` `dispersed=<n>` -> `dispersed=<N>` (`timings_retried` is kept raw)
#       * pids and artifact nonces:
#           `_pid<n>_n<hex>_run<k>` -> `_pid<PID>_n<NONCE>_run<k>`
#           `\bpid(=| )<n>\b` -> `pid\1<PID>`
#       * hashes/digests (canonicalized by first appearance per test file so parent/segment
#         identity relationships across candidates are preserved):
#           8/8 lowercase hex pairs `<8hex>/<8hex>` -> `<HASH#k>`
#           16-64 lowercase hex digests containing both a digit and `a-f` -> `<LONGHASH#k>`
#   - Empty-trace refusal: every compared test must emit at least one positive tune-call line
#     matching `^(?:autotune-progress:|autotune-crown:)` in its normalized stderr on at least one
#     side (structural `autotune:` diagnostics such as `seeded_default:`, `menu:`, or
#     `model_default:` do not satisfy this guard). Zero positive lines on both sides (or on the
#     sole side of an ADDED/REMOVED test) refuses the run with exit 2 rather than reporting parity.
#
# `--out DIR` destination kinds (closed):
#   - Absent path: created as a directory and populated with `base/`, `head/`, `base.raw/`,
#     `head.raw/` and `trace.diff`.
#   - Any existing path (regular file, directory, symlink including dangling symlink, FIFO, device,
#     socket): refused with exit 2.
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
# HEAD defaults to REPO's HEAD commit; a checkout with uncommitted changes to tracked files is
# refused unless HEAD is given explicitly. REPO defaults to the repository holding this script. The
# tests hold no GPU, so on a fleet box run under `fleet-worker.sh execution slot --cpu --`. `-j N`
# is passed to dune and bounds parallel test execution per side. INT/TERM is forwarded to the
# active test pool so child processes are terminated and reaped before worktree cleanup.
#
# Output: stdout is `diff -ru base head` over the compared files without mtime headers. stderr
# carries ambient removals, EXPECTED_NOISE lines, one HELPER_ONLY line (when any helper-only
# `scripted_search` link was skipped), per-side build summaries, one SAME / DIFFERS / ADDED /
# REMOVED line per test, and a closing `tuner-trace-parity:` verdict line.
#
# Exit status: 0 every compared test matches identically; 1 some test differs, is ADDED or REMOVED;
# 2 a usage error, an unresolvable revision, a dirty checkout without explicit HEAD, a failed
# worktree/parse/build/config check, a killed test (exit >= 126), an empty tuner trace on both
# sides, or an internal comparison failure.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=tuner-trace-parity
die() { echo "$me: $*" >&2; exit 2; }
usage="usage: tools/tuner-trace-parity.sh [-C REPO] [-j N] [--out DIR] [--tests FILE] [--list] [--merge-base | --allow-non-ancestor] BASE [HEAD]"
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 2
jobs= out= tests_file= list=0 merge_base=0 allow_non_ancestor=0 revs=()
while [ $# -gt 0 ]; do
  case $1 in
    -C) [ $# -ge 2 ] && [ -n "$2" ] || die "-C needs a repository"; repo=$2; shift ;;
    -j) [ $# -ge 2 ] || die "-j needs a count"
        case $2 in '' | *[!0-9]* | 0) die "-j needs a positive count, not '$2'" ;; esac
        jobs=$2; shift ;;
    --out) [ $# -ge 2 ] && [ -n "$2" ] || die "--out needs a directory"; out=$2; shift ;;
    --tests) [ $# -ge 2 ] && [ -n "$2" ] || die "--tests needs a file"; tests_file=$2; shift ;;
    --list) list=1 ;;
    --merge-base) merge_base=1 ;;
    --allow-non-ancestor) allow_non_ancestor=1 ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unexpected argument '$1'; $usage" ;;
    *) revs+=("$1") ;;
  esac
  shift
done
[ "${#revs[@]}" -ge 1 ] && [ "${#revs[@]}" -le 2 ] || die "$usage"
if [ "$merge_base" = 1 ] && [ "$allow_non_ancestor" = 1 ]; then
  die "--merge-base and --allow-non-ancestor are mutually exclusive"
fi
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null
for tool in git dune diff perl awk; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on PATH"
done
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies, after the opam
# environment above, whose updates could set one.
# shellcheck source=credential-env.sh
. "$here/credential-env.sh" || die "cannot read $here/credential-env.sh"
eval "$(credential_env_scrub_text)" || die "cannot remove credential variables:$credential_env_left"
# Both builds go to the throwaway worktree's own `_build`, where the executables are run from.
unset DUNE_BUILD_DIR
# A hook's GIT_DIR/GIT_WORK_TREE override every `git -C` below: the head's checkout would move the
# caller's checkout instead of the throwaway tree, which would build the base twice and report SAME.
git_local_vars=$(git rev-parse --local-env-vars 2>/dev/null) || die "cannot list git's repository-local variables"
# shellcheck disable=SC2086 # a list of variable names, split on purpose
unset $git_local_vars
repo=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die "not a git repository: $repo"
base_rev=${revs[0]}
base=$(git -C "$repo" rev-parse --verify --quiet "${base_rev}^{commit}") || die "BASE does not resolve to a commit: $base_rev"
if [ "${#revs[@]}" -eq 1 ]; then
  if [ "$list" = 0 ]; then
    [ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ] ||
      die "$repo has uncommitted changes, which a comparison of its HEAD commit would leave out: commit them, or pass HEAD explicitly to compare the commit as it is"
  fi
  head_rev=HEAD
else
  head_rev=${revs[1]}
fi
head=$(git -C "$repo" rev-parse --verify --quiet "${head_rev}^{commit}") || die "HEAD does not resolve to a commit: $head_rev"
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
if [ -n "$tests_file" ]; then
  [ -f "$tests_file" ] || die "--tests $tests_file is not a file"
fi
if [ -n "$out" ]; then
  [ "$list" = 0 ] || die "--list builds nothing: --out has nothing to keep"
  if [ -e "$out" ] || [ -L "$out" ]; then
    die "--out $out already exists"
  fi
  mkdir -p "$out" || die "cannot create $out"
  out=$(CDPATH= cd -- "$out" && pwd) || die "cannot resolve $out"
fi

# The pinned configuration: no ambient OCANNL_* setting, in any spelling, reaches either side.
backend=cc
dropped=
while IFS= read -r name; do
  case $name in [Oo][Cc][Aa][Nn][Nn][Ll]_*) ;; *) continue ;; esac
  case $name in
    OCANNL_BACKEND | OCANNL_AUTOTUNE_LOG | OCANNL_AUTOTUNE_PROGRESS) ;;
    *) dropped="$dropped $name" ;;
  esac
  unset "$name"
done < <(compgen -e)
[ -z "$dropped" ] || echo "$me: ambient settings removed:$dropped" >&2
export OCANNL_BACKEND=$backend
export OCANNL_AUTOTUNE_LOG=true
export OCANNL_AUTOTUNE_PROGRESS=true

tmp=$(mktemp -d "${TMPDIR:-/tmp}/$me.XXXXXX") || die "cannot create a temporary directory"
[ -n "$out" ] || out=$tmp/out
mkdir -p "$out" || die "cannot create $out"
wt=$tmp/tree
wt_added=0 wt_admin= active_pid=
git_common=$(cd "$repo" && cd "$(git rev-parse --git-common-dir)" && pwd -P) || die "cannot find $repo's git directory"
stop_active() {
  if [ -n "${active_pid:-}" ]; then
    kill -TERM "$active_pid" 2>/dev/null || :
    wait "$active_pid" 2>/dev/null || :
    active_pid=
  fi
}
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
  stop_active
  remove_tree
  rm -rf "${tmp:?}"
}
on_signal() {
  stop_active
  exit "$1"
}
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap cleanup EXIT

# Sole owner of the named expected-noise set (silenced-stream tests are derived from sources).
expected_noise_reason() {
  case $1 in
    autotune_dispersion_attribution)
      echo "uses Autotune.on_batch_wall for scripted legs, but also runs a real Host_load.read counter leg with non-deterministic stderr" ;;
    autotune_fission_sketch)
      echo "unscripted @slow test; times searches for real across backends" ;;
    autotune_seeded_seed)
      echo "search legs are GPU-gated (CUDA/HIP seeded untuned plan); on cc only structural checks run, no search" ;;
    autotune_seeded_singles)
      echo "search legs are GPU-gated (CUDA/HIP seeded untuned plan); on cc only structural checks run, no search" ;;
    autotune_timing_modes)
      echo "uses Autotune.on_batch_wall only to test Autotune.time_routine (no Autotune.tune search) and also runs real wall-clock timing legs" ;;
    bench_line_samples)
      echo "multi-mode CLI helper for bench_line_readers (requires a subcommand; trace modes run unscripted searches)" ;;
    *) return 1 ;;
  esac
}

derived_silenced_reason="derived: every search call passes ~log:false ~progress:false, silencing both tuner streams"

# parse_dune SHA OUT_LINKED OUT_ALL OUT_META OUT_SOURCES: parse test/operations/dune at SHA as
# balanced s-expressions, writing every test/executable stem linking `scripted_search` to
# OUT_LINKED, every test/executable stem to OUT_ALL, per-test fixture ENV/ARG lines (excluding
# parity-pinned backend/autotune_log/autotune_progress) to OUT_META, and per-stem backing git
# source paths (`<stem>\t<path>...`) to OUT_SOURCES (resolving `(select ...)`, `(copy_files ...)`,
# and `(rule ... (copy/copy# ...))`). Fail-closed on missing file or syntax error.
parse_dune() {
  local sha=$1 out_linked=$2 out_all=$3 out_meta=$4 out_sources=$5
  git -C "$repo" cat-file -e "$sha:test/operations/dune" 2>/dev/null ||
    die "no test/operations/dune at ${sha:0:12}"
  git -C "$repo" show "$sha:test/operations/dune" >"$tmp/dune.src" 2>"$tmp/dune.err" || {
    cat "$tmp/dune.err" >&2; die "cannot read test/operations/dune at ${sha:0:12}"; }
  perl - "$tmp/dune.src" "$out_linked" "$out_all" "$out_meta" "$out_sources" <<'PERL' || die "cannot parse test/operations/dune at ${sha:0:12}"
use strict;
use warnings;
my ($src, $out_linked, $out_all, $out_meta, $out_sources) = @ARGV;
open my $fh, "<", $src or die "open $src: $!\n";
local $/;
my $text = <$fh>;
close $fh;

# Tokenize Dune s-expressions: '(', ')', Dune block strings `"\|...` / `"\>...`, quoted strings,
# and atoms. Block strings start with `"` followed by `\|` or `\>` and run to end of line.
my @toks;
my $len = length($text);
my $i = 0;
while ($i < $len) {
  my $c = substr($text, $i, 1);
  if ($c =~ /\s/) { $i++; next; }
  if ($c eq ";") {
    my $nl = index($text, "\n", $i);
    $i = ($nl < 0) ? $len : $nl + 1;
    next;
  }
  if ($c eq "(" || $c eq ")") {
    push @toks, $c;
    $i++;
    next;
  }
  if ($c eq '"' && $i + 2 < $len && substr($text, $i + 1, 1) eq '\\' &&
      (substr($text, $i + 2, 1) eq '|' || substr($text, $i + 2, 1) eq '>')) {
    my $nl = index($text, "\n", $i);
    my $end = ($nl < 0) ? $len : $nl;
    push @toks, [ "STR", substr($text, $i + 3, $end - $i - 3) ];
    $i = ($nl < 0) ? $len : $nl + 1;
    next;
  }
  if ($c eq '"') {
    my $s = "";
    $i++;
    my $closed = 0;
    while ($i < $len) {
      my $ch = substr($text, $i, 1);
      if ($ch eq '\\') {
        $i++;
        die "unterminated escape in string\n" if $i >= $len;
        $s .= substr($text, $i, 1);
        $i++;
      } elsif ($ch eq '"') {
        $i++;
        $closed = 1;
        last;
      } else {
        $s .= $ch;
        $i++;
      }
    }
    die "unterminated string literal\n" unless $closed;
    push @toks, [ "STR", $s ];
    next;
  }
  my $start = $i;
  while ($i < $len) {
    my $ch = substr($text, $i, 1);
    last if $ch =~ /[\s();"]/;
    $i++;
  }
  push @toks, [ "ATOM", substr($text, $start, $i - $start) ];
}

# Parse top-level s-expressions with strict paren balance.
my @stack = ([]);
for my $tok (@toks) {
  if (!ref($tok) && $tok eq "(") {
    my $node = [];
    push @{ $stack[-1] }, $node;
    push @stack, $node;
  } elsif (!ref($tok) && $tok eq ")") {
    die "unexpected ')'\n" if @stack <= 1;
    pop @stack;
  } else {
    push @{ $stack[-1] }, $tok;
  }
}
die "unclosed '('\n" if @stack != 1;

sub is_tok {
  my ($x) = @_;
  return ref($x) eq "ARRAY" && @$x == 2 && !ref($x->[0]) && ($x->[0] eq "ATOM" || $x->[0] eq "STR");
}

sub is_pinned_env {
  my ($k) = @_;
  return $k =~ /\A(?:OCANNL_BACKEND|OCANNL_AUTOTUNE_LOG|OCANNL_AUTOTUNE_PROGRESS)\z/i;
}

sub is_pinned_arg {
  my ($a) = @_;
  return $a =~ /\A--ocannl[_-](?:backend|autotune[_-]log|autotune[_-]progress)(?:=|\z)/i;
}

sub resolve_ops_path {
  my ($rel) = @_;
  return undef if !defined($rel) || $rel eq "" || $rel =~ m{\A/} || $rel =~ /[\*\?\[\{]/ || $rel =~ /%\{/;
  my @parts = ("test", "operations", split m{/}, $rel);
  my @norm;
  for my $p (@parts) {
    next if $p eq "" || $p eq ".";
    if ($p eq "..") {
      return undef unless @norm;
      pop @norm;
    } else {
      push @norm, $p;
    }
  }
  return @norm ? join("/", @norm) : undef;
}

my (%linked, %all, %meta, %gen_src, %stanza_select);

# Walk a Dune action tree looking for `(copy SRC DST)` / `(copy# SRC DST)` producing a `.ml` file.
sub walk_copy_action {
  my ($node) = @_;
  return unless ref($node) eq "ARRAY" && @$node >= 1 && is_tok($node->[0]);
  my $head = $node->[0][1];
  if (($head eq "copy" || $head eq "copy#") && @$node >= 3 && is_tok($node->[1]) && is_tok($node->[2])) {
    my ($from, $to) = ($node->[1][1], $node->[2][1]);
    if ($to =~ /\A([A-Za-z0-9_]+\.ml)\z/) {
      my $rp = resolve_ops_path($from);
      $gen_src{$1} = [ $rp ] if defined $rp;
    }
  } else {
    for my $child (@$node[1 .. $#$node]) {
      walk_copy_action($child) if ref($child) eq "ARRAY";
    }
  }
}

# Walk a Dune action tree looking for `(run PROG ARG...)` for a test stem; collect enclosing
# `(setenv K V ...)` and literal arguments, skipping parity-pinned settings.
sub walk_action {
  my ($node, $envs, $default_name, $only_primary_for) = @_;
  return unless ref($node) eq "ARRAY" && @$node >= 1 && is_tok($node->[0]);
  my $head = $node->[0][1];
  if ($head eq "setenv" && @$node >= 4 && is_tok($node->[1]) && is_tok($node->[2])) {
    my $k = $node->[1][1];
    my $v = $node->[2][1];
    my @next_envs = @$envs;
    push @next_envs, [ $k, $v ] unless is_pinned_env($k);
    walk_action($node->[3], \@next_envs, $default_name, $only_primary_for);
  } elsif ($head eq "run" && @$node >= 2 && is_tok($node->[1])) {
    my $prog = $node->[1][1];
    my $target;
    if ($prog eq '%{test}' && defined $default_name) {
      $target = $default_name;
    } elsif ($prog =~ /\A%\{dep:([A-Za-z0-9_]+)\.exe\}\z/ || $prog =~ /\A(?:\.\/)?([A-Za-z0-9_]+)\.exe\z/) {
      $target = $1;
    }
    return unless defined $target;
    return if defined $only_primary_for && $target ne $only_primary_for;
    my @args;
    for my $arg (@$node[2 .. $#$node]) {
      next unless is_tok($arg);
      my $av = $arg->[1];
      next if $av =~ /%\{/;
      next if is_pinned_arg($av);
      push @args, $av;
    }
    # Keep first primary action found per test.
    $meta{$target} //= { envs => [ @$envs ], args => \@args };
  } else {
    for my $child (@$node[1 .. $#$node]) {
      walk_action($child, $envs, $default_name, $only_primary_for) if ref($child) eq "ARRAY";
    }
  }
}

for my $stanza (@{ $stack[0] }) {
  next unless ref($stanza) eq "ARRAY" && @$stanza >= 1 && is_tok($stanza->[0]);
  my $kind = $stanza->[0][1];
  if ($kind eq "copy_files" || $kind eq "copy_files#") {
    my @paths;
    if (@$stanza >= 2 && is_tok($stanza->[1])) {
      push @paths, $stanza->[1][1];
    } else {
      for my $field (@$stanza[1 .. $#$stanza]) {
        next unless ref($field) eq "ARRAY" && @$field >= 2 && is_tok($field->[0]) && $field->[0][1] eq "files";
        for my $item (@$field[1 .. $#$field]) {
          push @paths, $item->[1] if is_tok($item);
        }
      }
    }
    for my $p (@paths) {
      my $rp = resolve_ops_path($p);
      next unless defined $rp;
      if ($rp =~ m{(?:\A|/)([A-Za-z0-9_]+\.ml)\z}) {
        $gen_src{$1} = [ $rp ];
      }
    }
  } elsif ($kind eq "test" || $kind eq "tests" || $kind eq "executable" || $kind eq "executables") {
    my @names;
    my $has_scripted = 0;
    my $action_node;
    my %local_select;
    for my $field (@$stanza[1 .. $#$stanza]) {
      next unless ref($field) eq "ARRAY" && @$field >= 2 && is_tok($field->[0]);
      my $fkey = $field->[0][1];
      if ($fkey eq "name" || $fkey eq "names") {
        for my $item (@$field[1 .. $#$field]) {
          push @names, $item->[1] if is_tok($item);
        }
      } elsif ($fkey eq "libraries") {
        for my $item (@$field[1 .. $#$field]) {
          if (is_tok($item)) {
            $has_scripted = 1 if $item->[1] eq "scripted_search";
          } elsif (ref($item) eq "ARRAY" && @$item >= 4 &&
                   is_tok($item->[0]) && $item->[0][1] eq "select" &&
                   is_tok($item->[1]) && is_tok($item->[2]) && $item->[2][1] eq "from") {
            my $dst = $item->[1][1];
            my @srcs;
            for my $cl (@$item[3 .. $#$item]) {
              next unless ref($cl) eq "ARRAY" && @$cl >= 2 &&
                          is_tok($cl->[-2]) && $cl->[-2][1] eq "->" && is_tok($cl->[-1]);
              my $rp = resolve_ops_path($cl->[-1][1]);
              push @srcs, $rp if defined $rp;
            }
            $local_select{$dst} = \@srcs if @srcs;
          }
        }
      } elsif ($fkey eq "action") {
        $action_node = $field->[1];
      }
    }
    for my $n (@names) {
      next unless $n =~ /\A[A-Za-z0-9_]+\z/;
      $all{$n} = 1;
      $linked{$n} = 1 if $has_scripted;
      $stanza_select{$n} = $local_select{"$n.ml"} if exists $local_select{"$n.ml"};
    }
    if (defined $action_node && @names == 1 && $names[0] =~ /\A[A-Za-z0-9_]+\z/) {
      walk_action($action_node, [], $names[0], undef);
    }
  } elsif ($kind eq "rule") {
    my ($alias_name, $target_name, $action_node);
    for my $field (@$stanza[1 .. $#$stanza]) {
      next unless ref($field) eq "ARRAY" && @$field >= 2 && is_tok($field->[0]);
      my $fkey = $field->[0][1];
      if ($fkey eq "alias" && is_tok($field->[1])) {
        $alias_name = $field->[1][1];
      } elsif ($fkey eq "target" && is_tok($field->[1])) {
        $target_name = $field->[1][1];
      } elsif ($fkey eq "action") {
        $action_node = $field->[1];
      }
    }
    next unless defined $action_node;
    walk_copy_action($action_node);
    my $primary;
    if (defined $alias_name && $alias_name =~ /\Aruntest-([A-Za-z0-9_]+)\z/) {
      $primary = $1;
    } elsif (defined $target_name && $target_name =~ /\A([A-Za-z0-9_]+)\.actual\z/) {
      $primary = $1;
    }
    walk_action($action_node, [], undef, $primary) if defined $primary;
  }
}

open my $ol, ">", $out_linked or die "open $out_linked: $!\n";
for my $n (sort keys %linked) { print $ol "$n\n"; }
close $ol;
open my $oa, ">", $out_all or die "open $out_all: $!\n";
for my $n (sort keys %all) { print $oa "$n\n"; }
close $oa;
open my $om, ">", $out_meta or die "open $out_meta: $!\n";
for my $n (sort keys %meta) {
  for my $ev (@{ $meta{$n}{envs} }) {
    print $om "$n\tENV\t$ev->[0]=$ev->[1]\n";
  }
  for my $av (@{ $meta{$n}{args} }) {
    print $om "$n\tARG\t$av\n";
  }
}
close $om;
open my $osrc, ">", $out_sources or die "open $out_sources: $!\n";
for my $n (sort keys %all) {
  my $paths = $stanza_select{$n} // $gen_src{"$n.ml"} // [ "test/operations/$n.ml" ];
  print $osrc join("\t", $n, @$paths), "\n";
}
close $osrc;
PERL
}

# filter_expected_noise IN_STEMS OUT_CANDIDATES: remove named expected-noise entries from IN_STEMS.
filter_expected_noise() {
  local in_f=$1 out_f=$2 name
  : >"$out_f"
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    if expected_noise_reason "$name" >/dev/null 2>&1; then
      continue
    fi
    printf '%s\n' "$name" >>"$out_f"
  done <"$in_f"
}

# classify_scripted_sources SHA IN_CANDIDATES IN_LINKED IN_SOURCES OUT_COMPARED OUT_SILENCED OUT_HELPER_ONLY:
# Read the backing `.ml` source(s) at SHA for each candidate stem in IN_CANDIDATES via one
# `git cat-file --batch` pass, strip OCaml nested comments, regular strings, quoted strings/
# extensions, and char literals, and split stems into:
#   - OUT_COMPARED: matches `Scripted_search.scripted`, `Scripted_search.search`, or
#     `Autotune.Seam.{with_value,set} Autotune.on_batch_wall`, and is not derived-silenced;
#   - OUT_SILENCED: matches the scripted allowlist and every search/tune call explicitly passes
#     `~log:false` and `~progress:false` at delimiter depth 0 (with every wrapper body directly
#     enclosing at least one such call and no imperative `Autotune.Seam.set`);
#   - OUT_HELPER_ONLY: links `scripted_search` (in IN_LINKED) and does not match the allowlist.
# Fail-closed on missing files, non-blobs, or unterminated OCaml lexical constructs.
classify_scripted_sources() {
  local sha=$1 in_f=$2 linked_f=$3 sources_f=$4 out_cmp=$5 out_sil=$6 out_helper=$7
  : >"$out_cmp"
  : >"$out_sil"
  : >"$out_helper"
  [ -s "$in_f" ] || return 0
  perl - "$sha" "$in_f" "$sources_f" "$tmp/batch.in" "$tmp/batch.plan" <<'PERL' || die "cannot prepare source batch list at ${sha:0:12}"
use strict;
use warnings;
my ($sha, $in_f, $sources_f, $batch_in, $batch_plan) = @ARGV;
my %cand;
open my $cfh, "<", $in_f or die "open $in_f: $!\n";
while (my $line = <$cfh>) {
  chomp $line;
  $cand{$line} = 1 if $line ne "";
}
close $cfh;
my %srcs;
open my $sfh, "<", $sources_f or die "open $sources_f: $!\n";
while (my $line = <$sfh>) {
  chomp $line;
  my ($name, @paths) = split /\t/, $line;
  next unless defined($name) && $cand{$name};
  $srcs{$name} = \@paths;
}
close $sfh;
open my $bi, ">", $batch_in or die "open $batch_in: $!\n";
open my $bp, ">", $batch_plan or die "open $batch_plan: $!\n";
for my $name (sort keys %cand) {
  my $paths = $srcs{$name} // [ "test/operations/$name.ml" ];
  print $bp join("\t", $name, @$paths), "\n";
  for my $p (@$paths) {
    print $bi "$sha:$p\n";
  }
}
close $bi;
close $bp;
PERL
  git -C "$repo" cat-file --batch <"$tmp/batch.in" >"$tmp/batch.out" 2>"$tmp/batch.err" || {
    cat "$tmp/batch.err" >&2; die "cannot read test sources at ${sha:0:12}"; }
  perl - "${sha:0:12}" "$tmp/batch.plan" "$linked_f" "$tmp/batch.out" "$out_cmp" "$out_sil" "$out_helper" <<'PERL' || die "cannot inspect scripted test sources at ${sha:0:12}"
use strict;
use warnings;

my ($short_sha, $plan_f, $linked_f, $batch_f, $out_cmp, $out_sil, $out_helper) = @ARGV;

sub match_quoted_opener {
  my ($s_ref, $i) = @_;
  pos($$s_ref) = $i;
  if ($$s_ref =~ /\G\{(?:%%?[ \t\r\n]*[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*(?:[ \t\r\n]+([a-z_]*)|[ \t\r\n]*)|([a-z_]*))\|/g) {
    my $tag = defined($1) ? $1 : (defined($2) ? $2 : "");
    return ($tag, pos($$s_ref));
  }
  return ();
}

# Shared OCaml literal skipper for both code and comment lexical states: skips `"..."` strings,
# `{id|...|id}` / `{%ext|...|}` / `{%%ext id|...|id}` quoted strings/extensions, and `'...'` char
# literals. Returns the new index when a literal was consumed, or undef otherwise.
sub skip_ocaml_literal {
  my ($s_ref, $i, $label, $in_comment) = @_;
  my $len = length($$s_ref);
  my $c = substr($$s_ref, $i, 1);
  my $ctx = $in_comment ? "in comment in $label" : "in $label";
  if ($c eq '"') {
    $i++;
    my $closed = 0;
    while ($i < $len) {
      pos($$s_ref) = $i;
      if ($$s_ref =~ /\G[^"\\]+/gc) {
        $i = pos($$s_ref);
        next;
      }
      my $ch = substr($$s_ref, $i, 1);
      if ($ch eq '\\') {
        die "unterminated escape in string $ctx\n" if $i + 1 >= $len;
        $i += 2;
        next;
      }
      if ($ch eq '"') {
        $i++;
        $closed = 1;
        last;
      }
      $i++;
    }
    die "unterminated string literal $ctx\n" unless $closed;
    return $i;
  }
  if ($c eq "{") {
    my ($tag, $after) = match_quoted_opener($s_ref, $i);
    if (defined $tag) {
      my $end_tok = "|$tag}";
      my $pos = index($$s_ref, $end_tok, $after);
      die "unterminated quoted string literal $ctx\n" if $pos < 0;
      return $pos + length($end_tok);
    }
  }
  if ($c eq "'" && ($i == 0 || substr($$s_ref, $i - 1, 1) !~ /[A-Za-z0-9_']/)) {
    pos($$s_ref) = $i;
    if ($$s_ref =~ /\G'(?:\\(?:[\\'"ntbr ]|[0-9]{3}|x[0-9a-fA-F]{2}|o[0-3][0-7]{2})|[^'\\\r\n])'/g) {
      return pos($$s_ref);
    }
  }
  return undef;
}

sub strip_ocaml {
  my ($s, $label) = @_;
  my $len = length($s);
  my $out = "";
  my $i = 0;
  my $comment_depth = 0;
  while ($i < $len) {
    pos($s) = $i;
    if ($comment_depth == 0) {
      if ($s =~ /\G[^("'{]+/gc) {
        $out .= $&;
        $i = pos($s);
        next;
      }
    } else {
      if ($s =~ /\G[^("'{*]+/gc) {
        $i = pos($s);
        next;
      }
    }
    my $c = substr($s, $i, 1);
    if ($c eq "(" && $i + 1 < $len && substr($s, $i + 1, 1) eq "*") {
      $out .= " " if $comment_depth == 0;
      $comment_depth++;
      $i += 2;
      next;
    }
    if ($comment_depth > 0 && $c eq "*" && $i + 1 < $len && substr($s, $i + 1, 1) eq ")") {
      $comment_depth--;
      $i += 2;
      next;
    }
    my $next_i = skip_ocaml_literal(\$s, $i, $label, $comment_depth > 0);
    if (defined $next_i) {
      # Preserve an atomic expression placeholder for literals (not comments) so `~tag:"foo" (fun ...)`
      # does not lose the argument between `~tag:` and `(fun ...)`.
      $out .= " 0 " if $comment_depth == 0;
      $i = $next_i;
      next;
    }
    $out .= $c if $comment_depth == 0;
    $i++;
  }
  die "unterminated comment in $label\n" if $comment_depth > 0;
  return $out;
}

my %stop_kw = map { $_ => 1 } qw(
  and as assert asr class constraint do done downto else end exception external
  for fun function functor if in include inherit initializer land lazy let lor
  lsl lsr lxor match method mod module mutable new nonrec object of open or
  private rec sig struct then to try type val virtual when while with
);
my %decl_kw = map { $_ => 1 } qw(
  let type module open exception val external include class
);
my %expect_expr_kw = map { $_ => 1 } qw(
  in then else do with of when try match if fun function let and rec assert raise
);
my %end_block_kw = map { $_ => 1 } qw(begin struct sig object);

# Scan the depth-0 arguments of an OCaml application starting at $pos in $code.
# Uses a strict allowlist of OCaml simple-expression argument tokens (labelled args, numeric/
# stripped literals, polymorphic variant tags, dereference `!`, non-keyword identifiers/paths,
# dot-projections/indexing, and balanced `()`, `[]`, `{}`, `begin|struct|sig|object ... end`).
# Any other token at depth 0 (including every custom symbolic or word infix operator such as
# `$`, `|>`, `@@`, `mod`, `land`, etc.) ends the application immediately.
# Returns ($log_false, $prog_false, $end_pos, $body_paren_s, $body_paren_e), where
# ($body_paren_s, $body_paren_e) is the span of the final positional `(...)` argument iff the
# final positional argument is a parenthesized expression.
sub scan_app_args {
  my ($code, $pos) = @_;
  my $len = length($code);
  my $i = $pos;
  my $depth = 0;
  my ($log_false, $prog_false) = (0, 0);
  my ($body_ps, $body_pe);
  my $after_label_colon = 0;
  my $cur_pos_paren_s;
  while ($i < $len) {
    my $c = substr($code, $i, 1);
    if ($c =~ /\s/) { $i++; next; }
    if ($depth == 0) {
      # Labelled argument: ~name[:val] or ?name[:val] (never custom operators like `~+` / `?+`).
      if ($c eq '~' || $c eq '?') {
        pos($code) = $i;
        if ($code =~ /\G([~?])([a-z_][A-Za-z0-9_']*)/g) {
          my ($sigil, $lbl) = ($1, $2);
          $i = pos($code);
          pos($code) = $i;
          if ($code =~ /\G\s*:/g) {
            $i = pos($code);
            pos($code) = $i;
            if ($sigil eq '~' && ($lbl eq 'log' || $lbl eq 'progress') &&
                $code =~ /\G\s*false(?![A-Za-z0-9_'.])/g) {
              $log_false = 1 if $lbl eq 'log';
              $prog_false = 1 if $lbl eq 'progress';
              $i = pos($code);
              $after_label_colon = 0;
              next;
            }
            $after_label_colon = 1;
            next;
          }
          $after_label_colon = 0;
          next;
        }
        last;
      }
      # OCaml numeric literals (hex/octal/binary/decimal ints and floats with signed exponents,
      # plus the `0` placeholder emitted by `strip_ocaml` for strings/quoted strings/chars).
      pos($code) = $i;
      if ($code =~ /\G(?:0[xX][0-9a-fA-F][0-9a-fA-F_]*(?:\.[0-9a-fA-F_]*)?(?:[pP][+-]?[0-9][0-9_]*)?[lLn]?|0[oO][0-7][0-7_]*[lLn]?|0[bB][01][01_]*[lLn]?|[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][+-]?[0-9][0-9_]*)?[lLn]?)/g) {
        if (!$after_label_colon) {
          $body_ps = undef;
          $body_pe = undef;
        }
        $after_label_colon = 0;
        $i = pos($code);
        next;
      }
      # Non-keyword identifier or dot-chained path, or `begin ... end` block.
      pos($code) = $i;
      if ($code =~ /\G([A-Za-z_][A-Za-z0-9_']*)/g) {
        my $w = $1;
        if ($w eq 'begin') {
          if (!$after_label_colon) {
            $body_ps = undef;
            $body_pe = undef;
          }
          $after_label_colon = 0;
          $depth++;
          $i = pos($code);
          next;
        }
        if ($stop_kw{$w}) {
          last;
        }
        $i = pos($code);
        pos($code) = $i;
        if ($code =~ /\G(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_']*)+/g) {
          $i = pos($code);
        }
        if (!$after_label_colon) {
          $body_ps = undef;
          $body_pe = undef;
        }
        $after_label_colon = 0;
        next;
      }
      # Polymorphic variant tag `` `Tag ``.
      pos($code) = $i;
      if ($code =~ /\G`[A-Za-z_][A-Za-z0-9_']*/g) {
        if (!$after_label_colon) {
          $body_ps = undef;
          $body_pe = undef;
        }
        $after_label_colon = 0;
        $i = pos($code);
        next;
      }
      # Prefix dereference `!` (only when not followed by an operator character such as `!=` / `!+`).
      if ($c eq '!' && ($i + 1 >= $len || substr($code, $i + 1, 1) !~ /[!$%&*+\-.\/:<=>?@^|~]/)) {
        if (!$after_label_colon) {
          $body_ps = undef;
          $body_pe = undef;
        }
        $after_label_colon = 0;
        $i++;
        next;
      }
      # Field projection `.ident` or local-open / indexing `.(`, `.[`, `.{` on preceding atom.
      if ($c eq '.') {
        pos($code) = $i;
        if ($code =~ /\G\.\s*[A-Za-z_][A-Za-z0-9_']*/g) {
          $body_ps = undef;
          $body_pe = undef;
          $after_label_colon = 0;
          $i = pos($code);
          next;
        }
        if ($code =~ /\G\.\s*([(\[{])/g) {
          $cur_pos_paren_s = undef;
          $body_ps = undef;
          $body_pe = undef;
          $after_label_colon = 0;
          $depth++;
          $i = pos($code);
          next;
        }
        last;
      }
      # Balanced delimited sub-expression.
      if ($c eq '(' || $c eq '[' || $c eq '{') {
        if (!$after_label_colon) {
          if ($c eq '(') {
            $cur_pos_paren_s = $i;
          } else {
            $cur_pos_paren_s = undef;
            $body_ps = undef;
            $body_pe = undef;
          }
        } else {
          $cur_pos_paren_s = undef;
        }
        $after_label_colon = 0;
        $depth++;
        $i++;
        next;
      }
      # Anything else at depth 0 (infix operators `$`, `|>`, `@@`, `+`, `-`, `;`, `,`, etc.) ends
      # the application immediately.
      last;
    } else {
      if ($c eq '(' || $c eq '[' || $c eq '{') {
        $depth++; $i++; next;
      }
      if ($c eq ')' || $c eq ']' || $c eq '}') {
        $depth--;
        if ($depth == 0 && $c eq ')' && defined $cur_pos_paren_s) {
          $body_ps = $cur_pos_paren_s;
          $body_pe = $i + 1;
          $cur_pos_paren_s = undef;
        }
        $i++;
        next;
      }
      pos($code) = $i;
      if ($code =~ /\G([A-Za-z_][A-Za-z0-9_']*)/g) {
        my $w = $1;
        if ($end_block_kw{$w}) { $depth++; }
        elsif ($w eq 'end') { $depth--; }
        $i = pos($code);
        next;
      }
      $i++;
    }
  }
  return ($log_false, $prog_false, $i, $body_ps, $body_pe);
}

# Pop open inner control frames back to a target frame kind (returning 1 if found, 0 otherwise).
sub pop_to_frame {
  my ($frames_ref, $target, $pop_target) = @_;
  my $idx = $#$frames_ref;
  while ($idx >= 0) {
    if ($frames_ref->[$idx] eq $target) {
      splice(@$frames_ref, $pop_target ? $idx : $idx + 1);
      return 1;
    }
    # Only unclosed inner match/try/function/if-without-else arms can be implicitly terminated
    # by an enclosing `in`, `and`, `else`, or `done`.
    last unless $frames_ref->[$idx] eq 'cases' || $frames_ref->[$idx] eq 'then';
    $idx--;
  }
  return 0;
}

# Resolve the explicit inline body of a `Scripted_search.scripted` or
# `Autotune.Seam.with_value Autotune.on_batch_wall` call: either its final positional `(...)`
# argument, or `@@ fun ... -> ...` up to the enclosing delimiter, `;;`, enclosing binding/branch/
# loop boundary (`in`, `and`, `|`, `then`, `else`, `with`, `to`, `downto`, `do`, `done`), or next
# top-level structure item. Returns (undef, undef) when no inline body is found (fail-closed).
sub find_wrapper_body {
  my ($code, $end_pos, $body_ps, $body_pe) = @_;
  my $len = length($code);
  pos($code) = $end_pos;
  if ($code =~ /\G\s*\@\@\s*fun(?![A-Za-z0-9_'])/g) {
    my $i = pos($code);
    my $d = 0;
    my $body_start;
    # Advance past `fun` parameters to `->` at depth 0.
    while ($i < $len) {
      my $c = substr($code, $i, 1);
      if ($c =~ /\s/) { $i++; next; }
      if ($c eq '(' || $c eq '[' || $c eq '{') { $d++; $i++; next; }
      if ($c eq ')' || $c eq ']' || $c eq '}') {
        return (undef, undef) if $d == 0;
        $d--; $i++; next;
      }
      if ($d == 0 && $i + 1 < $len && substr($code, $i, 2) eq '->') {
        $body_start = $i + 2;
        $i += 2;
        last;
      }
      $i++;
    }
    return (undef, undef) unless defined $body_start;
    $d = 0;
    my @frames;
    my $expect_expr = 1;
    while ($i < $len) {
      my $c = substr($code, $i, 1);
      if ($c =~ /\s/) { $i++; next; }
      if ($c eq '(' || $c eq '[' || $c eq '{') {
        $d++; $i++; next;
      }
      if ($c eq ')' || $c eq ']' || $c eq '}') {
        last if $d == 0;
        $d--;
        $expect_expr = 0 if $d == 0;
        $i++;
        next;
      }
      if ($d == 0) {
        my $two = ($i + 1 < $len) ? substr($code, $i, 2) : "";
        if ($two eq ';;') { last; }
        # Bare `|` (not `||`, `|>`, or a multi-char operator starting with `|`) is a case arm
        # separator and only stays inside an open inner `match`/`try`/`function` frame.
        if ($c eq '|' && ($i + 1 >= $len || substr($code, $i + 1, 1) !~ /[!$%&*+\-.\/:<=>?@^|~]/)) {
          last unless @frames && $frames[-1] eq 'cases';
          $expect_expr = 1;
          $i++;
          next;
        }
        # `->` stays inside an inner `fun` parameter list or an open `match`/`try`/`function` arm;
        # an unmatched `->` terminates an enclosing `when` guard.
        if ($two eq '->' && ($i + 2 >= $len || substr($code, $i + 2, 1) !~ /[!$%&*+\-.\/:<=>?@^|~]/)) {
          if (@frames && $frames[-1] eq 'fun_head') {
            pop @frames;
          } elsif (!(@frames && $frames[-1] eq 'cases')) {
            last;
          }
          $expect_expr = 1;
          $i += 2;
          next;
        }
        # Multi-character symbolic operators (including `@@`, `|>`, `||`, `&&`, custom ops).
        pos($code) = $i;
        if ($code =~ /\G[!$%&*+\-.\/:<=>?@^|~]+/g) {
          my $op = $&;
          # Prefix `!` does not affect enclosing frame state; binary/separator operators expect expr.
          $expect_expr = 1 unless $op eq '.';
          $i = pos($code);
          next;
        }
        if ($c eq ';' || $c eq ',') {
          $expect_expr = 1;
          $i++;
          next;
        }
      }
      pos($code) = $i;
      if ($code =~ /\G([A-Za-z_][A-Za-z0-9_']*)/g) {
        my $w = $1;
        $i = pos($code);
        # Binding operators (`let*`, `and+`, ...) share the `let`/`and` frame grammar.
        my $is_bind_op = 0;
        if (($w eq 'let' || $w eq 'and') && $i < $len && substr($code, $i, 1) =~ /[!$%&*+\-.\/:<=>?@^|~]/) {
          pos($code) = $i;
          $code =~ /\G[!$%&*+\-.\/:<=>?@^|~]+/g;
          $i = pos($code);
          $is_bind_op = 1;
        }
        if ($end_block_kw{$w}) {
          $d++;
        } elsif ($w eq 'end') {
          last if $d == 0;
          $d--;
          $expect_expr = 0 if $d == 0;
        } elsif ($d == 0) {
          if ($w eq 'let') {
            last unless $expect_expr || $is_bind_op;
            push @frames, 'let';
            $expect_expr = 1;
          } elsif ($w eq 'and') {
            last unless pop_to_frame(\@frames, 'let', 0);
            $expect_expr = 1;
          } elsif ($w eq 'in') {
            last unless pop_to_frame(\@frames, 'let', 1);
            $expect_expr = 1;
          } elsif ($w eq 'if') {
            push @frames, 'if';
            $expect_expr = 1;
          } elsif ($w eq 'then') {
            last unless @frames && $frames[-1] eq 'if';
            $frames[-1] = 'then';
            $expect_expr = 1;
          } elsif ($w eq 'else') {
            last unless pop_to_frame(\@frames, 'then', 1);
            $expect_expr = 1;
          } elsif ($w eq 'match' || $w eq 'try') {
            push @frames, 'match_head';
            $expect_expr = 1;
          } elsif ($w eq 'with') {
            last unless @frames && $frames[-1] eq 'match_head';
            $frames[-1] = 'cases';
            $expect_expr = 1;
          } elsif ($w eq 'fun') {
            push @frames, 'fun_head';
            $expect_expr = 1;
          } elsif ($w eq 'function') {
            push @frames, 'cases';
            $expect_expr = 1;
          } elsif ($w eq 'for' || $w eq 'while') {
            push @frames, 'loop_head';
            $expect_expr = 1;
          } elsif ($w eq 'to' || $w eq 'downto') {
            last unless @frames && $frames[-1] eq 'loop_head';
            $expect_expr = 1;
          } elsif ($w eq 'do') {
            last unless @frames && $frames[-1] eq 'loop_head';
            $frames[-1] = 'loop_body';
            $expect_expr = 1;
          } elsif ($w eq 'done') {
            last unless pop_to_frame(\@frames, 'loop_body', 1);
            $expect_expr = 0;
          } else {
            if ($decl_kw{$w} && !$expect_expr && !@frames) {
              last;
            }
            $expect_expr = $expect_expr_kw{$w} ? 1 : 0;
          }
        }
        next;
      }
      $expect_expr = 0 if $d == 0;
      $i++;
    }
    return ($body_start, $i);
  }
  if (defined $body_ps && defined $body_pe) {
    return ($body_ps, $body_pe);
  }
  return (undef, undef);
}

my $scripted_re = qr/(?<![A-Za-z0-9_'])(?:Scripted_search\s*\.\s*(?:scripted|search)|Autotune\s*\.\s*Seam\s*\.\s*(?:with_value|set)\s+Autotune\s*\.\s*on_batch_wall)(?![A-Za-z0-9_'])/;
my $tune_re = qr/(?<![A-Za-z0-9_'])(?:Scripted_search\s*\.\s*search|(?:[A-Z][A-Za-z0-9_']*\s*\.\s*)+(?:tune|tune_deferred|tune_placements))(?![A-Za-z0-9_'])/;
my $callee_pre_re = qr/(?:\A|[(\[{;,|=<>+\-*\/^@&]|->|\@\@|\|>|:=|::|(?<![A-Za-z0-9_'.])(?:in|then|else|do|begin|with|when|of|try|match|if|assert|raise))\s*\z/;

sub is_silenced_code {
  my ($code) = @_;
  my @tune_sites;
  while ($code =~ /$tune_re/g) {
    my ($s, $e) = ($-[0], $+[0]);
    my $pre = substr($code, 0, $s);
    next if $pre =~ /\.\s*\z/;
    # A tune reference not in callee position (e.g. `~tune:Mod.tune` or positional
    # `run Scripted_search.search ~log:false ~progress:false`) may belong to an enclosing call;
    # fail closed rather than attributing the outer call's labels to it.
    if ($pre !~ /$callee_pre_re/) {
      return 0;
    }
    my ($lf, $pf) = scan_app_args($code, $e);
    push @tune_sites, { start => $s, end => $e, silenced => ($lf && $pf) ? 1 : 0 };
  }
  return 0 unless @tune_sites;
  for my $t (@tune_sites) {
    return 0 unless $t->{silenced};
  }
  while ($code =~ /$scripted_re/g) {
    my ($s, $e, $m) = ($-[0], $+[0], $&);
    next if substr($code, 0, $s) =~ /\.\s*\z/;
    next if $m =~ /Scripted_search\s*\.\s*search\z/;
    # Imperative `Autotune.Seam.set Autotune.on_batch_wall` has no lexical body boundary.
    return 0 if $m =~ /\bset\b/;
    my (undef, undef, $end_p, $bps, $bpe) = scan_app_args($code, $e);
    my ($bs, $be) = find_wrapper_body($code, $end_p, $bps, $bpe);
    return 0 unless defined $bs && defined $be;
    my $has_inner = 0;
    for my $t (@tune_sites) {
      if ($t->{start} >= $bs && $t->{end} <= $be) { $has_inner = 1; last; }
    }
    return 0 unless $has_inner;
  }
  return 1;
}

my %is_linked;
open my $lfh, "<", $linked_f or die "open $linked_f: $!\n";
while (my $line = <$lfh>) {
  chomp $line;
  $is_linked{$line} = 1 if $line ne "";
}
close $lfh;

open my $pfh, "<", $plan_f or die "open $plan_f: $!\n";
my @plan;
while (my $line = <$pfh>) {
  chomp $line;
  my ($name, @paths) = split /\t/, $line;
  push @plan, [ $name, \@paths ] if defined($name) && $name ne "";
}
close $pfh;

open my $bfh, "<:raw", $batch_f or die "open $batch_f: $!\n";
my (@cmp, @sil, @helper);
for my $entry (@plan) {
  my ($name, $paths) = @$entry;
  my $any_matched = 0;
  my $all_matched_silenced = 1;
  for my $path (@$paths) {
    my $hdr = <$bfh>;
    die "truncated git cat-file output for $path at $short_sha\n" unless defined $hdr;
    $hdr =~ s/\r?\n\z//;
    if ($hdr =~ /\smissing\z/) {
      die "no $path at $short_sha\n";
    }
    $hdr =~ /\A[0-9a-f]+\s+(\S+)\s+([0-9]+)\z/
      or die "unexpected git cat-file header '$hdr' for $path at $short_sha\n";
    my ($type, $size) = ($1, $2);
    die "$path is $type, not a file, at $short_sha\n" unless $type eq "blob";
    my $src = "";
    my $got = 0;
    while ($got < $size) {
      my $n = read($bfh, my $chunk, $size - $got);
      die "truncated blob for $path at $short_sha\n" if !defined($n) || $n == 0;
      $src .= $chunk;
      $got += $n;
    }
    my $nl = "";
    my $n = read($bfh, $nl, 1);
    die "missing record terminator after $path at $short_sha\n"
      unless defined($n) && $n == 1 && $nl eq "\n";
    my $code = strip_ocaml($src, "$path at $short_sha");
    my $matched = 0;
    while ($code =~ /$scripted_re/g) {
      if (substr($code, 0, $-[0]) !~ /\.\s*\z/) {
        $matched = 1;
        last;
      }
    }
    if ($matched) {
      $any_matched = 1;
      $all_matched_silenced = 0 unless is_silenced_code($code);
    }
  }
  if ($any_matched) {
    if ($all_matched_silenced) {
      push @sil, $name;
    } else {
      push @cmp, $name;
    }
  } elsif ($is_linked{$name}) {
    push @helper, $name;
  }
}
my $extra = "";
my $extra_n = read($bfh, $extra, 1);
die "unexpected trailing data in git cat-file output at $short_sha\n" if defined($extra_n) && $extra_n > 0;
close $bfh;

open my $oc, ">", $out_cmp or die "open $out_cmp: $!\n";
for my $n (@cmp) { print $oc "$n\n"; }
close $oc;
open my $os, ">", $out_sil or die "open $out_sil: $!\n";
for my $n (@sil) { print $os "$n\n"; }
close $os;
open my $oh, ">", $out_helper or die "open $out_helper: $!\n";
for my $n (@helper) { print $oh "$n\n"; }
close $oh;
PERL
}

noise_present=()
noise_reasons=()
helper_only_present=()
parse_dune "$base" "$tmp/base.linked" "$tmp/base.all" "$tmp/base.meta" "$tmp/base.sources"
parse_dune "$head" "$tmp/head.linked" "$tmp/head.all" "$tmp/head.meta" "$tmp/head.sources"
if [ -n "$tests_file" ]; then
  awk '/^[[:space:]]*(#|$)/ { next } { print }' "$tests_file" | env LC_ALL=C sort -u >"$tmp/base.tests" ||
    die "cannot read $tests_file"
  while IFS= read -r name; do
    case $name in
      '' | *[!A-Za-z0-9_]*) die "not a test name: '$name' (--tests $tests_file)" ;;
    esac
  done <"$tmp/base.tests"
  [ -s "$tmp/base.tests" ] || die "no test named in $tests_file"
  cp "$tmp/base.tests" "$tmp/head.tests" || die "cannot copy test list"
else
  filter_expected_noise "$tmp/base.all" "$tmp/base.candidates"
  filter_expected_noise "$tmp/head.all" "$tmp/head.candidates"
  classify_scripted_sources "$base" "$tmp/base.candidates" "$tmp/base.linked" "$tmp/base.sources" "$tmp/base.tests" "$tmp/base.silenced" "$tmp/base.helper_only"
  classify_scripted_sources "$head" "$tmp/head.candidates" "$tmp/head.linked" "$tmp/head.sources" "$tmp/head.tests" "$tmp/head.silenced" "$tmp/head.helper_only"
fi

env LC_ALL=C sort -u "$tmp/base.tests" "$tmp/head.tests" >"$tmp/all.tests" || die "cannot unite test lists"
if [ -z "$tests_file" ]; then
  env LC_ALL=C sort -u "$tmp/base.all" "$tmp/head.all" >"$tmp/all.stanzas" ||
    die "cannot unite stanza lists"
  env LC_ALL=C sort -u "$tmp/base.silenced" "$tmp/head.silenced" >"$tmp/all.silenced" ||
    die "cannot unite silenced lists"
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    if reason=$(expected_noise_reason "$name" 2>/dev/null); then
      noise_present+=("$name")
      noise_reasons+=("$reason")
    elif grep -qxF -- "$name" "$tmp/all.silenced" && ! grep -qxF -- "$name" "$tmp/all.tests"; then
      noise_present+=("$name")
      noise_reasons+=("$derived_silenced_reason")
    fi
  done <"$tmp/all.stanzas"
  # Only report stems not compared on either side (a stem that transitions between helper-only and
  # scripted across BASE..HEAD is compared as ADDED or REMOVED instead).
  env LC_ALL=C sort -u "$tmp/base.helper_only" "$tmp/head.helper_only" >"$tmp/all.helper_only" ||
    die "cannot unite helper-only lists"
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    if ! grep -qxF -- "$name" "$tmp/all.tests" && ! grep -qxF -- "$name" "$tmp/all.silenced"; then
      helper_only_present+=("$name")
    fi
  done <"$tmp/all.helper_only"
fi
[ -s "$tmp/all.tests" ] ||
  die "no scripted tuner test found in test/operations/dune at ${base:0:12} or ${head:0:12}: nothing to compare"

report_skipped() {
  local i=0
  while [ "$i" -lt "${#noise_present[@]}" ]; do
    echo "$me: EXPECTED_NOISE  ${noise_present[$i]} -- ${noise_reasons[$i]}" >&2
    i=$((i + 1))
  done
  if [ "${#helper_only_present[@]}" -gt 0 ]; then
    echo "$me: HELPER_ONLY (${#helper_only_present[@]} skipped, no Scripted_search.scripted/search or Autotune.on_batch_wall): ${helper_only_present[*]}" >&2
  fi
}

if [ "$list" = 1 ]; then
  cat "$tmp/all.tests"
  report_skipped
  exit 0
fi

report_skipped

# normalize_stderr RAW_IN NORM_OUT: drop host-contention lines and apply narrow normalization.
# Digests/hashes are canonicalized by first appearance per file so identity links between parents
# and segments survive normalization while raw hash shifts do not cause false diffs.
normalize_stderr() {
  perl - "$1" "$2" <<'PERL' || die "cannot normalize stderr $1"
use strict;
use warnings;
my ($in, $out) = @ARGV;
open my $ifh, "<", $in or die "open $in: $!\n";
open my $ofh, ">", $out or die "open $out: $!\n";
my (%pair_id, %long_id);
my ($next_pair, $next_long) = (1, 1);
while (my $s = <$ifh>) {
  next if $s =~ /^autotune: (?:admitted a dispersed window \(spread |a dispersed window \(spread |queued timing retry: contention refused the first window )/;
  next if $s =~ /^autotune-host-load: /;
  $s =~ s/\b(wall_s|elapsed_s|compile_s|timing_s|took_s|lower_s|transform_s|codegen_s|device_s|link_s)=[0-9]+(?:\.[0-9]+)?\b/$1=<S>/g;
  $s =~ s/\bin [0-9]+\.[0-9]+ s \(lower [0-9]+\.[0-9]+, transform [0-9]+\.[0-9]+, codegen [0-9]+\.[0-9]+, device ([0-9]+\.[0-9]+|none), link [0-9]+\.[0-9]+;/"in <S> s (lower <S>, transform <S>, codegen <S>, device " . ($1 eq "none" ? "none" : "<S>") . ", link <S>;"/ge;
  $s =~ s/^(autotune: seeded untuned plan derived in )[0-9]+\.[0-9]+ s:/$1<S> s:/;
  $s =~ s/^(autotune: seeded_default: plan derived in )[0-9]+\.[0-9]+ s(\r?\n?)$/$1<S> s$2/;
  $s =~ s/^(autotune: seeded split: .*: re-derived in )[0-9]+\.[0-9]+ s as /$1<S> s as /;
  $s =~ s/^(autotune: untuned-default in-process control: )(?:[0-9]+\.[0-9]+ ms|refused \(host contention made the sample window unusable\))(\r?\n?)$/$1<CONTROL>$2/;
  $s =~ s/(\| device )[0-9]+\.[0-9]+ MiB(\r?\n?)$/$1<MIB> MiB$2/;
  $s =~ s/\bdispersed=[0-9]+\b/dispersed=<N>/g;
  $s =~ s/_pid[0-9]+_n[0-9a-f]+_run([0-9]+)/_pid<PID>_n<NONCE>_run$1/g;
  $s =~ s/\bpid([= ])[0-9]+\b/pid$1<PID>/g;
  $s =~ s{(?<![0-9a-fA-Z_])([0-9a-f]{8}/[0-9a-f]{8})(?![0-9a-fA-Z_])}{"<HASH#" . ($pair_id{$1} //= $next_pair++) . ">"}ge;
  $s =~ s{(?<![0-9a-fA-Z_])((?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{16,64})(?![0-9a-fA-Z_])}{"<LONGHASH#" . ($long_id{$1} //= $next_long++) . ">"}ge;
  print $ofh $s;
}
close $ifh;
close $ofh;
PERL
}

# run_tests_pool ROLE BIN_DIR CONFIG_FILE TESTS_FILE META_FILE PARALLELISM
# Runs each test executable in its own fresh working directory containing a copy of ocannl_config,
# applying per-test Dune fixture ENV/ARG settings and bounding concurrency to PARALLELISM.
# Runs in a background child awaited by bash so INT/TERM traps fire immediately and forward
# cancellation to the pool, which terminates and reaps every running test child before exiting.
run_tests_pool() {
  local role=$1 bin_dir=$2 cfg_file=$3 tfile=$4 mfile=$5 par=$6 rc=0
  perl - "$role" "$bin_dir" "$cfg_file" "$tfile" "$mfile" "$par" "$tmp/work/$role" "$out/$role" "$out/$role.raw" <<'PERL' &
use strict;
use warnings;
use File::Copy qw(copy);
use File::Path qw(make_path remove_tree);
use POSIX ();

my ($role, $bin_dir, $cfg_file, $tfile, $mfile, $par, $work_root, $out_dir, $raw_dir) = @ARGV;
$par = 1 if !$par || $par < 1;
make_path($work_root, $out_dir, $raw_dir);

my (%meta_env, %meta_arg);
if (-f $mfile) {
  open my $mfh, "<", $mfile or die "open $mfile: $!\n";
  while (my $line = <$mfh>) {
    chomp $line;
    my ($name, $kind, $val) = split /\t/, $line, 3;
    next unless defined $val;
    if ($kind eq "ENV") {
      my ($k, $v) = split /=/, $val, 2;
      push @{ $meta_env{$name} }, [ $k, $v ] if defined $v;
    } elsif ($kind eq "ARG") {
      push @{ $meta_arg{$name} }, $val;
    }
  }
  close $mfh;
}

open my $tfh, "<", $tfile or die "open $tfile: $!\n";
my @queue;
while (my $line = <$tfh>) {
  chomp $line;
  push @queue, $line if $line ne "";
}
close $tfh;

my %running;
my $stopping = 0;

my $terminate_children = sub {
  my ($sig) = @_;
  $stopping = ($sig eq "INT") ? 130 : 143;
  my @pids = sort { $a <=> $b } keys %running;
  my @wdirs = map { $running{$_}[1] } @pids;
  # Signal each test's isolated process group so spawned descendants (e.g. autotune_pin_dir)
  # terminate before their workdirs and worktree are removed. Poll every registered leader with
  # nonblocking WNOHANG on every pass (never short-circuiting on an earlier surviving group) before
  # escalating to KILL so a SIGSTOP'd leader or retained zombie in one group cannot starve reaping
  # of later leaders (cf. tools/sweep-supervisor.sh).
  for my $p (@pids) {
    kill "TERM", -$p;
    kill "TERM", $p;
  }
  my %reaped;
  my $poll_all = sub {
    my $alive = 0;
    for my $p (@pids) {
      if (!$reaped{$p}) {
        my $w = waitpid($p, POSIX::WNOHANG());
        if ($w == $p || ($w < 0 && $! == POSIX::ECHILD())) {
          $reaped{$p} = 1;
        }
      }
      $alive = 1 if !$reaped{$p} || kill(0, -$p);
    }
    return $alive;
  };
  for (1 .. 30) {
    last unless $poll_all->();
    select(undef, undef, undef, 0.05);
  }
  if ($poll_all->()) {
    for my $p (@pids) {
      if (!$reaped{$p} || kill(0, -$p)) {
        kill "KILL", -$p;
        kill "KILL", $p;
      }
    }
    for (1 .. 50) {
      last unless $poll_all->();
      select(undef, undef, undef, 0.05);
    }
  }
  for my $wd (@wdirs) {
    remove_tree($wd) if -e $wd;
  }
  exit $stopping;
};
$SIG{INT}  = $terminate_children;
$SIG{TERM} = $terminate_children;

my $reap_one = sub {
  my $pid = waitpid(-1, 0);
  return 0 if $pid <= 0;
  my $wstat = $?;
  my $info = delete $running{$pid};
  if ($info) {
    my ($name, $wdir) = @$info;
    my $st;
    if (($wstat & 127) != 0) {
      $st = 128 + ($wstat & 127);
    } else {
      $st = $wstat >> 8;
    }
    open my $sfh, ">", "$out_dir/$name.status" or die "write status $name: $!\n";
    print $sfh "$st\n";
    close $sfh;
    remove_tree($wdir);
  }
  return 1;
};

# Block INT/TERM across fork until the parent registers the child PID and its process group and
# the child resets inherited handlers (gh-ocannl-1141).
my $fork_signals = POSIX::SigSet->new(POSIX::SIGINT(), POSIX::SIGTERM());
my $old_mask = POSIX::SigSet->new();

while (!$stopping && (@queue || %running)) {
  while (!$stopping && @queue && keys(%running) < $par) {
    my $name = shift @queue;
    my $wdir = "$work_root/$name";
    remove_tree($wdir) if -e $wdir;
    make_path($wdir);
    copy($cfg_file, "$wdir/ocannl_config") or die "copy ocannl_config for $name: $!\n";
    my $exe = "$bin_dir/$name.exe";
    my @args = @{ $meta_arg{$name} || [] };
    my @envs = @{ $meta_env{$name} || [] };
    POSIX::sigprocmask(POSIX::SIG_BLOCK(), $fork_signals, $old_mask)
      or die "block fork signals: $!\n";
    my $pid = fork();
    if (!defined $pid) {
      POSIX::sigprocmask(POSIX::SIG_SETMASK(), $old_mask);
      die "fork failed: $!\n";
    }
    if ($pid == 0) {
      POSIX::setpgid(0, 0);
      $SIG{INT} = "DEFAULT";
      $SIG{TERM} = "DEFAULT";
      POSIX::sigprocmask(POSIX::SIG_SETMASK(), $old_mask) or POSIX::_exit(126);
      for my $ev (@envs) { $ENV{ $ev->[0] } = $ev->[1]; }
      chdir($wdir) or do { print STDERR "chdir $wdir: $!\n"; POSIX::_exit(126); };
      open STDIN, "<", "/dev/null" or POSIX::_exit(126);
      open STDOUT, ">", "$out_dir/$name.stdout" or POSIX::_exit(126);
      open STDERR, ">", "$raw_dir/$name.stderr" or POSIX::_exit(126);
      { exec { $exe } $exe, @args; }
      print STDERR "exec $exe: $!\n";
      POSIX::_exit(127);
    }
    POSIX::setpgid($pid, $pid);
    $running{$pid} = [ $name, $wdir ];
    POSIX::sigprocmask(POSIX::SIG_SETMASK(), $old_mask)
      or die "restore parent signal mask: $!\n";
  }
  $reap_one->() if %running;
}
exit 0;
PERL
  active_pid=$!
  wait "$active_pid" || rc=$?
  active_pid=
  [ "$rc" = 0 ] || die "$role: test runner pool failed (exit $rc)"
}

# side ROLE SHA: check SHA out in the worktree, build its tests and config reader, verify pinned
# configuration, run the tests, and normalize their stderr.
side() {
  local role=$1 sha=$2 dir t targets=() resolved_be resolved_log resolved_prog n_tests
  if [ "$wt_added" = 0 ]; then
    git -C "$repo" -c core.hooksPath=/dev/null worktree add --detach --quiet "$wt" "$sha" \
      >"$tmp/log" 2>&1 || { cat "$tmp/log" >&2; die "$role: cannot check $sha out in a worktree"; }
    wt_added=1
    wt_admin=$(cd "$(git -C "$wt" rev-parse --absolute-git-dir)" && pwd -P) 2>/dev/null || wt_admin=
  else
    git -C "$wt" -c core.hooksPath=/dev/null checkout --detach --quiet "$sha" >"$tmp/log" 2>&1 ||
      { cat "$tmp/log" >&2; die "$role: cannot check $sha out in the worktree"; }
  fi
  targets=(./test/operations/ocannl_config ./test/config/ocannl_read_config.exe)
  n_tests=0
  while IFS= read -r t; do
    [ -n "$t" ] || continue
    targets+=("./test/operations/$t.exe")
    n_tests=$((n_tests + 1))
  done <"$tmp/$role.tests"
  dune build --root "$wt" --build-dir "$wt/_build" --no-print-directory ${jobs:+-j "$jobs"} \
    "${targets[@]}" >"$tmp/log" 2>&1 || {
    tail -n 40 "$tmp/log" >&2
    die "$role: dune failed to build the scripted tuner tests, test/operations/ocannl_config or the configuration reader of ${sha:0:12}"; }
  dir=$wt/_build/default/test/operations
  [ -f "$dir/ocannl_config" ] ||
    die "$role: ${sha:0:12} leaves no test/operations/ocannl_config: tests would run on whatever backend Context.auto finds"
  resolved_be=$(cd "$dir" && ../config/ocannl_read_config.exe --read=backend --output=stdout 2>"$tmp/reader.err") || {
    cat "$tmp/reader.err" >&2; die "$role: the configuration reader of ${sha:0:12} failed (backend)"; }
  [ "$resolved_be" = "$backend" ] ||
    die "$role: ${sha:0:12}'s configuration resolves backend '$resolved_be' where '$backend' was pinned"
  resolved_log=$(cd "$dir" && ../config/ocannl_read_config.exe --read=autotune_log --output=stdout 2>"$tmp/reader.err") || {
    cat "$tmp/reader.err" >&2; die "$role: the configuration reader of ${sha:0:12} failed (autotune_log)"; }
  [ "$resolved_log" = "true" ] ||
    die "$role: ${sha:0:12}'s configuration resolves autotune_log '$resolved_log' where 'true' was pinned"
  resolved_prog=$(cd "$dir" && ../config/ocannl_read_config.exe --read=autotune_progress --output=stdout 2>"$tmp/reader.err") || {
    cat "$tmp/reader.err" >&2; die "$role: the configuration reader of ${sha:0:12} failed (autotune_progress)"; }
  [ "$resolved_prog" = "true" ] ||
    die "$role: ${sha:0:12}'s configuration resolves autotune_progress '$resolved_prog' where 'true' was pinned"
  mkdir -p "$out/$role" "$out/$role.raw" || die "cannot create $out/$role"
  if [ "$n_tests" -gt 0 ]; then
    run_tests_pool "$role" "$dir" "$dir/ocannl_config" "$tmp/$role.tests" "$tmp/$role.meta" "${jobs:-1}"
    while IFS= read -r t; do
      [ -n "$t" ] || continue
      [ -f "$out/$role/$t.status" ] || die "$role: missing status for $t"
      st=$(cat "$out/$role/$t.status")
      case $st in '' | *[!0-9]*) die "$role: invalid status '$st' for $t" ;; esac
      [ "$st" -lt 126 ] ||
        die "$role: $t did not run to its end (exit $st: not executable, not found, or signal)"
      normalize_stderr "$out/$role.raw/$t.stderr" "$out/$role/$t.stderr"
    done <"$tmp/$role.tests"
  fi
  echo "$me: $role ${sha:0:12} built and run ($n_tests test(s), backend $resolved_be, autotune_log $resolved_log, autotune_progress $resolved_prog)" >&2
}

side base "$base"
side head "$head"
remove_tree

# Count positive evidence that a tune call ran (`autotune-progress:` or `autotune-crown:`).
# Structural `autotune:` diagnostics (such as `seeded_default:`, `menu:`, `model_default:`) can
# be emitted without any tune call and do not satisfy the empty-trace guard.
trace_line_count() {
  perl -ne '$c++ if /^(?:autotune-progress:|autotune-crown:)/; END { print $c + 0, "\n" }' "$1" ||
    die "cannot count trace lines in $1"
}

cmp_equal() {
  local st=0
  cmp -s "$1" "$2" || st=$?
  [ "$st" -le 1 ] || die "cmp failed (exit $st) on $1 and $2"
  return "$st"
}

# Empty-trace guard: zero search-trace lines on both sides (or on the sole side of an ADDED/REMOVED
# test) is a refusal (exit 2), never parity.
empty_tests=()
while IFS= read -r t; do
  [ -n "$t" ] || continue
  in_b=0; in_h=0; bc=0; hc=0
  if [ -f "$out/base/$t.stderr" ]; then in_b=1; bc=$(trace_line_count "$out/base/$t.stderr"); fi
  if [ -f "$out/head/$t.stderr" ]; then in_h=1; hc=$(trace_line_count "$out/head/$t.stderr"); fi
  if [ "$in_b" = 1 ] && [ "$in_h" = 1 ] && [ "$bc" = 0 ] && [ "$hc" = 0 ]; then
    empty_tests+=("$t")
  elif [ "$in_b" = 1 ] && [ "$in_h" = 0 ] && [ "$bc" = 0 ]; then
    empty_tests+=("$t (base only)")
  elif [ "$in_b" = 0 ] && [ "$in_h" = 1 ] && [ "$hc" = 0 ]; then
    empty_tests+=("$t (head only)")
  fi
done <"$tmp/all.tests"
if [ "${#empty_tests[@]}" -gt 0 ]; then
  die "empty tuner trace (no autotune-progress or autotune-crown line): ${empty_tests[*]}"
fi

rc=0
(cd "$out" && diff -ru base head) >"$tmp/diff" || rc=$?
[ "$rc" -le 1 ] || { cat "$tmp/diff" >&2; die "diff failed (exit $rc)"; }
# The two header lines after each `diff -ru` line carry the files' mtimes: drop them, so the same
# two revisions always give the same text.
awk 'hdr > 0 { sub(/\t.*/, ""); hdr-- } /^diff -ru / { hdr = 2 } { print }' "$tmp/diff" >"$out/trace.diff" ||
  die "cannot write $out/trace.diff"
cat "$out/trace.diff"

total=0 same=0 differ=0 added=0 removed=0
while IFS= read -r t; do
  [ -n "$t" ] || continue
  total=$((total + 1))
  in_b=0; in_h=0
  [ -f "$out/base/$t.status" ] && in_b=1
  [ -f "$out/head/$t.status" ] && in_h=1
  if [ "$in_b" = 0 ] && [ "$in_h" = 1 ]; then
    echo "$me: ADDED    $t (exit $(cat "$out/head/$t.status") at head only)" >&2
    added=$((added + 1))
  elif [ "$in_b" = 1 ] && [ "$in_h" = 0 ]; then
    echo "$me: REMOVED  $t (exit $(cat "$out/base/$t.status") at base only)" >&2
    removed=$((removed + 1))
  else
    what=()
    cmp_equal "$out/base/$t.stdout" "$out/head/$t.stdout" || what+=(stdout)
    cmp_equal "$out/base/$t.stderr" "$out/head/$t.stderr" || what+=(stderr)
    cmp_equal "$out/base/$t.status" "$out/head/$t.status" || what+=(status)
    if [ "${#what[@]}" -eq 0 ]; then
      hc=$(trace_line_count "$out/head/$t.stderr")
      echo "$me: SAME     $t (exit $(cat "$out/head/$t.status"), $hc trace line(s))" >&2
      same=$((same + 1))
    else
      echo "$me: DIFFERS  $t (exit $(cat "$out/base/$t.status") at base, $(cat "$out/head/$t.status") at head; ${what[*]})" >&2
      differ=$((differ + 1))
    fi
  fi
done <"$tmp/all.tests"

changed=$((differ + added + removed))
n_noise=${#noise_present[@]}
n_helper=${#helper_only_present[@]}
if [ "$rc" = 0 ] && [ "$changed" = 0 ]; then
  echo "$me: no difference between ${base:0:12} and ${head:0:12} over $total test(s) (backend $backend; $n_noise expected-noise skipped; $n_helper helper-only skipped)" >&2
elif [ "$rc" = 1 ] && [ "$changed" -gt 0 ]; then
  echo "$me: $changed of $total test(s) differ between ${base:0:12} and ${head:0:12} (backend $backend; $differ DIFFERS, $added ADDED, $removed REMOVED; $n_noise expected-noise skipped; $n_helper helper-only skipped)" >&2
else
  die "diff (exit $rc) and the per-test comparison ($changed differing) disagree"
fi
exit "$rc"
