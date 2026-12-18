#!/usr/bin/env bash
# Whether a change touches anything beyond comments and whitespace (gh-ocannl-2798): the evidence a
# comment-only or doc-only row owes for "behaviour-preserving".
# Usage: tools/comment-only-check.sh [-C REPO] BASE [HEAD] [-- PATHSPEC...]
#
# Reads every file `git diff --no-renames BASE HEAD` lists (narrowed to PATHSPECs after `--`),
# committed content only: HEAD defaults to the commit checked out in REPO, and uncommitted edits
# are not read. REPO defaults to the repository holding this script. One line per file on stdout,
# its class and path, the boundary being a fail-closed allowlist of what it can read:
#   SAME      an OCaml source (`.ml`, `.mli`) whose two versions parse to the same tree once
#             comments and documentation comments are dropped, and every position (line, column)
#             of the code is unchanged too;
#   MOVED     the same tree, at other positions (a comment gained or lost lines); the line also
#             names what in the file can see a position: `__LOC__`-family identifiers, `assert`, and
#             each extension node by name (`%here`, `%op`, ... may embed their own location, so a
#             golden printing one, a `~here` file:line, can still move);
#   DIRECTIVE the same tree at other positions, with a line directive (`# 1 "file.ml"`) in effect
#             in either version: a directive moves positions by itself, so this is not shown to be
#             comment-only (a directive naming another file is CODE outright);
#   PROSE     a Markdown file (`.md`), a regular file before and after: documentation by
#             definition, not compared;
#   CODE      an OCaml source whose trees differ; the line names where the first differing
#             top-level item starts at BASE and at HEAD;
#   ADDED / DELETED  an OCaml source on one side only;
#   MODE      the file's mode changed (a Markdown file's too);
#   UNPARSED  an OCaml source one side of which does not parse (the parser's own report);
#   UNCHECKED every other file: a dune file, a script, a golden, C, a symlink or submodule (even
#             one named `.md`), a file type change... -- nothing outside
#             the allowlist is shown comment-only, since comments there can carry meaning (a dune
#             file's `; ocannl-backend:` marker is a comment a scan reads).
# A path is printed with `\`, newline, tab and carriage return escaped (`\\`, `\n`, `\t`, `\r`), so
# each report line is one file, and the counts are taken from the classes, never from the paths.
# The tree comparison is tools/comment_only_check.ml's: it parses through ppxlib, as the
# repository scans do, so nested comments, string, quoted-string (`{|...|}`) and character
# literals are read as the compiler reads them, and parentheses or a trailing `;` that leave the
# tree unchanged (as ocamlformat's reflow of a comment can) compare equal; a renamed identifier, an
# edited literal or a moved definition does not. Its errors are told apart through
# Test_scan.Scan_attempt: the parser's is the source's (UNPARSED), any other exception the
# engine's (exit 2). The engine is built with dune in the checkout holding this script, and only
# when some OCaml source changed.
#
# Boundary: the trees are compared before preprocessing, with doc comments (`ocaml.doc`,
# `ocaml.text` attributes) dropped: a ppx that reads a doc attribute, or a location (MOVED's
# readers), sees the edit. Whether the edited comments still build (a misplaced doc comment under
# warning 50) is `dune build @check`'s to say, and what a scan reads in Markdown is the scans'.
#
# Exit status: 0 every file is SAME, MOVED or PROSE (stderr's last line, `comment-only-check:
# comment-only ...`, counts them); 1 some file is not (`comment-only-check: NOT comment-only ...`);
# 2 a shell usage error, an unresolvable revision, no changed file in scope (an empty diff is no
# verdict), or a failure of git or the engine, its build included; 64 (EX_USAGE) the engine refused
# its arguments; 75 (LOCK HELD) another dune holds the lock of the build directory the engine is
# built in: nothing was checked.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=comment-only-check
die() { echo "$me: $*" >&2; exit 2; }
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
repo=$(CDPATH= cd -- "$here/.." && pwd) || exit 2
revs=() scope=()
while [ $# -gt 0 ]; do
  case $1 in
    -C) [ $# -ge 2 ] && [ -n "$2" ] || die "-C needs a repository"; repo=$2; shift ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    --) shift; scope=("$@"); break ;;
    -*) die "unknown option '$1'" ;;
    *) revs+=("$1") ;;
  esac
  shift
done
[ "${#revs[@]}" -ge 1 ] && [ "${#revs[@]}" -le 2 ] ||
  die "usage: tools/comment-only-check.sh [-C REPO] BASE [HEAD] [-- PATHSPEC...]"
[ "${#revs[@]}" = 2 ] || revs+=(HEAD)
command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null
for tool in git dune; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on PATH"
done
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies.
# shellcheck source=credential-env.sh
. "$here/credential-env.sh" || die "cannot read $here/credential-env.sh"
eval "$(credential_env_scrub_text)" || die "cannot remove credential variables:$credential_env_left"
repo=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die "not a git repository: $repo"
base=$(git -C "$repo" rev-parse --verify --quiet "${revs[0]}^{commit}") || die "BASE does not resolve to a commit: ${revs[0]}"
head=$(git -C "$repo" rev-parse --verify --quiet "${revs[1]}^{commit}") || die "HEAD does not resolve to a commit: ${revs[1]}"

tmp=$(mktemp -d "${TMPDIR:-/tmp}/$me.XXXXXX") || die "cannot create a temporary directory"
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'rm -rf "${tmp:?}"' EXIT

git -C "$repo" diff --raw -z --no-renames --no-abbrev --no-ext-diff --no-textconv "$base" "$head" \
  -- ${scope[@]+"${scope[@]}"} >"$tmp/raw" 2>"$tmp/err" || { cat "$tmp/err" >&2; die "git diff failed"; }

# esc PATH: PATH on one line, `\` newline tab and carriage return escaped.
esc() {
  local p=$1
  p=${p//\\/\\\\}
  p=${p//$'\n'/\\n}
  p=${p//$'\t'/\\t}
  p=${p//$'\r'/\\r}
  printf '%s' "$p"
}
# A file's type and mode come before its extension: a symlink, a submodule or a mode change is
# never prose or comment-only, whatever the path says.
regular() { case $1 in 100644 | 100755) return 0 ;; *) return 1 ;; esac; }
# Each `--raw -z` record is `:OLDMODE NEWMODE OLDSHA NEWSHA STATUS` and the path, NUL-terminated.
: >"$tmp/report"
args=() n=0 k=0
while IFS= read -r -d '' meta && IFS= read -r -d '' path; do
  n=$((n + 1))
  set -- $meta
  [ $# = 5 ] || die "cannot read git's raw diff record '$meta'"
  omode=${1#:} nmode=$2 osha=$3 nsha=$4 status=$5
  class=
  case $path in *.md) kind=prose ;; *.ml | *.mli) kind=ocaml ;; *) kind=other ;; esac
  case $kind/$status in
    other/*) class=UNCHECKED ;;
    */A) regular "$nmode" || class=UNCHECKED ;;
    */D) regular "$omode" || class=UNCHECKED ;;
    */M) if ! regular "$omode" || ! regular "$nmode"; then class=UNCHECKED
         elif [ "$omode" != "$nmode" ]; then class=MODE
         fi ;;
    *) class=UNCHECKED ;;
  esac
  if [ -z "$class" ]; then
    case $kind/$status in
      prose/*) class=PROSE ;;
      ocaml/A) class=ADDED ;;
      ocaml/D) class=DELETED ;;
    esac
  fi
  if [ -n "$class" ]; then
    printf '%s\t%s\n' "$class" "$(esc "$path")" >>"$tmp/report"; continue
  fi
  k=$((k + 1))
  git -C "$repo" cat-file blob "$osha" >"$tmp/$k.base" 2>"$tmp/err" &&
    git -C "$repo" cat-file blob "$nsha" >"$tmp/$k.head" 2>>"$tmp/err" || {
    cat "$tmp/err" >&2; die "cannot read $path's blobs"; }
  args+=("$(esc "$path")" "$tmp/$k.base" "$tmp/$k.head")
done <"$tmp/raw"
[ "$n" -gt 0 ] || die "no file changed between ${base:0:12} and ${head:0:12}${scope[0]+ in the given scope}: nothing to check"
if [ "${#args[@]}" -gt 0 ]; then
  # The engine, tools/comment_only_check.ml, built in this script's checkout (whose build directory
  # DUNE_BUILD_DIR moves, a relative one from that root).
  root=$(CDPATH= cd -- "$here/.." && pwd) || exit 2
  build_dir=${DUNE_BUILD_DIR:-_build}
  case $build_dir in /*) ;; *) build_dir=$root/$build_dir ;; esac
  if ! dune build --root "$root" tools/comment_only_check.exe >"$tmp/build" 2>&1; then
    cat "$tmp/build" >&2
    # dune's refusal to start beside another dune holding the lock, in the wordings
    # tools/typecheck-scan-cases.sh recognizes: no defect of the engine, and no verdict.
    if grep -qE 'Another Dune instance is currently running|instance has locked the (_build|build) directory|Build requests require a watch-mode server' "$tmp/build"; then
      echo "$me: LOCK HELD: another dune holds the lock of $build_dir; nothing was checked" >&2
      exit 75
    fi
    die "the engine did not build"
  fi
  engine=$build_dir/default/tools/comment_only_check.exe
  engine_rc=0
  "$engine" "${args[@]}" >"$tmp/engine" 2>"$tmp/err" || engine_rc=$?
  if [ "$engine_rc" = 64 ]; then
    cat "$tmp/err" >&2
    echo "$me: the engine ($engine) refused its arguments (exit 64)" >&2
    exit 64
  elif [ "$engine_rc" != 0 ]; then
    cat "$tmp/err" >&2
    die "the engine ($engine) failed (exit $engine_rc)"
  fi
  [ "$(wc -l <"$tmp/engine" | tr -d ' ')" = "$k" ] || {
    cat "$tmp/engine" "$tmp/err" >&2; die "the engine classified $(wc -l <"$tmp/engine" | tr -d ' ') of $k source(s)"; }
  cat "$tmp/engine" >>"$tmp/report"
fi

[ "$(wc -l <"$tmp/report" | tr -d ' ')" = "$n" ] || die "the report has $(wc -l <"$tmp/report" | tr -d ' ') row(s) for $n file(s)"
# The report, path order, columns aligned: CLASS PATH [DETAIL...].
env LC_ALL=C sort -t "$(printf '\t')" -k 2,2 "$tmp/report" | awk -F '\t' '{
    line = sprintf("%-9s %s", $1, $2)
    if ($1 == "MOVED") line = line "  (position readers: " $3 ")"
    else if ($1 == "CODE") line = line "  (first difference: base line " $3 ", head line " $4 ")"
    else if ($1 == "UNPARSED") line = line "  (" $3 ": " $4 ")"
    print line
  }' || die "cannot print the report"
counts=$(awk -F '\t' '{ c[$1]++ } END { for (k in c) printf "%s %d\n", k, c[k] }' "$tmp/report" | env LC_ALL=C sort)
count() { printf '%s\n' "$counts" | awk -v k="$1" '$1 == k { print $2; f = 1 } END { if (!f) print 0 }'; }
ok=$(($(count SAME) + $(count MOVED) + $(count PROSE)))
summary="$n file(s) between ${base:0:12} and ${head:0:12}: $(count SAME) SAME, $(count MOVED) MOVED, $(count PROSE) PROSE"
if [ "$ok" = "$n" ]; then
  echo "$me: comment-only: $summary" >&2
  exit 0
fi
echo "$me: NOT comment-only: $summary; $(count CODE) CODE, $(count DIRECTIVE) DIRECTIVE, $(count ADDED) ADDED, $(count DELETED) DELETED, $(count MODE) MODE, $(count UNPARSED) UNPARSED, $(count UNCHECKED) UNCHECKED" >&2
exit 1
