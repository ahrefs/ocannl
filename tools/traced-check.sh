#!/usr/bin/env bash
# Derive every `OCANNL_LOG_LEVEL_*` preprocessing gate from the library dune files and run
# `dune build` for the given targets in a separate build directory with every gate set to 9.
# Shared by `.github/workflows/ci.yml` and `tools/merge-build-check.sh` (gh-ocannl-3083).
#
# Usage: tools/traced-check.sh [--build-dir DIR] [--] TARGET [TARGET...]
#
# Gate derivation boundary (closed allowlist):
#   Reads only `arrayjit/lib/dune`, `context/dune`, `tensor/dune` and `lib/dune` at the repository root (resolved
#   physically via `pwd -P`), strips `;`-to-EOL line comments, collapses newlines to spaces, and
#   extracts every `(env_var OCANNL_LOG_LEVEL_<UPPER_SNAKE>)` token matching
#   `\(env_var[[:space:]]+OCANNL_LOG_LEVEL_[A-Z0-9_]+\)`, sorted uniquely under `LC_ALL=C`.
#   Deliberately does NOT parse S-expressions, follow `(include ...)` stanzas, inspect other dune
#   files (such as `vendor_stubs/` or `test/`), or handle `;` inside quoted strings.
#   Fails closed (exit 1) if any of the three library dune files is missing or unreadable, if no
#   gate is found, or if `OCANNL_LOG_LEVEL_UTILS` is absent from the derived set.
#
# Build-directory destination boundary (closed list):
#   When `--build-dir DIR` is omitted: creates a fresh temporary directory via `mktemp -d` under
#   `${TMPDIR:-/tmp}` and removes it on every exit (`HUP`, `INT`, `TERM`, `EXIT`).
#   When `--build-dir DIR` is given (relative paths resolve against the caller's physical cwd):
#     - absent path: passed to `dune build --build-dir` to create (must not resolve to `_build`
#       or inside `_build`);
#     - existing non-symlink directory: reused by `dune build --build-dir` (must not resolve to
#       `_build`, inside `_build`, or the repository root), never removed by this script;
#     - symlink, regular file, FIFO, device or any other kind: refused (exit 2).
#
# Exit status: 0 on build success, dune's nonzero status (or 1) on derivation/build failure,
# 2 on usage or build-directory refusal.
set -uo pipefail
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C

me=traced-check
caller_pwd=$(pwd -P) || exit 2
root=$(CDPATH= cd -P -- "$(dirname -- "$0")/.." && pwd -P) || exit 2

build_dir=
own_build_dir=0

while [ $# -gt 0 ]; do
  case $1 in
    --build-dir)
      if [ $# -lt 2 ] || [ -z "$2" ]; then
        echo "$me: --build-dir requires a non-empty path" >&2
        exit 2
      fi
      if [ -n "$build_dir" ]; then
        echo "$me: --build-dir specified more than once" >&2
        exit 2
      fi
      build_dir=$2
      shift 2 ;;
    --build-dir=*)
      if [ -n "$build_dir" ]; then
        echo "$me: --build-dir specified more than once" >&2
        exit 2
      fi
      build_dir=${1#--build-dir=}
      if [ -z "$build_dir" ]; then
        echo "$me: --build-dir requires a non-empty path" >&2
        exit 2
      fi
      shift ;;
    -h|--help)
      sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    --)
      shift
      break ;;
    -*)
      echo "$me: unknown option '$1'" >&2
      exit 2 ;;
    *)
      break ;;
  esac
done

if [ $# -eq 0 ]; then
  echo "$me: at least one dune target is required (e.g. @check)" >&2
  exit 2
fi

for target in "$@"; do
  if [ -z "$target" ]; then
    echo "$me: empty dune target is not allowed" >&2
    exit 2
  fi
done

refuse_primary_dir() {
  case $1 in
    "$root" | "$root/_build" | "$root/_build"/*)
      echo "$me: --build-dir must be separate from _build and repository root: $2" >&2
      exit 2 ;;
  esac
}

resolve_build_dir() {
  local raw=$1 abs phys anc suffix seg next anc_phys cand
  case $raw in
    /*) abs=$raw ;;
    *) abs=$caller_pwd/$raw ;;
  esac
  while [ "$abs" != / ] && [ "${abs%/}" != "$abs" ]; do
    abs=${abs%/}
  done
  if [ -L "$abs" ]; then
    echo "$me: --build-dir refuses symlink: $raw" >&2
    exit 2
  fi
  if [ -e "$abs" ]; then
    if [ ! -d "$abs" ]; then
      echo "$me: --build-dir refuses non-directory path: $raw" >&2
      exit 2
    fi
    phys=$(CDPATH= cd -P -- "$abs" && pwd -P) || {
      echo "$me: cannot resolve --build-dir: $raw" >&2
      exit 2
    }
    refuse_primary_dir "$phys" "$raw"
    build_dir=$phys
    return 0
  fi
  # Absent path: walk up to the longest existing ancestor, resolve it physically, and check the
  # resulting path so a symlinked ancestor pointing at `_build` cannot bypass isolation.
  anc=$abs
  suffix=
  while [ ! -e "$anc" ] && [ ! -L "$anc" ]; do
    seg=$(basename -- "$anc")
    if [ "$seg" = '.' ] || [ "$seg" = '..' ]; then
      echo "$me: invalid --build-dir path: $raw" >&2
      exit 2
    fi
    suffix="/$seg$suffix"
    next=$(dirname -- "$anc")
    [ "$next" != "$anc" ] || break
    anc=$next
  done
  if [ ! -d "$anc" ]; then
    echo "$me: --build-dir ancestor is not a directory: $raw" >&2
    exit 2
  fi
  anc_phys=$(CDPATH= cd -P -- "$anc" && pwd -P) || {
    echo "$me: cannot resolve ancestor of --build-dir: $raw" >&2
    exit 2
  }
  cand=$anc_phys$suffix
  refuse_primary_dir "$cand" "$raw"
  build_dir=$cand
}

cleanup() {
  if [ "$own_build_dir" = 1 ] && [ -n "$build_dir" ]; then
    rm -rf "$build_dir"
  fi
}

if [ -n "$build_dir" ]; then
  resolve_build_dir "$build_dir"
else
  tmp_parent=$(CDPATH= cd -P -- "${TMPDIR:-/tmp}" && pwd -P) || {
    echo "$me: cannot resolve temporary directory" >&2
    exit 1
  }
  build_dir=$(mktemp -d "$tmp_parent/ocannl-traced-build.XXXXXX") || {
    echo "$me: cannot create temporary build directory" >&2
    exit 1
  }
  own_build_dir=1
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap cleanup EXIT
fi

dune_files=(
  "$root/arrayjit/lib/dune"
  "$root/context/dune"
  "$root/tensor/dune"
  "$root/lib/dune"
)
for f in "${dune_files[@]}"; do
  if [ ! -r "$f" ] || [ ! -f "$f" ]; then
    echo "$me: missing or unreadable library dune file: $f" >&2
    exit 1
  fi
done

stripped=$(sed 's/;.*//' "${dune_files[@]}") || {
  echo "$me: failed to read library dune files" >&2
  exit 1
}
pipe_rc=0
vars=$(
  printf '%s\n' "$stripped" \
    | tr '\n' ' ' \
    | env LC_ALL=C grep -oE '\(env_var[[:space:]]+OCANNL_LOG_LEVEL_[A-Z0-9_]+\)' \
    | sed -E 's/^\(env_var[[:space:]]+([^)]+)\)$/\1/' \
    | env LC_ALL=C sort -u
) || pipe_rc=$?
if [ -z "$vars" ]; then
  echo "$me: No OCANNL_LOG_LEVEL_* declarations found" >&2
  exit 1
fi
if [ "$pipe_rc" != 0 ]; then
  echo "$me: gate derivation pipeline failed (exit $pipe_rc)" >&2
  exit 1
fi
if ! printf '%s\n' "$vars" | env LC_ALL=C grep -qx 'OCANNL_LOG_LEVEL_UTILS'; then
  echo "$me: OCANNL_LOG_LEVEL_UTILS missing from derived gates" >&2
  exit 1
fi

env_args=()
while IFS= read -r v; do
  [ -n "$v" ] || continue
  env_args+=("${v}=9")
done <<EOF
$vars
EOF

if [ "${#env_args[@]}" -eq 0 ]; then
  echo "$me: No OCANNL_LOG_LEVEL_* declarations found" >&2
  exit 1
fi

if ! command -v dune >/dev/null 2>&1; then
  echo "$me: dune not found on PATH" >&2
  exit 1
fi

echo "Traced build gates (${#env_args[@]}): ${env_args[*]}"
cd "$root" || exit 1
unset DUNE_BUILD_DIR
rc=0
env "${env_args[@]}" dune build --root . --build-dir "$build_dir" "$@" || rc=$?
exit "$rc"
