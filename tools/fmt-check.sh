#!/usr/bin/env bash

# Run the formatter gate while also rejecting the invalid-odoc warnings that
# ocamlformat reports without changing its successful exit status, and checking
# arrayjit/lib, context and public test/support odoc cross-references (gh-ocannl-2703, gh-ocannl-3020).
#
# The default command passes `--force`: ocamlformat's warning is printed only
# when its action RUNS, and after a `dune fmt` every already-formatted file's
# action is up to date, so a plain `dune build @fmt` replays nothing and passes
# a tree that CI's fresh checkout rejects (gh-ocannl-1155). The last line of
# output is always a `fmt-check:` verdict naming the exit status, so a reader
# who piped the output through `tail` still sees whether it passed.
#
# After `@fmt` passes, the default command checks the odoc cross-references
# in the scope below. It requires `odoc` in the opam switch
# (refusing with exit 2 when absent, never silently skipping), builds
# `dune build -p arrayjit,neural_nets_lib @doc`, and runs `odoc errors` on each checked library
# over both its compile-time `.odoc` files and its linked
# `${DUNE_BUILD_DIR:-_build}/default/_doc/_odocls/<package>/<lib>.odocl` file
# (`context` is unwrapped: one such file per module) (so a warm cached build still reads every warning without `--force`).
#
# Odoc check boundary (fail-closed):
# - Checked scope: all libraries built under
#   `${DUNE_BUILD_DIR:-_build}/default/arrayjit/lib/` in the current switch
#   and `context/`, plus libraries declared by literal
#   `(public_name arrayjit.<name>)` or `(public_name neural_nets_lib.<name>)`
#   lines in `test/support/dune`, where the suffix is the Dune library name.
#   Private support libraries, other source directories, and optional backend
#   libraries disabled in the switch are outside this scope. Missing support
#   artifacts are refused even when the whole library build directory is absent.
# - Ignored (closed allowlist):
#   1. Non-reference structural notices matching
#      `^Hidden (fields|constructors) in type '` (e.g. private modules exposed
#      through a public type definition).
#   2. Unresolved-root diagnostics matching
#      `^Failed to resolve reference unresolvedroot(<Root>)(?:\.[^ ]*)? Couldn't find "<Missing>"$`
#      ONLY when `<Root> == <Missing>` and `<Root>` is a stdlib module (derived
#      from `ocamlc -where`: `Stdlib`, `stdlib__*.cmi`, and top-level `.cmi` in
#      `unix`, `str`, `threads`, `dynlink`, `runtime_events`) or an external
#      library module declared as an external dependency of an `arrayjit/lib`
#      or `context` library (`dune describe external-lib-deps -p
#      arrayjit,neural_nets_lib`, resolved in the
#      switch's lib dir excluding workspace `*.opam` packages).
# - Refused (exit 1): every other diagnostic from `odoc errors` -- including
#   unresolved intra-package or cross-package repository references (`{!X.y}`,
#   `{!Ir.Missing}`, `{!Train.*}`), ambiguous references (`Reference to '...' is
#   ambiguous`), malformed reference qualifiers (`Expected '...'`), and any
#   unrecognized diagnostic line.
# - Opt-out: `OCANNL_TOOL_FMT_CHECK_ODOC=0` skips this step and says so (for
#   CI's `fmt` job, whose switch holds no project dependencies or `odoc`).
#   `OCANNL_TOOL_FMT_CHECK_SCANS=0` (used by `tools/merge-build-check.sh`) does
#   NOT skip the odoc check.
#
# The default command then builds the repository scans, `@test/operations/scans`
# (gh-ocannl-1321): this script is the documented last step before every push,
# so the scans run on every push without an edit first having to match a
# description of their reach -- a description that kept trailing it. They take
# seconds on a warm build, and the time is printed. Run from the repository
# root. OCANNL_TOOL_FMT_CHECK_SCANS=0 skips them, and says so: CI's `fmt` job,
# whose switch holds no project dependency (the build matrix runs the scans), or
# a formatting-only check. A command given as arguments runs alone, neither the
# odoc check nor the scans built: that is the harness's form, and a caller's own
# formatter. The script takes no options: an argument starting with `-` is
# refused with the usage, never run as the command (`fmt-check.sh -j 4` used to
# exit 127).
#
# On a fleet box the default command takes one of the box's run-time
# correctness slots for all builds, as tools/test-run.sh does (gh-ocannl-1519,
# gh-ocannl-1004; take_fleet_slot below), so the documented last step before a
# push never builds while a measurement holds the box.

set -uo pipefail

# Set only by this script, for the copy of itself it runs inside the fleet slot
# (take_fleet_slot): the file that says it started and, once it has one, its
# verdict's status.
slot_record=${OCANNL_TOOL_FMT_CHECK_IN_SLOT-}
unset OCANNL_TOOL_FMT_CHECK_IN_SLOT
[ -z "$slot_record" ] || : >"$slot_record" || exit 2

# Credentials never reach dune, which records every spawned process's environment in the
# worktree's `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies, to
# this script's environment and -- for the default command -- again inside the one `opam exec`
# builds, whose switch updates could set one.
credential_env=$(dirname "$0")/credential-env.sh
[ -r "$credential_env" ] || { echo "fmt-check: FAILED (exit 2): cannot read $credential_env"; exit 2; }
# shellcheck source=credential-env.sh
. "$credential_env"
eval "$(credential_env_scrub_text)" || {
  echo "fmt-check: FAILED (exit 2): cannot remove credential variables:$credential_env_left"
  exit 2
}

verdict() { # STATUS [REASON]
  [ -z "$slot_record" ] || echo "$1" >"$slot_record"
  if [ "$1" -eq 0 ]; then
    echo "fmt-check: PASSED${2:+ ($2)}"
  else
    echo "fmt-check: FAILED (exit $1)${2:+: $2}"
  fi
  exit "$1"
}

# Builds a command line running "$@" inside the switch, with the credentials
# removed again after `opam exec` applied the switch's environment.
in_switch() {
  scrubbed_command=(opam exec -- sh -c "{ $(credential_env_scrub_text); } || exit 2; exec \"\$@\"" \
    fmt-check "$@")
}

usage() {
  cat <<'EOF'
usage: tools/fmt-check.sh                     dune build @fmt --force, arrayjit odoc check, then the repository scans
       tools/fmt-check.sh <command> [<arg>...]  <command> as the formatter, alone
Run from the repository root. There are no options;
OCANNL_TOOL_FMT_CHECK_ODOC=0 skips the arrayjit odoc check;
OCANNL_TOOL_FMT_CHECK_SCANS=0 skips the repository scans.
EOF
}

# Build arrayjit's documentation and reject unresolved/ambiguous/malformed odoc
# references in the checked libraries, ignoring only the closed
# allowlist documented in this script's header.
check_arrayjit_odoc() {
  local odoc_started odoc_build_status odoc_errors_status ocaml_where opam_lib
  local d base lib odocl ext_pkgs pkg pkg_dir ws_pkgs opam_file build_dir
  local obj_dirs unit_odocs odoc_files support_libs package linked unit f
  local core_odoc_found=no

  in_switch sh -c 'command -v odoc >/dev/null 2>&1'
  if ! "${scrubbed_command[@]}"; then
    verdict 2 "odoc is not installed in the opam switch (install odoc or set OCANNL_TOOL_FMT_CHECK_ODOC=0 to skip)"
  fi

  build_dir=${DUNE_BUILD_DIR:-_build}
  while [ "$build_dir" != / ] && [ "${build_dir%/}" != "$build_dir" ]; do
    build_dir=${build_dir%/}
  done

  echo "fmt-check: checking odoc references in arrayjit/lib, context and public libraries under test/support (dune build -p arrayjit,neural_nets_lib @doc)"
  odoc_started=$SECONDS
  in_switch dune build -p arrayjit,neural_nets_lib @doc
  "${scrubbed_command[@]}"
  odoc_build_status=$?
  if [ "$odoc_build_status" -ne 0 ]; then
    verdict "$odoc_build_status" "building the documentation failed (dune build -p arrayjit,neural_nets_lib @doc)"
  fi

  shopt -s nullglob
  obj_dirs=("$build_dir"/default/arrayjit/lib/.*.objs)
  shopt -u nullglob
  if [ "${#obj_dirs[@]}" -eq 0 ]; then
    verdict 2 "no built library artifacts found under $build_dir/default/arrayjit/lib/.*.objs"
  fi
  obj_dirs+=("$build_dir/default/context/.context.objs")
  support_libs=
  if [ -f test/support/dune ]; then
    if ! support_libs=$(awk '
      /^[[:space:]]*\(public_name[[:space:]]+(arrayjit|neural_nets_lib)\.[A-Za-z0-9_]+\)/ {
        sub(/^[[:space:]]*\(public_name[[:space:]]+/, "")
        sub(/\).*/, "")
        print
      }
    ' test/support/dune); then
      verdict 2 "could not read public library names from test/support/dune"
    fi
    for lib in $support_libs; do
      obj_dirs+=("$build_dir/default/test/support/.${lib#*.}.objs")
    done
  fi

  odoc_files=()
  : >"$work_dir/internal-roots.txt"
  for d in "${obj_dirs[@]}"; do
    base=$(basename "$d")
    lib=${base#.}
    lib=${lib%.objs}
    shopt -s nullglob
    unit_odocs=("$d"/byte/*.odoc)
    shopt -u nullglob
    if [ "${#unit_odocs[@]}" -eq 0 ]; then
      case ${d%/*} in
        "$build_dir/default/test/support" | "$build_dir/default/context")
          verdict 2 "no .odoc artifacts found under $d/byte for public library '$lib'" ;;
      esac
      continue
    fi
    if [ "${d%/*}" = "$build_dir/default/arrayjit/lib" ]; then
      core_odoc_found=yes
    fi
    odoc_files+=("${unit_odocs[@]}")
    package=arrayjit
    linked=("$lib")
    if [ "${d%/*}" = "$build_dir/default/context" ]; then
      package=neural_nets_lib
      linked=()
      for f in "${unit_odocs[@]}"; do
        linked+=("$(basename "$f" .odoc)")
      done
    else
      case " ${support_libs//$'\n'/ } " in
        *" neural_nets_lib.$lib "*) package=neural_nets_lib ;;
      esac
    fi
    for unit in "${linked[@]}"; do
      odocl="$build_dir/default/_doc/_odocls/$package/${unit}.odocl"
      if [ ! -f "$odocl" ]; then
        verdict 2 "missing linked odoc artifact $odocl for library '$lib' under ${d%/*}"
      fi
      odoc_files+=("$odocl")
    done
    printf '%s\n' "$lib" >>"$work_dir/internal-roots.txt"
    for f in "${unit_odocs[@]}"; do
      basename "$f" .odoc >>"$work_dir/internal-roots.txt"
    done
  done
  if [ "$core_odoc_found" = no ]; then
    verdict 2 "no .odoc artifacts found under $build_dir/default/arrayjit/lib/.*.objs/byte"
  fi

  in_switch ocamlc -where
  if ! ocaml_where=$("${scrubbed_command[@]}"); then
    verdict 2 "could not resolve ocamlc -where for stdlib odoc allowlist"
  fi
  [ -d "$ocaml_where" ] || verdict 2 "ocamlc -where directory does not exist: $ocaml_where"

  opam_lib=$(opam var lib 2>/dev/null || true)
  if [ -z "$opam_lib" ] || [ ! -d "$opam_lib" ]; then
    opam_lib=$(dirname "$ocaml_where")
  fi

  # Collect stdlib and declared external-library module roots, excluding
  # workspace packages and the checked libraries' own units.
  : >"$work_dir/ext-raw.txt"
  if [ -f "$ocaml_where/stdlib.cmi" ]; then
    printf 'Stdlib\n' >>"$work_dir/ext-raw.txt"
  fi
  shopt -s nullglob
  for f in "$ocaml_where"/stdlib__*.cmi; do
    base=$(basename "$f" .cmi)
    printf '%s\n' "${base#stdlib__}" >>"$work_dir/ext-raw.txt"
  done
  for sub in unix str threads dynlink runtime_events; do
    if [ -d "$ocaml_where/$sub" ]; then
      for f in "$ocaml_where/$sub"/*.cmi; do
        base=$(basename "$f" .cmi)
        case $base in
          *__*) ;;
          *) printf '%s\n' "$base" >>"$work_dir/ext-raw.txt" ;;
        esac
      done
    fi
  done
  ws_pkgs=" "
  for opam_file in ./*.opam; do
    ws_pkgs="${ws_pkgs}$(basename "$opam_file" .opam) "
  done
  shopt -u nullglob

  in_switch dune describe external-lib-deps -p arrayjit,neural_nets_lib
  if ! "${scrubbed_command[@]}" >"$work_dir/ext-deps.sexp" 2>"$work_dir/ext-deps.err"; then
    cat "$work_dir/ext-deps.err" >&2
    verdict 2 "could not read external library dependencies (dune describe external-lib-deps -p arrayjit,neural_nets_lib)"
  fi
  if ! ext_pkgs=$(awk '
    /^[[:space:]]*\(+library[[:space:]]*$/ { in_lib = 1; is_target = 0; in_ext = 0; next }
    /^[[:space:]]*\(+(executables|tests)[[:space:]]*$/ { in_lib = 0; is_target = 0; in_ext = 0; next }
    in_lib && /\(source_dir (arrayjit\/lib|context)\)/ { is_target = 1; next }
    in_lib && is_target && /\(internal_deps/ { in_ext = 0; next }
    in_lib && is_target && /\(external_deps/ { in_ext = 1 }
    in_lib && is_target && in_ext {
      line = $0
      while (match(line, /\([A-Za-z0-9_.-]+ (required|optional)\)/)) {
        tok = substr(line, RSTART + 1, RLENGTH - 2)
        sub(/ .*/, "", tok)
        sub(/\..*/, "", tok)
        if (!seen[tok]++) print tok
        line = substr(line, RSTART + RLENGTH)
      }
      if ($0 ~ /\)\)[[:space:]]*$/ || $0 ~ /\(external_deps \(\)\)/) in_ext = 0
    }
  ' "$work_dir/ext-deps.sexp"); then
    verdict 2 "could not parse external library dependencies"
  fi

  for pkg in $ext_pkgs; do
    case $ws_pkgs in
      *" $pkg "*) continue ;;
    esac
    pkg_dir="$opam_lib/$pkg"
    if [ -d "$pkg_dir" ]; then
      find "$pkg_dir" -name '*.cmi' -print 2>/dev/null | awk '
        {
          sub(/^.*\//, "")
          sub(/\.cmi$/, "")
          if (index($0, "__") == 0 && length($0) > 0) print
        }
      ' >>"$work_dir/ext-raw.txt"
    fi
  done

  if ! awk -v internal_file="$work_dir/internal-roots.txt" '
    FILENAME == internal_file {
      sub(/__.*$/, "")
      if (length($0) > 0) {
        cap = toupper(substr($0, 1, 1)) substr($0, 2)
        internal[cap] = 1
      }
      next
    }
    length($0) > 0 {
      cap = toupper(substr($0, 1, 1)) substr($0, 2)
      if (!(cap in internal) && !seen[cap]++) print cap
    }
  ' "$work_dir/internal-roots.txt" "$work_dir/ext-raw.txt" >"$work_dir/ext-roots.txt"; then
    verdict 2 "could not build stdlib/external odoc allowlist"
  fi

  : >"$work_dir/odoc-raw.log"
  in_switch sh -c '
    out=$1
    shift
    rc=0
    for f in "$@"; do
      odoc errors "$f" >>"$out" 2>&1 || rc=$?
    done
    exit "$rc"
  ' fmt-check-odoc "$work_dir/odoc-raw.log" "${odoc_files[@]}"
  "${scrubbed_command[@]}"
  odoc_errors_status=$?
  if [ "$odoc_errors_status" -ne 0 ]; then
    cat "$work_dir/odoc-raw.log"
    verdict "$odoc_errors_status" "odoc errors failed"
  fi

  if ! awk -v ext_file="$work_dir/ext-roots.txt" '
    FILENAME == ext_file {
      ext[$0] = 1
      next
    }
    function is_allowed_diag(line,    rest, rp, root, tail, q1, missing) {
      if (line ~ /^Hidden (fields|constructors) in type /) return 1
      if (substr(line, 1, 43) != "Failed to resolve reference unresolvedroot(") return 0
      rest = substr(line, 44)
      rp = index(rest, ")")
      if (rp <= 1) return 0
      root = substr(rest, 1, rp - 1)
      if (root !~ /^[A-Z][A-Za-z0-9_\047]*$/) return 0
      tail = substr(rest, rp + 1)
      if (tail !~ /^(\.[^ ]*)? Couldn\047t find "[^"]+"$/) return 0
      q1 = index(tail, "Couldn\047t find \"")
      if (q1 == 0) return 0
      missing = substr(tail, q1 + 15)
      if (substr(missing, length(missing), 1) != "\"") return 0
      missing = substr(missing, 1, length(missing) - 1)
      return (root == missing && (root in ext))
    }
    function flush_rec(    k, keep, diag_key, i) {
      if (!have_rec) return
      if (diag_n == 0) {
        keep = 1
      } else {
        keep = 0
        for (i = 1; i <= diag_n; i++) {
          if (!is_allowed_diag(diags[i])) {
            keep = 1
            break
          }
        }
      }
      if (keep) {
        diag_key = header
        for (i = 1; i <= diag_n; i++) diag_key = diag_key "\n" diags[i]
        if (!emitted[diag_key]++) {
          print header
          for (i = 1; i <= body_n; i++) print body[i]
        }
      }
      have_rec = 0
      body_n = 0
      diag_n = 0
    }
    /^File "/ {
      flush_rec()
      have_rec = 1
      header = $0
      body_n = 0
      diag_n = 0
      next
    }
    !have_rec {
      if ($0 ~ /[^[:space:]]/) print $0
      next
    }
    {
      body[++body_n] = $0
      if ($0 !~ /^While resolving / && $0 ~ /[^[:space:]]/) {
        diags[++diag_n] = $0
      }
    }
    END {
      flush_rec()
    }
  ' "$work_dir/ext-roots.txt" "$work_dir/odoc-raw.log" >"$work_dir/odoc-bad.log"; then
    verdict 2 "odoc diagnostic classifier failed"
  fi

  echo "fmt-check: the arrayjit odoc check took $((SECONDS - odoc_started)) s"
  if [ -s "$work_dir/odoc-bad.log" ]; then
    cat "$work_dir/odoc-bad.log"
    verdict 1 "unresolved or ambiguous odoc references in arrayjit/lib, context or public libraries under test/support"
  fi
}

# The fleet's run-time correctness slot, taken as tools/test-run.sh takes it
# (plan_slot there, gh-ocannl-1004): this script again, under
# tools/fleet-worker-candidates.sh's fleet_slot_rerun -- the helper it shares
# with tools/test-harnesses.sh, through the probe every slot-taker shares
# (gh-ocannl-1576, gh-ocannl-1841), which says what each outcome prints and
# exits. `--cpu` because neither build holds a device: `@test/operations/scans`
# is on `Slot_kind.config_free_aliases` (test/support/slot_kind.ml), whose
# closure the `slot_kind_live` scan keeps free of any backend, so
# `tools/test-run.sh plan build @test/operations/scans` resolves "no backend";
# `@fmt` links nothing. One slot covers both builds; the copy under it reports
# through $slot_record, so a slot that never ran it is told apart from a check
# that failed: exit 75, `fmt-check: FAILED (exit 75): SLOT REFUSED`, nothing
# ran. No probe answer runs the builds directly, silently.
take_fleet_slot() {
  local candidates self
  candidates=$(dirname "$0")/fleet-worker-candidates.sh
  [ -r "$candidates" ] || verdict 2 "cannot read $candidates"
  # shellcheck source=fleet-worker-candidates.sh
  . "$candidates"
  slot_dir=$(mktemp -d "${TMPDIR:-/tmp}/ocannl-fmt-check-slot.XXXXXX") || verdict 2 "cannot make a scratch directory"
  trap 'rm -rf "$slot_dir"' EXIT
  # CDPATH cleared: a `cd` it resolves prints the directory, which would join the path.
  self=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/$(basename -- "$0") || verdict 2 "cannot resolve $0"
  fleet_slot_rerun OCANNL_TOOL_FMT_CHECK_IN_SLOT "$slot_dir" fmt-check "the check" -- "${BASH:-bash}" "$self"
  rm -rf "$slot_dir"
  trap - EXIT
}

case ${1-} in
  -*)
    usage
    verdict 2 "'$1' is not an option: fmt-check.sh takes none"
    ;;
esac

scans=
odoc_check=
if [ "$#" -eq 0 ]; then
  case ${OCANNL_TOOL_FMT_CHECK_SCANS-1} in
    1) scans=yes ;;
    0) scans=skipped ;;
    *) verdict 2 "OCANNL_TOOL_FMT_CHECK_SCANS is 0 (skip the scans) or 1 (the default), not '${OCANNL_TOOL_FMT_CHECK_SCANS}'" ;;
  esac
  case ${OCANNL_TOOL_FMT_CHECK_ODOC-1} in
    1) odoc_check=yes ;;
    0) odoc_check=skipped ;;
    *) verdict 2 "OCANNL_TOOL_FMT_CHECK_ODOC is 0 (skip the arrayjit odoc check) or 1 (the default), not '${OCANNL_TOOL_FMT_CHECK_ODOC}'" ;;
  esac
  [ -n "$slot_record" ] || take_fleet_slot
  in_switch dune build @fmt --force
  set -- "${scrubbed_command[@]}"
fi

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/ocannl-fmt-check.XXXXXX") || verdict 2 "cannot make a scratch directory"
trap 'rm -rf "$work_dir"' EXIT
fmt_log="$work_dir/fmt.log"

"$@" >"$fmt_log" 2>&1
fmt_status=$?
if ! cat "$fmt_log"; then
  verdict 2 "could not replay formatter output"
fi

# A real formatter failure owns the verdict, including statuses other than 1.
if [ "$fmt_status" -ne 0 ]; then
  verdict "$fmt_status" "the formatter command failed"
fi

if grep -Fq "Warning: Invalid documentation comment:" "$fmt_log"; then
  verdict 1 "invalid documentation comments are forbidden"
fi

if [ "$odoc_check" = yes ]; then
  check_arrayjit_odoc
fi

case "$odoc_check:$scans" in
  skipped:skipped)
    verdict 0 "arrayjit odoc check skipped: OCANNL_TOOL_FMT_CHECK_ODOC=0; repository scans skipped: OCANNL_TOOL_FMT_CHECK_SCANS=0"
    ;;
  yes:skipped)
    verdict 0 "repository scans skipped: OCANNL_TOOL_FMT_CHECK_SCANS=0"
    ;;
  skipped:yes | yes:yes) ;;
  *) verdict 0 ;;
esac

# Unpiped, so dune's own diff and promotion hints reach the reader as they are.
echo "fmt-check: building the repository scans (@test/operations/scans)"
scans_started=$SECONDS
in_switch dune build @test/operations/scans
"${scrubbed_command[@]}"
scans_status=$?
echo "fmt-check: the repository scans took $((SECONDS - scans_started)) s"
if [ "$scans_status" -ne 0 ]; then
  verdict "$scans_status" "the repository scans failed (dune build @test/operations/scans)"
fi

if [ "$odoc_check" = skipped ]; then
  verdict 0 "arrayjit odoc check skipped: OCANNL_TOOL_FMT_CHECK_ODOC=0"
fi

verdict 0
