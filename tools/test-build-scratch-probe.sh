#!/usr/bin/env bash
# Exercise native scratch probes against a planted Dune library and executables.
# Each leg builds its own checkout so it can run alone.

set -eu
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/build-scratch-probe.py"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null || :
harness_require git python3 dune ocamlopt
harness_scratch test-build-scratch-probe
# BSD mktemp can preserve the extra separator after a trailing slash in TMPDIR.
# Use a physical spelling for diagnostics compared against the probe's Path.
TMP=$(cd "$TMP" && pwd -P)

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR DUNE_PROFILE DUNE_BUILD_DIR DUNE_ROOT
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 DUNE_JOBS=4 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

R=$TMP/repo
err=$TMP/stderr
stdout=$TMP/stdout
real_dune=$(command -v dune)

fixture() {
  R=$R-$1
  bin="$TMP/probe $1.exe"
  src="$TMP/probe $1.ml"
  mkdir -p "$R"
  cd "$R"
  printf '(lang dune 3.20)\n' >dune-project
  printf '_build/\n/ignored-bin\n' >.gitignore
  cat >dune <<'EOF'
(library (name probe_lib) (modules probe_lib))
(library (name probe_ppx) (modules probe_ppx) (kind ppx_rewriter) (libraries ppxlib))
(executable
 (name plain)
 (modules plain)
 (libraries probe_lib)
 (flags (:standard -open Probe_lib)))
(executable
 (name expanded)
 (modules expanded)
 (libraries probe_lib)
 (preprocess (pps probe_ppx)))
(executable
 (name custom_pp)
 (modules custom_pp)
 (preprocess (action (cat %{input-file}))))
(executable
 (name foreign)
 (modules foreign)
 (foreign_stubs (language c) (names probe_ffi)))
(executable (name broken) (modules broken))
(executable (name multiple) (modules multiple auxiliary))
(rule (target opaque.exe) (action (write-file %{target} "opaque")))
EOF
  cat >probe_ppx.ml <<'EOF'
open Ppxlib

let probe = Extension.V3.declare "probe_constant" Extension.Context.expression
    Ast_pattern.(pstr nil)
    (fun ~ctxt ->
      let loc = Expansion_context.Extension.extension_point_loc ctxt in
      Ast_builder.Default.eint ~loc 32)

let () = Driver.register_transformation "probe_ppx" ~rules:[Context_free.Rule.extension probe]
EOF
  printf 'let value = 10\n' >probe_lib.ml
  printf 'let () = print_int value\n' >plain.ml
  printf 'let () = ()\n' >expanded.ml
  printf 'let () = ()\n' >custom_pp.ml
  printf 'let () = ()\n' >foreign.ml
  printf '#include <caml/mlvalues.h>\nvalue probe_ffi(value u) { (void)u; return Val_int(42); }\n' >probe_ffi.c
  printf 'let = broken\n' >broken.ml
  printf 'let () = print_int Auxiliary.value\n' >multiple.ml
  printf 'let value = 13\n' >auxiliary.ml
  printf 'let () = print_int value\n' >"$src"
  git init -q
  git add -A
  git commit -qm 'Plant probe templates'
}

probe() {
  "$subject" --template "$1" --src "${2:-$src}" --out "${3:-$bin}" >"$stdout" 2>"$err"
}

works() {
  probe "$1" "${3:-$src}" "${4:-$bin}" || { cat "$err"; harness_abandon "could not build $1 probe"; }
  [ "$("${4:-$bin}")" = "$2" ] || harness_abandon "the $1 probe did not print $2"
}

refuses() {
  local template=$1 reason=$2 dest=${4:-$bin} rc=0
  probe "$template" "${3:-$src}" "$dest" || rc=$?
  if [ "$rc" != 2 ] || [ "$(wc -l <"$err")" -ne 1 ] || ! grep -qF -- "$reason" "$err"; then
    cat "$err"
    harness_abandon "expected refusal for $template ($reason), got exit $rc"
  fi
  if [ "$dest" = "$bin" ]; then
    [ ! -e "$bin" ] && [ ! -L "$bin" ] || harness_abandon "a refused probe left an output"
  fi
  report 0 "refuses $reason"
}

leg1() {
  fixture cold
  [ ! -e _build ]
  works plain.exe 10
  find _build -type f | LC_ALL=C sort >"$TMP/cold-files"
  works plain.exe 10
  find _build -type f | LC_ALL=C sort >"$TMP/warm-files"
  cmp "$TMP/cold-files" "$TMP/warm-files"
  works plain.exe 10 "$src" "$R/ignored-bin"
  grep -qF 'Set OCANNL_BACKEND' "$stdout"
  [ -z "$(git status --porcelain)" ]
  report 0 "cold and warm probes retain the flags and leave only Dune targets in the build directory"
}
harness_leg_run_errexit '1: cold and warm builds preserve flags and leave the checkout clean' leg1

leg2() {
  fixture freshness
  # Warm the template independently so the skip-build control reaches the library edit.
  dune build --root . plain.exe
  works plain.exe 10
  printf 'let value = 27\n' >probe_lib.ml
  git status --porcelain >"$TMP/before-edit-build"
  works plain.exe 27
  git status --porcelain >"$TMP/after-edit-build"
  cmp "$TMP/before-edit-build" "$TMP/after-edit-build"
  report 0 "the second probe links the edited library and preserves the caller's changes"
}
harness_leg_run_errexit '2: a library edit is visible to the next probe' leg2

leg3() {
  fixture ppx
  src="$TMP/"'próba \probe.ml'
  printf 'let () = print_int (Probe_lib.value + [%%probe_constant])\n' >"$src"
  works expanded.exe 42
  works expanded.exe 42
  cp "$bin" "$TMP/previous"
  printf 'let ok = 0\nlet wrong : int = "oops"\n' >"$src"
  rc=0
  probe expanded.exe "${src%/*}//${src##*/}" || rc=$?
  [ "$rc" != 0 ]
  if ! grep -qF "File \"$src\", line 2" "$err" || ! grep -qF 'Error:' "$err"; then
    cat "$err" >&2
    harness_abandon "the compiler diagnostic did not name the probe source on line 2"
  fi
  cmp "$bin" "$TMP/previous"
  report 0 "PPX expansion keeps original diagnostic locations and a failed compile preserves the previous program"
  printf 'external ffi : unit -> int = "missing_probe_ffi"\nlet () = print_int (ffi ())\n' >"$src"
  rc=0
  probe foreign.exe || rc=$?
  [ "$rc" != 0 ]
  grep -qF 'missing_probe_ffi' "$err"
  cmp "$bin" "$TMP/previous"
  report 0 "a failed link preserves the previous program"
  printf 'external ffi : unit -> int = "probe_ffi"\nlet () = print_int (ffi ())\n' >"$src"
  works foreign.exe 42
  [ -z "$(git status --porcelain)" ]
  report 0 "a successful link replaces the old program and can call the template's C stub"
}
harness_leg_run_errexit '3: PPX, diagnostics, safe replacement and C stubs' leg3

leg4() {
  fixture refusals
  refuses absent.exe 'cannot build template absent.exe'
  refuses broken.exe 'cannot build template broken.exe'
  refuses opaque.exe 'unsupported link action'
  refuses custom_pp.exe 'unsupported preprocessing action'
  refuses multiple.exe 'template has several modules'
  refuses @check 'checkout-relative native Dune executable'
  refuses plain.bc 'checkout-relative native Dune executable'
  refuses plain.exe 'source is missing' "$TMP/missing"
  for character in '"' $'\r' $'\n'; do
    bad_source="$TMP/bad${character}source.ml"
    cp "$src" "$bad_source"
    refuses plain.exe 'source path cannot be represented in an OCaml line directive' "$bad_source"
  done
  refuses plain.exe 'output inside the checkout must be Git-ignored' "$src" "$R/unignored"
  [ ! -e "$R/unignored" ]
  refuses plain.exe 'output is inside Dune' "$src" "$R/_build/unowned"
  [ ! -e "$R/_build/unowned" ]
  ln -s "$TMP/missing" "$TMP/symlink"
  mkfifo "$TMP/fifo"
  refuses plain.exe 'output is not a regular file' "$src" "$TMP/symlink"
  refuses plain.exe 'output is not a regular file' "$src" "$TMP/fifo"
  refuses plain.exe 'output is not a regular file' "$src" "$R"
  [ -L "$TMP/symlink" ]
  [ -p "$TMP/fifo" ]
  [ ! -e "$TMP/missing" ]
  ln "$src" "$TMP/source-alias"
  refuses plain.exe 'output would replace the probe source' "$src" "$TMP/source-alias"
  [ "$src" -ef "$TMP/source-alias" ]
  case_source="$TMP/PROBE REFUSALS.ML"
  case_checkout="$TMP/REPO-REFUSALS"
  if [ "$src" -ef "$case_source" ]; then
    refuses plain.exe 'output would replace the probe source' "$src" "$case_source"
  fi
  if [ "$R" -ef "$case_checkout" ]; then
    refuses plain.exe 'output inside the checkout must be Git-ignored' "$src" "$case_checkout/unignored"
    [ ! -e "$case_checkout/unignored" ]
  fi
  [ -z "$(git status --porcelain)" ]
}
harness_leg_run_errexit '4: bad templates, sources and destinations refuse with no output' leg4

leg5() {
  fixture discovery
  mkdir "$TMP/shim"
  cat >"$TMP/shim/dune" <<'EOF'
#!/bin/sh
set -eu
if [ "$1" = rules ]; then
  previous=
  for arg do
    if [ "$previous" = -o ]; then answer=$arg; fi
    previous=$arg
  done
  case "$previous" in
    */expanded.exe) kind=link ;;
    */*.cmx) kind=compile ;;
    */expanded.pp.ml) kind=preprocessing ;;
    *) kind=other ;;
  esac
  if [ "$kind" = "$PROBE_RULE_KIND" ]; then
    case "$PROBE_RULE_MODE" in
      absent) : >"$answer" ;;
      duplicate)
        "$PROBE_REAL_DUNE" "$@"
        cat "$answer" >"$answer.copy"
        cat "$answer.copy" >>"$answer"
        ;;
    esac
    exit 0
  fi
fi
exec "$PROBE_REAL_DUNE" "$@"
EOF
  chmod +x "$TMP/shim/dune"
  export PATH="$TMP/shim:$PATH" PROBE_REAL_DUNE="$real_dune"
  export PROBE_RULE_KIND PROBE_RULE_MODE
  for PROBE_RULE_KIND in link compile preprocessing; do
    PROBE_RULE_MODE=absent
    refuses expanded.exe "expected one $PROBE_RULE_KIND action"
    grep -qF 'found 0' "$err"
    PROBE_RULE_MODE=duplicate
    refuses expanded.exe "expected one $PROBE_RULE_KIND action"
    grep -qF 'found 2' "$err"
  done
  [ -z "$(git status --porcelain)" ]
}
harness_leg_run_errexit '5: compile, link and preprocessing actions each need one matching target' leg5

finish
