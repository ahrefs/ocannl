#!/usr/bin/env bash
# Controls for tools/switch-floors.pl, the check that names an opam switch lagging the version
# floors of a tree's dune-project (gh-ocannl-2611), and for its three callers.
#
#   tools/test-switch-floors.sh          # run every leg
#   tools/test-switch-floors.sh --keep   # keep the scratch directory
#
# The switch is a planted directory: a `bin/` with stand-ins for ocamlc and dune, and the
# `.opam-switch` files the check reads. No leg asks the host's opam anything or reads its switch.
# Leg 1: a floor above, at and below what the switch has. Leg 2: an absent package, optional or
# required. Leg 3: pins (a branch, a commit, a version tag, a version of the package's own, a
# source with a credential). Leg 4: the spellings read and the ones reported unread. Leg 5: opam's
# version order. Leg 6: which switch is read, and a package OCAMLPATH puts ahead of it. Leg 7:
# nothing to compare (no switch, no dune-project, one that does not parse), said and exit 0. Leg 8:
# `test-run.sh affected` and `prepush` refuse before anything is asked of dune. Leg 9: the merge
# build refuses before it builds, in each of its modes, for a floor raised on the BASE side only.
# Leg 10: setup-ocaml-env.sh prints the lag as a `todo`. Each caller also passes with the floor met.
# affected-reads: tools/switch-floors.pl tools/dune-sexp.pl tools/merge-build-check-linux-scripts.pl
# Usage: tools/test-switch-floors.sh [--keep] [--only REGEX]
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"
harness_require git perl
harness_scratch test-switch-floors
HERE=$(cd "$(dirname "$0")" && pwd)
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES OCAMLPATH OPAM_SWITCH_PREFIX OPAMSWITCH OPAMROOT \
  CLAUDE_ENV_FILE CLAUDE_CODE_REMOTE SHIP_PR_MERGE_BASE_SHA SHIP_PR_MERGE_HEAD_SHA
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid
export OCANNL_TOOL_FLEET_WORKER=none OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=off
# The fixtures' paths are spelled by stem and extension apart where the file of that name in this
# repository is not read, so tools/affected-tests.sh does not rerun the harness for it.
note=docs/agent-notes/build-and-test
note=$note.md#a-switch-that-lags-the-trees-version-floors

# The planted switch. Its dune records each call: a caller that refused in time leaves no record.
SW=$TMP/root/planted
mkdir -p "$SW/bin" "$SW/.opam-switch/packages" "$SW/lib" "$TMP/tree"
CALLS=$TMP/dune-calls
fakes=$SW/bin
printf '#!/bin/sh\nexit 0\n' >"$fakes/ocamlc"
printf '#!/bin/sh\necho "dune $*" >>"%s"\nexit 0\n' "$CALLS" >"$fakes/dune"
chmod +x "$fakes/ocamlc" "$fakes/dune"
switch_has() { # NAME.VERSION...: what switch-state records as installed
  { printf 'opam-version: "2.0"\ncompiler: ["ocaml.5.5.1"]\nroots: ["binding.9.9.9"]\ninstalled: [\n'
    printf '  "%s"\n' "$@"
    printf ']\npinned: ["binding.9.9.9"]\n'; } >"$SW/.opam-switch/switch-state"
}
fetched_at() { # NAME.VERSION URL: the installed package's own source
  mkdir -p "$SW/.opam-switch/packages/$1"
  printf 'opam-version: "2.0"\nextra-source "p" {\n  src: "https://example.invalid/p#7.7"\n}\nurl {\n  src: "%s"\n}\n' \
    "$2" >"$SW/.opam-switch/packages/$1/opam"
}
declare_floors() { # DIR FIELD...: a dune-project whose one package has these fields
  local dir=$1
  shift
  { printf '(lang dune 3.20)\n; (package (depopts (comment (>= 99))))\n(package\n (name ours)\n'
    printf ' (description "a ; in a string")\n'
    printf ' %s\n' "$@"
    printf ')\n'; } >"$dir/dune-project"
}
check() { # [TREE]: the check's exit in `rc`, its output in $TMP/out
  rc=0
  PATH=$SW/bin:$PATH perl "$HERE/switch-floors.pl" "${1:-$TMP/tree}" >"$TMP/stdout" 2>"$TMP/out" || rc=$?
}
mkdir -p "$TMP/bare"
bare() { # [NAME=VALUE...]: the check with no ocamlc on PATH
  rc=0
  env PATH="$TMP/bare" "$@" "$(type -P perl)" "$HERE/switch-floors.pl" "$TMP/tree" >"$TMP/stdout" 2>"$TMP/out" || rc=$?
}
has() { grep -qF -- "$1" "$TMP/out"; }
says() { # LABEL RC LINE...: that status, and exactly these lines (each after `switch-floors: `)
  local label=$1 want=$2 lines=
  shift 2
  [ $# = 0 ] || lines=$(printf 'switch-floors: %s\n' "$@")
  if [ "$rc" = "$want" ] && [ "$(cat "$TMP/out")" = "$lines" ] && [ ! -s "$TMP/stdout" ]; then
    report 0 "$label"
  else report 1 "$label" "exit $rc, wanted $want; got: $(cat "$TMP/out"); wanted: $lines"; fi
}
lag() { # NAME HAS NEEDS: the refusal's line
  printf '%s: switch planted has %s, this tree needs >= %s; update the switch first: %s' "$1" "$2" "$3" "$note"
}

leg_floor() {
  declare_floors "$TMP/tree" '(depends plain (binding (>= 0.9.0)))'
  switch_has binding.0.8.0
  check; says 'a package below its floor is named with both versions and the note' 1 "$(lag binding 0.8.0 0.9.0)"
  switch_has binding.0.9.0
  check; says 'a package at its floor passes in silence' 0
  switch_has binding.0.10.0
  check; says 'a package above its floor passes' 0
  declare_floors "$TMP/tree" '(depends (binding (>= 0.9.0)) (second (>= 2.0)))'
  switch_has binding.0.8.0 second.1.9 dune.3.19.1
  check
  says 'each package that lags has a line, dune against the lang line too' 1 \
    "$(lag binding 0.8.0 0.9.0)" "$(lag dune 3.19.1 3.20)" "$(lag second 1.9 2.0)"
}
harness_leg_run '1: a floor above, at and below what the switch has' leg_floor

leg_absent() {
  local entry
  switch_has other.1.0
  declare_floors "$TMP/tree" '(depopts (binding (>= 0.9.0)))'
  check; says 'an absent optional package is no refusal' 0
  declare_floors "$TMP/tree" '(depends (binding (>= 0.9.0)))'
  check
  says 'an absent required package is one' 1 \
    "switch planted lacks, and this tree needs: binding (>= 0.9.0); install them first: $note"
  for entry in binding '(binding :with-test)' '(binding (< 2.0))'; do
    declare_floors "$TMP/tree" "(depends $entry)" '(depopts (binding (>= 0.9.0)))'
    check
    says "required by $entry, with its floor in depopts" 1 \
      "switch planted lacks, and this tree needs: binding (>= 0.9.0); install them first: $note"
  done
  declare_floors "$TMP/tree" '(depends (binding :with-doc))' '(depopts (binding (>= 0.9.0)))'
  check; says 'a dependency that does not apply requires nothing' 0
  declare_floors "$TMP/tree" '(depends dune)'
  check; says 'a dune from outside the switch is not reported absent' 0
  switch_has binding.0.8.0
  declare_floors "$TMP/tree" '(depopts (binding (>= 0.9.0)))'
  check; says 'an optional package that is there has to meet its floor' 1 "$(lag binding 0.8.0 0.9.0)"
}
harness_leg_run '2: an absent package, optional or required' leg_absent

leg_pins() {
  local url=git+https://example.invalid/binding.git
  declare_floors "$TMP/tree" '(depopts (binding (>= 0.9.0)))'
  switch_has binding.dev
  accepted() { printf 'accepted without a version to compare: binding (>= 0.9.0) at dev from %s' "$1"; }
  for ref in main hipjit-0.3.0 5190170 0d4c26521a23f37815d00448e1b9103da26a9425; do
    fetched_at binding.dev "$url#$ref"
    check; says "a pin to $ref is accepted, and the line says so" 0 "$(accepted "$url#$ref")"
  done
  fetched_at binding.dev "$url"
  check; says 'a pin to the default branch too' 0 "$(accepted "$url")"
  fetched_at binding.dev "$url#0.8.0"
  check; says 'a pin to a version tag below the floor is a lag' 1 "$(lag binding "0.8.0 (dev from $url#0.8.0)" 0.9.0)"
  fetched_at binding.dev "$url#v0.9.0"
  check; says 'a pin to a version tag at the floor passes' 0
  fetched_at binding.dev 'git+https://user:hunter2@example.invalid/binding.git#main'
  check; says "a source's credential is not printed" 0 "$(accepted "$url#main")"
  fetched_at binding.dev "$url?token=hunter2#main"
  check; says "nor a source's query" 0 "$(accepted "$url#main")"
  switch_has binding.0.8.0
  fetched_at binding.0.8.0 "$url#main"
  check; says "the package's own version settles a pin to a branch" 1 "$(lag binding 0.8.0 0.9.0)"
}
harness_leg_run '3: pinned packages' leg_pins

leg_spellings() {
  local os
  case $(uname -s) in Darwin) os=macos ;; Linux) os=linux ;; *) os=win32 ;; esac
  switch_has binding.0.8.0
  lags() { # FIELD...: this spelling states the floor 0.9.0
    declare_floors "$TMP/tree" "$@"
    check; says "read as a floor: $*" 1 "$(lag binding 0.8.0 0.9.0)"
  }
  lags '(depends (binding (>= "0.9.0")))'
  lags '(depends (binding (and (>= 0.9.0) (< 2.0))))'
  lags '(depends (binding (and :with-test (>= 0.9.0))))'
  lags "(depends (binding (and (>= 0.9.0) (= :os $os))))"
  lags '(depends (binding (>= 0.1)))' '(depopts (binding (>= 0.9.0)))'
  lags '(depopts (binding (>= 0.9.0)))' '(conflicts (binding (< 0.9.0)))'
  lags '(conflicts (binding (< 0.9.0)))' '(depopts (binding (>= 0.9.0)))'
  quiet() { declare_floors "$TMP/tree" "$1"; check; says "no floor that applies: $1" 0; }
  quiet '(depends binding)'
  quiet '(depends (binding (< 0.5)))'
  quiet '(depends (binding (and (>= 0.9.0) (= :os plan9))))'
  quiet '(depends (binding (and (= 0.9.0) :with-dev-setup)))'
  quiet '(depends (binding (or :with-doc :with-dev-setup)))'
  quiet '(depends (ours (= :version)))'
  unread() { # ENTRY: reported, whatever the switch has
    declare_floors "$TMP/tree" "(depends $1)"
    check; says "unread: $1" 0 "unread in dune-project, so not compared: $1"
  }
  unread_conflict() { # ENTRY: reported beside a floor of 0.8.0, which the switch meets
    declare_floors "$TMP/tree" "(conflicts $1)" '(depopts (binding (>= 0.8.0)))'
    check; says "unread in conflicts: $1" 0 "unread in dune-project, so not compared: conflicts $1"
  }
  unread '(binding (= 0.9.0))'
  unread '(binding (> 0.9.0))'
  unread '(binding (>= :version))'
  unread '(binding (or (>= 0.9.0) (= 0.5)))'
  unread '(binding (and (>= 0.9.0) :unheard-of))'
  unread_conflict '(binding (and (>= 0.8) (< 0.9)))'
  unread_conflict '(binding (and (< 0.9.0) (< 0.5)))'
  unread_conflict '(binding (and (> 0.8) (>= 0.9)))'
  unread_conflict '(binding (< 0.9.0))'
  unread_conflict '(binding (<= 0.8.0))'
  unread_conflict '(binding (and (< 0.8.0) :with-test))'
  unread_conflict '(other (< 0.8.0))'
  unread_conflict binding
}
harness_leg_run '4: the spellings read, and the unread ones' leg_spellings

leg_order() {
  local pair
  declare_order() { declare_floors "$TMP/tree" "(depends (binding (>= $2)))"; switch_has "binding.$1"; check; }
  for pair in '0.9 0.10' '0.9.0~rc1 0.9.0' 'v0.16.4 v0.17.0' '3.9.9 20230830' '1.0 1.0.1' '1.0 1.0a'; do
    declare_order $pair
    says "$pair: below" 1 "$(lag binding $pair)"
    declare_order ${pair#* } ${pair% *}
    says "$pair: the other way round, met" 0
  done
  declare_order 1.09 1.9
  says '1.09 and 1.9 are equal' 0
}
harness_leg_run "5: opam's version order" leg_order

leg_which() {
  declare_floors "$TMP/tree" '(depends (binding (>= 0.9.0)))'
  switch_has binding.0.8.0
  mkdir -p "$TMP/prefix/lib/binding"
  bare OPAM_SWITCH_PREFIX="$SW"
  says 'OPAM_SWITCH_PREFIX names the switch where PATH has no ocamlc of one' 1 "$(lag binding 0.8.0 0.9.0)"
  : >"$TMP/prefix/lib/binding/META"
  export OCAMLPATH=$TMP/prefix/lib
  check
  says 'a package in a scratch prefix is what dune links, so the switch is no lag' 0 \
    "accepted without a version to compare: binding (>= 0.9.0) from OCAMLPATH $TMP/prefix/lib"
  OCAMLPATH=$SW/lib:$TMP/prefix/lib
  check; says "a prefix behind the switch's own lib is not" 1 "$(lag binding 0.8.0 0.9.0)"
  OCAMLPATH=$TMP/elsewhere/lib
  check; says 'nor a prefix without the package' 1 "$(lag binding 0.8.0 0.9.0)"
  unset OCAMLPATH
}
harness_leg_run '6: which switch, and OCAMLPATH ahead of it' leg_which

leg_nothing() {
  declare_floors "$TMP/tree" '(depends (binding (>= 0.9.0)))'
  bare
  says 'no switch: said, no refusal' 0 \
    'no opam switch with a readable switch-state is active, so no version floor was compared'
  mkdir -p "$TMP/none" "$TMP/broken"
  check "$TMP/none"
  says 'no dune-project: said, no refusal' 0 "cannot read $TMP/none/dune-project, so no version floor was compared"
  printf '(package (depends (binding (>= 0.9.0)))\n' >"$TMP/broken/dune-project"
  check "$TMP/broken"
  if [ "$rc" = 0 ] && has 'no version floor was compared: unbalanced'; then
    report 0 'a dune-project that does not parse: said, no refusal'
  else report 1 'a dune-project that does not parse: said, no refusal' "exit $rc; $(cat "$TMP/out")"; fi
  rc=0
  perl "$HERE/switch-floors.pl" >"$TMP/stdout" 2>"$TMP/out" || rc=$?
  if [ "$rc" = 2 ] && has 'usage:'; then report 0 'no TREE is a usage error'
  else report 1 'no TREE is a usage error' "exit $rc; $(cat "$TMP/out")"; fi
}
harness_leg_run '7: nothing to compare' leg_nothing

# stage DIR SCRIPT...: the scripts, with the check, in DIR/tools
stage() {
  local dir=$1 f
  shift
  mkdir -p "$dir/tools" "$dir/scripts"
  for f in switch-floors.pl dune-sexp.pl "$@"; do cp "$HERE/$f" "$dir/tools/" || return 1; done
}
refused_first() { # LABEL STATUS: the lag is named once, with that status and no dune call
  if [ "$rc" = "$2" ] && [ "$(grep -cF -- "$(lag binding 0.8.0 0.9.0)" "$TMP/out")" = 1 ] && [ ! -s "$CALLS" ]; then
    report 0 "$1"
  else report 1 "$1" "exit $rc, wanted $2; dune: $(cat "$CALLS"); $(cat "$TMP/out")"; fi
}

leg_test_run() {
  local R=$TMP/runner f
  stage "$R" test-run.sh || { harness_abandon 'could not stage the runner'; return; }
  # What the runner sources, by its own column-zero guards.
  while IFS= read -r f; do
    mkdir -p "$R/$(dirname "$f")" && cp "$HERE/../$f" "$R/$f" || { harness_abandon "could not stage $f"; return; }
  done < <(sed -n 's/^\[ -r \([A-Za-z0-9_./-]*\) \] || die .*/\1/p' "$HERE/test-run.sh")
  # Git Bash always sources this one (select_dune); the planted switch is on PATH already.
  f=opam-env
  echo : >"$R/tools/$f.sh"
  # The query the runner would exec: it needs dune, and asks it.
  cat >"$R/tools/affected-tests.sh" <<'FAKE'
[ "${OCANNL_TOOL_AFFECTED_NEEDS_DUNE:-0}" = 0 ] || exit 0
dune describe
echo 'affected: verdict=ok' >&2
FAKE
  git -C "$R" init -q && git -C "$R" add -A && git -C "$R" commit -q -m init
  ask() {
    rc=0
    : >"$CALLS"
    PATH=$SW/bin:$PATH OCANNL_TOOL_TEST_RUNS=$TMP/test-runs "$BASH" "$R/tools/test-run.sh" "$@" >"$TMP/out" 2>&1 </dev/null || rc=$?
  }
  declare_floors "$R" '(depopts (binding (>= 0.9.0)))'
  switch_has binding.0.8.0
  ask affected --since HEAD
  refused_first 'affected refuses a lagging switch before it asks dune' 2
  ask prepush --since HEAD --list
  refused_first 'prepush refuses it the same way' 2
  switch_has binding.0.9.0
  ask affected --since HEAD
  if [ "$rc" = 0 ] && grep -qx 'dune describe' "$CALLS"; then report 0 'affected asks dune once the floor is met'
  else report 1 'affected asks dune once the floor is met' "exit $rc; $(cat "$TMP/out")"; fi
}
harness_leg_run '8: test-run.sh affected and prepush' leg_test_run

leg_merge_build() {
  local R=$TMP/merge f mode want
  stage "$R" merge-build-check.sh merge-build-check-linux-scripts.pl opam-env.sh ||
    { harness_abandon 'could not stage the merge build'; return; }
  # What the check has to come before leaves a record, as dune does. The harness selection reads
  # scripts' text and runs nothing, so it may come first.
  for f in fmt-check test-run test-harnesses; do
    printf '#!/bin/sh\necho "%s $*" >>"%s"\nexit 9\n' "$f" "$CALLS" >"$R/tools/$f.sh"
    [ "$f" != test-harnesses ] || printf '#!/bin/sh\nexit 0\n' >"$R/tools/$f.sh"
    chmod +x "$R/tools/$f.sh"
  done
  declare_floors "$R" '(depopts (binding (>= 0.8.0)))'
  git -C "$R" init -q && git -C "$R" checkout -q -b base && git -C "$R" add -A &&
    git -C "$R" commit -q -m init && git -C "$R" branch side
  declare_floors "$R" '(depopts (binding (>= 0.9.0)))'
  git -C "$R" commit -q -am 'the base raises the floor'
  git -C "$R" checkout -q side && echo prose >"$R/notes.txt" && git -C "$R" add -A && git -C "$R" commit -q -m side
  build() {
    rc=0
    : >"$CALLS"
    (cd "$R" && PATH=$SW/bin:$PATH "$BASH" tools/merge-build-check.sh "$@") >"$TMP/out" 2>&1 </dev/null || rc=$?
  }
  switch_has binding.0.8.0
  check "$R"; says "the head's own floor is met" 0
  build --plan --base base
  refused_first 'a branch plan reads the floor the base raised' 1
  git -C "$R" checkout -q base && git -C "$R" merge -q --no-ff --no-edit side >/dev/null ||
    { harness_abandon 'the fixture did not merge'; return; }
  for mode in --plan-merge --compile-only ''; do
    build $mode
    refused_first "the merged tree is refused before anything is built: ${mode:-the full build}" 1
  done
  switch_has binding.0.9.0
  for mode in --plan-merge --compile-only ''; do
    case $mode in --compile-only) want=dune ;; '') want=fmt-check ;; *) want=test-run ;; esac
    build $mode
    if ! has 'switch-floors:' && grep -q "^$want" "$CALLS"; then report 0 "and goes on once the floor is met: ${mode:-the full build}"
    else report 1 "and goes on once the floor is met: ${mode:-the full build}" "exit $rc; $(cat "$CALLS" "$TMP/out")"; fi
  done
}
harness_leg_run '9: the merge build judges the merged tree' leg_merge_build

leg_setup() {
  local R=$TMP/setup
  stage "$R" && cp "$HERE/../scripts/setup-ocaml-env.sh" "$HERE/../scripts/process-group.sh" "$R/scripts/" ||
    { harness_abandon 'could not stage the setup script'; return; }
  printf 'version = 0.29.0\n' >"$R/.ocamlformat"
  git -C "$R" init -q
  mkdir -p "$TMP/opambin"
  # An opam that knows the queries setup makes; `exec --` runs perl inside the planted switch.
  cat >"$TMP/opambin/opam" <<FAKE
#!/bin/sh
case "\$*" in
  --version) echo 2.5.0 ;;
  'var root') echo '$TMP/root' ;;
  'exec -- ocamlopt -version') echo 5.5.1 ;;
  'pin list --short') printf 'printbox-text\npcre\ndataprep\n' ;;
  'list --installed --short') printf '%s\n' base ppxlib ppx_minidebug dataprep ocamlformat ocaml-lsp-server odoc ;;
  'exec -- ocamlformat --version') echo 0.29.0 ;;
  'exec -- dune --version') echo 3.24.2 ;;
  'exec -- perl '*) shift 2; PATH='$SW/bin':"\$PATH" exec "\$@" ;;
  *) echo "unexpected opam call: \$*" >&2; exit 64 ;;
esac
FAKE
  chmod +x "$TMP/opambin/opam"
  setup() {
    rc=0
    : >"$CALLS"
    (cd "$R" && PATH=$TMP/opambin:$PATH "$BASH" scripts/setup-ocaml-env.sh) >"$TMP/out" 2>&1 </dev/null || rc=$?
  }
  declare_floors "$R" '(depopts (binding (>= 0.9.0)))'
  switch_has binding.0.8.0
  setup
  refused_first 'setup names the lag and builds nothing' 0
  if has "  todo  switch-floors: $(lag binding 0.8.0 0.9.0)" && has '=== incomplete'; then
    report 0 'setup is incomplete with a lagging switch'
  else report 1 'setup is incomplete with a lagging switch' "$(cat "$TMP/out")"; fi
  switch_has binding.0.9.0
  setup
  if [ "$rc" = 0 ] && has '=== ready ===' && ! has 'switch-floors:'; then report 0 'setup is ready once the floor is met'
  else report 1 'setup is ready once the floor is met' "exit $rc; $(cat "$TMP/out")"; fi
  fetched_at binding.dev 'git+https://example.invalid/binding.git#main'
  switch_has binding.dev
  setup
  if has '  note  switch-floors: accepted without a version' && has '=== ready ==='; then
    report 0 'setup notes a pin it could not compare and stays ready'
  else report 1 'setup notes a pin it could not compare and stays ready' "$(cat "$TMP/out")"; fi
}
harness_leg_run '10: setup-ocaml-env.sh' leg_setup

finish
