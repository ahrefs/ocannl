#!/usr/bin/env bash
# Controls for tools/switch-floors.pl, the check that names an opam switch lagging the version
# floors of a tree's dune-project (gh-ocannl-2611) or the pins of its opam templates
# (gh-ocannl-3208), and for its three callers.
#
#   tools/test-switch-floors.sh          # run every leg
#   tools/test-switch-floors.sh --keep   # keep the scratch directory
#
# The switch is a planted directory: a `bin/` with stand-ins for ocamlc and dune, and the
# `.opam-switch` files the check reads, a planted git clone of a package's source among them. No
# leg asks the host's opam anything or reads its switch.
# Leg 1: a floor above, at and below what the switch has. Leg 2: an absent package, optional or
# required. Leg 3: pins (a branch, a commit, a version tag, a version of the package's own, a
# source with a credential). Leg 4: the spellings read and the ones reported unread. Leg 5: opam's
# version order. Leg 6: which switch is read, and a package OCAMLPATH puts ahead of it. Leg 7:
# nothing to compare (no switch, no dune-project, one that does not parse), said and exit 0. Leg 8:
# `test-run.sh affected` and `prepush` refuse before anything is asked of dune. Leg 9: the merge
# build refuses before it builds, in each of its modes, for a floor raised on the BASE side only.
# Leg 10: setup-ocaml-env.sh prints the lag as a `todo`, that of a pin too. Each caller also passes with the floor met.
# Leg 11: a pin to a commit against what the installed package was built from. Leg 12: a pin to a
# version tag. Leg 13: the version the installed source states against the floor. Leg 14: the forms
# of pin read, and what is reported unread.
# affected-reads: tools/switch-floors.pl tools/pin-depends.pl tools/dune-sexp.pl tools/merge-build-check-linux-scripts.pl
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

# The upstream of a pinned package, `binding`: OLD <- MID <- TAG11 (states 1.1, tagged 1.1) <- NEW,
# and FORK, a rewrite of OLD's successors. All but the last two state 1.0.
UP=$TMP/upstream
SRC=$SW/.opam-switch/sources/binding
up() { git -C "$UP" "$@"; }
stating() { # VERSION MESSAGE -> the commit, on the current branch
  printf '(lang dune 3.20)\n; (version 9.9)\n(version %s)\n(package (name binding))\n' "$1" >"$UP/dune-project"
  up add -A && up commit -q --allow-empty -m "$2" && up rev-parse HEAD
}
upstream() {
  [ ! -d "$UP" ] || return 0
  mkdir -p "$UP" && up init -q && up checkout -q -b main && OLD=$(stating 1.0 old) && MID=$(stating 1.0 mid) &&
    TAG11=$(stating 1.1 release) && up tag -a -m 1.1 1.1 && NEW=$(stating 1.1 new) &&
    up checkout -q -b fork "$OLD" && FORK=$(stating 1.0 fork) && up checkout -q main ||
    { harness_abandon 'could not make the upstream fixture'; return 1; }
}
# clone_of REV [FETCH OPTION...]: opam's clone as it is after a fetch of REV: its history, and no
# commit made since.
clone_of() {
  local rev=$1
  shift
  rm -rf "$TMP/root/planted/.opam-switch/sources/binding"
  mkdir -p "$SRC" && git -C "$SRC" init -q && git -C "$SRC" fetch -q "$@" "file://$UP" "$rev" &&
    git -C "$SRC" checkout -q -B master FETCH_HEAD
}
built_as() { # VERSION...: what the installed META states, one subpackage each
  mkdir -p "$SW/lib/binding"
  { echo 'description = "a version = \"0\" in a string"'
    printf 'package "sub" (\n  version = "%s"\n)\n' "$@"; } >"$SW/lib/binding/META"
}
installed_at() { # COMMIT [DESCRIBED]: built from that commit, whose clone is as fresh
  clone_of "$1" --no-tags && built_as "${2:-${1:0:7}}"
}
pin_to() { # REF...: one template for each, pinning binding to it
  local n=0 ref
  rm -f "$TMP"/tree/*.opam.template
  for ref in "$@"; do
    n=$((n + 1))
    printf '# ["binding.dev" "git+https://example.invalid/b.git#0.1"]\npin-depends: [\n  ["binding.dev" "git+https://example.invalid/b.git#%s"]\n]' \
      "$ref" >"$TMP/tree/p$n.opam.template"
  done
}
# With no floor on the pinned package, what the check says is about its pin alone.
pin_tree() {
  upstream || return 1
  declare_floors "$TMP/tree" '(depends plain)'
  switch_has binding.dev
  fetched_at binding.dev 'git+https://example.invalid/b.git#main'
}
s7() { printf '%s' "${1:0:7}"; }
pinned() { printf 'pinned packages: binding %s' "$1"; }
pin_lag() { # WHAT
  printf 'binding: switch planted %s, and this tree needs it; update the switch first: %s' "$1" "$note"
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
  for f in switch-floors.pl pin-depends.pl dune-sexp.pl "$@"; do cp "$HERE/$f" "$dir/tools/" || return 1; done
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
  # Setup tells a lag from a note by the check's text.
  upstream || return
  declare_floors "$R" '(depends plain)'
  installed_at "$OLD"
  pin_to "$MID"
  cp "$TMP/tree/p1.opam.template" "$R/"
  setup
  if has "  todo  switch-floors: $(pin_lag "was built from $(s7 "$OLD"), which does not contain the pinned $(s7 "$MID")")" &&
    has '=== incomplete'; then report 0 'setup is incomplete with a package behind its pin'
  else report 1 'setup is incomplete with a package behind its pin' "$(cat "$TMP/out")"; fi
}
harness_leg_run '10: setup-ocaml-env.sh' leg_setup

leg_commit_pin() {
  pin_tree || return
  pin_to "$MID"
  installed_at "$MID"
  check; says 'built from the pinned commit' 0 "$(pinned "$(s7 "$MID"), at the pin")"
  rm -rf "$SW/.opam-switch/sources/binding"
  check; says 'and with no clone kept: the hash alone says so' 0 "$(pinned "$(s7 "$MID"), at the pin")"
  installed_at "$NEW"
  check; says 'ahead of the pin is a note' 0 "$(pinned "$(s7 "$NEW"), ahead of the pin $(s7 "$MID")")"
  installed_at "$NEW" "0.6.1-721-g$(s7 "$NEW")"
  check; says 'a described version ends in the commit' 0 "$(pinned "$(s7 "$NEW"), ahead of the pin $(s7 "$MID")")"
  local behind
  behind=$(pin_lag "was built from $(s7 "$OLD"), which does not contain the pinned $(s7 "$MID")")
  installed_at "$OLD"
  check; says 'behind, and the clone never saw the pinned commit' 1 "$behind"
  # `opam update` fetched it, and moved the clone's branch, without a build.
  clone_of "$NEW" --no-tags && built_as "$(s7 "$OLD")"
  check; says 'behind, with the clone moved on past the pin' 1 "$behind"
  installed_at "$FORK"
  check; says 'a rewritten history without the pinned commit is a lag' 1 \
    "$(pin_lag "was built from $(s7 "$FORK"), which does not contain the pinned $(s7 "$MID")")"
  git -C "$SRC" fetch -q --no-tags "file://$UP" main
  check; says 'also where the clone has both' 1 \
    "$(pin_lag "was built from $(s7 "$FORK"), which does not contain the pinned $(s7 "$MID")")"
  # A commit made since can begin with the same digits as the installed one.
  local alike=$(s7 "$OLD")000000000000000000000000000000000
  installed_at "$OLD"
  pin_to "$alike"
  check; says 'a pin that shares the abbreviation of another installed commit is a lag' 1 \
    "$(pin_lag "was built from $(s7 "$OLD"), which does not contain the pinned $(s7 "$alike")")"
  pin_to "$MID"
  installed_at "$OLD"
  export GIT_DIR=$UP/.git GIT_OBJECT_DIRECTORY=$TMP/no-objects
  check; says "the caller's GIT_ variables do not choose what git reads" 1 "$behind"
  unset GIT_DIR GIT_OBJECT_DIRECTORY
  clone_of "$FORK" --no-tags --depth 1 && built_as "$(s7 "$FORK")"
  check; says 'a shallow clone cannot tell' 0 \
    "$(pinned "$(s7 "$FORK") beside the pin $(s7 "$MID"), cannot tell: opam's clone of it is shallow")"
  installed_at "$OLD"
  rm -rf "$SW/.opam-switch/sources/binding"
  check; says 'no clone cannot tell' 0 \
    "$(pinned "$(s7 "$OLD") beside the pin $(s7 "$MID"), cannot tell: opam keeps no clone of it")"
  installed_at "$OLD" "$(s7 "$NEW")"
  check; says 'a clone without the installed commit cannot tell' 0 \
    "$(pinned "$(s7 "$NEW") beside the pin $(s7 "$MID"), cannot tell: opam's clone does not hold $(s7 "$NEW")")"
  installed_at "$OLD" "$(s7 "$OLD")-dirty"
  check; says 'a patched source cannot tell' 0 \
    "$(pinned "unknown beside the pin $(s7 "$MID"), cannot tell: its META version $(s7 "$OLD")-dirty names no commit")"
  built_as "$(s7 "$OLD")" "$(s7 "$MID")"
  check; says 'nor two versions in one META' 0 \
    "$(pinned "unknown beside the pin $(s7 "$MID"), cannot tell: its META states several versions")"
  rm -f "$SW/lib/binding/META"
  check; says 'nor no META' 0 "$(pinned "unknown beside the pin $(s7 "$MID"), cannot tell: its META states no version")"
  # A tag at the clone's HEAD names it; one the clone has moved on from does not.
  clone_of "$TAG11" --tags && built_as 1.1
  check; says 'a META that states a tag of HEAD names HEAD' 0 "$(pinned "$(s7 "$TAG11"), ahead of the pin $(s7 "$MID")")"
  clone_of "$NEW" --tags && built_as 1.1
  check; says 'and not one the clone moved on from' 0 \
    "$(pinned "unknown beside the pin $(s7 "$MID"), cannot tell: its META version 1.1 names no commit")"
  installed_at "$OLD"
  switch_has binding.1.0
  check; says 'a release where a commit is pinned is a note' 0 \
    "$(pinned "unknown beside the pin $(s7 "$MID"), cannot tell: release 1.0")"
  # opam records a branch install by the version the package's own opam file states, where it does.
  fetched_at binding.1.0 'git+https://example.invalid/b.git#main'
  check; says 'a branch install that opam records by a version is read like any other' 1 \
    "$(pin_lag "was built from $(s7 "$OLD"), which does not contain the pinned $(s7 "$MID")")"
  installed_at "$MID"
  check; says 'and is at the pin once upgraded' 0 "$(pinned "$(s7 "$MID"), at the pin")"
  rm -rf "$SW/.opam-switch/packages/binding.1.0"
  switch_has other.1.0
  check; says 'a pinned package that is not installed is not named' 0
  switch_has binding.dev
  mkdir -p "$TMP/pin-prefix/lib/binding" && : >"$TMP/pin-prefix/lib/binding/META"
  export OCAMLPATH=$TMP/pin-prefix/lib
  check; says 'one OCAMLPATH puts ahead of the switch is not compared' 0 \
    "accepted without a version to compare: binding from OCAMLPATH $TMP/pin-prefix/lib"
  unset OCAMLPATH
}
harness_leg_run '11: a pin to a commit' leg_commit_pin

leg_tag_pin() {
  pin_tree || return
  pin_to 1.1
  clone_of "$TAG11" --tags && built_as 1.1
  check; says 'built at the pinned tag' 0 "$(pinned "$(s7 "$TAG11"), at the pin 1.1 ($(s7 "$TAG11"))")"
  clone_of "$NEW" --tags && built_as "$(s7 "$NEW")"
  check; says 'ahead of the tag is a note' 0 "$(pinned "$(s7 "$NEW"), ahead of the pin 1.1 ($(s7 "$TAG11"))")"
  built_as "$(s7 "$MID")"
  check; says "behind a tag the clone has: the tag's commit decides" 1 \
    "$(pin_lag "was built from $(s7 "$MID"), which does not contain the pinned 1.1 ($(s7 "$TAG11"))")"
  installed_at "$MID"
  check; says 'behind a tag the clone never saw: the stated version decides' 1 \
    "$(pin_lag "was built from $(s7 "$MID"), which states 1.0, older than the pinned 1.1")"
  installed_at "$NEW"
  check; says 'at a stated version no older than such a tag' 0 \
    "$(pinned "$(s7 "$NEW"), which states 1.1, beside the pin 1.1, a tag opam's clone does not have")"
  pin_to v1.1.0.2
  check; says 'a tag that only extends the stated version is no evidence of a lag' 0 \
    "$(pinned "$(s7 "$NEW"), which states 1.1, beside the pin v1.1.0.2, a tag opam's clone does not have")"
  pin_to 1.10
  check; says 'one that merely starts with the same characters is' 1 \
    "$(pin_lag "was built from $(s7 "$NEW"), which states 1.1, older than the pinned 1.10")"
  pin_to 1.1
  switch_has binding.1.0
  check; says 'an older release is a lag' 1 "$(pin_lag 'has version 1.0, older than the pinned 1.1')"
  switch_has binding.1.2
  check; says 'a newer one is a note' 0 "$(pinned 'version 1.2, beside the pin 1.1')"
  # A branch install whose source is not kept: the version is opam's word, and no tag was looked up.
  switch_has binding.1.0
  fetched_at binding.1.0 'git+https://example.invalid/b.git#main'
  installed_at "$NEW"
  rm -rf "$SW/.opam-switch/sources/binding"
  check; says 'without its source, the version opam records is named as that' 1 \
    "$(pin_lag "was built from $(s7 "$NEW"), which opam records as 1.0, older than the pinned 1.1")"
  pin_to 1.0
  check; says 'and no tag is said to be missing from a clone that is not there' 0 \
    "$(pinned "$(s7 "$NEW"), which opam records as 1.0, beside the pin 1.0")"
  rm -rf "$SW/.opam-switch/packages/binding.1.0"
}
harness_leg_run '12: a pin to a version tag' leg_tag_pin

leg_stated() {
  upstream || return
  local url=git+https://example.invalid/b.git#main
  rm -f "$TMP"/tree/*.opam.template
  switch_has binding.dev
  fetched_at binding.dev "$url"
  declare_floors "$TMP/tree" '(depends (binding (>= 1.1)))'
  installed_at "$MID" "0.6.1-721-g$(s7 "$MID")"
  check; says 'a branch install whose source states a version below the floor' 1 "$(lag binding "1.0 (dev from $url)" 1.1)"
  clone_of "$NEW" --no-tags
  check; says 'also once the clone moved on to a version that meets it' 1 "$(lag binding "1.0 (dev from $url)" 1.1)"
  installed_at "$NEW"
  check; says 'one that states the floor meets it, in silence' 0
  printf '(version 0.1)\n' >"$SRC/dune-project"
  check; says 'an edit of the working copy is not what was built' 0
  # Each of these leaves the version unstated, and the package accepted as before.
  accept() { check; says "$1" 0 "accepted without a version to compare: binding (>= 1.1) at dev from $url"; }
  installed_at "$MID" "$(s7 "$MID")-dirty"
  accept 'a patched source states nothing'
  up checkout -q -b odd "$OLD"
  installed_at "$(stating '%%VERSION%%' watermark)"
  accept 'nor one with no number'
  printf '(version 1.0\n' >"$UP/dune-project"
  up commit -q -a -m broken
  installed_at "$(up rev-parse HEAD)"
  accept 'nor one whose dune-project does not parse'
  up checkout -q main
  # The floor and the pin are judged apart.
  installed_at "$MID"
  pin_to "$MID"
  check; says 'a pin that is met hides no floor that is not' 1 "$(lag binding "1.0 (dev from $url)" 1.1)" \
    "$(pinned "$(s7 "$MID"), at the pin")"
  declare_floors "$TMP/tree" '(depends (binding (>= 1.0)))'
  pin_to "$NEW"
  check; says 'nor a floor that is met a pin that is not' 1 \
    "$(pin_lag "was built from $(s7 "$MID"), which does not contain the pinned $(s7 "$NEW")")"
}
harness_leg_run '13: the version the installed source states' leg_stated

leg_pin_forms() {
  pin_tree || return
  installed_at "$OLD"
  local behind template=$TMP/tree/p1.opam.template form
  behind=$(pin_lag "was built from $(s7 "$OLD"), which does not contain the pinned $(s7 "$MID")")
  pin_to "$MID" "$MID"
  check; says 'two templates with the same pin: one line' 1 "$behind"
  pin_to "$MID" "$NEW"
  check; says 'with different ones: reported, not compared' 0 \
    'the templates pin binding differently, so the pin is not compared'
  pin_to main "$MID"
  check; says 'also where one of them is a form that is not compared' 0 \
    'the templates pin binding differently, so the pin is not compared'
  pin_to "$MID" "$MID"
  sed 's/^  \["binding[.]dev"/  ["binding.0.2.4"/' "$template" >"$TMP/versioned" && mv "$TMP/versioned" "$template"
  check; says 'and where they pin one source as two versions' 0 \
    'the templates pin binding differently, so the pin is not compared'
  pin_to "$MID"
  cp "$template" "$TMP/tree/generated.opam"
  printf 'synopsis: "a # in a string"\ndescription: """\npin-depends: [ "text" ]\n"""\npin-depends: [["binding.dev" # why\n "git+https://example.invalid/b.git#%s"]]\n' "$MID" >"$template"
  check; says 'other fields, comments and one line' 1 "$behind"
  rm -f "$TMP/tree/generated.opam"
  for form in "git+https://example.invalid/b.git#main" "git+https://example.invalid/b.git" "git+https://u:hunter2@example.invalid/b.git#$MID" \
    "git+ssh://example.invalid/b.git#$MID" "git+https://example.invalid/b.git#$(s7 "$MID")" "https://example.invalid/b.tar.gz"; do
    printf 'pin-depends: [["binding.dev" "%s"]]\n' "$form" >"$template"
    check; says "unread, and not printed: $form" 0 \
      'the templates pin binding to something else than a commit or a version tag, so the pin is not compared'
  done
  for form in '["binding.dev" "x"]' '[["binding.dev"]]' '[["binding" "x"]]' '"x"' '[["binding.dev" "x" "y"]]'; do
    printf 'pin-depends: %s\n' "$form" >"$template"
    check; says "no list of pairs: $form" 0 \
      'the pins of p1.opam.template are unread, so not compared: a pin-depends value that is not a list of pairs of strings'
  done
  printf 'pin-depends: []\npin-depends: []\n' >"$template"
  check; says 'nor two fields' 0 'the pins of p1.opam.template are unread, so not compared: more than one pin-depends field'
  printf 'pin-depends: []\n' >"$template"
  check; says 'an empty list pins nothing' 0
  rm -f "$template"
}
harness_leg_run '14: the forms of pin read' leg_pin_forms

finish
