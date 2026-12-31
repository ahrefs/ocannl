#!/usr/bin/env bash
# Controls for tools/typecheck-scan-cases.sh, the type check of a scan's case snippets
# (docs/agent-notes/build-and-test.md, Repository scans).
#
#   tools/test-typecheck-scan-cases.sh          # run every leg
#   tools/test-typecheck-scan-cases.sh --keep   # keep the scratch directory
#   tools/test-typecheck-scan-cases.sh --build-dir DIR   # build in DIR, not in a directory of its own
#
# Leg 1 runs the subject over the repository's own stubbed tables, which must stay clean: a new arm
# no compiler accepts turns it red until the arm is fixed or listed as a known rejection. The other
# legs run it over fixture tables planted here: an ill-typed arm and a duplicate top-level module (it
# parses; the type checker rejects it) are REJECTED by name while their well-typed neighbours, an arm
# rebinding a stub name over the open and both case-table shapes are not; project syntax with no
# owning module declared is REFUSED by name; the companion stub is found beside its table; a known
# rejection holds only while the compiler still rejects that arm with its listed text; a run that
# checked nothing, a stub that does not compile or lists a malformed or repeated rejection or
# owning module, and a usage error each exit 2; the engine is found under a moved DUNE_BUILD_DIR; no
# arm sees a neighbouring arm's compiled unit; and an `~interface:` snippet is compiled as a
# signature.
# Exit-2 expectations also require the refusal reason: leg 14 forces an engine build failure
# under leg 5 and checks that neither refusal assertion passes.
#
# The builds go to a directory under the scratch directory, whatever DUNE_BUILD_DIR the caller has:
# a dune busy in the checkout's _build holds that directory's lock, and is no reason for this
# harness to end (gh-ocannl-3210). --build-dir names another one, a relative DIR from the
# checkout's root: CI's #project step passes the _build its @check has just filled, where no other
# dune runs. A relative DIR reaches dune as it is: made absolute, it has dune rebuild all of a
# _build that was filled under the relative name.
#
# Another dune holding the lock of the directory used refuses every build the subject asks for,
# which is no verdict on any of the above: the subject exits 75 (LOCK HELD) and this harness
# abandons the run there, with one ABANDONED line and exit 75, where it used to print a FAIL per
# check and pass the checks expecting a failure (gh-ocannl-1940). Leg 13 holds the lock of a build
# directory of its own with a real dune and runs the subject, and this harness, against it; a
# refusal met by the dune the engine runs for an owning module's context is that same dune's text
# replayed.
#
# The legs tagged #project check project-syntax arms (`let%op`, extensions) in an owning module's
# context, which builds that module of this repository and so needs the project's dependencies:
# leg 10 checks every arm of the repository tables that leg 1 refuses (run without the context), and
# leg 11 plants a negative control -- an `let%op` arm no compiler builds, the spelling a scan table
# carried until gh-ocannl-1587, and an extension no preprocessor expands are REJECTED beside an
# accepted arm, which only the stanza's ppx and the declared prelude make well-typed. Where the
# project's libraries are not installed (dune reports `Library "..." not found`), both are counted
# skips; CI's toolchain job expects them (tools/harness-skips-ci-toolchain.txt), and the build
# matrix runs them.
#
# It needs dune and ocamlc (the subject builds its engine, which links ppxlib, and compiles each
# snippet); without them every leg is a counted skip.
#
# What `tools/test-run.sh affected` lists for a change (gh-ocannl-1900; grammar in
# tools/affected-tests.sh, The harness legs): legs 1 and 10 read the repository's stubbed tables and
# their stubs, which `--stubbed` finds and no code here names (a table with no stub is matched too,
# and costs those two legs); legs 10 and 11, the #project ones, expand their `let%op` arms through
# the built ppx; every leg runs the engine.
# affected-reads: test/operations/scan_case_stubs/* --only '^(1|10):'
# affected-reads: test/operations/*_scan_cases.ml test/operations/config_scan_lexing.ml test/operations/tuner_silenced_stream_scan.ml --only '^(1|10):'
# affected-reads: tensor/ppx_*.ml --only '^(10|11|16):'
# affected-reads: tools/scan_case_snippets.ml tools/usage_refusal.ml

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/typecheck-scan-cases.sh"
. "$script_dir/../scripts/harness-support.sh"
build_dir=
harness_own_option --build-dir build_dir 'a directory'
harness_args "$@"
harness_scratch typecheck-scan-cases
[ -n "$build_dir" ] || build_dir=$(cd "$TMP" && pwd -P)/engine-build-dir || exit 2
export DUNE_BUILD_DIR="$build_dir"
# A CI step does not carry setup-ocaml's switch on its PATH: load it as the other toolchain
# harnesses do, leaving a host with no opam to the counted skips below.
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null
harness_require dune ocamlc

out="$TMP/out" err="$TMP/err"
run() { # run the subject; its status in $rc, stdout in $out, stderr in $err
  rc=0
  harness_dune_colour "$subject" "$@" >"$out" 2>"$err" || rc=$?
  held_lock_abandons
}
# The subject's exit 75 is its word that another dune holds the build lock: every later run meets
# the same refusal, so the run ends here, said once (gh-ocannl-1940).
held_lock_abandons() {
  [ "$rc" != 75 ] || harness_abandon_run \
    "another dune holds the build directory's lock, so the subject checked nothing: run this again when that dune is done ($(grep -m1 -F 'LOCK HELD' "$err"))"
}
expect_rc() { # LABEL WANT [STDERR-REASON]; exit 2 and 64 always need their reason
  if [ "$rc" = "$2" ] &&
    { { [ "$2" != 2 ] && [ "$2" != 64 ]; } || { [ -n "${3:-}" ] && grep -qF -- "$3" "$err"; }; }; then
    report 0 "$1 exits $2${3:+: $3}"
  else report 1 "$1 exits $2${3:+: $3}" "exited $rc; stdout: $(tr '\n' '|' <"$out") stderr: $(tr '\n' '|' <"$err")"
  fi
}
has() { # LABEL FIXED-TEXT: stdout carries a line containing the text
  if grep -qF -- "$2" "$out"; then report 0 "$1"
  else report 1 "$1" "no line carries '$2' in: $(head -n 12 "$out" | tr '\n' '|')"
  fi
}
lacks() { # LABEL FIXED-TEXT
  if grep -qF -- "$2" "$out"; then report 1 "$1" "a line carries '$2' in: $(head -n 12 "$out" | tr '\n' '|')"
  else report 0 "$1"
  fi
}

mkdir -p "$TMP/t/scan_case_stubs"
stub=$TMP/t/scan_case_stubs/planted_scan_cases.mli
cat >"$stub" <<'EOF'
val stand_in : int
module Stand : sig val v : int end
module Other : sig val v : int end
EOF
table=$TMP/t/planted_scan_cases.ml
cat >"$table" <<'EOF'
let cases =
  [
    ("a well-typed arm", {ocaml|let x = 1 + stand_in|ocaml}, 0);
    ("an ill-typed arm", {ocaml|let x = 1 + "one"|ocaml}, 0);
    ( "a duplicate module parses but does not type",
      {ocaml|module M = struct end
module M = struct end|ocaml},
      0 );
    ( "an arm rebinding a stub name",
      {ocaml|module Stand = Other
let y = Stand.v|ocaml},
      0 );
    ("a project-syntax arm", {ocaml|let%op f x = x|ocaml}, 0);
  ]

let () = case ~argument:"a label's string" "an application-shaped arm" {ocaml|let z = stand_in|ocaml}
let unnamed = [ {ocaml|let w = 2|ocaml} ]
let plain = ("an ordinary literal is not a snippet", "let x = 1 + \"one\"")
EOF

leg1() {
  run --stubbed --no-project-context
  expect_rc "the repository's stubbed tables, project syntax refused" 0
  local tables
  tables=$(grep -c '^typecheck-scan-cases: .* 0 rejected, .* 0 stale listing' "$out")
  if [ "$tables" -ge 2 ]; then report 0 "at least two tables were checked clean ($tables)"
  else report 1 "at least two tables were checked clean" "$tables in: $(head -n 12 "$out" | tr '\n' '|')"
  fi
}
harness_leg_run '1: the repository tables with companion stubs type-check clean' leg1

leg2() {
  run --verbose "$table"
  expect_rc "a table with a planted ill-typed arm" 1
  has "the ill-typed arm is rejected by name" "REJECTED  $table:4: an ill-typed arm"
  has "at its own line and column of the table" "File \"$table\", line 4, characters 44-49"
  has "the duplicate module is rejected by name" \
    "REJECTED  $table:6: a duplicate module parses but does not type"
  has "the well-typed arm, over the stub's name, is accepted" "ok        $table:3: a well-typed arm"
  has "a rebinding of a stub name is legal over the open" "ok        $table:10: an arm rebinding a stub name"
  has "project syntax is refused by name" "REFUSED   $table:13: a project-syntax arm"
  has "for want of an owning module" "the stub declares no [@@@owning_module] to check it in"
  has "an application's arm is named by its unlabelled string" \
    "ok        $table:16: an application-shaped arm"
  has "a snippet outside a case is named by its line" "ok        $table:17: (unnamed snippet)"
  lacks "an ordinary literal is not read" "an ordinary literal is not a snippet"
  has "the summary counts every decision" \
    "6 snippet(s) checked: 4 accepted, 2 rejected, 0 known rejection(s); 1 refused; 0 stale"
}
harness_leg_run '2: a planted ill-typed arm is rejected by name, its neighbours are not' leg2

leg3() {
  run --no-stub "$table"
  expect_rc "the planted table without its stub" 1
  has "the stand-in name is then unbound" "REJECTED  $table:3: a well-typed arm"
}
harness_leg_run '3: --no-stub drops the companion stub the default finds' leg3

leg4() {
  local known="$TMP/t/known.mli"
  { cat "$stub"
    printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "but an expression was expected of type")]'
    printf '%s\n' '[@@@known_rejection ("a duplicate module parses but does not type", "Multiple definition")]'
  } >"$known"
  run --stub "$known" "$table"
  expect_rc "both rejections listed with their text" 0
  has "a listed rejection is still printed" "REJECTED (known: the stub lists it)  $table:4: an ill-typed arm"

  { cat "$stub"
    printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "Unbound module")]'
    printf '%s\n' '[@@@known_rejection ("a duplicate module parses but does not type", "Multiple definition")]'
  } >"$known"
  run --stub "$known" "$table"
  expect_rc "a listed arm rejected for another reason" 1
  has "is reported as a rejection" "not with the stub's listed \"Unbound module\""

  { cat "$stub"
    printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "but an expression was expected of type")]'
    printf '%s\n' '[@@@known_rejection ("a duplicate module parses but does not type", "Multiple definition")]'
    printf '%s\n' '[@@@known_rejection ("a well-typed arm", "Error")]'
  } >"$known"
  run --stub "$known" "$table"
  expect_rc "a listed arm the compiler accepts" 1
  has "is a stale listing" "STALE     $table:3: a well-typed arm"

  { cat "$stub"
    printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "but an expression was expected of type")]'
    printf '%s\n' '[@@@known_rejection ("a duplicate module parses but does not type", "Multiple definition")]'
    printf '%s\n' '[@@@known_rejection ("no such arm", "Error")]'
  } >"$known"
  run --stub "$known" "$table"
  expect_rc "a listing naming no arm" 1
  has "is a stale listing too" "STALE     the stub lists known_rejection \"no such arm\""
}
harness_leg_run '4: a known rejection holds only while the compiler rejects it with its text' leg4

leg5() {
  local empty="$TMP/t/empty_cases.ml" refused="$TMP/t/refused_cases.ml"
  printf '%s\n' 'let cases = [ ("a plain string", "let x = 1") ]' >"$empty"
  run --no-stub "$empty"
  expect_rc "a table with no snippet" 2 "$empty: no snippet was checked"
  printf '%s\n' 'let cases = [ ("only project syntax", {ocaml|let%op f x = x|ocaml}) ]' >"$refused"
  run --no-stub "$refused"
  expect_rc "a table whose every snippet is refused" 2 "$refused: no snippet was checked"
}
harness_leg_run '5: a table in which nothing was checked exits 2' leg5

leg6() {
  local broken="$TMP/t/broken.mli" malformed="$TMP/t/malformed.mli"
  printf '%s\n' 'val stand_in : no_such_type' >"$broken"
  run --stub "$broken" "$table"
  expect_rc "a stub that does not compile" 2 "the stub $broken does not compile"
  { cat "$stub"; printf '%s\n' '[@@@known_rejection "an ill-typed arm"]'; } >"$malformed"
  run --stub "$malformed" "$table"
  expect_rc "a known rejection without its error text" 2 "[@@@known_rejection] takes a pair of strings"
  { cat "$stub"; printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "")]'; } >"$malformed"
  run --stub "$malformed" "$table"
  expect_rc "a known rejection whose error text is empty, which every rejection contains" 2 "[@@@known_rejection] takes a pair of strings"
  { cat "$stub"
    printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "but an expression was expected of type")]'
    printf '%s\n' '[@@@known_rejection ("an ill-typed arm", "Unbound module")]'
  } >"$malformed"
  run --stub "$malformed" "$table"
  expect_rc "a case listed twice, whose second text would go unread" 2 "[@@@known_rejection] lists \"an ill-typed arm\" more than once"
}
harness_leg_run '6: a stub that does not compile or lists malformed rejections exits 2' leg6

leg8() {
  local moved="$TMP/moved-build"
  rc=0
  DUNE_BUILD_DIR=$moved "$subject" --no-stub "$TMP/t/planted_scan_cases.ml" >"$out" 2>"$err" || rc=$?
  held_lock_abandons
  expect_rc "a run with DUNE_BUILD_DIR moved" 1
  has "still runs the engine dune built there" "REJECTED  $table:4: an ill-typed arm"
}
leg9() {
  local isolated="$TMP/t/isolated_cases.ml"
  cat >"$isolated" <<'CASES'
let cases =
  [
    ("a first arm", {ocaml|let v = 1|ocaml});
    ("a later arm naming the first one's unit", {ocaml|let w = Arm_1.v|ocaml});
  ]
CASES
  run --no-stub "$isolated"
  expect_rc "an arm naming a neighbouring arm's unit" 1
  has "is rejected: no arm sees another's compiled unit" \
    "REJECTED  $isolated:4: a later arm naming the first one's unit"
}
leg7() {
  run
  expect_rc "no table" 2 "no cases module given"
  run --frobnicate "$table"
  expect_rc "an unknown option" 2 "unknown option '--frobnicate'"
  run --stubbed "$table"
  expect_rc "--stubbed with a table" 2 "--stubbed takes no table, stub or -I"
}
harness_leg_run '7: usage errors exit 2' leg7
harness_leg_run '8: the engine is run from the build directory dune was told to use' leg8
harness_leg_run '9: each arm is compiled apart from the others' leg9

# The project-syntax fixtures: a table whose arms need lib/nn_blocks.ml's stanza (its ppx, its
# libraries) and the DSL open its stub's prelude carries, and the stub naming that module.
mkdir -p "$TMP/p/scan_case_stubs"
pstub=$TMP/p/scan_case_stubs/project_scan_cases.mli
cat >"$pstub" <<'EOF'
val use_padding : bool
[@@@owning_module "lib/nn_blocks.ml", "open! Base\nopen Ocannl_tensor.Operation.DSL_modules"]
EOF
ptable=$TMP/p/project_scan_cases.ml
cat >"$ptable" <<'EOF'
let cases =
  [
    ("a well-typed op arm", {ocaml|let%op f ?(stride = 1) () x = x ++ "stride*o+k => o"|ocaml});
    ("an op arm without its unit parameter", {ocaml|let%op f stride x = x ++ "stride*o+k => o"|ocaml});
    ("an extension no preprocessor expands", {ocaml|[%%no_such_extension let x = 1]|ocaml});
    ("a plain arm beside them", {ocaml|let y = not use_padding|ocaml});
  ]
EOF
# Whether the run just made failed only for want of the project's installed libraries: the one
# reason a #project leg skips rather than fails.
project_absent() {
  [ "$rc" = 2 ] && harness_plain "$err" | grep -qE 'Library "[^"]+" not found'
}
project_absent_reason() {
  printf "the project's libraries are not installed (dune: %s)" \
    "$(harness_plain "$err" | grep -m1 -oE 'Library "[^"]+" not found')"
}

leg10() {
  run --stubbed --no-project-context
  local refused checked tables clean
  refused=$(grep -c '^REFUSED ' "$out")
  run --stubbed
  if project_absent; then
    skip "the repository tables' project-syntax arms, checked in their owning modules' contexts" \
      "$(project_absent_reason)"
    return
  fi
  expect_rc "the repository's stubbed tables, project syntax in context" 0
  lacks "no arm is refused in context" "REFUSED "
  checked=$(sed -n 's/^CONTEXT   \([0-9][0-9]*\) project-syntax .*/\1/p' "$out" | awk '{ n += $1 } END { print n + 0 }')
  if [ "$refused" -gt 0 ] && [ "$checked" = "$refused" ]; then
    report 0 "every arm refused without the context is checked in it ($refused)"
  else
    report 1 "every arm refused without the context is checked in it" \
      "$refused refused, $checked checked in context: $(grep '^CONTEXT' "$out" | tr '\n' '|')"
  fi
  tables=$(grep -c '^== ' "$out")
  clean=$(grep -c '^typecheck-scan-cases: .* 0 rejected, .*; 0 refused; 0 stale listing' "$out")
  if [ "$tables" -ge 2 ] && [ "$clean" = "$tables" ]; then report 0 "every table is clean ($tables)"
  else report 1 "every table is clean" "$clean of $tables in: $(grep '^typecheck-scan-cases' "$out" | tr '\n' '|')"
  fi
}
harness_leg_run '10: the repository tables project-syntax arms type-check in their owning contexts #project' leg10

leg11() {
  run --verbose "$ptable"
  if project_absent; then
    skip "planted project-syntax arms, checked in an owning module's context" "$(project_absent_reason)"
    return
  fi
  expect_rc "a table with project-syntax arms no compiler builds" 1
  has "the op arm the stanza's ppx makes well-typed is accepted" "ok        $ptable:3: a well-typed op arm"
  has "an op arm without its unit parameter is rejected by name" \
    "REJECTED  $ptable:4: an op arm without its unit parameter"
  # The ppx refuses it itself, naming the fix (gh-ocannl-1987); it was the compiler's "The value
  # stride has type Tensor.t" at the expansion's use.
  has "with the ppx's refusal, which names the fix" \
    "the unlabelled parameter stride is taken for a tensor"
  has "at its own line of the table, through the ppx" "File \"$ptable\", line 4"
  has "an extension no preprocessor expands is rejected" \
    "REJECTED  $ptable:5: an extension no preprocessor expands"
  has "as the compiler leaves it" "Uninterpreted extension 'no_such_extension'"
  has "a plain arm beside them is still checked" "ok        $ptable:6: a plain arm beside them"
  has "the context is named" "CONTEXT   3 project-syntax snippet(s) checked in the context of lib/nn_blocks.ml"
  has "the summary counts every decision" \
    "4 snippet(s) checked: 2 accepted, 2 rejected, 0 known rejection(s); 0 refused; 0 stale"

  local stub="$TMP/p/variant.mli"
  { cat "$pstub"
    printf '%s\n' '[@@@known_rejection ("an op arm without its unit parameter", "is taken for a tensor")]'
    printf '%s\n' '[@@@known_rejection ("an extension no preprocessor expands", "Uninterpreted extension")]'
  } >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "both project-syntax rejections listed with their text" 0
  has "a listed project-syntax rejection is still printed" \
    "REJECTED (known: the stub lists it)  $ptable:4: an op arm without its unit parameter"

  printf '%s\n' 'val use_padding : bool' '[@@@owning_module "lib/nn_blocks.ml"]' >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "the owning module without the prelude's DSL open" 1
  has "rejects the arm only the prelude makes well-typed" "REJECTED  $ptable:3: a well-typed op arm"

  printf '%s\n' 'val use_padding : bool' \
    '[@@@owning_module "lib/nn_blocks.ml", "open No_such_module_anywhere"]' >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "a prelude that does not compile" 2 "prelude of $stub does not compile"
}
harness_leg_run '11: a project-syntax arm no compiler builds is rejected in its owning context #project' leg11

leg12() {
  run --no-project-context "$ptable"
  expect_rc "--no-project-context over a table with project-syntax arms" 0
  has "refuses them by name" "REFUSED   $ptable:3: a well-typed op arm"
  has "saying why" "--no-project-context: not built in its owning module's context"
  has "and checks the plain arm" "1 snippet(s) checked: 1 accepted, 0 rejected, 0 known rejection(s); 3 refused"

  local stub="$TMP/p/declared.mli"
  printf '%s\n' 'val use_padding : bool' '[@@@owning_module 3]' >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "an owning module that is not a string" 2 "[@@@owning_module] takes a module"
  printf '%s\n' 'val use_padding : bool' '[@@@owning_module ""]' >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "an empty owning module" 2 "[@@@owning_module] takes a module"
  printf '%s\n' 'val use_padding : bool' '[@@@owning_module "lib/nn_blocks.ml"]' \
    '[@@@owning_module "fixture/second_owner.ml"]' >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "two owning modules" 2 "a second [@@@owning_module]"
  printf '%s\n' 'val use_padding : bool' '[@@@owning_module "no/such_module.ml"]' >"$stub"
  run --stub "$stub" "$ptable"
  expect_rc "an owning module the repository does not have" 2 "[@@@owning_module] \"no/such_module.ml\": no such file"

  local itable="$TMP/t/interface_cases.ml"
  cat >"$itable" <<'CASES'
let () =
  case ~interface:{ocaml|val f : ?feature:bool -> unit -> unit|ocaml} "a case with its interface" {ocaml|let f ?(feature = true) () = ignore feature|ocaml};
  case ~interface:{ocaml|val g : no_such_type|ocaml} "a case with an ill-typed interface" {ocaml|let g = 1|ocaml}
CASES
  run --no-stub --verbose "$itable"
  expect_rc "a table with an ill-typed interface snippet" 1
  has "a well-typed interface is accepted as a signature" "ok        $itable:2: a case with its interface (interface)"
  has "beside its implementation" "ok        $itable:2: a case with its interface"
  has "an ill-typed interface is rejected by its case's name" \
    "REJECTED  $itable:3: a case with an ill-typed interface (interface)"
  has "as a type error, not as a value declaration outside a signature" "Unbound type constructor no_such_type"
}
harness_leg_run '12: project syntax refused without its context, owning-module declarations and interface snippets' leg12

# A real dune holding the lock of a build directory of this harness's own: its one rule waits for
# the release file. The project's own build directory is never the one held.
holder_pid=
hold_release() {
  [ -n "$holder_pid" ] || return 0
  : >"$TMP/hold/release"
  wait "$holder_pid" 2>/dev/null
  holder_pid=
}
cleanup_fixture() { hold_release; }
hold_lock() { # start the holder; 0 once its rule runs, which is after dune took the lock
  local n=0
  mkdir -p "$TMP/hold/project" || return 1
  printf '(lang dune 3.0)\n' >"$TMP/hold/project/dune-project"
  printf '%s\n' '(rule (alias hold) (deps hold.sh) (action (run bash hold.sh)))' >"$TMP/hold/project/dune"
  printf '%s\n' ': >"$HOLD_STARTED"' 'while [ ! -e "$HOLD_RELEASE" ]; do sleep 0.1; done' \
    >"$TMP/hold/project/hold.sh"
  # Credentials stay out of this dune's trace as they stay out of the subject's.
  ( . "$script_dir/credential-env.sh" && eval "$(credential_env_scrub_text)" &&
    DUNE_BUILD_DIR=$TMP/hold/build HOLD_STARTED=$TMP/hold/started HOLD_RELEASE=$TMP/hold/release \
      exec dune build --root "$TMP/hold/project" @hold ) >"$TMP/hold/holder.log" 2>&1 &
  holder_pid=$!
  while [ ! -e "$TMP/hold/started" ]; do
    n=$((n + 1))
    [ "$n" -le 1200 ] && kill -0 "$holder_pid" 2>/dev/null || return 1
    sleep 0.1
  done
}

leg13() {
  if ! hold_lock; then
    harness_abandon "the dune holding the lock never ran its rule: $(tail -n 4 "$TMP/hold/holder.log" 2>/dev/null | tr '\n' '|')"
    hold_release
    return
  fi
  # The subject, raw: `run` would abandon this run at the status under test.
  rc=0
  DUNE_BUILD_DIR=$TMP/hold/build "$subject" --no-stub "$table" >"$out" 2>"$err" || rc=$?
  expect_rc "the subject, its build directory's lock held by another dune," 75
  if grep -qF "LOCK HELD: another dune holds the lock of $TMP/hold/build" "$err"; then
    report 0 "says the lock is held, naming the build directory"
  else report 1 "says the lock is held, naming the build directory" "stderr: $(tr '\n' '|' <"$err")"
  fi
  if grep -qF 'the engine did not build' "$err"; then
    report 1 "does not call it an engine that did not build" "stderr: $(tr '\n' '|' <"$err")"
  else report 0 "does not call it an engine that did not build"
  fi
  lacks "reaches no table" "== "
  # What dune itself said, for the replay below: the subject's stderr but its own line.
  grep -vF 'typecheck-scan-cases:' "$err" >"$TMP/hold/refusal"

  # This harness against the held lock: every leg before this one, then a leg whose every check
  # expects the subject to fail, which the refusal used to pass.
  local inner="$TMP/hold/inner" only
  for only in '^([1-9]|1[0-2]):' '^5:'; do
    rc=0
    "${BASH:-bash}" "$script_dir/test-typecheck-scan-cases.sh" --build-dir "$TMP/hold/build" --only "$only" \
      >"$inner" 2>&1 || rc=$?
    if [ "$rc" = 75 ] && [ "$(grep -c '^ABANDONED  ' "$inner")" = 1 ] &&
      grep -q "^ABANDONED  another dune holds the build directory's lock" "$inner" &&
      ! grep -q '^FAIL\|^PASS\|legs passed\|leg(s) failed\|no failure\|aborted before finish' "$inner"; then
      report 0 "this harness (--only '$only') is abandoned once: no FAIL, no PASS, exit 75"
    else
      report 1 "this harness (--only '$only') is abandoned once: no FAIL, no PASS, exit 75" \
        "exited $rc; $(grep -c '^FAIL' "$inner") FAIL, $(grep -c '^PASS' "$inner") PASS: $(head -n 6 "$inner" | tr '\n' '|')"
    fi
  done
  # Inherited rather than asked for, the held directory is not the one this harness builds in; nor
  # is the checkout's _build, which no leg may hold: the engine is found under the run's scratch.
  local own=$TMP/hold/own engine=
  mkdir -p "$own"
  rc=0
  TMPDIR=$own DUNE_BUILD_DIR=$TMP/hold/build "${BASH:-bash}" "$script_dir/test-typecheck-scan-cases.sh" \
    --keep --only '^5:' >"$inner" 2>&1 || rc=$?
  for engine in "$own"/*/engine-build-dir/default/tools/scan_case_snippets.exe; do break; done
  if [ "$rc" = 0 ] && grep -q '^PASS' "$inner" && [ -x "$engine" ]; then
    report 0 "this harness builds in a directory of its own, not in a held one it inherits"
  else
    report 1 "this harness builds in a directory of its own, not in a held one it inherits" \
      "exited $rc; engine looked for at $engine: $(head -n 6 "$inner" | tr '\n' '|')"
  fi
  hold_release

  # The lock taken after the engine was built: the engine's own dune, building an owning module's
  # context, is the one refused. A dune ahead on PATH answers that one build with the refusal the
  # real one printed above, and hands every other call to the real one.
  local real
  real=$(command -v dune)
  mkdir -p "$TMP/hold/stubs"
  cat >"$TMP/hold/stubs/dune" <<'DUNE'
#!/usr/bin/env bash
for arg in "$@"; do
  case $arg in @@*check) cat "$HOLD_REFUSAL" >&2; exit 1 ;; esac
done
exec "$HOLD_REAL_DUNE" "$@"
DUNE
  chmod +x "$TMP/hold/stubs/dune"
  rc=0
  HOLD_REFUSAL=$TMP/hold/refusal HOLD_REAL_DUNE=$real PATH=$TMP/hold/stubs:$PATH \
    "$subject" "$ptable" >"$out" 2>"$err" || rc=$?
  expect_rc "the subject, the lock taken before an owning module's context is built," 75
  if grep -qF 'LOCK HELD' "$err" && grep -qF "context does not build" "$err"; then
    report 0 "says the lock is held, after the engine's own account"
  else report 1 "says the lock is held, after the engine's own account" "stderr: $(tr '\n' '|' <"$err")"
  fi
  # The same build failing for any other reason is still the exit 2 it was.
  printf 'Error: some other failure of the build\n' >"$TMP/hold/refusal"
  rc=0
  HOLD_REFUSAL=$TMP/hold/refusal HOLD_REAL_DUNE=$real PATH=$TMP/hold/stubs:$PATH \
    "$subject" "$ptable" >"$out" 2>"$err" || rc=$?
  expect_rc "the subject, an owning module's context failing to build for another reason," 2 "context does not build"
}
harness_leg_run '13: a build lock another dune holds abandons the run once, with no FAIL per check' leg13

# Force the subject to fail before its engine runs. Exit 2 alone used to pass both leg-5 checks.
leg14() {
  local stubs="$TMP/build-failure/stubs" inner="$TMP/build-failure/inner" real
  real=$(command -v dune)
  mkdir -p "$stubs"
  cat >"$stubs/dune" <<'DUNE'
#!/usr/bin/env bash
for arg in "$@"; do
  case $arg in tools/scan_case_snippets.exe) echo 'Error: planted engine build failure' >&2; exit 1 ;; esac
done
exec "$FAILURE_REAL_DUNE" "$@"
DUNE
  chmod +x "$stubs/dune"
  local inner_rc=0
  FAILURE_REAL_DUNE=$real PATH=$stubs:$PATH \
    "${BASH:-bash}" "$script_dir/test-typecheck-scan-cases.sh" --only '^5:' >"$inner" 2>&1 || inner_rc=$?
  if [ "$inner_rc" = 1 ] && [ "$(grep -c '^FAIL  ' "$inner")" = 2 ] &&
    ! grep -q '^PASS  ' "$inner" && grep -qF 'the engine did not build' "$inner"; then
    report 0 "an engine build failure fails both refusal checks, with no false PASS"
  else
    report 1 "an engine build failure fails both refusal checks, with no false PASS" \
      "exited $inner_rc: $(head -n 12 "$inner" | tr '\n' '|')"
  fi
}
harness_leg_run '14: an engine build failure cannot satisfy a fixture refusal' leg14

# Pin the diagnostic this harness reads from dune itself, including the
# capability-skip path that a fully installed local switch never takes.
leg15() {
  mkdir -p "$TMP/missing-library"
  printf '(lang dune 3.20)\n' >"$TMP/missing-library/dune-project"
  printf '(library (name missing) (libraries ocannl_nonexistent_colour_fixture))\n' >"$TMP/missing-library/dune"
  printf 'let x = 1\n' >"$TMP/missing-library/missing.ml"
  local build_rc=0
  DUNE_BUILD_DIR=$TMP/missing-library/_build \
    harness_dune_colour dune build --root "$TMP/missing-library" >"$err" 2>&1 || build_rc=$?
  # typecheck-scan-cases maps a context build refusal to its own exit 2.
  rc=2
  if [ "$build_rc" = 1 ] && LC_ALL=C grep -q "$(printf '\033')\[" "$err" &&
     project_absent && [ "$(project_absent_reason)" = 'the project'"'"'s libraries are not installed (dune: Library "ocannl_nonexistent_colour_fixture" not found)' ]; then
    report 0 'a forced-colour missing-library diagnostic still matches the project skip'
  else report 1 'a forced-colour missing-library diagnostic still matches the project skip' "build exit $build_rc: $(cat "$err")"; fi
}
harness_leg_run '15: forced-colour dune diagnostics still identify missing project libraries' leg15

# A checkout reached through a symbolic link (the local merge gate's case): on macOS every
# directory under $TMPDIR is one, /var being a link to /private/var, and ship-pr builds a merge
# there. Dune names its workspace by the physical path and refuses a module named through the
# link ("is not in dune workspace"), so the subject resolves its root physically. Run through a
# link to this checkout, the repository's tables must check exactly as they do directly.
leg16() {
  local linked=$TMP/linked-checkout direct
  run --stubbed
  if project_absent; then
    skip "the repository tables, checked through a symbolic link to the checkout" "$(project_absent_reason)"
    return
  fi
  direct=$(cat "$out")
  ln -s "$(cd "$script_dir/.." && pwd -P)" "$linked" || { report 1 'a link to the checkout' 'ln -s failed'; return; }
  rc=0
  harness_dune_colour "$linked/tools/typecheck-scan-cases.sh" --stubbed >"$out" 2>"$err" || rc=$?
  held_lock_abandons
  expect_rc "the repository's stubbed tables, the checkout reached through a symbolic link" 0
  if grep -qF 'is not in dune workspace' "$err"; then
    report 1 "dune does not refuse the linked path" "$(grep -m1 -F 'is not in dune workspace' "$err")"
  else report 0 "dune does not refuse the linked path"; fi
  if [ -n "$direct" ] && [ "$(cat "$out")" = "$direct" ]; then
    report 0 "the linked checkout checks the tables exactly as the direct one does"
  else
    report 1 "the linked checkout checks the tables exactly as the direct one does" "$(head -n 5 "$out"); stderr: $(head -n 3 "$err")"
  fi
}
harness_leg_run '16: a checkout reached through a symbolic link checks as the direct one does #project' leg16

leg17() {
  local second="$TMP/t/second_table.ml" bad_stub="$TMP/t/bad_stub.txt" broken="$TMP/t/broken17.mli"
  local engine=$DUNE_BUILD_DIR/default/tools/scan_case_snippets.exe
  case $engine in /*) ;; *) engine=$script_dir/../$engine ;; esac
  printf 'let cases = [ ("ok", {ocaml|let x = 1|ocaml}) ]\n' >"$second"
  printf 'val x : int\n' >"$bad_stub"
  printf 'val stand_in : no_such_type\n' >"$broken"

  # Wrapper stops on engine exit 64 before reaching later tables.
  run --stub "$bad_stub" "$table" "$second"
  expect_rc "wrapper given a --stub outside .ml/.mli" 64 "expected a .ml or .mli file"
  has "wrapper visits the first table" "== $table"
  lacks "wrapper stops on exit 64 before the second table" "== $second"

  # Wrapper continues across tables on engine exit 2 (a broken stub), telling 64 from 2.
  run --stub "$broken" "$table" "$second"
  expect_rc "wrapper given a broken stub over two tables" 2 "the stub $broken does not compile"
  has "wrapper visits the first table on exit 2" "== $table"
  has "wrapper also visits the second table on exit 2" "== $second"

  # Direct engine probes for every CLI usage refusal path (must exit 64, never 2).
  rc=0
  "$engine" --bogus "$table" >"$out" 2>"$err" || rc=$?
  expect_rc "engine given an unknown option" 64 "unknown option '--bogus'"
  rc=0
  "$engine" >"$out" 2>"$err" || rc=$?
  expect_rc "engine given no cases module" 64 "no cases module given"
  rc=0
  "$engine" --stub "$bad_stub" "$table" >"$out" 2>"$err" || rc=$?
  expect_rc "engine given a --stub outside .ml/.mli" 64 "expected a .ml or .mli file"
  rc=0
  "$engine" --stub "$pstub" "$ptable" >"$out" 2>"$err" || rc=$?
  expect_rc "engine given [@@@owning_module] without --root" 64 "--root names the workspace"
}
harness_leg_run '17: engine usage refusals exit 64 and stop the wrapper before later tables' leg17

finish
