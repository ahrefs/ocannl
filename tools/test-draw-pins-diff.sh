#!/usr/bin/env bash
# Controls for tools/draw-pins-diff.sh, the base/head comparison of the draw-variation pins and the
# shape-program sweep's listing (gh-ocannl-2799), over a planted repository: a dune project whose
# `test/operations` builds three stand-in pins under the real pins' names, copies its
# `ocannl_config` from `test/config`, and whose `test/config` builds a stand-in configuration
# reader. The pins print the backend and the ambient setting they ran under, whether their
# `ocannl_config` was beside them, a draw count, and (the sweep, only under `--list-known`) a
# summary line, a `(timing, not compared)` wall time that differs on every run and one KNOWN
# listing line.
#
#   tools/test-draw-pins-diff.sh          # run every leg
#   tools/test-draw-pins-diff.sh --keep   # keep the scratch directory
#
# Its revisions, each one change off `base`: `same` (an unrelated file), `constant` (the seeded
# difference: the dropout pin's draw count falls to 1, as a constant mask's would), `known` (the
# listing gains a KNOWN line), `failing` (a pin's claims fail with the same output), `noconfig`
# (the test directory copies no `ocannl_config`), `liar` (the reader resolves cuda whatever is
# pinned) and `broken` (a pin no longer compiles). Leg 1: identical pins exit 0 although the wall
# time differs, the tagged line alone left out, and a mutant that keeps it reports the sweep
# instead. Leg 2 is the
# negative control the tool exists for: the seeded difference is reported, exit 1, naming that pin
# alone, also under a hook's GIT_DIR and GIT_WORK_TREE naming the caller's checkout (a mutant that
# keeps them misses it or moves that checkout). Legs 3 and 4: a listing line and an exit status are differences too. Leg 5: the backend
# is pinned and the ambient settings removed on both sides, and a mutant that does not pin is
# refused by the reader check. Leg 6 refuses what is no verdict, exit 2. Leg 7: a dirty checkout
# is refused unless --head names the commit. Leg 8 is the usage errors. Leg 9: a relative --out
# names a directory under the caller's, although the pins run elsewhere. Leg 10 checks which
# revision supplies the base when the two tags are siblings. Leg 11: a `git rev-parse` that fails
# to name a git directory is seen, also by Bash 3.2 (gh-ocannl-3255). Every leg checks the
# planted repository is left as it was -- HEAD, status and worktree list -- and the subject's
# scratch directory removed, refusals included.
#
# It needs git, dune and ocamlc; without them every leg is a counted skip.

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/draw-pins-diff.sh"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
harness_scratch test-draw-pins-diff
# A CI step does not carry setup-ocaml's switch on its PATH: load it as the other toolchain
# harnesses do, leaving a host with no opam to the counted skips below.
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null
harness_require git dune ocamlc

# The fixture's own git: no ambient configuration, identity or repository selection.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

R=$TMP/repo
# The planted directories by variable, and each source by its stem and extension apart: a fixture
# path spelled out would name the repository's own file of that name to tools/affected-tests.sh,
# and every change to it would rerun this harness, which reads none of them.
ops=$R/test/operations cfg=$R/test/config
mkdir -p "$ops" "$cfg" "$TMP/subject-tmp"
printf '(lang dune 3.0)\n' >"$R/dune-project"
printf '_build/\n' >"$R/.gitignore"
printf 'a planted repository\n' >"$R/README"
printf '(executable (name ocannl_read_config))\n' >"$cfg/dune"
printf 'backend=cc\n' >"$cfg/ocannl_config"
cat >"$cfg/ocannl_read_config".ml <<'EOF'
let () =
  if Array.exists (( = ) "--read=backend") Sys.argv then
    print_endline (match Sys.getenv_opt "OCANNL_BACKEND" with Some b -> b | None -> "unset")
EOF
cat >"$ops/dune" <<'EOF'
(copy_files (files ../config/ocannl_config))
(executables (names dropout_mask_varies row_glb_reach_executed shape_program_sweep))
EOF
cat >"$ops/dropout_mask_varies".ml <<'EOF'
let env k = match Sys.getenv_opt k with Some v -> v | None -> "unset"
let () =
  Printf.printf "backend %s; config %b; ambient %s\n" (env "OCANNL_BACKEND")
    (Sys.file_exists "ocannl_config") (env "OCANNL_LOG_LEVEL");
  prerr_endline "seed 7: 16 distinct of 16 (not part of the golden)"
EOF
cat >"$ops/row_glb_reach_executed".ml <<'EOF'
let () =
  print_endline "every probe fills";
  Printf.eprintf "(not part of the golden) backend: %s\n"
    (match Sys.getenv_opt "OCANNL_BACKEND" with Some v -> v | None -> "unset")
EOF
# The clock counts the sweep's runs, so each run prints a wall time of its own.
cat >"$ops/shape_program_sweep".ml <<'EOF'
let () =
  if not (Array.exists (( = ) "--list-known") Sys.argv) then (prerr_endline "no listing"; exit 3);
  let clock = Sys.getenv "DRAW_PINS_FIXTURE_CLOCK" in
  let n = try let ic = open_in clock in let n = int_of_string (input_line ic) in close_in ic; n with _ -> 0 in
  let oc = open_out clock in
  Printf.fprintf oc "%d\n" (n + 1);
  close_out oc;
  print_endline "the listing matches the judgements";
  prerr_endline "(not part of the golden) 3 programs (1 branching): 2 agree, 1 known";
  Printf.eprintf "(timing, not compared) %d.%ds\n" (n + 1) (n mod 10);
  prerr_endline "KNOWN entry_a | %0 | [2] | [1]"
EOF
commit() { # TAG MESSAGE
  git -C "$R" add -A && git -C "$R" commit -q -m "$2" && git -C "$R" tag "$1"
}
variant() { # TAG FILE EXTENSION SED-EXPR MESSAGE: one change off base, to FILE plus EXTENSION
  git -C "$R" checkout -q base && sed -e "$4" "$2$3" >"$TMP/v" && mv "$TMP/v" "$2$3" && commit "$1" "$5"
}
fixture_ok=1
{ git -C "$R" init -q && commit base 'base'; } || fixture_ok=0
variant same "$R/README" '' 's/planted/planted, edited/' 'an unrelated edit' || fixture_ok=0
variant constant "$ops/dropout_mask_varies" .ml 's/16 distinct of 16/1 distinct of 16/' \
  'the dropout draws collapse to one value' || fixture_ok=0
variant known "$ops/shape_program_sweep" .ml \
  's/^  prerr_endline "KNOWN entry_a | %0 | \[2\] | \[1\]"$/&; prerr_endline "KNOWN entry_b | %1 | [3] | [1]"/' \
  'the listing gains a KNOWN line' || fixture_ok=0
variant failing "$ops/row_glb_reach_executed" .ml 's/(match Sys.getenv_opt "OCANNL_BACKEND" with Some v -> v | None -> "unset")$/&; exit 1/' \
  'a claim fails' || fixture_ok=0
variant noconfig "$ops/dune" '' '/copy_files/d' 'no ocannl_config beside the pins' || fixture_ok=0
variant liar "$cfg/ocannl_read_config" .ml 's/(match Sys.getenv_opt "OCANNL_BACKEND" with Some b -> b | None -> "unset")/"cuda"/' \
  'the reader resolves cuda' || fixture_ok=0
variant broken "$ops/dropout_mask_varies" .ml '$s/.*/let = broken/' 'a pin no longer compiles' || fixture_ok=0
git -C "$R" checkout -q base || fixture_ok=0
# Each variant is the one change it names: a sed that matched nothing leaves the tag on base's tree.
for t in same constant known failing noconfig liar broken; do
  [ "$(git -C "$R" rev-parse "$t^{tree}" 2>/dev/null)" != "$(git -C "$R" rev-parse "base^{tree}" 2>/dev/null)" ] ||
    fixture_ok=0
done
snapshot() {
  git -C "$R" rev-parse HEAD
  git -C "$R" status --porcelain --untracked-files=all
  git -C "$R" worktree list --porcelain
}
snapshot >"$TMP/before" 2>&1 || fixture_ok=0
export DRAW_PINS_FIXTURE_CLOCK=$TMP/clock

out="$TMP/out" err="$TMP/err"
run_with() { # SUBJECT ARG...: status in $rc, stdout in $out, stderr in $err
  local s=$1
  shift
  rc=0
  TMPDIR="$TMP/subject-tmp" harness_dune_colour "$s" -C "$R" "$@" >"$out" 2>"$err" || rc=$?
}
run() { run_with "$subject" "$@"; }
run_hooked() { # SUBJECT: base against constant, under a hook's view of the planted checkout
  rc=0
  (cd "$R" && GIT_DIR=$R/.git GIT_WORK_TREE=$R TMPDIR="$TMP/subject-tmp" \
    "$1" -C "$R" --base base --head constant) >"$out" 2>"$err" || rc=$?
}
expect_rc() { # LABEL WANT [STDERR-REASON]; exit 2 always needs its reason
  if [ "$rc" = "$2" ] &&
    { [ "$2" != 2 ] || { [ -n "${3:-}" ] && grep -qF -- "$3" "$err"; }; }; then
    report 0 "$1 exits $2${3:+: $3}"
  else report 1 "$1 exits $2${3:+: $3}" "exited $rc; stdout: $(head -n 12 "$out" | tr '\n' '|') stderr: $(tail -n 12 "$err" | tr '\n' '|')"
  fi
}
has() { # LABEL FILE FIXED-LINE: FILE carries exactly this line
  if grep -qxF -- "$3" "$2"; then report 0 "$1"
  else report 1 "$1" "no line '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  fi
}
lacks() { # LABEL FILE FIXED-TEXT: no line of FILE contains the text
  if grep -qF -- "$3" "$2"; then report 1 "$1" "a line carries '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
no_diff() { # LABEL: nothing on stdout
  if [ -s "$out" ]; then report 1 "$1" "$(head -n 8 "$out" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
untouched() { # the planted repository as the fixture left it, the subject's scratch removed
  snapshot >"$TMP/after" 2>&1
  if cmp -s "$TMP/before" "$TMP/after"; then report 0 "the planted repository is left as it was"
  else report 1 "the planted repository is left as it was" "$(diff "$TMP/before" "$TMP/after" | tr '\n' '|')"
  fi
  if [ -z "$(ls -A "$TMP/subject-tmp")" ]; then report 0 "the subject's scratch directory is removed"
  else report 1 "the subject's scratch directory is removed" "left: $(ls -A "$TMP/subject-tmp" | tr '\n' ' ')"
  fi
}
fixture() { # abandon the leg when the shared fixture is not what its checks assume
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted repository could not be built"; return 1; }
}
short() { git -C "$R" rev-parse --short=12 "$1"; }
clock() { cat "$DRAW_PINS_FIXTURE_CLOCK" 2>/dev/null || echo 0; }
# A copy of the subject with one line rewritten, beside the helpers it sources.
mutated() { # NAME FROM TO: prints the mutant's path
  mkdir -p "$TMP/$1" && cp "$script_dir/credential-env.sh" "$script_dir/opam-env.sh" "$TMP/$1/" &&
    harness_line_mutant "$subject" "$TMP/$1/draw-pins-diff.sh" "$2" "$3" &&
    chmod +x "$TMP/$1/draw-pins-diff.sh" && printf '%s' "$TMP/$1/draw-pins-diff.sh"
}

leg1() {
  fixture || return
  local before
  before=$(clock)
  run --base base --head same --out "$TMP/kept1"
  expect_rc "two revisions whose pins print the same" 0
  no_diff "no diff is printed"
  has "the dropout pin is SAME" "$err" 'draw-pins-diff: SAME     dropout_mask_varies (exit 0)'
  has "the reach pin is SAME" "$err" 'draw-pins-diff: SAME     row_glb_reach_executed (exit 0)'
  has "the sweep is SAME" "$err" 'draw-pins-diff: SAME     shape_program_sweep (exit 0)'
  has "the verdict counts the pins" "$err" \
    "draw-pins-diff: no difference between $(short base) and $(short same) over 3 pins (backend cc)"
  if [ "$(clock)" = "$((before + 2))" ]; then report 0 "the sweep ran once per side, under --list-known"
  else report 1 "the sweep ran once per side, under --list-known" "clock went from $before to $(clock)"
  fi
  has "the summary line is kept as printed" "$TMP/kept1/head/shape_program_sweep.stderr" \
    '(not part of the golden) 3 programs (1 branching): 2 agree, 1 known'
  lacks "the timing line is left out" "$TMP/kept1/head/shape_program_sweep.stderr" '(timing, not compared)'
  untouched
  local m
  m=$(mutated keeptiming "  sed '/^(timing, not compared) /d'" '  cat') ||
    { harness_abandon "cannot write the mutant that keeps the timing line"; return; }
  run_with "$m" --base base --head same
  expect_rc "the mutant that compares the wall time raw" 1
  has "reports the sweep as differing" "$err" 'draw-pins-diff: DIFFERS  shape_program_sweep (exit 0 at base, 0 at head)'
  untouched
  # Unset-locale startup guard (gh-ocannl-2484): the subject names a locale itself.
  rc=0
  env -u LANG -u LC_ALL TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" --base base --head same >"$out" 2>"$err" || rc=$?
  expect_rc "the same comparison under unset LANG and LC_ALL" 0
  untouched
}
harness_leg_run '1: identical pins exit 0 although the sweep wall time differs, and only its tagged line is left out' leg1

leg2() {
  fixture || return
  run --base base --head constant
  expect_rc "a seeded difference in a draw count" 1
  has "the diff names the dropout pin's stderr" "$out" \
    'diff -ru base/dropout_mask_varies.stderr head/dropout_mask_varies.stderr'
  has "with the base's count" "$out" '-seed 7: 16 distinct of 16 (not part of the golden)'
  has "and the head's" "$out" '+seed 7: 1 distinct of 16 (not part of the golden)'
  has "its header carries no timestamp" "$out" '--- base/dropout_mask_varies.stderr'
  has "the dropout pin DIFFERS" "$err" 'draw-pins-diff: DIFFERS  dropout_mask_varies (exit 0 at base, 0 at head)'
  has "the reach pin is SAME" "$err" 'draw-pins-diff: SAME     row_glb_reach_executed (exit 0)'
  has "the sweep is SAME" "$err" 'draw-pins-diff: SAME     shape_program_sweep (exit 0)'
  has "the verdict counts it" "$err" \
    "draw-pins-diff: 1 of 3 pins differ between $(short base) and $(short constant) (backend cc)"
  untouched
  # A hook's environment names the caller's checkout: the subject must neither move it nor build
  # the base twice (which would read SAME).
  run_hooked "$subject"
  expect_rc "the seeded difference under a hook's GIT_DIR and GIT_WORK_TREE" 1
  has "still names the dropout pin" "$err" 'draw-pins-diff: DIFFERS  dropout_mask_varies (exit 0 at base, 0 at head)'
  untouched
  local m caller_at
  m=$(mutated hooked 'unset $git_local_vars' ':') ||
    { harness_abandon "cannot write the mutant that keeps git's repository-local variables"; return; }
  run_hooked "$m"
  caller_at=$(git -C "$R" rev-parse HEAD)
  if [ "$rc" != 1 ] || [ "$caller_at" != "$(git -C "$R" rev-parse base)" ]; then
    report 0 "the mutant that keeps them misses the difference or moves the caller's checkout"
  else report 1 "the mutant that keeps them misses the difference or moves the caller's checkout" \
    "exit $rc, caller at $caller_at; stderr: $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  # Whatever the mutant did to the planted checkout, put it back for the legs after this one.
  git -C "$R" checkout -q -f base ||
    { harness_abandon "cannot restore the planted checkout after the mutant"; return; }
  git -C "$R" worktree prune
  untouched
}
harness_leg_run '2: the seeded difference (a draw count falling to 1) is reported, exit 1, naming that pin alone' leg2

leg3() {
  fixture || return
  run --base base --head known
  expect_rc "a listing that gains a KNOWN line" 1
  has "the new line is in the diff" "$out" '+KNOWN entry_b | %1 | [3] | [1]'
  has "the sweep DIFFERS" "$err" 'draw-pins-diff: DIFFERS  shape_program_sweep (exit 0 at base, 0 at head)'
  lacks "the summary line is unchanged: not removed" "$out" '-(not part of the golden) 3 programs'
  lacks "nor added" "$out" '+(not part of the golden) 3 programs'
  untouched
}
harness_leg_run '3: a change in the sweep listing is a difference' leg3

leg4() {
  fixture || return
  run --base base --head failing
  expect_rc "a pin whose claims fail with the same output" 1
  has "the status is in the diff" "$out" '+1'
  has "the reach pin DIFFERS by its status" "$err" \
    'draw-pins-diff: DIFFERS  row_glb_reach_executed (exit 0 at base, 1 at head)'
  untouched
}
harness_leg_run '4: a changed exit status is a difference, the pin still compared' leg4

leg5() {
  fixture || return
  rc=0
  OCANNL_BACKEND=cuda OCANNL_LOG_LEVEL=2 TMPDIR="$TMP/subject-tmp" \
    "$subject" -C "$R" --base base --head same --out "$TMP/kept5" >"$out" 2>"$err" || rc=$?
  expect_rc "a comparison under an ambient backend and setting" 0
  # The caller's environment may hold OCANNL_* variables of its own (a harness runner's): the
  # planted one must be among the names, and the replaced backend must not.
  if grep -qE '^draw-pins-diff: ambient settings removed:( [A-Za-z0-9_]+)* OCANNL_LOG_LEVEL( |$)' "$err" &&
    ! grep -qE '^draw-pins-diff: ambient settings removed:.* OCANNL_BACKEND( |$)' "$err"; then
    report 0 "the ambient setting is named as removed, the replaced backend is not"
  else report 1 "the ambient setting is named as removed, the replaced backend is not" "$(grep 'ambient' "$err" | tr '\n' '|')"
  fi
  has "the base's pins ran on cc, beside their config, without the ambient setting" \
    "$TMP/kept5/base/dropout_mask_varies.stdout" 'backend cc; config true; ambient unset'
  has "and the head's" "$TMP/kept5/head/dropout_mask_varies.stdout" 'backend cc; config true; ambient unset'
  untouched
  local m
  m=$(mutated nopin 'export OCANNL_BACKEND=$backend' ':') ||
    { harness_abandon "cannot write the mutant that pins no backend"; return; }
  run_with "$m" --base base --head same
  expect_rc "the mutant that pins no backend" 2 "draw-pins-diff: base: $(short base)'s configuration resolves backend 'unset' where 'cc' was pinned"
  untouched
}
harness_leg_run '5: the backend is pinned and the ambient settings removed on both sides' leg5

leg6() {
  fixture || return
  run --allow-non-ancestor --base noconfig --head base
  expect_rc "a base with no ocannl_config beside its pins" 2 \
    "draw-pins-diff: base: dune failed to build the pins, test/operations/ocannl_config or the configuration reader of $(short noconfig)"
  no_diff "and prints no diff"
  untouched
  run --base base --head liar
  expect_rc "a head whose configuration resolves another backend" 2 \
    "draw-pins-diff: head: $(short liar)'s configuration resolves backend 'cuda' where 'cc' was pinned"
  no_diff "and prints no diff"
  untouched
  run --base base --head broken
  expect_rc "a head whose pins do not build" 2 \
    "draw-pins-diff: head: dune failed to build the pins, test/operations/ocannl_config or the configuration reader of $(short broken)"
  no_diff "and prints no diff"
  untouched
}
harness_leg_run '6: a side without its config, resolving another backend, or not building is refused, exit 2' leg6

leg7() {
  fixture || return
  printf 'an uncommitted edit\n' >>"$R/README"
  run --base base
  expect_rc "a dirty checkout without --head" 2 \
    "has uncommitted changes, which a comparison of its HEAD commit would leave out"
  no_diff "and prints no diff"
  run --base base --head HEAD
  expect_rc "the same checkout with --head naming the commit" 0
  git -C "$R" checkout -q -- README || { harness_abandon "cannot restore the planted README"; return; }
  untouched
}
harness_leg_run '7: a dirty checkout is refused unless --head names the commit' leg7

leg8() {
  fixture || return
  run --head same
  expect_rc "no --base" 2 'draw-pins-diff: usage: tools/draw-pins-diff.sh'
  run --base no-such-revision --head same
  expect_rc "an unresolvable base" 2 'draw-pins-diff: --base does not resolve to a commit: no-such-revision'
  run --base base --head no-such-revision
  expect_rc "an unresolvable head" 2 'draw-pins-diff: --head does not resolve to a commit: no-such-revision'
  run -j 0 --base base
  expect_rc "a zero job count" 2 "draw-pins-diff: -j needs a positive count, not '0'"
  run --backend cuda --base base
  expect_rc "a backend option: the sweep runs on the CPU whatever is set, so cc is the only pin" 2 \
    "draw-pins-diff: unexpected argument '--backend'"
  run base same
  expect_rc "a bare revision" 2 "draw-pins-diff: unexpected argument 'base'"
  mkdir -p "$TMP/exists"
  run --out "$TMP/exists" --base base --head same
  expect_rc "an --out directory that exists" 2 "draw-pins-diff: --out $TMP/exists already exists"
  untouched
}
harness_leg_run '8: usage errors exit 2 before anything is built' leg8

leg9() {
  fixture || return
  mkdir -p "$TMP/caller"
  rc=0
  (cd "$TMP/caller" && TMPDIR="$TMP/subject-tmp" "$subject" -C "$R" --base base --head constant --out kept) \
    >"$out" 2>"$err" || rc=$?
  expect_rc "a comparison keeping its files under a relative --out" 1
  has "the base's pin output is kept under the caller's directory" \
    "$TMP/caller/kept/base/dropout_mask_varies.stdout" 'backend cc; config true; ambient unset'
  has "and the head's" "$TMP/caller/kept/head/dropout_mask_varies.stderr" \
    'seed 7: 1 distinct of 16 (not part of the golden)'
  if cmp -s "$TMP/caller/kept/pins.diff" "$out"; then report 0 "the kept diff is the one printed"
  else report 1 "the kept diff is the one printed" "$(diff "$TMP/caller/kept/pins.diff" "$out" | head -n 8 | tr '\n' '|')"
  fi
  untouched
  local m
  m=$(mutated relout '  out=$(CDPATH= cd -- "$out" && pwd) || die "cannot resolve $out"' '  :') ||
    { harness_abandon "cannot write the mutant that keeps --out relative"; return; }
  rc=0
  (cd "$TMP/caller" && TMPDIR="$TMP/subject-tmp" "$m" -C "$R" --base base --head constant --out kept-rel) \
    >"$out" 2>"$err" || rc=$?
  if grep -qxF 'backend cc; config true; ambient unset' "$TMP/caller/kept-rel/base/dropout_mask_varies.stdout" 2>/dev/null; then
    report 1 "the mutant that keeps --out relative loses the pins' output" "it kept: $(cat "$TMP/caller/kept-rel/base/dropout_mask_varies.stdout")"
  else report 0 "the mutant that keeps --out relative loses the pins' output"
  fi
  untouched
}
harness_leg_run '9: a relative --out keeps both sides and the diff under the caller, the pins running elsewhere' leg9

leg10() {
  fixture || return
  local before root m
  # Only constant changed a pin. Comparing the siblings directly charges same for that change.
  before=$(clock)
  run --base constant --head same
  expect_rc "a sibling base" 2 \
    "is not an ancestor of HEAD same ($(short same)); pass --merge-base to compare against their merge-base $(short base)"
  no_diff "a refused comparison prints no diff"
  if [ "$(clock)" = "$before" ]; then report 0 "the refusal precedes the sweep"
  else report 1 "the refusal precedes the sweep" "clock went from $before to $(clock)"
  fi
  untouched
  run --merge-base --base constant --head same
  expect_rc "the comparison from the fork" 0
  has "the resolution names both tips and their fork" "$err" \
    "draw-pins-diff: --merge-base: comparing with merge-base $(short base) (of constant $(short constant) and same $(short same))"
  has "the verdict names the fork" "$err" \
    "draw-pins-diff: no difference between $(short base) and $(short same) over 3 pins (backend cc)"
  untouched
  run --allow-non-ancestor --base constant --head same
  expect_rc "the direct comparison of siblings" 1
  has "only the direct comparison sees the dropout change" "$err" \
    'draw-pins-diff: DIFFERS  dropout_mask_varies (exit 0 at base, 0 at head)'
  untouched
  run --merge-base --allow-non-ancestor --base constant --head same
  expect_rc "both ancestry options" 2 "--merge-base and --allow-non-ancestor are mutually exclusive"
  root=$(git -C "$R" commit-tree 'base^{tree}' -m 'unrelated root') ||
    { harness_abandon "cannot create an unrelated root"; return; }
  run --base "$root" --head same
  expect_rc "unrelated histories by default" 2 "(no common ancestor)"
  run --merge-base --base "$root" --head same
  expect_rc "unrelated histories under --merge-base" 2 "share no common ancestor"
  untouched

  m=$(mutated noanc 'elif [ "$allow_non_ancestor" = 0 ]; then' 'elif false; then') ||
    { harness_abandon "cannot write the mutant without the ancestry guard"; return; }
  run_with "$m" --base constant --head same
  expect_rc "the mutant without the guard compares both tips" 1
  has "the mutant reports the base's dropout change" "$err" \
    'draw-pins-diff: DIFFERS  dropout_mask_varies (exit 0 at base, 0 at head)'
  untouched
}
harness_leg_run '10: a sibling base requires the merge base or an explicit direct comparison' leg10

leg11() {
  fixture || return
  local stub="$TMP/stub-git" bystander="$R/.git/worktrees/bystander"
  mkdir -p "$stub/nogit" "$stub/noadmin" "$bystander"
  printf '#!/bin/sh\ncase " $* " in *" --git-common-dir "*) exit 1 ;; esac\nexec "%s" "$@"\n' "$(command -v git)" >"$stub/nogit/git"
  printf '#!/bin/sh\ncase " $* " in *" --absolute-git-dir "* | *" worktree remove "*) exit 1 ;; esac\nexec "%s" "$@"\n' \
    "$(command -v git)" >"$stub/noadmin/git"
  chmod +x "$stub"/*/git
  PATH="$stub/nogit:$PATH" run --base broken --head broken
  expect_rc "a repository whose git directory cannot be read" 2 "cannot find $(cd "$R" && pwd -P)'s git directory"
  # Run from inside another worktree's registration: the current directory, taken for the
  # unreadable one of this run's worktree, would be removed as its registration.
  rc=$(cd "$bystander" && PATH="$stub/noadmin:$PATH" run --base broken --head broken && echo "$rc")
  expect_rc "a worktree whose git directory cannot be read" 2 "dune failed to build the pins"
  if [ -d "$bystander" ]; then report 0 "the registration the caller stands in is kept"
  else report 1 "the registration the caller stands in is kept" "removed: $bystander"
  fi
  # The run's own registration stays, for git to prune: nothing names it.
  git -C "$R" worktree prune
  untouched
}
harness_leg_run '11: a git directory git cannot name is refused, and is never taken for the current directory' leg11

finish
