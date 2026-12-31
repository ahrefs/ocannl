#!/usr/bin/env bash
# Refusal checks match literal reasons for the named fixture cases; they do not
# parse complete usage output or classify arbitrary diagnostics.
# Tests for tools/test-run.sh: the aliases a batch names -- unknown and disabled ones, sibling
# goldens, batches read from a file and `aliases PATH`.
#
#   tools/test-test-run-aliases.sh          # run every leg of this member
#   tools/test-test-run-aliases.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-aliases.sh --only '^94:'   # only the legs whose names match
#   tools/test-test-run-aliases.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-aliases.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
# affected-reads: test/operations/codegen_text_inventory.expected --only '^119:'
# affected-reads: test/operations/dune --only '^132:'
#
# Groups: #options (89, 120, 107, 103, 94, 132, 119), #hermetic (70).
#
# Legs:
# 107. capped single-test builds retain stderr before timeout, with plan boundaries.
#  89-90 sit after leg 79 (gh-ocannl-1448).
#  89. a `dune build` naming an alias dune does not know is ALIAS REFUSED
#      (exit 2) before the backends' resolution, the slot and dune's build --
#      under @ and @@, in its own directory or below it, at the root, and a
#      directory dune does not know beside a known one; known ones run, and
#      nothing past dune's `--` is asked about; `plan` says run would refuse
#      it and `repeat` runs no iteration; a listing that is not dune's leaves
#      the aliases to dune; and where a real dune is at hand, its own listing.
#      Where dune is made to color (CLICOLOR_FORCE=1), its escaped `Error`
#      tag reads as the plain one, from the fixture and from a real dune.
# 103. a named test's sibling goldens: `plan`, the launch and the digest name
#      each alias `runtest-NAME-VARIANT` with a golden `NAME-VARIANT[.*].expected`
#      of its own in the test's directory, under any per-test family, in the
#      directory a recursive operand found it; the batch reaches dune as given.
#      A variant with no golden, one the batch names, a variant named by itself
#      and an argv whose listing is not read say nothing, and mutants cutting
#      the golden test, its `.` or the batch's own names turn those probes red.
#  94. targeted batches (gh-ocannl-1740): `--targets-file` hands dune the
#      listed aliases after its own words (comments, blank lines, CRLF and
#      padding skipped; a relative file read from the caller's directory;
#      `build` by default; repeatable; a root `@@` operand; before dune's
#      `--`), and refuses, dune never invoked, an empty list, a line that is
#      not one `@` operand of alias-path characters (a trailing comma or
#      semicolon, a quoted alias: each named by its line, gh-ocannl-1308), a
#      missing file, a subcommand other than build, the option after the dune
#      arguments; repeat (plain, and --direct through fresh's operand check)
#      and bisect read the file too, and bisect wants a target from one side
#      (gh-ocannl-1797); `--cpu`/`--gpu` are refused pointing at the
#      slot; a refused `runtest-NAME` names the directory's `slow-NAME`, and a
#      refusal with no sibling names none; `aliases PATH...` lists a test's
#      aliases by family from dune's listing (a source, a golden, a variant, a
#      qualified golden by its longest test prefix, a directory, a dune file; a helper and an unknown directory exit 1 with
#      the rest listed; outside the worktree exit 2), and its output read
#      back as a targets file is the batch it lists.
# 132. `aliases X.ml` lists the per-test aliases of every rule that runs X.exe,
#      whatever they are called (gh-ocannl-3230), from this repository's own
#      `virtual_rejection_boundary` and its `--raise-every-row` rule, and names
#      on stderr each rule it leaves out.
# 119. the inventory GPU alias section is a targets file: comments stay, the next
#      heading stops extraction, EOF works, and uncommented prose is refused.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through renamed_dune

# ---------------------------------------------------------------------------
# Leg 89: an alias dune does not know is refused before the slot (gh-ocannl-1448)
# ---------------------------------------------------------------------------
# A misspelled per-test alias used to be found by dune itself, after the
# launch had resolved the batch's backends, taken the fleet's slot and probed
# the device. The fixture dune answers `dune show aliases` from a table, as
# dune 3.24 does (see its `show` branch), for a directory `al` with an alias of
# its own and a subdirectory `al/sub` with another; each probe runs under a
# GPU slot, so a check that came too late would show in the slot's calls, the
# reachability tool's (the backends' resolution) and dune's. The table empty
# -- an answer that is not dune's -- leaves every alias to dune. Where a real
# dune is at hand, the same refusals and acceptances against its own listing.
# Both, plain and under CLICOLOR_FORCE=1, whose escapes around dune's `Error`
# tag once made the answer inconclusive (gh-ocannl-1591).
leg_89() {
alias_label="an alias dune does not know is ALIAS REFUSED (exit 2) before the backends, the slot and dune's build; known ones, recursive or not, run"
alias_open_label="an answer that is not dune's leaves the aliases to dune"
alias_real_label="against a real dune: an unknown alias is refused, known ones run"
alias_detail=
alias_table=$TMP/alias-table
mkdir -p "$repeat_root/al/sub"
# `al/virt` has no dune file: a `(subdir ...)` stanza of al's, nested in
# another, behind a comment and through a quoted atom, gives it its rules;
# `al/alt` has a `dune-file`, the name a project may accept instead.
mkdir -p "$repeat_root/al/alt"
cat >"$repeat_root/al/dune" <<'DUNE'
; (subdir commented (rule (alias not_this)))
(rule (alias runtest-yes) (action (progn)))
(subdir "virt" (subdir inner (rule (alias vinner) (action (progn))))
 (rule (alias vdeep) (action (progn))))
DUNE
printf '(rule (alias deep) (action (progn)))\n' >"$repeat_root/al/sub/dune"
printf '(rule (alias altname) (action (progn)))\n' >"$repeat_root/al/alt/dune-file"
printf '%s\n' . 'al runtest-yes' 'al/alt altname' 'al/sub deep' 'al/virt vdeep' 'al/virt/inner vinner' >"$alias_table"
alias_probe() { # tag argv...: a run under a GPU slot, with the table answering
  REPEAT_TEST_ALIASES=$alias_table REPEAT_TEST_SHOW_CALLS=$TMP/$1.show slot_probe "$1" hold cuda cc "${@:2}"
  alias_reach=$(cat "$TMP/$1.reach")
}
: >"$TMP/alias-unknown.show"
alias_probe alias-unknown run build @al/runtest-no_such
{ [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ -z "$slot_calls" ] && [ -z "$alias_reach" ]; } ||
  alias_detail="unknown: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; slot calls: ${slot_calls:-<none>}; reach calls: ${alias_reach:-<none>}"
if [ -z "$alias_detail" ]; then
  case $argv_out in
    *"verdict: ALIAS REFUSED (dune knows no such alias; nothing ran) (exit 2)"*"alias refused: @al/runtest-no_such: neither al nor any directory below it defines an alias runtest-no_such"*) ;;
    *) alias_detail="unknown: digest: $argv_out" ;;
  esac
fi
# It asked for `al` first, then for the directories below it, the subdir
# stanzas' included.
[ -n "$alias_detail" ] || [ "$(cat "$TMP/alias-unknown.show")" = "al
al/alt al/sub al/virt al/virt/inner" ] || alias_detail="unknown: the listings asked for: $(tr '\n' '|' <"$TMP/alias-unknown.show")"
# Refused: one under @@ that only a subdirectory defines, one whose directory
# dune does not know (beside a known one: dune then answers with nothing but
# the error, and the known one is asked again), and a root one nothing defines.
for probe in "@@al/deep|al defines no alias deep" \
             "-j 2 --force @al/runtest-no_such|neither al nor any directory below it" \
             "@nowhere/x @al/runtest-yes|@nowhere/x: dune knows no directory nowhere" \
             "@./al//runtest-no_such|neither al nor any directory below it" \
             "@runtest-no_such|neither . nor any directory below it defines an alias runtest-no_such"; do
  [ -z "$alias_detail" ] || break
  alias_args=${probe%%|*} alias_want=${probe#*|}
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  alias_probe alias-refused run build $alias_args
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ -z "$slot_calls" ] &&
    grep -qF -- "alias refused: " <<<"$argv_out" && grep -qF -- "$alias_want" <<<"$argv_out"; } ||
    alias_detail="$alias_args: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; slot calls: ${slot_calls:-<none>}; digest: $argv_out"
  if [ -z "$alias_detail" ] && grep -q 'runtest-yes' <<<"$(grep 'alias refused' <<<"$argv_out")"; then
    alias_detail="$alias_args: a known alias was refused too: $argv_out"
  fi
done
# Where dune is made to color (CLICOLOR_FORCE=1, which setup-ocaml exports
# job-wide), its `Error` tag comes wrapped in escapes, and the answer is as
# conclusive as the plain one (gh-ocannl-1591): both, whatever the ambient
# setting.
for alias_color in 1 0; do
  [ -z "$alias_detail" ] || break
  CLICOLOR_FORCE=$alias_color alias_probe alias-color run build @nowhere/x @al/runtest-yes
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ -z "$slot_calls" ] &&
    [ "$(grep -c '^alias refused: ' <<<"$argv_out")" = 1 ] &&
    grep -qF -- "alias refused: @nowhere/x: dune knows no directory nowhere" <<<"$argv_out"; } ||
    alias_detail="CLICOLOR_FORCE=$alias_color @nowhere/x @al/runtest-yes: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; slot calls: ${slot_calls:-<none>}; digest: $argv_out"
done
# Known: in its own directory, under @@ and @, below it, at the root, and
# past dune's own `--` nothing is asked about; nor where an option the check
# does not know may change dune's alias set (a profile), or the operand names
# a build context (`@_build/default/...`): those are dune's to judge.
for probe in "@al/runtest-yes" "@@al/runtest-yes" "@al/deep" "@deep" "@al/sub/deep @@al/sub/deep" "@al/./deep" \
             "@./al/runtest-yes" "@al/runtest-yes -- @not/asked" \
             "--profile release @al/runtest-no_such" "@_build/default/al/runtest-no_such" \
             "@al/vdeep" "@vinner" "@al/altname" "--build-dir=out @out/default/al/runtest-no_such"; do
  [ -z "$alias_detail" ] || break
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  alias_probe alias-known run build $probe
  alias_cmd="build $probe"
  case $probe in @al/runtest-yes | @@al/runtest-yes | @_build/default/al/runtest-no_such) alias_cmd="build --no-buffer $probe" ;; esac
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "$alias_cmd" ] &&
    [ "$(grep -c '' <<<"$slot_calls")" = 1 ]; } ||
    alias_detail="$probe: exit $argv_rc (want 0); dune calls: ${argv_calls:-<none>}; slot calls: ${slot_calls:-<none>}; digest: $argv_out"
done
# `plan` says run would refuse, and a `repeat` runs no iteration.
if [ -z "$alias_detail" ]; then
  alias_probe alias-plan plan build @al/runtest-no_such
  case $argv_out in
    *"aliases: run would refuse this batch (ALIAS REFUSED, exit 2)"*"@al/runtest-no_such: neither al"*) ;;
    *) alias_detail="plan: exit $argv_rc; output: $argv_out" ;;
  esac
fi
if [ -z "$alias_detail" ]; then
  REPEAT_TEST_ALIASES=$alias_table repeat_probe alias-repeat stable 2 build @al/runtest-no_such
  { [ "$repeat_rc" = 2 ] && [ -z "$(cat "$TMP/alias-repeat.calls")" ] &&
    grep -qF "ALIAS REFUSED: @al/runtest-no_such" <<<"$repeat_out"; } ||
    alias_detail="repeat: exit $repeat_rc (want 2); dune calls: $(cat "$TMP/alias-repeat.calls"); output: $repeat_out"
fi
# A tree the census cannot list completely leaves the whole batch to dune
# before any query, even an @@ miss in the operand's own directory: a dune file
# the reader cannot read (unbalanced, or holding a `#|` or `#;`, which dune
# versions read differently), or one importing another file anywhere -- a
# `dynamic_include`, which loading its directory would build, or a static
# `include`, which can import one -- also behind a comment or as a quoted head.
for probe in "unread|(rule (alias odd)" "block|(rule (action (run echo #|x)))" \
             "include|(subdir x (include rules.inc))" "dynamic|(subdir x (dynamic_include gen/rules.inc))" \
             "commented|(; a comment
 dynamic_include gen/rules.inc)" "quoted|(\"include\" rules.inc)"; do
  [ -z "$alias_detail" ] || break
  mkdir -p "$repeat_root/al/odd"
  printf '%s\n' "${probe#*|}" >"$repeat_root/al/odd/dune"
  alias_probe "alias-${probe%%|*}" run build @al/runtest-no_such
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build --no-buffer @al/runtest-no_such" ]; } ||
    alias_detail="${probe%%|*} below: exit $argv_rc (want 0); dune calls: ${argv_calls:-<none>}; digest: $argv_out"
  if [ -z "$alias_detail" ]; then
    alias_want=0
    : >"$TMP/alias-${probe%%|*}-own.show"
    alias_probe "alias-${probe%%|*}-own" run build @@al/runtest-no_such
    [ "$argv_rc" = "$alias_want" ] || alias_detail="${probe%%|*} below, @@: exit $argv_rc (want $alias_want): $argv_out"
    [ -n "$alias_detail" ] || [ ! -s "$TMP/alias-${probe%%|*}-own.show" ] ||
      alias_detail="${probe%%|*} below: dune was asked for a listing: $(cat "$TMP/alias-${probe%%|*}-own.show")"
  fi
  rm -rf "$repeat_root/al/odd"
done
if [ -z "$alias_detail" ]; then report 0 "$alias_label"; else report 1 "$alias_label" "$alias_detail"; fi
# The fixture dune with no table prints nothing for the listing: not dune's
# answer, so the check decides nothing and dune runs the batch.
slot_probe alias-open hold cuda cc run build @al/runtest-no_such
if [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build --no-buffer @al/runtest-no_such" ]; then
  report 0 "$alias_open_label"
else
  report 1 "$alias_open_label" "exit $argv_rc (want 0); dune calls: ${argv_calls:-<none>}; digest: $argv_out"
fi
rm -rf "$repeat_root/al"
# A real dune's listing, in a project of its own: the format the check reads
# is dune's, not only the fixture's.
alias_real=
! harness_real_dune || alias_real=$harness_dune
if [ -z "$alias_real" ]; then
  skip "$alias_real_label" "$harness_dune_absent"
else
  alias_root=$TMP/alias-real
  mkdir -p "$alias_root/tools" "$alias_root/scripts" "$alias_root/al/sub"
  cp "$SRC" "$alias_root/tools/test-run.sh"
  if ! stage_sourced "$alias_root"; then
    report 1 "$alias_real_label" "cannot stage what test-run.sh sources: $stage_error"
  else
    printf '(lang dune 3.20)\n' >"$alias_root/dune-project"
    printf '(rule (alias runtest-yes) (action (progn)))\n(subdir virt (rule (alias vdeep) (action (progn))))\n' \
      >"$alias_root/al/dune"
    printf '(rule (alias deep) (action (progn)))\n' >"$alias_root/al/sub/dune"
    # A checkout, so the directories come from git's listing, one of them under
    # a name git quotes unless asked for it verbatim (Codex review round 5).
    mkdir -p "$alias_root/al/café"
    printf '(rule (alias cafealias) (action (progn)))\n' >"$alias_root/al/café/dune"
    GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -C "$alias_root" init -q
    alias_real_detail=
    alias_real_run() { # tag color argv...: CLICOLOR_FORCE set to the color, whatever the ambient one
      local rc=0
      (cd "$alias_root" && export CLICOLOR_FORCE="$2" && PATH=$(dirname "$alias_real"):$PATH \
        OCANNL_TOOL_TEST_RUNS=$TMP/$1-runs tools/test-run.sh run "${@:3}") >"$TMP/$1.out" 2>&1 || rc=$?
      alias_real_rc=$rc
    }
    # Each probe plain and where dune is made to color, its `Error` tag then
    # wrapped in escapes (gh-ocannl-1591).
    for probe in "2|build @al/runtest-no_such @al/deep|alias refused: @al/runtest-no_such: neither al" \
                 "2|build @@al/deep|alias refused: @@al/deep: al defines no alias deep" \
                 "2|build @nowhere/x @al/runtest-yes|alias refused: @nowhere/x: dune knows no directory nowhere" \
                 "0|build @al/deep @@al/runtest-yes @deep @al/vdeep @vdeep @al/cafealias|verdict: pass"; do
      IFS='|' read -r want args text <<<"$probe"
      for alias_color in 0 1; do
        # shellcheck disable=SC2086 # the probe's operands, split on purpose
        alias_real_run alias-real "$alias_color" $args
        { [ "$alias_real_rc" = "$want" ] && grep -qF -- "$text" "$TMP/alias-real.out"; } ||
          { alias_real_detail="CLICOLOR_FORCE=$alias_color $args: exit $alias_real_rc (want $want): $(tr '\n' '|' <"$TMP/alias-real.out")"; break 2; }
        [ "$want" = 0 ] || [ "$(grep -c '^alias refused: ' "$TMP/alias-real.out")" = 1 ] ||
          { alias_real_detail="CLICOLOR_FORCE=$alias_color $args: not exactly one refusal: $(tr '\n' '|' <"$TMP/alias-real.out")"; break 2; }
      done
    done
    if [ -z "$alias_real_detail" ]; then report 0 "$alias_real_label"; else report 1 "$alias_real_label" "$alias_real_detail"; fi
  fi
fi
}
harness_leg_run '89: an alias dune does not know is refused before the slot #options' leg_89

# Real Dune distinguishes disabled generated aliases (absent) from disabled
# explicit rule aliases (listed, but empty). Both must be counted skips.
leg_120() {
  shared_through renamed_dune
  local label="backend-disabled aliases are loud skips; all-disabled and typos refuse" real root rc detail= args want text run probe
  if ! harness_real_dune; then skip "$label" "$harness_dune_absent"; return; fi
  real=$harness_dune root=$TMP/disabled-real
  mkdir -p "$root/tools" "$root/scripts" "$root/al/sub" "$root/al/unmodeled/source" "$root/deleted"
  cp "$SRC" "$root/tools/test-run.sh"
  stage_sourced "$root" || { harness_abandon "$stage_error"; return; }
  printf '(lang dune 3.20)\n' >"$root/dune-project"
  printf 'let () = ()\n' >"$root/al/gentest.ml"
  cat >"$root/al/dune" <<'DUNE'
(test (name gentest) (enabled_if (<> %{env:OCANNL_BACKEND=cc} metal)))
(rule (alias explicit) (enabled_if (<> %{env:OCANNL_BACKEND=cc} metal)) (action (progn)))
(rule (alias active) (action (progn)))
(rule (alias runtest-active) (action (progn)))
(rule (alias boolean) (enabled_if (and (not (= %{env:OCANNL_BACKEND=cc} cc)) (or false false))) (action (progn)))
(rule (alias unknown) (enabled_if (= %{env:ANOTHER=true} true)) (action (progn)))
(rule (alias shared) (enabled_if (<> %{env:OCANNL_BACKEND=cc} metal)) (action (progn)))
DUNE
  printf '(rule (alias shared) (action (progn)))\n' >"$root/al/sub/dune"
  printf 'payload\n' >"$root/al/unmodeled/source/input.txt"
  cat >"$root/al/unmodeled/dune" <<'DUNE'
(rule (alias also) (enabled_if false) (action (progn)))
(copy_files (alias also) (files source/*.txt))
DUNE
  # A deleted tracked dune file must be filtered out of BOTH readers.
  printf '(rule (alias stale) (action (progn)))\n' >"$root/deleted/dune"
  GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -C "$root" init -q
  git -C "$root" add deleted/dune
  rm -f "$root/deleted/dune"
  for args in '0|@al/runtest-gentest @al/explicit @al/active|disabled aliases skipped: 2' \
              '2|@al/runtest-gentest @al/explicit|nothing ran' \
              '2|@al/runtest-gentest @al/typo @al/active|alias refused: @al/typo' \
              '0|@al/shared|verdict: pass' \
              '2|@al/explicit|disabled aliases skipped: 1' \
              '0|@al/boolean @al/active|disabled aliases skipped: 1' \
              '0|@al/unknown|verdict: pass' \
              '0|@al/unmodeled/also|verdict: pass' \
              '0|--diff-command @al/explicit @al/active @al/explicit|disabled aliases skipped: 1'; do
    IFS='|' read -r want args text <<<"$args"
    rc=0
    # shellcheck disable=SC2086 # these fixture operands intentionally split
    (cd "$root" && PATH="$(dirname "$real"):$PATH" OCANNL_BACKEND=metal \
      OCANNL_TOOL_TEST_RUNS="$TMP/disabled-runs" "${BASH:-bash}" tools/test-run.sh run build $args -j 1) >"$TMP/disabled.out" 2>&1 || rc=$?
    if [ "$rc" != "$want" ] || ! grep -qF "$text" "$TMP/disabled.out"; then
      detail="$args: exit $rc, wanted $want / $text: $(cat "$TMP/disabled.out")"; break
    fi
    if [ "$want" = 0 ] && [ "$args" = '@al/runtest-gentest @al/explicit @al/active' ]; then
      run=$(sed -n 's|^log: *\(.*\)/log$|\1|p' "$TMP/disabled.out")
      if [ "$(cat "$run/disabled-alias-count")" != 2 ] ||
         [ "$(cat "$run/disabled-aliases")" != "$(printf '@al/explicit\n@al/runtest-gentest')" ] ||
         ! grep -qF 'disabled alias skipped: @al/explicit' "$TMP/disabled.out" ||
         ! grep -qF 'disabled alias skipped: @al/runtest-gentest' "$TMP/disabled.out" ||
         grep -q 'gentest\|explicit' "$run/cmd"; then
        detail="skip names/count/record or executed command incorrect: $(cat "$TMP/disabled.out")"; break
      fi
    fi
    if [ "$args" = @al/unmodeled/also ] &&
       { grep -q 'disabled alias' "$TMP/disabled.out" || [ ! -f "$root/_build/default/al/unmodeled/input.txt" ]; }; then
      detail="an unmodeled active owner was skipped: $(cat "$TMP/disabled.out")"; break
    fi
    if [ "$args" = '--diff-command @al/explicit @al/active @al/explicit' ]; then
      run=$(sed -n 's|^log: *\(.*\)/log$|\1|p' "$TMP/disabled.out")
      if ! grep -qF 'build --diff-command @al/explicit @al/active' "$run/cmd"; then
        detail="an alias-shaped option value was removed: $(cat "$run/cmd")"; break
      fi
    fi
  done
  if [ -z "$detail" ]; then
    rc=0
    (cd "$root" && PATH="$(dirname "$real"):$PATH" OCANNL_BACKEND=cc \
      OCANNL_TOOL_TEST_RUNS="$TMP/disabled-cc-runs" "${BASH:-bash}" tools/test-run.sh run build \
      @al/runtest-gentest @al/explicit -j 1) >"$TMP/disabled-cc.out" 2>&1 || rc=$?
    if [ "$rc" != 0 ] || grep -q 'disabled alias' "$TMP/disabled-cc.out"; then
      detail="cc aliases must run without skips: $(cat "$TMP/disabled-cc.out")"
    fi
  fi
  for probe in '2|repeat 2 build @al/explicit @al/active|disabled alias batch' \
               '2|repeat 2 build @al/explicit @al/typo|dune knows no such alias' \
               '2|fresh @al/runtest-gentest @al/runtest-active|disabled alias batch' \
               '0|plan build @al/explicit @al/active|disabled aliases skipped: 1'; do
    [ -z "$detail" ] || break
    IFS='|' read -r want args text <<<"$probe"
    rc=0
    # shellcheck disable=SC2086 # the fixture command intentionally splits
    (cd "$root" && PATH="$(dirname "$real"):$PATH" OCANNL_BACKEND=metal \
      OCANNL_TOOL_TEST_RUNS="$TMP/disabled-lifecycle-runs" "${BASH:-bash}" tools/test-run.sh $args) \
      >"$TMP/disabled-lifecycle.out" 2>&1 || rc=$?
    case $args in
      repeat*)
        (cd "$root" && PATH="$(dirname "$real"):$PATH" \
          OCANNL_TOOL_TEST_RUNS="$TMP/disabled-lifecycle-runs" "${BASH:-bash}" tools/test-run.sh wait last) \
          >>"$TMP/disabled-lifecycle.out" 2>&1 || : ;;
    esac
    if [ "$rc" != "$want" ] || ! grep -qF "$text" "$TMP/disabled-lifecycle.out"; then
      detail="$args: exit $rc, wanted $want / $text: $(cat "$TMP/disabled-lifecycle.out")"
    fi
  done
  if [ -z "$detail" ]; then
    rc=0
    (cd "$root" && export PATH="$(dirname "$real"):$PATH" OCANNL_BACKEND=metal \
      OCANNL_TOOL_TEST_RUNS="$TMP/disabled-start-runs" &&
      "${BASH:-bash}" tools/test-run.sh start build @al/explicit @al/active &&
      "${BASH:-bash}" tools/test-run.sh wait last) >"$TMP/disabled-start.out" 2>&1 || rc=$?
    if [ "$rc" != 0 ] || ! grep -qF 'disabled alias skipped: @al/explicit' "$TMP/disabled-start.out" ||
       ! grep -qF 'disabled aliases skipped: 1' "$TMP/disabled-start.out"; then
      detail="start/wait lost its skip digest: $(cat "$TMP/disabled-start.out")"
    fi
  fi
  if [ -z "$detail" ]; then report 0 "$label"; else report 1 "$label" "$detail"; fi
}
harness_leg_run '120: backend-disabled aliases skip without voiding a mixed batch #options' leg_120

# Real-Dune cap diagnostics are independent of the alias-refusal leg.
leg_107() {
shared_through renamed_dune
stderr_real_label="capped stderr: real-Dune plans and cap kills keep the diagnostic line"
if ! harness_real_dune; then
  skip "$stderr_real_label" "$harness_dune_absent"
  return
fi
stderr_real=$harness_dune stderr_root=$TMP/stderr-real
stderr_failures=$failures stderr_skipped=$skipped
mkdir -p "$stderr_root/tools" "$stderr_root/scripts" "$stderr_root/al" "$stderr_root/t"
cp "$SRC" "$stderr_root/tools/test-run.sh"
if ! stage_sourced "$stderr_root"; then
  harness_abandon "cannot stage what test-run.sh sources: $stage_error"
  return
fi
printf '(lang dune 3.20)\n' >"$stderr_root/dune-project"
printf '(rule (alias runtest-yes) (action (progn)))\n(rule (alias deep) (action (progn)))\n' >"$stderr_root/al/dune"
# The default run cap streams a simple per-test build. Broader or
# unfamiliar commands, explicit buffering policy, and lifted caps do not
# get an injected flag. These expected commands are independent cases.
for probe in \
  '30|build @al/runtest-yes -j 4 --force|build --no-buffer @al/runtest-yes -j 4 --force' \
  '30|build @@al/runtest-yes -j2|build --no-buffer @@al/runtest-yes -j2' \
  '30|build @al/runtest-yes @al/deep|build @al/runtest-yes @al/deep' \
  '30|build @al/deep|build @al/deep' \
  '30|build --profile release @al/runtest-yes|build --profile release @al/runtest-yes' \
  '30|build @al/runtest-yes --auto-promote|build @al/runtest-yes --auto-promote' \
  '30|build @al/runtest-yes --stop-on-first-error|build @al/runtest-yes --stop-on-first-error' \
  '30|build --no-buffer @al/runtest-yes|build --no-buffer @al/runtest-yes' \
  '0|build @al/runtest-yes|build @al/runtest-yes'; do
  IFS='|' read -r stderr_cap stderr_argv stderr_want <<<"$probe"
  stderr_rc=0
  # shellcheck disable=SC2086 # the case's Dune argv, split deliberately
  (cd "$stderr_root" && PATH=$(dirname "$stderr_real"):$PATH \
    OCANNL_TOOL_TEST_RUNS=$TMP/stderr-plan-runs tools/test-run.sh plan \
    --cap "$stderr_cap" --test-cap 0 $stderr_argv) >"$TMP/stderr-plan.out" 2>&1 || stderr_rc=$?
  if [ "$stderr_rc" = 0 ] && grep -qxF "command: dune $stderr_want" "$TMP/stderr-plan.out"; then
    report 0 "capped stderr plan: cap=$stderr_cap $stderr_argv"
  else
    report 1 "capped stderr plan: cap=$stderr_cap $stderr_argv" "exit $stderr_rc: $(cat "$TMP/stderr-plan.out")"
  fi
done
# Real Dune buffers a live action's stderr by default. Both cap paths
# must retain evidence written before the action is killed, not just
# report the timeout. Use a per-test alias, as diagnostic runs do.
printf '(rule (alias runtest-stderr) (action (run perl -e "print STDERR qq(CAPPED_STDERR_EVIDENCE\\n); open my $f, q(>), $ENV{STDERR_READY} or die $!; close $f; sleep 60")))\n' >"$stderr_root/t/dune"
for stderr_cap in run test; do
  stderr_label="capped stderr: $stderr_cap cap retains the killed action's evidence and timeout verdict"
  # The watcher itself switches off where ps lacks these columns (Git
  # Bash). Do not leave its cap-disabled fixture sleeping for a minute.
  if [ "$stderr_cap" = test ] && ! ps -A -o pid= -o ppid= -o etime= -o comm= 2>/dev/null |
      awk -v pid="$$" '$1 == pid && NF >= 4 { found=1 } END { exit !found }'; then
    skip "$stderr_label" "ps cannot list this host's processes for the per-test watcher"
    continue
  fi
  stderr_rc=0
  stderr_caps=(--cap 8 --test-cap 0)
  [ "$stderr_cap" != test ] || stderr_caps=(--cap 0 --test-cap 2)
  (cd "$stderr_root" && PATH=$(dirname "$stderr_real"):$PATH \
    OCANNL_TOOL_TEST_RUNS=$TMP/stderr-$stderr_cap-runs STDERR_READY=$TMP/stderr-$stderr_cap.ready \
    tools/test-run.sh run "${stderr_caps[@]}" build @t/runtest-stderr -j 1) \
    >"$TMP/stderr-$stderr_cap.out" 2>&1 || stderr_rc=$?
  stderr_dir=$(OCANNL_TOOL_TEST_RUNS=$TMP/stderr-$stderr_cap-runs \
    "$stderr_root/tools/test-run.sh" paths run last 2>/dev/null)
  # -x is load-bearing: the watcher's command echo also contains the marker.
  if [ ! -f "$TMP/stderr-$stderr_cap.ready" ]; then
    report 1 "$stderr_label" "action never started before the cap (exit $stderr_rc; run $stderr_dir)"
  elif [ "$stderr_rc" = 142 ] && grep -qxF CAPPED_STDERR_EVIDENCE "$stderr_dir/log" &&
     grep -qF TIMEOUT "$TMP/stderr-$stderr_cap.out"; then
    report 0 "$stderr_label"
  else
    report 1 "$stderr_label" "exit $stderr_rc; run $stderr_dir; $(tail -n 12 "$stderr_dir/log")"
  fi
done
if [ "$failures" = "$stderr_failures" ] && [ "$skipped" = "$stderr_skipped" ]; then
  report 0 "$stderr_real_label"
fi
}
harness_leg_run '107: capped single-test builds retain stderr before timeout #options' leg_107

# ---------------------------------------------------------------------------
# Leg 103: a named test's sibling goldens are named, and never added to the batch
# ---------------------------------------------------------------------------
# `runtest-NAME` does not reach `runtest-NAME-VARIANT`: promoting after a run
# naming only NAME left two goldens stale, which only CI showed. Directory `sb`
# holds the test `t` with two siblings (one an `.ll.expected`), a variant with no
# golden, a golden with no alias and an alias a golden's name merely extends; `q`
# with a golden-less variant only; `s` under slow; `sb/deep` a test only a
# recursive operand finds.
leg_103() {
sib_label="plan, the launch and the digest name a test's sibling goldens, and dune gets the same targets"
sib_quiet_label="a variant with no golden, one the batch names, and a listing not read say nothing"
sib_control_label="negative controls: the golden test, its stem's dot and the batch's own names decide the note"
sib_note=$(sed -n "s/^alias_siblings_label='\(.*\)'$/\1/p" "$SRC")
[ -n "$sib_note" ] || { harness_abandon "no alias_siblings_label in $SRC"; return; }
sib_table=$TMP/sib-table
mkdir -p "$repeat_root/sb/deep"
printf '(rule (alias runtest-t) (action (progn)))\n' >"$repeat_root/sb/dune"
printf '(rule (alias runtest-d) (action (progn)))\n' >"$repeat_root/sb/deep/dune"
for f in t t-own t-ll.ll t-orphan s-own deep/d deep/d-own; do : >"$repeat_root/sb/$f.expected"; done
printf '%s\n' . 'sb runtest-t' 'sb runtest-t-own' 'sb runtest-t-ll' 'sb runtest-t-bare' 'sb runtest-t-ow' \
  'sb runtest-q' 'sb runtest-q-bare' 'sb slow-s' 'sb slow-s-own' 'sb/deep runtest-d' 'sb/deep runtest-d-own' >"$sib_table"
sib_probe() { REPEAT_TEST_ALIASES=$sib_table argv_probe "$@"; }
sib_detail=
for probe in "@@sb/runtest-t|@sb/runtest-t: @sb/runtest-t-ll @sb/runtest-t-own" \
             "@@sb/runtest-t @@sb/runtest-t-own|@sb/runtest-t: @sb/runtest-t-ll" \
             "@sb/runtest-d|@sb/deep/runtest-d: @sb/deep/runtest-d-own" \
             "@@sb/slow-s|@sb/slow-s: @sb/slow-s-own"; do
  IFS='|' read -r args want <<<"$probe"
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  sib_probe sib-run run build $args
  sib_cmd="build --no-buffer $args"
  case $args in *" "*) sib_cmd="build $args" ;; esac
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "$sib_cmd" ]; } ||
    { sib_detail="run $args: exit $argv_rc; dune calls: ${argv_calls:-<none>}"; break; }
  grep -qxF -- "$sib_note: $want" <<<"$argv_out" ||
    { sib_detail="run $args: the digest does not carry '$want': $argv_out"; break; }
  grep -qxF -- "test-run: $sib_note: $want" <<<"$argv_err" ||
    { sib_detail="run $args: the launch does not carry '$want': $argv_err"; break; }
  [ "$(cat "$argv_dir/sibling-goldens" 2>/dev/null)" = "$want" ] ||
    { sib_detail="run $args: sibling-goldens: $(cat "$argv_dir/sibling-goldens" 2>/dev/null)"; break; }
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  sib_probe sib-plan plan build $args
  { grep -qxF -- "$sib_note:" <<<"$argv_out" && grep -qxF -- "  $want" <<<"$argv_out"; } ||
    { sib_detail="plan $args: exit $argv_rc: $argv_out"; break; }
done
if [ -z "$sib_detail" ]; then report 0 "$sib_label"; else report 1 "$sib_label" "$sib_detail"; fi

sib_detail=
for args in "@@sb/runtest-q" "@@sb/runtest-t @@sb/runtest-t-own @@sb/runtest-t-ll" "@sb/runtest-d @sb/runtest-d-own" \
            "@@sb/runtest-t-own" "--profile release @@sb/runtest-t"; do
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  sib_probe sib-quiet run build $args
  { [ "$argv_rc" = 0 ] && [ ! -e "$argv_dir/sibling-goldens" ] &&
    ! grep -qF -- "$sib_note" <<<"$argv_out$argv_err"; } ||
    { sib_detail="$args: exit $argv_rc; digest: $argv_out; stderr: $argv_err"; break; }
done
if [ -z "$sib_detail" ]; then report 0 "$sib_quiet_label"; else report 1 "$sib_quiet_label" "$sib_detail"; fi

sib_detail=
for probe in 'next unless grep { index($_, $stem) == 0 } @{ goldens($at) };|@@sb/runtest-q|runtest-q-bare' \
             'substr($alias, length("$name-")) . ".";|@@sb/runtest-t|runtest-t-ow ' \
             'next if grep { $_->[2] eq $alias && at_covers($_, $at) } @op;|@@sb/runtest-t @@sb/runtest-t-own @@sb/runtest-t-ll|runtest-t-ll'; do
  IFS='|' read -r from args want <<<"$probe"
  case $from in
    substr*) to='substr($alias, length("$name-"));' ;;
    *) to= ;;
  esac
  SIB_FROM=$from SIB_TO=$to perl -pe 's/\Q$ENV{SIB_FROM}\E/$ENV{SIB_TO}/' "$SRC" >"$repeat_root/tools/test-run.sh"
  if cmp -s "$SRC" "$repeat_root/tools/test-run.sh"; then
    sib_detail="the mutation matched nothing in $SRC: $from"
    break
  fi
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  sib_probe sib-mutant run build $args
  grep -F -- "$sib_note" <<<"$argv_err" | grep -qF -- "$want" ||
    sib_detail="the mutant '$from' said nothing of $want: $argv_err"
  [ -z "$sib_detail" ] || break
done
cp "$SRC" "$repeat_root/tools/test-run.sh"
if [ -z "$sib_detail" ]; then report 0 "$sib_control_label"; else report 1 "$sib_control_label" "$sib_detail"; fi
}
harness_leg_run '103: a named test'\''s sibling goldens are named, never added to the batch #options' leg_103

tf_aliases() { # TABLE TAG argv...: `aliases` against the table, from the fixture root
  local table=$1 tag=$2
  shift 2
  tf_rc=0
  (cd "$repeat_root" && REPEAT_TEST_ALIASES=$table PATH=$repeat_bin:$PATH \
    OCANNL_TOOL_TEST_RUNS=$TMP/tf-aliases-runs tools/test-run.sh aliases "$@") \
    >"$TMP/$tag.out" 2>"$TMP/$tag.err" || tf_rc=$?
  tf_out=$(cat "$TMP/$tag.out") tf_err=$(cat "$TMP/$tag.err")
}

# ---------------------------------------------------------------------------
# Leg 94: targeted batches from a file, and a test's aliases by family
# (gh-ocannl-1740)
# ---------------------------------------------------------------------------
# A 75-alias batch once had to go through a wrapper script because the
# caller's shell expansion of the list was refused, and a batch built from the
# files a change touched asked for `runtest-NAME` where NAME was a `@slow`
# member. Every refusal here is asserted with dune's calls empty: "runs
# nothing" is what makes the exit 2 a usage verdict.
leg_94() {
tf_label="--targets-file: the listed aliases reach dune after its own words; bad lists are refused before dune"
tf_cpu_label="--cpu/--gpu are refused before dune, pointing at the fleet slot"
tf_hint_label="a refused runtest-NAME names the directory's slow-NAME; no sibling, no hint"
tf_aliases_label="aliases: a test's per-test aliases by family, from dune's listing, readable back as a targets file"
tf_detail=
tf_dir=$TMP/targets
mkdir -p "$tf_dir/sub"
printf '# a comment\n\n  @x/runtest-a  \r\n@x/slow-b\r\n# trailing\n' >"$tf_dir/list.txt"
printf '@y/train-c\n' >"$tf_dir/sub/more.txt"
printf '@@runtest-d\n@x/runtest-e+f\n' >"$tf_dir/root.txt"
# Accepted: argv order, default subcommand, a relative file, two files, a
# root `@@` operand, a `+` in a name (which dune's alias listing can hold),
# and placement before dune's own `--`.
for probe in "with-opts|run --targets-file $tf_dir/list.txt build -j 2|build -j 2 @x/runtest-a @x/slow-b" \
             "root|run --targets-file $tf_dir/root.txt build|build @@runtest-d @x/runtest-e+f" \
             "default|run --targets-file $tf_dir/list.txt|build @x/runtest-a @x/slow-b" \
             "two|start --targets-file $tf_dir/list.txt --targets-file $tf_dir/sub/more.txt build|build @x/runtest-a @x/slow-b @y/train-c" \
             "sep|run --targets-file $tf_dir/sub/more.txt build @w -- @after|build @w @y/train-c -- @after" \
             "relative|run --targets-file more.txt build|build --no-buffer @y/train-c"; do
  IFS='|' read -r tag args want <<<"$probe"
  tf_old=$PWD
  [ "$tag" != relative ] || cd "$tf_dir/sub" || { harness_abandon "cannot enter $tf_dir/sub"; return; }
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe "tf-$tag" $args
  cd "$tf_old" || { harness_abandon "cannot return to $tf_old"; return; }
  if [ "$tag" = two ] && [ "$argv_rc" = 0 ]; then
    # `start` detaches: its dune runs after the launcher reports.
    OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-tf-two "$repeat_root/tools/test-run.sh" wait last --timeout 60 >/dev/null 2>&1
    argv_calls=$(cat "$TMP/tf-two.calls")
  fi
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "$want" ]; } ||
    { tf_detail="$tag: exit $argv_rc; dune calls: ${argv_calls:-<none>} (want $want); stderr: $argv_err"; break; }
done
# Refused, dune never invoked.
printf '# nothing but comments\n\n' >"$tf_dir/empty.txt"
printf '@x/runtest-a\n-j 4\n' >"$tf_dir/option.txt"
printf '@x/runtest-a\ntest/x\n' >"$tf_dir/bare.txt"
# Punctuation pasted from prose or a shell list: each refused naming its line
# (gh-ocannl-1308: `@alias,` reached dune and the batch ended in a misleading
# backend refusal).
printf '@x/runtest-a\n@x/runtest-b,\n' >"$tf_dir/comma.txt"
printf '# list\n@x/runtest-a;\r\n' >"$tf_dir/semicolon.txt"
printf '@x/runtest-a\n\n"@x/runtest-b"\n' >"$tf_dir/quoted.txt"
printf '@x/scans\n' >"$tf_dir/aggregate.txt"
for probe in "empty|run --targets-file $tf_dir/empty.txt build|no alias listed" \
             "option|run --targets-file $tf_dir/option.txt build|option.txt:2: one alias per line" \
             "bare|run --targets-file $tf_dir/bare.txt build|bare.txt:2: not an alias operand" \
             "comma|run --targets-file $tf_dir/comma.txt build|comma.txt:2: not an alias operand (@DIR/NAME): @x/runtest-b," \
             "semicolon|run --targets-file $tf_dir/semicolon.txt build|semicolon.txt:2: not an alias operand (@DIR/NAME): @x/runtest-a;" \
             "quoted|run --targets-file $tf_dir/quoted.txt build|quoted.txt:3: not an alias operand (@DIR/NAME): \"@x/runtest-b\"" \
             "missing|run --targets-file $tf_dir/absent.txt build|no readable file" \
             "runtest|run --targets-file $tf_dir/list.txt runtest|which only dune's build takes" \
             "valueless|run --targets-file|requires a file" \
             "after|run build @w --targets-file $tf_dir/list.txt|belongs before the dune arguments" \
             "repeat|repeat 2 build @w --targets-file $tf_dir/list.txt|belongs before the dune arguments" \
             "repeat-verb|repeat --targets-file $tf_dir/list.txt 2 runtest|which only dune's build takes" \
             "repeat-direct|repeat --direct --targets-file $tf_dir/aggregate.txt 2|repeat --direct: not a per-test alias: @x/scans" \
             "repeat-empty|repeat --targets-file $tf_dir/empty.txt 2 build|no alias listed" \
             "bisect-empty|bisect --targets-file $tf_dir/empty.txt good bad|no alias listed" \
             "bisect-none|bisect good bad|at least one TARGET"; do
  [ -z "$tf_detail" ] || break
  IFS='|' read -r tag args want <<<"$probe"
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe "tf-refused-$tag" $args
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && grep -qF -- "$want" <<<"$argv_err"; } ||
    tf_detail="refused $tag: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
done
# Accepted by repeat too (gh-ocannl-1797): every iteration builds the listed
# aliases after dune's own words.
if [ -z "$tf_detail" ]; then
  fixture_probe tf-repeat stable "$TMP/tf-runs-repeat" repeat --targets-file "$tf_dir/sub/more.txt" 2 build -j 2
  { [ "$fixture_rc" = 0 ] && [ "$(grep -c '^build -j 2 @y/train-c' <<<"$fixture_calls")" = 2 ]; } ||
    tf_detail="repeat --targets-file F 2 build -j 2: exit $fixture_rc; dune calls: ${fixture_calls:-<none>}"
fi
if [ -z "$tf_detail" ]; then report 0 "$tf_label"; else report 1 "$tf_label" "$tf_detail"; fi

tf_detail=
for probe in "run --cpu build @w" "start --gpu build @w" "plan --cpu=1 build @w"; do
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe tf-cpu $probe
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
    grep -qF -- "not an option of tools/test-run.sh" <<<"$argv_err" &&
    grep -qF -- "fleet-worker.sh execution slot --" <<<"$argv_err"; } ||
    { tf_detail="$probe: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"; break; }
done
if [ -z "$tf_detail" ]; then report 0 "$tf_cpu_label"; else report 1 "$tf_cpu_label" "$tf_detail"; fi

# The family hint and the listing read one table: directory `fam` holds a
# test `foo` under runtest, `bar` under slow and train with a runtest variant,
# an aggregate, and `fam/deep` a slow member only a recursive refusal finds.
mkdir -p "$repeat_root/fam/deep" "$repeat_root/famless"
printf '(rule (alias runtest-foo) (action (progn)))\n' >"$repeat_root/fam/dune"
printf '(rule (alias slow-qux) (action (progn)))\n' >"$repeat_root/fam/deep/dune"
printf '(rule (alias other) (action (progn)))\n' >"$repeat_root/famless/dune"
tf_table=$TMP/targets-alias-table
printf '%s\n' 'fam runtest-foo' 'fam slow-bar' 'fam train-bar' 'fam runtest-bar-tf32' 'fam scans' 'fam runtest-qual' \
  'fam/deep slow-qux' 'famless other' >"$tf_table"
tf_detail=
for probe in "run build @fam/runtest-bar|@fam/runtest-bar: neither fam nor any directory below it defines an alias runtest-bar; the same test under another family: @fam/slow-bar @fam/train-bar" \
             "run build @@fam/slow-foo|@@fam/slow-foo: fam defines no alias slow-foo; the same test under another family: @fam/runtest-foo" \
             "run build @fam/runtest-qux|@fam/runtest-qux: neither fam nor any directory below it defines an alias runtest-qux; the same test under another family: @fam/deep/slow-qux"; do
  IFS='|' read -r args want <<<"$probe"
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  REPEAT_TEST_ALIASES=$tf_table argv_probe tf-hint $args
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && grep -qF -- "alias refused: $want" <<<"$argv_out"; } ||
    { tf_detail="$args: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; digest: $argv_out"; break; }
done
if [ -z "$tf_detail" ]; then
  # The control: a refusal with no sibling under any family says nothing more,
  # and a non-recursive one does not look below its directory.
  for args in "build @fam/runtest-nothing" "build @@fam/runtest-qux"; do
    # shellcheck disable=SC2086 # the probe's operands, split on purpose
    REPEAT_TEST_ALIASES=$tf_table argv_probe tf-hint-none run $args
    { [ "$argv_rc" = 2 ] && grep -qF -- "alias refused: " <<<"$argv_out" &&
      ! grep -qF -- "another family" <<<"$argv_out"; } ||
      { tf_detail="$args: exit $argv_rc (want 2, no hint); digest: $argv_out"; break; }
  done
fi
if [ -z "$tf_detail" ]; then report 0 "$tf_hint_label"; else report 1 "$tf_hint_label" "$tf_detail"; fi

tf_detail=
tf_want_bar='# runtest: run by dune runtest
@fam/runtest-bar-tf32
# slow: outside dune runtest; dune build @slow runs them
@fam/slow-bar
# train: outside dune runtest; dune build @train runs them
@fam/train-bar'
tf_want_dir='# runtest: run by dune runtest
@fam/runtest-bar-tf32
@fam/runtest-foo
@fam/runtest-qual
# slow: outside dune runtest; dune build @slow runs them
@fam/slow-bar
# train: outside dune runtest; dune build @train runs them
@fam/train-bar'
# A source, its golden and an absolute path to it are one test; a directory
# and its dune file are every per-test alias there, aggregates left out.
tf_aliases "$tf_table" tf-al-bar fam/bar.ml fam/bar.tf32.expected "$repeat_root/fam/bar.ml"
{ [ "$tf_rc" = 0 ] && [ "$tf_out" = "$tf_want_bar" ] && [ -z "$tf_err" ]; } ||
  tf_detail="bar: exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
# A qualified golden is its test's, by the longest `-` prefix that is a test:
# `bar-tf32` is a variant alias of its own, never `bar`'s.
if [ -z "$tf_detail" ]; then
  tf_aliases "$tf_table" tf-al-qual fam/qual-cc-0-0.log.expected fam/bar-tf32.expected
  { [ "$tf_rc" = 0 ] && [ "$tf_out" = '# runtest: run by dune runtest
@fam/runtest-bar-tf32
@fam/runtest-qual' ]; } || tf_detail="qualified: exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
fi
if [ -z "$tf_detail" ]; then
  tf_aliases "$tf_table" tf-al-dir fam fam/dune
  { [ "$tf_rc" = 0 ] && [ "$tf_out" = "$tf_want_dir" ]; } || tf_detail="dir: exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
fi
# A helper and a directory dune does not know exit 1, the rest still listed.
if [ -z "$tf_detail" ]; then
  tf_aliases "$tf_table" tf-al-helper fam/foo.ml fam/helper.ml famless/x.ml
  { [ "$tf_rc" = 1 ] && [ "$tf_out" = '# runtest: run by dune runtest
@fam/runtest-foo' ] && grep -qF "fam/helper.ml: fam defines no per-test alias of a test helper" <<<"$tf_err" &&
    grep -qF "affected --files fam/helper.ml" <<<"$tf_err" &&
    grep -qF "famless/x.ml: famless defines no per-test alias of a test x" <<<"$tf_err"; } ||
    tf_detail="helper: exit $tf_rc (want 1); out: $tf_out; err: $tf_err"
fi
if [ -z "$tf_detail" ]; then
  mkdir -p "$repeat_root/unlisted"
  tf_aliases "$tf_table" tf-al-unknown unlisted/x.ml
  rmdir "$repeat_root/unlisted"
  { [ "$tf_rc" = 1 ] && [ -z "$tf_out" ] && grep -qF "dune knows no directory unlisted" <<<"$tf_err"; } ||
    tf_detail="unknown directory: exit $tf_rc (want 1); out: $tf_out; err: $tf_err"
fi
# Refused before dune: outside the worktree, a directory that does not exist, no path.
for args in "$TMP/elsewhere.ml|outside this worktree" "nowhere/x.ml|no directory" "|usage: tools/test-run.sh aliases"; do
  [ -z "$tf_detail" ] || break
  IFS='|' read -r arg want <<<"$args"
  : >"$TMP/tf-al-refused.show"
  # shellcheck disable=SC2086 # an empty operand stands for none
  REPEAT_TEST_SHOW_CALLS=$TMP/tf-al-refused.show tf_aliases "$tf_table" tf-al-refused $arg
  { [ "$tf_rc" = 2 ] && [ -z "$tf_out" ] && grep -qF -- "$want" <<<"$tf_err" && [ ! -s "$TMP/tf-al-refused.show" ]; } ||
    tf_detail="refused '$arg': exit $tf_rc (want 2); out: $tf_out; err: $tf_err; listings: $(cat "$TMP/tf-al-refused.show")"
done
# Read back as a targets file, the listing is the batch.
if [ -z "$tf_detail" ]; then
  printf '%s\n' "$tf_want_bar" >"$tf_dir/from-aliases.txt"
  REPEAT_TEST_ALIASES=$tf_table argv_probe tf-al-roundtrip run --targets-file "$tf_dir/from-aliases.txt" build
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build @fam/runtest-bar-tf32 @fam/slow-bar @fam/train-bar" ]; } ||
    tf_detail="round trip: exit $argv_rc; dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
fi
if [ -z "$tf_detail" ]; then report 0 "$tf_aliases_label"; else report 1 "$tf_aliases_label" "$tf_detail"; fi
rm -rf "$repeat_root/fam" "$repeat_root/famless"
}
harness_leg_run '94: targeted batches from a file, and aliases by family #options' leg_94

# ---------------------------------------------------------------------------
# Leg 132: a test's executable under another alias (gh-ocannl-3230)
# ---------------------------------------------------------------------------
# `runtest-virtual_rejection_boundary_raise` runs virtual_rejection_boundary.exe
# again with --raise-every-row, but is no `NAME-VARIANT` of it, and the alias is
# on the rule that diffs what the running rule wrote. The leg reads the live
# dune file, so the pair it pins is the repository's.
leg_132() {
  local pin_label="aliases: virtual_rejection_boundary is listed with its --raise-every-row rule's alias"
  local run_label="aliases: rules that run X.exe are followed to their per-test aliases; the rest are named"
  local vrb=virtual_rejection_boundary dir=$repeat_root/test/operations detail= table=$TMP/ran-table
  local live=$HERE/../test/operations # apart from its file: a whole path here would tie every leg to it
  local head='# runtest: run by dune runtest' raise=test/operations/runtest-virtual_rejection_boundary_raise
  mkdir -p "$dir"
  # `..._other` only shares the prefix: no rule ties it to the executable.
  printf 'test/operations runtest-%s\n' "$vrb" "${vrb}_raise" "${vrb}_other" >"$table"
  cp "$live/dune" "$dir/dune" || { harness_abandon 'cannot stage the live dune file'; return; }
  tf_aliases "$table" ran "test/operations/$vrb.ml"
  { [ "$tf_rc" = 0 ] && [ -z "$tf_err" ] && [ "$tf_out" = "$head
@test/operations/runtest-$vrb
@$raise" ]; } || detail="exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
  # The control: with the running rule on another executable, the alias goes.
  if [ -z "$detail" ]; then
    sed "s/{dep:$vrb\\.exe}/{dep:another.exe}/" "$live/dune" >"$dir/dune"
    tf_aliases "$table" ran "test/operations/$vrb.ml"
    { [ "$tf_rc" = 0 ] && [ "$tf_out" = "$head
@test/operations/runtest-$vrb" ]; } || detail="control: exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
  fi
  rm -f "$dir/dune"
  if [ -z "$detail" ]; then report 0 "$pin_label"; else report 1 "$pin_label" "$detail"; fi

  detail=
  mkdir -p "$repeat_root/ran/deep/sub" "$repeat_root/ran/deep,copy" "$repeat_root/ran/copy" "$repeat_root/ran-broken"
  cat >"$repeat_root/ran/dune" <<'DUNE'
(executable (name tool))
(rule (alias slow-direct) (action (run ./tool.exe --slow)))
(rule (with-stdout-to first.log (run %{exe:tool.exe})))
(rule (target second.log) (deps (:log first.log)) (action (with-stdout-to %{target} (run sed p %{log}))))
(rule (alias runtest-chained) (action (diff chained.expected second.log)))
(rule (alias runtest-unlisted) (action (run %{dep:tool.exe})))
(rule (alias smoke) (action (run %{dep:tool.exe})))
(rule (alias runtest-stranger) (action (run %{dep:deep/tool.exe})))
(rule (alias runtest-comma) (action (run %{dep:deep,copy/tool.exe})))
(rule (alias runtest-shelled) (action (system "./tool.exe | sort")))
(rule (alias runtest-comma-shelled) (action (bash "./deep,copy/tool.exe")))
(rule (alias runtest-argument) (action (run cat ./tool.exe)))
(rule (alias runtest-option) (action (run cat --prog=./tool.exe)))
(rule (alias runtest-path) (action (run tool.exe)))
(rule (alias runtest-variable) (action (run %{workspace_root}/ran/tool.exe)))
(rule (alias runtest-elsewhere) (action (chdir deep (run cat ./tool.exe))))
(cram (deps tool.exe))
(rule (alias runtest-other) (action (system "./a-tool.exe my.tool.exe")))
(rule (targets third.log "fourth log")
 (action (progn (with-stdout-to third.log (run %{exe:tool.exe})) (with-stdout-to "fourth log" (run %{exe:tool.exe} -v)))))
(rule (alias runtest-third) (action (diff third.expected third.log)))
(rule (alias runtest-fourth) (action (diff fourth.expected "fourth log")))
(subdir deep (rule (alias runtest-below) (action (run %{dep:../tool.exe}))))
DUNE
  # A name where no path is read is reported, whichever directory it means.
  local longer='has tool.exe where no path is read, so it may run ran/tool.exe'
  printf '(test (name reader) (deps ../tool.exe))\n' >"$repeat_root/ran/deep/dune"
  # Words that would normalize to the namesake beside them, were they paths:
  # `exec ..` is one component, which the `..` after it takes away.
  cat >"$repeat_root/ran/deep/sub/dune" <<'DUNE'
(rule (alias runtest-parent) (deps ../../tool.exe) (action (run sh -c "exec ../../tool.exe")))
(test (name flagged) (deps ../../tool.exe) (flags (:standard -pp "cpp -P -DPROGRAM=../../tool.exe")))
(rule (alias runtest-near) (action (run ./tool.exe)))
DUNE
  printf '(include rules.inc)\n' >"$repeat_root/ran-broken/dune"
  printf '%s\n' 'ran slow-direct' 'ran runtest-chained' 'ran runtest-stranger' 'ran smoke' \
    'ran runtest-comma' 'ran runtest-third' 'ran runtest-fourth' \
    'ran/deep runtest-below' 'ran/deep runtest-reader' 'ran/deep/sub runtest-parent' 'ran/deep/sub runtest-flagged' \
    'ran/deep/sub runtest-near' 'ran/deep,copy' 'ran/copy' >"$table"
  tf_aliases "$table" ran ran/deep/sub/tool.ml
  { [ "$tf_rc" = 0 ] && [ "$tf_out" = "$head
@ran/deep/sub/runtest-near" ] && grep -qF 'ran/deep/sub/dune (alias runtest-parent) has tool.exe where' <<<"$tf_err" &&
    grep -qF 'ran/deep/sub/dune (alias runtest-flagged) has tool.exe where' <<<"$tf_err"; } ||
    detail="namesake: exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
  [ -n "$detail" ] || tf_aliases "$table" ran ran/tool.ml
  [ -n "$detail" ] || { [ "$tf_rc" = 0 ] && [ "$tf_out" = "$head
@ran/deep/runtest-below
@ran/deep/runtest-reader
@ran/deep/sub/runtest-flagged
@ran/deep/sub/runtest-parent
@ran/runtest-chained
@ran/runtest-fourth
@ran/runtest-third
# slow: outside dune runtest; dune build @slow runs them
@ran/slow-direct" ] && [ "$tf_err" = "aliases: left out: a rule of ran/dune (alias smoke) runs or reads ran/tool.exe under no per-test alias
aliases: left out: dune lists no alias runtest-unlisted in ran, which runs ran/tool.exe
aliases: left out: ran/dune (alias runtest-argument) $longer
aliases: left out: ran/dune (alias runtest-comma-shelled) $longer
aliases: left out: ran/dune (alias runtest-elsewhere) $longer
aliases: left out: ran/dune (alias runtest-option) $longer
aliases: left out: ran/dune (alias runtest-path) $longer
aliases: left out: ran/dune (alias runtest-shelled) $longer
aliases: left out: ran/dune (alias runtest-variable) $longer
aliases: left out: ran/dune (cram stanza) $longer
aliases: left out: whatever ran-broken/dune runs (unreadable or included dune stanzas)" ]; } ||
    detail="exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
  # A path is its whole literal: the comma's directory has the rule, `copy` none.
  if [ -z "$detail" ]; then
    tf_aliases "$table" ran 'ran/deep,copy/tool.ml'
    { [ "$tf_rc" = 0 ] && [ "$tf_out" = "$head
@ran/runtest-comma" ] && grep -qF '(alias runtest-comma-shelled) has tool.exe where' <<<"$tf_err"; } || detail="comma: exit $tf_rc (want 0); out: $tf_out; err: $tf_err"
  fi
  if [ -z "$detail" ]; then
    tf_aliases "$table" ran ran/copy/tool.ml
    { [ "$tf_rc" = 1 ] && [ -z "$tf_out" ]; } || detail="copy: exit $tf_rc (want 1); out: $tf_out; err: $tf_err"
  fi
  rm -rf "$repeat_root/ran" "$repeat_root/ran-broken"
  if [ -z "$detail" ]; then report 0 "$run_label"; else report 1 "$run_label" "$detail"; fi
}
harness_leg_run '132: a test'\''s executable run under another alias #options' leg_132

# The inventory's hand-off to --targets-file uses the shipping parser through
# plan, with the existing fake-dune fixture (no kernel is run). Keep every
# section line: filtering for @aliases here would hide uncommented prose.
leg_119() {
  local heading='== the aliases a codegen change runs on every GPU backend =='
  local dir=$TMP/inventory-targets
  mkdir -p "$dir"
  inventory_section() {
    awk -v heading="$heading" '
      found && /^== / { exit }
      $0 == heading { found = 1; next }
      found { print }
      END { if (!found) exit 1 }
    ' "$1"
  }
  inventory_section "$HERE/../test/operations/codegen_text_inventory."'expected' >"$dir/targets" ||
    { harness_abandon 'inventory GPU alias heading is missing'; return; }
  # A bounded fixture made from the real section must extract identically
  # both at EOF and before a heading followed by invalid targets-file text.
  { printf '%s\n' "$heading"; cat "$dir/targets"; } >"$dir/eof"
  { cat "$dir/eof"; printf '== following section ==\nnot an alias\n@must-not-leak\n'; } >"$dir/bounded"
  { cat "$dir/eof"; printf '%s\nnot an alias\n' "$heading"; } >"$dir/repeated-heading"
  local input
  for input in eof bounded repeated-heading; do
    if inventory_section "$dir/$input" >"$dir/extracted" && cmp -s "$dir/targets" "$dir/extracted"; then
      report 0 "inventory targets: extraction stops at $input"
    else
      report 1 "inventory targets: extraction stops at $input"
    fi
  done
  argv_probe inventory-targets plan --targets-file "$dir/targets" build -j 4
  if [ "$argv_rc" = 0 ] && [ -z "$argv_calls" ]; then
    report 0 'inventory targets: plan accepts the live golden section without executing a batch'
  else
    report 1 'inventory targets: plan accepts the live golden section without executing a batch' \
      "exit $argv_rc; calls: $argv_calls; stderr: $argv_err"
  fi
  # Remove exactly one comment prefix; require a real mutation before asking
  # the same parser to refuse it, with its targets-file diagnostic.
  awk '!changed && /^# / { sub(/^# /, ""); changed = 1 } { print }
       END { if (!changed) exit 1 }' "$dir/targets" >"$dir/mutant" ||
    { harness_abandon 'inventory section has no prose comment to uncomment'; return; }
  argv_probe inventory-targets-mutant plan --targets-file "$dir/mutant" build -j 4
  if [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
      grep -qF -- '--targets-file' <<<"$argv_err" &&
      grep -qF -- 'one alias per line' <<<"$argv_err"; then
    report 0 'inventory targets: uncommented prose is refused before dune'
  else
    report 1 'inventory targets: uncommented prose is refused before dune' \
      "exit $argv_rc; calls: $argv_calls; stderr: $argv_err"
  fi
}
harness_leg_run '119: inventory GPU aliases are a targets file #options' leg_119

test_run_close
