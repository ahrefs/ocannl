#!/usr/bin/env bash
# Refusal checks match literal reasons for the named fixture cases; they do not
# parse complete usage output or classify arbitrary diagnostics.
# Tests for tools/test-run.sh: `prepush`, the pre-push run as one command.
#
#   tools/test-test-run-prepush.sh          # run every leg of this member
#   tools/test-test-run-prepush.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-prepush.sh --only '^98:'   # only the legs whose names match
#   tools/test-test-run-prepush.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-prepush.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Groups: #options (98), #hermetic (70).
#
# Legs:
#  98. `prepush --since BASE` (gh-ocannl-1829), against a stand-in
#      `affected`: its list's runtest- members reach dune as run's batch, in
#      order (a root alias, a NAME holding `slow-`, a `train-` directory kept),
#      its slow- and train- members left off and the slow- ones named; run
#      options pass through; --start detaches, both wait forms preserve failure
#      and cap/source match run (including slow and explicit caps); a foreground
#      mutant loses that oracle. A failing scan from the scans aggregate is
#      reported while another alias is still running, and the batch stays red.
#      --list prints the list and runs nothing (and exits
#      3, still printing, on an incomplete list); usage errors run nothing and
#      ask no affected; an affected failure, a cross-cutting verdict (either
#      form), an incomplete one, and a line of no known family run nothing; a
#      list with no runtest- member runs nothing, exit 0; no scratch list
#      outlives any of them. The verdict is affected's trailer, the last line
#      of its stderr (gh-ocannl-1921), each of the four pinned: its prose alone
#      decides nothing either way, and a stderr with no trailer, two, one that
#      is not last, an unknown one, or one at odds with the exit status runs
#      nothing; a mutant reading the prose instead turns those probes red.
#      A range, `--since OLD..NEW`, reaches affected as its own positional
#      range, for the list and for the harness ask alike, and the closing
#      line names no `--since` command; a mutant handing the range over as
#      `--since` loses that oracle. A TERM after the run's relay has ended
#      still runs pp_close, which removes the scratch list (gh-ocannl-2332); a
#      mutant resetting the relay under prepush loses it.
#      The harness commands `affected --harnesses --since BASE` prints
#      (gh-ocannl-1929) are named as the last lines of stderr and never run,
#      the very last naming the one command that runs them for this BASE:
#      after a run, after --list's list, after a cross-cutting or incomplete
#      refusal and a list with nothing to run, the exit status unchanged; a
#      change reaching none (an `.ml`-only diff) gets no line, and a failed
#      ask runs nothing; a mutant keeping no command, and one closing with
#      another BASE, turn each naming probe red.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through renamed_dune


# ---------------------------------------------------------------------------
# Leg 98: `prepush`, the pre-push run as one command (gh-ocannl-1829)
# ---------------------------------------------------------------------------
# Every worker ran `affected --since BASE`'s list without its slow- and train-
# members by a hand-written grep or a targets file computed inside `bash -c`,
# which a fleet leg's backend-pin check refuses. Here `affected` is a stand-in
# (the fixture's tools/affected-tests.sh, which `affected` execs) printing a
# list, a stderr and a status the probe chooses, so what is pinned is prepush's
# own work: which members reach dune (both ways), what --list prints, and every
# case that runs nothing.
leg_98() {
pp_src=${SRC%/*}/prepush-rewrite.sh
[ -r "$pp_src" ] || {
  harness_abandon "prepush-rewrite.sh is not staged beside $SRC; cannot cut leg 98 mutants"
  return
}
for pp_tool in merge-build-check.sh ci-shard.sh credential-env.sh; do
  if [ -n "$subject_rev" ]; then
    harness_git -C "$HERE" cat-file blob "${subject_commit}:tools/$pp_tool" \
      >"$repeat_root/tools/$pp_tool" || { harness_abandon "cannot stage the revision's $pp_tool"; return; }
  else
    cp "$HERE/$pp_tool" "$repeat_root/tools/" || { harness_abandon "cannot stage $pp_tool"; return; }
  fi
done
pp_label="prepush: affected's list without slow-/train- reaches dune as run's; --list prints it"
pp_refuse_label="prepush: usage errors, an incomplete verdict and an unknown line run nothing"
pp_train_cmd='build @runtest @train -j 4'
pp_verdict_label="prepush: the verdict is affected's trailer, not its prose; without one nothing runs"
pp_harness_label="prepush: the harness commands affected --harnesses prints are named last, never run; none, no line"
pp_stub=$repeat_root/tools/affected-tests.sh
if [ -e "$pp_stub" ]; then
  harness_abandon "the fixture root already has $pp_stub: it is no stand-in of this leg's"; return
fi
cat >"$pp_stub" <<'STUB'
if [ "${OCANNL_TOOL_AFFECTED_NEEDS_DUNE:-0}" = 1 ]; then
  case " $* " in *" --harnesses "*) exit 3 ;; *) exit 0 ;; esac
fi
case " $* " in
  *" --harnesses "*)
    printf '%s\n' "$*" >>"$PP_AFFECTED_CALLS.harnesses"
    cat "${PP_HARNESS_OUT:-/dev/null}"
    cat "${PP_HARNESS_ERR:-/dev/null}" >&2
    exit "${PP_HARNESS_RC:-0}" ;;
esac
# The first tier goes to --targets-out's FILE (the call's record names it FILE), its verdict to
# stderr before the trailer: PP_TIER_OUT, absent for none, and PP_TIER_ERR's. An incomplete answer
# (exit 3) has neither.
asked=$*
if [ "${2:-}" = --targets-out ]; then
  asked="$1 $2 FILE ${*:4}"
  if [ "${PP_AFFECTED_RC:-0}" != 3 ]; then
    tier=${PP_TIER_OUT:-$PP_AFFECTED_OUT}
    [ ! -e "$tier" ] || { echo '# affected: direct tier (a fixture)'; cat "$tier"; } >"$3"
    sed -n 's/^affected: verdict=/affected: first-tier verdict=/p' "${PP_TIER_ERR:-$PP_AFFECTED_ERR}" >&2
  fi
fi
printf '%s\n' "$asked" >>"$PP_AFFECTED_CALLS"
cat "$PP_AFFECTED_OUT"
cat "$PP_AFFECTED_ERR" >&2
exit "${PP_AFFECTED_RC:-0}"
STUB
pp_tmp=$TMP/prepush-tmp
mkdir -p "$pp_tmp"
pp_out=$TMP/prepush-affected.out pp_err=$TMP/prepush-affected.err
# The scratch list prepush makes, which no probe may leave behind.
pp_left() { find "$pp_tmp" -name 'test-run-prepush.*' -prune -print; }
# Kept: runtest- members, a root one, one whose NAME holds `slow-`, one in a
# directory named `train-...`. Left off: slow- and train- members.
printf '%s\n' '@a/runtest-x' '@a/slow-y' '@b/train-z' '@@runtest-root' '@a/runtest-slow-ish' \
  '@train-dir/runtest-q' '@test/training/slow-w' >"$pp_out"
printf '%s\n' 'affected: 7 alias(es) from 2 changed path(s)' 'affected: verdict=ok' >"$pp_err"
# The same list as affected ends it when a changed path is UNMAPPED (exit 3).
pp_inc_err=$TMP/prepush-affected-incomplete.err
printf '%s\n' 'affected: 7 alias(es) from 2 changed path(s); INCOMPLETE, see UNMAPPED above' \
  'affected: verdict=incomplete' >"$pp_inc_err"
pp_probe() { # tag rc argv...: prepush against the stand-in's list, its stderr the exit status's
  local tag=$1 rc=$2 err=$pp_err out=$pp_out
  shift 2
  [ "$rc" != 3 ] || err=$pp_inc_err
  if [ "${pp_tier_fixture:-0}" = 1 ]; then out=$pp_tier_full_out; err=$pp_tier_full_err; fi
  : >"$TMP/$tag.affected"
  PP_TIER_OUT=$pp_out PP_TIER_ERR=$pp_err \
  PP_AFFECTED_CALLS=$TMP/$tag.affected PP_AFFECTED_OUT=$out PP_AFFECTED_ERR=$err PP_AFFECTED_RC=$rc \
    TMPDIR=$pp_tmp argv_probe "$tag" prepush "$@"
  pp_asked=$(cat "$TMP/$tag.affected")
}
pp_detail=
pp_want='build -j 2 @a/runtest-x @@runtest-root @a/runtest-slow-ish @train-dir/runtest-q'
pp_probe pp-run 0 --since base build -j 2
{ [ "$argv_rc" = 0 ] && [ "$argv_calls" = "$pp_want" ] && [ "$pp_asked" = "--for-prepush --since base" ] &&
  grep -qF 'prepush: 4 of the 7 alias(es) affected --since base lists; left off: 1 train-' <<<"$argv_err" &&
  grep -qxF 'test-run: prepush: train: @b/train-z' <<<"$argv_err" &&
  grep -qxF 'test-run: prepush: slow: @a/slow-y' <<<"$argv_err" &&
  grep -qxF 'test-run: prepush: slow: @test/training/slow-w' <<<"$argv_err" &&
  grep -qxF 'affected: 7 alias(es) from 2 changed path(s)' <<<"$argv_err" &&
  [ -z "$(pp_left)" ]; } ||
  pp_detail="run: exit $argv_rc; dune calls: ${argv_calls:-<none>} (want $pp_want); affected asked: $pp_asked; scratch left: $(pp_left); stderr: $argv_err"
# Run options pass through in either spelling, `build` is the default verb,
# and the recorded command is the batch's.
if [ -z "$pp_detail" ]; then
  pp_probe pp-opts 0 --cap=900 --since=base --test-cap 50
  pp_want='build @a/runtest-x @@runtest-root @a/runtest-slow-ish @train-dir/runtest-q'
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "$pp_want" ] && [ "$(cat "$argv_dir/cap" 2>/dev/null)" = 900 ] &&
    grep -qF '@train-dir/runtest-q' "$argv_dir/cmd"; } ||
    pp_detail="options: exit $argv_rc; dune calls: ${argv_calls:-<none>} (want $pp_want); cap: $(cat "$argv_dir/cap" 2>/dev/null); stderr: $argv_err"
fi
# A range OLD..NEW is asked of affected positionally, its own range form, never
# as --since (which would take the merge-base of HEAD and a revision no range
# is), and of `affected --harnesses` the same way; the list is filtered as a
# base's is, and the closing harness line names no --since command.
pp_range_check() {
  pp_range_detail=
  : >"$TMP/pp-range.affected.harnesses"
  printf '%s\n' 'tools/test-x.sh' >"$TMP/pp-range-harness.out"
  PP_HARNESS_OUT=$TMP/pp-range-harness.out pp_probe pp-range 0 --since old..new --list
  { [ "$argv_rc" = 0 ] && [ "$pp_asked" = '--for-prepush old..new' ] &&
    [ "$(cat "$TMP/pp-range.affected.harnesses")" = '--harnesses old..new' ] &&
    [ "$argv_out" = "$(printf '%s\n' '@a/runtest-x' '@@runtest-root' '@a/runtest-slow-ish' '@train-dir/runtest-q')" ] &&
    [ -z "$argv_calls" ] &&
    grep -qxF 'test-run: prepush: train: @b/train-z' <<<"$argv_err" &&
    grep -qF 'prepush: 4 of the 7 alias(es) affected old..new lists; left off: 1 train-' <<<"$argv_err" &&
    grep -qxF 'test-run: prepush: harness: tools/test-x.sh' <<<"$argv_err" &&
    ! grep -qF -- ' --affected --since ' <<<"$argv_err" &&
    [ -z "$(pp_left)" ]; } ||
    pp_range_detail="exit $argv_rc; affected asked: $pp_asked; harnesses asked: $(cat "$TMP/pp-range.affected.harnesses"); stdout: $argv_out; dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
}
pp_range_check
if [ -z "$pp_range_detail" ]; then report 0 "prepush --since OLD..NEW: affected is asked the range itself, and --list prints its filtered list";
else report 1 "prepush --since OLD..NEW: affected is asked the range itself, and --list prints its filtered list" "$pp_range_detail"; fi
# Negative control: a range handed to affected as --since must lose the oracle.
if ! cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" \
     perl -pe 's/^    \*\.\.\*\) pp_since=\("\$pp_base"\) /    *..*) pp_since=(--since "\$pp_base") /'; then
  report 1 "prepush --since OLD..NEW: a mutant asking --since OLD..NEW loses the oracle" "the mutant was not made: $cut_why"
else
  pp_range_check
  if [ -n "$pp_range_detail" ]; then report 0 "prepush --since OLD..NEW: a mutant asking --since OLD..NEW loses the oracle";
  else report 1 "prepush --since OLD..NEW: a mutant asking --since OLD..NEW loses the oracle" "mutant survived"; fi
fi
cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"

# A TERM after the run's relay has ended still runs pp_close (gh-ocannl-2332).
# The relay's signals are pinned at their default before pp_close's EXIT trap,
# so the run ends its relay with exit traps, not a reset: a reset would restore
# that default, and the TERM would end the launcher without pp_close. The hook
# is a `cat` on PATH that TERMs the launcher when the launcher reads a verdict
# (digest's first read, after the relay ends); pp_close's mark is the scratch
# list it removes. The control resets the relay under prepush too.
pp_term_bin=$TMP/pp-term-bin
mkdir -p "$pp_term_bin"
cat >"$pp_term_bin/cat" <<'HOOK'
#!/usr/bin/env bash
if [ "$#" = 1 ] && [ ! -e "$PP_TERM_MARK" ]; then
  case $1 in
    */exit)
      # The launcher: the outermost of the shells running it, since the command
      # substitution it may fork for this read carries the same command line.
      launcher= pid=$PPID
      while case $(ps -o command= -p "$pid" 2>/dev/null) in
              *"tools/test-run.sh prepush "*) true ;;
              *) false ;;
            esac; do
        launcher=$pid pid=$(ps -o ppid= -p "$pid" | tr -d ' ')
      done
      if [ -n "$launcher" ]; then : >"$PP_TERM_MARK"; kill -TERM "$launcher"; fi ;;
  esac
fi
exec "$PP_TERM_REAL_CAT" "$@"
HOOK
chmod +x "$pp_term_bin/cat"
pp_term_check() {
  local saved_path=$PATH
  rm -f "$TMP/pp-term.mark"
  export PP_TERM_MARK=$TMP/pp-term.mark PP_TERM_REAL_CAT
  PP_TERM_REAL_CAT=$(command -v cat)
  PATH=$pp_term_bin:$PATH
  pp_probe pp-term 0 --since base build -j 2
  PATH=$saved_path
  unset PP_TERM_MARK PP_TERM_REAL_CAT
  if [ ! -e "$TMP/pp-term.mark" ]; then pp_term_detail="the hook never TERMed the launcher: exit $argv_rc; $argv_err"
  elif [ -n "$(pp_left)" ]; then pp_term_detail="pp_close never ran: the scratch list was left ($(pp_left)); exit $argv_rc"
  elif [ "$argv_rc" != 143 ]; then pp_term_detail="exit $argv_rc, not the TERM's 143: $argv_err"
  else pp_term_detail=; fi
  find "$pp_tmp" -name 'test-run-prepush.*' -prune -exec rm -rf {} +
}
pp_term_label="prepush: a TERM after the run's relay ends still runs pp_close"
pp_term_control="control: $pp_term_label, lost to a relay reset under prepush"
# The hook finds the launcher through `ps -o`, which MSYS's ps lacks.
if ! ps -o command= -p "$$" >/dev/null 2>&1; then
  skip "$pp_term_label" "this host's ps has no -o (MSYS), so the hook cannot find the launcher"
  skip "$pp_term_control" "this host's ps has no -o (MSYS), so the hook cannot find the launcher"
else
pp_term_check
if [ -z "$pp_term_detail" ]; then report 0 "$pp_term_label"; else report 1 "$pp_term_label" "$pp_term_detail"; fi
if ! cut_mutant test-run.sh "$SRC" "$repeat_root/tools/test-run.sh" \
     perl -pe 's/^      if \[ -n "\$\{relay_pinned:-\}" \]; then$/      if false; then/'; then
  report 1 "$pp_term_control" "the mutant was not made: $cut_why"
else
  pp_term_check
  case $pp_term_detail in
    "pp_close never ran:"*) report 0 "$pp_term_control" ;;
    *) report 1 "$pp_term_control" "mutant survived: ${pp_term_detail:-pp_close ran}" ;;
  esac
fi
cp "$SRC" "$repeat_root/tools/test-run.sh"
fi

# The scan uses an arbitrary name and a relative dependency from the aggregate.
# Its sibling in another directory shares the basename and stays pending until
# it sees the notice. The fake Dune exits red for the benchmark scan alone.
pp_scan_check() {
  local tag=$1 rc out err
  shift
  if [ "${1:-}" = --start ]; then
    argv_mode=prepush_scan_red REPEAT_TEST_SCAN_ALERT=$TMP/$tag.wait.err pp_probe "$tag" 0 --since base --start
    if [ "$argv_rc" != 0 ]; then pp_scan_detail="launch: exit $argv_rc: $argv_err"; return; fi
    rc=0
    OCANNL_TOOL_TEST_RUNS="$TMP/argv-runs-$tag" "$repeat_root/tools/test-run.sh" wait --timeout 60 last \
      >"$TMP/$tag.wait.out" 2>"$TMP/$tag.wait.err" || rc=$?
    out=$(cat "$TMP/$tag.wait.out") err=$(cat "$TMP/$tag.wait.err")
  else
    argv_mode=prepush_scan_red REPEAT_TEST_SCAN_ALERT=$TMP/$tag.err pp_probe "$tag" 0 --since base "$@"
    rc=$argv_rc out=$argv_out err=$argv_err
  fi
  if [ "$rc" != 1 ] || [ "$(cat "$argv_dir/exit" 2>/dev/null)" != 1 ] ||
     ! grep -qxF 'verdict: FAIL (exit 1)' <<<"$out"; then
    pp_scan_detail="expected one red batch, got exit $rc: $out $err"
  elif ! grep -qxF 'slow alias saw the early scan report' "$argv_dir/log"; then
    pp_scan_detail="slow alias finished before the scan notice: $err"
  else
    pp_scan_detail=
  fi
}
pp_scan_operations=$repeat_root/test/operations
mkdir -p "$pp_scan_operations"
cat >"$pp_scan_operations/dune" <<'DUNE'
(alias
 (name scans)
 (deps (alias ../../benchmarks/runtest-fixture-scan)))
DUNE
pp_scan_probes() {
  local pp_out=$TMP/pp-scan-targets label
  printf '%s\n' '@test/operations/runtest-fixture-scan' '@benchmarks/runtest-fixture-scan' >"$pp_out"
  label='prepush reports the red scan and its log before the slow alias finishes'
  pp_scan_check pp-scan
  if [ -z "$pp_scan_detail" ]; then report 0 "$label"; else report 1 "$label" "$pp_scan_detail"; fi
  label='prepush --start: wait last reports the scan early and returns the batch verdict'
  pp_scan_check pp-scan-start --start
  if [ -z "$pp_scan_detail" ]; then report 0 "$label"; else report 1 "$label" "$pp_scan_detail"; fi
  label='prepush --list preserves the selected scan and non-scan in affected order'
  pp_probe pp-scan-list 0 --since base --list
  if [ "$argv_rc" = 0 ] && [ -z "$argv_calls" ] && [ "$argv_out" = "$(cat "$pp_out")" ]; then
    report 0 "$label"
  else report 1 "$label" "exit $argv_rc; list: $argv_out; calls: $argv_calls"; fi
  printf '%s\n' '@test/operations/runtest-fixture-scan' >"$pp_out"
  label='prepush reports an explicitly added scan with the caller’s abbreviated dependency-path flag'
  pp_scan_check pp-scan-extra build --debug-dependency-pat @benchmarks/runtest-fixture-scan
  if [ -z "$pp_scan_detail" ]; then report 0 "$label"; else report 1 "$label" "$pp_scan_detail"; fi
  printf '%s\n' '@benchmarks/runtest-fixture-scan' >>"$pp_out"
  # Select the actual filter, while the fake dune and opam stub keep this
  # probe independent of the installed Windows toolchain.
  cp "$HERE/dune-quiet.sh" "$repeat_root/tools/"
  printf ':\n' >"$repeat_root/tools/opam-env.sh"
  label='prepush reports a scan through the linker-warning filter while Dune is still running'
  OSTYPE=msys pp_scan_check pp-scan-filter
  if [ -z "$pp_scan_detail" ] && ! grep -Fq 'Warning: corrupt .drectve' "$argv_dir/log"; then
    report 0 "$label"
  else report 1 "$label" "${pp_scan_detail:-the linker warning reached the run log}"; fi
  label='prepush without the early notice loses the scan timing oracle'
  if ! cut_mutant test-run.sh "$SRC" "$repeat_root/tools/test-run.sh" \
       sed 's/; prepush_scan_alert "$run_dir"; done/; done/'; then
    report 1 "$label" "the mutant was not made: $cut_why"
  else
    pp_scan_check pp-scan-mutant
    case $pp_scan_detail in
      'slow alias finished before the scan notice:'*) report 0 "$label" ;;
      *) report 1 "$label" "${pp_scan_detail:-mutant survived}" ;;
    esac
  fi
  cp "$SRC" "$repeat_root/tools/test-run.sh"
}
pp_scan_probes

# First-tier mode must take both lists from one answer of affected, preserve
# filtering, and label the result even after the shared launcher's green verdict.
pp_tier_full_out=$TMP/pp-tier-full.out pp_tier_full_err=$TMP/pp-tier-full.err
cat "$pp_out" >"$pp_tier_full_out"
printf '%s\n' '@link/runtest-only' '@link/slow-only' >>"$pp_tier_full_out"
printf '%s\n' 'affected: verdict=cross-cutting' >"$pp_tier_full_err"
pp_tier_check() {
  local mode rc pp_tier_fixture=1
  pp_tier_detail=
  for mode in run list start; do
    local opts=()
    case $mode in list) opts=(--list) ;; start) opts=(--start) ;; esac
    pp_probe "pp-tier-$mode" 0 --referenced-only --since base ${opts[@]+"${opts[@]}"}
    { [ "$argv_rc" = 0 ] && [ "$pp_asked" = '--for-prepush --targets-out FILE --since base' ] &&
      grep -qF 'FIRST TIER ONLY (--referenced-only)' <<<"$argv_err" &&
      grep -qxF 'test-run: prepush: train: @b/train-z' <<<"$argv_err" &&
      grep -qxF 'test-run: prepush: slow: @a/slow-y' <<<"$argv_err" &&
      grep -qxF 'test-run: prepush: slow: @link/slow-only' <<<"$argv_err" &&
      grep -qF 'and 3 slow-' <<<"$argv_err" &&
      [ -z "$(pp_left)" ]; } || {
      pp_tier_detail="$mode: exit $argv_rc; affected=$pp_asked; $argv_err"; return;
    }
    if [ "$mode" = list ]; then
      [ "$argv_out" = "$(printf '%s\n' '@a/runtest-x' '@@runtest-root' '@a/runtest-slow-ish' '@train-dir/runtest-q')" ] &&
        [ -z "$argv_calls" ] || { pp_tier_detail="list: $argv_out; calls=$argv_calls"; return; }
    else
      if [ "$mode" = start ]; then
        rc=0
        OCANNL_TOOL_TEST_RUNS="$TMP/argv-runs-pp-tier-start" \
          "$repeat_root/tools/test-run.sh" wait --timeout 60 "$argv_dir" >"$TMP/pp-tier-wait" 2>&1 || rc=$?
        [ "$rc" = 0 ] && grep -qF "verdict: pass; FIRST TIER ONLY" "$TMP/pp-tier-wait" || {
          pp_tier_detail="wait: exit $rc; $(cat "$TMP/pp-tier-wait")"; return; }
      fi
      [ "$mode" != run ] || grep -qF "verdict: pass; FIRST TIER ONLY" <<<"$argv_out" || {
        pp_tier_detail="run verdict: $argv_out"; return; }
      [ "$(cat "$TMP/pp-tier-$mode.calls")" = 'build @a/runtest-x @@runtest-root @a/runtest-slow-ish @train-dir/runtest-q' ] || {
        pp_tier_detail="$mode: wrong dune argv"; return;
      }
    fi
  done
  # Scope is presentation, not classification: a failing first-tier run must
  # still read its saved promotion list even when its log contains no diff.
  printf '%s\n' 'test/first-tier.expected' >"$TMP/pp-tier-promotions"
  argv_mode=fail REPEAT_TEST_PROMOTIONS=$TMP/pp-tier-promotions \
    pp_probe pp-tier-fail 0 --referenced-only --since base
  { [ "$argv_rc" = 7 ] && grep -qF 'verdict: FAIL; FIRST TIER ONLY' <<<"$argv_out" &&
    grep -qF "promotion diffs present -- dune's promotion list" <<<"$argv_out" &&
    grep -qF 'test/first-tier.expected' <<<"$argv_out"; } ||
    pp_tier_detail="failed batch: exit $argv_rc; $argv_out; $argv_err"
}
pp_tier_check
if [ -z "$pp_tier_detail" ]; then report 0 "prepush --referenced-only: run/list/start filter the first tier and label its scope";
else report 1 "prepush --referenced-only: run/list/start filter the first tier and label its scope" "$pp_tier_detail"; fi

pp_limit_checks() {
  local limit over tier count mode tag rc label expected wait_rc
  local pp_out=$TMP/pp-limit-affected.out pp_err=$TMP/pp-limit-affected.err
  local pp_tier_full_out=$TMP/pp-limit-full.out pp_tier_fixture
  limit=$(awk -F= '$1 == "TESTS_MAX" {print $2}' "$repeat_root/tools/merge-build-check.sh")
  if ! [ "$limit" -gt 0 ]; then harness_abandon "cannot read the fixture's TESTS_MAX"; return; fi
  over=$((limit + 1))
  printf '%s\n' 'affected: verdict=ok' >"$pp_err"
  for tier in plain referenced-only; do
    local tier_opts=()
    pp_tier_fixture=0
    if [ "$tier" = referenced-only ]; then
      tier_opts=(--referenced-only)
      pp_tier_fixture=1
    fi
    for count in "$limit" "$over"; do
      expected=$(awk -v n="$count" 'BEGIN {for (i = 1; i <= n; i++) print "@a/runtest-limit-" i}')
      printf '%s\n' "$expected" '@a/slow-limit' >"$pp_out"
      cat "$pp_out" >"$pp_tier_full_out"
      printf '%s\n' '@link/runtest-only' '@b/train-limit' >>"$pp_tier_full_out"
      if [ "$tier" = plain ]; then printf '%s\n' '@b/train-limit' >>"$pp_out"; fi
      for mode in run start list; do
        local mode_opts=()
        case $mode in start) mode_opts=(--start) ;; list) mode_opts=(--list) ;; esac
        tag="pp-limit-$tier-$count-$mode"
        pp_probe "$tag" 0 --since base ${tier_opts[@]+"${tier_opts[@]}"} ${mode_opts[@]+"${mode_opts[@]}"}
        wait_rc=0
        if [ "$mode" = start ] && [ -n "$argv_dir" ]; then
          OCANNL_TOOL_TEST_RUNS="$TMP/argv-runs-$tag" "$repeat_root/tools/test-run.sh" \
            wait --timeout 60 "$argv_dir" >"$TMP/$tag.wait" 2>&1 || wait_rc=$?
          argv_calls=$(cat "$TMP/$tag.calls")
        fi
        if [ "$mode" = list ]; then
          label="prepush $tier --list prints all $count aliases"
          [ "$argv_rc" = 0 ] && [ "$argv_out" = "$expected" ] && [ -z "$argv_calls" ]
        elif [ "$count" = "$over" ]; then
          label="prepush $tier $mode refuses $count aliases before launch"
          [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ -z "$argv_dir" ] &&
            grep -Fq "$count kept aliases exceed the merge build's limit of $limit" <<<"$argv_err" &&
            grep -Fq "env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc $pp_train_cmd" <<<"$argv_err" &&
            grep -Fq 'tools/owed-run.sh record' <<<"$argv_err" &&
            grep -Fq 'tests that exercise the change' <<<"$argv_err" &&
            grep -Fq 'applicable slow- aliases' <<<"$argv_err" &&
            grep -Fq 'dune build @check' <<<"$argv_err"
        else
          label="prepush $tier $mode runs all $count aliases"
          [ "$argv_rc" = 0 ] && [ "$wait_rc" = 0 ] && [ "$argv_calls" = "build ${expected//$'\n'/ }" ]
        fi
        rc=$?
        if [ "$rc" = 0 ] && [ -z "$(pp_left)" ]; then report 0 "$label"
        else report 1 "$label" "exit $argv_rc; wait $wait_rc; dune argv length ${#argv_calls}; stderr: $argv_err"; fi
      done
    done
  done
}
pp_limit_checks
pp_limit_source_checks() {
  local fixture=$repeat_root/tools/merge-build-check.sh pp_out=$TMP/pp-limit-source.out
  local scenario label shown cost_tool=$repeat_root/tools/ci-shard.sh
  local unread='cannot read a single positive decimal TESTS_MAX from tools/merge-build-check.sh'
  local reason
  awk 'BEGIN {for (i = 1; i <= 8; i++) print "@a/runtest-limit-" i}' >"$pp_out"
  mv "$fixture" "$TMP/pp-merge-build.sh" || { harness_abandon "cannot move the fixture's merge build"; return; }
  for scenario in missing alternate costly uncosted ambiguous; do
    reason=$unread shown=
    case $scenario in
      missing) label="prepush refuses launch when the merge build's limit is unavailable" ;;
      alternate)
        # Eight aliases fit today's shipping limit. Only reading this fixture's
        # assignment can make the launcher refuse on the smaller limit.
        printf '%s\n' 'TESTS_MAX=7' 'TESTS_CPU_MAX=9' >"$fixture"
        label="prepush reads the alternate limit from the merge builder"
        reason="8 kept aliases exceed the merge build's limit of 7" ;;
      costly)
        printf '%s\n' 'TESTS_MAX=8' 'TESTS_CPU_MAX=7' >"$fixture"
        label="prepush holds the list's recorded cost to the merge builder's limit"
        reason="8 kept aliases cost 8 recorded CPU seconds, over the merge build's limit of 7" ;;
      uncosted)
        mv "$cost_tool" "$TMP/pp-ci-shard.sh" || { harness_abandon "cannot move the fixture's ci-shard.sh"; return; }
        printf '%s\n' 'echo "awk: syntax error at source line 13" >&2' 'exit 2' >"$cost_tool"
        label="prepush shows the error of a cost program that could not run"
        reason="tools/ci-shard.sh did not read the list's recorded cost; nothing run"
        shown='awk: syntax error at source line 13' ;;
      ambiguous)
        printf '%s\n' 'TESTS_MAX=8' >>"$fixture"
        label="prepush refuses launch when the merge build's limit is ambiguous" ;;
    esac
    pp_probe "pp-limit-$scenario" 0 --since base
    if [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ -z "$argv_dir" ] &&
       grep -Fq "$reason" <<<"$argv_err" && grep -Fq -- "$shown" <<<"$argv_err"; then
      report 0 "$label"
    else
      report 1 "$label" "exit $argv_rc; stderr: $argv_err"
    fi
    [ "$scenario" != uncosted ] || mv "$TMP/pp-ci-shard.sh" "$cost_tool" ||
      { harness_abandon "cannot restore the fixture's ci-shard.sh"; return; }
  done
  mv "$TMP/pp-merge-build.sh" "$fixture" || { harness_abandon "cannot restore the fixture's merge build"; return; }
}
pp_limit_source_checks

# Negative control: running the default list in the first tier's place must fail.
if ! cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" \
     perl -pe 's/^    pp_collect "\$pp_dir\/first-list"$/    pp_collect "\$pp_dir\/affected"/'; then
  report 1 "prepush --referenced-only: default-list mutant loses the oracle" "the mutant was not made: $cut_why"
else
  pp_tier_check
  if [ -n "$pp_tier_detail" ]; then report 0 "prepush --referenced-only: default-list mutant loses the oracle";
  else report 1 "prepush --referenced-only: default-list mutant loses the oracle" "mutant survived"; fi
fi
cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"

# Non-cross-cutting changes still require the full local prepush list.
pp_tier_guard_check() {
  local mode
  pp_guard_detail=
  for mode in run list start; do
    local opts=()
    case $mode in list) opts=(--list) ;; start) opts=(--start) ;; esac
    pp_probe "pp-tier-ok-$mode" 0 --referenced-only --since base ${opts[@]+"${opts[@]}"}
    { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ "$pp_asked" = '--for-prepush --targets-out FILE --since base' ] &&
      grep -qF 'not cross-cutting: the pre-push run is plain prepush' <<<"$argv_err" &&
      [ -z "$(pp_left)" ]; } || { pp_guard_detail="$mode: exit $argv_rc; $pp_asked; $argv_err"; return; }
  done
}
pp_tier_guard_check
if [ -z "$pp_guard_detail" ]; then report 0 "prepush --referenced-only: non-cross-cutting defaults refuse run/list/start";
else report 1 "prepush --referenced-only: non-cross-cutting defaults refuse run/list/start" "$pp_guard_detail"; fi

# One ask for the default list or, where that list is a complete cross-cutting one, its first tier
# (gh-ocannl-3300): affected is queried once, and the answer is --list's or --referenced-only
# --list's, stdout and status included. It states the tier's verdict only where it answers from the
# tier (`-` for none), and an answer of affected's that lacks either verdict or the tier's file is
# refused without that statement.
pp_or_tier_check() {
  local name want_rc want_tier want_verdicts out err rc tier tier_out list=$'@a/runtest-x\n@@runtest-root\n@a/runtest-slow-ish\n@train-dir/runtest-q'
  local one='--for-prepush --targets-out FILE --since base'
  printf '%s\n' 'affected: verdict=cross-cutting,incomplete' >"$TMP/pp-or-both-verdict"
  printf '%s\n' '@a/runtest-first' >"$TMP/pp-or-first-list"
  printf '%s\n' 'affected: verdict=ok' >"$TMP/pp-or-first-verdict"
  printf '%s\n' 'affected: verdict=incomplete' >"$TMP/pp-or-odd-verdict"
  printf '%s\n' 'affected: verdict=ok' 'affected: verdict=' >"$TMP/pp-or-two-verdicts"
  pp_or_detail=
  while IFS='|' read -r name rc err tier want_rc want_tier want_verdicts out; do
    tier_out=$TMP/pp-or-first-list
    [ "$name" != no-tier-file ] || tier_out=$TMP/pp-or-no-file
    [ "$want_tier" != - ] || want_tier=
    [ "$out" = first ] && out=@a/runtest-first
    [ "$out" = list ] && out=$list
    : >"$TMP/pp-or-tier-$name.affected"
    PP_AFFECTED_CALLS=$TMP/pp-or-tier-$name.affected PP_AFFECTED_OUT=$pp_out PP_AFFECTED_ERR=$err PP_AFFECTED_RC=$rc \
      PP_TIER_OUT=$tier_out PP_TIER_ERR=$tier TMPDIR=$pp_tmp \
      argv_probe "pp-or-tier-$name" prepush --since base --list --or-first-tier
    pp_asked=$(cat "$TMP/pp-or-tier-$name.affected")
    [ "$argv_rc" = "$want_rc" ] && [ -z "$argv_calls" ] && [ "$pp_asked" = "$one" ] && [ "$argv_out" = "$out" ] &&
      [ "$(sed -n 's/^test-run: prepush: first-tier verdict=//p' <<<"$argv_err")" = "$want_tier" ] &&
      [ "$(sed -n 's/^affected: verdict=//p' <<<"$argv_err" | tr '\n' ' ')" = "${want_verdicts:+$want_verdicts }" ] && [ -z "$(pp_left)" ] || {
      pp_or_detail="$name: exit $argv_rc; affected=$pp_asked; $argv_out; $argv_err"; return; }
  done <<CASES
ok|0|$pp_err|$TMP/pp-or-first-verdict|0|-|ok|list
incomplete|3|$pp_inc_err|$TMP/pp-or-first-verdict|3|-|incomplete|list
both|3|$TMP/pp-or-both-verdict|$TMP/pp-or-first-verdict|2|-|cross-cutting,incomplete|
narrow|0|$pp_tier_full_err|$TMP/pp-or-first-verdict|0|ok|cross-cutting|first
wide|0|$pp_tier_full_err|$pp_tier_full_err|2|cross-cutting|cross-cutting|
no-list-verdict|0|/dev/null|$TMP/pp-or-first-verdict|2|-||
no-tier-verdict|0|$pp_tier_full_err|/dev/null|2|-|cross-cutting|
odd-tier-verdict|0|$pp_tier_full_err|$TMP/pp-or-odd-verdict|2|-|cross-cutting|
two-tier-verdicts|0|$pp_tier_full_err|$TMP/pp-or-two-verdicts|2|-|cross-cutting|
no-tier-file|0|$pp_tier_full_err|$TMP/pp-or-first-verdict|2|-|cross-cutting|
CASES
  # The copy of affected's stderr fails, before a first tier that would answer `ok`.
  mkdir -p "$TMP/pp-or-bin"
  cat >"$TMP/pp-or-bin/cat" <<STUB
#!/bin/sh
case \$1 in
  */affected.err) [ -e "$TMP/pp-or-cut" ] || { : >"$TMP/pp-or-cut"; exit 1; } ;;
esac
exec $(command -v cat) "\$@"
STUB
  chmod +x "$TMP/pp-or-bin/cat"
  rm -f "$TMP/pp-or-cut"
  : >"$TMP/pp-or-tier-lost.affected"
  PATH=$TMP/pp-or-bin:$PATH PP_AFFECTED_CALLS=$TMP/pp-or-tier-lost.affected PP_AFFECTED_OUT=$pp_out PP_AFFECTED_ERR=$pp_tier_full_err \
    PP_TIER_OUT=$TMP/pp-or-first-list PP_TIER_ERR=$TMP/pp-or-first-verdict TMPDIR=$pp_tmp \
    argv_probe pp-or-tier-lost prepush --since base --list --or-first-tier
  [ -e "$TMP/pp-or-cut" ] && [ "$argv_rc" = 2 ] && [ -z "$argv_out" ] && [ -z "$argv_calls" ] &&
    [ "$(cat "$TMP/pp-or-tier-lost.affected")" = "$one" ] && ! grep -q '^affected: verdict=' <<<"$argv_err" &&
    grep -qF 'could not pass on what affected --since base printed' <<<"$argv_err" && [ -z "$(pp_left)" ] ||
    pp_or_detail="lost: exit $argv_rc; affected=$(cat "$TMP/pp-or-tier-lost.affected"); $argv_out; $argv_err"
}
pp_or_tier_check
if [ -z "$pp_or_detail" ]; then report 0 "prepush --list --or-first-tier: one query answers the list or its first tier";
else report 1 "prepush --list --or-first-tier: one query answers the list or its first tier" "$pp_or_detail"; fi
# Negative controls: an answer without the tier's verdict, or without the list's, read as `ok`.
for pp_control in tier list; do
  case $pp_control in
    tier) pp_rewrite='s/^      ok\) pp_cross=0 ;;$/      ok | "") pp_cross=0 ;;/' ;;
    list) pp_rewrite='s/^    \[ "\$\(tail -n 1 .*$/    : ||/; s/^      ok\) ;;$/      ok | "") ;;/' ;;
  esac
  if ! cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" perl -pe "$pp_rewrite"; then
    report 1 "prepush --or-first-tier: reading no $pp_control verdict as ok loses the oracle" "the mutant was not made: $cut_why"
  else
    pp_or_tier_check
    case $pp_or_detail in
      "no-$pp_control-verdict: exit 0;"*) report 0 "prepush --or-first-tier: reading no $pp_control verdict as ok loses the oracle" ;;
      *) report 1 "prepush --or-first-tier: reading no $pp_control verdict as ok loses the oracle" "${pp_or_detail:-mutant survived}" ;;
    esac
  fi
  cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"
done
# Each blocker has an oracle: losing full-list slow aliases or the default
# verdict guard must turn the corresponding probe red.
for pp_control in slow guard; do
  case $pp_control in
    slow) pp_rewrite='s/^    pp_slow=\(\$\{pp_full_slow.*$/    :/' ;;
    guard) pp_rewrite='s/\[ "\$pp_verdict" = cross-cutting \]/[ 1 = 1 ]/' ;;
  esac
  if ! cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" perl -pe "$pp_rewrite"; then
    report 1 "prepush first tier: $pp_control mutant loses the oracle" "the mutant was not made: $cut_why"
  else
    case $pp_control in slow) pp_tier_check; pp_control_detail=$pp_tier_detail ;; guard) pp_tier_guard_check; pp_control_detail=$pp_guard_detail ;; esac
    if [ -n "$pp_control_detail" ]; then report 0 "prepush first tier: $pp_control mutant loses the oracle";
    else report 1 "prepush first tier: $pp_control mutant loses the oracle" "mutant survived"; fi
  fi
  cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"
done

# Detached prepush shares the foreground cap intake, including a slow alias
# explicitly appended after build (#2091); its launch succeeds even when the
# action fails, and both wait forms deliver that failure. An accidental
# foreground launch returns the failure at launch and loses this oracle.
pp_start_check() {
  local profile wait_rc run_dir fg_cap fg_source ref OCANNL_TOOL_TEST_CAP=
  pp_start_detail=
  for profile in default slow explicit; do
    local opts=() extra=()
    case $profile in
      slow) extra=(@test/training/slow-w) ;;
      explicit) opts=(--cap 0); extra=(@test/training/slow-w) ;;
    esac
    pp_probe "pp-fg-$profile" 0 ${opts[@]+"${opts[@]}"} --since base build ${extra[@]+"${extra[@]}"}
    fg_cap=$(cat "$argv_dir/cap" 2>/dev/null)
    fg_source=$(cat "$argv_dir/cap-source" 2>/dev/null)
    [ "$argv_rc" = 0 ] && [ -n "$fg_cap" ] && [ -n "$fg_source" ] || {
      pp_start_detail="foreground $profile: exit $argv_rc; $argv_err"; return;
    }
    argv_mode=fail pp_probe "pp-start-$profile" 0 --start ${opts[@]+"${opts[@]}"} --since base build ${extra[@]+"${extra[@]}"}
    run_dir=$argv_dir
    if [ "$argv_rc" != 0 ] || [ ! -d "$run_dir" ]; then
      pp_start_detail="launch $profile: exit $argv_rc; $argv_err"; return
    fi
    for ref in last "$run_dir"; do
      wait_rc=0
      OCANNL_TOOL_TEST_RUNS="$TMP/argv-runs-pp-start-$profile" \
        "$repeat_root/tools/test-run.sh" wait --timeout 60 "$ref" >"$TMP/pp-start-wait.out" 2>&1 || wait_rc=$?
      [ "$wait_rc" = 7 ] || {
        pp_start_detail="wait $profile $ref: exit $wait_rc; $(cat "$TMP/pp-start-wait.out")"; return;
      }
    done
    # The command has no extra slow operand in the default case.
    local want="build${extra[*]:+ ${extra[*]}} $pp_start_kept"
    { [ "$(cat "$run_dir/cap")" = "$fg_cap" ] &&
      [ "$(cat "$run_dir/cap-source")" = "$fg_source" ] &&
      [ "$(cat "$TMP/pp-start-$profile.calls")" = "$want" ] && [ -z "$(pp_left)" ]; } || {
        pp_start_detail="$profile: cap/source/argv/scratch differ from foreground"; return;
      }
  done
}
pp_start_kept='@a/runtest-x @@runtest-root @a/runtest-slow-ish @train-dir/runtest-q'
pp_start_check
if [ -z "$pp_start_detail" ]; then report 0 "prepush --start: wait last and DIR preserve failure, argv and foreground cap/source";
else report 1 "prepush --start: wait last and DIR preserve failure, argv and foreground cap/source" "$pp_start_detail"; fi
# Negative control: accepting --start but routing it through run must lose.
if ! cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" \
     perl -pe 's/^  sub=\$pp_mode$/  sub=run/'; then
  report 1 "prepush --start: foreground mutant loses the detached oracle" "the mutant was not made: $cut_why"
else
  pp_start_check
  if [ -n "$pp_start_detail" ]; then report 0 "prepush --start: foreground mutant loses the detached oracle";
  else report 1 "prepush --start: foreground mutant loses the detached oracle" "mutant survived"; fi
fi
cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"

# An empty detached batch must not report success and invite `&& wait last`
# to answer an older run. Seed that older run and check no replacement exists.
argv_runs=$TMP/pp-empty-runs argv_probe pp-empty-prior run build @cheap
pp_prior=$argv_dir
pp_empty_detail=
if [ "$argv_rc" != 0 ] || [ ! -d "$pp_prior" ]; then
  pp_empty_detail="the older run was not made: exit $argv_rc; $argv_err"
else
  printf '%s\n' '@x/slow-a' '@y/train-b' >"$TMP/pp-empty.out"
  PP_AFFECTED_CALLS=$TMP/pp-empty.affected PP_AFFECTED_OUT=$TMP/pp-empty.out \
    PP_AFFECTED_ERR=$pp_err PP_AFFECTED_RC=0 TMPDIR=$pp_tmp \
    argv_runs=$TMP/pp-empty-runs argv_probe pp-empty-start prepush --since base --start
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ "$argv_dir" = "$pp_prior" ] &&
    grep -qF 'nothing started: no runtest- alias; no run to wait for' <<<"$argv_err" &&
    [ -z "$(pp_left)" ]; } ||
    pp_empty_detail="empty --start: exit $argv_rc; last=$argv_dir (want $pp_prior); calls=$argv_calls; $argv_err"
fi
if [ -z "$pp_empty_detail" ]; then report 0 "prepush --start: an empty batch refuses before wait last could answer an older run";
else report 1 "prepush --start: an empty batch refuses before wait last could answer an older run" "$pp_empty_detail"; fi
# Only prepush owns --start; another launch leaves it in dune's argv.
argv_probe pp-start-other run build @cheap --start
if [ "$argv_rc" = 0 ] && [ "$argv_calls" = 'build @cheap --start' ]; then
  report 0 "--start: the misplaced-option guard belongs to prepush alone"
else
  report 1 "--start: the misplaced-option guard belongs to prepush alone" "exit $argv_rc; calls=$argv_calls; $argv_err"
fi

# --list prints the same list and runs nothing.
if [ -z "$pp_detail" ]; then
  pp_probe pp-list 0 --list --since base
  { [ "$argv_rc" = 0 ] && [ -z "$argv_calls" ] &&
    [ "$argv_out" = "$(printf '%s\n' '@a/runtest-x' '@@runtest-root' '@a/runtest-slow-ish' '@train-dir/runtest-q')" ]; } ||
    pp_detail="--list: exit $argv_rc; dune calls: ${argv_calls:-<none>}; out: $argv_out; stderr: $argv_err"
fi
# INCOMPLETE: --list still prints what was found and exits 3.
if [ -z "$pp_detail" ]; then
  pp_probe pp-list-incomplete 3 --since base --list
  { [ "$argv_rc" = 3 ] && [ -z "$argv_calls" ] && grep -qxF '@a/runtest-x' <<<"$argv_out" &&
    ! grep -qF '/slow-' <<<"$argv_out" && grep -qF 'INCOMPLETE' <<<"$argv_err"; } ||
    pp_detail="--list incomplete: exit $argv_rc (want 3); out: $argv_out; stderr: $argv_err"
fi
if [ -z "$pp_detail" ]; then report 0 "$pp_label"; else report 1 "$pp_label" "$pp_detail"; fi

# Refused, or nothing to run: dune never invoked; a usage error asks no affected.
pp_detail=
for probe in "usage|0|build -j 2|--since BASE is required" \
             "usage|0|--since base --list build|--list prints the list and runs nothing" \
             "usage|0|--since base --list --start|--list prints the list and runs nothing" \
             "usage|0|--since base --start=1|is a flag and takes no value" \
             "usage|0|--since base build @w --start|--start belongs before the dune arguments" \
             "usage|0|--since base --list --cap 9|--list prints the list and runs nothing" \
             "usage|0|--since base --targets-file f|the list is affected's" \
             "usage|0|--since base build @w --referenced-only|--referenced-only belongs before the dune arguments" \
             "usage|0|--since base --referenced-only=1|is a flag and takes no value" \
             "usage|0|--since base --or-first-tier|--or-first-tier belongs to --list" \
             "usage|0|--since base build @w --or-first-tier|--or-first-tier belongs before the dune arguments" \
             "usage|0|--since base runtest|only dune's build takes" \
             "usage|0|--since base --cpu|fleet-worker.sh execution slot --" \
             "usage|0|--since base --list=1|is a flag and takes no value" \
             "usage|0|--since base build @w --cap 9|OLD..NEW [--referenced-only] [--list |" \
             "asked|2|--since base|exited 2" \
             "asked|3|--since base|the list is INCOMPLETE"; do
  IFS='|' read -r kind rc args want <<<"$probe"
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  pp_probe pp-refused "$rc" $args
  pp_want_rc=2
  [ "$rc" != 3 ] || pp_want_rc=3
  { [ "$argv_rc" = "$pp_want_rc" ] && [ -z "$argv_calls" ] && grep -qF -- "$want" <<<"$argv_err" &&
    { [ "$kind" = asked ] || [ -z "$pp_asked" ]; } && [ -z "$(pp_left)" ]; } ||
    { pp_detail="$args (affected exit $rc): exit $argv_rc (want $pp_want_rc); dune calls: ${argv_calls:-<none>}; affected asked: ${pp_asked:-<none>}; stderr: $argv_err"; break; }
done
# CROSS-CUTTING refuses both forms; a line of no known family refuses the list;
# a list with no runtest- member runs nothing, green.
pp_cc_err=$TMP/prepush-affected-cc.err
pp_no_train_out=$TMP/prepush-affected-no-train.out
printf '%s\n' '@a/runtest-x' '@a/slow-y' '@train-dir/runtest-q' >"$pp_no_train_out"
printf '%s\n' 'affected: CROSS-CUTTING: 9 of the 10 per-test aliases rank first' 'affected: verdict=cross-cutting' >"$pp_cc_err"
for probe in "cc-no-train|$pp_no_train_out|$pp_cc_err|--since base|2|is CROSS-CUTTING" \
             "cc|$pp_out|$pp_cc_err|--since base|2|is CROSS-CUTTING" \
             "cc-tier|$pp_out|$pp_cc_err|--since base --referenced-only|2|the first tier is itself cross-cutting (9 of 10 aliases); no local tier run applies" \
             "cc-tier-start|$pp_out|$pp_cc_err|--since base --referenced-only --start|2|the first tier is itself cross-cutting (9 of 10 aliases); no local tier run applies" \
             "cc-tier-list|$pp_out|$pp_cc_err|--since base --referenced-only --list|2|the first tier is itself cross-cutting (9 of 10 aliases); no local tier run applies" \
             "cc-list|$pp_out|$pp_cc_err|--since base --list|2|is CROSS-CUTTING" \
             "aggregate|$TMP/prepush-aggregate.out|$pp_err|--since base|2|no per-test alias of runtest, slow or train: '@x/scans'" \
             "spaced|$TMP/prepush-spaced.out|$pp_err|--since base --list|2|no per-test alias of runtest, slow or train: '@x/runtest-a @x/runtest-b'" \
             "none|$TMP/prepush-none.out|$pp_err|--since base|0|no runtest- alias to run"; do
  [ -z "$pp_detail" ] || break
  IFS='|' read -r tag out err args want_rc want <<<"$probe"
  printf '%s\n' '@x/runtest-a' '@x/scans' >"$TMP/prepush-aggregate.out"
  printf '%s\n' '@x/runtest-a @x/runtest-b' >"$TMP/prepush-spaced.out"
  printf '%s\n' '@x/slow-a' '@y/train-b' >"$TMP/prepush-none.out"
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  PP_AFFECTED_OUT=$out PP_AFFECTED_ERR=$err PP_TIER_OUT=$pp_no_train_out \
    PP_AFFECTED_CALLS=$TMP/pp-$tag.affected TMPDIR=$pp_tmp \
    argv_probe "pp-$tag" prepush $args
  { [ "$argv_rc" = "$want_rc" ] && [ -z "$argv_calls" ] && [ -z "$argv_out" ] && grep -qF -- "$want" <<<"$argv_err" &&
    [ -z "$(pp_left)" ]; } ||
    pp_detail="$tag: exit $argv_rc (want $want_rc); dune calls: ${argv_calls:-<none>}; out: $argv_out; stderr: $argv_err"
  case $tag in cc*)
    pp_cmd=$pp_train_cmd pp_cover='runtest train'
    if [ "$tag" = cc-no-train ]; then
      pp_cmd='runtest -j 4' pp_cover=runtest
      if grep -qF 'test-run: prepush: train:' <<<"$argv_err"; then
        pp_detail="$tag: unexpected train name before cross-cutting refusal; $argv_err"
      fi
    elif ! grep -qxF 'test-run: prepush: train: @b/train-z' <<<"$argv_err"; then
      pp_detail="$tag: missing train name before cross-cutting refusal; $argv_err"
    fi
    # shellcheck disable=SC2016 # literal backticks: the quoted command
    pp_advice=$(printf '(`env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc %s`, then `tools/owed-run.sh record <its run directory>`)' "$pp_cmd")
    { grep -qF "$pp_advice" <<<"$argv_err" &&
      [ "$(bash "$HERE/owed-run.sh" cmd-cover "$pp_cmd")" = "$pp_cover" ]; } ||
      pp_detail="$tag: the refusal names no recordable full-suite run; $argv_err" ;;
  esac
  case $tag in cc-tier*)
    for route in 'tests that exercise the change' 'applicable full-list slow- aliases' 'plus a full-suite run on a CPU-only box before the merge' 'all named in the PR body' 'then dune build @check'; do
      grep -qF "$route" <<<"$argv_err" || pp_detail="$tag: missing recovery route: $route; $argv_err"
    done ;;
  esac
  case $tag in cc*)
    label="prepush $args: cross-cutting refusal gives recordable coverage $pp_cover"
    if [ -z "$pp_detail" ]; then report 0 "$label"; else report 1 "$label" "$pp_detail"; fi
    pp_detail= ;;
  esac
done
if [ -z "$pp_detail" ]; then report 0 "$pp_refuse_label"; else report 1 "$pp_refuse_label" "$pp_detail"; fi
# Negative control: undo only the dedicated first-tier refusal.
perl -pe 's/if \[ "\$pp_cross" = 1 \] && \[ "\$pp_tier" = 1 \]; then/if false; then/' "$pp_src" >"$repeat_root/tools/prepush-rewrite.sh"
PP_AFFECTED_OUT=$pp_out PP_AFFECTED_ERR=$pp_cc_err TMPDIR=$pp_tmp \
  argv_probe pp-wide-control prepush --since base --referenced-only
if [ "$argv_rc" = 2 ] && grep -qF 'this change is CROSS-CUTTING' <<<"$argv_err" &&
   ! grep -qF 'the first tier is itself cross-cutting (9 of 10 aliases)' <<<"$argv_err"; then
  report 0 'prepush wide first tier: reverting its message loses the oracle'
else report 1 'prepush wide first tier: reverting its message loses the oracle' "$argv_err"; fi
cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"

# The verdict is the trailer (gh-ocannl-1921): `STDERR LINES ('~' between
# them)|affected's exit|prepush's exit|what its stderr says`, exit 0 a run of
# the four kept aliases. The prose decides nothing: CROSS-CUTTING or INCOMPLETE
# prose over an `ok` trailer runs, a cross-cutting trailer with no prose does
# not. No trailer, two, one that is not the last line, an unknown one, and one
# at odds with the exit status (incomplete is exit 3, and only it) run nothing.
pp_verdict_cases=(
  "affected: verdict=ok|0|0|4 of the 7 alias(es)"
  "affected: CROSS-CUTTING: 9 of the 10 per-test aliases rank first~affected: 7 alias(es); INCOMPLETE, see UNMAPPED above~affected: verdict=ok|0|0|4 of the 7 alias(es)"
  "affected: verdict=cross-cutting|0|2|is CROSS-CUTTING"
  "affected: verdict=incomplete|3|3|the list is INCOMPLETE"
  "affected: verdict=cross-cutting,incomplete|3|2|is CROSS-CUTTING"
  "affected: CROSS-CUTTING: 9 of the 10 per-test aliases rank first|0|2|printed no verdict trailer"
  "affected: 7 alias(es) from 2 changed path(s)|0|2|printed no verdict trailer"
  "affected: 7 alias(es); INCOMPLETE, see UNMAPPED above|3|2|printed no verdict trailer"
  "|0|2|printed no verdict trailer"
  "affected: verdict=ok~affected: a later line|0|2|printed no verdict trailer"
  "affected: verdict=ok~affected: verdict=ok|0|2|printed no verdict trailer"
  "affected: verdict=cross-cutting~affected: verdict=ok|0|2|printed no verdict trailer"
  " affected: verdict=ok|0|2|printed no verdict trailer"
  "affected: verdict=|0|2|a verdict this runner does not know: ''"
  "affected: verdict=fine|0|2|a verdict this runner does not know: 'fine'"
  "affected: verdict=OK|0|2|a verdict this runner does not know: 'OK'"
  "affected: verdict=incomplete,cross-cutting|3|2|a verdict this runner does not know: 'incomplete,cross-cutting'"
  "affected: verdict=ok|3|2|exited 3 with the verdict 'ok'"
  "affected: verdict=cross-cutting|3|2|exited 3 with the verdict 'cross-cutting'"
  "affected: verdict=incomplete|0|2|exited 0 with the verdict 'incomplete'"
  "affected: verdict=cross-cutting,incomplete|0|2|exited 0 with the verdict 'cross-cutting,incomplete'"
)
pp_verdict_check() { # CASE -> $pp_detail, empty when prepush answers it as written
  local lines rc want_rc want pp_kept
  pp_kept='build @a/runtest-x @@runtest-root @a/runtest-slow-ish @train-dir/runtest-q'
  pp_detail=
  IFS='|' read -r lines rc want_rc want <<<"$1"
  printf '%s' "$lines" | tr '~' '\n' >"$TMP/prepush-verdict.err"
  [ -z "$lines" ] || echo >>"$TMP/prepush-verdict.err"
  PP_AFFECTED_OUT=$pp_out PP_AFFECTED_ERR=$TMP/prepush-verdict.err PP_AFFECTED_RC=$rc \
    PP_AFFECTED_CALLS=$TMP/pp-verdict.affected TMPDIR=$pp_tmp argv_probe pp-verdict prepush --since base
  { [ "$argv_rc" = "$want_rc" ] && grep -qF -- "$want" <<<"$argv_err" && [ -z "$(pp_left)" ] &&
    { if [ "$want_rc" = 0 ]; then [ "$argv_calls" = "$pp_kept" ]; else [ -z "$argv_calls" ]; fi; }; } ||
    pp_detail="affected's stderr [$lines], exit $rc: exit $argv_rc (want $want_rc, saying '$want'); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
}
for probe in "${pp_verdict_cases[@]}"; do
  pp_verdict_check "$probe"
  [ -z "$pp_detail" ] || break
done
if [ -z "$pp_detail" ]; then report 0 "$pp_verdict_label"; else report 1 "$pp_verdict_label" "$pp_detail"; fi
# Negative control: prepush as it read the verdict before (the CROSS-CUTTING
# prose and the exit status). It answers only the two cases where a lone
# trailer and the exit status say what the prose would have: the first (ok)
# and the fourth (incomplete, exit 3). Every other case goes red.
pp_nc_label="negative control: reading affected's prose and exit status instead, every case but the two they also decide goes red"
if ! cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" \
     perl -0pe 's/\n    pp_verdict=.*?\n  }\n  pp_query\n/\n    pp_incomplete=\$((pp_rc \/ 3))\n    pp_cross=0\n    ! grep -q "^affected: CROSS-CUTTING:" "\$pp_dir\/affected.err" || pp_cross=1\n  }\n  pp_query\n/s' ||
   { grep -v '^ *#' "$repeat_root/tools/prepush-rewrite.sh" | grep -qF 'affected: verdict=' &&
     cut_why="grep: prepush-rewrite.sh still reads affected: verdict="; }; then
  report 1 "$pp_nc_label" "the mutant was not made: $cut_why"
else
  pp_held=
  for pp_i in "${!pp_verdict_cases[@]}"; do
    pp_verdict_check "${pp_verdict_cases[$pp_i]}"
    [ -n "$pp_detail" ] || pp_held="$pp_held $pp_i"
  done
  if [ "$pp_held" = " 0 3" ]; then report 0 "$pp_nc_label"; else report 1 "$pp_nc_label" "held under the mutant: cases${pp_held:- <none>} (want 0 3)"; fi
fi
cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"

# The harness commands (gh-ocannl-1929): `TAG|affected --harnesses' STDOUT
# LINES ('~' between them)|its exit|affected's list|its stderr|its exit|
# prepush's operands|prepush's exit|dune reached (kept) or not (none)|the
# commands named (named) or no line about them (silent)`. They are asked of
# `affected --harnesses --since BASE`, named as the LAST lines of stderr, the
# very last the one command that runs them for this BASE --
# after a run, after --list's list (stdout is still the list alone), after a
# cross-cutting or incomplete refusal and after a list with nothing to run --
# and never reach dune or change the exit status. A change reaching none (an
# `.ml`-only diff: the stand-in prints nothing) gets no line; a failed ask
# runs nothing.
pp_h_cmds="tools/test-a.sh~tools/test-b.sh --only '^1:'"
printf '%s\n' '@x/slow-a' '@y/train-b' >"$TMP/prepush-none.out"
pp_harness_cases=(
  "run|$pp_h_cmds|0|$pp_out|$pp_err|0|--since base build|0|kept|named"
  "ml-only|||$pp_out|$pp_err|0|--since base build|0|kept|silent"
  "list|$pp_h_cmds|0|$pp_out|$pp_err|0|--since base --list|0|none|named"
  "list-ml-only||0|$pp_out|$pp_err|0|--since base --list|0|none|silent"
  "cross-cutting|$pp_h_cmds|0|$pp_out|$pp_cc_err|0|--since base|2|none|named"
  "incomplete|$pp_h_cmds|0|$pp_out|$pp_inc_err|3|--since base|3|none|named"
  "list-incomplete|$pp_h_cmds|0|$pp_out|$pp_inc_err|3|--since base --list|3|none|named"
  "nothing-to-run|$pp_h_cmds|0|$TMP/prepush-none.out|$pp_err|0|--since base|0|none|named"
  "ask-failed|$pp_h_cmds|2|$pp_out|$pp_err|0|--since base build|2|none|silent"
)
pp_harness_check() { # CASE -> $pp_detail, empty when prepush answers it as written
  local tag hlines hrc out err arc args want_rc calls named n_count n_named pp_kept
  pp_kept='build @a/runtest-x @@runtest-root @a/runtest-slow-ish @train-dir/runtest-q'
  pp_detail=
  IFS='|' read -r tag hlines hrc out err arc args want_rc calls named <<<"$1"
  printf '%s' "$hlines" | tr '~' '\n' >"$TMP/prepush-harness.out"
  [ -z "$hlines" ] || echo >>"$TMP/prepush-harness.out"
  : >"$TMP/pp-h.affected.harnesses"
  # shellcheck disable=SC2086 # the case's operands, split on purpose
  PP_AFFECTED_OUT=$out PP_AFFECTED_ERR=$err PP_AFFECTED_RC=$arc PP_AFFECTED_CALLS=$TMP/pp-h.affected \
    PP_HARNESS_OUT=$TMP/prepush-harness.out PP_HARNESS_RC=${hrc:-0} TMPDIR=$pp_tmp argv_probe pp-h prepush $args
  n_count=$(grep -c 'harness command(s) this change reaches' <<<"$argv_err")
  n_named=$(grep -c '^test-run: prepush: harness: ' <<<"$argv_err")
  { [ "$argv_rc" = "$want_rc" ] && [ -z "$(pp_left)" ] &&
    [ "$(cat "$TMP/pp-h.affected.harnesses")" = "--harnesses --since base" ] &&
    { if [ "$calls" = kept ]; then [ "$argv_calls" = "$pp_kept" ]; else [ -z "$argv_calls" ]; fi; } &&
    { case $args in *--list*) [ "$argv_out" = "$(grep -E '/runtest-|^@@runtest-' "$out")" ] ;; esac; } &&
    { if [ "$named" = named ]; then
        [ "$n_count" = 1 ] && [ "$n_named" = 2 ] &&
          [ "$(tail -n 4 <<<"$argv_err" | sed '$d')" = "$(grep '^test-run: prepush: 2 harness command(s) this change reaches, named here and NOT run' <<<"$argv_err")
test-run: prepush: harness: tools/test-a.sh
test-run: prepush: harness: tools/test-b.sh --only '^1:'" ] &&
          # The closing line's command is held by tools/test-test-harnesses.sh, which runs it as
          # printed: naming the runner here would make every edit of it reach this whole harness.
          case $(tail -n 1 <<<"$argv_err") in
            'test-run: prepush: run them before pushing, as one command that takes its own --cpu slot: '*' --affected --since base') ;;
            *) false ;;
          esac
      else
        [ "$n_count" = 0 ] && [ "$n_named" = 0 ]
      fi; } &&
    { [ "$tag" != ask-failed ] || grep -qF 'the harness commands this change reaches are not known; nothing run' <<<"$argv_err"; }; } ||
    pp_detail="$tag ($args): exit $argv_rc (want $want_rc); dune calls: ${argv_calls:-<none>} (want $calls); harnesses asked: $(tr '\n' '|' <"$TMP/pp-h.affected.harnesses"); out: $argv_out; stderr: $argv_err"
}
for probe in "${pp_harness_cases[@]}"; do
  pp_harness_check "$probe"
  [ -z "$pp_detail" ] || break
done
if [ -z "$pp_detail" ]; then report 0 "$pp_harness_label"; else report 1 "$pp_harness_label" "$pp_detail"; fi
pp_harness_control() { # LABEL FROM TO WANT: the cases WANT alone hold under the mutant
  local label="negative control: $1" want=$4
  if ! FROM=$2 TO=$3 cut_mutant prepush-rewrite.sh "$pp_src" "$repeat_root/tools/prepush-rewrite.sh" \
       perl -0pe 'BEGIN { $n = 0 } $n += s/\Q$ENV{FROM}\E/$ENV{TO}/g;
         END { if ($n != 1) { print STDERR "$n places hold the text to rewrite, want 1\n"; $? = 1 } }'; then
    report 1 "$label" "the mutant was not made: $cut_why"
    return
  fi
  pp_held=
  for pp_i in "${!pp_harness_cases[@]}"; do
    pp_harness_check "${pp_harness_cases[$pp_i]}"
    [ -n "$pp_detail" ] || pp_held="$pp_held $pp_i"
  done
  if [ "$pp_held" = "$want" ]; then report 0 "$label"; else report 1 "$label" "held under the mutant: cases${pp_held:- <none>} (want$want)"; fi
}
# Prepush as it was (gh-ocannl-1829), keeping none of the commands it is told,
# and a closing line that does not carry the run's BASE. Only the cases with
# nothing to name hold: the two `.ml`-only ones (1, 3) and the failed ask (8).
pp_harness_control 'a prepush that names no harness command turns every case with one to name red' \
  '[ -z "$pp_line" ] || pp_harness+=("$pp_line")' ':' ' 1 3 8'
pp_harness_control 'a closing line naming another base than the run'\''s turns every case with one to name red' \
  '"$pp_base" ;;
        esac
      } >&2' '"master" ;;
        esac
      } >&2' ' 1 3 8'
cp "$pp_src" "$repeat_root/tools/prepush-rewrite.sh"
rm -f "$pp_stub"
}
harness_leg_run '98: prepush runs affected'\''s list without slow-/train- members #options' leg_98

test_run_close
