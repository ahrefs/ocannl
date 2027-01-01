#!/usr/bin/env bash
# Candidate plans, definitive verdict lines, locale, test reach cache and tier lists.
# Usage: tools/test-merge-build-check-plan.sh [--keep] [--only REGEX] [--list-legs]
. "$(cd "$(dirname "$0")" && pwd)/test-merge-build-check-common.sh"

if harness_leg 'a branch plan reads the selected merge and its record without building #branch-plan'; then
  fixture branch-plan
  fork=$(git -C "$R" rev-parse HEAD)
  first r.txt && commit_on base
  # The current base can bring its own merge gate changes along with its inputs.
  gate=$R/tools/merge-build-check.sh
  {
    IFS= read -r shebang
    printf '%s\n' "$shebang" "echo 'fixture: merge gate from the moved base'"
    cat
  } <"$gate" >"$gate.new" && chmod +x "$gate.new" && mv "$gate.new" "$gate"
  touch "$R/moved-marker" && commit_on base
  tip=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q side && last r.txt && commit_on side
  side=$(git -C "$R" rev-parse HEAD)
  owed "$OWED_FULL" add "$(run_line "$side" 'runtest -j 4')"
  [ "$orc" = 0 ] || { echo "fixture: the branch plan record could not be published" >&2; exit 1; }
  # A dirty caller is outside the committed merge. In particular, a caller-side
  # copy of the probe input must not influence the plan against the fork.
  touch "$R/moved-marker"
  before=$(git -C "$R" status --porcelain)
  plan_branch() {
    FAKE_PLAN_CALLER=$R FAKE_PLAN_BASE=$1 FAKE_PLAN_HEAD=$side run "${2:-$TMP/dunebin}" --plan --base "$1"
  }
  planned() {
    if [ "$rc" = 0 ] && [ ! -s "$TMP/record" ] && grep -qx "prepush --since $fork..$side --list --or-first-tier" "$TMP/record.tiers" &&
       ! grep -q '^fmt ' "$TMP/record.tiers" && [ "$(git -C "$R" rev-parse HEAD)" = "$side" ] &&
       [ "$(git -C "$R" status --porcelain)" = "$before" ] && has "$2" && has "$3" &&
       [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 1 ] && grep -qxF -- "$4" "$TMP/out"; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; $(cat "$TMP/record"); $(tiers); $(cat "$TMP/out")"; fi
  }
  printf '%s\n' '@test/operations/runtest-first' >"$TMP/branch-plan-tier"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/branch-plan-tier FAKE_REASON='x.ml (6 aliases)' plan_branch "$tip"
  planned 'a cross-cutting branch plan names the need and missing record' \
    'tests plan: CROSS-CUTTING (first tier selected)' 'owed-run needs: runtest (record does not admit' \
    'ship-pr-merge-plan: unadmitted runtest'
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/branch-plan-tier OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL plan_branch "$tip"
  planned 'a cross-cutting branch plan reads a record of the head' \
    'tests plan: CROSS-CUTTING (first tier selected)' 'owed-run needs: runtest (record admits)' \
    'ship-pr-merge-plan: admitted runtest'
  FAKE_CROSS_ON_MOVED_BASE=1 plan_branch "$fork"
  planned 'a narrow branch plan owes no record' 'tests plan: narrow' 'owed-run needs: none' \
    'ship-pr-merge-plan: nothing-owed'
  FAKE_CROSS_ON_MOVED_BASE=1 plan_branch "$tip"
  planned 'the same head is cross-cutting with no narrow first tier against the moved base' \
    'tests plan: CROSS-CUTTING -- the change is CROSS-CUTTING with no narrow first tier, so the whole list is owed' \
    'owed-run needs: runtest (record does not admit' \
    'ship-pr-merge-plan: unadmitted runtest'
  if has 'fixture: merge gate from the moved base'; then
    report 0 'the candidate plan uses the merge gate version the base brought'
  else report 1 'the candidate plan uses the merge gate version the base brought' "$(cat "$TMP/out")"; fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting FAKE_REASON='x.ml (6 aliases)' plan_branch "$tip"
  planned 'a wide first tier, which repeats the reason, leaves the default list its one reason' \
    'tests plan: CROSS-CUTTING -- the change is CROSS-CUTTING with no narrow first tier' \
    'tests tier: CROSS-CUTTING reason: x.ml (6 aliases)' 'ship-pr-merge-plan: unadmitted runtest'
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting plan_branch "$tip"
  planned 'a cross-cutting plan explains an empty first tier' \
    'tests plan: CROSS-CUTTING -- the change is CROSS-CUTTING and its first tier has no per-test alias, so the whole list is owed' \
    'owed-run needs: runtest (record does not admit' \
    'ship-pr-merge-plan: unadmitted runtest'
  awk 'BEGIN { for (i = 1; i <= 201; i++) print "@a/runtest-t" i }' >"$TMP/branch-plan-tier"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/branch-plan-tier plan_branch "$tip"
  planned 'a cross-cutting plan explains why a 201-alias first tier exceeds the limit' \
    'tests plan: CROSS-CUTTING -- the change is CROSS-CUTTING and its first tier is longer than the 200 aliases this build runs, so the whole list is owed' \
    'owed-run needs: runtest (record does not admit' \
    'ship-pr-merge-plan: unadmitted runtest'
  FAKE_OPAM_ROOT=$(cd "$R" && pwd -P) plan_branch "$fork" "$TMP/opambin"
  planned 'a branch plan resolves checkout-local opam before querying the candidate' \
    'dune is not on PATH; sourcing tools/opam-env.sh' 'owed-run needs: none' \
    'ship-pr-merge-plan: nothing-owed'
  FAKE_BAD_RULES=1 TMPDIR=$TMP plan_branch "$fork"
  raw=$(sed -n 's/^affected: rejected Dune answer, saved to //p' "$TMP/out")
  if [ "$rc" = 1 ] && [ -n "$raw" ] && grep -qx 'raw rejected Dune answer' "$raw" &&
     [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ]; then
    report 0 'the recorded raw Dune answer survives plan cleanup, with no verdict line'
  else report 1 'the recorded raw Dune answer survives plan cleanup, with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
  # The side needs a conflicting edit to the same line, relative to the fork.
  { echo conflict; tail -n +2 "$R/r.txt"; } >"$R/r.txt.new" && mv "$R/r.txt.new" "$R/r.txt" && commit_on side
  side=$(git -C "$R" rev-parse HEAD)
  plan_branch "$tip"
  if [ "$rc" = 1 ] && has 'plan: merge conflict' && has r.txt &&
     [ ! -s "$TMP/record" ] && [ ! -s "$TMP/record.tiers" ] &&
     [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ]; then
    report 0 'a conflicting branch plan reports the conflict before any tier is asked, with no verdict line'
  else report 1 'a conflicting branch plan reports the conflict before any tier is asked, with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
fi
if harness_leg 'merged_plan prints ship-pr-merge-plan verdicts and omits them on error #plan-verdict'; then
  plan_verdict_ok() { # LABEL WANT_LINE: exit 0, nothing built, exactly one verdict line matching WANT_LINE
    if [ "$rc" = 0 ] && [ ! -s "$TMP/record" ] && ! grep -q '^fmt ' "$TMP/record.tiers" &&
       [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 1 ] && grep -qxF -- "$2" "$TMP/out"; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  }
  R=$APART plan
  if [ "$rc" = 0 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ]; then
    report 0 '--plan alone asks no record and prints no ship-pr-merge-plan line'
  else report 1 '--plan alone asks no record and prints no ship-pr-merge-plan line' "exit $rc; $(cat "$TMP/out")"; fi
  R=$APART run "$TMP/dunebin" --plan-merge
  plan_verdict_ok '--plan-merge on a narrow merge prints nothing-owed' 'ship-pr-merge-plan: nothing-owed'
  printf '%s\n' '@test/training/train-a' >"$TMP/plan-train"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/plan-train \
    R=$APART run "$TMP/dunebin" --plan-merge
  plan_verdict_ok '--plan-merge without a record prints unadmitted with every need' \
    'ship-pr-merge-plan: unadmitted runtest @test/training/train-a'
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/plan-train \
    R=$APART run "$TMP/dunebin" --plan-merge
  plan_verdict_ok '--plan-merge with an admitting record prints admitted with every need' \
    'ship-pr-merge-plan: admitted runtest @test/training/train-a'
  mkdir -p "$TMP/train-sort-bin"
  train_real_sort=$(type -P sort)
  cat >"$TMP/train-sort-bin/sort" <<SHIM
#!/bin/sh
case \$* in
  *'/train-names') printf '%s\n' '@test/training/train-a'; exit 2 ;;
esac
exec "$train_real_sort" "\$@"
SHIM
  chmod +x "$TMP/train-sort-bin/sort"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/plan-train \
    R=$APART run "$TMP/train-sort-bin:$TMP/dunebin" --plan-merge
  if [ "$rc" = 1 ] && has 'tests tier unreadable: could not sort prepush train- names' &&
     ! has 'ship-pr-merge-plan:'; then
    report 0 'a failed train-name sort refuses the plan even with a valid alias and matching count'
  else report 1 'a failed train-name sort refuses the plan even with a valid alias and matching count' "exit $rc; $(cat "$TMP/out")"; fi
  plan_waivers=$TMP/plan-waivers.git
  git init -q --bare "$plan_waivers"
  R=$APART owed "$plan_waivers" waive --head "$APART_HEAD" --reason 'waived for plan verdict fixture'
  OCANNL_TOOL_OWED_RUN_URL=$plan_waivers FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$orc" = 0 ]; then
    plan_verdict_ok '--plan-merge with a waiver prints admitted' 'ship-pr-merge-plan: admitted runtest'
  else report 1 '--plan-merge with a waiver prints admitted' "waive exit $orc: $(cat "$TMP/owed-out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=3 FAKE_VERDICT=incomplete \
    R=$APART run "$TMP/dunebin" --plan-merge
  plan_verdict_ok '--plan-merge on an incomplete list without a record prints unadmitted runtest train' \
    'ship-pr-merge-plan: unadmitted runtest train'
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_PREPUSH_RC=3 FAKE_VERDICT=incomplete \
    R=$APART run "$TMP/dunebin" --plan-merge
  plan_verdict_ok '--plan-merge on an incomplete list with a full record prints admitted runtest train' \
    'ship-pr-merge-plan: admitted runtest train'
  OCANNL_TOOL_OWED_RUN_URL=$TMP/nowhere.git FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'owed-run needs: runtest (record unreadable; owed-run.sh exit 3)' &&
     has 'plan: owed-run.sh check could not read the record repository (exit 3)'; then
    report 0 '--plan-merge on an unreadable record repository exits 1 with no verdict line'
  else report 1 '--plan-merge on an unreadable record repository exits 1 with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
  mkdir -p "$TMP/fetchfailbin"
  ln -sf "$TMP/dunebin/dune" "$TMP/fetchfailbin/dune"
  cat >"$TMP/fetchfailbin/git" <<FAKEGIT
#!/bin/sh
for a do
  case \$a in
    fetch) echo 'fatal: unable to access remote: Connection reset by peer' >&2; exit 128 ;;
  esac
done
exec "$GIT" "\$@"
FAKEGIT
  chmod +x "$TMP/fetchfailbin/git"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    R=$APART run "$TMP/fetchfailbin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'could not be fetched within 60s: unreadable' &&
     has 'plan: owed-run.sh check could not read the record repository (exit 3)'; then
    report 0 '--plan-merge on a fetch-phase transport failure exits 1 with no verdict line'
  else report 1 '--plan-merge on a fetch-phase transport failure exits 1 with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
  noncommit_repo=$TMP/plan-noncommit.git
  git init -q --bare "$noncommit_repo"
  blob_sha=$(printf 'not a commit\n' | git -C "$APART" hash-object -w --stdin)
  git -C "$APART" push -q -f "$noncommit_repo" "$blob_sha:refs/owed-runs/$APART_HEAD"
  OCANNL_TOOL_OWED_RUN_URL=$noncommit_repo FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    R=$APART run "$TMP/dunebin" --plan-merge
  plan_verdict_ok '--plan-merge on a non-commit ref prints unadmitted (definitive foreign refusal)' \
    'ship-pr-merge-plan: unadmitted runtest'
  OCANNL_TOOL_OWED_RUN_FETCH_CAP=0 OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'plan: owed-run.sh check failed (exit 2)'; then
    report 0 'an owed-run.sh usage failure exits 1 with no verdict line'
  else report 1 'an owed-run.sh usage failure exits 1 with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
  fixture plan-empty-owed
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  printf '#!/bin/sh\nexit 1\n' >"$R/tools/owed-run.sh"
  chmod +x "$R/tools/owed-run.sh"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'plan: owed-run.sh check exited 1 with no output'; then
    report 0 'an empty-output exit-1 record check fails the plan with no verdict line'
  else report 1 'an empty-output exit-1 record check fails the plan with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
  fixture plan-one-parent
  run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'plan: tests tier unreadable: HEAD has no two sides with a merge base'; then
    report 0 '--plan-merge on a one-parent HEAD exits 1 with no verdict line'
  else report 1 '--plan-merge on a one-parent HEAD exits 1 with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi
fi
if harness_leg 'CROSS-CUTTING plans guard an unset locale without breaking C-locale filtering #plan-locale'; then
  fixture plan-locale
  cat >"$R/tools/owed-run.sh" <<'FAKE'
#!/bin/sh
if [ -n "${FAKE_LOCALE_OUT:-}" ]; then
  printf 'LANG=%s LC_ALL=%s LC_CTYPE=%s\n' \
    "${LANG-<unset>}" "${LC_ALL-<unset>}" "${LC_CTYPE-<unset>}" >"$FAKE_LOCALE_OUT"
fi
echo 'owed-run: admitted fixture'
exit 0
FAKE
  chmod +x "$R/tools/owed-run.sh"
  first x.ml && commit_on base
  locale_base=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q side && last x.ml && commit_on side
  locale_side=$(git -C "$R" rev-parse HEAD)
  merge_side
  run_locale() { # ENV_ARGS... -- PLAN_ARGS...
    local env_args=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do env_args+=("$1"); shift; done
    shift
    rc=0
    : >"$TMP/record"
    : >"$TMP/record.tiers"
    rm -f "$TMP/locale-seen"
    (cd "$R" && env ${env_args[@]+"${env_args[@]}"} PATH="$TMP/dunebin:$TMP/gitbin:$SYS_PATH" \
      FAKE_RECORD="$TMP/record" FAKE_LOCALE_OUT="$TMP/locale-seen" \
      "$BASH" tools/merge-build-check.sh "$@") >"$TMP/out" 2>&1 || rc=$?
  }
  printf '%s\n' '@test/operations/runtest-first' >"$TMP/locale-tier"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/locale-tier FAKE_REASON='x.ml (6 aliases)' \
    run_locale -u LANG -u LC_ALL LC_CTYPE=UTF-8 -- --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$TMP/record" ] &&
     has 'tests plan: CROSS-CUTTING (first tier selected)' &&
     grep -qxF 'merge-build-check: tests tier: CROSS-CUTTING reason: x.ml (6 aliases)' "$TMP/out" &&
     has 'owed-run needs: runtest (record admits)' &&
     grep -qxF 'ship-pr-merge-plan: admitted runtest' "$TMP/out" &&
     [ "$(cat "$TMP/locale-seen" 2>/dev/null)" = 'LANG=C LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 '--plan-merge on a CROSS-CUTTING merge with unset LANG/LC_ALL prints reason and verdict and exports LANG=C'
  else report 1 '--plan-merge on a CROSS-CUTTING merge with unset LANG/LC_ALL prints reason and verdict and exports LANG=C' \
    "exit $rc; locale=$(cat "$TMP/locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/locale-tier FAKE_REASON='x.ml (6 aliases)' \
    run_locale LANG= LC_ALL= LC_CTYPE=UTF-8 -- --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: admitted runtest' "$TMP/out" &&
     [ "$(cat "$TMP/locale-seen" 2>/dev/null)" = 'LANG=C LC_ALL= LC_CTYPE=UTF-8' ]; then
    report 0 '--plan-merge with empty LANG/LC_ALL exports LANG=C while keeping LC_CTYPE'
  else report 1 '--plan-merge with empty LANG/LC_ALL exports LANG=C while keeping LC_CTYPE' \
    "exit $rc; locale=$(cat "$TMP/locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  non_ascii_reason=$(printf 'x\303\251.ml (6 aliases)')
  utf8_ctype=
  for cand in UTF-8 C.UTF-8 en_US.UTF-8; do
    if env -u LANG -u LC_ALL "LC_CTYPE=$cand" grep -qx '[[:print:]][[:print:]]*' <<<"$non_ascii_reason" 2>/dev/null; then
      utf8_ctype=$cand
      break
    fi
  done
  if [ -z "$utf8_ctype" ]; then
    skip 'show_cross_reason still rejects non-ASCII bytes under a UTF-8 LC_CTYPE' \
      'no UTF-8 LC_CTYPE candidate (UTF-8, C.UTF-8, en_US.UTF-8) makes unforced grep accept non-ASCII bytes on this host'
  else
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/locale-tier FAKE_REASON=$non_ascii_reason \
      run_locale -u LANG -u LC_ALL "LC_CTYPE=$utf8_ctype" -- --plan-merge
    if [ "$rc" = 0 ] && ! has 'CROSS-CUTTING reason:' &&
       grep -qxF 'ship-pr-merge-plan: admitted runtest' "$TMP/out"; then
      report 0 'show_cross_reason still rejects non-ASCII bytes under a UTF-8 LC_CTYPE'
    else report 1 'show_cross_reason still rejects non-ASCII bytes under a UTF-8 LC_CTYPE' \
      "LC_CTYPE=$utf8_ctype; exit $rc; $(cat "$TMP/out")"; fi
  fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/locale-tier FAKE_REASON='x.ml (6 aliases)' \
    run_locale -u LC_ALL LANG=en_US.UTF-8 LC_CTYPE=UTF-8 -- --plan-merge
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/locale-seen" 2>/dev/null)" = 'LANG=en_US.UTF-8 LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 'a caller-supplied LANG is preserved untouched'
  else report 1 'a caller-supplied LANG is preserved untouched' \
    "exit $rc; locale=$(cat "$TMP/locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/locale-tier FAKE_REASON='x.ml (6 aliases)' \
    run_locale -u LANG LC_ALL=POSIX LC_CTYPE=UTF-8 -- --plan-merge
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/locale-seen" 2>/dev/null)" = 'LANG=<unset> LC_ALL=POSIX LC_CTYPE=UTF-8' ]; then
    report 0 'a caller-supplied LC_ALL is preserved untouched'
  else report 1 'a caller-supplied LC_ALL is preserved untouched' \
    "exit $rc; locale=$(cat "$TMP/locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  git -C "$R" checkout -q "$locale_side"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/locale-tier FAKE_REASON='x.ml (6 aliases)' \
    run_locale -u LANG -u LC_ALL LC_CTYPE=UTF-8 -- --plan --base "$locale_base"
  if [ "$rc" = 0 ] && [ ! -s "$TMP/record" ] &&
     has 'tests plan: CROSS-CUTTING (first tier selected)' &&
     grep -qxF 'merge-build-check: tests tier: CROSS-CUTTING reason: x.ml (6 aliases)' "$TMP/out" &&
     has 'owed-run needs: runtest (record admits)' &&
     grep -qxF 'ship-pr-merge-plan: admitted runtest' "$TMP/out" &&
     [ "$(cat "$TMP/locale-seen" 2>/dev/null)" = 'LANG=C LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 '--plan --base on a CROSS-CUTTING branch with unset LANG/LC_ALL prints reason and verdict and exports LANG=C'
  else report 1 '--plan --base on a CROSS-CUTTING branch with unset LANG/LC_ALL prints reason and verdict and exports LANG=C' \
    "exit $rc; locale=$(cat "$TMP/locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  # Standalone tools/owed-run.sh unset-locale guard (gh-ocannl-2484): leg-record
  # runs record_linux_shell inside a forked subshell calling local LC_ALL=C
  # helpers and git. Run from a fresh clean fixture (where fixture() committed
  # the real tools/owed-run.sh) and require publication in all four cases.
  git -C "$R" checkout -q base
  fixture owed-locale
  owed_locale_bin="$TMP/owed-locale-bin"
  mkdir -p "$owed_locale_bin" "$TMP/owed-locale-receipt"
  real_git=$(command -v git)
  cat >"$owed_locale_bin/git" <<EOF
#!/bin/sh
if [ -n "\${OWED_LOCALE_OUT:-}" ] && [ ! -e "\$OWED_LOCALE_OUT" ]; then
  printf 'LANG=%s LC_ALL=%s LC_CTYPE=%s\n' "\${LANG-<unset>}" "\${LC_ALL-<unset>}" "\${LC_CTYPE-<unset>}" >"\$OWED_LOCALE_OUT"
fi
exec "$real_git" "\$@"
EOF
  chmod +x "$owed_locale_bin/git"
  owed_bare="$TMP/owed-locale-bare.git"
  git init -q --bare "$owed_bare"
  owed_head=$(git -C "$R" rev-parse HEAD)
  printf 'linux-shell\n' >"$TMP/owed-locale-receipt/kind"
  printf '%s\n' "$owed_head" >"$TMP/owed-locale-receipt/head"
  : >"$TMP/owed-locale-receipt/dirty"
  printf 'Linux\n' >"$TMP/owed-locale-receipt/os"
  printf 'member:tools/test-promote.sh\n' >"$TMP/owed-locale-receipt/targets"
  printf '0\n' >"$TMP/owed-locale-receipt/exit"
  printf '/tmp/owed-locale-leg\n' >"$TMP/owed-locale-receipt/fleet-leg-run-record"
  printf 'member:tools/test-promote.sh\n' >"$TMP/owed-locale-receipt/fleet-leg-targets"
  run_owed_locale() { # ENV_ARGS... -- OWED_ARGS...
    local env_args=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do env_args+=("$1"); shift; done
    shift
    rc=0
    rm -f "$TMP/owed-locale-seen"
    (cd "$R" && env ${env_args[@]+"${env_args[@]}"} PATH="$owed_locale_bin:$SYS_PATH" \
      OWED_LOCALE_OUT="$TMP/owed-locale-seen" \
      FLEET_LEG_RECEIPT_DIR="$TMP/owed-locale-receipt" \
      OCANNL_TOOL_OWED_RUN_URL="$owed_bare" \
      OCANNL_TOOL_OWED_RUN_PUSH_RETRIES=0 OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 \
      "$BASH" tools/owed-run.sh "$@") >"$TMP/out" 2>&1 || rc=$?
  }
  run_owed_locale -u LANG -u LC_ALL LC_CTYPE=UTF-8 -- leg-record /tmp/owed-locale-leg req-1 "$owed_head"
  if [ "$rc" = 0 ] && grep -q 'owed-run: published refs/owed-runs/' "$TMP/out" &&
     [ "$(cat "$TMP/owed-locale-seen" 2>/dev/null)" = 'LANG=C LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 'standalone owed-run.sh leg-record with unset LANG/LC_ALL publishes from its subshell and exports LANG=C'
  else report 1 'standalone owed-run.sh leg-record with unset LANG/LC_ALL publishes from its subshell and exports LANG=C' \
    "exit $rc; locale=$(cat "$TMP/owed-locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  run_owed_locale LANG= LC_ALL= LC_CTYPE=UTF-8 -- leg-record /tmp/owed-locale-leg req-1 "$owed_head"
  if [ "$rc" = 0 ] && grep -q 'owed-run: published refs/owed-runs/' "$TMP/out" &&
     [ "$(cat "$TMP/owed-locale-seen" 2>/dev/null)" = 'LANG=C LC_ALL= LC_CTYPE=UTF-8' ]; then
    report 0 'standalone owed-run.sh with empty LANG/LC_ALL publishes and exports LANG=C while keeping LC_CTYPE'
  else report 1 'standalone owed-run.sh with empty LANG/LC_ALL publishes and exports LANG=C while keeping LC_CTYPE' \
    "exit $rc; locale=$(cat "$TMP/owed-locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  run_owed_locale -u LC_ALL LANG=en_US.UTF-8 LC_CTYPE=UTF-8 -- leg-record /tmp/owed-locale-leg req-1 "$owed_head"
  if [ "$rc" = 0 ] && grep -q 'owed-run: published refs/owed-runs/' "$TMP/out" &&
     [ "$(cat "$TMP/owed-locale-seen" 2>/dev/null)" = 'LANG=en_US.UTF-8 LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 'standalone owed-run.sh publishes and preserves caller-supplied LANG'
  else report 1 'standalone owed-run.sh publishes and preserves caller-supplied LANG' \
    "exit $rc; locale=$(cat "$TMP/owed-locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
  run_owed_locale -u LANG LC_ALL=POSIX LC_CTYPE=UTF-8 -- leg-record /tmp/owed-locale-leg req-1 "$owed_head"
  if [ "$rc" = 0 ] && grep -q 'owed-run: published refs/owed-runs/' "$TMP/out" &&
     [ "$(cat "$TMP/owed-locale-seen" 2>/dev/null)" = 'LANG=<unset> LC_ALL=POSIX LC_CTYPE=UTF-8' ]; then
    report 0 'standalone owed-run.sh publishes and preserves caller-supplied LC_ALL'
  else report 1 'standalone owed-run.sh publishes and preserves caller-supplied LC_ALL' \
    "exit $rc; locale=$(cat "$TMP/owed-locale-seen" 2>/dev/null); $(cat "$TMP/out")"; fi
fi
if harness_leg 'test-reach cache reuses matching candidate reach and checks owed records afresh #reach-cache'; then
  fixture reach-cache
  printf '#!/bin/sh\n:\n' >"$R/tools/test-one.sh"
  printf '#!/bin/sh\n:\n' >"$R/tools/test-two.sh"
  commit_on base && git -C "$R" branch -f side HEAD
  printf 'fixture-ignored.cfg\n' >"$R/.gitignore"
  commit_on base
  rc_base=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q side
  last x.ml
  last tools/sub/a.sh
  commit_on side
  rc_head=$(git -C "$R" rev-parse HEAD)

  rc_owed=$TMP/reach-cache-owed.git
  git init -q --bare "$rc_owed"
  rc_cache=$TMP/reach-cache-store
  rc_xdg=$TMP/reach-cache-xdg
  mkdir -p "$rc_xdg/dune"
  printf '(lang dune 3.20)\n' >"$rc_xdg/dune/config"
  rc_ws=$TMP/reach-cache-ws.dune
  printf '(lang dune 3.20)\n' >"$rc_ws"
  rc_switch=$TMP/reach-cache-switch
  rc_bin=$rc_switch/bin
  mkdir -p "$rc_switch/.opam-switch" "$rc_switch/lib/pkg_a" "$rc_switch/lib/ocaml" "$rc_bin"
  printf 'installed: ["dune.3.24.2"]\n' >"$rc_switch/.opam-switch/switch-state"
  printf 'version = "1.0"\n' >"$rc_switch/lib/pkg_a/META"
  printf 'destdir="."\npath="./ocaml:."\n' >"$rc_switch/lib/findlib.conf"
  printf 'version = "5.5.1"\n' >"$rc_switch/lib/ocaml/META.stdlib"
  cp "$TMP/dunebin/dune" "$rc_bin/dune"
  chmod +x "$rc_bin/dune"

  printf '%s\n' '@test/training/train-a' >"$TMP/rc-train"
  printf '%s\n' '@a/runtest-x' '@test/operations/runtest-cover' >"$TMP/rc-tier-list"
  printf '%s\n' 'affected: tools/sub/a.sh: named as a dependency by the rule of @test/operations/runtest-cover' >"$TMP/rc-named"

  rc_run() { # BIN_PREFIX [ARG...]
    local prefix=$1
    shift
    OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$rc_cache \
      XDG_CONFIG_HOME=$rc_xdg OPAM_SWITCH_PREFIX=$rc_switch \
      OCANNL_TOOL_OWED_RUN_URL=${RC_OWED_URL:-$rc_owed} \
      FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
      FAKE_TIER_LIST=$TMP/rc-tier-list FAKE_NAMED=$TMP/rc-named \
      FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/rc-train \
      FAKE_REASON='x.ml (6 aliases)' \
      run "$prefix" "$@"
  }
  rc_asked_prepush() { grep -q '^prepush ' "$TMP/record.tiers"; }

  # 1. Pre-push --plan --base misses cache and reports unadmitted.
  rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base"
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach' &&
     has 'merge-build-check: tests tier: CROSS-CUTTING reason: x.ml (6 aliases)' &&
     has 'harness tier: tools/sub/a.sh is named as a dependency by @test/operations/runtest-cover, which the tests tier runs' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest @test/training/train-a' "$TMP/out"; then
    report 0 'first --plan --base computes reach, populates cache and reports unadmitted'
  else report 1 'first --plan --base computes reach, populates cache and reports unadmitted' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi

  # Publish the owed-run record to the SAME bare repository (pre-push -> record -> post-push).
  owed "$rc_owed" add "$(run_line "$rc_head" 'build @runtest @train -j 4')"
  [ "$orc" = 0 ] || { echo "fixture: reach-cache record could not be published" >&2; exit 1; }

  # 2. Post-push --plan --base reuses cached reach without asking prepush, checks record afresh.
  rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base"
  if [ "$rc" = 0 ] && ! rc_asked_prepush && has 'merge-build-check: tests plan: reused cached reach' &&
     has 'merge-build-check: tests tier: CROSS-CUTTING reason: x.ml (6 aliases)' &&
     has 'harness tier: tools/sub/a.sh is named as a dependency by @test/operations/runtest-cover, which the tests tier runs' &&
     grep -qxF 'ship-pr-merge-plan: admitted runtest @test/training/train-a' "$TMP/out"; then
    report 0 'second --plan --base reuses cached reach while checking the published owed-run record afresh'
  else report 1 'second --plan --base reuses cached reach while checking the published owed-run record afresh' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi

  # 3. Same candidate merged on HEAD: --plan-merge and full merge build both reuse the cache.
  merge_side
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && ! rc_asked_prepush && has 'merge-build-check: tests plan: reused cached reach' &&
     grep -qxF 'ship-pr-merge-plan: admitted runtest @test/training/train-a' "$TMP/out"; then
    report 0 '--plan-merge reuses reach cached by --plan --base for the same candidate merge'
  else report 1 '--plan-merge reuses reach cached by --plan --base for the same candidate merge' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi

  rc_run "$TMP/linuxbin:$rc_bin"
  if [ "$rc" = 0 ] && ! rc_asked_prepush &&
     grep -qxF 'build --root . -j 4 @a/runtest-x @test/operations/runtest-cover' "$TMP/record" &&
     ! grep -q '^shell ' "$TMP/record" &&
     has 'harness tier: tools/sub/a.sh is named as a dependency by @test/operations/runtest-cover, which the tests tier runs' &&
     has 'merge-build-check: tests reach: reused cached result' &&
     has 'merge-build-check: passed'; then
    report 0 'full merge build reuses cached reach, builds restored aliases and settles harness coverage'
  else report 1 'full merge build reuses cached reach, builds restored aliases and settles harness coverage' \
    "exit $rc; record=$(cat "$TMP/record"); tiers=$(tiers); $(cat "$TMP/out")"; fi

  # Full merge build still checks owed-run record afresh even on a cache hit.
  RC_OWED_URL=$OWED_EMPTY rc_run "$TMP/linuxbin:$rc_bin"
  if [ "$rc" = 1 ] && ! rc_asked_prepush &&
     has 'no owed-run record for' && ! has 'merge-build-check: passed'; then
    report 0 'full merge build still refuses an unadmitted record on a reach cache hit'
  else report 1 'full merge build still refuses an unadmitted record on a reach cache hit' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi

  # Ship-pr failed build logs stay byte-identical between cached and uncached runs.
  SHIP_PR_MERGE_BASE_SHA=$rc_base SHIP_PR_MERGE_HEAD_SHA=$rc_head FAKE_TESTS_RC=1 \
    rc_run "$TMP/linuxbin:$rc_bin"
  rc_fail_cached=$rc
  rc_fail_cached_asked=0; rc_asked_prepush && rc_fail_cached_asked=1
  cp "$TMP/out" "$TMP/rc-fail-cached"
  SHIP_PR_MERGE_BASE_SHA=$rc_base SHIP_PR_MERGE_HEAD_SHA=$rc_head FAKE_TESTS_RC=1 \
    OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=off \
    XDG_CONFIG_HOME=$rc_xdg OPAM_SWITCH_PREFIX=$rc_switch \
    OCANNL_TOOL_OWED_RUN_URL=$rc_owed \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_LIST=$TMP/rc-tier-list FAKE_NAMED=$TMP/rc-named \
    FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/rc-train \
    FAKE_REASON='x.ml (6 aliases)' \
    run "$TMP/linuxbin:$rc_bin"
  if [ "$rc_fail_cached" = 1 ] && [ "$rc_fail_cached_asked" = 0 ] && [ "$rc" = 1 ] &&
     rc_asked_prepush && cmp -s "$TMP/rc-fail-cached" "$TMP/out" && ! has 'reused cached'; then
    report 0 'failed ship-pr merge builds emit byte-identical logs on cached and uncached runs'
  else report 1 'failed ship-pr merge builds emit byte-identical logs on cached and uncached runs' \
    "exits $rc_fail_cached/$rc asked_cached=$rc_fail_cached_asked; $(diff "$TMP/rc-fail-cached" "$TMP/out")"; fi

  # 4. Invalidation on candidate/tree/worktree/ignored-file changes.
  rc_merge_sha=$(git -C "$R" rev-parse HEAD)
  base_alone_sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'base alone')
  git -C "$R" checkout -q --detach "$base_alone_sha"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'base-alone tree (same parents, base tree) misses the merged-tree reach cache'
  else report 1 'base-alone tree (same parents, base tree) misses the merged-tree reach cache' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  git -C "$R" checkout -q "$rc_merge_sha"

  # Dirty working tree bypasses cache (neither reads nor corrupts the clean entry).
  printf 'dirty\n' >>"$R/r.txt"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'a dirty working tree bypasses the reach cache'
  else report 1 'a dirty working tree bypasses the reach cache' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  git -C "$R" checkout -q -- r.txt
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && ! rc_asked_prepush && has 'reused cached reach'; then
    report 0 'restoring the clean working tree hits the original cached entry again'
  else report 1 'restoring the clean working tree hits the original cached entry again' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi

  # Git assume-unchanged and skip-worktree index flags hide edits from git status; both must bypass.
  git -C "$R" update-index --assume-unchanged x.ml
  printf 'hidden-edit\n' >>"$R/x.ml"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'assume-unchanged index flag bypasses the reach cache even when git status is empty'
  else report 1 'assume-unchanged index flag bypasses the reach cache even when git status is empty' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  git -C "$R" update-index --no-assume-unchanged x.ml
  git -C "$R" checkout -q -- x.ml
  git -C "$R" update-index --skip-worktree x.ml
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'skip-worktree index flag bypasses the reach cache'
  else report 1 'skip-worktree index flag bypasses the reach cache' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  git -C "$R" update-index --no-skip-worktree x.ml

  # Ignored non-directory file invalidates cache when added or edited.
  printf 'v1\n' >"$R/fixture-ignored.cfg"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'adding an ignored non-directory file invalidates the reach cache'
  else report 1 'adding an ignored non-directory file invalidates the reach cache' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  printf 'v2-changed\n' >"$R/fixture-ignored.cfg"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'editing an ignored non-directory file invalidates the reach cache'
  else report 1 'editing an ignored non-directory file invalidates the reach cache' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  rm -f "$R/fixture-ignored.cfg"

  # 5. Invalidation on Dune / toolchain / env / OS inputs.
  OCANNL_BACKEND=metal rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'changing OCANNL_BACKEND invalidates the reach cache'
  else report 1 'changing OCANNL_BACKEND invalidates the reach cache' "exit $rc; $(tiers)"; fi

  DUNE_PROFILE=release rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'changing DUNE_PROFILE invalidates the reach cache'
  else report 1 'changing DUNE_PROFILE invalidates the reach cache' "exit $rc; $(tiers)"; fi

  OCANNL_TOOL_AFFECTED_PROBE=0 rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'changing OCANNL_TOOL_AFFECTED_PROBE invalidates the reach cache'
  else report 1 'changing OCANNL_TOOL_AFFECTED_PROBE invalidates the reach cache' "exit $rc; $(tiers)"; fi

  DUNE_WORKSPACE=$rc_ws rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  rc_ws_first_hit=0
  rc_asked_prepush && rc_ws_first_hit=1
  printf '(lang dune 3.20)\n(context default)\n' >"$rc_ws"
  DUNE_WORKSPACE=$rc_ws rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && [ "$rc_ws_first_hit" = 1 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'setting and editing DUNE_WORKSPACE invalidates the reach cache'
  else report 1 'setting and editing DUNE_WORKSPACE invalidates the reach cache' "exit $rc; first=$rc_ws_first_hit; $(tiers)"; fi

  printf '(lang dune 3.20)\n(cache disabled)\n' >"$rc_xdg/dune/config"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'editing user dune config under XDG_CONFIG_HOME invalidates the reach cache'
  else report 1 'editing user dune config under XDG_CONFIG_HOME invalidates the reach cache' "exit $rc; $(tiers)"; fi

  printf 'installed: ["dune.3.24.2" "cudajit.0.8.0"]\n' >"$rc_switch/.opam-switch/switch-state"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'changing opam switch-state invalidates the reach cache'
  else report 1 'changing opam switch-state invalidates the reach cache' "exit $rc; $(tiers)"; fi

  mkdir -p "$rc_switch/lib/pkg_b"
  printf 'version = "2.0"\n' >"$rc_switch/lib/pkg_b/META"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'installing a package META under the switch lib directory invalidates the reach cache'
  else report 1 'installing a package META under the switch lib directory invalidates the reach cache' "exit $rc; $(tiers)"; fi

  # Flat META.<package> in OCAMLPATH (including same-length in-place edits) invalidates cache.
  rc_ocamlpath=$TMP/rc-ocamlpath
  mkdir -p "$rc_ocamlpath"
  printf 'version = "1.0"\n' >"$rc_ocamlpath/META.pkg_c"
  OCAMLPATH=$rc_ocamlpath rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  rc_flat_1=0; rc_asked_prepush && rc_flat_1=1
  OCAMLPATH=$rc_ocamlpath rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  rc_flat_2=0; ! rc_asked_prepush && has 'reused cached reach' && rc_flat_2=1
  printf 'version = "2.0"\n' >"$rc_ocamlpath/META.pkg_c"
  OCAMLPATH=$rc_ocamlpath rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && [ "$rc_flat_1" = 1 ] && [ "$rc_flat_2" = 1 ] &&
     rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'editing a flat META.<package> file in OCAMLPATH invalidates the reach cache'
  else report 1 'editing a flat META.<package> file in OCAMLPATH invalidates the reach cache' \
    "exit $rc; m1=$rc_flat_1 h2=$rc_flat_2; $(tiers)"; fi

  # Mid-query input mutation prevents publishing under the stale pre-query key.
  rc_mid_cache=$TMP/reach-cache-mid
  FAKE_MUTATE_FILE="$rc_switch/.opam-switch/switch-state" \
    rc_cache=$rc_mid_cache rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  rc_mid_entries=$(find "$rc_mid_cache" -maxdepth 1 -name 'reach-*.v1' 2>/dev/null | wc -l | tr -d ' ')
  if [ "$rc" = 0 ] && rc_asked_prepush && [ "$rc_mid_entries" = 0 ]; then
    report 0 'a mid-query switch-state change suppresses cache publication under the stale key'
  else report 1 'a mid-query switch-state change suppresses cache publication under the stale key' \
    "exit $rc; entries=$rc_mid_entries; $(cat "$TMP/out")"; fi

  printf '# modified dune shim\n' >>"$rc_bin/dune"
  rc_run "$TMP/linuxbin:$rc_bin" --plan-merge
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'modifying the dune executable invalidates the reach cache'
  else report 1 'modifying the dune executable invalidates the reach cache' "exit $rc; $(tiers)"; fi

  # Different host OS (Darwin vs Linux) misses and preserves Linux shell leg output on Darwin hits.
  rc_darwin_reach=$TMP/rc-darwin-reach
  printf 'tools/sub/a.sh\ttools/test-one.sh\n' >"$rc_darwin_reach"
  FAKE_REACH=$rc_darwin_reach RC_OWED_URL=$OWED_EMPTY rc_run "$TMP/darwinbin:$rc_bin" --plan-merge
  rc_darwin_1=$rc
  rc_darwin_asked_1=0; rc_asked_prepush && rc_darwin_asked_1=1
  FAKE_REACH=$rc_darwin_reach RC_OWED_URL=$OWED_EMPTY rc_run "$TMP/darwinbin:$rc_bin" --plan-merge
  if [ "$rc_darwin_1" = 0 ] && [ "$rc_darwin_asked_1" = 1 ] && [ "$rc" = 0 ] &&
     ! rc_asked_prepush && has 'reused cached reach' &&
     has 'linux-shell leg:' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest @test/training/train-a linux:member:tools/test-one.sh' "$TMP/out"; then
    report 0 'Darwin host misses Linux cache entry and preserves linux-shell needs on Darwin cache hit'
  else report 1 'Darwin host misses Linux cache entry and preserves linux-shell needs on Darwin cache hit' \
    "rc1=$rc_darwin_1 asked1=$rc_darwin_asked_1 rc2=$rc; $(tiers); $(cat "$TMP/out")"; fi

  # 6. Moved base and moved head invalidate cache.
  git -C "$R" checkout -q base
  git -C "$R" reset -q --hard "$rc_base"
  first r.txt && commit_on base
  rc_base2=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q side
  rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'a moved base invalidates the reach cache'
  else report 1 'a moved base invalidates the reach cache' "exit $rc; $(tiers)"; fi
  last r.txt && commit_on side
  rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
  if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
    report 0 'a moved head invalidates the reach cache'
  else report 1 'a moved head invalidates the reach cache' "exit $rc; $(tiers)"; fi

  # 7. Fail-closed safety: failures never cached; corrupt/symlink/group-writable entries rejected;
  # unwritable cache dir never fails the plan; default XDG/HOME and relative cache paths work.
  rc_safe_cache=$TMP/reach-cache-safe
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$rc_safe_cache \
    XDG_CONFIG_HOME=$rc_xdg OPAM_SWITCH_PREFIX=$rc_switch \
    FAKE_VERDICT=none run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
  if [ "$rc" = 1 ] && [ ! -d "$rc_safe_cache" ]; then
    report 0 'a failed tests-tier read writes no cache entry'
  else report 1 'a failed tests-tier read writes no cache entry' "exit $rc; dir=$(ls -la "$rc_safe_cache" 2>&1)"; fi

  # Populate rc_safe_cache once, then check pruning safety and tamper handling.
  mkdir -p "$rc_safe_cache"
  rc_unrelated_tmp=$rc_safe_cache/.tmp.unrelated
  rc_unrelated_v1=$rc_safe_cache/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef.v1
  rc_stale_stage=$rc_safe_cache/.ocannl-reach-tmp.0000000000000000000000000000000000000000000000000000000000000000.99999.000001
  : >"$rc_unrelated_tmp" && touch -t 202001010000 "$rc_unrelated_tmp"
  : >"$rc_unrelated_v1" && touch -t 202001010000 "$rc_unrelated_v1"
  : >"$rc_stale_stage" && touch -t 202001010000 "$rc_stale_stage"
  rc_cache=$rc_safe_cache rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
  if [ "$rc" = 0 ] && [ -f "$rc_unrelated_tmp" ] && [ -f "$rc_unrelated_v1" ] && [ ! -e "$rc_stale_stage" ]; then
    report 0 'cache pruning removes stale reach staging files while preserving unrelated .tmp.* and *.v1 files'
  else report 1 'cache pruning removes stale reach staging files while preserving unrelated .tmp.* and *.v1 files' \
    "exit $rc; ls=$(ls -la "$rc_safe_cache" 2>&1)"; fi
  rc_entry=$(find "$rc_safe_cache" -maxdepth 1 -name 'reach-*.v1' | head -n 1)
  if [ -n "$rc_entry" ]; then
    cp "$rc_entry" "$TMP/rc-good-entry"
    # (a) Truncated entry (missing end trailer) -> rejected as miss, overwritten cleanly.
    head -n 4 "$TMP/rc-good-entry" >"$rc_entry"
    rc_cache=$rc_safe_cache rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
    if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
      report 0 'a truncated cache entry is rejected as a miss and recomputed'
    else report 1 'a truncated cache entry is rejected as a miss and recomputed' "exit $rc; $(tiers)"; fi
    # (b) Key mismatch inside entry -> rejected as miss.
    sed 's/^key	.*/key	0000000000000000000000000000000000000000000000000000000000000000/' \
      "$TMP/rc-good-entry" >"$rc_entry"
    rc_cache=$rc_safe_cache rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
    if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
      report 0 'a key-mismatched cache entry is rejected as a miss'
    else report 1 'a key-mismatched cache entry is rejected as a miss' "exit $rc; $(tiers)"; fi
    # (c) Symlink entry -> rejected as miss.
    rm -f "$rc_entry" && ln -s "$TMP/rc-good-entry" "$rc_entry"
    rc_cache=$rc_safe_cache rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
    if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
      report 0 'a symlinked cache entry is rejected as a miss'
    else report 1 'a symlinked cache entry is rejected as a miss' "exit $rc; $(tiers)"; fi
    # (d) Group-writable entry -> rejected as miss.
    cp "$TMP/rc-good-entry" "$rc_entry" && chmod 0620 "$rc_entry"
    rc_cache=$rc_safe_cache rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
    if [ "$rc" = 0 ] && rc_asked_prepush && ! has 'reused cached reach'; then
      report 0 'a group-writable cache entry is rejected as a miss'
    else report 1 'a group-writable cache entry is rejected as a miss' "exit $rc; $(tiers)"; fi
  else
    report 1 'cache entry file was created in rc_safe_cache' 'no *.v1 file found'
  fi

  # Unwritable cache path (regular file) never fails the plan.
  rc_not_a_dir=$TMP/reach-cache-not-a-dir
  : >"$rc_not_a_dir"
  rc_cache=$rc_not_a_dir rc_run "$TMP/linuxbin:$rc_bin" --plan --base "$rc_base2"
  if [ "$rc" = 0 ] && rc_asked_prepush; then
    report 0 'an unwritable cache path falls back cleanly without failing the plan'
  else report 1 'an unwritable cache path falls back cleanly without failing the plan' "exit $rc; $(cat "$TMP/out")"; fi

  # Default cache path under XDG_CACHE_HOME and HOME (when OCANNL_TOOL_MERGE_BUILD_REACH_CACHE is unset).
  rc_def_xdg=$TMP/rc-default-xdg
  rc_def_home=$TMP/rc-default-home
  mkdir -p "$rc_def_xdg" "$rc_def_home"
  (cd "$R" && env -u OCANNL_TOOL_MERGE_BUILD_REACH_CACHE \
    XDG_CACHE_HOME="$rc_def_xdg" XDG_CONFIG_HOME="$rc_xdg" HOME="$rc_def_home" \
    OPAM_SWITCH_PREFIX="$rc_switch" OCANNL_TOOL_OWED_RUN_URL="$OWED_EMPTY" \
    PATH="$TMP/linuxbin:$rc_bin:$TMP/gitbin:$SYS_PATH" FAKE_RECORD="$TMP/record" \
    "$BASH" tools/merge-build-check.sh --plan --base "$rc_base2") >"$TMP/out" 2>&1
  rc_xdg_1=$?
  : >"$TMP/record.tiers"
  (cd "$R" && env -u OCANNL_TOOL_MERGE_BUILD_REACH_CACHE \
    XDG_CACHE_HOME="$rc_def_xdg" XDG_CONFIG_HOME="$rc_xdg" HOME="$rc_def_home" \
    OPAM_SWITCH_PREFIX="$rc_switch" OCANNL_TOOL_OWED_RUN_URL="$OWED_EMPTY" \
    PATH="$TMP/linuxbin:$rc_bin:$TMP/gitbin:$SYS_PATH" FAKE_RECORD="$TMP/record" \
    "$BASH" tools/merge-build-check.sh --plan --base "$rc_base2") >"$TMP/out" 2>&1
  rc_xdg_2=$?
  if [ "$rc_xdg_1" = 0 ] && [ "$rc_xdg_2" = 0 ] && ! rc_asked_prepush &&
     has 'reused cached reach' && [ -d "$rc_def_xdg/ocannl/merge-build-reach" ]; then
    report 0 'unset cache override defaults to XDG_CACHE_HOME/ocannl/merge-build-reach'
  else report 1 'unset cache override defaults to XDG_CACHE_HOME/ocannl/merge-build-reach' \
    "rc=$rc_xdg_1/$rc_xdg_2; $(tiers); $(cat "$TMP/out")"; fi

  (cd "$R" && env -u OCANNL_TOOL_MERGE_BUILD_REACH_CACHE -u XDG_CACHE_HOME \
    XDG_CONFIG_HOME="$rc_xdg" HOME="$rc_def_home" \
    OPAM_SWITCH_PREFIX="$rc_switch" OCANNL_TOOL_OWED_RUN_URL="$OWED_EMPTY" \
    PATH="$TMP/linuxbin:$rc_bin:$TMP/gitbin:$SYS_PATH" FAKE_RECORD="$TMP/record" \
    "$BASH" tools/merge-build-check.sh --plan --base "$rc_base2") >"$TMP/out" 2>&1
  rc_home_1=$?
  : >"$TMP/record.tiers"
  (cd "$R" && env -u OCANNL_TOOL_MERGE_BUILD_REACH_CACHE -u XDG_CACHE_HOME \
    XDG_CONFIG_HOME="$rc_xdg" HOME="$rc_def_home" \
    OPAM_SWITCH_PREFIX="$rc_switch" OCANNL_TOOL_OWED_RUN_URL="$OWED_EMPTY" \
    PATH="$TMP/linuxbin:$rc_bin:$TMP/gitbin:$SYS_PATH" FAKE_RECORD="$TMP/record" \
    "$BASH" tools/merge-build-check.sh --plan --base "$rc_base2") >"$TMP/out" 2>&1
  rc_home_2=$?
  if [ "$rc_home_1" = 0 ] && [ "$rc_home_2" = 0 ] && ! rc_asked_prepush &&
     has 'reused cached reach' && [ -d "$rc_def_home/.cache/ocannl/merge-build-reach" ]; then
    report 0 'without XDG_CACHE_HOME, cache defaults to HOME/.cache/ocannl/merge-build-reach'
  else report 1 'without XDG_CACHE_HOME, cache defaults to HOME/.cache/ocannl/merge-build-reach' \
    "rc=$rc_home_1/$rc_home_2; $(tiers); $(cat "$TMP/out")"; fi

  # Relative explicit cache path resolves against caller's initial cwd across --plan --base.
  rc_rel_cwd=$TMP/rc-rel-cwd
  mkdir -p "$rc_rel_cwd"
  (cd "$rc_rel_cwd" && OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=rel-store \
    XDG_CONFIG_HOME="$rc_xdg" OPAM_SWITCH_PREFIX="$rc_switch" OCANNL_TOOL_OWED_RUN_URL="$OWED_EMPTY" \
    PATH="$TMP/linuxbin:$rc_bin:$TMP/gitbin:$SYS_PATH" FAKE_RECORD="$TMP/record" \
    "$BASH" "$R/tools/merge-build-check.sh" --plan --base "$rc_base2") >"$TMP/out" 2>&1
  rc_rel_1=$?
  : >"$TMP/record.tiers"
  (cd "$rc_rel_cwd" && OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=rel-store \
    XDG_CONFIG_HOME="$rc_xdg" OPAM_SWITCH_PREFIX="$rc_switch" OCANNL_TOOL_OWED_RUN_URL="$OWED_EMPTY" \
    PATH="$TMP/linuxbin:$rc_bin:$TMP/gitbin:$SYS_PATH" FAKE_RECORD="$TMP/record" \
    "$BASH" "$R/tools/merge-build-check.sh" --plan --base "$rc_base2") >"$TMP/out" 2>&1
  rc_rel_2=$?
  if [ "$rc_rel_1" = 0 ] && [ "$rc_rel_2" = 0 ] && ! rc_asked_prepush &&
     has 'reused cached reach' && [ -d "$rc_rel_cwd/rel-store" ]; then
    report 0 'relative OCANNL_TOOL_MERGE_BUILD_REACH_CACHE resolves against caller cwd across --plan --base'
  else report 1 'relative OCANNL_TOOL_MERGE_BUILD_REACH_CACHE resolves against caller cwd across --plan --base' \
    "rc=$rc_rel_1/$rc_rel_2; $(tiers); $(cat "$TMP/out")"; fi
fi
if harness_leg 'the format tier runs first, its scans off, and a red one ends the run #tiers'; then
  R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(tiers | sed -n 1p)" = 'fmt scans=0' ] && has 'merge-build-check: format tier passed' &&
     [ "$(grep -n '^merge-build-check: .* tier passed$' "$TMP/out" | sed -n 1p)" = \
       "$(grep -nxF 'merge-build-check: format tier passed' "$TMP/out")" ]; then
    report 0 'the formatter gate runs before the compile tier, with its scans off'
  else report 1 'the formatter gate runs before the compile tier, with its scans off' "exit $rc; $(tiers); $(cat "$TMP/out")"; fi
  FAKE_FMT_RC=1 R=$APART run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ ! -s "$TMP/record" ] && [ "$(tiers)" = 'fmt scans=0' ] &&
     has 'format tier FAILED (tools/fmt-check.sh exit 1)' && ! has 'merge-build-check: passed'; then
    report 0 'a failing format tier exits 1 before dune or the list is asked'
  else report 1 'a failing format tier exits 1 before dune or the list is asked' "exit $rc; $(cat "$TMP/record"); $(tiers); $(cat "$TMP/out")"; fi
fi

if harness_leg 'the tests tier builds the list prepush prints for the head side #tiers'; then
  printf '%s\n' '@a/runtest-x' '@@runtest-root' >"$TMP/list"
  want_ask="prepush --since $(R=$BOTH_SCRIPT range_of) --list --or-first-tier"
  FAKE_LIST=$TMP/list R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @a/runtest-x @@runtest-root
shell --jobs 4" ] && [ "$(tiers | sed -n 2p)" = "$want_ask" ] && has 'merge-build-check: tests tier passed'; then
    report 0 'the list is asked of the two revisions and built -j 4, after the compile tier and before the harness tier'
  else report 1 'the list is asked of the two revisions and built -j 4, after the compile tier and before the harness tier' \
    "exit $rc; record: $(cat "$TMP/record"); tiers: $(tiers) (want $want_ask); $(cat "$TMP/out")"; fi
  # A merge that adds a test lists one alias more than its base alone: neither the list nor a
  # count may reach the log, or ship-pr reads a shared failure as the merge's own.
  if ! has '@a/runtest-x' && ! has 'alias(es)'; then
    report 0 'neither the list nor the ask'"'"'s counts are printed'
  else report 1 'neither the list nor the ask'"'"'s counts are printed' "$(cat "$TMP/out")"; fi
  R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
shell --jobs 4" ] && has 'tests tier: the change reaches no per-test alias' && has 'merge-build-check: tests tier passed'; then
    report 0 'a change reaching no per-test alias builds nothing and passes the tier'
  else report 1 'a change reaching no per-test alias builds nothing and passes the tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_LIST=$TMP/list FAKE_TESTS_RC=5 R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 1 ] && has 'tests tier FAILED (dune exit 5)' && ! grep -q '^shell ' "$TMP/record" &&
     ! has 'merge-build-check: passed'; then
    report 0 'a failing tests tier exits 1 before the harness tier'
  else report 1 'a failing tests tier exits 1 before the harness tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # The build of the base alone asks about the same change: the same two revisions.
  sha=$(git -C "$BOTH_SCRIPT" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$BOTH_SCRIPT" checkout -q --detach "$sha"
  FAKE_LIST=$TMP/list R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(tiers | sed -n 2p)" = "$want_ask" ]; then
    report 0 'the build of the base alone asks the list of the same two revisions'
  else report 1 'the build of the base alone asks the list of the same two revisions' "exit $rc; tiers: $(tiers) (want $want_ask)"; fi
  git -C "$BOTH_SCRIPT" checkout -q base
fi

if harness_leg 'a list that is not the whole pre-push list says what is OWED; one not read fails #tiers'; then
  # What is OWED here is recorded (OWED_FULL); the #owed leg reads the records themselves.
  export OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL
  printf '%s\n' '@a/runtest-x' >"$TMP/list"
  printf '%s\n' '@a/runtest-first' >"$TMP/tier-list"
  ask="prepush --since $(R=$APART range_of) --list --or-first-tier"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/tier-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @a/runtest-first" ] && [ "$(tiers | sed 1d)" = "$ask" ] && has 'tests tier: OWED -- the change is CROSS-CUTTING, so every per-test alias past its first tier did not run here' &&
     has "owed-run: admitted run of 'build @runtest @train -j 4' for ${APART_HEAD:0:8} (fixture:/runs/1, writer=relay)"; then
    report 0 'a cross-cutting change asks once, builds its first tier and says the rest is owed'
  else report 1 'a cross-cutting change asks once, builds its first tier and says the rest is owed' "exit $rc; $(cat "$TMP/record"); $(tiers); $(cat "$TMP/out")"; fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/tier-list FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'tests tier: OWED -- the change is CROSS-CUTTING with no narrow first tier, so the whole list did not run here' &&
     has 'merge-build-check: tests tier passed'; then
    report 0 'a cross-cutting change with a wide first tier builds nothing and says the list is owed'
  else report 1 'a cross-cutting change with a wide first tier builds nothing and says the list is owed' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_LIST=$TMP/list FAKE_PREPUSH_RC=3 FAKE_VERDICT=incomplete R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @a/runtest-x" ] && has 'tests tier: OWED -- the list is INCOMPLETE (a changed path is UNMAPPED)'; then
    report 0 'an incomplete list builds what it holds and says the gap is owed'
  else report 1 'an incomplete list builds what it holds and says the gap is owed' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # The bound's share: 200 aliases build, 201 do not, from the list or from a first tier.
  for n in 200 201; do
    i=0; : >"$TMP/long-list"
    while [ "$i" -lt "$n" ]; do i=$((i + 1)); printf '@a/runtest-t%s\n' "$i" >>"$TMP/long-list"; done
    FAKE_LIST=$TMP/long-list R=$APART run "$TMP/dunebin"
    built=$(sed -n 2p "$TMP/record" | tr ' ' '\n' | grep -c '^@a/runtest-t')
    case $n in
      200) [ "$rc" = 0 ] && [ "$built" = 200 ] && ! has 'OWED' ;;
      201) [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
             has 'tests tier: OWED -- the list is longer than the 200 aliases this build runs, so the whole list did not run here' ;;
    esac && report 0 "a list of $n aliases: $([ "$n" = 200 ] && echo built || echo 'owed, nothing built')" ||
      report 1 "a list of $n aliases: $([ "$n" = 200 ] && echo built || echo 'owed, nothing built')" "exit $rc; built $built; $(grep 'tests tier' "$TMP/out")"
  done
  # Two aliases, held to their recorded cost: 3000 CPU seconds build, 3001 do not.
  printf '%s\n' @test/operations/runtest-fixture_costly @a/runtest-x >"$TMP/costly-list"
  R=$APART weigh_fixture 2999
  FAKE_LIST=$TMP/costly-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-fixture_costly @a/runtest-x" ] && ! has 'OWED'; then
    report 0 'a list of 3000 recorded CPU seconds: built'
  else report 1 'a list of 3000 recorded CPU seconds: built' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  R=$APART weigh_fixture 3000
  FAKE_LIST=$TMP/costly-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'tests tier: OWED -- the list is costlier than the 3000 recorded CPU seconds this build runs, so the whole list did not run here'; then
    report 0 'a list of 3001 recorded CPU seconds: owed, nothing built'
  else report 1 'a list of 3001 recorded CPU seconds: owed, nothing built' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_LIST=$TMP/costly-list R=$APART run "$TMP/dunebin" --plan-merge
  if has 'tests plan: narrow, over the merge build limit of 3000 recorded CPU seconds'; then
    report 0 'the plan names the cost limit a narrow list is over'
  else report 1 'the plan names the cost limit a narrow list is over' "exit $rc; $(cat "$TMP/out")"; fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/costly-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'tests tier: OWED -- the change is CROSS-CUTTING and its first tier is costlier than the 3000 recorded CPU seconds this build runs'; then
    report 0 'a cross-cutting change whose first tier costs too much builds nothing and says so'
  else report 1 'a cross-cutting change whose first tier costs too much builds nothing and says so' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  printf '%s\n' 'echo "awk: syntax error at source line 13" >&2' 'exit 3' >"$APART/tools/ci-shard.sh"
  FAKE_LIST=$TMP/costly-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 1 ] && has 'tools/ci-shard.sh did not read the recorded cost of the tests-tier list' &&
     has 'awk: syntax error at source line 13'; then
    report 0 'a list whose cost is not read fails the tier and shows the program'"'"'s own error'
  else report 1 'a list whose cost is not read fails the tier and shows the program'"'"'s own error' "exit $rc; $(cat "$TMP/out")"; fi
  R=$APART unweigh_fixture
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/long-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'tests tier: OWED -- the change is CROSS-CUTTING and its first tier is longer than the 200 aliases this build runs, so the whole list did not run here'; then
    report 0 'a cross-cutting change whose first tier is 201 aliases builds nothing and says so'
  else report 1 'a cross-cutting change whose first tier is 201 aliases builds nothing and says so' "exit $rc; $(cat "$TMP/record" | cut -c1-200); $(grep 'tests tier' "$TMP/out")"; fi
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/tier-list FAKE_TIER_RC=3 FAKE_TIER_VERDICT=incomplete R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @a/runtest-first" ] && has 'tests tier: OWED -- the change is CROSS-CUTTING and its first tier INCOMPLETE'; then
    report 0 'an incomplete first tier builds what it holds and says the rest is owed'
  else report 1 'an incomplete first tier builds what it holds and says the rest is owed' "exit $rc; $(cat "$TMP/record"); $(grep 'tests tier' "$TMP/out")"; fi
  # A first tier that was not read is not a wide one: a failed query, a status and a verdict at
  # odds, no trailer of its own each fail the tier and show the ask.
  bad=
  for probe in '1 ok' '2 ok' '0 cross-cutting' '3 ok' '0 none' '2 none' '75 ok'; do
    # shellcheck disable=SC2086 # the probe's two words
    set -- $probe
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/tier-list FAKE_TIER_RC=$1 FAKE_TIER_VERDICT=$2 \
      R=$APART run "$TMP/dunebin"
    { [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && ! has 'OWED' && ! has 'tests tier passed' &&
      has "tests tier FAILED (tools/test-run.sh prepush --since" &&
      has "--list --or-first-tier exited $1 with no verdict this script reads)"; } || bad+=" [$probe: exit $rc; $(grep 'tests tier' "$TMP/out" | tr '\n' ' ')]"
  done
  if [ -z "$bad" ]; then
    report 0 'a first tier that was not read fails the tier, never reading as a wide one'
  else report 1 'a first tier that was not read fails the tier, never reading as a wide one' "$bad"; fi
  # `2 none` above is the default list's trailer alone, under the refusal's own status: the ask
  # that died before the tier answered (Codex P2). A list both cross-cutting and incomplete has
  # no first tier to ask and no status of its own, so it fails too.
  FAKE_LIST=$TMP/list FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting,incomplete FAKE_TIER_LIST=$TMP/tier-list R=$APART run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && [ "$(tiers | grep -c prepush)" = 1 ] && ! has 'OWED' &&
     has 'tests tier FAILED (the change is CROSS-CUTTING and its list INCOMPLETE'; then
    report 0 'a list both cross-cutting and incomplete fails the tier, asking no first tier'
  else report 1 'a list both cross-cutting and incomplete fails the tier, asking no first tier' "exit $rc; $(tiers); $(grep 'tests tier' "$TMP/out")"; fi
  # Fail closed: a status and a verdict that do not belong together, no verdict, no two sides.
  bad=
  for probe in '2 ok' '0 cross-cutting' '3 ok' '0 none' '1 ok'; do
    # shellcheck disable=SC2086 # the probe's two words
    set -- $probe
    FAKE_LIST=$TMP/list FAKE_PREPUSH_RC=$1 FAKE_VERDICT=$2 R=$APART run "$TMP/dunebin"
    { [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
      has "tests tier FAILED (tools/test-run.sh prepush --since" && has "--list --or-first-tier exited $1 with no verdict this script reads)" &&
      has 'affected: 7 alias(es) from 2 changed path(s)'; } || bad+=" [$probe: exit $rc; $(cat "$TMP/record")]"
  done
  if [ -z "$bad" ]; then
    report 0 'a list read with no verdict, or one at odds with its status, fails the tier and shows the ask'
  else report 1 'a list read with no verdict, or one at odds with its status, fails the tier and shows the ask' "$bad"; fi
  fixture no-sides
  FAKE_LIST=$TMP/list run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && [ "$(tiers)" = 'fmt scans=0' ] &&
     has 'tests tier: UNREAD -- HEAD has no two sides with a merge base, so the tier fails' &&
     has 'tests tier FAILED (HEAD has no two sides with a merge base, so what the change reaches cannot be asked)'; then
    report 0 'a HEAD with no two sides fails the tests tier, asking nothing'
  else report 1 'a HEAD with no two sides fails the tests tier, asking nothing' "exit $rc; $(cat "$TMP/record"); $(tiers); $(cat "$TMP/out")"; fi
  export OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY
fi

if harness_leg 'traced-compile tier runs after compile with derived gates, cleans scratch, and refuses on red #tiers'; then
  # Assemble fixture dune filenames from a variable so affected's harness reader does not attach
  # unrelated repository dune edits to this fixture harness.
  dune_f=dune
  seed_traced_repo() { # NAME: fixture with library dune files declaring OCANNL_LOG_LEVEL_* gates
    fixture "$1"
    mkdir -p "$R/arrayjit/lib" "$R/context" "$R/tensor" "$R/lib" "$R/test/operations" "$R/docs"
    cat >"$R/arrayjit/lib/$dune_f" <<'DUNE'
(library
 (name arrayjit_utils)
 (preprocess (pps ppx_minidebug))
 (preprocessor_deps
  ; (env_var OCANNL_LOG_LEVEL_COMMENTED)
  (env_var OCANNL_LOG_LEVEL_UTILS)
  (env_var OCANNL_LOG_LEVEL_LOW_LEVEL)))
DUNE
    cat >"$R/context/$dune_f" <<'DUNE'
(library
 (name context)
 (preprocessor_deps
  (env_var OCANNL_LOG_LEVEL_CONTEXT)))
DUNE
    cat >"$R/tensor/$dune_f" <<'DUNE'
(library
 (name tensor)
 (preprocessor_deps
  (env_var OCANNL_LOG_LEVEL_SHAPE)))
DUNE
    cat >"$R/lib/$dune_f" <<'DUNE'
(library
 (name ocannl)
 (preprocessor_deps
  (env_var OCANNL_LOG_LEVEL_TRAIN)))
DUNE
    for f in tensor/fixture_iface.mli tensor/fixture_impl.ml arrayjit/lib/fixture_iface.mli lib/fixture_iface.mli docs/fixture_notes.md; do
      printf '1\n2\n3\n4\n5\n6\n' >"$R/$f"
    done
    git -C "$R" add -A && git -C "$R" commit -q -m 'seed library dune files' && git -C "$R" branch -f side
  }
  want_env='OCANNL_LOG_LEVEL_CONTEXT=9
OCANNL_LOG_LEVEL_LOW_LEVEL=9
OCANNL_LOG_LEVEL_SHAPE=9
OCANNL_LOG_LEVEL_TRAIN=9
OCANNL_LOG_LEVEL_UTILS=9'
  # 1. Selected by tensor/fixture_iface.mli: runs after compile and before tests/harness, passes all
  #    derived gates at 9, builds @check only, prints path in plan and summary, removes scratch dir.
  seed_traced_repo traced-run-tensor
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tensor/fixture_iface.mli && commit_on side && merge_side
  printf '%s\n' '@a/runtest-x' >"$TMP/traced-list"
  rm -f "$TMP/traced-env" "$TMP/traced-bdir"
  FAKE_LIST=$TMP/traced-list FAKE_TRACED_ENV=$TMP/traced-env FAKE_TRACED_BUILD_DIR_OUT=$TMP/traced-bdir \
    run "$TMP/dunebin"
  traced_bdir=$(cat "$TMP/traced-bdir" 2>/dev/null || :)
  if [ "$rc" = 0 ] &&
     [ "$(sed -n 1p "$TMP/record")" = "$COMPILE" ] &&
     [ "$(sed -n 2p "$TMP/record")" = "build --root . --build-dir $traced_bdir @check" ] &&
     [ "$(sed -n 3p "$TMP/record")" = 'build --root . -j 4 @a/runtest-x' ] &&
     [ "$(cat "$TMP/traced-env")" = "$want_env" ] &&
     [ -n "$traced_bdir" ] && [ ! -e "$traced_bdir" ] &&
     has 'traced-compile tier: SELECTED -- tensor/fixture_iface.mli matches tensor/*.mli' &&
     has 'merge-build-check: traced-compile tier passed' &&
     grep -qE '^merge-build-check: traced-compile tier passed in [0-9]+s \(tensor/fixture_iface\.mli matches tensor/\*\.mli\)$' "$TMP/out" &&
     ! has 'runtest-routine_artifact_paths' && ! has 'runtest-flushing_location_format'; then
    report 0 'tensor/*.mli runs traced-compile @check after compile with all derived gates=9 and removes scratch'
  else
    report 1 'tensor/*.mli runs traced-compile @check after compile with all derived gates=9 and removes scratch' \
      "exit $rc; bdir=$traced_bdir; record=$(cat "$TMP/record"); env=$(cat "$TMP/traced-env" 2>/dev/null); out=$(cat "$TMP/out")"
  fi
  # 2. Selected by arrayjit/lib/fixture_iface.mli too (kills a mutant ignoring arrayjit/).
  seed_traced_repo traced-run-arrayjit
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last arrayjit/lib/fixture_iface.mli && commit_on side && merge_side
  rm -f "$TMP/traced-env" "$TMP/traced-bdir"
  FAKE_TRACED_ENV=$TMP/traced-env FAKE_TRACED_BUILD_DIR_OUT=$TMP/traced-bdir run "$TMP/dunebin"
  traced_bdir=$(cat "$TMP/traced-bdir" 2>/dev/null || :)
  if [ "$rc" = 0 ] &&
     [ "$(sed -n 1p "$TMP/record")" = "$COMPILE" ] &&
     [ "$(sed -n 2p "$TMP/record")" = "build --root . --build-dir $traced_bdir @check" ] &&
     [ "$(cat "$TMP/traced-env")" = "$want_env" ] &&
     [ -n "$traced_bdir" ] && [ ! -e "$traced_bdir" ] &&
     has 'traced-compile tier: SELECTED -- arrayjit/lib/fixture_iface.mli matches arrayjit/*.mli' &&
     grep -qE '^merge-build-check: traced-compile tier passed in [0-9]+s \(arrayjit/lib/fixture_iface\.mli matches arrayjit/\*\.mli\)$' "$TMP/out"; then
    report 0 'arrayjit/*.mli runs traced-compile @check with all derived gates=9 and removes scratch'
  else
    report 1 'arrayjit/*.mli runs traced-compile @check with all derived gates=9 and removes scratch' \
      "exit $rc; bdir=$traced_bdir; record=$(cat "$TMP/record"); env=$(cat "$TMP/traced-env" 2>/dev/null); out=$(cat "$TMP/out")"
  fi
  # 3. Red traced-compile refuses the merge under its own tier name, names the triggering path
  #    in both live failure and standalone summary, prints reproduction command, skips tests and
  #    harness tiers, and removes the scratch build directory; ship-pr failures still suppress
  #    timings and produce identical whole logs across durations.
  rm -f "$TMP/traced-bdir"
  FAKE_LIST=$TMP/traced-list FAKE_TRACED_RC=4 FAKE_TRACED_BUILD_DIR_OUT=$TMP/traced-bdir \
    run "$TMP/dunebin"
  traced_bdir=$(cat "$TMP/traced-bdir" 2>/dev/null || :)
  if [ "$rc" = 1 ] &&
     [ "$(sed -n 1p "$TMP/record")" = "$COMPILE" ] &&
     [ "$(sed -n 2p "$TMP/record")" = "build --root . --build-dir $traced_bdir @check" ] &&
     [ "$(wc -l <"$TMP/record" | tr -d ' ')" = 2 ] &&
     [ -n "$traced_bdir" ] && [ ! -e "$traced_bdir" ] &&
     has 'merge-build-check: compile tier passed' &&
     has 'traced-compile tier FAILED (tools/traced-check.sh exit 4; arrayjit/lib/fixture_iface.mli matches arrayjit/*.mli; reproduce with: tools/traced-check.sh @check)' &&
     grep -qE '^merge-build-check: traced-compile tier FAILED in [0-9]+s \(tools/traced-check\.sh exit 4; arrayjit/lib/fixture_iface\.mli matches arrayjit/\*\.mli; reproduce with: tools/traced-check\.sh @check\)$' "$TMP/out" &&
     ! has 'tests tier passed' && ! has 'merge-build-check: passed'; then
    report 0 'a red traced-compile refuses the merge with its own tier name, triggering path, reproduction command, and cleans scratch'
  else
    report 1 'a red traced-compile refuses the merge with its own tier name, triggering path, reproduction command, and cleans scratch' \
      "exit $rc; bdir=$traced_bdir; record=$(cat "$TMP/record"); out=$(cat "$TMP/out")"
  fi
  for delay in 0 1; do
    SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
      FAKE_TRACED_RC=4 FAKE_TIER_DELAY=$delay run "$TMP/dunebin"
    case $delay in 0) first_rc=$rc; cp "$TMP/out" "$TMP/traced-ship-pr-first" ;; esac
  done
  if [ "$first_rc" = 1 ] && [ "$rc" = 1 ] && cmp -s "$TMP/traced-ship-pr-first" "$TMP/out" &&
     ! grep -qE ' tier (passed|FAILED) in [0-9]+s' "$TMP/out" &&
     has 'traced-compile tier FAILED (tools/traced-check.sh exit 4; arrayjit/lib/fixture_iface.mli matches arrayjit/*.mli; reproduce with: tools/traced-check.sh @check)'; then
    report 0 'failed ship-pr traced-compile builds suppress timings and emit identical whole logs across durations'
  else
    report 1 'failed ship-pr traced-compile builds suppress timings and emit identical whole logs across durations' \
      "exits $first_rc, $rc; $(diff "$TMP/traced-ship-pr-first" "$TMP/out")"
  fi
  # Quoted matching PR path (tensor/q"uote.mli) preserves its escaped path in both plan and run summary.
  seed_traced_repo traced-run-quoted
  first x.ml && commit_on base
  git -C "$R" checkout -q side && printf 'val q : int\n' >"$R/tensor/q\"uote.mli" && commit_on side && merge_side
  run "$TMP/dunebin"
  if [ "$rc" = 0 ] &&
     has 'traced-compile tier: SELECTED -- quoted path tensor/q\"uote.mli matches tensor/*.mli' &&
     grep -qE '^merge-build-check: traced-compile tier passed in [0-9]+s \(quoted path tensor/q\\"uote\.mli matches tensor/\*\.mli\)$' "$TMP/out"; then
    report 0 'a quoted matching PR path preserves its escaped path in the run summary'
  else
    report 1 'a quoted matching PR path preserves its escaped path in the run summary' \
      "exit $rc; $(cat "$TMP/out")"
  fi
  # 4. --compile-only skips traced-compile even on an arrayjit/*.mli merge.
  seed_traced_repo traced-run-compile-only
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last arrayjit/lib/fixture_iface.mli && commit_on side && merge_side
  FAKE_TRACED_RC=4 run "$TMP/dunebin" --compile-only
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     ! has 'traced-compile' && has 'merge-build-check: passed'; then
    report 0 '--compile-only skips traced-compile even when the merge touches arrayjit/*.mli'
  else
    report 1 '--compile-only skips traced-compile even when the merge touches arrayjit/*.mli' \
      "exit $rc; record=$(cat "$TMP/record"); out=$(cat "$TMP/out")"
  fi
  # 5. Non-matching path skips traced-compile and says so in plan and summary.
  seed_traced_repo traced-run-skip
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tensor/fixture_impl.ml && commit_on side && merge_side
  run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'traced-compile tier: skipped -- none of the 1 path(s)' &&
     has 'merge-build-check: traced-compile tier: skipped (none of the 1 path(s)'; then
    report 0 'a .ml-only change skips traced-compile and reports it in plan and summary'
  else
    report 1 'a .ml-only change skips traced-compile and reports it in plan and summary' \
      "exit $rc; record=$(cat "$TMP/record"); out=$(cat "$TMP/out")"
  fi
  # 6. tools/traced-check.sh fail-closed gate derivation and destination checks.
  seed_traced_repo traced-unit
  # Standalone invocation without --build-dir creates and removes its own temp build dir.
  rm -f "$TMP/traced-env" "$TMP/traced-bdir"
  : >"$TMP/record"
  rc=0
  (cd "$R" && PATH=$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
    FAKE_TRACED_ENV=$TMP/traced-env FAKE_TRACED_BUILD_DIR_OUT=$TMP/traced-bdir \
    "$BASH" tools/traced-check.sh @check) >"$TMP/out" 2>&1 || rc=$?
  own_bdir=$(cat "$TMP/traced-bdir" 2>/dev/null || :)
  if [ "$rc" = 0 ] && [ -n "$own_bdir" ] && [ ! -e "$own_bdir" ] &&
     [ "$(cat "$TMP/traced-env")" = "$want_env" ]; then
    report 0 'traced-check.sh without --build-dir creates a temp dir, sets all gates=9, and removes it on exit'
  else
    report 1 'traced-check.sh without --build-dir creates a temp dir, sets all gates=9, and removes it on exit' \
      "exit $rc; bdir=$own_bdir; env=$(cat "$TMP/traced-env" 2>/dev/null); out=$(cat "$TMP/out")"
  fi
  # Refuses _build, symlink, symlinked ancestor pointing at _build, regular file (and child),
  # and missing targets.
  mkdir -p "$R/_build" "$TMP/traced-sym-target"
  ln -s "$TMP/traced-sym-target" "$TMP/traced-sym"
  ln -s "$R/_build" "$TMP/traced-build-alias"
  printf 'not a dir\n' >"$TMP/traced-file"
  bad_dest=
  for dest_case in \
      "$R/_build|separate from _build" \
      "_build|separate from _build" \
      "$TMP/traced-build-alias/new/traced|separate from _build" \
      "$TMP/traced-sym|refuses symlink" \
      "$TMP/traced-file|refuses non-directory" \
      "$TMP/traced-file/sub|ancestor is not a directory"; do
    d=${dest_case%%|*} want=${dest_case#*|}
    rc=0
    (cd "$R" && PATH=$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
      "$BASH" tools/traced-check.sh --build-dir "$d" @check) >"$TMP/out" 2>&1 || rc=$?
    { [ "$rc" = 2 ] && has "$want"; } || bad_dest+=" [$d: exit $rc $(cat "$TMP/out")]"
  done
  if [ -z "$bad_dest" ]; then
    report 0 'traced-check.sh refuses _build, symlink, symlinked _build ancestor, and non-directory --build-dir with exit 2'
  else report 1 'traced-check.sh refuses _build, symlink, symlinked _build ancestor, and non-directory --build-dir with exit 2' "$bad_dest"; fi
  # Fails closed when OCANNL_LOG_LEVEL_UTILS is missing.
  printf '(library (name arrayjit_utils) (preprocessor_deps (env_var OCANNL_LOG_LEVEL_LOW_LEVEL)))\n' >"$R/arrayjit/lib/$dune_f"
  rc=0
  (cd "$R" && PATH=$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
    "$BASH" tools/traced-check.sh @check) >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 1 ] && has 'OCANNL_LOG_LEVEL_UTILS missing from derived gates'; then
    report 0 'traced-check.sh fails closed when OCANNL_LOG_LEVEL_UTILS is absent'
  else report 1 'traced-check.sh fails closed when OCANNL_LOG_LEVEL_UTILS is absent' "exit $rc; $(cat "$TMP/out")"; fi
  # Fails closed when no gate is declared at all.
  for df in "arrayjit/lib/$dune_f" "context/$dune_f" "tensor/$dune_f" "lib/$dune_f"; do
    printf '; (env_var OCANNL_LOG_LEVEL_UTILS)\n(library (name empty))\n' >"$R/$df"
  done
  rc=0
  (cd "$R" && PATH=$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
    "$BASH" tools/traced-check.sh @check) >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 1 ] && has 'No OCANNL_LOG_LEVEL_* declarations found'; then
    report 0 'traced-check.sh fails closed when no OCANNL_LOG_LEVEL_* gate is found'
  else report 1 'traced-check.sh fails closed when no OCANNL_LOG_LEVEL_* gate is found' "exit $rc; $(cat "$TMP/out")"; fi
  # Fails closed when a library dune file is missing.
  rm -f "$R/lib/$dune_f"
  rc=0
  (cd "$R" && PATH=$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
    "$BASH" tools/traced-check.sh @check) >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 1 ] && has 'missing or unreadable library dune file'; then
    report 0 'traced-check.sh fails closed when a library dune file is missing'
  else report 1 'traced-check.sh fails closed when a library dune file is missing' "exit $rc; $(cat "$TMP/out")"; fi
  # Fails closed when the gate-extraction pipeline or sed emits valid UTILS output then exits nonzero.
  seed_traced_repo traced-pipefail
  mkdir -p "$TMP/failpipe-sort" "$TMP/failpipe-sed"
  cat >"$TMP/failpipe-sort/sort" <<'SHIM'
#!/bin/sh
printf 'OCANNL_LOG_LEVEL_UTILS\n'
exit 2
SHIM
  cat >"$TMP/failpipe-sed/sed" <<'SHIM'
#!/bin/sh
printf '(env_var OCANNL_LOG_LEVEL_UTILS)\n'
exit 2
SHIM
  chmod +x "$TMP/failpipe-sort/sort" "$TMP/failpipe-sed/sed"
  : >"$TMP/record"
  rc=0
  (cd "$R" && PATH=$TMP/failpipe-sort:$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
    "$BASH" tools/traced-check.sh @check) >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 1 ] && [ ! -s "$TMP/record" ] && has 'gate derivation pipeline failed (exit 2)'; then
    report 0 'traced-check.sh refuses partial valid output when the gate pipeline exits nonzero'
  else
    report 1 'traced-check.sh refuses partial valid output when the gate pipeline exits nonzero' \
      "exit $rc; record=$(cat "$TMP/record"); out=$(cat "$TMP/out")"
  fi
  : >"$TMP/record"
  rc=0
  (cd "$R" && PATH=$TMP/failpipe-sed:$TMP/dunebin:$TMP/gitbin:$SYS_PATH FAKE_RECORD=$TMP/record \
    "$BASH" tools/traced-check.sh @check) >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 1 ] && [ ! -s "$TMP/record" ] && has 'failed to read library dune files'; then
    report 0 'traced-check.sh refuses partial valid output when sed exits nonzero'
  else
    report 1 'traced-check.sh refuses partial valid output when sed exits nonzero' \
      "exit $rc; record=$(cat "$TMP/record"); out=$(cat "$TMP/out")"
  fi
  # Ambient OCANNL_LOG_LEVEL_* variables inherited by the harness do not leak into fake Dune.
  if [ "${FAKE_TRACED_AMBIENT_CHILD:-0}" != 1 ]; then
    rc=0
    env FAKE_TRACED_AMBIENT_CHILD=1 OCANNL_LOG_LEVEL_ROW=9 OCANNL_LOG_LEVEL_UTILS=9 \
      "$BASH" "$HERE/test-merge-build-check-plan.sh" --only 'traced-compile tier runs after compile' \
      >"$TMP/ambient-out" 2>&1 || rc=$?
    if [ "$rc" = 0 ]; then
      report 0 'ambient OCANNL_LOG_LEVEL_* variables are scrubbed and do not turn the traced harness red'
    else
      report 1 'ambient OCANNL_LOG_LEVEL_* variables are scrubbed and do not turn the traced harness red' \
        "exit $rc; $(tail -n 20 "$TMP/ambient-out")"
    fi
  fi
fi

finish
