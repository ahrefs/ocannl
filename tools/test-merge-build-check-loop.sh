#!/usr/bin/env bash
# Live integration-loop admission, fallback and cache rechecking.
# Usage: tools/test-merge-build-check-loop.sh [--keep] [--only REGEX] [--list-legs]
. "$(cd "$(dirname "$0")" && pwd)/test-merge-build-check-common.sh"

if harness_leg 'live integration loop admits narrow CROSS-CUTTING tail and fails closed otherwise #loop-statement'; then
  ls_commit=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  ls_judged=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
  ls_until=2026-12-16T15:00:00Z
  ls_written=2026-12-16T14:30:00Z
  ls_cmd='env OCANNL_BACKEND=cc tools/test-run.sh run --test-cap 0 build @runtest @train'
  ls_fw=$TMP/fake-loop-fw.sh
  ls_calls=$TMP/fake-loop-calls
  ls_out=$TMP/fake-loop-out
  ls_err=$TMP/fake-loop-err
  cat >"$ls_fw" <<'FAKEFW'
#!/bin/sh
printf '%s\n' "$*" >>"$FAKE_LOOP_CALLS"
if [ "${FAKE_LOOP_MODE:-}" = oldverb ]; then
  echo 'execution: list, slot -- <command>' >&2
  exit 2
fi
[ "$1 $2" = 'execution loop-statement' ] || { echo "unexpected verb: $*" >&2; exit 2; }
[ -z "${FAKE_LOOP_OUT:-}" ] || [ ! -f "$FAKE_LOOP_OUT" ] || cat "$FAKE_LOOP_OUT"
[ -z "${FAKE_LOOP_ERR:-}" ] || [ ! -f "$FAKE_LOOP_ERR" ] || cat "$FAKE_LOOP_ERR" >&2
exit "${FAKE_LOOP_RC:-0}"
FAKEFW
  chmod +x "$ls_fw"

  write_stmt() {
    # write_stmt [KEY=VAL override ...]
    local c=$ls_commit repo=lukstafi/ocannl-staging br=master bk=cc wv=wave-20261216-ocannl lp=cc
    local cmd=$ls_cmd wr=$ls_written vu=$ls_until jsha=$ls_judged jv=pass extra='' drop_judged=0
    local a
    for a do
      case $a in
        commit=*) c=${a#commit=} ;;
        repository=*) repo=${a#repository=} ;;
        branch=*) br=${a#branch=} ;;
        backend=*) bk=${a#backend=} ;;
        wave=*) wv=${a#wave=} ;;
        loop=*) lp=${a#loop=} ;;
        cmd=*) cmd=${a#cmd=} ;;
        written=*) wr=${a#written=} ;;
        valid-until=*) vu=${a#valid-until=} ;;
        judged-sha=*) jsha=${a#judged-sha=} ;;
        judged-verdict=*) jv=${a#judged-verdict=} ;;
        NO_JUDGED) drop_judged=1 ;;
        EXTRA=*) extra+="${a#EXTRA=}"$'\n' ;;
      esac
    done
    {
      printf 'commit=%s\nrepository=%s\nbranch=%s\nbackend=%s\nwave=%s\nloop=%s\ncmd=%s\nwritten=%s\nvalid-until=%s\n' \
        "$c" "$repo" "$br" "$bk" "$wv" "$lp" "$cmd" "$wr" "$vu"
      if [ "$drop_judged" = 0 ]; then
        printf 'judged-sha=%s\njudged-verdict=%s\njudged-at=%s\njudged-record=wave-20261216-ocannl-cc-1\njudged-box=macbook-pro\n' \
          "$jsha" "$jv" "$wr"
      fi
      printf 'started-sha=%s\nstarted-at=%s\nstarted-record=wave-20261216-ocannl-cc-2\nstarted-box=macbook-pro\n' \
        "$jsha" "$wr"
      [ -z "$extra" ] || printf '%s' "$extra"
    } >"$ls_out"
    : >"$ls_err"
  }

  printf '%s\n' '@test/operations/runtest-first' '@test/operations/runtest-second' >"$TMP/ls-tier"
  printf '%s\n' '@test/training/train-a' >"$TMP/ls-train"
  : >"$TMP/ls-200"
  i=1
  while [ "$i" -le 200 ]; do
    printf '@test/operations/runtest-t%d\n' "$i" >>"$TMP/ls-200"
    i=$((i + 1))
  done
  cp "$TMP/ls-200" "$TMP/ls-201"
  printf '@test/operations/runtest-t201\n' >>"$TMP/ls-201"

  ls_run() {
    : >"$ls_calls"
    OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
      SHIP_PR_MERGE_BASE_REF=${LS_BRANCH-master} \
      SHIP_PR_MERGE_REFRESH=${LS_REFRESH-0} \
      OCANNL_TOOL_OWED_RUN_URL=${LS_OWED_URL:-$OWED_EMPTY} \
      FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err \
      FAKE_LOOP_RC=${LS_RC:-0} FAKE_LOOP_MODE=${LS_MODE:-} \
      R=${LS_REPO:-$APART} run "${LS_BIN:-$TMP/dunebin}" "$@"
  }
  ls_verdict_ok() { # LABEL WANT_VERDICT
    if [ "$rc" = 0 ] && [ ! -s "$TMP/record" ] && ! grep -q '^fmt ' "$TMP/record.tiers" &&
       ! has 'unbound variable' &&
       [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 1 ] && grep -qxF -- "$2" "$TMP/out"; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  }

  # 1. Live loop admits narrow CROSS-CUTTING runtest and train- aliases, naming commit/loop/valid-until.
  write_stmt
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)" "$TMP/out" &&
     grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc master' "$ls_calls" &&
     has "integration loop: live statement admits runtest (loop=cc commit=$ls_commit valid-until=$ls_until judged=${ls_judged:0:12} pass)"; then
    report 0 '--plan-merge admits narrow CROSS-CUTTING runtest via live loop naming commit, loop and valid-until'
  else report 1 '--plan-merge admits narrow CROSS-CUTTING runtest via live loop naming commit, loop and valid-until' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/ls-train ls_run --plan-merge
  ls_verdict_ok '--plan-merge admits narrow CROSS-CUTTING runtest + train- alias via live loop' \
    "ship-pr-merge-plan: admitted runtest @test/training/train-a (loop=cc commit=$ls_commit valid-until=$ls_until)"

  # 2. Alternative valid full-loop command spellings.
  write_stmt "cmd=tools/test-run.sh run --expect-backend cc --cap 7200 build @train @runtest -j 4"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok '--plan-merge accepts --expect-backend cc full loop command with -j 4 and @train @runtest' \
    "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)"

  write_stmt "cmd=./tools/test-run.sh run --expect-backend cc build @runtest @train --no-buffer -j4"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok '--plan-merge accepts ./tools/test-run.sh full loop command with --no-buffer and -j4' \
    "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)"

  # 3. Full merge build executes the first tier and passes without an owed-run record; FAKE_TESTS_RC=5
  #    proves execution is never bypassed and ship-pr failing logs withhold volatile statement details.
  write_stmt
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/ls-train ls_run
  if [ "$rc" = 0 ] &&
     grep -qxF 'build --root . -j 4 @test/operations/runtest-first @test/operations/runtest-second' "$TMP/record" &&
     has 'tests tier: live integration loop admits runtest @test/training/train-a' &&
     has "integration loop: admitted runtest @test/training/train-a (loop=cc commit=$ls_commit valid-until=$ls_until judged=${ls_judged:0:12} pass)" &&
     has 'merge-build-check: passed'; then
    report 0 'full merge build executes narrow first tier and passes via live loop without an owed-run record'
  else report 1 'full merge build executes narrow first tier and passes via live loop without an owed-run record' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  SHIP_PR_MERGE_BASE_SHA=$(git -C "$APART" rev-parse 'HEAD^1') \
    SHIP_PR_MERGE_HEAD_SHA=$(git -C "$APART" rev-parse 'HEAD^2') \
    FAKE_TESTS_RC=5 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run
  if [ "$rc" = 1 ] &&
     grep -qxF 'build --root . -j 4 @test/operations/runtest-first @test/operations/runtest-second' "$TMP/record" &&
     has 'tests tier: live integration loop admits runtest' &&
     has 'tests tier FAILED (dune exit 5)' &&
     ! has "commit=$ls_commit" && ! has "valid-until=$ls_until"; then
    report 0 'admitted full build executes first tier (fails on FAKE_TESTS_RC=5) and keeps volatile statement details out of failing ship-pr logs'
  else report 1 'admitted full build executes first tier (fails on FAKE_TESTS_RC=5) and keeps volatile statement details out of failing ship-pr logs' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 4. Mixed needs: live loop admits runtest + train-, while linux:* needs still require a linux-shell receipt.
  fixture ls-mixed
  printf '#!/bin/sh\n:\n' >"$R/tools/test-one.sh"
  printf '#!/bin/sh\n:\n' >"$R/tools/test-two.sh"
  commit_on base && git -C "$R" branch -f side HEAD
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side
  ls_mixed_head=$(git -C "$R" rev-parse HEAD)
  merge_side
  LS_MIXED=$R
  printf 'tools/sub/a.sh\ttools/test-one.sh\n' >"$TMP/ls-reach"
  printf 'tools/test-one.sh\ntools/test-two.sh\n' >"$TMP/ls-manifest"
  write_stmt
  FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/ls-train \
    LS_REPO=$LS_MIXED LS_BIN="$TMP/darwinbin:$TMP/dunebin" ls_run --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh' "$TMP/out" &&
     has 'live integration loop admits runtest @test/training/train-a' &&
     has 'linux-shell leg:'; then
    report 0 'live loop admits runtest + train- but leaves missing linux:* need unadmitted with leg command'
  else report 1 'live loop admits runtest + train- but leaves missing linux:* need unadmitted with leg command' "exit $rc; $(cat "$TMP/out")"; fi

  ls_linux_owed=$TMP/ls-linux-owed.git
  git init -q --bare "$ls_linux_owed"
  R=$LS_MIXED owed "$ls_linux_owed" add \
    "owed-run: v2 linux-shell head=$ls_mixed_head writer=record exit=0 clean=yes os=Linux source=linux:/r/1 targets=member:tools/test-one.sh"
  FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/ls-train \
    LS_OWED_URL=$ls_linux_owed LS_REPO=$LS_MIXED LS_BIN="$TMP/darwinbin:$TMP/dunebin" ls_run --plan-merge
  ls_verdict_ok 'live loop + independent linux-shell receipt together admit mixed needs' \
    "ship-pr-merge-plan: admitted runtest @test/training/train-a linux:member:tools/test-one.sh (loop=cc commit=$ls_commit valid-until=$ls_until)"

  FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    LS_OWED_URL=$ls_linux_owed LS_REPO=$LS_MIXED LS_BIN="$TMP/darwinbin:$TMP/dunebin" ls_run
  if [ "$rc" = 0 ] && has 'tests tier: live integration loop admits runtest' && has 'merge-build-check: passed'; then
    report 0 'full build passes on live loop + independent linux-shell receipt'
  else report 1 'full build passes on live loop + independent linux-shell receipt' "exit $rc; $(cat "$TMP/out")"; fi

  FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    LS_OWED_URL=$TMP/nowhere.git LS_REPO=$LS_MIXED LS_BIN="$TMP/darwinbin:$TMP/dunebin" ls_run --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'plan: owed-run.sh check could not read the record repository (exit 3)'; then
    report 0 'unreadable record repo for remaining linux:* need fails plan with no verdict line'
  else report 1 'unreadable record repo for remaining linux:* need fails plan with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi

  # 5. Reader exit 1 (missing ref, stopped, stale) and exit 3 (unreadable / no network) fall back to record.
  for ls_case in \
    'no-ref|1|EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: no statement ref refs/integration-loop/cc/master' \
    'stopped|1|EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: the loop stopped (stop-file) at 2026-12-16T14:00:00Z' \
    'stale|1|EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: stale: valid until 2026-12-16T13:00:00Z' \
    'unreadable|3|EXECUTION LOOP-STATEMENT UNREADABLE lukstafi/ocannl-staging cc master: git ls-remote failed'; do
    IFS='|' read -r cname crc cerr <<<"$ls_case"
    : >"$ls_out"
    printf '%s\n' "$cerr" >"$ls_err"
    LS_RC=$crc FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
    ls_verdict_ok "reader $cname (exit $crc) falls back to unadmitted without a record" 'ship-pr-merge-plan: unadmitted runtest'
  done

  # Fallback preserves existing head-record admission and unreadable-record no-verdict semantics.
  : >"$ls_out"
  printf 'EXECUTION LOOP-STATEMENT UNREADABLE lukstafi/ocannl-staging cc master: offline\n' >"$ls_err"
  LS_RC=3 LS_OWED_URL=$OWED_FULL FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'unreadable loop statement falls back to admitting head record' 'ship-pr-merge-plan: admitted runtest'

  LS_RC=3 LS_OWED_URL=$TMP/nowhere.git FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ]; then
    report 0 'unreadable loop statement + unreadable record repo exits 1 with no verdict line'
  else report 1 'unreadable loop statement + unreadable record repo exits 1 with no verdict line' "exit $rc; $(cat "$TMP/out")"; fi

  # 6. Non-zero reader exit carrying plausible stdout (even with empty stderr) is STILL rejected.
  write_stmt
  : >"$ls_err"
  LS_RC=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'exit-1 reader with plausible stdout still fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  # 7. Red judged tip (fail, timeout) and unjudged tip fail closed.
  write_stmt judged-verdict=fail
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'red judged tip (fail) prints unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt judged-verdict=timeout
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'red judged tip (timeout) prints unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt NO_JUDGED
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'unjudged tip (no judged-verdict) fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  # 8. Foreign repository, wrong branch, wrong backend on exit 0 each fail closed.
  write_stmt repository=other/ocannl-staging
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'foreign repository in statement prints unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt branch=release-1.3
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'other branch in statement prints unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt backend=cuda
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'other backend in statement prints unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  # 9. Partial / disallowed commands fail closed.
  for bad_cmd in \
    'missing @train|env OCANNL_BACKEND=cc tools/test-run.sh run build @runtest' \
    'missing @runtest|env OCANNL_BACKEND=cc tools/test-run.sh run build @train' \
    'missing cc pin|tools/test-run.sh run build @runtest @train' \
    'non-cc env backend|env OCANNL_BACKEND=cuda tools/test-run.sh run build @runtest @train' \
    'disallowed option|env OCANNL_BACKEND=cc tools/test-run.sh run --targets-file /tmp/t build @runtest @train' \
    'extra target|env OCANNL_BACKEND=cc tools/test-run.sh run build @runtest @train @slow' \
    'shell metachar|env OCANNL_BACKEND=cc tools/test-run.sh run build @runtest @train; true'; do
    bname=${bad_cmd%%|*} bval=${bad_cmd#*|}
    write_stmt "cmd=$bval"
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
    ls_verdict_ok "partial/disallowed cmd ($bname) prints unadmitted" 'ship-pr-merge-plan: unadmitted runtest'
  done

  # 10. Malformed stdout (duplicate key, unknown key, bad commit, bad valid-until, non-empty stderr).
  write_stmt 'EXTRA=loop=cc'
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'duplicate key in reader output fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt 'EXTRA=bogus=1'
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'unknown key in reader output fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt commit=not-a-sha
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'malformed commit in reader output fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt valid-until=tomorrow
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'malformed valid-until in reader output fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt
  printf 'unexpected warning\n' >"$ls_err"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'non-empty stderr on exit 0 fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  # 10b. Incomplete/truncated judged, started and green fact groups fail closed.
  {
    printf 'commit=%s\nrepository=lukstafi/ocannl-staging\nbranch=master\nbackend=cc\nwave=w\nloop=cc\ncmd=%s\nwritten=%s\nvalid-until=%s\n' \
      "$ls_commit" "$ls_cmd" "$ls_written" "$ls_until"
    printf 'judged-sha=%s\njudged-verdict=pass\n' "$ls_judged"
  } >"$ls_out"
  : >"$ls_err"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'truncated judged-* group (2 of 5 facts) fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  {
    printf 'commit=%s\nrepository=lukstafi/ocannl-staging\nbranch=master\nbackend=cc\nwave=w\nloop=cc\ncmd=%s\nwritten=%s\nvalid-until=%s\n' \
      "$ls_commit" "$ls_cmd" "$ls_written" "$ls_until"
    printf 'judged-sha=%s\njudged-verdict=pass\njudged-at=%s\njudged-record=r1\njudged-box=b1\n' "$ls_judged" "$ls_written"
    printf 'started-sha=%s\n' "$ls_judged"
  } >"$ls_out"
  : >"$ls_err"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'partial started-* group (1 of 4 facts) fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  write_stmt "EXTRA=green-sha=$ls_judged"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'partial green-* group (1 of 2 facts) fails closed to unadmitted' 'ship-pr-merge-plan: unadmitted runtest'

  # 11. No reader, older reader lacking verb (exit 2), and candidate fallback (.claude exit 2 -> .codex live).
  write_stmt
  OCANNL_TOOL_FLEET_WORKER=none OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'no fleet-worker.sh reader available'; then
    report 0 'missing fleet-worker.sh reader reports reason and prints unadmitted'
  else report 1 'missing fleet-worker.sh reader reports reason and prints unadmitted' "exit $rc; $(cat "$TMP/out")"; fi

  LS_MODE=oldverb FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'lacks execution loop-statement verb'; then
    report 0 'older fleet-worker.sh lacking loop-statement (exit 2) reports reason and prints unadmitted'
  else report 1 'older fleet-worker.sh lacking loop-statement (exit 2) reports reason and prints unadmitted' "exit $rc; $(cat "$TMP/out")"; fi

  ls_home=$TMP/ls-home
  mkdir -p "$ls_home/.claude/skills/issue-wave/scripts" "$ls_home/.codex/skills/issue-wave/scripts"
  printf '#!/bin/sh\necho "old usage" >&2\nexit 2\n' >"$ls_home/.claude/skills/issue-wave/scripts/fleet-worker.sh"
  cp "$ls_fw" "$ls_home/.codex/skills/issue-wave/scripts/fleet-worker.sh"
  chmod +x "$ls_home/.claude/skills/issue-wave/scripts/fleet-worker.sh" "$ls_home/.codex/skills/issue-wave/scripts/fleet-worker.sh"
  : >"$ls_calls"
  write_stmt
  HOME=$ls_home OCANNL_TOOL_FLEET_WORKER='' OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
  ls_verdict_ok 'candidate fallback skips exit-2 .claude reader and uses live .codex reader' \
    "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)"

  # 12. Non-eligible verdicts under a LIVE loop stay unadmitted and never even invoke the reader.
  write_stmt
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-200 ls_run --plan-merge
  ls_verdict_ok 'positive 200-alias narrow first tier is admitted by live loop' \
    "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)"

  for inelig in \
    'wide first tier|2|cross-cutting|2|cross-cutting|'"$TMP/ls-tier"'|0||ship-pr-merge-plan: unadmitted runtest' \
    'empty first tier|2|cross-cutting|0|ok|/dev/null|0||ship-pr-merge-plan: unadmitted runtest' \
    '201-alias first tier|2|cross-cutting|0|ok|'"$TMP/ls-201"'|0||ship-pr-merge-plan: unadmitted runtest' \
    'incomplete list|3|incomplete|0|ok|'"$TMP/ls-tier"'|0||ship-pr-merge-plan: unadmitted runtest train' \
    'incomplete first tier|2|cross-cutting|3|incomplete|'"$TMP/ls-tier"'|0||ship-pr-merge-plan: unadmitted runtest train' \
    'over-long narrow list|0|ok|0|ok|'"$TMP/ls-201"'|0||ship-pr-merge-plan: unadmitted runtest' \
    'narrow change reaching train-|0|ok|0|ok|'"$TMP/ls-tier"'|1|'"$TMP/ls-train"'|ship-pr-merge-plan: unadmitted @test/training/train-a'; do
    IFS='|' read -r ilabel iprc iver itrc itver ilist itn itnames iwant <<<"$inelig"
    FAKE_PREPUSH_RC=$iprc FAKE_VERDICT=$iver FAKE_TIER_RC=$itrc FAKE_TIER_VERDICT=$itver \
      FAKE_LIST=$ilist FAKE_TIER_LIST=$ilist FAKE_TRAIN_N=$itn FAKE_TRAIN_NAMES=$itnames \
      ls_run --plan-merge
    if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
       [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 1 ] && grep -qxF -- "$iwant" "$TMP/out"; then
      report 0 "under live loop, $ilabel stays unadmitted without querying reader"
    else report 1 "under live loop, $ilabel stays unadmitted without querying reader" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  done

  # Empty first tier with a supplemental sweep-driver alias still stays tests=owed and unadmitted.
  printf 'affected: tools/sub/a.sh: reached by sweep driver alias @test/operations/runtest-sweep_harness\n' >"$TMP/ls-sweep-named"
  FAKE_NAMED=$TMP/ls-sweep-named FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=/dev/null \
    LS_REPO=$LS_MIXED LS_BIN="$TMP/linuxbin:$TMP/dunebin" ls_run --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'empty cross-cutting first tier with supplemental sweep-driver alias stays unadmitted under live loop'
  else report 1 'empty cross-cutting first tier with supplemental sweep-driver alias stays unadmitted under live loop' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Sweep-union overflow (> 200 combined) bumps ordinary tests to owed -> unadmitted under live loop.
  FAKE_NAMED=$TMP/ls-sweep-named FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-200 \
    LS_REPO=$LS_MIXED LS_BIN="$TMP/linuxbin:$TMP/dunebin" ls_run --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'sweep-union overflow (> TESTS_MAX) stays unadmitted under live loop'
  else report 1 'sweep-union overflow (> TESTS_MAX) stays unadmitted under live loop' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # 13. Bidirectional reach-cache re-read: loop statement is never cached; build reading binds.
  ls_cache=$TMP/ls-reach-cache
  rm -rf "$ls_cache"
  write_stmt
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$ls_cache FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  rc_p1=$rc
  : >"$ls_out"
  printf 'EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: the loop stopped (red)\n' >"$ls_err"
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$ls_cache LS_RC=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_LIST=$TMP/ls-tier ls_run
  if [ "$rc_p1" = 0 ] && [ "$rc" = 1 ] && [ -s "$ls_calls" ] &&
     has 'tests reach: reused cached result' && has 'integration loop: not admitting'; then
    report 0 'reach-cache hit on full build re-reads loop statement and refuses when loop stopped after live plan'
  else report 1 'reach-cache hit on full build re-reads loop statement and refuses when loop stopped after live plan' "plan=$rc_p1 build=$rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  rm -rf "$ls_cache"
  : >"$ls_out"
  printf 'EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: stopped\n' >"$ls_err"
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$ls_cache LS_RC=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  rc_p2=$rc
  write_stmt
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$ls_cache LS_RC=0 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_LIST=$TMP/ls-tier ls_run
  if [ "$rc_p2" = 0 ] && [ "$rc" = 0 ] && [ -s "$ls_calls" ] &&
     has 'tests reach: reused cached result' &&
     grep -qxF 'build --root . -j 4 @test/operations/runtest-first @test/operations/runtest-second' "$TMP/record" &&
     has 'merge-build-check: passed'; then
    report 0 'reach-cache hit on full build re-reads loop statement and passes when loop becomes live after stopped plan'
  else report 1 'reach-cache hit on full build re-reads loop statement and passes when loop becomes live after stopped plan' "plan=$rc_p2 build=$rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 13b. Tampered reach-cache entry claiming cross-cutting/list/0 with no list rows is rejected (cache miss).
  ls_tamper_entry=$(ls "$ls_cache"/reach-*.v1 | head -n 1)
  grep -v '^list	' "$ls_tamper_entry" >"$ls_tamper_entry.tmp" && mv "$ls_tamper_entry.tmp" "$ls_tamper_entry"
  chmod 0600 "$ls_tamper_entry"
  write_stmt
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$ls_cache LS_RC=0 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_LIST=/dev/null ls_run --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] && ! has 'reused cached reach' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'tampered reach-cache entry with cross-cutting/list/0 and empty list is rejected'
  else report 1 'tampered reach-cache entry with cross-cutting/list/0 and empty list is rejected' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # 14. Repo URL derivation, SHIP_PR_MERGE_BASE_REF + SHIP_PR_MERGE_REFRESH contract, and --plan --base checks.
  write_stmt
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_OWED_RUN_URL=https://github.com/lukstafi/ocannl-staging.git \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc master' "$ls_calls" &&
     grep -qxF "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)" "$TMP/out"; then
    report 0 'derives GitHub owner/repo from OCANNL_TOOL_OWED_RUN_URL when OCANNL_TOOL_LOOP_REPO is unset'
  else report 1 'derives GitHub owner/repo from OCANNL_TOOL_OWED_RUN_URL when OCANNL_TOOL_LOOP_REPO is unset' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Contract controls (lukstafi/ludics#1854): loop admission requires both authoritative branch
  # (SHIP_PR_MERGE_BASE_REF / OCANNL_TOOL_LOOP_BRANCH) and SHIP_PR_MERGE_REFRESH (0 first build,
  # 1 moved-base refresh). Older ship-pr (either absent) or garbage refresh fails closed to record.

  # (a) Branch absent (older ship-pr: both unset; and branch unset with refresh=0) fails closed
  #     even on a release-branch fork commit or a stacked PR targeting a merged predecessor branch.
  fixture ls-release-at-fork
  first x.ml && commit_on base
  git -C "$R" branch master
  git -C "$R" branch release-1.3
  git -C "$R" checkout -q side && last r.txt && commit_on side
  git -C "$R" checkout -q release-1.3 && git -C "$R" merge -q --no-ff --no-edit side >/dev/null
  LS_REL=$R
  write_stmt
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_REL run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'SHIP_PR_MERGE_BASE_REF and SHIP_PR_MERGE_REFRESH not set'; then
    report 0 'older ship-pr (both branch and refresh unset) at release-branch fork fails closed without querying reader'
  else report 1 'older ship-pr (both branch and refresh unset) at release-branch fork fails closed without querying reader' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  fixture ls-stacked-merged
  first x.ml && commit_on base
  git -C "$R" checkout -q -b pred
  last m.txt && commit_on pred
  pred_tip=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q base && git -C "$R" merge -q --no-ff --no-edit pred >/dev/null
  git -C "$R" checkout -q -b stacked "$pred_tip"
  last r.txt && commit_on stacked
  git -C "$R" checkout -q pred && git -C "$R" merge -q --no-ff --no-edit stacked >/dev/null
  LS_STACKED=$R
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_REFRESH=0 OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_STACKED run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'SHIP_PR_MERGE_BASE_REF not set'; then
    report 0 'branch absent with SHIP_PR_MERGE_REFRESH=0 fails closed without querying reader'
  else report 1 'branch absent with SHIP_PR_MERGE_REFRESH=0 fails closed without querying reader' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # (b) Both set properly (SHIP_PR_MERGE_BASE_REF=master, SHIP_PR_MERGE_REFRESH=0) admits.
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
  ls_verdict_ok 'detached --plan-merge with SHIP_PR_MERGE_BASE_REF=master and SHIP_PR_MERGE_REFRESH=0 admits' \
    "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)"

  # (c) Branch other than the loop's (SHIP_PR_MERGE_BASE_REF=release-1.3, SHIP_PR_MERGE_REFRESH=0) refuses.
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=release-1.3 SHIP_PR_MERGE_REFRESH=0 OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_REL run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc release-1.3' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'SHIP_PR_MERGE_BASE_REF=release-1.3 with SHIP_PR_MERGE_REFRESH=0 refuses master loop statement'
  else report 1 'SHIP_PR_MERGE_BASE_REF=release-1.3 with SHIP_PR_MERGE_REFRESH=0 refuses master loop statement' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # (d) Refresh absent (SHIP_PR_MERGE_BASE_REF=master, SHIP_PR_MERGE_REFRESH unset) fails closed in plan and build.
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'SHIP_PR_MERGE_REFRESH not set'; then
    report 0 'refresh absent (SHIP_PR_MERGE_REFRESH unset) fails closed to unadmitted without querying reader'
  else report 1 'refresh absent (SHIP_PR_MERGE_REFRESH unset) fails closed to unadmitted without querying reader' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ ! -s "$ls_calls" ] && has 'SHIP_PR_MERGE_REFRESH not set'; then
    report 0 'full build with SHIP_PR_MERGE_REFRESH unset fails closed to owed-run record'
  else report 1 'full build with SHIP_PR_MERGE_REFRESH unset fails closed to owed-run record' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # (e) Refresh garbage (empty, yes, 2, 01, true) fails closed in plan and build.
  for bad_ref in '' yes 2 01 true; do
    : >"$ls_calls"
    OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
      SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=$bad_ref OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
      FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
      FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
    if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
       grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
       has 'invalid SHIP_PR_MERGE_REFRESH'; then
      report 0 "garbage SHIP_PR_MERGE_REFRESH='$bad_ref' fails closed to unadmitted without querying reader"
    else report 1 "garbage SHIP_PR_MERGE_REFRESH='$bad_ref' fails closed to unadmitted without querying reader" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  done

  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=yes OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ ! -s "$ls_calls" ] && has 'invalid SHIP_PR_MERGE_REFRESH'; then
    report 0 'full build with garbage SHIP_PR_MERGE_REFRESH fails closed to owed-run record'
  else report 1 'full build with garbage SHIP_PR_MERGE_REFRESH fails closed to owed-run record' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # (f) Refresh=1 (moved-base refresh):
  #     - --plan-merge with live loop withholds verdict (exit 1, no ship-pr-merge-plan: line) so ship-pr runs full build;
  #     - --plan-merge with live loop + satisfied linux:* receipt also withholds verdict;
  #     - --plan-merge with live loop + missing linux:* receipt prints unadmitted linux:* (fast fail);
  #     - --plan-merge with stopped loop + no owed record prints unadmitted runtest (fast fail);
  #     - full build with SHIP_PR_MERGE_REFRESH=1 executes the refreshed first tier and passes.
  write_stmt
  LS_REFRESH=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'moved-base refresh (SHIP_PR_MERGE_REFRESH=1)'; then
    report 0 'SHIP_PR_MERGE_REFRESH=1 in --plan-merge withholds verdict so ship-pr runs full build'
  else report 1 'SHIP_PR_MERGE_REFRESH=1 in --plan-merge withholds verdict so ship-pr runs full build' "exit $rc; $(cat "$TMP/out")"; fi

  FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    LS_REFRESH=1 LS_OWED_URL=$ls_linux_owed LS_REPO=$LS_MIXED LS_BIN="$TMP/darwinbin:$TMP/dunebin" ls_run --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'moved-base refresh (SHIP_PR_MERGE_REFRESH=1)'; then
    report 0 'SHIP_PR_MERGE_REFRESH=1 with live loop + satisfied linux:* receipt still withholds plan verdict'
  else report 1 'SHIP_PR_MERGE_REFRESH=1 with live loop + satisfied linux:* receipt still withholds plan verdict' "exit $rc; $(cat "$TMP/out")"; fi

  FAKE_REACH=$TMP/ls-reach FAKE_MANIFEST=$TMP/ls-manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    LS_REFRESH=1 LS_REPO=$LS_MIXED LS_BIN="$TMP/darwinbin:$TMP/dunebin" ls_run --plan-merge
  ls_verdict_ok 'SHIP_PR_MERGE_REFRESH=1 with live loop + missing linux:* receipt fails fast as unadmitted' \
    'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh'

  : >"$ls_out"
  printf 'EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: stopped\n' >"$ls_err"
  LS_REFRESH=1 LS_RC=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  ls_verdict_ok 'SHIP_PR_MERGE_REFRESH=1 with stopped loop and no owed record fails fast as unadmitted' \
    'ship-pr-merge-plan: unadmitted runtest'

  write_stmt
  LS_REFRESH=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run
  if [ "$rc" = 0 ] &&
     grep -qxF 'build --root . -j 4 @test/operations/runtest-first @test/operations/runtest-second' "$TMP/record" &&
     has 'tests tier: live integration loop admits runtest' &&
     has 'merge-build-check: passed'; then
    report 0 'full build with SHIP_PR_MERGE_REFRESH=1 executes refreshed first tier and passes via live loop'
  else report 1 'full build with SHIP_PR_MERGE_REFRESH=1 executes refreshed first tier and passes via live loop' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$APART run "$TMP/dunebin" --plan-merge
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'cannot derive GitHub owner/repo from owed-run URL'; then
    report 0 'local bare OWED_RUN_URL without OCANNL_TOOL_LOOP_REPO fails closed without querying reader'
  else report 1 'local bare OWED_RUN_URL without OCANNL_TOOL_LOOP_REPO fails closed without querying reader' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  fixture ls-branch
  first x.ml && commit_on base
  ls_br_base=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q side && last r.txt && commit_on side
  git -C "$R" remote add origin https://github.com/lukstafi/ocannl-staging.git
  git -C "$R" remote add upstream https://github.com/ahrefs/ocannl.git
  git -C "$R" update-ref refs/remotes/origin/release-1.3 "$ls_br_base"
  git -C "$R" update-ref refs/remotes/upstream/master "$ls_br_base"

  write_stmt branch=release-1.3
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_OWED_RUN_URL=https://github.com/lukstafi/ocannl-staging.git \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    run "$TMP/dunebin" --plan --base origin/release-1.3
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc release-1.3' "$ls_calls" &&
     grep -qxF "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)" "$TMP/out" &&
     has '--plan --base preview: merge gate auto-admits only once ship-pr sets SHIP_PR_MERGE_BASE_REF and SHIP_PR_MERGE_REFRESH'; then
    report 0 '--plan --base origin/release-1.3 verifies remote URL, queries branch release-1.3 and labels preview'
  else report 1 '--plan --base origin/release-1.3 verifies remote URL, queries branch release-1.3 and labels preview' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  write_stmt
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    run "$TMP/dunebin" --plan --base "$ls_br_base"
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'base branch not identified'; then
    report 0 '--plan --base <raw-sha> fails closed without guessing master'
  else report 1 '--plan --base <raw-sha> fails closed without guessing master' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Foreign remote URL fails closed when OCANNL_TOOL_LOOP_REPO is unset.
  # Use a stub owed-run.sh that answers url=staging and fails check with output (avoiding network).
  cat >"$R/tools/owed-run.sh" <<'FAKEOWED'
#!/bin/sh
if [ "$1" = url ]; then echo 'https://github.com/lukstafi/ocannl-staging.git'; exit 0; fi
echo 'owed-run: REFUSED -- missing'
exit 1
FAKEOWED
  chmod +x "$R/tools/owed-run.sh"
  git -C "$R" add tools/owed-run.sh && git -C "$R" commit -q -m 'stub owed-run'
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    run "$TMP/dunebin" --plan --base upstream/master
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'base branch not identified' &&
     has "remote 'upstream' points to 'ahrefs/ocannl', expected 'lukstafi/ocannl-staging'"; then
    report 0 '--plan --base upstream/master with foreign remote URL fails closed and names remote'
  else report 1 '--plan --base upstream/master with foreign remote URL fails closed and names remote' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Foreign remote URL also fails closed when OCANNL_TOOL_LOOP_REPO is explicitly set.
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier \
    run "$TMP/dunebin" --plan --base upstream/master
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has "remote 'upstream' points to 'ahrefs/ocannl', expected 'lukstafi/ocannl-staging'"; then
    report 0 '--plan --base upstream/master fails closed even with OCANNL_TOOL_LOOP_REPO set'
  else report 1 '--plan --base upstream/master fails closed even with OCANNL_TOOL_LOOP_REPO set' "exit $rc; $(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Whole-name SHIP_PR_MERGE_BASE_REF and `--plan --base` remote resolution (gh-ocannl-3069).
  fixture ls-remote-base
  first x.ml && commit_on base
  ls_rb_base=$(git -C "$R" rev-parse HEAD)
  git -C "$R" checkout -q side && last r.txt && commit_on side
  ls_rb_side=$(git -C "$R" rev-parse HEAD)
  merge_side
  # Create a distinct commit for the foreign-vs-local ambiguity fixture below.
  ls_rb_local=$(git -C "$R" commit-tree "$ls_rb_base^{tree}" -p "$ls_rb_base" -m 'distinct local head')
  git -C "$R" remote add origin https://github.com/lukstafi/ocannl-staging.git
  git -C "$R" remote add upstream https://github.com/ahrefs/ocannl.git
  git -C "$R" remote add local /tmp/not-github/bare.git
  git -C "$R" update-ref refs/heads/master "$ls_rb_base"
  git -C "$R" update-ref refs/remotes/origin/master "$ls_rb_base"
  git -C "$R" update-ref refs/remotes/origin/x "$ls_rb_base"
  git -C "$R" symbolic-ref refs/remotes/origin/HEAD refs/remotes/origin/master
  git -C "$R" update-ref refs/remotes/upstream/master "$ls_rb_base"
  git -C "$R" update-ref refs/remotes/local/master "$ls_rb_base"
  LS_RB=$R

  # SHIP_PR_MERGE_BASE_REF=origin/x asks the loop about branch origin/x even when
  # refs/remotes/origin/x exists (with no local refs/heads/origin/x).
  write_stmt branch=origin/x
  LS_BRANCH=origin/x LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/x' "$ls_calls" &&
     grep -qxF "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)" "$TMP/out"; then
    report 0 'SHIP_PR_MERGE_BASE_REF=origin/x queries branch origin/x even when refs/remotes/origin/x exists'
  else report 1 'SHIP_PR_MERGE_BASE_REF=origin/x queries branch origin/x even when refs/remotes/origin/x exists' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  write_stmt branch=x
  LS_BRANCH=origin/x LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/x' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'SHIP_PR_MERGE_BASE_REF=origin/x is not admitted by a loop on branch x'
  else report 1 'SHIP_PR_MERGE_BASE_REF=origin/x is not admitted by a loop on branch x' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # An older ship-pr passing SHIP_PR_MERGE_BASE_REF=origin/master asks about branch origin/master
  # (which has no loop) and fails closed to unadmitted.
  write_stmt
  LS_BRANCH=origin/master LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/master' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'older ship-pr SHIP_PR_MERGE_BASE_REF=origin/master queries origin/master and reads unadmitted'
  else report 1 'older ship-pr SHIP_PR_MERGE_BASE_REF=origin/master queries origin/master and reads unadmitted' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Invalid SHIP_PR_MERGE_BASE_REF values fail closed without querying the reader.
  for bad_br in '' -bad a..b; do
    LS_BRANCH=$bad_br LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
    if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
       grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
       has "invalid SHIP_PR_MERGE_BASE_REF '$bad_br'"; then
      report 0 "invalid SHIP_PR_MERGE_BASE_REF='$bad_br' fails closed without querying reader"
    else report 1 "invalid SHIP_PR_MERGE_BASE_REF='$bad_br' fails closed without querying reader" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  done

  # Authoritative SHIP_PR_MERGE_BASE_REF must not expand git revision shorthands or symrefs
  # (`origin`, `origin/HEAD`, `heads/master`, `remotes/origin/master`) to `master`.
  for lit_ref in origin origin/HEAD heads/master remotes/origin/master; do
    LS_BRANCH=$lit_ref LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
    if [ "$rc" = 0 ] && grep -qxF "execution loop-statement lukstafi/ocannl-staging cc $lit_ref" "$ls_calls" &&
       grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
      report 0 "authoritative SHIP_PR_MERGE_BASE_REF=$lit_ref is preserved without shorthand expansion"
    else report 1 "authoritative SHIP_PR_MERGE_BASE_REF=$lit_ref is preserved without shorthand expansion" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  done

  # `--plan --base origin/master` still resolves refs/remotes/origin/master and asks about master.
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
    run "$TMP/dunebin" --plan --base origin/master
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc master' "$ls_calls" &&
     grep -qxF "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)" "$TMP/out"; then
    report 0 '--plan --base origin/master still resolves refs/remotes/origin/master and asks about master'
  else report 1 '--plan --base origin/master still resolves refs/remotes/origin/master and asks about master' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Direct `--plan --base REV` in a checkout with no remotes (and an alternate object store)
  # must never fall through to the alternate repo when a short refname is ambiguous locally:
  # both local-vs-tracking (`origin/master`) and tag-vs-branch (`master`) fail closed without
  # querying the reader.
  LS_SCRATCH_PLAN=$TMP/ls-scratch-plan
  git init --quiet --template= "$LS_SCRATCH_PLAN"
  mkdir -p "$LS_SCRATCH_PLAN/.git/objects/info"
  printf '%s\n' "$LS_RB/.git/objects" >"$LS_SCRATCH_PLAN/.git/objects/info/alternates"
  git -C "$LS_SCRATCH_PLAN" checkout --quiet --detach "$ls_rb_side"
  git -C "$LS_SCRATCH_PLAN" update-ref refs/heads/origin/master "$ls_rb_local"
  git -C "$LS_SCRATCH_PLAN" update-ref refs/remotes/origin/master "$ls_rb_base"
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_SCRATCH_PLAN \
    run "$TMP/dunebin" --plan --base origin/master
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'base branch not identified'; then
    report 0 'ambiguous --plan --base origin/master in alternates-only checkout fails closed without reading alternate repo'
  else report 1 'ambiguous --plan --base origin/master in alternates-only checkout fails closed without reading alternate repo' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  git -C "$LS_SCRATCH_PLAN" update-ref refs/tags/master "$ls_rb_local"
  git -C "$LS_SCRATCH_PLAN" update-ref refs/heads/master "$ls_rb_base"
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_SCRATCH_PLAN \
    run "$TMP/dunebin" --plan --base master
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'base branch not identified'; then
    report 0 'ambiguous --plan --base master (tag vs branch) in alternates-only checkout fails closed without reading alternate repo'
  else report 1 'ambiguous --plan --base master (tag vs branch) in alternates-only checkout fails closed without reading alternate repo' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Ambiguous `--plan --base` revnames fail closed with `base branch not identified` without
  # querying the reader.
  git -C "$LS_RB" update-ref refs/heads/remotes/upstream/master "$ls_rb_local"
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
    run "$TMP/dunebin" --plan --base remotes/upstream/master
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'base branch not identified'; then
    report 0 'ambiguous --plan --base remotes/upstream/master fails closed with base branch not identified'
  else report 1 'ambiguous --plan --base remotes/upstream/master fails closed with base branch not identified' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Local branch literally named `origin/master` is NOT stripped, even alongside `refs/remotes/origin/master`.
  git -C "$LS_RB" update-ref refs/heads/origin/master "$ls_rb_local"
  LS_BRANCH=origin/master LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/master' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'local branch origin/master alongside refs/remotes/origin/master is not stripped'
  else report 1 'local branch origin/master alongside refs/remotes/origin/master is not stripped' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Ambiguous `--plan --base origin/master` (both local and remote exist) fails closed without querying reader,
  # even when repository config disables `core.warnAmbiguousRefs`; explicit full `refs/heads/...` and
  # `refs/remotes/...` names resolve unambiguously.
  git -C "$LS_RB" update-ref refs/heads/remotes/origin/master "$ls_rb_local"
  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
    run "$TMP/dunebin" --plan --base origin/master
  if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'base branch not identified'; then
    report 0 'ambiguous --plan --base origin/master fails closed with base branch not identified'
  else report 1 'ambiguous --plan --base origin/master fails closed with base branch not identified' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  git -C "$LS_RB" config core.warnAmbiguousRefs false
  for ambig_cfg_ref in origin/master remotes/origin/master; do
    : >"$ls_calls"
    OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
      OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
      FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
      FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
      run "$TMP/dunebin" --plan --base "$ambig_cfg_ref"
    if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
       grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
       has 'base branch not identified'; then
      report 0 "ambiguous --plan --base $ambig_cfg_ref fails closed even with core.warnAmbiguousRefs=false"
    else report 1 "ambiguous --plan --base $ambig_cfg_ref fails closed even with core.warnAmbiguousRefs=false" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  done
  git -C "$LS_RB" config --unset core.warnAmbiguousRefs
  git -C "$LS_RB" update-ref -d refs/heads/remotes/origin/master

  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
    run "$TMP/dunebin" --plan --base refs/remotes/origin/master
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc master' "$ls_calls" &&
     grep -qxF "ship-pr-merge-plan: admitted runtest (loop=cc commit=$ls_commit valid-until=$ls_until)" "$TMP/out"; then
    report 0 'explicit --plan --base refs/remotes/origin/master resolves unambiguously to master'
  else report 1 'explicit --plan --base refs/remotes/origin/master resolves unambiguously to master' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
    run "$TMP/dunebin" --plan --base refs/heads/origin/master
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/master' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'explicit --plan --base refs/heads/origin/master resolves unambiguously to local branch origin/master'
  else report 1 'explicit --plan --base refs/heads/origin/master resolves unambiguously to local branch origin/master' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # Local branch origin/master alone (no refs/remotes/origin/master) is not stripped in either path.
  git -C "$LS_RB" update-ref -d refs/remotes/origin/master
  LS_BRANCH=origin/master LS_REPO=$LS_RB FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/master' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'local branch origin/master alone is not stripped'
  else report 1 'local branch origin/master alone is not stripped' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  : >"$ls_calls"
  OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
    run "$TMP/dunebin" --plan --base origin/master
  if [ "$rc" = 0 ] && grep -qxF 'execution loop-statement lukstafi/ocannl-staging cc origin/master' "$ls_calls" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out"; then
    report 0 'unambiguous --plan --base origin/master preserves local branch origin/master unstripped'
  else report 1 'unambiguous --plan --base origin/master preserves local branch origin/master unstripped' "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi

  # `--plan --base` refuses a remote-tracking ref that two configured remotes both fit
  # (remotes `a` and `a/b`, ref `a/b/x`), naming both instead of taking the longest.
  git -C "$LS_RB" remote add a https://github.com/ahrefs/ocannl.git
  git -C "$LS_RB" config remote.a/b.url https://github.com/lukstafi/ocannl-staging.git
  git -C "$LS_RB" update-ref refs/remotes/a/b/x "$ls_rb_base"
  write_stmt branch=x
  for ambig_ref in a/b/x refs/remotes/a/b/x; do
    : >"$ls_calls"
    OCANNL_TOOL_FLEET_WORKER=$ls_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
      OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
      FAKE_LOOP_CALLS=$ls_calls FAKE_LOOP_OUT=$ls_out FAKE_LOOP_ERR=$ls_err FAKE_LOOP_RC=0 \
      FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier R=$LS_RB \
      run "$TMP/dunebin" --plan --base "$ambig_ref"
    if [ "$rc" = 0 ] && [ ! -s "$ls_calls" ] &&
       grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
       has 'base branch not identified' &&
       has "'a'" && has "'a/b'"; then
      report 0 "--plan --base $ambig_ref refuses ambiguous two-remote ref and names both remotes"
    else report 1 "--plan --base $ambig_ref refuses ambiguous two-remote ref and names both remotes" "exit $rc; calls=$(cat "$ls_calls"); $(cat "$TMP/out")"; fi
  done
  write_stmt

  # 15. Loop diagnostics stay separate from $tests_dir/owed so empty exit-1 record check still fails the plan.
  fixture ls-empty-owed
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  printf '#!/bin/sh\nexit 1\n' >"$R/tools/owed-run.sh"
  chmod +x "$R/tools/owed-run.sh"
  : >"$ls_out"
  printf 'EXECUTION LOOP-STATEMENT NOT LIVE lukstafi/ocannl-staging cc master: stopped\n' >"$ls_err"
  LS_RC=1 LS_REPO=$R FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/ls-tier ls_run --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'plan: owed-run.sh check exited 1 with no output'; then
    report 0 'loop diagnostics do not mask an empty-output exit-1 owed-run.sh failure'
  else report 1 'loop diagnostics do not mask an empty-output exit-1 owed-run.sh failure' "exit $rc; $(cat "$TMP/out")"; fi
fi

finish
