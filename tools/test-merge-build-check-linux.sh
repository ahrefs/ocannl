#!/usr/bin/env bash
# Scoped and whole-manifest Linux shell receipts and sweep-driver coverage.
# The publication fixture executes only the line after the standalone publish heading
# from the local merge-build fixture, with a stub publisher in a separate scratch directory.
# It creates directories and regular files at absent paths in harness scratch and truncates
# only its own regular files. It accepts no caller-supplied source or destination paths.
# affected-reads: .github/fleet-leg tools/owed-run-report.sh --only '#linux-shell'
# Usage: tools/test-merge-build-check-linux.sh [--keep] [--only REGEX] [--list-legs]
. "$(cd "$(dirname "$0")" && pwd)/test-merge-build-check-common.sh"

empty_reach

seed_members() {
  local m
  for m do printf '#!/bin/sh\n:\n' >"$R/$m"; done
  commit_on base && git -C "$R" branch -f side HEAD
}

publish_heading='merge-build-check: linux-shell standalone: after the run exits 0, publish from the same worktree:'

# The leg's target operands have passed the production allowlist, so compare the suffixes directly.
standalone_matches_fleet() {
  local fleet_args standalone_args
  fleet_args=$(sed -n "s|^merge-build-check: linux-shell leg: fleet-worker\.sh execution leg --request <id> --rev $1 --checkout <linux-clone> --worktree <linux-worktree> --cpu --wait-window -- tools/linux-shell-leg\.sh ||p" "$TMP/out")
  standalone_args=$(sed -n 's|^  fleet-worker\.sh execution slot --cpu -- tools/linux-shell-leg\.sh ||p' "$TMP/out")
  [ -n "$fleet_args" ] && [ "$standalone_args" = "$fleet_args" ] &&
    grep -qxF "merge-build-check: linux-shell standalone: in a clean, detached Linux worktree at $1, run:" "$TMP/out" &&
    grep -qxF "$publish_heading" "$TMP/out" &&
    grep -qxF '  (receipt=$(cat "$(tools/owed-run.sh linux-shell-pointer)") && [ -n "$receipt" ] && tools/owed-run.sh record "$receipt")' "$TMP/out"
}

check_standalone_publish() {
  local publish_cmd dir=$TMP/standalone-publish state publish_rc status expected_status calls expected receipt_dir
  publish_cmd=$(awk -v heading="$publish_heading" '$0 == heading { if (getline > 0) print; exit }' "$TMP/out")
  if [ -z "$publish_cmd" ]; then
    report 1 'the plan prints a standalone publish command'
    return
  fi
  receipt_dir="$dir/receipt with spaces"
  mkdir -p "$dir/tools" "$receipt_dir"
  cat >"$dir/tools/owed-run.sh" <<'STUB'
#!/bin/sh
printf '%s:%s\n' "$#" "$*" >>calls
case $1 in
  linux-shell-pointer)
    [ "$POINTER_STATE" != lookup-fails ] || exit 1
    printf '%s\n' pointer ;;
  record) exit 0 ;;
  *) exit 2 ;;
esac
STUB
  chmod +x "$dir/tools/owed-run.sh"
  for state in missing empty lookup-fails ready; do
    expected='1:linux-shell-pointer'
    expected_status=refused
    case $state in
      empty) : >"$dir/pointer" ;;
      ready)
        printf '%s\n' "$receipt_dir" >"$dir/pointer"
        expected_status=published
        expected="$expected
2:record $receipt_dir" ;;
    esac
    : >"$dir/calls"
    publish_rc=0
    (cd "$dir" && POINTER_STATE=$state "$BASH" -c "$publish_cmd" </dev/null) >"$dir/out" 2>&1 || publish_rc=$?
    status=refused
    [ "$publish_rc" != 0 ] || status=published
    calls=$(cat "$dir/calls")
    if [ "$calls" = "$expected" ] && [ "$status" = "$expected_status" ]; then
      report 0 "standalone publish command with pointer state $state"
    else
      report 1 "standalone publish command with pointer state $state" "exit $publish_rc; calls=$calls; $(cat "$dir/out")"
    fi
  done
}

# Scoped owed Linux shell leg (gh-ocannl-2414): on non-Linux hosts, a head-side change to a
# `*.sh` reached by the harness census or a sweep-driver rule owes a Linux shell-leg record;
# Linux satisfies it by itself; non-shell edits and unreached/non-sweep scripts owe nothing new.
linux_shell_leg() {
  local darwin_bin=$TMP/darwinbin:$TMP/dunebin linux_bin=$TMP/linuxbin:$TMP/dunebin
  local head_sha tree lr_repo lr_line hook leg_path state_root receipt_dir rc_leg dir
  fixture linux-shell
  cp "$HERE/linux-shell-leg.sh" "$R/tools/" || { harness_abandon 'could not copy linux-shell-leg.sh'; return; }
  hook=$(sed -n 's/^owed-record //p' "$HERE/../.github/fleet-leg")
  cp "$HERE/../$hook" "$R/tools/" || { harness_abandon 'could not copy owed-run-report.sh'; return; }
  printf '#!/bin/sh\n:\n' >"$R/tools/test-one.sh"
  printf '#!/bin/sh\n:\n' >"$R/tools/test-two.sh"
  printf '%s\n' tools/test-one.sh tools/test-two.sh >"$TMP/ls-manifest"
  commit_on base && git -C "$R" branch -f side HEAD || { harness_abandon 'could not seed linux-shell base'; return; }
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  head_sha=$(git -C "$R" rev-parse 'HEAD^2')
  tree=$(merged_tree)
  lr_repo=$TMP/owed-linux-shell.git
  git init -q --bare "$lr_repo"

  # 1. Non-Linux (Darwin) negative control: census-reached script refuses without a Linux record.
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has 'owed-run needs: linux:member:tools/test-one.sh (record does not admit; owed-run.sh exit 1)' &&
     has "linux-shell leg: fleet-worker.sh execution leg --request <id> --rev $head_sha --checkout <linux-clone> --worktree <linux-worktree> --cpu --wait-window -- tools/linux-shell-leg.sh --harness tools/test-one.sh" &&
     standalone_matches_fleet "$head_sha" &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh' "$TMP/out"; then
    report 0 'Darwin --plan-merge names the owed Linux harness leg in both command forms'
  else report 1 'Darwin --plan-merge names the owed Linux harness leg in both command forms' "exit $rc; $(cat "$TMP/out")"; fi
  check_standalone_publish
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'tests tier: OWED -- the change touches shell source(s) reached by the harness census or sweep driver on non-Linux (Darwin)' &&
     has "linux-shell leg: fleet-worker.sh execution leg --request <id> --rev $head_sha" &&
     standalone_matches_fleet "$head_sha" &&
     has "no owed-run record for ${head_sha:0:8} admits the merged tree $tree"; then
    report 0 'Darwin merge build refuses a census-reached shell change without a Linux record'
  else report 1 'Darwin merge build refuses a census-reached shell change without a Linux record' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 2. Same merge on Linux satisfies the leg by itself without any record.
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
     ! has 'linux-shell leg:' && ! has 'linux-shell standalone:'; then
    report 0 'Linux --plan-merge owes nothing new for the same shell change'
  else report 1 'Linux --plan-merge owes nothing new for the same shell change' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$linux_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' && ! has 'owed-run'; then
    report 0 'Linux merge build satisfies the shell leg by itself without reading a record'
  else report 1 'Linux merge build satisfies the shell leg by itself without reading a record' "exit $rc; $(cat "$TMP/out")"; fi

  # 3. Sweep-driver-reached script (no harness reach, #2244 shape) owes linux:@test/operations/runtest-sweep_harness.
  : >"$TMP/reach"
  printf '%s\n%s\n' \
    'affected: tools/sub/a.sh: named as a dependency by the rule of @test/operations/runtest-sweep_harness' \
    'affected: tools/sub/a.sh: reached by sweep driver alias @test/operations/runtest-sweep_harness' >"$TMP/ls-sweep-named"
  printf '%s\n' '@test/operations/runtest-sweep_harness' >"$TMP/ls-sweep-list"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$TMP/ls-sweep-list FAKE_NAMED=$TMP/ls-sweep-named run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has '-- tools/linux-shell-leg.sh --dune @test/operations/runtest-sweep_harness' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:@test/operations/runtest-sweep_harness' "$TMP/out"; then
    report 0 'Darwin --plan-merge owes linux:@test/operations/runtest-sweep_harness for a sweep-driver-only shell change'
  else report 1 'Darwin --plan-merge owes linux:@test/operations/runtest-sweep_harness for a sweep-driver-only shell change' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$TMP/ls-sweep-list FAKE_NAMED=$TMP/ls-sweep-named run "$darwin_bin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has "no owed-run record for ${head_sha:0:8} admits the merged tree $tree"; then
    report 0 'Darwin merge build refuses a sweep-driver-reached shell change without a Linux record'
  else report 1 'Darwin merge build refuses a sweep-driver-reached shell change without a Linux record' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 4. Scoping boundaries: unreached non-sweep .sh, non-sweep named dep, and non-.sh reaching a harness owe nothing new.
  printf '%s\n' 'affected: tools/sub/a.sh: named as a dependency by the rule of @test/operations/runtest-sweep_harness' >"$TMP/ls-nonsweep-named"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$TMP/ls-sweep-list FAKE_NAMED=$TMP/ls-nonsweep-named run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
    report 0 'a non-sweep named-dependency shell change with no harness reach owes no Linux leg'
  else report 1 'a non-sweep named-dependency shell change with no harness reach owes no Linux leg' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
    report 0 'an unreached non-sweep *.sh script owes no Linux leg (not widened to every *.sh)'
  else report 1 'an unreached non-sweep *.sh script owes no Linux leg (not widened to every *.sh)' "exit $rc; $(cat "$TMP/out")"; fi
  printf '%s\ttools/test-one.sh\n' x.ml >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY R=$APART run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
    report 0 'a non-shell edit reaching a harness owes no Linux leg'
  else report 1 'a non-shell edit reaching a harness owes no Linux leg' "exit $rc; $(cat "$TMP/out")"; fi
  R=$TMP/linux-shell

  # 5. Invalid or absent sweep-driver alias fails closed.
  printf '%s\n' 'affected: tools/sub/a.sh: reached by sweep driver alias @test/operations/runtest-absent' >"$TMP/ls-bad-sweep"
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_NAMED=$TMP/ls-bad-sweep run "$darwin_bin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'affected named a sweep-driver alias this tree does not have: @test/operations/runtest-absent'; then
    report 0 'an absent sweep-driver alias fails closed with no plan verdict'
  else report 1 'an absent sweep-driver alias fails closed with no plan verdict' "exit $rc; $(cat "$TMP/out")"; fi

  # 6. Full-manifest reach collapses to linux:harnesses + --all-harnesses.
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'reaching every manifest member collapses to linux:harnesses and --all-harnesses'
  else report 1 'reaching every manifest member collapses to linux:harnesses and --all-harnesses' "exit $rc; $(cat "$TMP/out")"; fi

  # 7. owed-run.sh record validation: Mac v2 run never satisfies linux:*; non-Linux / bad records refused;
  #    union of linux-shell records and harnesses wildcard admit.
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  plant "$lr_repo" "$head_sha" "$head_sha^{tree}" "$head_sha" "owed-run record

$(run_line "$head_sha" 'build @runtest @train -j 4')"
  OCANNL_TOOL_OWED_RUN_URL=$lr_repo FAKE_MANIFEST=$TMP/ls-manifest FAKE_LIST=$TMP/ls-sweep-list FAKE_NAMED=$TMP/ls-sweep-named \
    run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has 'covers no run of: linux:member:tools/test-one.sh linux:@test/operations/runtest-sweep_harness' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh linux:@test/operations/runtest-sweep_harness' "$TMP/out"; then
    report 0 'a v1/v2 cc runtest record without os=Linux never satisfies linux:* needs'
  else report 1 'a v1/v2 cc runtest record without os=Linux never satisfies linux:* needs' "exit $rc; $(cat "$TMP/out")"; fi
  for bad_ls in \
    "owed-run: v2 linux-shell head=$head_sha writer=record exit=0 clean=yes os=Darwin source=mac:/r/1 targets=member:tools/test-one.sh|on OS Darwin, not Linux|non-Linux os" \
    "owed-run: v2 linux-shell head=$head_sha writer=record exit=1 clean=yes os=Linux source=rog:/r/1 targets=member:tools/test-one.sh|a run that exited 1|nonzero exit" \
    "owed-run: v2 linux-shell head=$head_sha writer=record exit=0 clean=no os=Linux source=rog:/r/1 targets=member:tools/test-one.sh|a run of a dirty checkout|dirty checkout" \
    "owed-run: v2 linux-shell head=$head_sha writer=waive exit=0 clean=yes os=Linux source=rog:/r/1 targets=member:tools/test-one.sh|holds a line no v1 or v2 record reads|waiver writer" \
    "owed-run: v2 linux-shell head=$head_sha writer=record exit=0 clean=yes os=Linux source=rog:/r/1 targets=member:../bad.sh|holds a line no v1 or v2 record reads|path traversal target"; do
    lr_line=${bad_ls%%|*} rest=${bad_ls#*|}
    plant "$lr_repo" "$head_sha" "$head_sha^{tree}" "$head_sha" "owed-run record

$lr_line"
    owed "$lr_repo" check "$head_sha" linux:member:tools/test-one.sh
    if [ "$orc" = 1 ] && grep -qF "${rest%%|*}" "$TMP/owed-out"; then
      report 0 "owed-run check refuses linux-shell record with ${rest#*|}"
    else report 1 "owed-run check refuses linux-shell record with ${rest#*|}" "exit $orc; $(cat "$TMP/owed-out")"; fi
  done
  # Union of harnesses wildcard + sweep alias admits both; linux-shell never satisfies runtest.
  plant "$lr_repo" "$head_sha" "$head_sha^{tree}" "$head_sha" "owed-run record

owed-run: v2 linux-shell head=$head_sha writer=leg:rog-nv-linux exit=0 clean=yes os=Linux source=rog-nv-linux:/r/1 targets=harnesses
owed-run: v2 linux-shell head=$head_sha writer=record exit=0 clean=yes os=Linux source=rog-nv-linux:/r/2 targets=@test/operations/runtest-sweep_harness"
  OCANNL_TOOL_OWED_RUN_URL=$lr_repo FAKE_MANIFEST=$TMP/ls-manifest FAKE_LIST=$TMP/ls-sweep-list FAKE_NAMED=$TMP/ls-sweep-named \
    run "$darwin_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' &&
     has "owed-run: admitted linux-shell targets 'harnesses' for ${head_sha:0:8} (rog-nv-linux:/r/1, writer=leg:rog-nv-linux)"; then
    report 0 'Darwin merge build admits union of Linux harnesses wildcard and sweep-driver alias records'
  else report 1 'Darwin merge build admits union of Linux harnesses wildcard and sweep-driver alias records' "exit $rc; $(cat "$TMP/out")"; fi
  owed "$lr_repo" check "$head_sha" runtest
  if [ "$orc" = 1 ] && grep -qF 'covers no run of: runtest' "$TMP/owed-out"; then
    report 0 'a linux-shell record never satisfies runtest'
  else report 1 'a linux-shell record never satisfies runtest' "exit $orc; $(cat "$TMP/owed-out")"; fi

  # 8. tools/linux-shell-leg.sh + tools/owed-run-report.sh end-to-end (with and without FLEET_LEG_RECEIPT_DIR).
  git -C "$R" checkout -q side
  state_root=$TMP/ls-state
  rm -rf "$state_root"
  rc_leg=0
  (cd "$R" && PATH=$darwin_bin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_TEST_RUNS=$state_root \
    "$BASH" tools/linux-shell-leg.sh --all-harnesses) >"$TMP/ls-darwin.out" 2>&1 || rc_leg=$?
  if [ "$rc_leg" = 2 ] && grep -qF "must run on Linux (host OS is 'Darwin')" "$TMP/ls-darwin.out"; then
    report 0 'tools/linux-shell-leg.sh refuses to run on non-Linux hosts'
  else report 1 'tools/linux-shell-leg.sh refuses to run on non-Linux hosts' "exit $rc_leg; $(cat "$TMP/ls-darwin.out")"; fi
  leg_path=$TMP/ls-fleet-leg-rec
  touch "$leg_path"
  rm -f "$TMP/ls-receipt-link"
  : >"$TMP/record"
  rc_leg=0
  (cd "$R" && PATH=$linux_bin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_TEST_RUNS=$state_root \
    FAKE_RECORD=$TMP/record FAKE_MANIFEST=$TMP/ls-manifest FAKE_HARNESS_EMIT=1 \
    FLEET_LEG_RUN_RECORD=$leg_path FLEET_LEG_RECEIPT_LINK=$TMP/ls-receipt-link \
    "$BASH" tools/linux-shell-leg.sh --harness tools/test-one.sh --dune @test/operations/runtest-sweep_harness) \
    >"$TMP/ls-run.out" 2>&1 || rc_leg=$?
  receipt_dir=$(readlink "$TMP/ls-receipt-link" 2>/dev/null || true)
  if [ "$rc_leg" = 0 ] && [ -n "$receipt_dir" ] && [ -d "$receipt_dir" ] &&
     [ "$(cat "$receipt_dir/exit")" = 0 ] && [ "$(cat "$receipt_dir/os")" = Linux ] &&
     [ "$(cat "$receipt_dir/targets")" = '@test/operations/runtest-sweep_harness,member:tools/test-one.sh' ] &&
     grep -qxF 'test-run run --expect-backend cc build -j 4 @test/operations/runtest-sweep_harness' "$TMP/record" &&
     grep -qxF 'shell --jobs 4 --member tools/test-one.sh' "$TMP/record"; then
    report 0 'tools/linux-shell-leg.sh runs dune via tools/test-run.sh + --member harnesses on Linux and links a clean receipt'
  else report 1 'tools/linux-shell-leg.sh runs dune via tools/test-run.sh + --member harnesses on Linux and links a clean receipt' \
    "exit $rc_leg receipt=$receipt_dir record=$(cat "$TMP/record") out=$(cat "$TMP/ls-run.out")"; fi
  # Negative control: a skip-only harness (0 PASS / unexpected SKIP) is refused and never writes a passing receipt.
  rc_skip=0
  (cd "$R" && PATH=$linux_bin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_TEST_RUNS="$state_root-skip" \
    FAKE_RECORD=$TMP/record FAKE_MANIFEST=$TMP/ls-manifest FAKE_HARNESS_EMIT=1 FAKE_HARNESS_SKIP_ONLY=1 \
    "$BASH" tools/linux-shell-leg.sh --harness tools/test-one.sh) >"$TMP/ls-skip.out" 2>&1 || rc_skip=$?
  skip_rec=$(sed -n 's/.*receipt: \([^)]*\)).*/\1/p' "$TMP/ls-skip.out" | tail -n 1)
  if [ "$rc_skip" = 1 ] && [ -n "$skip_rec" ] && [ "$(cat "$skip_rec/exit" 2>/dev/null)" = 1 ] &&
     grep -qF 'REFUSED unexpected skip' "$TMP/ls-skip.out"; then
    report 0 'tools/linux-shell-leg.sh refuses a skip-only harness run and records nonzero exit'
  else report 1 'tools/linux-shell-leg.sh refuses a skip-only harness run and records nonzero exit' \
    "exit $rc_skip rec=$skip_rec out=$(cat "$TMP/ls-skip.out")"; fi
  # Without FLEET_LEG_RECEIPT_DIR, owed-run-report.sh does not fall back to the worktree's linux-shell pointer.
  pub_repo=$TMP/owed-linux-pub.git
  git init -q --bare "$pub_repo"
  hrc=0
  (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_TEST_RUNS=$state_root OCANNL_TOOL_OWED_RUN_URL=$pub_repo \
    "./$hook" "$leg_path" ls-req "$head_sha") >"$TMP/ls-hook.out" 2>&1 || hrc=$?
  if [ "$hrc" = 0 ] &&
     grep -qF 'owed-run: recorded nothing (no receipt registered for this leg)' "$TMP/ls-hook.out" &&
     [ -z "$(git -C "$R" ls-remote "$pub_repo" "refs/owed-runs/$head_sha")" ]; then
    report 0 'owed-run-report.sh with unset FLEET_LEG_RECEIPT_DIR does not fall back to the linux-shell pointer'
  else report 1 'owed-run-report.sh with unset FLEET_LEG_RECEIPT_DIR does not fall back to the linux-shell pointer' \
    "hook=$hrc ($(cat "$TMP/ls-hook.out"))"; fi
  # Publish via FLEET_LEG_RECEIPT_DIR, verify check and Darwin merge admit it, then manual record --print + add round-trip.
  pub_repo2=$TMP/owed-linux-pub2.git
  git init -q --bare "$pub_repo2"
  hrc=0
  (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$pub_repo2 FLEET_LEG_RECEIPT_DIR=$receipt_dir \
    "./$hook" "$leg_path" ls-req-2 "$head_sha") >"$TMP/ls-hook2.out" 2>&1 || hrc=$?
  owed "$pub_repo2" check "$head_sha" linux:member:tools/test-one.sh linux:@test/operations/runtest-sweep_harness
  git -C "$R" checkout -q base
  OCANNL_TOOL_OWED_RUN_URL=$pub_repo2 FAKE_MANIFEST=$TMP/ls-manifest FAKE_LIST=$TMP/ls-sweep-list FAKE_NAMED=$TMP/ls-sweep-named \
    run "$darwin_bin"
  git -C "$R" checkout -q side
  if [ "$hrc" = 0 ] && [ "$orc" = 0 ] && [ "$rc" = 0 ] &&
     grep -qF "writer=leg:" "$TMP/owed-out" && has 'merge-build-check: passed' &&
     has "admitted linux-shell targets '@test/operations/runtest-sweep_harness,member:tools/test-one.sh'"; then
    report 0 'owed-run-report.sh publishes via FLEET_LEG_RECEIPT_DIR and check and Darwin merge admit writer=leg'
  else report 1 'owed-run-report.sh publishes via FLEET_LEG_RECEIPT_DIR and check and Darwin merge admit writer=leg' \
    "hook=$hrc ($(cat "$TMP/ls-hook2.out")) check=$orc ($(cat "$TMP/owed-out")) merge=$rc ($(cat "$TMP/out"))"; fi
  owed "$OWED_EMPTY" record "$receipt_dir" --print
  printed_ls=$(cat "$TMP/owed-out")
  pub_repo3=$TMP/owed-linux-pub3.git
  git init -q --bare "$pub_repo3"
  owed "$pub_repo3" add "$printed_ls" && add_rc=$orc
  owed "$pub_repo3" check "$head_sha" linux:member:tools/test-one.sh linux:@test/operations/runtest-sweep_harness
  if [ "$add_rc" = 0 ] && [ "$orc" = 0 ] && grep -qF 'writer=relay)' "$TMP/owed-out"; then
    report 0 'record --print + add round-trips a linux-shell receipt with writer=relay'
  else report 1 'record --print + add round-trips a linux-shell receipt with writer=relay' \
    "add=$add_rc check=$orc line=$printed_ls out=$(cat "$TMP/owed-out")"; fi
  # Negative controls on leg-record for linux-shell receipts: wrong leg record path and non-Linux OS refused.
  pub_bad=$TMP/owed-linux-bad.git
  git init -q --bare "$pub_bad"
  hrc=0
  (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$pub_bad FLEET_LEG_RECEIPT_DIR=$receipt_dir \
    "./$hook" "$TMP/other-leg-rec" ls-req-bad "$head_sha") >"$TMP/ls-hook-bad.out" 2>&1 || hrc=$?
  if [ "$hrc" = 0 ] && grep -qF "does not match this fleet leg's run record" "$TMP/ls-hook-bad.out" &&
     [ -z "$(git -C "$R" ls-remote "$pub_bad" "refs/owed-runs/$head_sha")" ]; then
    report 0 'owed-run-report.sh refuses a linux-shell receipt with a mismatched fleet leg record'
  else report 1 'owed-run-report.sh refuses a linux-shell receipt with a mismatched fleet leg record' \
    "hook=$hrc ($(cat "$TMP/ls-hook-bad.out"))"; fi
  # --all on Darwin widens the local harness tier without bypassing the owed Linux shell leg.
  git -C "$R" checkout -q base
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --all
  if [ "$rc" = 1 ] && has 'owed-run: REFUSED' && has 'tools/linux-shell-leg.sh --harness tools/test-one.sh' &&
     [ "$(cat "$TMP/record")" = "$COMPILE" ]; then
    report 0 '--all on Darwin still refuses without the owed Linux shell record'
  else report 1 '--all on Darwin still refuses without the owed Linux shell record' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 9. On Linux, a cross-cutting merge schedules reached sweep-driver aliases locally (gh-ocannl-2541)
  #    and satisfies them without owing linux:@ALIAS (owing only runtest); Darwin still owes both.
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting FAKE_NAMED=$TMP/ls-sweep-named run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     ! has 'linux:@test/operations/runtest-sweep_harness' &&
     ! has 'linux-shell leg:' && ! has 'linux-shell standalone:' &&
     has 'harness tier: tools/sub/a.sh is named as a dependency by @test/operations/runtest-sweep_harness, which the tests tier runs'; then
    report 0 'Linux --plan-merge satisfies a cross-cutting sweep-driver alias locally and owes only runtest'
  else report 1 'Linux --plan-merge satisfies a cross-cutting sweep-driver alias locally and owes only runtest' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting \
    FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting FAKE_NAMED=$TMP/ls-sweep-named run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted runtest linux:@test/operations/runtest-sweep_harness' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --dune @test/operations/runtest-sweep_harness'; then
    report 0 'Darwin --plan-merge still owes linux:@ALIAS on the same cross-cutting sweep-driver merge'
  else report 1 'Darwin --plan-merge still owes linux:@ALIAS on the same cross-cutting sweep-driver merge' "exit $rc; $(cat "$TMP/out")"; fi

  # 10. Sweep-driver reach unavailable (disabled Dune probe) fails closed with no plan verdict.
  printf '%s\n' 'affected: tools/sub/a.sh: sweep-driver reach unavailable (dune probe did not run)' >"$TMP/ls-unavail"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_NAMED=$TMP/ls-unavail run "$darwin_bin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'sweep-driver reach for tools/sub/a.sh could not be determined'; then
    report 0 'unavailable sweep-driver reach fails closed with no plan verdict'
  else report 1 'unavailable sweep-driver reach fails closed with no plan verdict' "exit $rc; $(cat "$TMP/out")"; fi

  # 11. Base-added harness member absent from PR head collapses to linux:harnesses / --all-harnesses.
  fixture linux-shell-base-added
  printf '%s\n' tools/test-one.sh tools/test-base-new.sh >"$TMP/ls-base-manifest"
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side
  git -C "$R" checkout -q base && printf '#!/bin/sh\n:\n' >"$R/tools/test-base-new.sh" && commit_on base && merge_side
  printf '%s\ttools/test-base-new.sh\n' tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-base-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'a base-added harness member absent from the PR head collapses to linux:harnesses and --all-harnesses'
  else report 1 'a base-added harness member absent from the PR head collapses to linux:harnesses and --all-harnesses' "exit $rc; $(cat "$TMP/out")"; fi

  # 11b. Failed merged-tree HEAD:$m lookup while $head:$m is readable collapses to linux:harnesses (gh-ocannl-3015).
  fixture linux-shell-missing-head-obj
  seed_members tools/test-one.sh tools/test-two.sh
  git -C "$R" checkout -q base && git -C "$R" rm -q tools/test-one.sh && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  if git -C "$R" cat-file -e 'HEAD:tools/test-one.sh' 2>/dev/null ||
     ! git -C "$R" cat-file -e 'HEAD^2:tools/test-one.sh' 2>/dev/null; then
    harness_abandon 'linux-shell-missing-head-obj fixture did not produce unreadable HEAD:tools/test-one.sh with readable HEAD^2:tools/test-one.sh'
    return
  fi
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'a failed merged-tree HEAD member lookup with readable PR head member collapses to linux:harnesses and --all-harnesses'
  else report 1 'a failed merged-tree HEAD member lookup with readable PR head member collapses to linux:harnesses and --all-harnesses' "exit $rc; $(cat "$TMP/out")"; fi

  # 12. Base-side rename to *.sh queries sweep-driver reach for the renamed path and preserves
  #     literal-dependency evidence emitted solely by that rename query to cover the script.
  fixture linux-shell-rename
  mkdir -p "$R/arrayjit/lib" "$R/context" "$R/tensor" "$R/lib"
  for dir in arrayjit/lib context tensor lib; do
    printf '(preprocessor_deps (env_var OCANNL_LOG_LEVEL_UTILS))\n' >"$R/$dir/dune"
  done
  commit_on base && git -C "$R" branch -f side HEAD
  git -C "$R" checkout -q base && git -C "$R" mv r.txt tools/sub/renamed.sh && commit_on base
  git -C "$R" checkout -q side && last r.txt && commit_on side && merge_side
  : >"$TMP/reach"
  printf '%s\n%s\n' \
    'affected: tools/sub/renamed.sh: named as a dependency by the rule of @test/operations/runtest-sweep_harness' \
    'affected: tools/sub/renamed.sh: reached by sweep driver alias @test/operations/runtest-sweep_harness' >"$TMP/ls-ren-named"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_RENAME_NAMED=$TMP/ls-ren-named run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:@test/operations/runtest-sweep_harness' "$TMP/out"; then
    report 0 'a base-side rename to *.sh queries sweep-driver reach for the renamed path'
  else report 1 'a base-side rename to *.sh queries sweep-driver reach for the renamed path' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_RENAME_NAMED=$TMP/ls-ren-named run "$linux_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-sweep_harness" ] &&
     has 'harness tier: tools/sub/renamed.sh is named as a dependency by @test/operations/runtest-sweep_harness, which the tests tier runs' &&
     has 'harness tier: skipped -- the 1 path(s) the head side changed reach no harness beyond the aliases the tests tier runs' &&
     has 'merge-build-check: passed'; then
    report 0 'rename-only literal-dependency evidence lets the scheduled sweep alias cover the renamed script and skip harnesses'
  else report 1 'rename-only literal-dependency evidence lets the scheduled sweep alias cover the renamed script and skip harnesses' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  printf '%s\n' 'test-run: affected: the worktree lock is held' >"$TMP/ls-ren-refused"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_RENAME_NAMED=$TMP/ls-ren-refused FAKE_RENAME_RC=75 run "$linux_bin"
  if [ "$rc" = 1 ] &&
     has 'could not query sweep-driver reach for base-renamed script(s) (tools/sub/renamed.sh; exit 75)' &&
     has 'test-run: affected: the worktree lock is held'; then
    report 0 'a rename query that fails is refused and shows its own error'
  else report 1 'a rename query that fails is refused and shows its own error' "exit $rc; $(cat "$TMP/out")"; fi

  # A failed head-path sort widens the two local tiers, but the renamed path still
  # needs its separate sweep-driver Dune alias even when the ordinary test list is empty.
  local ls_head_sort_bin=$TMP/ls-head-sort-bin ls_real_sort
  ls_real_sort=$(type -P sort)
  mkdir -p "$ls_head_sort_bin"
  cat >"$ls_head_sort_bin/sort" <<SHIM
#!/bin/sh
if [ "\$*" = -u ]; then
  input=\$(cat)
  [ "\$input" != r.txt ] || exit 2
  printf '%s\n' "\$input" | "$ls_real_sort" "\$@"
  exit \$?
fi
exec "$ls_real_sort" "\$@"
SHIM
  chmod +x "$ls_head_sort_bin/sort"
  FAKE_RENAME_NAMED=$TMP/ls-ren-named run "$ls_head_sort_bin:$linux_bin"
  if [ "$rc" = 0 ] &&
     grep -qxF 'affected --files tools/sub/renamed.sh' "$TMP/record.tiers" &&
     grep -qxF 'build --root . -j 4 @test/operations/runtest-sweep_harness' "$TMP/record" &&
     grep -qxF 'shell --jobs 4' "$TMP/record" &&
     has 'harness tier: SELECTED -- could not sort the paths the head side changed' &&
     has 'traced-compile tier passed' && has 'merge-build-check: passed'; then
    report 0 'failed head-path sort retains sweep-driver reach through the base-side rename'
  else report 1 'failed head-path sort retains sweep-driver reach through the base-side rename' \
    "exit $rc; tiers=$(tiers); record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # Lose only the side diff; the ordinary reach ask still succeeds, without the rename-only alias.
  local diff_bin=$TMP/ls-diff-bin diff_args diff_from diff_to failure mode range plan_args step refusal
  mkdir -p "$diff_bin"
  cat >"$diff_bin/git" <<SHIM
#!/bin/sh
case "\$*" in
  *" diff \$FAIL_DIFF_ARGS \$FAIL_DIFF_FROM \$FAIL_DIFF_TO") exit 2 ;;
esac
exec "$GIT" "\$@"
SHIM
  cat >"$diff_bin/perl" <<SHIM
#!/bin/sh
case "\$FAIL_DIFF_ARGS \$*" in
  "helper "*merge-build-check-linux-scripts.pl*) exit 42 ;;
esac
exec "$(type -P perl)" "\$@"
SHIM
  chmod +x "$diff_bin/git" "$diff_bin/perl"
  range=$(range_of)
  diff_from=${range%..*}
  for failure in base head decoder helper; do
    diff_args='-M --name-status'
    step="could not read the paths the $failure side changed (git diff exit 2)"
    case $failure in
      base) diff_to=$(git -C "$R" rev-parse 'HEAD^1') ;;
      head) diff_to=$(git -C "$R" rev-parse 'HEAD^2') ;;
      decoder)
        # A quote on the base side forces the NUL-delimited reader for the same rename.
        git -C "$R" checkout -q -b quoted-base 'HEAD^1' &&
          printf 'q\n' >"$R/\"quoted\".txt" && commit_on quoted-base &&
          git -C "$R" merge -q --no-ff --no-edit side || {
            harness_abandon 'could not add a quoted path to the base-side rename fixture'
            return
          }
        diff_args='-z -M --name-status'
        # The helper turns git's 2 into its own 1, the status the text gives.
        step='could not decode the paths git quoted (merge-build-check-linux-scripts.pl exit 1)'
        diff_to=$(git -C "$R" rev-parse 'HEAD^1') ;;
      helper)
        # The helper itself fails, on the quoted path above: its status is not the wrappers' 1.
        diff_args=helper
        step='could not decode the paths git quoted (merge-build-check-linux-scripts.pl exit 42)' ;;
    esac
    for mode in plan build; do
      plan_args=()
      [ "$mode" != plan ] || plan_args=(--plan-merge)
      FAIL_DIFF_ARGS=$diff_args FAIL_DIFF_FROM=$diff_from FAIL_DIFF_TO=$diff_to \
        FAKE_RENAME_NAMED=$TMP/ls-ren-named run "$diff_bin:$linux_bin" ${plan_args[@]+"${plan_args[@]}"}
      if [ "$rc" = 1 ] && grep -qxF "prepush --since $range --list --or-first-tier" "$TMP/record.tiers" &&
         has 'sweep-driver reach could not be determined' &&
         ! has 'ship-pr-merge-plan:' && ! has 'merge-build-check: passed'; then
        report 0 "Linux merge $mode refuses unread sweep-driver paths ($failure)"
      else report 1 "Linux merge $mode refuses unread sweep-driver paths ($failure)" \
        "exit $rc; tiers=$(tiers); record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
      case $mode in
        plan) refusal="plan: tests tier unreadable: $step, so sweep-driver reach could not be determined" ;;
        build) refusal="tests tier FAILED ($step, so sweep-driver reach could not be determined)" ;;
      esac
      if has "$refusal" && has "traced-compile tier: SELECTED -- $step, so the traced-compile tier runs"; then
        report 0 "Linux merge $mode names the failed step and its status ($failure)"
      else report 1 "Linux merge $mode names the failed step and its status ($failure)" "$(cat "$TMP/out")"; fi
    done
    FAIL_DIFF_ARGS=$diff_args FAIL_DIFF_FROM=$diff_from FAIL_DIFF_TO=$diff_to \
      FAKE_RENAME_NAMED=$TMP/ls-ren-named run "$diff_bin:$darwin_bin" --plan-merge
    if [ "$rc" = 1 ] && grep -qxF "prepush --since $range --list --or-first-tier" "$TMP/record.tiers" &&
       has 'so non-Linux cannot verify whether a shell source changed' &&
       ! has 'ship-pr-merge-plan:'; then
      report 0 "Darwin merge plan refuses unread shell scope ($failure)"
    else report 1 "Darwin merge plan refuses unread shell scope ($failure)" \
      "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
    if has "plan: tests tier unreadable: $step, so non-Linux cannot verify whether a shell source changed"; then
      report 0 "Darwin merge plan names the failed step and its status ($failure)"
    else report 1 "Darwin merge plan names the failed step and its status ($failure)" "$(cat "$TMP/out")"; fi
    if [ "$failure" = decoder ]; then
      # The helper exits before it reads the head side, so each side fails in a run of its own.
      local side parent=1
      for side in base head; do
        FAIL_DIFF_ARGS=$diff_args FAIL_DIFF_FROM=$diff_from FAIL_DIFF_TO=$(git -C "$R" rev-parse "HEAD^$parent") \
          FAKE_RENAME_NAMED=$TMP/ls-ren-named run "$diff_bin:$linux_bin" --plan-merge
        if has "merge-build-check-linux-scripts.pl: could not read the paths the $side side changed (git diff exit 2)" &&
           has "$step"; then
          report 0 "the quoted-path helper names the $side side and git's exit status"
        else report 1 "the quoted-path helper names the $side side and git's exit status" "exit $rc; $(cat "$TMP/out")"; fi
        parent=2
      done
    fi
  done

  # Two sides with unrelated histories: git itself finds no merge base and exits 1. The
  # repository stays the one above, whose dune files the traced-compile tier reads.
  local orphan host
  orphan=$(git -C "$R" commit-tree 'HEAD^{tree}' -m orphan) &&
    git -C "$R" checkout -q --detach \
      "$(git -C "$R" commit-tree 'HEAD^{tree}' -p HEAD -p "$orphan" -m merge)" || {
      harness_abandon 'could not merge two unrelated histories'
      return
    }
  step='could not find the merge base of the two sides (git merge-base exit 1)'
  for host in linux darwin; do
    for mode in plan build; do
      plan_args=()
      [ "$mode" != plan ] || plan_args=(--plan-merge)
      run "$TMP/${host}bin:$TMP/dunebin" ${plan_args[@]+"${plan_args[@]}"}
      if [ "$rc" = 1 ] && ! grep -q '^prepush' "$TMP/record.tiers" &&
         ! has 'ship-pr-merge-plan:' && ! has 'merge-build-check: passed'; then
        report 0 "$host merge $mode refuses two sides with no merge base"
      else report 1 "$host merge $mode refuses two sides with no merge base" \
        "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
      case $mode in
        plan) refusal="plan: tests tier unreadable: $step, so what the change reaches cannot be asked" ;;
        build) refusal="tests tier FAILED ($step, so what the change reaches cannot be asked)" ;;
      esac
      if has "$refusal" && has "tests tier: UNREAD -- $step, so the tier fails" &&
         has "harness tier: SELECTED -- $step, so the whole harness tier runs"; then
        report 0 "$host merge $mode names the failed merge-base search and its status"
      else report 1 "$host merge $mode names the failed merge-base search and its status" "$(cat "$TMP/out")"; fi
    done
  done

  # 13. Quoted paths on Darwin: decoded via git diff -z so non-shell edits owe nothing, clean shell
  #     edits keep exact scoped reach, and quoted shell paths stay fail-closed yet satisfiable.
  fixture linux-shell-quoted-nonsh
  git -C "$R" checkout -q base && printf 'q\n' >"$R/\"quoted\".txt" && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
    report 0 'a base-side quoted non-shell path owes no Linux leg for a non-shell PR on Darwin'
  else report 1 'a base-side quoted non-shell path owes no Linux leg for a non-shell PR on Darwin' "exit $rc; $(cat "$TMP/out")"; fi

  fixture linux-shell-quoted-clean-sh
  seed_members tools/test-one.sh tools/test-two.sh
  git -C "$R" checkout -q base && printf 'q\n' >"$R/\"quoted\".txt" && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  q_head=$(git -C "$R" rev-parse 'HEAD^2')
  q_repo=$TMP/owed-linux-quoted.git
  git init -q --bare "$q_repo"
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh' "$TMP/out"; then
    report 0 'a base-side quoted path beside a clean shell edit keeps scoped Linux reach on Darwin'
  else report 1 'a base-side quoted path beside a clean shell edit keeps scoped Linux reach on Darwin' "exit $rc; $(cat "$TMP/out")"; fi
  plant "$q_repo" "$q_head" "$q_head^{tree}" "$q_head" "owed-run record

owed-run: v2 linux-shell head=$q_head writer=record exit=0 clean=yes os=Linux source=rog:/r/q1 targets=member:tools/test-one.sh"
  OCANNL_TOOL_OWED_RUN_URL=$q_repo FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: admitted linux:member:tools/test-one.sh' "$TMP/out"; then
    report 0 'a matching Linux record admits a clean shell edit beside a base-side quoted path'
  else report 1 'a matching Linux record admits a clean shell edit beside a base-side quoted path' "exit $rc; $(cat "$TMP/out")"; fi

  fixture linux-shell-quoted-sh
  git -C "$R" checkout -q side && printf '#!/bin/sh\n:\n' >"$R/\"quoted\".sh" && commit_on side && merge_side
  qs_head=$(git -C "$R" rev-parse 'HEAD^2')
  qs_repo=$TMP/owed-linux-quoted-sh.git
  git init -q --bare "$qs_repo"
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'a head-side quoted *.sh path owes linux:harnesses on Darwin (fail-closed and satisfiable)'
  else report 1 'a head-side quoted *.sh path owes linux:harnesses on Darwin (fail-closed and satisfiable)' "exit $rc; $(cat "$TMP/out")"; fi
  plant "$qs_repo" "$qs_head" "$qs_head^{tree}" "$qs_head" "owed-run record

owed-run: v2 linux-shell head=$qs_head writer=record exit=0 clean=yes os=Linux source=rog:/r/q2 targets=harnesses"
  OCANNL_TOOL_OWED_RUN_URL=$qs_repo FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: admitted linux:harnesses' "$TMP/out"; then
    report 0 'a Linux --all-harnesses record admits a head-side quoted *.sh path on Darwin'
  else report 1 'a Linux --all-harnesses record admits a head-side quoted *.sh path on Darwin' "exit $rc; $(cat "$TMP/out")"; fi

  # 14. Widened SHELL_GLOBS (gh-ocannl-2971): tools/*.pl and tools/*.py reached by the harness
  #     census or a sweep-driver rule owe the Linux shell leg on Darwin, including base-side
  #     renames and quoted-path fallbacks; unreached tools/*.pl|*.py and outside-tools .pl/.py
  #     owe nothing new. Mutating SHELL_GLOBS back to ('*.sh') drops the Linux need.
  local ext ext_path ext_named ext_list ext_ren_named mut_bak
  for ext in pl py; do
    ext_path="tools/sub/helper.$ext"
    fixture "linux-shell-tools-$ext"
    mkdir -p "$R/tools/sub"
    printf '1\n2\n3\n4\n5\n6\n' >"$R/$ext_path"
    seed_members tools/test-one.sh tools/test-two.sh
    first x.ml && commit_on base
    git -C "$R" checkout -q side && last "$ext_path" && commit_on side && merge_side
    printf '%s\ttools/test-one.sh\n' "$ext_path" >"$TMP/reach"
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
    if [ "$rc" = 0 ] &&
       has "harness tier: a script changed on the head side -- $ext_path matches tools/*.$ext" &&
       has '-- tools/linux-shell-leg.sh --harness tools/test-one.sh' &&
       grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh' "$TMP/out"; then
      report 0 "Darwin --plan-merge owes linux:member:tools/test-one.sh for a census-reached tools/*.$ext edit"
    else report 1 "Darwin --plan-merge owes linux:member:tools/test-one.sh for a census-reached tools/*.$ext edit" "exit $rc; $(cat "$TMP/out")"; fi
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$linux_bin" --plan-merge
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
      report 0 "Linux --plan-merge owes nothing new for a census-reached tools/*.$ext edit"
    else report 1 "Linux --plan-merge owes nothing new for a census-reached tools/*.$ext edit" "exit $rc; $(cat "$TMP/out")"; fi
    # Negative control: narrowing SHELL_GLOBS back to ('*.sh') drops the Linux need.
    mut_bak="$TMP/mbc-before-$ext.sh"
    cp "$R/tools/merge-build-check.sh" "$mut_bak"
    sed "s/^SHELL_GLOBS=.*/SHELL_GLOBS=('*.sh')/" "$mut_bak" >"$R/tools/merge-build-check.sh"
    if cmp -s "$mut_bak" "$R/tools/merge-build-check.sh"; then
      report 1 "negative control: mutating SHELL_GLOBS back to *.sh for tools/*.$ext" 'mutation matched nothing'
    else
      OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
      if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
         ! has 'linux-shell leg:' && ! has 'linux-shell standalone:'; then
        report 0 "negative control: mutating SHELL_GLOBS back to *.sh owes nothing for census-reached tools/*.$ext"
      else report 1 "negative control: mutating SHELL_GLOBS back to *.sh owes nothing for census-reached tools/*.$ext" "exit $rc; $(cat "$TMP/out")"; fi
    fi
    cp "$mut_bak" "$R/tools/merge-build-check.sh"

    # Unreached non-sweep tools/*.pl / tools/*.py owes nothing new on Darwin.
    : >"$TMP/reach"
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
       ! has 'linux-shell leg:' && ! has 'linux-shell standalone:'; then
      report 0 "an unreached non-sweep tools/*.$ext owes no Linux leg on Darwin"
    else report 1 "an unreached non-sweep tools/*.$ext owes no Linux leg on Darwin" "exit $rc; $(cat "$TMP/out")"; fi

    # Sweep-driver-reached tools/*.pl / tools/*.py owes linux:@ALIAS on Darwin, satisfied on Linux.
    ext_named="$TMP/ls-sweep-$ext-named"
    ext_list="$TMP/ls-sweep-$ext-list"
    printf '%s\n%s\n' \
      "affected: $ext_path: named as a dependency by the rule of @test/operations/runtest-sweep_harness" \
      "affected: $ext_path: reached by sweep driver alias @test/operations/runtest-sweep_harness" >"$ext_named"
    printf '%s\n' '@test/operations/runtest-sweep_harness' >"$ext_list"
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$ext_list FAKE_NAMED=$ext_named run "$darwin_bin" --plan-merge
    if [ "$rc" = 0 ] &&
       has '-- tools/linux-shell-leg.sh --dune @test/operations/runtest-sweep_harness' &&
       grep -qxF 'ship-pr-merge-plan: unadmitted linux:@test/operations/runtest-sweep_harness' "$TMP/out"; then
      report 0 "Darwin --plan-merge owes linux:@test/operations/runtest-sweep_harness for a sweep-driver-reached tools/*.$ext"
    else report 1 "Darwin --plan-merge owes linux:@test/operations/runtest-sweep_harness for a sweep-driver-reached tools/*.$ext" "exit $rc; $(cat "$TMP/out")"; fi
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$ext_list FAKE_NAMED=$ext_named run "$linux_bin" --plan-merge
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
       has "harness tier: $ext_path is named as a dependency by @test/operations/runtest-sweep_harness, which the tests tier runs"; then
      report 0 "Linux --plan-merge satisfies sweep-driver-reached tools/*.$ext locally and covers harnesses"
    else report 1 "Linux --plan-merge satisfies sweep-driver-reached tools/*.$ext locally and covers harnesses" "exit $rc; $(cat "$TMP/out")"; fi
    sed "s/^SHELL_GLOBS=.*/SHELL_GLOBS=('*.sh')/" "$mut_bak" >"$R/tools/merge-build-check.sh"
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$ext_list FAKE_NAMED=$ext_named run "$darwin_bin" --plan-merge
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
       ! has 'linux-shell leg:' && ! has 'linux-shell standalone:'; then
      report 0 "negative control: mutating SHELL_GLOBS back to *.sh owes nothing for sweep-driver-reached tools/*.$ext"
    else report 1 "negative control: mutating SHELL_GLOBS back to *.sh owes nothing for sweep-driver-reached tools/*.$ext" "exit $rc; $(cat "$TMP/out")"; fi
    cp "$mut_bak" "$R/tools/merge-build-check.sh"

    # Base-side rename to tools/*.pl / tools/*.py queries both census and sweep-driver reach.
    fixture "linux-shell-rename-$ext"
    seed_members tools/test-one.sh tools/test-two.sh
    git -C "$R" checkout -q base && git -C "$R" mv r.txt "tools/sub/renamed.$ext" && commit_on base
    git -C "$R" checkout -q side && last r.txt && commit_on side && merge_side
    printf '%s\ttools/test-one.sh\n' "tools/sub/renamed.$ext" >"$TMP/reach"
    ext_ren_named="$TMP/ls-ren-$ext-named"
    printf '%s\n%s\n' \
      "affected: tools/sub/renamed.$ext: named as a dependency by the rule of @test/operations/runtest-sweep_harness" \
      "affected: tools/sub/renamed.$ext: reached by sweep driver alias @test/operations/runtest-sweep_harness" >"$ext_ren_named"
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest FAKE_RENAME_NAMED=$ext_ren_named run "$darwin_bin" --plan-merge
    if [ "$rc" = 0 ] &&
       grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh linux:@test/operations/runtest-sweep_harness' "$TMP/out"; then
      report 0 "a base-side rename to tools/*.$ext owes both census and sweep-driver Linux targets on Darwin"
    else report 1 "a base-side rename to tools/*.$ext owes both census and sweep-driver Linux targets on Darwin" "exit $rc; $(cat "$TMP/out")"; fi

    # .pl / .py outside tools/ is deliberately out of scope and owes no Linux leg even if a harness reads it.
    fixture "linux-shell-outside-$ext"
    mkdir -p "$R/other"
    printf '1\n2\n3\n4\n5\n6\n' >"$R/other/outside.$ext"
    commit_on base && git -C "$R" branch -f side HEAD
    first x.ml && commit_on base
    git -C "$R" checkout -q side && last "other/outside.$ext" && commit_on side && merge_side
    printf '%s\ttools/test-one.sh\n' "other/outside.$ext" >"$TMP/reach"
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
       ! has 'linux-shell leg:' && ! has 'linux-shell standalone:'; then
      report 0 "an outside-tools *.$ext reaching a harness owes no Linux leg on Darwin"
    else report 1 "an outside-tools *.$ext reaching a harness owes no Linux leg on Darwin" "exit $rc; $(cat "$TMP/out")"; fi
  done

  # Quoted-path NUL fallback (merge-build-check-linux-scripts.pl) honors widened SHELL_GLOBS.
  fixture linux-shell-quoted-clean-pl
  mkdir -p "$R/tools/sub"
  printf '1\n2\n3\n4\n5\n6\n' >"$R/tools/sub/helper.pl"
  seed_members tools/test-one.sh tools/test-two.sh
  git -C "$R" checkout -q base && printf 'q\n' >"$R/\"quoted\".txt" && commit_on base
  git -C "$R" checkout -q side && last tools/sub/helper.pl && commit_on side && merge_side
  printf '%s\ttools/test-one.sh\n' tools/sub/helper.pl >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh' "$TMP/out"; then
    report 0 'a base-side quoted path beside a clean tools/*.pl edit keeps scoped Linux reach on Darwin'
  else report 1 'a base-side quoted path beside a clean tools/*.pl edit keeps scoped Linux reach on Darwin' "exit $rc; $(cat "$TMP/out")"; fi
  mut_bak=$TMP/mbc-before-qpl.sh
  cp "$R/tools/merge-build-check.sh" "$mut_bak"
  sed "s/^SHELL_GLOBS=.*/SHELL_GLOBS=('*.sh')/" "$mut_bak" >"$R/tools/merge-build-check.sh"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
    report 0 'negative control: mutating SHELL_GLOBS back to *.sh drops quoted-fallback reach for tools/*.pl'
  else report 1 'negative control: mutating SHELL_GLOBS back to *.sh drops quoted-fallback reach for tools/*.pl' "exit $rc; $(cat "$TMP/out")"; fi
  cp "$mut_bak" "$R/tools/merge-build-check.sh"

  fixture linux-shell-quoted-pl
  git -C "$R" checkout -q side && mkdir -p "$R/tools/sub" && printf '1;\n' >"$R/tools/sub/\"quoted\".pl" && commit_on side && merge_side
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$TMP/ls-manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'a head-side quoted tools/*.pl path owes linux:harnesses on Darwin (fail-closed and satisfiable)'
  else report 1 'a head-side quoted tools/*.pl path owes linux:harnesses on Darwin (fail-closed and satisfiable)' "exit $rc; $(cat "$TMP/out")"; fi
  : >"$TMP/reach"
}
harness_leg_run 'scoped owed Linux shell leg on non-Linux hosts, Linux self-satisfaction and leg publication #linux-shell' linux_shell_leg

# Whole-manifest harness outlet (gh-ocannl-2587): when a change reaches every member of
# tools/test-harnesses.sh --list, the merge build owes `linux:harnesses` on BOTH Linux and
# non-Linux hosts and skips running the full harness tier in-build once admitted, while scoped
# subsets and `--all` keep running in-build.
full_harness_owed_leg() {
  local linux_bin=$TMP/linuxbin:$TMP/dunebin darwin_bin=$TMP/darwinbin:$TMP/dunebin
  local fh_manifest fh_head fh_tree fh_repo fh_ns_head fh_ns_repo fh_mix_head fh_mix_repo
  local fh_cache fh_fw fh_stmt fh_tier fh_list fh_named fh_mut_bak
  seed_fh_members() {
    local m
    for m do printf '#!/bin/sh\n:\n' >"$R/$m"; done
    commit_on base && git -C "$R" branch -f side HEAD
  }
  fh_manifest=$TMP/fh-manifest
  printf '%s\n' tools/test-one.sh tools/test-two.sh >"$fh_manifest"
  fh_list=$TMP/fh-list
  printf '%s\n' '@test/operations/runtest-x' >"$fh_list"

  # 1. Script edit reaching every manifest member (e.g. scripts/harness-support.sh shape).
  fixture full-harness-owed
  seed_fh_members tools/test-one.sh tools/test-two.sh
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  fh_head=$(git -C "$R" rev-parse 'HEAD^2')
  fh_tree=$(merged_tree)
  fh_repo=$TMP/owed-full-harness.git
  git init -q --bare "$fh_repo"
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"

  # 1a. Bare --plan prints the OWED status and the satisfying linux-shell-leg command.
  FAKE_MANIFEST=$fh_manifest run "$linux_bin" --plan
  if [ "$rc" = 0 ] &&
     has 'harness tier: OWED (linux:harnesses) -- the 1 path(s) the head side changed reach every member of the harness manifest, so it does not run here' &&
     has "linux-shell leg: fleet-worker.sh execution leg --request <id> --rev $fh_head --checkout <linux-clone> --worktree <linux-worktree> --cpu --wait-window -- tools/linux-shell-leg.sh --all-harnesses" &&
     standalone_matches_fleet "$fh_head"; then
    report 0 'bare --plan on a whole-manifest change names linux:harnesses in both command forms'
  else report 1 'bare --plan on a whole-manifest change names linux:harnesses in both command forms' "exit $rc; $(cat "$TMP/out")"; fi

  # The manifest comparison can succeed. Fail the coverage sort only after Git
  # confirms the base did not change the manifest.
  local fh_sort_bin=$TMP/fh-sort-bin fh_real_sort
  fh_real_sort=$(type -P sort)
  mkdir -p "$fh_sort_bin"
  cat >"$fh_sort_bin/git" <<SHIM
#!/bin/sh
"$GIT" "\$@" || exit \$?
case "\$*" in
  *' diff --quiet '*' -- tools/test-harnesses.sh') : >"\$FAKE_FAIL_COVERAGE_SORT" ;;
esac
SHIM
  cat >"$fh_sort_bin/sort" <<SHIM
#!/bin/sh
if [ -f "\$FAKE_FAIL_COVERAGE_SORT" ] && [ "\$*" = -u ]; then
  cat >/dev/null
  exit 2
fi
exec "$fh_real_sort" "\$@"
SHIM
  chmod +x "$fh_sort_bin/git" "$fh_sort_bin/sort"
  FAKE_FAIL_COVERAGE_SORT=$TMP/fh-fail-coverage-sort FAKE_MANIFEST=$fh_manifest run "$fh_sort_bin:$linux_bin" --plan
  if [ "$rc" = 0 ] && [ -f "$TMP/fh-fail-coverage-sort" ] &&
     has 'head manifest coverage could not be confirmed, so the full harness tier runs here' &&
     ! has 'harness tier: OWED'; then
    report 0 'failed manifest coverage sort keeps the merged-tree harness tier in-build'
  else report 1 'failed manifest coverage sort keeps the merged-tree harness tier in-build' "exit $rc; $(cat "$TMP/out")"; fi

  # 1b. Linux --plan-merge and merge build refuse without a linux:harnesses record.
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has 'owed-run needs: linux:harnesses (record does not admit; owed-run.sh exit 1)' &&
     has '-- tools/linux-shell-leg.sh --all-harnesses' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out"; then
    report 0 'Linux --plan-merge owes linux:harnesses when every manifest member is reached'
  else report 1 'Linux --plan-merge owes linux:harnesses when every manifest member is reached' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$linux_bin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'harness tier: OWED -- the change reaches every member of the harness manifest, so the full harness tier does not run in this build' &&
     has '-- tools/linux-shell-leg.sh --all-harnesses' &&
     has "no owed-run record for ${fh_head:0:8} admits the merged tree $fh_tree"; then
    report 0 'Linux merge build refuses a whole-manifest change without a linux:harnesses record'
  else report 1 'Linux merge build refuses a whole-manifest change without a linux:harnesses record' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 1c. A cc runtest record does NOT admit linux:harnesses on Linux.
  plant "$fh_repo" "$fh_head" "$fh_head^{tree}" "$fh_head" "owed-run record

$(run_line "$fh_head" 'build @runtest @train -j 4')"
  OCANNL_TOOL_OWED_RUN_URL=$fh_repo FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && has 'covers no run of: linux:harnesses' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out"; then
    report 0 'a cc runtest record never admits an owed whole-manifest linux:harnesses need'
  else report 1 'a cc runtest record never admits an owed whole-manifest linux:harnesses need' "exit $rc; $(cat "$TMP/out")"; fi

  # 1d. With a valid linux-shell targets=harnesses record, Linux and Darwin both admit and skip
  #     running test-harnesses.sh in-build (while still running the tests tier).
  plant "$fh_repo" "$fh_head" "$fh_head^{tree}" "$fh_head" "owed-run record

owed-run: v2 linux-shell head=$fh_head writer=leg:tuf-amd-linux exit=0 clean=yes os=Linux source=tuf-amd-linux:/r/fh1 targets=harnesses"
  OCANNL_TOOL_OWED_RUN_URL=$fh_repo FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: admitted linux:harnesses' "$TMP/out"; then
    report 0 'Linux --plan-merge admits a whole-manifest change with a linux-shell harnesses record'
  else report 1 'Linux --plan-merge admits a whole-manifest change with a linux-shell harnesses record' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$fh_repo FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$linux_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-x" ] &&
     ! grep -q '^shell ' "$TMP/record"; then
    report 0 'Linux merge build admits linux:harnesses and skips running the full harness tier in-build'
  else report 1 'Linux merge build admits linux:harnesses and skips running the full harness tier in-build' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 1e. Darwin deduplicates linux:harnesses / --all-harnesses and also skips the in-build full harness run.
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     [ "$(grep -c '^merge-build-check: linux-shell leg: .* --all-harnesses' "$TMP/out")" = 1 ] &&
     standalone_matches_fleet "$fh_head" &&
     ! grep -qF -- '--all-harnesses --all-harnesses' "$TMP/out"; then
    report 0 'Darwin --plan-merge emits one linux:harnesses need and one --all-harnesses flag per command'
  else report 1 'Darwin --plan-merge emits one linux:harnesses need and one --all-harnesses flag per command' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$fh_repo FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$darwin_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-x" ] &&
     ! grep -q '^shell ' "$TMP/record"; then
    report 0 'Darwin merge build admits linux:harnesses and skips running the full harness tier in-build'
  else report 1 'Darwin merge build admits linux:harnesses and skips running the full harness tier in-build' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 2. Scoped (--affected) change (1 of 2 manifest members) keeps running in-build as today on both OSes.
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
     has 'harness tier: SELECTED -- scoped to what the 1 path(s) the head side changed reach:'; then
    report 0 'Linux --plan-merge owes nothing for a scoped harness subset (1 of 2 members)'
  else report 1 'Linux --plan-merge owes nothing for a scoped harness subset (1 of 2 members)' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest run "$linux_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' &&
     [ "$(cat "$TMP/record")" = "$COMPILE
shell --jobs 4 --affected --files tools/sub/a.sh" ]; then
    report 0 'Linux merge build runs a scoped harness subset in-build as today'
  else report 1 'Linux merge build runs a scoped harness subset in-build as today' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$fh_repo FAKE_MANIFEST=$fh_manifest run "$darwin_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' &&
     [ "$(cat "$TMP/record")" = "$COMPILE
shell --jobs 4 --affected --files tools/sub/a.sh" ]; then
    report 0 'Darwin merge build runs an admitted scoped harness subset in-build as today'
  else report 1 'Darwin merge build runs an admitted scoped harness subset in-build as today' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 3. Non-script whole-manifest change owes linux:harnesses on both Linux and Darwin.
  fixture full-harness-nonscript
  seed_fh_members tools/test-one.sh tools/test-two.sh
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  fh_ns_head=$(git -C "$R" rev-parse 'HEAD^2')
  fh_ns_repo=$TMP/owed-full-harness-ns.git
  git init -q --bare "$fh_ns_repo"
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' x.ml x.ml >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'a non-script whole-manifest change owes linux:harnesses on Darwin'
  else report 1 'a non-script whole-manifest change owes linux:harnesses on Darwin' "exit $rc; $(cat "$TMP/out")"; fi
  plant "$fh_ns_repo" "$fh_ns_head" "$fh_ns_head^{tree}" "$fh_ns_head" "owed-run record

owed-run: v2 linux-shell head=$fh_ns_head writer=record exit=0 clean=yes os=Linux source=tuf:/r/ns1 targets=harnesses"
  OCANNL_TOOL_OWED_RUN_URL=$fh_ns_repo FAKE_MANIFEST=$fh_manifest run "$linux_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' && ! grep -q '^shell ' "$TMP/record"; then
    report 0 'a non-script whole-manifest change is admitted by linux:harnesses and skips in-build harnesses'
  else report 1 'a non-script whole-manifest change is admitted by linux:harnesses and skips in-build harnesses' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 4. Mixed Darwin union: script reaches 1 member + sweep-driver alias, non-script reaches the
  #    other member -> upgrades linux:member:* / --harness to single linux:harnesses / --all-harnesses
  #    while preserving --dune without combining --all-harnesses and --harness.
  fixture full-harness-mixed-union
  seed_fh_members tools/test-one.sh tools/test-two.sh
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && last x.ml && commit_on side && merge_side
  fh_mix_head=$(git -C "$R" rev-parse 'HEAD^2')
  fh_mix_repo=$TMP/owed-full-harness-mix.git
  git init -q --bare "$fh_mix_repo"
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh x.ml >"$TMP/reach"
  fh_named=$TMP/fh-mix-named
  printf '%s\n%s\n' \
    'affected: tools/sub/a.sh: named as a dependency by the rule of @test/operations/runtest-sweep_harness' \
    'affected: tools/sub/a.sh: reached by sweep driver alias @test/operations/runtest-sweep_harness' >"$fh_named"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest FAKE_NAMED=$fh_named run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses linux:@test/operations/runtest-sweep_harness' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses --dune @test/operations/runtest-sweep_harness' &&
     standalone_matches_fleet "$fh_mix_head" &&
     ! has '--harness'; then
    report 0 'Darwin mixed union upgrades linux:member:* to linux:harnesses and preserves --dune without --harness'
  else report 1 'Darwin mixed union upgrades linux:member:* to linux:harnesses and preserves --dune without --harness' "exit $rc; $(cat "$TMP/out")"; fi

  # 5. Live cc integration loop on a CROSS-CUTTING whole-manifest merge admits runtest while still
  #    requiring linux:harnesses through tools/owed-run.sh check.
  R=$TMP/full-harness-owed
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  fh_tier=$TMP/fh-tier
  printf '%s\n' '@test/operations/runtest-first' >"$fh_tier"
  fh_fw=$TMP/fh-loop-fw
  fh_stmt=$TMP/fh-loop-stmt
  cat >"$fh_stmt" <<'STMT'
commit=1111111111111111111111111111111111111111
repository=lukstafi/ocannl-staging
branch=master
backend=cc
wave=wave-20261221-ocannl
loop=cc
cmd=env OCANNL_BACKEND=cc tools/test-run.sh run --test-cap 0 build @runtest @train
written=2026-12-21T20:00:00Z
valid-until=2026-12-22T00:00:00Z
judged-sha=2222222222222222222222222222222222222222
judged-verdict=pass
judged-at=2026-12-21T19:50:00Z
judged-record=/runs/j1
judged-box=macbook-pro
STMT
  cat >"$fh_fw" <<FAKEFW
#!/bin/sh
cat "$fh_stmt"
FAKEFW
  chmod +x "$fh_fw"
  OCANNL_TOOL_FLEET_WORKER=$fh_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$fh_tier \
    run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has 'integration loop: live statement admits runtest' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out"; then
    report 0 'live cc loop admits runtest on a CROSS-CUTTING whole-manifest merge but still requires linux:harnesses'
  else report 1 'live cc loop admits runtest on a CROSS-CUTTING whole-manifest merge but still requires linux:harnesses' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_FLEET_WORKER=$fh_fw OCANNL_TOOL_LOOP_REPO=lukstafi/ocannl-staging \
    SHIP_PR_MERGE_BASE_REF=master SHIP_PR_MERGE_REFRESH=0 \
    OCANNL_TOOL_OWED_RUN_URL=$fh_repo FAKE_MANIFEST=$fh_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$fh_tier \
    run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     grep -qE '^ship-pr-merge-plan: admitted runtest linux:harnesses \(loop=cc ' "$TMP/out"; then
    report 0 'live cc loop plus linux:harnesses record admits a CROSS-CUTTING whole-manifest merge'
  else report 1 'live cc loop plus linux:harnesses record admits a CROSS-CUTTING whole-manifest merge' "exit $rc; $(cat "$TMP/out")"; fi

  # 6. Reach cache parity and --all isolation: caching a non-`--all` whole-manifest plan preserves
  #    linux:harnesses on cache hit while `--all` on Linux still runs the local full harness tier
  #    without owing linux:harnesses.
  fh_cache=$TMP/fh-reach-cache
  rm -rf "$fh_cache"
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$fh_cache OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_MANIFEST=$fh_manifest run "$linux_bin" --plan-merge
  fh_c1_rc=$rc
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$fh_cache OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_MANIFEST=$fh_manifest run "$linux_bin" --plan-merge
  if [ "$fh_c1_rc" = 0 ] && [ "$rc" = 0 ] && has 'tests plan: reused cached reach' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out" &&
     has '-- tools/linux-shell-leg.sh --all-harnesses'; then
    report 0 'reach-cache hit preserves owed linux:harnesses and --all-harnesses command on Linux'
  else report 1 'reach-cache hit preserves owed linux:harnesses and --all-harnesses command on Linux' "c1=$fh_c1_rc rc=$rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$fh_cache OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
    FAKE_MANIFEST=$fh_manifest run "$linux_bin" --all
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' &&
     [ "$(cat "$TMP/record")" = "$COMPILE
shell --jobs 4" ]; then
    report 0 '--all on Linux after a cached whole-manifest plan still runs the full harness tier locally'
  else report 1 '--all on Linux after a cached whole-manifest plan still runs the full harness tier locally' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 7. Unreached unmarked script alongside a whole-manifest script stays PENDING for cover_tier
  #    (local review P1, checkpoint #3): bare --plan keeps PENDING while naming the conditional
  #    linux:harnesses need and command; uncovered keeps the local whole-tier fallback; covered
  #    defers to linux:harnesses.
  local fh_unr_head fh_unr_repo fh_unr_named fh_ba_head fh_ba_manifest fh_ba_repo fh_miss_head fh_miss_repo
  fixture full-harness-unreached
  printf '1\n2\n3\n4\n5\n6\n' >"$R/tools/sub/unreached.sh"
  seed_fh_members tools/test-one.sh tools/test-two.sh
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && last tools/sub/unreached.sh && commit_on side && merge_side
  fh_unr_head=$(git -C "$R" rev-parse 'HEAD^2')
  fh_unr_repo=$TMP/owed-full-harness-unr.git
  git init -q --bare "$fh_unr_repo"
  plant "$fh_unr_repo" "$fh_unr_head" "$fh_unr_head^{tree}" "$fh_unr_head" "owed-run record

owed-run: v2 linux-shell head=$fh_unr_head writer=record exit=0 clean=yes os=Linux source=tuf:/r/unr1 targets=harnesses"
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  FAKE_MANIFEST=$fh_manifest run "$linux_bin" --plan
  if [ "$rc" = 0 ] &&
     has 'harness tier: PENDING -- no harness reaches tools/sub/unreached.sh: whole unless an alias the tests tier runs names each as a dependency, in which case the full harness tier is OWED (linux:harnesses) instead of running here' &&
     has "linux-shell leg: fleet-worker.sh execution leg --request <id> --rev $fh_unr_head --checkout <linux-clone> --worktree <linux-worktree> --cpu --wait-window -- tools/linux-shell-leg.sh --all-harnesses" &&
     standalone_matches_fleet "$fh_unr_head"; then
    report 0 'bare --plan on a pending whole-manifest change preserves PENDING and prints conditional linux:harnesses and command'
  else report 1 'bare --plan on a pending whole-manifest change preserves PENDING and prints conditional linux:harnesses and command' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$fh_unr_repo FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list run "$linux_bin"
  if [ "$rc" = 0 ] &&
     has 'harness tier: SELECTED -- whole -- no harness reaches tools/sub/unreached.sh' &&
     grep -qxF 'shell --jobs 4' "$TMP/record"; then
    report 0 'an uncovered unreached script alongside a whole-manifest script keeps the local whole-tier fallback'
  else report 1 'an uncovered unreached script alongside a whole-manifest script keeps the local whole-tier fallback' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  fh_unr_named=$TMP/fh-unr-named
  printf '%s\n' 'affected: tools/sub/unreached.sh: named as a dependency by the rule of @test/operations/runtest-x' >"$fh_unr_named"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list FAKE_NAMED=$fh_unr_named run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has 'harness tier: tools/sub/unreached.sh is named as a dependency by @test/operations/runtest-x, which the tests tier runs' &&
     has 'harness tier: OWED (linux:harnesses)' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out"; then
    report 0 'covering an unreached script alongside a whole-manifest script settles PENDING into owed linux:harnesses'
  else report 1 'covering an unreached script alongside a whole-manifest script settles PENDING into owed linux:harnesses' "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$fh_unr_repo FAKE_MANIFEST=$fh_manifest FAKE_LIST=$fh_list FAKE_NAMED=$fh_unr_named run "$linux_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' && ! grep -q '^shell ' "$TMP/record"; then
    report 0 'covered unreached script plus admitted linux:harnesses skips the in-build full harness run'
  else report 1 'covered unreached script plus admitted linux:harnesses skips the in-build full harness run' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 8. Base-added harness member absent from $head, base edit to tools/test-harnesses.sh, or a
  #    failed merged-tree Git lookup for a listed manifest member each keep the merged-tree
  #    harness tier in-build rather than deferring to a $head receipt (local review P2, checkpoint #2).
  fixture full-harness-base-added
  seed_fh_members tools/test-one.sh
  fh_ba_manifest=$TMP/fh-ba-manifest
  printf '%s\n' tools/test-one.sh tools/test-base-new.sh >"$fh_ba_manifest"
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side
  git -C "$R" checkout -q base && printf '#!/bin/sh\n:\n' >"$R/tools/test-base-new.sh" && commit_on base && merge_side
  fh_ba_head=$(git -C "$R" rev-parse 'HEAD^2')
  fh_ba_repo=$TMP/owed-full-harness-ba.git
  git init -q --bare "$fh_ba_repo"
  plant "$fh_ba_repo" "$fh_ba_head" "$fh_ba_head^{tree}" "$fh_ba_head" "owed-run record

owed-run: v2 linux-shell head=$fh_ba_head writer=record exit=0 clean=yes os=Linux source=tuf:/r/ba1 targets=harnesses"
  printf '%s\ttools/test-one.sh\n%s\ttools/test-base-new.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$fh_ba_repo FAKE_MANIFEST=$fh_ba_manifest run "$linux_bin"
  if [ "$rc" = 0 ] && has 'head manifest coverage could not be confirmed, so the full harness tier runs here' &&
     grep -qxF 'shell --jobs 4 --affected --files tools/sub/a.sh' "$TMP/record"; then
    report 0 'a base-added harness member absent from head keeps the merged-tree harness tier in-build'
  else report 1 'a base-added harness member absent from head keeps the merged-tree harness tier in-build' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  fixture full-harness-base-edited-manifest
  seed_fh_members tools/test-one.sh tools/test-two.sh
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side
  git -C "$R" checkout -q base && printf '\n# base changed manifest\n' >>"$R/tools/test-harnesses.sh" && commit_on base && merge_side
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest run "$linux_bin"
  if [ "$rc" = 0 ] && has 'head manifest coverage could not be confirmed, so the full harness tier runs here' &&
     grep -qxF 'shell --jobs 4 --affected --files tools/sub/a.sh' "$TMP/record"; then
    report 0 'a base-side edit to tools/test-harnesses.sh keeps the merged-tree harness tier in-build'
  else report 1 'a base-side edit to tools/test-harnesses.sh keeps the merged-tree harness tier in-build' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # Control for failed merged-tree Git lookup: tools/test-two.sh is listed by the census and
  # manifest but absent from Git in HEAD (so `git cat-file -e HEAD:tools/test-two.sh` fails).
  fixture full-harness-missing-head-obj
  seed_fh_members tools/test-one.sh
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  fh_miss_head=$(git -C "$R" rev-parse 'HEAD^2')
  fh_miss_repo=$TMP/owed-full-harness-miss.git
  git init -q --bare "$fh_miss_repo"
  plant "$fh_miss_repo" "$fh_miss_head" "$fh_miss_head^{tree}" "$fh_miss_head" "owed-run record

owed-run: v2 linux-shell head=$fh_miss_head writer=record exit=0 clean=yes os=Linux source=tuf:/r/m1 targets=harnesses"
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$fh_miss_repo FAKE_MANIFEST=$fh_manifest run "$linux_bin"
  if [ "$rc" = 0 ] && has 'head manifest coverage could not be confirmed, so the full harness tier runs here' &&
     grep -qxF 'shell --jobs 4 --affected --files tools/sub/a.sh' "$TMP/record"; then
    report 0 'a failed merged-tree Git lookup for a manifest member fails closed and runs harnesses in-build'
  else report 1 'a failed merged-tree Git lookup for a manifest member fails closed and runs harnesses in-build' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 9. Negative control: removing the whole-manifest outlet causes Linux to owe nothing and run
  #    every manifest member in-build.
  R=$TMP/full-harness-owed
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  fh_mut_bak=$TMP/mbc-before-fh-mut.sh
  cp "$R/tools/merge-build-check.sh" "$fh_mut_bak"
  sed 's/^reaches_whole_manifest() {/reaches_whole_manifest() { return 1;/' "$fh_mut_bak" >"$R/tools/merge-build-check.sh"
  if cmp -s "$fh_mut_bak" "$R/tools/merge-build-check.sh"; then
    report 1 'negative control: removing reaches_whole_manifest' 'mutation matched nothing'
  else
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest run "$linux_bin" --plan-merge
    fh_nc_plan_rc=$rc fh_nc_plan_out=$(cat "$TMP/out")
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$fh_manifest run "$linux_bin"
    if [ "$fh_nc_plan_rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' <<<"$fh_nc_plan_out" &&
       [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
shell --jobs 4 --affected --files tools/sub/a.sh" ]; then
      report 0 'negative control: removing the whole-manifest outlet runs every member in-build on Linux'
    else report 1 'negative control: removing the whole-manifest outlet runs every member in-build on Linux' \
      "plan=$fh_nc_plan_rc($fh_nc_plan_out) run=$rc record=$(cat "$TMP/record") out=$(cat "$TMP/out")"; fi
  fi
  cp "$fh_mut_bak" "$R/tools/merge-build-check.sh"
  : >"$TMP/reach"
}
harness_leg_run 'whole-manifest harness tier owes linux:harnesses instead of running in-build #full-harness-owed' full_harness_owed_leg

# Cross-cutting / owed sweep-driver scoping (gh-ocannl-2541): reproduces PR #2438's shape
# (cross-cutting candidate with wide first tier touching a sweep-driver-only script and a
# directly-reached census script), plus sweep-only, first-tier deduplication, TESTS_MAX priority
# and overflow refusal, planted under-reach negative controls, base-alone parity/divergence, and
# reach-cache parity. Uses fixture-private paths so this harness never widens its own census reach.
cross_sweep_leg() {
  local linux_bin=$TMP/linuxbin:$TMP/dunebin darwin_bin=$TMP/darwinbin:$TMP/dunebin
  local cs_repo cs_head cs_manifest cs_named cs_only_named cs_tier cs_cache cs_xdg cs_switch cs_bin
  local cs_extra_aliases cs_many_named cs_ordinary_199 cs_no_dep_named cs_empty_alias cs_badsort_bin cs_real_sort i sha
  local SWEEP_P=ops/fixture_parity.sh
  local ALIAS_A=@test/operations/runtest-sweep_components
  local ALIAS_B=@test/operations/runtest-sweep_harness

  cs_manifest=$TMP/cs-manifest
  printf '%s\n' tools/test-one.sh tools/test-two.sh >"$cs_manifest"

  # 1. PR #2438 shape: cross-cutting with no narrow first tier; head changes ops/fixture_parity.sh
  #    (unreached by harnesses, reached by two sweep-driver aliases) + tools/sub/a.sh (directly
  #    reached by tools/test-one.sh with a --only selector).
  fixture cross-sweep-2438
  mkdir -p "$R/ops"
  printf '1\n2\n3\n4\n5\n6\n' >"$R/$SWEEP_P"
  printf '1\n2\n3\n4\n5\n6\n' >"$R/tools/unmapped.sh"
  printf '#!/bin/sh\n:\n' >"$R/tools/test-one.sh"
  printf '#!/bin/sh\n:\n' >"$R/tools/test-two.sh"
  git -C "$R" add -A && git -C "$R" commit -q -m 'seed fixture scripts' && git -C "$R" branch -f side
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last "$SWEEP_P" && last tools/sub/a.sh && commit_on side && merge_side
  cs_head=$(git -C "$R" rev-parse 'HEAD^2')
  cs_repo=$TMP/owed-cross-sweep.git
  git init -q --bare "$cs_repo"
  plant "$cs_repo" "$cs_head" "$cs_head^{tree}" "$cs_head" "owed-run record

$(run_line "$cs_head" 'runtest -j 4')
owed-run: v2 linux-shell head=$cs_head writer=leg:rog-nv-linux exit=0 clean=yes os=Linux source=rog-nv-linux:/r/cs1 targets=$ALIAS_A,$ALIAS_B,member:tools/test-one.sh"

  cs_named=$TMP/cs-named
  printf '%s\n%s\n%s\n%s\n' \
    "affected: $SWEEP_P: named as a dependency by the rule of $ALIAS_A" \
    "affected: $SWEEP_P: reached by sweep driver alias $ALIAS_A" \
    "affected: $SWEEP_P: named as a dependency by the rule of $ALIAS_B" \
    "affected: $SWEEP_P: reached by sweep driver alias $ALIAS_B" >"$cs_named"
  printf "%s\ttools/test-one.sh --only '^1:'\n" tools/sub/a.sh >"$TMP/reach"

  # Darwin --plan-merge previews narrowed census reach (preserving --only) and still owes linux:*.
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named run "$darwin_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has "harness tier: $SWEEP_P is named as a dependency by $ALIAS_A, which the tests tier runs" &&
     has 'harness tier: SELECTED -- scoped to what the 2 path(s) the head side changed reach beyond the aliases the tests tier runs:' &&
     has "merge-build-check:   tools/test-one.sh --only '^1:'" &&
     standalone_matches_fleet "$cs_head" &&
     grep -qxF "ship-pr-merge-plan: admitted runtest linux:member:tools/test-one.sh linux:$ALIAS_A linux:$ALIAS_B" "$TMP/out"; then
    report 0 '#2438 shape: Darwin --plan-merge scopes the harness tier and both commands retain all linux:* targets'
  else report 1 '#2438 shape: Darwin --plan-merge scopes the harness tier and both commands retain all linux:* targets' \
    "exit $rc; $(cat "$TMP/out")"; fi

  # Full merge build on Darwin runs both sweep-driver aliases and only the scoped harness tier.
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named run "$darwin_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B
shell --jobs 4 --affected --files $SWEEP_P tools/sub/a.sh" ] &&
     has 'merge-build-check: passed'; then
    report 0 '#2438 shape: full merge build runs reached sweep-driver aliases and scopes harnesses to census'
  else report 1 '#2438 shape: full merge build runs reached sweep-driver aliases and scopes harnesses to census' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  sed '/^merge-build-check: passed$/q' "$TMP/out" >"$TMP/cs-merge-out"

  # Base-alone comparison: same sweep reach produces identical logs; missing sweep reach on base diverges.
  sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$R" checkout -q --detach "$sha"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named run "$darwin_bin"
  if [ "$rc" = 0 ] && cmp -s <(sed '/^merge-build-check: passed$/q' "$TMP/out") "$TMP/cs-merge-out"; then
    report 0 '#2438 shape: base-alone with same sweep reach emits identical live output'
  else report 1 '#2438 shape: base-alone with same sweep reach emits identical live output' \
    "exit $rc; $(diff "$TMP/cs-merge-out" <(sed '/^merge-build-check: passed$/q' "$TMP/out"))"; fi
  # Candidate-only sweep rule (base lacks the sweep reach): base falls back to whole, diverging from merge.
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    run "$darwin_bin"
  if [ "$rc" = 0 ] && [ "$(grep '^shell ' "$TMP/record")" = 'shell --jobs 4' ] &&
     ! cmp -s <(sed '/^merge-build-check: passed$/q' "$TMP/out") "$TMP/cs-merge-out"; then
    report 0 '#2438 shape: base-alone lacking a candidate-added sweep rule diverges from merge output'
  else report 1 '#2438 shape: base-alone lacking a candidate-added sweep rule diverges from merge output' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  git -C "$R" checkout -q base

  # Planted under-reach negative control A: failing supplemental sweep-driver Dune build stops gate before harnesses.
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named FAKE_TESTS_RC=5 run "$linux_bin"
  if [ "$rc" = 1 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B" ] &&
     has 'tests tier FAILED (dune exit 5)' && ! grep -q '^shell ' "$TMP/record" && ! has 'merge-build-check: passed'; then
    report 0 'negative control: failing sweep-driver Dune build fails tests tier with no harness run'
  else report 1 'negative control: failing sweep-driver Dune build fails tests tier with no harness run' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # Planted under-reach negative control B: failing directly-reached census harness fails narrowed tier.
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named FAKE_SCOPED_RC=1 run "$linux_bin"
  if [ "$rc" = 1 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B
shell --jobs 4 --affected --files $SWEEP_P tools/sub/a.sh" ] &&
     has 'harness tier FAILED (tools/test-harnesses.sh exit 1)' && ! has 'merge-build-check: passed'; then
    report 0 'negative control: failing directly-reached census harness fails narrowed tier without whole fallback'
  else report 1 'negative control: failing directly-reached census harness fails narrowed tier without whole fallback' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 2. Narrow first tier already containing ALIAS_A deduplicates and appends only ALIAS_B.
  cs_tier=$TMP/cs-tier-dup
  printf '%s\n%s\n' '@a/runtest-first' "$ALIAS_A" >"$cs_tier"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$cs_tier \
    FAKE_NAMED=$cs_named run "$linux_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @a/runtest-first $ALIAS_A $ALIAS_B
shell --jobs 4 --affected --files $SWEEP_P tools/sub/a.sh" ]; then
    report 0 'narrow first tier containing one sweep alias deduplicates and appends only the missing one'
  else report 1 'narrow first tier containing one sweep alias deduplicates and appends only the missing one' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 3. Combined TESTS_MAX priority: 199 ordinary aliases + 2 missing sweep aliases (> 200) drops
  #    the ordinary list (making runtest owed) and runs only the 2 verified sweep-driver aliases.
  cs_ordinary_199=$TMP/cs-ordinary-199
  : >"$cs_ordinary_199"
  i=0
  while [ "$i" -lt 199 ]; do i=$((i + 1)); printf '@a/runtest-o%s\n' "$i" >>"$cs_ordinary_199"; done
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$cs_manifest \
    FAKE_LIST=$cs_ordinary_199 FAKE_NAMED=$cs_named run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'tests plan: narrow, over the 200-alias merge build limit'; then
    report 0 'combined TESTS_MAX overflow marks the ordinary list owed on --plan-merge'
  else report 1 'combined TESTS_MAX overflow marks the ordinary list owed on --plan-merge' \
    "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$cs_ordinary_199 FAKE_NAMED=$cs_named run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'tests plan: CROSS-CUTTING -- the change is CROSS-CUTTING and its first tier with reached sweep-driver aliases is longer than the 200 aliases this build runs, so the whole list is owed'; then
    report 0 'a cross-cutting plan explains when sweep-driver aliases push the first tier over the limit'
  else report 1 'a cross-cutting plan explains when sweep-driver aliases push the first tier over the limit' \
    "exit $rc; $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_LIST=$cs_ordinary_199 FAKE_NAMED=$cs_named run "$linux_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B
shell --jobs 4 --affected --files $SWEEP_P tools/sub/a.sh" ]; then
    report 0 'combined TESTS_MAX overflow gives verified sweep-driver aliases priority over ordinary list'
  else report 1 'combined TESTS_MAX overflow gives verified sweep-driver aliases priority over ordinary list' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  #    The recorded cost likewise: an ordinary alias within TESTS_CPU_MAX, over it with the sweep's.
  printf '%s\n' @test/operations/runtest-fixture_costly >"$TMP/cs-costly"
  weigh_fixture 3000
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_LIST=$TMP/cs-costly FAKE_NAMED=$cs_named run "$linux_bin"
  unweigh_fixture
  if [ "$rc" = 0 ] && has 'the list with reached sweep-driver aliases is costlier than the 3000 recorded CPU seconds' &&
     [ "$(sed -n 2p "$TMP/record")" = "build --root . -j 4 $ALIAS_A $ALIAS_B" ]; then
    report 0 'sweep-driver aliases over the recorded cost take priority over the ordinary list'
  else report 1 'sweep-driver aliases over the recorded cost take priority over the ordinary list' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 4. Sweep-driver aliases alone exceeding TESTS_MAX (201) fail closed (tests=unread, no verdict).
  cs_extra_aliases=$TMP/cs-extra-op-aliases
  cs_many_named=$TMP/cs-many-named
  : >"$cs_extra_aliases"
  : >"$cs_many_named"
  i=0
  while [ "$i" -lt 201 ]; do
    i=$((i + 1))
    printf 'runtest-sweep_over_%s\n' "$i" >>"$cs_extra_aliases"
    printf 'affected: %s: reached by sweep driver alias @test/operations/runtest-sweep_over_%s\n' "$SWEEP_P" "$i" >>"$cs_many_named"
  done
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest FAKE_EXTRA_OP_ALIASES=$cs_extra_aliases \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_many_named run "$linux_bin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'the list of reached sweep-driver aliases (201) is longer than the 200 aliases this build runs'; then
    report 0 'sweep-driver aliases alone exceeding TESTS_MAX fail closed with an explicit diagnostic'
  else report 1 'sweep-driver aliases alone exceeding TESTS_MAX fail closed with an explicit diagnostic' \
    "exit $rc; $(cat "$TMP/out")"; fi

  #    One alias over TESTS_CPU_MAX fails closed the same way.
  echo runtest-fixture_costly >"$cs_extra_aliases"
  printf 'affected: %s: reached by sweep driver alias @test/operations/runtest-fixture_costly\n' "$SWEEP_P" >"$cs_many_named"
  weigh_fixture 3001
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest FAKE_EXTRA_OP_ALIASES=$cs_extra_aliases \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_many_named run "$linux_bin" --plan-merge
  unweigh_fixture
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'the list of reached sweep-driver aliases (1) is costlier than the 3000 recorded CPU seconds this build runs'; then
    report 0 'sweep-driver aliases alone over the recorded cost fail closed'
  else report 1 'sweep-driver aliases alone over the recorded cost fail closed' "exit $rc; $(cat "$TMP/out")"; fi

  # 5. Reach-cache parity: cold --plan-merge -> warm full build reuses cached effective targets,
  #    builds both sweep aliases, scopes harnesses identically, and checks owed records afresh.
  cs_cache=$TMP/cs-reach-cache
  cs_xdg=$TMP/cs-reach-xdg
  cs_switch=$TMP/cs-reach-switch
  cs_bin=$cs_switch/bin
  mkdir -p "$cs_xdg/dune" "$cs_switch/.opam-switch" "$cs_switch/lib" "$cs_bin"
  printf '(lang dune 3.20)\n' >"$cs_xdg/dune/config"
  printf 'installed: ["dune.3.24.2"]\n' >"$cs_switch/.opam-switch/switch-state"
  cp "$TMP/dunebin/dune" "$cs_bin/dune" && chmod +x "$cs_bin/dune"
  OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$cs_cache XDG_CONFIG_HOME=$cs_xdg OPAM_SWITCH_PREFIX=$cs_switch \
    OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named run "$TMP/darwinbin:$cs_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -q '^prepush ' "$TMP/record.tiers" && ! has 'reused cached reach'; then
    OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$cs_cache XDG_CONFIG_HOME=$cs_xdg OPAM_SWITCH_PREFIX=$cs_switch \
      OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
      FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
      FAKE_NAMED=$cs_named run "$TMP/darwinbin:$cs_bin"
    if [ "$rc" = 0 ] && ! grep -q '^prepush ' "$TMP/record.tiers" &&
       has 'tests reach: reused cached result' &&
       [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B
shell --jobs 4 --affected --files $SWEEP_P tools/sub/a.sh" ]; then
      report 0 '#2438 shape: cached full merge build runs the same sweep aliases and narrows identically'
    else report 1 '#2438 shape: cached full merge build runs the same sweep aliases and narrows identically' \
      "exit $rc; tiers=$(tiers); record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
    # Same cache hit against an empty owed-run repo still refuses (records checked afresh).
    OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$cs_cache XDG_CONFIG_HOME=$cs_xdg OPAM_SWITCH_PREFIX=$cs_switch \
      OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_MANIFEST=$cs_manifest \
      FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
      FAKE_NAMED=$cs_named run "$TMP/darwinbin:$cs_bin" --plan-merge
    if [ "$rc" = 0 ] && ! grep -q '^prepush ' "$TMP/record.tiers" &&
       has 'reused cached reach' &&
       has 'tests plan: CROSS-CUTTING -- the change is CROSS-CUTTING with no narrow first tier, so the whole list is owed' &&
       grep -qxF "ship-pr-merge-plan: unadmitted runtest linux:member:tools/test-one.sh linux:$ALIAS_A linux:$ALIAS_B" "$TMP/out"; then
      report 0 '#2438 shape: cached --plan-merge still checks owed records afresh'
    else report 1 '#2438 shape: cached --plan-merge still checks owed records afresh' \
      "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi
  else report 1 '#2438 shape: cold --plan-merge populated reach cache' \
    "exit $rc; tiers=$(tiers); $(cat "$TMP/out")"; fi

  # 6. Sweep-driver-only cross-cutting candidate (no census harness reached) skips harness tier.
  fixture cross-sweep-only
  mkdir -p "$R/ops"
  printf '1\n2\n3\n4\n5\n6\n' >"$R/$SWEEP_P"
  git -C "$R" add -A && git -C "$R" commit -q -m 'seed sweep-only script' && git -C "$R" branch -f side
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last "$SWEEP_P" && commit_on side && merge_side
  cs_head=$(git -C "$R" rev-parse 'HEAD^2')
  plant "$cs_repo" "$cs_head" "$cs_head^{tree}" "$cs_head" "owed-run record

$(run_line "$cs_head" 'runtest -j 4')"
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named run "$linux_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B" ] &&
     has 'harness tier: skipped -- the 1 path(s) the head side changed reach no harness beyond the aliases the tests tier runs' &&
     has 'merge-build-check: passed'; then
    report 0 'sweep-driver-only cross-cutting candidate builds sweep aliases and skips harness tier'
  else report 1 'sweep-driver-only cross-cutting candidate builds sweep aliases and skips harness tier' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 7. Planted under-reach negative control C: a second unreached script whose only dependency is
  #    an unscheduled non-sweep alias forces the whole harness tier even while sweep aliases run.
  fixture cross-sweep-underreach
  mkdir -p "$R/ops"
  printf '1\n2\n3\n4\n5\n6\n' >"$R/$SWEEP_P"
  printf '1\n2\n3\n4\n5\n6\n' >"$R/tools/unmapped.sh"
  git -C "$R" add -A && git -C "$R" commit -q -m 'seed underreach scripts' && git -C "$R" branch -f side
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last "$SWEEP_P" && last tools/unmapped.sh && commit_on side && merge_side
  cs_head=$(git -C "$R" rev-parse 'HEAD^2')
  plant "$cs_repo" "$cs_head" "$cs_head^{tree}" "$cs_head" "owed-run record

$(run_line "$cs_head" 'runtest -j 4')"
  cs_only_named=$TMP/cs-underreach-named
  {
    cat "$cs_named"
    printf 'affected: tools/unmapped.sh: named as a dependency by the rule of @ops/runtest-nonsweep\n'
  } >"$cs_only_named"
  : >"$TMP/reach"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_only_named run "$linux_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A $ALIAS_B
shell --jobs 4" ] &&
     has 'harness tier: SELECTED -- whole -- no harness reaches tools/unmapped.sh, and no alias the tests tier runs names it as a dependency'; then
    report 0 'negative control: second unreached script with unscheduled non-sweep dep forces whole harness tier'
  else report 1 'negative control: second unreached script with unscheduled non-sweep dep forces whole harness tier' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # 8. Planted under-reach negative control D: a sweep-driver reach line without a matching
  #    `named as a dependency` line still builds the alias, yet cover_tier does not synthesize
  #    dependency evidence and retains the whole-harness fallback.
  cs_no_dep_named=$TMP/cs-no-dep-named
  printf 'affected: %s: reached by sweep driver alias %s\n' "$SWEEP_P" "$ALIAS_A" >"$cs_no_dep_named"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_no_dep_named run "$linux_bin"
  if [ "$rc" = 0 ] &&
     [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $ALIAS_A
shell --jobs 4" ] &&
     has "harness tier: SELECTED -- whole -- no harness reaches $SWEEP_P, and no alias the tests tier runs names it as a dependency"; then
    report 0 'negative control: sweep reach without literal-dependency line keeps whole-harness fallback'
  else report 1 'negative control: sweep reach without literal-dependency line keeps whole-harness fallback' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # 9. Fail-closed sweep parsing/deduplication: an empty alias operand or a failing `sort`
  #    fails planning (exit 1, no ship-pr-merge-plan verdict) instead of admitting an incomplete plan.
  cs_empty_alias=$TMP/cs-empty-alias
  printf 'affected: %s: reached by sweep driver alias \n' "$SWEEP_P" >"$cs_empty_alias"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_empty_alias run "$linux_bin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has "affected printed an empty sweep-driver alias for $SWEEP_P"; then
    report 0 'negative control: empty sweep-driver alias operand fails closed with no plan verdict'
  else report 1 'negative control: empty sweep-driver alias operand fails closed with no plan verdict' \
    "exit $rc; $(cat "$TMP/out")"; fi

  cs_badsort_bin=$TMP/cs-badsort-bin
  cs_real_sort=$(type -P sort)
  mkdir -p "$cs_badsort_bin"
  cat >"$cs_badsort_bin/sort" <<BADSORT
#!/bin/sh
for a do
  case \$a in
    */sweep-raw) printf '%s\n' '$ALIAS_A'; exit 2 ;;
  esac
done
exec "$cs_real_sort" "\$@"
BADSORT
  chmod +x "$cs_badsort_bin/sort"
  OCANNL_TOOL_OWED_RUN_URL=$cs_repo FAKE_MANIFEST=$cs_manifest \
    FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_NAMED=$cs_named run "$cs_badsort_bin:$linux_bin" --plan-merge
  if [ "$rc" = 1 ] && [ "$(grep -c '^ship-pr-merge-plan:' "$TMP/out")" = 0 ] &&
     has 'could not sort reached sweep-driver aliases'; then
    report 0 'negative control: failing sort during sweep-driver deduplication fails closed with no plan verdict'
  else report 1 'negative control: failing sort during sweep-driver deduplication fails closed with no plan verdict' \
    "exit $rc; $(cat "$TMP/out")"; fi
  : >"$TMP/reach"
}
harness_leg_run 'cross-cutting sweep-driver aliases run in tests tier and scope shell tier to harness census #cross-sweep' cross_sweep_leg

weigh_harnesses() { # ROWS: R's harness table gains ROWS, uncommitted
  perl -pe "s/^(HARNESS_SECONDS=')\$/\$1\n$1/" "$HERE/merge-build-check.sh" >"$R/tools/merge-build-check.sh"
}

# The tests and harness tiers share TIERS_MAX recorded seconds (gh-ocannl-3269). The fixture's rows
# stand for the two cost tables; at four jobs 2400 CPU seconds of tests are 600 s.
tiers_fit_leg() {
  local linux_bin=$TMP/linuxbin:$TMP/dunebin tf_head tf_repo tf_manifest tf_list tf_how stale
  tf_manifest=$TMP/tf-manifest tf_list=$TMP/tf-list tf_repo=$TMP/owed-tiers-fit.git
  printf '%s\n' tools/test-one.sh tools/test-two.sh tools/test-three.sh >"$tf_manifest"
  printf '%s\n' '@test/operations/runtest-fixture_costly' >"$tf_list"
  git init -q --bare "$tf_repo"
  fixture tiers-fit
  seed_members tools/test-one.sh tools/test-two.sh tools/test-three.sh
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  tf_head=$(git -C "$R" rev-parse 'HEAD^2')
  printf '%s\ttools/test-one.sh\n%s\ttools/test-two.sh --only '\''^x'\''\n' tools/sub/a.sh tools/sub/a.sh >"$TMP/reach"
  weigh_harnesses 'one 600 two 10'

  # 1. At the limit both tiers run here.
  weigh_fixture 2400
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out" &&
     has 'tests and harness tiers: about 600 s of tests and 600 s of harnesses by their records, of the 1200 s both have' &&
     ! has 'that does not fit'; then
    report 0 'a plan at the shared limit owes nothing and says what it counted'
  else report 1 'a plan at the shared limit owes nothing and says what it counted' "exit $rc; $(cat "$TMP/out")"; fi

  # 2. One second over, the plan names each reached harness as owed, and the build stops before it
  #    runs a test.
  weigh_fixture 2401
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] &&
     has 'harness tier: OWED (linux:member:MEMBER for each below) -- the harnesses the change reaches do not fit the 1200 recorded seconds' &&
     has '-- tools/linux-shell-leg.sh --harness tools/test-one.sh --harness tools/test-two.sh' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:member:tools/test-one.sh linux:member:tools/test-two.sh' "$TMP/out"; then
    report 0 'a plan over the shared limit names the reached harnesses as owed'
  else report 1 'a plan over the shared limit names the reached harnesses as owed' "exit $rc; $(cat "$TMP/out")"; fi
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'so the harness tier does not run in this build' && has "no owed-run record for ${tf_head:0:8}"; then
    report 0 'a build over the shared limit refuses before a test when no record covers the harnesses'
  else report 1 'a build over the shared limit refuses before a test when no record covers the harnesses' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 3. With the record, the tests run here and the harnesses do not.
  plant "$tf_repo" "$tf_head" "$tf_head^{tree}" "$tf_head" "owed-run record

owed-run: v2 linux-shell head=$tf_head writer=leg:tuf-amd-linux exit=0 clean=yes os=Linux source=tuf-amd-linux:/r/tf1 targets=member:tools/test-one.sh,member:tools/test-two.sh"
  OCANNL_TOOL_OWED_RUN_URL=$tf_repo FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin"
  if [ "$rc" = 0 ] && has 'merge-build-check: passed' && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-fixture_costly" ]; then
    report 0 'a recorded leg lets a build over the shared limit run its tests alone'
  else report 1 'a recorded leg lets a build over the shared limit run its tests alone' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi

  # 4. --all keeps the whole tier here whatever it costs.
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin" --plan-merge --all
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$TMP/out"; then
    report 0 '--all is held to no shared limit'
  else report 1 '--all is held to no shared limit' "exit $rc; $(cat "$TMP/out")"; fi

  # 5. A whole tier (no harness reaches the script, and no alias covers it) is owed whole.
  : >"$TMP/reach"
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && has 'the whole harness tier does not fit the 1200 recorded seconds' &&
     grep -qxF 'ship-pr-merge-plan: unadmitted linux:harnesses' "$TMP/out"; then
    report 0 'a whole harness tier over the shared limit is owed as linux:harnesses'
  else report 1 'a whole harness tier over the shared limit is owed as linux:harnesses' "exit $rc; $(cat "$TMP/out")"; fi

  # 6. Four members at once in list order, a member with no row at the default: the fifth waits for
  #    the first lane to end, and the longest lane is the tier's. Longest first would be 150 s.
  unweigh_fixture
  printf 'tools/sub/a.sh\ttools/test-%s.sh\n' one two three no-row five >"$TMP/reach"
  weigh_harnesses 'one 100 two 90 three 100 five 95'
  FAKE_MANIFEST=$tf_manifest run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && has 'about 0 s of tests and 155 s of harnesses'; then
    report 0 'harness seconds are those of four lanes filled in list order'
  else report 1 'harness seconds are those of four lanes filled in list order' "exit $rc; $(cat "$TMP/out")"; fi

  #    A run of some legs is half its member, rounded up.
  printf 'tools/sub/a.sh\ttools/test-one.sh --only '\''^x'\''\n' >"$TMP/reach"
  weigh_harnesses 'one 101'
  FAKE_MANIFEST=$tf_manifest run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && has 'about 0 s of tests and 51 s of harnesses'; then
    report 0 'an --only run counts as half its member'
  else report 1 'an --only run counts as half its member' "exit $rc; $(cat "$TMP/out")"; fi

  # 7. Where the base changed the manifest or added a member, no run on the head covers the
  #    harnesses: they stay, and the tests are owed, but for a reached sweep-driver alias.
  fixture tiers-fit-base-member
  seed_members tools/test-two.sh tools/test-three.sh
  first x.ml && printf '#!/bin/sh\n:\n' >"$R/tools/test-one.sh" && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  weigh_harnesses 'one 600' && weigh_fixture 2401
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$tf_list run "$linux_bin" --plan-merge
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: unadmitted runtest' "$TMP/out" &&
     has 'so the tests are owed and not the harnesses' &&
     has 'tests plan: narrow, over the 1200 recorded seconds it shares with the harnesses'; then
    report 0 'a harness the base added stays, and the tests are owed'
  else report 1 'a harness the base added stays, and the tests are owed' "exit $rc; $(cat "$TMP/out")"; fi

  fixture tiers-fit-base-manifest
  seed_members tools/test-one.sh tools/test-two.sh tools/test-three.sh
  echo '# registers tools/test-one.sh' >>"$R/tools/test-harnesses.sh"
  weigh_harnesses 'one 600' && weigh_fixture 2401 && commit_on base
  git -C "$R" checkout -q side && last m.txt && last tools/sub/a.sh && commit_on side && merge_side
  tf_head=$(git -C "$R" rev-parse 'HEAD^2')
  printf '%s\n' '@test/operations/runtest-fixture_costly' '@test/operations/runtest-sweep_harness' >"$TMP/tf-sweep-list"
  printf '%s\n' 'affected: tools/sub/a.sh: reached by sweep driver alias @test/operations/runtest-sweep_harness' >"$TMP/tf-named"
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$TMP/tf-sweep-list FAKE_NAMED=$TMP/tf-named run "$linux_bin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && has "no owed-run record for ${tf_head:0:8}"; then
    report 0 'a build whose tests are owed refuses without their record'
  else report 1 'a build whose tests are owed refuses without their record' "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  plant "$tf_repo" "$tf_head" "$tf_head^{tree}" "$tf_head" "owed-run record

$(run_line "$tf_head" 'build @runtest -j 4')"
  mkdir -p "$TMP/tf-xdg/dune" "$TMP/tf-switch/.opam-switch" "$TMP/tf-switch/lib"
  printf '(lang dune 3.20)\n' >"$TMP/tf-xdg/dune/config"
  printf 'installed: ["dune.3.24.2"]\n' >"$TMP/tf-switch/.opam-switch/switch-state"
  for tf_how in fresh cached; do
    XDG_CONFIG_HOME=$TMP/tf-xdg OPAM_SWITCH_PREFIX=$TMP/tf-switch \
      OCANNL_TOOL_MERGE_BUILD_REACH_CACHE=$TMP/tf-cache OCANNL_TOOL_OWED_RUN_URL=$tf_repo \
      FAKE_MANIFEST=$tf_manifest FAKE_LIST=$TMP/tf-sweep-list FAKE_NAMED=$TMP/tf-named run "$linux_bin"
    if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-sweep_harness
shell --jobs 4 --affected --files m.txt tools/sub/a.sh" ] &&
       { [ "$tf_how" = fresh ] || has 'tests reach: reused cached result'; }; then
      report 0 "with the suite recorded, the harnesses and the sweep-driver alias run ($tf_how reach)"
    else report 1 "with the suite recorded, the harnesses and the sweep-driver alias run ($tf_how reach)" \
      "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  done
  #    An alias covering a script no harness reaches stays too: the scope of the harnesses rests on it.
  printf 'm.txt\ttools/test-one.sh\n' >"$TMP/reach"
  printf '%s\n' '@test/operations/runtest-fixture_costly' '@test/operations/runtest-covers' >"$TMP/tf-cover-list"
  printf '%s\n' 'affected: tools/sub/a.sh: named as a dependency by the rule of @test/operations/runtest-covers' >"$TMP/tf-cover-named"
  OCANNL_TOOL_OWED_RUN_URL=$tf_repo FAKE_MANIFEST=$tf_manifest FAKE_LIST=$TMP/tf-cover-list \
    FAKE_NAMED=$TMP/tf-cover-named run "$linux_bin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @test/operations/runtest-covers
shell --jobs 4 --affected --files m.txt tools/sub/a.sh" ]; then
    report 0 'an alias covering a script no harness reaches runs beside the harnesses'
  else report 1 'an alias covering a script no harness reaches runs beside the harnesses' \
    "exit $rc; record=$(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  printf '%s\ttools/test-one.sh\n' tools/sub/a.sh >"$TMP/reach"
  #    What must stay does not fit either: no plan verdict, and no build.
  weigh_harnesses 'one 1201'
  FAKE_MANIFEST=$tf_manifest FAKE_LIST=$TMP/tf-sweep-list FAKE_NAMED=$TMP/tf-named run "$linux_bin" --plan-merge
  if [ "$rc" = 1 ] && ! grep -q '^ship-pr-merge-plan:' "$TMP/out" && has 'what must run in this build does not fit'; then
    report 0 'harnesses that must stay and do not fit alone refuse the merge'
  else report 1 'harnesses that must stay and do not fit alone refuse the merge' "exit $rc; $(cat "$TMP/out")"; fi
  : >"$TMP/reach"

  # 8. Every row of the real table is a member of the real manifest, each once.
  "$BASH" "$HERE/test-harnesses.sh" --list | sed -e 's|.*/||' -e 's/^test-//' -e 's/[.]sh$//' |
    env LC_ALL=C sort >"$TMP/tf-members"
  sed -n "/^HARNESS_SECONDS='\$/,/^'\$/p" "$HERE/merge-build-check.sh" | sed '1d;$d' |
    awk '{ for (i = 1; i < NF; i += 2) print $i }' | env LC_ALL=C sort >"$TMP/tf-rows"
  if [ -s "$TMP/tf-members" ] && [ -s "$TMP/tf-rows" ]; then
    stale=$(env LC_ALL=C comm -23 "$TMP/tf-rows" "$TMP/tf-members"; uniq -d "$TMP/tf-members")
  else stale='the manifest or the table could not be read'; fi
  if [ -z "$stale" ]; then report 0 'every harness cost row names one manifest member'
  else report 1 'every harness cost row names one manifest member' "$stale"; fi
}
harness_leg_run 'the tests and harness tiers share one limit of recorded seconds #tiers-fit' tiers_fit_leg

# --harness-table reads the logs of passing builds, here ones the script itself wrote with a fake
# tier's timings.
harness_table_leg() {
  local dir=$TMP/ht-state/merge-builds/logs/o--r bad want=$TMP/ht-want
  table() { # [LOG...]
    rc=0
    (cd "$R" && SHIP_PR_STATE_DIR=$TMP/ht-state FAKE_MANIFEST=$TMP/ht-manifest \
      "$BASH" tools/merge-build-check.sh --harness-table "$@") >"$TMP/ht-out" 2>"$TMP/ht-err" </dev/null || rc=$?
  }
  ht_log() { # N SECONDS [MORE]: log N, a day newer than log N-1, of a build where `one` took SECONDS
    mkdir -p "$dir/$1"
    FAKE_MEMBER_TIMING="HARNESS tools/test-one.sh finished in ${2}s (exit 0)${3:+
$3}" run "$TMP/linuxbin:$TMP/dunebin" --all
    [ "$rc" = 0 ] && cp "$TMP/out" "$dir/$1/build.log" && touch -t "2026120${1}0000" "$dir/$1/build.log"
  }
  printf 'tools/test-%s.sh\n' one two three four >"$TMP/ht-manifest"
  fixture harness-table
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last m.txt && commit_on side && merge_side
  weigh_harnesses 'one 7 two 20 gone 9'
  # Six runs of `one`, the oldest out of the five that count: with it the median is 40.
  ht_log 1 100 && ht_log 2 50 'HARNESS tools/test-four.sh finished in 6s (exit 0)' && ht_log 3 10 &&
    ht_log 4 30 "HARNESS tools/test-two.sh --only '^x' finished in 2s (exit 0)" &&
    ht_log 5 40 'HARNESS tools/test-four.sh finished in 8s (exit 0)' && ht_log 6 20 || {
      report 1 'the fixture builds of the harness table pass' "exit $rc; $(cat "$TMP/out")"
      return
    }
  # A block like the closing one, printed earlier in the log, is no run: with it the median is 20.
  { sed 's/finished in 20s/finished in 5s/' "$dir/6/build.log"; echo more; cat "$dir/6/build.log"; } >"$TMP/ht-twice"
  cp "$TMP/ht-twice" "$dir/6/build.log" && touch -t 202612060000 "$dir/6/build.log"
  printf 'one 30  two 20  four 8\n' >"$want"
  table "$dir"/*/build.log
  if [ "$rc" = 0 ] && cmp -s "$want" "$TMP/ht-out" && grep -q 'row kept: two$' "$TMP/ht-err" &&
     grep -q 'no row: three$' "$TMP/ht-err"; then
    report 0 '--harness-table prints the median of the last five whole runs'
  else report 1 '--harness-table prints the median of the last five whole runs' "exit $rc; $(cat "$TMP/ht-out" "$TMP/ht-err")"; fi

  # The kept logs, among them a failed build's and a plan's, which timed no harness tier.
  mkdir -p "$dir/7" && echo 'merge-build-check: compile tier FAILED (dune exit 1)' >"$dir/7/build.log"
  cp "$dir/6/build.log" "$dir/7/plan.log"
  table
  if [ "$rc" = 0 ] && cmp -s "$want" "$TMP/ht-out" && grep -q ' 6 log(s) read$' "$TMP/ht-err"; then
    report 0 '--harness-table without a LOG reads the kept logs that timed a harness tier'
  else report 1 '--harness-table without a LOG reads the kept logs that timed a harness tier' "exit $rc; $(cat "$TMP/ht-out" "$TMP/ht-err")"; fi

  cp "$dir/7/build.log" "$TMP/ht-failed.log"
  { cat "$dir/6/build.log"; echo more; } >"$TMP/ht-more.log"
  sed 's/(exit 0)$/(exit 1)/' "$dir/6/build.log" >"$TMP/ht-red.log"
  sed '/^HARNESS .* finished in /d' "$dir/6/build.log" >"$TMP/ht-none.log"
  sed '/^merge-build-check: passed$/d' "$dir/6/build.log" >"$TMP/ht-unpassed.log"
  sed 's/^merge-build-check: harness tier passed/merge-build-check: diagnostic: harness tier passed/' \
    "$dir/6/build.log" >"$TMP/ht-tier.log"
  sed "s/--only '^x'/--only ^x/" "$dir/4/build.log" >"$TMP/ht-unquoted.log"
  sed "s/--only '^x'/--only ''/" "$dir/4/build.log" >"$TMP/ht-selector.log"
  : >"$TMP/ht-empty.log"
  for bad in failed more red none unpassed tier unquoted selector empty absent; do
    table "$dir/6/build.log" "$TMP/ht-$bad.log"
    if [ "$rc" = 2 ] && [ ! -s "$TMP/ht-out" ] && grep -qF "ht-$bad.log" "$TMP/ht-err"; then
      report 0 "--harness-table refuses a log not in its form: $bad"
    else report 1 "--harness-table refuses a log not in its form: $bad" "exit $rc; $(cat "$TMP/ht-out" "$TMP/ht-err")"; fi
  done
}
harness_leg_run 'the harness table is read from the logs of passing builds #harness-table' harness_table_leg

finish
