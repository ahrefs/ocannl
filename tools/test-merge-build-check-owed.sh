#!/usr/bin/env bash
# Owed-run admission, record publication, transport, slow needs and pruning.
# The GraphQL fixture creates an executable regular file at an absent path under private
# harness scratch. Git points its fixture GitHub URL at a disposable local repository.
# affected-reads: .github/fleet-leg tools/owed-run-report.sh --only '#owed-record'
# Usage: tools/test-merge-build-check-owed.sh [--keep] [--only REGEX] [--list-legs]
. "$(cd "$(dirname "$0")" && pwd)/test-merge-build-check-common.sh"

# The owed-run record (tools/owed-run.sh, gh-ocannl-2218): what is OWED is read from
# refs/owed-runs/<head> on OCANNL_TOOL_OWED_RUN_URL, and each way a record can fail to stand for
# the head refuses the merge before anything is built.
if harness_leg 'a cross-cutting refusal carries the merged tree and its reason #owed-reason'; then
  R=$APART
  tree=$(merged_tree)
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_REASON='x.ml (6 aliases)' run "$TMP/dunebin"
  cp "$TMP/out" "$TMP/owed-reason-merge"
  merge_rc=$rc
  sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$R" checkout -q --detach "$sha"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_REASON='m.txt (5 aliases)' run "$TMP/dunebin"
  git -C "$R" checkout -q base
  if [ "$merge_rc" = 1 ] && [ "$rc" = 1 ] &&
     grep -qFx 'merge-build-check: tests tier: CROSS-CUTTING reason: x.ml (6 aliases)' "$TMP/owed-reason-merge" &&
     has 'tests tier: CROSS-CUTTING reason: m.txt (5 aliases)' &&
     grep -vxF -f "$TMP/out" "$TMP/owed-reason-merge" | grep -qF "admits the merged tree $tree"; then
    report 0 "the refusal prints its reason and remains the merge's own failure when the base's reason differs"
  else report 1 "the refusal prints its reason and remains the merge's own failure when the base's reason differs" \
    "exits $merge_rc/$rc; $(cat "$TMP/owed-reason-merge" "$TMP/out")"; fi
fi
# A caller's descriptor 3 may hold a fleet slot's lock: a build started without it outlives the
# slot unseen once the script dies (gh-ocannl-3243).
if harness_leg 'the builds after a record check keep the caller'"'"'s descriptor 3 #owed-descriptor'; then
  R=$APART
  printf '%s\n' '@a/runtest-first' >"$TMP/held-tier"
  mkdir -p "$TMP/heldbin"
  cat >"$TMP/heldbin/dune" <<FAKE
#!/bin/sh
printf '%s\n' "\$*" >&3
exec "$TMP/dunebin/dune" "\$@"
FAKE
  chmod +x "$TMP/heldbin/dune"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/held-tier \
    run "$TMP/heldbin" 3>"$TMP/held"
  if [ "$rc" = 0 ] && has "owed-run: admitted run of" && [ "$(cat "$TMP/held")" = "$COMPILE
build --root . -j 4 @a/runtest-first" ]; then
    report 0 'the compile tier and the tests tier after the record check both hold it'
  else report 1 'the compile tier and the tests tier after the record check both hold it' \
    "exit $rc; on 3: $(cat "$TMP/held"); $(cat "$TMP/out")"; fi
fi
if harness_leg 'what is OWED is read from the head'"'"'s record, and every other record refuses #owed'; then
  printf '%s\n' '@a/runtest-first' >"$TMP/owed-tier"
  R=$APART
  tree=$(merged_tree)
  refused() { # LABEL WANT: the run refused, built nothing past the compile tier, printed WANT
    if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && has "$2" &&
       has "tests tier FAILED (no owed-run record for ${APART_HEAD:0:8} admits the merged tree $tree" &&
       ! has 'tests tier passed'; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; $(cat "$TMP/record"); $(grep -e 'tests tier' -e owed-run "$TMP/out")"; fi
  }
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  refused 'a cross-cutting change with no record is refused, its first tier unbuilt (missing)' \
    "REFUSED -- no refs/owed-runs/$APART_HEAD: the head has no record (missing) (records on $OWED_EMPTY)"
  if has 'tools/owed-run.sh exit 1'; then
    report 0 'the merge build records exit 1 on a definitive missing-record refusal'
  else report 1 'the merge build records exit 1 on a definitive missing-record refusal' "$(grep 'tests tier' "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$TMP/nowhere.git FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  refused 'a record repository that cannot be read refuses (unreadable)' \
    "REFUSED -- refs/owed-runs/$APART_HEAD could not be read within 60s: unreadable (records on $TMP/nowhere.git)"
  if has 'tools/owed-run.sh exit 3'; then
    report 0 'the main merge build stays fail-closed on exit 3 (unreadable)'
  else report 1 'the main merge build stays fail-closed on exit 3 (unreadable)' "$(grep 'tests tier' "$TMP/out")"; fi
  # Direct owed-run.sh check exit-status distinction: 1 for definitive refusals, 3 for transport unreadable.
  owed "$OWED_EMPTY" check "$APART_HEAD" runtest
  miss_rc=$orc
  owed "$TMP/nowhere.git" check "$APART_HEAD" runtest
  unr_rc=$orc
  mkdir -p "$TMP/owed-fetchfailbin"
  cat >"$TMP/owed-fetchfailbin/git" <<FAKEGIT
#!/bin/sh
for a do
  case \$a in
    fetch) echo 'fatal: unable to access remote: Connection reset by peer' >&2; exit 128 ;;
  esac
done
exec "$GIT" "\$@"
FAKEGIT
  chmod +x "$TMP/owed-fetchfailbin/git"
  fetch_rc=0
  (cd "$R" && PATH=$TMP/owed-fetchfailbin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL \
    "$BASH" tools/owed-run.sh check "$APART_HEAD" runtest) >"$TMP/owed-out" 2>&1 || fetch_rc=$?
  if [ "$miss_rc" = 1 ] && [ "$unr_rc" = 3 ] && [ "$fetch_rc" = 3 ]; then
    report 0 'owed-run.sh check exits 1 on missing and 3 on ls-remote or fetch transport failures'
  else report 1 'owed-run.sh check exits 1 on missing and 3 on ls-remote or fetch transport failures' \
    "missing=$miss_rc unreadable=$unr_rc fetch=$fetch_rc; $(cat "$TMP/owed-out")"; fi
  bad=$TMP/owed-bad.git
  git init -q --bare "$bad"
  good=$(run_line "$APART_HEAD" 'runtest -j 4')
  base_sha=$(git -C "$R" rev-parse 'HEAD^1')
  plant "$bad" "$APART_HEAD" "$APART_HEAD^{tree}" "$base_sha" "$good"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  refused 'a record commit that is not the head'"'"'s child is refused (foreign)' "is not a child of ${APART_HEAD:0:8} alone: foreign"
  plant "$bad" "$APART_HEAD" "$base_sha^{tree}" "$APART_HEAD" "$good"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  refused 'a record commit carrying another tree is refused (foreign)' "carries another tree than ${APART_HEAD:0:8}'s: foreign"
  for probe in \
    "$(run_line "$base_sha" 'runtest -j 4')|a record of another head (${base_sha:0:8}): foreign|another head's line" \
    "$(run_line "$APART_HEAD" 'runtest -j 4' 1)|a run that exited 1|a failed run" \
    "$(run_line "$APART_HEAD" 'runtest -j 4' 0 no)|a run of a dirty checkout|a dirty run" \
    "$(run_line "$APART_HEAD" 'runtest -j 4' 0 yes metal)|a run on backend metal, not cc|a metal run" \
    "$(run_line "$APART_HEAD" 'build @a/runtest-first -j 4')|which is no full, train- or slow- run|a first-tier list" \
    "$(run_line "$APART_HEAD" 'runtest test/operations')|which is no full, train- or slow- run|a directory-scoped run" \
    "$(run_line "$APART_HEAD" 'build @runtest --force')|which is no full, train- or slow- run|an option" \
    "$(run_line "$APART_HEAD" "build '@runtest'")|which is no full, train- or slow- run|a quoted token" \
    "owed-run: v3 run head=$APART_HEAD exit=0|holds a line no v1 or v2 record reads|an unknown schema" \
    "owed-run: v1 run head=$APART_HEAD exit=0 cmd=runtest|holds a line no v1 or v2 record reads|a malformed line" \
    "owed-run: v2 run head=$APART_HEAD exit=0 clean=yes backend=cc source=fixture:/runs/1 cmd=runtest|holds a line no v1 or v2 record reads|a v2 line with no writer" \
    "owed-run: v2 run head=$APART_HEAD writer=leg: exit=0 clean=yes backend=cc source=fixture:/runs/1 cmd=runtest|holds a line no v1 or v2 record reads|an empty leg hostname" \
    "owed-run: v2 run head=$APART_HEAD writer=leg:a/b exit=0 clean=yes backend=cc source=fixture:/runs/1 cmd=runtest|holds a line no v1 or v2 record reads|a leg hostname with a slash" \
    "owed-run: v2 run head=$APART_HEAD writer=waive exit=0 clean=yes backend=cc source=fixture:/runs/1 cmd=runtest|holds a line no v1 or v2 record reads|a waiver writer on a run"; do
    line=${probe%%|*} rest=${probe#*|}
    plant "$bad" "$APART_HEAD" "$APART_HEAD^{tree}" "$APART_HEAD" "owed-run record

$good
$line"
    OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
    refused "a record holding ${rest#*|} beside a valid one is refused" "${rest%%|*}"
  done
  # Admitted: a full run, its first tier then built; a waiver, printed into the log.
  plant "$bad" "$APART_HEAD" "$APART_HEAD^{tree}" "$APART_HEAD" "owed-run record

$good"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 @a/runtest-first" ] && has "owed-run: admitted run of 'runtest -j 4' for ${APART_HEAD:0:8} (fixture:/runs/1, writer=legacy)"; then
    report 0 'a v1 full-suite record still admits and prints writer=legacy'
  else report 1 'a v1 full-suite record still admits and prints writer=legacy' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  waivers=$TMP/owed-waiver.git
  git init -q --bare "$waivers"
  owed "$waivers" waive --head "$APART_HEAD" --reason 'run 20261116T0000Z on rog, the maintainer'
  OCANNL_TOOL_OWED_RUN_URL=$waivers FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  if [ "$orc" = 0 ] && [ "$rc" = 0 ] && has "owed-run: admitted waiver for ${APART_HEAD:0:8} by fixture (writer=waive): run 20261116T0000Z on rog, the maintainer"; then
    report 0 'a waiver for the head admits it and is printed into the log'
  else report 1 'a waiver for the head admits it and is printed into the log' "waive exit $orc: $(cat "$TMP/owed-out"); exit $rc; $(cat "$TMP/out")"; fi
  # The bound's share and an incomplete list are owed the same way.
  i=0; : >"$TMP/owed-long"
  while [ "$i" -lt 201 ]; do i=$((i + 1)); printf '@a/runtest-t%s\n' "$i" >>"$TMP/owed-long"; done
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$TMP/owed-long run "$TMP/dunebin"
  refused 'a list over the bound with no record is refused' "no refs/owed-runs/$APART_HEAD"
  printf '%s\n' '@a/runtest-x' >"$TMP/owed-list"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_LIST=$TMP/owed-list FAKE_PREPUSH_RC=3 FAKE_VERDICT=incomplete run "$TMP/dunebin"
  refused 'an incomplete list needs every train- alias recorded too, not only the suite' 'covers no run of: train'
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_LIST=$TMP/owed-list FAKE_PREPUSH_RC=3 FAKE_VERDICT=incomplete run "$TMP/dunebin"
  if [ "$rc" = 0 ] && has "admitted run of 'build @runtest @train -j 4'"; then
    report 0 'an incomplete list is admitted by a record of the suite and @train'
  else report 1 'an incomplete list is admitted by a record of the suite and @train' "exit $rc; $(cat "$TMP/out")"; fi
  # train- aliases: reached by a change that is neither cross-cutting nor incomplete.
  printf '%s\n' '@a/runtest-x' '@test/training/train-a' >"$TMP/owed-affected"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_AFFECTED=$TMP/owed-affected run "$TMP/dunebin"
  refused 'a reached train- alias with no record is refused, for a narrow change too' 'tests tier: OWED -- the change reaches train- aliases, which this build does not run'
  plant "$bad" "$APART_HEAD" "$APART_HEAD^{tree}" "$APART_HEAD" "$(run_line "$APART_HEAD" 'build @test/training/train-b -j 1')"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_AFFECTED=$TMP/owed-affected run "$TMP/dunebin"
  refused 'a record of another train- alias does not cover the one reached' 'covers no run of: @test/training/train-a'
  plant "$bad" "$APART_HEAD" "$APART_HEAD^{tree}" "$APART_HEAD" "owed-run record

$good
$(run_line "$APART_HEAD" 'build @test/training/train-a -j 1')"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_TRAIN_N=1 FAKE_AFFECTED=$TMP/owed-affected FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(grep -c 'owed-run: admitted run' "$TMP/out")" = 2 ] && tiers | grep -qx "affected $(range_of)"; then
    report 0 'two records whose union covers the suite and the train- alias admit the change'
  else report 1 'two records whose union covers the suite and the train- alias admit the change' "exit $rc; $(tiers); $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_AFF_RC=2 FAKE_AFF_VERDICT=none run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && has 'so the train- aliases the change reaches are not known'; then
    report 0 'a train- reach that cannot be asked fails the tier'
  else report 1 'a train- reach that cannot be asked fails the tier' "exit $rc; $(cat "$TMP/out")"; fi
  printf '%s\n' '@a/runtest-x' >"$TMP/owed-affected-none"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_AFFECTED=$TMP/owed-affected-none run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
     has 'prepush counted 1 train- alias(es) the change reaches, but tools/test-run.sh affected'; then
    report 0 'a train- count affected names no alias for fails the tier, never reading as none'
  else report 1 'a train- count affected names no alias for fails the tier, never reading as none' "exit $rc; $(cat "$TMP/out")"; fi
  # Structured names avoid affected, but never silently discard a disagreement.
  unread_refused() {
    if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] &&
       has "tests tier FAILED ($2)" && ! has owed-run; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; $(cat "$TMP/out")"; fi
  }
  printf '%s\n' '@test/training/train-a' >"$TMP/train-names"
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/train-names FAKE_AFF_RC=2 run "$TMP/dunebin"
  if [ "$rc" = 0 ] && ! tiers | grep -q '^affected ' && has "admitted run of 'build @test/training/train-a -j 1'"; then
    report 0 'matching prepush train- names admit the recorded run without a third affected ask'
  else report 1 'matching prepush train- names admit the recorded run without a third affected ask' "exit $rc; $(tiers); $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/train-names FAKE_AFF_RC=2 run "$TMP/dunebin"
  if [ "$rc" = 0 ] && ! tiers | grep -q '^affected ' && [ "$(grep -c 'owed-run: admitted run' "$TMP/out")" = 2 ]; then
    report 0 'a wide first tier also names its training reach without a third affected ask'
  else report 1 'a wide first tier also names its training reach without a third affected ask' "exit $rc; $(tiers); $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=2 FAKE_TRAIN_NAMES=$TMP/train-names run "$TMP/dunebin"
  unread_refused 'prepush train- names must match the count exactly' 'prepush train- names disagree with its count (2)'
  OCANNL_TOOL_OWED_RUN_URL=$bad FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=none FAKE_TRAIN_NAMES=$TMP/train-names run "$TMP/dunebin"
  unread_refused 'prepush train- names without a count fail closed' 'prepush train- names disagree with its count (missing)'
  printf '%s\n' '@test/training/train-a' '@test/training/train-a' >"$TMP/train-duplicates"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=2 FAKE_TRAIN_NAMES=$TMP/train-duplicates run "$TMP/dunebin"
  unread_refused 'duplicate train- names cannot satisfy the count' 'prepush train- names disagree with its count (2)'
  printf '%s\n' '@missing/train-a' >"$TMP/train-missing-dir"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/train-missing-dir run "$TMP/dunebin"
  unread_refused 'an unreadable training alias directory fails before reading a record' "Dune could not list prepush's train- aliases in missing"
  if has 'dune: no aliases for: show aliases --root . missing'; then
    report 0 "an unreadable training alias directory shows Dune's own error"
  else report 1 "an unreadable training alias directory shows Dune's own error" "$(cat "$TMP/out")"; fi
  printf '%s\n' '@test/training/train-absent' >"$TMP/train-absent"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/train-absent run "$TMP/dunebin"
  unread_refused 'a named train- alias absent from the tree refuses even with an @train record' 'prepush named a train- alias this tree does not have: @test/training/train-absent'
  # A transport that hangs: the read's bound ends it, and the record reads as unreadable.
  started=$SECONDS
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=protocol.ext.allow GIT_CONFIG_VALUE_0=always OCANNL_TOOL_OWED_RUN_FETCH_CAP=2 \
    OCANNL_TOOL_OWED_RUN_URL='ext::sleep 30' FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  took=$((SECONDS - started))
  if [ "$took" -lt 20 ]; then
    refused "a record repository that hangs is cut off at its bound and refuses (unreadable, ${took}s < 20s)" \
      "REFUSED -- refs/owed-runs/$APART_HEAD could not be read within 2s: unreadable (records on ext::sleep 30)"
    if has 'tools/owed-run.sh exit 3'; then
      report 0 'a hanging record repository fails the merge build with owed-run.sh exit 3'
    else report 1 'a hanging record repository fails the merge build with owed-run.sh exit 3' "$(grep 'tests tier' "$TMP/out")"; fi
  else report 1 'a record repository that hangs is cut off at its bound' "took ${took}s: $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$TMP/nowhere.git FAKE_LIST=$TMP/owed-list FAKE_TRAIN_N=none run "$TMP/dunebin"
  if [ "$rc" = 0 ] && tiers | grep -qx "affected $(range_of)" && ! has owed-run; then
    report 0 'no train- count read asks affected, which here names none: nothing is owed'
  else report 1 'no train- count read asks affected, which here names none: nothing is owed' "exit $rc; $(tiers); $(cat "$TMP/out")"; fi
  OCANNL_TOOL_OWED_RUN_URL=$TMP/nowhere.git FAKE_LIST=$TMP/owed-list run "$TMP/dunebin"
  if [ "$rc" = 0 ] && ! has owed-run && ! tiers | grep -q '^affected'; then
    report 0 'a change owing nothing reads no record and asks nothing more'
  else report 1 'a change owing nothing reads no record and asks nothing more' "exit $rc; $(tiers); $(cat "$TMP/out")"; fi
  # A record of an older push is under the older head's name: the new head has none (stale).
  fixture owed-stale
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  owed "$OWED_FULL" add "$(run_line "$(git -C "$R" rev-parse 'HEAD^2')" 'runtest -j 4')"
  git -C "$R" checkout -q side && last m.txt && commit_on side && merge_side
  OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  if [ "$orc" = 0 ] && [ "$rc" = 1 ] && has "no refs/owed-runs/$(git -C "$R" rev-parse 'HEAD^2'): the head has no record (missing)"; then
    report 0 'a record of the head before a later push does not admit the new head (stale)'
  else report 1 'a record of the head before a later push does not admit the new head (stale)' "add exit $orc; exit $rc; $(cat "$TMP/out")"; fi
  # The build of the base alone (the base's tree, the merge's parents) reads the same change and
  # the same missing record, but never the merge's own refusal line: the failure is the merge's.
  R=$APART
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  cp "$TMP/out" "$TMP/owed-merge-out"
  merge_rc=$rc
  sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$R" checkout -q --detach "$sha"
  OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  git -C "$R" checkout -q base
  extra=$(grep -vxF -f "$TMP/out" "$TMP/owed-merge-out")
  if [ "$merge_rc" = 1 ] && [ "$rc" = 1 ] && has "no refs/owed-runs/$APART_HEAD" &&
     printf '%s\n' "$extra" | grep -qF "admits the merged tree $tree" && ! has "admits the merged tree $tree"; then
    report 0 'the base alone fails without the merge'"'"'s refusal line, so the refusal is never a shared red'
  else report 1 'the base alone fails without the merge'"'"'s refusal line, so the refusal is never a shared red' "exits $merge_rc/$rc; extra: $extra"; fi
  # A merge whose tree is the base's (the head's change is in the base already) adds nothing:
  # its log is the base alone's, and what it would admit changes nothing on the base.
  fixture owed-same
  first x.ml && commit_on base
  git -C "$R" checkout -q side && first x.ml && commit_on side && merge_side
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  cp "$TMP/out" "$TMP/owed-same-out"
  merge_rc=$rc
  sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$R" checkout -q --detach "$sha"
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/owed-tier run "$TMP/dunebin"
  if [ "$(git -C "$R" rev-parse 'HEAD^1^{tree}')" = "$(git -C "$R" rev-parse 'base^{tree}')" ] &&
     [ "$merge_rc" = 1 ] && [ "$rc" = 1 ] && cmp -s "$TMP/out" "$TMP/owed-same-out"; then
    report 0 'a merge whose tree is the base'"'"'s logs as the base alone does (it changes nothing)'
  else report 1 'a merge whose tree is the base'"'"'s logs as the base alone does (it changes nothing)' "exits $merge_rc/$rc; $(diff "$TMP/owed-same-out" "$TMP/out")"; fi
fi

rundir() { # NAME EXIT DIRTY BACKEND CMD [HEAD]: a synthetic tools/test-run.sh run record
  local d=$TMP/runs/$1
  mkdir -p "$d"
  printf '%s\n' "${6:-$APART_HEAD}" >"$d/head"
  [ "$2" = none ] || printf '%s\n' "$2" >"$d/exit"
  printf '%s' "$3" >"$d/dirty"
  [ "$4" = none ] || printf '%s\n' "$4" >"$d/expect-backend"
  printf '%s \n' "$5" >"$d/cmd"
  printf '%s' "$d"
}
# tools/owed-run.sh's own verbs: what `record` certifies from a run directory, and `prune`.
if harness_leg 'record certifies only a finished, clean, cc run of an allowlisted command; prune #owed-run'; then
  R=$APART
  owed "$OWED_EMPTY" record "$(rundir good 0 '' cc 'runtest -j 4')" --print
  line=$(cat "$TMP/owed-out")
  case $line in
    "owed-run: v2 run head=$APART_HEAD writer=record exit=0 clean=yes backend=cc source="*":$TMP/runs/good cmd=runtest -j 4")
      report 0 'record prints the line of a finished, clean, cc full-suite run' ;;
    *) report 1 'record prints the line of a finished, clean, cc full-suite run' "exit $orc: $line" ;;
  esac
  rt=$TMP/owed-roundtrip.git
  git init -q --bare "$rt"
  owed "$rt" add "$line" && add_rc=$orc
  owed "$rt" check "$APART_HEAD" runtest
  if [ "$add_rc" = 0 ] && [ "$orc" = 0 ] && grep -qF "writer=relay)" "$TMP/owed-out"; then
    report 0 'add relabels a printed line and check prints writer=relay'
  else report 1 'add relabels a printed line and check prints writer=relay' "add $add_rc, check $orc: $(cat "$TMP/owed-out")"; fi
  # tools/test-run.sh records the argv it ran, its injected width and --no-buffer included.
  owed "$rt" record "$(rundir injected 0 '' cc 'build --no-buffer @test/training/train-a -j 1 -j 4')"
  owed "$rt" check "$APART_HEAD" runtest @test/training/train-a
  if [ "$orc" = 0 ] && [ "$(grep -c 'owed-run: admitted run' "$TMP/owed-out")" = 2 ] &&
     grep -qF 'writer=record)' "$TMP/owed-out"; then
    report 0 'a single train- alias run as test-run.sh records it (--no-buffer, an injected -j) is recorded and admitted'
  else report 1 'a single train- alias run as test-run.sh records it (--no-buffer, an injected -j) is recorded and admitted' "exit $orc: $(cat "$TMP/owed-out")"; fi
  bad=
  for probe in 'failed|1||cc|runtest -j 4' 'unfinished|none||cc|runtest -j 4' 'dirty|0| M x.ml|cc|runtest -j 4' \
               'metal|0||metal|runtest -j 4' 'nobackend|0||none|runtest -j 4' \
               'list|0||cc|build @test/operations/runtest-x -j 4' 'dir|0||cc|runtest test/operations'; do
    IFS='|' read -r n e dty be c <<EOF
$probe
EOF
    owed "$rt" record "$(rundir "$n" "$e" "$dty" "$be" "$c")"
    [ "$orc" = 2 ] && ! grep -q published "$TMP/owed-out" || bad+=" [$n: exit $orc: $(cat "$TMP/owed-out")]"
    # The refusal of a run lacking the option names its own targets under the option.
    case $n in metal | nobackend)
      grep -qF -- "--expect-backend cc <targets>' (this run's dune arguments: 'runtest -j 4'), then 'tools/owed-run.sh record <that run's directory>'" "$TMP/owed-out" ||
        bad+=" [$n: the refusal names no recordable command: $(cat "$TMP/owed-out")]" ;;
    esac
  done
  if [ -z "$bad" ]; then
    report 0 'record refuses a failed, unfinished, dirty, non-cc or filtered run, publishing nothing'
  else report 1 'record refuses a failed, unfinished, dirty, non-cc or filtered run, publishing nothing' "$bad"; fi
  # prune: a merged head's record goes, an unmerged one's stays.
  pr=$TMP/owed-prune.git
  git init -q --bare "$pr"
  git -C "$R" push -q "$pr" base:refs/heads/master
  git -C "$R" checkout -q side && last b.sh && commit_on side
  open_head=$(git -C "$R" rev-parse HEAD)
  git -C "$R" reset -q --hard HEAD^ && git -C "$R" checkout -q base
  owed "$pr" add "$(run_line "$APART_HEAD" 'runtest -j 4')"
  owed "$pr" add "$(run_line "$open_head" 'runtest -j 4')"
  owed "$pr" prune
  left=$(git -C "$R" ls-remote "$pr" 'refs/owed-runs/*' | awk '{ print $2 }')
  if [ "$orc" = 0 ] && [ "$left" = "refs/owed-runs/$open_head" ] && grep -qF 'pruned 1 record(s) of merged heads' "$TMP/owed-out"; then
    report 0 'prune deletes the merged head'"'"'s record and keeps the open one'"'"'s'
  else report 1 'prune deletes the merged head'"'"'s record and keeps the open one'"'"'s' "exit $orc: $(cat "$TMP/owed-out"); left: $left"; fi
  # Publish retries (gh-ocannl-2436): transient non-auth rejections and lease contention retry
  # with backoff; auth/authorization failures stop immediately on attempt 1.
  flaky=$TMP/owed-flaky.git
  git init -q --bare "$flaky"
  : >"$TMP/flaky-count"
  cat >"$flaky/hooks/pre-receive" <<HOOK
#!/bin/sh
n=\$(cat "$TMP/flaky-count" 2>/dev/null || echo 0)
n=\$((n + 1))
printf '%s\n' "\$n" >"$TMP/flaky-count"
if [ "\$n" -le 2 ]; then
  echo 'failed' >&2
  exit 1
fi
exit 0
HOOK
  chmod +x "$flaky/hooks/pre-receive"
  OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 owed "$flaky" add "$(run_line "$APART_HEAD" 'runtest -j 4')"
  attempts=$(cat "$TMP/flaky-count" 2>/dev/null || echo 0)
  add_rc=$orc
  add_out=$(cat "$TMP/owed-out")
  owed "$flaky" check "$APART_HEAD" runtest
  if [ "$add_rc" = 0 ] && [ "$attempts" = 3 ] && [ "$orc" = 0 ] &&
     printf '%s\n' "$add_out" | grep -qF 'attempt 1/4' &&
     printf '%s\n' "$add_out" | grep -qF 'attempt 2/4'; then
    report 0 'publish retries transient non-auth remote rejections and admits the published record'
  else report 1 'publish retries transient non-auth remote rejections and admits the published record' \
    "add=$add_rc attempts=$attempts check=$orc; $add_out; $(cat "$TMP/owed-out")"; fi
  # Concurrent lease contention: another writer publishes a sibling record right before attempt 1's
  # push, triggering git's real --force-with-lease `(stale info)` rejection; attempt 2 re-reads the
  # ref and merges both lines.
  raced=$TMP/owed-raced.git
  git init -q --bare "$raced"
  sibling_line=$(run_line "$APART_HEAD" 'build @test/training/train-a -j 1')
  sibling_commit=$(printf 'owed-run record\n\n%s\n' "$sibling_line" | git -C "$R" commit-tree "$APART_HEAD^{tree}" -p "$APART_HEAD")
  : >"$TMP/raced-count"
  mkdir -p "$TMP/racegitbin"
  cat >"$TMP/racegitbin/git" <<FAKEGIT
#!/bin/sh
for a do
  case \$a in
    push)
      n=\$(cat "$TMP/raced-count" 2>/dev/null || echo 0)
      n=\$((n + 1))
      printf '%s\n' "\$n" >"$TMP/raced-count"
      if [ "\$n" -eq 1 ]; then
        "$GIT" -C "$R" push -q "$raced" "$sibling_commit:refs/owed-runs/$APART_HEAD"
      fi
      exec "$GIT" "\$@" ;;
  esac
done
exec "$GIT" "\$@"
FAKEGIT
  chmod +x "$TMP/racegitbin/git"
  raced_rc=0
  (cd "$R" && PATH=$TMP/racegitbin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$raced \
    OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 "$BASH" tools/owed-run.sh add "$(run_line "$APART_HEAD" 'runtest -j 4')") \
    >"$TMP/owed-out" 2>&1 || raced_rc=$?
  raced_out=$(cat "$TMP/owed-out")
  raced_attempts=$(cat "$TMP/raced-count" 2>/dev/null || echo 0)
  owed "$raced" check "$APART_HEAD" runtest @test/training/train-a
  if [ "$raced_rc" = 0 ] && [ "$raced_attempts" = 2 ] && [ "$orc" = 0 ] &&
     printf '%s\n' "$raced_out" | grep -qF 'stale info' &&
     [ "$(grep -c 'owed-run: admitted run' "$TMP/owed-out")" = 2 ]; then
    report 0 'publish retries lease contention by re-reading the ref and merging both records'
  else report 1 'publish retries lease contention by re-reading the ref and merging both records' \
    "add=$raced_rc attempts=$raced_attempts check=$orc; $raced_out; $(cat "$TMP/owed-out")"; fi
  # Exhaustion + exponential backoff: 2 retries with 1s initial backoff sleep 1s then 2s (3 attempts).
  always_fail=$TMP/owed-always-fail.git
  git init -q --bare "$always_fail"
  : >"$TMP/backoff-count"
  cat >"$always_fail/hooks/pre-receive" <<HOOK
#!/bin/sh
n=\$(cat "$TMP/backoff-count" 2>/dev/null || echo 0)
n=\$((n + 1))
printf '%s\n' "\$n" >"$TMP/backoff-count"
echo 'failed' >&2
exit 1
HOOK
  chmod +x "$always_fail/hooks/pre-receive"
  started=$SECONDS
  OCANNL_TOOL_OWED_RUN_PUSH_RETRIES=2 OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=1 \
    owed "$always_fail" add "$(run_line "$APART_HEAD" 'runtest -j 4')"
  took=$((SECONDS - started))
  bf_attempts=$(cat "$TMP/backoff-count" 2>/dev/null || echo 0)
  if [ "$orc" = 2 ] && [ "$bf_attempts" = 3 ] && [ "$took" -ge 2 ] &&
     grep -qF 'retrying in 1s' "$TMP/owed-out" &&
     grep -qF 'retrying in 2s' "$TMP/owed-out" &&
     grep -qF 'after 3 attempt(s)' "$TMP/owed-out"; then
    report 0 'publish bounds retries with exponential backoff and exits 2 when exhausted'
  else report 1 'publish bounds retries with exponential backoff and exits 2 when exhausted' \
    "exit=$orc attempts=$bf_attempts took=${took}s; $(cat "$TMP/owed-out")"; fi
  # Auth/authorization failures stop immediately on attempt 1 (zero retries).
  mkdir -p "$TMP/authgitbin"
  cat >"$TMP/authgitbin/git" <<FAKEGIT
#!/bin/sh
for a do
  case \$a in
    push)
      n=\$(cat "\$FAKE_PUSH_COUNT_FILE" 2>/dev/null || echo 0)
      n=\$((n + 1))
      printf '%s\n' "\$n" >"\$FAKE_PUSH_COUNT_FILE"
      if [ -n "\${FAKE_PUSH_FAIL_ONCE:-}" ] && [ "\$n" -gt 1 ]; then
        exec "$GIT" "\$@"
      fi
      printf '%s\n' "\$FAKE_PUSH_ERR" >&2
      exit 1 ;;
  esac
done
exec "$GIT" "\$@"
FAKEGIT
  chmod +x "$TMP/authgitbin/git"
  auth_bad=
  for auth_err in \
    "fatal: Authentication failed for 'https://github.com/lukstafi/ocannl-staging.git/'" \
    "git@github.com: Permission denied (publickey)." \
    "fatal: could not read Username for 'https://github.com': terminal prompts disabled" \
    "error: The requested URL returned error: 401" \
    "error: The requested URL returned error: 403" \
    "remote: Permission to lukstafi/ocannl-staging.git denied to bot."; do
    : >"$TMP/auth-count"
    arc=0
    (cd "$R" && PATH=$TMP/authgitbin:$TMP/gitbin:$SYS_PATH \
      FAKE_PUSH_COUNT_FILE=$TMP/auth-count FAKE_PUSH_ERR=$auth_err \
      OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 \
      "$BASH" tools/owed-run.sh add "$(run_line "$APART_HEAD" 'runtest -j 4')") \
      >"$TMP/owed-out" 2>&1 || arc=$?
    ac=$(cat "$TMP/auth-count" 2>/dev/null || echo 0)
    if [ "$arc" != 2 ] || [ "$ac" != 1 ] || ! grep -qF 'authentication/authorization failed (not retried)' "$TMP/owed-out"; then
      auth_bad+=" [$auth_err: exit=$arc attempts=$ac out=$(cat "$TMP/owed-out")]"
    fi
  done
  if [ -z "$auth_bad" ]; then
    report 0 'auth and authorization push failures stop immediately without retrying'
  else report 1 'auth and authorization push failures stop immediately without retrying' "$auth_bad"; fi
  # Negative control: a non-auth rejection whose SHA contains 401/403 still retries and succeeds.
  sha_repo=$TMP/owed-sha403.git
  git init -q --bare "$sha_repo"
  : >"$TMP/sha403-count"
  src=0
  (cd "$R" && PATH=$TMP/authgitbin:$TMP/gitbin:$SYS_PATH \
    FAKE_PUSH_COUNT_FILE=$TMP/sha403-count FAKE_PUSH_FAIL_ONCE=1 \
    FAKE_PUSH_ERR=" ! [remote rejected] 4030000000000000000000000000000000000401 -> refs/owed-runs/$APART_HEAD (failed)" \
    OCANNL_TOOL_OWED_RUN_URL=$sha_repo OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 \
    "$BASH" tools/owed-run.sh add "$(run_line "$APART_HEAD" 'runtest -j 4')") \
    >"$TMP/owed-out" 2>&1 || src=$?
  sc=$(cat "$TMP/sha403-count" 2>/dev/null || echo 0)
  if [ "$src" = 0 ] && [ "$sc" = 2 ]; then
    report 0 'a non-auth rejection containing 401/403 digits in a SHA still retries and succeeds'
  else report 1 'a non-auth rejection containing 401/403 digits in a SHA still retries and succeeds' \
    "exit=$src attempts=$sc; $(cat "$TMP/owed-out")"; fi
  # Invalid retry/backoff settings exit 2.
  cfg_bad=
  for cfg in 'RETRIES=-1' 'RETRIES=abc' 'RETRIES=08' 'BACKOFF=-1' 'BACKOFF=abc' 'BACKOFF=08'; do
    k=${cfg%%=*} v=${cfg#*=}
    crc=0
    (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$OWED_EMPTY \
      env "OCANNL_TOOL_OWED_RUN_PUSH_$k=$v" "$BASH" tools/owed-run.sh url) \
      >"$TMP/owed-out" 2>&1 || crc=$?
    [ "$crc" = 2 ] || cfg_bad+=" [$cfg: exit=$crc]"
  done
  if [ -z "$cfg_bad" ]; then
    report 0 'invalid push retry or backoff settings exit 2'
  else report 1 'invalid push retry or backoff settings exit 2' "$cfg_bad"; fi
  # Replacing a non-commit ref (blob): publish repairs it under the existing lease so waive/add can recover.
  repair_repo=$TMP/owed-repair-noncommit.git
  git init -q --bare "$repair_repo"
  repair_blob=$(printf 'corrupt non-commit ref\n' | git -C "$R" hash-object -w --stdin)
  git -C "$R" push -q -f "$repair_repo" "$repair_blob:refs/owed-runs/$APART_HEAD"
  owed "$repair_repo" check "$APART_HEAD" runtest
  bad_rc=$orc
  OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 owed "$repair_repo" waive --head "$APART_HEAD" --reason 'repair non-commit ref'
  waive_rc=$orc
  owed "$repair_repo" check "$APART_HEAD" runtest
  if [ "$bad_rc" = 1 ] && [ "$waive_rc" = 0 ] && [ "$orc" = 0 ] &&
     grep -qF 'admitted waiver' "$TMP/owed-out"; then
    report 0 'publish replaces a non-commit record ref under the existing lease'
  else report 1 'publish replaces a non-commit record ref under the existing lease' \
    "bad=$bad_rc waive=$waive_rc check=$orc; $(cat "$TMP/owed-out")"; fi
  # Record the process that owns the actual alarm, including on the alarm-and-exec subject.
  mkdir -p "$TMP/hanggitbin"
  cat >"$TMP/hanggitbin/perl" <<'FAKEPERL'
#!/bin/sh
if [ -n "${FAKE_SUPERVISOR_PID:-}" ]; then
  for a do
    if [ "$a" = "$FAKE_GIT_HANG" ]; then
      printf '%s\n' "$$" >"$FAKE_SUPERVISOR_PID"
      break
    fi
  done
fi
exec "$FAKE_REAL_PERL" "$@"
FAKEPERL
  # The leading Git process exits on TERM while its transport helper keeps the streams open.
  cat >"$TMP/hanggitbin/git" <<'FAKEGIT'
#!/bin/sh
for a do
  if [ "$a" = "$FAKE_GIT_HANG" ]; then
    [ -n "${FAKE_HELPER_PID:-}" ] || exec sleep 15
    perl -e '
      $SIG{TERM} = "IGNORE";
      my ($supervisor, $path) = @ARGV;
      open my $s, "<", $supervisor or die $!;
      my $owner = <$s>;
      die "missing alarm owner" unless $owner =~ /^[1-9][0-9]*\n$/;
      open my $f, ">", "$path.tmp" or die $!;
      print $f "$$\n";
      close $f or die $!;
      rename "$path.tmp", $path or die $!;
      kill "ALRM", int($owner) or die $!;
      sleep 30;
    ' "$FAKE_SUPERVISOR_PID" "$FAKE_HELPER_PID" &
    exec sleep 30
  fi
done
exec "$FAKE_REAL_GIT" "$@"
FAKEGIT
  chmod +x "$TMP/hanggitbin/git" "$TMP/hanggitbin/perl"
  real_perl=$(command -v perl)
  started=$SECONDS
  hang_rc=0
  (cd "$R" && PATH=$TMP/hanggitbin:$TMP/gitbin:$SYS_PATH \
    FAKE_GIT_HANG=ls-remote FAKE_HELPER_PID= FAKE_SUPERVISOR_PID= \
    FAKE_REAL_GIT=$GIT FAKE_REAL_PERL=$real_perl \
    OCANNL_TOOL_OWED_RUN_FETCH_CAP=1 OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL \
    "$BASH" tools/owed-run.sh check "$APART_HEAD" runtest) >"$TMP/owed-out" 2>&1 || hang_rc=$?
  if [ "$hang_rc" = 3 ] && [ "$((SECONDS - started))" -lt 5 ] &&
     grep -qF 'could not be read within 1s: unreadable' "$TMP/owed-out"; then
    report 0 'the real FETCH_CAP stops a hanging ls-remote and check returns exit 3'
  else
    report 1 'the real FETCH_CAP stops a hanging ls-remote and check returns exit 3' \
      "exit=$hang_rc took=$((SECONDS - started))s; $(cat "$TMP/owed-out")"
  fi
  for verb in ls-remote fetch; do
    pidfile=$TMP/hang-$verb.pid
    started=$SECONDS
    hang_rc=0
    (cd "$R" && PATH=$TMP/hanggitbin:$TMP/gitbin:$SYS_PATH \
      FAKE_GIT_HANG=$verb FAKE_HELPER_PID=$pidfile FAKE_SUPERVISOR_PID=$TMP/supervisor-$verb.pid \
      FAKE_REAL_GIT=$GIT FAKE_REAL_PERL=$real_perl \
      OCANNL_TOOL_OWED_RUN_FETCH_CAP=20 OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL \
      "$BASH" tools/owed-run.sh check "$APART_HEAD" runtest) >"$TMP/owed-out" 2>&1 || hang_rc=$?
    took=$((SECONDS - started))
    case $verb in ls-remote) action=read ;; fetch) action=fetched ;; esac
    claim="a hanging $verb returns exit 3 after the alarm and kills its ready TERM-resistant helper"
    helper=missing
    if [ -s "$pidfile" ]; then
      IFS= read -r pid <"$pidfile"
      for ((tick=0; tick<20; tick++)); do
        helper=$(ps -p "$pid" -o stat= 2>/dev/null)
        # An exited orphan may briefly remain a zombie until its new parent reaps it.
        case $helper in '' | Z*) break ;; esac
        sleep 0.05
      done
    fi
    if [ "$hang_rc" = 3 ] && [ "$took" -lt 20 ] &&
       grep -qF "could not be $action within 20s: unreadable" "$TMP/owed-out" &&
       { [ -z "$helper" ] || [[ $helper = Z* ]]; }; then
      report 0 "$claim"
    else
      report 1 "$claim" "exit=$hang_rc took=${took}s helper=${helper:-gone}; $(cat "$TMP/owed-out")"
    fi
    cleanup_fixture
  done
fi

owed_record_leg() {
  if ! fixture owed-record || ! git -C "$R" checkout -q side; then
    harness_abandon 'could not create the fleet hook checkout'
    return
  fi
  hook=$(sed -n 's/^owed-record //p' "$HERE/../.github/fleet-leg")
  if ! cp "$HERE/../$hook" "$R/tools/" || ! commit_on side; then
    harness_abandon 'could not commit the fleet hook on the fixture head'
    return
  fi
  hook_head=$(git -C "$R" rev-parse HEAD)
  hook_url=$TMP/owed-record.git
  git init -q --bare "$hook_url" || { harness_abandon 'could not create the record repository'; return; }
  leg_record() { # LAST_RUN LEG_RECORD OBSERVED_SHA [RECEIPT_DIR]
    hrc=0
    (
      cd "$R" || exit 2
      if [ $# -ge 4 ]; then
        PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$hook_url FAKE_LAST_RUN=$1 \
          FLEET_LEG_RECEIPT_DIR=$4 "./$hook" "$2" fixture-request "$3"
      else
        PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$hook_url FAKE_LAST_RUN=$1 \
          "./$hook" "$2" fixture-request "$3"
      fi
    ) >"$TMP/hook-out" 2>&1 || hrc=$?
  }
  hook_skip() { # LABEL EXPECTED: a refusal or ineligible skip leaves the remote ref absent
    if [ "$hrc" = 0 ] && grep -qF "$2" "$TMP/hook-out" &&
       [ -z "$(git -C "$R" ls-remote "$hook_url" "refs/owed-runs/$hook_head")" ]; then
      report 0 "$1"
    else report 1 "$1" "exit $hrc; $(cat "$TMP/hook-out")"; fi
  }
  hook_ineligible() { # LABEL EXPECTED: ineligible leg is distinguished from a broken receipt binding
    if [ "$hrc" = 0 ] && grep -qF 'ineligible leg:' "$TMP/hook-out" && grep -qF "$2" "$TMP/hook-out" &&
       ! grep -qF 'record refused' "$TMP/hook-out" && ! grep -qF 'does not match' "$TMP/hook-out" &&
       [ -z "$(git -C "$R" ls-remote "$hook_url" "refs/owed-runs/$hook_head")" ]; then
      report 0 "$1"
    else report 1 "$1" "exit $hrc; $(cat "$TMP/hook-out")"; fi
  }
  hook_refused() { # LABEL EXPECTED: broken binding or refusal prints record refused
    if [ "$hrc" = 0 ] && grep -qF 'record refused' "$TMP/hook-out" && grep -qF "$2" "$TMP/hook-out" &&
       [ -z "$(git -C "$R" ls-remote "$hook_url" "refs/owed-runs/$hook_head")" ]; then
      report 0 "$1"
    else report 1 "$1" "exit $hrc; $(cat "$TMP/hook-out")"; fi
  }
  hook_no_receipt() { # LABEL: unset FLEET_LEG_RECEIPT_DIR logs no receipt registered and never falls back to last
    if [ "$hrc" = 0 ] &&
       grep -qF 'owed-run: recorded nothing (no receipt registered for this leg)' "$TMP/hook-out" &&
       ! grep -qF 'record refused' "$TMP/hook-out" && ! grep -qF 'does not match' "$TMP/hook-out" &&
       [ -z "$(git -C "$R" ls-remote "$hook_url" "refs/owed-runs/$hook_head")" ]; then
      report 0 "$1"
    else report 1 "$1" "exit $hrc; $(cat "$TMP/hook-out")"; fi
  }
  alias=@test/training/train-a
  leg_cmd="build --no-buffer $alias -j 1 -j 4"
  last_run=$(rundir leg-good 0 '' cc "$leg_cmd" "$hook_head")
  leg_path="$TMP/current leg"
  other_path="$TMP/earlier leg"
  touch "$leg_path" "$other_path"
  printf '%s\n' "build $alias -j 1" >"$last_run/fleet-leg-command"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_refused 'a receipt without a fleet invocation path is refused' "does not match this fleet leg's run record"
  printf '%s\n' "$other_path" >"$last_run/fleet-leg-run-record"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_refused 'an earlier receipt for the same head and targets cannot stand for this leg' "does not match this fleet leg's run record"
  printf '%s\n' "$leg_path" >"$last_run/fleet-leg-run-record"
  leg_record "$last_run" "$leg_path" "$(git -C "$R" rev-parse HEAD^)" "$last_run"
  hook_refused 'a matching invocation path cannot stand for a different observed head' 'is for a different head than the fleet leg observed'
  printf '%s\n' "build $alias @a/runtest-first" >"$last_run/fleet-leg-command"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_ineligible 'a mixed first-tier request with an eligible effective command is logged as an ineligible leg' 'did not request an owed-run command'
  printf '%s\n' "--targets-file $TMP/list build" >"$last_run/fleet-leg-command"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_ineligible 'a targets file with an eligible effective command is logged as an ineligible leg' 'did not request an owed-run command'
  rm -f "$last_run/fleet-leg-command"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_refused 'a cc receipt missing fleet-leg-command is refused' 'missing fleet-leg-command'
  printf 'non-canonical-cc-invocation\n' >"$last_run/fleet-leg-ineligible"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_ineligible 'a cc receipt marked ineligible (non-canonical syntax) is logged as an ineligible leg' 'explicit spaced --expect-backend cc'
  rm -f "$last_run/fleet-leg-ineligible"
  printf '%s\n' 'build @test/training/train-b' >"$last_run/fleet-leg-command"
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_refused 'a receipt for different targets cannot stand for this leg' "does not cover the fleet leg's requested targets"
  printf '%s\n' "build $alias -j 1" >"$last_run/fleet-leg-command"
  gpu_run=$(rundir leg-gpu 0 '' cuda "build @test/operations/runtest-focused" "$hook_head")
  focused_run=$(rundir leg-focused-cc 0 '' cc "build @test/operations/runtest-focused" "$hook_head")
  dirty_run=$(rundir leg-dirty 0 ' M x.ml' cc "build $alias" "$hook_head")
  printf '%s\n' "$leg_path" >"$gpu_run/fleet-leg-run-record"
  printf '%s\n' "$leg_path" >"$focused_run/fleet-leg-run-record"
  printf '%s\n' 'build @test/operations/runtest-focused' >"$focused_run/fleet-leg-command"
  cp "$last_run/fleet-leg-run-record" "$last_run/fleet-leg-command" "$dirty_run/"
  leg_record "$last_run" "$leg_path" "$hook_head" "$gpu_run"
  hook_ineligible 'a matching non-cc receipt via FLEET_LEG_RECEIPT_DIR is logged as an ineligible leg' 'was not run with --expect-backend cc'
  leg_record "$last_run" "$leg_path" "$hook_head" "$focused_run"
  hook_ineligible 'a matching focused cc receipt via FLEET_LEG_RECEIPT_DIR is logged as an ineligible leg' 'did not request an owed-run command'
  leg_record "$last_run" "$leg_path" "$hook_head" "$dirty_run"
  hook_refused 'a dirty receipt is refused with hook exit zero' 'ran a dirty checkout'
  # Stale receipt under the same SHA via FLEET_LEG_RECEIPT_DIR must refuse and never fall back to a matching last.
  stale_same_sha=$(rundir leg-stale-same-sha 0 '' cc "$leg_cmd" "$hook_head")
  printf '%s\n' "$other_path" >"$stale_same_sha/fleet-leg-run-record"
  printf '%s\n' "build $alias -j 1" >"$stale_same_sha/fleet-leg-command"
  leg_record "$last_run" "$leg_path" "$hook_head" "$stale_same_sha"
  hook_refused 'a stale receipt under the same SHA via FLEET_LEG_RECEIPT_DIR refuses without falling back to last' "does not match this fleet leg's run record"
  # Without FLEET_LEG_RECEIPT_DIR (e.g. dune, benchmarks, repeat/fresh), leg-record never falls back to paths run last.
  leg_record "$stale_same_sha" "$leg_path" "$hook_head"
  hook_no_receipt 'unset FLEET_LEG_RECEIPT_DIR with an unrelated last run logs no receipt registered instead of record refused'
  leg_record "$last_run" "$leg_path" "$hook_head"
  hook_no_receipt 'unset FLEET_LEG_RECEIPT_DIR does not fall back to a matching paths run last'
  leg_record "$last_run" "$leg_path" "$hook_head" "$TMP/no-such-receipt-dir"
  hook_refused 'a missing FLEET_LEG_RECEIPT_DIR refuses without falling back to last' 'no run directory'
  leg_record "$last_run" "$leg_path" "$hook_head" last
  hook_refused 'a relative FLEET_LEG_RECEIPT_DIR refuses without resolving last' 'FLEET_LEG_RECEIPT_DIR must be a single-line absolute path'
  leg_record "$last_run" "$leg_path" "$hook_head" ''
  hook_refused 'an explicitly empty FLEET_LEG_RECEIPT_DIR refuses without falling back to last' 'FLEET_LEG_RECEIPT_DIR must be a single-line absolute path'
  last x.ml
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_refused 'a dirty checkout cannot publish a clean receipt' 'the fleet worktree is dirty'
  git -C "$R" checkout -- x.ml
  git -C "$R" push -q "$hook_url" "$hook_head:refs/heads/master" ||
    { harness_abandon 'could not publish the already-merged control head'; return; }
  leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  hook_skip 'a head already on the record repository master leaves no record ref' "recorded nothing (head is on master at $hook_url)"
  if ! git -C "$R" push -q -f "$hook_url" "$hook_head^:refs/heads/master" ||
     ! git -C "$R" update-ref refs/remotes/origin/master "$hook_head"; then
    harness_abandon 'could not put the control head ahead of the record repository master'
    return
  fi
  # Private OCANNL_TOOL_TEST_RUNS receipt via FLEET_LEG_RECEIPT_DIR publishes even when last is stale/unrelated.
  priv_url=$TMP/owed-record-priv.git
  git init -q --bare "$priv_url" || { harness_abandon 'could not create private record repository'; return; }
  git -C "$R" push -q "$priv_url" "$hook_head^:refs/heads/master" ||
    { harness_abandon 'could not seed private record repository master'; return; }
  priv_run=$(rundir leg-private 0 '' cc "$leg_cmd" "$hook_head")
  printf '%s\n' "$leg_path" >"$priv_run/fleet-leg-run-record"
  printf '%s\n' "build $alias -j 1" >"$priv_run/fleet-leg-command"
  saved_hook_url=$hook_url
  hook_url=$priv_url
  OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 leg_record "$stale_same_sha" "$leg_path" "$hook_head" "$priv_run"
  hook_url=$saved_hook_url
  priv_host=$(hostname -s 2>/dev/null || hostname)
  owed "$priv_url" check "$hook_head" "$alias"
  if [ "$hrc" = 0 ] && [ "$orc" = 0 ] &&
     grep -qF "($priv_host:$priv_run, writer=leg:$priv_host)" "$TMP/owed-out"; then
    report 0 'FLEET_LEG_RECEIPT_DIR publishes a receipt from private state without reading last'
  else report 1 'FLEET_LEG_RECEIPT_DIR publishes a receipt from private state without reading last' \
    "hook=$hrc ($(cat "$TMP/hook-out")); check=$orc ($(cat "$TMP/owed-out"))"; fi
  # Simulate t1854: one transient `[remote rejected] ... (failed)` rejection on the fleet hook's push.
  : >"$TMP/hook-push-count"
  cat >"$hook_url/hooks/pre-receive" <<HOOK
#!/bin/sh
n=\$(cat "$TMP/hook-push-count" 2>/dev/null || echo 0)
n=\$((n + 1))
printf '%s\n' "\$n" >"$TMP/hook-push-count"
if [ "\$n" -eq 1 ]; then
  echo 'failed' >&2
  exit 1
fi
exit 0
HOOK
  chmod +x "$hook_url/hooks/pre-receive"
  OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 leg_record "$last_run" "$leg_path" "$hook_head" "$last_run"
  rm -f "$hook_url/hooks/pre-receive"
  hook_attempts=$(cat "$TMP/hook-push-count" 2>/dev/null || echo 0)
  merge_side || { harness_abandon 'could not merge the published head into the fixture base'; return; }
  printf '%s\n' "$alias" >"$TMP/hook-train-name"
  OCANNL_TOOL_OWED_RUN_URL=$hook_url FAKE_TRAIN_N=1 FAKE_TRAIN_NAMES=$TMP/hook-train-name run "$TMP/dunebin"
  leg_host=$(hostname -s 2>/dev/null || hostname)
  admission="merge-build-check:   owed-run: admitted run of '$leg_cmd' for ${hook_head:0:8}"
  if [ "$hrc" = 0 ] && [ "$hook_attempts" = 2 ] && [ "$rc" = 0 ] &&
     grep -qxF "$admission ($leg_host:$last_run, writer=leg:$leg_host)" "$TMP/out"; then
    report 0 'the fleet hook retries a transient remote rejection and the merge gate admits its record'
  else report 1 'the fleet hook retries a transient remote rejection and the merge gate admits its record' \
    "hook exit $hrc attempts=$hook_attempts: $(cat "$TMP/hook-out"); merge gate exit $rc: $(cat "$TMP/out")"; fi
}
harness_leg_run 'the fleet hook publishes only eligible receipts from its own leg #owed-record' owed_record_leg

# Dedicated block for gh-ocannl-2775: owed-run.sh check usage and cmd-cover subcommand.
if harness_leg 'owed-run.sh check prints NEED vocabulary on missing args and cmd-cover exposes the command allowlist #owed'; then
  R=$APART
  need_usage_ok() {
    local desc=$1 rc_got=$2 out=$3 need_list= framed miss= tok
    if [ "$rc_got" != 2 ]; then
      report 1 "$desc" "exit $rc_got (want 2): $out"
      return
    fi
    case $out in
      *'usage: tools/owed-run.sh check HEAD NEED... (NEED: '*?*')'*)
        need_list=${out#*'usage: tools/owed-run.sh check HEAD NEED... (NEED: '}
        need_list=${need_list%%')'*} ;;
    esac
    if [ -z "$need_list" ]; then
      report 1 "$desc" "missing usage/NEED list; output: $out"
      return
    fi
    framed=" | $need_list | "
    for tok in \
      'runtest' 'train' '@test/training/train-NAME' \
      'slow' '@<DIR>/slow-<NAME>' \
      'linux:harnesses' 'linux:member:<MEMBER>' 'linux:@<DIR>/runtest-<NAME>'; do
      case $framed in
        *" | $tok | "*) ;;
        *) miss="$miss $tok" ;;
      esac
    done
    if [ -z "$miss" ]; then report 0 "$desc"
    else report 1 "$desc" "missing:$miss; output: $out"; fi
  }
  owed "$OWED_EMPTY" check
  need_usage_ok 'bare owed-run.sh check exits 2 with check HEAD NEED... usage and NEED vocabulary' \
    "$orc" "$(cat "$TMP/owed-out")"
  owed "$OWED_EMPTY" check "$APART_HEAD"
  need_usage_ok 'owed-run.sh check HEAD with no NEED exits 2 with check HEAD NEED... usage and NEED vocabulary' \
    "$orc" "$(cat "$TMP/owed-out")"

  cc_bad=
  for case_spec in \
    'runtest|runtest' \
    'runtest -j 4|runtest' \
    'build @runtest -j 4|runtest' \
    'build @runtest @train -j 4|runtest train' \
    'build @train -j 1|train' \
    'build --no-buffer @test/training/train-bigram -j 1|@test/training/train-bigram'; do
    cc_in=${case_spec%%|*}
    cc_want=${case_spec#*|}
    owed "$OWED_EMPTY" cmd-cover "$cc_in"
    cc_got=$(cat "$TMP/owed-out")
    if [ "$orc" != 0 ] || [ "$cc_got" != "$cc_want" ]; then
      cc_bad="$cc_bad [$cc_in -> rc=$orc out='$cc_got' want='$cc_want']"
    fi
  done
  if [ -z "$cc_bad" ]; then
    report 0 'owed-run.sh cmd-cover accepts FULL and TRAIN commands and prints their coverage'
  else
    report 1 'owed-run.sh cmd-cover accepts FULL and TRAIN commands and prints their coverage' "$cc_bad"
  fi

  cc_neg_bad=
  for cc_in in \
    'build @test/operations/runtest-focused' \
    'build @check' \
    'build --build-dir=_b @runtest' \
    '' \
    $'runtest\n-j 4'; do
    owed "$OWED_EMPTY" cmd-cover "$cc_in"
    cc_got=$(cat "$TMP/owed-out")
    if [ "$orc" != 1 ] || [ -n "$cc_got" ]; then
      cc_neg_bad="$cc_neg_bad [$cc_in -> rc=$orc out='$cc_got']"
    fi
  done
  if [ -z "$cc_neg_bad" ]; then
    report 0 'owed-run.sh cmd-cover rejects filtered, fresh, empty, and multiline commands with exit 1'
  else
    report 1 'owed-run.sh cmd-cover rejects filtered, fresh, empty, and multiline commands with exit 1' "$cc_neg_bad"
  fi

  owed "$OWED_EMPTY" cmd-cover
  cc_rc0=$orc cc_out0=$(cat "$TMP/owed-out")
  owed "$OWED_EMPTY" cmd-cover runtest extra
  cc_rc2=$orc cc_out2=$(cat "$TMP/owed-out")
  if [ "$cc_rc0" = 2 ] && [ "$cc_rc2" = 2 ] &&
     grep -qF 'cmd-cover: expected one CMD' <<<"$cc_out0" &&
     grep -qF 'cmd-cover: expected one CMD' <<<"$cc_out2"; then
    report 0 'owed-run.sh cmd-cover exits 2 with arity diagnostic on wrong argument counts'
  else
    report 1 'owed-run.sh cmd-cover exits 2 with arity diagnostic on wrong argument counts' \
      "0-arg=$cc_rc0 ($cc_out0); 2-arg=$cc_rc2 ($cc_out2)"
  fi
fi

# Dedicated block for gh-ocannl-2776: slow-only and superset owed-run records, check NEEDs,
# leg-record superset publication, and fail-closed refusals.
if harness_leg 'slow-only and superset owed-run commands, check NEEDs, leg-record, and fail-closed refusals #owed-slow'; then
  R=$APART

  # 1. cmd-cover admissions for slow-only and FULL/TRAIN+slow supersets.
  slow_cc_bad=
  for case_spec in \
    'build @slow -j 4|slow' \
    'build @test/training/slow-cifar_conv -j 4|@test/training/slow-cifar_conv' \
    'build --no-buffer @test/operations/slow-autotune_mma_companion-tf32 @test/gpt2/slow-gpt2_dry_run -j 4|@test/operations/slow-autotune_mma_companion-tf32 @test/gpt2/slow-gpt2_dry_run' \
    'build @runtest @test/operations/slow-tune_ship_arm -j 4|runtest @test/operations/slow-tune_ship_arm' \
    'build @runtest @train @test/operations/slow-autotune_arm_containment @test/operations/slow-tune_ship_arm -j 4|runtest train @test/operations/slow-autotune_arm_containment @test/operations/slow-tune_ship_arm' \
    'build @runtest @train @slow -j 4|runtest train slow' \
    'build @train @test/training/slow-cifar_conv -j 1|train @test/training/slow-cifar_conv' \
    'build @test/training/train-bigram @test/training/slow-cifar_conv -j 1|@test/training/train-bigram @test/training/slow-cifar_conv'; do
    sc_in=${case_spec%%|*}
    sc_want=${case_spec#*|}
    owed "$OWED_EMPTY" cmd-cover "$sc_in"
    sc_got=$(cat "$TMP/owed-out")
    if [ "$orc" != 0 ] || [ "$sc_got" != "$sc_want" ]; then
      slow_cc_bad="$slow_cc_bad [$sc_in -> rc=$orc out='$sc_got' want='$sc_want']"
    fi
  done
  if [ -z "$slow_cc_bad" ]; then
    report 0 'cmd-cover admits slow-only runs and FULL/TRAIN supersets with @slow or @<dir>/slow-<name>'
  else
    report 1 'cmd-cover admits slow-only runs and FULL/TRAIN supersets with @slow or @<dir>/slow-<name>' "$slow_cc_bad"
  fi

  # 2. Fail-closed cmd-cover refusals (one probe per disallowed shape).
  slow_refuse_bad=
  for sc_in in \
    'build @runtest @test/operations/runtest-x -j 4' \
    'build @test/training/slow-cifar_conv @test/operations/runtest-x -j 4' \
    'build @runtest @train @slow --force' \
    'build @test/training/slow-cifar_conv --force' \
    'build @test/training/slow-cifar_conv --filter foo' \
    'build --build-dir=_b @slow' \
    'build @slow --build-dir=/tmp/--no-buffer' \
    'build @slow --build-dir=/tmp/-j 4' \
    'runtest --build-dir=/tmp/--no-buffer' \
    'runtest --build-dir=/tmp/-j 4' \
    'runtest @slow' \
    'runtest @test/training/slow-cifar_conv' \
    'build @test/operations/slow' \
    'build @slow-cifar_conv' \
    'build @test/training/slow-' \
    'build @test/slow-a/b' \
    'build @./slow-a' \
    'build @../slow-a' \
    'build @test/./slow-a' \
    'build @test//slow-a' \
    'build @/slow-a' \
    'build @@test/training/slow-cifar_conv' \
    'build @test/training/slow-a.b' \
    'build @test/training/slow-*' \
    "build '@slow'" \
    'build @slow -j'; do
    owed "$OWED_EMPTY" cmd-cover "$sc_in"
    sc_got=$(cat "$TMP/owed-out")
    if [ "$orc" != 1 ] || [ -n "$sc_got" ]; then
      slow_refuse_bad="$slow_refuse_bad [$sc_in -> rc=$orc out='$sc_got']"
    fi
  done
  if [ -z "$slow_refuse_bad" ]; then
    report 0 'cmd-cover refuses extra runtest- targets, --force, filters, --build-dir, runtest @slow, and non-canonical slow targets'
  else
    report 1 'cmd-cover refuses extra runtest- targets, --force, filters, --build-dir, runtest @slow, and non-canonical slow targets' "$slow_refuse_bad"
  fi

  # 3. Record + check for a slow-only named run.
  slow_only_repo=$TMP/owed-slow-only.git
  git init -q --bare "$slow_only_repo"
  slow_cmd='build --no-buffer @test/training/slow-cifar_conv @test/operations/slow-autotune_mma_companion-tf32 -j 4'
  owed "$slow_only_repo" record "$(rundir slow-only 0 '' cc "$slow_cmd")" --print
  slow_line=$(cat "$TMP/owed-out")
  slow_print_rc=$orc
  owed "$slow_only_repo" add "$slow_line"
  slow_add_rc=$orc
  owed "$slow_only_repo" check "$APART_HEAD" @test/training/slow-cifar_conv @test/operations/slow-autotune_mma_companion-tf32
  slow_hit_rc=$orc slow_hit_out=$(cat "$TMP/owed-out")
  owed "$slow_only_repo" check "$APART_HEAD" @test/training/slow-mnist_conv
  slow_other_rc=$orc slow_other_out=$(cat "$TMP/owed-out")
  owed "$slow_only_repo" check "$APART_HEAD" slow
  slow_agg_rc=$orc slow_agg_out=$(cat "$TMP/owed-out")
  owed "$slow_only_repo" check "$APART_HEAD" runtest
  slow_runtest_rc=$orc slow_runtest_out=$(cat "$TMP/owed-out")
  if [ "$slow_print_rc" = 0 ] && [ "$slow_add_rc" = 0 ] &&
     [[ $slow_line == "owed-run: v2 run head=$APART_HEAD writer=record exit=0 clean=yes backend=cc source="*":$TMP/runs/slow-only cmd=$slow_cmd" ]] &&
     [ "$slow_hit_rc" = 0 ] && grep -qF "admitted run of '$slow_cmd'" <<<"$slow_hit_out" &&
     [ "$slow_other_rc" = 1 ] && grep -qF 'covers no run of: @test/training/slow-mnist_conv' <<<"$slow_other_out" &&
     [ "$slow_agg_rc" = 1 ] && grep -qF 'covers no run of: slow' <<<"$slow_agg_out" &&
     [ "$slow_runtest_rc" = 1 ] && grep -qF 'covers no run of: runtest' <<<"$slow_runtest_out"; then
    report 0 'slow-only named record admits its named slow aliases and refuses unrun slow, aggregate slow, and runtest NEEDs'
  else
    report 1 'slow-only named record admits its named slow aliases and refuses unrun slow, aggregate slow, and runtest NEEDs' \
      "print=$slow_print_rc add=$slow_add_rc hit=$slow_hit_rc other=$slow_other_rc agg=$slow_agg_rc rt=$slow_runtest_rc; $slow_line"
  fi

  # 4. Record + check for a slow-only aggregate (@slow) run.
  slow_agg_repo=$TMP/owed-slow-agg.git
  git init -q --bare "$slow_agg_repo"
  owed "$slow_agg_repo" record "$(rundir slow-agg 0 '' cc 'build @slow -j 4')"
  agg_rec_rc=$orc
  owed "$slow_agg_repo" check "$APART_HEAD" slow @test/training/slow-cifar_conv @test/operations/slow-tune_ship_arm
  agg_hit_rc=$orc agg_hit_out=$(cat "$TMP/owed-out")
  owed "$slow_agg_repo" check "$APART_HEAD" runtest
  agg_rt_rc=$orc
  if [ "$agg_rec_rc" = 0 ] && [ "$agg_hit_rc" = 0 ] && grep -qF "admitted run of 'build @slow -j 4'" <<<"$agg_hit_out" &&
     [ "$agg_rt_rc" = 1 ]; then
    report 0 'build @slow record admits NEED slow and every @<dir>/slow-<name> while refusing runtest'
  else
    report 1 'build @slow record admits NEED slow and every @<dir>/slow-<name> while refusing runtest' \
      "rec=$agg_rec_rc hit=$agg_hit_rc rt=$agg_rt_rc; $agg_hit_out"
  fi

  # 5. Superset FULL/TRAIN + named slow aliases record (d8-ctx/e4/f3/t2802 shape).
  superset_repo=$TMP/owed-superset.git
  git init -q --bare "$superset_repo"
  sup_cmd='build @runtest @train @test/operations/slow-autotune_arm_containment @test/operations/slow-tune_ship_arm -j 4'
  owed "$superset_repo" record "$(rundir sup-named 0 '' cc "$sup_cmd")"
  sup_rec_rc=$orc
  owed "$superset_repo" check "$APART_HEAD" runtest train @test/training/train-bigram \
    @test/operations/slow-autotune_arm_containment @test/operations/slow-tune_ship_arm
  sup_hit_rc=$orc sup_hit_out=$(cat "$TMP/owed-out")
  owed "$superset_repo" check "$APART_HEAD" runtest @test/operations/slow-other
  sup_miss_rc=$orc sup_miss_out=$(cat "$TMP/owed-out")
  if [ "$sup_rec_rc" = 0 ] && [ "$sup_hit_rc" = 0 ] && grep -qF "admitted run of '$sup_cmd'" <<<"$sup_hit_out" &&
     [ "$sup_miss_rc" = 1 ] && grep -qF 'covers no run of: @test/operations/slow-other' <<<"$sup_miss_out"; then
    report 0 'FULL/TRAIN superset with named slow- aliases admits runtest, train, and named slow NEEDs while refusing unrun slow NEEDs'
  else
    report 1 'FULL/TRAIN superset with named slow- aliases admits runtest, train, and named slow NEEDs while refusing unrun slow NEEDs' \
      "rec=$sup_rec_rc hit=$sup_hit_rc miss=$sup_miss_rc; $sup_hit_out; $sup_miss_out"
  fi

  # 6. Superset FULL/TRAIN + @slow record (y4 shape), plus FULL/TRAIN alone never covers slow,
  #    and union of separate runtest + slow records admits both.
  sup_all_repo=$TMP/owed-superset-all.git
  git init -q --bare "$sup_all_repo"
  owed "$sup_all_repo" record "$(rundir sup-all 0 '' cc 'build @runtest @train @slow -j 4')"
  sup_all_rec_rc=$orc
  owed "$sup_all_repo" check "$APART_HEAD" runtest train slow @test/training/train-bigram @test/training/slow-cifar_conv
  sup_all_hit_rc=$orc
  owed "$OWED_FULL" check "$APART_HEAD" slow
  full_no_slow=$orc
  owed "$OWED_FULL" check "$APART_HEAD" @test/training/slow-cifar_conv
  full_no_slow_alias=$orc
  owed "$slow_only_repo" record "$(rundir slow-union-rt 0 '' cc 'runtest -j 4')"
  union_rt_rc=$orc
  owed "$slow_only_repo" check "$APART_HEAD" runtest @test/training/slow-cifar_conv
  union_check_rc=$orc union_check_out=$(cat "$TMP/owed-out")
  if [ "$sup_all_rec_rc" = 0 ] && [ "$sup_all_hit_rc" = 0 ] &&
     [ "$full_no_slow" = 1 ] && [ "$full_no_slow_alias" = 1 ] &&
     [ "$union_rt_rc" = 0 ] && [ "$union_check_rc" = 0 ] &&
     [ "$(grep -c 'owed-run: admitted run' <<<"$union_check_out")" = 2 ]; then
    report 0 'FULL/TRAIN superset with @slow admits all; FULL/TRAIN alone refuses slow; union of runtest + slow records admits both'
  else
    report 1 'FULL/TRAIN superset with @slow admits all; FULL/TRAIN alone refuses slow; union of runtest + slow records admits both' \
      "rec=$sup_all_rec_rc hit=$sup_all_hit_rc no_slow=$full_no_slow/$full_no_slow_alias union=$union_rt_rc/$union_check_rc"
  fi

  # 7. Record refuses dirty, failed, non-cc slow-only runs and extra-target supersets.
  srec_bad=
  for probe in \
    'slow-dirty|0| M x.ml|cc|build @test/training/slow-cifar_conv -j 4' \
    'slow-fail|1||cc|build @test/training/slow-cifar_conv -j 4' \
    'slow-gpu|0||metal|build @test/training/slow-cifar_conv -j 4' \
    'sup-runtest|0||cc|build @runtest @test/operations/slow-a @test/operations/runtest-x -j 4' \
    'sup-force|0||cc|build @runtest @train @slow --force'; do
    IFS='|' read -r sn se sd sb sc <<<"$probe"
    owed "$superset_repo" record "$(rundir "$sn" "$se" "$sd" "$sb" "$sc")"
    [ "$orc" = 2 ] && ! grep -q published "$TMP/owed-out" || srec_bad="$srec_bad [$sn: rc=$orc out=$(cat "$TMP/owed-out")]"
  done
  if [ -z "$srec_bad" ]; then
    report 0 'record refuses dirty, failed, non-cc slow-only runs and supersets with extra runtest- or --force'
  else
    report 1 'record refuses dirty, failed, non-cc slow-only runs and supersets with extra runtest- or --force' "$srec_bad"
  fi

  # 8. check rejects malformed slow NEEDs with exit 2.
  sneed_bad=
  for bad_need in \
    '@slow' \
    '@test/operations/slow' \
    '@test/operations/slow-' \
    '@slow-cifar_conv' \
    '@test/slow-a/b' \
    '@./slow-a' \
    '@../slow-a' \
    '@test//slow-a' \
    '@@test/training/slow-cifar_conv' \
    '@test/training/slow-a.b'; do
    owed "$sup_all_repo" check "$APART_HEAD" "$bad_need"
    [ "$orc" = 2 ] && grep -qF "unknown NEED '$bad_need'" "$TMP/owed-out" ||
      sneed_bad="$sneed_bad [$bad_need: rc=$orc out=$(cat "$TMP/owed-out")]"
  done
  if [ -z "$sneed_bad" ]; then
    report 0 'check rejects malformed slow NEEDs with exit 2'
  else
    report 1 'check rejects malformed slow NEEDs with exit 2' "$sneed_bad"
  fi

  # 9. Cross-kind isolation: linux-shell never covers slow, and slow run never covers linux:*.
  iso_repo=$TMP/owed-slow-iso.git
  git init -q --bare "$iso_repo"
  owed "$iso_repo" add "owed-run: v2 linux-shell head=$APART_HEAD writer=record exit=0 clean=yes os=Linux source=box:/r targets=harnesses"
  iso_add_rc=$orc
  owed "$iso_repo" check "$APART_HEAD" linux:harnesses
  iso_ls_pos=$orc
  owed "$iso_repo" check "$APART_HEAD" @test/training/slow-cifar_conv
  iso_ls_slow=$orc iso_ls_slow_out=$(cat "$TMP/owed-out")
  owed "$sup_all_repo" check "$APART_HEAD" linux:harnesses
  iso_run_linux=$orc iso_run_linux_out=$(cat "$TMP/owed-out")
  if [ "$iso_add_rc" = 0 ] && [ "$iso_ls_pos" = 0 ] &&
     [ "$iso_ls_slow" = 1 ] && grep -qF 'covers no run of: @test/training/slow-cifar_conv' <<<"$iso_ls_slow_out" &&
     [ "$iso_run_linux" = 1 ] && grep -qF 'covers no run of: linux:harnesses' <<<"$iso_run_linux_out"; then
    report 0 'linux-shell records never cover slow NEEDs and slow run records never cover linux:* NEEDs'
  else
    report 1 'linux-shell records never cover slow NEEDs and slow run records never cover linux:* NEEDs' \
      "add=$iso_add_rc pos=$iso_ls_pos linux-shell->slow=$iso_ls_slow($iso_ls_slow_out) run->linux=$iso_run_linux($iso_run_linux_out)"
  fi

  # 10. Fleet leg-record publishes a superset leg and marks a runtest- mixed leg ineligible.
  if fixture owed-slow-leg && git -C "$R" checkout -q side; then
    sl_hook=$(sed -n 's/^owed-record //p' "$HERE/../.github/fleet-leg")
    cp "$HERE/../$sl_hook" "$R/tools/" && commit_on side
    sl_head=$(git -C "$R" rev-parse HEAD)
    sl_url=$TMP/owed-slow-leg.git
    git init -q --bare "$sl_url"
    git -C "$R" push -q "$sl_url" "$sl_head^:refs/heads/master"
    sl_leg_path=$TMP/slow-leg-rec
    touch "$sl_leg_path"
    sl_run=$(rundir sl-sup 0 '' cc "$sup_cmd" "$sl_head")
    printf '%s\n' "$sl_leg_path" >"$sl_run/fleet-leg-run-record"
    printf '%s\n' "$sup_cmd" >"$sl_run/fleet-leg-command"
    sl_rc=0
    (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sl_url \
      OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 FLEET_LEG_RECEIPT_DIR=$sl_run \
      "./$sl_hook" "$sl_leg_path" fixture-req "$sl_head") >"$TMP/sl-hook-out" 2>&1 || sl_rc=$?
    owed "$sl_url" check "$sl_head" runtest train @test/operations/slow-autotune_arm_containment @test/operations/slow-tune_ship_arm
    sl_check_rc=$orc sl_check_out=$(cat "$TMP/owed-out")
    # Negative control on leg-record: adding a runtest- target is logged as ineligible leg.
    sl_bad_run=$(rundir sl-bad 0 '' cc 'build @runtest @test/operations/slow-a @test/operations/runtest-x -j 4' "$sl_head")
    printf '%s\n' "$sl_leg_path" >"$sl_bad_run/fleet-leg-run-record"
    printf '%s\n' 'build @runtest @test/operations/slow-a @test/operations/runtest-x -j 4' >"$sl_bad_run/fleet-leg-command"
    sl_bad_url=$TMP/owed-slow-leg-bad.git
    git init -q --bare "$sl_bad_url"
    sl_bad_rc=0
    (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sl_bad_url \
      FLEET_LEG_RECEIPT_DIR=$sl_bad_run \
      "./$sl_hook" "$sl_leg_path" fixture-req "$sl_head") >"$TMP/sl-bad-out" 2>&1 || sl_bad_rc=$?
    if [ "$sl_rc" = 0 ] && [ "$sl_check_rc" = 0 ] && grep -qF 'writer=leg:' <<<"$sl_check_out" &&
       [ "$sl_bad_rc" = 0 ] && grep -qF 'ineligible leg:' "$TMP/sl-bad-out" &&
       [ -z "$(git -C "$R" ls-remote "$sl_bad_url" "refs/owed-runs/$sl_head")" ]; then
      report 0 'fleet leg-record publishes FULL/TRAIN+slow superset legs and logs extra runtest- targets as ineligible'
    else
      report 1 'fleet leg-record publishes FULL/TRAIN+slow superset legs and logs extra runtest- targets as ineligible' \
        "ok=$sl_rc/$sl_check_rc ($(cat "$TMP/sl-hook-out")); bad=$sl_bad_rc ($(cat "$TMP/sl-bad-out"))"
    fi
    # 11. qualifies-receipt preserves merge-gating receipts over trailing slow-only runs.
    sl_only_run=$(rundir sl-only 0 '' cc 'build @test/training/slow-cifar_conv -j 4' "$sl_head")
    printf '%s\n' "$sl_leg_path" >"$sl_only_run/fleet-leg-run-record"
    printf '%s\n' 'build @test/training/slow-cifar_conv -j 4' >"$sl_only_run/fleet-leg-command"
    sl_agg_run=$(rundir sl-agg 0 '' cc 'build @slow -j 4' "$sl_head")
    printf '%s\n' "$sl_leg_path" >"$sl_agg_run/fleet-leg-run-record"
    printf '%s\n' 'build @slow -j 4' >"$sl_agg_run/fleet-leg-command"
    owed "$OWED_EMPTY" qualifies-receipt "$sl_run"
    qr_sup=$orc
    owed "$OWED_EMPTY" qualifies-receipt "$sl_only_run"
    qr_slow_only=$orc
    owed "$OWED_EMPTY" qualifies-receipt "$sl_agg_run"
    qr_slow_agg=$orc
    if [ "$qr_sup" = 0 ] && [ "$qr_slow_only" = 1 ] && [ "$qr_slow_agg" = 1 ]; then
      report 0 'qualifies-receipt accepts FULL/TRAIN+slow supersets and rejects slow-only receipts so trailing slow runs cannot overwrite merge-gating leg receipts'
    else
      report 1 'qualifies-receipt accepts FULL/TRAIN+slow supersets and rejects slow-only receipts so trailing slow runs cannot overwrite merge-gating leg receipts' \
        "sup=$qr_sup slow_only=$qr_slow_only slow_agg=$qr_slow_agg"
    fi
  else
    harness_abandon 'could not create owed-slow-leg fixture'
  fi

  # 12. Disambiguate a slow alias under a train-* directory prefix from train- aliases.
  R=$APART
  tr_prefix_slow='@test/training/train-fixtures/slow-example'
  owed "$OWED_EMPTY" cmd-cover "build $tr_prefix_slow -j 4"
  tps_cc_rc=$orc tps_cc_out=$(cat "$TMP/owed-out")
  owed "$OWED_FULL" check "$APART_HEAD" "$tr_prefix_slow"
  tps_train_rc=$orc tps_train_out=$(cat "$TMP/owed-out")
  owed "$sup_all_repo" check "$APART_HEAD" "$tr_prefix_slow"
  tps_slow_rc=$orc
  if [ "$tps_cc_rc" = 0 ] && [ "$tps_cc_out" = "$tr_prefix_slow" ] &&
     [ "$tps_train_rc" = 1 ] && grep -qF "covers no run of: $tr_prefix_slow" <<<"$tps_train_out" &&
     [ "$tps_slow_rc" = 0 ]; then
    report 0 'slow alias under a train-* directory prefix is classified by final component (never admitted by @train alone)'
  else
    report 1 'slow alias under a train-* directory prefix is classified by final component (never admitted by @train alone)' \
      "cc=$tps_cc_rc($tps_cc_out) train=$tps_train_rc($tps_train_out) slow=$tps_slow_rc"
  fi
fi

if harness_leg 'preflight checks fleet test-run argv before scheduling #owed-run-preflight'; then
  R=$APART
  owed "$OWED_EMPTY" preflight run --expect-backend cc build @runtest @train @test/operations/slow -j 4
  if [ "$orc" = 1 ] &&
     grep -qFx 'owed-run: preflight: @test/operations/slow is ineligible. Use @slow or explicit @test/operations/slow-NAME aliases.' "$TMP/owed-out"; then
    report 0 'preflight rejects a directory slow target and spells both alternatives'
  else
    report 1 'preflight rejects a directory slow target and spells both alternatives' "exit=$orc; $(cat "$TMP/owed-out")"
  fi
  for slow_coverage in slow @test/operations/slow-autotune_arm_containment; do
    slow_target=$slow_coverage
    [ "$slow_coverage" != slow ] || slow_target=@slow
    owed "$OWED_EMPTY" preflight run --expect-backend cc build @runtest @train "$slow_target" -j 4
    if [ "$orc" = 0 ] && [ "$(cat "$TMP/owed-out")" = "runtest train $slow_coverage" ]; then
      report 0 "preflight accepts $slow_target with full and training coverage"
    else
      report 1 "preflight accepts $slow_target with full and training coverage" "exit=$orc; $(cat "$TMP/owed-out")"
    fi
  done
  owed "$OWED_EMPTY" preflight run --expect-backend cc 'build @runtest'
  argv_rc=$orc
  owed "$OWED_EMPTY" preflight run --expect-backend=cc build @runtest
  backend_rc=$orc
  owed "$OWED_EMPTY" preflight run --expect-backend cc --targets-file targets build
  if [ "$argv_rc/$backend_rc/$orc" = 1/1/1 ]; then
    report 0 'preflight refuses a joined argv element, an unbound backend form and a targets file'
  else
    report 1 'preflight refuses a joined argv element, an unbound backend form and a targets file' "exits=$argv_rc/$backend_rc/$orc"
  fi
fi

# gh-ocannl-3267: `preflight` before the leg and `leg-record` after it read the same request words,
# so each row asks both and wants one answer. A refused row's effective command is one a record
# covers, so only the request can refuse it.
owed_cap_leg() {
  local cap_head cap_url cap_leg_file cap_run words request effective want rec n=0 bad=
  local TEST_CAP_DEFAULT RUN_CAP_DEFAULT SLOW_RUN_CAP_DEFAULT TRAIN_RUN_CAP_DEFAULT
  . "$HERE/per-test-cap.sh"
  if ! fixture owed-cap || ! git -C "$R" checkout -q side ||
     ! cp "$HERE/owed-run-report.sh" "$R/tools/" || ! commit_on side; then
    harness_abandon 'could not create the capped-run fixture'
    return
  fi
  cap_head=$(git -C "$R" rev-parse HEAD)
  cap_url=$TMP/owed-cap.git cap_leg_file=$TMP/cap-leg-rec
  touch "$cap_leg_file"
  git init -q --bare "$cap_url" && git -C "$R" push -q "$cap_url" "$cap_head^:refs/heads/master" ||
    { harness_abandon 'could not create the capped-run record repository'; return; }
  # WANT|WORDS after `run --expect-backend cc`|the dune argv the run records
  while IFS='|' read -r want words effective; do
    n=$((n + 1))
    # shellcheck disable=SC2086 # the request's words, split on purpose
    set -- $words
    owed "$cap_url" preflight run --expect-backend cc "$@"
    # As tools/test-run.sh writes the request's words.
    request=$(printf '%q ' "$@")
    cap_run=$(rundir "cap-$n" 0 '' cc "$effective" "$cap_head")
    printf '%s\n' "$cap_leg_file" >"$cap_run/fleet-leg-run-record"
    printf '%s\n' "$request" >"$cap_run/fleet-leg-command"
    git -C "$R" push -q "$cap_url" ":refs/owed-runs/$cap_head" 2>/dev/null
    (cd "$R" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$cap_url \
      OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF=0 FLEET_LEG_RECEIPT_DIR=$cap_run \
      ./tools/owed-run-report.sh "$cap_leg_file" fixture-req "$cap_head") >"$TMP/cap-out" 2>&1
    if [ -n "$(git -C "$R" ls-remote "$cap_url" "refs/owed-runs/$cap_head")" ]; then rec=0
    elif grep -qF 'ineligible leg:' "$TMP/cap-out"; then rec=1
    else rec="neither: $(cat "$TMP/cap-out")"; fi
    [ "$orc/$rec" = "$want/$want" ] || bad="$bad [$words: preflight $orc, leg-record $rec, want $want]"
  done <<ROWS
0|--cap 7200 build @runtest -j 6|build @runtest -j 6
0|--cap $RUN_CAP_DEFAULT runtest|runtest
0|--cap $TRAIN_RUN_CAP_DEFAULT build @runtest @train|build @runtest @train
0|--cap $TRAIN_RUN_CAP_DEFAULT build @test/training/train-a|build @test/training/train-a
0|--cap $SLOW_RUN_CAP_DEFAULT build @runtest @test/operations/slow-a|build @runtest @test/operations/slow-a
1|--cap $((RUN_CAP_DEFAULT - 1)) build @runtest|build @runtest
1|--cap $((TRAIN_RUN_CAP_DEFAULT - 1)) build @runtest @train|build @runtest @train
1|--cap $((TRAIN_RUN_CAP_DEFAULT - 1)) build @test/training/train-a|build @test/training/train-a
1|--cap $((SLOW_RUN_CAP_DEFAULT - 1)) build @slow @train|build @slow @train
1|--cap $((SLOW_RUN_CAP_DEFAULT - 1)) build @runtest @test/operations/slow-a|build @runtest @test/operations/slow-a
1|--cap 0 build @runtest|build @runtest
1|--cap 07200 build @runtest|build @runtest
1|--cap=7200 build @runtest|build @runtest
1|--cap 7200 --cap 60 build @runtest|build @runtest
1|build @runtest --cap 7200|build @runtest
1|--cap 7200|runtest
1|--cap 7200 --test-cap 7200 build @runtest|build @runtest
1|--cap 7200 --targets-file list build|build @runtest
1|--cap 7200 build @runtest --force|build @runtest
1|--cap 7200 build @test/operations/runtest-x|build @runtest
1|--cap 7200 build @runtest @test/operations/runtest-x|build @runtest
1|--cap 7200 runtest test/operations|runtest
ROWS
  if [ -z "$bad" ] && [ "$n" = 22 ]; then
    report 0 'preflight and leg-record accept only a --cap that does not shorten the run, and nothing that changes its targets'
  else
    report 1 'preflight and leg-record accept only a --cap that does not shorten the run, and nothing that changes its targets' "$n rows;$bad"
  fi
  bad=
  owed "$cap_url" preflight run --expect-backend cc --cap 60 build @runtest
  grep -qF -- "--cap 60 is below the ${RUN_CAP_DEFAULT}s" "$TMP/owed-out" || bad="$bad [short: $(cat "$TMP/owed-out")]"
  for words in '--cap 7200 --expect-backend cc build @runtest' '--expect-backend cc build @runtest --cap 7200'; do
    # shellcheck disable=SC2086 # the request's words, split on purpose
    owed "$cap_url" preflight run $words
    [ "$orc" = 1 ] && grep -qE -- "run --expect-backend cc \[?--cap N\]? DUNE_ARGS" "$TMP/owed-out" ||
      bad="$bad [$words: exit $orc, $(cat "$TMP/owed-out")]"
  done
  # `record RUN` judges what ran, so the cap's outcome and not its size: a run its cap ended is no
  # evidence, and one that passed under the same cap ran every target.
  cap_run=$(rundir cap-ended 142 '' cc 'build @runtest' "$cap_head")
  printf '60\n' >"$cap_run/cap"
  owed "$cap_url" record "$cap_run" --print
  rec=$orc/$(grep -cF 'exited 142, not 0' "$TMP/owed-out")
  printf '0\n' >"$cap_run/exit"
  owed "$cap_url" record "$cap_run" --print
  rec=$rec/$orc/$(grep -cF 'cmd=build @runtest' "$TMP/owed-out")
  [ "$rec" = 2/1/0/1 ]
  report $? 'record refuses a run its cap ended and prints the line of one that passed under that cap' "$rec: $(cat "$TMP/owed-out")"
  rm "$R/tools/per-test-cap.sh"
  owed "$cap_url" preflight run --expect-backend cc --cap 7200 build @runtest
  [ "$orc" = 2 ] || bad="$bad [default caps unreadable: exit $orc]"
  if [ -z "$bad" ]; then report 0 'a refused cap names the least one or the accepted form, and unreadable defaults are no verdict'
  else report 1 'a refused cap names the least one or the accepted form, and unreadable defaults are no verdict' "$bad"; fi
}
harness_leg_run 'a leg asked for with a longer run cap is credited, a shorter one is not #owed-run-preflight #owed-cap' owed_cap_leg

if harness_leg 'list classifies remote records and fails closed without changing refs #owed-run #owed-run-list'; then
  R=$APART
  list_remote=$TMP/owed-list.git
  git init -q --bare "$list_remote"
  master_head=$(git -C "$R" rev-parse 'HEAD^1')
  git -C "$R" push -q "$list_remote" "$master_head:refs/heads/master"
  list_tree=$(merged_tree)
  list_date=2025-01-02T03:04:05Z
  list_commit() {
    GIT_COMMITTER_DATE=$list_date git -C "$R" commit-tree "$list_tree" -p "$2" -m "$1"
  }
  open_old=$(list_commit 'open earlier commit' "$master_head")
  open_head=$(list_commit 'open current head' "$open_old")
  rebased_old=$(list_commit 'rebased old head' "$master_head")
  closed_head=$(list_commit 'closed PR head' "$master_head")
  absent=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  missing=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
  for h in "$master_head" "$open_head" "$open_old" "$rebased_old" "$closed_head" "$absent" "$missing"; do
    # Its ref points at a record commit, and its suffix names the commit to describe.
    plant "$list_remote" "$h" "$list_tree" "$master_head" 'record commit subject' || exit 2
  done
  lookup=$TMP/list-lookup.sh
  cat >"$lookup" <<LOOKUP
#!/bin/sh
set -eu
mode=\${LIST_MODE:-normal}
case "\${1}:\${2}:\${3-}" in
  list-info:prs:)
    case "\$mode" in
      failed) echo 'simulated lookup failure' >&2; exit 1 ;;
      malformed) printf 'match invalid'; exit 0 ;;
      merged-during-lookup)
        "$GIT" -C "$R" push -q "$list_remote" "$open_head:refs/heads/master"
        echo 'match $open_head 200 MERGED head' ;;
      *) echo 'match $open_head 200 OPEN head' ;;
    esac
    echo 'match $master_head 100 MERGED head'
    echo 'match $open_old 100 MERGED earlier'
    echo 'match $open_old 200 OPEN earlier'
    echo 'match $absent 102 MERGED earlier'
    echo 'match $missing 102 MERGED earlier'
    echo 'match $closed_head 201 CLOSED head'
    echo 'match $rebased_old 101 OPEN head'
    echo 'more 101' ;;
  list-info:prs:101)
    [ "\$mode" != failed-timeline ] || exit 1
    echo 'match $rebased_old 101 MERGED earlier' ;;
  list-info:commit:$absent)
    [ "\$mode" != failed-metadata ] || exit 1
    printf '%s\n' 'date $list_date' 'subject GitHub-only subject' ;;
  list-info:commit:$missing) echo 'missing' ;;
  *) exit 2 ;;
esac
LOOKUP
  chmod +x "$lookup"
  list_before=$(git -C "$R" ls-remote "$list_remote")
  local_before=$(git -C "$R" show-ref)
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$lookup owed "$list_remote" list
  list_rc=$orc
  list_out=$(cat "$TMP/owed-out")
  list_expected=$(
    printf '%s\n' "on-master $master_head #100/head" "open-pr $open_head #200/head" "open-pr $open_old #200/earlier" \
      "superseded $rebased_old #101/earlier" "superseded $absent #102/earlier" "superseded $missing #102/earlier" \
      "unattached $closed_head #201/head" |
      LC_ALL=C sort
  )
  if [ "$list_rc" = 0 ] &&
     [ "$(awk -F '\t' '{ print $1, $2, $3 }' <<<"$list_out")" = "$list_expected" ] &&
     grep -qE "$(printf '^superseded\t%s\t#102/earlier\t%s\t[0-9]+d\tGitHub-only subject$' "$absent" "$list_date")" <<<"$list_out" &&
     grep -qFx "$(printf 'superseded\t%s\t#102/earlier\tunknown\tunknown\tunknown' "$missing")" <<<"$list_out" &&
     grep -qF "$(printf '\trebased old head')" <<<"$list_out"; then
    report 0 'list groups all four classes and describes the commit named by each ref'
  else
    report 1 'list groups all four classes and describes the commit named by each ref' "exit=$list_rc; $list_out"
  fi

  for mode in failed malformed failed-timeline failed-metadata; do
    LIST_MODE=$mode OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$lookup owed "$list_remote" list
    if [ "$orc" = 2 ] && grep -q '^owed-run: list:' "$TMP/owed-out" &&
       ! grep -qE '^(on-master|open-pr|superseded|unattached)[[:space:]]' "$TMP/owed-out"; then
      report 0 "list refuses $mode PR lookup without reporting classes"
    else
      report 1 "list refuses $mode PR lookup without reporting classes" "exit=$orc; $(cat "$TMP/owed-out")"
    fi
  done
  if [ "$(git -C "$R" ls-remote "$list_remote")" = "$list_before" ] &&
     [ "$(git -C "$R" show-ref)" = "$local_before" ]; then
    report 0 'list leaves remote and local refs and their OIDs unchanged'
  else
    report 1 'list leaves remote and local refs and their OIDs unchanged'
  fi
  LIST_MODE=merged-during-lookup OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$lookup owed "$list_remote" list
  if [ "$orc" = 0 ] && grep -qF "$(printf 'on-master\t%s\t#200/head\t' "$open_head")" "$TMP/owed-out"; then
    report 0 'list checks master after a PR merges during lookup'
  else
    report 1 'list checks master after a PR merges during lookup' "exit=$orc; $(cat "$TMP/owed-out")"
  fi
fi

owed_list_graphql() {
  local jq_bin remote url fake_bin master earlier head status output
  if ! jq_bin=$(type -P jq); then
    skip 'offline GraphQL timeline decoder' 'no jq on PATH for the fake gh filter'
    return
  fi
  R=$APART
  remote=$TMP/owed-graphql.git
  url=https://github.com/fixture/owed-run.git
  fake_bin=$TMP/owed-graphql-bin
  master=$(git -C "$R" rev-parse 'HEAD^1')
  earlier=$APART_HEAD
  head=$(git -C "$R" rev-parse HEAD)
  if ! git init -q --bare "$remote" ||
     ! git -C "$R" push -q "$remote" "$master:refs/heads/master" ||
     ! plant "$remote" "$earlier" "$earlier^{tree}" "$earlier" 'GraphQL fixture record' ||
     ! mkdir "$fake_bin"; then
    harness_abandon 'could not set up the GraphQL fixture repository'
    return
  fi
  cat >"$fake_bin/gh" <<'FAKEGH'
#!/bin/sh
set -eu
[ "$1/$2/$3/$4" = api/graphql/--hostname/github.com ] || exit 2
shift 4
pr= cursor= filter=
while [ $# -gt 0 ]; do
  case "$1:$2" in
    -f:owner=fixture | -f:repo=owed-run | -f:query=*) ;;
    -F:pr=101) pr=101 ;;
    -f:endCursor=*) cursor=${2#endCursor=} ;;
    --jq:*) filter=$2 ;;
    *) exit 2 ;;
  esac
  shift 2
done
[ -n "$filter" ] || exit 2
first_page='{"hasNextPage":true,"endCursor":"timeline+/="}'
last_page='{"hasNextPage":false,"endCursor":null}'
pr_fields="\"number\":101,\"state\":\"MERGED\",\"headRefOid\":\"$FIXTURE_HEAD\""
case "$pr:$cursor" in
  :)
    listing="{\"pageInfo\":$last_page,\"nodes\":[{$pr_fields,\"timelineItems\":{\"timelinePage\":$first_page,\"nodes\":[]}}]}"
    repository="{\"pullRequests\":$listing}" ;;
  101:)
    repository="{\"pullRequest\":{$pr_fields,\"timelineItems\":{\"pageInfo\":$first_page,\"nodes\":[]}}}" ;;
  '101:timeline+/=')
    pr_fields="\"number\":101,\"state\":\"MERGED\",\"headRefOid\":\"$FIXTURE_LAST_HEAD\""
    event="{\"__typename\":\"PullRequestCommit\",\"commit\":{\"oid\":\"$FIXTURE_EARLIER\"}}"
    repository="{\"pullRequest\":{$pr_fields,\"timelineItems\":{\"pageInfo\":$last_page,\"nodes\":[$event]}}}" ;;
  *) printf 'unexpected PR or cursor: %s\n' "$pr:$cursor" >&2; exit 2 ;;
esac
exec "$FIXTURE_JQ" -r "$filter" <<JSON
{"data":{"repository":$repository}}
JSON
FAKEGH
  if ! chmod +x "$fake_bin/gh"; then
    harness_abandon 'could not make the GraphQL fixture executable'
    return
  fi
  graphql_list() {
    status=0
    output=$(cd "$R" &&
      PATH=$fake_bin:$TMP/gitbin:$SYS_PATH GIT_ALLOW_PROTOCOL=file \
        GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$remote.insteadOf" GIT_CONFIG_VALUE_0=$url \
        OCANNL_TOOL_OWED_RUN_URL=$url FIXTURE_JQ=$jq_bin FIXTURE_HEAD=$head \
        FIXTURE_LAST_HEAD=$1 FIXTURE_EARLIER=$earlier \
        "$BASH" tools/owed-run.sh list 2>&1) || status=$?
  }
  graphql_list "$head"
  if [ "$status" = 0 ] && grep -qF "$(printf 'superseded\t%s\t#101/earlier\t' "$earlier")" <<<"$output"; then
    report 0 'GraphQL list passes the timeline cursor and classifies a commit from the second page'
  else
    report 1 'GraphQL list passes the timeline cursor and classifies a commit from the second page' "exit=$status; $output"
  fi
  graphql_list "$master"
  if [ "$status" = 2 ] && grep -qFx 'inconsistent header across timeline pages for PR #101' <<<"$output" &&
     ! grep -qE '^(on-master|open-pr|superseded|unattached)[[:space:]]' <<<"$output"; then
    report 0 'GraphQL list refuses a changed PR header before printing any classification'
  else
    report 1 'GraphQL list refuses a changed PR header before printing any classification' "exit=$status; $output"
  fi
}
harness_leg_run 'list decodes GraphQL timeline pages offline #owed-run-graphql' owed_list_graphql

if harness_leg 'prune --superseded-by, --pr and --dry-run remove superseded heads while keeping master, merged and open-PR heads #owed-run #owed-run-prune'; then
  # Build a dedicated repository with master, a merged PR whose branch was force-pushed twice
  # (including a multi-commit pre-force-push branch like PR #2714), a squash-merged PR, an open PR
  # whose current head sits in the merged PR's earlier history, an unrelated PR ref, and an
  # unmerged PR.
  sp_work=$TMP/owed-superseded-work
  sp_remote=$TMP/owed-superseded.git
  git init -q --bare "$sp_remote"
  git init -q "$sp_work"
  mkdir -p "$sp_work/tools"
  cp "$HERE/owed-run.sh" "$sp_work/tools/"
  git -C "$sp_work" checkout -q -b master
  echo base >"$sp_work/f.txt"
  git -C "$sp_work" add f.txt && git -C "$sp_work" commit -q -m base
  sp_base=$(git -C "$sp_work" rev-parse HEAD)

  # Pre-force-push chain 1: open_shared -> sup_anc -> sup_tip1 (sup_tip1 is force-push-before;
  # sup_anc sits below sup_tip1, modeling a multi-commit branch before force-push; open_shared is
  # also the current head of an open PR and must be kept!).
  git -C "$sp_work" checkout -q -b old-chain1 "$sp_base"
  echo shared >"$sp_work/s.txt"
  git -C "$sp_work" add s.txt && git -C "$sp_work" commit -q -m 'shared open head'
  sp_open_shared=$(git -C "$sp_work" rev-parse HEAD)
  echo anc >"$sp_work/a.txt"
  git -C "$sp_work" add a.txt && git -C "$sp_work" commit -q -m 'superseded ancestor'
  sp_anc=$(git -C "$sp_work" rev-parse HEAD)
  echo tip1 >"$sp_work/t1.txt"
  git -C "$sp_work" add t1.txt && git -C "$sp_work" commit -q -m 'superseded tip 1'
  sp_tip1=$(git -C "$sp_work" rev-parse HEAD)

  # Pre-force-push chain 2: sup_tip2 (afterCommit of push 1, beforeCommit of push 2; carries a waiver).
  git -C "$sp_work" checkout -q -b old-chain2 "$sp_base"
  echo tip2 >"$sp_work/t2.txt"
  git -C "$sp_work" add t2.txt && git -C "$sp_work" commit -q -m 'superseded tip 2'
  sp_tip2=$(git -C "$sp_work" rev-parse HEAD)

  # Final PR #101 branch: commit on master -> merge commit on master.
  git -C "$sp_work" checkout -q -b pr101 "$sp_base"
  echo pr101a >"$sp_work/p1a.txt"
  git -C "$sp_work" add p1a.txt && git -C "$sp_work" commit -q -m 'pr101 commit 1'
  sp_pr101_c1=$(git -C "$sp_work" rev-parse HEAD)
  echo pr101b >"$sp_work/p1b.txt"
  git -C "$sp_work" add p1b.txt && git -C "$sp_work" commit -q -m 'pr101 merged head'
  sp_pr101_head=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q master
  echo main-advance >"$sp_work/m.txt"
  git -C "$sp_work" add m.txt && git -C "$sp_work" commit -q -m 'master advance'
  git -C "$sp_work" merge -q --no-ff pr101 -m 'Merge pull request #101'
  sp_pr101_merge=$(git -C "$sp_work" rev-parse HEAD)

  # Squash-merged PR #102: pr102_c1 -> pr102_head (neither is an ancestor of master),
  # with squash commit sp_pr102_merge on master.
  git -C "$sp_work" checkout -q -b pr102 "$sp_base"
  echo sq1 >"$sp_work/sq1.txt"
  git -C "$sp_work" add sq1.txt && git -C "$sp_work" commit -q -m 'pr102 earlier commit'
  sp_pr102_c1=$(git -C "$sp_work" rev-parse HEAD)
  echo sq2 >"$sp_work/sq2.txt"
  git -C "$sp_work" add sq2.txt && git -C "$sp_work" commit -q -m 'pr102 merged head'
  sp_pr102_head=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q master
  echo sq-merged >"$sp_work/sq.txt"
  git -C "$sp_work" add sq.txt && git -C "$sp_work" commit -q -m 'Squash merge PR #102'
  sp_pr102_merge=$(git -C "$sp_work" rev-parse HEAD)

  # Unrelated open PR #200 head and an unmerged closed PR #201 head.
  git -C "$sp_work" checkout -q -b pr200 "$sp_base"
  echo u200 >"$sp_work/u200.txt"
  git -C "$sp_work" add u200.txt && git -C "$sp_work" commit -q -m 'open pr 200'
  sp_pr200_head=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q -b pr201 "$sp_base"
  echo u201 >"$sp_work/u201.txt"
  git -C "$sp_work" add u201.txt && git -C "$sp_work" commit -q -m 'closed unmerged pr 201'
  sp_pr201_head=$(git -C "$sp_work" rev-parse HEAD)

  # Stacked PR #103 targeting non-master branch B (sp_stack_b has a pre-PR record and is neither
  # on master nor an open PR head): old chain sp_stack_b -> sp_stack_old1 -> sp_stack_old2 was
  # force-pushed to sp_stack_head and merged into B at sp_stack_merge (still outside master).
  git -C "$sp_work" checkout -q -b stack-base "$sp_base"
  echo stackb >"$sp_work/stackb.txt"
  git -C "$sp_work" add stackb.txt && git -C "$sp_work" commit -q -m 'stacked base branch B'
  sp_stack_b=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q -b stack-old "$sp_stack_b"
  echo st1 >"$sp_work/st1.txt"
  git -C "$sp_work" add st1.txt && git -C "$sp_work" commit -q -m 'stacked old 1'
  sp_stack_old1=$(git -C "$sp_work" rev-parse HEAD)
  echo st2 >"$sp_work/st2.txt"
  git -C "$sp_work" add st2.txt && git -C "$sp_work" commit -q -m 'stacked old 2'
  sp_stack_old2=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q -b stack-pr "$sp_stack_b"
  echo sthead >"$sp_work/sthead.txt"
  git -C "$sp_work" add sthead.txt && git -C "$sp_work" commit -q -m 'stacked merged head'
  sp_stack_head=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q stack-base
  git -C "$sp_work" merge -q --no-ff stack-pr -m 'Merge stacked PR #103 into branch B'
  sp_stack_merge=$(git -C "$sp_work" rev-parse HEAD)

  # Retargeted stacked PR #105: started on stack-base (sp_stack_b -> sp_stack_old1 -> sp_stack_old2),
  # then force-pushed onto master (sp_retarget_head) and merged into master (sp_retarget_merge).
  git -C "$sp_work" checkout -q -b retarget-pr master
  echo retarget >"$sp_work/retarget.txt"
  git -C "$sp_work" add retarget.txt && git -C "$sp_work" commit -q -m 'retargeted stacked PR head'
  sp_retarget_head=$(git -C "$sp_work" rev-parse HEAD)
  git -C "$sp_work" checkout -q master
  git -C "$sp_work" merge -q --no-ff retarget-pr -m 'Merge retargeted PR #105 into master'
  sp_retarget_merge=$(git -C "$sp_work" rev-parse HEAD)

  # Pre-build a merge commit of sp_open_shared onto master (not pushed until the race test runs).
  git -C "$sp_work" checkout -q -b master-with-open master
  git -C "$sp_work" merge -q --no-ff "$sp_open_shared" -m 'Merge open shared PR into master'
  sp_master_merged_open=$(git -C "$sp_work" rev-parse HEAD)

  git -C "$sp_work" checkout -q master
  git -C "$sp_work" push -q "$sp_remote" master:refs/heads/master

  # Fake GitHub PR lookup script obeying OCANNL_TOOL_OWED_RUN_PR_LOOKUP's closed line grammar.
  sp_lookup=$TMP/fake-pr-lookup.sh
  cat >"$sp_lookup" <<LOOKUP
#!/bin/sh
set -eu
mode=\${FAKE_LOOKUP_MODE:-normal}
cmd=\$1
case "\$mode:\$cmd" in
  fail-open:open-pr-heads) echo 'simulated open-pr-heads failure' >&2; exit 1 ;;
  bad-open:open-pr-heads) echo 'garbage line'; exit 0 ;;
  bad-info:pr-info) echo 'not-a-valid-line'; exit 0 ;;
  lagging-info:pr-info)
    if [ ! -e "$TMP/pr-info-retried" ]; then
      : >"$TMP/pr-info-retried"
      echo "pr 101 merged=false head=$sp_pr101_head merge=none base=master"
      echo "pr-commit $sp_pr201_head"
      exit 0
    fi ;;
  mismatch-pages:pr-info)
    echo "pr 101 merged=true head=$sp_pr101_head merge=$sp_pr101_merge base=master"
    echo "pr 101 merged=false head=$sp_pr101_head merge=$sp_pr101_merge base=master"
    exit 0 ;;
  ambiguous:resolve-head)
    echo "pr 101 merged=true head=$sp_pr101_head merge=$sp_pr101_merge base=master"
    echo "pr 102 merged=true head=$sp_pr101_head merge=$sp_pr102_merge base=master"
    exit 0 ;;
esac
case "\$cmd" in
  resolve-head)
    sha=\$2
    case "\$sha" in
      $sp_pr101_head|$sp_pr101_merge)
        echo "pr 101 merged=true head=$sp_pr101_head merge=$sp_pr101_merge base=master" ;;
      $sp_pr102_head|$sp_pr102_merge)
        echo "pr 102 merged=true head=$sp_pr102_head merge=$sp_pr102_merge base=master" ;;
      $sp_stack_head|$sp_stack_merge)
        echo "pr 103 merged=true head=$sp_stack_head merge=$sp_stack_merge base=stack-base" ;;
      $sp_retarget_head|$sp_retarget_merge)
        echo "pr 105 merged=true head=$sp_retarget_head merge=$sp_retarget_merge base=master" ;;
      $sp_pr200_head)
        echo "pr 200 merged=false head=$sp_pr200_head merge=none base=master" ;;
      $sp_pr201_head)
        echo "pr 201 merged=false head=$sp_pr201_head merge=none base=master" ;;
      $sp_pr101_c1)
        # Intermediate commit returned by associatedPullRequests: neither head nor merge.
        echo "pr 101 merged=true head=$sp_pr101_head merge=$sp_pr101_merge base=master" ;;
      *) ;;
    esac ;;
  pr-info)
    case "\$2" in
      101)
        echo "pr 101 merged=true head=$sp_pr101_head merge=$sp_pr101_merge base=master"
        echo "force-push-before $sp_open_shared"
        echo "force-push-before $sp_tip1"
        echo "force-push-after $sp_tip2"
        echo "force-push-before $sp_tip2"
        echo "force-push-after $sp_pr101_head"
        echo "pr-commit $sp_pr101_c1"
        echo "pr-commit $sp_pr101_head"
        # Also test multi-page identical header line and a master commit appearing in force-push-before.
        echo "pr 101 merged=true head=$sp_pr101_head merge=$sp_pr101_merge base=master"
        echo "force-push-before $sp_base" ;;
      102)
        echo "pr 102 merged=true head=$sp_pr102_head merge=$sp_pr102_merge base=master"
        echo "pr-commit $sp_pr102_c1"
        echo "pr-commit $sp_pr102_head" ;;
      103)
        # Merged into a non-master base branch (stack-base): must be refused.
        echo "pr 103 merged=true head=$sp_stack_head merge=$sp_stack_merge base=stack-base"
        echo "force-push-before $sp_stack_old2"
        echo "force-push-after $sp_stack_head"
        echo "pr-commit $sp_stack_head" ;;
      104)
        # Claims base=master, but mergeCommit is NOT on refs/heads/master: must be refused.
        echo "pr 104 merged=true head=$sp_stack_head merge=$sp_stack_merge base=master"
        echo "force-push-before $sp_stack_old2"
        echo "force-push-after $sp_stack_head"
        echo "pr-commit $sp_stack_head" ;;
      105)
        # Retargeted stacked PR merged into master: old force-push tip descends from sp_stack_b
        # and sp_stack_old1; only direct timeline tip sp_stack_old2 is pruned, keeping sp_stack_b
        # (other branch's record) and sp_stack_old1 (buried commit).
        echo "pr 105 merged=true head=$sp_retarget_head merge=$sp_retarget_merge base=master"
        echo "force-push-before $sp_stack_old2"
        echo "force-push-after $sp_retarget_head"
        echo "pr-commit $sp_retarget_head" ;;
      200)
        echo "pr 200 merged=false head=$sp_pr200_head merge=none base=master"
        echo "force-push-before $sp_tip1" ;;
      201)
        echo "pr 201 merged=false head=$sp_pr201_head merge=none base=master" ;;
      *) echo "not-found" ;;
    esac ;;
  open-pr-heads)
    case "\$mode" in
      no-nl-open)
        printf 'open-head %s\nopen-head %s' "$sp_pr200_head" "$sp_open_shared" ;;
      bad-no-nl-open)
        printf 'open-head %s\ngarbage-no-newline' "$sp_pr200_head" ;;
      merge-open-during-lookup)
        # Simulate sp_open_shared merging into master while lookup runs: advance remote master
        # and omit sp_open_shared from open-pr-heads.
        "$GIT" -C "$sp_work" push -q "$sp_remote" "$sp_master_merged_open:refs/heads/master"
        echo "open-head $sp_pr200_head" ;;
      rewind-master-during-lookup)
        # Simulate remote master being rewound to sp_base (dropping PR #101's merge commit) while
        # open-pr-heads runs: prune must refuse without deleting any record.
        "$GIT" -C "$sp_work" push -q -f "$sp_remote" "$sp_base:refs/heads/master"
        echo "open-head $sp_open_shared"
        echo "open-head $sp_pr200_head" ;;
      *)
        echo "open-head $sp_open_shared"
        echo "open-head $sp_pr200_head" ;;
    esac ;;
  *) echo "unknown subcmd: \$cmd" >&2; exit 2 ;;
esac
LOOKUP
  chmod +x "$sp_lookup"

  sp_owed() {
    orc=0
    (cd "$sp_work" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sp_remote \
      "$BASH" tools/owed-run.sh "$@") >"$TMP/owed-out" 2>&1 || orc=$?
  }
  sp_seed_all() {
    # Publish records and waivers onto sp_remote.
    sp_owed add "$(run_line "$sp_base" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_open_shared" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_anc" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_tip1" 'runtest -j 4')"
    sp_owed waive --head "$sp_tip2" --reason 'waiver on superseded head'
    sp_owed add "$(run_line "$sp_pr101_c1" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_pr101_head" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_pr102_c1" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_pr102_head" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_pr200_head" 'runtest -j 4')"
    sp_owed add "$(run_line "$sp_pr201_head" 'runtest -j 4')"
  }
  sp_refs() {
    git -C "$sp_work" ls-remote "$sp_remote" 'refs/owed-runs/*' | awk '{ sub("^refs/owed-runs/", "", $2); print $2 }' | sort
  }
  sp_seed_all
  sp_before=$(sp_refs)

  # 1. Negative controls: --dry-run (superseded-by, --pr, and default merged-heads) lists what
  #    would be deleted and deletes NOTHING on the remote.
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --dry-run --superseded-by "$sp_pr101_head"
  dr_sb_rc=$orc dr_sb_out=$(cat "$TMP/owed-out")
  dr_sb_after=$(sp_refs)
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --dry-run --pr 101
  dr_pr_rc=$orc dr_pr_out=$(cat "$TMP/owed-out")
  dr_pr_after=$(sp_refs)
  sp_owed prune --dry-run
  dr_def_rc=$orc dr_def_out=$(cat "$TMP/owed-out")
  dr_def_after=$(sp_refs)
  if [ "$dr_sb_rc" = 0 ] && [ "$dr_sb_after" = "$sp_before" ] &&
     grep -qF "dry-run: would prune refs/owed-runs/$sp_tip1" <<<"$dr_sb_out" &&
     grep -qF "dry-run: would prune refs/owed-runs/$sp_tip2" <<<"$dr_sb_out" &&
     ! grep -qF "dry-run: would prune refs/owed-runs/$sp_anc" <<<"$dr_sb_out" &&
     grep -qF "would prune 2 superseded record(s) of PR #101" <<<"$dr_sb_out" &&
     grep -qF "kept refs/owed-runs/$sp_pr101_head:" <<<"$dr_sb_out" &&
     grep -qF "kept refs/owed-runs/$sp_open_shared:" <<<"$dr_sb_out" &&
     grep -qF "kept refs/owed-runs/$sp_base:" <<<"$dr_sb_out" &&
     [ "$dr_pr_rc" = 0 ] && [ "$dr_pr_after" = "$sp_before" ] &&
     grep -qF "would prune 2 superseded record(s) of PR #101" <<<"$dr_pr_out" &&
     [ "$dr_def_rc" = 0 ] && [ "$dr_def_after" = "$sp_before" ] &&
     grep -qF "dry-run: would prune refs/owed-runs/$sp_pr101_head" <<<"$dr_def_out" &&
     grep -qF "would prune 3 record(s) of merged heads" <<<"$dr_def_out"; then
    report 0 'prune --dry-run (--superseded-by, --pr, and default) lists targets and deletes nothing'
  else
    report 1 'prune --dry-run (--superseded-by, --pr, and default) lists targets and deletes nothing' \
      "sb=$dr_sb_rc($dr_sb_out) pr=$dr_pr_rc($dr_pr_out) def=$dr_def_rc($dr_def_out)"
  fi

  # Only the timeline from the confirmed merged response can supply candidates.
  FAKE_LOOKUP_MODE=lagging-info OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --dry-run --pr 101
  if [ "$orc" = 0 ] && grep -qF 'would prune 2 superseded record(s) of PR #101' "$TMP/owed-out" &&
     ! grep -qF "$sp_pr201_head" "$TMP/owed-out" && [ "$(sp_refs)" = "$sp_before" ]; then
    report 0 'prune --pr retries a stale unmerged response and uses only the merged timeline'
  else
    report 1 'prune --pr retries a stale unmerged response and uses only the merged timeline' \
      "exit=$orc; $(cat "$TMP/owed-out")"
  fi

  # 2. Unmerged PRs and invalid/ambiguous --superseded-by targets are refused (exit 2), deleting nothing.
  bad_unmerged=
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 200
  [ "$orc" = 2 ] && grep -qF 'PR #200 is not merged' "$TMP/owed-out" || bad_unmerged+=" [open-pr:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 201
  [ "$orc" = 2 ] && grep -qF 'PR #201 is not merged' "$TMP/owed-out" || bad_unmerged+=" [closed-unmerged:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_pr200_head"
  [ "$orc" = 2 ] && grep -qF 'is not merged' "$TMP/owed-out" || bad_unmerged+=" [sup-open:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_pr101_c1"
  [ "$orc" = 2 ] && grep -qF 'no merged PR has head or merge commit' "$TMP/owed-out" || bad_unmerged+=" [non-head:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by 0000000000000000000000000000000000000000
  [ "$orc" = 2 ] && grep -qF 'no merged PR has head or merge commit' "$TMP/owed-out" || bad_unmerged+=" [unknown:$orc:$(cat "$TMP/owed-out")]"
  FAKE_LOOKUP_MODE=ambiguous OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_pr101_head"
  [ "$orc" = 2 ] && grep -qF 'multiple merged PRs match' "$TMP/owed-out" || bad_unmerged+=" [ambiguous:$orc:$(cat "$TMP/owed-out")]"
  [ "$(sp_refs)" = "$sp_before" ] || bad_unmerged+=" [refs changed!]"
  if [ -z "$bad_unmerged" ]; then
    report 0 'prune refuses open, closed-unmerged, non-head, unknown and ambiguous PR targets without deleting'
  else
    report 1 'prune refuses open, closed-unmerged, non-head, unknown and ambiguous PR targets without deleting' "$bad_unmerged"
  fi

  # 3. Live --superseded-by <merged head> deletes records and waivers of direct timeline superseded
  #    heads while keeping buried non-timeline ancestors, the merged head, master commits, open-PR
  #    heads and unrelated PRs. Also works when given the merge commit SHA.
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_pr101_merge"
  live_rc=$orc live_out=$(cat "$TMP/owed-out")
  live_after=$(sp_refs)
  live_expected=$(printf '%s\n' "$sp_anc" "$sp_base" "$sp_open_shared" "$sp_pr101_c1" "$sp_pr101_head" \
    "$sp_pr102_c1" "$sp_pr102_head" "$sp_pr200_head" "$sp_pr201_head" | sort)
  if [ "$live_rc" = 0 ] && [ "$live_after" = "$live_expected" ] &&
     grep -qF 'pruned 2 superseded record(s) of PR #101' <<<"$live_out"; then
    report 0 'prune --superseded-by deletes superseded timeline records/waivers while keeping buried, merged, master and open-PR heads'
  else
    report 1 'prune --superseded-by deletes superseded timeline records/waivers while keeping buried, merged, master and open-PR heads' \
      "rc=$live_rc out=$live_out; diff=$(diff -u <(printf '%s\n' "$live_expected") <(printf '%s\n' "$live_after") || true)"
  fi

  # 4. Live --pr N on a squash-merged PR (#102, whose headRefOid is NOT on master) deletes earlier
  #    pr-commit ref while still keeping the PR's merged head itself.
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 102
  sq_rc=$orc sq_out=$(cat "$TMP/owed-out")
  sq_after=$(sp_refs)
  sq_expected=$(printf '%s\n' "$sp_anc" "$sp_base" "$sp_open_shared" "$sp_pr101_c1" "$sp_pr101_head" \
    "$sp_pr102_head" "$sp_pr200_head" "$sp_pr201_head" | sort)
  if [ "$sq_rc" = 0 ] && [ "$sq_after" = "$sq_expected" ] &&
     grep -qF 'pruned 1 superseded record(s) of PR #102' <<<"$sq_out" &&
     grep -qF "kept refs/owed-runs/$sp_pr102_head:" <<<"$sq_out"; then
    report 0 'prune --pr deletes earlier commits of a squash-merged PR while keeping its merged head'
  else
    report 1 'prune --pr deletes earlier commits of a squash-merged PR while keeping its merged head' \
      "rc=$sq_rc out=$sq_out; after=$sq_after"
  fi

  # 5. Fail-closed checks: CLI usage errors (with working lookup override and specific diagnostics),
  #    malformed/failing lookups (including unterminated final lines), non-GitHub URL without
  #    override, non-executable override, shallow clone refusal, and leased delete refusal on
  #    concurrent update all exit 2 and protect records.
  sp_seed_all
  sp_fc_before=$(sp_refs)
  bad_fc=
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_pr101_head" --pr 101
  [ "$orc" = 2 ] && grep -qF 'mutually exclusive' "$TMP/owed-out" || bad_fc+=" [both:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 101 "$sp_pr101_head"
  [ "$orc" = 2 ] && grep -qF 'takes no positional HEAD' "$TMP/owed-out" || bad_fc+=" [pr+pos:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 0
  [ "$orc" = 2 ] && grep -qF 'not a positive integer' "$TMP/owed-out" || bad_fc+=" [pr0:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 01
  [ "$orc" = 2 ] && grep -qF 'not a positive integer' "$TMP/owed-out" || bad_fc+=" [pr01:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by notasha
  [ "$orc" = 2 ] && grep -qF 'not a full 40-hex commit' "$TMP/owed-out" || bad_fc+=" [badsha:$orc:$(cat "$TMP/owed-out")]"
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --bogus
  [ "$orc" = 2 ] && grep -qF "unknown option '--bogus'" "$TMP/owed-out" || bad_fc+=" [bogus:$orc:$(cat "$TMP/owed-out")]"
  # Non-GitHub local URL without OCANNL_TOOL_OWED_RUN_PR_LOOKUP fails closed.
  sp_owed prune --pr 101
  [ "$orc" = 2 ] && grep -qF 'cannot derive GitHub owner/repo' "$TMP/owed-out" || bad_fc+=" [non-gh:$orc:$(cat "$TMP/owed-out")]"
  # Non-executable lookup override fails closed.
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$TMP/no-such-lookup sp_owed prune --pr 101
  [ "$orc" = 2 ] && grep -qF 'not an executable file' "$TMP/owed-out" || bad_fc+=" [bad-exec:$orc:$(cat "$TMP/owed-out")]"
  # Failing or malformed open-pr-heads / pr-info (including unterminated malformed final line) fails closed
  # with each case's specific diagnostic.
  for bad_spec in \
    'fail-open|could not list open PR heads' \
    'bad-open|malformed open-pr-heads line: garbage line' \
    'bad-no-nl-open|malformed open-pr-heads line: garbage-no-newline' \
    'bad-info|malformed pr-info line: not-a-valid-line' \
    'mismatch-pages|inconsistent pr-info header across pages for PR #101'; do
    bad_mode=${bad_spec%%|*}
    bad_msg=${bad_spec#*|}
    FAKE_LOOKUP_MODE=$bad_mode OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 101
    [ "$orc" = 2 ] && grep -qF "$bad_msg" "$TMP/owed-out" ||
      bad_fc+=" [$bad_mode:$orc:$(cat "$TMP/owed-out")]"
  done
  # Unterminated valid final open-head line still protects that open PR head.
  FAKE_LOOKUP_MODE=no-nl-open OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --dry-run --pr 101
  [ "$orc" = 0 ] && grep -qF "kept refs/owed-runs/$sp_open_shared:" "$TMP/owed-out" &&
    ! grep -qF "would prune refs/owed-runs/$sp_open_shared" "$TMP/owed-out" ||
    bad_fc+=" [no-nl-open:$orc:$(cat "$TMP/owed-out")]"
  # Shallow clone refuses without deleting.
  sp_shallow=$TMP/owed-superseded-shallow
  git clone -q --depth=1 "file://$sp_remote" "$sp_shallow"
  mkdir -p "$sp_shallow/tools"
  cp "$HERE/owed-run.sh" "$sp_shallow/tools/"
  sh_rc=0
  (cd "$sp_shallow" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sp_remote \
    OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup "$BASH" tools/owed-run.sh prune --pr 101) >"$TMP/owed-out" 2>&1 || sh_rc=$?
  [ "$sh_rc" = 2 ] && grep -qF 'shallow clone' "$TMP/owed-out" || bad_fc+=" [shallow:$sh_rc:$(cat "$TMP/owed-out")]"
  [ "$(sp_refs)" = "$sp_fc_before" ] || bad_fc+=" [fc changed refs!]"
  # Concurrent record update before the delete push is rejected by --force-with-lease.
  sp_lease_bin=$TMP/sp-lease-gitbin
  mkdir -p "$sp_lease_bin"
  sp_new_commit=$(printf 'owed-run record\n\n%s\n' "$(run_line "$sp_tip1" 'build @train -j 1')" |
    git -C "$sp_work" commit-tree "$sp_tip1^{tree}" -p "$sp_tip1")
  cat >"$sp_lease_bin/git" <<LEASEGIT
#!/bin/sh
for a do
  case \$a in
    push)
      "$GIT" -C "$sp_work" push -q -f "$sp_remote" "$sp_new_commit:refs/owed-runs/$sp_tip1"
      exec "$GIT" "\$@" ;;
  esac
done
exec "$GIT" "\$@"
LEASEGIT
  chmod +x "$sp_lease_bin/git"
  lease_ref=refs/owed-runs/$sp_tip1
  lease_before=$(git -C "$sp_work" ls-remote "$sp_remote" "$lease_ref" | awk '{ print $1 }')
  for lease_form in "--superseded-by $sp_pr101_head" '--pr 101'; do
    lease_flag=${lease_form%% *}
    lease_arg=${lease_form#* }
    lease_label="failed delete push names the ${lease_flag#--} prune form"
    # Give each invocation the same stale lease when the fake push replaces this ref.
    if [ -z "$lease_before" ] || ! git -C "$sp_work" push -q -f "$sp_remote" "$lease_before:$lease_ref"; then
      report 1 "$lease_label" 'could not seed the remote lease fixture'
      continue
    fi
    lease_rc=0
    (cd "$sp_work" && PATH=$sp_lease_bin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sp_remote \
      OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup "$BASH" tools/owed-run.sh prune "$lease_flag" "$lease_arg") >"$TMP/owed-out" 2>&1 || lease_rc=$?
    lease_oid=$(git -C "$sp_work" ls-remote "$sp_remote" "$lease_ref" | awk '{ print $1 }')
    if [ "$lease_rc" = 2 ] && [ "$lease_oid" = "$sp_new_commit" ] &&
       grep -qFx "owed-run: prune: the delete push to $sp_remote failed (prune $lease_form)" "$TMP/owed-out"; then
      report 0 "$lease_label"
    else
      report 1 "$lease_label" "rc=$lease_rc oid=$lease_oid expected=$sp_new_commit out=$(cat "$TMP/owed-out")"
    fi
  done
  if [ -z "$bad_fc" ]; then
    report 0 'prune fails closed on CLI errors, lookup failures/malformed output, non-GitHub URLs and shallow clones'
  else
    report 1 'prune fails closed on CLI errors, lookup failures/malformed output, non-GitHub URLs and shallow clones' "$bad_fc"
  fi

  # 6. Stacked PR rules (scope decision on ahrefs/ocannl#2884):
  #    (a) A PR merged into a non-master branch (#103) is refused with a named reason, deleting nothing.
  #    (b) A PR claiming base=master whose mergeCommit is not on refs/heads/master (#104) is refused,
  #        deleting nothing.
  #    (c) A retargeted stacked PR merged into master (#105) prunes its force-pushed-over tip
  #        (sp_stack_old2) while keeping another branch's record (sp_stack_b), buried commits below
  #        the overwritten tip (sp_stack_old1), and the merged head (sp_retarget_head).
  sp_owed add "$(run_line "$sp_stack_b" 'runtest -j 4')"
  sp_owed add "$(run_line "$sp_stack_old1" 'runtest -j 4')"
  sp_owed add "$(run_line "$sp_stack_old2" 'runtest -j 4')"
  sp_owed add "$(run_line "$sp_stack_head" 'runtest -j 4')"
  sp_owed add "$(run_line "$sp_retarget_head" 'runtest -j 4')"
  sp_st_before=$(sp_refs)
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 103
  st3_rc=$orc st3_out=$(cat "$TMP/owed-out")
  st3_after=$(sp_refs)
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_stack_head"
  st3b_rc=$orc st3b_out=$(cat "$TMP/owed-out")
  st3b_after=$(sp_refs)
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 104
  st4_rc=$orc st4_out=$(cat "$TMP/owed-out")
  st4_after=$(sp_refs)
  if [ "$st3_rc" = 2 ] && grep -qF "targeted base 'stack-base', not 'master'" <<<"$st3_out" && [ "$st3_after" = "$sp_st_before" ] &&
     [ "$st3b_rc" = 2 ] && grep -qF "targeted base 'stack-base', not 'master'" <<<"$st3b_out" && [ "$st3b_after" = "$sp_st_before" ] &&
     [ "$st4_rc" = 2 ] && grep -qF 'is not on master at' <<<"$st4_out" && [ "$st4_after" = "$sp_st_before" ]; then
    report 0 'prune refuses PRs merged into a non-master base or whose mergeCommit is not on master without deleting'
  else
    report 1 'prune refuses PRs merged into a non-master base or whose mergeCommit is not on master without deleting' \
      "pr103=$st3_rc($st3_out) sup103=$st3b_rc($st3b_out) pr104=$st4_rc($st4_out)"
  fi
  OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --superseded-by "$sp_retarget_head"
  st5_rc=$orc st5_out=$(cat "$TMP/owed-out")
  st5_b_left=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_stack_b" | awk '{ print $2 }')
  st5_o1_left=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_stack_old1" | awk '{ print $2 }')
  st5_o2_left=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_stack_old2" | awk '{ print $2 }')
  st5_h_left=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_retarget_head" | awk '{ print $2 }')
  if [ "$st5_rc" = 0 ] && [ "$st5_b_left" = "refs/owed-runs/$sp_stack_b" ] &&
     [ "$st5_o1_left" = "refs/owed-runs/$sp_stack_old1" ] && [ -z "$st5_o2_left" ] &&
     [ "$st5_h_left" = "refs/owed-runs/$sp_retarget_head" ] &&
     grep -qF 'pruned 1 superseded record(s) of PR #105' <<<"$st5_out" &&
     grep -qF "kept refs/owed-runs/$sp_retarget_head:" <<<"$st5_out"; then
    report 0 'retargeted stacked PR prunes force-pushed-over tip while keeping another branch'"'"'s record, buried commits and merged head'
  else
    report 1 'retargeted stacked PR prunes force-pushed-over tip while keeping another branch'"'"'s record, buried commits and merged head' \
      "pr105=$st5_rc($st5_out) left=(b=$st5_b_left|o1=$st5_o1_left|o2=$st5_o2_left|h=$st5_h_left)"
  fi

  # 7. Positional --dry-run deduplicates repeated SHAs and reports 0 for an already-pruned master head.
  sp_owed add "$(run_line "$sp_pr101_head" 'runtest -j 4')"
  sp_owed prune --dry-run "$sp_pr101_head" "$sp_pr101_head"
  dup_rc=$orc dup_out=$(cat "$TMP/owed-out")
  dup_count=$(printf '%s\n' "$dup_out" | grep -cF "dry-run: would prune refs/owed-runs/$sp_pr101_head" || true)
  sp_owed prune "$sp_pr101_head"
  pruned_rc=$orc
  sp_owed prune --dry-run "$sp_pr101_head"
  gone_rc=$orc gone_out=$(cat "$TMP/owed-out")
  if [ "$dup_rc" = 0 ] && [ "$dup_count" = 1 ] &&
     grep -qF 'would prune 1 record(s) of merged heads' <<<"$dup_out" &&
     [ "$pruned_rc" = 0 ] && [ "$gone_rc" = 0 ] &&
     grep -qF "no refs/owed-runs/$sp_pr101_head" <<<"$gone_out" &&
     grep -qF 'would prune 0 record(s) of merged heads' <<<"$gone_out" &&
     ! grep -qF "would prune refs/owed-runs/$sp_pr101_head" <<<"$gone_out"; then
    report 0 'positional prune --dry-run deduplicates SHAs and reports 0 for an already-pruned master head'
  else
    report 1 'positional prune --dry-run deduplicates SHAs and reports 0 for an already-pruned master head' \
      "dup=$dup_rc(cnt=$dup_count,$dup_out) pruned=$pruned_rc gone=$gone_rc($gone_out)"
  fi

  # 8. Concurrent master advance during lookup: an open head that merges into master before
  #    open-pr-heads runs (leaving open-pr-heads) is still kept via the post-lookup master refresh.
  sp_seed_all
  FAKE_LOOKUP_MODE=merge-open-during-lookup OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 101
  race_rc=$orc race_out=$(cat "$TMP/owed-out")
  race_open_left=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_open_shared" | awk '{ print $2 }')
  race_tip1_left=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_tip1" | awk '{ print $2 }')
  if [ "$race_rc" = 0 ] && [ "$race_open_left" = "refs/owed-runs/$sp_open_shared" ] &&
     [ -z "$race_tip1_left" ] &&
     grep -qF "kept refs/owed-runs/$sp_open_shared:" <<<"$race_out" &&
     grep -qF 'is on master at' <<<"$race_out" &&
     grep -qF 'pruned 2 superseded record(s) of PR #101' <<<"$race_out"; then
    report 0 'refreshing master after open-pr-heads protects a head that merges during lookup'
  else
    report 1 'refreshing master after open-pr-heads protects a head that merges during lookup' \
      "rc=$race_rc open_left=$race_open_left tip1_left=$race_tip1_left out=$race_out"
  fi

  # 9. Concurrent master rewind during lookup: if remote master is force-rewound to sp_base before
  #    open-pr-heads returns (removing PR #101's merge commit from master), prune refuses with exit 2
  #    and leaves every record untouched.
  sp_seed_all
  rw_before=$(sp_refs)
  FAKE_LOOKUP_MODE=rewind-master-during-lookup OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$sp_lookup sp_owed prune --pr 101
  rw_rc=$orc rw_out=$(cat "$TMP/owed-out")
  rw_after=$(sp_refs)
  git -C "$sp_work" push -q -f "$sp_remote" master:refs/heads/master
  if [ "$rw_rc" = 2 ] && [ "$rw_after" = "$rw_before" ] &&
     grep -qF "merge commit ${sp_pr101_merge:0:8} is not on master at ${sp_base:0:8}" <<<"$rw_out"; then
    report 0 'rewinding master during lookup refuses prune without deleting records'
  else
    report 1 'rewinding master during lookup refuses prune without deleting records' \
      "rc=$rw_rc out=$rw_out; diff=$(diff -u <(printf '%s\n' "$rw_before") <(printf '%s\n' "$rw_after") || true)"
  fi

  # 10. Positional/master-reachable prune leases each delete against the OID observed in
  #     load_remote_owed_refs (gh-ocannl-3068): a record updated between that read and the push
  #     survives and the command exits 2, without requiring gh or a PR lookup.
  sp_owed add "$(run_line "$sp_pr101_head" 'runtest -j 4')"
  sp_pos_lease_bin=$TMP/sp-pos-lease-gitbin
  mkdir -p "$sp_pos_lease_bin"
  sp_pos_new=$(printf 'owed-run record\n\n%s\n' "$(run_line "$sp_pr101_head" 'build @train -j 1')" |
    git -C "$sp_work" commit-tree "$sp_pr101_head^{tree}" -p "$sp_pr101_head")
  cat >"$sp_pos_lease_bin/git" <<POSLEASEGIT
#!/bin/sh
for a do
  case \$a in
    push)
      "$GIT" -C "$sp_work" push -q -f "$sp_remote" "\${SP_POS_REPLACEMENT}:refs/owed-runs/$sp_pr101_head" || exit 2
      exec "$GIT" "\$@" ;;
  esac
done
exec "$GIT" "\$@"
POSLEASEGIT
  chmod +x "$sp_pos_lease_bin/git"
  pos_lease_rc=0
  (cd "$sp_work" && SP_POS_REPLACEMENT=$sp_pos_new \
    PATH=$sp_pos_lease_bin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sp_remote \
    "$BASH" tools/owed-run.sh prune "$sp_pr101_head") >"$TMP/owed-out" 2>&1 || pos_lease_rc=$?
  pos_lease_oid=$(git -C "$sp_work" ls-remote "$sp_remote" "refs/owed-runs/$sp_pr101_head" | awk '{ print $1 }')
  if grep -qFx "owed-run: prune: the delete push to $sp_remote failed (prune [HEAD...])" "$TMP/owed-out"; then
    report 0 'failed delete push names the positional prune form'
  else
    report 1 'failed delete push names the positional prune form' "$(cat "$TMP/owed-out")"
  fi
  if [ "$pos_lease_rc" = 2 ] && [ "$pos_lease_oid" = "$sp_pos_new" ]; then
    report 0 'positional prune rejects a concurrently updated record with --force-with-lease'
  else
    report 1 'positional prune rejects a concurrently updated record with --force-with-lease' \
      "rc=$pos_lease_rc oid=$pos_lease_oid expected=$sp_pos_new out=$(cat "$TMP/owed-out")"
  fi

  # A stale lease must leave the other delete in the same push eligible.
  sp_owed add "$(run_line "$sp_pr101_c1" 'runtest -j 4')"
  pos_delete_seed_rc=$orc
  pos_delete_rc=0
  (cd "$sp_work" && LC_ALL=C SP_POS_REPLACEMENT= \
    PATH=$sp_pos_lease_bin:$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$sp_remote \
    "$BASH" tools/owed-run.sh prune "$sp_pr101_head" "$sp_pr101_c1") >"$TMP/owed-out" 2>&1 || pos_delete_rc=$?
  pos_delete_out=$(cat "$TMP/owed-out")
  pos_other_ref_rc=0
  git -C "$sp_work" ls-remote --exit-code "$sp_remote" "refs/owed-runs/$sp_pr101_c1" \
    >/dev/null || pos_other_ref_rc=$?
  sp_owed prune "$sp_pr101_head"
  if [ "$pos_delete_seed_rc" = 0 ] && [ "$pos_delete_rc" = 2 ] && [ "$pos_other_ref_rc" = 2 ] &&
     grep -qF 'stale info' <<<"$pos_delete_out" &&
     [ "$orc" = 0 ] && grep -qF "no refs/owed-runs/$sp_pr101_head" "$TMP/owed-out"; then
    report 0 'a concurrent deletion rejects one lease, permits other deletes, and leaves no ref to retry'
  else
    report 1 'a concurrent deletion rejects one lease, permits other deletes, and leaves no ref to retry' \
      "seed=$pos_delete_seed_rc; race=$pos_delete_rc ($pos_delete_out); other ref lookup=$pos_other_ref_rc; retry=$orc ($(cat "$TMP/owed-out"))"
  fi
fi

finish
