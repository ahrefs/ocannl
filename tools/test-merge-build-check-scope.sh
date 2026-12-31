#!/usr/bin/env bash
# Selection, tier order and timing, hand-run markers, and scoped harness reach.
# Coverage accepts an exact named-dependency row for an alias in the selected test list.
# The real-ask fixture exercises the production allowlist with literal and refused rows.
# The #mapping leg pins what a manifest edit reaches, the members' declarations included:
# affected-reads: @declarations --only '#mapping'
# Usage: tools/test-merge-build-check-scope.sh [--keep] [--only REGEX] [--list-legs]
. "$(cd "$(dirname "$0")" && pwd)/test-merge-build-check-common.sh"

if harness_leg 'a script the head side changed selects the harness tier #select'; then
  R=$BOTH_SCRIPT plan
  if [ "$rc" = 0 ] && has 'harness tier: a script changed on the head side -- tools/sub/a.sh matches *.sh' &&
     has 'compile tier: dune build @check @test/operations/scans (always)'; then
    report 0 'a script the head side changed selects the harness tier'
  else report 1 'a script the head side changed selects the harness tier' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'a script the base side alone changed is not the change of the head side #select'; then
  R=$APART plan
  if [ "$rc" = 0 ] && has 'harness tier: no script changed on the head side -- none of the 2 path(s) it changed matches *.sh tools/*.pl tools/*.py' &&
     has 'harness tier: skipped -- the 2 path(s) the head side changed reach no harness'; then
    report 0 'the head side changed no script and reaches no harness: the tier is skipped'
  else report 1 'the head side changed no script and reaches no harness: the tier is skipped' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'a rename counts by its other name, and only a script name selects #select'; then
  for target in r.sh r.md; do
    fixture "rename-$target"
    git -C "$R" mv r.txt "$target" && commit_on base
    git -C "$R" checkout -q side && last r.txt && commit_on side && merge_side
    plan
    case $target in
      r.sh) want='harness tier: a script changed on the head side -- r.txt was renamed from or to r.sh, which matches *.sh' ;;
      r.md) want='harness tier: no script changed on the head side -- none of the 1 path(s) it changed matches *.sh tools/*.pl tools/*.py' ;;
    esac
    if [ "$rc" = 0 ] && has "$want"; then
      report 0 "a rename to $target on the base, an edit of its old name on the head"
    else report 1 "a rename to $target on the base, an edit of its old name on the head" "exit $rc; $(cat "$TMP/out")"; fi
  done
  # The head renames, the base edits the old name: the pair is read from either side.
  fixture rename-head
  last r.txt && commit_on base
  git -C "$R" checkout -q side && git -C "$R" mv r.txt r.sh && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'harness tier: a script changed on the head side -- r.sh matches *.sh'; then
    report 0 'a rename on the head counts too'
  else report 1 'a rename on the head counts too' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'what cannot be read runs the whole harness tier #select'; then
  fixture one-parent
  plan
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- HEAD is not a two-parent merge, so the whole harness tier runs'; then
    report 0 'a one-parent HEAD runs the whole harness tier'
  else report 1 'a one-parent HEAD runs the whole harness tier' "exit $rc; $(cat "$TMP/out")"; fi
  # A name git quotes is one this script does not decode, so it cannot rule the path out.
  fixture quoted
  first x.ml && printf 'x\n' >"$R/q\"uote.txt" && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- git quoted a path one side changed, so the whole harness tier runs'; then
    report 0 'a path git quotes runs the whole harness tier'
  else report 1 'a path git quotes runs the whole harness tier' "exit $rc; $(cat "$TMP/out")"; fi
  R=$APART plan --all
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- --all'; then
    report 0 '--all runs the whole harness tier on a merge that would skip it'
  else report 1 '--all runs the whole harness tier on a merge that would skip it' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'failed head-path sort keeps the whole harness and traced-compile tiers #select'; then
  mkdir -p "$TMP/head-sort-bin"
  cat >"$TMP/head-sort-bin/sort" <<'SHIM'
#!/bin/sh
# The fixture's head changed m.txt and x.ml. Returning just m.txt would narrow both tiers.
cat >/dev/null
if [ "$FAKE_SORT_OUTPUT" = partial ]; then printf '%s\n' m.txt; fi
exit 2
SHIM
  chmod +x "$TMP/head-sort-bin/sort"
  R=$APART
  sort_reason='could not sort the paths the head side changed (sort -u exit 2)'
  for host in linux darwin; do
    case $host in
      linux) want_rc=0 want_plan='ship-pr-merge-plan: nothing-owed' ;;
      darwin) want_rc=1 want_plan="tests tier unreadable: $sort_reason, so non-Linux cannot verify whether a shell source changed" ;;
    esac
    for output in empty partial; do
      FAKE_SORT_OUTPUT=$output run "$TMP/head-sort-bin:$TMP/${host}bin:$TMP/dunebin" --plan-merge
      if [ "$rc" = "$want_rc" ] && has "$want_plan" &&
         has "harness tier: SELECTED -- $sort_reason, so the whole harness tier runs" &&
         has "traced-compile tier: SELECTED -- $sort_reason, so the traced-compile tier runs" &&
         { [ "$host" = linux ] || ! has 'ship-pr-merge-plan:'; }; then
        report 0 "$host keeps both tiers after a failed head-path sort with $output output"
      else report 1 "$host keeps both tiers after a failed head-path sort with $output output" "exit $rc; $(cat "$TMP/out")"; fi
    done
  done
  FAKE_SORT_OUTPUT=empty run "$TMP/head-sort-bin:$TMP/linuxbin" --plan --all
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- --all' && has "traced-compile tier: SELECTED -- $sort_reason"; then
    report 0 '--all keeps its harness selection reason when the head-path sort fails'
  else report 1 '--all keeps its harness selection reason when the head-path sort fails' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'tensor, arrayjit and context interface changes select the traced-compile tier, and other paths do not #select'; then
  traced_fixture() { # NAME: repo with sample paths under tensor/, arrayjit/, context/, lib/, test/, docs/
    fixture "$1"
    mkdir -p "$R/tensor/sub" "$R/arrayjit/lib" "$R/context" "$R/lib" "$R/test/operations" "$R/docs"
    for f in tensor/fixture_iface.mli tensor/sub/fixture_nested.mli tensor/fixture_impl.ml \
             arrayjit/lib/fixture_iface.mli arrayjit/lib/fixture_impl.ml \
             context/fixture_iface.mli context/fixture_impl.ml \
             lib/fixture_iface.mli test/operations/fixture_helper.mli docs/fixture_notes.md; do
      printf '1\n2\n3\n4\n5\n6\n' >"$R/$f"
    done
    git -C "$R" add -A && git -C "$R" commit -q -m 'seed interfaces' && git -C "$R" branch -f side
  }
  for path_case in \
      'tensor/fixture_iface.mli|SELECTED|tensor/fixture_iface.mli matches tensor/*.mli' \
      'tensor/sub/fixture_nested.mli|SELECTED|tensor/sub/fixture_nested.mli matches tensor/*.mli' \
      'arrayjit/lib/fixture_iface.mli|SELECTED|arrayjit/lib/fixture_iface.mli matches arrayjit/*.mli' \
      'context/fixture_iface.mli|SELECTED|context/fixture_iface.mli matches context/*.mli' \
      'tensor/fixture_impl.ml|skipped|none of the 1 path(s)' \
      'arrayjit/lib/fixture_impl.ml|skipped|none of the 1 path(s)' \
      'context/fixture_impl.ml|skipped|none of the 1 path(s)' \
      'lib/fixture_iface.mli|skipped|none of the 1 path(s)' \
      'test/operations/fixture_helper.mli|skipped|none of the 1 path(s)' \
      'docs/fixture_notes.md|skipped|none of the 1 path(s)'; do
    p=${path_case%%|*} rest=${path_case#*|}
    want_state=${rest%%|*} want_why=${rest#*|}
    traced_fixture "traced-edit-$(printf '%s' "$p" | tr '/.' '--')"
    first x.ml && commit_on base
    git -C "$R" checkout -q side && last "$p" && commit_on side && merge_side
    plan
    if [ "$rc" = 0 ] && has "traced-compile tier: $want_state -- $want_why"; then
      report 0 "editing $p leaves traced-compile tier $want_state"
    else report 1 "editing $p leaves traced-compile tier $want_state" "exit $rc; $(cat "$TMP/out")"; fi
  done
  # Added and deleted interface files under tensor/ and arrayjit/ select the tier.
  traced_fixture traced-add-arrayjit
  first x.ml && commit_on base
  git -C "$R" checkout -q side && printf 'val x : int\n' >"$R/arrayjit/lib/fixture_added.mli" && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- arrayjit/lib/fixture_added.mli matches arrayjit/*.mli'; then
    report 0 'adding arrayjit/lib/fixture_added.mli selects traced-compile tier'
  else report 1 'adding arrayjit/lib/fixture_added.mli selects traced-compile tier' "exit $rc; $(cat "$TMP/out")"; fi
  traced_fixture traced-del-tensor
  first x.ml && commit_on base
  git -C "$R" checkout -q side && git -C "$R" rm -q tensor/fixture_iface.mli && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- tensor/fixture_iface.mli matches tensor/*.mli'; then
    report 0 'deleting tensor/fixture_iface.mli selects traced-compile tier'
  else report 1 'deleting tensor/fixture_iface.mli selects traced-compile tier' "exit $rc; $(cat "$TMP/out")"; fi
  # A rename counts by either name (head-side rename out of tensor/, into arrayjit/, and base-side rename).
  traced_fixture traced-rename-out
  first x.ml && commit_on base
  git -C "$R" checkout -q side && git -C "$R" mv tensor/fixture_iface.mli lib/fixture_moved.mli && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- tensor/fixture_iface.mli matches tensor/*.mli'; then
    report 0 'renaming tensor/fixture_iface.mli out to lib/ selects traced-compile tier by its old name'
  else report 1 'renaming tensor/fixture_iface.mli out to lib/ selects traced-compile tier by its old name' "exit $rc; $(cat "$TMP/out")"; fi
  traced_fixture traced-rename-in
  first x.ml && commit_on base
  git -C "$R" checkout -q side && git -C "$R" mv lib/fixture_iface.mli arrayjit/lib/fixture_moved.mli && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- arrayjit/lib/fixture_moved.mli matches arrayjit/*.mli'; then
    report 0 'renaming lib/fixture_iface.mli into arrayjit/ selects traced-compile tier by its new name'
  else report 1 'renaming lib/fixture_iface.mli into arrayjit/ selects traced-compile tier by its new name' "exit $rc; $(cat "$TMP/out")"; fi
  traced_fixture traced-rename-base
  git -C "$R" mv lib/fixture_iface.mli tensor/fixture_moved.mli && commit_on base
  git -C "$R" checkout -q side && last lib/fixture_iface.mli && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- lib/fixture_iface.mli was renamed from or to tensor/fixture_moved.mli, which matches tensor/*.mli'; then
    report 0 'editing a path the base side renamed into tensor/*.mli selects traced-compile tier'
  else report 1 'editing a path the base side renamed into tensor/*.mli selects traced-compile tier' "exit $rc; $(cat "$TMP/out")"; fi
  # Base-side-only interface change does not trigger traced-compile for the PR side.
  traced_fixture traced-base-only
  first tensor/fixture_iface.mli && first arrayjit/lib/fixture_iface.mli && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: skipped -- none of the 1 path(s)'; then
    report 0 'a base-side-only interface change does not select traced-compile tier'
  else report 1 'a base-side-only interface change does not select traced-compile tier' "exit $rc; $(cat "$TMP/out")"; fi
  # Quoted-path fallback: base-side quoted non-interface path keeps exact traced-compile selection.
  traced_fixture traced-quoted-nonmatch
  printf 'q\n' >"$R/q\"uote.txt" && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: skipped -- no path the head side changed matches tensor/*.mli arrayjit/*.mli context/*.mli'; then
    report 0 'a base-side quoted path beside a non-interface head edit skips traced-compile tier'
  else report 1 'a base-side quoted path beside a non-interface head edit skips traced-compile tier' "exit $rc; $(cat "$TMP/out")"; fi
  traced_fixture traced-quoted-match
  printf 'q\n' >"$R/q\"uote.txt" && commit_on base
  git -C "$R" checkout -q side && last arrayjit/lib/fixture_iface.mli && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- arrayjit/lib/fixture_iface.mli matches arrayjit/*.mli'; then
    report 0 'a base-side quoted path beside an arrayjit/*.mli head edit selects traced-compile tier'
  else report 1 'a base-side quoted path beside an arrayjit/*.mli head edit selects traced-compile tier' "exit $rc; $(cat "$TMP/out")"; fi
  traced_fixture traced-quoted-head-match
  first x.ml && commit_on base
  git -C "$R" checkout -q side && printf 'val q : int\n' >"$R/tensor/q\"uote.mli" && commit_on side && merge_side
  plan
  if [ "$rc" = 0 ] && has 'traced-compile tier: SELECTED -- quoted path tensor/q\"uote.mli matches tensor/*.mli'; then
    report 0 'a quoted matching PR path (tensor/q"uote.mli) preserves its escaped path in the plan'
  else report 1 'a quoted matching PR path (tensor/q"uote.mli) preserves its escaped path in the plan' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'a run builds the selected tiers in order and stops at the first failure #run'; then
  R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "build --root . @check @test/operations/scans
shell --jobs 4" ] && has 'merge-build-check: passed'; then
    report 0 'a selected harness tier runs after the compile tier'
  else report 1 'a selected harness tier runs after the compile tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  R=$APART run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = 'build --root . @check @test/operations/scans' ]; then
    report 0 'a skipped harness tier does not run'
  else report 1 'a skipped harness tier does not run' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_DUNE_RC=3 R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = 'build --root . @check @test/operations/scans' ] &&
     has 'compile tier FAILED (dune exit 3)'; then
    report 0 'a failing compile tier exits 1 before the harness tier'
  else report 1 'a failing compile tier exits 1 before the harness tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_SHELL_RC=1 R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 1 ] && has 'harness tier FAILED (tools/test-harnesses.sh exit 1)' && ! has 'merge-build-check: passed'; then
    report 0 'a failing harness tier exits 1'
  else report 1 'a failing harness tier exits 1' "exit $rc; $(cat "$TMP/out")"; fi
fi

# ship-pr compares exact log lines from a failed merge and the base alone.
# Standalone failures and successful ship-pr builds still report their timing.
if harness_leg 'tier timings and stable ship-pr failure logs #run'; then
  timing() { grep -qE "^merge-build-check: $1 tier $2 in $3s" "$TMP/out"; }
  export FAKE_MEMBER_TIMING='HARNESS tools/test-fixture.sh finished in 1s (exit 0)'
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    FAKE_TIER_DELAY=1 R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 0 ] && timing format passed '[0-9]+' && timing compile passed '[1-9][0-9]*' &&
     timing tests passed '[0-9]+' && timing harness passed '[1-9][0-9]*' && has "$FAKE_MEMBER_TIMING"; then
    report 0 'a successful ship-pr build reports all four tier times and the harness member rows'
  else report 1 'a successful ship-pr build reports all four tier times and the harness member rows' "exit $rc; $(cat "$TMP/out")"; fi
  FAKE_SHELL_RC=1 FAKE_TIER_DELAY=1 R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 1 ] && timing compile passed '[1-9][0-9]*' && timing harness FAILED '[1-9][0-9]*' &&
     has 'harness tier FAILED (tools/test-harnesses.sh exit 1)' && has "$FAKE_MEMBER_TIMING"; then
    report 0 'a standalone failure reports both passed and failed tier times'
  else report 1 'a standalone failure reports both passed and failed tier times' "exit $rc; $(cat "$TMP/out")"; fi
  for delay in 0 1; do
    SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
      FAKE_SHELL_RC=1 FAKE_TIER_DELAY=$delay R=$BOTH_SCRIPT run "$TMP/dunebin"
    case $delay in 0) first_rc=$rc; cp "$TMP/out" "$TMP/out-first" ;; esac
  done
  if [ "$first_rc" = 1 ] && [ "$rc" = 1 ] && cmp -s "$TMP/out-first" "$TMP/out" &&
     ! grep -qE ' tier (passed|FAILED) in [0-9]+s' "$TMP/out" && ! has "$FAKE_MEMBER_TIMING"; then
    report 0 'failed ship-pr builds produce identical whole logs across different durations'
  else report 1 'failed ship-pr builds produce identical whole logs across different durations' \
    "exits $first_rc, $rc; $(diff "$TMP/out-first" "$TMP/out")"; fi
  unset FAKE_MEMBER_TIMING
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    FAKE_TERM_DURING_DUNE=1 R=$BOTH_SCRIPT run "$TMP/dunebin"
  if [ "$rc" = 143 ] && has 'format tier passed' &&
     ! grep -qE '^merge-build-check: .* tier (passed|FAILED) in [0-9]+s' "$TMP/out"; then
    report 0 'TERM during a ship-pr compile keeps the completed format timing out of the log'
  else report 1 'TERM during a ship-pr compile keeps the completed format timing out of the log' \
    "exit $rc; $(cat "$TMP/out")"; fi
fi

# The scope. FAKE_REACH stands for the mapping; the fixtures above reach nothing without it, which
# is why they run the whole tier.
reach_of() { # PATH...: each PATH reaches tools/test-one.sh
  local p
  for p do printf '%s\ttools/test-one.sh\n' "$p"; done >"$TMP/reach"
}
empty_reach
if harness_leg 'a change reaching one member runs that member, and no more #scope'; then
  # Scope legs isolate local harness-tier narrowing independently of the host OS; #linux-shell
  # below pins the Darwin/Linux owed-run gate explicitly.
  scope_bin=$TMP/linuxbin:$TMP/dunebin
  reach_of tools/sub/a.sh
  R=$BOTH_SCRIPT plan
  if [ "$rc" = 0 ] && has 'harness tier: a script changed on the head side -- tools/sub/a.sh matches *.sh' &&
     has 'harness tier: SELECTED -- scoped to what the 1 path(s) the head side changed reach:' && has 'merge-build-check:   tools/test-one.sh'; then
    report 0 '--plan names what the change reaches'
  else report 1 '--plan names what the change reaches' "exit $rc; $(cat "$TMP/out")"; fi
  R=$BOTH_SCRIPT run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
shell --jobs 4 --affected --files tools/sub/a.sh" ] && has 'merge-build-check: passed'; then
    report 0 'a reached change runs its scoped tier, the whole tier not at all'
  else report 1 'a reached change runs its scoped tier, the whole tier not at all' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_SCOPED_RC=1 R=$BOTH_SCRIPT run "$scope_bin"
  if [ "$rc" = 1 ] && [ "$(grep -c '^shell ' "$TMP/record")" = 1 ] && has 'harness tier FAILED (tools/test-harnesses.sh exit 1)'; then
    report 0 'a failing scoped tier exits 1, with no whole tier to fall back on'
  else report 1 'a failing scoped tier exits 1, with no whole tier to fall back on' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # Every path the head side changed is asked about, a non-script too; a rename by both its names.
  fixture ask-all
  first tools/sub/a.sh && first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && last x.ml && commit_on side && merge_side
  reach_of tools/sub/a.sh
  run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2p "$TMP/record")" = 'shell --jobs 4 --affected --files tools/sub/a.sh x.ml' ]; then
    report 0 'every path the head side changed is asked about, a non-script too'
  else report 1 'every path the head side changed is asked about, a non-script too' "exit $rc; $(cat "$TMP/record")"; fi
  fixture ask-rename
  git -C "$R" mv r.txt r.sh && commit_on base
  git -C "$R" checkout -q side && last r.txt && commit_on side && merge_side
  reach_of r.sh
  run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2p "$TMP/record")" = 'shell --jobs 4 --affected --files r.txt r.sh' ]; then
    report 0 'a rename is asked about by both its names'
  else report 1 'a rename is asked about by both its names' "exit $rc; $(cat "$TMP/record")"; fi
  # The change is the head side's alone: nothing has to have changed on the base side (the merge
  # `trigger always` builds when the base has not moved), and a non-script that reaches a member
  # runs it with no script changed at all.
  fixture head-only
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  reach_of tools/sub/a.sh
  run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2p "$TMP/record")" = 'shell --jobs 4 --affected --files tools/sub/a.sh' ]; then
    report 0 'a script the head side alone changed runs what it reaches'
  else report 1 'a script the head side alone changed runs what it reaches' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  fixture non-script
  first tools/sub/a.sh && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  reach_of x.ml
  run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2p "$TMP/record")" = 'shell --jobs 4 --affected --files x.ml' ] &&
     has 'harness tier: no script changed on the head side -- none of the 1 path(s) it changed matches *.sh tools/*.pl tools/*.py' &&
     has 'harness tier: SELECTED -- scoped to what the 1 path(s) the head side changed reach:'; then
    report 0 'a non-script the head side changed runs the member it reaches, no script changed'
  else report 1 'a non-script the head side changed runs the member it reaches, no script changed' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # The build of the base alone: the base's tree on the merge's two parents, as ship-pr commits it.
  fixture base-alone
  first tools/sub/a.sh && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && commit_on side && merge_side
  reach_of tools/sub/a.sh
  plan
  cp "$TMP/out" "$TMP/merge-plan"
  sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$R" checkout -q --detach "$sha" && plan
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- scoped to' && cmp -s "$TMP/out" "$TMP/merge-plan"; then
    report 0 'the build of the base alone selects and narrows as the merge does'
  else report 1 'the build of the base alone selects and narrows as the merge does' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'what the scope cannot establish runs the whole tier, never less #scope'; then
  scope_bin=$TMP/linuxbin:$TMP/dunebin
  fixture two-scripts
  first tools/sub/a.sh && first b.sh && first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && last b.sh && last x.ml && commit_on side && merge_side
  TWO_SCRIPTS=$R
  # One script reached, the other not: the reached one must not hide it.
  reach_of tools/sub/a.sh
  R=$TWO_SCRIPTS run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2,\$p "$TMP/record")" = 'shell --jobs 4' ] &&
     has 'harness tier: SELECTED -- whole -- no harness reaches b.sh'; then
    report 0 'a script no member reaches runs the whole tier, though another is reached'
  else report 1 'a script no member reaches runs the whole tier, though another is reached' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  reach_of tools/sub/a.sh b.sh
  FAKE_ASK_RC=2 R=$TWO_SCRIPTS run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2,\$p "$TMP/record")" = 'shell --jobs 4' ] &&
     has 'harness tier: SELECTED -- whole -- what b.sh reaches could not be asked (test-harnesses.sh exit 2)'; then
    report 0 'a failed ask runs the whole tier'
  else report 1 'a failed ask runs the whole tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # Each script alone answers, the joint ask does not.
  FAKE_ASK_FAILS_ON=x.ml R=$TWO_SCRIPTS run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2,\$p "$TMP/record")" = 'shell --jobs 4' ] &&
     has 'harness tier: SELECTED -- whole -- what the paths the head side changed reach could not be asked'; then
    report 0 'a failed ask for the paths together runs the whole tier'
  else report 1 'a failed ask for the paths together runs the whole tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_SCOPED_RC=2 R=$TWO_SCRIPTS run "$scope_bin"
  if [ "$rc" = 0 ] && [ "$(sed -n 2,\$p "$TMP/record")" = 'shell --jobs 4 --affected --files b.sh tools/sub/a.sh x.ml
shell --jobs 4' ] && has 'the scoped run was refused (exit 2), no member run; running the whole tier'; then
    report 0 'a scoped run refused before any member started runs the whole tier'
  else report 1 'a scoped run refused before any member started runs the whole tier' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  FAKE_SCOPED_RC=2 FAKE_SHELL_RC=1 R=$TWO_SCRIPTS run "$scope_bin"
  if [ "$rc" = 1 ] && has 'harness tier FAILED (tools/test-harnesses.sh exit 1)'; then
    report 0 'the whole tier a refusal falls back on still decides'
  else report 1 'the whole tier a refusal falls back on still decides' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'hand-run shell markers preserve harness scope #hand-run'; then
  harness_require perl
  fixture hand-run
  cp "$HERE/affected-tests.sh" "$R/tools/" || exit 2
  mkdir -p "$R/test/metal_probe" "$R/benchmarks" || exit 2
  # This fixture hands the plan the real marker and harness reader, with a
  # one-member manifest and no Dune. Keep fixture marker syntax out of the
  # hosting harness's own comment header.
  cat >"$R/tools/test-harnesses.sh" <<'FAKE'
#!/usr/bin/env bash
if [ "$*" = --list ]; then
  printf '%s\n' tools/test-one.sh
elif [ "$1" = --affected ]; then
  shift 2
  exec bash "$(dirname "$0")/affected-tests.sh" --harnesses "$@"
else
  printf 'shell %s\n' "$*" >>"$FAKE_RECORD"
fi
FAKE
  printf '%s\n' '#!/bin/sh' ':' >"$R/tools/test-one.sh"
  # Build the fixture names from parts so the reach reader does not mistake
  # this harness's scratch files for the real drivers.
  sh_ext=.sh
  marker_word=harness
  marker="# ${marker_word}: none -- exclusive diagnostic session"
  cell=test/metal_probe/run_cells$sh_ext
  cost=benchmarks/gh1529_nvrtc_cost$sh_ext
  for p in "$cell" "$cost"; do printf '%s\n' '#!/bin/sh' ':' >"$R/$p"; done
  commit_on base && git -C "$R" branch -f side HEAD && git -C "$R" checkout -q side || exit 2
  for p in "$cell" "$cost"; do
    printf '%s\n' '#!/bin/sh' "$marker" ':' >"$R/$p"
  done
  commit_on side && merge_side || exit 2
  plan
  if [ "$rc" = 0 ] && has 'harness tier: skipped -- the 2 path(s) the head side changed reach no harness'; then
    report 0 'both hand-run witnesses select no harness'
  else report 1 'both hand-run witnesses select no harness' "exit $rc; $(cat "$TMP/out")"; fi

  git -C "$R" checkout -q side || exit 2
  printf '%s\n' '#!/bin/sh' ': # edited without a marker' >"$R/$cost"
  commit_on side && merge_side || exit 2
  run "$TMP/dunebin"
  if [ "$rc" = 0 ] && has "harness tier: SELECTED -- whole -- no harness reaches $cost" &&
     grep -qxF "shell --jobs 4" "$TMP/record"; then
    report 0 'an unmarked, unreached script still selects the whole tier'
  else report 1 'an unmarked, unreached script still selects the whole tier' "exit $rc; $(cat "$TMP/out")"; fi

  check_markers() {
    rc=0
    (cd "$R" && bash tools/affected-tests.sh --harnesses --files x.ml) >"$TMP/out" 2>&1 || rc=$?
  }
  # Ask about an unrelated path. Adding a consumer must fail even when the
  # marked script itself does not change.
  printf '%s\n' "sh $cell" >>"$R/tools/test-one.sh"
  check_markers
  if [ "$rc" = 2 ] && has "$cell:2: harness marker conflicts with reach from tools/test-one.sh"; then
    report 0 'adding a harness consumer of a marked script is refused'
  else report 1 'adding a harness consumer of a marked script is refused' "exit $rc; $(cat "$TMP/out")"; fi
  git -C "$R" restore tools/test-one.sh || exit 2
  printf '(rule (enabled_if false) (alias runtest-probe) (action (run sh %%{dep:%s})))\n' "$cell" >"$R/dune"
  check_markers
  if [ "$rc" = 2 ] && has "$cell:2: harness marker conflicts with a literal reference in dune"; then
    report 0 'adding a Dune rule that names a marked script is refused across guards'
  else report 1 'adding a Dune rule that names a marked script is refused across guards' "exit $rc; $(cat "$TMP/out")"; fi
  mkdir -p "$R/rules" || exit 2
  printf '(include rules/outer.inc)\n' >"$R/dune"
  printf '(include inner.inc)\n' >"$R/rules/outer.inc"
  printf '(rule (alias runtest-probe) (deps %s) (action (progn)))\n' "$cell" >"$R/rules/inner.inc"
  check_markers
  if [ "$rc" = 2 ] && has "$cell:2: harness marker conflicts with a literal reference in rules/inner.inc"; then
    report 0 'a nested Dune include resolves from the file that includes it'
  else report 1 'a nested Dune include resolves from the file that includes it' "exit $rc; $(cat "$TMP/out")"; fi

  printf '(rule (alias runtest-probe) (deps (:include deps.sexp)) (action (progn)))\n' >"$R/dune"
  printf '(%s)\n' "$cell" >"$R/deps.sexp"
  check_markers
  if [ "$rc" = 2 ] && has "$cell:2: harness marker conflicts with a literal reference in deps.sexp"; then
    report 0 'a literal reference in a dependency include is refused'
  else report 1 'a literal reference in a dependency include is refused' "exit $rc; $(cat "$TMP/out")"; fi

  printf '; (rule (action (run sh %s)))\n(rule (alias runtest-probe) (deps (glob_files_rec test/*%s)) (action (progn)))\n' \
    "$cell" "${cell##*/}" >"$R/dune"
  check_markers
  if [ "$rc" = 0 ] && has '0 harness command(s) from 1 changed path(s)'; then
    report 0 'a Dune comment and a bulk dependency leave the marker valid'
  else report 1 'a Dune comment and a bulk dependency leave the marker valid' "exit $rc; $(cat "$TMP/out")"; fi
  printf '%s\n' '#!/bin/sh' ':' "$marker" >"$R/$cell"
  check_markers
  if [ "$rc" = 2 ] && has "$cell:3: harness marker must be in the header"; then
    report 0 'a marker after the header is refused'
  else report 1 'a marker after the header is refused' "exit $rc; $(cat "$TMP/out")"; fi
  printf '%s\n' '#!/bin/sh' ": $marker" >"$R/$cell"
  check_markers
  if [ "$rc" = 2 ] && has "$cell:2: harness marker must be in the header"; then
    report 0 'an inline marker after shell code is refused'
  else report 1 'an inline marker after shell code is refused' "exit $rc; $(cat "$TMP/out")"; fi
  git -C "$R" restore "$cell" || exit 2
  git -C "$R" config core.quotePath true || exit 2
  quoted="$R/$(printf 'caf\303\251.sh')"
  printf '%s\n' '#!/bin/sh' "$marker" ':' >"$quoted"
  check_markers
  if [ "$rc" = 2 ] && has 'harness marker requires a shell script path'; then
    report 0 'a marker on a Git-quoted path outside the scanner grammar is refused'
  else report 1 'a marker on a Git-quoted path outside the scanner grammar is refused' "exit $rc; $(cat "$TMP/out")"; fi
fi

# A script no member reaches is covered by an alias the tests tier runs whose rule names it
# (gh-ocannl-2304): affected's exact `named as a dependency` line, for an alias of the list run
# here. The issue's two shapes -- a script beside its owning test, one a test elsewhere names --
# and an unmapped one. The paths are the fixture's own: a repository path named here would be
# one this harness reaches (affected's harness reader), handing it every edit of that script.
if harness_leg 'a script an alias the tests tier runs names is covered, any other runs the whole tier #cover'; then
  SWEEP=ops/fixture_legs.sh CENSUS=tools/fixture-trace.sh
  SWEEP_ALIAS=@ops/runtest-fixture_owner CENSUS_ALIAS=@bench/runtest-fixture_orchestrate
  named_by() { # SCRIPT ALIAS...: affected's line for each ALIAS naming SCRIPT
    local s=$1 a
    shift
    for a do printf 'affected: %s: named as a dependency by the rule of %s\n' "$s" "$a"; done
  }
  cover_fixture() { # NAME PATH...: a fixture whose head side edits each PATH (they exist on both)
    local n=$1 f
    shift
    fixture "$n"
    mkdir -p "$R/ops" "$R/tools"
    for f in "$SWEEP" "$CENSUS" tools/unmapped.sh; do printf '1\n2\n3\n4\n5\n6\n' >"$R/$f"; done
    git -C "$R" add -A && git -C "$R" commit -q -m 'the scripts' && git -C "$R" branch -f side
    first x.ml && commit_on base
    git -C "$R" checkout -q side
    for f do last "$f"; done
    commit_on side && merge_side
  }
  printf '%s\n' @a/runtest-x "$SWEEP_ALIAS" "$CENSUS_ALIAS" >"$TMP/cover-list"
  { named_by "$SWEEP" "$SWEEP_ALIAS"; named_by "$CENSUS" "$CENSUS_ALIAS"; } >"$TMP/cover-named"
  : >"$TMP/reach"
  covered() { # LABEL SCRIPT ALIAS: a full run built the list, ran no harness and said why
    if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE
build --root . -j 4 $(tr '\n' ' ' <"$TMP/cover-list" | sed 's/ $//')" ] &&
       has "harness tier: PENDING -- no harness reaches $2: whole unless" &&
       has "harness tier: $2 is named as a dependency by $3, which the tests tier runs" &&
       has 'harness tier: skipped -- the 1 path(s) the head side changed reach no harness beyond the aliases the tests tier runs' &&
       has 'merge-build-check: passed'; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  }
  whole() { # LABEL WHY: a full run of the whole tier, for WHY
    if [ "$rc" = 0 ] && [ "$(grep '^shell ' "$TMP/record")" = 'shell --jobs 4' ] &&
       has "harness tier: SELECTED -- whole -- $2" && has 'merge-build-check: passed'; then
      report 0 "$1"
    else report 1 "$1" "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  }
  cover_fixture cover-sweep "$SWEEP"
  COVER_SWEEP=$R
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named run "$TMP/dunebin"
  covered "$SWEEP alone runs no harness: $SWEEP_ALIAS, which the tests tier runs, names it" "$SWEEP" "$SWEEP_ALIAS"
  sed '/^merge-build-check: passed$/q' "$TMP/out" >"$TMP/cover-merge"
  cover_fixture cover-census "$CENSUS"
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named run "$TMP/dunebin"
  covered "$CENSUS alone runs no harness: $CENSUS_ALIAS, which the tests tier runs, names it" "$CENSUS" "$CENSUS_ALIAS"
  cover_fixture cover-unmapped tools/unmapped.sh
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named run "$TMP/dunebin"
  whole 'an unmapped script no alias names runs the whole tier' \
    'no harness reaches tools/unmapped.sh, and no alias the tests tier runs names it as a dependency'
  # The negative control's case: the line is there, its alias is not in the list run here.
  printf '%s\n' @a/runtest-x "$CENSUS_ALIAS" >"$TMP/cover-short"
  FAKE_LIST=$TMP/cover-short FAKE_NAMED=$TMP/cover-named R=$COVER_SWEEP run "$TMP/dunebin"
  whole 'a script named only by an alias outside the list the tests tier runs runs the whole tier' \
    "no harness reaches $SWEEP, and no alias the tests tier runs names it as a dependency"
  # Whole lines only: a longer alias, a longer path, the line of another script.
  { named_by "$SWEEP" "${SWEEP_ALIAS}x"; named_by "${SWEEP}x" "$SWEEP_ALIAS"; named_by "$CENSUS" "$SWEEP_ALIAS"; } >"$TMP/cover-near"
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-near R=$COVER_SWEEP run "$TMP/dunebin"
  whole 'a line that names another alias, path or script covers nothing' \
    "no harness reaches $SWEEP, and no alias the tests tier runs names it as a dependency"
  # A cross-cutting change's first tier is the list run here.
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL R=$COVER_SWEEP owed "$OWED_FULL" add \
    "$(run_line "$(git -C "$COVER_SWEEP" rev-parse 'HEAD^2')" 'runtest -j 4')"
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named \
    OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL R=$COVER_SWEEP run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ -z "$(grep '^shell ' "$TMP/record")" ] &&
     has "harness tier: $SWEEP is named as a dependency by $SWEEP_ALIAS, which the tests tier runs"; then
    report 0 'a cross-cutting change'"'"'s first tier covers what an alias in it names'
  else report 1 'a cross-cutting change'"'"'s first tier covers what an alias in it names' "exit $rc; orc $orc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # With no first tier the list is OWED, not run here: nothing it names is covered.
  FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_TIER_RC=2 FAKE_TIER_VERDICT=cross-cutting \
    FAKE_TIER_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named OCANNL_TOOL_OWED_RUN_URL=$OWED_FULL R=$COVER_SWEEP run "$TMP/dunebin"
  whole 'a list OWED rather than run covers nothing' \
    "no harness reaches $SWEEP, and the tests tier runs no list here to cover it"
  # A covered script beside one a member reaches: the tier narrows to that member.
  cover_fixture cover-mixed "$SWEEP" tools/sub/a.sh
  reach_of tools/sub/a.sh
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named run "$TMP/linuxbin:$TMP/dunebin"
  if [ "$rc" = 0 ] && [ "$(grep '^shell ' "$TMP/record")" = "shell --jobs 4 --affected --files $SWEEP tools/sub/a.sh" ] &&
     has 'harness tier: SELECTED -- scoped to what the 2 path(s) the head side changed reach beyond the aliases the tests tier runs:'; then
    report 0 'a covered script beside a reached one runs what the change reaches'
  else report 1 'a covered script beside a reached one runs what the change reaches' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  : >"$TMP/reach"
  # --plan alone asks no list: the tier stays PENDING. A branch plan reads the list and settles it.
  R=$COVER_SWEEP plan
  if [ "$rc" = 0 ] && has "harness tier: PENDING -- no harness reaches $SWEEP: whole unless" &&
     ! has 'is named as a dependency by'; then
    report 0 '--plan alone prints the tier PENDING'
  else report 1 '--plan alone prints the tier PENDING' "exit $rc; $(cat "$TMP/out")"; fi
  fork_tip=$(git -C "$COVER_SWEEP" rev-parse 'HEAD^1')
  git -C "$COVER_SWEEP" checkout -q side
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named R=$COVER_SWEEP run "$TMP/dunebin" --plan --base "$fork_tip"
  if [ "$rc" = 0 ] && [ ! -s "$TMP/record" ] &&
     has "harness tier: $SWEEP is named as a dependency by $SWEEP_ALIAS, which the tests tier runs" &&
     has 'harness tier: skipped -- the 1 path(s) the head side changed reach no harness beyond the aliases the tests tier runs'; then
    report 0 'a branch plan prints the alias that covers the script, and why no harness runs'
  else report 1 'a branch plan prints the alias that covers the script, and why no harness runs' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  git -C "$COVER_SWEEP" checkout -q base
  # The build of the base alone reads the same coverage.
  sha=$(git -C "$COVER_SWEEP" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$COVER_SWEEP" checkout -q --detach "$sha"
  FAKE_LIST=$TMP/cover-list FAKE_NAMED=$TMP/cover-named R=$COVER_SWEEP run "$TMP/dunebin"
  if [ "$rc" = 0 ] && cmp -s <(sed '/^merge-build-check: passed$/q' "$TMP/out") "$TMP/cover-merge"; then
    report 0 'the build of the base alone reads the same coverage as the merge'
  else report 1 'the build of the base alone reads the same coverage as the merge' "exit $rc; $(diff "$TMP/cover-merge" <(sed '/^merge-build-check: passed$/q' "$TMP/out"))"; fi
fi

# The real tools/test-harnesses.sh on the real path of an ask, its `affected --harnesses` a
# stand-in printing FAKE_COMMANDS: the allowlist and the group are that script's, read here as the
# scope reads them. Its first case is the control: the stand-in's answer narrows the tier.
if harness_leg 'the real ask: an unrecognized line, an option-like path, another group #scope'; then
  fixture real-ask
  first tools/sub/a.sh && first x.ml && commit_on base
  git -C "$R" checkout -q side && last tools/sub/a.sh && last x.ml && commit_on side && merge_side
  cp "$HERE/test-harnesses.sh" "$R/tools/"
  printf '#!/bin/sh\ncat "$FAKE_COMMANDS"\n' >"$R/tools/test-run.sh"
  export FAKE_COMMANDS=$TMP/commands
  shell_member=$("$BASH" "$HERE/test-harnesses.sh" --shell --list | sed -n 1p)
  other_member=$("$BASH" "$HERE/test-harnesses.sh" --promotion --list | sed -n 1p)
  printf '%s\n' "$shell_member" >"$FAKE_COMMANDS"
  plan
  if [ "$rc" = 0 ] && has "merge-build-check:   $shell_member"; then
    report 0 'a member of the tier narrows it through the real ask'
  else report 1 'a member of the tier narrows it through the real ask' "exit $rc; $(cat "$TMP/out")"; fi
  # One leg of a member: the selector stands in the plan, as the scoped run gets it.
  printf "%s --only '^1:'\n" "$shell_member" >"$FAKE_COMMANDS"
  plan
  if [ "$rc" = 0 ] && has "merge-build-check:   $shell_member --only '^1:'"; then
    report 0 'a change reaching one leg narrows the tier to that leg'
  else report 1 'a change reaching one leg narrows the tier to that leg' "exit $rc; $(cat "$TMP/out")"; fi
  printf '%s\n' "$other_member" >"$FAKE_COMMANDS"
  plan
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- scoped to' && has "merge-build-check:   $other_member"; then
    report 0 'a member of another group narrows the tier too: every group is the tier'
  else report 1 'a member of another group narrows the tier too: every group is the tier' "exit $rc; $(cat "$TMP/out")"; fi
  printf '%s; touch evaluated\n' "$shell_member" >"$FAKE_COMMANDS"
  plan
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- whole -- what tools/sub/a.sh reaches could not be asked (test-harnesses.sh exit 2)' &&
     [ ! -e "$R/evaluated" ]; then
    report 0 'a line the allowlist does not recognize runs the whole tier'
  else report 1 'a line the allowlist does not recognize runs the whole tier' "exit $rc; $(cat "$TMP/out")"; fi
  # A changed path reading as an option: the same stand-in, which would answer, is never asked.
  fixture option-path
  printf '1\n2\n3\n4\n5\n6\n' >"$R/-dash.sh"
  git -C "$R" add -- ./-dash.sh && git -C "$R" commit -q -m 'a script named like an option' &&
    git -C "$R" branch -f side
  first ./-dash.sh && commit_on base
  git -C "$R" checkout -q side && last ./-dash.sh && commit_on side && merge_side
  cp "$HERE/test-harnesses.sh" "$R/tools/"
  printf '#!/bin/sh\ncat "$FAKE_COMMANDS"\n' >"$R/tools/test-run.sh"
  printf '%s\n' "$shell_member" >"$FAKE_COMMANDS"
  plan
  if [ "$rc" = 0 ] && has 'harness tier: SELECTED -- whole -- what -dash.sh reaches could not be asked (test-harnesses.sh exit 2)' &&
     has "test-harnesses.sh: --affected: '-dash.sh' is no repository path --files can ask about"; then
    report 0 'a changed path reading as an option runs the whole tier and shows the refusal'
  else report 1 'a changed path reading as an option runs the whole tier and shows the refusal' "exit $rc; $(cat "$TMP/out")"; fi
  unset FAKE_COMMANDS
fi

# This repository's own mapping, asked as the scope asks it: what a both-sides change to shared
# support reaches is the whole tier, every member loading it, and a manifest edit reaches the
# members that read the manifest, a small part of the tier (gh-ocannl-1994).
if harness_leg 'this repository: shared support reaches the tier, a manifest edit part of it #mapping'; then
  members_of() { "$BASH" "$HERE/test-harnesses.sh" "$@" 2>/dev/null | LC_ALL=C sort; }
  tier=$(members_of --list)
  support=$(members_of --affected --list --files scripts/harness-support.sh)
  manifest=$(members_of --affected --list --files tools/test-harnesses.sh)
  if [ -n "$tier" ] && [ "$support" = "$tier" ]; then
    report 0 'scripts/harness-support.sh reaches every member of the tier'
  else report 1 'scripts/harness-support.sh reaches every member of the tier' "tier: $tier; reached: $support"; fi
  outside=$(LC_ALL=C comm -13 <(printf '%s\n' "$tier") <(printf '%s\n' "$manifest"))
  # The members of tools/test-run.sh's harness are most of the tier's time: a literal naming the
  # manifest in one would hand it every manifest edit, for a harness that never reads the manifest.
  if [ -n "$manifest" ] && [ "$manifest" != "$tier" ] && [ -z "$outside" ] &&
     ! grep -q '^tools/test-test-run-' <<<"$manifest"; then
    report 0 'a manifest edit reaches some of the tier, not all of it, and nothing outside it'
  else report 1 'a manifest edit reaches some of the tier, not all of it, and nothing outside it' "reached: $manifest; outside the tier: $outside"; fi
fi

finish
