#!/usr/bin/env bash
# Tests for tools/test-run.sh: --subject and --subject-rev, which every member is run with, on
# tools/test-test-run-last.sh and on this member.
#
#   tools/test-test-run-subject.sh          # run every leg of this member
#   tools/test-test-run-subject.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-subject.sh --only '^102:'   # only the legs whose names match
#   tools/test-test-run-subject.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-subject.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Shape-reading boundary (102): the one prepush --list rule in proc_table_perl
# is the mutation seam. The nested run must fail at exactly the shared claim.
# Shape-reading boundary (102b): the stock-source check reads the literal
# stock path in one physical line. The mutant inserts that path immediately
# before the member's normal footer. The revision fixture compares commit IDs,
# the committed blob's checksum, revision-staged siblings (including a sibling
# absent from the working tree and a commit predating a sibling), missing-
# sibling refusal without working-tree fallback, and list_sourced_siblings'
# closed column-0 source-line allowlist.
# affected-reads: tools/test-test-run.sh --only '^102b:'
#
# Groups: #harness (102, 102b), #hermetic (70).
#
# Legs:
# 102 sits last: this harness, run on leg 99 with --subject naming a copy of
#      the script whose `prepush --list` rule is taken out of proc_table_perl,
#      exits 1 with exactly the one check that rule answers failed, having
#      printed the copy's digest; the option outranks the variable, and a
#      subject that is no file, or no value, is refused (gh-ocannl-1925).
# 102b. A committed subject survives an ambient foreign checkout, invalid
#      selectors refuse before the legs, and every dispatcher member uses the
#      first commit even if the ref moves. A literal stock read fails a member.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

# ---------------------------------------------------------------------------
# Leg 102: --subject tests the named file in place of tools/test-run.sh
# (gh-ocannl-1925)
# ---------------------------------------------------------------------------
# The control every change to the script wants -- "this leg fails against the
# script without it" -- as one option. The subject here is the script with one
# rule of proc_table_perl taken out: the line that keeps a queued `prepush
# --list` (which launches nothing) from reading as a launch in flight. This
# harness, run on leg 99 against it, must exit 1 with exactly one FAIL, the
# check that rule answers, and every other check of the leg passed: a subject
# that reached no fixture root would pass them all, one staged without what it
# sources would fail them all. The run's header carries the mutant's digest,
# and its variable names a file that does not exist, which the option
# outranks. The refusals are the same harness stopped before any leg.
subj_label="--subject tests the named copy: without the prepush --list rule, leg 99 fails in that one check alone"
subj_refuse_label="a subject that is no file, or no value, is refused before any leg, by the option and by the variable"
last_member=$HERE/test-test-run-last.sh # it holds leg 99
subj_run() { # MEMBER [NAME=VALUE...] -- [harness argv...]: sets subj_rc, subj_out
  local member=$1 envs=()
  shift
  while [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  subj_rc=0
  (
    unset OCANNL_TOOL_HARNESS_STRICT OCANNL_TOOL_HARNESS_EXPECTED_SKIPS \
      OCANNL_TOOL_HARNESS_NAME OCANNL_TOOL_HARNESS_SKIP_RECORD OCANNL_TOOL_HARNESS_DUNE_SKIP_RECORD \
      OCANNL_TOOL_HARNESS_SUBJECT
    mkdir -p "$TMP/subj/tmp"
    env ${envs[@]+"${envs[@]}"} TMPDIR="$TMP/subj/tmp" bash "$member" "$@"
  ) >"$TMP/subj/out" 2>&1 || subj_rc=$?
  subj_out=$(cat "$TMP/subj/out")
}
leg_102() {
local mutant=$TMP/subj/mutant.sh absent=$TMP/subj/no-such-script.sh digest fails detail=
mkdir -p "$TMP/subj"
awk 'index($0, "next if $w[$i + 1] eq \"prepush\" && grep") { n++; next }
     { print } END { exit n == 1 ? 0 : 1 }' "$SRC" >"$mutant" && bash -n "$mutant" ||
  { harness_abandon "the prepush --list rule is not in $SRC exactly once; the mutant is broken"; return; }
digest=$(cksum <"$mutant")
subj_run "$last_member" "OCANNL_TOOL_HARNESS_SUBJECT=$absent" -- --subject "$mutant" --only '^99:'
fails=$(grep '^FAIL  ' <<<"$subj_out")
if [ "$subj_rc" != 1 ]; then detail="exit $subj_rc (want 1)"
elif [ "$fails" != "FAIL  $q_pp_label" ]; then detail="the checks failed are not that one alone"
elif ! grep -q '^PASS  ' <<<"$subj_out"; then detail="no check passed"
elif ! grep -qxF "  digest $digest" <<<"$subj_out"; then detail="the header does not carry the mutant's digest $digest"
elif ! grep -qF "ran 1 leg(s):" <<<"$subj_out"; then detail="the run did not account for its one leg"
fi
if [ -z "$detail" ]; then report 0 "$subj_label"; else report 1 "$subj_label" "$detail: $subj_out"; fi
detail=
subj_run "$last_member" -- --subject "$absent" --only '^99:'
{ [ "$subj_rc" = 2 ] && [ "$subj_out" = "no $absent" ]; } ||
  detail="--subject on a missing file: exit $subj_rc (want 2): $subj_out"
if [ -z "$detail" ]; then
  subj_run "$last_member" "OCANNL_TOOL_HARNESS_SUBJECT=$absent" -- --only '^99:'
  { [ "$subj_rc" = 2 ] && [ "$subj_out" = "no $absent" ]; } ||
    detail="the variable on a missing file: exit $subj_rc (want 2): $subj_out"
fi
if [ -z "$detail" ]; then
  subj_run "$last_member" -- --only '^99:' --subject
  { [ "$subj_rc" = 2 ] && [ "$subj_out" = "${last_member##*/}: --subject needs a file" ]; } ||
    detail="--subject with no value: exit $subj_rc (want 2): $subj_out"
fi
if [ -z "$detail" ]; then
  subj_run "$last_member" "OCANNL_TOOL_HARNESS_SUBJECT=$mutant" -- --subject= --only '^99:'
  { [ "$subj_rc" = 2 ] && [ "$subj_out" = "${last_member##*/}: --subject needs a file" ]; } ||
    detail="--subject= with an empty value: exit $subj_rc (want 2): $subj_out"
fi
if [ -z "$detail" ]; then report 0 "$subj_refuse_label"; else report 1 "$subj_refuse_label" "$detail"; fi
}
harness_leg_run '102: --subject tests the named copy in place of the script #harness' leg_102

# Each repository has a "selected" ref. Their blobs, and the target's two
# versions of its own blob, differ from one another.
subj_commit() { # CHECKOUT MESSAGE
  local add_dirs=(tools)
  [ ! -d "$1/scripts" ] || add_dirs+=(scripts)
  harness_git -C "$1" add -A -- "${add_dirs[@]}" &&
    harness_git -C "$1" -c user.name=harness -c user.email=harness@example.com \
      -c commit.gpgsign=false -c core.hooksPath=/dev/null commit -qm "$2" &&
    harness_git -C "$1" rev-parse HEAD
}

leg_102b() {
  local target=$TMP/subj/checkout foreign=$TMP/subj/foreign member probe_member
  local empty before_sib first missing_sib bad_source bad_group next other digest group_digest stock mutant line
  local sib_check_file sib_out sib_rc bad_line first_file
  # Split, as this file's header declares the dispatcher for this leg alone.
  local dispatcher=test-test-'run.sh'
  mkdir -p "$target/tools" "$target/scripts" "$foreign/tools"
  harness_git init -q "$target"
  harness_git init -q "$foreign"

  # Closed-form controls on list_sourced_siblings: non-conforming column-0
  # `. ` or `source ` lines fail naming the line; indented lines are ignored.
  sib_check_file=$TMP/subj/sib-check.sh
  for bad_line in \
    'source tools/box-jobs.sh' \
    '. "tools/box-jobs.sh"' \
    '. tools/box-jobs.sh # trailing comment' \
    '. ' \
    '. ../escape.sh' \
    '. /etc/passwd'; do
    printf '#!/usr/bin/env bash\n. tools/box-jobs.sh\n%s\n' "$bad_line" >"$sib_check_file"
    sib_rc=0
    sib_out=$(list_sourced_siblings "$sib_check_file" 2>&1) || sib_rc=$?
    [ "$sib_rc" = 1 ]
    grep -Fq "$sib_check_file:3:" <<<"$sib_out"
    grep -Fq -- "$bad_line" <<<"$sib_out"
  done
  printf '#!/usr/bin/env bash\n  . "$runner_root/tools/opam-env.sh"\n  source tools/ignored.sh\n. tools/box-jobs.sh\n' >"$sib_check_file"
  sib_out=$(list_sourced_siblings "$sib_check_file")
  [ "$sib_out" = 'tools/box-jobs.sh' ]
  report 0 "list_sourced_siblings refuses non-conforming column-0 source lines and ignores indented ones"

  printf 'root\n' >"$target/tools/marker"
  empty=$(subj_commit "$target" no-runner)

  # Commit predating fixture-sibling.sh (its test-run.sh does not list it,
  # and the commit does not contain it, while the later working tree does).
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  before_sib=$(subj_commit "$target" before-fixture-sibling)

  # Commit missing a listed sibling (tools/fixture-sibling.sh absent from the
  # commit even though it is added to the working tree below).
  cp "$SRC" "$target/tools/test-run.sh"
  printf '\n[ -r tools/fixture-sibling.sh ] || die "cannot read tools/fixture-sibling.sh"\n. tools/fixture-sibling.sh\n' >>"$target/tools/test-run.sh"
  missing_sib=$(subj_commit "$target" missing-sibling)

  # Commit whose test-run.sh contains a non-conforming column-0 source line.
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '\nsource tools/box-jobs.sh\n' >>"$target/tools/test-run.sh"
  bad_source=$(subj_commit "$target" bad-source-line)

  # Commit whose scripts/process-group.sh drops group_alive() while the working
  # tree keeps an intact copy (pins direct GROUP_SRC reads under --subject-rev).
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '# broken group_alive fixture\n' >"$target/scripts/process-group.sh"
  bad_group=$(subj_commit "$target" bad-group)

  # Commit `first`: has its own tools/fixture-sibling.sh, scripts/process-group.sh
  # and tools/box-jobs.sh text, plus a legacy sibling deleted in `next`.
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '[ "${REVPROBE:-}" != 1 ] || echo "sibling:from-first"\n' >"$target/tools/fixture-sibling.sh"
  printf '[ "${REVPROBE:-}" != 1 ] || echo "legacy:from-first"\n' >"$target/tools/legacy-sibling.sh"
  printf '\n# first group fixture\n' >>"$target/scripts/process-group.sh"
  printf '\n# first box-jobs fixture\n' >>"$target/tools/box-jobs.sh"
  printf '\n[ -r tools/fixture-sibling.sh ] || die "cannot read tools/fixture-sibling.sh"\n. tools/fixture-sibling.sh\n' >>"$target/tools/test-run.sh"
  printf '[ -r tools/legacy-sibling.sh ] || die "cannot read tools/legacy-sibling.sh"\n. tools/legacy-sibling.sh\n' >>"$target/tools/test-run.sh"
  printf '\n# first subject fixture\n' >>"$target/tools/test-run.sh"
  digest=$(cksum <"$target/tools/test-run.sh")
  group_digest=$(cksum <"$target/scripts/process-group.sh")
  first=$(subj_commit "$target" first)

  # Commit `next` (and the working tree): deletes legacy-sibling.sh and changes
  # fixture-sibling.sh's marker to from-worktree.
  rm -f "$target/tools/legacy-sibling.sh"
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '[ "${REVPROBE:-}" != 1 ] || echo "sibling:from-worktree"\n' >"$target/tools/fixture-sibling.sh"
  printf '\n[ -r tools/fixture-sibling.sh ] || die "cannot read tools/fixture-sibling.sh"\n. tools/fixture-sibling.sh\n' >>"$target/tools/test-run.sh"
  printf '\n# second subject fixture\n' >>"$target/tools/test-run.sh"
  next=$(subj_commit "$target" next)
  harness_git -C "$target" update-ref refs/heads/selected "$first"

  printf '# foreign subject fixture\n' >"$foreign/tools/test-run.sh"
  other=$(subj_commit "$foreign" foreign)
  harness_git -C "$foreign" update-ref refs/heads/selected "$other"

  cp "$SELF" "$HERE/test-test-run-common.sh" "$HERE/$dispatcher" "$JOBS_SRC" "$SWEEP_SRC" "$target/tools/"
  cp "$HERE/../scripts/harness-support.sh" "$HERE/../scripts/fake-dune-prelude.sh" "$GROUP_SRC" "$HOOK_SRC" "$target/scripts/"
  member=$target/tools/${SELF##*/}
  probe_member=$target/tools/test-test-run-revprobe.sh
  cat >"$probe_member" <<'REVPROBE_MEMBER'
#!/usr/bin/env bash
. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"
leg_revprobe() {
  local fx=$TMP/revprobe-fx runs=$TMP/revprobe-runs direct_out fx_out
  mkdir -p "$fx/tools" "$runs"
  cp "$SRC" "$fx/tools/test-run.sh"
  chmod +x "$fx/tools/test-run.sh"
  stage_sourced "$fx" || { harness_abandon "$stage_error"; return; }
  direct_out=$(OCANNL_TOOL_TEST_RUNS=$runs REVPROBE=1 "$SRC" paths runs 2>&1) ||
    { report 1 "direct run" "$direct_out"; return; }
  fx_out=$(OCANNL_TOOL_TEST_RUNS=$runs REVPROBE=1 "$fx/tools/test-run.sh" paths runs 2>&1) ||
    { report 1 "fixture run" "$fx_out"; return; }
  printf 'DIRECT:%s\n' "$(tr '\n' '|' <<<"$direct_out")"
  printf 'FIXTURE:%s\n' "$(tr '\n' '|' <<<"$fx_out")"
  ! grep -qxF '# first box-jobs fixture' "$JOBS_SRC" || printf 'JOBS_SRC:from-first\n'
  [ ! -e "${SRC%/*}/fixture-sibling.sh" ] || printf 'HAS_FIXTURE_SIB:src\n'
  [ ! -e "$fx/tools/fixture-sibling.sh" ] || printf 'HAS_FIXTURE_SIB:fx\n'
  report 0 "revprobe"
}
harness_leg_run '1: revprobe #probe' leg_revprobe
finish
REVPROBE_MEMBER

  subj_run "$member" "GIT_DIR=$foreign/.git" "GIT_WORK_TREE=$foreign" -- \
    --subject-rev selected --list-legs
  [ "$subj_rc" = 0 ]
  grep -qxF "  subject revision: $first" <<<"$subj_out"
  grep -qxF "  digest $digest" <<<"$subj_out"
  grep -qxF "  group digest $group_digest" <<<"$subj_out"
  grep -q 'listed .* leg(s); no leg ran' <<<"$subj_out"
  report 0 "the committed subject comes from the harness checkout despite a foreign Git environment"

  subj_run "$member" -- --subject "$SRC" --subject-rev "$first" --list-legs
  [ "$subj_rc" = 2 ]
  [ "$subj_out" = "${SELF##*/}: choose --subject or --subject-rev" ]
  subj_run "$member" -- --subject-rev no-such-subject --list-legs
  [ "$subj_rc" = 2 ]
  grep -qxF "${SELF##*/}: cannot resolve subject revision no-such-subject" <<<"$subj_out"
  subj_run "$member" -- --subject-rev "$empty" --list-legs
  [ "$subj_rc" = 2 ]
  grep -qxF "${SELF##*/}: revision $empty contains no tools/test-run.sh" <<<"$subj_out"
  if grep -q '^LEG  ' <<<"$subj_out"; then
    echo 'a missing subject reached a leg'
    exit 1
  fi
  subj_run "$member" -- --subject-rev "$missing_sib" --list-legs
  [ "$subj_rc" = 2 ]
  grep -qxF "${SELF##*/}: revision $missing_sib contains no tools/fixture-sibling.sh" <<<"$subj_out"
  if grep -q '^LEG  ' <<<"$subj_out"; then
    echo 'a missing sibling reached a leg'
    exit 1
  fi
  subj_run "$member" -- --subject-rev "$bad_source" --list-legs
  [ "$subj_rc" = 2 ]
  grep -Fq 'source tools/box-jobs.sh' <<<"$subj_out"
  if grep -q '^LEG  ' <<<"$subj_out"; then
    echo 'a non-conforming source line reached a leg'
    exit 1
  fi
  report 0 "conflicting selectors, an unknown revision, a missing runner or sibling and a bad source line refuse"

  # Revision whose siblings differ from (or no longer exist in) the working tree
  # runs with the revision's sibling text in both direct and staged fixture runs,
  # even when scripts/process-group.sh and tools/box-jobs.sh have been removed
  # from the working tree.
  rm -f "$target/scripts/process-group.sh" "$target/tools/box-jobs.sh"
  subj_run "$member" -- --subject-rev "$first" --list-legs
  [ "$subj_rc" = 0 ]
  grep -qxF "  group digest $group_digest" <<<"$subj_out"
  subj_run "$probe_member" -- --subject-rev "$first"
  [ "$subj_rc" = 0 ]
  grep -q '^DIRECT:.*sibling:from-first' <<<"$subj_out"
  grep -q '^DIRECT:.*legacy:from-first' <<<"$subj_out"
  grep -q '^FIXTURE:.*sibling:from-first' <<<"$subj_out"
  grep -q '^FIXTURE:.*legacy:from-first' <<<"$subj_out"
  grep -qxF 'JOBS_SRC:from-first' <<<"$subj_out"
  if grep -q 'sibling:from-worktree' <<<"$subj_out"; then
    echo "--subject-rev leaked working-tree sibling text: $subj_out"
    exit 1
  fi
  cp "$GROUP_SRC" "$target/scripts/process-group.sh"
  cp "$JOBS_SRC" "$target/tools/box-jobs.sh"
  report 0 "--subject-rev stages and runs the revision's own siblings, including ones differing from or absent in the working tree"

  # Revision predating a sibling works and does not stage the later sibling.
  subj_run "$probe_member" -- --subject-rev "$before_sib"
  [ "$subj_rc" = 0 ]
  if grep -q 'HAS_FIXTURE_SIB:' <<<"$subj_out" || grep -q 'sibling:from-' <<<"$subj_out"; then
    echo "--subject-rev staged a sibling absent from the revision: $subj_out"
    exit 1
  fi
  report 0 "--subject-rev on a revision predating a sibling works without staging the working tree's sibling"

  # Direct sibling reader control: a revision whose scripts/process-group.sh
  # drops group_alive() fails the real member's group_alive extraction even
  # though the working tree's scripts/process-group.sh is intact.
  subj_run "$member" -- --subject-rev "$bad_group" --only '^70:'
  [ "$subj_rc" = 1 ]
  grep -q '^FAIL  group_alive: extracted' <<<"$subj_out"
  report 0 "--subject-rev routes direct GROUP_SRC reads through the revision's staged sibling"

  # --subject FILE stays a single-file subject paired with working-tree siblings.
  first_file=$TMP/subj/standalone-subject.sh
  cp "$target/tools/test-run.sh" "$first_file"
  subj_run "$probe_member" -- --subject "$first_file"
  [ "$subj_rc" = 0 ]
  grep -q '^DIRECT:.*sibling:from-worktree' <<<"$subj_out"
  grep -q '^FIXTURE:.*sibling:from-worktree' <<<"$subj_out"
  report 0 "--subject FILE stays a single-file subject paired with working-tree siblings"

  # This is a fixture-owned manifest. Keep its basename split so the reach
  # census does not treat it as a read of the live manifest.
  local manifest=$target/tools/test-'harnesses.sh' script
  printf 'printf "%%s\\n" tools/test-test-run-first.sh tools/test-test-run-next.sh\n' \
    >"$manifest"
  for script in first next; do
    cat >"$target/tools/test-test-run-$script.sh" <<'MEMBER'
set -eu
printf 'subject argv %s\n' "$1"
case ${0##*/} in
  test-test-run-first.sh)
    git -C "$(dirname "$0")" update-ref refs/heads/selected "$NEXT_SUBJECT" ;;
esac
MEMBER
  done
  subj_run "$target/tools/$dispatcher" "NEXT_SUBJECT=$next" -- --subject-rev=selected
  [ "$subj_rc" = 0 ]
  [ "$(harness_git -C "$target" rev-parse selected)" = "$next" ]
  [ "$(grep '^subject argv ' <<<"$subj_out")" = "$(printf 'subject argv --subject-rev=%s\n' "$first" "$first")" ]
  report 0 "the dispatcher passes the same resolved commit to both members after the ref moves"

  stock='$HERE/'test-run.sh
  mutant=$target/tools/stock-reader-mutant.sh
  line=$(printf 'cksum <"%s" >/dev/null\ntest_run_close' "$stock")
  harness_line_mutant "$member" "$mutant" test_run_close "$line"
  subj_run "$mutant" -- --list-legs
  [ "$subj_rc" = 1 ]
  grep -qxF 'FAIL  the harness uses its selected source' <<<"$subj_out"
  grep -Fq 'cksum <"'"$stock"'" >/dev/null' <<<"$subj_out"
  report 0 "a stock runner read outside the default assignment fails the member"
}
harness_leg_run_errexit '102b: committed subjects stay pinned and stock runner bypasses fail #harness' leg_102b

test_run_close
