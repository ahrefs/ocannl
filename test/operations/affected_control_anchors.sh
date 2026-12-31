#!/usr/bin/env bash
# The controls of tools/affected-tests.sh's harness still quote text that occurs
# once in it (gh-ocannl-3291). First what the check says of a harness of a few
# calls, one per form it reads and per way a control goes stale, then the live one.
set -eu
export LC_ALL=C
tools=$(cd "$(dirname "$0")/../../tools" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/control-anchors.XXXXXX")
trap 'rm -rf -- "${tmp:?}"' EXIT
cp "$tools/affected-control-anchors.sh" "$tools/test-affected-tests-common.sh" "$tmp/"
cat >"$tmp/affected-tests.sh" <<'SUBJECT'
once { $x{"a"} }
  two lines,
  one anchor
twice
twice
SUBJECT
member=$tmp/test-affected-tests-forms.sh
verdict() { # LABEL EXIT: the check's status, and its output against stdin
  local rc=0
  "$BASH" "$tmp/affected-control-anchors.sh" >"$tmp/got" 2>&1 || rc=$?
  cat >"$tmp/want"
  if [ "$rc" != "$2" ] || ! diff -u "$tmp/want" "$tmp/got"; then
    echo "affected_control_anchors: $1: exit $rc, expected $2" >&2
    exit 1
  fi
}

cat >"$member" <<'MEMBER'
if harness_leg 'sound'; then
  if run_affected_mutant 'direct' 'once {' '' HEAD; then
    report_mutant 0 'direct'
  fi
  part='  two lines,
  one'
  probe_edit 's/a/b/' && X=1 run_affected_mutant 'built' "$part"' anchor' '' --files "$unset_elsewhere"
  X='two words' Y="a \"b\" c" run_affected_mutant 'behind quoted assignments' 'once' 'x' HEAD
  control 'through a wrapper' 'once { $x{"a"} }' '' --files a -- @a
  reach_control 'with two lists' "two lines" 'x' HEAD -- @a -- @b
  if run_affected_mutant 'two edits' 'once' 'x' \
      --edit 'two lines,
  one anchor' 'y' HEAD; then :; fi
  local_wrapper() { # LABEL FROM
    run_affected_mutant "$1" "$2" 'x' HEAD || return 0
  }
  local_wrapper 'of the member' 'one anchor'
  run_affected_mutant 'the check itself' 'gone' '' HEAD # anchors: synthetic
fi
leg_body() {
  run_affected_mutant 'in a leg function' "once" 'x' HEAD
}
harness_leg_run 'a leg' leg_body
MEMBER
verdict 'every form is read' 0 <<'WANT'
affected-control-anchors: 8 control calls read, 0 bad
WANT

cat >"$member" <<'MEMBER'
control 'a moved line' 'gone' 'x' --files a -- @a
if run_affected_mutant 'a repeated line' 'twice' 'x' HEAD; then :; fi
run_affected_mutant 'its second edit' 'once' 'x' --edit 'gone too' 'x' HEAD
from=once
from=$(sed -n 1p subject)
run_affected_mutant 'a computed anchor' "$from" 'x' HEAD
run_affected_mutant 'an anchor computed in place' "$(echo ran >&2; echo "$(echo once)")" 'x' HEAD "$(echo a)"
word=once
for word in once; do run_affected_mutant 'a loop variable' "$word" 'x' HEAD; done
run_affected_mutant 'no edit' 'once' 'once' HEAD
reach_control 'no reach change' 'once' 'x' HEAD -- @a -- @a
MEMBER
verdict 'every stale control is named' 1 <<'WANT'
BAD  tools/test-affected-tests-forms.sh:1: negative control: a moved line
     could not construct the scratch mutant: expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:2: a repeated line
     could not construct the scratch mutant: expected one match for [twice], got 2
BAD  tools/test-affected-tests-forms.sh:3: its second edit
     could not construct the scratch mutant: expected one match for [gone too], got 0
BAD  tools/test-affected-tests-forms.sh:6: a computed anchor
     could not construct the scratch mutant: expected one match for [<$from>], got 0
BAD  tools/test-affected-tests-forms.sh:7: an anchor computed in place
     could not construct the scratch mutant: expected one match for [:computed:], got 0
BAD  tools/test-affected-tests-forms.sh:9: a loop variable
     could not construct the scratch mutant: expected one match for [<$word>], got 0
BAD  tools/test-affected-tests-forms.sh:10: no edit
     could not construct the scratch mutant: no-op mutant edit: FROM and TO are identical [once]
BAD  tools/test-affected-tests-forms.sh:11: this call never reached the anchor check
affected-control-anchors: 8 control calls read, 8 bad
WANT

echo 'finish' >"$member"
verdict 'a harness without a control checks nothing' 2 <<'WANT'
affected-control-anchors: no control was read
WANT

"$BASH" "$tools/affected-control-anchors.sh"
