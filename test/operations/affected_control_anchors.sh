#!/usr/bin/env bash
# The controls of tools/affected-tests.sh's harness still quote text that occurs
# once in it (gh-ocannl-3291). First what the check says of a harness of a few
# calls, one per form it reads, per way a control goes stale and per form it has to
# refuse, each time beside sound controls; then the live one.
set -eu
export LC_ALL=C
tools=$(cd "$(dirname "$0")/../../tools" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/control-anchors.XXXXXX")
trap 'rm -rf -- "${tmp:?}"' EXIT
cp "$tools/affected-control-anchors.pl" "$tmp/"
common=$tmp/test-affected-tests-common.sh # rewritten below, and Dune's copy is read-only
cat "$tools/test-affected-tests-common.sh" >"$common"
cat >"$tmp/affected-tests.sh" <<'SUBJECT'
once { $x{"a"} }
  two lines,
  one anchor
twice
twice
<$computed> "$computed"
SUBJECT
member=$tmp/test-affected-tests-forms.sh
verdict() { # LABEL EXIT: the check's status, and its output against stdin
  local rc=0
  perl "$tmp/affected-control-anchors.pl" --check >"$tmp/got" 2>&1 || rc=$?
  cat >"$tmp/want"
  if [ "$rc" != "$2" ] || ! diff -u "$tmp/want" "$tmp/got" || [ -e "$tmp/ran" ]; then
    echo "affected_control_anchors: $1: exit $rc, expected $2$([ ! -e "$tmp/ran" ] || echo ', and the member ran a command')" >&2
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
  probe_edit 's/a/b/' && X=1 run_affected_mutant 'built' "$part"' anchor' '' --files "$elsewhere"
  X='two words' Y=$(touch "$TMP/ran") run_affected_mutant 'behind assignments' 'once' 'x' HEAD
  X=1 \
  run_affected_mutant 'on the next line' 'once' 'x' HEAD
  control 'through a wrapper' 'once { $x{"a"} }' '' --files a -- @a
  control 'a stop' 'once' '' --stops 'a reason' --files a -- @a
  reach_control 'with two lists' "two lines" 'x' HEAD -- @a -- @b
  if run_affected_mutant 'two edits' 'once' 'x' \
      --edit 'two lines,
  one anchor' 'y' HEAD; then :; fi
  local_wrapper() { # LABEL FROM TO
    touch "$TMP/ran"
    local text=$2 to=$3
    run_affected_mutant "$1" "$text" "$to" HEAD || return 0
  }
  local_wrapper 'of the member' 'one anchor' 'x'
  run_affected_mutant 'the check itself' 'gone' '' HEAD # anchors: synthetic
fi
leg_body() {
  local here=once
  run_affected_mutant 'in a leg function' "$here" 'x' HEAD
}
harness_leg_run "a leg" leg_body
MEMBER
verdict 'every form is read' 0 <<'WANT'
affected-control-anchors: 10 control calls read, 0 bad
WANT

cat >"$member" <<'MEMBER'
run_affected_mutant 'sound' 'once' 'x' HEAD
control 'a moved line' 'gone' 'x' --files a -- @a
if run_affected_mutant 'a repeated line' 'twice' 'x' HEAD; then :; fi
run_affected_mutant 'its second edit' 'once' 'x' --edit 'gone too' 'x' HEAD
run_affected_mutant 'no edit' 'once' 'once' HEAD
X=$(printf ok) run_affected_mutant 'behind a command' gone 'x' HEAD
X=1 \
run_affected_mutant 'behind a split line' gone 'x' HEAD
from=once
from=gone; run_affected_mutant 'behind a reassignment' "$from" 'x' HEAD
leg_body() {
  run_affected_mutant 'in a leg function' 'gone' 'x' HEAD
}
harness_leg_run "a leg" leg_body
MEMBER
verdict 'every stale control is named' 1 <<'WANT'
BAD  tools/test-affected-tests-forms.sh:2: negative control: a moved line
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:3: a repeated line
     expected one match for [twice], got 2
BAD  tools/test-affected-tests-forms.sh:4: its second edit
     expected one match for [gone too], got 0
BAD  tools/test-affected-tests-forms.sh:5: no edit
     no-op mutant edit: FROM and TO are identical [once]
BAD  tools/test-affected-tests-forms.sh:6: behind a command
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:8: behind a split line
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:10: behind a reassignment
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:12: in a leg function
     expected one match for [gone], got 0
affected-control-anchors: 9 control calls read, 8 bad
WANT

cat >"$member" <<'MEMBER'
run_affected_mutant 'sound' 'once' 'x' HEAD
computed=once
computed=$(touch "$TMP/ran"; printf once)
run_affected_mutant 'a computed value' "$computed" 'x' HEAD
run_affected_mutant 'a value of another file' "$elsewhere" 'x' HEAD
flag=1
run_affected_mutant 'a computed word' ${flag:+$(touch "$TMP/ran"; printf once)} 'x' HEAD
word=once
for word in once; do run_affected_mutant 'a loop variable' "$word" 'x' HEAD; done
computing() { run_affected_mutant "$1" "$(touch "$TMP/ran"; printf once)" "$3" HEAD; }
computing 'a computing wrapper' 'once' 'x'
other_leg() {
  local text=once
}
run_affected_mutant 'a value local elsewhere' "$text" 'x' HEAD
given=once
given=gone true
run_affected_mutant 'a value given to one command' "$given" 'x' HEAD
control 'an edit through a wrapper' 'once' 'x' --edit 'gone' 'x' HEAD -- @a
report 0 'prose naming the control and more'
MEMBER
elsewhere=once verdict 'what is not known is refused, and nothing runs' 1 <<'WANT'
BAD  tools/test-affected-tests-forms.sh:4: a computed value
     its text is not known: "$computed"
BAD  tools/test-affected-tests-forms.sh:5: a value of another file
     its text is not known: "$elsewhere"
BAD  tools/test-affected-tests-forms.sh:7: run_affected_mutant
     not a call this reads
BAD  tools/test-affected-tests-forms.sh:9: a loop variable
     its text is not known: "$word"
BAD  tools/test-affected-tests-forms.sh:10: run_affected_mutant
     not a call this reads
BAD  tools/test-affected-tests-forms.sh:15: a value local elsewhere
     its text is not known: "$text"
BAD  tools/test-affected-tests-forms.sh:18: a value given to one command
     its text is not known: "$given"
BAD  tools/test-affected-tests-forms.sh:19: an edit through a wrapper
     control: an --edit through a wrapper is not read
BAD  tools/test-affected-tests-forms.sh:20: control
     not a call this reads
affected-control-anchors: 10 control calls read, 9 bad
WANT

sed 's/run_affected_mutant "$label" "$from"/run_affected_mutant "$label" "$(cat x)"/' \
  "$tools/test-affected-tests-common.sh" >"$common"
verdict 'a shared wrapper that cannot be read is no missing control' 2 <<'WANT'
affected-control-anchors: test-affected-tests-common.sh: cannot read the call of run_affected_mutant in control()
WANT
cat "$tools/test-affected-tests-common.sh" >"$common"

echo 'finish' >"$member"
verdict 'a harness without a control checks nothing' 2 <<'WANT'
affected-control-anchors: no control was read
WANT

perl "$tools/affected-control-anchors.pl" --check
