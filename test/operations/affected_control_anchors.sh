#!/usr/bin/env bash
# The controls of tools/affected-tests.sh's harness still quote text that occurs
# once in it (gh-ocannl-3291). First what the check says of a harness of a few
# calls, one per form it recognises, per way a control goes stale and per form it
# refuses, each time beside a sound control; then the live one.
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
"$computed"
SUBJECT
member=$tmp/test-affected-tests-forms.sh
# The members' commands leave $TMP/ran: the check reads them and runs none.
verdict() { # LABEL EXIT: the check's status, and its output against stdin
  local rc=0 ran=
  TMP=$tmp perl "$tmp/affected-control-anchors.pl" --check >"$tmp/got" 2>"$tmp/got-err" || rc=$?
  cat "$tmp/got-err" >>"$tmp/got"
  cat >"$tmp/want"
  [ ! -e "$tmp/ran" ] || ran=', and a command of the member ran'
  if [ "$rc" != "$2" ] || ! diff -u "$tmp/want" "$tmp/got" || [ -n "$ran" ]; then
    echo "affected_control_anchors: $1: exit $rc, expected $2$ran" >&2
    exit 1
  fi
}

cat >"$member" <<'MEMBER'
touch "$TMP/ran"
if harness_leg 'sound'; then
  if run_affected_mutant 'direct' 'once {' '' HEAD; then
    report_mutant 0 'direct'
  fi
  run_affected_mutant 'a hash in quotes' 'once' 'x
# control and more
y' HEAD
  # A comment line may name part, and the value may take two lines.
  part='  two lines,
  one'
  hashed='x
# y'
  run_affected_mutant 'a hash in a value' 'once' "$hashed" HEAD
  key=once
  run_affected_mutant 'a sign after a variable' "$key" "$key=value" HEAD
  probe_edit 's/a/b/' && X=1 run_affected_mutant "$label" "$part"' anchor' '' --files "$elsewhere"
  X='two words' Y=$(touch "$TMP/ran") run_affected_mutant 'behind assignments' 'once' 'x' HEAD
  X=1 \
  run_affected_mutant 'on the next line' "once { \$x{\"a\"} }" 'x' HEAD
  control 'through a wrapper' once x --files a -- @a
  control 'a stop' 'once' '' --stops 'a reason' --files a -- @a
  reach_control 'with two lists' "two lines" 'x' "$a..$b" -- @a -- @b
  if run_affected_mutant 'two edits' 'once' 'x' --noop-refuses "$why" \
      --edit 'two lines,
  one anchor' 'y' HEAD; then :; fi
  local_wrapper() { # LABEL FROM TO, of this leg
    touch "$TMP/ran"
    run_affected_mutant "$1" "$2" "$3" HEAD || return 0 # anchors: from the caller
  } # its end
  local_wrapper 'of the member' 'one anchor' 'x'
  run_affected_mutant 'the check itself' 'gone' '' HEAD # anchors: synthetic
fi
MEMBER
verdict 'every recognised form is read' 0 <<'WANT'
affected-control-anchors: 12 control calls read, 0 bad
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
leg_body() {
  run_affected_mutant 'in a leg function' 'gone' 'x' HEAD
}
harness_leg_run "a leg" leg_body
w() { # LABEL FROM TO
  run_affected_mutant "$1" "$2" "$3" HEAD # anchors: from the caller
} # end wrapper
w 'after a commented brace' gone x
run_affected_mutant 'its first edit made a second match' once 'x
# one anchor
y' --edit 'one anchor' z HEAD
run_affected_mutant 'an edit after a hash' once 'x
# disabled' --edit gone y HEAD
run_affected_mutant 'sound too' once x HEAD
MEMBER
verdict 'every stale control is named' 1 <<'WANT'
BAD  tools/test-affected-tests-forms.sh:2: control 'a moved line'
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:3: run_affected_mutant 'a repeated line'
     expected one match for [twice], got 2
BAD  tools/test-affected-tests-forms.sh:4: run_affected_mutant 'its second edit'
     expected one match for [gone too], got 0
BAD  tools/test-affected-tests-forms.sh:5: run_affected_mutant 'no edit'
     no-op mutant edit: FROM and TO are identical [once]
BAD  tools/test-affected-tests-forms.sh:6: run_affected_mutant 'behind a command'
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:8: run_affected_mutant 'behind a split line'
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:10: run_affected_mutant 'in a leg function'
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:16: w 'after a commented brace'
     expected one match for [gone], got 0
BAD  tools/test-affected-tests-forms.sh:17: run_affected_mutant 'its first edit made a second match'
     expected one match for [one anchor], got 2
BAD  tools/test-affected-tests-forms.sh:20: run_affected_mutant 'an edit after a hash'
     expected one match for [gone], got 0
affected-control-anchors: 12 control calls read, 10 bad
WANT

cat >"$member" <<'MEMBER'
run_affected_mutant 'sound' 'once' 'x' HEAD
computed=$(touch "$TMP/ran"; printf gone)
run_affected_mutant "$computed" "$computed" 'x' HEAD
run_affected_mutant 'of another file' "$elsewhere" 'x' HEAD
run_affected_mutant 'a computed word' ${flag:+$(touch "$TMP/ran"; printf once)} 'x' HEAD
from=once
from=gone; run_affected_mutant 'set twice' "$from" 'x' HEAD
for word in once; do run_affected_mutant 'a loop variable' "$word" 'x' HEAD; done
given=once true
run_affected_mutant 'given to one command' "$given" 'x' HEAD
local first=once second=$first
run_affected_mutant 'from another variable' "$second" 'x' HEAD
run_affected_mutant 'set below' "$below" 'x' HEAD
below=once
trailing=once # a comment naming trailing
run_affected_mutant 'named in a comment after code' "$trailing" 'x' HEAD
undeclared() { run_affected_mutant "$1" "$2" 'x' HEAD; }
run_affected_mutant 'a quoted option' once x '--edit' gone y HEAD
run_affected_mutant 'an option quoted in part' once x --"edit" gone y HEAD
run_affected_mutant 'a continued word' once\
gone x HEAD
control 'an edit through a wrapper' 'once' 'x' --edit 'gone' 'x' HEAD -- @a
report 0 'prose naming the control and more'
hidden=once
X='
# '; hidden=gone
run_affected_mutant 'set again behind a hash' "$hidden" 'x' HEAD
echo \
  argument=once
run_affected_mutant 'an argument of another command' "$argument" 'x' HEAD
MEMBER
elsewhere=once verdict 'what is not recognised is refused' 1 <<'WANT'
BAD  tools/test-affected-tests-forms.sh:3: run_affected_mutant "$computed"
     the value of "$computed" is not known here
BAD  tools/test-affected-tests-forms.sh:4: run_affected_mutant 'of another file'
     the value of "$elsewhere" is not known here
BAD  tools/test-affected-tests-forms.sh:5: run_affected_mutant
     not LABEL FROM TO in words this reads
BAD  tools/test-affected-tests-forms.sh:7: run_affected_mutant 'set twice'
     the value of "$from" is not known here
BAD  tools/test-affected-tests-forms.sh:8: run_affected_mutant 'a loop variable'
     the value of "$word" is not known here
BAD  tools/test-affected-tests-forms.sh:10: run_affected_mutant 'given to one command'
     the value of "$given" is not known here
BAD  tools/test-affected-tests-forms.sh:12: run_affected_mutant 'from another variable'
     the value of "$second" is not known here
BAD  tools/test-affected-tests-forms.sh:13: run_affected_mutant 'set below'
     the value of "$below" is not known here
BAD  tools/test-affected-tests-forms.sh:16: run_affected_mutant 'named in a comment after code'
     the value of "$trailing" is not known here
BAD  tools/test-affected-tests-forms.sh:17: run_affected_mutant "$1"
     the value of "$2" is not known here
BAD  tools/test-affected-tests-forms.sh:18: run_affected_mutant 'a quoted option'
     an option with a quoted part
BAD  tools/test-affected-tests-forms.sh:19: run_affected_mutant 'an option quoted in part'
     an option with a quoted part
BAD  tools/test-affected-tests-forms.sh:20: run_affected_mutant
     not LABEL FROM TO in words this reads
BAD  tools/test-affected-tests-forms.sh:22: control 'an edit through a wrapper'
     an --edit to a wrapper
BAD  tools/test-affected-tests-forms.sh:23: control
     not LABEL FROM TO in words this reads
BAD  tools/test-affected-tests-forms.sh:27: run_affected_mutant 'set again behind a hash'
     the value of "$hidden" is not known here
BAD  tools/test-affected-tests-forms.sh:30: run_affected_mutant 'an argument of another command'
     the value of "$argument" is not known here
affected-control-anchors: 18 control calls read, 17 bad
WANT

cat >"$member" <<'MEMBER'
run_affected_mutant 'sound' 'once' 'x' HEAD
w() { # LABEL FROM TO
  run_affected_mutant "$1" "$2" "$3" HEAD # anchors: from the caller
}
w 'the first' gone x
w() { # FROM and TO the other way round
  run_affected_mutant "$1" "$3" "$2" HEAD
}
MEMBER
verdict 'a wrapper defined twice is refused' 2 <<'WANT'
affected-control-anchors: tools/test-affected-tests-forms.sh: the wrapper w is defined 2 times
WANT

printf '%s\n' 'leg() {' "  run_affected_mutant 'marked' 'gone' 'x' HEAD # anchors: from the caller" '}' >"$member"
verdict 'the marker holds in a wrapper alone' 2 <<'WANT'
affected-control-anchors: tools/test-affected-tests-forms.sh:2: marked as a wrapper's own call, and in none
WANT

echo "run_affected_mutant 'sound' 'once' 'x' HEAD" >"$member"
second=$tmp/test-affected-tests-probe-common.sh
echo "run_affected_mutant 'stale' 'gone' 'x' HEAD" >"$second"
verdict 'every member is read, whatever its name ends in' 1 <<'WANT'
BAD  tools/test-affected-tests-probe-common.sh:1: run_affected_mutant 'stale'
     expected one match for [gone], got 0
affected-control-anchors: 2 control calls read, 1 bad
WANT
rm "$second"

echo "run_affected_mutant 'shared' 'gone' 'x' HEAD" >"$common"
verdict 'the shared file holds wrappers alone' 2 <<'WANT'
affected-control-anchors: tools/test-affected-tests-common.sh:1: a call of run_affected_mutant that is not marked as a wrapper's own
WANT
cat "$tools/test-affected-tests-common.sh" >"$common"

echo 'finish' >"$member"
verdict 'a harness without a control checks nothing' 2 <<'WANT'
affected-control-anchors: no control was read
WANT

perl "$tools/affected-control-anchors.pl" --check
