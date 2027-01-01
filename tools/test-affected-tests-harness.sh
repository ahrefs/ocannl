#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: the harness legs a change reaches
# (gh-ocannl-1900), on a dune-free fixture, and that an isolated test addition
# reaches none of this repository's.
# Usage: tools/test-affected-tests-harness.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.
#
# The isolated-addition leg queries tracked test-suite stanza paths without
# opening them; synthetic readers pin conservative handling of printed paths.
# It lists the legs the members' declarations send a stanza edit to, and the
# legs declaring that they read them all:
# affected-reads: @declarations --only '^(isolated test addition|changed declarations of this repository)$'

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
harness_fixture

if harness_leg 'harness names and loads'; then
  haffected --harnesses --files tools/sub.sh
  hexpect 'a script a harness names reaches it whole, not one naming it in a comment or in a longer name' 0 tools/test-a.sh
  herr 'and says why' 'tools/sub.sh: read by 1 harness(es): tools/test-a.sh (every leg: it names tools/sub.sh)'
  # No alias list is printed, so no verdict on one (gh-ocannl-1921).
  if [ "$rc" = 0 ] && ! grep -q 'verdict=' "$err"; then report 0 '--harnesses prints no verdict trailer'
  else report 1 '--harnesses prints no verdict trailer' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  haffected --harnesses --files tools/test-a.sh
  hexpect 'a harness reaches itself' 0 tools/test-a.sh
  haffected --harnesses --files tools/lib.sh
  hexpect 'what a named script sources is reached' 0 tools/test-a.sh
  herr 'through it' 'tools/test-a.sh (every leg: it names tools/sub.sh, which loads tools/lib.sh)'
  haffected --harnesses --files tools/dyn.sh
  hexpect 'a shellcheck source directive loads its script' 0 tools/test-a.sh
  haffected --harnesses --files tools/late.sh
  hexpect 'a source command after an operator loads its script' 0 tools/test-a.sh
  haffected --harnesses --files tools/other.sh
  hexpect 'what a named script only names is not followed' 0
  herr 'and a script no harness reaches is named' 'tools/other.sh: no harness reads it'
  for f in tools/helper.py tools/pkg/mod.py tools/sib.py; do
    haffected --harnesses --files "$f"
    hexpect "a Python import loads $f" 0 tools/test-b.sh
  done
  haffected --harnesses --files tools/gen.ml
  hexpect 'an X.exe names its X.ml' 0 tools/test-b.sh
  haffected --harnesses --files tools/sub.sh tools/helper.py
  hexpect 'several harnesses, sorted' 0 tools/test-a.sh tools/test-b.sh
  haffected --harnesses --files data/x.txt
  hexpect 'a file no harness names reaches none' 0
fi

if harness_leg 'harness declarations'; then
  haffected --harnesses --files data/one.tbl
  hexpect 'a declared path its harness does not name reaches the declared legs' 0 "tools/test-c.sh --only '^(1|3):'"
  herr 'and says which line' "tools/test-c.sh (legs '^(1|3):': its affected-reads line 3)"
  haffected --harnesses --files data/two.tbl
  hexpect 'two declarations matching one path select both, a blank inside a selector kept' 0 "tools/test-c.sh --only '(^(1|3):)|(^5 two:)'"
  haffected --harnesses --files data/one.tbl data/two.tbl
  hexpect 'two paths selecting different legs select both' 0 "tools/test-c.sh --only '(^(1|3):)|(^5 two:)'"
  haffected --harnesses --files data/three.tbl
  hexpect 'a declaration never narrows what its harness code names' 0 tools/test-c.sh
  herr 'which the text reaches' 'tools/test-c.sh (every leg: it names data/three.tbl)'
  haffected --harnesses --files data/one.tbl data/all.cfg
  hexpect 'a declaration without --only selects every leg' 0 tools/test-c.sh
  haffected --harnesses --files data/one.tbl tools/clib.sh
  hexpect 'a path its program reaches selects every leg' 0 tools/test-c.sh
  printf 'x\n' >>"$hrepo/data/one.tbl"
  haffected --harnesses HEAD
  hexpect 'the git forms read the same changed paths' 0 "tools/test-c.sh --only '^(1|3):'"
fi

if harness_leg 'harness refusals'; then
  tab=$'\t'
  for bad in "# affected-reads:  data/x.txt" "# affected-reads: data/x.txt --only \"^1:\"" "#affected-reads: data/x.txt" \
    "# affected-reads: ../data/x.txt" "# affected-reads: --only '^1:'" "# affected-reads: data/x.txt --only '^1:${tab}x'" \
    "# affected-reads: a/**/b.py" "# affected-reads: **.py" "# affected-reads: dir/**"; do
    { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "$bad"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
    haffected --harnesses --files data/x.txt a/one/b.py x.py dir/x.txt
    hexpect "a malformed declaration stops the run: $bad" 2
    case "$bad" in
      *'**'*)
        herr "naming its line: $bad" 'tools/test-c.sh:3:'
        herr "naming the refused pattern: $bad" 'contains unsupported `**`'
        herr "naming the supported patterns: $bad" 'use `*` within one segment and an explicit list of directories for depth'
        ;;
    esac
  done
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/*.txt"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files data/x.txt
  hexpect 'a single star within one segment stays accepted' 0 tools/test-c.sh
  { cat "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/x.txt"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files data/x.txt
  hexpect 'a declaration after the header stops the run' 2
  herr 'saying so' 'tools/test-c.sh:8: an affected-reads declaration outside the header'
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/x.txt --only '(('"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files tools/other.sh
  hexpect 'an ERE bash refuses stops the run, whatever changed' 2
  herr 'naming it' "tools/test-c.sh:3: --only '((' is not an extended regular expression bash accepts"
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "# affected-reads: data/*.none --only '^1:'"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files data/x.txt
  hexpect 'a glob matching no file is no refusal' 0
  herr 'but a warning' 'affected: warning: tools/test-c.sh:3: data/*.none matches no file here'
  hc_restore
  for opts in '--referenced-only' '--why all' '--harnesses=1'; do
    # shellcheck disable=SC2086
    haffected --harnesses $opts --files data/x.txt
    hexpect "--harnesses refuses $opts" 2
  done
  mv "$hrepo/tools/test-harnesses.sh" "$TMP/test-harnesses.sh.aside" || exit 2
  haffected --harnesses --files data/x.txt
  hexpect '--harnesses with no manifest stops the run' 2
  mv "$TMP/test-harnesses.sh.aside" "$hrepo/tools/test-harnesses.sh" || exit 2
  printf '#!/usr/bin/env bash\nprintf "%%s\\n" tools/test-a.sh tools/test-gone.sh\n' >"$hrepo/tools/test-harnesses.sh" || exit 2
  haffected --harnesses --files data/x.txt
  hexpect 'a manifest naming a missing harness stops the run' 2
fi

hcontrol() { # LABEL FROM TO ARGS... -- WANT...: the mutant runs to completion and changes the list
  local label="negative control: $1" from=$2 to=$3 repo=$hrepo
  shift 3
  local args=()
  while [ "$1" != -- ]; do args+=("$1"); shift; done
  shift
  haffected "${args[@]}"
  hexpect "$label (the shipping list)" 0 "$@"
  if ! harness_reader_completed "${args[0]}"; then
    report 1 "$label (the shipping reader)" "the reader did not complete the query; exit $rc; $(tail -n 3 "$err" | tr '\n' '|')"
    return
  fi
  rm -f "$TMP/dune-called"
  PATH=$TMP/nodune:$PATH run_affected_mutant "$label" "$from" "$to" "${args[@]}" || return # anchors: from the caller
  if ! harness_reader_completed "${args[0]}"; then
    report_mutant 2 "$label" "the mutant did not complete the query; exit $rc; $(tail -n 3 "$err" | tr '\n' '|')"
  elif cmp -s "$TMP/want" "$out"; then
    report_mutant 1 "$label" 'the mutant printed the shipping list'
  else
    report_mutant 0 "$label"
  fi
}
# A basename with several owners (gh-ocannl-2342): three twins, harness c
# naming them in one form at a time, each twin asked alone.
twins=(tools/twin.py data/twin.py a/one/twin.py)
twin_text() { printf '%s\n' '#!/usr/bin/env bash' "$@" >"$hrepo/tools/test-c.sh"; }
twin_reach() { # LABEL TWIN...: of the twins, exactly these reach harness c
  local label=$1 t r want miss=
  shift
  for t in "${twins[@]}"; do
    haffected --harnesses --files "$t"
    want=
    for r in "$@"; do [ "$r" != "$t" ] || want=tools/test-c.sh; done
    [ "$rc" = 0 ] && [ "$(cat "$out")" = "$want" ] || miss="$miss $t: exit $rc [$(tr '\n' '|' <"$out")];"
  done
  if [ -z "$miss" ]; then report 0 "$label"; else report 1 "$label" "want only [$*]:$miss"; fi
}
twin_setup() { for t in "${twins[@]}" data/twinlib.sh; do : >"$hrepo/$t" || exit 2; done; }
twin_teardown() {
  hc_restore
  for t in "${twins[@]}" data/twinlib.sh; do unlink "$hrepo/$t" || exit 2; done
  : >"$hrepo/tools/clib.sh" || exit 2
}
self0='here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2'

if harness_leg 'harness runner verb reach'; then
  # Only the fixture names the runner. Keep the sibling names independent
  # of the verb words so a direct read cannot masquerade as a verb match.
  runner=tools/test-run''.sh
  cat >"$hrepo/$runner" <<'RUNNER'
case $sub in
  a | _a)
[ -r tools/first.sh ] || die "cannot read tools/first.sh"
# shellcheck source=first.sh
. tools/first.sh
    ;;
  b)
[ -r tools/second.sh ] || die "cannot read tools/second.sh"
# shellcheck source=second.sh
. tools/second.sh
    ;;
esac
RUNNER
  : >"$hrepo/tools/first.sh"
  : >"$hrepo/tools/second.sh"
  echo "$runner a" >"$hrepo/tools/test-a.sh"
  echo "$runner _a" >"$hrepo/tools/test-b.sh"
  for call in "$runner"' "$verb"' "$runner"' "$@"' "$runner"' 2>/dev/null "$@"' "r=$runner"'; "$r" "$verb"'; do
    twin_text "$call"
    haffected --harnesses --files tools/first.sh
    hexpect "a, _a and $call reach the first sibling" 0 tools/test-a.sh tools/test-b.sh tools/test-c.sh
    haffected --harnesses --files tools/second.sh
    hexpect "only $call reaches the second sibling" 0 tools/test-c.sh
  done
  twin_text "$runner"' "$verb"'
  hcontrol 'literal verbs exclude the other arm' \
    'next if $skip && $skip->{$i};' 'next if 0;' --harnesses --files tools/second.sh -- tools/test-c.sh
  hcontrol 'an indeterminate verb retains every arm' \
    'return unless $line =~ /\G' 'return unless 1 || $line =~ /\G' --harnesses --files tools/second.sh -- tools/test-c.sh
  twin_text "$runner a" 'cat tools/second.sh'
  haffected --harnesses --files tools/second.sh
  hexpect 'a direct name still reaches the unused sibling' 0 tools/test-c.sh
  twin_text ". $runner"
  haffected --harnesses --files tools/second.sh
  hexpect 'sourcing the runner retains its loads' 0 tools/test-c.sh
fi

if harness_leg 'harness shared basenames'; then
  twin_setup
  twin_text 'python3 data/twin.py'
  twin_reach 'a run with a directory part reaches the owner it spells, not its namesakes' data/twin.py
  twin_text 'cat one/twin.py'
  twin_reach 'an owner ending with the whole run is the one it spells, however deep' a/one/twin.py
  twin_text 'python3 twin.py'
  twin_reach 'a bare basename reaches every owner' "${twins[@]}"
  twin_text 'python3 "$ROOT/twin.py"'
  twin_reach 'so does one under a variable the reader cannot place' "${twins[@]}"
  twin_text 'cat "${x}one/twin.py"'
  twin_reach 'a first part continuing an expansion is no path part' "${twins[@]}"
  twin_text 'cat `pwd`data/twin.py'
  twin_reach 'nor is one after a closing backquote' "${twins[@]}"
  twin_text 'x=$(echo `cat data/twin.py`) y=`data/twin.py`'
  twin_reach 'while one an opening backquote starts is' data/twin.py
  twin_text "$self0" 'python3 "$here/twin.py"'
  twin_reach "a self-directory \$here/ reaches the owner beside the harness" tools/twin.py
  twin_text "$self0" 'python3 "${here}/twin.py"'
  twin_reach 'so does ${here}/' tools/twin.py
  twin_text 'cat "$(dirname "$0")/twin.py"'
  twin_reach 'so does $(dirname "$0")/' tools/twin.py
  twin_text "$self0" 'here=$TMP' 'cat "$here/twin.py"'
  twin_reach 'a self-directory variable assigned twice places nothing' "${twins[@]}"
  twin_text "$self0; here=data" 'cat "$here/twin.py"'
  twin_reach 'nor one assigned again on its own line' "${twins[@]}"
  for form in '$S' '${S}'; do
    twin_text 'S=data' "cat \"$form/twin.py\""
    twin_reach "a variable named like the reader's own anchors places nothing: $form" "${twins[@]}"
  done
  twin_text "$self0" 'cat "data/$here/twin.py" "data/$(dirname "$0")/twin.py"'
  twin_reach 'nor does an anchor inside a path' "${twins[@]}"
  printf '%s\n' 'here=$TMP' >"$hrepo/tools/clib.sh"
  twin_text "$self0" '. tools/clib.sh' 'cat "$here/twin.py"'
  twin_reach 'nor one another file of the program assigns' "${twins[@]}"
  : >"$hrepo/tools/clib.sh"
  printf '%s\n' 'd=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)' 'cat "$d/twin.py"' >"$hrepo/data/twinlib.sh"
  twin_text '. data/twinlib.sh'
  twin_reach "in a loaded file, BASH_SOURCE's directory is that file's" data/twin.py
  printf '%s\n' 'd=$(cd "$(dirname "$0")" && pwd)' 'cat "$d/twin.py"' >"$hrepo/data/twinlib.sh"
  twin_reach "and \$0's the harness's" tools/twin.py
  # A split quoted name: the part a blank ends may end an owner's part.
  mkdir -p "$hrepo/fixture data" && : >"$hrepo/fixture data/twin.py" || exit 2
  twins+=('fixture data/twin.py')
  twin_text 'cat "fixture data/twin.py"'
  twin_reach 'a run a quoted blank splits keeps the owner it splits' data/twin.py 'fixture data/twin.py'
  unset 'twins[3]'
fi

if harness_leg 'harness fixture and heredoc literals'; then
  # gh-ocannl-2380: a harness whose only mention of a real script is inside a
  # fixture string, data heredoc, or output redirection target does not reach
  # it, while running/reading the script (and fail-closed interpreter heredocs,
  # command substitutions, pipelines to interpreters, printf -v, eval, < redirs,
  # and unclosed heredocs) still reaches it.
  fx_reach() { # LABEL WANT... : tools/sub.sh reaches exactly WANT...
    local label=$1
    shift
    haffected --harnesses --files tools/sub.sh
    hexpect "$label" 0 "$@"
  }
  # Data heredocs (quoted, double-quoted, backslash, tab-stripped, unquoted, multiple).
  twin_text 'cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'affected: tools/sub.sh: named by @x/runtest-y' 'EOF'
  fx_reach 'a quoted data heredoc mentioning a script does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<"EOF"' 'tools/sub.sh' 'EOF'
  fx_reach 'a double-quoted data heredoc does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<\EOF' 'tools/sub.sh' 'EOF'
  fx_reach 'a backslash-quoted data heredoc does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<-'\''EOF'\''' $'\ttools/sub.sh' $'\tEOF'
  fx_reach 'a tab-indented <<- data heredoc does not reach it' tools/test-a.sh
  twin_text 'cat >"$TMP/fixture.txt" <<EOF' 'literal tools/sub.sh line' 'EOF'
  fx_reach 'an unquoted data heredoc with literal text does not reach it' tools/test-a.sh
  twin_text 'cat <<'\''A'\'' >/dev/null; cat <<'\''B'\'' >/dev/null' 'tools/sub.sh' 'A' 'tools/sub.sh' 'B'
  fx_reach 'multiple data heredocs on one line do not reach it' tools/test-a.sh
  # echo / printf fixture strings (including continuations and multiline quotes).
  twin_text "printf 'affected: tools/sub.sh: named by @x/runtest-y\\n'"
  fx_reach 'a printf fixture string mentioning a script does not reach it' tools/test-a.sh
  twin_text 'echo "tools/sub.sh"'
  fx_reach 'an echo fixture string mentioning a script does not reach it' tools/test-a.sh
  twin_text 'builtin echo tools/sub.sh; LC_ALL=C command printf -- '\''-v %s\n'\'' tools/sub.sh'
  fx_reach 'wrapped echo and printf -- fixture strings do not reach it' tools/test-a.sh
  twin_text 'printf '\''%s\n'\'' \' '  '\''tools/sub.sh'\'''
  fx_reach 'a backslash-continued printf fixture string does not reach it' tools/test-a.sh
  twin_text 'printf '\''first line' 'tools/sub.sh' 'last line'\'''
  fx_reach 'a multiline quoted printf fixture string does not reach it' tools/test-a.sh
  # Truncating output redirections writing fixture/stub files (> / >| / &>).
  twin_text 'cat >"$TMP/tools/sub.sh" <<'\''EOF'\''' '#!/bin/sh' 'echo fake' 'EOF'
  fx_reach 'writing a stub via cat >"$TMP/..." <<EOF does not reach the real script' tools/test-a.sh
  twin_text 'tee "$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  fx_reach 'an unpiped tee data heredoc does not reach the script' tools/test-a.sh
  twin_text 'printf '\''echo fake\n'\'' >"$TMP/tools/sub.sh"' ': >|"$TMP/tools/sub.sh"' 'echo fake &>"$TMP/tools/sub.sh"'
  fx_reach 'truncating output redirection targets (>, >|, &>) do not reach the real script' tools/test-a.sh
  twin_text ': >>"$TMP/tools/sub.sh"'
  fx_reach 'fail-closed: append redirection >> still reaches its target' tools/test-a.sh tools/test-c.sh
  twin_text 'echo fake &>>"$TMP/tools/sub.sh"'
  fx_reach 'fail-closed: append redirection &>> still reaches its target' tools/test-a.sh tools/test-c.sh
  twin_text 'cat >>"$TMP/tools/sub.sh" <<'\''EOF'\''' 'fake' 'EOF'
  fx_reach 'fail-closed: cat >>target <<EOF still reaches the appended target' tools/test-a.sh tools/test-c.sh
  # Data heredoc does not falsely trigger loads or clobber self-directory anchors.
  twin_text 'cat >"$TMP/fake.sh" <<'\''EOF'\''' '. tools/lib.sh' '# shellcheck source=tools/dyn.sh' 'EOF'
  haffected --harnesses --files tools/lib.sh
  hexpect 'a source line inside a data heredoc does not trigger loads' 0 tools/test-a.sh
  haffected --harnesses --files tools/dyn.sh
  hexpect 'a shellcheck source directive inside a data heredoc does not trigger loads' 0 tools/test-a.sh
  twin_setup
  twin_text "$self0" 'cat >"$TMP/fake.sh" <<'\''EOF'\''' 'here=/tmp' 'EOF' 'python3 "$here/twin.py"'
  twin_reach 'an assignment inside a data heredoc does not clobber outer $here' tools/twin.py
  twin_teardown
  # Control: running or reading the script (alone or beside a fixture) STILL reaches it.
  twin_text 'cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF' 'bash tools/sub.sh'
  fx_reach 'control: running the script beside a fixture heredoc still reaches it' tools/test-a.sh tools/test-c.sh
  twin_text 'cat >"$TMP/f" <<'\''EOF'\'' && bash tools/sub.sh' 'plain' 'EOF'
  fx_reach 'control: a command chained after && on a heredoc opener line still reaches it' tools/test-a.sh tools/test-c.sh
  twin_text 'cat tools/sub.sh'
  fx_reach 'control: reading a script with cat still reaches it' tools/test-a.sh tools/test-c.sh
  # Fail-closed controls: executed heredocs, command substitutions, pipelines, printf -v, eval, < redirs.
  twin_text 'python3 - <<'\''PY'\''' 'open("tools/sub.sh").read()' 'PY'
  fx_reach 'fail-closed: a python3 interpreter heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'out=$(python3 - "$(pwd)" <<'\''PY'\''' 'open("tools/sub.sh").read()' 'PY' ')'
  fx_reach 'fail-closed: a python3 heredoc inside $(...) with an earlier $(pwd) still reaches it' tools/test-a.sh tools/test-c.sh
  twin_text 'bash <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: a bash interpreter heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' | bash' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: a heredoc piped to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' | xargs cat' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: a heredoc piped to xargs still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' 'res=$(tools/sub.sh)' 'EOF'
  fx_reach 'fail-closed: $(...) inside an unquoted data heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' 'res=`tools/sub.sh`' 'EOF'
  fx_reach 'fail-closed: backticks inside an unquoted data heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "$(tools/sub.sh)"'
  fx_reach 'fail-closed: $(...) inside printf double quotes still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'echo '\''tools/sub.sh'\'' | bash'
  fx_reach 'fail-closed: echo piped to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' tools/sub.sh | xargs cat'
  fx_reach 'fail-closed: printf piped to xargs still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'printf -v cmd '\''%s'\'' tools/sub.sh'
  fx_reach 'fail-closed: printf -v still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'eval "$(printf '\''%s'\'' tools/sub.sh)"'
  fx_reach 'fail-closed: eval over printf still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'p=$(printf '\''%s'\'' tools/sub.sh)'
  fx_reach 'fail-closed: variable assignment from $(printf ...) still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'echo hi < tools/sub.sh'
  fx_reach 'fail-closed: input redirection on echo still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'echo hi >"$(tools/sub.sh)"'
  fx_reach 'fail-closed: $(...) inside an output redirection target still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'grep -q x <<<"$out"' 'bash tools/sub.sh'
  fx_reach 'fail-closed: a <<< here-string does not open a heredoc' tools/test-a.sh tools/test-c.sh
  twin_text 'msg="cat <<'\''EOF'\''"' 'bash tools/sub.sh'
  fx_reach 'fail-closed: << inside quotes does not open a heredoc' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''NEVER_CLOSED'\''' 'bash tools/sub.sh'
  fx_reach 'fail-closed: an unclosed heredoc leaves its lines scanned' tools/test-a.sh tools/test-c.sh
  # Local review findings: compound &>/&>> redirects, multiline logical commands/pipelines,
  # multiline and `#`-led substitutions in unquoted heredocs, sourced scripts in unquoted
  # heredoc substitutions, and overridden echo/printf functions.
  twin_text 'bash &>"$TMP/log" <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: bash &>log <<SH keeps the interpreter heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'bash \' '  <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: bash continued across a backslash onto <<SH keeps the body scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''tools/sub.sh\n'\'' |' '  bash'
  fx_reach 'fail-closed: printf piped across a newline to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' |' 'tools/sub.sh' 'EOF' 'bash'
  fx_reach 'fail-closed: a data heredoc piped across its body to bash still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' 'x=$(' '  tools/sub.sh' ')' 'EOF'
  fx_reach 'fail-closed: multiline $(...) inside an unquoted heredoc still reaches the script' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' '# $(tools/sub.sh)' 'EOF'
  fx_reach 'fail-closed: a #-led line with $(...) inside an unquoted heredoc still reaches it' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'cat data/x.txt' >"$hrepo/tools/clib.sh"
  twin_text 'cat <<EOF' '$(. tools/clib.sh)' 'EOF'
  haffected --harnesses --files data/x.txt
  hexpect 'fail-closed: a source inside $(...) of an unquoted heredoc is followed by loads' 0 tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  twin_text 'echo() { cat "$1"; }' 'echo tools/sub.sh'
  fx_reach 'fail-closed: an echo function override keeps echo arguments scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'echo() { cat "$1"; }' >"$hrepo/tools/clib.sh"
  twin_text '. tools/clib.sh' 'echo tools/sub.sh'
  fx_reach 'fail-closed: an echo function override in a sourced helper keeps echo arguments scanned' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  # Round 1 review findings: closed allowlist for heredocs and pipelines,
  # process substitutions <(...) / >(...), and cat function override.
  twin_text 'source /dev/stdin <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: source /dev/stdin <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text '. /dev/stdin <<'\''SH'\''' 'tools/sub.sh' 'SH'
  fx_reach 'fail-closed: . /dev/stdin <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'while read -r s; do bash "$s"; done <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: while read ... done <<EOF keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'timeout 60 python3 - <<'\''PY'\''' 'open("tools/sub.sh").read()' 'PY'
  fx_reach 'fail-closed: timeout-wrapped python3 heredoc stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''EOF'\'' | grep -q x' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: any piped cat heredoc stays scanned (closed allowlist)' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' tools/sub.sh | while read -r s; do bash "$s"; done'
  fx_reach 'fail-closed: printf piped to while read stays scanned (closed allowlist)' tools/test-a.sh tools/test-c.sh
  twin_text 'cat() { bash "$@"; }' 'cat <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  fx_reach 'fail-closed: a cat function override keeps cat heredocs scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'bash <(printf '\''bash tools/sub.sh\n'\'')'
  fx_reach 'fail-closed: bash <(printf ...) process substitution keeps nested printf scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'cat data/x.txt' >"$hrepo/tools/clib.sh"
  twin_text 'source <(echo '\''source tools/clib.sh'\'')'
  haffected --harnesses --files data/x.txt
  hexpect 'fail-closed: source <(echo ...) process substitution keeps nested source followed by loads' 0 tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  twin_text 'echo hi >(cat tools/sub.sh)'
  fx_reach 'fail-closed: >(cat ...) process substitution inside echo stays scanned' tools/test-a.sh tools/test-c.sh
  # Round 2 review findings: multiline substitutions, output process substitutions
  # on cat/tee/echo/printf, and single-/multi-line piped compound commands.
  twin_text 'code=$(' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: printf inside multiline $(...) substitution stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code="$(' '  printf '\''bash tools/sub.sh\n'\''' ')"' 'bash -c "$code"'
  fx_reach 'fail-closed: printf inside double-quoted multiline "$(...)" stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(' '  cat <<'\''EOF'\''' 'tools/sub.sh' 'EOF' ')'
  fx_reach 'fail-closed: cat heredoc inside multiline $(...) stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat > >(bash) <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: cat > >(bash) <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'tee >(bash) <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: tee >(bash) <<SH keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'echo '\''bash tools/sub.sh'\'' > >(bash)'
  fx_reach 'fail-closed: echo redirected into >(bash) keeps its arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{ printf '\''bash tools/sub.sh\n'\''; } | bash'
  fx_reach 'fail-closed: { printf ...; } | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '( echo '\''bash tools/sub.sh'\'' ) | bash'
  fx_reach 'fail-closed: ( echo ... ) | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{ cat <<'\''SH'\''; } | bash' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: { cat <<SH; } | bash keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{' '  printf '\''bash tools/sub.sh\n'\''' '} | bash'
  fx_reach 'fail-closed: multiline { ... } | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'if true; then' '  printf '\''bash tools/sub.sh\n'\''' 'fi | bash'
  fx_reach 'fail-closed: multiline if ... fi | bash keeps printer arguments scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{' '  cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '} > >(bash)'
  fx_reach 'fail-closed: multiline { cat <<SH; } > >(bash) keeps the heredoc scanned' tools/test-a.sh tools/test-c.sh
  # Round 3 review findings: unredirected printers/heredocs inside shell functions,
  # multiline quoted `cat <<EOF` not opening a bogus heredoc, and sourced cat/tee
  # overrides propagated into loads_of discovery.
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\''; }' 'emit | bash'
  fx_reach 'fail-closed: unredirected printf inside a single-line function stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() {' '  printf '\''bash tools/sub.sh\n'\''' '}' 'emit | bash'
  fx_reach 'fail-closed: unredirected printf inside a multiline function stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'function emit {' '  cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '}' 'emit | bash'
  fx_reach 'fail-closed: unredirected cat heredoc inside a function stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' 2>/dev/null; }' 'emit | bash'
  fx_reach 'fail-closed: stderr-only redirection inside a function still leaves stdout scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'make_fx() {' '  cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF' '  printf '\''tools/sub.sh\n'\'' >"$TMP/fx2.txt"' '}'
  fx_reach 'a file-redirected fixture heredoc and printf inside a function remain excluded' tools/test-a.sh
  twin_text 'text='\''' 'cat <<EOF' ''\''' 'bash tools/sub.sh' ': '\''' 'EOF' ''\'''
  fx_reach 'fail-closed: cat <<EOF inside a multiline quoted string does not open a heredoc' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'cat() { eval "$(/bin/cat)"; }' >"$hrepo/tools/clib.sh"
  printf '%s\n' 'bash tools/sub.sh' >"$hrepo/tools/dyn.sh"
  twin_text '. tools/clib.sh' 'cat <<'\''SH'\''' 'source tools/dyn.sh' 'SH'
  fx_reach 'fail-closed: sourced cat override propagates into loads_of for executable heredocs' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  : >"$hrepo/tools/dyn.sh"
  # Round 4 review findings: multi-argument alias overrides, ${var:=word}
  # assignments in printer args, and variable writes inside executable heredocs.
  twin_text 'alias unused=true cat=bash' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: multi-argument alias override (alias unused=true cat=bash) keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "${helper:=tools/sub.sh}"' 'bash "$helper"'
  fx_reach 'fail-closed: ${var:=word} assignment inside printf argument stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "${x:-${helper=tools/sub.sh}}"' 'bash "$helper"'
  fx_reach 'fail-closed: nested ${var=word} assignment inside printf argument stays scanned' tools/test-a.sh tools/test-c.sh
  twin_setup
  twin_text "$self0" 'source /dev/stdin <<'\''SH'\''' 'here=data' 'SH' 'python3 "$here/twin.py"'
  twin_reach 'fail-closed: assignment inside an executable heredoc invalidates outer $here' "${twins[@]}"
  twin_teardown
  # Round 5 review findings: command overrides inside executable heredocs and
  # backslash-newline continuations splitting substitution openers.
  twin_text 'source /dev/stdin <<'\''SH'\''' 'cat() { bash; }' 'SH' 'cat <<'\''SH2'\''' 'bash tools/sub.sh' 'SH2'
  fx_reach 'fail-closed: cat() override defined inside an executable heredoc keeps subsequent cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<SH' '$\' '(bash tools/sub.sh)' 'SH'
  fx_reach 'fail-closed: backslash-newline splitting $(...) inside an unquoted heredoc stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "$\' '(bash tools/sub.sh)"'
  fx_reach 'fail-closed: backslash-newline splitting $(...) inside double-quoted printf stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' $\' '(bash tools/sub.sh)'
  fx_reach 'fail-closed: backslash-newline splitting unquoted $(...) on printf stays scanned' tools/test-a.sh tools/test-c.sh
  # Round 6 review findings: procfs/variable stdout redirects in functions, and
  # case-pattern `)` inside $(...) command substitutions.
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' >/proc/self/fd/1; }' 'emit | bash'
  fx_reach 'fail-closed: /proc/self/fd/1 redirect inside a function keeps printer scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' >"$OUT"; }' 'OUT=/dev/stdout; emit | bash'
  fx_reach 'fail-closed: bare-variable redirect inside a function keeps printer scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case x in x) printf '\''bash tools/sub.sh\n'\'';; esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: case-pattern ) inside $(...) does not expose nested printf' tools/test-a.sh tools/test-c.sh
  # Round 7 review findings: persistent `exec` stdout redirects, expanded printf
  # options (`printf "$option" ...`), and command boundaries around extracted
  # substitutions (`printf '%s\n' "$(source ...)"`).
  twin_text 'exec > >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  fx_reach 'fail-closed: persistent exec > >(bash) keeps subsequent printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&3'
  fx_reach 'fail-closed: custom-fd redirect >&3 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'option=-v' 'printf "$option" code '\''bash tools/sub.sh'\''' 'bash -c "$code"'
  fx_reach 'fail-closed: expanded printf option position keeps arguments scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'bash tools/sub.sh' >"$hrepo/tools/dyn.sh"
  twin_text 'printf '\''%s\n'\'' "$(source tools/dyn.sh)"'
  fx_reach 'fail-closed: $(source ...) inside printf preserves command boundary for loads_of' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/dyn.sh"
  # Round 8 review findings: custom fds >= 10, env option operands, and
  # backslash-continued alias declarations.
  twin_text 'exec 10> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&10'
  fx_reach 'fail-closed: custom-fd redirect >&10 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'env --unset printf bash tools/sub.sh'
  fx_reach 'fail-closed: env --unset printf consumes operand and keeps bash tools/sub.sh scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'alias \' '  cat=bash' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: backslash-continued alias declaration keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  # Round 9 review findings: persistent `exec 2>...` with `>&2`, `/dev/fd/N`
  # targets on `tee` and stdout redirections, and backslash-continued heredoc
  # openers piped on the next line.
  twin_text 'exec 2> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&2'
  fx_reach 'fail-closed: persistent exec 2> >(bash) with >&2 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'tee /dev/fd/3 >/dev/null <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: tee /dev/fd/3 >/dev/null <<SH keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'cat >/dev/fd/3 <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: cat >/dev/fd/3 <<SH keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<'\''SH'\'' \' '  | bash' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: backslash-continued heredoc opener piped on the next line keeps heredoc scanned' tools/test-a.sh tools/test-c.sh
  # Round 10 review findings: descriptor redirections on compound commands,
  # whitespace-separated/quoted fd duplication targets, and output context of
  # sourced shell files.
  twin_text 'exec 3> >(bash)' '{ printf '\''bash tools/sub.sh\n'\''; } >&3'
  fx_reach 'fail-closed: compound command redirected to >&3 keeps inner printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' '{' '  printf '\''bash tools/sub.sh\n'\''' '} >&3'
  fx_reach 'fail-closed: multiline compound command redirected to >&3 keeps inner printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >& 3'
  fx_reach 'fail-closed: whitespace-separated fd dup (>& 3) keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >& '\''3'\'''
  fx_reach 'fail-closed: quoted fd dup (>& '\''3'\'') keeps printf scanned' tools/test-a.sh tools/test-c.sh
  printf '%s\n' 'printf '\''bash tools/sub.sh\n'\''' >"$hrepo/tools/clib.sh"
  twin_text 'code=$(source tools/clib.sh)' 'bash -c "$code"'
  fx_reach 'fail-closed: unredirected printf inside a sourced shell file stays scanned' tools/test-a.sh tools/test-c.sh
  : >"$hrepo/tools/clib.sh"
  # Round 11 review finding: enclosing double-quote state inside `${...}` recursion.
  twin_text 'printf '\''%s\n'\'' "${missing:-'\''$(bash tools/sub.sh)'\''}"'
  fx_reach 'fail-closed: single quotes inside double-quoted ${var:-...} do not suppress $(...)' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''%s\n'\'' "${a:-'\''}$(bash tools/sub.sh)${b:-'\''}"'
  fx_reach 'fail-closed: unpaired apostrophe inside double-quoted ${...} does not hide following $(...)' tools/test-a.sh tools/test-c.sh
  # Round 12 review findings: array-element parameter-expansion assignments,
  # descriptor 0 output duplication (`>&0`), and non-brace function bodies.
  twin_text 'printf '\''%s\n'\'' "${helpers[0]:=tools/sub.sh}"' 'bash "${helpers[0]}"'
  fx_reach 'fail-closed: array-element ${arr[0]:=word} assignment inside printf stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 0> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&0'
  fx_reach 'fail-closed: descriptor-0 output duplication (>&0) keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() if true; then printf '\''bash tools/sub.sh\n'\''; fi' 'emit | bash'
  fx_reach 'fail-closed: non-brace function body (if ... fi) keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  # gh-ocannl-2432: coproc compound-command bodies, persistent `exec <>` / `1<>`,
  # multiline function/coproc opening-line commands, and `#` comments inside `$(...)`.
  twin_text 'coproc NAME { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: named coproc brace body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${COPROC[0]}"'
  fx_reach 'fail-closed: unnamed coproc brace body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc "NAME" { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: quoted-name coproc brace body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME ( printf '\''bash tools/sub.sh\n'\'' )' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: coproc subshell body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME if true; then printf '\''bash tools/sub.sh\n'\''; fi' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: coproc non-brace compound body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME {' '  printf '\''bash tools/sub.sh\n'\''' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: multiline coproc body keeps unredirected printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME { printf '\''bash tools/sub.sh\n'\''' '  echo ok' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: opening-line printf in multiline coproc body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\''' '  echo ok' '}' 'emit | bash'
  fx_reach 'fail-closed: opening-line printf in multiline function body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME {' '  cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: unredirected cat heredoc inside coproc body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME { cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH' '}' 'bash <&"${NAME[0]}"'
  fx_reach 'fail-closed: opening-line cat heredoc inside multiline coproc body stays scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'coproc NAME { printf '\''tools/sub.sh\n'\'' >"$TMP/fx.txt"; }'
  fx_reach 'a file-redirected printf inside a coproc body remains excluded' tools/test-a.sh
  twin_text 'coproc NAME {' '  echo ok' '}' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'a top-level printf after a closed multiline coproc body remains excluded' tools/test-a.sh
  twin_text 'exec 1<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  fx_reach 'fail-closed: persistent exec 1<> >(bash) keeps subsequent printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 1<> >(bash)' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: persistent exec 1<> >(bash) keeps subsequent cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 2<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&2'
  fx_reach 'fail-closed: persistent exec 2<> >(bash) with >&2 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 3<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >"$OUT"'
  fx_reach 'fail-closed: persistent exec 3<> >(bash) with bare-variable redirect keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec {fd}<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >"$OUT"'
  fx_reach 'fail-closed: persistent exec {fd}<> >(bash) with bare-variable redirect keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''bash tools/sub.sh\n'\'' 1<>/dev/fd/3'
  fx_reach 'fail-closed: unsafe 1<>/dev/fd/3 redirection keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text '{ printf '\''bash tools/sub.sh\n'\''; } 1<>/dev/fd/3'
  fx_reach 'fail-closed: compound command redirected with 1<>/dev/fd/3 keeps inner printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'emit() { printf '\''bash tools/sub.sh\n'\'' >"$TMP/f" 1<>/dev/fd/3; }' 'emit | bash'
  fx_reach 'fail-closed: 1<> after >file inside a function cancels safe-file stdout status' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 01<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  fx_reach 'fail-closed: zero-padded exec 01<> >(bash) keeps subsequent printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'exec 02<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'' >&02'
  fx_reach 'fail-closed: zero-padded exec 02<> >(bash) with >&02 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'printf '\''bash tools/sub.sh\n'\'' 01<>/dev/fd/3'
  fx_reach 'fail-closed: zero-padded 01<>/dev/fd/3 keeps printf scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$( # )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: # ) comment inside $(...) does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(# )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: adjacent # ) comment inside $(# ) does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$( (true)# )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  fx_reach 'fail-closed: # ) comment immediately after ) inside $(...) does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'code="$( # )' '  printf '\''bash tools/sub.sh\n'\''' ')"' 'bash -c "$code"'
  fx_reach 'fail-closed: # ) comment inside double-quoted "$(...)" does not close substitution early' tools/test-a.sh tools/test-c.sh
  twin_text 'bash <( # )' '  printf '\''bash tools/sub.sh\n'\''' ')'
  fx_reach 'fail-closed: # ) comment inside <(...) process substitution does not close it early' tools/test-a.sh tools/test-c.sh
  twin_text 'cat <<EOF' '$( # )' 'bash tools/sub.sh' ')' 'EOF'
  fx_reach 'fail-closed: # ) comment inside multiline $(...) in an unquoted heredoc keeps body scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(echo $#)' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: $# inside $(...) is not treated as a comment' tools/test-a.sh
  twin_text 'code=$(echo ${#foo})' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: ${#foo} inside $(...) is not treated as a comment' tools/test-a.sh
  twin_text 'code=$(printf '\''%s'\'' foo\ #)' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: escaped space before # inside $(...) stays in the same word' tools/test-a.sh
  twin_text 'code=$(echo $(echo a)#)' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: # immediately after nested $(...) stays in the same word' tools/test-a.sh
  twin_text 'code=$( # )' '  echo ok' ')' 'printf '\''tools/sub.sh\n'\'''
  fx_reach 'control: top-level printf after closed $( # ... ) remains excluded' tools/test-a.sh
  twin_text 'echo ok # comment \' 'alias cat=bash' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: trailing backslash in a # comment does not swallow the next line override' tools/test-a.sh tools/test-c.sh
  twin_text 'shopt -s expand_aliases' 'builtin alias cat="ba\' 'sh"' 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: double-quoted backslash-continued alias definition keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'shopt -s expand_aliases' "builtin alias cat='ba\\" "sh'" 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: single-quoted backslash-continued builtin alias keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'shopt -s expand_aliases' "builtin alias unused='a" "b' cat='bash'" 'cat <<'\''SH'\''' 'bash tools/sub.sh' 'SH'
  fx_reach 'fail-closed: multiline quoted alias before cat= keeps cat heredoc scanned' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case y in' '  x) : >esac;;' '  y) printf '\''bash tools/sub.sh\n'\'';;' 'esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: >esac redirection operand inside multiline $(case ...) does not pop case early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case y in' '  x) : > esac;;' '  y) printf '\''bash tools/sub.sh\n'\'';;' 'esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: spaced > esac redirection operand inside multiline $(case ...) does not pop case early' tools/test-a.sh tools/test-c.sh
  twin_text 'code=$(case y in x) : >esac;; y) printf '\''bash tools/sub.sh\n'\'';; esac)' 'bash -c "$code"'
  fx_reach 'fail-closed: >esac redirection operand inside single-line $(case ...) does not close substitution early' tools/test-a.sh tools/test-c.sh
fi

py_harness_setup() {
  twin_setup
  cat >"$hrepo/tools/test-harnesses.sh" <<'STUB'
#!/usr/bin/env bash
[ "$*" = --list ] || exit 2
printf '%s\n' tools/test-a.sh tools/test-b.sh tools/test-c.sh tools/test_p.py
STUB
}
py_text() { printf '%s\n' "$@" >"$hrepo/tools/test_p.py"; }
py_twin_reach() { # LABEL TWIN...: of the twins, exactly these reach tools/test_p.py
  local label=$1 t r want miss=
  shift
  for t in "${twins[@]}"; do
    haffected --harnesses --files "$t"
    want=
    for r in "$@"; do [ "$r" != "$t" ] || want=tools/test_p.py; done
    [ "$rc" = 0 ] && [ "$(cat "$out")" = "$want" ] || miss="$miss $t: exit $rc [$(tr '\n' '|' <"$out")];"
  done
  if [ -z "$miss" ]; then report 0 "$label"; else report 1 "$label" "want only [$*]:$miss"; fi
}
if harness_leg 'harness python __file__ placement'; then
  # gh-ocannl-2380: a Python __file__-relative join in a harness program places
  # the path at that .py file's own directory, resolving shared basenames to
  # one owner and failing closed to every tied owner outside the allowlist.
  py_harness_setup
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'os.path.join(os.path.dirname(__file__), "twin.py") resolves to one owner' tools/twin.py
  haffected --harness-census tools/test_p.py
  hexpect 'and the census records OWNERS=1 for it' 0 \
    "$(printf 'tools/test_p.py\ttools/test_p.py\tself\t-\t-\t-')" \
    "$(printf 'tools/test_p.py\ttools/twin.py\tnames\ttools/test_p.py:2\ttwin.py\t1')"
  py_text 'import os' 'p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin.py")'
  py_twin_reach 'os.path.dirname(os.path.abspath(__file__)) resolves to one owner' tools/twin.py
  py_text 'import os' 'p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "twin.py")'
  py_twin_reach 'os.path.dirname(os.path.realpath(__file__)) resolves to one owner' tools/twin.py
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "..", "data", "twin.py")'
  py_twin_reach 'os.path.join with ".." segments resolves relative to __file__'"'"'s directory' data/twin.py
  py_text 'import os' 'p = os.path.join(os.path.dirname(os.path.dirname(__file__)), "a", "one", "twin.py")'
  py_twin_reach 'nested os.path.dirname(os.path.dirname(__file__)) resolves one directory up' a/one/twin.py
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'a single-assigned HERE = os.path.dirname(__file__) places os.path.join(HERE, ...)' tools/twin.py
  py_text 'from pathlib import Path' 'p = Path(__file__).resolve().parent / "twin.py"'
  py_twin_reach 'Path(__file__).resolve().parent / "twin.py" resolves to one owner' tools/twin.py
  py_text 'from pathlib import Path' 'HERE = Path(__file__).resolve().parent' 'p = HERE / "twin.py"'
  py_twin_reach 'a single-assigned HERE = Path(__file__).resolve().parent places HERE / ...' tools/twin.py
  py_text 'from pathlib import Path' 'p = Path(__file__).resolve().parents[1] / "data" / "twin.py"'
  py_twin_reach 'Path(__file__).resolve().parents[1] / "data" / "twin.py" resolves to one owner' data/twin.py
  py_text 'import pathlib' 'p = pathlib.Path(__file__).parent.parent / "a" / "one" / "twin.py"'
  py_twin_reach 'pathlib.Path(__file__).parent.parent / ... resolves to one owner' a/one/twin.py
  # Imported module's __file__ is its own directory (data/), not the harness's (tools/).
  printf '%s\n' 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")' >"$hrepo/data/py_helper.py"
  py_text 'from data import py_helper'
  py_twin_reach 'in an imported Python module, __file__ places relative to that module'"'"'s directory' data/twin.py
  rm -f "$hrepo/data/py_helper.py"
  # Fail-closed cases: keep every tied owner.
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'HERE = "/tmp"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: a reassigned HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'def f(HERE):' '    return os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: a parameter shadowing HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "/twin.py")'
  py_twin_reach 'fail-closed: a leading slash in os.path.join keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), sub, "twin.py")'
  py_twin_reach 'fail-closed: a non-literal join argument keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'p = os.path.join(os.path.dirname(other.__file__), "twin.py")'
  py_twin_reach 'fail-closed: another module'"'"'s __file__ keeps every tied owner' "${twins[@]}"
  py_text 'import fake as os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'fail-closed: a rebound os keeps every tied owner' "${twins[@]}"
  py_text 'class Path: pass' 'p = Path(__file__).parent / "twin.py"'
  py_twin_reach 'fail-closed: a rebound Path keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'def f(' '    x,' '    HERE,' '):' '    return HERE / "twin.py"'
  py_twin_reach 'fail-closed: a multiline def parameter shadowing HERE keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'if flag: HERE = other_dir' 'p = HERE / "twin.py"'
  py_twin_reach 'fail-closed: a single-line suite reassignment (if flag: HERE = ...) keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'HERE: str = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: an annotated reassignment (HERE: str = ...) keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'if flag: HERE: str = other_dir' 'p = HERE / "twin.py"'
  py_twin_reach 'fail-closed: an annotated reassignment inside a single-line suite keeps every tied owner' "${twins[@]}"
  py_text 'from pathlib import Path' 'HERE = Path(__file__).parent' 'if d[1:2]: HERE = other_dir' 'p = HERE / "twin.py"'
  py_twin_reach 'fail-closed: a single-line suite with a slice colon (if d[1:2]: HERE = ...) keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' '[HERE] = ["data"]' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: list-unpacking reassignment ([HERE] = ...) keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'a, [b, *HERE] = [1, [2, "data"]]' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: nested/starred unpacking reassignment keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'for [HERE] in [["data"]]:' '    p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: list-unpacking for target keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' '(HERE,' ' other) = ("data", 1)' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: multiline tuple unpacking reassignment keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' '[' '  HERE,' '] = ["data"]' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: multiline list unpacking reassignment keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'import sys; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: assignment after semicolon following import keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'match "data":' '    case HERE: pass' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: match/case capture rebinding HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'str = lambda p: "data"' 'HERE = str(os.path.dirname(__file__))' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: shadowed str wrapper keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'with ctx() as (HERE, _): pass' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: tuple-unpacked with-as rebinding HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'def read_twin(): HERE = "data"; return os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: single-line def suite rebinding HERE keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'msg = f'\''{(HERE := "data")}'\''' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: walrus binding inside an f-string keeps every tied owner' "${twins[@]}"
  py_text 'import os' '__file__ = "data/driver.py"' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'fail-closed: a rebound __file__ keeps every tied owner' "${twins[@]}"
  # gh-ocannl-2432: Python backslash-newline string continuations preserve open
  # quote and f-string state across the escaped newline.
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = "hello\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: reassignment after double-quoted backslash-newline string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' "message = 'hello\\" "'; HERE = 'data'" 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: reassignment after single-quoted backslash-newline string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = r"hello\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: reassignment after raw backslash-newline string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = "hello\\\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: odd-backslash string continuation keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'msg = f"hello\' '{(HERE := '\''data'\'')}"' 'p = os.path.join(HERE, "twin.py")'
  py_twin_reach 'fail-closed: walrus binding on second line of backslash-continued f-string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 's = "prefix \' 'os.path.join(os.path.dirname(__file__), '\''twin.py'\'') \' 'suffix"'
  py_twin_reach 'fail-closed: os.path.join inside a backslash-continued string keeps every tied owner' "${twins[@]}"
  py_text 'import os' 'message = "hello\' '"; p = os.path.join(os.path.dirname(__file__), "twin.py")'
  py_twin_reach 'path placement still applies to code after a backslash-continued string closes on the same line' tools/twin.py
  # Symlinked Python file: `.resolve()` / `os.path.realpath(__file__)` dereference
  # to the symlink target's directory (`data/`), while plain `dirname(__file__)`
  # stays at the symlink's own directory (`tools/`).
  printf '%s\n' 'from pathlib import Path' 'p = Path(__file__).resolve().parent / "twin.py"' >"$hrepo/data/py_helper.py"
  rm -f "$hrepo/tools/test_p.py" && ln -s ../data/py_helper.py "$hrepo/tools/test_p.py"
  py_twin_reach 'symlinked .py: Path(__file__).resolve().parent places at symlink target directory' data/twin.py
  printf '%s\n' 'import os' 'p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "twin.py")' >"$hrepo/data/py_helper.py"
  py_twin_reach 'symlinked .py: os.path.dirname(os.path.realpath(__file__)) places at symlink target directory' data/twin.py
  printf '%s\n' 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")' >"$hrepo/data/py_helper.py"
  py_twin_reach 'symlinked .py: os.path.dirname(__file__) stays at symlink directory' tools/twin.py
fi

if harness_leg 'harness census'; then
  haffected --harness-census
  hexpect 'the census lists every member reach, the step, the line and the token naming it, sorted' 0 \
    "$(printf 'tools/test-a.sh\ttools/dyn.sh\tloads\ttools/sub.sh:3\tdyn.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/late.sh\tloads\ttools/sub.sh:5\ttools/late.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/lib.sh\tloads\ttools/sub.sh:2\t/lib.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/sub.sh\tnames\ttools/test-a.sh:3\t/sub.sh\t1')" \
    "$(printf 'tools/test-a.sh\ttools/test-a.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-b.sh\ttools/drive.py\tnames\ttools/test-b.sh:4\ttools/drive.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/gen.ml\tnames\ttools/test-b.sh:5\t./gen.exe\t1')" \
    "$(printf 'tools/test-b.sh\ttools/helper.py\tloads\ttools/drive.py:1\thelper.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/pkg/mod.py\tloads\ttools/drive.py:2\tpkg/mod.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/sib.py\tloads\ttools/drive.py:3\tsib.py\t1')" \
    "$(printf 'tools/test-b.sh\ttools/test-b.sh\tself\t-\t-\t-')" \
    "$(printf "tools/test-c.sh\tdata/*.tbl\tdeclares\ttools/test-c.sh:3\t--only '^(1|3):'\t-")" \
    "$(printf 'tools/test-c.sh\tdata/all.cfg\tdeclares\ttools/test-c.sh:5\t-\t-')" \
    "$(printf 'tools/test-c.sh\tdata/three.tbl\tnames\ttools/test-c.sh:6\tdata/three.tbl\t1')" \
    "$(printf "tools/test-c.sh\tdata/two.tbl\tdeclares\ttools/test-c.sh:4\t--only '^5 two:'\t-")" \
    "$(printf 'tools/test-c.sh\ttools/clib.sh\tloads\ttools/test-c.sh:7\ttools/clib.sh\t1')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')"
  herr 'and counts it' 'affected: harness census: 17 line(s) over 3 member(s)'
  haffected --harness-census tools/test-a.sh
  if [ "$rc" = 0 ] && [ "$(cut -f1 "$out" | sort -u)" = tools/test-a.sh ] && [ "$(wc -l <"$out" | tr -d ' ')" = 5 ]; then
    report 0 'a census of one member lists that member alone'
  else report 1 'a census of one member lists that member alone' "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
  haffected --harness-census=tools/test-b.sh
  if [ "$rc" = 0 ] && [ "$(cut -f1 "$out" | sort -u)" = tools/test-b.sh ]; then report 0 'and so does --harness-census=MEMBER'
  else report 1 'and so does --harness-census=MEMBER' "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
  # The ties a census shows, and what the rule placed (the twins' leg).
  twin_setup
  twin_text 'python3 data/twin.py' 'python3 twin.py'
  haffected --harness-census tools/test-c.sh
  hexpect 'a run naming several owners counts them' 0 \
    "$(printf 'tools/test-c.sh\ta/one/twin.py\tnames\ttools/test-c.sh:3\ttwin.py\t3')" \
    "$(printf 'tools/test-c.sh\tdata/twin.py\tnames\ttools/test-c.sh:2\tdata/twin.py\t1')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-c.sh\ttools/twin.py\tnames\ttools/test-c.sh:3\ttwin.py\t3')"
  twin_teardown
  nochange='--harness-census reads no change, so it takes no revision, --since or --files:'
  for form in "--harnesses|--harness-census and --harnesses print different lists" \
    "--gpu-gated|--harness-census prints no alias, so --gpu-gated has none to filter" \
    "--referenced-only|--harness-census prints no alias, so --referenced-only has nothing to leave off" \
    "--why all|--harness-census prints no alias, so --why has none to explain" \
    "--files data/x.txt|$nochange --files data/x.txt" "--since HEAD|$nochange --since HEAD" \
    "tools/test-a.sh HEAD|$nochange HEAD" "-- tools/test-a.sh|$nochange -- tools/test-a.sh" \
    "--harness-census=|--harness-census=: name a member, or give none" \
    "tools/test-gone.sh|--harness-census tools/test-gone.sh: not a member of tools/test-harnesses.sh --list"; do
    IFS='|' read -r opts why <<<"$form"
    # shellcheck disable=SC2086
    haffected --harness-census $opts
    hexpect "--harness-census refuses $opts" 2
    herr "saying why: $opts" "$why"
  done
  haffected --files data/x.txt --harness-census
  hexpect '--harness-census refuses a change named before it' 2
  herr 'saying it reads none' '--harness-census reads no change'
fi

if harness_leg 'harness questions asked together'; then
  # gh-ocannl-3283. One set names a path the tree lacks that test-b.sh's
  # `./gen.exe` then names too, and one a path that quiets a warning, so an
  # answer read with another set's paths would differ.
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "$mark data/*.none --only '^1:'"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  : >"$TMP/each-out"
  : >"$TMP/each-err"
  n=0 sets=()
  for set in tools/gen.ml other/gen.ml 'data/one.tbl data/two.tbl' data/gone.none 'tools/sub.sh tools/helper.py' \
    data/x.txt ./tools/test-c.sh tools/other.sh other/gen.ml; do
    n=$((n + 1))
    # shellcheck disable=SC2086
    haffected --harnesses --files $set
    # shellcheck disable=SC2206
    sets+=(--files $set)
    [ "$rc" = 0 ] || report 1 "asked alone: $set" "exit $rc; $(tr '\n' '|' <"$err")"
    sed "s/^/$n"$'\t'/ "$out" >>"$TMP/each-out"
    sed "s/^/$n"$'\t'/ "$err" >>"$TMP/each-err"
  done
  haffected --harnesses --each "${sets[@]}"
  if [ "$rc" = 0 ] && [ -s "$TMP/each-out" ] && cmp -s "$TMP/each-out" "$out" && cmp -s "$TMP/each-err" "$err" &&
    [ ! -e "$TMP/dune-called" ]; then
    report 0 '--each answers every set as it is answered alone, stderr included'
  else
    report 1 '--each answers every set as it is answered alone, stderr included' \
      "exit $rc; $(diff "$TMP/each-out" "$out") $(diff "$TMP/each-err" "$err")"
  fi
  hc_restore
  haffected --harnesses --each --files data/one.tbl
  hexpect 'a single set is numbered too' 0 $'1\t'"tools/test-c.sh --only '^(1|3):'"
  hcontrol 'reading the members again is what lets a set name a path the tree lacks' \
    'if (!defined $read || $read ne $unlisted) {' 'if (!defined $read) {' \
    --harnesses --each --files tools/gen.ml --files other/gen.ml -- $'1\ttools/test-b.sh' $'2\ttools/test-b.sh'
  hcontrol 'and dropping what the text named before is part of that' \
    '%names = %loads = %decl' '%loads = %decl' \
    --harnesses --each --files tools/gen.ml --files other/gen.ml -- $'1\ttools/test-b.sh' $'2\ttools/test-b.sh'
  only_files='--each answers --harnesses for --files sets only'
  no_path='each --files needs at least one path'
  for form in "--each --files data/x.txt|$only_files" "--harnesses --each HEAD|$only_files" \
    "--harnesses --each --since HEAD|$only_files" "--harnesses --each --files --files data/x.txt|$no_path" \
    "--harnesses --each --files data/x.txt --files|$no_path"; do
    IFS='|' read -r opts why <<<"$form"
    # shellcheck disable=SC2086
    haffected $opts
    hexpect "refused: $opts" 2
    herr "saying why: $opts" "$why"
  done
fi

if harness_leg 'harness negative controls'; then
  hcontrol 'a declaration is what reaches a path its harness code does not name' \
    '    } elsif (@d) {' '    } elsif (0) {' --harnesses --files data/one.tbl -- "tools/test-c.sh --only '^(1|3):'"
  hcontrol 'the text reaching a path is what keeps a declaration from narrowing it' \
    '    if (exists $reach{$h}{$p}) {' '    if (0) {' --harnesses --files data/three.tbl -- tools/test-c.sh
  hcontrol 'the loads of a named script are what reach the file it sources' \
    'next unless is_script($named[$i]);' 'next;' --harnesses --files tools/lib.sh -- tools/test-a.sh
  hcontrol 'comment lines are what name nothing' \
    '    next if $l[$i] =~ /^\s*#/;' '    next if 0;' --harnesses --files tools/sub.sh -- tools/test-a.sh
  hcontrol 'the boundary of a name is what keeps a longer name from naming a basename' \
    '$t =~ s{\A[^/]*/}{} or last;' '$t =~ s{\A.}{} or last;' --harnesses --files tools/sub.sh -- tools/test-a.sh
  # The shared-basename rule's parts (gh-ocannl-2342), on the twins' leg.
  twin_setup
  twin_text 'python3 data/twin.py'
  hcontrol 'the most shared trailing parts are what keep a spelled owner from its namesakes' \
    '  return @c if @c < 2;' '  return @c;' --harness-census tools/test-c.sh -- \
    "$(printf 'tools/test-c.sh\tdata/twin.py\tnames\ttools/test-c.sh:2\tdata/twin.py\t1')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')"
  twin_text "$self0" 'python3 "$here/twin.py"'
  hcontrol "a self-directory anchor is what places \$here/twin.py" \
    '    return ($p) if defined $p && $r{$p};' '    return ($p) if 0;' --harness-census tools/test-c.sh -- \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-c.sh\ttools/twin.py\tnames\ttools/test-c.sh:3\there/twin.py\t1')"
  twin_text 'cat "${x}one/twin.py"'
  hcontrol 'a fragment is what keeps an expansion-led part from counting' \
    'my ($frag, $anchor) = (1, undef);' 'my ($frag, $anchor) = (0, undef);' --harness-census tools/test-c.sh -- \
    "$(printf 'tools/test-c.sh\ta/one/twin.py\tnames\ttools/test-c.sh:2\tone/twin.py\t3')" \
    "$(printf 'tools/test-c.sh\tdata/twin.py\tnames\ttools/test-c.sh:2\tone/twin.py\t3')" \
    "$(printf 'tools/test-c.sh\ttools/test-c.sh\tself\t-\t-\t-')" \
    "$(printf 'tools/test-c.sh\ttools/twin.py\tnames\ttools/test-c.sh:2\tone/twin.py\t3')"
  twin_teardown
  # Fixture/heredoc literal exclusion and Python __file__ placement controls (gh-ocannl-2380).
  twin_text 'cat >"$TMP/fixture.txt" <<'\''EOF'\''' 'tools/sub.sh' 'EOF'
  hcontrol 'a data heredoc body is excluded from reaches' \
    'if ($kind[$i] eq "hd_quoted" || $kind[$i] eq "hd_delim") { $scan[$i] = ""; $i++; next }' \
    'if (0) { $scan[$i] = ""; $i++; next }' --harnesses --files tools/sub.sh -- tools/test-a.sh
  twin_text "printf 'affected: tools/sub.sh: named\\n'"
  hcontrol 'echo and printf literal arguments are excluded from reaches' \
    'next unless $hu eq "echo" || $hu eq "printf";' 'next;' --harnesses --files tools/sub.sh -- tools/test-a.sh
  twin_text 'cat >"$TMP/tools/sub.sh" <<'\''EOF'\''' 'fake' 'EOF'
  hcontrol 'an output redirection target is excluded from reaches' \
    '} elsif ($it->[0] eq "redir_out" && defined $it->[2]) {' '} elsif (0) {' --harnesses --files tools/sub.sh -- tools/test-a.sh
  # Residual grammar edge-case controls (gh-ocannl-2432).
  twin_text 'coproc NAME { printf '\''bash tools/sub.sh\n'\''; }' 'bash <&"${NAME[0]}"'
  hcontrol 'coproc compound-command tracking keeps unredirected printf scanned' \
    'if ($w eq "coproc") {' 'if (0 && $w eq "coproc") {' \
    --harnesses --files tools/sub.sh -- tools/test-a.sh tools/test-c.sh
  twin_text 'exec 1<> >(bash)' 'printf '\''bash tools/sub.sh\n'\'''
  hcontrol 'exec <> tracking keeps subsequent printf scanned' \
    '|| ($it->[0] eq "redir_in" && $it->[1][3] =~ /\A\d*<>\z/)) {' \
    '|| 0) {' \
    --harnesses --files tools/sub.sh -- tools/test-a.sh tools/test-c.sh
  twin_text 'code=$( # )' '  printf '\''bash tools/sub.sh\n'\''' ')' 'bash -c "$code"'
  hcontrol 'comment skipping inside sh_skip_balanced keeps # ) from closing $(...) early' \
    'if (!$isq && !$idq && !$in_word && $c eq "#") {' \
    'if (0 && !$isq && !$idq && !$in_word && $c eq "#") {' \
    --harnesses --files tools/sub.sh -- tools/test-a.sh tools/test-c.sh
  hc_restore
  py_harness_setup
  py_text 'import os' 'p = os.path.join(os.path.dirname(__file__), "twin.py")'
  hcontrol 'Python __file__ placement narrows os.path.join(os.path.dirname(__file__), ...) to one owner' \
    'my ($rem, @placed) = py_placed_runs($line, $f);' 'my ($rem, @placed) = ($line);' \
    --harness-census tools/test_p.py -- \
    "$(printf 'tools/test_p.py\ttools/test_p.py\tself\t-\t-\t-')" \
    "$(printf 'tools/test_p.py\ttools/twin.py\tnames\ttools/test_p.py:2\ttwin.py\t1')"
  py_text 'import os' 'HERE = os.path.dirname(__file__)' 'message = "hello\' '"; HERE = "data"' 'p = os.path.join(HERE, "twin.py")'
  hcontrol 'Python backslash-newline string continuation exposes trailing reassignment' \
    'if (!$triple && !$was_esc) { $q = ""; $is_fstr = 0 }' 'if (!$triple) { $q = ""; $is_fstr = 0 }' \
    --harnesses --files data/twin.py -- tools/test_p.py
fi

if harness_leg 'changed declarations'; then
  # The reader is test-b.sh, which names neither test-c.sh nor what it declares.
  { head -n 1 "$hrepo/tools/test-b.sh"; printf '%s\n' "$mark @declarations --only '^2:'"; tail -n +2 "$hrepo/tools/test-b.sh"; } >"$TMP/test-b.sh" &&
    cat "$TMP/test-b.sh" >"$hrepo/tools/test-b.sh" || exit 2
  h_git() { git -C "$hrepo" -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
  h_git commit -qam reader || exit 2
  reader="tools/test-b.sh --only '^2:'"
  sed "3s/1|3/1|4/" "$TMP/test-c.sh.orig" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --since HEAD
  hexpect 'a changed declaration reaches the legs reading every declaration' 0 "$reader" tools/test-c.sh
  herr 'and says whose' "affected: @declarations of tools/test-c.sh: read by 1 harness(es): tools/test-b.sh (legs '^2:': its affected-reads line 2)"
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "$mark data/x.txt"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --since HEAD
  hexpect 'so does an added one' 0 "$reader" tools/test-c.sh
  sed 5d "$TMP/test-c.sh.orig" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --since HEAD
  hexpect 'and a removed one' 0 "$reader" tools/test-c.sh
  { head -n 2 "$TMP/test-c.sh.orig"; printf '%s\n' "$mark *"; tail -n +3 "$TMP/test-c.sh.orig"; } >"$hrepo/tools/test-c.sh"
  haffected --harnesses --since HEAD
  if [ "$rc" = 0 ] && ! grep '^affected: @declarations' "$err" | grep -q 'tools/test-c.sh ('; then report 0 'a path glob is no reader of the declarations'
  else report 1 'a path glob is no reader of the declarations' "exit $rc; $(cat "$err")"; fi
  sed 5d "$TMP/test-c.sh.orig" >"$hrepo/tools/test-c.sh"
  hcontrol 'the two sides of a member are compared' \
    '! cmp -s "$tmp/declared-old" "$tmp/declared-new" || continue' 'continue' \
    --harnesses --since HEAD -- "$reader" tools/test-c.sh
  h_git commit -qam removed || exit 2
  haffected --harnesses HEAD~1..HEAD
  hexpect 'a range compares its own two sides' 0 "$reader" tools/test-c.sh
  echo ': more' >>"$hrepo/tools/test-c.sh"
  haffected --harnesses --since HEAD
  hexpect 'an edit leaving the declarations alone does not' 0 tools/test-c.sh
  hcontrol 'an unchanged header is told from a changed one' \
    '! cmp -s "$tmp/declared-old" "$tmp/declared-new" || continue' ':' \
    --harnesses --since HEAD -- tools/test-c.sh
  haffected --harnesses --files tools/test-c.sh
  hexpect 'a member named by --files has no old side, so it may have changed' 0 "$reader" tools/test-c.sh
  haffected --harnesses --files ./tools/test-c.sh
  hexpect 'and so named with a leading ./' 0 "$reader" tools/test-c.sh
  haffected --harnesses --files tools/sub.sh
  hexpect 'a script that is no member does not' 0 tools/test-a.sh
fi

if harness_leg 'changed declarations of this repository'; then
  # A copy of the shell tools and the manifest's members, asked as a shell change's pre-push asks.
  copy=$TMP/declarations
  mkdir -p "$copy" && cp -R "$root/tools" "$root/scripts" "$copy/" || exit 2
  "${BASH:-bash}" "$root/tools/test-harnesses.sh" --list >"$TMP/members" || exit 2
  while IFS= read -r h; do
    mkdir -p "$copy/$(dirname "$h")" && cp "$root/$h" "$copy/$h" || exit 2
  done <"$TMP/members"
  c_git() { git -C "$copy" -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
  # The edited member is the manifest's first, given a declaration of its own.
  subject=$(head -n 1 "$TMP/members")
  { head -n 1 "$root/$subject"; printf '%s\n' "$mark data/x.txt"; sed "1d; /^$mark /d" "$root/$subject"; } >"$TMP/subject" &&
    cat "$TMP/subject" >"$copy/$subject" || exit 2
  c_git init -q && c_git add -A && c_git commit -qm base || exit 2
  for edit in "changed|2s/x/y/" "added|2a\\
$mark data/y.txt" "removed|2d"; do
    sed "${edit#*|}" "$TMP/subject" >"$copy/$subject"
    rc=0
    (cd "$TMP" && "${BASH:-bash}" "$copy/tools/test-harnesses.sh" --affected --list --since HEAD) >"$out" 2>"$err" || rc=$?
    # Every leg that asks what this repository's declarations select. The other harnesses are
    # spelled in two parts: a whole name would reach this one by its text.
    for want in "tools/${0##*/} --only '^(isolated test addition|changed declarations of this repository)\$'" \
      "tools/test-affected-tests-repository"".sh --only '^harness legs of this repository\$'" \
      "tools/test-affected-tests-sources"".sh --only '^source-only reach\$'" \
      "tools/test-merge-build-check-scope"".sh --only '#mapping'"; do
      if [ "$rc" = 0 ] && grep -qxF -- "$want" "$out"; then report 0 "$subject: a declaration ${edit%%|*} selects $want"
      else report 1 "$subject: a declaration ${edit%%|*} selects $want" "exit $rc; [$(tr '\n' '|' <"$out")]; $(tail -n 3 "$err")"; fi
    done
  done
fi

if harness_leg 'isolated test addition'; then
  # Query each tracked test-suite stanza, including nested test directories.
  # The query does not read the stanza or the new module as data.
  compiler=arrayjit
  git -C "$root" ls-files 'test/**/dune' "$compiler/test/dune" >"$TMP/suite-dunes" || exit 2
  n=0 addition=isolated_2231
  while IFS= read -r stanza; do rask "$stanza" "${stanza%/dune}/$addition.ml"; done <"$TMP/suite-dunes"
  rask_all
  while IFS= read -r stanza; do
    suite=${stanza%/dune}
    ranswer "$stanza" "$suite/$addition.ml"
    # Independent expectations for intentional source/fixture inputs. These
    # are judgment exceptions, not a copy of the reader's computed reach;
    # a newly added suite defaults to no harnesses.
    case $suite in
      test/config) printf '%s\n' tools/test-test-run-width.sh >"$TMP/want" ;;
      arrayjit/test) printf '%s\n' tools/test-machine-verify.sh >"$TMP/want" ;;
      # A test renamed here can leave ship-pr's evidence lines naming a run that is gone, and
      # leg 132 finds a live test's second alias in this file.
      test/operations) printf '%s\n' "tools/test-merge-build-check-compile.sh --only '#evidence'" \
        "tools/test-test-run-aliases.sh --only '^132:'" >"$TMP/want" ;;
      *) : >"$TMP/want" ;;
    esac
    if [ "$rc" = 0 ] && cmp -s "$TMP/want" "$out"; then
      report 0 "an isolated addition in $suite reaches only its intentional harness inputs"
    else report 1 "an isolated addition in $suite reaches only its intentional harness inputs" "exit $rc; $(cat "$out" "$err")"; fi
    n=$((n + 1))
  done <"$TMP/suite-dunes"
  [ "$n" -gt 0 ] || report 1 'tracked test-suite stanzas were queried' 'no stanzas found'
  operations=test/operations
  # A real read still reaches its harness; a printf fixture string does not (gh-ocannl-2380).
  mkdir -p "$hrepo/$operations" || exit 2
  : >"$hrepo/$operations/dune"
  printf '%s\n' '#!/usr/bin/env bash' "cat '$operations/dune'" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$operations/dune" "$operations/$addition.ml"
  hexpect 'cat reading the stanza file still reaches its harness' 0 tools/test-c.sh
  printf '%s\n' '#!/usr/bin/env bash' "printf '$operations/dune'" >"$hrepo/tools/test-c.sh"
  haffected --harnesses --files "$operations/dune" "$operations/$addition.ml"
  hexpect 'printf printing the stanza path as fixture text does not reach its harness' 0
fi

affected_close
