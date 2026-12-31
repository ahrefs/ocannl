#!/usr/bin/env bash
# Hand-run tests for the mid-merge guard in tools/promote.sh -- the trap where
# a promotion made after `git add` is silently dropped from the merge commit
# (staging PR #487, ~90 minutes).
#
#   tools/test-promote.sh          # run every leg
#   tools/test-promote.sh --keep   # keep the temp dir for inspection
#   tools/test-promote.sh --only '^7:'   # only the legs whose names match
#
# Each leg is a function run by `harness_leg_run 'N: what it pins' leg_N`
# (scripts/harness-support.sh) on a scratch repository of its own, so any one
# passes run alone (tools/harness-legs-alone.sh checks that).
#
# It is the sibling of tools/test-test-run.sh, and is deliberately NOT wired
# into any dune alias for the same shape of reason: every leg runs `dune` on a
# throwaway project of its own, and a dune nested inside `dune runtest` is a
# poor bargain (its own lock, its own `_build`, the outer run's DUNE_* leaking
# in). What dune does check about this file is that it parses --
# test/operations/shell_scripts_parse globs tools/.
#
# It tests the WORKING-TREE copy: tools/promote.sh is copied into each scratch
# repository, so the legs exercise the text that ships. That copy is also what
# makes the legs possible at all -- promote.sh resolves its own repository as
# `dirname $0/..`, so the repository it acts on is chosen by where the script
# sits, and a copy under the scratch repo's tools/ points it there. It never
# touches this repository.
#
# The scenario every leg builds is the real one: two branches that both edit a
# generator and its `.expected` golden, merged, so the golden conflicts; the
# conflict resolved the way a hurried session resolves it (take one side, `git
# add`, run the tests); and a promotion afterwards.
#
# Legs:
#   1. the trap REPRODUCES -- a bare `dune promotion apply` in that scenario
#      commits the pre-promotion golden while the built output says otherwise.
#      This is the negative control: without it, leg 2 could pass because
#      `git commit` picks up the working tree, and the guard would be untested.
#   2. promote.sh closes it -- same scenario, and the COMMITTED blob matches
#      the built output.
#   3. a promoted golden still UNMERGED is not staged, and the warning names it
#      and the `git add` that would accept it. Staging it would be recording a
#      conflict resolution, which is the caller's call.
#   4. outside a merge the guard is a no-op: a promotion does not reach the
#      index, so `git add -p`-style staging discipline is left intact.
#   5. a golden that is NEW mid-merge (untracked, absent from the index) is
#      staged too -- `git commit -a` would not have carried it either, so it
#      is the same trap wearing a different hat.
#   6. CRLF stripping survives the guard, on the same new-file path: what
#      reaches the INDEX is LF, not merely what reaches the working tree.
#   7. a failed `dune promotion list` still promotes, exits 0, and says it
#      staged nothing rather than passing quietly.
#   8. Dune 3.20/3.21 print the promotion list on stderr: the shipping guard
#      reads it there, and a stdout-only twin loses the promotion.
#   9. promote.sh's dune runs without the caller's credentials, and a copy
#      with the scrub cut out hands dune both (gh-ocannl-1280).
#  10. backend families name every sibling and the current selection, including
#      saved replay; removing the report loses the same oracle (gh-ocannl-2073).

set -u

. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
harness_args "$@"

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/promote.sh"
[ -f "$SRC" ] || {
  echo "no $SRC" >&2
  exit 2
}
command -v dune >/dev/null 2>&1 || . "$HERE/opam-env.sh"
harness_require dune
harness_require perl git
# The caller's would send each throwaway project's builds to the caller's tree and its lock.
unset DUNE_BUILD_DIR DUNE_ROOT

# Checked, not assumed: nothing here uses `set -e`, so a `mktemp` that fails
# would leave TMP empty and `rm -rf "$TMP"` would be handed the ROOT.
harness_scratch "test-promote"


echo "testing $SRC"
printf '  digest %s\n' "$( (cksum <"$SRC") 2>/dev/null || echo '?')"
printf '  dune   %s\n' "$(dune --version 2>/dev/null || echo '?')"

# git in a scratch repo, with an identity and none of the caller's config: a
# global commit.gpgsign or a hook template would otherwise decide whether the
# legs can commit at all.
g() { git -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }

# promote.sh into REPO/tools, with whatever it SOURCES -- derived from its own `. tools/...`
# lines, so a helper it gains (the credential deny-list) reaches every leg's copy.
stage_promote() { # stage_promote REPO
  local rel
  mkdir -p "$1/tools" && cp "$SRC" "$1/tools/promote.sh" && chmod +x "$1/tools/promote.sh" || return 1
  for rel in $(sed -n 's/^\. \([A-Za-z0-9_./-]*\)$/\1/p' "$SRC"); do
    cp "$HERE/../$rel" "$1/$rel" || return 1
  done
}

# Build a repository holding a dune rule that diffs `<name>.expected` against
# the output of `cat gen.txt`, on `main`, plus two branches that each rewrite
# both files. `gen.txt` is what the test "computes"; the golden is what it is
# pinned to. Echoes the repo path.
scenario() { # scenario NAME
  local repo="$TMP/$1"
  stage_promote "$repo" || return 1
  (
    cd "$repo" || exit 1
    printf '(lang dune 3.20)\n' >dune-project
    cat >dune <<'DUNE'
(rule
 (target foo.output)
 (deps gen.txt)
 (action
  (with-stdout-to
   foo.output
   (run cat gen.txt))))

(rule
 (alias runtest)
 (action
  (diff foo.expected foo.output)))
DUNE
    # `-text` keeps git's own line-ending normalization out of the way, and it
    # is load-bearing for leg 6 rather than tidiness: with the Windows default
    # `core.autocrlf=true` and no attribute, `git add` strips the CRs itself,
    # so leg 6 would pass on a promote.sh that stripped nothing. Measured both
    # ways -- with `-text` the staged blob keeps its `\r`, without it it does
    # not. This repository's real `.gitattributes` pins goldens the opposite
    # way (`*.expected text eol=lf`), which is a belt to promote.sh's braces;
    # the leg has to remove the belt to test the braces.
    printf '* -text\n' >.gitattributes
    printf 'base\n' >gen.txt
    printf 'base\n' >foo.expected
    g init -q -b main . >/dev/null 2>&1 || exit 1
    g add -A >/dev/null 2>&1 || exit 1
    g commit -qm base >/dev/null 2>&1 || exit 1

    g checkout -q -b side-a || exit 1
    printf 'from A\n' >gen.txt
    printf 'from A\n' >foo.expected
    g commit -qam A >/dev/null 2>&1 || exit 1

    g checkout -q main || exit 1
    g checkout -q -b side-b || exit 1
    printf 'from B\n' >gen.txt
    printf 'from B\n' >foo.expected
    g commit -qam B >/dev/null 2>&1 || exit 1

    g checkout -q main || exit 1
    g merge -q side-a -m 'merge A' >/dev/null 2>&1 || exit 1
    # Conflicts in both files; leaving the merge in progress is the point.
    g merge side-b >/dev/null 2>&1
    [ -f "$(g rev-parse --git-dir)/MERGE_HEAD" ] || exit 1
  ) || return 1
  printf '%s' "$repo"
}

# The hurried resolution: take B's generator, take A's golden (i.e. leave the
# golden stale), stage both, and run the test so a promotion is pending.
resolve_and_test() { # resolve_and_test REPO
  (
    cd "$1" || exit 1
    printf 'from B\n' >gen.txt
    printf 'from A\n' >foo.expected
    g add gen.txt foo.expected >/dev/null 2>&1 || exit 1
    harness_dune_colour dune build @runtest >"$TMP/colour-build.log" 2>&1
    # A real coloured diff, followed by the same promotion-list oracle.
    LC_ALL=C grep -q "$(printf '\033')\[" "$TMP/colour-build.log" || exit 1
    # The golden diff must be PENDING; a leg that promotes nothing proves
    # nothing, and would let legs 1 and 2 agree for the wrong reason.
    [ -n "$(harness_dune_colour dune promotion list --root . 2>&1)" ] || exit 1
  )
}

blob() { # blob REPO REV:PATH -- the committed content, or empty
  (cd "$1" && g show "$2" 2>/dev/null)
}

# ---------------------------------------------------------------- leg 1
# Negative control: the trap is real in this scenario.
leg_1() {
repo="$(scenario trap)"
if [ -z "$repo" ] || ! resolve_and_test "$repo"; then
  report 1 "leg 1 setup: conflicted scenario with a pending promotion"
else
  (cd "$repo" && dune promotion apply --root . >/dev/null 2>&1 && g commit -q --no-edit) \
    >/dev/null 2>&1
  built="$(cat "$repo/_build/default/foo.output" 2>/dev/null)"
  committed="$(blob "$repo" HEAD:foo.expected)"
  worktree="$(cat "$repo/foo.expected" 2>/dev/null)"
  if [ "$committed" != "$built" ] && [ "$worktree" = "$built" ]; then
    report 0 "leg 1  bare \`dune promotion apply\` mid-merge: promotion dropped from the commit"
  else
    report 1 "leg 1  bare \`dune promotion apply\` mid-merge: promotion dropped from the commit" \
      "expected committed != built and worktree == built; got committed='$committed' built='$built' worktree='$worktree'"
  fi
fi
}
harness_leg_run '1: a bare dune promotion apply mid-merge drops the promotion from the commit' leg_1

# ---------------------------------------------------------------- leg 2
# The guard: same scenario, through promote.sh.
leg_2() {
repo="$(scenario guard)"
if [ -z "$repo" ] || ! resolve_and_test "$repo"; then
  report 1 "leg 2 setup: conflicted scenario with a pending promotion"
else
  out="$( (cd "$repo" && harness_dune_colour tools/promote.sh) 2>&1)"
  (cd "$repo" && g commit -q --no-edit) >/dev/null 2>&1
  built="$(cat "$repo/_build/default/foo.output" 2>/dev/null)"
  committed="$(blob "$repo" HEAD:foo.expected)"
  if [ "$committed" = "$built" ] && [ -n "$built" ]; then
    report 0 "leg 2  promote.sh mid-merge: the COMMITTED golden matches the built output"
  else
    report 1 "leg 2  promote.sh mid-merge: the COMMITTED golden matches the built output" \
      "committed='$committed' built='$built'; promote.sh said: $out"
  fi
  case "$out" in
    *"staged"*foo.expected*) report 0 "leg 2b promote.sh names what it staged" ;;
    *) report 1 "leg 2b promote.sh names what it staged" "said: $out" ;;
  esac
fi
}
harness_leg_run '2: promote.sh mid-merge commits the promoted golden and names it' leg_2

# ---------------------------------------------------------------- leg 3
# A promoted golden still unmerged in the index: warned about, not staged.
leg_3() {
repo="$(scenario unmerged)"
if [ -z "$repo" ]; then
  report 1 "leg 3 setup: conflicted scenario"
else
  # Resolve only the generator, so the build can run, and leave the golden
  # unmerged -- overwriting its conflict markers in the WORKING TREE without
  # `git add`, which is what a dune diff needs to produce a promotion.
  ok=1
  (
    cd "$repo" || exit 1
    printf 'from B\n' >gen.txt
    g add gen.txt >/dev/null 2>&1 || exit 1
    printf 'from A\n' >foo.expected
    harness_dune_colour dune build @runtest >"$TMP/colour-build.log" 2>&1
    [ -n "$(harness_dune_colour dune promotion list --root . 2>&1)" ] || exit 1
    [ -n "$(g ls-files --unmerged -- foo.expected)" ] || exit 1
  ) || ok=0
  if [ "$ok" = 0 ]; then
    report 1 "leg 3 setup: golden left unmerged with a pending promotion"
  else
    out="$( (cd "$repo" && harness_dune_colour tools/promote.sh) 2>&1)"
    still_unmerged=1
    [ -n "$( (cd "$repo" && g ls-files --unmerged -- foo.expected) )" ] || still_unmerged=0
    if [ "$still_unmerged" = 1 ]; then
      report 0 "leg 3  an UNMERGED promoted golden is left unstaged"
    else
      report 1 "leg 3  an UNMERGED promoted golden is left unstaged" \
        "promote.sh staged it; said: $out"
    fi
    case "$out" in
      *WARNING*UNMERGED*foo.expected*"git add --"*foo.expected*)
        report 0 "leg 3b the warning names the file and the \`git add\` to accept it"
        ;;
      *)
        report 1 "leg 3b the warning names the file and the \`git add\` to accept it" \
          "said: $out"
        ;;
    esac
  fi
fi
}
harness_leg_run '3: a promoted golden still unmerged is warned about, not staged' leg_3

# ---------------------------------------------------------------- leg 4
# Outside a merge the guard does nothing: a promotion stays out of the index.
leg_4() {
repo="$TMP/nomerge"
stage_promote "$repo"
ok=1
(
  cd "$repo" || exit 1
  printf '(lang dune 3.20)\n' >dune-project
  cat >dune <<'DUNE'
(rule
 (target foo.output)
 (deps gen.txt)
 (action
  (with-stdout-to
   foo.output
   (run cat gen.txt))))

(rule
 (alias runtest)
 (action
  (diff foo.expected foo.output)))
DUNE
  printf '* -text\n' >.gitattributes
  printf 'stale\n' >foo.expected
  printf 'fresh\n' >gen.txt
  g init -q -b main . >/dev/null 2>&1 || exit 1
  g add -A >/dev/null 2>&1 || exit 1
  g commit -qm base >/dev/null 2>&1 || exit 1
  g rev-parse -q --verify MERGE_HEAD >/dev/null 2>&1 && exit 1 # not mid-merge
  harness_dune_colour dune build @runtest >"$TMP/colour-build.log" 2>&1
  [ -n "$(harness_dune_colour dune promotion list --root . 2>&1)" ] || exit 1
) || ok=0
if [ "$ok" = 0 ]; then
  report 1 "leg 4 setup: non-merge repository with a pending promotion"
else
  out="$( (cd "$repo" && harness_dune_colour tools/promote.sh) 2>&1)"
  staged_blob="$( (cd "$repo" && g show :foo.expected) 2>/dev/null)"
  worktree="$(cat "$repo/foo.expected" 2>/dev/null)"
  if [ "$staged_blob" = "stale" ] && [ "$worktree" = "fresh" ]; then
    report 0 "leg 4  outside a merge: promotion reaches the working tree, not the index"
  else
    report 1 "leg 4  outside a merge: promotion reaches the working tree, not the index" \
      "index='$staged_blob' worktree='$worktree'; promote.sh said: $out"
  fi
  case "$out" in
    *staged* | *WARNING*)
      report 1 "leg 4b outside a merge promote.sh says nothing about staging" "said: $out"
      ;;
    *) report 0 "leg 4b outside a merge promote.sh says nothing about staging" ;;
  esac
fi
}
harness_leg_run '4: outside a merge the guard leaves the index alone' leg_4

# ---------------------------------------------------------------- legs 5, 6
# A golden created mid-merge is absent from the index, so `git commit` -- with
# or without -a -- would not carry it. It is staged too. And what lands in the
# INDEX is LF: leg 6 promotes CRLF output, which is the Windows case, and reads
# the staged blob rather than the file.
leg_5_6() {
repo="$(scenario newfile)"
if [ -z "$repo" ]; then
  report 1 "leg 5 setup: conflicted scenario"
else
  ok=1
  (
    cd "$repo" || exit 1
    printf 'from B\n' >gen.txt
    printf 'from B\n' >foo.expected
    g add gen.txt foo.expected >/dev/null 2>&1 || exit 1
    # A second golden, tracked by nothing, whose generated output carries CRs.
    printf 'crlf line\r\n' >gen2.txt
    cat >>dune <<'DUNE'

(rule
 (target bar.output)
 (deps gen2.txt)
 (action
  (with-stdout-to
   bar.output
   (run cat gen2.txt))))

(rule
 (alias runtest)
 (action
  (diff bar.expected bar.output)))
DUNE
    : >bar.expected # empty golden: untracked, so absent from the index
    g add dune gen2.txt >/dev/null 2>&1 || exit 1
    harness_dune_colour dune build @runtest >"$TMP/colour-build.log" 2>&1
    harness_dune_colour dune promotion list --root . 2>&1 | grep -q '^bar\.expected$' || exit 1
    [ -z "$(g ls-files -- bar.expected)" ] || exit 1 # genuinely untracked
  ) || ok=0
  if [ "$ok" = 0 ]; then
    report 1 "leg 5 setup: an untracked golden with a pending CRLF promotion"
  else
    out="$( (cd "$repo" && harness_dune_colour tools/promote.sh) 2>&1)"
    if [ -n "$( (cd "$repo" && g ls-files -- bar.expected) )" ]; then
      report 0 "leg 5  a golden created mid-merge is staged, not left untracked"
    else
      report 1 "leg 5  a golden created mid-merge is staged, not left untracked" \
        "still untracked; promote.sh said: $out"
    fi
    staged_bytes="$( (cd "$repo" && g show :bar.expected 2>/dev/null | od -c | tr -d '\n') )"
    case "$staged_bytes" in
      *'\r'*)
        report 1 "leg 6  the CRs are stripped before the golden reaches the index" \
          "staged blob still holds a CR: $staged_bytes"
        ;;
      '') report 1 "leg 6  the CRs are stripped before the golden reaches the index" \
        "nothing staged at all" ;;
      *) report 0 "leg 6  the CRs are stripped before the golden reaches the index" ;;
    esac
  fi
fi
}
harness_leg_run '5-6: a golden new mid-merge is staged, and LF in the index' leg_5_6

# ---------------------------------------------------------------- leg 7
# The guard learns what to stage from `dune promotion list`. If that call
# fails, `promoted` is empty for a reason that is NOT "nothing to promote", and
# staying quiet would reinstate the trap while looking like a clean run. Fault
# injection, since nothing about a repository makes `list` fail on its own: a
# `dune` earlier on PATH that refuses `promotion list` and delegates the rest,
# so `apply` still promotes and only the guard's input is lost.
leg_7() {
repo="$(scenario listfails)"
if [ -z "$repo" ] || ! resolve_and_test "$repo"; then
  report 1 "leg 7 setup: conflicted scenario with a pending promotion"
else
  mkdir -p "$repo/shim"
  cat >"$repo/shim/dune" <<SHIM
#!/usr/bin/env bash
if [ "\${1:-}" = promotion ] && [ "\${2:-}" = list ]; then
  echo "shim: refusing promotion list" >&2
  exit 1
fi
exec "$(command -v dune)" "\$@"
SHIM
  chmod +x "$repo/shim/dune"
  out="$( (cd "$repo" && PATH="$repo/shim:$PATH" harness_dune_colour tools/promote.sh) 2>&1)"
  rc=$?
  worktree="$(cat "$repo/foo.expected" 2>/dev/null)"
  built="$(cat "$repo/_build/default/foo.output" 2>/dev/null)"
  # The promotion must still have happened -- a guard that cannot read its
  # input must not take the promotion down with it.
  if [ "$worktree" = "$built" ] && [ -n "$built" ] && [ "$rc" -eq 0 ]; then
    report 0 "leg 7  a failed \`promotion list\` still promotes, and exits 0"
  else
    report 1 "leg 7  a failed \`promotion list\` still promotes, and exits 0" \
      "rc=$rc worktree='$worktree' built='$built'; said: $out"
  fi
  case "$out" in
    *WARNING*"staged NOTHING"*)
      report 0 "leg 7b it says it staged nothing, rather than passing quietly"
      ;;
    *)
      report 1 "leg 7b it says it staged nothing, rather than passing quietly" \
        "said: $out"
      ;;
  esac
fi
}
harness_leg_run '7: a failed promotion list still promotes, and says it staged nothing' leg_7

# Floor stream control: real Dune builds/apply; a shim moves only the list to
# stderr, as Dune 3.20/3.21 do. The stdout-only guard must lose the promotion.
leg_8() {
for control in shipping stdout-only; do
  repo="$(scenario "floor-$control")"
  if [ -z "$repo" ] || ! resolve_and_test "$repo"; then
    report 1 "floor stream $control setup"
    continue
  fi
  mkdir -p "$repo/shim"
  cat >"$repo/shim/dune" <<SHIM
#!/usr/bin/env bash
if [ "\${1:-}" = promotion ] && [ "\${2:-}" = list ]; then
  "$(command -v dune)" "\$@" >&2
  exit \$?
fi
exec "$(command -v dune)" "\$@"
SHIM
  chmod +x "$repo/shim/dune"
  if [ "$control" = stdout-only ]; then
    # Restrict the mutation to the guard's list capture.
    perl -i -pe 's/(promoted=.*dune promotion list.*)2>&1/$1 2>\/dev\/null/' "$repo/tools/promote.sh"
  fi
  out="$( (cd "$repo" && PATH="$repo/shim:$PATH" harness_dune_colour tools/promote.sh) 2>&1)"
  (cd "$repo" && g commit -q --no-edit) >/dev/null 2>&1
  built="$(cat "$repo/_build/default/foo.output")"
  committed="$(blob "$repo" HEAD:foo.expected)"
  if { [ "$control" = shipping ] && [ "$committed" = "$built" ]; } ||
     { [ "$control" = stdout-only ] && [ "$committed" != "$built" ] && [ "$(cat "$repo/foo.expected")" = "$built" ]; }; then
    report 0 "floor stderr list: $control guard commits the expected blob"
  else report 1 "floor stderr list: $control guard commits the expected blob" "$out"; fi
done
}
harness_leg_run '8: the Dune floor'\''s stderr promotion list' leg_8

# ------------------------------------------------------- credentials (gh-ocannl-1280)
# promote.sh's dune calls run without the caller's credentials, which dune would record in
# `_build/trace.csexp`, and with its plain variables. A dune shim writes the names in its
# environment and hands over to the real dune; the run is mid-merge, so both the guard's list
# and the apply go through it. The negative control is the same scenario through a copy with
# the scrub cut out, which must hand dune both credentials.
credential_leg() { # NAME SCRIPT -> the names the shim saw, one per line, in $TMP/NAME.names
  local repo
  repo="$(scenario "$1")" && resolve_and_test "$repo" || return 1
  cp "$2" "$repo/tools/promote.sh" || return 1
  mkdir -p "$repo/cred-shim" || return 1
  cat >"$repo/cred-shim/dune" <<SHIM
#!/usr/bin/env bash
env | sed -n 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' >>"$TMP/$1.names"
exec "$(command -v dune)" "\$@"
SHIM
  chmod +x "$repo/cred-shim/dune" || return 1
  (cd "$repo" && GH_TOKEN=fixture-not-a-token FOO_API_KEY=fixture-not-a-key PROMOTE_PLAIN=kept \
    PATH="$repo/cred-shim:$PATH" harness_dune_colour tools/promote.sh) >"$TMP/$1.out" 2>&1 || return 1
  [ -s "$TMP/$1.names" ]
}
names_have() { grep -qx "$1" "$2"; }
leg_9() {
cred_cut="$TMP/promote-no-scrub.sh"
awk '/^eval "\$\(credential_env_scrub_text\)" \|\| die / { next } { print }' "$SRC" >"$cred_cut"
if cmp -s "$SRC" "$cred_cut"; then
  report 1 "credentials: promote.sh's dune runs without GH_TOKEN and FOO_API_KEY" \
    "the scrub could not be cut out of $SRC for the negative control"
elif ! credential_leg cred-ship "$SRC"; then
  report 1 "credentials: promote.sh's dune runs without GH_TOKEN and FOO_API_KEY" "setup or run failed; see $TMP/cred-ship.out"
elif names_have GH_TOKEN "$TMP/cred-ship.names" || names_have FOO_API_KEY "$TMP/cred-ship.names" ||
  ! names_have PROMOTE_PLAIN "$TMP/cred-ship.names"; then
  report 1 "credentials: promote.sh's dune runs without GH_TOKEN and FOO_API_KEY" "names: $(tr '\n' ' ' <"$TMP/cred-ship.names")"
else
  report 0 "credentials: promote.sh's dune runs without GH_TOKEN and FOO_API_KEY"
  if credential_leg cred-cut "$cred_cut" && names_have GH_TOKEN "$TMP/cred-cut.names" &&
    names_have FOO_API_KEY "$TMP/cred-cut.names"; then
    report 0 "negative control: without the scrub, promote.sh's dune sees both credentials"
  else
    report 1 "negative control: without the scrub, promote.sh's dune sees both credentials" "see $TMP/cred-cut.out"
  fi
fi
}
harness_leg_run '9: promote.sh'\''s dune runs without the caller'\''s credentials' leg_9

# A real backend selector, an arbitrary future backend and an unrelated golden.
# Both pending siblings are built; selecting one must not call the other touched.
backend_family_case() { # NAME MODE CONTROL
  local repo="$TMP/$1" mode=$2 control=$3 out rc backend n
  stage_promote "$repo" || return 1
  if [ "$control" = cut ]; then
    perl -0777 -i -pe 's/# Backend family report .*?(?=# Strip trailing CRs)//s' "$repo/tools/promote.sh"
    cmp -s "$SRC" "$repo/tools/promote.sh" && return 1
  fi
  (
    cd "$repo" || exit 1
    mkdir -p test/config test/logs
    printf '(lang dune 3.20)\n' >dune-project
    printf cc >test/config/ocannl_backend.txt
    printf c >test/config/extension.txt
    cat >test/logs/dune <<'DUNE'
(rule (target actual) (action (with-stdout-to actual (echo fresh))))
(rule (alias probe)
 (action (diff "demo-%{read:../config/ocannl_backend.txt}-0.log.expected" actual)))
(rule (alias probe) (action (diff demo-metal-0.log.expected actual)))
(rule (alias probe) (action (diff other-cc.expected actual)))
(rule (alias probe)
 (action (diff "kernel.%{read:../config/extension.txt}.expected" actual)))
; (diff "other-%{read:../config/ocannl_backend.txt}.expected" actual)
DUNE
    for backend in cc metal future_backend; do
      printf stale >"test/logs/demo-$backend-0.log.expected"
    done
    for backend in c cu future_extension; do
      printf stale >"test/logs/kernel.$backend.expected"
    done
    printf unrelated >test/logs/other-cc.expected
    printf unrelated >test/logs/other-metal.expected
    g init -q -b main . && g add -A && g commit -qm base || exit 1
    harness_dune_colour dune build @test/logs/probe >"$TMP/$1.build" 2>&1
    [ $? -ne 0 ] || exit 1
    # An earlier edit is NOT part of this promotion.
    printf earlier-edit >test/logs/demo-future_backend-0.log.expected
    if [ "$mode" = saved ]; then
      mkdir -p saved/promotion-files
      pwd -P >saved/wt
      printf 1 >saved/exit
      n=0
      for backend in demo-cc-0.log.expected demo-metal-0.log.expected kernel.c.expected; do
        n=$((n + 1))
        printf 'test/logs/%s\n' "$backend" >>saved/promotion-files/paths
        printf stale >"saved/promotion-files/$n.original"
        printf fresh >"saved/promotion-files/$n.corrected"
      done
      tools/promote.sh --from-run saved test/logs/demo-cc-0.log.expected test/logs/kernel.c.expected
    elif [ "$mode" = all ]; then
      harness_dune_colour tools/promote.sh
    else
      harness_dune_colour tools/promote.sh test/logs/demo-cc-0.log.expected test/logs/kernel.c.expected
    fi
  ) >"$TMP/$1.out" 2>&1
  rc=$?
  [ "$rc" = 0 ] || return 1
  out=$(cat "$TMP/$1.out")
  printf '%s\n' "$out" | grep -Fx '  promoted: test/logs/demo-cc-0.log.expected' >/dev/null || return 1
  if [ "$mode" = all ]; then
    printf '%s\n' "$out" | grep -Fx '  promoted: test/logs/demo-metal-0.log.expected' >/dev/null || return 1
  else
    printf '%s\n' "$out" | grep -Fx '  NOT promoted: test/logs/demo-metal-0.log.expected' >/dev/null || return 1
    [ "$(cat "$repo/test/logs/demo-metal-0.log.expected")" = stale ] || return 1
  fi
  printf '%s\n' "$out" | grep -Fx '  NOT promoted: test/logs/demo-future_backend-0.log.expected' >/dev/null || return 1
  printf '%s\n' "$out" | grep -Fx '  promoted: test/logs/kernel.c.expected' >/dev/null || return 1
  printf '%s\n' "$out" | grep -Fx '  NOT promoted: test/logs/kernel.cu.expected' >/dev/null || return 1
  printf '%s\n' "$out" | grep -Fx '  NOT promoted: test/logs/kernel.future_extension.expected' >/dev/null || return 1
  case "$out" in *'golden families: test/logs/other-'* | *'promoted: test/logs/other-'*) return 1 ;; esac
  if [ "$mode" = all ]; then
    [ "$(cat "$repo/test/logs/other-cc.expected")" = fresh ] || return 1
  fi
  [ "$(cat "$repo/test/logs/demo-cc-0.log.expected")" = fresh ] || return 1
  [ "$(cd "$repo" && g show :test/logs/demo-cc-0.log.expected)" = stale ] || return 1
}
leg_10() {
  local mode
  for mode in selected all saved; do
    if backend_family_case "family-$mode" "$mode" shipping; then
      report 0 "backend family: $mode names every sibling and this invocation's selection"
    else
      report 1 "backend family: $mode names every sibling and this invocation's selection" "see $TMP/family-$mode.out"
    fi
  done
  if backend_family_case family-cut selected cut; then
    report 1 "negative control: removing the family report loses the sibling oracle"
  elif [ "$(cat "$TMP/family-cut/test/logs/demo-cc-0.log.expected")" = fresh ]; then
    report 0 "negative control: removing the family report loses the sibling oracle"
  else
    report 1 "negative control: removing the family report loses the sibling oracle" "promotion did not run; see $TMP/family-cut.out"
  fi
}
harness_leg_run '10: per-backend golden families at promotion time, with a cut-report control' leg_10

leg_11() {
  local syntax out repo="$TMP/reader"
  stage_promote "$repo" || { harness_abandon "cannot stage reader fixture"; return; }
  printf stale >"$repo/probe.c.expected"
  printf stale >"$repo/probe.cu.expected"
  for syntax in '#; (rule)' '#| comment |#' '(include extra)' '(dynamic_include extra)' '(rule'; do
    printf '%s\n' "$syntax" >"$repo/dune"
    out=$(cd "$repo" && . tools/dune-golden-families.sh && printf 'probe.c.expected\n' | golden_family_report . applied)
    case "$out" in
      *'family report unavailable for .'*) report 0 "reader refuses unsupported form: $syntax" ;;
      *) report 1 "reader refuses unsupported form: $syntax" "$out" ;;
    esac
  done
}
harness_leg_run '11: family report names unsupported Dune syntax as unavailable' leg_11

finish
