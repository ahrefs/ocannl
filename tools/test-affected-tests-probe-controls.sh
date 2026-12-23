#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: the probe's negative controls and
# fallback, sibling goldens and literal dependencies.
# Usage: tools/test-affected-tests-probe-controls.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.
#
# The link_deps control matches one literal loop prefix through its reach
# assignment. The diagnostic call and the rest of the loop body may vary.

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
probe_fixture

# A variant with a golden of its own (`runtest-sib-alt`, `runtest-sib-low`) has
# its test's stanza as an owner, so whatever reaches the test lists it too, in
# the same tier: the list `tools/test-run.sh run` names siblings for when a hand-
# written batch leaves them out. A base golden alone reaches only its own alias.
if harness_leg 'sibling goldens'; then
  probe_restore
  mkdir -p "$repo/p8" || exit 2
  cat >"$repo/p8/dune" <<'DUNE'
(library (name sl) (modules sl))
(test (name sib) (modules sib) (libraries sl))
(rule (target sib-alt.actual) (action (with-stdout-to %{target} (run %{exe:sib.exe} alt))))
(rule (alias runtest-sib-alt) (action (diff sib-alt.expected sib-alt.actual)))
(rule (target sib-low.ll.actual) (action (with-stdout-to %{target} (run %{exe:sib.exe} low))))
(rule (alias runtest-sib-low) (action (diff sib-low.ll.expected sib-low.ll.actual)))
DUNE
  printf 'let f () = ()\n' >"$repo/p8/sl.ml"
  printf 'let () = Sl.f ()\n' >"$repo/p8/sib.ml"
  : >"$repo/p8/sib.expected"
  : >"$repo/p8/sib-alt.expected"
  : >"$repo/p8/sib-low.ll.expected"
  git_q add -A p8 && git_q commit -qm sibling-fixture || exit 2
  sib_all='@p8/runtest-sib @p8/runtest-sib-alt @p8/runtest-sib-low'
  for f in p8/sib.ml p8/sl.ml; do
    affected --files "$f"
    # shellcheck disable=SC2086
    expect "a change to $f lists the test with its sibling goldens" 0 $sib_all
    affected --referenced-only --files "$f"
    # shellcheck disable=SC2086
    expect "... and so does --referenced-only" 0 $sib_all
  done
  OCANNL_TOOL_AFFECTED_PROBE=0 affected --files p8/sl.ml
  # shellcheck disable=SC2086
  expect '... and so does the reach without the probe' 0 $sib_all
  affected --files p8/sib.expected
  # shellcheck disable=SC2086
  expect 'a base golden alone reaches its own alias, not the siblings, whose rules do not read it' 0 @p8/runtest-sib $probe_blind
  # Two routes reach a variant: the name it shares with the stanza, and the
  # executable its `.actual` rule runs. Cut for a variant, the siblings fall away.
  siblings_label='negative control: the name and the executable are what list a sibling'
  if run_affected_mutant "$siblings_label" \
      'grep { $st[$_]{units}{$unit} } @in }, own' 'grep { !@variant && $st[$_]{units}{$unit} } @in }, own' \
      --edit 'map { %{$runs{$_} // {}} } @{$a->{own}});' '$a->{alias} =~ /-sib-/ ? () : map { %{$runs{$_} // {}} } @{$a->{own}});' \
      --files p8/sl.ml; then
    if [ "$rc" = 0 ] && ! grep -qx @p8/runtest-sib-alt "$out" && ! grep -qx @p8/runtest-sib-low "$out"; then
      report_mutant 0 "$siblings_label"
    else report_mutant 1 "$siblings_label" "exit $rc; $(cat "$out")"; fi
  fi
  git_q reset -q --hard HEAD~1 && rm -rf "${repo:?}/p8" || exit 2
fi
# Literal dependencies (gh-ocannl-2304, gh-ocannl-2379): one stanza both names the script and
# makes dune read it. A glob or source tree can also reach the script without naming it.
if harness_leg 'literal dependencies'; then
  probe_restore
  mkdir -p "$repo/p9/tree" "$repo/p9/alias-tree" "$repo/p9/wild" || exit 2
  cat >"$repo/p9/dune" <<'DUNE'
(rule
 (alias runtest-named)
 (deps lit.sh (:drv drv.sh) (:grp (file grp.sh)) (file filed.sh) (source_tree tree) (glob_files glob*.sh))
 (action (run %{dep:act.sh})))
(rule (alias runtest-tree) (deps (source_tree tree)) (action (progn)))
(rule (alias runtest-globbed) (deps (glob_files glob*.sh)) (action (progn)))
(rule (alias runtest-split) (enabled_if false) (deps tree/t.sh) (action (progn)))
(rule (alias runtest-split) (deps (source_tree tree)) (action (progn)))
(alias (name runtest-plain) (deps plain.sh))
(alias (name runtest-via-plain) (deps (alias runtest-plain)))
(alias (name runtest-alias-tree) (enabled_if false) (deps alias-tree/t.sh))
(alias (name runtest-alias-tree) (deps (source_tree alias-tree)))
DUNE
  cat >"$repo/p9/wild/dune" <<'DUNE'
(alias (name runtest-parent) (deps ../from-parent.sh))
(alias (name runtest-globbing) (deps (glob_files *)))
DUNE
  for f in lit drv grp filed act tree/t globa plain alias-tree/t from-parent; do printf '#!/bin/sh\n' >"$repo/p9/$f.sh"; done
  git_q add -A p9 && git_q commit -qm literal-fixture || exit 2
  affected --files p9/lit.sh p9/drv.sh p9/grp.sh p9/filed.sh p9/act.sh p9/tree/t.sh p9/globa.sh
  for f in act drv filed grp lit; do
    printf 'affected: p9/%s.sh: named as a dependency by the rule of @p9/runtest-named\n' "$f"
  done >"$TMP/want-named"
  grep '^affected: p9/.*: named as a dependency by the rule of ' "$err" | LC_ALL=C sort >"$TMP/got-named"
  # Each of the reached aliases is listed, so what keeps a line away is the rule, not the reach.
  if [ "$rc" = 0 ] && grep -qx '@p9/runtest-tree' "$out" && grep -qx '@p9/runtest-globbed' "$out" &&
     grep -qx '@p9/runtest-split' "$out" &&
     cmp -s "$TMP/want-named" "$TMP/got-named"; then
    report 0 'a deps atom, a named group, a (file) and a %{dep:} name a script; a glob, a source tree and a disabled rule do not'
  else report 1 'a deps atom, a named group, a (file) and a %{dep:} name a script; a glob, a source tree and a disabled rule do not' \
    "exit $rc; got: $(cat "$TMP/got-named"); stdout: $(cat "$out")"; fi
  affected --files p9/plain.sh
  if [ "$rc" = 0 ] && grep -qxF '@p9/runtest-plain' "$out" && grep -qxF '@p9/runtest-via-plain' "$out" &&
     [ "$(grep -F 'named as a dependency by the rule of ' "$err")" = \
       'affected: p9/plain.sh: named as a dependency by the rule of @p9/runtest-plain' ]; then
    report 0 'an alias stanza naming the changed script covers it, including it through another alias gives no credit to that alias'
  else report 1 'an alias stanza naming the changed script covers it, including it through another alias gives no credit to that alias' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  affected --files p9/alias-tree/t.sh
  if [ "$rc" = 0 ] && grep -qxF '@p9/runtest-alias-tree' "$out" &&
     ! grep -qF 'named as a dependency by the rule of ' "$err"; then
    report 0 'a source tree still reaches the alias but gives no script coverage, even with a disabled stanza naming it'
  else report 1 'a source tree still reaches the alias but gives no script coverage, even with a disabled stanza naming it' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  affected --files p9/from-parent.sh
  if [ "$rc" = 0 ] && [ "$(grep '^@p9/wild/' "$out")" = '@p9/wild/runtest-parent' ] &&
     grep -qxF 'affected: p9/from-parent.sh: named as a dependency by the rule of @p9/wild/runtest-parent' "$err"; then
    report 0 'a neighboring wildcard cannot select an alias through the private probe target'
  else report 1 'a neighboring wildcard cannot select an alias through the private probe target' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  # Dune's reading alone names the source tree's script too: the stanza is what tells them apart.
  literal_label='negative control: without the converter'"'"'s names, dune reads a source tree'"'"'s script as named'
  if run_affected_mutant "$literal_label" \
      'grep { $names_of{$_} && $names_of{$_}{$p} && $reads{$_}' 'grep { $reads{$_}' --files p9/tree/t.sh; then
    if [ "$rc" = 0 ] && grep -qx 'affected: p9/tree/t.sh: named as a dependency by the rule of @p9/runtest-tree' "$err"; then
      report_mutant 0 "$literal_label"
    else report_mutant 1 "$literal_label" "exit $rc; $(cat "$err")"; fi
  fi
  owner_label='negative control: dropping the owner guard also credits the alias that includes the declaring alias'
  if run_affected_mutant "$owner_label" 'next unless $alias eq $a->{name};' '' --files p9/plain.sh; then
    if ! alias_reader_completed; then
      report_mutant 2 "$owner_label" "exit $rc; $(cat "$err")"
    elif [ "$rc" = 0 ] && grep -qxF 'affected: p9/plain.sh: named as a dependency by the rule of @p9/runtest-plain' "$err" &&
       grep -qxF 'affected: p9/plain.sh: named as a dependency by the rule of @p9/runtest-via-plain' "$err"; then
      report_mutant 0 "$owner_label"
    else report_mutant 1 "$owner_label" "exit $rc; $(cat "$err")"; fi
  fi
  mkdir -p "$repo/p9/repeated" "$repo/p9/inc-first" "$repo/p9/inc-second" || exit 2
  cat >>"$repo/p9/dune" <<'DUNE'
(subdir repeated (alias (name runtest-pair) (deps first.sh)))
(subdir repeated (alias (name runtest-pair) (deps second.sh)))
(subdir repeated (rule (alias runtest-rule-pair) (deps rule-first.sh) (action (progn))))
(subdir repeated (rule (alias runtest-rule-pair) (deps rule-second.sh) (action (progn))))
DUNE
  printf '; The two subdir stanzas contribute to this directory.\n' >"$repo/p9/repeated/dune"
  for f in first second rule-first rule-second; do printf '#!/bin/sh\n' >"$repo/p9/repeated/$f.sh"; done
  : >"$repo/p9/repeated/rule-unused.txt"
  printf '(alias (name runtest-include) (deps shared.sh))\n' >"$repo/p9/shared.inc"
  for d in inc-first inc-second; do
    printf '(include ../shared.inc)\n' >"$repo/p9/$d/dune"
    printf '#!/bin/sh\n' >"$repo/p9/$d/shared.sh"
  done
  git_q add -A p9 && git_q commit -qm repeated-subdir-fixture || exit 2
  affected --files p9/repeated/first.sh p9/repeated/second.sh
  if [ "$rc" = 0 ] && grep -qxF '@p9/repeated/runtest-pair' "$out" &&
     grep -qxF 'affected: p9/repeated/first.sh: named as a dependency by the rule of @p9/repeated/runtest-pair' "$err" &&
     grep -qxF 'affected: p9/repeated/second.sh: named as a dependency by the rule of @p9/repeated/runtest-pair' "$err"; then
    report 0 'both subdir blocks can give the same alias its own literal dependencies'
  else report 1 'both subdir blocks can give the same alias its own literal dependencies' \
    "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  for f in rule-first rule-second; do
    affected --files "p9/repeated/$f.sh"
    # shellcheck disable=SC2086
    expect "subdir targetless rule reading $f.sh reaches only its alias and blind aliases" 0 \
      @p9/repeated/runtest-rule-pair $probe_blind
    if grep -qxF "affected: p9/repeated/$f.sh: named as a dependency by the rule of @p9/repeated/runtest-rule-pair" "$err" &&
       ! grep -qE '^affected: (the probe failed|dune could not print a rule in the probe)' "$err"; then
      report 0 "subdir targetless rule credits $f.sh without probe collision"
    else report 1 "subdir targetless rule credits $f.sh without probe collision" \
      "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  done
  affected --files p9/repeated/rule-unused.txt
  # shellcheck disable=SC2086
  expect 'an unread file beside repeated subdir targetless rules lists only the blind aliases' 0 $probe_blind
  subdir_rule_label='negative control: sharing the occurrence counter across subdir blocks keeps targetless rule twins unique'
  if run_affected_mutant "$subdir_rule_label" \
      '$occ //= {};
  my @out;' \
      '$occ //= {};
  my (@out, %rule_occ);' \
      --edit \
      'my $twin = "__affected_probe_" . substr(md5_hex(join("\0", $file, $key, ++$occ->{$key})), 0, 12);
      push @out, ["rule", map {' \
      'my $twin = "__affected_probe_" . substr(md5_hex(join("\0", $file, $key, ++$rule_occ{$key})), 0, 12);
      push @out, ["rule", map {' \
      --files p9/repeated/rule-first.sh p9/repeated/rule-second.sh; then
    if ! alias_reader_completed; then
      report_mutant 2 "$subdir_rule_label" "exit $rc; $(cat "$err")"
    elif [ "$rc" = 0 ] && grep -qF 'affected: the probe failed' "$err" &&
       ! grep -qF 'named as a dependency by the rule of @p9/repeated/runtest-rule-pair' "$err"; then
      report_mutant 0 "$subdir_rule_label"
    else report_mutant 1 "$subdir_rule_label" "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  fi
  affected --files p9/inc-first/shared.sh p9/inc-second/shared.sh
  for d in inc-first inc-second; do
    if [ "$rc" = 0 ] && grep -qxF "@p9/$d/runtest-include" "$out" &&
       grep -qxF "affected: p9/$d/shared.sh: named as a dependency by the rule of @p9/$d/runtest-include" "$err"; then
      report 0 "a shared include gives credit in $d"
    else report 1 "a shared include gives credit in $d" "exit $rc; stdout: $(cat "$out"); stderr: $(cat "$err")"; fi
  done
  git_q reset -q --hard HEAD~2 && rm -rf "${repo:?}/p9" || exit 2
fi
# Probes that do not answer: an input the copy lacks (an ignored directory),
# and a dune file including one. Each reads the change without the probe.
probe_p6() { # DUNE-TEXT [FRAGMENT-TEXT]
  mkdir -p "$repo/p6/gen" && printf 'gen/\n' >"$repo/p6/.gitignore" && printf '%s\n' "$1" >"$repo/p6/dune" &&
    : >"$repo/p6/gen/dep.txt" && : >"$repo/p6/p6.txt" || return 1
  [ -z "${2:-}" ] || printf '%s\n' "$2" >"$repo/p6/gen/x.inc"
}
if harness_leg 'probe fallback'; then
  probe_p6 '(rule (alias runtest-ign) (deps gen/dep.txt) (action (progn)))' || exit 2
  # dune prints what a rule reads whether or not the file is there: the copy
  # lacks the ignored input, and the probe still reads it right.
  affected --files p6/p6.txt
  # shellcheck disable=SC2086
  expect 'a rule whose input the probe copy lacks reads only that input (here: not p6.txt)' 0 $probe_blind
  affected --files p6/gen/dep.txt
  # shellcheck disable=SC2086
  expect 'a rule whose input the probe copy lacks is listed for that input' 0 @p6/runtest-ign $probe_blind
  probe_restore
  probe_p6 '(include gen/x.inc)
(rule (alias runtest-p6) (action (progn)))' '(rule (alias runtest-inc6) (action (progn)))' || exit 2
  affected --files p6/p6.txt
  if [ "$rc" = 0 ] && grep -q 'the probe failed' "$err" && grep -qx @p6/runtest-p6 "$out"; then
    report 0 'a probe dune does not load reads the change without the probe'
  else report 1 'a probe dune does not load reads the change without the probe' "exit $rc; $(cat "$out" "$err")"; fi
  probe_restore
  # A probe that loads but whose rules dune will not print (a shim refusing
  # `dune rules` inside it): the whole reading again without the probe, so the
  # list is the one without it.
  mkdir -p "$TMP/shim4" || exit 2
  cat >"$TMP/shim4/dune" <<SHIM
#!/usr/bin/env bash
case "\${1:-}:\$PWD" in rules:*/probe) echo 'Error: refused by the harness shim' >&2; exit 1 ;; esac
exec "$REAL_DUNE" "\$@"
SHIM
  chmod +x "$TMP/shim4/dune" || exit 2
  rc=0
  (cd "$TMP" && PATH="$TMP/shim4:$PATH" "$repo/tools/affected-tests.sh" --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  if grep -q 'reading again without it' "$err"; then
    # shellcheck disable=SC2086
    expect 'a probe whose rules dune will not print reads the change again without it' 0 $reached_by_core
  else report 1 'a probe whose rules dune will not print reads the change again without it' "exit $rc; $(cat "$err")"; fi
fi
if harness_leg 'probe controls'; then
  # Without twins every alias action is read blind, so what lists runtest-chdir
  # for chd.txt is no longer dune's answer: runtest-tchdir, whose action reads
  # only tch.txt, is listed beside it. (The rest of that list is every alias
  # action of the fixture, too wide to name here.) The probe itself must
  # still have answered: its fallback reads every alias action blind too.
  twin_label='negative control: a twin is what makes an alias action dune'"'"'s answer'
  affected --files p1/chd.txt
  # shellcheck disable=SC2086
  expect "$twin_label (the shipping list)" 0 @p1/runtest-chdir $probe_blind
  if run_affected_mutant "$twin_label" 'my @act = grep { named($_, "action") } @fl;' 'my @act;' \
      --files p1/chd.txt; then
    if [ "$rc" = 0 ] && grep -qx @p1/runtest-chdir "$out" && grep -qx @p1/runtest-tchdir "$out" &&
       ! grep -qE '^affected: (the probe failed|dune could not print a rule in the probe)' "$err"; then report_mutant 0 "$twin_label"
    else report_mutant 1 "$twin_label" "exit $rc; got [$(tr '\n' ' ' <"$out")]; stderr: $(tr '\n' '|' <"$err")"; fi
  fi
  # Both (:include) rules of the fixture stop being blind, and inc.txt, which
  # dune does not print among their dependencies, then reaches neither.
  # shellcheck disable=SC2086
  reach_control 'an (:include) is what leaves its alias blind' \
    'if ($canon =~ /(?:^|[\s(])(:include|dynamic-run)[\s)]/) {' 'if (0) {' \
    --files p1/inc.txt -- $probe_blind -- @p2/runtest-p2blind
  # The rule needing the helper loses it; the (alias) stanza needing it has no
  # target of its own and stays listed for its directory.
  # shellcheck disable=SC2086
  reach_control 'a helper alias'"'"'s own entry is what lists the per-test alias needing it' \
    'push @al, $h;' '' \
    --files p1/hl.txt -- @p1/runtest-viahelper @p1/runtest-viastanza $probe_blind -- @p1/runtest-viastanza $probe_blind
  # An (alias) stanza depending on a file outside its directory: only the query
  # finds that dependency (one inside it is listed for its directory anyway).
  printf '(alias (name runtest-viacfg) (deps %%{workspace_root}/cfg/st.txt))\n' >>"$repo/p1/dune"
  : >"$repo/cfg/st.txt"
  git_q add -A p1 cfg && git_q commit -qm viacfg || exit 2
  # shellcheck disable=SC2086
  reach_control 'asking dune for an (alias) stanza'"'"'s dependencies is what lists it' \
    'source_query($_) for @al;' '' \
    --files cfg/st.txt -- @p1/runtest-viacfg $probe_blind -- $probe_blind
  git_q reset -q --hard HEAD~1 || exit 2
  # The controls below query HEAD, so each one's edit is the whole change the
  # two readers see (the fixture ignores the scratch mutant), and each names
  # both lists.
  printf '(test (name pc) (modules pc))\n' >>"$repo/p3/dune"
  printf 'let () = ()\n' >"$repo/p3/pc.ml"
  # shellcheck disable=SC2086
  reach_control 'comparing the dune file across revisions is what scopes a new test stanza (the base reach)' \
    'else scoped+=("$f"); fi' 'fi' \
    HEAD -- @p3/runtest-pc $p3_scan -- $p3_all @p3/runtest-pc $p3_scan
  probe_restore
  probe_edit 's/\(echo a\)\)\)/(echo b)))/' &&
    # shellcheck disable=SC2086
    reach_control 'comparing rules across the probes is what finds an action-only edit' \
      'my @delta = grep {' 'my @delta = (); 0 && grep {' \
      HEAD -- @p3/runtest-act3 $p3_scan -- $p3_scan
  probe_restore
  # A field only the test's own alias action reads: no rule of a target moves,
  # in either compiler mode, so the stanza named in the changed form is the only
  # route to its alias. A `(flags)` edit, as the 'probe dune edits' leg makes,
  # changes pa.exe's link rule and reaches it a second way.
  probe_edit 's/\(test \(name pa\) \(modules pa\)\)/(test (name pa) (modules pa) (locks p3-lock))/' &&
    # shellcheck disable=SC2086
    reach_control 'a changed stanza named as dune lists it is what reaches an edit no compared rule shows' \
      'if (@ix) { $whole{$_} = 1 for @ix; next }' 'if (@ix) { next }' \
      HEAD -- @p3/runtest-pa $p3_scan -- $p3_scan
  probe_restore
  probe_edit 's/\z/(env (_ (env-vars (P3 x))))\n/' &&
    # shellcheck disable=SC2086
    reach_control 'a changed form outside the allowlist is what keeps the whole directory' \
      'push @why, $h eq "alias" ? "a changed (alias) with an action" : "a changed ($h) stanza";' '' \
      HEAD -- $p3_all $p3_scan -- $p3_scan
  probe_restore
  probe_edit 's/\(deps h4\.txt\)/(deps h4b.txt)/' &&
    # The rule needing the helper is reached through the helper's own entry; the
    # (alias) stanza needing it also by mentioning it, which this cut keeps.
    # shellcheck disable=SC2086
    reach_control 'a changed helper (alias) stanza'"'"'s own entry is what lists the rule needing it' \
      '$direct_here{in_dir($d, $x)} = "its (alias) stanza changed";' '' \
      HEAD -- @p3/runtest-needh4 @p3/runtest-viah4 $p3_scan -- @p3/runtest-viah4 $p3_scan
  probe_restore
  probe_edit 's/\(echo h\)/(echo g)/' &&
    # shellcheck disable=SC2086
    reach_control 'a changed twin of a helper alias is what lists the alias needing it' \
      '$direct_here{in_dir($td, $_)} = "a rule of it changed" for @{$twin_of{$t} // []};' '' \
      HEAD -- @p3/runtest-needh3 $p3_scan -- $p3_scan
  probe_restore
  probe_edit 's/\(rule \(alias runtest-two\) \(targets two2\.txt\)/(rule (alias runtest-dirt3) (targets two2.txt)/' &&
    # shellcheck disable=SC2086
    reach_control 'the aliases a changed form attaches to are what list a moved target rule'"'"'s aliases' \
      '$direct_here{$x} //= "the stanzas attached to it changed"' 'my $unused = 1' \
      HEAD -- @p3/runtest-dirt3 @p3/runtest-two $p3_scan -- $p3_scan
  probe_restore
  # A removed target rule attached to no alias, owned only by its name: removing
  # runtest-two's own two2.txt rule, as the 'probe dune edits' leg does, also
  # changes what its alias attaches, which lists the alias a second way.
  printf '(rule (target pa.log) (action (with-stdout-to %%{target} (echo l))))\n' >>"$repo/p3/dune"
  git_q commit -qam pa-log || exit 2
  probe_edit 's/\(rule \(target pa\.log\)[^\n]*\n//' &&
    # shellcheck disable=SC2086
    reach_control 'the old side'"'"'s owners are what list the alias of a removed target' \
      '$direct_here{in_dir($td, $a->{alias})} = "a target it may have owned is gone";' '' \
      HEAD -- @p3/runtest-pa $p3_scan -- $p3_scan
  git_q reset -q --hard HEAD~1 || exit 2
  probe_restore
  perl -0pi -e 's/\(action \(progn\)\)\)/(action (echo i)))/' "$repo/p5/dune"
  # Its blind alias stays listed; the rest of the directory is what the verdict adds.
  # shellcheck disable=SC2086
  reach_control 'the converter'"'"'s verdict is what keeps a changed undescribed rule'"'"'s directory whole' \
    'unless ($r->{vouched}) { push @why, "a changed ($h) the probe does not describe"; next }' '' \
    HEAD -- @p5/runtest-inc5 @p5/runtest-p5ok -- @p5/runtest-inc5
  probe_restore
  probe_p6 '(include gen/x.inc)
(rule (alias runtest-p6) (action (progn)))' '(rule (alias runtest-inc6) (action (progn)))' || exit 2
  # The shipping reader exits 0 here (the 'probe fallback' leg); without the
  # alias comparison it accepts the probe, and its listing stops the run.
  probe_compare_label='negative control: comparing the probe'"'"'s aliases with the worktree'"'"'s is what keeps a probe dune does not load from stopping the run'
  if run_affected_mutant "$probe_compare_label" 'cmp -s "$tmp/worktree-aliases" "$tmp/probe-aliases"' 'true' --files p6/p6.txt; then
    if [ "$rc" = 2 ] && grep -qF 'p6/dune' "$err" &&
      grep -qE 'unexpected line from dune show aliases:|dune show aliases failed:' "$err"; then
      report_mutant 0 "$probe_compare_label"
    else report_mutant 1 "$probe_compare_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
  probe_restore
fi

if harness_leg 'link_deps reach control'; then
  link_label='negative control: without its link rule reach assignment, the link_deps consumer disappears'
  link_loop='for (@{$stanza_rule{$t}}) {'
  link_assignment='$hit{$_} = $whole_hit{$_} = 1;'
  if probe_edit 's/\(echo m\)/(echo n)/'; then
    affected HEAD
    expect 'a rule action edit lists its direct and link_deps consumers' 0 @p3/runtest-reads3 @p3/runtest-lk "$p3_scan"
    if run_affected_mutant "$link_label" "$link_loop $link_assignment" "$link_loop" HEAD; then
      expect_mutant "$link_label" 0 @p3/runtest-reads3 "$p3_scan"
    fi
  fi
  probe_restore
fi

affected_close
