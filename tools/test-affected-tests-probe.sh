#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: the probe (gh-ocannl-1541) -- what an alias
# action reads as dune answers it, and a dune-file edit compared rule by rule.
# Usage: tools/test-affected-tests-probe.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.
# affected-reads: tools/pin-depends.pl --only '^moved pins beside a dune edit$'

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
probe_fixture

if harness_leg 'probe alias actions'; then
  for pair in cfg/ws.txt:runtest-wsroot p1/chd.txt:runtest-chdir p1/tch.txt:runtest-tchdir p1/blk.txt:runtest-block \
              'p1/#:runtest-hashsemi' p1/hs.txt:runtest-hashsemi p1/hb.txt:runtest-dirt; do
    affected --files "${pair%%:*}"
    # A non-build input reaches the blind ones as well.
    # shellcheck disable=SC2086
    expect "an alias action reading ${pair%%:*} as dune evaluates it lists @p1/${pair#*:}" 0 "@p1/${pair#*:}" $probe_blind
  done
  # A blind alias still reads what dune does print: the list it includes.
  affected --files p1/deps.sexp
  # shellcheck disable=SC2086
  expect 'an alias action reading p1/deps.sexp lists @p1/runtest-incdeps, blind or not' 0 $probe_blind
  affected --files p1/hl.txt
  # shellcheck disable=SC2086
  expect 'a helper alias between per-test aliases and their input lists them, by a rule and by an (alias) stanza' 0 \
    @p1/runtest-viahelper @p1/runtest-viastanza $probe_blind
  affected --files p1/inc.txt
  # shellcheck disable=SC2086
  expect 'what an (:include) adds, which dune rules does not print, leaves its alias blind' 0 $probe_blind
  if grep -q 'blind because a rule of p1/dune with a :include' "$err"; then report 0 'a blind alias says why on stderr'
  else report 1 'a blind alias says why on stderr' "$(cat "$err")"; fi
fi
if harness_leg 'probe library and data'; then
  affected --files lib/helper.ml
  expect 'with the probe, a library module reaches what reads or links it, and no alias whose action reads nothing' 0 \
    @t1/runtest-t_core @t1/runtest-t_mid @t1/runtest-t_mid-blind @t2/runtest-gen-v1 @t2/runtest-scan @t2/runtest-scenario_x \
    @t2/slow-gen @t5/slow-usesh
  affected --files fx.opam
  # shellcheck disable=SC2086
  expect 'a (package) dependency is read through what dune installs for it (its alias, or from 3.25 its staged files)' 0 \
    @t1/runtest-t_mid-blind @t2/runtest-needs_pkg @t2/runtest-pkg $probe_blind
  affected --files docs/other.md
  # shellcheck disable=SC2086
  expect 'with the probe, a file no rule reads lists only the blind aliases' 0 $probe_blind
  affected --files p2/p2in.txt
  # shellcheck disable=SC2086
  expect 'a directory with a stanza the converter does not model keeps its aliases blind' 0 $probe_blind
  affected --files t6/extra.inc
  # shellcheck disable=SC2086
  expect 'an included fragment, rewritten in the probe, still reaches every directory including it' 0 \
    @t6/runtest-dyn @t6/runtest-inc @t7/runtest-g7 @t7/runtest-inc $probe_blind
fi
if harness_leg 'probe dune edits'; then
  # One new test stanza: without the probe its whole directory (and those
  # beneath it); with it, the test and the scan reading the dune file.
  printf '(test (name pc) (modules pc))\n' >>"$repo/p3/dune"
  printf 'let () = ()\n' >"$repo/p3/pc.ml"
  OCANNL_TOOL_AFFECTED_PROBE=0 affected HEAD
  # shellcheck disable=SC2086
  expect 'without the probe, one new test stanza lists its whole directory' 0 $p3_all @p3/runtest-pc $p3_scan
  probe_leg 'with the probe, one new test stanza lists that test and the scan reading the dune file' "@p3/runtest-pc $p3_scan"
  # Preprocessed tests are omitted by `dune describe workspace`; their
  # generated rules must still have the owner declared by the compared forms.
  printf '(test (name pc) (modules pc) (preprocess (action (cat %%{input-file}))))\n' >>"$repo/p3/dune"
  printf 'let unused = ()\n' >"$repo/p3/pc.ml"
  printf 'val unused : unit\n' >"$repo/p3/pc.mli"
  # Its shipping list (a new preprocessed test reaches only its alias and the
  # dune reader) is the first check of the control.
  # shellcheck disable=SC2086
  reach_control 'literal test module ownership is what scopes new preprocessing rules' \
    'my $mods = dfield($x->[0], "modules") // $r->{names};' 'my $mods = [];' \
    HEAD -- @p3/runtest-pc $p3_scan -- $p3_all @p3/runtest-pc $p3_scan
  probe_restore
  probe_edit 's/\(modules pa\)/(modules pa extra) (preprocess (action (cat %{input-file})))/' && {
    printf 'let unused = ()\n' >"$repo/p3/extra.ml"
    affected HEAD
    expect 'a new module in an existing preprocessed test still reaches its owner and dune reader' 0 @p3/runtest-pa "$p3_scan"
    probe_restore
  }
  printf '(rule (action (with-stdout-to stray.ml-gen (echo x))))\n' >>"$repo/p3/dune"
  probe_leg 'an unowned .ml-gen artifact keeps the whole directory' "$p3_all $p3_scan"
  # A preprocessing-looking rule with no declared owner keeps the fail-safe.
  printf '(rule (target stray.pp.ml) (action (with-stdout-to %%{target} (echo x))))\n' >>"$repo/p3/dune"
  probe_leg 'an ownerless preprocessing rule keeps the whole directory' "$p3_all $p3_scan"
  probe_edit 's/\(echo a\)\)\)/(echo b)))/' &&
    probe_leg 'an action-only edit lists the alias whose action it is' "@p3/runtest-act3 $p3_scan"
  probe_edit 's/\(test \(name pa\) \(modules pa\)\)/(test (name pa) (modules pa) (flags (:standard -w -a)))/' &&
    probe_leg 'a flags edit lists the stanza'"'"'s own alias' "@p3/runtest-pa $p3_scan"
  probe_edit 's/"\\\| echo a\n/"\\| echo \\\\a\n/' &&
    probe_leg 'an edit inside a block string lists the alias whose action it is' "@p3/runtest-blk3 $p3_scan"
  probe_edit 's/\(echo a\)\)\)/(echo "a")))/' &&
    probe_leg 'a quotation-only edit dune reads the same lists only the scan reading the file' "$p3_scan"
  probe_edit 's/\A/; a comment\n/' &&
    probe_leg 'a comment-only edit lists only the scan reading the file (the two probe roots compare equal)' "$p3_scan"
  probe_edit 's/\(system "mkdir -p gd3"\)/(system "mkdir -p gd3 && :")/' &&
    probe_leg 'a rule with an alias and a directory target lists its alias' "@p3/runtest-dirt3 $p3_scan"
  probe_edit 's/\(echo h\)/(echo g)/' &&
    probe_leg 'an edit to a helper alias lists the per-test aliases needing it' "@p3/runtest-needh3 $p3_scan"
  probe_edit 's/\(deps h4\.txt\)/(deps h4b.txt)/' &&
    probe_leg 'a dependency edit to a helper (alias) stanza lists the aliases needing it, by a rule and by an (alias) stanza' \
      "@p3/runtest-needh4 @p3/runtest-viah4 $p3_scan"
  probe_edit 's/\(echo m\)/(echo n)/ + s/\(echo a\)\)\)/(echo b)))/' &&
    probe_leg 'a visible rule edit beside an alias-action edit lists both' "@p3/runtest-act3 @p3/runtest-reads3 @p3/runtest-lk $p3_scan"
  probe_edit 's/\(test \(name pb\) \(modules pb\)\)/(test (name pd) (modules pd))/' && git_q mv p3/pb.ml p3/pd.ml &&
    git_q mv p3/pb.expected p3/pd.expected &&
    probe_leg 'a renamed test lists the new name and the scan reading the dune file' "@p3/runtest-pd $p3_scan $probe_blind"
  probe_edit 's/\(rule \(alias runtest-two\) \(targets two2\.txt\)[^\n]*\n//' &&
    probe_leg 'a removed target rule lists the alias that owned it on the old side' "@p3/runtest-two $p3_scan"
  perl -0pi -e 's/\(echo ok\)/(echo okay)/; s/\(action \(progn\)\)\)/(action (echo i)))/' "$repo/p5/dune"
  affected HEAD
  # shellcheck disable=SC2086
  expect 'a changed rule the probe does not describe keeps the whole directory' 0 @p5/runtest-inc5 @p5/runtest-p5ok
  if grep -q 'p5/dune: its whole directory, because a changed (rule) the probe does not describe' "$err"; then
    report 0 'a dune file kept whole for an undescribed rule says why'
  else report 1 'a dune file kept whole for an undescribed rule says why' "$(cat "$err")"; fi
  probe_restore
  probe_edit 's/\(rule \(alias runtest-two\) \(targets two2\.txt\)/(rule (alias runtest-dirt3) (targets two2.txt)/' &&
    probe_leg 'a target rule moved from one alias to another lists both' "@p3/runtest-dirt3 @p3/runtest-two $p3_scan"
  # What dune cannot answer keeps the whole directory.
  probe_edit 's/\z/(env (_ (env-vars (P3 x))))\n/' &&
    probe_leg 'a changed (env) stanza keeps the reach of its whole directory' "$p3_all $p3_scan"
  probe_edit 's/\(subdir s1 /(subdir s2 /' &&
    probe_leg 'a stanza moved between (subdir) wrappers keeps the reach of the whole directory' \
      "$(echo "$p3_all" | sed 's|@p3/s1/runtest-sx|@p3/s2/runtest-sx|') $p3_scan"
  printf '(test (name pc) (modules pc))\n' >>"$repo/p3/dune"
  printf 'let () = ()\n' >"$repo/p3/pc.ml"
  affected --files p3/dune
  # shellcheck disable=SC2086
  expect '--files names no revision, so a dune file keeps its whole directory' 0 $p3_all @p3/runtest-pc $p3_scan
  if grep -q 'its whole directory, because --files names no revision' "$err"; then report 0 'a dune file kept whole says why'
  else report 1 'a dune file kept whole says why' "$(cat "$err")"; fi
  probe_restore
  # Like scan_case_mirror before it went unwrapped, this new library
  # has an interface-only module, so membership alone cannot rank it.
  probe_edit 's/\(modules pa\)/(modules pa) (libraries wrapped)/' && {
    printf '(library (name wrapped) (modules wrapped api) (modules_without_implementation api))\n' >>"$repo/p3/dune"
    : >"$repo/p3/wrapped.ml"
    : >"$repo/p3/api.mli"
    # shellcheck disable=SC2086
    reach_control 'the described alias module keeps a new wrapped library scoped to its users' \
      'defined(my $i = $alias_module{$t})' 'defined(my $i = undef)' \
      HEAD -- @p3/runtest-pa $p3_scan -- $p3_all $p3_scan
    # An existing rule can read the wrapper without linking its library.
    printf '(rule (alias runtest-wrapper) (deps wrapped__.ml-gen) (action (progn)))\n' >>"$repo/p3/dune"
    git_q add p3 && git_q commit -qm 'wrapped library with a direct reader' || exit 2
    : >"$repo/p3/extra.mli"
    probe_edit 's/wrapped api/wrapped api extra/ + s/implementation api/implementation api extra/' &&
      reach_control 'a changed wrapper still reaches its direct reader' \
        'push @paths, $t;  # Direct readers of the alias module.' '' \
        HEAD -- @p3/runtest-pa @p3/runtest-wrapper "$p3_scan" -- @p3/runtest-pa "$p3_scan"
  }
fi
leg_probe_merged_tree_dune_edits() {
  # gh-ocannl-2564: on a verified conflict-free two-parent merge (`MB..HEAD^2` inside the merged
  # tree, as `merge-build-check.sh` runs), compare changed dune files against `HEAD^1` rather than
  # falling back to the whole directory when base also edited the same dune file.
  local saved_repo=$repo mrepo=$TMP/merge-dune merge_out=
  local pre_mb mb pr_a base_a base_b pr_e base_e base_alone oct_commit
  local pr_c base_c conflict_tree conflict_commit
  local ops_merged_all='@ops/runtest-shared @ops/runtest-t1 @ops/runtest-t2 @ops/runtest-t3 @ops/runtest-t_base @ops/runtest-t_pr'
  local ops_base_all='@ops/runtest-shared @ops/runtest-t1 @ops/runtest-t2 @ops/runtest-t3 @ops/runtest-t_base'
  local ops_orig_all='@ops/runtest-shared @ops/runtest-t1 @ops/runtest-t2 @ops/runtest-t3'

  mfail() {
    rm -rf "$mrepo"
    harness_abandon "$1"
  }
  m_merge() { # BRANCH BASE_REF PR_REF MSG
    git_q checkout -qb "$1" "$2" >/dev/null 2>&1 || { mfail "checkout -b $1 from $2 failed"; return 1; }
    if ! merge_out=$(git_q merge --no-ff -m "$4" "$3" 2>&1); then
      mfail "merge $4 failed: $merge_out"
      return 1
    fi
  }

  rm -rf "$mrepo" && mkdir -p "$mrepo/tools" "$mrepo/ops" "$mrepo/other" || { mfail 'mkdir merge fixture failed'; return; }
  cp "$saved_repo/tools/affected-tests.sh" "$saved_repo/tools/dune-sexp.pl" "$mrepo/tools/" || { mfail 'cp affected-tests.sh failed'; return; }
  repo=$mrepo
  printf '(lang dune 3.20)\n(name mfx)\n' >"$mrepo/dune-project"
  printf 'init\n' >"$mrepo/mfx_note.txt"
  cat >"$mrepo/ops/dune" <<'DUNE'
(test (name t1) (modules t1))
(test (name t2) (modules t2))
(test (name t3) (modules t3))
(test
 (name shared)
 (modules shared)
 (deps a.txt)
 (locks l0)
 (flags (:standard)))
DUNE
  cat >"$mrepo/other/dune" <<'DUNE'
(test (name o1) (modules o1))
(test (name o2) (modules o2))
DUNE
  for f in ops/t1.ml ops/t2.ml ops/t3.ml ops/shared.ml ops/t_base.ml ops/t_pr.ml other/o1.ml other/o2.ml other/o_base.ml; do
    printf 'let () = ()\n' >"$mrepo/$f"
  done
  for f in ops/t1.expected ops/t2.expected ops/t3.expected ops/shared.expected ops/t_base.expected ops/t_pr.expected \
    ops/a.txt ops/b.txt other/o1.expected other/o2.expected other/o_base.expected; do
    : >"$mrepo/$f"
  done
  git_q init -q && git_q config --local core.autocrlf false && mutant_ignored "$mrepo" &&
    git_q add -A && git_q commit -qm pre-mb || { mfail 'init pre-mb failed'; return; }
  pre_mb=$(git_q rev-parse HEAD) || { mfail 'rev-parse pre_mb failed'; return; }
  printf 'mb\n' >>"$mrepo/mfx_note.txt"
  git_q add mfx_note.txt && git_q commit -qm merge-base || { mfail 'commit merge-base failed'; return; }
  mb=$(git_q rev-parse HEAD) || { mfail 'rev-parse mb failed'; return; }
  # PR branch (a): adds disjoint stanza t_pr at bottom of ops/dune (only ops/dune changes).
  git_q checkout -qb pr-a "$mb" >/dev/null 2>&1 || { mfail 'checkout pr-a failed'; return; }
  printf '(test (name t_pr) (modules t_pr))\n' >>"$mrepo/ops/dune"
  git_q add ops/dune && git_q commit -qm pr-a || { mfail 'commit pr-a failed'; return; }
  pr_a=$(git_q rev-parse HEAD) || { mfail 'rev-parse pr_a failed'; return; }
  # Base branch (a): adds disjoint stanza t_base at top of ops/dune.
  git_q checkout -qb base-a "$mb" >/dev/null 2>&1 || { mfail 'checkout base-a failed'; return; }
  perl -0pi -e 's/\A/(test (name t_base) (modules t_base))\n/' "$mrepo/ops/dune" || { mfail 'edit base-a failed'; return; }
  git_q add ops/dune && git_q commit -qm base-a || { mfail 'commit base-a failed'; return; }
  base_a=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_a failed'; return; }
  # Base branch (b): also edits other/dune on the base side only.
  git_q checkout -qb base-b "$base_a" >/dev/null 2>&1 || { mfail 'checkout base-b failed'; return; }
  printf '(test (name o_base) (modules o_base))\n' >>"$mrepo/other/dune"
  git_q add other/dune && git_q commit -qm base-b || { mfail 'commit base-b failed'; return; }
  base_b=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_b failed'; return; }
  # Side branch for octopus merge boundary test.
  git_q checkout -qb side3 "$mb" >/dev/null 2>&1 || { mfail 'checkout side3 failed'; return; }
  printf 'side3\n' >>"$mrepo/mfx_note.txt"
  git_q add mfx_note.txt && git_q commit -qm side3 || { mfail 'commit side3 failed'; return; }
  # PR + Base branches (e): edit disjoint lines of the same `shared` stanza in ops/dune.
  git_q checkout -qb pr-e "$mb" >/dev/null 2>&1 || { mfail 'checkout pr-e failed'; return; }
  perl -0pi -e 's/\(flags \(:standard\)\)/(flags (:standard -w -a))/' "$mrepo/ops/dune" || { mfail 'edit pr-e failed'; return; }
  git_q add ops/dune && git_q commit -qm pr-e || { mfail 'commit pr-e failed'; return; }
  pr_e=$(git_q rev-parse HEAD) || { mfail 'rev-parse pr_e failed'; return; }
  git_q checkout -qb base-e "$mb" >/dev/null 2>&1 || { mfail 'checkout base-e failed'; return; }
  perl -0pi -e 's/\(deps a\.txt\)/(deps a.txt b.txt)/' "$mrepo/ops/dune" || { mfail 'edit base-e failed'; return; }
  git_q add ops/dune && git_q commit -qm base-e || { mfail 'commit base-e failed'; return; }
  base_e=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_e failed'; return; }
  # Conflict branches: both edit the same flags line of `shared`; PR also edits mfx_note.txt.
  git_q checkout -qb base-c "$mb" >/dev/null 2>&1 || { mfail 'checkout base-c failed'; return; }
  perl -0pi -e 's/\(flags \(:standard\)\)/(flags (:standard -w -1))/' "$mrepo/ops/dune" || { mfail 'edit base-c failed'; return; }
  git_q add ops/dune && git_q commit -qm base-c || { mfail 'commit base-c failed'; return; }
  base_c=$(git_q rev-parse HEAD) || { mfail 'rev-parse base_c failed'; return; }
  git_q checkout -qb pr-c "$mb" >/dev/null 2>&1 || { mfail 'checkout pr-c failed'; return; }
  perl -0pi -e 's/\(flags \(:standard\)\)/(flags (:standard -w -2))/' "$mrepo/ops/dune" || { mfail 'edit pr-c failed'; return; }
  printf 'pr-c\n' >>"$mrepo/mfx_note.txt"
  git_q add ops/dune mfx_note.txt && git_q commit -qm pr-c || { mfail 'commit pr-c failed'; return; }
  pr_c=$(git_q rev-parse HEAD) || { mfail 'rev-parse pr_c failed'; return; }

  # (a) Disjoint stanzas on base and PR in one dune file: only PR stanza reached, not CROSS-CUTTING.
  m_merge merge-a "$base_a" "$pr_a" merge-a || return
  affected "$mb..$pr_a"
  trailer
  expect '(a) merged dune with disjoint base/PR stanzas reaches only the PR stanza' 0 @ops/runtest-t_pr
  if [ "$verdict" = ok ] && grep -q "^affected: ops/dune: compared with HEAD\^1 (${base_a:0:8}): " "$err"; then
    report 0 '(a) verdict is ok (not CROSS-CUTTING) and stderr names HEAD^1'
  else
    report 1 '(a) verdict is ok (not CROSS-CUTTING) and stderr names HEAD^1' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi

  # (c) Negative control: disabling the HEAD^1 merge arm falls back to the whole directory.
  # shellcheck disable=SC2086
  reach_control '(c) comparing a merged dune file against HEAD^1 is what keeps disjoint base drift per-stanza' \
    'elif [ -n "$merge_p1" ] && git cat-file blob "HEAD:$f" >"$tmp/head-dune" 2>/dev/null && cmp -s "$tmp/head-dune" "$f"; then' \
    'elif false && [ -n "$merge_p1" ] && git cat-file blob "HEAD:$f" >"$tmp/head-dune" 2>/dev/null && cmp -s "$tmp/head-dune" "$f"; then' \
    "$mb..$pr_a" -- @ops/runtest-t_pr -- $ops_merged_all
  if [ "$self_check" = 0 ]; then
    trailer
    if [ "$verdict" = cross-cutting ] && grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err"; then
      report 0 '(c) disabling the merge arm triggers CROSS-CUTTING with the existing mismatch reason'
    else
      report 1 '(c) disabling the merge arm triggers CROSS-CUTTING with the existing mismatch reason' "verdict=$verdict; $(tr '\n' '|' <"$err")"
    fi
  fi

  # (d) Dirty worktree (uncommitted edit differs from HEAD:f): whole directory with reason.
  printf '; dirty\n' >>"$mrepo/ops/dune"
  affected "$mb..$pr_a"
  trailer
  # shellcheck disable=SC2086
  expect '(d) uncommitted edit in merged dune file falls back to whole directory' 0 $ops_merged_all
  if [ "$verdict" = cross-cutting ] && grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err"; then
    report 0 '(d) dirty worktree reports CROSS-CUTTING and mismatch reason'
  else
    report 1 '(d) dirty worktree reports CROSS-CUTTING and mismatch reason' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi
  git_q checkout -q -- ops/dune || { mfail 'restore ops/dune failed'; return; }

  # Boundary: non-merge-base old_rev keeps today's guard.
  affected "$pre_mb..$pr_a"
  # shellcheck disable=SC2086
  expect 'non-merge-base old_rev keeps today'"'"'s whole-directory guard' 0 $ops_merged_all
  if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err" &&
     ! grep -q 'compared with HEAD\^1' "$err"; then
    report 0 'non-merge-base old_rev does not use HEAD^1'
  else
    report 1 'non-merge-base old_rev does not use HEAD^1' "$(tr '\n' '|' <"$err")"
  fi

  # (f) Synthetic base-alone shared-red commit (same two parents, HEAD^{tree} == HEAD^1^{tree}):
  # excluded so the base-alone build does not under-reach.
  base_alone=$(git_q commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'base alone') || { mfail 'commit-tree base_alone failed'; return; }
  git_q checkout -q --detach "$base_alone" || { mfail 'checkout base_alone failed'; return; }
  affected "$mb..$pr_a"
  # shellcheck disable=SC2086
  expect 'synthetic base-alone shared-red commit keeps whole-directory reach' 0 $ops_base_all
  if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err" &&
     ! grep -q 'compared with HEAD\^1' "$err"; then
    report 0 'synthetic base-alone commit reports existing mismatch reason and skips HEAD^1'
  else
    report 1 'synthetic base-alone commit reports existing mismatch reason and skips HEAD^1' "$(tr '\n' '|' <"$err")"
  fi

  # Boundary: conflict-resolved merge keeping HEAD^1's ops/dune alongside PR's mfx_note.txt
  # (HEAD^{tree} != HEAD^1^{tree}) must fail closed to whole-directory reach.
  git_q checkout -q --detach "$base_c" || { mfail 'checkout base_c failed'; return; }
  git_q checkout -q "$pr_c" -- mfx_note.txt || { mfail 'checkout pr_c mfx_note.txt failed'; return; }
  conflict_tree=$(git_q write-tree) || { mfail 'write-tree conflict_tree failed'; return; }
  conflict_commit=$(git_q commit-tree "$conflict_tree" -p "$base_c" -p "$pr_c" -m 'conflict resolved keeping HEAD^1 ops/dune') || { mfail 'commit-tree conflict_commit failed'; return; }
  git_q checkout -q --detach "$conflict_commit" || { mfail 'checkout conflict_commit failed'; return; }
  # shellcheck disable=SC2086
  reach_control 'verifying HEAD^{tree} == git merge-tree --write-tree keeps conflict-resolved merges from omitting tests' \
    'if [ "$head_tree" = "$clean_tree" ]; then' 'if true; then' \
    "$mb..$pr_c" -- $ops_orig_all --
  if [ "$self_check" = 0 ]; then
    affected "$mb..$pr_c"
    if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_c's" "$err" &&
       ! grep -q 'compared with HEAD\^1' "$err"; then
      report 0 'conflict-resolved merge reports existing mismatch reason and skips HEAD^1'
    else
      report 1 'conflict-resolved merge reports existing mismatch reason and skips HEAD^1' "$(tr '\n' '|' <"$err")"
    fi
  fi

  # Boundary: octopus merge (3 parents) keeps today's guard. Constructed with commit-tree so it
  # does not depend on Git's octopus merge strategy.
  oct_commit=$(git_q commit-tree 'merge-a^{tree}' -p "$base_a" -p "$pr_a" -p side3 -m 'octopus merge') || { mfail 'commit-tree octopus failed'; return; }
  git_q checkout -q --detach "$oct_commit" || { mfail 'checkout octopus failed'; return; }
  affected "$mb..$pr_a"
  # shellcheck disable=SC2086
  expect 'octopus merge (3 parents) keeps today'"'"'s whole-directory guard' 0 $ops_merged_all
  if grep -q "ops/dune: its whole directory, because the worktree's copy is not $pr_a's" "$err" &&
     ! grep -q 'compared with HEAD\^1' "$err"; then
    report 0 'octopus merge does not use HEAD^1'
  else
    report 1 'octopus merge does not use HEAD^1' "$(tr '\n' '|' <"$err")"
  fi

  # (b) Second dune file edited only on the base side reaches nothing.
  m_merge merge-b "$base_b" "$pr_a" merge-b || return
  affected "$mb..$pr_a"
  trailer
  expect '(b) base-only edit to a second dune file reaches nothing' 0 @ops/runtest-t_pr
  if [ "$verdict" = ok ] && grep -q "^affected: ops/dune: compared with HEAD\^1 (${base_b:0:8}): " "$err" &&
     ! grep -q 'other/dune' "$err"; then
    report 0 '(b) verdict is ok and stderr names HEAD^1 for ops/dune only'
  else
    report 1 '(b) verdict is ok and stderr names HEAD^1 for ops/dune only' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi

  # (e) Base and PR edit disjoint lines of the same stanza: only that stanza's test is reached.
  m_merge merge-e "$base_e" "$pr_e" merge-e || return
  affected "$mb..$pr_e"
  trailer
  expect '(e) disjoint edits to the same stanza on base and PR reach only that stanza'"'"'s test' 0 @ops/runtest-shared
  if [ "$verdict" = ok ] && grep -q "^affected: ops/dune: compared with HEAD\^1 (${base_e:0:8}): " "$err"; then
    report 0 '(e) same-stanza disjoint merge verdict is ok and names HEAD^1'
  else
    report 1 '(e) same-stanza disjoint merge verdict is ok and names HEAD^1' "verdict=$verdict; $(tr '\n' '|' <"$err")"
  fi

  rm -rf "$mrepo"
}
harness_leg_run 'probe merged-tree dune edits' leg_probe_merged_tree_dune_edits
if harness_leg 'probe library split'; then
  # A dune-only split (gh-ocannl-1651): `moved` leaves library big for a new library small, which
  # big links, and no module text changes. Both stanzas are reached by their modules, not as a
  # whole: what names Big or Moved ranks first, what only links big is link-only. The tests live
  # in a directory of their own, as the repository's do: an executable beside a split library has
  # a link rule the comparison sees change, and is reached as a whole.
  mkdir -p "$repo/p7/t" || exit 2
  printf '(library (name big) (modules big moved))\n' >"$repo/p7/dune"
  printf '(test (name p7a) (modules p7a) (libraries big))\n(test (name p7b) (modules p7b) (libraries big))\n(test (name p7c) (modules p7c) (libraries big))\n' \
    >"$repo/p7/t/dune"
  printf 'let f () = ()\n' >"$repo/p7/big.ml"
  printf 'let g () = ()\n' >"$repo/p7/moved.ml"
  printf 'let () = Big.f ()\n' >"$repo/p7/t/p7a.ml"
  printf 'let () = Moved.g ()\n' >"$repo/p7/t/p7b.ml"
  # The module source and its user predate the dune edit, so only membership
  # can rank that user.
  printf 'let h () = ()\n' >"$repo/p7/added.ml"
  printf 'let () = Added.h ()\n' >"$repo/p7/t/p7c.ml"
  for t in p7a p7b p7c; do : >"$repo/p7/t/$t.expected"; done
  git_q add -A p7 && git_q commit -qm split-fixture || exit 2
  split_to() { # BIG-EXTRA [SMALL-EXTRA]
    printf '(library (name big) (modules big) (libraries small)%s)\n(library (name small) (modules moved)%s)\n' "$1" "${2:-}" >"$repo/p7/dune"
  }
  printf '(library (name big) (modules big moved added))\n' >"$repo/p7/dune"
  affected HEAD
  expect 'a module added to an existing library keeps all its linking dependents' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  reach_control 'adding a module ranks only its user' \
    'return \%delta;' 'return {};' --referenced-only HEAD -- @p7/t/runtest-p7c --
  printf '(library (name big) (modules big))\n' >"$repo/p7/dune"
  affected --referenced-only HEAD
  expect 'a removed module still ranks its user first' 0 @p7/t/runtest-p7b
  printf '(library (name big) (modules moved big))\n' >"$repo/p7/dune"
  affected HEAD
  expect 'reordering a list preserves every linker' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  affected --referenced-only HEAD
  expect 'reordering a list changes no names' 0
  split_to ''
  affected --referenced-only HEAD
  expect 'a library split in a dune file alone ranks first what names a module of either library' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b
  if grep -q 'p7/dune: compared with the old revision: .*2 library stanza(s) changed only in their modules, visibility or libraries' "$err" &&
     grep -qx 'affected: link-only: @p7/t/runtest-p7c' "$err"; then
    report 0 'the split says which stanzas it reached by their modules, and names the link-only alias'
  else report 1 'the split says which stanzas it reached by their modules, and names the link-only alias' "$(cat "$err")"; fi
  split_to '' ' (private_modules moved)'
  reach_control 'a new library hiding the moved module still ranks by name' \
    'qw(modules private_modules libraries)' 'qw(modules libraries)' --referenced-only HEAD -- \
    @p7/t/runtest-p7a @p7/t/runtest-p7b -- @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  printf '(library (name big) (modules big moved) (private_modules moved))\n' >"$repo/p7/dune"
  affected --referenced-only HEAD
  expect 'hiding a module ranks only its user' 0 @p7/t/runtest-p7b
  split_to '' ' (private_modules (:standard))'
  affected --referenced-only HEAD
  expect 'an ordered set in private_modules keeps the library whole' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  split_to ' (flags (:standard -w -a))' ' (private_modules moved)'
  affected --referenced-only HEAD
  expect '... and a flags change beside it keeps big whole' 0 @p7/t/runtest-p7a @p7/t/runtest-p7b @p7/t/runtest-p7c
  git_q checkout -q -- p7/dune || exit 2
  membership_label='negative control: reading the membership change is what ranks the split'
  split_to ''
  if run_affected_mutant "$membership_label" \
      'if (@ix && $kind eq "library" && $membership_only->($r)) {' 'if (0) {' --referenced-only HEAD; then
    if [ "$rc" = 0 ] && grep -qx @p7/t/runtest-p7c "$out"; then report_mutant 0 "$membership_label"
    else report_mutant 1 "$membership_label" "exit $rc; $(cat "$out")"; fi
  fi
fi

if harness_leg 'probe library stub'; then
  # A library's first C stub (gh-ocannl-3301): dune makes an archive and a shared object of it, and
  # both belong to that library alone. The library beside it has a test in the same directory, which
  # only a whole-directory reading would list.
  mkdir -p "$repo/p14/mid" "$repo/p14/t" || exit 2
  stub14() { # [STUB-FIELD]
    printf '(library (name stub14) (modules stub14)%s)\n(library (name other14) (modules other14))\n' "${1:-}"
    printf '(test (name beside14) (modules beside14) (libraries other14))\n'
  }
  stub14 >"$repo/p14/dune"
  printf '(library (name via14) (modules via14) (libraries stub14))\n' >"$repo/p14/mid/dune"
  for t in direct14:stub14 through14:via14 apart14:other14; do
    printf '(test (name %s) (modules %s) (libraries %s))\n' "${t%:*}" "${t%:*}" "${t#*:}" >>"$repo/p14/t/dune"
    : >"$repo/p14/t/${t%:*}.ml"
  done
  for m in stub14 other14 beside14 mid/via14; do : >"$repo/p14/$m.ml"; done
  git_q add -A p14 && git_q commit -qm stub-fixture || exit 2
  users14=(@p14/t/runtest-direct14 @p14/t/runtest-through14)
  stub14 ' (foreign_stubs (language c) (names stub14_c))' >"$repo/p14/dune"
  : >"$repo/p14/stub14_c.c"
  reach_control 'a first C stub reaches the users of its library, through another library too' \
    'dll(.+)_stubs' 'unmapped(.+)_stubs' HEAD -- "${users14[@]}" -- \
    "${users14[@]}" @p14/runtest-beside14 @p14/t/runtest-apart14
  git_q add -A p14 && git_q commit -qm first-stub || exit 2
  printf 'int stub14_c;\n' >"$repo/p14/stub14_c.c"
  affected HEAD
  expect 'an edit of that C stub reaches the same tests' 0 "${users14[@]}"
fi

if harness_leg 'moved pins beside a dune edit'; then
  # A library's dune edit is ranked by the modules it changes, also when a pin it names moved
  # with it (gh-ocannl-3208).
  mkdir -p "$repo/p9/t" && cp "$HERE/pin-depends.pl" "$repo/tools/" || exit 2
  big9() { printf '(library (name big9) (modules %s) (libraries %s)%s)\n' "$1" "$2" "${3:-}" >"$repo/p9/dune"; }
  pin9() { printf 'pin-depends: [["unix.dev" "git+https://example.invalid/unix.git#%s"]]\n' "$1" >"$repo/fx.opam.template"; }
  big9 'big9 moved9' unix
  for m in big9 moved9 added9; do
    echo 'let f () = ()' >"$repo/p9/$m.ml"
    printf 'let () = %s.f ()\n' "$(printf '%s' "${m:0:1}" | tr bma BMA)${m:1}" >"$repo/p9/t/t_$m.ml"
    : >"$repo/p9/t/t_$m.expected"
    printf '(test (name t_%s) (modules t_%s) (libraries big9))\n' "$m" "$m" >>"$repo/p9/t/dune"
  done
  pin9 0.1
  git_q add -A && git_q commit -qm pins9 || exit 2
  pin9 0.2
  affected --referenced-only HEAD
  # shellcheck disable=SC2086
  expect 'a moved pin alone puts no test linking big9 first' 0 $probe_blind
  if grep -qx 'affected: link-only: @p9/t/runtest-t_moved9' "$err"; then report 0 '... and names them link-only'
  else report 1 '... and names them link-only' "$(tr '\n' '|' <"$err")"; fi
  big9 'big9' unix
  affected --referenced-only HEAD
  # shellcheck disable=SC2086
  expect 'beside a removed module, its user is first' 0 @p9/t/runtest-t_moved9 $probe_blind
  big9 'big9 moved9' unix ' (private_modules moved9)'
  affected --referenced-only HEAD
  # shellcheck disable=SC2086
  expect 'beside a hidden module too' 0 @p9/t/runtest-t_moved9 $probe_blind
  big9 'big9 moved9' 'unix str'
  affected --referenced-only HEAD
  # shellcheck disable=SC2086
  expect 'beside other libraries, the users of any module' 0 @p9/t/runtest-t_big9 @p9/t/runtest-t_moved9 $probe_blind
  big9 'big9 moved9 added9' unix
  # shellcheck disable=SC2086
  reach_control 'a membership edit is a hit beside the pin' \
    '|| exists $mod_hit{$_} } keys %hit) : ();' '} keys %hit) : ();' --referenced-only HEAD \
    -- @p9/t/runtest-t_added9 $probe_blind -- $probe_blind
fi

if harness_leg 'probe read files'; then
  # Dune takes the text of a `%{read:FILE}` into the rule and prints no dependency for it
  # (gh-ocannl-3239). The generated file is made in one directory and read in another, so nothing
  # but the read ties its readers to the edited module. One reader per stanza kind and form.
  mkdir -p "$repo/p13/gen" "$repo/p13/use" "$repo/p13/cram" "$repo/p13/mixed" || exit 2
  cat >"$repo/p13/gen/dune" <<'DUNE'
(library (name lib13) (wrapped false) (modules one13))
(executable (name say13) (modules say13) (libraries lib13))
(rule (target said13.txt) (action (with-stdout-to %{target} (run %{exe:say13.exe}))))
(rule (mode promote) (action (with-stdout-to kept13.txt (run %{exe:say13.exe}))))
DUNE
  # A directory whose aliases are blind.
  cat >"$repo/p13/cram/dune" <<'DUNE'
(cram)
(alias (name runtest-blind13) (deps %{read-lines:../gen/said13.txt}))
(rule (alias runtest-made13) (target other13.txt) (action (with-stdout-to %{target} (echo %{read:../gen/said13.txt}))))
DUNE
  # An alias dune can print one part of, beside an action nothing here describes.
  cat >"$repo/p13/mixed/dune" <<'DUNE'
(executable (name checker13) (modules checker13))
(rule (alias runtest-mixed13) (deps (:include list13.sexp)) (action (run %{exe:checker13.exe})))
(rule (alias runtest-mixed13) (target stamp13.txt) (action (write-file %{target} ok)))
DUNE
  printf '()\n' >"$repo/p13/mixed/list13.sexp"
  printf 'let () = ()\n' >"$repo/p13/mixed/checker13.ml"
  cat >"$repo/p13/use/dune" <<'DUNE'
(rule (alias runtest-depends13) (deps ../gen/said13.txt) (action (progn)))
(rule (alias runtest-reads13) (action (echo %{read:../gen/said13.txt})))
(rule (alias runtest-quoted13) (deps own13.txt) (action (chdir .. (echo "<%{read-lines:../gen/said13.txt}>"))))
(rule (with-stdout-to short13.actual (echo %{read-strings:../gen/said13.txt})))
(rule (alias runtest-short13) (action (diff short13.expected short13.actual)))
(test (name t13) (modules t13) (action (run %{test} %{read:../gen/said13.txt})))
(rule (target copied13.actual) (deps own13.txt) (action (progn (echo %{read:../gen/said13.txt}) (copy %{deps} %{target}))))
(rule (alias runtest-copied13) (action (diff copied13.expected copied13.actual)))
(alias (name runtest-names13) (deps %{read-lines:../gen/said13.txt}))
(rule (alias runtest-promoted13) (action (echo %{read:../gen/kept13.txt})))
(rule (target pick13.txt) (deps t13.exe.output) (action (with-stdout-to %{target} (system "if test -s t13.exe.output; then printf own13.txt; else printf quiet13.txt; fi"))))
(rule (alias runtest-picks13) (deps %{read-lines:pick13.txt}) (action (progn)))
(rule (alias runtest-escaped13) (action (echo "\%{read:../gen/said13.txt}")))
DUNE
  printf 'let say = "own13.txt"\n' >"$repo/p13/gen/one13.ml"
  printf 'let () = print_string One13.say\n' >"$repo/p13/gen/say13.ml"
  printf 'let () = ()\n' >"$repo/p13/use/t13.ml"
  : >"$repo/p13/use/quiet13.txt"
  printf 'own13.txt' | tee "$repo/p13/gen/kept13.txt" "$repo/p13/cram/own13.txt" "$repo/p13/use/own13.txt" "$repo/p13/use/copied13.expected" >"$repo/p13/use/short13.expected"
  : >"$repo/p13/use/t13.expected"
  git_q add -A p13 && git_q commit -qm read-files || exit 2
  blind13=(@p13/cram/runtest-blind13 @p13/cram/runtest-made13)
  read13=(@p13/use/runtest-copied13 @p13/use/runtest-depends13 @p13/use/runtest-reads13 @p13/use/runtest-quoted13
    @p13/use/runtest-short13 @p13/use/runtest-t13 @p13/use/runtest-names13 @p13/use/runtest-picks13)
  reach_control 'tying a read file to its stanza is what lists its readers' \
    'if (@tied) {' 'if (0) {' --files p13/gen/one13.ml \
    -- "${read13[@]}" @p13/use/runtest-promoted13 "${blind13[@]}" -- @p13/use/runtest-depends13
  reach_control 'asking for the rule of a read file that is a source too is what follows a promoted one' \
    '(!-e $rel || $read_file{$rel})' '!-e $rel' --files p13/gen/one13.ml \
    -- "${read13[@]}" @p13/use/runtest-promoted13 "${blind13[@]}" -- "${read13[@]}" "${blind13[@]}"
  reach_control 'asking dune about a blind alias is what follows its reads' \
    'return unless $probe_ok && ($force' 'return unless $probe_ok && $a->{described} && ($force' --files p13/gen/one13.ml \
    -- "${read13[@]}" @p13/use/runtest-promoted13 "${blind13[@]}" -- "${read13[@]}" @p13/use/runtest-promoted13
  # The output of a test that reads a file is what it was: pick13.txt names what an empty one picks.
  # shellcheck disable=SC2086
  reach_control 'a silent dependency is what keeps the output of a test' '"ignore-stdout"' '"progn"' \
    --files p13/use/quiet13.txt -- @p13/use/runtest-picks13 @p13/mixed/runtest-mixed13 "${blind13[@]}" $probe_blind \
    -- @p13/mixed/runtest-mixed13 "${blind13[@]}" $probe_blind
  reach_control 'staying unattributed is what keeps an alias dune knows one part of for its directory' \
    '$a->{unattributed} || ' '' --files p13/mixed/checker13.ml -- @p13/mixed/runtest-mixed13 --

  # Where the read is not followed, stderr says so, whatever changed, and only there.
  cat >>"$repo/p13/use/dune" <<'DUNE'
(executable (name flags13) (modules flags13) (ocamlopt_flags (:standard %{read-lines:../gen/said13.txt})))
(test (name both13) (modules both13) (ocamlopt_flags (:standard %{read-lines:../gen/said13.txt})) (action (run %{test} %{read:../gen/said13.txt})))
(rule (alias runtest-listed13) (deps (:include ../deps13.sexp)) (action (echo %{read:../gen/said13.txt})))
DUNE
  printf 'let () = ()\n' | tee "$repo/p13/use/flags13.ml" >"$repo/p13/use/both13.ml"
  printf '()\n' >"$repo/p13/deps13.sexp"
  affected --files p13/gen/one13.ml
  for form in executable test rule; do
    if grep -qF "affected: not followed: a ($form) of p13/use/dune reads ../gen/said13.txt with " "$err"; then
      report 0 "a read in a form it does not follow is reported ($form)"
    else report 1 "a read in a form it does not follow is reported ($form)" "$(tr '\n' '|' <"$err")"; fi
  done
  if [ "$(grep -c '^affected: not followed: ' "$err")" = 3 ]; then report 0 'a read that is followed is not reported'
  else report 1 'a read that is followed is not reported' "$(tr '\n' '|' <"$err")"; fi
  OCANNL_TOOL_AFFECTED_PROBE=0 affected --files p13/gen/one13.ml
  if grep -q '^affected: .*no probe, .* no file a rule reads with %{read:} is followed$' "$err"; then
    report 0 'without the probe, stderr says that no read is followed'
  else report 1 'without the probe, stderr says that no read is followed' "$(tr '\n' '|' <"$err")"; fi
  git_q checkout -q -- p13 && git_q clean -qfd p13 || exit 2
fi

if harness_leg 'probe old sources'; then
  # The old dune files are asked about beside the old sources (gh-ocannl-3233): a deleted module
  # leaves its stanza loadable there, and a rule dune must build for finds the modules it had.
  mkdir -p "$repo/p10/l" "$repo/p10/check" || exit 2
  cat >"$repo/p10/dune" <<'DUNE'
(test (name gone10) (modules gone10) (preprocess (action (cat %{input-file}))))
(rule (target bundle10.js) (action (with-stdout-to %{target} (echo b))))
(test (name kept10) (modules kept10))
(test (name loses10) (modules loses10 help10))
(executable (name ran10) (modules ran10 aid10))
(rule (alias runtest-runs10) (action (run %{exe:ran10.exe})))
(test (name links10) (modules links10) (libraries lib10))
(rule (target said10.actual) (action (with-stdout-to %{target} (echo %{read:l/said10.txt}))))
(rule (alias runtest-said10) (action (diff said10.expected said10.actual)))
DUNE
  cat >"$repo/p10/l/dune" <<'DUNE'
(library (name lib10) (wrapped false) (modules one10))
(executable (name say10) (modules say10) (libraries lib10))
(rule (target said10.txt) (action (with-stdout-to %{target} (run %{exe:say10.exe}))))
DUNE
  # Readers, in a directory no edit touches, of what the deleted test and rule were built into.
  cat >"$repo/p10/check/dune" <<'DUNE'
(rule (alias runtest-exes10) (deps (glob_files ../gone*.exe)) (action (progn)))
(rule (alias runtest-pps10) (deps (glob_files ../gone*.pp.ml)) (action (progn)))
(rule (alias runtest-js10) (deps (glob_files ../bundle*.js)) (action (progn)))
DUNE
  for m in gone10 kept10 loses10 help10 ran10 aid10; do printf 'let () = ()\n' >"$repo/p10/$m.ml"; done
  printf 'let say = "s"\n' >"$repo/p10/l/one10.ml"
  printf 'let () = print_string One10.say\n' >"$repo/p10/l/say10.ml"
  printf 'let () = ignore One10.say\n' >"$repo/p10/links10.ml"
  printf 's' >"$repo/p10/said10.expected"
  for t in gone10 kept10 loses10 links10; do : >"$repo/p10/$t.expected"; done
  git_q add -A p10 && git_q commit -qm old-sources || exit 2
  watch10='@p10/check/runtest-exes10 @p10/check/runtest-pps10 @p10/check/runtest-js10'
  all10="$watch10 @p10/runtest-kept10 @p10/runtest-loses10 @p10/runtest-runs10 @p10/runtest-links10 @p10/runtest-said10"
  restoring='restore_old_sources 2>>"$tmp/err" || return 1'

  # A deleted test and rule beside two stanzas that lose a module each: what is left of the change
  # is the test that lost one, the alias running the executable that did, and what globbed for
  # the products that are gone.
  perl -0pi -e 's/\(test \(name gone10\)[^\n]*\n\(rule \(target bundle10[^\n]*\n//; s/ help10\)/)/; s/ aid10\)/)/' "$repo/p10/dune"
  rm -f "$repo"/p10/gone10.* "$repo/p10/help10.ml" "$repo/p10/aid10.ml"
  # shellcheck disable=SC2086
  reach_control 'the deleted sources beside the old dune file are what scopes a deleted test' "$restoring" ':' \
    HEAD -- @p10/runtest-loses10 @p10/runtest-runs10 $watch10 $probe_blind -- $all10 $probe_blind
  # shellcheck disable=SC2086
  reach_control 'looking up what only the old side made is what lists its readers' \
    'push @paths, $t if !$new_side && $tb !~ /^__affected_probe_/;' '' \
    HEAD -- @p10/runtest-loses10 @p10/runtest-runs10 $watch10 $probe_blind -- @p10/runtest-loses10 @p10/runtest-runs10 $probe_blind
  git_q checkout -q -- p10 || exit 2

  # A module of a library starts naming one its dune file adds, and the directory whose rule
  # reads what that library prints gains a test. Every consumer of the library is still listed,
  # the reader of its generated text included.
  perl -pi -e 's/\(modules one10\)/(modules one10 two10)/' "$repo/p10/l/dune"
  printf 'let say = Two10.word\n' >"$repo/p10/l/one10.ml"
  printf 'let word = "t"\n' >"$repo/p10/l/two10.ml"
  printf '(test (name new10) (modules new10))\n' >>"$repo/p10/dune"
  printf 'let () = ()\n' >"$repo/p10/new10.ml"
  # shellcheck disable=SC2086
  reach_control 'the old text of a changed source is what lets dune print the old rules' "$restoring" ':' \
    HEAD -- @p10/runtest-links10 @p10/runtest-said10 @p10/runtest-new10 -- $all10 @p10/runtest-gone10 @p10/runtest-new10
  git_q checkout -q -- p10 && git_q clean -qfd p10 || exit 2

  # A directory the change adds has no old side, and leaves the comparison of another alone.
  mkdir -p "$repo/p11" && printf '(test (name fresh11) (modules fresh11))\n' >"$repo/p11/dune" || exit 2
  printf 'let () = ()\n' >"$repo/p11/fresh11.ml"
  perl -pi -e 's/\(modules kept10\)/(modules kept10) (flags (:standard -w -a))/' "$repo/p10/dune"
  affected HEAD
  expect 'a new directory beside a compared dune edit adds only its own test' 0 @p10/runtest-kept10 @p11/runtest-fresh11
fi

leg_probe_old_symlinks() {
  # The old side is written inside the probe only, whatever symlinks the tree holds (gh-ocannl-3233).
  local outside=$TMP/outside label
  mkdir -p "$repo/p11/d" "$repo/p12" "$outside/d" "$outside/f" && ln -s "$outside" "$TMP/link-check" || { harness_abandon 'mkdir failed'; return; }
  # Git Bash's default `ln -s` copies.
  if [ ! -L "$TMP/link-check" ]; then harness_not_applicable 'this host makes no symlinks'; return; fi
  printf '(test (name t11) (modules t11))\n' >"$repo/p11/dune"
  printf 'let () = ()\n' | tee "$repo/p11/t11.ml" >"$repo/p12/t12.ml"
  printf 'old\n' >"$repo/p11/d/x.txt"
  printf '; ours\n' >"$repo/p11/d/dune"
  ln -s "$outside/f/dune" "$repo/p12/dune"
  put_outside() { printf 'theirs\n' >"$outside/d/x.txt" && printf '; theirs\n' >"$outside/d/dune" && printf '(test (name t12) (modules t12))\n' >"$outside/f/dune"; }
  put_outside && git_q add -A p11 p12 && git_q commit -qm symlinks || { harness_abandon 'fixture commit failed'; return; }
  # The directory became a symlink, and the dune file that was one a file.
  rm -rf "$repo/p11/d" "$repo/p12/dune" && ln -s "$outside/d" "$repo/p11/d" || { harness_abandon 'fixture edit failed'; return; }
  printf '(test (name t12) (modules t12) (flags (:standard -w -a)))\n' >"$repo/p12/dune"
  printf '(test (name t11) (modules t11) (flags (:standard -w -a)))\n' >"$repo/p11/dune"
  git_q add -A p11 p12 || { harness_abandon 'staging failed'; return; }
  affected HEAD -- p11/dune p11/d/x.txt
  if grep -q '^affected: p11/dune: compared with the old revision' "$err" && [ "$(cat "$outside/d/x.txt" 2>/dev/null)" = theirs ]; then
    report 0 'a file behind a symlink that replaced its directory is left as it was'
  else report 1 'a file behind a symlink that replaced its directory is left as it was' "$(ls -la "$outside/d"); $(tr '\n' '|' <"$err")"; fi
  affected HEAD -- p11/dune p11/d/dune
  if grep -q '^affected: p11/dune: its whole directory, because the old probe failed: p11/d/dune lies beneath the symlink p11/d$' "$err" &&
     [ "$(cat "$outside/d/dune" 2>/dev/null)" = '; theirs' ]; then
    report 0 'a dune file behind such a symlink is left as it was, and nothing is compared'
  else report 1 'a dune file behind such a symlink is left as it was, and nothing is compared' "$(cat "$outside/d/dune"); $(tr '\n' '|' <"$err")"; fi
  affected HEAD -- p12/dune
  if grep -q '^affected: p12/dune: ' "$err" && grep -qx '(test (name t12) (modules t12))' "$outside/f/dune"; then
    report 0 'the target of a dune file that was a symlink is left as it was'
  else report 1 'the target of a dune file that was a symlink is left as it was' "$(cat "$outside/f/dune"); $(tr '\n' '|' <"$err")"; fi
  label='negative control: not following a copied symlink is what leaves the file behind it'
  if run_affected_mutant "$label" 'if -l "$root/" . substr($p, 0, $at)' 'if 0' HEAD -- p11/dune p11/d/x.txt; then
    [ ! -e "$outside/d/x.txt" ]
    report_mutant "$?" "$label" "$(tr '\n' '|' <"$err")"
  fi
  label='negative control: refusing a dune file beneath a symlink is what leaves the one behind it'
  if run_affected_mutant "$label" 'if [ -L "$tmp/probe-old/$d" ]; then' 'if false; then' HEAD -- p11/dune p11/d/dune; then
    [ "$(cat "$outside/d/dune" 2>/dev/null)" != '; theirs' ]
    report_mutant "$?" "$label" "$(tr '\n' '|' <"$err")"
  fi
  put_outside
  label='negative control: removing the restored symlink is what leaves its target'
  if run_affected_mutant "$label" 'rm -f "$tmp/probe-old/$f" || return 1' ':' HEAD -- p12/dune; then
    ! grep -qx '(test (name t12) (modules t12))' "$outside/f/dune"
    report_mutant "$?" "$label" "$(tr '\n' '|' <"$err")"
  fi
}
harness_leg_run 'probe old symlinks' leg_probe_old_symlinks

if harness_leg 'private membership'; then
  # A private library can forward an edit even when its module list
  # changes in the same diff. Keep the link rules in a separate directory.
  mkdir -p "$repo/p8/base" "$repo/p8/mid" "$repo/p8/t" || exit 2
  printf '(library (name base8) (modules base8))\n' >"$repo/p8/base/dune"
  printf 'let used = 1\n' >"$repo/p8/base/base8.ml"
  mid_modules() {
    printf '(library (name mid8) (modules %s) (libraries base8))\n' "$1" >"$repo/p8/mid/dune"
  }
  mid_modules 'mid8 spare'
  printf 'let read () = Base8.used\nlet indirect () = read ()\nlet plain () = 0\n' >"$repo/p8/mid/mid8.ml"
  for m in spare added8; do : >"$repo/p8/mid/$m.ml"; done
  for t in read indirect plain; do
    printf '(test (name p8_%s) (modules p8_%s) (libraries mid8))\n' "$t" "$t" >>"$repo/p8/t/dune"
    printf 'let () = ignore (Mid8.%s ())\n' "$t" >"$repo/p8/t/p8_$t.ml"
    : >"$repo/p8/t/p8_$t.expected"
  done
  git_q add -A p8 && git_q commit -qm private-helper || exit 2
  printf 'let used = 2\n' >"$repo/p8/base/base8.ml"
  readers=(@p8/t/runtest-p8_read @p8/t/runtest-p8_indirect)
  affected --referenced-only HEAD
  expect 'a private helper forwards the source edit' 0 "${readers[@]}"
  mid_modules 'mid8 spare added8'
  reach_control 'adding a private helper module preserves the unchanged helpers' \
    '$mod_hit{$j} && !$st[$j]{membership_delta}' '$mod_hit{$j}' --referenced-only HEAD -- "${readers[@]}" --
  mid_modules 'spare mid8'
  affected --referenced-only HEAD
  expect 'a pure reorder also preserves private helper references' 0 "${readers[@]}"
  mid_modules 'mid8 spare added8'
  printf 'module Added8 = Added8\n' >>"$repo/p8/mid/mid8.ml"
  affected HEAD
  expect 'exporting the new module keeps the plain caller linked' 0 "${readers[@]}" @p8/t/runtest-p8_plain
  reach_control 'an edited facade still forwards references through its existing definitions' \
    'next unless $tok{$m};' 'next unless $tok{$m}; next if $st[$j]{membership_delta} && $mod_hit{$j}{$m};' \
    --referenced-only HEAD -- "${readers[@]}" --
fi

affected_close
