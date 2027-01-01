#!/usr/bin/env bash
# Legs for tools/affected-tests.sh: the ones that run it through
# tools/test-run.sh (`affected`, `prepush`, `plan`) or read its answer in the
# merge plan. They sit together so that a script the runner sources reaches
# this member alone.
# Usage: tools/test-affected-tests-runner.sh [--self-check] [--keep] [--only REGEX]
#
# One member of the harness `tools/test-affected-tests.sh` runs whole; the
# fixture project, the controls and --self-check are described in
# tools/test-affected-tests-common.sh's header.
# affected-reads: tools/merge-build-check-linux-scripts.pl tools/merge-build-check-cache-key.pl tools/merge-build-check-cache-io.pl tools/ci-shard.sh

. "$(cd "$(dirname "$0")" && pwd)/test-affected-tests-common.sh"
stage_runner "$HERE/test-run.sh" && git_q add -A && git_q commit -qm runner || exit 2
dune_shim

if harness_leg 'comment-only eager key inputs'; then
  eager_dir=$repo/arrayjit/lib
  support=$repo/test/support
  mkdir -p "$eager_dir/gen_config_keys" "$repo/consumers" "$support" || exit 2
  generator=generate_eager_config_keys
  reader_module=config_key_reader
  reader=$support/$reader_module.ml
  printf 'let read = 1\n' >"$reader"
  printf '(library (name reader) (modules %s))\n' "$reader_module" >"$support/dune"
  cat >"$eager_dir/gen_config_keys/dune" <<DUNE
(copy_files ../../../test/support/$reader_module.ml)
(executable (name $generator) (modules $generator $reader_module))
DUNE
  : >"$eager_dir/gen_config_keys/$generator.ml"
  cat >"$TMP/eager-dune" <<'DUNE'
(rule (target eager_config_keys.ml)
 (action (with-stdout-to %{target}
  (run %{exe:gen_config_keys/generate_eager_config_keys.exe} %{dep:dune} %{dep:utils.ml} %{dep:settings.ml}))))
(library (name utils) (modules utils settings eager_config_keys) (private_modules eager_config_keys))
(library (name ir) (modules ir))
DUNE
  cp "$TMP/eager-dune" "$eager_dir/dune"
  touch "$eager_dir/ir.ml" "$eager_dir/extra.ml"
  printf 'let first = 1\n' >"$eager_dir/utils.ml"
  printf 'let second = 2\n' >"$eager_dir/settings.ml"
  cat >"$repo/consumers/dune" <<DUNE
(test (name linked) (modules linked) (libraries utils))
(test (name uses_ir) (modules uses_ir) (libraries ir))
(rule (target scan.actual) (deps ../arrayjit/lib/settings.ml ../arrayjit/lib/dune ../test/support/$reader_module.ml)
 (action (with-stdout-to %{target} (echo scan))))
(rule (alias runtest-source) (action (diff scan.expected scan.actual)))
(rule (target copied.actual) (deps (glob_files ../arrayjit/lib/gen_config_keys/*.ml))
 (action (with-stdout-to %{target} (echo scan))))
(rule (alias runtest-copy) (action (diff copied.expected copied.actual)))
DUNE
  : >"$repo/consumers/linked.ml"
  : >"$repo/consumers/linked.expected"
  : >"$repo/consumers/scan.expected"
  : >"$repo/consumers/copied.expected"
  printf 'open Ir\nmodule _ = Extra\n' >"$repo/consumers/uses_ir.ml"
  : >"$repo/consumers/uses_ir.expected"
  git_q add arrayjit consumers test/support && git_q commit -qm eager-fixture || exit 2
  export OCANNL_TOOL_AFFECTED_PROBE=1
  sed 's/modules ir/modules ir extra/' "$TMP/eager-dune" >"$eager_dir/dune"
  affected --referenced-only HEAD
  expect 'another module list keeps its users and the scan' 0 @consumers/runtest-source @consumers/runtest-uses_ir
  sed 's/modules utils/modules extra utils/' "$TMP/eager-dune" >"$eager_dir/dune"
  affected --referenced-only HEAD
  expect 'a utils module list edit reaches every linked user' 0 @consumers/runtest-source @consumers/runtest-linked
  sed 's/(rule /(rule (locks changed) /' "$TMP/eager-dune" >"$eager_dir/dune"
  affected --referenced-only HEAD
  expect 'a changed eager rule keeps the library whole' 0 @consumers/runtest-source @consumers/runtest-linked
  cp "$TMP/eager-dune" "$eager_dir/dune"
  printf '; #;\n' >>"$eager_dir/dune"
  reach_control 'a Sexplib marker even in a comment reaches utils' \
    'if $eager_unchanged && $p eq $eager_manifest' 'if defined $eager_manifest && $p eq $eager_manifest' \
    --referenced-only HEAD -- @consumers/runtest-source @consumers/runtest-linked -- @consumers/runtest-source
  git_q commit -qm old-marker -- "$eager_dir/dune" || exit 2
  cp "$TMP/eager-dune" "$eager_dir/dune"
  reach_control 'removing the last Sexplib marker still reaches utils' \
    'return () if slurp($path)' 'return () if $side eq "new" && slurp($path)' \
    --referenced-only HEAD -- @consumers/runtest-source @consumers/runtest-linked -- @consumers/runtest-source
  # Keep each indirection identical across the edit. A changed form would
  # already reach the directory through the general comparison fallback.
  : >"$eager_dir/extra.inc"
  for form in '(include extra.inc)' '(subdir extra (alias (name unused)))'; do
    cp "$TMP/eager-dune" "$eager_dir/dune"
    printf '%s\n' "$form" >>"$eager_dir/dune"
    git_q add arrayjit/lib && git_q commit -qm indirect-manifest || exit 2
    sed 's/modules ir/modules ir extra/' "$eager_dir/dune" >"$TMP/expanded" &&
      mv "$TMP/expanded" "$eager_dir/dune" || exit 2
    reach_control "an unchanged $form keeps the eager dependency" \
      'return () if $r->{head} eq "include" || $r->{head} eq "subdir"' 'return () if 0' \
      --referenced-only HEAD -- @consumers/runtest-source @consumers/runtest-uses_ir @consumers/runtest-linked -- \
      @consumers/runtest-source @consumers/runtest-uses_ir
  done
  cp "$TMP/eager-dune" "$eager_dir/dune"
  git_q commit -qm direct-manifest -- "$eager_dir/dune" || exit 2
  printf '(* reader comment *)\n' >>"$reader"
  affected HEAD
  expect 'a comment in the generator copy keeps both scans' 0 @consumers/runtest-source @consumers/runtest-copy
  cp "$repo/consumers/dune" "$TMP/glob-dune" &&
    sed "s|(glob_files ../arrayjit/lib/gen_config_keys/[*].ml)|../arrayjit/lib/gen_config_keys/$reader_module.ml|" \
      "$TMP/glob-dune" >"$repo/consumers/dune" &&
    git_q commit -qm explicit-copy-reader -- consumers/dune || exit 2
  reach_control 'an explicit dependency on the copy keeps linked users' \
    '&& !grep { $reads{$_}{$eager_copy}' '&& !grep { 0' \
    HEAD -- @consumers/runtest-source @consumers/runtest-copy @consumers/runtest-linked -- \
    @consumers/runtest-source @consumers/runtest-copy
  cp "$TMP/glob-dune" "$repo/consumers/dune" &&
    git_q commit -qm glob-copy-reader -- consumers/dune || exit 2
  printf 'let read = 2\n' >"$reader"
  reach_control 'a token in the generator copy reaches linked users' \
    'next if $comment_only_module{$p} && ($copied' 'next if $copied || $comment_only_module{$p} && ($copied' \
    HEAD -- @consumers/runtest-source @consumers/runtest-copy @consumers/runtest-linked -- \
    @consumers/runtest-source @consumers/runtest-copy
  printf 'let read = 1\n' >"$reader"
  printf '(* another input *)\n' >>"$eager_dir/settings.ml"
  reach_control 'a comment in a second eager input keeps the scan alone' \
    'my $eager = @gen == 1' 'my $eager = 0' --for-prepush HEAD -- \
    @consumers/runtest-source -- @consumers/runtest-source @consumers/runtest-linked
  printf 'let first = 3\n' >"$eager_dir/utils.ml"
  affected --referenced-only HEAD
  expect 'a code edit in another input keeps the whole library' 0 @consumers/runtest-source @consumers/runtest-linked
  printf 'let first = 1\n' >"$eager_dir/utils.ml"
  sed "s|%{exe:gen_config_keys/$generator.exe}|cat|" "$eager_dir/dune" >"$TMP/other" &&
    mv "$TMP/other" "$eager_dir/dune" && git_q commit -qm other-generator -- "$eager_dir/dune" || exit 2
  affected --referenced-only HEAD
  expect 'another generator writing the same target keeps the library whole' 0 @consumers/runtest-source @consumers/runtest-linked
  printf 'let second = 2\n' >"$eager_dir/settings.ml"
  sed "s/$generator/other/g" "$TMP/eager-dune" >"$eager_dir/dune"
  sed "s/$generator/other/g" "$eager_dir/gen_config_keys/dune" >"$TMP/other" &&
    mv "$TMP/other" "$eager_dir/gen_config_keys/dune" &&
    git_q mv "arrayjit/lib/gen_config_keys/$generator.ml" arrayjit/lib/gen_config_keys/other.ml &&
    git_q commit -qam other-copy-owner || exit 2
  printf '(* reader comment *)\n' >>"$reader"
  affected --referenced-only HEAD
  expect 'a comment copied into another generator reaches utils' 0 \
    @consumers/runtest-source @consumers/runtest-copy @consumers/runtest-linked
  export OCANNL_TOOL_AFFECTED_PROBE=0
fi

if harness_leg 'comment-only library reach and merge plan'; then
  mkdir -p "$repo/comment_ranked" "$repo/test/training" || exit 2
  for i in $(seq 1 32); do
    printf '(test (name uses_%s) (modules uses_%s) (libraries core))\n' "$i" "$i" >>"$repo/comment_ranked/dune"
    printf 'let () = ignore Core.H.used\n' >"$repo/comment_ranked/uses_$i.ml"
    : >"$repo/comment_ranked/uses_$i.expected"
  done
  printf 'let () = ignore Core.H.unused\n' >"$repo/comment_ranked/uses_32.ml"
  cat >>"$repo/comment_ranked/dune" <<'DUNE'
(rule (target scan_mli.actual) (deps %{project_root}/lib/helper.mli) (action (with-stdout-to %{target} (echo mli))))
(rule (alias runtest-scan_mli) (action (diff scan_mli.expected scan_mli.actual)))
DUNE
  : >"$repo/comment_ranked/scan_mli.expected"
  cat >"$repo/test/training/dune" <<'DUNE'
(rule (target fixture.actual) (action (with-stdout-to %{target} (run %{exe:../../t2/gen.exe} train))))
(rule (alias train-fixture) (action (diff fixture.expected fixture.actual)))
DUNE
  : >"$repo/test/training/fixture.expected"
  cp "$HERE/ci-shard.sh" "$HERE/merge-build-check.sh" "$HERE/merge-build-check-linux-scripts.pl" \
    "$HERE/merge-build-check-cache-key.pl" "$HERE/merge-build-check-cache-io.pl" \
    "$HERE/owed-run.sh" "$repo/tools/" || exit 2
  # Use real Dune with an empty shell harness manifest.
  printf 'exit 0\n' >"$repo/tools/test-harnesses.sh"
  comment_ignore=.git
  comment_ignore+=ignore
  printf '/_build/\n' >>"$repo/$comment_ignore"
  printf 'val used : int\nval unused : int\n' >"$repo/lib/helper.mli"
  git_q add "$comment_ignore" comment_ranked test/training tools lib/helper.mli &&
    git_q commit -qm comment-base || exit 2
  comment_base=$(git_q rev-parse HEAD) || exit 2
  printf '\n(* A note, "quoted". *)\n' >>"$repo/lib/helper.ml"
  printf '(** Interface note. *)\n' >>"$repo/lib/helper.mli"
  printf 'Edited Markdown.\n' >"$repo/docs/notes.md"
  git_q commit -qam comment-head || exit 2
  comment_head=$(git_q rev-parse HEAD) || exit 2
  comment_alias=@comment_ranked/runtest-uses_1
  comment_train=@test/training/train-fixture
  comment_reason='library edits change only comments or blank lines. Compile and scans cover link-only reach.'

  affected "$comment_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF "affected: link-only: $comment_alias" "$err" &&
     grep -qxF "affected: link-only: $comment_train" "$err" &&
     grep -qxF "$comment_alias" "$out" && grep -qxF "$comment_train" "$out"; then
    report 0 'a comment-only library diff with Markdown keeps its wide diagnostic list and has verdict ok'
  else report 1 'a comment-only library diff with Markdown keeps its wide diagnostic list and has verdict ok' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$comment_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF '@t2/runtest-scan' "$out" &&
     ! grep -qxF "$comment_alias" "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'prepush keeps the scan and drops link-only tests and training'
  else report 1 'prepush keeps the scan and drops link-only tests and training' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  comment_records=$TMP/comment-owed.git
  git init -q --bare "$comment_records" || exit 2
  comment_plan() {
    rc=0
    (cd "$repo" && OCANNL_TOOL_OWED_RUN_URL="$comment_records" \
      OCANNL_TOOL_MERGE_BUILD_REACH_CACHE="$TMP/comment-reach" \
      bash tools/merge-build-check.sh --plan --base "$comment_base") >"$out" 2>"$err" || rc=$?
  }
  for comment_query in cold cached; do
    comment_plan
    comment_plan_label="the $comment_query merge plan prints the comment-only reason and owes no run"
    if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$out" &&
       grep -qxF "merge-build-check: tests tier: comment-only reason: $comment_reason" "$out" &&
       { [ "$comment_query" = cold ] || grep -qxF 'merge-build-check: tests plan: reused cached reach' "$out"; }; then
      report 0 "$comment_plan_label"
    else report 1 "$comment_plan_label" "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi
  done

  # The unchanged definition disappears through two added delimiters. The other
  # edits still match the allowlist, so only the delimiter reading can keep this wide.
  printf '(*\nlet used = 1\n*)\nlet unused = 2\n' >"$repo/lib/helper.ml"
  affected --referenced-only "$comment_base"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF "$comment_alias" "$out" && ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'commenting out an unchanged definition keeps the first tier cross-cutting'
  else report 1 'commenting out an unchanged definition keeps the first tier cross-cutting' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q checkout -q -- lib/helper.ml || exit 2
  printf 'let quoted = {%%fixture_payload|before\nafter|}\n' >>"$repo/lib/helper.ml"
  git_q commit -qam quoted-base || exit 2
  printf 'let used = 1\nlet unused = 2\n\n(* A note, "quoted". *)\nlet quoted = {%%fixture_payload|before\n\nafter|}\n' >"$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'a blank line added inside a quoted extension keeps ordinary cross-cutting reach'
  else report 1 'a blank line added inside a quoted extension keeps ordinary cross-cutting reach' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q reset -q --hard "$comment_head" || exit 2
  cat >"$repo/lib/helper.ml" <<'ML'
(* Example item: {%%fixture.item|*)
|} Before the quoted extension. *)
let used = ignore {%fixture.payload tag|a bare |} and a literal (*
let unused = 0
*) close neither the extension nor an OCaml comment|tag}; 1
let unused = 2
let example = "{ABC|"
ML
  git_q commit -qam tagged-quoted-base || exit 2
  perl -pi -e 's/^\*\) close/\n*) close/' "$repo/lib/helper.ml"
  affected --referenced-only HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF "$comment_alias" "$out" && ! grep -qxF '@comment_ranked/runtest-uses_32' "$out" &&
     ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'a blank payload line after a literal let in a tagged extension reaches its named definition'
  else report 1 'a blank payload line after a literal let in a tagged extension reaches its named definition' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q checkout -q -- lib/helper.ml || exit 2
  perl -pi -e 's/Before the quoted extension/Near the quoted extension/' "$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF "affected: link-only: $comment_alias" "$err"; then
    report 0 'a comment beside a quoted extension keeps the compile-and-scans fallback'
  else report 1 'a comment beside a quoted extension keeps the compile-and-scans fallback' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  quote_uncertainty() { # LABEL FROM TO
    local label=$1 mutant_label="negative control: $1"
    git_q commit -qam uncertain-quote || exit 2
    perl -pi -e 's/\bbefore\b/after/' "$repo/lib/helper.ml"
    affected HEAD
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
       grep -qxF "$comment_alias" "$out" && ! grep -q '^affected: comment-only reason:' "$err"; then
      report 0 "$label"
    else report 1 "$label" "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi
    if run_affected_mutant "$mutant_label" "$2" "$3" HEAD; then # anchors: from the caller
      if ! alias_reader_completed; then
        report_mutant 2 "$mutant_label" "exit $rc, trailer $verdict; $(head -n 4 "$err")"
      elif [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
           grep -qxF "affected: comment-only reason: $comment_reason" "$err"; then
        report_mutant 0 "$mutant_label"
      else report_mutant 1 "$mutant_label" "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi
    fi
    git_q reset -q --hard "$comment_head" || exit 2
  }

  git_q reset -q --hard "$comment_head" || exit 2
  cat >>"$repo/lib/helper.ml" <<'ML'
let quoted = {é|(*
before
*)|é}
ML
  quote_uncertainty 'a payload edit under a non-ASCII opener keeps ordinary reach' '        $lex->{uncertain} = 1;' ''

  # The marker already treats the unterminated payload as code. A nearby edit
  # outside the span isolates the missing-closer guard.
  cat >>"$repo/lib/helper.ml" <<'ML'
(* before *)
let quoted = {%fixture.payload|unfinished
ML
  quote_uncertainty 'a comment edit beside a missing quote closer keeps ordinary reach' '          $lex->{uncertain} = 1 if $lex;' ''

  cat >>"$repo/lib/helper.ml" <<'ML'
let render' c s = String.make 1 c ^ s
let quoted = render' '"' "(*
before
*)"
ML
  git_q commit -qam apostrophe-base || exit 2
  perl -pi -e 's/^before$/after/' "$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && ! grep -q '^affected: comment-only reason:' "$err"; then
    report 0 'a primed identifier before a character literal still leaves the string payload as code'
  else report 1 'a primed identifier before a character literal still leaves the string payload as code' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  git_q reset -q --hard "$comment_head" &&
    git_q config --local core.autocrlf true || exit 2
  perl -pi -e 'binmode ARGVOUT; s/A note/A revised note/; s/\r?\n/\r\n/' "$repo/lib/helper.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF "affected: link-only: $comment_alias" "$err"; then
    report 0 'a comment change in a CRLF worktree matches the LF Git patch'
  else report 1 'a comment change in a CRLF worktree matches the LF Git patch' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi
  git_q config --local --unset core.autocrlf || exit 2

  # Mixed changes (gh-ocannl-2733): each comment-only library module excludes its
  # own link-only reach and train- attribution whatever else changed, while
  # other changed paths and data reads keep their ordinary reach.
  # 1. t2849 shape: comment-only library .mli + non-module, non-.md config file + Markdown.
  git_q reset -q --hard "$comment_base" || exit 2
  printf '(** Mixed-change interface note. *)\n' >>"$repo/lib/helper.mli"
  printf 'mixed_config = true\n' >>"$repo/cfg/base.cfg"
  printf 'Edited Markdown beside config.\n' >"$repo/docs/notes.md"
  git_q commit -qam mixed-comment-config || exit 2
  affected "$comment_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $comment_reason" "$err" &&
     grep -qxF '@comment_ranked/runtest-scan_mli' "$out" &&
     grep -qxF '@t3/runtest-cfgread' "$out" &&
     grep -qxF "affected: link-only: $comment_alias" "$err" &&
     grep -qxF "affected: link-only: $comment_train" "$err"; then
    report 0 'a comment-only library .mli beside a non-Markdown config file is not cross-cutting'
  else report 1 'a comment-only library .mli beside a non-Markdown config file is not cross-cutting' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$comment_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF '@t3/runtest-cfgread' "$out" &&
     grep -qxF '@comment_ranked/runtest-scan_mli' "$out" &&
     grep -qxF '@t2/runtest-scan' "$out" &&
     ! grep -qxF "$comment_alias" "$out" &&
     ! grep -qxF "$comment_train" "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'prepush for a mixed comment-only .mli + config keeps config/scan reach and drops train-'
  else report 1 'prepush for a mixed comment-only .mli + config keeps config/scan reach and drops train-' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  comment_plan
  if [ "$rc" = 0 ] && grep -qxF 'ship-pr-merge-plan: nothing-owed' "$out" &&
     grep -qxF "merge-build-check: tests tier: comment-only reason: $comment_reason" "$out"; then
    report 0 'the merge plan for a mixed comment-only .mli + config owes no run or train-'
  else report 1 'the merge plan for a mixed comment-only .mli + config owes no run or train-' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  # Negative control for t2849 shape: adding one code line to lib/helper.mli restores
  # cross-cutting reach and train- attribution.
  printf 'val extra : int\n' >>"$repo/lib/helper.mli"
  git_q commit -qam mixed-code-config || exit 2
  affected "$comment_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     ! grep -q '^affected: comment-only reason:' "$err" &&
     grep -q '^affected: CROSS-CUTTING reason: lib/helper\.mli (' "$err"; then
    report 0 'negative control: one code line in the mixed .mli restores cross-cutting reach'
  else report 1 'negative control: one code line in the mixed .mli restores cross-cutting reach' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$comment_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && grep -qxF "test-run: prepush: train: $comment_train" "$err"; then
    report 0 'negative control: one code line in the mixed .mli refuses prepush and attributes train-'
  else report 1 'negative control: one code line in the mixed .mli refuses prepush and attributes train-' "exit $rc; $(tail -n 6 "$err")"; fi

  comment_plan
  if [ "$rc" = 0 ] && grep -q '^ship-pr-merge-plan: unadmitted .*runtest' "$out" &&
     grep -q "ship-pr-merge-plan: unadmitted .*$comment_train" "$out"; then
    report 0 'negative control: one code line in the mixed .mli owes runtest and train- in merge plan'
  else report 1 'negative control: one code line in the mixed .mli owes runtest and train- in merge plan' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  # 2. Mixed library change: comment-only edit in wide library (core) plus a real code
  # edit in a separate narrow library (leaf) keeps leaf's direct (-open Leaf on t_leaf)
  # and genuine link-only (ta, tb) reach while excluding core's comment-only link-only
  # reach and train-.
  git_q reset -q --hard "$comment_base" || exit 2
  printf 'let a = 1\nlet b = 2\n' >"$repo/lib/leaf.ml"
  printf 'let () = ()\n' >"$repo/t1/ta.ml"
  printf 'let () = ()\n' >"$repo/t1/tb.ml"
  git_q commit -qam mixed-two-libs-base || exit 2
  two_libs_base=$(git_q rev-parse HEAD) || exit 2
  printf '(** Wide library comment-only edit. *)\n' >>"$repo/lib/helper.mli"
  printf 'let a = 10\nlet b = 2\n' >"$repo/lib/leaf.ml"
  git_q commit -qam mixed-two-libs-head || exit 2
  mixed_two_reason='comment-only library edit(s) (lib/helper.mli) add no link-only reach. Compile and scans cover their link-only reach.'
  affected "$two_libs_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF "affected: comment-only reason: $mixed_two_reason" "$err" &&
     grep -qxF 'affected: link-only: @t1/runtest-ta' "$err" &&
     grep -qxF 'affected: link-only: @t1/runtest-tb' "$err" &&
     grep -qxF '@t1/runtest-t_leaf' "$out" &&
     grep -qxF '@t1/runtest-ta' "$out" &&
     grep -qxF '@t1/runtest-tb' "$out"; then
    report 0 'a comment-only wide library beside a narrow library code edit is not cross-cutting'
  else report 1 'a comment-only wide library beside a narrow library code edit is not cross-cutting' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  affected --referenced-only "$two_libs_base..HEAD"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF '@t1/runtest-t_leaf' "$out" &&
     ! grep -qxF '@t1/runtest-ta' "$out" &&
     ! grep -qxF '@t1/runtest-tb' "$out"; then
    report 0 '--referenced-only ranks t_leaf first-tier while leaving ta and tb link-only'
  else report 1 '--referenced-only ranks t_leaf first-tier while leaving ta and tb link-only' "exit $rc, trailer $verdict; $(cat "$out")"; fi

  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since "$two_libs_base..HEAD" --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF '@t1/runtest-t_leaf' "$out" &&
     grep -qxF '@t1/runtest-ta' "$out" &&
     grep -qxF '@t1/runtest-tb' "$out" &&
     ! grep -qxF "$comment_alias" "$out" &&
     ! grep -qxF "$comment_train" "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'prepush keeps the narrow library direct and link-only tests and drops the comment-only wide library reach'
  else report 1 'prepush keeps the narrow library direct and link-only tests and drops the comment-only wide library reach' "exit $rc; $(cat "$out"); $(tail -n 4 "$err")"; fi

  # 3. Same-library mixed change: comment-only lib/core.ml (sorts first) beside a real
  # code edit in lib/helper.ml still stays cross-cutting and blames lib/helper.ml.
  git_q reset -q --hard "$comment_base" || exit 2
  printf '\n(* Same-library comment-only edit. *)\n' >>"$repo/lib/core.ml"
  printf 'let used = 1\nlet unused = 3\n' >"$repo/lib/helper.ml"
  affected "$comment_base"
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     ! grep -q '^affected: comment-only reason:' "$err" &&
     grep -q '^affected: CROSS-CUTTING reason: lib/helper\.ml (' "$err"; then
    report 0 'a comment-only sibling in the same library does not mask or take blame for a real code edit'
  else report 1 'a comment-only sibling in the same library does not mask or take blame for a real code edit' "exit $rc, trailer $verdict; $(head -n 4 "$err")"; fi

  # 4. An owner whose own code is not all known (-open Leaf on t1/t_leaf) still drops
  # into comment-only link-only reach when its linked library only changed comments.
  git_q reset -q --hard "$comment_base" || exit 2
  printf '\n(* Leaf comment-only edit. *)\n' >>"$repo/lib/leaf.ml"
  affected "$comment_base" --why @t1/runtest-t_leaf
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] &&
     grep -qxF 'affected: link-only: @t1/runtest-t_leaf' "$err" &&
     grep -qF 'affected: why @t1/runtest-t_leaf: LINK-ONLY: printed last' "$err"; then
    report 0 'an unknown-code owner (-open) stays link-only for a comment-only edit to its library'
  else report 1 'an unknown-code owner (-open) stays link-only for a comment-only edit to its library' "exit $rc, trailer $verdict; $(tail -n 8 "$err")"; fi
fi

if harness_leg 'runner entry'; then
  rc=0
  (cd "$TMP" && "$repo/tools/test-run.sh" affected --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'tools/test-run.sh affected runs the helper at the repository root' 0 $reached_by_core
  mkdir -p "$TMP/decoy/tools" || exit 2
  rc=0
  (cd "$repo" && CDPATH="$TMP/decoy" tools/test-run.sh affected --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
  # shellcheck disable=SC2086
  expect 'tools/test-run.sh affected, run by a relative path, ignores CDPATH' 0 $reached_by_core
  rc=0
  (cd "$TMP" && SHIM_LOCK_PROBE=$TMP/lock-probe PATH="$TMP/shim:$PATH" "$repo/tools/test-run.sh" affected --files lib/helper.ml) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && [ "$(sort -u "$TMP/lock-probe")" = held ]; then
    report 0 'the worktree lock is held while affected'"'"'s dune runs, so a run starting then refuses'
  else report 1 'the worktree lock is held while affected'"'"'s dune runs, so a run starting then refuses' "exit $rc; probe: $(cat "$TMP/lock-probe" 2>&1)"; fi
  lock=$("$repo/tools/test-run.sh" paths lock) || exit 2
  mkdir -p "$(dirname "$lock")" || exit 2
  # Hold the worktree's run lock as a run would, until the release fifo is
  # written. The holder answers on the ready fifo once it holds the lock (or
  # failed to), and the read blocks until it does: no timed polling.
  mkfifo "$TMP/release" "$TMP/ready" || exit 2
  perl -e 'use Fcntl ":flock";
    my $fh; my $ok = open($fh, ">>", $ARGV[0]) && flock($fh, LOCK_EX);
    open my $ready, ">", $ARGV[1] or exit 1; print $ready ($ok ? "held\n" : "failed\n"); close $ready;
    exit 1 unless $ok;
    open my $r, "<", $ARGV[2]; <$r>;' "$lock" "$TMP/ready" "$TMP/release" &
  holder=$!
  state=
  read -r state <"$TMP/ready" || state=
  rc=0
  if [ "$state" = held ]; then
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --files lib/helper.ml) >"$out" 2>"$err" || rc=$?
    echo >"$TMP/release"
  else
    rc=holder-$state
  fi
  wait "$holder"
  if [ "$rc" = 2 ] && [ ! -s "$out" ] && grep -q "a run or query holds this worktree's lock" "$err"; then
    report 0 'tools/test-run.sh affected refuses while a run holds the worktree'
  else report 1 'tools/test-run.sh affected refuses while a run holds the worktree' "exit $rc; $(cat "$out" "$err")"; fi
fi

# The full run, on the dune fixture: a module source no stanza lists that a
# harness declares is mapped to those legs, not UNMAPPED, and the aliases are
# what they are without the harness legs.
if harness_leg 'harness legs in the full run'; then
  mkdir -p "$repo/stubs" "$repo/stubs2" || exit 2
  cat >"$repo/tools/test-harnesses.sh" <<'STUB'
#!/usr/bin/env bash
[ "$*" = --list ] || exit 2
echo tools/test-h.sh
STUB
  printf '#!/usr/bin/env bash\n# Harness h.\n# affected-reads: stubs/* --only %s\n' "'^1:'" >"$repo/tools/test-h.sh"
  printf 'val x : int\n' >"$repo/stubs/s.mli"
  printf 'val x : int\n' >"$repo/stubs2/s.mli"
  affected --files stubs/s.mli
  if [ "$rc" = 0 ] && ! grep -q 'UNMAPPED' "$err" && grep -qxF "affected: harness: tools/test-h.sh --only '^1:'" "$err"; then
    report 0 'a module source no stanza lists that a harness declares is mapped to its legs, exit 0'
  else report 1 'a module source no stanza lists that a harness declares is mapped to its legs, exit 0' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  affected --files stubs2/s.mli
  if [ "$rc" = 3 ] && grep -q 'UNMAPPED: stubs2/s.mli' "$err" && ! grep -q 'affected: harness:' "$err"; then
    report 0 'one no harness reads stays UNMAPPED, exit 3'
  else report 1 'one no harness reads stays UNMAPPED, exit 3' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  affected --files lib/helper.ml
  # shellcheck disable=SC2086
  expect 'the aliases are unchanged by the harness legs' 0 $reached_by_core
  # The closing summary counts the harness commands (gh-ocannl-1929), and says
  # nothing of them for a change reaching none (an `.ml` no harness reads).
  hs_label='the closing summary counts the harness commands, and names none for a change reaching no harness'
  hs_none=$(grep -c 'harness' "$err")
  hs_summary() { sed -n '/^affected: [0-9]* alias(es) from /p' "$err"; }
  hs_plain=$(hs_summary)
  affected --files stubs/s.mli lib/helper.ml
  if [ "$hs_none" = 0 ] && [ -n "$hs_plain" ] && [ "$(grep -c '^affected: harness: ' "$err")" = 1 ] &&
     [ "$(hs_summary)" = "${hs_plain/ 1 changed path(s)/ 2 changed path(s)}, and 1 harness command(s), named above" ]; then
    report 0 "$hs_label"
  else report 1 "$hs_label" "an .ml alone: $hs_none harness line(s), summary [$hs_plain]; with a declared stub: $(tr '\n' '|' <"$err")"; fi
  hs_label='negative control: a summary that does not count the harness commands loses the count'
  if run_affected_mutant "$hs_label" '$n_harness++ if $f eq "harness-cmds";' '' --files stubs/s.mli lib/helper.ml; then
    if [ "$rc" = 0 ] && [ "$(hs_summary)" = "${hs_plain/ 1 changed path(s)/ 2 changed path(s)}" ]; then report_mutant 0 "$hs_label"
    else report_mutant 1 "$hs_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
  affected --harnesses --files stubs/s.mli
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = "tools/test-h.sh --only '^1:'" ]; then
    report 0 '--harnesses prints the command on stdout instead of the aliases'
  else report 1 '--harnesses prints the command on stdout instead of the aliases' "exit $rc; [$(tr '\n' '|' <"$out")]"; fi
  # Through the public entry: no dune on PATH (this fixture has no
  # tools/opam-env.sh to find one), and a run holding the worktree's lock.
  nodune_path=
  IFS=: read -r -a path_dirs <<<"$PATH"
  for d in "${path_dirs[@]}"; do [ -x "$d/dune" ] || nodune_path=${nodune_path:+$nodune_path:}$d; done
  rc=0
  (cd "$TMP" && PATH=$nodune_path "$repo/tools/test-run.sh" affected --harnesses --files stubs/s.mli) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = "tools/test-h.sh --only '^1:'" ]; then
    report 0 'tools/test-run.sh affected --harnesses needs no dune'
  else report 1 'tools/test-run.sh affected --harnesses needs no dune' "exit $rc; [$(tr '\n' '|' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  h_self=$(printf 'tools/test-h.sh\ttools/test-h.sh\tself\t-\t-\t-')
  rc=0
  (cd "$TMP" && PATH=$nodune_path "$repo/tools/test-run.sh" affected --harness-census) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && grep -qxF -- "$h_self" "$out"; then report 0 'nor does --harness-census'
  else report 1 'nor does --harness-census' "exit $rc; [$(tr '\n' '|' <"$out")]; $(tr '\n' '|' <"$err")"; fi
  rc=0
  (cd "$TMP" && PATH=$nodune_path "$repo/tools/test-run.sh" affected --files stubs/s.mli) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 2 ] && grep -q 'dune not found' "$err"; then report 0 'while the alias query without one is refused'
  else report 1 'while the alias query without one is refused' "exit $rc; $(tr '\n' '|' <"$err")"; fi
  lock=$("$repo/tools/test-run.sh" paths lock) || exit 2
  mkdir -p "$(dirname "$lock")" "$TMP/hlock" || exit 2
  mkfifo "$TMP/hlock/release" "$TMP/hlock/ready" || exit 2
  perl -e 'use Fcntl ":flock";
    my $fh; my $ok = open($fh, ">>", $ARGV[0]) && flock($fh, LOCK_EX);
    open my $ready, ">", $ARGV[1] or exit 1; print $ready ($ok ? "held\n" : "failed\n"); close $ready;
    exit 1 unless $ok;
    open my $r, "<", $ARGV[2]; <$r>;' "$lock" "$TMP/hlock/ready" "$TMP/hlock/release" &
  holder=$!
  state=
  read -r state <"$TMP/hlock/ready" || state=
  rc=0 rc2=0 rc3=0
  if [ "$state" = held ]; then
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --harness-census=tools/test-h.sh) >"$TMP/hlock/census" 2>&1 || rc3=$?
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --harnesses --files stubs/s.mli) >"$out" 2>"$err" || rc=$?
    (cd "$TMP" && "$repo/tools/test-run.sh" affected --files stubs/s.mli) >/dev/null 2>"$TMP/hlock/err" || rc2=$?
    echo >"$TMP/hlock/release"
  else
    rc=holder-$state
  fi
  wait "$holder"
  if [ "$rc3" = 0 ] && grep -qxF -- "$h_self" "$TMP/hlock/census"; then report 0 '--harness-census=MEMBER runs while a run holds the worktree too'
  else report 1 '--harness-census=MEMBER runs while a run holds the worktree too' "exit $rc3; $(tr '\n' '|' <"$TMP/hlock/census")"; fi
  rm -rf "${TMP:?}/hlock"
  if [ "$rc" = 0 ] && [ "$(cat "$out")" = "tools/test-h.sh --only '^1:'" ] && [ "$rc2" = 2 ]; then
    report 0 'tools/test-run.sh affected --harnesses runs while a run holds the worktree, the alias query refusing'
  else report 1 'tools/test-run.sh affected --harnesses runs while a run holds the worktree, the alias query refusing' "exit $rc, alias query $rc2; $(tr '\n' '|' <"$err")"; fi
  # The mutant must report this stub as UNMAPPED, rather than fail for another reason.
  stub_label='negative control: the harness reading it is what keeps that stub from UNMAPPED'
  if run_affected_mutant "$stub_label" 'unless (!@ix && $harness_read{$p}) {' 'unless (0) {' --files stubs/s.mli; then
    if [ "$rc" = 3 ] && grep -qF 'UNMAPPED: stubs/s.mli' "$err"; then report_mutant 0 "$stub_label"
    else report_mutant 1 "$stub_label" "mutant exit $rc; $(tr '\n' '|' <"$err")"; fi
  fi
fi

if harness_leg 'first tier and default list in one ask'; then
  # One --for-prepush ask gives what the two did (gh-ocannl-3300): the leading
  # aliases its `first-tier` line counts, and the verdict there, are
  # --referenced-only's list and trailer, for a cross-cutting default list with
  # a narrow first tier and with a wide one. An incomplete list has no such line.
  ft_label='one --for-prepush ask gives the lists and verdicts of a default and a --referenced-only ask'
  ft_detail= ft_narrow=(lib/core.ml lib/leaf.ml lib/stubbed.ml lib/myppx.ml)
  for ft_want in ok cross-cutting; do
    ft_files=("${ft_narrow[@]}")
    [ "$ft_want" = ok ] || ft_files=(dune-project)
    affected --referenced-only --files "${ft_files[@]}"
    trailer
    cp "$out" "$TMP/ft-tier"; ft_tier=$verdict/$rc
    affected --files "${ft_files[@]}"
    trailer
    cp "$out" "$TMP/ft-list"; ft_list=$verdict/$rc
    affected --for-prepush --files "${ft_files[@]}"
    trailer
    ft_line=$(grep '^affected: first-tier ' "$err")
    { [ "$ft_list" = cross-cutting/0 ] && [ "$ft_list" = "$verdict/$rc" ] && [ "$ft_tier" = "$ft_want/0" ] &&
      [ "$ft_line" = "affected: first-tier count=$(wc -l <"$TMP/ft-tier" | tr -d ' ') verdict=$ft_want" ] &&
      [ -s "$TMP/ft-tier" ] && cmp -s "$TMP/ft-list" "$out" &&
      head -n "$(wc -l <"$TMP/ft-tier")" "$out" | cmp -s - "$TMP/ft-tier"; } ||
      ft_detail="${ft_files[*]}: two asks gave $ft_list and $ft_tier, one gave $verdict/$rc and '$ft_line' (want $ft_want); $(tail -n 5 "$err" | tr '\n' '|')"
  done
  affected --for-prepush --files nowhere/ghost.ml
  trailer
  { [ "$rc/$verdict" = 3/incomplete ] && grep -qF 'affected: UNMAPPED: nowhere/ghost.ml' "$err" &&
    ! grep -q '^affected: first-tier ' "$err"; } ||
    ft_detail="incomplete: exit $rc, trailer $verdict; $(tail -n 5 "$err" | tr '\n' '|')"
  if [ -z "$ft_detail" ]; then report 0 "$ft_label"; else report 1 "$ft_label" "$ft_detail"; fi
  ft_label='negative control: a first tier judged by the whole list reads cross-cutting'
  if run_affected_mutant "$ft_label" \
      'verdict($n_first, $n_first, $n_all, 0)' 'verdict($n_first, $n_verdict_listed, $n_all, 0)' \
      --for-prepush --files "${ft_narrow[@]}"; then
    if alias_reader_completed && [ "$rc" = 0 ] && grep -q '^affected: first-tier count=[0-9]* verdict=cross-cutting$' "$err"; then report_mutant 0 "$ft_label"
    else report_mutant 1 "$ft_label" "mutant exit $rc; $(tail -n 5 "$err" | tr '\n' '|')"; fi
  fi
  # prepush leaves off a slow- alias whose directory a targets file cannot
  # spell, and a change reaching it still gets its list: a narrow default list,
  # a narrow first tier and a wide one.
  ft_label='prepush plans a change reaching an alias no targets file can name, in every form of list'
  ft_detail=
  # The stub prepush asks for harnesses is no part of the change.
  printf 'exit 0\n' >"$repo/tools/test-harnesses.sh" && git_q add -A && git_q commit -qm harnesses &&
    mkdir -p "$repo/tests,extra" || exit 2
  cat >"$repo/tests,extra/dune" <<'DUNE'
(rule
 ; ocannl-backend: cc -- CPU rule in a comma-named directory
 (alias slow-comma)
 (action (progn)))
DUNE
  git_q add -A || exit 2
  for ft_case in 'ok||0' 'cross-cutting|ok|0' 'cross-cutting|cross-cutting|2'; do
    IFS='|' read -r ft_list ft_tier ft_rc <<<"$ft_case"
    case $ft_list/$ft_tier in
      cross-cutting/ok) for ft_file in "${ft_narrow[@]}"; do printf 'let ft_added = 1\n' >>"$repo/$ft_file"; done ;;
      cross-cutting/cross-cutting) printf '; changed\n' >>"$repo/dune-project" ;;
    esac
    rc=0
    (cd "$repo" && tools/test-run.sh prepush --since HEAD --list --or-first-tier) >"$out" 2>"$err" || rc=$?
    { [ "$rc" = "$ft_rc" ] && grep -qxF "affected: verdict=$ft_list" "$err" &&
      [ "$(sed -n 's/^test-run: prepush: first-tier verdict=//p' "$err")" = "$ft_tier" ] &&
      grep -qxF 'test-run: prepush: slow: @tests,extra/slow-comma' "$err" && ! grep -qF slow-comma "$out"; } ||
      { ft_detail="$ft_case: exit $rc; $(tail -n 12 "$err" | tr '\n' '|')"; break; }
  done
  if [ -z "$ft_detail" ]; then report 0 "$ft_label"; else report 1 "$ft_label" "$ft_detail"; fi
fi

# From here on the reader has its probe: small projects of their own.
unset OCANNL_TOOL_AFFECTED_PROBE
if harness_leg 'targets-out and slow- alias backends'; then
  repo=$TMP/targets-slow-project
  mkdir -p "$repo/tools" "$repo/lib" "$repo/tests" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  stage_runner "$HERE/test-run.sh" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  (cd "$repo/lib" && printf '(library (name slow_core) (modules slow_core))\n' >dune)
  printf 'let used = 1\nlet other = 2\n' >"$repo/lib/slow_core.ml"
  cat >"$repo/tests/dune" <<'DUNE'
(test (name direct_run) (modules direct_run) (libraries slow_core))
(test (name link_run) (modules link_run) (libraries slow_core))
(executable (name ship_arm_runner) (modules ship_arm_runner) (libraries slow_core))
(rule
 (alias slow-tune_ship_arm)
 (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 (alias train-ship_arm)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 (alias slow-env_nested)
 (deps (:cfg (env_var OCANNL_BACKEND)))
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: cc -- CPU pinned slow rule
 (alias slow-cc_only)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: none -- links no backend at run time
 (alias slow-none_only)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: hip, cuda -- AMD and NVIDIA GPU backends
 (alias slow-multi_gpu)
 (action (run %{exe:ship_arm_runner.exe})))
(executable
 ; ocannl-backend: hip -- wrong stanza must be ignored when rule declares backend
 (name rule_beats_exe)
 (modules rule_beats_exe)
 (libraries slow_core))
(rule
 ; ocannl-backend: metal -- rule owns the backend declaration
 (alias slow-rule_beats_exe)
 (action (run %{exe:rule_beats_exe.exe})))
(executable
 ; ocannl-backend: hip -- wrong stanza alone must never supply a backend
 (name exe_only_unreadable)
 (modules exe_only_unreadable)
 (libraries slow_core))
(rule
 (alias slow-exe_only_unreadable)
 (action (run %{exe:exe_only_unreadable.exe})))
(alias
 (name slow-agg_widen)
 (deps
  (alias slow-none_only)
  (alias slow-tune_ship_arm)))
(rule
 ; ocannl-backend: cc -- combined with alias stanza deps below
 (alias slow-rule_plus_alias)
 (action (run %{exe:ship_arm_runner.exe})))
(alias
 (name slow-rule_plus_alias)
 (deps
  (alias slow-multi_gpu)))
(alias
 (name slow-agg_file_dep)
 (deps
  (alias slow-cc_only)
  agg_note.txt))
(alias
 (name slow-agg_with_include)
 (deps
  (alias slow-cc_only)
  (:include agg_deps.sexp)))
(alias
 (name slow-agg_env_var)
 (deps
  (alias slow-cc_only)
  (env_var OCANNL_BACKEND)))
(alias
 (name slow-agg_universe)
 (deps
  (alias slow-cc_only)
  (universe)))
(alias
 (name slow-agg_sandbox)
 (deps
  (alias slow-cc_only)
  (sandbox always)))
(rule
 ; ocannl-backend: cc -- enabled_if stanza must report unknown
 (alias slow-enabled_if)
 (enabled_if true)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 (alias slow-undeclared)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: metl -- typo in backend vocabulary
 (alias slow-bad_marker)
 (action (run %{exe:ship_arm_runner.exe})))
(rule
 ; ocannl-backend: cc -- contradictory with env_var declaration
 (alias slow-both_decl)
 (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:ship_arm_runner.exe})))
(executable (name link_slow) (modules link_slow) (libraries slow_core))
(rule
 (alias slow-link_only_any)
 (deps (env_var OCANNL_BACKEND))
 (action (run %{exe:link_slow.exe})))
DUNE
  for f in direct_run ship_arm_runner rule_beats_exe exe_only_unreadable; do
    printf 'let () = ignore Slow_core.used\n' >"$repo/tests/$f.ml"
  done
  for f in link_run link_slow; do
    printf 'let () = ignore Slow_core.other\n' >"$repo/tests/$f.ml"
  done
  : >"$repo/tests/agg_note.txt"
  printf '(agg_note.txt)\n' >"$repo/tests/agg_deps.sexp"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm fixture || exit 2
  printf 'let used = 10\nlet other = 2\n' >"$repo/lib/slow_core.ml"

  # 1. Baseline without --targets-out: stdout stays bare @alias lines, slow- backends on stderr.
  affected HEAD
  cp "$out" "$TMP/ts-base-out"
  direct_aliases=(
    @tests/runtest-direct_run
    @tests/slow-agg_env_var
    @tests/slow-agg_file_dep
    @tests/slow-agg_sandbox
    @tests/slow-agg_universe
    @tests/slow-agg_widen
    @tests/slow-agg_with_include
    @tests/slow-bad_marker
    @tests/slow-both_decl
    @tests/slow-cc_only
    @tests/slow-enabled_if
    @tests/slow-env_nested
    @tests/slow-exe_only_unreadable
    @tests/slow-multi_gpu
    @tests/slow-none_only
    @tests/slow-rule_beats_exe
    @tests/slow-rule_plus_alias
    @tests/slow-tune_ship_arm
    @tests/slow-undeclared
    @tests/train-ship_arm
  )
  all_aliases=(
    "${direct_aliases[@]}"
    @tests/runtest-link_run
    @tests/slow-link_only_any
  )
  expect 'baseline full list includes both direct and link-only aliases as bare operands' 0 "${all_aliases[@]}"
  cat >"$TMP/ts-want-slow" <<'WANT'
affected: slow: @tests/slow-agg_env_var: unknown
affected: slow: @tests/slow-agg_file_dep: unknown
affected: slow: @tests/slow-agg_sandbox: unknown
affected: slow: @tests/slow-agg_universe: unknown
affected: slow: @tests/slow-agg_widen: any
affected: slow: @tests/slow-agg_with_include: unknown
affected: slow: @tests/slow-bad_marker: unknown
affected: slow: @tests/slow-both_decl: unknown
affected: slow: @tests/slow-cc_only: cc
affected: slow: @tests/slow-enabled_if: unknown
affected: slow: @tests/slow-env_nested: any
affected: slow: @tests/slow-exe_only_unreadable: unknown
affected: slow: @tests/slow-link_only_any: any
affected: slow: @tests/slow-multi_gpu: cuda,hip
affected: slow: @tests/slow-none_only: none
affected: slow: @tests/slow-rule_beats_exe: metal
affected: slow: @tests/slow-rule_plus_alias: cc,cuda,hip
affected: slow: @tests/slow-tune_ship_arm: any
affected: slow: @tests/slow-undeclared: unknown
WANT
  grep '^affected: slow: ' "$err" >"$TMP/ts-got-slow" || true
  if cmp -s "$TMP/ts-want-slow" "$TMP/ts-got-slow"; then
    report 0 'every slow- alias reports its declared backend (direct rule, alias-only aggregator, or unknown gate; never name-guessed)'
  else
    report 1 'every slow- alias reports its declared backend (direct rule, alias-only aggregator, or unknown gate; never name-guessed)' \
      "$(diff -u "$TMP/ts-want-slow" "$TMP/ts-got-slow")"
  fi

  # 2. --targets-out writes exactly the direct tier from the same full invocation; stdout is byte-identical.
  tfile=$TMP/ts-direct.targets
  rm -f "$tfile"
  affected --targets-out "$tfile" HEAD
  base_verdict=$verdict
  printf '%s\n' "${direct_aliases[@]}" >"$TMP/ts-want-direct"
  {
    printf '# affected: direct tier (%d alias(es), 2 link-only omitted)\n' "${#direct_aliases[@]}"
    cat "$TMP/ts-want-direct"
  } >"$TMP/ts-want-direct-file"
  if [ "$rc" = 0 ] && cmp -s "$TMP/ts-base-out" "$out" && [ -f "$tfile" ] &&
     cmp -s "$tfile" "$TMP/ts-want-direct-file"; then
    report 0 '--targets-out writes exactly the direct tier while keeping stdout byte-identical to the full list'
  else
    report 1 '--targets-out writes exactly the direct tier while keeping stdout byte-identical to the full list' \
      "exit $rc; file: $(cat "$tfile" 2>&1)"
  fi

  # Select only regular direct aliases even when stdout also lists link-only aliases.
  regular_file=$TMP/ts-regular.targets
  regular_want=$TMP/ts-want-regular
  omitted_want=$TMP/ts-want-omitted
  omitted_got=$TMP/ts-got-omitted
  sed -nE 's~^(@tests/((slow|train)-).*)$~affected: --regular-only: omitted \2 \1~p' \
    "$TMP/ts-want-direct" >"$omitted_want"
  printf '# affected: direct runtest- tier (1 alias(es), 2 link-only omitted, %d non-regular omitted)\n%s\n' \
    "$((${#direct_aliases[@]} - 1))" '@tests/runtest-direct_run' >"$regular_want"
  affected --targets-out "$regular_file" HEAD --regular-only
  grep '^affected: --regular-only: omitted ' "$err" >"$omitted_got" || true
  grep '^affected: slow: ' "$err" >"$TMP/ts-got-slow" || true
  regular_label='--regular-only writes the regular direct tier and names all omitted slow- and train- aliases'
  if alias_reader_completed && [ "$rc" = 0 ] && [ "$verdict" = "$base_verdict" ] &&
     cmp -s "$TMP/ts-base-out" "$out" && cmp -s "$regular_want" "$regular_file" &&
     cmp -s "$omitted_want" "$omitted_got" && cmp -s "$TMP/ts-want-slow" "$TMP/ts-got-slow"; then
    report 0 "$regular_label"
  else
    report 1 "$regular_label" \
      "exit $rc; file: $(cat "$regular_file" 2>&1); omissions: $(diff -u "$omitted_want" "$omitted_got"); stderr: $(tail -n 4 "$err" | tr '\n' '|')"
  fi

  # In this fixture the GPU selection has direct slow aliases and zero regular ones.
  gpu_file=$TMP/ts-gpu.targets
  affected --gpu-gated --targets-out "$gpu_file" HEAD
  gpu_rc=$rc gpu_verdict=$verdict
  cp "$out" "$TMP/ts-gpu-out"
  sed -nE 's~^(@tests/((slow|train)-).*)$~affected: --regular-only: omitted \2 \1~p' \
    "$gpu_file" >"$TMP/ts-gpu-omitted"
  affected --regular-only --gpu-gated --targets-out "$TMP/ts-gpu-regular.targets" HEAD
  grep '^affected: --regular-only: omitted ' "$err" >"$omitted_got" || true
  if [ "$gpu_rc" = 0 ] && alias_reader_completed && [ "$rc" = 0 ] && [ "$verdict" = "$gpu_verdict" ] &&
     grep -qxF '@tests/slow-multi_gpu' "$gpu_file" && cmp -s "$TMP/ts-gpu-out" "$out" &&
     cmp -s "$TMP/ts-gpu-omitted" "$omitted_got" &&
     head -n 1 "$TMP/ts-gpu-regular.targets" | grep -q '^# affected: direct runtest- tier (--gpu-gated; 0 alias(es),' &&
     [ "$(wc -l <"$TMP/ts-gpu-regular.targets")" -eq 1 ]; then
    report 0 '--regular-only applies after --gpu-gated and writes only a header when the regular tier is empty'
  else
    report 1 '--regular-only applies after --gpu-gated and writes only a header when the regular tier is empty' \
      "exit $rc; GPU file: $(cat "$gpu_file" 2>&1); regular file: $(cat "$TMP/ts-gpu-regular.targets" 2>&1); omissions: $(diff -u "$TMP/ts-gpu-omitted" "$omitted_got")"
  fi

  # 3. Existing regular file is replaced atomically; relative path works through test-run.sh affected
  #    including when --targets-out immediately follows --since.
  caller_sub=$TMP/ts-caller-sub
  mkdir -p "$caller_sub" || exit 2
  printf 'stale-content\n' >"$caller_sub/rel.targets"
  rc=0
  (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out rel.targets HEAD) >"$out" 2>"$err" || rc=$?
  rel_ok=1
  if [ "$rc" = 0 ] && cmp -s "$TMP/ts-base-out" "$out" &&
     grep -v '^#' "$caller_sub/rel.targets" | cmp -s - "$TMP/ts-want-direct" &&
     [ ! -e "$repo/rel.targets" ]; then
    rc=0
    (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --since --targets-out rel-since.targets HEAD) >"$out" 2>"$err" || rc=$?
    if [ "$rc" != 0 ] || ! cmp -s "$TMP/ts-base-out" "$out" ||
       ! grep -v '^#' "$caller_sub/rel-since.targets" | cmp -s - "$TMP/ts-want-direct" ||
       [ -e "$repo/rel-since.targets" ]; then
      rel_ok=0
    fi
    rc=0
    (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out=rel-eq.targets HEAD) >"$out" 2>"$err" || rc=$?
    if [ "$rc" != 0 ] || ! cmp -s "$TMP/ts-base-out" "$out" ||
       ! grep -v '^#' "$caller_sub/rel-eq.targets" | cmp -s - "$TMP/ts-want-direct" ||
       [ -e "$repo/rel-eq.targets" ]; then
      rel_ok=0
    fi
  else
    rel_ok=0
  fi
  if [ "$rel_ok" = 1 ]; then
    report 0 'test-run.sh affected resolves relative --targets-out from caller cwd (also after --since and with =) and replaces an existing regular file'
  else
    report 1 'test-run.sh affected resolves relative --targets-out from caller cwd (also after --since and with =) and replaces an existing regular file' \
      "exit $rc; file: $(cat "$caller_sub/rel.targets" "$caller_sub/rel-since.targets" "$caller_sub/rel-eq.targets" 2>&1); stderr: $(tail -n 5 "$err" | tr '\n' '|')"
  fi
  rc=0
  (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out rel-regular.targets HEAD --regular-only) \
    >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] && cmp -s "$TMP/ts-base-out" "$out" &&
     cmp -s "$regular_want" "$caller_sub/rel-regular.targets" && [ ! -e "$repo/rel-regular.targets" ]; then
    report 0 'test-run.sh affected writes a regular-only file relative to the caller'
  else
    report 1 'test-run.sh affected writes a regular-only file relative to the caller' \
      "exit $rc; stderr: $(tail -n 5 "$err" | tr '\n' '|')"
  fi
  # Negative control (self-checked): dropping OCANNL_TOOL_CALLER_PWD resolution writes
  # into repo root instead of caller cwd when invoked from the repo root with caller cwd handed in.
  m_cwd_label='negative control: dropping OCANNL_TOOL_CALLER_PWD writes relative --targets-out to repo root instead of caller cwd'
  rm -f "$caller_sub/rel-ctrl.targets" "$repo/rel-ctrl.targets"
  if OCANNL_TOOL_CALLER_PWD="$caller_sub" run_affected_mutant "$m_cwd_label" \
      'if [ -n "${OCANNL_TOOL_CALLER_PWD:-}" ]; then' \
      'if false; then' \
      --cwd "$repo" --targets-out rel-ctrl.targets HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       [ ! -e "$caller_sub/rel-ctrl.targets" ] && [ -f "$repo/rel-ctrl.targets" ]; then
      report_mutant 0 "$m_cwd_label"
    else
      report_mutant 1 "$m_cwd_label" \
        "exit $rc; caller=$(ls -l "$caller_sub/rel-ctrl.targets" 2>&1); repo=$(ls -l "$repo/rel-ctrl.targets" 2>&1)"
    fi
  fi
  rm -f "$caller_sub/rel-ctrl.targets" "$repo/rel-ctrl.targets"
  # Single-parser dune-need handoff: `--targets-out --harnesses` and `--why --harnesses`
  # treat `--harnesses` as the flag operand (still selecting dune / resolving against caller cwd),
  # never as the no-dune `--harnesses` flag.
  rm -f "$caller_sub/--harnesses" "$repo/--harnesses"
  rc=0
  (cd "$caller_sub" && "$repo/tools/test-run.sh" affected --targets-out --harnesses HEAD) >"$out" 2>"$err" || rc=$?
  nodune_path=
  IFS=: read -r -a path_dirs <<<"$PATH"
  for d in "${path_dirs[@]}"; do [ -x "$d/dune" ] || nodune_path=${nodune_path:+$nodune_path:}$d; done
  nd_rc=0
  (cd "$caller_sub" && PATH="$nodune_path" "$repo/tools/test-run.sh" affected --targets-out --harnesses HEAD) \
    >"$TMP/ts-nd.out" 2>"$TMP/ts-nd.err" || nd_rc=$?
  nd_why_rc=0
  (cd "$caller_sub" && PATH="$nodune_path" "$repo/tools/test-run.sh" affected --why --harnesses HEAD) \
    >"$TMP/ts-nd-why.out" 2>"$TMP/ts-nd-why.err" || nd_why_rc=$?
  if [ "$rc" = 0 ] && [ -f "$caller_sub/--harnesses" ] && [ ! -e "$repo/--harnesses" ] &&
     grep -v '^#' "$caller_sub/--harnesses" | cmp -s - "$TMP/ts-want-direct" &&
     [ "$nd_rc" = 2 ] && grep -qF 'test-run: dune not found' "$TMP/ts-nd.err" &&
     [ "$nd_why_rc" = 2 ] && grep -qF 'test-run: dune not found' "$TMP/ts-nd-why.err"; then
    report 0 'test-run.sh affected delegates option parsing to affected-tests.sh so --harnesses operands still select dune'
  else
    report 1 'test-run.sh affected delegates option parsing to affected-tests.sh so --harnesses operands still select dune' \
      "rc=$rc nd_rc=$nd_rc nd_err=$(tr '\n' '|' <"$TMP/ts-nd.err") nd_why_rc=$nd_why_rc nd_why_err=$(tr '\n' '|' <"$TMP/ts-nd-why.err")"
  fi
  rm -f "$caller_sub/--harnesses" "$repo/--harnesses"

  # 4. --referenced-only omits link-only slow- aliases from both stdout and slow- stderr lines.
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && ! grep -q '@tests/slow-link_only_any' "$out" &&
     ! grep -q '^affected: slow: @tests/slow-link_only_any' "$err"; then
    report 0 '--referenced-only omits link-only slow- aliases from stdout and affected: slow: lines'
  else
    report 1 '--referenced-only omits link-only slow- aliases from stdout and affected: slow: lines' \
      "exit $rc; stderr: $(grep '^affected: slow:' "$err" | tr '\n' '|')"
  fi

  # 5. INCOMPLETE / UNMAPPED (exit 3) refuses to write --targets-out (absent stays absent; existing untouched).
  inc_new=$TMP/ts-inc-new.targets
  inc_old=$TMP/ts-inc-old.targets
  for regular_flag in '' --regular-only; do
    rm -f "$inc_new"
    printf 'keep-me\n' >"$inc_old"
    inc_label="INCOMPLETE refuses to write --targets-out${regular_flag:+ $regular_flag}, leaving absent absent and existing untouched"
    affected --targets-out "$inc_new" --files nowhere/ghost.ml ${regular_flag:+"$regular_flag"}
    if [ "$rc" = 3 ] && [ ! -e "$inc_new" ] && grep -q 'list is INCOMPLETE.*not writing' "$err" &&
       alias_reader_completed && [ "$verdict" = incomplete ]; then
      affected --targets-out "$inc_old" --files nowhere/ghost.ml ${regular_flag:+"$regular_flag"}
      if [ "$rc" = 3 ] && [ "$(cat "$inc_old")" = keep-me ] && alias_reader_completed && [ "$verdict" = incomplete ]; then
        report 0 "$inc_label"
        continue
      fi
    fi
    report 1 "$inc_label" \
      "exit $rc; new_exists=$([ -e "$inc_new" ] && echo yes || echo no); old=$(cat "$inc_old" 2>&1); stderr: $(tail -n 4 "$err" | tr '\n' '|')"
  done

  # 6. Closed destination-kind refusals (exit 2, stdout empty, destinations untouched, no temp files left).
  dest_dir=$TMP/ts-dest-kinds
  mkdir -p "$dest_dir/sub" || exit 2
  printf 'real-target\n' >"$dest_dir/real.txt"
  ln -s "$dest_dir/real.txt" "$dest_dir/live-link" || exit 2
  ln -s "$dest_dir/missing.txt" "$dest_dir/dangling-link" || exit 2
  mkfifo "$dest_dir/named.fifo" || exit 2
  dest_ok=1 dest_detail=
  for spec in \
    "$dest_dir/no-such-parent/out.targets|parent directory" \
    "$dest_dir/sub|refusing directory" \
    "$dest_dir/sub/|ends with" \
    "$dest_dir/live-link|refusing symlink" \
    "$dest_dir/dangling-link|refusing symlink" \
    "$dest_dir/named.fifo|refusing FIFO" \
    "/dev/null|refusing device" \
    "/dev/fd/1|refusing descriptor path" \
    "-|is not a file path"; do
    dpath=${spec%%|*}
    dwant=${spec#*|}
    affected --targets-out "$dpath" HEAD
    if [ "$rc" != 2 ] || [ -s "$out" ] || ! grep -qF -- "$dwant" "$err"; then
      dest_ok=0
      dest_detail="$dpath: exit $rc, stdout [$(cat "$out")], stderr [$(tr '\n' '|' <"$err")]"
      break
    fi
  done
  if [ "$dest_ok" = 1 ] && [ "$(cat "$dest_dir/real.txt")" = real-target ] && [ -L "$dest_dir/live-link" ] &&
     [ -L "$dest_dir/dangling-link" ] && [ -p "$dest_dir/named.fifo" ] &&
     [ -z "$(find "$dest_dir" -name '.affected-targets.*')" ]; then
    report 0 '--targets-out refuses every destination kind outside absent/regular file without modifying it or leaving temp files'
  else
    report 1 '--targets-out refuses every destination kind outside absent/regular file without modifying it or leaving temp files' "$dest_detail"
  fi

  # 7. Option errors: empty value, duplicate, incompatible with --harnesses / --harness-census.
  opt_ok=1 opt_detail=
  for spec in \
    "--targets-out=|--targets-out requires a file" \
    "--targets-out $TMP/a.t --targets-out $TMP/b.t|--targets-out given twice" \
    "--harnesses --targets-out $TMP/a.t|--harnesses prints no alias" \
    "--harness-census --targets-out $TMP/a.t|--harness-census prints no alias" \
    "--regular-only|--regular-only requires --targets-out" \
    "--targets-out $TMP/a.t --regular-only=x|--regular-only is a flag and takes no value" \
    "--regular-only --harnesses --targets-out $TMP/a.t|--harnesses prints no alias" \
    "--harness-census --targets-out $TMP/a.t --regular-only|--harness-census prints no alias"; do
    oargs=${spec%%|*}
    owant=${spec#*|}
    # shellcheck disable=SC2086
    affected $oargs HEAD
    if [ "$rc" != 2 ] || [ -s "$out" ] || ! grep -qF -- "$owant" "$err" ||
       ! grep -qF 'usage: affected ' "$err"; then
      opt_ok=0; opt_detail="$oargs: exit $rc; $(tr '\n' '|' <"$err")"; break
    fi
  done
  if [ "$opt_ok" = 1 ]; then
    report 0 '--targets-out and --regular-only refuse invalid options and combinations with usage'
  else
    report 1 '--targets-out and --regular-only refuse invalid options and combinations with usage' "$opt_detail"
  fi

  # 8. Negative controls (mutants).
  # 8a. Leaking link-only aliases into --targets-out must be caught.
  m_dir_label='negative control: --targets-out writes only direct aliases (not link-only ones)'
  m_dir_file=$TMP/ts-m-direct.targets
  rm -f "$m_dir_file"
  if run_affected_mutant "$m_dir_label" \
      'my $body = $hdr . join("", map { "$_\n" } @targets_selected);' \
      'my $body = $hdr . join("", map { "$_\n" } @selected);' \
      --targets-out "$m_dir_file" HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] && [ -f "$m_dir_file" ] &&
       grep -qxF '@tests/runtest-link_run' "$m_dir_file"; then
      report_mutant 0 "$m_dir_label"
    else
      report_mutant 1 "$m_dir_label" "exit $rc; file: $(cat "$m_dir_file" 2>&1)"
    fi
  fi
  rm -f "$m_dir_file"

  m_regular_label='negative control: writing the full direct tier leaks slow- and train- aliases into the regular-only file'
  if run_affected_mutant "$m_regular_label" \
      'my $body = $hdr . join("", map { "$_\n" } @targets_selected);' \
      'my $body = $hdr . join("", map { "$_\n" } @direct_selected);' \
      --regular-only --targets-out "$m_dir_file" HEAD; then
    if ! alias_reader_completed || [ "$rc" != 0 ] || [ ! -f "$m_dir_file" ]; then
      report_mutant 2 "$m_regular_label" "exit $rc; stderr: $(tail -n 4 "$err" | tr '\n' '|')"
    elif grep -v '^#' "$m_dir_file" | cmp -s - "$TMP/ts-want-direct"; then
      report_mutant 0 "$m_regular_label"
    else
      report_mutant 1 "$m_regular_label" "file: $(cat "$m_dir_file")"
    fi
  fi

  m_omitted_label='negative control: dropping the omission diagnostics loses slow- and train- names'
  if run_affected_mutant "$m_omitted_label" \
      'print STDERR "affected: --regular-only: omitted $family $op\n";' \
      'print STDERR "affected: --regular-only: omitted $family $op\n" if 0;' \
      --regular-only --targets-out "$m_dir_file" HEAD; then
    grep '^affected: --regular-only: omitted ' "$err" >"$omitted_got" || true
    if ! alias_reader_completed || [ "$rc" != 0 ] || ! cmp -s "$regular_want" "$m_dir_file"; then
      report_mutant 2 "$m_omitted_label" "exit $rc; stderr: $(tail -n 4 "$err" | tr '\n' '|')"
    elif [ ! -s "$omitted_got" ]; then
      report_mutant 0 "$m_omitted_label"
    else
      report_mutant 1 "$m_omitted_label" "omissions: $(cat "$omitted_got")"
    fi
  fi

  # 8b. Dropping the INCOMPLETE guard must write the file on exit 3 (caught by our control).
  m_inc_label='negative control: dropping the INCOMPLETE guard writes --targets-out on UNMAPPED'
  m_inc_file=$TMP/ts-m-inc.targets
  rm -f "$m_inc_file"
  if run_affected_mutant "$m_inc_label" \
      'if (length $targets_out && !$verdict{incomplete}) {' \
      'if (length $targets_out) {' \
      --targets-out "$m_inc_file" --files nowhere/ghost.ml; then
    if alias_reader_completed && [ "$rc" = 3 ] && [ -f "$m_inc_file" ]; then
      report_mutant 0 "$m_inc_label"
    else
      report_mutant 1 "$m_inc_label" "exit $rc; exists=$([ -f "$m_inc_file" ] && echo yes || echo no)"
    fi
  fi
  rm -f "$m_inc_file"

  # 8c. Using stat instead of lstat (without the symlink check) follows a symlink to a regular file and fails to refuse it.
  m_sym_label='negative control: using stat instead of lstat fails to refuse a symlink destination'
  ln -sf "$dest_dir/real.txt" "$dest_dir/m-link" || exit 2
  if run_affected_mutant "$m_sym_label" \
      'if (lstat($path)) {' \
      'if (stat($path)) {' \
      --edit 'die "--targets-out: refusing symlink `$path`\n" if -l _;' '0;' \
      --noop-refuses 'refusing symlink' \
      --targets-out "$dest_dir/m-link" HEAD; then
    if [ "$rc" = 0 ]; then
      report_mutant 0 "$m_sym_label"
    else
      report_mutant 1 "$m_sym_label" "exit $rc; stderr: $(tail -n 3 "$err" | tr '\n' '|')"
    fi
  fi
  rm -f "$dest_dir/m-link"

  # 8d. Disabling env_var detection turns slow-tune_ship_arm from any to unknown.
  m_ev_label='negative control: disabling env_var reading loses any on slow-tune_ship_arm'
  if run_affected_mutant "$m_ev_label" \
      'return 1 if @$x == 2 && $x->[0] eq "env_var" && !ref $x->[1] && $x->[1] eq $name;' \
      'return 0;' \
      HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests/slow-tune_ship_arm: unknown' "$err"; then
      report_mutant 0 "$m_ev_label"
    else
      report_mutant 1 "$m_ev_label" "exit $rc; line: $(grep 'slow-tune_ship_arm' "$err" | tr '\n' '|')"
    fi
  fi

  # 8e. Disabling marker reading turns slow-cc_only from cc to unknown.
  m_mk_label='negative control: disabling marker reading loses cc on slow-cc_only'
  if run_affected_mutant "$m_mk_label" \
      'my @mbks = map { @$_ } @mfields;' \
      'my @mbks = ();' \
      HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests/slow-cc_only: unknown' "$err"; then
      report_mutant 0 "$m_mk_label"
    else
      report_mutant 1 "$m_mk_label" "exit $rc; line: $(grep 'slow-cc_only' "$err" | tr '\n' '|')"
    fi
  fi

  # 8f. Disabling alias-stanza delegation turns slow-agg_widen from any to unknown.
  m_agg_label='negative control: disabling alias aggregator resolution loses any on slow-agg_widen'
  if run_affected_mutant "$m_agg_label" \
      'if (@al_stanzas) {' \
      'if (0) {' \
      HEAD; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests/slow-agg_widen: unknown' "$err"; then
      report_mutant 0 "$m_agg_label"
    else
      report_mutant 1 "$m_agg_label" "exit $rc; line: $(grep 'slow-agg_widen' "$err" | tr '\n' '|')"
    fi
  fi

  # 8g. Directory with `(include ...)` reports unknown, and dropping the gate reports cc.
  mkdir -p "$repo/tests_inc" || exit 2
  printf '(include extra.inc)\n(rule\n ; ocannl-backend: cc -- local rule beside include\n (alias slow-in_inc)\n (action (progn)))\n' >"$repo/tests_inc/dune"
  printf '(rule (alias runtest-extra) (action (progn)))\n' >"$repo/tests_inc/extra.inc"
  affected --files tests_inc/dune
  if alias_reader_completed && [ "$rc" = 0 ] &&
     grep -qxF 'affected: slow: @tests_inc/slow-in_inc: unknown' "$err"; then
    report 0 'an alias in a directory whose dune file has an include stanza reports unknown'
  else
    report 1 'an alias in a directory whose dune file has an include stanza reports unknown' \
      "exit $rc; $(grep '^affected: slow:' "$err" | tr '\n' '|')"
  fi
  m_incdir_label='negative control: dropping the directory include gate reports cc instead of unknown'
  if run_affected_mutant "$m_incdir_label" \
      'if grep { $_->{kind} =~ /^(?:dynamic_)?include$/ } @$stanzas;' \
      'if 0;' \
      --files tests_inc/dune; then
    if alias_reader_completed && [ "$rc" = 0 ] &&
       grep -qxF 'affected: slow: @tests_inc/slow-in_inc: cc' "$err"; then
      report_mutant 0 "$m_incdir_label"
    else
      report_mutant 1 "$m_incdir_label" "exit $rc; line: $(grep 'slow-in_inc' "$err" | tr '\n' '|')"
    fi
  fi
  rm -rf "$repo/tests_inc"

  # 9. Producer-to-consumer boundary: an alias containing a comma (`tests,extra`) that
  #    `test-run.sh --targets-file` rejects must be refused by `--targets-out` (exit 2)
  #    without overwriting an existing destination file.
  mkdir -p "$repo/tests,extra" || exit 2
  cat >"$repo/tests,extra/dune" <<'DUNE'
(rule
 ; ocannl-backend: cc -- CPU rule in a comma-named directory
 (alias slow-comma)
 (action (progn)))
DUNE
  comma_target=$TMP/ts-comma.targets
  printf 'keep-existing\n' >"$comma_target"
  affected --targets-out "$comma_target" --files 'tests,extra/dune'
  if [ "$rc" = 2 ] && [ ! -s "$out" ] &&
     grep -qF '@tests,extra/slow-comma' "$err" &&
     grep -qF 'not a valid --targets-file operand' "$err" &&
     [ "$(cat "$comma_target")" = keep-existing ]; then
    report 0 '--targets-out refuses an alias rejected by test-run.sh --targets-file and preserves any existing file'
  else
    report 1 '--targets-out refuses an alias rejected by test-run.sh --targets-file and preserves any existing file' \
      "exit $rc; stdout [$(cat "$out")]; file [$(cat "$comma_target" 2>&1)]; stderr [$(tr '\n' '|' <"$err")]"
  fi
  m_op_label='negative control: disabling the targets-file operand allowlist publishes an operand test-run.sh rejects'
  printf 'keep-existing\n' >"$comma_target"
  if run_affected_mutant "$m_op_label" \
      'unless $op =~ $targets_operand_re;' \
      'unless 1;' \
      --noop-refuses 'not a valid --targets-file operand' \
      --targets-out "$comma_target" --files 'tests,extra/dune'; then
    if [ "$rc" = 0 ] && grep -qxF '@tests,extra/slow-comma' "$comma_target"; then
      # Confirm test-run.sh --targets-file indeed rejects that published file.
      tr_rc=0
      (cd "$TMP" && "$repo/tools/test-run.sh" plan --targets-file "$comma_target") >"$TMP/tr-comma.out" 2>"$TMP/tr-comma.err" || tr_rc=$?
      if [ "$tr_rc" = 2 ] && grep -qF 'not an alias operand' "$TMP/tr-comma.err"; then
        report_mutant 0 "$m_op_label"
      else
        report_mutant 1 "$m_op_label" "expected test-run.sh plan to reject mutant file; exit $tr_rc; $(cat "$TMP/tr-comma.err")"
      fi
    else
      report_mutant 1 "$m_op_label" "exit $rc; file: $(cat "$comma_target" 2>&1); stderr: $(tail -n 3 "$err" | tr '\n' '|')"
    fi
  fi
  # Shared allowlist proof: changing TARGETS_OPERAND_RE in tools/test-run.sh alone
  # changes both affected --targets-out and test-run.sh --targets-file together, and
  # removing it fails closed without touching the destination file.
  cp "$repo/tools/test-run.sh" "$TMP/ts-test-run.orig" || exit 2
  awk -v q="'" '/^TARGETS_OPERAND_RE=/ { print "TARGETS_OPERAND_RE=" q "^@@?[A-Za-z0-9_.+,/-]+$" q; next } { print }' \
    "$TMP/ts-test-run.orig" >"$repo/tools/test-run.sh" && chmod +x "$repo/tools/test-run.sh" || exit 2
  if cmp -s "$TMP/ts-test-run.orig" "$repo/tools/test-run.sh"; then
    report 1 'shared TARGETS_OPERAND_RE: mutating test-run.sh updates both producer and consumer' 'edit matched nothing'
  else
    rm -f "$comma_target"
    affected --targets-out "$comma_target" --files 'tests,extra/dune'
    tr_rc=0
    (cd "$TMP" && OCANNL_BACKEND=cc "$repo/tools/test-run.sh" plan --targets-file "$comma_target") >"$TMP/tr-comma-ok.out" 2>"$TMP/tr-comma-ok.err" || tr_rc=$?
    if [ "$rc" = 0 ] && grep -qxF '@tests,extra/slow-comma' "$comma_target" &&
       [ "$tr_rc" = 0 ] && grep -qF '@tests,extra/slow-comma' "$TMP/tr-comma-ok.out"; then
      report 0 'shared TARGETS_OPERAND_RE: widening it in test-run.sh alone updates both affected --targets-out and test-run.sh --targets-file'
    else
      report 1 'shared TARGETS_OPERAND_RE: widening it in test-run.sh alone updates both affected --targets-out and test-run.sh --targets-file' \
        "affected rc=$rc; tr_rc=$tr_rc; file=$(cat "$comma_target" 2>&1); tr_out=$(cat "$TMP/tr-comma-ok.out"); tr_err=$(cat "$TMP/tr-comma-ok.err")"
    fi
  fi
  grep -v '^TARGETS_OPERAND_RE=' "$TMP/ts-test-run.orig" >"$repo/tools/test-run.sh" && chmod +x "$repo/tools/test-run.sh" || exit 2
  printf 'keep-missing\n' >"$comma_target"
  affected --targets-out "$comma_target" --files 'tests,extra/dune'
  if [ "$rc" = 2 ] && grep -qF 'TARGETS_OPERAND_RE' "$err" && [ "$(cat "$comma_target")" = keep-missing ]; then
    report 0 'shared TARGETS_OPERAND_RE: missing definition in test-run.sh fails closed and preserves existing destination'
  else
    report 1 'shared TARGETS_OPERAND_RE: missing definition in test-run.sh fails closed and preserves existing destination' \
      "exit $rc; file=$(cat "$comma_target" 2>&1); stderr=$(tail -n 3 "$err" | tr '\n' '|')"
  fi
fi

if harness_leg 'For_testing submodule descent and reach'; then
  repo=$TMP/ft-repo
  mkdir -p "$repo/tools" "$repo/ftlib" "$repo/ftppx" "$repo/fttests" "$repo/fttrain" || exit 2
  cp "$HERE/affected-tests.sh" "$HERE/dune-sexp.pl" "$repo/tools/" || exit 2
  printf 'exit 0\n' >"$repo/tools/test-harnesses.sh"
  stage_runner "$HERE/test-run.sh" || exit 2
  printf '(lang dune 3.20)\n' >"$repo/dune-project"
  : >"$repo/ftfx.opam"
  cat >"$repo/ftlib/dune" <<'DUNE'
(library
 (name ftlib)
 (public_name ftfx.ftlib)
 (modules core wrap seam_own seam_ext seam_user))
DUNE
  cat >"$repo/ftlib/core.ml" <<'ML'
let before_ft x = x + 1
let side_flag = ref false

module Inner = struct
  module For_testing = struct
    let inner_only () = 0
  end
end

module For_testing = struct
  type status = Ok | Err

  let private_helper x = x + 1
  let alpha () = private_helper 0
  let beta () = 2
  let gamma () = 3
  let prefix () = "pfx"
  let describe () = "%{prefix}"
  let eager_helper () = false
  let eager_init = (side_flag := eager_helper (); 0)
  let deferred_init =
    fun () ->
    side_flag := false
end

let after_ft x = x + 2
ML
  cat >"$repo/ftlib/core.mli" <<'MLI'
val before_ft : int -> int

module For_testing : sig
  type status = Ok | Err

  val alpha : unit -> int
  val beta : unit -> int
  val gamma : unit -> int
  val describe : unit -> string
end

val after_ft : int -> int
MLI
  printf 'module C = Core\n' >"$repo/ftlib/wrap.ml"
  cat >"$repo/ftlib/seam_own.ml" <<'ML'
module For_testing = struct
  let hook_fn () = 0
  let pure () = 1
end

let run_with_hook () = For_testing.hook_fn ()
ML
  cat >"$repo/ftlib/seam_own.mli" <<'MLI'
module For_testing : sig
  val hook_fn : unit -> int
  val pure : unit -> int
end

val run_with_hook : unit -> int
MLI
  cat >"$repo/ftlib/seam_ext.ml" <<'ML'
module For_testing = struct
  let read_impl () = 0
  let read_seam () = read_impl ()
  let pure () = 1
end
ML
  cat >"$repo/ftlib/seam_ext.mli" <<'MLI'
module For_testing : sig
  val read_seam : unit -> int
  val pure : unit -> int
end
MLI
  cat >"$repo/ftlib/seam_user.ml" <<'ML'
let check () = Seam_ext.For_testing.read_seam ()
ML
  cat >"$repo/ftppx/dune" <<'DUNE'
(library
 (name ft_ppx)
 (public_name ftfx.ft_ppx)
 (kind ppx_rewriter)
 (modules ft_ppx ft_ppx_helper))
DUNE
  cat >"$repo/ftppx/ft_ppx.ml" <<'ML'
let driver_val = 1

module For_testing = struct
  let ops () = []
  let other () = []
end
ML
  cat >"$repo/ftppx/ft_ppx.mli" <<'MLI'
val driver_val : int

module For_testing : sig
  val ops : unit -> string list
  val other : unit -> string list
end
MLI
  cat >"$repo/ftppx/ft_ppx_helper.ml" <<'ML'
(* Helper beside Ft_ppx: comment names Ft_ppx to pin unchanged .mli exclusion. *)
let helper () = ()
ML
  {
    cat <<'DUNE'
(test (name t_qual) (modules t_qual) (libraries ftlib))
(test (name t_open) (modules t_open) (libraries ftlib))
(test (name t_open_mod) (modules t_open_mod) (libraries ftlib))
(test (name t_alias_ft) (modules t_alias_ft) (libraries ftlib))
(test (name t_alias_mod) (modules t_alias_mod) (libraries ftlib))
(test (name t_reexport) (modules t_reexport) (libraries ftlib))
(test (name t_other_ft) (modules t_other_ft) (libraries ftlib))
(test (name t_describe) (modules t_describe) (libraries ftlib))
(test (name t_same_ident) (modules t_same_ident) (libraries ftlib))
(test (name t_flag_open) (modules t_flag_open) (libraries ftlib) (flags (:standard -open Core)))
(test (name t_seam_own) (modules t_seam_own) (libraries ftlib))
(test (name t_seam_ext) (modules t_seam_ext) (libraries ftlib))
(test (name t_ppx_ft) (modules t_ppx_ft) (libraries ft_ppx))
(test (name t_ppx_u1) (modules t_ppx_u1) (preprocess (pps ft_ppx)))
(test (name t_ppx_u2) (modules t_ppx_u2) (preprocess (pps ft_ppx)))
(test (name t_ppx_u3) (modules t_ppx_u3) (preprocess (pps ft_ppx)))
(rule
 (target gen_doc.ml)
 (action (with-stdout-to %{target} (echo "let () = ()\n"))))
(library
 (name ft_leaf_gen)
 (modules gen_doc)
 (libraries ftlib))
(rule
 (target ft_leaf_gen.actual)
 (deps .ft_leaf_gen.objs/byte/gen_doc.cmi)
 (action (with-stdout-to %{target} (echo ok))))
(rule (alias runtest-ft_leaf_gen) (action (diff ft_leaf_gen.expected ft_leaf_gen.actual)))
(rule
 (target ft_scan.actual)
 (deps (glob_files %{project_root}/ftlib/*.ml))
 (action (with-stdout-to %{target} (echo ok))))
(rule (alias runtest-ft_scan) (action (diff ft_scan.expected ft_scan.actual)))
DUNE
    for i in $(seq 1 18); do
      printf '(test (name t_link_%d) (modules t_link_%d) (libraries ftlib))\n' "$i" "$i"
    done
  } >"$repo/fttests/dune"
  cat >"$repo/fttrain/dune" <<'DUNE'
(executable (name train_demo) (modules train_demo) (libraries ftlib))
(rule (target ft_demo.actual) (action (with-stdout-to %{target} (run %{exe:train_demo.exe}))))
(rule (alias train-ft_demo) (action (diff ft_demo.expected ft_demo.actual)))
DUNE
  printf 'let () = ignore (Core.For_testing.alpha ())\n' >"$repo/fttests/t_qual.ml"
  printf 'open Core.For_testing\nlet () = ignore (alpha ())\n' >"$repo/fttests/t_open.ml"
  printf 'open Core\nlet () = ignore (For_testing.alpha ())\n' >"$repo/fttests/t_open_mod.ml"
  printf 'module Ft = Core.For_testing\nlet () = ignore (Ft.alpha ())\n' >"$repo/fttests/t_alias_ft.ml"
  printf 'module C = Core\nlet () = ignore (C.For_testing.alpha ())\n' >"$repo/fttests/t_alias_mod.ml"
  printf 'let () = ignore (Wrap.C.For_testing.alpha ())\n' >"$repo/fttests/t_reexport.ml"
  printf 'let () = ignore (Core.For_testing.beta ())\n' >"$repo/fttests/t_other_ft.ml"
  printf 'let () = ignore (Core.For_testing.describe ())\n' >"$repo/fttests/t_describe.ml"
  printf 'let alpha = 1\nlet () = ignore (Core.before_ft alpha)\n' >"$repo/fttests/t_same_ident.ml"
  printf 'let () = ignore (For_testing.alpha ())\n' >"$repo/fttests/t_flag_open.ml"
  printf 'let () = ignore (Seam_own.For_testing.pure ())\n' >"$repo/fttests/t_seam_own.ml"
  printf 'let () = ignore (Seam_ext.For_testing.pure ())\n' >"$repo/fttests/t_seam_ext.ml"
  printf 'module P = Ft_ppx.For_testing\nlet () = ignore (P.ops ())\n' >"$repo/fttests/t_ppx_ft.ml"
  for u in t_ppx_u1 t_ppx_u2 t_ppx_u3; do printf 'let () = ()\n' >"$repo/fttests/$u.ml"; done
  for i in $(seq 1 18); do printf 'let () = ()\n' >"$repo/fttests/t_link_$i.ml"; done
  printf 'let () = ()\n' >"$repo/fttrain/train_demo.ml"
  : >"$repo/fttests/ft_leaf_gen.expected"
  : >"$repo/fttests/ft_scan.expected"
  : >"$repo/fttrain/ft_demo.expected"
  git_q init -q && mutant_ignored "$repo" && git_q add -A && git_q commit -qm ft-fixture || exit 2

  alpha_callers=(
    @fttests/runtest-ft_leaf_gen
    @fttests/runtest-ft_scan
    @fttests/runtest-t_alias_ft
    @fttests/runtest-t_alias_mod
    @fttests/runtest-t_flag_open
    @fttests/runtest-t_open
    @fttests/runtest-t_open_mod
    @fttests/runtest-t_qual
    @fttests/runtest-t_reexport
  )
  all_ftlib_aliases=(
    "${alpha_callers[@]}"
    @fttests/runtest-t_describe
    @fttests/runtest-t_other_ft
    @fttests/runtest-t_same_ident
    @fttests/runtest-t_seam_ext
    @fttests/runtest-t_seam_own
    @fttrain/train-ft_demo
  )
  for i in $(seq 1 18); do all_ftlib_aliases+=("@fttests/runtest-t_link_$i"); done

  # 1. Every spelling for an edited For_testing member (alpha) in .ml; no link-only consumers or train-.
  sed 's/private_helper 0/private_helper 10/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD --why @fttests/runtest-t_link_1
  expect 'an edit to Core.For_testing.alpha reaches every spelling of alpha, unknown-code -open, and data scans, omitting link-only and train-' 0 "${alpha_callers[@]}"
  if [ "$verdict" = ok ] &&
     grep -qF 'For_testing-only edit (alpha): no library code references these member(s), so link-only consumers are omitted' "$err" &&
     grep -qF 'affected: why @fttests/runtest-t_link_1: NOT LISTED: it links only unreferenced For_testing library edit(s) and names none of the changed For_testing member(s)' "$err"; then
    report 0 'For_testing-only edit reports ok verdict and explains omitted link-only consumers under --why'
  else
    report 1 'For_testing-only edit reports ok verdict and explains omitted link-only consumers under --why' "verdict=$verdict; $(cat "$err")"
  fi

  # Mutant control 1: disabling For_testing descent restores the exact cross-cutting ftlib + train- list.
  reach_control 'descending into For_testing is what avoids CROSS-CUTTING and train- reach' \
    'for_testing_info($side{$_}, $code{$_}, $lex{$_}{continued}, $is_mli)' 'undef' HEAD -- \
    "${alpha_callers[@]}" -- "${all_ftlib_aliases[@]}"

  # Mutant control 2: requiring For_testing alongside the member name keeps t_same_ident out.
  reach_control 'matching For_testing beside the member name keeps unrelated same-named identifiers out' \
    'return $d =~ /^For_testing\.(.+)$/ ? ($tok->{For_testing} && $tok->{$1}) : $tok->{$d};' \
    'return $d =~ /^For_testing\.(.+)$/ ? $tok->{$1} : $tok->{$d};' HEAD -- \
    "${alpha_callers[@]}" -- "${alpha_callers[@]}" @fttests/runtest-t_same_ident
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 2. staging#2564 shape: add one pure helper delta in core.ml + core.mli and use it in one test.
  perl -0777 -i -pe 's/  let gamma \(\) = 3\n/  let gamma () = 3\n  let delta () = 4\n/' "$repo/ftlib/core.ml" || exit 2
  perl -0777 -i -pe 's/  val gamma : unit -> int\n/  val gamma : unit -> int\n  val delta : unit -> int\n/' "$repo/ftlib/core.mli" || exit 2
  printf 'let () = ignore (Core.For_testing.beta ()); ignore (Core.For_testing.delta ())\n' >"$repo/fttests/t_other_ft.ml"
  affected HEAD
  expect 'staging#2564 shape: adding one helper to For_testing (.ml + .mli) reaches only its test, -open, leaf-gen, and scans' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_other_ft
  rc=0
  (cd "$repo" && tools/test-run.sh prepush --since HEAD --list) >"$out" 2>"$err" || rc=$?
  if [ "$rc" = 0 ] &&
     grep -qxF '@fttests/runtest-t_other_ft' "$out" &&
     ! grep -qxF '@fttests/runtest-t_link_1' "$out" &&
     ! grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -q '^test-run: prepush: .* left off: 0 train-' "$err"; then
    report 0 'staging#2564 shape: prepush succeeds with narrow list and 0 train-'
  else
    report 1 'staging#2564 shape: prepush succeeds with narrow list and 0 train-' "exit $rc; out=[$(tr '\n' ' ' <"$out")]; err=$(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml ftlib/core.mli fttests/t_other_ft.ml || exit 2

  # 3. .mli-only edit inside module For_testing : sig ... end.
  sed 's/val alpha : unit -> int/val alpha : unit -> int32/' "$repo/ftlib/core.mli" >"$TMP/core.mli" && mv "$TMP/core.mli" "$repo/ftlib/core.mli"
  affected HEAD
  expect 'an edit inside module For_testing : sig in .mli reaches only tests naming that member (and -open, leaf-gen)' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-t_alias_ft @fttests/runtest-t_alias_mod @fttests/runtest-t_flag_open \
    @fttests/runtest-t_open @fttests/runtest-t_open_mod @fttests/runtest-t_qual @fttests/runtest-t_reexport
  git_q checkout -q -- ftlib/core.mli || exit 2

  # 4. Forward intra-For_testing closure: editing private_helper reaches callers of alpha; payload reference reaches describe.
  sed 's/let private_helper x = x + 1/let private_helper x = x + 9/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'editing a private For_testing helper reaches tests calling dependent For_testing members, still without link-only or train-' 0 "${alpha_callers[@]}"
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/let prefix () = "pfx"/let prefix () = "pfx2"/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'forward closure retains string/ppx payload references inside For_testing' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_describe @fttests/runtest-t_flag_open
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 5. Negative control: an edit just outside For_testing keeps today's cross-cutting reach and train-.
  sed 's/let after_ft x = x + 2/let after_ft x = x + 20/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttests/runtest-t_link_1' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: an edit just outside For_testing keeps ordinary cross-cutting reach and train-'
  else
    report 1 'negative control: an edit just outside For_testing keeps ordinary cross-cutting reach and train-' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 6. Negative control: renaming For_testing itself is a whole-module edit.
  sed 's/^module For_testing = struct$/module For_testing_renamed = struct/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@fttests/runtest-t_same_ident' "$out"; then
    affected HEAD
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
      report 0 'negative control: renaming For_testing itself is a whole-module edit (first-tier for Core users + cross-cutting)'
    else
      report 1 'negative control: renaming For_testing itself is a whole-module edit (first-tier for Core users + cross-cutting)' "full exit $rc, verdict $verdict"
    fi
  else
    report 1 'negative control: renaming For_testing itself is a whole-module edit (first-tier for Core users + cross-cutting)' "ref-only exit $rc; got [$(tr '\n' ' ' <"$out")]"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 7. Same-module library seam (Shape/Winograd shape): referenced hook_fn keeps ordinary reach, unreferenced pure stays narrow.
  sed 's/let hook_fn () = 0/let hook_fn () = 1/' "$repo/ftlib/seam_own.ml" >"$TMP/seam_own.ml" && mv "$TMP/seam_own.ml" "$repo/ftlib/seam_own.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (hook_fn); keeping ordinary link-only reach' "$err"; then
    report 0 'a For_testing member read outside For_testing in the same module keeps ordinary reach and train-'
  else
    report 1 'a For_testing member read outside For_testing in the same module keeps ordinary reach and train-' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/seam_own.ml || exit 2

  sed 's/let pure () = 1/let pure () = 99/' "$repo/ftlib/seam_own.ml" >"$TMP/seam_own.ml" && mv "$TMP/seam_own.ml" "$repo/ftlib/seam_own.ml"
  affected HEAD
  expect 'an unreferenced sibling in a module with a For_testing seam stays narrow without link-only or train-' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_seam_own
  git_q checkout -q -- ftlib/seam_own.ml || exit 2

  # 8. Cross-module library seam + intra-For_testing closure (Metal_failure/Metal_backend shape).
  sed 's/let read_impl () = 0/let read_impl () = 7/' "$repo/ftlib/seam_ext.ml" >"$TMP/seam_ext.ml" && mv "$TMP/seam_ext.ml" "$repo/ftlib/seam_ext.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (read_seam); keeping ordinary link-only reach' "$err"; then
    report 0 'a For_testing helper read by a cross-module library seam keeps ordinary reach via forward closure'
  else
    report 1 'a For_testing helper read by a cross-module library seam keeps ordinary reach via forward closure' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi

  # Mutant control 3: disabling ft_lib_refs drops ordinary reach to only the direct/unknown-code readers.
  reach_control 'ft_lib_refs is what keeps a library-referenced For_testing seam in ordinary reach' \
    'my ($all_ref, $used_ref) = ft_lib_refs($m);' 'my ($all_ref, $used_ref) = (undef, {});' HEAD -- \
    "${all_ftlib_aliases[@]}" -- @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open
  git_q checkout -q -- ftlib/seam_ext.ml || exit 2

  sed 's/let pure () = 1/let pure () = 42/' "$repo/ftlib/seam_ext.ml" >"$TMP/seam_ext.ml" && mv "$TMP/seam_ext.ml" "$repo/ftlib/seam_ext.ml"
  affected HEAD
  expect 'an unreferenced member beside a cross-module library seam stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_seam_ext
  git_q checkout -q -- ftlib/seam_ext.ml || exit 2

  # 9. ppx_rewriter For_testing edit (Ppx_ocannl shape): reaches only tests naming the member, not all preprocessed tests.
  sed 's/let ops () = \[\]/let ops () = ["x"]/' "$repo/ftppx/ft_ppx.ml" >"$TMP/ft_ppx.ml" && mv "$TMP/ft_ppx.ml" "$repo/ftppx/ft_ppx.ml"
  affected HEAD
  expect 'a For_testing-only edit in a ppx_rewriter reaches only tests naming that member, not preprocessed users' 0 \
    @fttests/runtest-t_ppx_ft
  git_q checkout -q -- ftppx/ft_ppx.ml || exit 2

  sed 's/let driver_val = 1/let driver_val = 2/' "$repo/ftppx/ft_ppx.ml" >"$TMP/ft_ppx.ml" && mv "$TMP/ft_ppx.ml" "$repo/ftppx/ft_ppx.ml"
  affected HEAD
  expect 'negative control: editing outside For_testing in a ppx_rewriter still reaches every preprocessed user' 0 \
    @fttests/runtest-t_ppx_ft @fttests/runtest-t_ppx_u1 @fttests/runtest-t_ppx_u2 @fttests/runtest-t_ppx_u3
  git_q checkout -q -- ftppx/ft_ppx.ml || exit 2

  # 10. Unnamed effect inside For_testing fails closed to whole-module reach.
  perl -0777 -i -pe 's/  let gamma \(\) = 3\n/  let gamma () = 3\n  let () = ignore (alpha ())\n/' "$repo/ftlib/core.ml" || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: an unnamed effect inside For_testing fails closed to whole-module reach'
  else
    report 1 'negative control: an unnamed effect inside For_testing fails closed to whole-module reach' "exit $rc, verdict $verdict"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 11. Nested module outside top-level For_testing (Inner.For_testing) keeps ordinary reach.
  sed 's/let inner_only () = 0/let inner_only () = 1/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: a nested non-top-level For_testing keeps ordinary reach'
  else
    report 1 'negative control: a nested non-top-level For_testing keeps ordinary reach' "exit $rc, verdict $verdict"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 12. Eager module-init bindings inside For_testing: direct edit, forward-reached eager dependent, and deletion-only hunk exposing eagerness.
  sed 's/side_flag := eager_helper (); 0/side_flag := not (eager_helper ()); 0/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing edit touches eager initializer(s); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: an eager initializer inside For_testing keeps ordinary reach and train-'
  else
    report 1 'negative control: an eager initializer inside For_testing keeps ordinary reach and train-' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/let eager_helper () = false/let eager_helper () = true/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing edit touches eager initializer(s); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: editing a lazy helper called by an eager For_testing initializer keeps ordinary reach'
  else
    report 1 'negative control: editing a lazy helper called by an eager For_testing initializer keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # Deletion-only hunk removing `fun () ->` turns deferred_init eager on the new side.
  sed '/^    fun () ->$/d' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing edit touches eager initializer(s); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: a deletion-only hunk exposing an eager For_testing initializer keeps ordinary reach'
  else
    report 1 'negative control: a deletion-only hunk exposing an eager For_testing initializer keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q checkout -q -- ftlib/core.ml || exit 2

  # 13. Single-member OCaml syntax forms stay narrow; line-start `and` groups reach whole-module.
  ft_base_sha=$(git_q rev-parse HEAD) || exit 2
  perl -0777 -i -pe 's/  let gamma \(\) = 3\n/  let gamma () = 3\n  let poly_id (type a) (x : a) = x\n  let with_local_open x =\n    let open Inner in\n    let _ = For_testing.inner_only () in\n    x + 1\n  let with_local_and x =\n    let a = x + 1\n    and b = x + 2 in\n    a + b\n  let rec mut_a x = mut_b x\n  and mut_b x = x + 1\n/' "$repo/ftlib/core.ml" || exit 2
  cat >>"$repo/fttests/dune" <<'DUNE'
(test (name t_ft_poly) (modules t_ft_poly) (libraries ftlib))
(test (name t_ft_open) (modules t_ft_open) (libraries ftlib))
(test (name t_ft_and) (modules t_ft_and) (libraries ftlib))
DUNE
  printf 'let () = ignore (Core.For_testing.poly_id 1)\n' >"$repo/fttests/t_ft_poly.ml"
  printf 'let () = ignore (Core.For_testing.with_local_open 1)\n' >"$repo/fttests/t_ft_open.ml"
  printf 'let () = ignore (Core.For_testing.with_local_and 1)\n' >"$repo/fttests/t_ft_and.ml"
  git_q add ftlib/core.ml fttests/dune fttests/t_ft_poly.ml fttests/t_ft_open.ml fttests/t_ft_and.ml &&
    git_q commit -qm ft-syntax-forms || exit 2

  sed 's/let poly_id (type a) (x : a) = x/let poly_id (type a) (x : a) = let y = x in y/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'a For_testing function with (type a) stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_ft_poly
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/    x + 1/    x + 10/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'a For_testing function with let open M in stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_ft_open
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/    a + b/    a + b + 1/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  expect 'a For_testing function with local let ... and ... in stays narrow' 0 \
    @fttests/runtest-ft_leaf_gen @fttests/runtest-ft_scan @fttests/runtest-t_flag_open @fttests/runtest-t_ft_and
  git_q checkout -q -- ftlib/core.ml || exit 2

  sed 's/and mut_b x = x + 1/and mut_b x = x + 2/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected --referenced-only HEAD
  if [ "$rc" = 0 ] && grep -qxF '@fttests/runtest-t_same_ident' "$out"; then
    affected HEAD
    trailer
    if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] && grep -qxF '@fttrain/train-ft_demo' "$out"; then
      report 0 'negative control: a line-start and group inside For_testing fails closed to whole-module reach'
    else
      report 1 'negative control: a line-start and group inside For_testing fails closed to whole-module reach' "full exit $rc, verdict $verdict"
    fi
  else
    report 1 'negative control: a line-start and group inside For_testing fails closed to whole-module reach' "ref-only exit $rc; got [$(tr '\n' ' ' <"$out")]"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -f "$repo/fttests/t_ft_poly.ml" "$repo/fttests/t_ft_open.ml" "$repo/fttests/t_ft_and.ml" || exit 2

  # 14. Dependent library with any `-open` flag (stanza, env, env `:include`, or enclosing dune `include`), PPX string payload, or unresolved generated module fails closed.
  mkdir -p "$repo/ftdep_open" "$repo/ftdep_wrap" "$repo/ftdep_env" "$repo/ftdep_env_inc" "$repo/ftdep_inc" "$repo/ftdep_ppxstr" "$repo/ftdep_gen" || exit 2
  cat >"$repo/ftdep_open/dune" <<'DUNE'
(library
 (name ftdep_open)
 (public_name ftfx.ftdep_open)
 (modules dep_open)
 (libraries ftlib)
 (flags (:standard -open Core.For_testing)))
(test (name t_dep_open) (modules t_dep_open) (libraries ftdep_open))
DUNE
  printf 'let run () = alpha ()\n' >"$repo/ftdep_open/dep_open.ml"
  printf 'let () = ignore (Dep_open.run ())\n' >"$repo/ftdep_open/t_dep_open.ml"
  git_q add ftdep_open && git_q commit -qm ft-dep-open || exit 2
  sed 's/private_helper 0/private_helper 11/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_open/runtest-t_dep_open' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in library ftfx.ftdep_open (ftdep_open)' "$err"; then
    report 0 'negative control: a dependent library with -open Core.For_testing refuses narrowing'
  else
    report 1 'negative control: a dependent library with -open Core.For_testing refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_open" || exit 2

  cat >"$repo/ftdep_wrap/dune" <<'DUNE'
(library
 (name ftdep_wrap)
 (public_name ftfx.ftdep_wrap)
 (modules dep_wrap)
 (libraries ftlib)
 (flags (:standard -open Ftlib.Wrap)))
(test (name t_dep_wrap) (modules t_dep_wrap) (libraries ftdep_wrap))
DUNE
  printf 'let run () = For_testing.alpha ()\n' >"$repo/ftdep_wrap/dep_wrap.ml"
  printf 'let () = ignore (Dep_wrap.run ())\n' >"$repo/ftdep_wrap/t_dep_wrap.ml"
  git_q add ftdep_wrap && git_q commit -qm ft-dep-wrap || exit 2
  sed 's/private_helper 0/private_helper 13/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_wrap/runtest-t_dep_wrap' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in library ftfx.ftdep_wrap (ftdep_wrap)' "$err"; then
    report 0 'negative control: any -open flag in a reached non-leaf dependent library refuses narrowing'
  else
    report 1 'negative control: any -open flag in a reached non-leaf dependent library refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_wrap" || exit 2

  cat >"$repo/ftdep_env/dune" <<'DUNE'
(env (_ (flags (:standard -open Ftlib))))
(library
 (name ftdep_env)
 (public_name ftfx.ftdep_env)
 (modules dep_env)
 (libraries ftlib))
(test (name t_dep_env) (modules t_dep_env) (libraries ftdep_env))
DUNE
  printf 'let run () = 0\n' >"$repo/ftdep_env/dep_env.ml"
  printf 'let () = ignore (Dep_env.run ())\n' >"$repo/ftdep_env/t_dep_env.ml"
  git_q add ftdep_env && git_q commit -qm ft-dep-env || exit 2
  sed 's/private_helper 0/private_helper 16/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env/runtest-t_dep_env' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env (ftdep_env)' "$err"; then
    report 0 'negative control: an enclosing env -open flag above a reached dependent library refuses narrowing'
  else
    report 1 'negative control: an enclosing env -open flag above a reached dependent library refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_env" || exit 2

  cat >"$repo/ftdep_env_inc/dune" <<'DUNE'
(env (_ (flags (:standard (:include flags.sexp)))))
(library
 (name ftdep_env_inc)
 (public_name ftfx.ftdep_env_inc)
 (modules dep_env_inc)
 (libraries ftlib))
(test (name t_dep_env_inc) (modules t_dep_env_inc) (libraries ftdep_env_inc))
DUNE
  printf '(-open Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  printf 'let run () = For_testing.alpha ()\n' >"$repo/ftdep_env_inc/dep_env_inc.ml"
  printf 'let () = ignore (Dep_env_inc.run ())\n' >"$repo/ftdep_env_inc/t_dep_env_inc.ml"
  git_q add ftdep_env_inc && git_q commit -qm ft-dep-env-inc || exit 2
  sed 's/private_helper 0/private_helper 17/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an enclosing env (:include flags.sexp) with -open refuses narrowing'
  else
    report 1 'negative control: an enclosing env (:include flags.sexp) with -open refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-open; inherited flag\n Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-comment || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with an adjacent ; comment on -open refuses narrowing'
  else
    report 1 'negative control: an included flag file with an adjacent ; comment on -open refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '("\\x2dopen" Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-escape || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with an escaped "\\x2dopen" atom refuses narrowing'
  else
    report 1 'negative control: an included flag file with an escaped "\\x2dopen" atom refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-open=Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-eq-open || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -open=Ftlib.Core in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with attached -open=Ftlib.Core refuses narrowing'
  else
    report 1 'negative control: an included flag file with attached -open=Ftlib.Core refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-args=flags.txt)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-eq-args || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unlisted compiler flag -args=flags.txt in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with attached -args=flags.txt refuses narrowing'
  else
    report 1 'negative control: an included flag file with attached -args=flags.txt refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '("\\|-open\n Ftlib.Core)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-opaque || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_env_inc/runtest-t_dep_env_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'unreadable compiler flags in env above library ftfx.ftdep_env_inc (ftdep_env_inc)' "$err"; then
    report 0 'negative control: an included flag file with an opaque block string refuses narrowing'
  else
    report 1 'negative control: an included flag file with an opaque block string refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  printf '(-alert @foo ; (\n)\n' >"$repo/ftdep_env_inc/flags.sexp"
  git_q add ftdep_env_inc/flags.sexp && git_q commit -qm ft-dep-env-inc-paren-comment || exit 2
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = ok ] && ! grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'an included flag file with an unmatched paren inside a ; comment parses cleanly without false refusal'
  else
    report 1 'an included flag file with an unmatched paren inside a ; comment parses cleanly without false refusal' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_env_inc" || exit 2

  cat >"$repo/ftdep_inc/dune" <<'DUNE'
(include compiler.inc)
(library
 (name ftdep_inc)
 (public_name ftfx.ftdep_inc)
 (modules dep_inc)
 (libraries ftlib))
(test (name t_dep_inc) (modules t_dep_inc) (libraries ftdep_inc))
DUNE
  printf '(env (_ (flags (:standard -open Ftlib.Core))))\n' >"$repo/ftdep_inc/compiler.inc"
  printf 'let run () = For_testing.alpha ()\n' >"$repo/ftdep_inc/dep_inc.ml"
  printf 'let () = ignore (Dep_inc.run ())\n' >"$repo/ftdep_inc/t_dep_inc.ml"
  git_q add ftdep_inc && git_q commit -qm ft-dep-inc || exit 2
  sed 's/private_helper 0/private_helper 18/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_inc/runtest-t_dep_inc' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'enclosing dune include above library ftfx.ftdep_inc (ftdep_inc)' "$err"; then
    report 0 'negative control: an enclosing dune (include ...) above a reached dependent library refuses narrowing'
  else
    report 1 'negative control: an enclosing dune (include ...) above a reached dependent library refuses narrowing' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_inc" || exit 2

  cat >"$repo/ftdep_ppxstr/dune" <<'DUNE'
(library
 (name ftdep_ppxstr)
 (public_name ftfx.ftdep_ppxstr)
 (modules dep_ppxstr)
 (libraries ftlib))
(test (name t_dep_ppxstr) (modules t_dep_ppxstr) (libraries ftdep_ppxstr))
DUNE
  printf 'let render () = "%%{Core.For_testing.alpha ()#Int}"\n' >"$repo/ftdep_ppxstr/dep_ppxstr.ml"
  printf 'let () = ignore (Dep_ppxstr.render ())\n' >"$repo/ftdep_ppxstr/t_dep_ppxstr.ml"
  git_q add ftdep_ppxstr && git_q commit -qm ft-dep-ppxstr || exit 2
  sed 's/private_helper 0/private_helper 14/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_ppxstr/runtest-t_dep_ppxstr' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (alpha); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: a PPX string payload reference in a dependent library keeps ordinary reach'
  else
    report 1 'negative control: a PPX string payload reference in a dependent library keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" && rm -rf "$repo/ftdep_ppxstr" || exit 2

  printf 'let render_own () = "%%{For_testing.alpha ()#Int}"\n' >>"$repo/ftlib/core.ml"
  git_q add ftlib/core.ml && git_q commit -qm ft-own-ppxstr || exit 2
  sed 's/private_helper 0/private_helper 15/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@fttrain/train-ft_demo' "$out" &&
     grep -qF 'For_testing member(s) referenced by library code (alpha); keeping ordinary link-only reach' "$err"; then
    report 0 'negative control: a PPX string payload reference in the defining module outside For_testing keeps ordinary reach'
  else
    report 1 'negative control: a PPX string payload reference in the defining module outside For_testing keeps ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
  git_q reset -q --hard "$ft_base_sha" || exit 2

  cat >"$repo/ftdep_gen/dune" <<'DUNE'
(rule (target gen_mod.ml) (action (with-stdout-to %{target} (echo "let f () = Core.For_testing.alpha ()\n"))))
(library
 (name ftdep_gen)
 (public_name ftfx.ftdep_gen)
 (modules hand gen_mod)
 (libraries ftlib))
(test (name t_dep_gen) (modules t_dep_gen) (libraries ftdep_gen))
DUNE
  printf 'let h () = Gen_mod.f ()\n' >"$repo/ftdep_gen/hand.ml"
  printf 'let () = ignore (Hand.h ())\n' >"$repo/ftdep_gen/t_dep_gen.ml"
  git_q add ftdep_gen && git_q commit -qm ft-dep-gen || exit 2
  sed 's/private_helper 0/private_helper 12/' "$repo/ftlib/core.ml" >"$TMP/core.ml" && mv "$TMP/core.ml" "$repo/ftlib/core.ml"
  affected HEAD
  trailer
  if [ "$rc" = 0 ] && [ "$verdict" = cross-cutting ] &&
     grep -qxF '@ftdep_gen/runtest-t_dep_gen' "$out" &&
     grep -qxF '@fttrain/train-ft_demo' "$out"; then
    report 0 'negative control: a partially generated dependent library fails closed to ordinary reach'
  else
    report 1 'negative control: a partially generated dependent library fails closed to ordinary reach' "exit $rc, verdict $verdict; $(tail -n 6 "$err" | tr '\n' '|')"
  fi
fi

affected_close
