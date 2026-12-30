#!/usr/bin/env bash
# Controls for tools/codegen-corpus-diff.sh, the base-vs-head emitted-code comparison
# (gh-ocannl-2798), over a planted repository: a dune project whose two aliases stand in for tests
# that emit code. Each is a rule writing a `build_files/emit/k.c` of the same name from its own
# input, and the settings it sees, and the inventory golden lists both.
#
#   tools/test-codegen-corpus-diff.sh          # run every leg
#   tools/test-codegen-corpus-diff.sh --keep   # keep the scratch directory
#
# Its history: `base`; `renumbered`, where only the minted counters (`i<N>`, `i<N>_lo`, `v<N>_`) are
# renumbered; `changed`, where the variant's output changes; `merged`, where two loop symbols
# become one; `node`, where a tensor node id changes; `literal` and `in_comment`, where only a
# counter-like spelling inside a string or a comment changes; `padded`, where a loop symbol is
# spelled with a leading zero; `added`, where a new alias joins the inventory; `broken`, where the
# dune file no longer parses; `unlisted`, `noinventory` and `emptysection`, where the inventory
# loses its alias section, its file or every alias of the section; `logblind`, where nothing is
# emitted under routine logging. Leg 1: a renumbering is labelled RENUMBERED and still exits 1 --
# the verdict is byte identity. For copy_operator and copy_reversed the literal += and -=
# assignments in the two retained copies identify the writers in hash order. No C parsing.
# Leg 2 is the point of the tool: a changed emission exits 1,
# DIFFERS and diffed, and the two aliases writing one file are harvested apart, the settings (debug
# files on, search off) reaching both. Leg 3 holds the label's negative controls: a merged symbol,
# a node id, a literal, a comment and a zero-padded spelling are DIFFERS, not RENUMBERED. Leg 4:
# an alias one side does not define is a STATUS and its files ADDED. Leg 5 compares a revision
# with itself under an exported DUNE_BUILD_DIR: exit 0 over a counted corpus, the file outside it
# counted apart. Leg 6 is --logged and --targets. Leg 7 refuses what is no verdict, exit 2: a
# corpus that went blind in either mode, an inventory a revision cannot supply, an alias neither
# revision defines, the usage errors. Leg 8 is --list, over the planted inventory and over this
# repository's own, whose alias section the subject must still be able to read. Leg 9 interrupts
# the comparison's enumeration (a `comm` that fails, one that stops after a line): exit 2, never a
# verdict over part of the corpus. Every leg checks the planted repository is left as it was --
# HEAD, status and worktree list -- and the subject's scratch directory removed. Leg 10 holds an
# alias whose action prints dune's unknown-alias diagnostic, and two process-owned files whose
# POSIX cksum collides; leg 11 aliases of a directory dune creates, reached by path and
# recursively, and an inventory alias enabled only under routine logging (`modedep`); leg 12
# --base-corpus reuse and key/count refusals; leg 13 --logged GPU refusal and --allow-gpu-logged;
# leg 14 NO CORPUS kinds (empty-alias, unlogged-golden, test-failure, plain unrecognised) and
# tolerated unlogged-golden under --targets; leg 15 --logged-only mode (no plain build, GPU guard,
# --base-corpus modes key, and --targets unlogged-golden tolerance); leg 16 canon minted-counter
# derivations (lred_, wred_, vred_, ocannl_acc_touched_, t2852's Metal files) and negative controls;
# leg 17 bounded STATUS failing-side dune log tails with and without --out. Leg 1 also pins
# file-set-only changes, leg 8 the rewrite corpus, leg 16 an operator changed amid renumbering.
# Leg 18 compares siblings directly and from their fork and checks the default refusal.
# Leg 19 is the scratch directory: /var/tmp by default, an explicit TMPDIR otherwise, a refusal
# naming both sizes when `df` calls the directory memory-backed and too small for the whole
# inventory, and removal after a signal at each step that makes something to remove. A stand-in
# answers the subject's `df -PkT` in every leg, so no verdict depends on this box's filesystems
# and nothing is filled.
#
# It needs git, dune and perl; without them every leg is a counted skip.
# affected-reads: tools/codegen-corpus-diff.pl

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/codegen-corpus-diff.sh"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
harness_scratch test-codegen-corpus-diff
# A CI step does not carry setup-ocaml's switch on its PATH: load it as the other toolchain
# harnesses do, leaving a host with no opam to the counted skips below.
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null
harness_require git dune perl

# The fixture's own git: no ambient configuration, identity or repository selection.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid

R=$TMP/repo
mkdir -p "$R/emit" "$R/test/operations" "$TMP/subject-tmp"
printf '(lang dune 3.0)\n' >"$R/dune-project"
printf '_build/\n_build_*/\n' >"$R/.gitignore"
inventory() { # ALIAS...: the planted inventory golden listing these aliases
  {
    printf 'What in this tree pins the TEXT of generated code.\n\n'
    printf '== the aliases a codegen change runs ==\nEvery alias named above, once.\n'
    printf '%s\n' "$@"
    printf '\n== of those, the aliases re-running a golden only on one backend ==\ncc:\n  @emit/runtest-other\n'
  } >"$R/test/operations/codegen_text_inventory.expected"
}
inventory @emit/runtest-emit @emit/runtest-emit-variant
# Each rule writes the same file name, as two variants of one test executable do; a copy named
# after its process as Utils.owned_artifact_name names a kept artifact (pid and nonce change from
# run to run), and another process's artifact of that name; and a file outside the corpus's
# extensions. It records the settings it ran under. PREFIX, shell text, runs first.
emit_rule() { # ALIAS INPUT [PREFIX [SECOND-COPY-SED]]
  printf '(rule\n (alias %s)\n (deps %s)\n (action\n  (system\n   "%smkdir -p build_files/emit && { cat %s; echo debug=$OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY search=$OCANNL_AUTOTUNE_SEARCH log=$OCANNL_DEBUG_LOG_FROM_ROUTINES; } > build_files/emit/k.c && cp build_files/emit/k.c build_files/emit/k_pid$$_n$(printf %%08x $$)_run3.c && sed %s build_files/emit/k.c > build_files/emit/k_pid1_n00000001_run3.c && echo binary > build_files/emit/k.so")))\n' \
    "$1" "$2" "${3:-}" "$2" "${4:-s/i3/i9/g}"
}
{ emit_rule runtest-emit kernel.txt; emit_rule runtest-emit-variant variant.txt
  # An alias whose action prints dune's own unknown-alias diagnostic, naming itself, and fails, as
  # a nested dune's failure inside an action would: it is defined all the same.
  printf '(rule\n (alias runtest-nested)\n (action\n  (system\n   "echo %s >&2; mkdir -p build_files/nested && echo nested > build_files/nested/n.c && printf wrgrqzxaf > build_files/nested/c_pid1_n00000001_run1.c && printf gagamunts > build_files/nested/c_pid2_n00000002_run1.c; exit 1")))\n' \
    "'Error: Alias \\\"runtest-nested\\\" specified on the command line is empty.'"
  # An alias in a directory dune creates, reached by its own path or recursively from emit/.
  printf '(subdir\n virt\n (rule\n  (alias vdeep)\n  (action\n   (system\n    "mkdir -p build_files/virt && echo deep > build_files/virt/d.c"))))\n'
} >"$R/emit/dune"
cat >"$R/emit/kernel.txt" <<'EOF'
for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i7"); /* i8 */ }
EOF
printf 'variant of i1\n' >"$R/emit/variant.txt"
commit() { # TAG MESSAGE
  git -C "$R" add -A && git -C "$R" commit -q -m "$2" && git -C "$R" tag "$1"
}
kernel() { # TAG MESSAGE TEXT: on top of base, the kernel input replaced by TEXT
  git -C "$R" checkout -q base && printf '%s\n' "$3" >"$R/emit/kernel.txt" && commit "$1" "$2"
}
fixture_ok=1
{ git -C "$R" init -q && commit base 'base'; } || fixture_ok=0
kernel renumbered 'the minted counters renumbered' \
  'for (int i5 = 0; i5 < 4; ++i5) { int i5_lo = i5; float v2_acc = n12[i5]; log("i5 = %d", i5); }
for (int i9 = 0; i9 < 4; ++i9) { v2_acc += n12[i9]; log("lane i7"); /* i8 */ }' || fixture_ok=0
{ { emit_rule runtest-emit kernel.txt 'mkdir -p build_files/emit && echo extra > build_files/emit/extra.c && '
    emit_rule runtest-emit-variant variant.txt
  } >"$R/emit/dune" && commit mixed 'renumbering plus a new file'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt '' '-e s/i3/i9/g -e s/+=/-=/'
    emit_rule runtest-emit-variant variant.txt
  } >"$R/emit/dune" && commit copy_operator 'only an earlier process subtracts'; } || fixture_ok=0
# i6 reverses the Git hash order of copy_operator's i3/i9.
{ sed 's/i3/i6/g' "$R/emit/kernel.txt" >"$R/emit/renamed" &&
  mv "$R/emit/renamed" "$R/emit/kernel.txt" &&
  commit copy_reversed 'renumber both writers across the hash ordering'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt 'mkdir -p build_files/emit && echo extra > build_files/emit/k_pid2_n00000002_run3.c && '
    emit_rule runtest-emit-variant variant.txt
  } >"$R/emit/dune" && commit copy_extra 'one more process emits the same masked name'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt 'mkdir -p build_files/emit && echo extra > build_files/emit/extra.c && '
    emit_rule runtest-emit-variant variant.txt
  } >"$R/emit/dune" && commit extra 'one extra file under an existing alias'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cp "$script_dir/../test/operations/codegen_text_inventory.expected" "$R/test/operations/" &&
  commit real_inventory 'the working tree inventory'; } || fixture_ok=0
kernel merged 'two loop symbols merged' \
  'for (int i5 = 0; i5 < 4; ++i5) { int i5_lo = i5; float v2_acc = n12[i5]; log("i5 = %d", i5); }
for (int i5 = 0; i5 < 4; ++i5) { v2_acc += n12[i5]; log("lane i7"); /* i8 */ }' || fixture_ok=0
kernel node 'a tensor node id changed' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n13[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n13[i4]; log("lane i7"); /* i8 */ }' || fixture_ok=0
kernel literal 'a counter named only in a literal changed' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i6"); /* i8 */ }' || fixture_ok=0
kernel in_comment 'a counter named only in a comment changed' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i7"); /* i9 */ }' || fixture_ok=0
{ git -C "$R" checkout -q base &&
  printf '(test\n (name elsewhere)\n (enabled_if false))\n' >>"$R/emit/dune" &&
  printf 'let () = ()\n' >"$R/emit/elsewhere.ml" &&
  inventory @emit/runtest-emit @emit/runtest-emit-variant @emit/runtest-elsewhere &&
  commit hostonly 'the inventory lists an alias this host does not enable'; } || fixture_ok=0
{ git -C "$R" checkout -q hostonly && inventory @emit/runtest-emit @emit/runtest-emit-variant &&
  commit dropped 'the inventory drops that alias'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  printf '(rule\n (alias runtest-logonly)\n (enabled_if\n  (= %%{env:OCANNL_DEBUG_LOG_FROM_ROUTINES=false} true))\n (action\n  (system\n   "mkdir -p build_files/lo && echo logged > build_files/lo/l.c")))\n' >>"$R/emit/dune" &&
  inventory @emit/runtest-emit @emit/runtest-emit-variant @emit/runtest-logonly &&
  commit modedep 'the inventory lists an alias enabled only under routine logging'; } || fixture_ok=0
kernel padded 'a loop symbol spelled with a leading zero' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i04 = 0; i04 < 4; ++i04) { v7_acc += n12[i04]; log("lane i7"); /* i8 */ }' || fixture_ok=0
{ git -C "$R" checkout -q base && git -C "$R" rm -q test/operations/codegen_text_inventory.expected &&
  commit noinventory 'the inventory is deleted'; } || fixture_ok=0
{ git -C "$R" checkout -q base && inventory && commit emptysection 'the alias section lists no alias'; } ||
  fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt 'case $OCANNL_DEBUG_LOG_FROM_ROUTINES in true) exit 0 ;; esac; ' &&
    emit_rule runtest-emit-variant variant.txt 'case $OCANNL_DEBUG_LOG_FROM_ROUTINES in true) exit 0 ;; esac; '
  } >"$R/emit/dune" && commit logblind 'nothing is emitted under routine logging'; } || fixture_ok=0
{ git -C "$R" checkout -q base && printf 'variant of i1, changed\n' >"$R/emit/variant.txt" &&
  commit changed 'the variant emits other code'; } || fixture_ok=0
{ git -C "$R" checkout -q base && printf 'new kernel\n' >"$R/emit/new.txt" &&
  emit_rule runtest-new new.txt >>"$R/emit/dune" &&
  inventory @emit/runtest-emit @emit/runtest-emit-variant @emit/runtest-new &&
  commit added 'a new alias in the inventory'; } || fixture_ok=0
{ git -C "$R" checkout -q base && printf '(rule\n' >>"$R/emit/dune" && commit broken 'the dune file is broken'; } ||
  fixture_ok=0
{ git -C "$R" checkout -q base && printf 'no section\n' >"$R/test/operations/codegen_text_inventory.expected" &&
  commit unlisted 'the inventory loses its alias section'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  printf '(rule\n (alias runtest-emit)\n (deps kernel.txt)\n (action\n  (system\n   "mkdir -p build_files/emit && { cat kernel.txt; echo path=$(pwd); } > build_files/emit/k.c")))\n' >"$R/emit/dune" &&
  emit_rule runtest-emit-variant variant.txt >>"$R/emit/dune" &&
  commit pathembed 'an emitter embeds the worktree path'; } || fixture_ok=0
{ git -C "$R" checkout -q base && mkdir -p "$R/test/config" &&
  printf 'backend=cuda\n' >"$R/test/config/ocannl_config" &&
  commit cudacfg 'ocannl_config selects cuda'; } || fixture_ok=0
{ git -C "$R" checkout -q base && mkdir -p "$R/test/config" &&
  printf 'backend=cc\n' >"$R/test/config/ocannl_config" &&
  commit cccfg 'ocannl_config selects cc'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >>"$R/emit/dune" <<'EOF'
(test
 (name elsewhere)
 (enabled_if false))
(test
 (name unlogged_gold)
 (modules unlogged_gold))
(test
 (name unlogged_verdict)
 (modules unlogged_verdict))
(rule
 (alias runtest-always_fail)
 (action
  (system "echo boom; exit 1")))
EOF
  printf 'let () = ()\n' >"$R/emit/elsewhere.ml" &&
  printf 'let () = print_endline (match Sys.getenv_opt "OCANNL_DEBUG_LOG_FROM_ROUTINES" with Some "true" -> "logged" | _ -> "plain")\n' >"$R/emit/unlogged_gold.ml" &&
  printf 'plain\n' >"$R/emit/unlogged_gold.expected" &&
  printf 'let () = match Sys.getenv_opt "OCANNL_DEBUG_LOG_FROM_ROUTINES" with Some "true" -> print_endline "FAIL: unlogged claim: false"; exit 1 | _ -> ()\n' >"$R/emit/unlogged_verdict.ml" &&
  inventory @emit/runtest-emit @emit/runtest-emit-variant @emit/runtest-elsewhere @emit/runtest-unlogged_gold @emit/runtest-unlogged_verdict @emit/runtest-always_fail &&
  commit nckinds 'inventory with empty-alias, unlogged-golden, and test-failure aliases'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt 'case $OCANNL_DEBUG_LOG_FROM_ROUTINES in true) ;; *) exit 1 ;; esac; ' &&
    emit_rule runtest-emit-variant variant.txt 'case $OCANNL_DEBUG_LOG_FROM_ROUTINES in true) ;; *) exit 1 ;; esac; '
  } >"$R/emit/dune" && commit plainfail 'plain build fails unless routine logging is on'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  cat >"$R/emit/dune" <<'EOF'
(rule
 (alias runtest-emit)
 (deps osbm_step__seg.metal osbm_step__seg.part0.metal kernel.txt)
 (action
  (system
   "mkdir -p build_files/emit && cp osbm_step__seg.metal build_files/emit/osbm_step__seg.metal && cp osbm_step__seg.part0.metal build_files/emit/osbm_step__seg.part0.metal && cp kernel.txt build_files/emit/k.c")))
(rule
 (alias runtest-emit-variant)
 (deps variant.txt)
 (action
  (system
   "mkdir -p build_files/emit && cp variant.txt build_files/emit/k.c")))
EOF
  cat >"$R/emit/osbm_step__seg.metal" <<'EOF'
kernel void osbm_step__seg() {
  float lred_v_i17__ = 0.0f;
  threadgroup float lred_partials_i17__[4];
  lred_partials_i17__[0] = lred_v_i17__;
  float wred_v_i19__ = lred_v_i17__;
  threadgroup float wred_partials_i19__[2];
  wred_partials_i19__[0] = wred_v_i19__;
}
EOF
  cat >"$R/emit/osbm_step__seg.part0.metal" <<'EOF'
kernel void osbm_step__seg_part0() {
  float lred_v_i17__ = 1.0f;
  float v7_acc = lred_v_i17__;
  int ocannl_acc_touched_7 = 1;
}
EOF
  cat >"$R/emit/kernel.txt" <<'EOF'
float vred_i23_0_0__[4]; float vred_i23_0_1__[4];
float vred_total_i23__ = vred_i23_0_0__[0] + vred_i23_0_1__[0];
int ocannl_acc_touched_7 = 0; float v7_acc = vred_total_i23__;
EOF
  commit mbase 'emitters with lred_, wred_, vred_, and ocannl_acc_touched_ minted counters'; } || fixture_ok=0
{ git -C "$R" checkout -q mbase &&
  cat >"$R/emit/osbm_step__seg.metal" <<'EOF'
kernel void osbm_step__seg() {
  float lred_v_i21__ = 0.0f;
  threadgroup float lred_partials_i21__[4];
  lred_partials_i21__[0] = lred_v_i21__;
  float wred_v_i25__ = lred_v_i21__;
  threadgroup float wred_partials_i25__[2];
  wred_partials_i25__[0] = wred_v_i25__;
}
EOF
  cat >"$R/emit/osbm_step__seg.part0.metal" <<'EOF'
kernel void osbm_step__seg_part0() {
  float lred_v_i21__ = 1.0f;
  float v2_acc = lred_v_i21__;
  int ocannl_acc_touched_2 = 1;
}
EOF
  cat >"$R/emit/kernel.txt" <<'EOF'
float vred_i29_0_0__[4]; float vred_i29_0_1__[4];
float vred_total_i29__ = vred_i29_0_0__[0] + vred_i29_0_1__[0];
int ocannl_acc_touched_2 = 0; float v2_acc = vred_total_i29__;
EOF
  commit mrenum 'shifted lred_, wred_, vred_, and ocannl_acc_touched_ counters'; } || fixture_ok=0
{ sed 's/ + / - /' "$R/emit/kernel.txt" >"$R/emit/kernel.tmp" &&
  mv "$R/emit/kernel.tmp" "$R/emit/kernel.txt" &&
  commit operator 'subtract instead of add amid shifted counters'; } || fixture_ok=0
{ git -C "$R" checkout -q mbase &&
  sed 's/lred_v_i17__/wred_v_i21__/g' "$R/emit/osbm_step__seg.part0.metal" >"$R/emit/osbm_step__seg.part0.metal.tmp" &&
  mv "$R/emit/osbm_step__seg.part0.metal.tmp" "$R/emit/osbm_step__seg.part0.metal" &&
  commit mbad_kind 'lred_v changed to wred_v'; } || fixture_ok=0
{ git -C "$R" checkout -q mbase &&
  sed 's/vred_i23_0_1__/vred_i29_0_2__/g; s/vred_i23_0_0__/vred_i29_0_0__/g; s/vred_total_i23__/vred_total_i29__/g' "$R/emit/kernel.txt" >"$R/emit/kernel.txt.tmp" &&
  mv "$R/emit/kernel.txt.tmp" "$R/emit/kernel.txt" &&
  commit mbad_chain 'vred_ chain index changed beside loop renumbering'; } || fixture_ok=0
{ git -C "$R" checkout -q mbase &&
  sed 's/v7_acc/v2_acc/g' "$R/emit/osbm_step__seg.part0.metal" >"$R/emit/osbm_step__seg.part0.metal.tmp" &&
  mv "$R/emit/osbm_step__seg.part0.metal.tmp" "$R/emit/osbm_step__seg.part0.metal" &&
  commit mbad_touched 'v<N>_ shifted without matching ocannl_acc_touched_<N>'; } || fixture_ok=0
{ git -C "$R" checkout -q mbase &&
  sed 's/lred_v_i17__/lred_v_i017__/g' "$R/emit/osbm_step__seg.part0.metal" >"$R/emit/osbm_step__seg.part0.metal.tmp" &&
  mv "$R/emit/osbm_step__seg.part0.metal.tmp" "$R/emit/osbm_step__seg.part0.metal" &&
  commit mbad_pad 'zero-padded lred_v counter'; } || fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt
    printf '(rule\n (alias runtest-emit-variant)\n (action\n  (system\n   "i=1; while [ $i -le 35 ]; do printf '\''status-line-%%02d\\\\n'\'' $i; i=$((i+1)); done; echo FAIL_REASON_MARKER; exit 1")))\n'
  } >"$R/emit/dune" &&
  commit statusfail 'variant alias prints 35 lines plus marker and exits 1'; } || fixture_ok=0
git -C "$R" checkout -q base || fixture_ok=0
snapshot() {
  git -C "$R" rev-parse HEAD
  git -C "$R" status --porcelain --untracked-files=all
  git -C "$R" worktree list --porcelain
}
snapshot >"$TMP/before" 2>&1 || fixture_ok=0

# The stand-in for the subject's filesystem query: it records the directory asked about and answers
# with the line in $TMP/df-row (TYPE SIZE USED AVAILABLE, in KiB), a disk unless a leg says otherwise.
mkdir -p "$TMP/stub-df"
cat >"$TMP/stub-df/df" <<EOF
#!/bin/sh
[ "\$1" = -PkT ] || exec "$(command -v df)" "\$@"
for dir do :; done
echo "\$dir" >"$TMP/df-asked"
echo 'Filesystem Type 1024-blocks Used Available Capacity Mounted on'
echo "stub \$(cat "$TMP/df-row") 1% /stub"
EOF
chmod +x "$TMP/stub-df/df"
filesystem() { echo "$*" >"$TMP/df-row"; }
filesystem ext4 1048576 0 1048576
export PATH="$TMP/stub-df:$PATH"

out="$TMP/out" err="$TMP/err"
run() { run_display plain "$@"; }
run_display() { # DISPLAY ARGS...; status in $rc, stdout in $out, stderr in $err
  local display=$1
  shift
  rc=0
  TMPDIR="${subject_tmpdir-$TMP/subject-tmp}" harness_dune_display "$display" "$subject" -C "$R" "$@" >"$out" 2>"$err" || rc=$?
}
expect_rc() { # LABEL WANT [STDERR-REASON]; exit 2 always needs its reason
  if [ "$rc" = "$2" ] &&
    { [ "$2" != 2 ] || { [ -n "${3:-}" ] && grep -qF -- "$3" "$err"; }; }; then
    report 0 "$1 exits $2${3:+: $3}"
  else report 1 "$1 exits $2${3:+: $3}" "exited $rc; stdout: $(head -n 12 "$out" | tr '\n' '|') stderr: $(tail -n 12 "$err" | tr '\n' '|')"
  fi
}
has() { # LABEL FILE FIXED-LINE: FILE carries exactly this line
  if grep -qxF -- "$3" "$2"; then report 0 "$1"
  else report 1 "$1" "no line '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  fi
}
lacks() { # LABEL FILE FIXED-TEXT: no line of FILE contains the text
  if grep -qF -- "$3" "$2"; then report 1 "$1" "a line carries '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
verdict_is() { # WORD LABEL
  case $(tail -n 1 "$err") in
    "codegen-corpus-diff: $1 between "*) report 0 "$2 gives $1" ;;
    *) report 1 "$2 gives $1" "$(tail -n 1 "$err")" ;;
  esac
}
untouched() { # the planted repository as the fixture left it, the subject's scratch removed
  snapshot >"$TMP/after" 2>&1
  if cmp -s "$TMP/before" "$TMP/after"; then report 0 "the planted repository is left as it was"
  else report 1 "the planted repository is left as it was" "$(diff "$TMP/before" "$TMP/after" | tr '\n' '|')"
  fi
  if [ -z "$(ls -A "$TMP/subject-tmp")" ]; then report 0 "the subject's scratch directory is removed"
  else report 1 "the subject's scratch directory is removed" "left: $(ls -A "$TMP/subject-tmp" | tr '\n' ' ')"
  fi
}
fixture() { # abandon the leg when the shared fixture is not what its checks assume
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted repository could not be built"; return 1; }
}
short() { git -C "$R" rev-parse --short=12 "$1"; }
kfile=plain/emit/runtest-emit/emit/build_files/emit/k.c
vfile=plain/emit/runtest-emit-variant/emit/build_files/emit/k.c
src=test/operations/codegen_text_inventory.expected

leg1() {
  fixture || return
  run base renumbered
  expect_rc "counters renumbered by a bijection, a difference all the same" 1
  has "the file is labelled RENUMBERED" "$err" "codegen-corpus-diff: RENUMBERED $kfile"
  has "and its raw diff is printed" "$out" "+++ head/$kfile"
  has "renumbered copies pair across hashes, including duplicate content" "$err" \
    "codegen-corpus-diff: RENUMBERED between $(short base) and $(short renumbered) over 2 alias(es) ($src at both revisions), modes: plain: 3 identical, 3 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  run base mixed
  expect_rc "a renumbering and a new file" 1
  verdict_is "RENUMBERED + ADDED/REMOVED" "renumbering with a genuine addition"
  run base copy_operator
  expect_rc "a changed operator in one process-owned copy" 1
  lacks "the plain file is unchanged" "$err" "$kfile"
  has "an earlier writer cannot hide behind a new hash" "$err" \
    "codegen-corpus-diff: DIFFERS between $(short base) and $(short copy_operator) over 2 alias(es) ($src at both revisions), modes: plain: 5 identical, 0 RENUMBERED, 1 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  has "the raw copy diff shows the operator" "$out" \
    '+for (int i4 = 0; i4 < 4; ++i4) { v7_acc -= n12[i4]; log("lane i7"); /* i8 */ }'
  run --out "$TMP/crossed" copy_operator copy_reversed
  expect_rc "two writers renumbered in opposite hash order" 1
  # Keep the fixture discriminating if the emitter's bytes change.
  local LC_ALL=C left right
  left=$(grep -hoF -e '+=' -e '-=' "$TMP/crossed/base/${kfile%/k.c}"/k_pidX_nX_run3.c.*)
  right=$(grep -hoF -e '+=' -e '-=' "$TMP/crossed/head/${kfile%/k.c}"/k_pidX_nX_run3.c.*)
  case "$left $right" in
    $'+=\n-= -=\n+=' | $'-=\n+= +=\n-=') report 0 "the writers swap hash order" ;;
    *) report 1 "the writers swap hash order" "base: $left; head: $right" ;;
  esac
  has "renumbered writers match across opposite hash orders" "$err" \
    "codegen-corpus-diff: RENUMBERED between $(short copy_operator) and $(short copy_reversed) over 2 alias(es) ($src at both revisions), modes: plain: 3 identical, 3 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  run base copy_extra
  expect_rc "a third copy beside two identical pairs" 1
  verdict_is DIFFERS "a changed copy count for a shared name"
  run base extra
  expect_rc "a file added under an unchanged alias" 1
  has "only the file set differs" "$err" \
    "codegen-corpus-diff: ADDED/REMOVED between $(short base) and $(short extra) over 2 alias(es) ($src at both revisions), modes: plain: 6 identical, 0 RENUMBERED, 0 DIFFERS, 1 ADDED, 0 REMOVED, 0 STATUS"
  untouched
}
harness_leg_run '1: a renumbering is labelled RENUMBERED and exits 1: the verdict is byte identity' leg1

leg2() {
  fixture || return
  run --out "$TMP/kept2" base changed
  expect_rc "a changed emission" 1
  has "the variant's file DIFFERS" "$err" "codegen-corpus-diff: DIFFERS    $vfile"
  lacks "the other alias's file of the same name does not" "$err" "$kfile"
  has "the diff is labelled by side" "$out" "+++ head/$vfile"
  has "with the old text" "$out" '-variant of i1'
  has "and the new" "$out" '+variant of i1, changed'
  if cmp -s "$TMP/kept2/corpus.diff" "$out"; then report 0 "the kept diff is the one printed"
  else report 1 "the kept diff is the one printed" "$(diff "$TMP/kept2/corpus.diff" "$out" | head -n 8 | tr '\n' '|')"
  fi
  has "each alias's file is harvested apart: the kernel's" "$TMP/kept2/base/$kfile" \
    'for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i7"); /* i8 */ }'
  has "and the variant's" "$TMP/kept2/base/$vfile" 'variant of i1'
  local named
  named=$(cd "$TMP/kept2/base/${kfile%/k.c}" && ls k_pidX_nX_run3.c.* 2>/dev/null | wc -l | tr -d ' ')
  local f sum good=0
  for f in "$TMP/kept2/base/${kfile%/k.c}"/k_pidX_nX_run3.c.*; do
    [ "${f##*/}" = "k_pidX_nX_run3.c.$(git hash-object --no-filters -- "$f")" ] && good=$((good + 1))
  done
  if [ "$good" = 2 ]; then
    report 0 "each is named by its own bytes' object id, never by the order found"
  else report 1 "each is named by its own bytes' object id, never by the order found" \
    "$(ls "$TMP/kept2/base/${kfile%/k.c}" | tr '\n' ' ')"
  fi
  if [ "$named" = 2 ] && [ ! -e "$TMP/kept2/base/${kfile%/k.c}/k_pidX_nX_run3.c" ]; then
    report 0 "two processes' files of one name are kept without pid and nonce, named by content"
  else report 1 "two processes' files of one name are kept without pid and nonce, named by content" \
    "$(ls "$TMP/kept2/base/${kfile%/k.c}" | tr '\n' ' ')"
  fi
  has "the rule saw debug files on, the search off and no routine logging" "$TMP/kept2/base/$kfile" \
    'debug=true search=false log='
  has "each side's statuses are kept" "$TMP/kept2/head.status" 'plain @emit/runtest-emit-variant 0 3'
  untouched
}
harness_leg_run '2: a changed emission exits 1, DIFFERS and diffed, each alias harvested apart' leg2

leg3() {
  fixture || return
  run base merged
  expect_rc "negative control: two loop symbols merged into one" 1
  has "is DIFFERS: the renaming must be a bijection" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run base node
  expect_rc "negative control: a tensor node id changed" 1
  has "is DIFFERS: node ids are not renamed" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run base literal
  expect_rc "negative control: a counter the code does not name, changed inside a string" 1
  has "is DIFFERS: a literal keeps the digits of a counter no code names" "$err" \
    "codegen-corpus-diff: DIFFERS    $kfile"
  run base in_comment
  expect_rc "negative control: a counter the code does not name, changed inside a comment" 1
  has "is DIFFERS: so does a comment" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run base padded
  expect_rc "negative control: a loop symbol spelled with a leading zero" 1
  has "is DIFFERS: a zero-padded spelling is no minted counter" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  untouched
}
harness_leg_run '3: negative controls: a merged symbol, a node id, a literal, a comment, a padding DIFFER' leg3

leg4() {
  fixture || return
  run base added
  expect_rc "an alias the base lacks" 1
  has "is a STATUS" "$err" "codegen-corpus-diff: STATUS     plain @emit/runtest-new: base exit 1, head exit 0"
  has "and its file ADDED" "$err" "codegen-corpus-diff: ADDED      plain/emit/runtest-new/emit/build_files/emit/k.c"
  has "named on stdout" "$out" "Only in head: plain/emit/runtest-new/emit/build_files/emit/k.c"
  lacks "an alias of another section is not built" "$err" 'runtest-other'
  untouched
}
harness_leg_run '4: an alias one side lacks is a STATUS, its files ADDED' leg4

leg5() {
  fixture || return
  mkdir -p "$TMP/elsewhere"
  DUNE_BUILD_DIR="$TMP/elsewhere" run base base
  expect_rc "a revision against itself, under an exported DUNE_BUILD_DIR" 0
  if [ -z "$(ls -A "$TMP/elsewhere")" ]; then report 0 "the builds stay in the throwaway worktree"
  else report 1 "the builds stay in the throwaway worktree" "DUNE_BUILD_DIR got: $(ls -A "$TMP/elsewhere" | tr '\n' ' ')"
  fi
  lacks "a file named after its process pairs with its other run's" "$err" '_pid'
  has "the corpus was counted, not vacuously equal" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short base) over 6 file(s) from 2 alias(es) ($src at both revisions), modes: plain: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  has "a file outside the corpus's extensions is counted apart" "$err" \
    'codegen-corpus-diff: not compared (outside the corpus'"'"'s extensions): 4 .so'
  untouched
}
harness_leg_run '5: a revision against itself exits 0 over a counted corpus, whatever DUNE_BUILD_DIR says' leg5

leg6() {
  fixture || return
  OCANNL_BACKEND=cc run --logged --out "$TMP/kept6" base base
  expect_rc "--logged, a revision against itself" 0
  has "the logged build ran with routine logging on" "$TMP/kept6/head/logged/emit/runtest-emit/emit/build_files/emit/k.c" \
    'debug=true search=false log=true'
  has "both modes are counted" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short base) over 12 file(s) from 2 alias(es) ($src at both revisions), modes: plain logged: 12 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  printf '# the kernel alone\n\n@emit/runtest-emit\n' >"$TMP/targets"
  run --targets "$TMP/targets" base changed
  expect_rc "--targets leaving the changed variant out" 0
  has "builds only what it names" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short changed) over 3 file(s) from 1 alias(es) (--targets $TMP/targets), modes: plain: 3 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  untouched
}
harness_leg_run '6: --logged adds a routine-logging build, --targets replaces the inventory' leg6

leg7() {
  fixture || return
  run base broken
  expect_rc "a revision whose build emits nothing" 2 \
    "codegen-corpus-diff: head ($(git -C "$R" rev-parse broken)): no emitted source under any build_files/ of 2 alias(es) in the plain build: nothing to compare"
  if [ -s "$out" ]; then report 1 "and prints no diff" "$(head -n 8 "$out" | tr '\n' '|')"
  else report 0 "and prints no diff"
  fi
  OCANNL_BACKEND=cc run --logged logblind logblind
  expect_rc "a --logged run whose logged builds emit nothing" 2 \
    "codegen-corpus-diff: base ($(git -C "$R" rev-parse logblind)): no emitted source under any build_files/ of 2 alias(es) in the logged build: nothing to compare"
  run base unlisted
  expect_rc "an inventory without its alias section" 2 \
    "codegen-corpus-diff: cannot read the alias section of test/operations/codegen_text_inventory.expected at $(short unlisted): NO SECTION"
  run base noinventory
  expect_rc "a head without the inventory" 2 \
    "codegen-corpus-diff: no test/operations/codegen_text_inventory.expected at $(short noinventory)"
  run --list base emptysection
  expect_rc "a head whose section lists no alias, the base's list notwithstanding" 2 \
    "codegen-corpus-diff: cannot read the alias section of test/operations/codegen_text_inventory.expected at $(short emptysection): NO ALIAS"
  printf '@emit/runtest-emit\n@emit/runtest-misspelt\n' >"$TMP/misspelt"
  run --targets "$TMP/misspelt" base base
  expect_rc "a target neither revision defines, beside one that both do" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): plain @emit/runtest-misspelt (empty-alias)"
  printf '@emit/runtest-emit\nemit/runtest-emit-variant\n' >"$TMP/badtargets"
  run --targets "$TMP/badtargets" base base
  expect_rc "a targets line that is not an alias" 2 \
    "codegen-corpus-diff: not an alias: 'emit/runtest-emit-variant' (--targets $TMP/badtargets)"
  run --targets "$TMP/none" base base
  expect_rc "a targets file that does not exist" 2 "codegen-corpus-diff: --targets $TMP/none is not a file"
  mkdir -p "$TMP/exists"
  run --out "$TMP/exists" base base
  expect_rc "an --out directory that exists" 2 "codegen-corpus-diff: --out $TMP/exists already exists"
  run
  expect_rc "no revision" 2 "codegen-corpus-diff: usage: tools/codegen-corpus-diff.sh"
  run base renumbered changed
  expect_rc "three revisions" 2 "codegen-corpus-diff: usage: tools/codegen-corpus-diff.sh"
  run base no-such-revision
  expect_rc "an unresolvable revision" 2 'codegen-corpus-diff: HEAD does not resolve to a commit: no-such-revision'
  run -j 0 base renumbered
  expect_rc "a zero job count" 2 "codegen-corpus-diff: -j needs a positive count, not '0'"
  untouched
}
harness_leg_run '7: a blind corpus, a missing inventory or alias and usage errors exit 2' leg7

leg8() {
  fixture || return
  run --list base added
  expect_rc "--list over two revisions' inventories" 0
  printf '@emit/runtest-emit\n@emit/runtest-emit-variant\n@emit/runtest-new\n' >"$TMP/want"
  if cmp -s "$TMP/want" "$out"; then report 0 "prints their union, sorted, one alias per line"
  else report 1 "prints their union, sorted, one alias per line" "$(tr '\n' '|' <"$out")"
  fi
  untouched
  run --list --out "$TMP/never" base
  expect_rc "--list with --out" 2 "codegen-corpus-diff: --list builds nothing: --out has nothing to keep"
  run --rewrites --list base real_inventory
  expect_rc "a revision without the rewrite section" 2 "NO SECTION"
  run --rewrites --targets "$src" --list real_inventory
  expect_rc "two sources of aliases" 2 "--rewrites and --targets are mutually exclusive"
  run --rewrites --list real_inventory real_inventory
  expect_rc "the rewrite section of the working inventory" 0
  local name
  for name in online_softmax online_softmax_block_mma online_softmax_fast_math prefix_scan \
    prefix_scan_fp_licences winograd_conv fp_licence_values; do
    has "rewrite route $name" "$out" "@test/operations/runtest-$name"
  done
  untouched
  # This repository's own inventory, committed at HEAD: the section the subject reads by default.
  rc=0
  TMPDIR="$TMP/subject-tmp" "$subject" --list HEAD >"$out" 2>"$err" || rc=$?
  expect_rc "--list over this repository's inventory at HEAD" 0
  if [ -s "$out" ] && ! grep -qv '^@' "$out"; then
    report 0 "lists its aliases ($(wc -l <"$out" | tr -d ' '))"
  else report 1 "lists its aliases" "$(head -n 8 "$out" | tr '\n' '|')"
  fi
}
harness_leg_run '8: --list prints the aliases, here and over the inventory of this repository' leg8

leg9() {
  fixture || return
  local real_comm stub
  real_comm=$(command -v comm)
  stub="$TMP/stub-fails"
  mkdir -p "$stub"
  printf '#!/bin/sh\n"%s" "$@" | head -n 1\nexit 1\n' "$real_comm" >"$stub/comm"
  chmod +x "$stub/comm"
  PATH="$stub:$PATH" run base base
  expect_rc "a comm that fails after one line" 2 "codegen-corpus-diff: comm failed"
  stub="$TMP/stub-short"
  mkdir -p "$stub"
  printf '#!/bin/sh\n"%s" "$@" | head -n 1\n' "$real_comm" >"$stub/comm"
  chmod +x "$stub/comm"
  PATH="$stub:$PATH" run base base
  expect_rc "a comm that stops after one line and succeeds" 2 "codegen-corpus-diff: the file lists do not add up"
  stub="$TMP/stub-hash"
  mkdir -p "$stub"
  printf '#!/bin/sh\nif [ "$1" = hash-object ]; then echo 0123456789abcdef0123456789abcdef01234567; exit 0; fi\nexec "%s" "$@"\n' \
    "$(command -v git)" >"$stub/git"
  chmod +x "$stub/git"
  PATH="$stub:$PATH" run base base
  expect_rc "a hash shared by two processes' different files" 2 "but differ"
  stub="$TMP/stub-cmp"
  mkdir -p "$stub"
  printf '#!/bin/sh\nexit 2\n' >"$stub/cmp"
  chmod +x "$stub/cmp"
  PATH="$stub:$PATH" run base base
  expect_rc "a cmp that cannot compare" 2 "codegen-corpus-diff: cmp failed (exit 2)"
  untouched
}
harness_leg_run '9: an interrupted enumeration exits 2, never a verdict over part of the corpus' leg9

leg10() {
  fixture || return
  printf '@emit/runtest-nested\n' >"$TMP/nested"
  run --targets "$TMP/nested" --out "$TMP/kept10" base base
  expect_rc "an alias whose action prints the unknown-alias diagnostic naming it" 0
  has "it is built and compared on both sides, its failure alike" "$TMP/kept10/head.status" \
    'plain @emit/runtest-nested 1 3'
  # Two process-owned files of one name whose POSIX cksum and size collide (wrgrqzxaf, gagamunts):
  # named by their object ids, each pairs with its own bytes whatever order they are found in.
  local d f good=0
  d=$TMP/kept10/base/plain/emit/runtest-nested/emit/build_files/nested
  for f in "$d"/c_pidX_nX_run1.c.*; do
    [ "${f##*/}" = "c_pidX_nX_run1.c.$(git hash-object --no-filters -- "$f")" ] && good=$((good + 1))
  done
  if [ "$good" = 2 ]; then report 0 "two colliding-cksum files are named apart by their own bytes"
  else report 1 "two colliding-cksum files are named apart by their own bytes" "$(ls "$d" | tr '\n' ' ')"
  fi
  run --out "$TMP/kept10b" hostonly hostonly
  expect_rc "an inventory alias this host builds at neither revision, failing alike" 0
  has "its equal statuses are compared and kept" "$TMP/kept10b/head.status" 'plain @emit/runtest-elsewhere 1 0'
  has "it is named NO CORPUS (empty-alias), never passed over in silence" "$err" \
    'codegen-corpus-diff: NO CORPUS (empty-alias) plain @emit/runtest-elsewhere: exit 1 on both sides, no file'
  has "and counted in the verdict with its kind" "$err" \
    "codegen-corpus-diff: no difference between $(short hostonly) and $(short hostonly) over 6 file(s) from 3 alias(es) ($src at both revisions), modes: plain: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS; 1 alias build(s) with NO CORPUS (1 empty-alias)"
  # The same alias, its head build killed: a different exit status is a STATUS, whatever the
  # sides emitted. A dune on PATH that dies with 137 for that alias at the head commit alone.
  local stub="$TMP/stub-killed" head_sha
  head_sha=$(git -C "$R" rev-parse hostonly)
  mkdir -p "$stub"
  # STUB_ALIAS (default runtest-elsewhere) exits STUB_RC (default 137) at the commit KILL_AT.
  printf '#!/bin/sh\ncase "$*" in *@emit/${STUB_ALIAS:-runtest-elsewhere}*)\n  for a in "$@"; do case $prev in --root) root=$a ;; esac; prev=$a; done\n  [ "$(git -C "$root" rev-parse HEAD)" = "$KILL_AT" ] && exit "${STUB_RC:-137}" ;;\nesac\nexec "%s" "$@"\n' \
    "$(command -v dune)" >"$stub/dune"
  chmod +x "$stub/dune"
  KILL_AT=$head_sha PATH="$stub:$PATH" run base hostonly
  expect_rc "the head's build of an alias killed" 2 \
    "codegen-corpus-diff: head: a build did not run to its end (exit 126 or more: not executable, not found, a signal): plain @emit/runtest-elsewhere exit 137"
  # Killed on both sides alike: still no verdict, never two failures agreeing.
  KILL_AT=$head_sha PATH="$stub:$PATH" run hostonly hostonly
  expect_rc "the same alias killed on both sides" 2 \
    "codegen-corpus-diff: base: a build did not run to its end (exit 126 or more: not executable, not found, a signal): plain @emit/runtest-elsewhere exit 137"
  # --targets: a misspelt target beside an emitting sibling, its two failures unalike (1 at base,
  # 2 at head): still built at neither revision, a refusal, never a difference.
  printf '@emit/runtest-emit\n@emit/runtest-misspelt\n' >"$TMP/misspelt2"
  STUB_ALIAS=runtest-misspelt STUB_RC=2 KILL_AT=$head_sha PATH="$stub:$PATH" run --targets "$TMP/misspelt2" base hostonly
  expect_rc "a misspelt target failing 1 at base and 2 at head" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): plain @emit/runtest-misspelt (NO CORPUS)"
  # The head's dune not found for it (127): no build ran, a refusal.
  STUB_ALIAS=runtest-misspelt STUB_RC=127 KILL_AT=$head_sha PATH="$stub:$PATH" run --targets "$TMP/misspelt2" base hostonly
  expect_rc "a target whose head build found no dune (127)" 2 \
    "codegen-corpus-diff: head: a build did not run to its end (exit 126 or more: not executable, not found, a signal): plain @emit/runtest-misspelt exit 127"
  run hostonly dropped
  expect_rc "an alias the head's inventory drops, failing alike on both sides" 1
  verdict_is DIFFERS "an inventory change alone"
  has "is an INVENTORY difference" "$err" \
    'codegen-corpus-diff: INVENTORY  @emit/runtest-elsewhere: listed at base only'
  untouched
}
harness_leg_run '10: whether an alias is defined is asked of dune, never read from a build log' leg10

leg11() {
  fixture || return
  local spelling
  for spelling in @emit/virt/vdeep @emit/vdeep; do
    printf '%s\n' "$spelling" >"$TMP/deep"
    rm -rf "$TMP/kept11"
    run --targets "$TMP/deep" --out "$TMP/kept11" base base
    expect_rc "an alias of a directory dune creates, as $spelling" 0
    if [ -f "$TMP/kept11/base/plain/${spelling#@}/emit/virt/build_files/virt/d.c" ]; then
      report 0 "  is built and harvested"
    else report 1 "  is built and harvested" "$(cd "$TMP/kept11/base" && find . -type f | tr '\n' ' ')"
    fi
  done
  OCANNL_BACKEND=cc run --logged --out "$TMP/kept11b" modedep modedep
  expect_rc "an inventory alias enabled only under routine logging" 0
  has "emits nothing in the plain build, on both sides alike" "$TMP/kept11b/base.status" \
    'plain @emit/runtest-logonly 0 0'
  if [ -f "$TMP/kept11b/head/logged/emit/runtest-logonly/emit/build_files/lo/l.c" ]; then
    report 0 "and built and harvested in the logged one"
  else report 1 "and built and harvested in the logged one" "$(cd "$TMP/kept11b/head" && find . -type f | tr '\n' ' ')"
  fi
  untouched
}
harness_leg_run '11: every alias is built as dune builds it: dune-made directories, recursion, modes' leg11

leg12() {
  fixture || return
  # Build and keep a base corpus under OCANNL_BACKEND=cc.
  OCANNL_BACKEND=cc run --out "$TMP/kept12" base changed
  expect_rc "initial run keeping base corpus" 1
  cp "$out" "$TMP/kept12.diff.orig"
  tail -n 1 "$err" >"$TMP/kept12.verdict.orig"
  has "base.key records format=2" "$TMP/kept12/base.key" 'format=2'
  has "base.key records base_sha" "$TMP/kept12/base.key" "base_sha=$(git -C "$R" rev-parse base)"
  has "base.key records backend=cc" "$TMP/kept12/base.key" 'backend=cc'
  has "base.key records modes=plain" "$TMP/kept12/base.key" 'modes=plain'
  has "base.key records worktree_path_embedded=no" "$TMP/kept12/base.key" 'worktree_path_embedded=no'
  # Reuse the kept base corpus for the same head: identical diff and verdict.
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" --out "$TMP/reused12" base changed
  expect_rc "reused base corpus matches full run exit status" 1
  if cmp -s "$TMP/kept12.diff.orig" "$out"; then report 0 "reused base corpus prints identical diff"
  else report 1 "reused base corpus prints identical diff" "$(diff "$TMP/kept12.diff.orig" "$out" | head -n 8 | tr '\n' '|')"
  fi
  if cmp -s "$TMP/kept12.verdict.orig" <(tail -n 1 "$err"); then report 0 "reused base corpus prints identical verdict line"
  else report 1 "reused base corpus prints identical verdict line" "got: $(tail -n 1 "$err") vs orig: $(cat "$TMP/kept12.verdict.orig")"
  fi
  if [ -f "$TMP/reused12/head.status" ] && [ -f "$TMP/reused12/corpus.diff" ]; then
    report 0 "--out with --base-corpus keeps head.status and corpus.diff"
  else report 1 "--out with --base-corpus keeps head.status and corpus.diff" "$(ls "$TMP/reused12" | tr '\n' ' ')"
  fi
  # Reuse against a different head (base itself -> exit 0) with the two unconditionally overwritten
  # build settings varied in caller env.
  OCANNL_BACKEND=cc OCANNL_AUTOTUNE_SEARCH=true OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=false run --base-corpus "$TMP/kept12" base base
  expect_rc "reused base corpus against base exits 0 despite overwritten build vars" 0
  # Refusal: another base SHA.
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" changed changed
  expect_rc "base corpus from another SHA is refused" 2 "base_sha mismatch"
  # Refusal: another backend.
  OCANNL_BACKEND=cuda run --base-corpus "$TMP/kept12" base changed
  expect_rc "base corpus from another backend is refused" 2 "backend mismatch"
  # Refusal: another mode (--logged vs plain).
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" --logged base changed
  expect_rc "base corpus from another mode is refused" 2 "modes mismatch"
  # Refusal: changed OCANNL_* setting reaching the build.
  OCANNL_BACKEND=cc OCANNL_DEFAULT_PREC=double run --base-corpus "$TMP/kept12" base changed
  expect_rc "base corpus with different OCANNL_* setting is refused" 2 "ocannl_env mismatch (OCANNL_DEFAULT_PREC)"
  # Refusal: changed build-reaching OCANNL_TOOL_* hook (e.g. OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE).
  OCANNL_BACKEND=cc OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE=1 run --base-corpus "$TMP/kept12" base changed
  expect_rc "base corpus with different OCANNL_TOOL_* build hook is refused" 2 "ocannl_env mismatch (OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE)"
  # Refusal: unresolved auto backend cannot be reused across runs/hosts.
  OCANNL_BACKEND= OCANNL_NO_CONFIG_FILE=true run --out "$TMP/auto12" cccfg cccfg
  expect_rc "plain run with unresolved auto backend succeeds and records backend=auto" 0
  has "auto base.key records backend=auto" "$TMP/auto12/base.key" 'backend=auto'
  OCANNL_BACKEND= OCANNL_NO_CONFIG_FILE=true run --base-corpus "$TMP/auto12" cccfg cccfg
  expect_rc "reusing a base corpus with unresolved auto backend is refused" 2 "backend unresolved (auto)"
  # Refusal: --out nested inside --base-corpus (directly or via symlink) must not corrupt the retained base.
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" --out "$TMP/kept12/base/retry" base changed
  expect_rc "--out inside --base-corpus is refused" 2 "lies inside --base-corpus"
  if [ ! -e "$TMP/kept12/base/retry" ]; then report 0 "nested --out directory is not created"
  else report 1 "nested --out directory is not created" "created $TMP/kept12/base/retry"
  fi
  ln -s "$TMP/kept12" "$TMP/link12"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" --out "$TMP/link12/base/retry" base changed
  expect_rc "--out inside --base-corpus via symlink is refused" 2 "lies inside --base-corpus"
  # Parent traversal through a missing directory inside --base-corpus writes through the validated
  # canonical destination without creating any directory inside --base-corpus.
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" --out "$TMP/kept12/base/probe/../../../retry12" base base
  expect_rc "--out traversing out of --base-corpus succeeds at canonical sibling" 0
  if [ ! -e "$TMP/kept12/base/probe" ] && [ -f "$TMP/retry12/head.status" ]; then
    report 0 "no intermediate directory is created inside --base-corpus"
  else
    report 1 "no intermediate directory is created inside --base-corpus" \
      "probe_exists=$( [ -e "$TMP/kept12/base/probe" ] && echo yes || echo no ) retry_status=$( [ -f "$TMP/retry12/head.status" ] && echo yes || echo no )"
  fi
  # Refusal: previous key format (format=1) is refused.
  cp -R "$TMP/kept12" "$TMP/fmt1_12"
  sed 's/^format=2$/format=1/' "$TMP/fmt1_12/base.key" >"$TMP/fmt1_12/base.key.new" &&
    mv "$TMP/fmt1_12/base.key.new" "$TMP/fmt1_12/base.key"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/fmt1_12" base changed
  expect_rc "previous key format (format=1) is refused" 2 "format mismatch: base corpus has format=1, expected 2"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" base base
  expect_rc "retained base corpus remains reusable after nested --out refusal" 0
  # Refusal: head adds an alias to the inventory.
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept12" base added
  expect_rc "base corpus when head adds an inventory alias is refused" 2 "aliases mismatch"
  # Refusal: missing base.key.
  cp -R "$TMP/kept12" "$TMP/nokey12"
  rm -f "$TMP/nokey12/base.key"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/nokey12" base changed
  expect_rc "base corpus without base.key is refused" 2 "missing base.key"
  # Refusal: truncated base tree (file count differs from base.status).
  cp -R "$TMP/kept12" "$TMP/trunc12"
  rm -f "$TMP/trunc12/base/$kfile"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/trunc12" base changed
  expect_rc "truncated base corpus tree is refused" 2 "file count mismatch"
  # Refusal: missing base.status.
  cp -R "$TMP/kept12" "$TMP/nostatus12"
  rm -f "$TMP/nostatus12/base.status"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/nostatus12" base changed
  expect_rc "base corpus without base.status is refused" 2 "missing base.status"
  # Refusal: missing base log.
  cp -R "$TMP/kept12" "$TMP/nolog12"
  rm -f "$TMP/nolog12/logs/base.1.log"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/nolog12" base changed
  expect_rc "base corpus without base.1.log is refused" 2 "missing logs/base.1.log"
  # Refusal: base corpus that embeds its worktree path.
  OCANNL_BACKEND=cc run --out "$TMP/pathembed12" pathembed pathembed
  expect_rc "run whose emitter embeds worktree path builds at shared path" 0
  has "base.key records worktree_path_embedded=yes" "$TMP/pathembed12/base.key" 'worktree_path_embedded=yes'
  OCANNL_BACKEND=cc run --base-corpus "$TMP/pathembed12" pathembed pathembed
  expect_rc "base corpus embedding its worktree path is refused for reuse" 2 "worktree_path_embedded mismatch"
  # Refusal: usage errors.
  run --list --base-corpus "$TMP/kept12" base changed
  expect_rc "--list with --base-corpus is refused" 2 "--list builds nothing: --base-corpus has nothing to reuse"
  run --base-corpus "$TMP/no-such-dir" base changed
  expect_rc "missing --base-corpus directory is refused" 2 "is not a directory"
  untouched
}
harness_leg_run '12: --base-corpus reuses a kept base side and refuses every key or count mismatch' leg12

leg13() {
  fixture || return
  local b
  for b in cuda hip metal CUDA; do
    OCANNL_BACKEND=$b run --logged --out "$TMP/never-gpu-$b" base base
    expect_rc "--logged with OCANNL_BACKEND=$b is refused" 2 "13 to 22 minutes per alias"
    has "--logged refusal recommends cc ($b)" "$err" \
      "codegen-corpus-diff: --logged with GPU backend '$(printf '%s' "$b" | tr '[:upper:]' '[:lower:]')' is refused (routine logging through device printf costs 13 to 22 minutes per alias -- hours for the corpus); run --logged on cc instead (OCANNL_BACKEND=cc), or pass --allow-gpu-logged to override"
    if [ ! -e "$TMP/never-gpu-$b" ]; then report 0 "--out is not created on GPU --logged refusal ($b)"
    else report 1 "--out is not created on GPU --logged refusal ($b)" "created $TMP/never-gpu-$b"
    fi
  done
  # GPU backend resolved from test/config/ocannl_config when OCANNL_BACKEND is unset/empty.
  OCANNL_BACKEND= run --logged cudacfg cudacfg
  expect_rc "--logged with backend=cuda in ocannl_config is refused" 2 "--logged with GPU backend 'cuda' is refused"
  # Missing ocannl_config and unset OCANNL_BACKEND resolves to auto (GPU-first) and is refused.
  OCANNL_BACKEND= run --logged base base
  expect_rc "--logged with missing ocannl_config and unset OCANNL_BACKEND is refused as auto" 2 "--logged with GPU backend 'auto' is refused"
  # OCANNL_NO_CONFIG_FILE=true ignores backend=cc in ocannl_config -> auto -> refused; without it cc passes.
  OCANNL_BACKEND= run --logged cccfg cccfg
  expect_rc "--logged with backend=cc in ocannl_config is allowed" 0
  OCANNL_BACKEND= OCANNL_NO_CONFIG_FILE=true run --logged cccfg cccfg
  expect_rc "--logged with OCANNL_NO_CONFIG_FILE=true ignores backend=cc and is refused as auto" 2 "--logged with GPU backend 'auto' is refused"
  # CPU backends and both deprecated aliases are allowed.
  OCANNL_BACKEND=cc run --logged base base
  expect_rc "--logged with OCANNL_BACKEND=cc is allowed" 0
  OCANNL_BACKEND=sync_cc run --logged base base
  expect_rc "--logged with OCANNL_BACKEND=sync_cc is allowed" 0
  OCANNL_BACKEND=multicore_cc run --logged --out "$TMP/multicore" base base
  expect_rc "--logged with OCANNL_BACKEND=multicore_cc is allowed" 0
  has "multicore_cc records the canonical backend" "$TMP/multicore/base.key" 'backend=multidev_cc'
  # Explicit override allows GPU --logged.
  OCANNL_BACKEND=cuda run --logged --allow-gpu-logged base base
  expect_rc "--logged --allow-gpu-logged with OCANNL_BACKEND=cuda overrides refusal" 0
  # --allow-gpu-logged without --logged is refused.
  run --allow-gpu-logged base base
  expect_rc "--allow-gpu-logged without --logged is refused" 2 "--allow-gpu-logged requires --logged"
  untouched
}
harness_leg_run '13: --logged refuses GPU backends naming the measured cost unless --allow-gpu-logged is passed' leg13

leg14() {
  fixture || return
  OCANNL_BACKEND=cc run --logged --out "$TMP/kept14" nckinds nckinds
  expect_rc "inventory with all three NO CORPUS kinds exits 0" 0
  has "empty-alias named in plain mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (empty-alias) plain @emit/runtest-elsewhere: exit 1 on both sides, no file'
  has "empty-alias named in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (empty-alias) logged @emit/runtest-elsewhere: exit 1 on both sides, no file'
  has "unlogged-golden named for golden diff in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_gold: exit 1 on both sides, no file'
  has "unlogged-golden named for verdict failure in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_verdict: exit 1 on both sides, no file'
  has "test-failure named in plain mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (test-failure) plain @emit/runtest-always_fail: exit 1 on both sides, no file'
  has "test-failure named in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (test-failure) logged @emit/runtest-always_fail: exit 1 on both sides, no file'
  has "verdict breaks down every NO CORPUS kind" "$err" \
    "codegen-corpus-diff: no difference between $(short nckinds) and $(short nckinds) over 12 file(s) from 6 alias(es) ($src at both revisions), modes: plain logged: 12 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS; 6 alias build(s) with NO CORPUS (2 empty-alias, 2 unlogged-golden, 2 test-failure)"
  # Reusing the kept base corpus gives the exact same verdict line including NO CORPUS kinds.
  tail -n 1 "$err" >"$TMP/kept14.verdict"
  OCANNL_BACKEND=cc run --logged --base-corpus "$TMP/kept14" nckinds nckinds
  expect_rc "reused base corpus with NO CORPUS kinds exits 0" 0
  if cmp -s "$TMP/kept14.verdict" <(tail -n 1 "$err"); then
    report 0 "reused base corpus reproduces the exact NO CORPUS verdict line"
  else report 1 "reused base corpus reproduces the exact NO CORPUS verdict line" "got: $(tail -n 1 "$err")"
  fi
  # Unrecognised log (and a dune Error: diagnostic after a stanza snippet) stays plain NO CORPUS.
  local stub="$TMP/stub-unrec"
  mkdir -p "$stub"
  printf '#!/bin/sh\ncase "$*" in *@emit/runtest-always_fail*) echo "mystery failure" >&2; exit 1 ;; esac\nexec "%s" "$@"\n' \
    "$(command -v dune)" >"$stub/dune"
  chmod +x "$stub/dune"
  OCANNL_BACKEND=cc PATH="$stub:$PATH" run nckinds nckinds
  expect_rc "unrecognised log stays plain NO CORPUS" 0
  has "unrecognised alias line has no fabricated kind" "$err" \
    'codegen-corpus-diff: NO CORPUS  plain @emit/runtest-always_fail: exit 1 on both sides, no file'
  has "verdict counts unrecognised beside named kind as unclassified" "$err" \
    "codegen-corpus-diff: no difference between $(short nckinds) and $(short nckinds) over 6 file(s) from 6 alias(es) ($src at both revisions), modes: plain: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS; 2 alias build(s) with NO CORPUS (1 empty-alias, 1 unclassified)"
  local stub_err="$TMP/stub-dune-err"
  mkdir -p "$stub_err"
  printf '#!/bin/sh\ncase "$*" in *@emit/runtest-always_fail*)\n  printf '\''File "emit/dune", line 1, characters 0-5:\\n1 | (rule\\n    ^^^^^\\nError: syntax error\\n'\'' >&2\n  exit 1 ;;\nesac\nexec "%s" "$@"\n' \
    "$(command -v dune)" >"$stub_err/dune"
  chmod +x "$stub_err/dune"
  OCANNL_BACKEND=cc PATH="$stub_err:$PATH" run nckinds nckinds
  expect_rc "dune Error: diagnostic after snippet stays plain NO CORPUS" 0
  has "dune Error: is not mislabelled as test-failure" "$err" \
    'codegen-corpus-diff: NO CORPUS  plain @emit/runtest-always_fail: exit 1 on both sides, no file'
  # --targets refusals name each alias and its kind (both beside an emitting alias and when every target fails).
  printf '@emit/runtest-emit\n@emit/runtest-elsewhere\n' >"$TMP/t-empty"
  run --targets "$TMP/t-empty" nckinds nckinds
  expect_rc "--targets refusal names empty-alias" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): plain @emit/runtest-elsewhere (empty-alias)"
  printf '@emit/runtest-elsewhere\n' >"$TMP/t-empty-only"
  run --targets "$TMP/t-empty-only" nckinds nckinds
  expect_rc "--targets containing only an empty alias still classifies as empty-alias" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): plain @emit/runtest-elsewhere (empty-alias)"
  printf '@emit/runtest-emit\n@emit/runtest-always_fail\n' >"$TMP/t-fail"
  run --targets "$TMP/t-fail" nckinds nckinds
  expect_rc "--targets refusal names test-failure" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): plain @emit/runtest-always_fail (test-failure)"
  printf '@emit/runtest-emit\n@emit/runtest-unlogged_gold\n@emit/runtest-unlogged_verdict\n' >"$TMP/t-unlog"
  OCANNL_BACKEND=cc run --logged --targets "$TMP/t-unlog" nckinds nckinds
  expect_rc "--targets tolerates unlogged-golden aliases by default" 0
  has "--targets names tolerated unlogged-golden golden diff on its own line" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_gold: exit 1 on both sides, no file'
  has "--targets names tolerated unlogged-golden verdict failure on its own line" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_verdict: exit 1 on both sides, no file'
  has "--targets verdict counts tolerated unlogged-golden aliases" "$err" \
    "codegen-corpus-diff: no difference between $(short nckinds) and $(short nckinds) over 6 file(s) from 3 alias(es) (--targets $TMP/t-unlog), modes: plain logged: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS; 2 alias build(s) with NO CORPUS (2 unlogged-golden)"
  printf '@emit/runtest-unlogged_gold\n' >"$TMP/t-unlog-only"
  OCANNL_BACKEND=cc run --logged --targets "$TMP/t-unlog-only" nckinds nckinds
  expect_rc "--targets containing only an unlogged-golden alias still refuses blind corpus" 2 \
    "no emitted source under any build_files/ of 1 alias(es) in the plain build: nothing to compare"
  has "--targets blind refusal still names the tolerated unlogged-golden alias" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_gold: exit 1 on both sides, no file'
  printf '@emit/runtest-emit\n@emit/runtest-unlogged_gold\n@emit/runtest-elsewhere\n' >"$TMP/t-mixed"
  OCANNL_BACKEND=cc run --logged --targets "$TMP/t-mixed" nckinds nckinds
  expect_rc "--targets with unlogged-golden beside empty-alias still refuses empty-alias" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): plain @emit/runtest-elsewhere (empty-alias), logged @emit/runtest-elsewhere (empty-alias)"
  # Mismatched nonzero exits on an unlogged-golden alias under --targets are refused, never tolerated.
  local stub_mm="$TMP/stub-unlog-mismatch"
  mkdir -p "$stub_mm"
  printf '#!/bin/sh\ncase "$*" in *@emit/runtest-unlogged_gold*)\n  if [ "${OCANNL_DEBUG_LOG_FROM_ROUTINES:-}" = true ]; then\n    printf '\''File "emit/unlogged_gold.expected", line 1, characters 0-0:\\n--- a\\n'\'' >&2\n    if [ -f "%s/seen-base" ]; then exit 2; else : >"%s/seen-base"; exit 1; fi\n  fi ;;\nesac\nexec "%s" "$@"\n' \
    "$stub_mm" "$stub_mm" "$(command -v dune)" >"$stub_mm/dune"
  chmod +x "$stub_mm/dune"
  OCANNL_BACKEND=cc PATH="$stub_mm:$PATH" run --logged --targets "$TMP/t-unlog" nckinds nckinds
  expect_rc "--targets refuses unlogged-golden when base and head exit statuses differ" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): logged @emit/runtest-unlogged_gold (unlogged-golden)"
  # Under CI=true, dune enables --always-show-command-line and echoes the diff command line
  # between `File "...expected", line ...:` and `diff --git` / `--- ` (gh-ocannl-2922).
  OCANNL_BACKEND=cc run_display ci --logged nckinds nckinds
  expect_rc "under CI=true, inventory with all three NO CORPUS kinds exits 0" 0
  has "under CI=true, unlogged-golden still named for golden diff in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_gold: exit 1 on both sides, no file'
  has "under CI=true, unlogged-golden still named for verdict failure in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_verdict: exit 1 on both sides, no file'
  has "under CI=true, test-failure still named in logged mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (test-failure) logged @emit/runtest-always_fail: exit 1 on both sides, no file'
  has "under CI=true, empty-alias still named in plain mode" "$err" \
    'codegen-corpus-diff: NO CORPUS (empty-alias) plain @emit/runtest-elsewhere: exit 1 on both sides, no file'
  OCANNL_BACKEND=cc run_display ci --logged --targets "$TMP/t-unlog" nckinds nckinds
  expect_rc "under CI=true, --targets still tolerates unlogged-golden" 0
  has "under CI=true, --targets names tolerated unlogged-golden golden diff" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_gold: exit 1 on both sides, no file'
  # Negative control: an unrecognised line (or prose mentioning `diff -u`) between File "...expected" and "--- " stays plain NO CORPUS.
  local stub_mid="$TMP/stub-mid-line"
  mkdir -p "$stub_mid"
  printf '#!/bin/sh\ncase "$*" in *@emit/runtest-always_fail*)\n  printf '\''File "emit/foo.expected", line 1, characters 0-0:\\nwarning: failed to run diff -u a b\\n--- a\\n'\'' >&2\n  exit 1 ;;\nesac\nexec "%s" "$@"\n' \
    "$(command -v dune)" >"$stub_mid/dune"
  chmod +x "$stub_mid/dune"
  OCANNL_BACKEND=cc PATH="$stub_mid:$PATH" run nckinds nckinds
  expect_rc "diagnostic line mentioning diff -u before --- in .expected log stays plain NO CORPUS" 0
  has "diagnostic line mentioning diff -u before --- is not mislabelled as test-failure" "$err" \
    'codegen-corpus-diff: NO CORPUS  plain @emit/runtest-always_fail: exit 1 on both sides, no file'
  OCANNL_BACKEND=cc PATH="$stub_mid:$PATH" run --logged-only --targets "$TMP/t-fail" nckinds nckinds
  expect_rc "diagnostic line mentioning diff -u is not tolerated as unlogged-golden under --logged-only --targets" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): logged @emit/runtest-always_fail (NO CORPUS)"
  untouched
}
harness_leg_run '14: NO CORPUS names empty-alias, unlogged-golden, test-failure, and keeps unrecognised plain' leg14

leg15() {
  fixture || return
  # --logged-only runs only the logged pass, never plain.
  OCANNL_BACKEND=cc run --logged-only --out "$TMP/kept15" base base
  expect_rc "--logged-only, a revision against itself" 0
  has "--logged-only verdict says modes: logged" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short base) over 6 file(s) from 2 alias(es) ($src at both revisions), modes: logged: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  has "--logged-only ran with routine logging on" "$TMP/kept15/head/logged/emit/runtest-emit/emit/build_files/emit/k.c" \
    'debug=true search=false log=true'
  if [ ! -e "$TMP/kept15/head/plain" ] && [ ! -e "$TMP/kept15/base/plain" ] &&
     ! grep -q '^plain ' "$TMP/kept15/head.status" && [ "$(wc -l <"$TMP/kept15/head.status" | tr -d ' ')" = 2 ]; then
    report 0 "--logged-only keeps only logged trees and status rows (no plain build)"
  else
    report 1 "--logged-only keeps only logged trees and status rows (no plain build)" \
      "status: $(tr '\n' '|' <"$TMP/kept15/head.status")"
  fi
  has "--logged-only base.key records modes=logged" "$TMP/kept15/base.key" 'modes=logged'
  # Proof that no plain build ran: plainfail fails unless OCANNL_DEBUG_LOG_FROM_ROUTINES=true.
  OCANNL_BACKEND=cc run --logged-only plainfail plainfail
  expect_rc "--logged-only succeeds when plain build would fail (no plain build ran)" 0
  has "--logged-only on plainfail verdict says modes: logged" "$err" \
    "codegen-corpus-diff: no difference between $(short plainfail) and $(short plainfail) over 6 file(s) from 2 alias(es) ($src at both revisions), modes: logged: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  OCANNL_BACKEND=cc run --logged plainfail plainfail
  expect_rc "control: --logged fails on plainfail because it runs the plain pass" 2 \
    "in the plain build: nothing to compare"
  # --base-corpus reuse with modes=logged.
  OCANNL_BACKEND=cc run --logged-only --base-corpus "$TMP/kept15" base base
  expect_rc "--base-corpus reuse matches --logged-only" 0
  OCANNL_BACKEND=cc run --logged --base-corpus "$TMP/kept15" base base
  expect_rc "--base-corpus from --logged-only is refused by --logged" 2 "modes mismatch"
  OCANNL_BACKEND=cc run --base-corpus "$TMP/kept15" base base
  expect_rc "--base-corpus from --logged-only is refused by plain run" 2 "modes mismatch"
  # GPU refusal and mutually exclusive --logged / --logged-only.
  OCANNL_BACKEND=cuda run --logged-only base base
  expect_rc "--logged-only with GPU backend is refused" 2 \
    "codegen-corpus-diff: --logged-only with GPU backend 'cuda' is refused"
  OCANNL_BACKEND=cuda run --logged-only --allow-gpu-logged base base
  expect_rc "--logged-only --allow-gpu-logged overrides GPU refusal" 0
  OCANNL_BACKEND=cc run --logged --logged-only base base
  expect_rc "--logged and --logged-only together are refused" 2 \
    "codegen-corpus-diff: --logged and --logged-only are mutually exclusive"
  # --logged-only --targets tolerates unlogged-golden, refuses empty-alias and test-failure.
  printf '@emit/runtest-emit\n@emit/runtest-unlogged_gold\n@emit/runtest-unlogged_verdict\n' >"$TMP/t15-unlog"
  OCANNL_BACKEND=cc run --logged-only --targets "$TMP/t15-unlog" nckinds nckinds
  expect_rc "--logged-only --targets tolerates unlogged-golden aliases" 0
  has "--logged-only --targets names tolerated unlogged-golden golden diff" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_gold: exit 1 on both sides, no file'
  has "--logged-only --targets names tolerated unlogged-golden verdict failure" "$err" \
    'codegen-corpus-diff: NO CORPUS (unlogged-golden) logged @emit/runtest-unlogged_verdict: exit 1 on both sides, no file'
  has "--logged-only --targets verdict counts tolerated unlogged-golden aliases" "$err" \
    "codegen-corpus-diff: no difference between $(short nckinds) and $(short nckinds) over 3 file(s) from 3 alias(es) (--targets $TMP/t15-unlog), modes: logged: 3 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS; 2 alias build(s) with NO CORPUS (2 unlogged-golden)"
  printf '@emit/runtest-emit\n@emit/runtest-always_fail\n' >"$TMP/t15-fail"
  OCANNL_BACKEND=cc run --logged-only --targets "$TMP/t15-fail" nckinds nckinds
  expect_rc "--logged-only --targets still refuses test-failure" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): logged @emit/runtest-always_fail (test-failure)"
  printf '@emit/runtest-emit\n@emit/runtest-elsewhere\n' >"$TMP/t15-empty"
  OCANNL_BACKEND=cc run --logged-only --targets "$TMP/t15-empty" nckinds nckinds
  expect_rc "--logged-only --targets still refuses empty-alias" 2 \
    "codegen-corpus-diff: built at neither revision (a nonzero exit and no file on both sides): logged @emit/runtest-elsewhere (empty-alias)"
  printf '@emit/runtest-unlogged_gold\n' >"$TMP/t15-only"
  OCANNL_BACKEND=cc run --logged-only --targets "$TMP/t15-only" nckinds nckinds
  expect_rc "--logged-only --targets with only unlogged-golden still refuses blind corpus" 2 \
    "in the logged build: nothing to compare"
  untouched
}
harness_leg_run '15: --logged-only skips plain, enforces GPU/modes guards, and tolerates unlogged-golden under --targets' leg15

leg16() {
  fixture || return
  local seg=plain/emit/runtest-emit/emit/build_files/emit/osbm_step__seg.metal
  local part0=plain/emit/runtest-emit/emit/build_files/emit/osbm_step__seg.part0.metal
  run mbase mrenum
  expect_rc "shifted lred_, wred_, vred_, and ocannl_acc_touched_ counters exit 1" 1
  has "osbm_step__seg.metal reads RENUMBERED" "$err" "codegen-corpus-diff: RENUMBERED $seg"
  has "osbm_step__seg.part0.metal reads RENUMBERED" "$err" "codegen-corpus-diff: RENUMBERED $part0"
  has "vred_ + ocannl_acc_touched_ file reads RENUMBERED" "$err" "codegen-corpus-diff: RENUMBERED $kfile"
  has "verdict counts 3 RENUMBERED and 0 DIFFERS" "$err" \
    "codegen-corpus-diff: RENUMBERED between $(short mbase) and $(short mrenum) over 2 alias(es) ($src at both revisions), modes: plain: 1 identical, 3 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  local stub="$TMP/no-canon"
  mkdir -p "$stub"
  printf '#!/bin/sh\n[ "$3" != canon ] || exit 1\nexec "%s" "$@"\n' "$(command -v perl)" >"$stub/perl"
  chmod +x "$stub/perl"
  PATH="$stub:$PATH" run mbase mrenum
  expect_rc "normalization unavailable on different bytes" 1
  verdict_is DIFFERS "failed normalization"
  run mbase operator
  expect_rc "one changed operator amid renumbering" 1
  has "the changed operator survives normalization" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  has "a changed operator outweighs two renumbered files" "$err" \
    "codegen-corpus-diff: DIFFERS between $(short mbase) and $(short operator) over 2 alias(es) ($src at both revisions), modes: plain: 1 identical, 2 RENUMBERED, 1 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  run mbase mbad_kind
  expect_rc "negative control: lred_v changed to wred_v" 1
  has "is DIFFERS: derivation prefix changed" "$err" "codegen-corpus-diff: DIFFERS    $part0"
  run mbase mbad_chain
  expect_rc "negative control: vred_ chain index changed" 1
  has "is DIFFERS: chain index is not a loop counter" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run mbase mbad_touched
  expect_rc "negative control: v<N>_ shifted without matching ocannl_acc_touched_<N>" 1
  has "is DIFFERS: scope_id bijection broken" "$err" "codegen-corpus-diff: DIFFERS    $part0"
  run mbase mbad_pad
  expect_rc "negative control: zero-padded lred_v counter" 1
  has "is DIFFERS: zero-padded lred_v is no minted counter" "$err" "codegen-corpus-diff: DIFFERS    $part0"
  untouched
}
harness_leg_run '16: canon renumbers lred_, wred_, vred_, and ocannl_acc_touched_ counters with negative controls' leg16

leg17() {
  fixture || return
  # Without --out: head fails, stderr carries bounded last 20 lines of head's dune log.
  run base statusfail
  expect_rc "STATUS when head alias fails (without --out)" 1
  verdict_is DIFFERS "a changed status outweighs removed files"
  has "STATUS line names the differing exit codes" "$err" \
    "codegen-corpus-diff: STATUS     plain @emit/runtest-emit-variant: base exit 0, head exit 1"
  if grep -qE '^codegen-corpus-diff:   head log \(last 20 of [0-9]+ line\(s\)\):$' "$err"; then
    report 0 "STATUS prints bounded head log header without --out"
  else report 1 "STATUS prints bounded head log header without --out" "$(cat "$err")"
  fi
  has "STATUS tail includes failing marker" "$err" "codegen-corpus-diff:     | FAIL_REASON_MARKER"
  has "STATUS tail includes final line" "$err" "codegen-corpus-diff:     | status-line-35"
  lacks "STATUS tail drops earlier lines beyond the 20-line bound" "$err" "status-line-01"
  lacks "STATUS does not print passing base side log" "$err" "codegen-corpus-diff:   base log"
  # With --out: bounded tail on stderr AND full log kept on disk.
  run --out "$TMP/kept17" base statusfail
  expect_rc "STATUS when head alias fails (with --out)" 1
  has "STATUS with --out prints failing marker on stderr" "$err" "codegen-corpus-diff:     | FAIL_REASON_MARKER"
  lacks "STATUS with --out stays bounded on stderr" "$err" "status-line-01"
  if grep -qF "status-line-01" "$TMP/kept17/logs/head.2.log"; then
    report 0 "full log is still retained under --out/logs"
  else report 1 "full log is still retained under --out/logs" "$(head -n 8 "$TMP/kept17/logs/head.2.log")"
  fi
  # Reverse direction (base fails, head passes) without --out, and reusing a kept base corpus.
  OCANNL_BACKEND=cc run --allow-non-ancestor --out "$TMP/kept17b" statusfail base
  expect_rc "STATUS when base alias fails" 1
  has "STATUS base failure names exit codes" "$err" \
    "codegen-corpus-diff: STATUS     plain @emit/runtest-emit-variant: base exit 1, head exit 0"
  has "STATUS base failure prints failing marker" "$err" "codegen-corpus-diff:     | FAIL_REASON_MARKER"
  lacks "STATUS base failure drops early lines" "$err" "status-line-01"
  lacks "STATUS base failure omits passing head log" "$err" "codegen-corpus-diff:   head log"
  OCANNL_BACKEND=cc run --allow-non-ancestor --base-corpus "$TMP/kept17b" statusfail base
  expect_rc "STATUS base failure with --base-corpus also prints base log tail" 1
  has "reused base STATUS prints failing marker" "$err" "codegen-corpus-diff:     | FAIL_REASON_MARKER"
  # Both sides fail with different nonzero statuses: both failing sides' tails print.
  local stub17="$TMP/stub-status-both"
  mkdir -p "$stub17"
  printf '#!/bin/sh\ncase "$*" in *@emit/runtest-emit-variant*)\n  if [ -f "%s/seen-base" ]; then echo HEAD_EXIT2_MARKER >&2; exit 2; else : >"%s/seen-base"; echo BASE_EXIT1_MARKER >&2; exit 1; fi ;;\nesac\nexec "%s" "$@"\n' \
    "$stub17" "$stub17" "$(command -v dune)" >"$stub17/dune"
  chmod +x "$stub17/dune"
  PATH="$stub17:$PATH" run base base
  expect_rc "STATUS when both sides fail with different nonzero exits" 1
  local want_both_tail got_both_tail
  want_both_tail='codegen-corpus-diff: STATUS     plain @emit/runtest-emit-variant: base exit 1, head exit 2
codegen-corpus-diff:   base log (1 line(s)):
codegen-corpus-diff:     | BASE_EXIT1_MARKER
codegen-corpus-diff:   head log (1 line(s)):
codegen-corpus-diff:     | HEAD_EXIT2_MARKER'
  got_both_tail=$(grep -E '^codegen-corpus-diff: (STATUS|  (base|head) log|    \|)' "$err")
  if [ "$got_both_tail" = "$want_both_tail" ]; then
    report 0 "both-failing short STATUS prints exact 1-line base and head tails (no fabricated line)"
  else
    report 1 "both-failing short STATUS prints exact 1-line base and head tails (no fabricated line)" \
      "got: $(printf '%s' "$got_both_tail" | tr '\n' '|')"
  fi
  untouched
}
harness_leg_run '17: STATUS prints bounded failing-side dune log tails with and without --out' leg17

leg18() {
  fixture || return
  local root
  # Only the sibling changed the variant. The other tip added a file.
  run changed extra
  expect_rc "sibling base refused" 2 \
    "is not an ancestor of HEAD extra ($(short extra)); pass --merge-base to compare against their merge-base $(short base)"
  run --merge-base changed extra
  expect_rc "from the fork only the extra file changed" 1
  has "the resolution names the tips and their fork" "$err" \
    "codegen-corpus-diff: --merge-base: comparing with merge-base $(short base) (of changed $(short changed) and extra $(short extra))"
  verdict_is ADDED/REMOVED "the fork comparison"
  run --allow-non-ancestor changed extra
  expect_rc "direct comparison of siblings" 1
  verdict_is DIFFERS "the direct comparison"
  has "the direct comparison sees the sibling's edit" "$err" "codegen-corpus-diff: DIFFERS    $vfile"
  run --list --merge-base --allow-non-ancestor changed extra
  expect_rc "both ancestry options" 2 "--merge-base and --allow-non-ancestor are mutually exclusive"
  root=$(git -C "$R" commit-tree 'base^{tree}' -m 'unrelated root') ||
    { harness_abandon "cannot create an unrelated root"; return; }
  run --list "$root" extra
  expect_rc "unrelated histories by default" 2 "(no common ancestor)"
  run --list --merge-base "$root" extra
  expect_rc "unrelated histories under --merge-base" 2 "share no common ancestor"
  run --list --allow-non-ancestor "$root" extra
  expect_rc "unrelated histories by explicit request" 0
  untouched
}
harness_leg_run '18: a sibling base requires the merge base or an explicit direct comparison' leg18

scratch_is() { # LABEL PARENT: the run used, and removed, a directory of its own under PARENT
  local dir
  dir=$(sed -n 's/^codegen-corpus-diff: scratch directory: //p' "$err")
  case $dir in
    "$2"/codegen-corpus-diff.*)
      if [ -e "$dir" ]; then report 1 "$1 builds under $2 and leaves nothing" "left: $dir"
      else report 0 "$1 builds under $2 and leaves nothing"
      fi ;;
    *) report 1 "$1 builds under $2 and leaves nothing" "scratch directory: '$dir'" ;;
  esac
}
stated_need() { sed -n 's/.* needs \([0-9]*\) MiB there.*/\1/p' "$err"; }
refused_empty() { # USABLE MODES [OPTION]: an empty tmpfs of which one user may fill USABLE MiB
  local size=$(($1 * 1280))
  filesystem tmpfs "$size" 0 "$size"
  OCANNL_BACKEND=cc run ${3:+"$3"} base base
  expect_rc "modes: $2 on a tmpfs with $1 MiB" 2 "modes: $2 needs $(stated_need) MiB there, and $1 MiB can be used"
}
leg19() {
  fixture || return
  local need logged both size room stub step subject=$subject subject_tmpdir=
  if [ -d /var/tmp ] && [ -w /var/tmp ]; then
    run base base
    expect_rc "a run without TMPDIR" 0
    scratch_is "it" /var/tmp
    if [ "$(cat "$TMP/df-asked")" = /var/tmp ]; then report 0 "and asks what filesystem that is"
    else report 1 "and asks what filesystem that is" "asked: $(cat "$TMP/df-asked")"
    fi
  else
    skip "the /var/tmp default: this host has no writable /var/tmp"
  fi
  subject_tmpdir=$TMP/subject-tmp
  run base base
  expect_rc "a run under an explicit TMPDIR on disk" 0
  scratch_is "it" "$TMP/subject-tmp"
  # An empty tmpfs one user may fill with just under what a measured run took (5449 MiB plain, 19810
  # logged): whatever threshold the subject states, it must refuse these. The last is rog-nv-linux's
  # own /tmp, nearly empty.
  refused_empty 5400 plain
  refused_empty 19800 logged --logged-only
  refused_empty 25200 'plain logged' --logged
  filesystem tmpfs 15677360 52648 15624712
  OCANNL_BACKEND=cc run --logged-only base base
  expect_rc "a logged pass on a nearly empty 15 GiB tmpfs" 2 "and 12196 MiB can be used"
  logged=$(stated_need)
  OCANNL_BACKEND=cc run --logged base base
  both=$(stated_need)
  # The threshold itself: a tmpfs of twice the need, a fifth of it held back from what is free.
  filesystem tmpfs 1048576 1048576 0
  run base base
  need=$(stated_need)
  case ,$need,$logged,$both, in *,,* | *,0,*) harness_abandon "a refusal states no need: '$need' '$logged' '$both'"; return ;; esac
  expect_rc "a full tmpfs" 2 \
    "codegen-corpus-diff: $TMP/subject-tmp is in memory (tmpfs) and too small: the whole inventory with modes: plain needs $need MiB there, and 0 MiB can be used"
  if [ "$both" = $((need + logged)) ]; then report 0 "--logged needs what its two passes need"
  else report 1 "--logged needs what its two passes need" "$both, not $need + $logged"
  fi
  size=$((2 * need * 1024))
  room=$((need * 1024 + size / 5))
  filesystem tmpfs "$size" $((size - room + 1)) $((room - 1))
  run base base
  expect_rc "a tmpfs 1 KiB short of the need" 2 "needs $need MiB there, and $((need - 1)) MiB can be used"
  filesystem tmpfs "$size" $((size - room)) "$room"
  run base base
  expect_rc "a tmpfs with just the need" 0
  filesystem tmpfs 1048576 1048576 0
  run --list base
  expect_rc "--list, which builds nothing, on a full tmpfs" 0
  printf '@emit/runtest-emit\n' >"$TMP/one-target"
  run --targets "$TMP/one-target" base base
  expect_rc "--targets, whose need is not known, on a full tmpfs" 0
  filesystem ext4 1048576 0 1048576
  untouched
  # Cancelled at each step that makes something to remove, by a stand-in for the program that makes
  # it: as mktemp returns, as the worktree is added, and during a build. The signal goes to the
  # subject's own pid. TERM alone: a caller may have started this harness with INT or HUP ignored,
  # which no child can undo.
  stub="$TMP/stub-signal"
  mkdir -p "$stub/mktemp" "$stub/worktree" "$stub/dune" "$stub/nogit"
  printf '#!/bin/sh\necho $$ >"%s"\nexec "%s" "$@"\n' "$TMP/subject-pid" "$subject" >"$stub/subject"
  printf '#!/bin/sh\n"%s" "$@"\nkill -TERM "$(cat "%s")"\n' "$(command -v mktemp)" "$TMP/subject-pid" >"$stub/mktemp/mktemp"
  printf '#!/bin/sh\n"%s" "$@" || exit\ncase " $* " in *" worktree add "*) kill -TERM "$(cat "%s")" ;; esac\n' \
    "$(command -v git)" "$TMP/subject-pid" >"$stub/worktree/git"
  printf '#!/bin/sh\nkill -TERM "$(cat "%s")"\n' "$TMP/subject-pid" >"$stub/dune/dune"
  printf '#!/bin/sh\ncase " $* " in *" --git-common-dir "*) exit 1 ;; esac\nexec "%s" "$@"\n' "$(command -v git)" >"$stub/nogit/git"
  chmod +x "$stub"/subject "$stub"/*/*
  subject=$stub/subject
  for step in mktemp worktree dune; do
    PATH="$stub/$step:$PATH" run base base
    expect_rc "a SIGTERM during $step" 143
    untouched
  done
  scratch_is "it" "$TMP/subject-tmp"
  PATH="$stub/nogit:$PATH" run base base
  expect_rc "a repository whose git directory cannot be read" 2 "git directory"
  untouched
}
harness_leg_run '19: the scratch directory is on disk by default, refused in a small memory, and removed' leg19

finish
