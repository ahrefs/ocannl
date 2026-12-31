#!/usr/bin/env bash
# Toolchain resolution, compile-only, usage, and the merge-build config.
# The config legs match only literal requires-grammar, command, plan, recheck, post-merge,
# trigger, input, evidence and evidence-input rows against Git's tracked paths (with input globs
# matching whole paths) and the test aliases test/*/dune defines,
# and execute the extracted post-merge line offline against a local bare repository and scripted
# PR lookup (without running GitHub or ship-pr itself).
# The post-merge fixture creates directories and regular files at absent paths in private scratch
# and deletes only fixture owed-run refs in its bare repository.
# The real output leg compares fixture logs and rejects the exact unittest timing
# line while requiring the traceback, FAILED summary and failing status.
# affected-reads: benchmarks/dune benchmarks/*.py benchmarks/test/*.py benchmarks/runners/*.py benchmarks/runners/*/*.py benchmarks/ocannl_config --only '#compile-output'
# affected-reads: test/operations/dune arrayjit/lib/sketch_*.ml arrayjit/lib/autotune_replay.ml arrayjit/lib/autotune_search_state.ml arrayjit/lib/autotune_seeded.ml arrayjit/lib/autotune_ranking.ml arrayjit/lib/cost_model.ml --only '#evidence'
# Usage: tools/test-merge-build-check-compile.sh [--keep] [--only REGEX] [--list-legs]
. "$(cd "$(dirname "$0")" && pwd)/test-merge-build-check-common.sh"
# The real-dune legs build their fixtures in place, never in the caller's tree.
unset DUNE_BUILD_DIR DUNE_ROOT

if harness_leg 'without dune on PATH the opam switch supplies it #toolchain'; then
  R=$APART run "$TMP/opambin"
  if [ "$rc" = 0 ] && has 'dune is not on PATH; sourcing tools/opam-env.sh' &&
     [ "$(cat "$TMP/record")" = 'build --root . @check @test/operations/scans' ]; then
    report 0 'opam env puts the switch dune on PATH'
  else report 1 'opam env puts the switch dune on PATH' "exit $rc; $(cat "$TMP/out")"; fi
  R=$APART run "$TMP/emptyopam"
  if [ "$rc" = 1 ] && has 'no dune on PATH even after opam env' && [ ! -s "$TMP/record" ]; then
    report 0 'a switch without dune exits 1, building nothing'
  else report 1 'a switch without dune exits 1, building nothing' "exit $rc; $(cat "$TMP/out")"; fi
fi

sys_path_pin_leg() {
  local outer_bash outer_awk outer_2244 want_bash want_awk sys_dune sys_opam run_out owed_out
  local stub_dir mode got override_dir phys_real phys_decoy
  real_exec() {
    perl -MCwd=realpath -e 'my $r = realpath($ARGV[0]); exit 1 unless defined $r; print $r' "$1"
  }
  check_pin_probe() { # FILE EXPECT_SHEBANG EXPECT_DUNE
    local f=$1 expect_shebang=$2 expect_dune=$3
    local line k v sb= pb= pa= a2244= hd= ho=
    [ -f "$f" ] || return 1
    while IFS= read -r line; do
      k=${line%%=*} v=${line#*=}
      case $k in
        shebang_bash) sb=$v ;;
        path_bash) pb=$v ;;
        path_awk) pa=$v ;;
        awk_2244) a2244=$v ;;
        has_dune) hd=$v ;;
        has_opam) ho=$v ;;
      esac
    done <"$f"
    [ -n "$pb" ] && [ "$(real_exec "$pb")" = "$want_bash" ] &&
      [ -n "$pa" ] && [ "$(real_exec "$pa")" = "$want_awk" ] &&
      [ "$a2244" = "$outer_2244" ] && [ "$ho" = "$sys_opam" ] || return 1
    if [ "$expect_shebang" = 1 ]; then
      [ -n "$sb" ] && [ "$(real_exec "$sb")" = "$want_bash" ] || return 1
    fi
    if [ "$expect_dune" = 1 ]; then
      [ "$hd" = "$sys_dune" ] || return 1
    fi
  }
  outer_bash=$(type -P bash 2>/dev/null || :)
  outer_awk=$(type -P awk 2>/dev/null || :)
  [ -n "$outer_bash" ] && outer_bash=$(real_exec "$outer_bash") || { harness_abandon 'could not resolve caller bash'; return; }
  [ -n "$outer_awk" ] && outer_awk=$(real_exec "$outer_awk") || { harness_abandon 'could not resolve caller awk'; return; }
  outer_2244=$(awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }')
  # Under MSYS default copy mode, `ln -s` copies rather than symlinks; accept a verified copy there
  # while keeping strict canonical-path equality whenever pinbin holds real symlinks.
  if [ -L "$TMP/pinbin/bash" ]; then
    want_bash=$outer_bash
  elif cmp -s "$TMP/pinbin/bash" "$outer_bash"; then
    want_bash=$(real_exec "$TMP/pinbin/bash")
  else
    want_bash=$outer_bash
  fi
  if [ -L "$TMP/pinbin/awk" ]; then
    want_awk=$outer_awk
  elif cmp -s "$TMP/pinbin/awk" "$outer_awk"; then
    want_awk=$(real_exec "$TMP/pinbin/awk")
  else
    want_awk=$outer_awk
  fi
  # SYS_PATH retains /usr/bin:/bin, so compare against whatever system dune/opam exist there
  # rather than assuming /usr/bin has no opam.
  sys_dune=$(PATH=/usr/bin:/bin type -P dune 2>/dev/null || :)
  sys_opam=$(PATH=/usr/bin:/bin type -P opam 2>/dev/null || :)

  fixture sys-path-pin
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  cat >"$R/tools/fmt-check.sh" <<'PROBE'
#!/usr/bin/env bash
{
  printf 'shebang_bash=%s\n' "$BASH"
  printf 'path_bash=%s\n' "$(type -P bash 2>/dev/null || :)"
  printf 'path_awk=%s\n' "$(type -P awk 2>/dev/null || :)"
  printf 'awk_2244=%s\n' "$(awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }')"
  printf 'has_opam=%s\n' "$(type -P opam 2>/dev/null || :)"
} >"$FAKE_PIN_OUT"
exit 0
PROBE
  cat >"$R/tools/owed-run.sh" <<'PROBE'
#!/usr/bin/env bash
{
  printf 'path_bash=%s\n' "$(type -P bash 2>/dev/null || :)"
  printf 'path_awk=%s\n' "$(type -P awk 2>/dev/null || :)"
  printf 'awk_2244=%s\n' "$(awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }')"
  printf 'has_dune=%s\n' "$(type -P dune 2>/dev/null || :)"
  printf 'has_opam=%s\n' "$(type -P opam 2>/dev/null || :)"
} >"$FAKE_PIN_OUT"
exit 0
PROBE
  chmod +x "$R/tools/fmt-check.sh" "$R/tools/owed-run.sh"

  # On Linux where /usr/bin/awk is already the caller's awk, these live probes confirm non-leakage
  # while macOS under test-harnesses.sh (and the controlled stub_dir checks below) discriminate the pin.
  run_out=$TMP/pin-run.out
  rm -f "$run_out"
  FAKE_PIN_OUT=$run_out run "$TMP/dunebin"
  if [ "$rc" = 0 ] && [ ! -e "$TMP/pinbin/dune" ] && [ ! -e "$TMP/pinbin/opam" ] &&
     check_pin_probe "$run_out" 1 0; then
    report 0 'run() preserves active bash (including env shebang) and awk across SYS_PATH without leaking opam'
  else
    report 1 'run() preserves active bash (including env shebang) and awk across SYS_PATH without leaking opam' \
      "exit $rc; want bash=$want_bash awk=$want_awk $outer_2244 opam=$sys_opam; got=$(cat "$run_out" 2>/dev/null); out=$(cat "$TMP/out")"
  fi

  owed_out=$TMP/pin-owed.out
  rm -f "$owed_out"
  FAKE_PIN_OUT=$owed_out owed "$OWED_EMPTY" url
  if [ "$orc" = 0 ] && check_pin_probe "$owed_out" 0 1; then
    report 0 'owed() preserves active bash and awk across SYS_PATH without leaking dune or opam'
  else
    report 1 'owed() preserves active bash and awk across SYS_PATH without leaking dune or opam' \
      "exit $orc; want bash=$want_bash awk=$want_awk $outer_2244 dune=$sys_dune opam=$sys_opam; got=$(cat "$owed_out" 2>/dev/null); out=$(cat "$TMP/owed-out")"
  fi

  stub_dir=$TMP/stub-pin
  mkdir -p "$stub_dir"
  cat >"$stub_dir/awk" <<'STUB'
#!/bin/sh
printf 'STUB_AWK:%s\n' "$*"
STUB
  cat >"$stub_dir/bash" <<STUB
#!/bin/sh
STUB_BASH_SEEN=yes exec "$BASH" "\$@"
STUB
  printf '#!/bin/sh\necho LEAKED_DECOY\n' >"$stub_dir/ocannl_pin_decoy_tool"
  printf '#!/bin/sh\necho LEAKED_DUNE\n' >"$stub_dir/dune"
  printf '#!/bin/sh\necho LEAKED_OPAM\n' >"$stub_dir/opam"
  chmod +x "$stub_dir/awk" "$stub_dir/bash" "$stub_dir/ocannl_pin_decoy_tool" "$stub_dir/dune" "$stub_dir/opam"
  cat >"$TMP/stub-shebang.sh" <<'PROBE'
#!/usr/bin/env bash
printf 'shebang=%s awk=%s decoy=%s dune=%s opam=%s\n' \
  "${STUB_BASH_SEEN:-no}" "$(awk arg1)" \
  "$(type -P ocannl_pin_decoy_tool 2>/dev/null || :)" \
  "$(type -P dune 2>/dev/null || :)" "$(type -P opam 2>/dev/null || :)"
PROBE
  chmod +x "$TMP/stub-shebang.sh"

  for mode in abs rel; do
    got=$(
      if [ "$mode" = abs ]; then
        PATH="$stub_dir:/usr/bin:/bin"
      else
        cd "$TMP" || exit 2
        PATH="stub-pin:/usr/bin:/bin"
      fi
      build_sys_path "$TMP/test-pin-$mode" || exit 2
      cd "$R" || exit 2
      STUB_BASH_SEEN= PATH="$TMP/gitbin:$SYS_PATH" "$TMP/stub-shebang.sh"
    )
    if [ "$got" = "shebang=yes awk=STUB_AWK:arg1 decoy= dune=$sys_dune opam=$sys_opam" ]; then
      report 0 "build_sys_path preserves $mode-PATH bash and awk shims after cd without leaking sibling tools"
    else
      report 1 "build_sys_path preserves $mode-PATH bash and awk shims after cd without leaking sibling tools" \
        "want decoy= dune=$sys_dune opam=$sys_opam; got=$got"
    fi
  done

  # Relative PATH entry crossing a symlink before `..`: physical traversal (`cd -P`) must match
  # kernel execve rather than collapsing `sym/..` logically onto the decoy parent directory.
  phys_real=$TMP/pin-phys-real
  phys_decoy=$TMP/pin-phys-decoy
  mkdir -p "$phys_real/sub" "$phys_decoy"
  printf '#!/bin/sh\necho PHYS_AWK\n' >"$phys_real/awk"
  printf '#!/bin/sh\necho LOGICAL_DECOY_AWK\n' >"$phys_decoy/awk"
  chmod +x "$phys_real/awk" "$phys_decoy/awk"
  ln -s -- "$phys_real/sub" "$phys_decoy/sym"
  if [ -L "$phys_decoy/sym" ]; then
    got=$(
      cd "$phys_decoy" || exit 2
      PATH="sym/..:/usr/bin:/bin"
      build_sys_path "$TMP/test-pin-phys" || exit 2
      cd "$R" || exit 2
      PATH="$TMP/gitbin:$SYS_PATH" awk
    )
    if [ "$got" = PHYS_AWK ]; then
      report 0 'build_sys_path resolves relative symlink/.. PATH entries physically'
    else
      report 1 'build_sys_path resolves relative symlink/.. PATH entries physically' "got=$got"
    fi
  fi

  override_dir=$TMP/pin-override
  mkdir -p "$override_dir"
  printf '#!/bin/sh\necho PREFIX_AWK\n' >"$override_dir/awk"
  chmod +x "$override_dir/awk"
  got=$(
    PATH="$stub_dir:/usr/bin:/bin"
    build_sys_path "$TMP/test-pin-override" || exit 2
    PATH="$override_dir:$TMP/gitbin:$SYS_PATH" awk
  )
  if [ "$got" = PREFIX_AWK ]; then
    report 0 'a leg-specific prefix ahead of SYS_PATH still overrides pinned shims'
  else
    report 1 'a leg-specific prefix ahead of SYS_PATH still overrides pinned shims' "got=$got"
  fi
}
harness_leg_run 'SYS_PATH resets preserve pinned bash and awk without leaking other tools #sys-path-pin' sys_path_pin_leg

sys_path_mawk_leg() {
  local host_mawk= cand mawk_pin got_pinned got_unpinned
  # Prefer the caller's active awk when it already exhibits mawk #2244 semantics (always true
  # under tools/test-harnesses.sh on macOS and on mawk-default Linux), else type -P mawk (keeping
  # standalone and harness-legs-alone runs working without parsing test-harnesses.sh).
  cand=$(type -P awk 2>/dev/null || :)
  if [ -n "$cand" ] && [ -f "$cand" ] && [ -x "$cand" ] &&
     [ "$(awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }')" = 'got=[; x]' ]; then
    host_mawk=$(resolve_exec_path "$cand") || { harness_abandon "could not normalize awk path: $cand"; return; }
  else
    cand=$(type -P mawk 2>/dev/null || :)
    if [ -n "$cand" ] && [ -f "$cand" ] && [ -x "$cand" ]; then
      host_mawk=$(resolve_exec_path "$cand") || { harness_abandon "could not normalize mawk path: $cand"; return; }
    fi
  fi
  if [ -z "$host_mawk" ]; then
    harness_not_applicable 'no real mawk available on PATH for the #2244 SYS_PATH control'
    return
  fi
  mawk_pin=$TMP/real-mawk-pin
  mkdir -p "$mawk_pin"
  ln -sf -- "$host_mawk" "$mawk_pin/awk"
  got_pinned=$(
    PATH="$mawk_pin:/usr/bin:/bin"
    build_sys_path "$TMP/test-pin-mawk" || exit 2
    PATH="$TMP/dunebin:$TMP/gitbin:$SYS_PATH" \
      awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }'
  )
  if [ "$got_pinned" = 'got=[; x]' ]; then
    report 0 'SYS_PATH preserves real mawk pin for #2244 in-inside-assignment (got=[; x])'
  else
    report 1 'SYS_PATH preserves real mawk pin for #2244 in-inside-assignment (got=[; x])' "got=$got_pinned"
  fi
  if [ "$(uname -s 2>/dev/null)" = Darwin ] && [ -x /usr/bin/awk ]; then
    got_unpinned=$(PATH="$TMP/dunebin:$TMP/gitbin:/usr/bin:/bin" \
      awk 'BEGIN { a["k"] = ("k" in a) ? a["k"] "; x" : "x"; print "got=[" a["k"] "]" }')
    if [ "$got_unpinned" = 'got=[x]' ]; then
      report 0 'unpinned /usr/bin:/bin on macOS falls back to BWK awk (got=[x])'
    else
      report 1 'unpinned /usr/bin:/bin on macOS falls back to BWK awk (got=[x])' "got=$got_unpinned"
    fi
  fi
}
harness_leg_run 'SYS_PATH resets keep real mawk semantics for #2244 in-inside-assignment #sys-path-pin' sys_path_mawk_leg

if harness_leg '--compile-only runs only the Dune setup and compile tier #compile-only'; then
  # On BOTH_SCRIPT a full run would run format, compile, tests and the whole harness tier;
  # --compile-only skips every other tier even when format/tests/harness would fail or owe.
  FAKE_FMT_RC=1 FAKE_PREPUSH_RC=2 FAKE_VERDICT=cross-cutting FAKE_SHELL_RC=1 \
    R=$BOTH_SCRIPT run "$TMP/dunebin" --compile-only
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && [ ! -s "$TMP/record.tiers" ] &&
     has 'HEAD merges ' &&
     has 'compile tier: dune build @check @test/operations/scans (--compile-only)' &&
     has 'compile tier passed' && has 'merge-build-check: passed' &&
     ! has 'format tier' && ! has 'tests tier' && ! has 'harness tier'; then
    report 0 '--compile-only runs only the compile tier and skips format, tests, owed-run and harness'
  else report 1 '--compile-only runs only the compile tier and skips format, tests, owed-run and harness' \
    "exit $rc; record=$(cat "$TMP/record"); tiers=$(cat "$TMP/record.tiers"); $(cat "$TMP/out")"; fi
  FAKE_DUNE_RC=3 R=$BOTH_SCRIPT run "$TMP/dunebin" --compile-only
  if [ "$rc" = 1 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && [ ! -s "$TMP/record.tiers" ] &&
     has 'compile tier FAILED (dune exit 3)' && ! has 'merge-build-check: passed'; then
    report 0 '--compile-only exits 1 when the compile tier fails'
  else report 1 '--compile-only exits 1 when the compile tier fails' "exit $rc; $(cat "$TMP/record"); $(cat "$TMP/out")"; fi
  # A compile-only recheck observes the same ship-pr failure-log contract.
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    FAKE_TIER_DELAY=1 R=$BOTH_SCRIPT run "$TMP/dunebin" --compile-only
  if [ "$rc" = 0 ] && grep -qE '^merge-build-check: compile tier passed in [1-9][0-9]*s$' "$TMP/out"; then
    report 0 '--compile-only reports the elapsed compile time on success'
  else report 1 '--compile-only reports the elapsed compile time on success' "exit $rc; $(cat "$TMP/out")"; fi
  fixture compile-only-base-alone
  first x.ml && commit_on base
  git -C "$R" checkout -q side && last x.ml && commit_on side && merge_side
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    FAKE_DUNE_RC=1 run "$TMP/dunebin" --compile-only
  merge_rc=$rc
  cp "$TMP/out" "$TMP/compile-only-merge"
  sha=$(git -C "$R" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'the base alone') &&
    git -C "$R" checkout -q --detach "$sha"
  SHIP_PR_MERGE_BASE_SHA=base SHIP_PR_MERGE_HEAD_SHA=head \
    FAKE_DUNE_RC=1 FAKE_TIER_DELAY=1 run "$TMP/dunebin" --compile-only
  if [ "$merge_rc" = 1 ] && [ "$rc" = 1 ] && cmp -s "$TMP/compile-only-merge" "$TMP/out"; then
    report 0 '--compile-only emits identical logs on merge and base-alone for a shared compile failure'
  else
    report 1 '--compile-only emits identical logs on merge and base-alone for a shared compile failure' \
      "exits $merge_rc, $rc; $(diff "$TMP/compile-only-merge" "$TMP/out")"
  fi
  # Toolchain fallback through opam env works under --compile-only too.
  R=$APART run "$TMP/opambin" --compile-only
  if [ "$rc" = 0 ] && has 'dune is not on PATH; sourcing tools/opam-env.sh' &&
     [ "$(cat "$TMP/record")" = "$COMPILE" ] && [ ! -s "$TMP/record.tiers" ]; then
    report 0 '--compile-only resolves dune through tools/opam-env.sh when absent from PATH'
  else report 1 '--compile-only resolves dune through tools/opam-env.sh when absent from PATH' "exit $rc; $(cat "$TMP/out")"; fi
  R=$APART run "$TMP/emptyopam" --compile-only
  if [ "$rc" = 1 ] && has 'no dune on PATH even after opam env' && [ ! -s "$TMP/record" ]; then
    report 0 '--compile-only exits 1 without building when the switch lacks dune'
  else report 1 '--compile-only exits 1 without building when the switch lacks dune' "exit $rc; $(cat "$TMP/out")"; fi
  # A one-parent HEAD still runs the compile tier cleanly.
  fixture compile-only-one-parent
  run "$TMP/dunebin" --compile-only
  if [ "$rc" = 0 ] && [ "$(cat "$TMP/record")" = "$COMPILE" ] && ! has 'HEAD merges '; then
    report 0 '--compile-only runs the compile tier on a one-parent HEAD'
  else report 1 '--compile-only runs the compile tier on a one-parent HEAD' "exit $rc; $(cat "$TMP/out")"; fi
fi

if harness_leg 'usage #usage'; then
  rc=0
  "$BASH" "$HERE/merge-build-check.sh" --bogus >"$TMP/out" 2>&1 || rc=$?
  if [ "$rc" = 2 ] && has "unknown argument '--bogus'"; then
    report 0 'an unknown argument exits 2'
  else report 1 'an unknown argument exits 2' "exit $rc; $(cat "$TMP/out")"; fi
  for bad_combo in '--compile-only --plan' '--compile-only --plan-merge' '--compile-only --base HEAD' '--compile-only --plan --base HEAD' '--compile-only --all'; do
    rc=0
    # shellcheck disable=SC2086 # fixed flag words
    "$BASH" "$HERE/merge-build-check.sh" $bad_combo >"$TMP/out" 2>&1 || rc=$?
    if [ "$rc" = 2 ] && has '--compile-only cannot be combined with --plan, --plan-merge, --base or --all'; then
      report 0 "\`$bad_combo\` exits 2"
    else report 1 "\`$bad_combo\` exits 2" "exit $rc; $(cat "$TMP/out")"; fi
  done
fi

# The config is what runs this script, and its inputs are what trigger it. The compile tier's
# scans read the repository itself (notes, docs, goldens, YAML, Python, scripts, sources), so the
# config makes every tracked path an input rather than keeping a second copy of the scans' corpora
# (gh-ocannl-1382). Each tracked path must match one `input` glob as the merge build reads it: the
# whole path, `*` crossing `/` (a [[ == ]] pattern does the same). That covers the harness tier's
# trigger too, since every script the tier could select is a tracked path.
read_merge_build_config() { # FILE: sets cfg_first, cfg_req_count, cfg_pm_count, cfg_pm_cmd, cfg_globs, cfg_ev_runs, cfg_ev_globs
  local raw line
  cfg_first= cfg_req_count=0 cfg_pm_count=0 cfg_pm_cmd=
  cfg_globs=() cfg_ev_runs=() cfg_ev_globs=()
  while IFS= read -r raw || [ -n "$raw" ]; do
    line=${raw%$'\r'}
    while :; do
      case $line in
        ' '* | $'\t'*) line=${line#?} ;;
        *) break ;;
      esac
    done
    while :; do
      case $line in
        *' ' | *$'\t') line=${line%?} ;;
        *) break ;;
      esac
    done
    case $line in '' | '#'*) continue ;; esac
    [ -n "$cfg_first" ] || cfg_first=$line
    case $line in
      'input '*) cfg_globs+=("${line#input }") ;;
      'evidence '*) cfg_ev_runs+=("${line#evidence }") ;;
      'evidence-input '*) cfg_ev_globs+=("${line#evidence-input }") ;;
      requires-grammar | 'requires-grammar '* | $'requires-grammar\t'*)
        cfg_req_count=$((cfg_req_count + 1)) ;;
      post-merge | 'post-merge '* | $'post-merge\t'*)
        cfg_pm_count=$((cfg_pm_count + 1))
        cfg_pm_cmd=${line#post-merge}
        while :; do
          case $cfg_pm_cmd in
            ' '* | $'\t'*) cfg_pm_cmd=${cfg_pm_cmd#?} ;;
            *) break ;;
          esac
        done ;;
    esac
  done <"$1"
}

if harness_leg 'the merge-build config runs this script, and every tracked path is an input #config'; then
  config=$HERE/../.github/ship-pr-merge-build
  read_merge_build_config "$config"
  n=0 unmatched=
  if [ ${#cfg_globs[@]} -gt 0 ]; then
    while IFS= read -r -d '' p; do
      n=$((n + 1)) hit=0
      for g in "${cfg_globs[@]}"; do
        # shellcheck disable=SC2053 # the glob is a pattern, as fnmatch reads it
        if [[ $p == $g ]]; then hit=1; break; fi
      done
      [ "$hit" = 1 ] || { unmatched=$p; break; }
    done < <(git -C "$HERE/.." ls-files -z)
  fi
  label="the config opens with requires-grammar 6, names command/plan/recheck/post-merge, builds every merge, and its inputs match every tracked path"
  if [ "$cfg_first" != 'requires-grammar 6' ] || [ "$cfg_req_count" != 1 ]; then
    report 1 "$label" "expected \`requires-grammar 6\` once as the first non-blank, non-comment line (got first='$cfg_first', count=$cfg_req_count)"
  elif [ "$cfg_pm_count" != 1 ] || [ -z "$cfg_pm_cmd" ]; then
    report 1 "$label" "expected exactly one non-empty \`post-merge\` line (got count=$cfg_pm_count)"
  elif ! grep -qxF "command tools/merge-build-check.sh" "$config"; then
    report 1 "$label" "no \`command tools/merge-build-check.sh\` line: $(cat "$config" 2>&1)"
  elif ! grep -qxF "plan tools/merge-build-check.sh --plan-merge" "$config"; then
    report 1 "$label" "no \`plan tools/merge-build-check.sh --plan-merge\` line: $(cat "$config" 2>&1)"
  elif ! grep -qxF "recheck tools/merge-build-check.sh --compile-only" "$config"; then
    report 1 "$label" "no \`recheck tools/merge-build-check.sh --compile-only\` line: $(cat "$config" 2>&1)"
  elif ! grep -qxF "trigger always" "$config"; then
    # The build is the merge gate only while it runs on every merge: under the default trigger a
    # merge whose base did not move, or whose sides share no path, lands unbuilt.
    report 1 "$label" "no \`trigger always\` line, so a merge whose two sides share no path would land unbuilt"
  elif [ ${#cfg_globs[@]} = 0 ] || [ "$n" = 0 ]; then
    report 1 "$label" "read ${#cfg_globs[@]} input glob(s) and $n tracked path(s): nothing was checked"
  elif [ -n "$unmatched" ]; then
    report 1 "$label" "$unmatched is tracked, but no input glob (${cfg_globs[*]}) matches it: a clash in it would skip the build"
  else report 0 "$label ($n paths)"; fi
fi

# DUNE NAME: whether a formatted dune file defines the alias runtest-NAME, by a (test) stanza of that
# name or a (rule) that carries the alias; an aggregate's or another stanza's mention does not count.
defines_test_alias() {
  awk -v name="$2" '
    /^\(/ { kind = $1 }
    (kind == "(test" && $0 == " (name " name ")") ||
      (kind == "(rule" && $0 == " (alias runtest-" name ")") { found = 1 }
    END { exit !found }' "$1"
}

if harness_leg "the config's evidence lines name live paths and test aliases #evidence"; then
  config=$HERE/../.github/ship-pr-merge-build
  read_merge_build_config "$config"
  # A renamed module leaves a glob that owes nothing, and a renamed test a run that cannot be made.
  # The names' pairing and the grammar are ship-pr's own refusal. The header's `#evidence` declaration
  # is what selects this leg for a rename that touches neither the config nor this script, so it has
  # to name every glob and dune file read here.
  label="every evidence-input glob matches a tracked path, and every alias an evidence line names is defined, each declared in this harness's header"
  dead= undeclared= aliases=0
  declared=" $(sed -n "s/^# affected-reads: \(.*\) --only '#evidence'\$/\1/p" "$HERE/test-merge-build-check-compile.sh") "
  for g in ${cfg_ev_globs[@]+"${cfg_ev_globs[@]}"}; do
    glob=${g#* } hit=0
    case $declared in *" $glob "*) ;; *) undeclared="$undeclared $glob" ;; esac
    while IFS= read -r -d '' p; do
      # shellcheck disable=SC2053 # the glob is a pattern, as fnmatch reads it
      if [[ $p == $glob ]]; then hit=1; break; fi
    done < <(git -C "$HERE/.." ls-files -z)
    [ "$hit" = 1 ] || dead="$dead $glob"
  done
  for run in ${cfg_ev_runs[@]+"${cfg_ev_runs[@]}"}; do
    set -f
    for word in $run; do
      case $word in
        @*/runtest-*)
          aliases=$((aliases + 1)) dir=${word#@}
          case $declared in *" ${dir%/*}/dune "*) ;; *) undeclared="$undeclared ${dir%/*}/dune" ;; esac
          defines_test_alias "$HERE/../${dir%/*}/dune" "${word##*/runtest-}" || dead="$dead $word" ;;
      esac
    done
    set +f
  done
  if [ ${#cfg_ev_globs[@]} = 0 ] || [ "$aliases" = 0 ]; then
    report 1 "$label" "read ${#cfg_ev_globs[@]} evidence-input glob(s) and $aliases alias(es): nothing was checked"
  elif [ -n "$dead" ]; then report 1 "$label" "matches or defines nothing:$dead"
  elif [ -n "$undeclared" ]; then report 1 "$label" "missing from the \`# affected-reads: ... --only '#evidence'\` line:$undeclared"
  else report 0 "$label (${#cfg_ev_globs[@]} globs, $aliases aliases)"; fi
fi

if harness_leg "the config's post-merge line prunes merged and superseded records offline #config"; then
  config=$HERE/../.github/ship-pr-merge-build
  read_merge_build_config "$config"
  post_merge_cmd=$cfg_pm_cmd
  if [ "$cfg_pm_count" != 1 ] || [ -z "$post_merge_cmd" ]; then
    report 1 'post-merge offline prune' "expected one non-empty post-merge line in $config (got count=$cfg_pm_count)"
  else
    pm_dir=$TMP/post-merge
    pm_remote=$pm_dir/remote.git
    pm_work=$pm_dir/work
    pm_lookup=$pm_dir/lookup.sh
    rm -rf "$pm_dir" && mkdir -p "$pm_work/tools"
    cp "$HERE/owed-run.sh" "$pm_work/tools/owed-run.sh"
    chmod +x "$pm_work/tools/owed-run.sh"
    git init -q --bare "$pm_remote"
    git -C "$pm_work" init -q && git -C "$pm_work" checkout -q -b master
    echo base >"$pm_work/base.txt"
    git -C "$pm_work" add -A && git -C "$pm_work" commit -q -m 'base commit'
    pm_base=$(git -C "$pm_work" rev-parse HEAD)

    # Superseded earlier head on PR #101's timeline (never merged into master).
    git -C "$pm_work" checkout -q -b pr101-old "$pm_base"
    echo sup >"$pm_work/sup.txt"
    git -C "$pm_work" add sup.txt && git -C "$pm_work" commit -q -m 'PR #101 superseded head'
    pm_sup=$(git -C "$pm_work" rev-parse HEAD)

    # Two heads of PR #101 both reach master through the merge commit.
    git -C "$pm_work" checkout -q -b pr101-head "$pm_base"
    echo earlier >"$pm_work/earlier.txt"
    git -C "$pm_work" add earlier.txt && git -C "$pm_work" commit -q -m 'PR #101 earlier head'
    pm_earlier=$(git -C "$pm_work" rev-parse HEAD)
    echo head >"$pm_work/head.txt"
    git -C "$pm_work" add head.txt && git -C "$pm_work" commit -q -m 'PR #101 merged head'
    pm_head=$(git -C "$pm_work" rev-parse HEAD)
    git -C "$pm_work" checkout -q master
    git -C "$pm_work" merge -q --no-ff pr101-head -m 'Merge PR #101'
    pm_merge=$(git -C "$pm_work" rev-parse HEAD)

    # Open PR #200 head (also placed on PR #101's force-push timeline so open-PR protection is
    # actively exercised; must stay).
    git -C "$pm_work" checkout -q -b pr200-open "$pm_base"
    echo open >"$pm_work/open.txt"
    git -C "$pm_work" add open.txt && git -C "$pm_work" commit -q -m 'Open PR #200 head'
    pm_open=$(git -C "$pm_work" rev-parse HEAD)

    # Unattached commit not on master and not in any PR timeline (must stay).
    git -C "$pm_work" checkout -q -b unattached "$pm_base"
    echo unattached >"$pm_work/unattached.txt"
    git -C "$pm_work" add unattached.txt && git -C "$pm_work" commit -q -m 'Unattached head'
    pm_unattached=$(git -C "$pm_work" rev-parse HEAD)

    # Push master by URL (no git remote configured, matching ship-pr's scratch checkout).
    git -C "$pm_work" checkout -q --detach "$pm_merge"
    git -C "$pm_work" push -q "$pm_remote" "$pm_merge:refs/heads/master"

    cat >"$pm_lookup" <<LOOKUP
#!/bin/sh
set -eu
case "\$1" in
  resolve-head) : ;;  # The commit-to-PR index can lag behind the merge.
  pr-info)
    case "\$2" in
      101)
        echo "pr 101 merged=true head=$pm_head merge=$pm_merge base=master"
        echo "force-push-before $pm_open"
        echo "force-push-before $pm_sup"
        echo "force-push-after $pm_earlier"
        echo "pr-commit $pm_earlier"
        echo "pr-commit $pm_head" ;;
      *) echo "not-found" ;;
    esac ;;
  open-pr-heads)
    echo "open-head $pm_open" ;;
  *) exit 2 ;;
esac
LOOKUP
    chmod +x "$pm_lookup"

    pm_refs() {
      git ls-remote "$pm_remote" 'refs/owed-runs/*' | awk '{ sub("^refs/owed-runs/", "", $2); print $2 }' | LC_ALL=C sort
    }
    pm_run() (
      cd "$pm_work" && PATH=$TMP/gitbin:$SYS_PATH \
        SHIP_PR_MERGE_HEAD_SHA=$pm_head SHIP_PR_MERGE_PR=101 \
        OCANNL_TOOL_OWED_RUN_URL=$pm_remote OCANNL_TOOL_OWED_RUN_PR_LOOKUP=$pm_lookup \
        sh -c "$post_merge_cmd"
    )

    pm_empty_rc=0
    pm_run >"$pm_dir/empty.out" 2>&1 || pm_empty_rc=$?
    pm_empty_refs=$(pm_refs)
    if [ "$pm_empty_rc" = 0 ] && [ -z "$pm_empty_refs" ]; then
      report 0 'post-merge exits 0 when the repository has no owed-run records'
    else
      report 1 'post-merge exits 0 when the repository has no owed-run records' \
        "exit=$pm_empty_rc; refs=$pm_empty_refs; out=$(cat "$pm_dir/empty.out")"
    fi

    pm_seed_bad=
    for h in "$pm_head" "$pm_earlier" "$pm_sup" "$pm_open" "$pm_unattached"; do
      (cd "$pm_work" && PATH=$TMP/gitbin:$SYS_PATH OCANNL_TOOL_OWED_RUN_URL=$pm_remote \
        "$BASH" tools/owed-run.sh waive --head "$h" --reason 'post-merge fixture') >"$pm_dir/seed.out" 2>&1 ||
        pm_seed_bad+=" $h($(cat "$pm_dir/seed.out"))"
    done
    pm_expected_before=$(printf '%s\n' "$pm_head" "$pm_earlier" "$pm_sup" "$pm_open" "$pm_unattached" | LC_ALL=C sort)
    pm_expected_after=$(printf '%s\n' "$pm_open" "$pm_unattached" | LC_ALL=C sort)
    pm_before=$(pm_refs)

    pm_rc1=0
    pm_run >"$pm_dir/run1.out" 2>&1 || pm_rc1=$?
    pm_after1=$(pm_refs)

    pm_rc2=0
    pm_run >"$pm_dir/run2.out" 2>&1 || pm_rc2=$?
    pm_after2=$(pm_refs)

    if [ -n "$pm_seed_bad" ]; then
      report 1 'post-merge prunes merged and superseded records while keeping open and unattached' "seed failed:$pm_seed_bad"
    elif [ "$pm_before" != "$pm_expected_before" ]; then
      report 1 'post-merge prunes merged and superseded records while keeping open and unattached' "unexpected initial refs: $pm_before"
    elif [ "$pm_rc1" = 0 ] && [ "$pm_after1" = "$pm_expected_after" ]; then
      report 0 'post-merge prunes merged and superseded records while keeping open and unattached'
    else
      report 1 'post-merge prunes merged and superseded records while keeping open and unattached' \
        "exit=$pm_rc1; after=$pm_after1; want=$pm_expected_after; out=$(cat "$pm_dir/run1.out")"
    fi

    if [ "$pm_rc2" = 0 ] && [ "$pm_after2" = "$pm_expected_after" ]; then
      report 0 'a second post-merge run is idempotent and exits 0'
    else
      report 1 'a second post-merge run is idempotent and exits 0' \
        "exit=$pm_rc2; after=$pm_after2; want=$pm_expected_after; out=$(cat "$pm_dir/run2.out")"
    fi

    # Verify the extracted post-merge line runs both commands even when the first fails,
    # and exits with the last failure's status.
    pm_rc_dir=$pm_dir/rc-check
    mkdir -p "$pm_rc_dir/tools"
    cat >"$pm_rc_dir/tools/owed-run.sh" <<'STUB'
#!/bin/sh
printf '%s\n' "$*" >>"$PM_CALLS"
n=$(wc -l <"$PM_CALLS" | tr -d ' ')
if [ "$n" = 1 ]; then exit "$PM_RC1"; fi
exit "$PM_RC2"
STUB
    chmod +x "$pm_rc_dir/tools/owed-run.sh"
    pm_rc_bad=
    for triple in '2:0:2' '0:3:3' '2:3:3'; do
      c1=${triple%%:*} rest=${triple#*:} c2=${rest%%:*} want=${rest#*:}
      calls=$pm_dir/calls-$c1-$c2
      : >"$calls"
      got_rc=0
      (cd "$pm_rc_dir" && PM_CALLS=$calls PM_RC1=$c1 PM_RC2=$c2 \
        SHIP_PR_MERGE_HEAD_SHA=$pm_head SHIP_PR_MERGE_PR=101 \
        sh -c "$post_merge_cmd") >"$pm_dir/rc-$c1-$c2.out" 2>&1 || got_rc=$?
      want_calls=$(printf '%s\n' 'prune' 'prune --pr 101')
      got_calls=$(cat "$calls")
      if [ "$got_rc" != "$want" ] || [ "$got_calls" != "$want_calls" ]; then
        pm_rc_bad+=" [$triple: got rc=$got_rc calls=$got_calls]"
      fi
    done
    if [ -z "$pm_rc_bad" ]; then
      report 0 'post-merge runs both prune forms when the first fails and exits with the last failure'
    else
      report 1 'post-merge runs both prune forms when the first fails and exits with the last failure' "$pm_rc_bad"
    fi
  fi
fi

# real_toolchain: harness_real_dune, plus the compiler every dune context needs. A dune found
# without its switch's ocamlc on PATH (a leg's bare `bash script` with no opam environment,
# staging#2714) fails each build with "Program ocamlc not found", so ocamlc is found as dune is,
# on PATH or through tools/opam-env.sh, and real_path puts both first; with no ocamlc either way
# the leg skips, counted, with harness_dune_absent saying so.
real_toolchain() {
  harness_real_dune || return 1
  local ocamlc
  ocamlc=$( (command -v ocamlc >/dev/null 2>&1 || . "$HERE/opam-env.sh" >/dev/null 2>&1
    command -v ocamlc) 2>/dev/null) || ocamlc=
  if [ -z "$ocamlc" ]; then
    harness_dune_absent='a dune without its compiler: no ocamlc on PATH, nor through tools/opam-env.sh'
    return 1
  fi
  real_path=$(dirname -- "$harness_dune"):$(dirname -- "$ocamlc"):$PATH
}

if harness_leg 'the real compile-tier fixture rule has stable output and retains failures #compile-output'; then
  stable_label='the actual compile-tier rule emits identical timing-free logs twice'
  failure_label='the actual compile-tier rule retains the failing traceback, summary and status'
  if ! real_toolchain; then
    skip "$stable_label" "$harness_dune_absent"
    skip "$failure_label" "$harness_dune_absent"
  else
    harness_require python3
    real=$TMP/real-compile
    mkdir -p "$real/benchmarks"
    # Copy Python inputs, preserving their relative names, and the actual rule. No shared _build.
    python3 - "$HERE/../benchmarks" "$real/benchmarks" <<'PYTHON'
from pathlib import Path
import shutil
import sys
source, target = map(Path, sys.argv[1:])
for path in [source / "dune", source / "ocannl_config", *source.rglob("*.py")]:
    if "_build" in path.parts or "__pycache__" in path.parts:
        continue
    dest = target / path.relative_to(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
PYTHON
    printf '(lang dune 3.20)\n' >"$real/dune-project"
    rc_a=0 rc_b=0 rc_bad=0
    PATH=$real_path harness_dune_colour "$harness_dune" build --root "$real" --force @benchmarks/runtest-capped_fixture_scan >"$TMP/real-a" 2>&1 || rc_a=$?
    PATH=$real_path harness_dune_colour "$harness_dune" build --root "$real" --force @benchmarks/runtest-capped_fixture_scan >"$TMP/real-b" 2>&1 || rc_b=$?
    harness_plain "$TMP/real-a" >"$TMP/real-a-plain"
    if [ "$rc_a" = 0 ] && [ "$rc_b" = 0 ] && cmp -s "$TMP/real-a" "$TMP/real-b" &&
       ! grep -Eq '^Ran [0-9]+ tests? in [0-9]+\.[0-9]{3}s$' "$TMP/real-a-plain" &&
       grep -qx 'OK' "$TMP/real-a-plain"; then
      report 0 "$stable_label"
    else
      report 1 "$stable_label" "exits $rc_a/$rc_b: $(cat "$TMP/real-a" "$TMP/real-b")"
    fi
    cat >>"$real/benchmarks/test/test_cell_group.py" <<'PYTHON'

def planted_compile_failure(self):
    raise AssertionError("planted compile-tier failure")

CellGroupTest.test_capped_evidence_scan_controls = planted_compile_failure
PYTHON
    PATH=$real_path harness_dune_colour "$harness_dune" build --root "$real" --force @benchmarks/runtest-capped_fixture_scan >"$TMP/real-bad" 2>&1 || rc_bad=$?
    harness_plain "$TMP/real-bad" >"$TMP/real-bad-plain"
    if [ "$rc_bad" = 1 ] && grep -q 'Traceback (most recent call last):' "$TMP/real-bad-plain" &&
       grep -q 'AssertionError: planted compile-tier failure' "$TMP/real-bad-plain" &&
       grep -qx 'FAILED (failures=1)' "$TMP/real-bad-plain" &&
       ! grep -Eq '^Ran [0-9]+ tests? in [0-9]+\.[0-9]{3}s$' "$TMP/real-bad-plain"; then
      report 0 "$failure_label"
    else
      report 1 "$failure_label" "exit $rc_bad: $(cat "$TMP/real-bad")"
    fi
  fi
fi

if harness_leg '--compile-only models #2170 x #2173 through real Dune #compile-only-real'; then
  compat_label='--compile-only passes a compatible moved base through real Dune without other tiers'
  incompat_label='--compile-only refuses an incompatible union modelled on #2170 x #2173 while the base alone passes'
  if ! real_toolchain; then
    skip "$compat_label" "$harness_dune_absent"
    skip "$incompat_label" "$harness_dune_absent"
  else
    real_co=$TMP/real-compile-only
    # Construct the fixture's subdirectory paths without spelling tracked repository paths like
    # lib/dune or test/operations/dune, so affected's harness reader does not attach unrelated
    # edits of those files to this harness.
    gate_dir=$real_co/gate_lib
    ops_dir=$real_co/test/operations
    mkdir -p "$gate_dir" "$ops_dir" "$real_co/tools"
    cp "$HERE/merge-build-check.sh" "$HERE/merge-build-check-linux-scripts.pl" \
      "$HERE/merge-build-check-cache-key.pl" "$HERE/merge-build-check-cache-io.pl" \
      "$HERE/opam-env.sh" "$real_co/tools/"
    # Stub the three skipped tiers to fail loudly if --compile-only ever calls them.
    for stub in fmt-check.sh test-run.sh test-harnesses.sh; do
      printf '#!/bin/sh\necho "unexpected %s call" >&2\nexit 99\n' "$stub" >"$real_co/tools/$stub"
      chmod +x "$real_co/tools/$stub"
    done
    printf '(lang dune 3.20)\n' >"$real_co/dune-project"
    printf '(library (name gate))\n' >"$gate_dir/dune"
    printf 'val seed_gate_setting : unit -> [ `Auto | `Threshold of int ]\n' >"$gate_dir/gate.mli"
    printf 'let seed_gate_setting () = `Auto\n' >"$gate_dir/gate.ml"
    printf '(alias (name scans))\n' >"$ops_dir/dune"
    git -C "$real_co" init -q && git -C "$real_co" checkout -q -b base &&
      git -C "$real_co" add -A && git -C "$real_co" commit -q -m 'initial gate' &&
      git -C "$real_co" branch compat-base && git -C "$real_co" branch incompat-base &&
      git -C "$real_co" branch pr-head
    # pr-head (modelled on #2170): adds a caller matching `Auto against Gate.seed_gate_setting.
    git -C "$real_co" checkout -q pr-head
    printf '(executable (name seed_gate_caller) (libraries gate))\n(alias (name scans))\n' \
      >"$ops_dir/dune"
    printf 'let () = match Gate.seed_gate_setting () with `Auto -> () | `Threshold _ -> ()\n' \
      >"$ops_dir/seed_gate_caller.ml"
    git -C "$real_co" add -A && git -C "$real_co" commit -q -m 'pr-head matches `Auto'
    # compat-base: moves base in an unrelated module (no conflict with pr-head).
    git -C "$real_co" checkout -q compat-base
    printf 'let extra = 1\n' >"$gate_dir/extra.ml"
    git -C "$real_co" add -A && git -C "$real_co" commit -q -m 'compatible base move'
    git -C "$real_co" merge -q --no-ff --no-edit pr-head >/dev/null
    real_co_build=$TMP/real-co-build
    real_co_run() {
      rm -rf "$real_co_build"
      rc=0
      (cd "$real_co" && env -u DUNE_ROOT DUNE_BUILD_DIR="$real_co_build" PATH="$real_path" \
        "$BASH" tools/merge-build-check.sh --compile-only) >"$1" 2>&1 || rc=$?
    }
    real_co_run "$TMP/real-co-compat"
    rc_compat=$rc
    if [ "$rc_compat" = 0 ] &&
       grep -qF 'merge-build-check: compile tier passed' "$TMP/real-co-compat" &&
       grep -qF 'merge-build-check: passed' "$TMP/real-co-compat" &&
       ! grep -qF 'unexpected ' "$TMP/real-co-compat"; then
      report 0 "$compat_label"
    else
      report 1 "$compat_label" "exit $rc_compat: $(cat "$TMP/real-co-compat")"
    fi
    # incompat-base (modelled on #2173): changes `Auto to `Auto of [`Delivery | `Legacy].
    # Disjoint files from pr-head, so git merges cleanly while @check rejects the union.
    git -C "$real_co" checkout -q incompat-base
    printf 'val seed_gate_setting : unit -> [ `Auto of [ `Delivery | `Legacy ] | `Threshold of int ]\n' \
      >"$gate_dir/gate.mli"
    printf 'let seed_gate_setting () = `Auto `Delivery\n' >"$gate_dir/gate.ml"
    git -C "$real_co" add -A && git -C "$real_co" commit -q -m 'incompatible base move'
    git -C "$real_co" merge -q --no-ff --no-edit pr-head >/dev/null
    real_co_run "$TMP/real-co-union"
    rc_union=$rc
    # Base alone (base tip's tree on the merge's two parents, as ship-pr builds it): must pass.
    base_alone_sha=$(git -C "$real_co" commit-tree 'HEAD^1^{tree}' -p 'HEAD^1' -p 'HEAD^2' -m 'base alone') &&
      git -C "$real_co" checkout -q --detach "$base_alone_sha"
    real_co_run "$TMP/real-co-base"
    rc_base=$rc
    if [ "$rc_union" = 1 ] && [ "$rc_base" = 0 ] &&
       grep -qF 'merge-build-check: compile tier FAILED (dune exit 1)' "$TMP/real-co-union" &&
       grep -qF 'seed_gate_caller.ml' "$TMP/real-co-union" &&
       grep -qF 'merge-build-check: passed' "$TMP/real-co-base" &&
       ! grep -qF 'unexpected ' "$TMP/real-co-union" &&
       ! grep -qF 'unexpected ' "$TMP/real-co-base"; then
      report 0 "$incompat_label"
    else
      report 1 "$incompat_label" "union=$rc_union base=$rc_base; union: $(cat "$TMP/real-co-union"); base: $(cat "$TMP/real-co-base")"
    fi
  fi
fi

finish
