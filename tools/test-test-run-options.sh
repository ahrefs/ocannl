#!/usr/bin/env bash
# Refusal checks match literal reasons for the named fixture cases; they do not
# parse complete usage output or classify arbitrary diagnostics.
# Tests for tools/test-run.sh: the launchers' options -- where they stand, how they are spelled,
# what refuses them -- and what a launch records and exports.
#
#   tools/test-test-run-options.sh          # run every leg of this member
#   tools/test-test-run-options.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-options.sh --only '^95:'   # only the legs whose names match
#   tools/test-test-run-options.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-options.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Groups: #options (26-28, 37, 95, 96, 125, 126, 127, 129), #hermetic (70).
#
# Legs:
#  26. an option written AFTER the dune arguments is refused, having run
#      nothing -- the misplacement dune would otherwise digest as a red run.
#  27. the same option in its documented place is consumed, not forwarded.
#  28. past dune's own `--` the same word is a program argument, untouched.
#  37. the `--cap` guard still refuses BEFORE dune is spawned: the two exit-2
#      refusals are told apart by whether dune was ever invoked.
# 125. fleet receipt metadata preserves the invocation path and the request
#      before Dune's argv changes. The explicit cc form and fleet path are
#      required.
# 126. unset or empty LANG/LC_ALL exports LANG=C to child Dune processes while
#      preserving LC_CTYPE and caller-supplied LANG/LC_ALL (gh-ocannl-2484).
# 127. a leading alias, dune's `build` forgotten, is refused naming the verb by
#      run, start, plan and repeat, with no dune call, no slot (nor its probe)
#      and no run directory; fresh and repeat --direct, whose operands are
#      aliases, still reach dune; a mutant cutting the arm turns every refusal
#      probe red (gh-ocannl-2668).
# 129. a green, clean git-backed run with `--expect-backend cc` whose command
#      `owed-run.sh cmd-cover` admits ends by printing `record owed run:
#      tools/owed-run.sh record <dir>` (shell-quoted); red, dirty, filtered,
#      non-cc, missing-expect-backend, non-git, and missing-owed-run runs print
#      nothing (gh-ocannl-2775).
#  95. value options take `--opt V` and `--opt=V` alike in every parser (run's
#      cap, targets file and backend check, plan's test cap, repeat's two caps,
#      wait's timeout, bisect's caps and builds), an empty value is refused,
#      and `--cpu`/`--gpu` are refused with the slot's spelling by run, plan,
#      fresh, repeat and bisect, before the dune arguments or after them, but
#      not past dune's `--` (gh-ocannl-1740, gh-ocannl-1734); a mutant cutting
#      the `=` arms, and one cutting the slot-kind arms, turns every probe of
#      its set red. The mutation helper's file list holds no diagnostic of the
#      scan that made it, and its failure names the step, the file and the exit
#      status, with a control for each step (gh-ocannl-3174).
#  96. a flag refuses a value by name (`repeat --alone=1`, `--direct=1`,
#      `bisect --no-first-parent=x`, before GOOD and BAD or after), and a
#      query (status, wait, stop, paths, lock-status) refuses an option-shaped
#      word as unknown instead of looking it up as a run (`wait --timout=60
#      last`); a second run, an option repeat does not take and list's
#      arguments are refused, while a run's directory, `last` and wait's
#      timeout in either spelling still answer; a mutant cutting opt_flag's
#      refusal, and one cutting take_run_ref's option arm, turns every probe
#      of its set red. The launchers (run, start, plan, fresh) refuse an
#      unknown leading option by name before dune (gh-ocannl-1797), and a
#      leading -j with the order to write it in, except fresh's, which reaches
#      its operands; a mutant cutting that arm turns its probes red.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through argv_probe

leg_125() {
  local outer_link=$1
  local path="$TMP/leg record" other_path="$TMP/other leg" target=@test/training/train-receipt
  local link="$TMP/leg-receipt-link" gpu_link="$TMP/leg-receipt-link-gpu"
  local foreign_link="$TMP/leg-receipt-link-foreign" plain_link="$TMP/leg-receipt-link-plain"
  local local_link="$TMP/leg-receipt-link-local" dirty_link="$TMP/leg-receipt-link-dirty" cc_dir gpu_dir cap_dir cap_rc cap_calls
  local env_bin="$TMP/leg125-env-bin" env_out="$TMP/leg125-child-env" saved_repeat_bin=$repeat_bin
  local launch_wrap="$TMP/leg125-launch" launch_env_out="$TMP/leg125-launch-env"
  local FLEET_LEG_RUN_RECORD FLEET_LEG_RECEIPT_LINK FLEET_LEG_RECEIPT_DIR
  local -a fixture_launcher=()
  local seen_launch_env
  cp "$HERE/owed-run.sh" "$repeat_root/tools/owed-run.sh" || { report 1 'stage owed-run.sh for leg 125'; return; }
  rm -f "$link" "$gpu_link" "$foreign_link" "$plain_link" "$local_link" "$dirty_link" "$env_out" "$launch_env_out"
  mkdir -p "$env_bin"
  cat >"$launch_wrap" <<EOF
#!/usr/bin/env bash
printf '%s|%s|%s\n' "\${FLEET_LEG_RUN_RECORD-unset}" "\${FLEET_LEG_RECEIPT_LINK-unset}" "\${FLEET_LEG_RECEIPT_DIR-unset}" >"$launch_env_out"
exec "\$@"
EOF
  chmod +x "$launch_wrap"
  cat >"$env_bin/dune" <<EOF
#!/usr/bin/env bash
printf '%s|%s|%s\n' "\${FLEET_LEG_RUN_RECORD-unset}" "\${FLEET_LEG_RECEIPT_LINK-unset}" "\${FLEET_LEG_RECEIPT_DIR-unset}" >"$env_out"
exec "$saved_repeat_bin/dune" "\$@"
EOF
  chmod +x "$env_bin/dune"
  export FLEET_LEG_RUN_RECORD="$path"
  export FLEET_LEG_RECEIPT_LINK="$link"
  export FLEET_LEG_RECEIPT_DIR="$TMP/inherited-receipt-dir"
  repeat_bin=$env_bin
  argv_probe owed-receipt run --expect-backend cc build "$target" -j 1
  repeat_bin=$saved_repeat_bin
  cc_dir=$argv_dir
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     [ "$argv_calls" = "build --no-buffer $target -j 1" ] &&
     cmp -s "$argv_dir/fleet-leg-run-record" <(printf '%s\n' "$path") &&
     cmp -s "$argv_dir/fleet-leg-command" <(printf 'build %s -j 1 \n' "$target") &&
     [ -L "$link" ] && [ "$(readlink "$link")" = "$argv_dir" ]; then
    report 0 'the fleet receipt saves the exact path, raw request, and receipt symlink'
  else
    report 1 'the fleet receipt saves the exact path, raw request, and receipt symlink' \
      "exit $argv_rc; receipt: $argv_dir; link: $(readlink "$link" 2>/dev/null || echo absent); Dune: $argv_calls; stderr: $argv_err"
  fi
  if [ "$(cat "$env_out" 2>/dev/null)" = 'unset|unset|unset' ]; then
    report 0 'child Dune processes do not inherit FLEET_LEG_RUN_RECORD, FLEET_LEG_RECEIPT_LINK, or FLEET_LEG_RECEIPT_DIR'
  else
    report 1 'child Dune processes do not inherit FLEET_LEG_RUN_RECORD, FLEET_LEG_RECEIPT_LINK, or FLEET_LEG_RECEIPT_DIR' \
      "child saw: $(cat "$env_out" 2>/dev/null || echo absent)"
  fi

  # A dirty receipt does not qualify, so a following clean run in the same leg replaces its symlink.
  ln -s "$cc_dir" "$dirty_link"
  printf ' M x.ml\n' >"$cc_dir/dirty"
  export FLEET_LEG_RECEIPT_LINK="$dirty_link"
  argv_probe owed-receipt-replace-dirty run --expect-backend cc build @test/operations/runtest-focused -j 1
  : >"$cc_dir/dirty"
  export FLEET_LEG_RECEIPT_LINK="$link"
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     [ -L "$dirty_link" ] && [ "$(readlink "$dirty_link")" = "$argv_dir" ]; then
    report 0 'a dirty receipt does not qualify and is replaced by a later clean run in the same leg'
  else
    report 1 'a dirty receipt does not qualify and is replaced by a later clean run in the same leg' \
      "exit $argv_rc; receipt: $argv_dir; link: $(readlink "$dirty_link" 2>/dev/null || echo absent)"
  fi

  # A trailing focused cc run in the same leg must not overwrite a passing qualifying receipt symlink.
  argv_probe owed-receipt-trailing-focused run --expect-backend cc build @test/operations/runtest-focused -j 1
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     cmp -s "$argv_dir/fleet-leg-run-record" <(printf '%s\n' "$path") &&
     [ -L "$link" ] && [ "$(readlink "$link")" = "$cc_dir" ]; then
    report 0 'a trailing focused cc run preserves an already-registered qualifying receipt symlink'
  else
    report 1 'a trailing focused cc run preserves an already-registered qualifying receipt symlink' \
      "exit $argv_rc; receipt: $argv_dir; link: $(readlink "$link" 2>/dev/null || echo absent)"
  fi

  # A trailing non-cc run in the same leg must not overwrite a passing qualifying receipt symlink.
  export OCANNL_BACKEND=cuda
  argv_probe owed-receipt-trailing-gpu run --expect-backend cuda build "$target" -j 1
  unset OCANNL_BACKEND
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     cmp -s "$argv_dir/fleet-leg-run-record" <(printf '%s\n' "$path") &&
     [ ! -e "$argv_dir/fleet-leg-command" ] &&
     [ -L "$link" ] && [ "$(readlink "$link")" = "$cc_dir" ]; then
    report 0 'a trailing non-cc run preserves an already-registered eligible receipt symlink'
  else
    report 1 'a trailing non-cc run preserves an already-registered eligible receipt symlink' \
      "exit $argv_rc; receipt: $argv_dir; link: $(readlink "$link" 2>/dev/null || echo absent)"
  fi

  # A non-cc run on a vacant link binds invocation identity and links its receipt without fleet-leg-command,
  # and a subsequent eligible cc run in the same leg upgrades the link to the eligible receipt.
  export FLEET_LEG_RECEIPT_LINK="$gpu_link"
  export OCANNL_BACKEND=cuda
  argv_probe owed-receipt-gpu run --expect-backend cuda build "$target" -j 1
  unset OCANNL_BACKEND
  gpu_dir=$argv_dir
  if [ "$argv_rc" = 0 ] && [ -n "$gpu_dir" ] &&
     cmp -s "$gpu_dir/fleet-leg-run-record" <(printf '%s\n' "$path") &&
     [ ! -e "$gpu_dir/fleet-leg-command" ] &&
     [ -L "$gpu_link" ] && [ "$(readlink "$gpu_link")" = "$gpu_dir" ]; then
    report 0 'a non-cc fleet run binds invocation identity and links its receipt without fleet-leg-command'
  else
    report 1 'a non-cc fleet run binds invocation identity and links its receipt without fleet-leg-command' \
      "exit $argv_rc; receipt: $gpu_dir; link: $(readlink "$gpu_link" 2>/dev/null || echo absent)"
  fi
  argv_probe owed-receipt-upgrade run --expect-backend cc build "$target" -j 1
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     [ -L "$gpu_link" ] && [ "$(readlink "$gpu_link")" = "$argv_dir" ]; then
    report 0 'a following eligible cc run in the same leg upgrades a non-cc receipt symlink'
  else
    report 1 'a following eligible cc run in the same leg upgrades a non-cc receipt symlink' \
      "exit $argv_rc; receipt: $argv_dir; link: $(readlink "$gpu_link" 2>/dev/null || echo absent)"
  fi

  # gh-ocannl-3267: a `--cap N` between the backend and dune's arguments stays in the raw request,
  # and owed-run.sh qualifies the receipt: a trailing focused run does not take its link. The cap is
  # above the target's two-hour default, so the one the run records is the request's.
  export FLEET_LEG_RECEIPT_LINK="$TMP/leg-receipt-link-cap"
  rm -f "$FLEET_LEG_RECEIPT_LINK"
  argv_probe owed-receipt-cap run --expect-backend cc --cap 9000 build "$target" -j 1
  cap_dir=$argv_dir cap_rc=$argv_rc cap_calls=$argv_calls
  [ -z "$cap_dir" ] || : >"$cap_dir/dirty" # this fixture is no checkout, so its run recorded no state
  argv_probe owed-receipt-cap-trailing run --expect-backend cc build @test/operations/runtest-focused -j 1
  if [ "$cap_rc/$argv_rc" = 0/0 ] && [ -n "$cap_dir" ] && [ "$cap_dir" != "$argv_dir" ] &&
     [ "$cap_calls" = "build --no-buffer $target -j 1" ] &&
     cmp -s "$cap_dir/fleet-leg-command" <(printf -- '--cap 9000 build %s -j 1 \n' "$target") &&
     [ "$(cat "$cap_dir/cap" 2>/dev/null)" = 9000 ] &&
     [ "$(readlink "$FLEET_LEG_RECEIPT_LINK")" = "$cap_dir" ]; then
    report 0 'a fleet run with a longer --cap runs under it, records it in the raw request and keeps its qualifying receipt'
  else
    report 1 'a fleet run with a longer --cap runs under it, records it in the raw request and keeps its qualifying receipt' \
      "exits $cap_rc/$argv_rc; receipt: $cap_dir; cap: $(cat "$cap_dir/cap" 2>/dev/null); request: $(cat "$cap_dir/fleet-leg-command" 2>/dev/null); link: $(readlink "$FLEET_LEG_RECEIPT_LINK" 2>/dev/null || echo absent); Dune: $cap_calls"
  fi

  export FLEET_LEG_RECEIPT_LINK="$TMP/leg-receipt-link-equals"
  rm -f "$FLEET_LEG_RECEIPT_LINK"
  argv_probe owed-receipt-equals run --expect-backend=cc build "$target" -j 1
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     cmp -s "$argv_dir/fleet-leg-run-record" <(printf '%s\n' "$path") &&
     [ -f "$argv_dir/fleet-leg-ineligible" ] &&
     [ ! -e "$argv_dir/fleet-leg-command" ]; then
    report 0 'the fleet command record requires the explicit spaced cc option and marks equals syntax ineligible'
  else
    report 1 'the fleet command record requires the explicit spaced cc option and marks equals syntax ineligible' "exit $argv_rc; receipt: $argv_dir"
  fi

  # Pre-existing wrapper pointers (foreign symlink or non-symlink file) are never overwritten.
  mkdir -p "$TMP/foreign-receipt"
  printf '%s\n' "$other_path" >"$TMP/foreign-receipt/fleet-leg-run-record"
  ln -s "$TMP/foreign-receipt" "$foreign_link"
  export FLEET_LEG_RECEIPT_LINK="$foreign_link"
  argv_probe owed-receipt-foreign run --expect-backend cc build "$target" -j 1
  printf 'occupied\n' >"$plain_link"
  export FLEET_LEG_RECEIPT_LINK="$plain_link"
  argv_probe owed-receipt-plain run --expect-backend cc build "$target" -j 1
  if [ "$(readlink "$foreign_link")" = "$TMP/foreign-receipt" ] &&
     [ -f "$plain_link" ] && [ ! -L "$plain_link" ]; then
    report 0 'a foreign receipt symlink or occupied path is never overwritten'
  else
    report 1 'a foreign receipt symlink or occupied path is never overwritten' \
      "foreign=$(readlink "$foreign_link" 2>/dev/null || echo bad) plain=$(ls -ld "$plain_link" 2>/dev/null || echo bad)"
  fi

  # Bash 3.2 can uncover a caller's exported FLEET_LEG_* variables when unsetting
  # locals, so clear each unwanted variable at launch with `env -u` instead.
  rm -f "$launch_env_out"
  fixture_launcher=(env -u FLEET_LEG_RECEIPT_LINK -u FLEET_LEG_RECEIPT_DIR "$launch_wrap")
  argv_probe owed-receipt-no-link run --expect-backend cc build "$target" -j 1
  seen_launch_env=$(cat "$launch_env_out" 2>/dev/null || echo absent)
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     [ "$seen_launch_env" = "$path|unset|unset" ] &&
     cmp -s "$argv_dir/fleet-leg-run-record" <(printf '%s\n' "$path") &&
     cmp -s "$argv_dir/fleet-leg-command" <(printf 'build %s -j 1 \n' "$target") &&
     [ ! -e "$outer_link" ] && [ ! -L "$outer_link" ]; then
    report 0 'a fleet run without FLEET_LEG_RECEIPT_LINK or FLEET_LEG_RECEIPT_DIR records metadata and ignores outer receipt vars'
  else
    report 1 'a fleet run without FLEET_LEG_RECEIPT_LINK or FLEET_LEG_RECEIPT_DIR records metadata and ignores outer receipt vars' \
      "exit $argv_rc; launch_env=$seen_launch_env; receipt: $argv_dir; outer_link: $(ls -ld "$outer_link" 2>/dev/null || echo absent)"
  fi

  rm -f "$launch_env_out"
  fixture_launcher=(env -u FLEET_LEG_RUN_RECORD -u FLEET_LEG_RECEIPT_DIR "$launch_wrap")
  export FLEET_LEG_RECEIPT_LINK="$local_link"
  argv_probe owed-receipt-local run --expect-backend cc build "$target" -j 1
  seen_launch_env=$(cat "$launch_env_out" 2>/dev/null || echo absent)
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] &&
     [ "$seen_launch_env" = "unset|$local_link|unset" ] &&
     [ ! -e "$argv_dir/fleet-leg-run-record" ] && [ ! -e "$argv_dir/fleet-leg-command" ] &&
     [ ! -e "$local_link" ] && [ ! -L "$local_link" ] &&
     [ ! -e "$outer_link" ] && [ ! -L "$outer_link" ]; then
    report 0 'a local run with a supplied FLEET_LEG_RECEIPT_LINK records no fleet metadata or receipt symlink'
  else
    report 1 'a local run with a supplied FLEET_LEG_RECEIPT_LINK records no fleet metadata or receipt symlink' \
      "exit $argv_rc; launch_env=$seen_launch_env; receipt: $argv_dir; link: $(ls -ld "$local_link" 2>/dev/null || echo absent); outer_link: $(ls -ld "$outer_link" 2>/dev/null || echo absent)"
  fi

  # Foreground prepush is reportable. Its detached form uses start and must stay unbound.
  fixture_launcher=("$launch_wrap")
  argv_probe fleet-start start --expect-backend cc build "$target" -j 1
  seen_launch_env=$(cat "$launch_env_out" 2>/dev/null || echo absent)
  local wait_rc=0
  if [ -n "$argv_dir" ]; then
    OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-fleet-start "$repeat_root/tools/test-run.sh" wait --timeout 60 "$argv_dir" \
      >"$TMP/fleet-start.wait" 2>&1 || wait_rc=$?
  fi
  if [ "$argv_rc" = 0 ] && [ -n "$argv_dir" ] && [ "$wait_rc" = 0 ] &&
     [ "$seen_launch_env" = "$path|$local_link|$TMP/inherited-receipt-dir" ] &&
     [ ! -e "$argv_dir/fleet-leg-run-record" ]; then
    report 0 'a fleet start publishes a run without a fleet invocation binding'
  else
    report 1 'a fleet start publishes a run without a fleet invocation binding' \
      "launch exit $argv_rc; wait exit $wait_rc; launch_env=$seen_launch_env; record: $argv_dir"
  fi
}

leg_125_with_caller_record() {
  # Give ordinary CI the same outer exports that a fleet leg supplies.
  local outer_record="$TMP/caller-leg-record"
  local outer_link="$TMP/caller-leg-receipt-link"
  local outer_dir="$TMP/caller-leg-receipt-dir"
  local FLEET_LEG_RUN_RECORD="$outer_record"
  local FLEET_LEG_RECEIPT_LINK="$outer_link"
  local FLEET_LEG_RECEIPT_DIR="$outer_dir"
  export FLEET_LEG_RUN_RECORD FLEET_LEG_RECEIPT_LINK FLEET_LEG_RECEIPT_DIR
  rm -f "$outer_link"
  leg_125 "$outer_link"
  if [ "${FLEET_LEG_RUN_RECORD-unset}" = "$outer_record" ] &&
     [ "${FLEET_LEG_RECEIPT_LINK-unset}" = "$outer_link" ] &&
     [ "${FLEET_LEG_RECEIPT_DIR-unset}" = "$outer_dir" ] &&
     [ ! -e "$outer_link" ] && [ ! -L "$outer_link" ]; then
    report 0 'leg 125 preserves outer FLEET_LEG_RUN_RECORD, FLEET_LEG_RECEIPT_LINK, and FLEET_LEG_RECEIPT_DIR'
  else
    report 1 'leg 125 preserves outer FLEET_LEG_RUN_RECORD, FLEET_LEG_RECEIPT_LINK, and FLEET_LEG_RECEIPT_DIR' \
      "record=${FLEET_LEG_RUN_RECORD-unset} link=${FLEET_LEG_RECEIPT_LINK-unset} dir=${FLEET_LEG_RECEIPT_DIR-unset} outer_link=$(ls -ld "$outer_link" 2>/dev/null || echo absent)"
  fi
}
harness_leg_run '125: fleet receipts preserve the binding and the original command #options' leg_125_with_caller_record

# Every subcommand that takes options, and both spellings of a value option:
# the guard sits on one code path, but a future refactor that splits it must
# not be able to leave one entry point forwarding.
leg_26_28() {
misplaced_label="an option after the dune arguments is refused before dune runs"
misplaced_detail=
for probe in "run:run build @cheap --cap 900" \
             "run-test-cap:run build @cheap --test-cap 9" \
             "start:start build @cheap --cap=900" \
             "repeat:repeat 2 build @cheap --alone"; do
  argv_probe "misplaced-${probe%%:*}" ${probe#*:}
  # Exit 2 is the usage code; the message must name the option AND the order,
  # or the reader is left where the unknown-option error left them.
  case $argv_rc in
    2) ;;
    *) misplaced_detail="${probe#*:}: exit $argv_rc (want 2): $argv_err" ; break ;;
  esac
  case $argv_err in
    *"belongs before the dune arguments"*"tools/test-run.sh"*) ;;
    *) misplaced_detail="${probe#*:}: unhelpful refusal: $argv_err" ; break ;;
  esac
  if [ -n "$argv_calls" ]; then
    misplaced_detail="${probe#*:}: dune was invoked anyway: $argv_calls"
    break
  fi
done
if [ -z "$misplaced_detail" ]; then
  report 0 "$misplaced_label"
else
  report 1 "$misplaced_label" "$misplaced_detail"
fi

# The control for the leg above: the refusal must be about PLACEMENT, not about
# the word. A guard that also rejected the documented form would pass leg 26.
argv_probe cap-placed run --cap 900 build @cheap
if [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build @cheap" ]; then
  report 0 "a correctly placed --cap is consumed and never reaches dune"
else
  report 1 "a correctly placed --cap is consumed and never reaches dune" \
    "exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err"
fi

# Past dune's own separator the word is an executable's argument -- the caller's
# business, and the one place `--cap` after the target can be meant.
argv_probe cap-after-sep run exec ./prog.exe -- --cap 900
if [ "$argv_rc" = 0 ] && [ "$argv_calls" = "exec ./prog.exe -- --cap 900" ]; then
  report 0 "an option past dune's -- reaches the program untouched"
else
  report 1 "an option past dune's -- reaches the program untouched" \
    "exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err"
fi
}
harness_leg_run '26-28: options on the wrong side of the dune arguments #options' leg_26_28
shared_through synthetic_trace

# The guard from leg 26 is not made redundant by the digest: it knows the
# correct order and refuses without spawning dune. With a fixture that WOULD
# refuse, the guard's refusal is the one that arrives, and the calls file --
# empty here, one line for the digest's refusal -- is what separates the two
# exit-2 outcomes.
leg_37() {
argv_mode=usage_option argv_probe guard-before-dune run build @cheap --cap 900
argv_mode=
if [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] \
   && case $argv_err in *"belongs before the dune arguments"*) true ;; *) false ;; esac \
   && case $argv_out in *"INVOCATION REFUSED"*) false ;; *) true ;; esac; then
  report 0 "the --cap guard still refuses before dune is spawned"
else
  report 1 "the --cap guard still refuses before dune is spawned" \
    "exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err; stdout: $argv_out"
fi
}
harness_leg_run '37: the --cap guard refuses before dune is spawned #options' leg_37
shared_through renamed_dune

# ---------------------------------------------------------------------------
# Leg 95: value options in both spellings; the slot's kinds refused by every
# launching subcommand (gh-ocannl-1740, gh-ocannl-1734)
# ---------------------------------------------------------------------------
# `run --cap=900 @x` reached dune and was refused as a misplaced option, where
# it was already in its place; `repeat --cpu 2 ...` read the slot's kind as the
# repeat count, and `run build @x --cpu` handed it to dune. Each `=` probe is
# checked by what the value DID (the recorded cap, the test cap the plan names,
# the backend check, the aliases dune got, the bisect's next check), not by the
# absence of a refusal. Two mutants control them: with every `=` arm cut each
# `=` probe must go red, and with every slot-kind arm cut each slot probe must.
# Option-parser files for leg 95's mutants: tools/test-run.sh plus each
# sourced sibling listed by list_sourced_siblings that calls the named helper
# (`opt_value`, `refuse_slot_option`, or default `opt_value|refuse_slot_option`)
# outside comment lines.
eq_parser_files() { # <script> <root> [helper-ere]: prints repo-relative paths of parser files
  local script=$1 root=$2 helpers=${3:-opt_value|refuse_slot_option} siblings rel
  siblings=$(list_sourced_siblings "$script") || return 1
  printf 'tools/test-run.sh\n'
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    [ -r "$root/$rel" ] ||
      { printf 'sourced sibling %s is not readable under %s\n' "$rel" "$root" >&2; return 1; }
    if grep -v '^[[:space:]]*#' "$root/$rel" |
       grep -Eq "(^|[[:space:];|&()])($helpers)([[:space:]]|\$)"; then
      printf '%s\n' "$rel"
    fi
  done <<<"$siblings"
}
leg_95() {
eq_label="value options: the = form is the spaced one in every parser; an empty value is refused"
eq_nc_label="negative control: with the = arms cut, every = probe goes red"
sk_label="--cpu/--gpu: refused with the slot's spelling by run, plan, fresh, repeat and bisect, before or after the dune arguments"
sk_nc_label="negative control: with the slot-kind arms cut, every slot-kind probe goes red"
eq_dir=$TMP/eq-options
mkdir -p "$eq_dir"
printf '@cheap\n' >"$eq_dir/targets.txt"
unset OCANNL_BACKEND
eq_probes=(run-cap run-targets run-expect plan-test-cap repeat-caps wait-timeout bisect-opts empty-eq)
eq_check() { # PROBE: runs it; eq_detail is empty iff it holds
  eq_detail=
  case $1 in
    run-cap)
      argv_runs=$TMP/eq-runs-cap argv_probe eq-run-cap run --cap=900 build @cheap
      { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build @cheap" ] &&
        [ "$(cat "$argv_dir/cap" 2>/dev/null)" = 900 ]; } ||
        eq_detail="run --cap=900: exit $argv_rc; calls: ${argv_calls:-<none>}; recorded cap: $(cat "$argv_dir/cap" 2>/dev/null); stderr: $argv_err" ;;
    run-targets)
      argv_probe eq-run-targets run --targets-file="$eq_dir/targets.txt" build
      { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "build @cheap" ]; } ||
        eq_detail="run --targets-file=F: exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err" ;;
    run-expect)
      argv_probe eq-run-expect run --expect-backend=vulkan build @cheap
      { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
        grep -qF -- "--expect-backend vulkan: not a backend" <<<"$argv_err"; } ||
        eq_detail="run --expect-backend=vulkan: exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err" ;;
    plan-test-cap)
      argv_probe eq-plan-test-cap plan --test-cap=9 --cap=900 build @cheap
      { [ "$argv_rc" = 0 ] && grep -qF "test cap: 9s for each process dune starts, asked for" <<<"$argv_out"; } ||
        eq_detail="plan --test-cap=9: exit $argv_rc; stdout: $argv_out; stderr: $argv_err" ;;
    repeat-caps)
      fixture_probe eq-repeat-caps stable "$TMP/eq-runs-repeat" repeat --cap=900 --test-cap=9 2 build @cheap
      # The bounds' first line is the per-test cap every iteration is given.
      { [ "$fixture_rc" = 0 ] && [ "$(grep -c '^build @cheap ' <<<"$fixture_calls")" = 2 ] &&
        [ "$(cat "$fixture_dir/cap" 2>/dev/null)" = 900 ] &&
        [ "$(head -n 1 "$fixture_dir/bounds" 2>/dev/null)" = 9 ]; } ||
        eq_detail="repeat --cap=900 --test-cap=9: exit $fixture_rc; calls: ${fixture_calls:-<none>}; recorded cap: $(cat "$fixture_dir/cap" 2>/dev/null); bounds: $(tr '\n' ' ' <"$fixture_dir/bounds" 2>/dev/null)" ;;
    wait-timeout)
      # The run the run-cap probe left, finished and green. The reference
      # goes first: a later word would overwrite a `--timeout=60` misread as one.
      OCANNL_TOOL_TEST_RUNS=$TMP/eq-runs-cap "$repeat_root/tools/test-run.sh" wait last --timeout=60 \
        >"$TMP/eq-wait.out" 2>&1
      eq_rc=$?
      [ "$eq_rc" = 0 ] || eq_detail="wait last --timeout=60: exit $eq_rc: $(cat "$TMP/eq-wait.out")" ;;
    bisect-opts)
      # Every option parsed, the bisect stops at its first check after them.
      argv_probe eq-bisect bisect --cap=900 --test-cap=9 --build=@cheap good bad @cheap
      { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
        grep -qF "bisect passes OCANNL_BACKEND to every step explicitly" <<<"$argv_err"; } ||
        eq_detail="bisect --cap=900 --test-cap=9 --build=T: exit $argv_rc; stderr: $argv_err" ;;
    empty-eq)
      # Read as "no test cap given", it would leave the default in force.
      argv_probe eq-empty run --test-cap= build @cheap
      { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
        grep -qF -- "--test-cap requires a value" <<<"$argv_err"; } ||
        eq_detail="run --test-cap=: exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err" ;;
  esac
}
eq_all=
for probe in "${eq_probes[@]}"; do
  eq_check "$probe"
  [ -z "$eq_detail" ] || { eq_all="$probe: $eq_detail"; break; }
done
# The spaced empty value, refused the same way (it is not in the mutant's set:
# no `=` arm reads it).
if [ -z "$eq_all" ]; then
  argv_probe eq-empty-spaced run --test-cap "" build @cheap
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
    grep -qF -- "--test-cap requires a value" <<<"$argv_err"; } ||
    eq_all="run --test-cap '': exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err"
fi
if [ -z "$eq_all" ]; then report 0 "$eq_label"; else report 1 "$eq_label" "$eq_all"; fi

sk_probes=("run|run --cpu build @w" "fresh|fresh --gpu @w/runtest-a" "repeat|repeat --cpu 2 build @w"
           "repeat|repeat --gpu=1 --direct 2 @w/runtest-a" "bisect|bisect --cpu good bad @w"
           "run|run build @w --gpu" "plan|plan build @w --cpu=1" "repeat|repeat 2 build @w --cpu"
           "fresh|fresh @w/runtest-a --gpu" "bisect|bisect good bad @w --cpu")
sk_check() { # SUB|ARGV: runs it; sk_detail is empty iff it holds
  local sub=${1%%|*} args=${1#*|} word
  sk_detail=
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe sk-probe $args
  for word in $args; do case $word in --cpu* | --gpu*) break ;; esac; done
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
    grep -qF -- "${word} is not an option of tools/test-run.sh" <<<"$argv_err" &&
    grep -qF -- "fleet-worker.sh execution slot ${word%%=*} -- tools/test-run.sh $sub" <<<"$argv_err"; } ||
    sk_detail="$args: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
}
sk_all=
for probe in "${sk_probes[@]}"; do
  sk_check "$probe"
  [ -z "$sk_detail" ] || { sk_all=$sk_detail; break; }
done
# The control on the word's side: past dune's own `--` it is the program's.
if [ -z "$sk_all" ]; then
  argv_probe sk-after-sep run exec ./prog.exe -- --cpu
  { [ "$argv_rc" = 0 ] && [ "$argv_calls" = "exec ./prog.exe -- --cpu" ]; } ||
    sk_all="run exec ./prog.exe -- --cpu: exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err"
fi
if [ -z "$sk_all" ]; then report 0 "$sk_label"; else report 1 "$sk_label" "$sk_all"; fi

# The mutants replace the fixture's copies of tools/test-run.sh and every
# derived parser sibling for that mutant (read from $subject_root) and are put
# back after each set. Deriving per helper keeps a sibling that implements only
# value options or only slot-option refusal from breaking the other mutant.
# The list is stdout alone. Where SIGPIPE is ignored, as on a GitHub runner,
# eq_parser_files's first grep prints `write error: Broken pipe` whenever the
# second one matches and exits first; captured with the list, that line was
# one more file to mutate, and an unreadable one (gh-ocannl-3174).
eq_load_files() { # <script> <root> <helper-ere>: populates eq_files
  local list rel
  eq_files=()
  list=$(eq_parser_files "$1" "$2" "$3" 2>"$TMP/eq-load.err") || {
    eq_load_err=$(cat "$TMP/eq-load.err")
    return 1
  }
  while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    eq_files+=("$rel")
  done <<<"$list"
}
eq_src_root=$subject_root
eq_dst_root=$repeat_root
# eq_made is 1 iff at least one file is listed and every copy was rewritten;
# otherwise eq_why names the step that failed, its file and its exit status.
eq_mutate() { # PERL-0-PROGRAM
  local rel dst rc said
  eq_made=0 eq_why=
  [ "${#eq_files[@]}" -ge 1 ] || { eq_why="file list: empty"; return 0; }
  for rel in "${eq_files[@]}"; do
    dst=$eq_dst_root/$rel rc=0
    said=$(mkdir -p "$(dirname "$dst")" 2>&1) || rc=$?
    [ "$rc" = 0 ] || { eq_why="mkdir: $rel (exit $rc): $said"; return 0; }
    cut_mutant "$rel" "$eq_src_root/$rel" "$dst" perl -0pe "$1" || { eq_why=$cut_why; return 0; }
  done
  eq_made=1
}
eq_restore() {
  local rel
  for rel in "${eq_files[@]}"; do
    cp "$eq_src_root/$rel" "$eq_dst_root/$rel"
  done
}
eq_load_files "$SRC" "$subject_root" opt_value || {
  harness_abandon "cannot derive leg 95 opt_value parser files: $eq_load_err"
  return
}
eq_mutate 's/(--[a-z-]+) \| \1=\*\)(\s*opt_value)/$1)$2/g'
if [ "$eq_made" != 1 ]; then
  report 1 "$eq_nc_label" "the mutant was not made: $eq_why"
else
  eq_survivors=
  for probe in "${eq_probes[@]}"; do
    eq_check "$probe"
    [ -n "$eq_detail" ] || eq_survivors="$eq_survivors $probe"
  done
  if [ -z "$eq_survivors" ]; then report 0 "$eq_nc_label"; else report 1 "$eq_nc_label" "held under the mutant:$eq_survivors"; fi
fi
eq_restore
eq_load_files "$SRC" "$subject_root" refuse_slot_option || {
  harness_abandon "cannot derive leg 95 refuse_slot_option parser files: $eq_load_err"
  return
}
eq_mutate 's/--cpu \| --cpu=\* \| --gpu \| --gpu=\*\) refuse_slot_option/--no-slot-kind) refuse_slot_option/g'
if [ "$eq_made" != 1 ]; then
  report 1 "$sk_nc_label" "the mutant was not made: $eq_why"
else
  sk_survivors=
  for probe in "${sk_probes[@]}"; do
    sk_check "$probe"
    [ -n "$sk_detail" ] || sk_survivors="$sk_survivors [${probe#*|}]"
  done
  if [ -z "$sk_survivors" ]; then report 0 "$sk_nc_label"; else report 1 "$sk_nc_label" "held under the mutant:$sk_survivors"; fi
fi
eq_restore
# Control: planted siblings with only opt_value or only refuse_slot_option
# enter their respective derived file lists and are rewritten by eq_mutate
# without editing the harness, while a comment-only sibling stays out of both.
eq_plant_label="control: a planted sibling with an option parser is derived and mutated without editing the harness"
eq_plant_src=$TMP/eq-planted-src
eq_plant_dst=$TMP/eq-planted-dst
rm -rf "$eq_plant_src" "$eq_plant_dst"
mkdir -p "$eq_plant_src/tools" "$eq_plant_dst/tools"
cp "$SRC" "$eq_plant_src/tools/test-run.sh"
if ! stage_sourced "$eq_plant_src"; then
  harness_abandon "cannot stage planted parser control: $stage_error"
  return
fi
cat >"$eq_plant_src/tools/planted-opt.sh" <<'PLANTED_OPT'
planted_opt_parse() {
  case ${1:-} in
    --planted | --planted=*) opt_value "a value" "$@" ;;
  esac
}
PLANTED_OPT
cat >"$eq_plant_src/tools/planted-slot.sh" <<'PLANTED_SLOT'
planted_slot_parse() {
  case ${1:-} in
    --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$1" ;;
  esac
}
PLANTED_SLOT
cat >"$eq_plant_src/tools/planted-comment.sh" <<'PLANTED_COMMENT'
# Mentions opt_value and refuse_slot_option in a comment only.
planted_noop() { :; }
PLANTED_COMMENT
printf '\n. tools/planted-opt.sh\n. tools/planted-slot.sh\n. tools/planted-comment.sh\n' >>"$eq_plant_src/tools/test-run.sh"
eq_plant_detail=
eq_opt_list=$(eq_parser_files "$eq_plant_src/tools/test-run.sh" "$eq_plant_src" opt_value 2>&1) ||
  eq_plant_detail="eq_parser_files opt_value failed: $eq_opt_list"
[ -n "$eq_plant_detail" ] ||
  eq_slot_list=$(eq_parser_files "$eq_plant_src/tools/test-run.sh" "$eq_plant_src" refuse_slot_option 2>&1) ||
  eq_plant_detail="eq_parser_files refuse_slot_option failed: $eq_slot_list"
if [ -z "$eq_plant_detail" ]; then
  if ! grep -qxF 'tools/planted-opt.sh' <<<"$eq_opt_list" ||
     grep -qxF 'tools/planted-slot.sh' <<<"$eq_opt_list" ||
     grep -qxF 'tools/planted-comment.sh' <<<"$eq_opt_list"; then
    eq_plant_detail="opt_value list mismatch: $eq_opt_list"
  elif ! grep -qxF 'tools/planted-slot.sh' <<<"$eq_slot_list" ||
       grep -qxF 'tools/planted-opt.sh' <<<"$eq_slot_list" ||
       grep -qxF 'tools/planted-comment.sh' <<<"$eq_slot_list"; then
    eq_plant_detail="refuse_slot_option list mismatch: $eq_slot_list"
  else
    eq_saved_files=("${eq_files[@]}")
    eq_src_root=$eq_plant_src
    eq_dst_root=$eq_plant_dst
    eq_load_files "$eq_plant_src/tools/test-run.sh" "$eq_plant_src" opt_value ||
      eq_plant_detail="eq_load_files opt_value failed: $eq_load_err"
    if [ -z "$eq_plant_detail" ]; then
      eq_mutate 's/(--[a-z-]+) \| \1=\*\)(\s*opt_value)/$1)$2/g'
      if [ "$eq_made" != 1 ]; then
        eq_plant_detail="eq_mutate failed on ${#eq_files[@]} derived files (opt_value mutant): $eq_why"
      elif cmp -s "$eq_plant_src/tools/planted-opt.sh" "$eq_plant_dst/tools/planted-opt.sh"; then
        eq_plant_detail="eq_mutate did not rewrite tools/planted-opt.sh"
      else
        eq_restore
        cmp -s "$eq_plant_src/tools/planted-opt.sh" "$eq_plant_dst/tools/planted-opt.sh" ||
          eq_plant_detail="eq_restore did not restore tools/planted-opt.sh"
      fi
    fi
    if [ -z "$eq_plant_detail" ]; then
      eq_load_files "$eq_plant_src/tools/test-run.sh" "$eq_plant_src" refuse_slot_option ||
        eq_plant_detail="eq_load_files refuse_slot_option failed: $eq_load_err"
    fi
    if [ -z "$eq_plant_detail" ]; then
      eq_mutate 's/--cpu \| --cpu=\* \| --gpu \| --gpu=\*\) refuse_slot_option/--no-slot-kind) refuse_slot_option/g'
      if [ "$eq_made" != 1 ]; then
        eq_plant_detail="eq_mutate failed on ${#eq_files[@]} derived files (refuse_slot_option mutant): $eq_why"
      elif cmp -s "$eq_plant_src/tools/planted-slot.sh" "$eq_plant_dst/tools/planted-slot.sh"; then
        eq_plant_detail="eq_mutate did not rewrite tools/planted-slot.sh"
      else
        eq_restore
        cmp -s "$eq_plant_src/tools/planted-slot.sh" "$eq_plant_dst/tools/planted-slot.sh" ||
          eq_plant_detail="eq_restore did not restore tools/planted-slot.sh"
      fi
    fi
    eq_files=("${eq_saved_files[@]}")
    eq_src_root=$subject_root
    eq_dst_root=$repeat_root
  fi
fi
if [ -z "$eq_plant_detail" ]; then report 0 "$eq_plant_label"; else report 1 "$eq_plant_label" "$eq_plant_detail"; fi

# The failure of gh-ocannl-3174, made certain: the sibling matches on its first
# line, with more behind it than the pipe and the second grep's buffer hold.
eq_pipe_label="control: with SIGPIPE ignored, the derived file list holds file names alone"
eq_pipe_root=$TMP/eq-pipe
mkdir -p "$eq_pipe_root/tools"
printf '. tools/long.sh\n' >"$eq_pipe_root/tools/test-run.sh"
awk 'BEGIN { print "opt_value x"; for (i = 0; i < 40000; i++) print "padding line " i }' \
  >"$eq_pipe_root/tools/long.sh"
eq_pipe_got=$(
  trap '' PIPE
  eq_load_files "$eq_pipe_root/tools/test-run.sh" "$eq_pipe_root" opt_value || printf 'failed: %s\n' "$eq_load_err"
  printf '%s\n' "${eq_files[@]}"
)
if [ "$eq_pipe_got" = "tools/test-run.sh"$'\n'"tools/long.sh" ]; then
  report 0 "$eq_pipe_label"
else
  report 1 "$eq_pipe_label" "derived: $eq_pipe_got"
fi

# One control per step of eq_mutate, each in a subshell so that its roots, file
# list and `cmp` stand-in end with it.
eq_why_root=$TMP/eq-why
mkdir -p "$eq_why_root/src/tools" "$eq_why_root/src/blocked" "$eq_why_root/dst"
printf 'echo a\n' >"$eq_why_root/src/tools/a.sh"
printf 'echo a\n' >"$eq_why_root/src/blocked/a.sh"
printf 'echo a' >"$eq_why_root/src/tools/open.sh" # no final newline
: >"$eq_why_root/dst/blocked" # a file where mkdir needs a directory
eq_why_check() { # WANT PERL-0-PROGRAM [FILE...]: eq_mutate fails, and eq_why matches the pattern WANT
  local want=$1 program=$2 got label="control: a failed eq_mutate says '$1'"
  shift 2
  got=$(
    eq_src_root=$eq_why_root/src eq_dst_root=$eq_why_root/dst
    eq_files=(${1+"$@"})
    # No file makes cmp itself fail once perl has written both of them.
    if [ "$want" = "cmp: tools/a.sh (exit 2)" ]; then cmp() { return 2; }; fi
    eq_mutate "$program"
    printf '%s:%s' "$eq_made" "$eq_why"
  )
  # shellcheck disable=SC2053 # WANT is a pattern: what mkdir and bash say differs by version
  if [[ $got == "0:"$want ]]; then report 0 "$label"; else report 1 "$label" "made:why is $got"; fi
}
eq_why_check "file list: empty" 's/echo/printf/'
eq_why_check "source: tools/absent.sh (not readable)" 's/echo/printf/' tools/a.sh tools/absent.sh
eq_why_check "mkdir: blocked/a.sh (exit 1): mkdir: *" 's/echo/printf/' blocked/a.sh
eq_why_check "perl: tools/a.sh (exit 3): broken" 'print STDERR "broken\n"; exit 3' tools/a.sh
eq_why_check "cmp: tools/a.sh was not rewritten (exit 0)" 's/absent//' tools/a.sh
eq_why_check "cmp: tools/open.sh was not rewritten (exit 0)" '$_ .= "\n"' tools/open.sh
eq_why_check "cmp: tools/a.sh (exit 2)" 's/echo/printf/' tools/a.sh
eq_why_check "bash -n: tools/a.sh (exit 2): *a.sh*" 's/echo/if (/' tools/a.sh
}
harness_leg_run '95: value options spaced or with =; the slot kinds refused by every launcher #options' leg_95

# ---------------------------------------------------------------------------
# Leg 96: a flag refuses a value; a query refuses an option-shaped run
# ---------------------------------------------------------------------------
# Leg 95's `=` spelling left two misreadings. `repeat --alone=1 2 @x` read
# `--alone=1` as the repeat count (and `bisect --no-first-parent=x` met only
# "unknown option"); `wait --cpu` was looked up as a run, and `wait --timout=60
# last` waited on `last` with the default budget, the later word winning. Each
# refusal is checked by its exit, its silence toward dune and the words it
# names. A mutant cutting opt_flag's refusal turns every flag probe red, and
# one cutting take_run_ref's option arm every option-shaped query probe; the
# valid queries (a run's directory, `last`, a spaced or `=` timeout) must
# still answer, or a refusal of everything would pass.
leg_96() {
fl_label="flags: --alone=, --direct=, --no-first-parent= are refused by name, dune never invoked"
fl_nc_label="negative control: with opt_flag's refusal cut, every flag probe goes red"
qr_label="queries: an option-shaped word is refused as unknown by status, wait, stop, paths and lock-status, never looked up as a run"
qr_nc_label="negative control: with take_run_ref's option arm cut, every option-shaped query probe goes red"
qr_ok_label="queries: a run's directory, last, and wait's timeout spaced or with = still answer; a second run, an unknown repeat option and list's arguments are refused"
lo_label="launchers: an unknown leading option is refused by run, start, plan and fresh before dune; a leading -j is refused with the order, except by fresh"
lo_nc_label="negative control: with the launchers' unknown-option arm cut, every unknown-option probe goes red"
unset OCANNL_BACKEND
fl_probes=("--alone|repeat --alone=1 2 build @cheap" "--direct|repeat --direct=1 2 build @cheap"
           "--alone|repeat --cap 900 --alone=yes 2 build @cheap"
           "--no-first-parent|bisect --no-first-parent=x good bad @cheap")
fl_check() { # FLAG|ARGV: runs it; fl_detail is empty iff it holds
  local flag=${1%%|*} args=${1#*|}
  fl_detail=
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe fl-probe $args
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] &&
    grep -qF -- "$flag is a flag and takes no value: $flag=" <<<"$argv_err"; } ||
    fl_detail="$args: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
}
fl_all=
for probe in "${fl_probes[@]}"; do
  fl_check "$probe"
  [ -z "$fl_detail" ] || { fl_all=$fl_detail; break; }
done
# After GOOD and BAD the flag is misplaced, spelled either way.
if [ -z "$fl_all" ]; then
  argv_probe fl-bisect-late bisect good bad @cheap --no-first-parent=x
  { [ "$argv_rc" = 2 ] && grep -qF -- "--no-first-parent=x belongs before GOOD and BAD" <<<"$argv_err"; } ||
    fl_all="bisect good bad @cheap --no-first-parent=x: exit $argv_rc; stderr: $argv_err"
fi
if [ -z "$fl_all" ]; then report 0 "$fl_label"; else report 1 "$fl_label" "$fl_all"; fi

# A finished green run for the queries to name.
argv_runs=$TMP/qr-runs argv_probe qr-run run build @cheap
qr_dir=$argv_dir
qr_query() { # ARGV: runs the query against qr-runs; qr_rc, qr_out
  OCANNL_TOOL_TEST_RUNS=$TMP/qr-runs "$repeat_root/tools/test-run.sh" "$@" >"$TMP/qr.out" 2>&1
  qr_rc=$?
  qr_out=$(cat "$TMP/qr.out")
}
qr_probes=("status|--cpu" "wait|--timout=60 last" "wait|--cpu" "wait|last --timout 60"
           "stop|--cpu" "paths|run --cpu" "lock-status|-x")
qr_check() { # SUB|ARGS: runs it; qr_detail is empty iff it holds
  local sub=${1%%|*} args=${1#*|} word
  qr_detail=
  for word in $args; do case $word in -*) break ;; esac; done
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  qr_query "$sub" $args
  { [ "$qr_rc" = 2 ] && grep -qF -- "$sub: unknown option $word" <<<"$qr_out" &&
    ! grep -qF "no such run" <<<"$qr_out"; } ||
    qr_detail="$sub $args: exit $qr_rc (want 2): $qr_out"
}
qr_all=
if [ "$argv_rc" != 0 ] || [ ! -d "$qr_dir" ]; then
  qr_all="the run the queries name did not finish green: exit $argv_rc; stderr: $argv_err"
fi
if [ -z "$qr_all" ]; then
  for probe in "${qr_probes[@]}"; do
    qr_check "$probe"
    [ -z "$qr_detail" ] || { qr_all=$qr_detail; break; }
  done
fi
if [ -z "$qr_all" ]; then report 0 "$qr_label"; else report 1 "$qr_label" "$qr_all"; fi

qr_ok_all=
if [ "$argv_rc" != 0 ] || [ ! -d "$qr_dir" ]; then
  qr_ok_all="the run the queries name did not finish green: exit $argv_rc; stderr: $argv_err"
fi
if [ -z "$qr_ok_all" ]; then
  for args in "status $qr_dir" "status last" "wait $qr_dir --timeout=60" "wait --timeout 60 last" \
              "stop last" "lock-status $qr_dir" "paths run $qr_dir"; do
    # shellcheck disable=SC2086 # the query's operands, split on purpose
    qr_query $args
    [ "$qr_rc" = 0 ] || { qr_ok_all="$args: exit $qr_rc (want 0): $qr_out"; break; }
  done
fi
if [ -z "$qr_ok_all" ]; then
  qr_query wait last "$qr_dir"
  { [ "$qr_rc" = 2 ] && grep -qF "wait: one run at most, got last and $qr_dir" <<<"$qr_out"; } ||
    qr_ok_all="wait last DIR: exit $qr_rc (want 2): $qr_out"
fi
if [ -z "$qr_ok_all" ]; then
  qr_query list extra
  { [ "$qr_rc" = 2 ] && grep -qF "list takes no arguments" <<<"$qr_out"; } ||
    qr_ok_all="list extra: exit $qr_rc (want 2): $qr_out"
fi
if [ -z "$qr_ok_all" ]; then
  argv_probe qr-repeat-unknown repeat --alon 2 build @cheap
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && grep -qF "repeat: unknown option --alon" <<<"$argv_err"; } ||
    qr_ok_all="repeat --alon 2: exit $argv_rc; calls: ${argv_calls:-<none>}; stderr: $argv_err"
fi
if [ -z "$qr_ok_all" ]; then report 0 "$qr_ok_label"; else report 1 "$qr_ok_label" "$qr_ok_all"; fi

# The launchers' intake (gh-ocannl-1797): `run --cpa=1 build @x` once reached
# dune as its subcommand ("unknown command") after the lock, the readers and
# the slot. Each unknown option is refused by name with no dune call; a
# leading -j is refused with the order to write it in, except by `fresh`,
# whose operands take -j anywhere -- the acceptance probe proves the -j
# reached fresh_argv by the refusal of the aggregate after it.
lo_probes=("run: unknown option --cpa=1|run --cpa=1 build @cheap"
           "start: unknown option --bogus|start --bogus build @cheap"
           "plan: unknown option -x|plan -x build @cheap"
           "fresh: unknown option --bogus|fresh --bogus @x/runtest-a")
lo_check() { # WANT|ARGV: runs it; lo_detail is empty iff it holds
  local want=${1%%|*} args=${1#*|}
  lo_detail=
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe lo-probe $args
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && grep -qF -- "$want" <<<"$argv_err"; } ||
    lo_detail="$args: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
}
lo_all=
for probe in "${lo_probes[@]}" "run: -j is dune's option|run -j 4 build @cheap" \
             "fresh: not a per-test alias: @x/scans|fresh -j 2 @x/scans"; do
  lo_check "$probe"
  [ -z "$lo_detail" ] || { lo_all=$lo_detail; break; }
done
if [ -z "$lo_all" ]; then report 0 "$lo_label"; else report 1 "$lo_label" "$lo_all"; fi

# The mutants replace the fixture's copy of test-run.sh, put back after each set.
fq_mutate() { # PERL-0-PROGRAM: 1 with $cut_why where test-run.sh's mutant was not made
  cut_mutant test-run.sh "$SRC" "$repeat_root/tools/test-run.sh" perl -0pe "$1"
}
fq_restore() { cp "$SRC" "$repeat_root/tools/"; }
if ! fq_mutate 's/(opt_flag\(\) \{[^\n]*\n)  case \$1 in --\*=\*\) die [^\n]*\n/$1  :\n/'; then
  report 1 "$fl_nc_label" "the mutant was not made: $cut_why"
else
  fl_survivors=
  for probe in "${fl_probes[@]}"; do
    fl_check "$probe"
    [ -n "$fl_detail" ] || fl_survivors="$fl_survivors [${probe#*|}]"
  done
  if [ -z "$fl_survivors" ]; then report 0 "$fl_nc_label"; else report 1 "$fl_nc_label" "held under the mutant:$fl_survivors"; fi
fi
fq_restore
if ! fq_mutate 's/(take_run_ref\(\) \{[^\n]*\n  case \$2 in\n)    -\*\) die/$1    --cut-option-arm) die/'; then
  report 1 "$qr_nc_label" "the mutant was not made: $cut_why"
else
  qr_survivors=
  for probe in "${qr_probes[@]}"; do
    qr_check "$probe"
    [ -n "$qr_detail" ] || qr_survivors="$qr_survivors [${probe%%|*} ${probe#*|}]"
  done
  if [ -z "$qr_survivors" ]; then report 0 "$qr_nc_label"; else report 1 "$qr_nc_label" "held under the mutant:$qr_survivors"; fi
fi
fq_restore
if ! fq_mutate 's/\n        -\*\)\n          case \$sub in\n            fresh\) form=/\n        --cut-unknown-arm)\n          case \$sub in\n            fresh) form=/'; then
  report 1 "$lo_nc_label" "the mutant was not made: $cut_why"
else
  lo_survivors=
  for probe in "${lo_probes[@]}"; do
    lo_check "$probe"
    [ -n "$lo_detail" ] || lo_survivors="$lo_survivors [${probe#*|}]"
  done
  if [ -z "$lo_survivors" ]; then report 0 "$lo_nc_label"; else report 1 "$lo_nc_label" "held under the mutant:$lo_survivors"; fi
fi
fq_restore
}
harness_leg_run '96: a flag refuses a value; a query refuses an option-shaped run #options' leg_96

leg_126() {
  shared_through repeat_root
  local loc_bin="$TMP/leg126-locale-bin" loc_out="$TMP/leg126-locale-seen" rc
  mkdir -p "$loc_bin"
  cat >"$loc_bin/dune" <<'EOF'
#!/usr/bin/env bash
if [ "${1-}" = show ] && [ "${2-}" = aliases ]; then
  printf 'runtest-focused\n'
  exit 0
fi
if [ -n "${LEG126_LOCALE_OUT:-}" ] && [ ! -e "$LEG126_LOCALE_OUT" ]; then
  printf 'LANG=%s LC_ALL=%s LC_CTYPE=%s\n' "${LANG-<unset>}" "${LC_ALL-<unset>}" "${LC_CTYPE-<unset>}" >"$LEG126_LOCALE_OUT"
fi
exit 0
EOF
  chmod +x "$loc_bin/dune"
  run_tr_locale() { # ENV_ARGS... --
    local env_args=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do env_args+=("$1"); shift; done
    shift
    rc=0
    rm -f "$loc_out"
    (cd "$repeat_root" && env ${env_args[@]+"${env_args[@]}"} \
      PATH="$loc_bin:$PATH" \
      OCANNL_BACKEND=cc OCANNL_TOOL_FLEET_WORKER=none \
      OCANNL_TOOL_TEST_RUNS="$TMP/leg126-runs" \
      LEG126_LOCALE_OUT="$loc_out" \
      "$BASH" tools/test-run.sh run --expect-backend cc build @test/operations/runtest-focused -j 1) \
      >"$TMP/leg126.out" 2>"$TMP/leg126.err" || rc=$?
  }
  run_tr_locale -u LANG -u LC_ALL LC_CTYPE=UTF-8 --
  if [ "$rc" = 0 ] && [ "$(cat "$loc_out" 2>/dev/null)" = 'LANG=C LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 'unset LANG/LC_ALL exports LANG=C to child dune while preserving LC_CTYPE'
  else
    report 1 'unset LANG/LC_ALL exports LANG=C to child dune while preserving LC_CTYPE' \
      "exit $rc; locale=$(cat "$loc_out" 2>/dev/null); stderr=$(cat "$TMP/leg126.err")"
  fi
  run_tr_locale LANG= LC_ALL= LC_CTYPE=UTF-8 --
  if [ "$rc" = 0 ] && [ "$(cat "$loc_out" 2>/dev/null)" = 'LANG=C LC_ALL= LC_CTYPE=UTF-8' ]; then
    report 0 'empty LANG/LC_ALL exports LANG=C to child dune while preserving LC_CTYPE'
  else
    report 1 'empty LANG/LC_ALL exports LANG=C to child dune while preserving LC_CTYPE' \
      "exit $rc; locale=$(cat "$loc_out" 2>/dev/null); stderr=$(cat "$TMP/leg126.err")"
  fi
  run_tr_locale -u LC_ALL LANG=en_US.UTF-8 LC_CTYPE=UTF-8 --
  if [ "$rc" = 0 ] && [ "$(cat "$loc_out" 2>/dev/null)" = 'LANG=en_US.UTF-8 LC_ALL=<unset> LC_CTYPE=UTF-8' ]; then
    report 0 'caller-supplied LANG is preserved untouched'
  else
    report 1 'caller-supplied LANG is preserved untouched' \
      "exit $rc; locale=$(cat "$loc_out" 2>/dev/null); stderr=$(cat "$TMP/leg126.err")"
  fi
  run_tr_locale -u LANG LC_ALL=POSIX LC_CTYPE=UTF-8 --
  if [ "$rc" = 0 ] && [ "$(cat "$loc_out" 2>/dev/null)" = 'LANG=<unset> LC_ALL=POSIX LC_CTYPE=UTF-8' ]; then
    report 0 'caller-supplied LC_ALL is preserved untouched'
  else
    report 1 'caller-supplied LC_ALL is preserved untouched' \
      "exit $rc; locale=$(cat "$loc_out" 2>/dev/null); stderr=$(cat "$TMP/leg126.err")"
  fi
}
harness_leg_run '126: unset locale exports LANG=C without clobbering caller locale #options' leg_126

# ---------------------------------------------------------------------------
# Leg 127: a leading alias is refused before the slot (gh-ocannl-2668)
# ---------------------------------------------------------------------------
# `run @test/operations/runtest-x`, dune's `build` forgotten, held a fleet slot
# (as --gpu: the batch's backends unread) before dune answered `unknown
# command`, and the run's exit 1 read as a red test. Leg 96's refusal of a
# leading dash word left the leading `@` through. Each launcher, and repeat
# without --direct, refuses it naming the verb, with no dune call, no slot
# asked (not even its probe) and no run directory; `fresh` and `repeat
# --direct`, whose operands are aliases, still reach dune. A mutant cutting
# the refusal's arm turns every refusal probe red.
leg_127() {
shared_through slot
la_label="leading alias: run, start, plan and repeat refuse it naming dune's build, before dune, the slot and the run directory"
la_ok_label="leading alias: fresh and repeat --direct, whose operands are aliases, still reach dune"
la_nc_label="negative control: with the leading-alias arm cut, every refusal probe goes red"
unset OCANNL_BACKEND
la_probes=("run: @x/runtest-a is an alias|tools/test-run.sh run [OPTIONS...] build @TARGET...|run @x/runtest-a"
           "start: @x/runtest-a is an alias|tools/test-run.sh start [OPTIONS...] build @TARGET...|start --cap 900 @x/runtest-a"
           "plan: @@x/runtest-a is an alias|tools/test-run.sh plan [OPTIONS...] build @TARGET...|plan @@x/runtest-a"
           "repeat: @x/runtest-a is an alias|tools/test-run.sh repeat [OPTIONS...] N build @TARGET...|repeat 2 @x/runtest-a")
la_n=0
la_check() { # WANT|FORM|ARGV: runs it under the fake fleet worker; la_detail is empty iff it holds
  local want=${1%%|*} rest=${1#*|} form args tag
  form=${rest%%|*} args=${rest#*|}
  la_n=$((la_n + 1)) tag=la-$la_n
  la_detail=
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  slot_probe "$tag" hold cuda cc $args
  # A launch that got through (the mutant's) is drained before the fixture is
  # reused, restored or removed: `start` returns with its supervisor running.
  [ -z "$argv_dir" ] ||
    OCANNL_TOOL_TEST_RUNS=$TMP/argv-runs-$tag "$repeat_root/tools/test-run.sh" wait --timeout 60 "$argv_dir" \
      >/dev/null 2>&1
  { [ "$argv_rc" = 2 ] && [ -z "$argv_calls" ] && [ ! -s "$TMP/$tag.fw" ] &&
    [ -z "$argv_dir" ] && [ -z "$(ls -A "$TMP/argv-runs-$tag")" ] &&
    grep -qF -- "$want" <<<"$argv_err" && grep -qF -- "$form" <<<"$argv_err"; } ||
    la_detail="$args: exit $argv_rc (want 2); dune calls: ${argv_calls:-<none>}; fleet-worker calls: $(cat "$TMP/$tag.fw"); runs: $(ls -A "$TMP/argv-runs-$tag"); stderr: $argv_err"
}
la_all=
for probe in "${la_probes[@]}"; do
  la_check "$probe"
  [ -z "$la_detail" ] || { la_all=$la_detail; break; }
done
if [ -z "$la_all" ]; then report 0 "$la_label"; else report 1 "$la_label" "$la_all"; fi

la_ok_all=
for args in "fresh @x/runtest-a" "repeat --direct 2 @x/runtest-a"; do
  # shellcheck disable=SC2086 # the probe's operands, split on purpose
  argv_probe la-ok $args
  if ! grep -qE '^build( .*)? @x/runtest-a( |$)' <<<"$argv_calls" || grep -qF "is an alias" <<<"$argv_err"; then
    la_ok_all="$args: exit $argv_rc; dune calls: ${argv_calls:-<none>}; stderr: $argv_err"
    break
  fi
done
if [ -z "$la_ok_all" ]; then report 0 "$la_ok_label"; else report 1 "$la_ok_label" "$la_ok_all"; fi

if ! cut_mutant test-run.sh "$SRC" "$repeat_root/tools/test-run.sh" \
     perl -0pe 's/\n    \@\*\) die "\$sub: \$1 is an alias/\n    --cut-alias-arm) die "\$sub: \$1 is an alias/'; then
  report 1 "$la_nc_label" "the mutant was not made: $cut_why"
else
  la_survivors=
  for probe in "${la_probes[@]}"; do
    la_check "$probe"
    [ -n "$la_detail" ] || la_survivors="$la_survivors [${probe##*|}]"
  done
  if [ -z "$la_survivors" ]; then report 0 "$la_nc_label"; else report 1 "$la_nc_label" "held under the mutant:$la_survivors"; fi
fi
cp "$SRC" "$repeat_root/tools/test-run.sh"
}
harness_leg_run '127: a leading alias is refused before the slot #options' leg_127

leg_129() {
  if ! command -v git >/dev/null 2>&1; then
    skip 'owed-run record hint on green clean owed runs (leg 129)' 'no git on PATH'
    return
  fi
  local owed_root=$TMP/owed-hint-repo saved_repeat_root=$repeat_root
  local saved_argv_runs=$argv_runs saved_argv_mode=$argv_mode
  local owed_head last_line want_line rec_line rec_rc
  local space_runs="$TMP/owed hint runs"
  local oh_git_env=(env GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null)
  oh_git() { GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null harness_git "$@"; }
  rm -rf "$owed_root" "$space_runs"
  if ! { mkdir -p "$owed_root/tools" "$owed_root/scripts" "$owed_root/test/config" \
           "$owed_root/arrayjit/test" "$owed_root/_build" &&
         cp "$SRC" "$owed_root/tools/test-run.sh" &&
         cp "$HERE/owed-run.sh" "$owed_root/tools/owed-run.sh" &&
         chmod +x "$owed_root/tools/test-run.sh" "$owed_root/tools/owed-run.sh" &&
         printf 'clean\n' >"$owed_root/NOTES"; }; then
    harness_abandon 'stage git-backed fixture for leg 129'
    return
  fi
  stage_sourced "$owed_root" || { harness_abandon "$stage_error"; return; }
  if ! { oh_git init -q "$owed_root" &&
         oh_git -C "$owed_root" config user.name harness &&
         oh_git -C "$owed_root" config user.email harness@invalid &&
         oh_git -C "$owed_root" config commit.gpgsign false &&
         oh_git -C "$owed_root" config core.autocrlf false &&
         oh_git -C "$owed_root" add -A &&
         oh_git -C "$owed_root" commit -q --no-verify -m fixture; }; then
    harness_abandon 'commit git-backed fixture for leg 129'
    return
  fi
  owed_head=$(oh_git -C "$owed_root" rev-parse HEAD)

  repeat_root=$owed_root
  fixture_launcher=("${oh_git_env[@]}")

  # Positive cases: FULL (runtest), FULL+TRAIN (build @runtest @train), TRAIN (single train alias).
  local pos_bad= pos_spec pos_tag pos_args
  for pos_spec in \
    'oh-full|run --expect-backend cc runtest -j 4' \
    'oh-both|run --expect-backend cc build @runtest @train -j 4' \
    'oh-train|run --expect-backend cc build @test/training/train-bigram -j 1'; do
    pos_tag=${pos_spec%%|*}
    pos_args=${pos_spec#*|}
    # shellcheck disable=SC2086 # probe arguments, split on purpose
    argv_probe "$pos_tag" $pos_args
    last_line=$(printf '%s\n' "$argv_out" | tail -n 1)
    want_line=$(printf 'record owed run: tools/owed-run.sh record %q' "$argv_dir")
    rec_rc=0
    rec_line=$(cd "$owed_root" && "${oh_git_env[@]}" "${BASH:-bash}" tools/owed-run.sh record "$argv_dir" --print 2>&1) || rec_rc=$?
    if [ "$argv_rc" != 0 ] || [ -z "$argv_dir" ] || [ "$last_line" != "$want_line" ] ||
       [ "$rec_rc" != 0 ] || [[ $rec_line != "owed-run: v2 run head=$owed_head writer=record exit=0 clean=yes backend=cc "* ]]; then
      pos_bad="$pos_bad [$pos_tag: rc=$argv_rc last='$last_line' want='$want_line' rec_rc=$rec_rc rec='$rec_line']"
    fi
  done
  if [ -z "$pos_bad" ]; then
    report 0 'green clean --expect-backend cc FULL and TRAIN runs print the exact owed-run.sh record command'
  else
    report 1 'green clean --expect-backend cc FULL and TRAIN runs print the exact owed-run.sh record command' "$pos_bad"
  fi

  # Status on the finished eligible run prints the same line, and a run directory with spaces is shell-quoted.
  local train_dir=$argv_dir train_want status_out status_rc=0
  train_want=$(printf 'record owed run: tools/owed-run.sh record %q' "$train_dir")
  status_out=$("${oh_git_env[@]}" OCANNL_TOOL_TEST_RUNS="$TMP/argv-runs-oh-train" \
    "$owed_root/tools/test-run.sh" status "$train_dir" 2>&1) || status_rc=$?
  argv_runs=$space_runs
  argv_probe oh-space run --expect-backend cc runtest -j 4
  argv_runs=$saved_argv_runs
  local space_last space_want space_rec_rc=0 space_rec_out
  space_last=$(printf '%s\n' "$argv_out" | tail -n 1)
  space_want=$(printf 'record owed run: tools/owed-run.sh record %q' "$argv_dir")
  space_rec_out=$(cd "$owed_root" && "${oh_git_env[@]}" "${BASH:-bash}" -c "${space_last#record owed run: } --print" 2>&1) || space_rec_rc=$?
  if [ "$status_rc" = 0 ] &&
     [ "$(printf '%s\n' "$status_out" | tail -n 1)" = "$train_want" ] &&
     [ "$argv_rc" = 0 ] && [ "$space_last" = "$space_want" ] && [ "$space_rec_rc" = 0 ] &&
     [[ $space_rec_out == "owed-run: v2 run head=$owed_head "* ]]; then
    report 0 'status reprints the owed-run record line and paths with spaces are shell-quoted for direct execution'
  else
    report 1 'status reprints the owed-run record line and paths with spaces are shell-quoted for direct execution' \
      "status_rc=$status_rc status_last='$(printf '%s\n' "$status_out" | tail -n 1)' train_want='$train_want' space_rc=$argv_rc space_last='$space_last' space_want='$space_want' rec_rc=$space_rec_rc rec='$space_rec_out'"
  fi

  # Negative cases: red run, dirty tree, filtered form, non-cc backend, missing --expect-backend, non-git checkout, missing owed-run.sh.
  local neg_bad=
  check_no_hint() {
    local case_name=$1 want_rc=$2
    if [ "$argv_rc" != "$want_rc" ] || grep -qF 'owed-run.sh record' <<<"$argv_out" || grep -qF 'record owed run:' <<<"$argv_out"; then
      neg_bad="$neg_bad [$case_name: rc=$argv_rc (want $want_rc) out=$argv_out]"
    fi
  }
  argv_mode=fail argv_probe oh-neg-red run --expect-backend cc runtest -j 4
  argv_mode=$saved_argv_mode
  check_no_hint red 7

  printf 'dirty\n' >>"$owed_root/NOTES"
  argv_probe oh-neg-dirty run --expect-backend cc runtest -j 4
  check_no_hint dirty 0
  printf 'clean\n' >"$owed_root/NOTES"

  argv_probe oh-neg-filtered run --expect-backend cc build @test/operations/runtest-focused -j 1
  check_no_hint filtered 0

  export OCANNL_BACKEND=cuda
  argv_probe oh-neg-gpu run --expect-backend cuda runtest -j 4
  unset OCANNL_BACKEND
  check_no_hint non-cc 0

  argv_probe oh-neg-no-expect run runtest -j 4
  check_no_hint no-expect-backend 0

  repeat_root=$saved_repeat_root
  cp "$HERE/owed-run.sh" "$repeat_root/tools/owed-run.sh"
  argv_probe oh-neg-nogit run --expect-backend cc runtest -j 4
  check_no_hint no-git-head 0

  # Commit the deletion of owed-run.sh so the missing-helper check runs on a clean tree.
  repeat_root=$owed_root
  if ! { oh_git -C "$owed_root" rm -q tools/owed-run.sh &&
         oh_git -C "$owed_root" commit -q --no-verify -m 'remove owed-run.sh'; }; then
    fixture_launcher=()
    repeat_root=$saved_repeat_root
    argv_runs=$saved_argv_runs
    argv_mode=$saved_argv_mode
    harness_abandon 'commit removal of tools/owed-run.sh in leg 129'
    return
  fi
  argv_probe oh-neg-no-owed run --expect-backend cc runtest -j 4
  check_no_hint missing-owed-run 0
  if [ ! -f "$argv_dir/dirty" ] || [ -s "$argv_dir/dirty" ]; then
    neg_bad="$neg_bad [missing-owed-run: checkout was not clean (dirty=$(cat "$argv_dir/dirty" 2>&1))]"
  fi

  fixture_launcher=()
  repeat_root=$saved_repeat_root
  argv_runs=$saved_argv_runs
  argv_mode=$saved_argv_mode

  if [ -z "$neg_bad" ]; then
    report 0 'red, dirty, filtered, non-cc, missing-expect-backend, non-git, and missing-owed-run runs print no record hint'
  else
    report 1 'red, dirty, filtered, non-cc, missing-expect-backend, non-git, and missing-owed-run runs print no record hint' "$neg_bad"
  fi
}
harness_leg_run '129: green clean owed runs print the exact owed-run.sh record command #options' leg_129

test_run_close
