#!/usr/bin/env bash
# `tools/test-run.sh repeat` (extracted under gh-ocannl-2992): run N isolated
# dune builds (or one build plus N rule replays under `--direct`) under the
# worktree lock and compare their outputs and exit statuses. Sourced by
# tools/test-run.sh from the repository root, after the helpers it calls (die,
# opt_value, opt_flag, refuse_slot_option, normalize_cap,
# reject_misplaced_options, refuse_leading_alias, read_targets_files,
# targets_splice, fresh_argv, select_run_cap, select_dune, new_run, take_lock,
# ps_token, finish_run, group_identity_matches, group_alive, publish_run,
# wait_child, dune_refusal); never executed.
#
# Globals read: OCANNL_TOOL_TEST_CAP, OCANNL_TOOL_PER_TEST_CAP, BASH,
# runner_root, DUNE, run_dir, supervisor_perl, test_cap_watch, opt_value,
# opt_shift, targets_spliced, fresh_aliases, fresh_jobs, FLEET_SLOT_HELD.
# Globals written: cap, cap_default, test_cap, and repeat-local coordinator
# state, plus signal/EXIT traps (`repeat_signal`, `repeat_exit`).

# The synthetic load of `repeat --direct --load N` (gh-ocannl-2604): N workers, each a
# single-threaded arithmetic loop, direct children of the coordinator. A worker goes on only
# while the coordinator is its parent, so the kernel ends the load with the coordinator
# however that dies, a SIGKILL included; repeat_load_stop is the ordinary end, and the one
# that records what ran. No worker holds the worktree lock (fd 9) or the caller's streams.
# The marker and the run directory in its argv name it in a process listing.
repeat_load_worker='my $parent = $ARGV[1]; my $x = 1; while (getppid() == $parent) { $x = ($x * 1103515245 + 12345) % 2147483648 for 1 .. 200_000 }'

# The most CPUs a load may keep busy: this box's, divided evenly over the correctness slots of
# the fleet slot this set runs in (`execution slot` exports `<box> <slot> <slots> <kind>`), or
# all of them outside a slot.
repeat_load_share() { # sets load_share, load_share_why
  local cpus box slot slots kind
  cpus=$(getconf _NPROCESSORS_ONLN 2>/dev/null)
  case $cpus in '' | 0* | *[!0-9]*) die "repeat --load: cannot read this box's CPU count (getconf _NPROCESSORS_ONLN)" ;; esac
  load_share=$cpus load_share_why="$cpus CPUs, in no fleet slot"
  [ -n "${FLEET_SLOT_HELD:-}" ] || return 0
  read -r box slot slots kind <<<"$FLEET_SLOT_HELD"
  case $slots in '' | 0* | *[!0-9]*) die "repeat --load: cannot read the slot's share from FLEET_SLOT_HELD='$FLEET_SLOT_HELD'" ;; esac
  load_share=$(( cpus / slots ))
  [ "$load_share" -ge 1 ] || load_share=1
  load_share_why="$cpus CPUs over $slots slots, in slot $slot of $box${kind:+ ($kind)}"
}

repeat_load_average() { uptime | sed 's/.*load average[s]*: *//'; }

repeat_load_start() {
  local n niceness=()
  [ "$load_low" = 0 ] || niceness=(nice -n 19)
  for ((n = 0; n < load; n++)); do
    ${niceness[@]+"${niceness[@]}"} perl -e "$repeat_load_worker" repeat-load "$$" "$run_dir" \
      </dev/null >/dev/null 2>&1 9>&- &
    repeat_load_pids+=("$!")
  done
  { printf 'repeat: load: %s busy worker(s) at %s priority, of a share of %s (%s); load average %s\n' \
      "$load" "$([ "$load_low" = 1 ] && printf 'low (nice 19)' || printf 'the caller'\''s')" \
      "$load_share" "$load_share_why" "$(repeat_load_average)" >"$run_dir/load" &&
    tee -a "$run_dir/log" <"$run_dir/load"; } || die "cannot record the load in $run_dir"
}

# Idempotent: the coordinator's EXIT trap calls it again. A worker that ended before it was
# asked to is counted in repeat_load_lost and never signalled, since its pid may be another
# process's by now: the job table, not the pid, says which are left.
repeat_load_stop() {
  local pid running left=() record
  [ ${#repeat_load_pids[@]} -gt 0 ] || return 0
  running=$(trap '' INT TERM HUP; jobs -pr; jobs -ps)
  for pid in "${repeat_load_pids[@]}"; do
    case $'\n'"$running"$'\n' in *$'\n'"$pid"$'\n'*) left+=("$pid") ;; esac
  done
  repeat_load_lost=$(( ${#repeat_load_pids[@]} - ${#left[@]} ))
  record=$(
    printf 'repeat: load: %s of %s worker(s) ran until the repetitions ended; load average %s\n' \
      "${#left[@]}" "${#repeat_load_pids[@]}" "$(repeat_load_average)"
    [ ${#left[@]} = 0 ] || {
      printf 'repeat: load: pid, nice, CPU time of each:\n'
      ps -o pid= -o nice= -o time= -p "$(IFS=,; printf '%s' "${left[*]}")"
    })
  # KILL, since a worker has nothing to clean up and a stopped one must go too; bash's notice
  # of each death is not the set's output.
  { [ ${#left[@]} = 0 ] || kill -KILL "${left[@]}"
    for pid in "${repeat_load_pids[@]}"; do wait_child "$pid"; done; } 2>/dev/null
  repeat_load_pids=()
  printf '%s\n' "$record" >>"$run_dir/load"
  printf '%s\n' "$record" | tee -a "$run_dir/log"
}

# Which tests failed in one iteration that exited nonzero, one name a line (gh-ocannl-3201).
# A plain repeat names no tests, so its failures are the entries tools/ci-failed-rules.sh lists,
# by path and line: its --names would shorten one failure differently from log to log. A direct set was given its tests, and each failure is
# traced to the operand it belongs to by what the plan attributed in the build phase
# (_direct_plan), never by attributing the iteration's own processes, which lack the replayed
# ones: a replayed rule by its first target (`statuses`), which fails every test the rule is an
# action of; an alias action by the name its failed process has in both traces, a digest included;
# and a golden diff by the output dune compared, named in the second of the two headers every
# diff presentation the digest knows prints. A failure none of these
# places (an alias action that writes and diffs its own output) keeps the name dune gave it, and
# makes the operands' counts lower bounds; in a set of one test it is that test's.
# Not named: a failed action that is neither a process nor a diff (`cmp`), beside one that is.
repeat_failed_awk='
  function fail(name) {
    if (tests == 1) name = only
    if (!(name in failed)) { failed[name] = 1; print name }
  }
  # Lists are led by their separator: whether `a[k] = (k in a) ? ..` sees the key it is about to
  # make differs between awks.
  function fail_all(list,   k, n, o) { n = split(list, o, "\t"); for (k = 2; k <= n; k++) fail(o[k]) }
  function close_golden() { if (golden != "") fail(golden); golden = "" }
  part == "aliases" { only = $0; tests++; next }
  part == "plan" { for (k = NF > 6 ? 7 : 6; k <= NF; k++) owners[$k] = owners[$k] "\t" $1; next }
  part == "goldens" { checks[$2] = $1; next }
  # The diff commands dune starts run at its root, and are read from what they printed.
  part == "rows" {
    if ($2 != "0" && $4 != "(in .)") fail_all(($4 in owners) ? owners[$4] : "\t" $4)
    next
  }
  part == "statuses" {
    t = $0; if (sub(/: exit [0-9]+$/, "", t)) fail_all((t in owners) ? owners[t] : "\t" t)
    next
  }
  { gsub(sgr, ""); minus = header; header = /^---+ / }
  /^File "[^"]+", lines? [0-9]+(-[0-9]+)?, characters [0-9]+-[0-9]+:$/ {
    close_golden()
    golden = $0; sub(/^File "/, "", golden); sub(/".*/, "", golden)
    if (golden ~ /(^|\/)dune$/) golden = ""
    next
  }
  golden != "" && minus && /^\+\+\++ / {
    t = $0; sub(/^\++ /, "", t); sub(/\t.*/, "", t)
    if (k = index(t, ENVIRON["REPEAT_CONTEXT"])) t = substr(t, k + length(ENVIRON["REPEAT_CONTEXT"]))
    fail((t in checks) ? checks[t] : golden)
    golden = ""
  }
  BEGIN { sgr = sprintf("%c", 27) "\\[[0-9;]*m" }
  END { close_golden() }'
repeat_failed_tests() { # <iteration dir>; a direct one also holds `rows`, its dune processes
  if [ "$direct" = 0 ]; then
    bash "$runner_root/tools/ci-failed-rules.sh" "$1/stderr" >"$1/failed-rules" &&
      sed -n 's/^  \([^ ]\)/\1/p' "$1/failed-rules"
    return
  fi
  REPEAT_CONTEXT=$repeat_build/default/ awk -F '\t' "$repeat_failed_awk" \
    part=aliases "$run_dir/direct-aliases" part=plan "$run_dir/plan/rows" \
    part=goldens "$run_dir/plan/goldens" part=rows "$1/rows" part=statuses "$1/statuses" \
    part=stderr "$1/stderr"
}

# How many of the set's iterations each test failed in, from their `failed-tests` files: every
# test of a direct set, and otherwise each one that failed. An iteration that exited nonzero and
# named none is counted apart, so the lines account for every failed iteration.
repeat_failure_counts() {
  local k failed=0
  for ((k = 1; k <= completed; k++)); do
    [ "$(cat "$run_dir/iteration-$k/exit")" != 0 ] || continue
    failed=$(( failed + 1 ))
    awk -v k="$k" '{ print k "\t" $0 } END { if (!NR) print k "\t(no test named; see that iteration'\''s stderr)" }' \
      "$run_dir/iteration-$k/failed-tests"
  done >"$run_dir/failures"
  printf 'repeat: failures: %s of %s iteration(s) exited nonzero\n' "$failed" "$completed"
  { [ "$direct" = 0 ] || awk '{ print "\t" $0 }' "$run_dir/direct-aliases"; cat "$run_dir/failures"; } |
    awk -F '\t' -v completed="$completed" '
      !($2 in count) { name[++n] = $2; count[$2] = 0 }
      $1 == "" { operand[$2]; next }
      { c = ++count[$2]; at[$2, c] = $1; if (!($2 in operand) && $2 !~ /^\(/) unplaced = 1 }
      END {
        for (i = 1; i <= n; i++) {
          c = count[name[i]]
          printf "repeat:   %s: %s%d of %d", name[i], ((name[i] in operand) && unplaced) ? "at least " : "", c, completed
          if (c > 0 && c < completed) {
            # Parenthesized: a bare comparison in a print list is a syntax error to the awk of macOS.
            printf " (iteration%s", (c == 1 ? "" : "s")
            for (k = 1; k <= c; k++) printf " %s", at[name[i], k]
            printf ")"
          }
          printf "\n"
        }
      }'
}

# The comparison of the set (gh-ocannl-3201): equality is transitive, so grouping the iterations
# by the content of each record says what every pair would, in one read of each. The
# reference is the first iteration of the commonest behaviour: the largest group equal in every red
# record, and in it the largest equal in the diagnostic ones too. Prints `REFERENCE RED DIAG`,
# RED and DIAG the numbers of iterations that differ from it in a red and in a diagnostic record;
# writes `versions`, a line `RECORD<TAB>FIRST<TAB>COUNT<TAB>ITERATIONS` per distinct content,
# FIRST being the reference in the line that holds it. An absent record is a content of its own.
repeat_compare_perl='
  use strict; use warnings; use Digest::SHA;
  my ($dir, $n, $nred, @records) = @ARGV;
  my (@content, @red, @diag);
  for my $i (1 .. $n) {
    for my $r (@records) {
      my $file = "$dir/iteration-$i/$r";
      push @{ $content[$i] }, -e $file ? Digest::SHA->new(256)->addfile($file, "b")->hexdigest : "absent";
    }
    $red[$i] = join " ", @{ $content[$i] }[0 .. $nred - 1];
    $diag[$i] = join " ", @{ $content[$i] }[$nred .. $#records];
  }
  my (%red, %both);
  $red{ $red[$_] }++, $both{"$red[$_] $diag[$_]"}++ for 1 .. $n;
  my $ref = 1;
  for (2 .. $n) {
    $ref = $_ if ($red{ $red[$_] } <=> $red{ $red[$ref] }
      || $both{"$red[$_] $diag[$_]"} <=> $both{"$red[$ref] $diag[$ref]"}) > 0;
  }
  open my $out, ">", "$dir/versions" or die "$dir/versions: $!\n";
  for my $c (0 .. $#records) {
    my (%at, @order);
    for my $i (1 .. $n) {
      my $v = $content[$i][$c];
      push @order, $v unless $at{$v};
      push @{ $at{$v} }, $i;
    }
    for my $v (@order) {
      my @at = @{ $at{$v} };
      print $out join("\t", $records[$c], $v eq $content[$ref][$c] ? $ref : $at[0], scalar @at, "@at"), "\n";
    }
  }
  close $out or die "$dir/versions: $!\n";
  print join(" ", $ref, scalar(grep { $red[$_] ne $red[$ref] } 1 .. $n),
    scalar(grep { $diag[$_] ne $diag[$ref] } 1 .. $n)), "\n";
'

repeat_main() {
  cap=${OCANNL_TOOL_TEST_CAP:-3600}
  cap_default=${OCANNL_TOOL_TEST_CAP:+explicit}
  # As for `run`: empty is the default, which the resolution phase decides.
  test_cap=${OCANNL_TOOL_PER_TEST_CAP:-}
  alone=0
  direct=0
  load=
  load_low=0
  targets_files=()
  while [ $# -gt 0 ]; do
    case $1 in
      --cap | --cap=*) opt_value "a value" "$@"; cap=$opt_value; cap_default=explicit; shift "$opt_shift" ;;
      --test-cap | --test-cap=*) opt_value "a value" "$@"; test_cap=$opt_value; shift "$opt_shift" ;;
      --alone | --alone=*) opt_flag "$1"; alone=1; shift ;;
      --direct | --direct=*) opt_flag "$1"; direct=1; shift ;;
      --load | --load=*) opt_value "a number of CPUs" "$@"; load=$opt_value; shift "$opt_shift" ;;
      --load-low | --load-low=*) opt_flag "$1"; load_low=1; shift ;;
      --targets-file | --targets-file=*)
        opt_value "a file" "$@"
        targets_files+=("$opt_value")
        shift "$opt_shift" ;;
      --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$1" ;;
      --) shift; break ;;
      # Before the count, an option repeat does not take: read as the count,
      # it was refused as one that is not an integer, naming neither.
      -*) die "repeat: unknown option $1
  usage: tools/test-run.sh repeat [--cap N] [--test-cap N] [--alone] [--direct [--load N [--load-low]]] [--targets-file FILE]... N [DUNE ARGS...]" ;;
      *) break ;;
    esac
  done
  normalize_cap
  [ -z "$test_cap" ] || normalize_cap test_cap --test-cap
  if [ -n "$load" ]; then
    [ "$direct" = 1 ] || die "--load is an option of repeat --direct: a plain repeat rebuilds in every iteration"
    case $load in *[!0-9]*) die "--load must be a positive integer of CPUs to keep busy" ;; esac
    [ ${#load} -le 6 ] || die "--load too large (max 6 digits)"
    load=$(( 10#$load ))
    [ "$load" -ge 1 ] || die "--load must be a positive integer of CPUs to keep busy"
    repeat_load_share
    [ "$load" -le "$load_share" ] ||
      die "--load $load is more than this set's share of the box, $load_share ($load_share_why)"
  elif [ "$load_low" = 1 ]; then
    die "--load-low says how --load N runs, and there is no --load"
  fi
  [ $# -gt 0 ] || die "repeat requires a count of at least 2"
  repeats=$1
  shift
  case $repeats in '' | *[!0-9]*) die "repeat count must be an integer of at least 2" ;; esac
  [ ${#repeats} -le 6 ] || die "repeat count too large (max 6 digits)"
  repeats=$(( 10#$repeats ))
  [ "$repeats" -ge 2 ] || die "repeat count must be at least 2"
  reject_misplaced_options "$@"
  [ "$direct" = 1 ] || refuse_leading_alias "repeat [OPTIONS...] N" "$@"
  # The listed targets join the argv after the count, as `run` splices them
  # (gh-ocannl-1797): `--direct` then validates them as `fresh`'s operands,
  # and a plain repeat holds them to dune's build, the only verb taking aliases.
  if [ ${#targets_files[@]} -gt 0 ]; then
    read_targets_files "${targets_files[@]}"
    if [ "$direct" = 0 ]; then
      [ $# -gt 0 ] || set -- build
      [ "$1" = build ] ||
        die "--targets-file lists aliases, which only dune's build takes: tools/test-run.sh repeat --targets-file FILE N [build [DUNE OPTIONS...]], not $1"
    fi
    targets_splice "$@"
    set -- "${targets_spliced[@]}"
  fi
  if [ "$direct" = 1 ]; then
    # The operands `fresh` takes (fresh_argv): the replay plans per-test aliases only.
    fresh_argv "$@"
    set -- build "${fresh_aliases[@]}"
    [ -z "$fresh_jobs" ] || set -- "$@" -j "$fresh_jobs"
    command -v python3 >/dev/null 2>&1 ||
      die "repeat --direct needs python3 (the trace reader and tools/replay-rules.sh)"
  fi
  [ $# -gt 0 ] || set -- runtest
  select_run_cap "$@"
  select_dune
  # Recorded for take_lock, whose wait they end, until the set's own traps.
  cancelled=
  trap 'cancelled=INT' INT
  trap 'cancelled=TERM' TERM
  trap 'cancelled=HUP' HUP
  new_run "$@"
  take_lock
  # The coordinator is the run's OWNER: its identity is what status reads
  # as running and what stop TERMs -- the set-wide cancellation bit lives
  # here, not in any one iteration's supervisor, which the coordinator
  # records under the iteration instead.
  { printf '%s\n' repeat >"$run_dir/mode" &&
    printf '%s\n' "$repeats" >"$run_dir/repeats" &&
    printf '%s\n' "$alone" >"$run_dir/alone" &&
    printf '%s\n' "$direct" >"$run_dir/direct" &&
    { [ "$direct" = 0 ] || printf '%s\n' "${fresh_aliases[@]}" >"$run_dir/direct-aliases"; } &&
    ps_token "$$" >"$run_dir/ptoken" &&
    printf '%s\n' "$$" >"$run_dir/pid"; } ||
    die "cannot record repeat metadata in $run_dir"
  repeat_sup=
  repeat_cancelled=
  completed=0
  first_nonzero=0
  repeat_refused=
  repeat_load_pids=()
  repeat_load_lost=0
  repeat_signal() {
    repeat_cancelled=$1
    [ -n "$repeat_sup" ] && kill "-$1" "$repeat_sup" 2>/dev/null
  }
  trap 'repeat_signal INT' INT
  trap 'repeat_signal TERM' TERM
  trap 'repeat_signal TERM' HUP
  case $cancelled in '') ;; INT) repeat_signal INT ;; *) repeat_signal TERM ;; esac
  # Once published, every coordinator exit must publish a verdict too. This
  # is also the group-cancellation backstop: a foreground finalizer child
  # (diff/cmp/remove_tree) shares the terminal's process group and can die
  # from the same signal even though the coordinator traps it. If that makes
  # a checked finalizer command call die, EXIT still records cancellation.
  repeat_exit() {
    local rc=$?
    trap - EXIT
    # Verdict publication itself is the final, tiny critical section. Ignore
    # another terminal/group signal here so finish_run's children inherit
    # that disposition and the atomic exit file cannot be interrupted.
    trap '' INT TERM HUP
    repeat_load_stop
    if [ -n "$repeat_cancelled" ]; then
      if [ "$first_nonzero" != 0 ]; then
        rc=$first_nonzero
      else
        case $repeat_cancelled in INT) rc=130 ;; *) rc=143 ;; esac
      fi
      if [ -z "${repeat_reported_cancelled:-}" ]; then
        printf 'repeat result: CANCELLED -- completed %s of %s iterations\n' \
          "$completed" "$repeats"
        printf 'repeat result: CANCELLED -- completed %s of %s iterations\n' \
          "$completed" "$repeats" >>"$run_dir/log"
      fi
      printf 'repeat cancellation observed: %s\n' "$repeat_cancelled" >>"$run_dir/log"
    fi
    if [ ! -f "$run_dir/exit" ]; then
      finish_run "$rc" ||
        printf 'test-run: repeat exited %s but its verdict could not be recorded\n' "$rc" >&2
    fi
    exec 9>&-
    # Same contract as `run`: the RECORDED status is dune's own, the process
    # status of a refused invocation is the usage code (header).
    [ -n "$repeat_cancelled" ] || [ -z "$repeat_refused" ] || rc=2
    exit "$rc"
  }
  trap repeat_exit EXIT

  reap_repeat_group() { # iteration dir -- no verified survivor may share repeat_build
    local iter_dir=$1 pg n
    pg=$(cat "$iter_dir/pgid" 2>/dev/null) || return 0
    # Reachability gates cleanup. group_alive is a fallible census and may
    # miss a member that forks/exits while /proc is enumerated; it must never
    # turn a surviving group into permission to reuse repeat_build.
    kill -0 -- "-$pg" 2>/dev/null || return 0
    group_identity_matches "$iter_dir" ||
      die "iteration group $pg survived without a verifiable identity; refusing to reuse $repeat_build"
    printf 'repeat: iteration group %s survived its supervisor; reaping before reuse\n' "$pg" \
      | tee -a "$run_dir/log"
    kill -TERM -- "-$pg" 2>/dev/null
    for n in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      kill -0 -- "-$pg" 2>/dev/null || return 0
      sleep 0.1
    done
    # Revalidate immediately before the destructive escalation. A zombie
    # leader still has the original token and safely identifies its group;
    # a missing leader while the group remains reachable can also mean a
    # live descendant survived TERM, so it is not permission to reuse.
    if ! group_identity_matches "$iter_dir"; then
      # Do not ask the fallible process census to authorize reuse here. A
      # descendant can fork and exit while /proc is being enumerated, making
      # a still-live chain momentarily look zombie-only. Without the recorded
      # leader we can neither safely aim KILL nor prove the build tree inert.
      die "leaderless iteration group $pg survived TERM; refusing to reuse $repeat_build"
    fi
    kill -KILL -- "-$pg" 2>/dev/null
    for n in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 -- "-$pg" 2>/dev/null || return 0
      if ! group_identity_matches "$iter_dir"; then
        # KILL already reached the verified original group, so a live
        # leaderless member is now an unkillable survivor; only a zombie-only
        # residue is inert enough to release the shared build tree.
        group_alive "$pg" &&
          die "leaderless iteration group $pg survived KILL; refusing to reuse $repeat_build"
        return 0
      fi
      sleep 0.1
    done
    # KILL has already reached the identity-verified original group, so no
    # live member can subsequently fork. A remaining verified group whose
    # census is now zombie-only is inert residue under a non-reaping init,
    # not a reason to discard the iteration's real verdict.
    group_alive "$pg" || return 0
    die "iteration group $pg survived TERM/KILL; refusing to reuse $repeat_build"
  }

  # A repeat can be long enough to manage from another shell. Its complete
  # cancellation state and exit finalizer are armed BEFORE it becomes `last`:
  # every externally discoverable coordinator can therefore publish a
  # verdict even if stop or a group signal lands in the publication gap.
  publish_run || die "cannot publish repeat run $run_dir"

  # The two bounds `run` gives a GPU batch (gh-ocannl-1252), decided once, as `run` decides them
  # (`_resolve`'s repeat mode: the same resolution of the batch's backends, under the same cap,
  # in a phase of its own with the coordinator's cancellation), and applied to every iteration:
  # the device probe before it starts (`_probe`, recording into the iteration's directory), the
  # per-test cap's watcher beside its dune. A wedged device hangs every test after it, so a probe
  # that finds one, or a test the cap ends, ends the set (repeat_bounded below).
  resolve_dir=$run_dir/resolution
  mkdir "$resolve_dir" || die "cannot create $resolve_dir"
  # Named before the phase: reap_repeat_group's refusals name it (Codex review round 2 on PR #1172).
  repeat_build=$run_dir/build
  OCANNL_TOOL_TESTRUN_BG=0 OCANNL_TOOL_TESTRUN_RD=$resolve_dir \
    perl -e "$supervisor_perl" -- "$cap" env "OCANNL_TOOL_TESTRUN_OWN=$run_dir" \
    "${BASH:-bash}" "$runner_root/tools/test-run.sh" _resolve repeat "$cap" "$test_cap" "$DUNE" "$@" \
    </dev/null >>"$run_dir/log" 2>&1 &
  repeat_sup=$!
  [ -z "$repeat_cancelled" ] || kill "-$repeat_cancelled" "$repeat_sup" 2>/dev/null
  { printf '%s\n' "$repeat_sup" >"$resolve_dir/pid" &&
    ps_token "$repeat_sup" >"$resolve_dir/ptoken"; } ||
    kill -TERM "$repeat_sup" 2>/dev/null
  # This shell's direct child; token files remain the identity record used
  # by the group cleanup after its status has been collected.
  wait_child "$repeat_sup"
  resolve_rc=$?
  repeat_sup=
  # The resolution touches nothing repeat_build holds, so a group of only zombies it leaves behind
  # is inert: a process substitution's child its shell never reaped, handed at its exit to a PID
  # 1 that reaps no orphans -- a leaderless group the iterations' reap must refuse (Codex review
  # round 3 on PR #1172). Anything live, or a group still led by its own leader, goes through
  # that fail-closed reap as before.
  resolve_pg=$(cat "$resolve_dir/pgid" 2>/dev/null) || resolve_pg=
  if [ -n "$resolve_pg" ] && kill -0 -- "-$resolve_pg" 2>/dev/null &&
     ! group_identity_matches "$resolve_dir" && ! group_alive "$resolve_pg"; then
    printf 'repeat: the resolution left only zombies in group %s: inert, not reaped\n' "$resolve_pg" \
      >>"$run_dir/log"
  else
    reap_repeat_group "$resolve_dir"
  fi
  repeat_test_cap=0 repeat_watch_kind=cpu repeat_probe_cap= repeat_probe_prog= repeat_probe_backends=
  if [ -z "$repeat_cancelled" ]; then
    # A resolution its supervisor ended -- its cap (142), a kill -- ran no iteration, and the set
    # exits with that status, as a run whose resolution was cut short does (repeat_exit records
    # it); a resolution that finished without its bounds is this script's own failure.
    if [ "$resolve_rc" != 0 ] && [ -s "$run_dir/unmerged-refused" ]; then
      sed 's/^/test-run: repeat: UNMERGED REFUSED: /; $s/$/; no iteration ran/' "$run_dir/unmerged-refused"
      exit "$resolve_rc"
    elif [ "$resolve_rc" != 0 ] && [ -s "$run_dir/alias-refused" ]; then
      sed 's/^/test-run: repeat: ALIAS REFUSED: /; $s/$/; no iteration ran/' "$run_dir/alias-refused"
      exit "$resolve_rc"
    elif [ "$resolve_rc" != 0 ] && [ -s "$run_dir/marker-refused" ]; then
      sed 's/^/test-run: repeat: MARKER REFUSED: /; $s/$/; no iteration ran/' "$run_dir/marker-refused"
      exit "$resolve_rc"
    elif [ "$resolve_rc" != 0 ]; then
      printf 'test-run: repeat: the bounds were not resolved (exit %s; see %s/log), so no iteration ran\n' \
        "$resolve_rc" "$run_dir" | tee -a "$run_dir/log"
      exit "$resolve_rc"
    fi
    [ -s "$run_dir/bounds" ] || die "the repeat's resolution recorded no bounds (see $run_dir/log)"
    { read -r repeat_test_cap && read -r repeat_watch_kind && read -r repeat_probe_cap &&
        read -r repeat_probe_prog && read -r repeat_probe_backends; } <"$run_dir/bounds" ||
      die "cannot read the repeat's bounds from $run_dir/bounds"
  fi
  repeat_bounded=
  repeat_bounded_where=
  repeat_direct_refused=
  repeat_direct_rc=
  # Each step of the set -- an iteration, and for --direct the build phase and the plan --
  # is one supervised launch of step_cmd into its own directory: its stdout, stderr and exit,
  # under the per-iteration cap and the coordinator's cancellation, its group reaped before
  # the shared build tree is reused (repeat_launch). step_rc is its status.
  repeat_argv=("$@")
  repeat_isolation=(--force --cache=disabled --build-dir="$repeat_build")
  [ "$alone" = 0 ] || repeat_isolation+=(-j 1)
  repeat_dune_cmd() { # <step dir>: dune's argv for a step, into repeat_cmd
    local iso=("${repeat_isolation[@]}") repeat_arg repeat_separator=0
    # A direct set reads the build phase's processes from a trace of its own (_direct_plan);
    # each iteration's names what its dune ran (`dune-processes`).
    [ "$direct" = 0 ] || iso+=(--trace-file="$1/trace.csexp")
    # Dune's first `--` ends Dune option parsing (`dune exec PROG -- ARGS`).
    # Isolation options belong immediately before it; appending them would
    # silently hand them to PROG and run Dune in its ambient build context.
    repeat_cmd=("$DUNE")
    for repeat_arg in ${repeat_argv[@]+"${repeat_argv[@]}"}; do
      if [ "$repeat_separator" = 0 ] && [ "$repeat_arg" = -- ]; then
        repeat_cmd+=("${iso[@]}")
        repeat_separator=1
      fi
      repeat_cmd+=("$repeat_arg")
    done
    [ "$repeat_separator" = 1 ] || repeat_cmd+=("${iso[@]}")
  }
  # The step that runs dune: `clean` (a clean build context, then dune -- every iteration
  # without --direct), `build` (the same for the build phase of a direct set, whose dune is
  # never exec'd: bash's exec drops the SHLVL and `_` it would otherwise hand dune, and so
  # every action, which the replay's actions get as a child of this shell would), or `replay`
  # (the plan's rules replayed into the built tree, then dune's --force re-running the alias
  # actions) -- beside
  # the per-test cap's watcher, whose resolver is this `bash -c` and whose supervisor ($PPID)
  # the step's, and, on a probed batch, after `_probe`, which execs it in its own place once
  # the device answered. The watcher times what dune starts and, through `test-parents`,
  # what the replay starts. The shell outlives its children, a signal to the group included:
  # the supervisor's TERM ends dune and the watcher too, and the trap (run once the
  # foreground child has exited) reaps the watcher before the shell exits, so no member of
  # the step's group is left to a parent that may never reap it -- a zombie-only group
  # without its leader, which reap_repeat_group must refuse, under a PID 1 that does not
  # reap orphans (Codex review round 1 on PR #1172). A replay that fails a rule (1) still
  # lets dune diff what it wrote; any other replay failure ends the step with its status.
  repeat_iter_cmd() { # <step dir> <clean|build|replay>: into step_cmd
    step_cmd=(/bin/bash -c '
      dune=$1 build=$2 tcap=$3 watch=$4 kind=$5 rd=$6 pre=$7 replay=$8 plan=$9
      shift 9
      if [ "$pre" != replay ]; then "$dune" clean --build-dir="$build" || exit 126; fi
      [ "$tcap" -gt 0 ] || [ "$pre" != clean ] || exec "$dune" "$@"
      watcher=
      trap '\''[ -z "$watcher" ] || { kill "$watcher"; wait "$watcher"; } 2>/dev/null; exit 143'\'' TERM INT HUP
      if [ "$tcap" -gt 0 ]; then
        perl -e "$watch" "$tcap" "$$" "$PPID" "$rd" "$kind" </dev/null 9>&- &
        watcher=$!
      fi
      rc=0
      if [ "$pre" = replay ]; then
        bash "$replay" run --plan "$plan" --out "$rd" --parents "$rd/test-parents" </dev/null
        rc=$?
      fi
      case $rc in
        0 | 1)
          "$dune" "$@"
          drc=$?
          [ "$drc" = 0 ] || rc=$drc ;;
      esac
      if [ -n "$watcher" ]; then
        kill "$watcher" 2>/dev/null
        wait "$watcher" 2>/dev/null
      fi
      exit "$rc"' \
      -- "$DUNE" "$repeat_build" "$repeat_test_cap" "$test_cap_watch" "$repeat_watch_kind" "$1" "$2" \
      "$runner_root/tools/replay-rules.sh" "$run_dir/plan.json" "${repeat_cmd[@]:1}")
    if [ -n "$repeat_probe_backends" ]; then
      # shellcheck disable=SC2086  # the backend list is word-split on purpose
      step_cmd=(env "OCANNL_TOOL_TESTRUN_OWN=$1" "${BASH:-bash}" "$runner_root/tools/test-run.sh" _probe
        "$DUNE" "$repeat_probe_prog" "$repeat_probe_cap" $repeat_probe_backends -- "${step_cmd[@]}")
    fi
  }
  repeat_launch() { # <step dir> <label>: one supervised step; sets step_rc
    local sdir=$1 label=$2 descendant_fifo descendant_rc
    # The step directory is what a probed step's `_probe` owns
    # (OCANNL_TOOL_TESTRUN_OWN), and a run's own phase reads the tree under
    # test from its owner's `wt` (gh-ocannl-1225): the run's, recorded again.
    cp "$run_dir/wt" "$sdir/wt" || die "cannot record the tree under test in $sdir"
    # A process-group reap cannot see a Dune action that calls setsid. Give
    # every descendant an inherited FIFO writer as a second containment
    # witness: after the supervisor exits, EOF proves no session-escaped
    # descendant remains able to mutate this step's shared build tree.
    # The read/write anchor makes the two one-way opens nonblocking; it is
    # closed before launch and never reaches the child.
    descendant_fifo=$sdir/descendants.fifo
    mkfifo "$descendant_fifo" || die "cannot create descendant witness for $label"
    exec 7<>"$descendant_fifo" || die "cannot anchor descendant witness for $label"
    exec 8<"$descendant_fifo" || die "cannot read descendant witness for $label"
    exec 6>"$descendant_fifo" || die "cannot write descendant witness for $label"
    exec 7>&-
    OCANNL_TOOL_TESTRUN_BG=0 OCANNL_TOOL_TESTRUN_RD=$sdir \
      perl -e "$supervisor_perl" -- "$cap" "${step_cmd[@]}" \
      >"$sdir/stdout" 2>"$sdir/stderr" &
    repeat_sup=$!
    exec 6>&-
    [ -z "$repeat_cancelled" ] || kill "-$repeat_cancelled" "$repeat_sup" 2>/dev/null
    { printf '%s\n' "$repeat_sup" >"$sdir/pid" &&
      ps_token "$repeat_sup" >"$sdir/ptoken"; } ||
      kill -TERM "$repeat_sup" 2>/dev/null
    wait_child "$repeat_sup"
    step_rc=$?
    # The numeric pid is no longer ours once wait_child has reaped the
    # supervisor. Clear it before the slower orphan-group reap so a
    # cancellation cannot signal a recycled, unrelated process.
    repeat_sup=
    # SIGKILL can remove the supervisor without reaching the Dune process
    # group it owned. Reap that identity-verified group before recording the
    # step, starting another one, or deleting their shared build tree.
    reap_repeat_group "$sdir"
    # A zero-byte read is EOF. Bash 3.2 returns status 1 for BOTH EOF and a
    # `read -t` timeout, so use the Perl already required by this harness to
    # distinguish them: 0 is EOF, 2 is timeout, 1 is data/error. Anything
    # but EOF retains the build context and refuses concurrent reuse.
    perl -e '
      $SIG{ALRM} = sub { exit 2 };
      alarm 2;
      my $n = sysread(STDIN, my $byte, 1);
      exit(defined($n) && $n == 0 ? 0 : 1);
    ' <&8
    descendant_rc=$?
    exec 8>&-
    [ "$descendant_rc" = 0 ] ||
      die "$label left a session-escaped descendant; refusing to reuse $repeat_build"
    rm -f "$descendant_fifo"
    printf '%s\n' "$step_rc" >"$sdir/exit" || die "cannot record $label verdict"
  }
  # A step a bound ended (gh-ocannl-1252): the device probe found the device wedged (69,
  # nothing ran), or a test outlived the per-test cap (142 with its `test-cap` record), and on
  # a wedged device every later step would hang the same way. Its records are copied up to the
  # run, where the digest reads them, as a run's own would be.
  repeat_bound_of() { # <step dir> <status> <where>: 0 (setting repeat_bounded) iff a bound ended it
    if { [ "$2" = 69 ] && grep -q ': NO ANSWER within ' "$1/device-probe" 2>/dev/null; } ||
       { [ "$2" = 142 ] && [ -s "$1/test-cap" ]; }; then
      repeat_bounded=$2 repeat_bounded_where=$3
      for record in device-probe test-cap; do
        [ ! -s "$1/$record" ] || cp "$1/$record" "$run_dir/$record" ||
          die "cannot copy $3's $record record"
      done
      return 0
    fi
    return 1
  }

  # --direct (gh-ocannl-1377): one build, then replays. The build phase is a clean iteration
  # whose dune writes a trace; the plan reads from it which rules are each named test's own
  # action (the rule `fresh` times a test by) and asks dune for them (tools/replay-rules.sh,
  # which refuses what it cannot reproduce: a sandboxed rule, an action form outside its
  # subset, a test the build phase never ran), then snapshots their targets: dune's own run
  # of the same rules, the reference the first replay is compared with.
  if [ "$direct" = 1 ] && [ -z "$repeat_cancelled" ]; then
    bphase=$run_dir/build-phase
    mkdir "$bphase" || die "cannot create $bphase"
    repeat_dune_cmd "$bphase"
    {
      printf '%q clean --build-dir=%q && ' "$DUNE" "$repeat_build"
      printf '%q ' "${repeat_cmd[@]}"
      echo
    } >"$bphase/cmd" || die "cannot record the build phase's command"
    printf 'repeat: build phase -- dune, once, into %s%s\n' "$repeat_build" \
      "$([ "$alone" = 1 ] && printf ' (alone, -j 1)' || :)"
    repeat_iter_cmd "$bphase" build
    repeat_launch "$bphase" "the build phase"
    build_rc=$step_rc
    {
      printf '=== repeat build phase stdout ===\n'
      cat "$bphase/stdout"
      printf '=== repeat build phase stderr ===\n'
      cat "$bphase/stderr"
      printf '=== repeat build phase exit %s ===\n' "$build_rc"
    } >>"$run_dir/log" || die "cannot append the build phase to $run_dir/log"
    printf 'repeat: build phase exit %s; stdout=%s stderr=%s\n' \
      "$build_rc" "$bphase/stdout" "$bphase/stderr"
    # An invocation dune's parser refused ran nothing: there is nothing to replay.
    if [ "$build_rc" = 1 ] && dune_refusal "$bphase/stderr" >/dev/null; then
      repeat_refused=1 first_nonzero=1
    elif repeat_bound_of "$bphase" "$build_rc" "the build phase"; then
      :
    elif [ -z "$repeat_cancelled" ]; then
      pdir=$run_dir/plan
      mkdir "$pdir" || die "cannot create $pdir"
      step_cmd=(env "OCANNL_TOOL_TESTRUN_RD=$pdir" "${BASH:-bash}" "$runner_root/tools/test-run.sh" _direct_plan
        "$run_dir" "$DUNE")
      { printf '%q ' "${step_cmd[@]}"; echo; } >"$pdir/cmd" || die "cannot record the plan's command"
      repeat_launch "$pdir" "the replay plan"
      plan_rc=$step_rc
      # The trace holds the environment dune ran with; only the plan reads it.
      rm -f "$bphase/trace.csexp"
      { cat "$pdir/stdout"; cat "$pdir/stderr"; } | tee -a "$run_dir/log"
      why=$(sed -n 's/^replay-rules: //p' "$pdir/stderr" | tail -n 1)
      case $plan_rc in
        0) ;;
        3 | 5)
          repeat_direct_refused="DIRECT REFUSED -- $why; repeat it without --direct"
          repeat_direct_rc=2 ;;
        4)
          if [ "$build_rc" != 0 ]; then
            repeat_direct_refused="BUILD FAILED -- the build phase exited $build_rc, and ${why#NOT RUN -- } (see $bphase/stderr)"
            repeat_direct_rc=$build_rc
          else
            repeat_direct_refused="$why"
            repeat_direct_rc=2
          fi ;;
        *)
          [ -n "$repeat_cancelled" ] ||
            repeat_direct_refused="ERROR -- the replay could not be planned (exit $plan_rc; see $pdir/stderr)"
          repeat_direct_rc=$plan_rc ;;
      esac
    fi
  fi
  i=1
  while [ "$i" -le "$repeats" ] && [ -z "$repeat_cancelled" ] && [ -z "$repeat_refused" ] &&
        [ -z "$repeat_bounded" ] && [ -z "$repeat_direct_refused" ]; do
    iter=$run_dir/iteration-$i
    mkdir "$iter" || die "cannot create $iter"
    repeat_dune_cmd "$iter"
    {
      if [ "$direct" = 1 ]; then
        printf 'bash %q run --plan %q --out %q; ' "$runner_root/tools/replay-rules.sh" "$run_dir/plan.json" "$iter"
      else
        printf '%q clean --build-dir=%q && ' "$DUNE" "$repeat_build"
      fi
      printf '%q ' "${repeat_cmd[@]}"
      echo
    } >"$iter/cmd" ||
      die "cannot record iteration $i command"
    printf 'repeat: iteration %s/%s -- %s%s\n' "$i" "$repeats" \
      "$([ "$direct" = 1 ] && printf 'replay, then dune --force' || printf dune)" \
      "$([ "$alone" = 1 ] && printf ' (alone, -j 1)' || :)"
    # A stop can land after the loop condition. Refuse a launch already
    # known to be cancelled, then recheck immediately after starting the
    # supervisor to close the unavoidable signal-between-commands window.
    [ -z "$repeat_cancelled" ] || break
    # From the first iteration on: the build phase and the plan are no repetitions.
    [ -z "$load" ] || [ "$i" != 1 ] || repeat_load_start
    if [ "$direct" = 1 ]; then repeat_iter_cmd "$iter" replay; else repeat_iter_cmd "$iter" clean; fi
    repeat_launch "$iter" "iteration $i"
    iter_rc=$step_rc
    if [ "$direct" = 1 ]; then
      # What the iteration's dune ran itself, its program and action per process (the
      # whitelisted fields; the trace itself, which holds the environment, is not kept):
      # the alias actions it re-ran, and no compile -- it rebuilt nothing.
      if [ -f "$iter/trace.csexp" ]; then
        bash "$runner_root/tools/action-durations.sh" --tsv -n 0 "$iter/trace.csexp" 2>/dev/null |
          tee "$iter/rows" | cut -f3,4 >"$iter/dune-processes"
        rm -f "$iter/trace.csexp"
      fi
      # Absent when the iteration ended before it wrote them.
      touch "$iter/rows" "$iter/statuses"
    fi
    if [ "$iter_rc" != 0 ]; then
      repeat_failed_tests "$iter" >"$iter/failed-tests" ||
        printf 'repeat: the failed tests of iteration %s could not be read\n' "$i" | tee -a "$run_dir/log"
    fi
    rm -f "$iter/rows" "$iter/failed-rules"
    [ "$first_nonzero" != 0 ] || [ "$iter_rc" = 0 ] || first_nonzero=$iter_rc
    {
      printf '=== repeat iteration %s/%s stdout ===\n' "$i" "$repeats"
      cat "$iter/stdout"
      printf '=== repeat iteration %s/%s stderr ===\n' "$i" "$repeats"
      cat "$iter/stderr"
      if [ "$direct" = 1 ]; then
        printf '=== repeat iteration %s/%s replayed rules ===\n' "$i" "$repeats"
        cat "$iter/statuses" 2>/dev/null
        cat "$iter/replay-stderr" 2>/dev/null
      fi
      printf '=== repeat iteration %s/%s exit %s ===\n' "$i" "$repeats" "$iter_rc"
    } >>"$run_dir/log" || die "cannot append iteration $i to $run_dir/log"
    printf 'repeat: iteration %s/%s exit %s; %sstdout=%s stderr=%s\n' \
      "$i" "$repeats" "$iter_rc" "$([ "$direct" = 1 ] && printf 'outputs=%s ' "$iter/outputs" || :)" \
      "$iter/stdout" "$iter/stderr"
    completed=$i
    # An invocation dune's parser refused ran nothing, so there is nothing
    # whose stability the remaining iterations could measure: stop after the
    # first, and let the verdict below say so rather than reporting N
    # identical refusals as IDENTICAL. Only the first iteration can decide
    # this -- every iteration runs the same argv (a direct set's build phase
    # decided it already).
    if [ "$direct" = 0 ] && [ "$i" = 1 ] && [ "$iter_rc" = 1 ] && dune_refusal "$iter/stderr" >/dev/null; then
      repeat_refused=1
      break
    fi
    # Nor after a bound ended the iteration (repeat_bound_of).
    repeat_bound_of "$iter" "$iter_rc" "iteration $i" && break
    [ -z "$repeat_cancelled" ] || break
    i=$(( i + 1 ))
  done
  repeat_load_stop
  # The isolated build tree can be very large (a training target pulls most
  # of the library graph). Only the diagnostic streams and their diffs are
  # promised artifacts, so remove this exact generated child before keeping
  # the run directory for seven days.
  [ "$repeat_build" = "$run_dir/build" ] || die "refusing an unexpected repeat build path"
  perl -MFile::Path=remove_tree -e 'remove_tree($ARGV[0])' "$repeat_build" ||
    die "cannot remove repeat build context $repeat_build"
  [ ! -e "$repeat_build" ] || die "repeat build context survived cleanup: $repeat_build"

  mkdir "$run_dir/diffs" || die "cannot create $run_dir/diffs"
  # What the comparison reads: a difference in a red record makes the set DIFFERING, in a
  # diagnostic one alone STDERR-ONLY. A direct iteration's records add the replayed rules'
  # outputs, their statuses and what they printed (tools/replay-rules.sh) to dune's own streams.
  red_records=(stdout exit)
  diag_records=(stderr)
  if [ "$direct" = 1 ]; then
    red_records+=(outputs statuses replay-stdout)
    diag_records+=(replay-stderr)
  fi
  same_record() { # <left> <right>: 0 iff equal (two absent records are equal)
    [ -e "$1" ] || [ -e "$2" ] || return 0
    cmp -s "$1" "$2"
  }
  diff_record() { # <left> <right> <out> <what>
    diff -u -N "$1" "$2" >"$3" || [ $? -eq 1 ] || die "cannot diff $4"
  }
  reference=0 differing=0 stderr_moved=0
  if [ "$completed" -ge 1 ]; then
    perl -e "$repeat_compare_perl" "$run_dir" "$completed" "${#red_records[@]}" \
      "${red_records[@]}" "${diag_records[@]}" >"$run_dir/comparison" ||
      die "cannot compare the iterations of $run_dir"
    read -r reference differing stderr_moved <"$run_dir/comparison"
    # One diff per distinct content of a record, reference to the first iteration that holds it.
    while IFS=$'\t' read -r record first _; do
      [ "$first" = "$reference" ] ||
        diff_record "$run_dir/iteration-$reference/$record" "$run_dir/iteration-$first/$record" \
          "$run_dir/diffs/$reference-$first.$record" "$record for iterations $reference and $first"
    done <"$run_dir/versions"
    awk -F '\t' -v ref="$reference" -v n="$completed" '
      !($1 in versions) { name[++m] = $1 }
      { versions[$1]++; if ($2 != ref) moved[$1] += $3 }
      END {
        for (i = 1; i <= m; i++) if (versions[name[i]] > 1)
          printf "repeat: %s: %d version(s); %d of %d iterations differ from iteration %d\n",
            name[i], versions[name[i]], moved[name[i]], n, ref
      }' "$run_dir/versions" | tee -a "$run_dir/log"
  fi
  # The replay's fidelity witness: dune's own run of the replayed rules (the build phase's
  # snapshot) against the first replay. Replays that agree with each other but not with
  # dune are a replay that does not reproduce the rule's conditions, never a stable test.
  replay_witness=
  if [ "$direct" = 1 ] && [ "$completed" -ge 1 ] && [ -f "$run_dir/build-phase/outputs" ]; then
    if same_record "$run_dir/build-phase/outputs" "$run_dir/iteration-1/outputs"; then
      replay_witness=identical
    else
      replay_witness=differing
      diff_record "$run_dir/build-phase/outputs" "$run_dir/iteration-1/outputs" \
        "$run_dir/diffs/build-1.outputs" "the build phase's outputs and iteration 1's"
    fi
    printf "repeat: dune's own run vs replay 1: %s\n" "$replay_witness" | tee -a "$run_dir/log"
  fi
  [ "$completed" = 0 ] || [ -n "$repeat_refused" ] || repeat_failure_counts | tee -a "$run_dir/log"

  if [ -n "$repeat_cancelled" ]; then
    repeat_result="CANCELLED -- completed $completed of $repeats iterations"
    repeat_reported_cancelled=1
    final_rc=$first_nonzero
    [ "$final_rc" != 0 ] || final_rc=143
  elif [ -n "$repeat_refused" ]; then
    repeat_result="INVOCATION REFUSED -- dune rejected the arguments; nothing ran, so nothing was repeated"
    final_rc=$first_nonzero
  elif [ -n "$repeat_direct_refused" ]; then
    repeat_result=$repeat_direct_refused
    final_rc=$repeat_direct_rc
  # A bound's verdict outranks every comparison, and its code the first red: the set did not
  # finish, and the box needs attention before it is run again.
  elif [ "$repeat_bounded" = 69 ]; then
    repeat_result="DEVICE UNHEALTHY -- $repeat_bounded_where's device probe got no answer, and the set stopped there ($completed of $repeats iterations started)"
    final_rc=69
  elif [ "$repeat_bounded" = 142 ]; then
    repeat_result="TIMEOUT -- in $repeat_bounded_where a test outlived the per-test cap ($(sed -n 's/^command //p' "$run_dir/test-cap")), and the set stopped there ($completed of $repeats iterations started)"
    final_rc=142
  elif [ "$differing" -gt 0 ]; then
    if [ "$direct" = 1 ]; then
      repeat_result="DIFFERING -- stdout, exit status or a replayed rule's output moved: $differing of $completed iterations differ from iteration $reference"
    else
      repeat_result="DIFFERING -- stdout or exit status moved: $differing of $completed iterations differ from iteration $reference"
    fi
    final_rc=$first_nonzero
    [ "$final_rc" != 0 ] || final_rc=1
  elif [ "$replay_witness" = differing ]; then
    repeat_result="REPLAY DIVERGED -- every replay agreed, but not with dune's own run of the same rules ($run_dir/diffs/build-1.outputs): the replay did not reproduce the rules' conditions; repeat it without --direct"
    final_rc=$first_nonzero
    [ "$final_rc" != 0 ] || final_rc=1
  elif [ "$repeat_load_lost" != 0 ]; then
    repeat_result="LOAD LOST -- the iterations agreed, but $repeat_load_lost of the $load load worker(s) ended before they did: this set did not run under the load it states"
    final_rc=$first_nonzero
    [ "$final_rc" != 0 ] || final_rc=1
  elif [ "$stderr_moved" -gt 0 ]; then
    repeat_result="STDERR-ONLY -- stdout and exit status were stable; stderr moved: $stderr_moved of $completed iterations differ from iteration $reference"
    final_rc=$first_nonzero
  else
    repeat_result="IDENTICAL -- stdout, stderr and exit status matched across all $completed iterations"
    [ "$direct" = 0 ] || repeat_result="IDENTICAL -- the replayed outputs, stdout, stderr and exit status matched across all $completed iterations, and dune's own run"
    final_rc=$first_nonzero
  fi
  printf 'repeat result: %s\n' "$repeat_result" | tee -a "$run_dir/log"
  if [ -n "$repeat_refused" ]; then
    refused_stderr=$run_dir/iteration-1/stderr
    [ "$direct" = 0 ] || refused_stderr=$run_dir/build-phase/stderr
    { echo "dune said:"
      dune_refusal "$refused_stderr" | sed 's/^/  /'
      echo "fix the command line and run again -- no test was built or judged" \
           "(dune's own status was $final_rc; this script exits 2, its usage code)"
    } | tee -a "$run_dir/log"
  fi
  printf 'repeat artifacts: %s (the distinct contents of each record in %s/versions, their diffs under %s/diffs)\n' "$run_dir" "$run_dir" "$run_dir" |
    tee -a "$run_dir/log"
  # repeat_exit keeps cancellation deferred through cleanup/comparison and
  # publishes the atomic verdict while signals are ignored.
  exit "$final_rc"
}
