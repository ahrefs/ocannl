#!/usr/bin/env bash
# `tools/test-run.sh prepush` (gh-ocannl-1829, extracted under gh-ocannl-2992):
# rewrite `prepush` into a `run` or `start` over `affected`'s default list
# without its slow- and train- members. For launch, the merge-build limit
# reader accepts exactly one column-zero TESTS_MAX=<positive decimal integer>
# line in tools/merge-build-check.sh, and one of TESTS_CPU_MAX, which it holds
# `tools/ci-shard.sh cost` of the list to. It reads each assignment as text, without
# evaluating shell expressions or reading merge-plan output. --list skips it.
# The full-suite advice uses only the collected train- aliases in the full
# list, including in first-tier mode. Refusals print it before any launch.
# `--list --or-first-tier` is one ask for a caller that wants the default list, or the first tier
# where that list is a complete CROSS-CUTTING one: it then answers as `--referenced-only --list`.
# Every other verdict is `--list`'s.
# Both first-tier forms ask `affected` once (gh-ocannl-3300): its stdout is the default list, its
# `--targets-out` file the first tier, its trailer the one's verdict and its `first-tier verdict=`
# line the other's. An answer without the file or either verdict is refused. An answer from the
# first tier states that tier's verdict on one stderr line of its own, `test-run: prepush:
# first-tier verdict=ok|cross-cutting`, written only after both lists and the harness commands were
# read. A caller needs it beside affected's trailer: a refusal (exit 2) without it is not the wide
# tier's.
# Sourced by tools/test-run.sh from the
# repository root, after the helpers it calls (die, opt_value, opt_flag,
# refuse_slot_option, reject_misplaced_options, explicit_build_root,
# prepush_scan_members); never executed.
#
# Globals read: runner_root, TMPDIR, opt_value, opt_shift.
# Globals written: sub, pp_usage, pp_scope, pp_scans, relay_pinned, pp_argv,
# OCANNL_TOOL_QUERY_WAIT and prepush-local state (pp_base, pp_dir, ...), plus the shell
# EXIT trap `pp_close`.

prepush_rewrite() {
  pp_usage='prepush --since BASE|OLD..NEW [--referenced-only] [--list | --list --or-first-tier | [--start] [--cap N] [--test-cap N] [--expect-backend B]... [build [DUNE OPTIONS...]]]'
  pp_base= pp_print=0 pp_mode=run pp_run_opts=() pp_tier=0 pp_or_tier=0
  while [ $# -gt 0 ]; do
    case $1 in
      --since | --since=*) opt_value "a base revision" "$@"; pp_base=$opt_value; shift "$opt_shift" ;;
      --referenced-only | --referenced-only=*) opt_flag "$1"; pp_tier=1; shift ;;
      --or-first-tier | --or-first-tier=*) opt_flag "$1"; pp_or_tier=1; shift ;;
      --list | --list=*) opt_flag "$1"; pp_print=1; shift ;;
      --start | --start=*) opt_flag "$1"; pp_mode=start; shift ;;
      --cap | --cap=* | --test-cap | --test-cap=* | --expect-backend | --expect-backend=*)
        opt_value "a value" "$@"
        pp_run_opts+=("${1%%=*}" "$opt_value")
        shift "$opt_shift" ;;
      --targets-file | --targets-file=*)
        die "prepush: the list is affected's, not a file's: write any further alias after build, tools/test-run.sh $pp_usage" ;;
      --cpu | --cpu=* | --gpu | --gpu=*) refuse_slot_option "$1" ;;
      -*) die "prepush: unknown option $1
  usage: tools/test-run.sh $pp_usage" ;;
      *) break ;;
    esac
  done
  [ -n "$pp_base" ] || die "prepush: --since BASE is required (the base branch, e.g. the staging remote's master)
  usage: tools/test-run.sh $pp_usage"
  # What affected is asked. A base branch is its `--since BASE`: the change
  # from where HEAD left BASE. A range OLD..NEW is its own positional form:
  # the change between two revisions, whatever HEAD and the tree are, for a
  # caller whose change no branch names (tools/merge-build-check.sh: the head
  # side of a merge, asked the same way of the merged tree and of the base's).
  case $pp_base in
    *..*) pp_since=("$pp_base") pp_asked="affected $pp_base" ;;
    *) pp_since=(--since "$pp_base") pp_asked="affected --since $pp_base" ;;
  esac
  if [ "$pp_print" = 1 ] && { [ $# -gt 0 ] || [ ${#pp_run_opts[@]} -gt 0 ] || [ "$pp_mode" = start ]; }; then
    die "prepush: --list prints the list and runs nothing, so it takes no run option or dune argument
  usage: tools/test-run.sh $pp_usage"
  fi
  [ "$pp_or_tier" = 0 ] || [ "$pp_print" = 1 ] ||
    die "prepush: --or-first-tier belongs to --list: a launch names its first tier with --referenced-only
  usage: tools/test-run.sh $pp_usage"
  [ $# -eq 0 ] || [ "$1" = build ] ||
    die "prepush: the list is aliases, which only dune's build takes: tools/test-run.sh $pp_usage, not $1"
  reject_misplaced_options "$@"
  pp_dir=$(mktemp -d "${TMPDIR:-/tmp}/test-run-prepush.XXXXXX") || die "cannot create a scratch directory"
  # The closing lines (gh-ocannl-1929): the harness commands the change
  # reaches, then the one command that runs them all, named last -- after the
  # run's verdict, a refusal or --list's list -- so the tail of a pre-push log
  # carries them. Nothing is printed when the change reaches none.
  pp_harness=()
  pp_close() {
    if [ -n "$pp_scope" ]; then
      echo "test-run: prepush: FIRST TIER ONLY (--referenced-only): any batch verdict covers only this tier; the full reach belongs to a full-suite run on a CPU-only box before the merge. Also run the tests exercising the change and its slow- aliases, named in the PR body." >&2
    fi
    if [ ${#pp_harness[@]} -gt 0 ]; then
      {
        printf 'test-run: prepush: %d harness command(s) this change reaches, named here and NOT run (they are no dune aliases, so no part of prepush'\''s list):\n' \
          "${#pp_harness[@]}"
        printf 'test-run: prepush: harness: %s\n' "${pp_harness[@]}"
        case $pp_base in
          *..*) printf 'test-run: prepush: run them before pushing: each line above is a command; tools/test-harnesses.sh --affected runs a base'"'"'s or named paths'"'"', not a range'"'"'s\n' ;;
          *) printf 'test-run: prepush: run them before pushing, as one command that takes its own --cpu slot: tools/test-harnesses.sh --affected --since %s\n' \
               "$pp_base" ;;
        esac
      } >&2
    fi
    rm -rf "$pp_dir"
  }
  # The signals run and repeat relay are pinned at their default before this
  # EXIT trap (gh-ocannl-2332): `trap ''` records the default as each one's
  # original disposition, and the reset leaves it untrapped. Trapped first
  # after the EXIT trap, their original would be Bash's deferring handler, and
  # every subshell of the run would take the signal late -- one TERMed in its
  # first instructions running pp_close, and removing pp_dir, inside itself.
  trap '' INT TERM HUP
  trap - INT TERM HUP
  relay_pinned=1
  trap pp_close EXIT
  pp_ask=(--for-prepush)
  if [ "$pp_tier" = 1 ] || [ "$pp_or_tier" = 1 ]; then pp_ask+=(--targets-out "$pp_dir/first-tier"); fi
  pp_query() {
    pp_rc=0
    bash "$runner_root/tools/test-run.sh" affected "${pp_ask[@]}" "${pp_since[@]}" >"$pp_dir/affected" 2>"$pp_dir/affected.err" ||
      pp_rc=$?
    # A caller reads the trailer off this stderr (tools/merge-build-check.sh).
    cat "$pp_dir/affected.err" >&2 || die "prepush: could not pass on what $pp_asked printed; nothing run"
    case $pp_rc in
      0 | 3) ;;
      *) die "prepush: $pp_asked exited $pp_rc (above); nothing run" ;;
    esac
    # The verdict is affected's trailer (gh-ocannl-1921; tools/affected-tests.sh
    # states it), never its prose: the one `affected: verdict=` line, which is
    # the last line of its stderr, and which agrees with its exit status. A
    # stderr without one, with two, or naming a verdict not known here is no
    # verdict to run on.
    pp_verdict=$(sed -n 's/^affected: verdict=//p' "$pp_dir/affected.err")
    [ "$(tail -n 1 "$pp_dir/affected.err")" = "affected: verdict=$pp_verdict" ] ||
      die "prepush: $pp_asked printed no verdict trailer (one 'affected: verdict=...' line, the last of its stderr, above); nothing run"
    pp_cross=0 pp_incomplete=0
    case $pp_verdict in
      ok) ;;
      cross-cutting) pp_cross=1 ;;
      incomplete) pp_incomplete=1 ;;
      cross-cutting,incomplete) pp_cross=1 pp_incomplete=1 ;;
      *) die "prepush: $pp_asked printed a verdict this runner does not know: '$pp_verdict' (ok, cross-cutting, incomplete or cross-cutting,incomplete); nothing run" ;;
    esac
    [ "$pp_rc" = $((pp_incomplete * 3)) ] ||
      die "prepush: $pp_asked exited $pp_rc with the verdict '$pp_verdict' (incomplete is exit 3, and only it); nothing run"
    # Only this first look at the tree may wait for another query: past it, a
    # wait lets an edit land between the list and the run that stands for it.
    export OCANNL_TOOL_QUERY_WAIT=0
  }
  pp_query
  # The harness legs the change reaches (gh-ocannl-1929) are asked of
  # `affected --harnesses`, whose stdout is those commands and nothing else
  # (no dune, no worktree lock), never read out of the stderr above. They are
  # named as this command ends (pp_close), whatever it then does: a refusal
  # below names them too, since they are the caller's to run either way.
  pp_hrc=0
  bash "$runner_root/tools/test-run.sh" affected --harnesses "${pp_since[@]}" >"$pp_dir/harnesses" 2>"$pp_dir/harnesses.err" ||
    pp_hrc=$?
  if [ "$pp_hrc" != 0 ]; then
    cat "$pp_dir/harnesses.err" >&2
    die "prepush: $pp_asked --harnesses exited $pp_hrc (above), so the harness commands this change reaches are not known; nothing run"
  fi
  while IFS= read -r pp_line || [ -n "$pp_line" ]; do
    [ -z "$pp_line" ] || pp_harness+=("$pp_line")
  done <"$pp_dir/harnesses"
  pp_collect() { # FILE: a list affected wrote, one alias a line
    # The allowlist: one `@` operand per line, its last component a per-test
    # alias of one of the three families; any other line stops it.
    pp_keep=() pp_slow=() pp_train=() pp_all=0
    while IFS= read -r pp_line || [ -n "$pp_line" ]; do
      pp_name=${pp_line##*/} pp_name=${pp_name#@} pp_name=${pp_name#@}
      case $pp_line in
        *[[:space:]]* | '' | [!@]*) pp_name= ;;
      esac
      case $pp_name in
        runtest-?*) pp_keep+=("$pp_line") ;;
        slow-?*) pp_slow+=("$pp_line") ;;
        train-?*) pp_train+=("$pp_line") ;;
        *) die "prepush: affected printed a line that is no per-test alias of runtest, slow or train: '$pp_line'; nothing run" ;;
      esac
      pp_all=$((pp_all + 1))
    done <"$1"
  }
  if [ "$pp_or_tier" = 1 ] && [ "$pp_verdict" = cross-cutting ]; then pp_tier=1; fi
  if [ "$pp_tier" = 1 ]; then
    [ "$pp_verdict" = cross-cutting ] ||
      die "prepush: --referenced-only requires a complete CROSS-CUTTING default list; not cross-cutting: the pre-push run is plain prepush --since $pp_base; nothing run"
    pp_scope="FIRST TIER ONLY (--referenced-only; full reach belongs to a full-suite run on a CPU-only box)"
    # Whole lines, so that a second one with no value still makes the answer unknown.
    pp_first_verdict=$(sed -n '/^affected: first-tier verdict=/p' "$pp_dir/affected.err")
    pp_first_verdict=${pp_first_verdict#affected: first-tier verdict=}
    case $pp_first_verdict in
      ok) pp_cross=0 ;;
      cross-cutting) ;;
      *) die "prepush: $pp_asked printed no first-tier verdict (one 'affected: first-tier verdict=ok' or '=cross-cutting' line, above): '$pp_first_verdict'; nothing run" ;;
    esac
    { [ -f "$pp_dir/first-tier" ] && sed '/^#/d' "$pp_dir/first-tier" >"$pp_dir/first-list"; } ||
      die "prepush: $pp_asked wrote no first tier this runner can read; nothing run"
    pp_collect "$pp_dir/affected"
    pp_full_slow=(${pp_slow[@]+"${pp_slow[@]}"})
    pp_full_train=(${pp_train[@]+"${pp_train[@]}"})
    pp_full_all=$pp_all
    pp_collect "$pp_dir/first-list"
    # CI runs no slow alias, including those ranked link-only in the full list.
    pp_slow=(${pp_full_slow[@]+"${pp_full_slow[@]}"})
    pp_train=(${pp_full_train[@]+"${pp_full_train[@]}"})
    pp_all=$pp_full_all
    echo "test-run: prepush: first-tier verdict=$pp_first_verdict" >&2
  else
    pp_collect "$pp_dir/affected"
  fi
  {
    printf 'test-run: prepush: %d of the %d alias(es) %s lists; left off: %d train- (the nightly CI run'\''s: run those the change exercises) and %d slow-' \
      "${#pp_keep[@]}" "$pp_all" "$pp_asked" "${#pp_train[@]}" "${#pp_slow[@]}"
    if [ ${#pp_slow[@]} -gt 0 ]; then
      printf ' (no CI job runs @slow: run those the change exercises, named in the PR body):\n'
      printf 'test-run: prepush: slow: %s\n' "${pp_slow[@]}"
    else
      printf '\n'
    fi
    [ ${#pp_train[@]} -eq 0 ] || printf 'test-run: prepush: train: %s\n' "${pp_train[@]}"
  } >&2
  # Use a command that tools/owed-run.sh can record for the full reach.
  local pp_owed_targets=runtest pp_owed
  if [ ${#pp_train[@]} -gt 0 ]; then pp_owed_targets='build @runtest @train'; fi
  pp_owed="\`env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc $pp_owed_targets -j 4\`, then \`tools/owed-run.sh record <its run directory>\`"
  if [ "$pp_cross" = 1 ] && [ "$pp_tier" = 1 ]; then
    # Counts explain the refusal; only the validated verdict above decides it.
    pp_counts=$(sed -n 's/^affected: CROSS-CUTTING: \([0-9][0-9]*\) of the \([0-9][0-9]*\) per-test aliases rank first.*/\1 of \2 aliases/p' "$pp_dir/affected.err")
    die "prepush: the first tier is itself cross-cutting (${pp_counts:-counts above}); no local tier run applies: run the tests that exercise the change and the applicable full-list slow- aliases, plus a full-suite run on a CPU-only box before the merge ($pp_owed), all named in the PR body; then dune build @check (AGENTS.md, gh-ocannl-2160); nothing run"
  fi
  [ "$pp_cross" = 0 ] ||
    die "prepush: this change is CROSS-CUTTING (above), so the pre-push run is not this list: a full-suite run on a CPU-only box before the merge ($pp_owed) owns it but its slow- aliases; run those and the tests that exercise the change, named in the PR body with that run, then dune build @check (AGENTS.md, gh-ocannl-1765); nothing run"
  if [ "$pp_print" = 1 ]; then
    [ ${#pp_keep[@]} -eq 0 ] || printf '%s\n' "${pp_keep[@]}"
    [ "$pp_incomplete" = 0 ] ||
      echo "test-run: prepush: the list is INCOMPLETE (UNMAPPED above): extend it with what those paths reach (the OFF-BUILD aliases, on a box that builds them)" >&2
    exit "$pp_rc"
  fi
  if [ "$pp_incomplete" = 1 ]; then
    echo "test-run: prepush: the list is INCOMPLETE (UNMAPPED above): a changed path reaches what this build cannot place, so this is not the pre-push list; nothing run. prepush --since $pp_base --list prints what was found, to extend (the OFF-BUILD aliases, on a box that builds them) and run as run --targets-file F" >&2
    exit 3
  fi
  local pp_merge_build=tools/merge-build-check.sh pp_name pp_limit pp_max pp_cpu_max pp_cost pp_over=
  for pp_name in TESTS_MAX TESTS_CPU_MAX; do
    if ! [ -f "$pp_merge_build" ] ||
       ! pp_limit=$(sed -n "/^$pp_name=/p" "$pp_merge_build") ||
       ! [[ $pp_limit =~ ^$pp_name=[1-9][0-9]*$ ]] ||
       ! [ "${pp_limit#"$pp_name="}" -gt 0 ] 2>/dev/null; then
      die "prepush: cannot read a single positive decimal $pp_name from $pp_merge_build; nothing run"
    fi
    case $pp_name in
      TESTS_MAX) pp_max=${pp_limit#"$pp_name="} ;;
      TESTS_CPU_MAX) pp_cpu_max=${pp_limit#"$pp_name="} ;;
    esac
  done
  if [ "${#pp_keep[@]}" -gt "$pp_max" ]; then
    pp_over="${#pp_keep[@]} kept aliases exceed the merge build's limit of $pp_max"
  elif [ ${#pp_keep[@]} -gt 0 ]; then
    printf '%s\n' "${pp_keep[@]}" >"$pp_dir/list" || die "cannot write the list in $pp_dir"
    # Its stderr is left on ours: it says why no cost was read (gh-ocannl-3274).
    if ! pp_cost=$("${BASH:-bash}" tools/ci-shard.sh cost "$pp_dir/list" </dev/null) ||
       ! [[ $pp_cost =~ ^[0-9]+$ ]]; then
      die "prepush: tools/ci-shard.sh did not read the list's recorded cost; nothing run"
    fi
    [ "$pp_cost" -le "$pp_cpu_max" ] ||
      pp_over="${#pp_keep[@]} kept aliases cost $pp_cost recorded CPU seconds, over the merge build's limit of $pp_cpu_max"
  fi
  if [ -n "$pp_over" ]; then
    die "prepush: $pp_over. The merge owes a recorded full-suite run on the head, on a CPU-only box ($pp_owed). Run the tests that exercise the change, the applicable slow- aliases and dune build @check before pushing. Nothing run"
  fi
  if [ ${#pp_keep[@]} -eq 0 ]; then
    [ "$pp_mode" != start ] ||
      die "prepush: nothing started: no runtest- alias; no run to wait for (wait last would answer an earlier run)"
    echo "test-run: prepush: no runtest- alias to run; nothing run" >&2
    exit 0
  fi
  # The aggregate owns membership. Resolve its relative alias deps in the
  # same directory as Dune does, then intersect with affected's kept operands
  # and exact alias words before Dune's own `--`.
  if [ -r test/operations/dune ] && ! explicit_build_root "$@"; then
    pp_scans=$(prepush_scan_members "${pp_keep[@]}" "$@") || pp_scans=
  fi
  sub=$pp_mode
  pp_argv=(${pp_run_opts[@]+"${pp_run_opts[@]}"} --targets-file "$pp_dir/list" "$@")
}
