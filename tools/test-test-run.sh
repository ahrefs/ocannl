#!/usr/bin/env bash
# Run the harness of tools/test-run.sh, which is several members
# (gh-ocannl-2002): each tools/test-test-run-NAME.sh that
# tools/test-harnesses.sh lists, serially by default.
#
#   tools/test-test-run.sh                 # every member
#   tools/test-test-run.sh --only '^81:'   # the members holding a leg whose name matches
#   tools/test-test-run.sh --only '#lifecycle'   # one named group of legs, wherever its legs sit
#   tools/test-test-run.sh --subject FILE --only '^99:'   # test FILE alone (working-tree siblings)
#   tools/test-test-run.sh --subject-rev REV --only '^99:'   # test test-run.sh and its siblings from REV
#   tools/test-test-run.sh --jobs 4       # up to four members at once
#   tools/test-test-run.sh --members       # list the members, and run nothing
#   tools/test-test-run.sh --list-legs     # every member's legs
#
# Pass the member options through, using --only to select members and
# resolving --subject-rev once to a commit for all members. A leg's number
# names it across the members,
# so a selector needs no member: with --only, a member is run when
# `--list-legs` shows it a leg the selector matches, by the matcher the gates
# use. A selector matching no leg of any member is refused (exit 2) as nothing
# tested, as one member refuses it.
#
# The members are read from tools/test-harnesses.sh --list, CI's one list of
# harnesses, never restated here: a member that list gains is run. The runner
# reads tools/FAMILY-NAME.sh paths from --list and lines prefixed with 'LEG  ' from
# each member's --list-legs. --jobs N takes a positive decimal integer as a
# separate word. Above one it merges each member's stderr into stdout and
# prints whole blocks in manifest order, with no terminal input. This runner
# takes no fleet slot.
#
# Parallel captures and any control counts are new regular files in a private
# temporary directory. The affected wrapper collects those counts in its own
# freshly created regular file. Those are the runner's only file destinations.
# On HUP, INT or TERM the runner sends TERM to the active member groups, gives
# them up to ten seconds to exit, then sends KILL to any remaining group and
# waits for its member processes before replay. Members that start separate
# process groups own those groups' cleanup.
#
# A command of another harness split the same way sources this file: the
# members run are the tools/NAME-*.sh of that list, NAME this command's own
# name ($0) without its .sh (tools/test-affected-tests.sh, gh-ocannl-2994).
#
# Exit: 0 every member run passed; 1 one failed; 2 a usage error, a member
# that refused its arguments or could not list its legs, a member list that
# could not be read whole, or no member to run. HUP, INT and TERM in a member
# stop the run and keep their status (129, 130, 143).
set -u
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
family=${0##*/} family=${family%.sh}
only= only_set=0 list_members=0 subject_rev= revision_set=0
argc=$# args=() jobs=1
while [ $# -gt 0 ]; do
  case $1 in
    --members) list_members=1 ;;
    --jobs)
      jobs=${2-}
      case $jobs in
        ''|*[!0-9]*) jobs= ;;
        *) jobs=${jobs#"${jobs%%[!0]*}"} ;;
      esac
      [ -n "$jobs" ] ||
        { echo "${0##*/}: --jobs needs a positive integer" >&2; exit 2; }
      shift ;;
    --jobs=*)
      echo "${0##*/}: use --jobs N with a separate integer argument" >&2
      exit 2 ;;
    --subject-rev|--subject-rev=*)
      case $1 in
        *=*) subject_rev=${1#--subject-rev=} ;;
        *) subject_rev=${2-}; [ $# -lt 2 ] || shift ;;
      esac
      [ -n "$subject_rev" ] ||
        { echo "${0##*/}: --subject-rev needs a revision" >&2; exit 2; }
      revision_set=1 ;;
    --subject)
      args+=("$1")
      [ $# -lt 2 ] || { args+=("$2"); shift; } ;;
    --only=*) only=${1#--only=} only_set=1; args+=("$1") ;;
    --only)
      [ $# -ge 2 ] || { echo "${0##*/}: --only needs a regular expression" >&2; exit 2; }
      only=$2 only_set=1
      args+=("$1" "$2")
      shift ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) args+=("$1") ;;
  esac
  shift
done
# A list cut short would pass for a shorter family.
manifest=$("${BASH:-bash}" "$here/test-harnesses.sh" --list) || {
  rc=$?
  echo "${0##*/}: $here/test-harnesses.sh --list exited $rc: nothing was run" >&2
  case $rc in 129|130|143) exit "$rc" ;; *) exit 2 ;; esac
}
members=()
while IFS= read -r member; do
  case $member in tools/"$family"-*.sh) members+=("${member#tools/}") ;; esac
done <<<"$manifest"
[ ${#members[@]} -gt 0 ] ||
  { echo "${0##*/}: $here/test-harnesses.sh --list names no tools/$family-NAME.sh" >&2; exit 2; }
if [ "$list_members" = 1 ]; then
  [ "$argc" = 1 ] || { echo "${0##*/}: --members takes no other argument" >&2; exit 2; }
  printf 'tools/%s\n' "${members[@]}"
  exit 0
fi
if [ "$only_set" = 1 ]; then
  # A member refuses an empty or malformed selector itself; so does this.
  rc=0
  [ -n "$only" ] && { [[ '' =~ $only ]] || rc=$?; [ "$rc" != 2 ]; } ||
    { echo "${0##*/}: --only '$only' is not a non-empty extended regular expression" >&2; exit 2; }
  holding=()
  for member in "${members[@]}"; do
    # The census comes from the harness. The selected runner is used when the
    # leg runs. A member that cannot list its legs may hold the selected one.
    legs=$(unset OCANNL_TOOL_HARNESS_SUBJECT; "${BASH:-bash}" "$here/$member" --list-legs) || {
      rc=$?
      # The member's own report is on the stdout captured here.
      grep -v -e '^LEG  ' -e '^PASS  ' <<<"$legs" >&2
      echo "${0##*/}: tools/$member --list-legs exited $rc: nothing was run" >&2
      case $rc in 129|130|143) exit "$rc" ;; *) exit 2 ;; esac
    }
    while IFS= read -r leg; do
      case $leg in 'LEG  '*) ;; *) continue ;; esac
      [[ ${leg#LEG  } =~ $only ]] || continue
      holding+=("$member")
      break
    done <<<"$legs"
  done
  [ ${#holding[@]} -gt 0 ] ||
    { echo "${0##*/}: --only '$only' selected no leg of any member (${members[*]}): nothing was tested" >&2; exit 2; }
  members=("${holding[@]}")
fi
if [ "$revision_set" = 1 ]; then
  # shellcheck source=../scripts/harness-support.sh
  . "$here/../scripts/harness-support.sh"
  subject_commit=$(harness_resolve_subject_commit "$here" "$subject_rev") || exit 2
  args+=("--subject-rev=$subject_commit")
fi
failed=0 refused=0
member_result() {
  printf 'MEMBER tools/%s exit: %s\n' "$1" "$2"
  case $2 in
    0|129|130|143) ;;
    2) refused=$((refused + 1)) ;;
    *) failed=$((failed + 1)) ;;
  esac
}
if [ "$jobs" = 1 ]; then
  for member in "${members[@]}"; do
    printf '\nMEMBER tools/%s\n' "$member"
    rc=0
    "${BASH:-bash}" "$here/$member" ${args[@]+"${args[@]}"} || rc=$?
    member_result "$member" "$rc"
    case $rc in
      129|130|143)
        printf '%s: interrupted (exit %s)\n' "${0##*/}" "$rc" >&2
        exit "$rc" ;;
    esac
  done
else
  # Cap before evaluating the number in Bash's fixed-width arithmetic.
  total=${#members[@]}
  if [ "${#jobs}" -gt "${#total}" ] || ((jobs > total)); then jobs=$total; fi

  interrupted=0
  # Keep traps cooperative so an interrupt between launch and recording $!
  # cannot leave an untracked group behind.
  trap '[ "$interrupted" != 0 ] || interrupted=129' HUP
  trap '[ "$interrupted" != 0 ] || interrupted=130' INT
  trap '[ "$interrupted" != 0 ] || interrupted=143' TERM
  trap 'exit 141' PIPE
  parallel_cleanup() {
    local rc=$1
    rm -f -- "$outputs"/*.out "$outputs"/*.controls
    rmdir -- "$outputs"
    if declare -F family_finish >/dev/null; then family_finish "$rc"; fi
    exit "$rc"
  }
  outputs=$(mktemp -d "${TMPDIR:-/tmp}/test-members.XXXXXX") || exit "$((interrupted == 0 ? 2 : interrupted))"
  # Replay can end on SIGPIPE before it reaches the last member.
  trap 'parallel_cleanup "$?"' EXIT
  collect_controls=0
  if declare -F family_collect_controls >/dev/null; then collect_controls=1; fi
  started=0 running=0 pids=() ended=()
  while [ "$interrupted" = 0 ] && { [ "$started" -lt "$total" ] || [ "$running" -gt 0 ]; }; do
    # Bash 3.2 has no wait -n. Reap finished jobs before each launch,
    # so an interrupt takes effect even when an earlier member still runs.
    for ((i = 0; i < started; i++)); do
      [ -z "${ended[i]-}" ] && ! kill -0 "${pids[i]}" 2>/dev/null || continue
      rc=0
      wait "${pids[i]}" 2>/dev/null || rc=$?
      ended[i]=$rc
      running=$((running - 1))
      case $rc in
        129|130|143) [ "$interrupted" != 0 ] || interrupted=$rc; break ;;
      esac
    done
    [ "$interrupted" = 0 ] || break
    if [ "$started" -lt "$total" ] && [ "$running" -lt "$jobs" ]; then
      # Job control gives each member and its ordinary children a group.
      set -m
      (
        if [ "$collect_controls" = 1 ]; then
          export OCANNL_TOOL_AFFECTED_CONTROLS=$outputs/$started.controls
        fi
        exec "${BASH:-bash}" "$here/${members[started]}" ${args[@]+"${args[@]}"}
      ) >"$outputs/$started.out" 2>&1 </dev/null &
      pids[started]=$!
      set +m
      started=$((started + 1))
      running=$((running + 1))
    elif [ "$running" -gt 0 ]; then
      sleep 0.1
    fi
  done

  if [ "$interrupted" != 0 ]; then
    trap '' HUP INT TERM
    stopping=()
    for ((i = 0; i < started; i++)); do
      case ${ended[i]-} in
        ''|129|130|143)
          pid=${pids[i]}
          if kill -TERM -- "-$pid" 2>/dev/null; then stopping+=("$pid"); fi ;;
      esac
    done
    if [ -n "${stopping[0]-}" ]; then
      # Match the fleet grace that test-run.sh budgets for its supervisor
      # to reap Dune and release the worktree lock.
      for ((poll = 0; poll < 100; poll++)); do
        live=()
        for pid in "${stopping[@]}"; do
          if kill -0 -- "-$pid" 2>/dev/null; then live+=("$pid"); fi
        done
        [ -n "${live[0]-}" ] || break
        stopping=("${live[@]}")
        sleep 0.1
      done
      for pid in ${live[@]+"${live[@]}"}; do kill -KILL -- "-$pid" 2>/dev/null || :; done
    fi
    for ((i = 0; i < started; i++)); do
      [ -z "${ended[i]-}" ] || continue
      rc=0
      wait "${pids[i]}" 2>/dev/null || rc=$?
      ended[i]=$rc
    done
  fi

  for ((i = 0; i < started; i++)); do
    member=${members[i]}
    printf '\nMEMBER tools/%s\n' "$member"
    rc=${ended[i]}
    cat "$outputs/$i.out" || { [ "$rc" != 0 ] || rc=1; }
    if [ -f "$outputs/$i.controls" ]; then
      family_collect_controls "$outputs/$i.controls" || { [ "$rc" != 0 ] || rc=1; }
    fi
    member_result "$member" "$rc"
  done
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM
  if [ "$interrupted" != 0 ]; then
    printf '%s: interrupted (exit %s)\n' "${0##*/}" "$interrupted" >&2
    exit "$interrupted"
  fi
fi
printf '\n%s: %s member(s) run, %s failed, %s refused\n' "${0##*/}" "${#members[@]}" "$failed" "$refused"
[ "$refused" = 0 ] || exit 2
exit $((failed > 0 ? 1 : 0))
