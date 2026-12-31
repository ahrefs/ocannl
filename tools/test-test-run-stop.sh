#!/usr/bin/env bash
# Refusal checks match literal reasons for the named fixture cases; they do not
# parse complete usage output or classify arbitrary diagnostics.
# Tests for tools/test-run.sh: the shared `group_alive` predicate its callers ask "is anything in this
# process group still running?", the sentences `stop` prints about a surviving
# process group (gh-ocannl-742), and the read-only queries.
#
#   tools/test-test-run-stop.sh          # run every leg of this member
#   tools/test-test-run-stop.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-stop.sh --only '^39:'   # only the legs whose names match
#   tools/test-test-run-stop.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-stop.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Groups: #group-alive (1, 2-3, 4, 5), #stop (6-7, 8, 67, 101), #queries (39), #hermetic (70).
#
# Legs:
#   1. extraction -- the functions came out of the shipping script.
#  1b. each Perl program the script embeds (every NAME_perl='...' in it and in
#      the files it sources) holds no single quote and compiles under
#      `perl -c`, and every `$NAME_perl` expanded in the script or any listed
#      sibling is checked; a lone quote, a quoted word, an open brace and an
#      undefined `$missing_perl` planted in a sibling each fail it
#      (gh-ocannl-1945, gh-ocannl-3017).
#   2. a genuinely live group reads ALIVE (the other side of leg 4: without
#      this, a group_alive that answered "dead" always would pass leg 4).
#   3. a group with no members at all reads DEAD, and so does the bare signal.
#   4. a group holding nothing but a ZOMBIE reads dead, where the bare
#      `kill -0 -- -PGID` this replaced reads it as alive. That misreading is
#      what made `stop` able to announce an orphaned group holding only corpses.
#   5. a pgid that is not a positive decimal integer is refused -- 0 and
#      negatives are kill specials (caller's own group, broadcast).
#   6. `stop` on a group whose leader IGNORES TERM says so and escalates --
#      and the escalation kills the whole group. Every fixture group holds two
#      processes, or a leader-only kill would pass for a group kill.
#   7. `stop` on a group whose leader exits on TERM says the TERM went out and
#      asks for a re-run, rather than claiming the group ignored it.
#   8. a run directory without a `runs` record is refused by `paths`,
#      `lock-status`, `status` and `stop` (exit 2) without reading or
#      disturbing an in-tree `.test-run.lock`. Hold a scans launch in a
#      separate subject worktree through those queries. Its own status must
#      see the ready wrapper as queued (3) before the fixture can pass.
#      Release by refusal and wait for the wrapper and its guardian.
#  39. read-only paths and lock-status: absent state, invalid input, physical
#      paths, recorded paths, held/released and uninspectable locks.
# 101. one rendering of a start token (gh-ocannl-1944): ps_token, the launch
#      chain's bulk join and census_token, read from the script under test,
#      render one string for this shell and each ancestor; a ps_token or a
#      bulk join that renders differently is told apart (the negative
#      controls); and the script holds no renderer beside them.
#  67 sits after leg 8: a lock whose acquirer exited, held through the
#      description it shared, is found by `stop`'s census and reaped, though
#      /proc/locks names only the dead acquirer, or nobody (gh-ocannl-1107).
#  67b. its negative control: the census going by that name leaves the holder
#      running. Not applicable where /proc holds neither lock table (macOS):
#      the census reads lsof's openers there, and no name (gh-ocannl-1930).
#  67c. that probe's own control: only a /proc observed without both tables
#      makes 67b not applicable.

. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

# The decision behind this issue is one definition, not two copies tested in
# parallel. Count definitions across the shared helper and both production
# callers so either copy coming back fails the harness that CI runs.
leg_1() {
group_definition_count() { awk '/^group_alive\(\)/ { n++ } END { print n + 0 }' "$@"; }
one_group_definition() { [ "$(group_definition_count "$@")" = 1 ]; }
if one_group_definition "$GROUP_SRC" "$SRC" "$HOOK_SRC"; then
  report 0 "group_alive has one shared production definition"
else
  report 1 "group_alive has one shared production definition" \
    "found $(group_definition_count "$GROUP_SRC" "$SRC" "$HOOK_SRC") definitions across $GROUP_SRC, $SRC and $HOOK_SRC"
fi
# Synthetic duplicate: the clean production tree alone cannot distinguish a
# working uniqueness check from one that always answers yes.
cp "$GROUP_SRC" "$TMP/duplicate-process-group.sh"
if one_group_definition "$GROUP_SRC" "$SRC" "$HOOK_SRC" "$TMP/duplicate-process-group.sh"; then
  report 1 "the shared-definition check rejects a duplicate" \
    "the production definition plus a copied definition still read as unique"
else
  report 0 "the shared-definition check rejects a duplicate"
fi
}
harness_leg_run '1: group_alive has one shared production definition #group-alive' leg_1

# ---------------------------------------------------------------------------
# Leg 1b: each embedded Perl program compiles (gh-ocannl-1945)
# ---------------------------------------------------------------------------
# The script carries its Perl programs as single-quoted assignments,
# `NAME_perl='` through a closing `'` on a line of its own, and `bash -n`
# reads none of that text: a `'` landing in one closes the string where it
# stands. So each program -- every NAME_perl assigned at a line's start in the
# script and in the files it sources, the list derived as stage_sourced
# derives its own -- is held to two things. Its text holds no `'` at all: the
# one check that sees a PAIR of them, which leaves a script `bash -n` accepts
# and, where the unquoted word still reads as Perl, a program `perl -c`
# accepts too. And the value the shell assigns compiles under `perl -c`, the
# assignment evaluated in a subshell only once it is known to hold no quote,
# so a program cut short never runs as shell. A program another one is
# prepended to (supervisor_perl opens with $lock_census_perl) is compiled as
# the shell joins them, so it fails with its prefix. The names the script
# expands are the other side: each must be one of the programs checked, so an
# assignment respelled out of the scan's reach fails here and is not left out.
# The negative controls are the script with one line of lock_census_perl
# changed: a lone quote, a quoted word (which `bash -n` must still accept, or
# the control shows nothing bash could not), and a brace left open with no
# quote in sight (`perl -c` alone can fail that one).
perl_program_rows() { # <script>: "NAME<TAB>STATE<TAB>PREFIX" per NAME_perl assigned at a line's start, in file order
  awk -v q="'" '
    function row() { if (name != "") print name "\t" state "\t" prefix; name = "" }
    /^[A-Za-z_][A-Za-z0-9_]*_perl=/ {
      if (name != "") { state = "unclosed"; row() }
      name = $0; sub(/=.*/, "", name)
      prefix = ""
      if ($0 ~ ("^[A-Za-z_][A-Za-z0-9_]*=(\\$[A-Za-z_][A-Za-z0-9_]*)?" q "$")) {
        state = "ok"
        if ($0 ~ /=\$/) { prefix = $0; sub(/^[^$]*\$/, "", prefix); sub(/.$/, "", prefix) }
      } else { state = "form"; row() }
      next
    }
    name != "" && $0 == q { row(); next }
    name != "" && state == "ok" && index($0, q) { state = "quote:" NR }
    END { if (name != "") { state = "unclosed"; row() } }
  ' "$1"
}
perl_program_compile() { # <script> <name> <its rows>: 0 iff the value the shell assigns compiles; prints why not
  (
    local m state prefix out
    while IFS=$'\t' read -r m state prefix; do unset "$m"; done <<<"$3"
    while IFS=$'\t' read -r m state prefix; do
      if [ "$state" = ok ]; then
        if [ -n "$prefix" ] && [ -z "${!prefix:-}" ]; then
          [ "$m" != "$2" ] || { printf 'it prepends $%s, which this file does not assign cleanly before it' "$prefix"; exit 1; }
        else
          # No quote inside, so this is the assignment and nothing else.
          eval "$(awk -v q="'" -v open="$m=" 'index($0, open) == 1 { f = 1 } f { print } f && $0 == q { exit }' "$1")" ||
            { [ "$m" != "$2" ] || { printf 'its assignment does not evaluate'; exit 1; }; }
        fi
      fi
      [ "$m" != "$2" ] || break
    done <<<"$3"
    [ -n "${!2:-}" ] || { printf 'its assignment leaves it empty'; exit 1; }
    out=$(perl -c -e "${!2}" 2>&1) || { printf 'perl -c: %s' "$(tr '\n' ' ' <<<"$out")"; exit 1; }
  )
}
perl_program_verdicts() { # <script>...: "NAME<TAB>pass", or "NAME<TAB>fail<TAB>WHY", per program
  local f rows name state prefix why
  for f in "$@"; do
    rows=$(perl_program_rows "$f") || return 1
    while IFS=$'\t' read -r name state prefix; do
      [ -n "$name" ] || continue
      case $state in
        ok) why=$(perl_program_compile "$f" "$name" "$rows") && why= ;;
        quote:*) why="line ${state#quote:} of ${f##*/} holds a single quote, which ends the program there" ;;
        unclosed) why="no closing quote on a line of its own in ${f##*/}" ;;
        *) why="its assignment in ${f##*/} does not open a single-quoted program at the line's end" ;;
      esac
      if [ -z "$why" ]; then printf '%s\tpass\n' "$name"; else printf '%s\tfail\t%s\n' "$name" "$why"; fi
    done <<<"$rows"
  done
}
perl_program_control() { # <label> <bash -n must accept it: 0|1> <why pattern> FROM TO
  local mutant=$TMP/perl-program-mutant.sh rows failed why
  harness_line_mutant "$SRC" "$mutant" "$4" "$5" ||
    { harness_abandon "the line '$4' is not in $SRC exactly once; the mutant is broken"; return 1; }
  rows=$(perl_program_verdicts "$mutant")
  failed=$(awk -F '\t' '$2 != "pass" { printf "%s%s", sep, $1; sep = " " }' <<<"$rows")
  why=$(awk -F '\t' '$1 == "lock_census_perl" { print $3 }' <<<"$rows")
  if [ "$2" = 1 ] && ! bash -n "$mutant" 2>/dev/null; then
    report 1 "$1" "bash -n refuses this mutant, so it shows nothing bash -n could not"
  elif [ "$failed" = "lock_census_perl supervisor_perl" ] && [[ $why == $3 ]]; then
    report 0 "$1"
  else
    report 1 "$1" "failed: ${failed:-none} (want lock_census_perl and supervisor_perl, which opens with it); lock_census_perl: ${why:-passed} (want $3)"
  fi
}
perl_program_missing_refs() { # <rows> <file>...: prints "NAME in FILE" for each undefined NAME_perl ref; exit 2 if no refs found
  local rows=$1 f refs name ref_count=0 missing=
  shift
  for f in "$@"; do
    [ -r "$f" ] || { printf 'unreadable file %s\n' "$f"; return 1; }
    refs=$(grep -v '^[[:space:]]*#' "$f" | grep -oE '\$\{?[A-Za-z_][A-Za-z0-9_]*_perl' | tr -d '${' | sort -u || true)
    for name in $refs; do
      ref_count=$((ref_count + 1))
      grep -q "^$name"$'\t' <<<"$rows" || missing="${missing:+$missing, }$name in ${f##*/}"
    done
  done
  [ "$ref_count" -gt 0 ] || return 2
  [ -z "$missing" ] || { printf '%s\n' "$missing"; return 1; }
}
leg_1b() {
local l_all="each embedded Perl program of the script and of the files it sources holds no single quote and compiles under perl -c"
local l_refs="every NAME_perl the script and its sourced siblings expand is one of the programs checked"
local l_sib_nc="negative control: an undefined \$missing_perl planted in a sourced sibling fails and names the variable and file"
local files=("$SRC") siblings rel rows bad missing refs_rc=0
if ! siblings=$(list_sourced_siblings "$SRC" 2>&1); then
  harness_abandon "cannot list sourced siblings of $SRC: $siblings"
  return
fi
while IFS= read -r rel; do
  [ -n "$rel" ] || continue
  files+=("$subject_root/$rel")
done <<<"$siblings"
rows=$(perl_program_verdicts "${files[@]}")
bad=$(awk -F '\t' '$2 != "pass" { printf "%s: %s; ", $1, $3 }' <<<"$rows")
if [ -n "$rows" ] && [ -z "$bad" ]; then
  report 0 "$l_all ($(grep -c . <<<"$rows") programs)"
else
  report 1 "$l_all" "${bad:-no program found in ${files[*]}}"
fi
missing=$(perl_program_missing_refs "$rows" "${files[@]}") || refs_rc=$?
if [ "$refs_rc" = 0 ]; then
  report 0 "$l_refs"
elif [ "$refs_rc" = 2 ]; then
  report 1 "$l_refs" "the script and its sourced siblings expand no NAME_perl; the scan is broken"
else
  report 1 "$l_refs" "no NAME_perl=' at a line's start assigns: $missing"
fi
perl_program_control "negative control: a lone quote in a program fails it, and the program that opens with it" 0 \
  'line * holds a single quote*' 'sub census_token {' "sub census_token { # it's" || return
perl_program_control "negative control: a quoted word in a program, which bash -n accepts, fails it" 1 \
  'line * holds a single quote*' 'sub census_token {' "sub 'census_token' {" || return
perl_program_control "negative control: a program that is not Perl, which bash -n accepts, fails perl -c" 1 \
  'perl -c: *' 'sub census_token {' 'sub census_token {{' || return
if [ "${#files[@]}" -lt 2 ]; then
  harness_abandon "no sourced sibling listed by $SRC; cannot run sibling missing_perl control"
  return
fi
local sib_src=${files[1]} sib_name=${files[1]##*/} sib_dir=$TMP/perl-sib-mutant
local sib_comment_rc=0 sib_comment_out sib_plant_rc=0 sib_plant_out sib_i
local sib_files=("$SRC" "$sib_dir/$sib_name")
for ((sib_i = 2; sib_i < ${#files[@]}; sib_i++)); do
  sib_files+=("${files[sib_i]}")
done
mkdir -p "$sib_dir"
cp "$sib_src" "$sib_dir/$sib_name"
printf '\n# %s\n' '$missing_perl' >>"$sib_dir/$sib_name"
sib_comment_out=$(perl_program_missing_refs "$rows" "${sib_files[@]}") || sib_comment_rc=$?
cp "$sib_src" "$sib_dir/$sib_name"
printf '\nprintf '\''%%s\\n'\'' "$missing_perl"\n' >>"$sib_dir/$sib_name"
sib_plant_out=$(perl_program_missing_refs "$rows" "${sib_files[@]}") || sib_plant_rc=$?
if ! bash -n "$sib_dir/$sib_name" 2>/dev/null; then
  report 1 "$l_sib_nc" "bash -n refuses the planted sibling mutant"
elif [ "$sib_comment_rc" != 0 ]; then
  report 1 "$l_sib_nc" "a commented \$missing_perl in $sib_name was not ignored (rc=$sib_comment_rc: $sib_comment_out)"
elif [ "$sib_plant_rc" = 1 ] && [[ $sib_plant_out == *"missing_perl"* ]] && [[ $sib_plant_out == *"$sib_name"* ]]; then
  report 0 "$l_sib_nc"
else
  report 1 "$l_sib_nc" "expected rc=1 naming missing_perl and $sib_name; got rc=$sib_plant_rc: ${sib_plant_out:-<empty>}"
fi
}
harness_leg_run '1b: each embedded Perl program compiles and holds no quote #group-alive' leg_1b

# ---------------------------------------------------------------------------
# Leg 2: a live group reads alive
# ---------------------------------------------------------------------------
# `set -m` puts the child in a process group of its own, so its pid IS a pgid
# holding exactly one live process -- the shape all four call sites signal.
# That the child really leads its own group has to be CHECKED (a shell whose
# setpgrp does not take would otherwise have this leg quietly testing the
# harness's own group), so both legs need the pgid reader.
leg_2_3() {
live_label="a group holding a running process reads as alive"
empty_label="a group with no members left reads as dead"
if [ "$have_pgid" = 0 ]; then
  skip "$live_label" "no way to read a process's group on this system"
  skip "$empty_label" "no way to read a process's group on this system"
else
  set -m
  sleep 30 >/dev/null 2>&1 </dev/null &
  livepid=$!
  set +m
  lpgid="$(ppgid "$livepid")"
  if [ "$lpgid" != "$livepid" ]; then
    report 1 "$live_label" \
      "the child did not lead its own group (pgid '${lpgid:-gone}' vs pid $livepid)"
  elif ! kill -0 -- "-$livepid" 2>/dev/null; then
    report 1 "$live_label" "the group is not even signal-reachable; the leg tested nothing"
  elif group_alive "$livepid"; then
    report 0 "$live_label"
  else
    report 1 "$live_label" "group_alive said dead for a group with a live sleep in it"
  fi

  # -------------------------------------------------------------------------
  # Leg 3: an empty group reads dead
  # -------------------------------------------------------------------------
  kill -KILL -- "-$livepid" 2>/dev/null
  wait "$livepid" 2>/dev/null   # reaped here, so the group really is empty
  livepid=""
  if kill -0 -- "-$lpgid" 2>/dev/null; then
    report 1 "$empty_label" "pgid $lpgid is still signal-reachable after the kill and reap"
  elif group_alive "$lpgid"; then
    report 1 "$empty_label" "group_alive said alive for an empty group"
  else
    report 0 "$empty_label"
  fi
fi
}
harness_leg_run '2-3: a live group reads alive, an emptied one dead #group-alive' leg_2_3

# ---------------------------------------------------------------------------
# Leg 4: a zombie-only group reads dead
# ---------------------------------------------------------------------------
# The negative control for the whole change: `kill -0` must still say YES here,
# or the leg would pass without exercising the difference. Under an init that
# reaps, such a corpse is transient and the bare probe merely lost a race with
# it; under one that does not -- the ordinary container case -- it is PERMANENT,
# so waiting it out was never the fix.
#
# Making a zombie that is reliably still a zombie when looked at, and that leaves
# nothing behind afterwards, takes care. The parent puts the child in a process
# group of ITS OWN (so the group holds the zombie and nothing else), then STOPs
# itself before the child exits: a stopped shell runs no SIGCHLD handler, so it
# cannot reap, and the child stays a zombie for as long as the leg needs.
#
# All of that needs a state reader, and needs it INDEPENDENT of the function
# under test: without one, "is it a zombie yet" reads the same as "it is gone",
# the leg would sit out its whole retry budget and then judge `group_alive` on a
# premise it never established -- and the cleanup assertion at the end would
# read an empty state as "reaped" and pass on a system that cannot see the
# corpse at all. So the whole leg, zombie maker included, is skipped there.
leg_4() {
zlabel="a group holding nothing but a zombie reads as dead"
clabel="the state reader alone rejects a zombie-only group (signal probe forced to say alive)"
rlabel="the zombie leg reaps its own zombie, leaving no process-table entry"
ilabel="a zombie retains identity without being reported alive"
if [ "$have_state" = 0 ]; then
  skip "$zlabel" "no way to read a process's state on this system"
  skip "$clabel" "no way to read a process's state on this system"
  skip "$rlabel" "the zombie leg did not run, so it left nothing to reap"
  skip "$ilabel" "the zombie leg did not run, so identity was not testable"
else
zpidfile="$TMP/zombie.pid"; rm -f "$zpidfile"
bash -c 'set -m
         sleep 0.5 >/dev/null 2>&1 </dev/null &
         echo $! >"$1"
         set +m
         kill -STOP $$
         wait' _ "$zpidfile" >/dev/null 2>&1 </dev/null &
zparent=$!
zpid=""
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  [ -s "$zpidfile" ] && zpid="$(cat "$zpidfile")" && break
  sleep 0.1
done
# Wait for real zombiehood rather than guessing at it, through `pstate`, which
# is this harness's own reader and shares no code with `group_alive`.
zstate=""
if [ -n "$zpid" ]; then
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
    zstate="$(pstate "$zpid")"
    case "$zstate" in Z*) break ;; esac
    sleep 0.1
  done
fi
if [ -z "$zpid" ]; then
  report 1 "$zlabel" "could not start the zombie maker"
  report 1 "$clabel" "could not start the zombie maker"
else
  case "$zstate" in
    Z*)
      # Whether the BARE probe over-reports here is a property of the kernel:
      # Linux (and every container on it) counts a zombie as a group member and
      # says alive, which is the bug; Darwin's killpg answers ESRCH once the
      # group holds only corpses, so the bare probe happens to agree there. The
      # claim itself holds on both, and the control below runs on both.
      if kill -0 -- "-$zpid" 2>/dev/null; then
        zwhere="the bare group signal probe says ALIVE here -- the misreading this fixes"
      else
        zwhere="this kernel's killpg already answers dead for a zombie-only group"
      fi
      if group_alive "$zpid"; then
        report 1 "$zlabel" \
          "group_alive counted zombie group $zpid as work -- stop can report a phantom orphaned group"
      else
        report 0 "$zlabel ($zwhere)"
      fi
      printf '%s\n' "$zpid" >"$TMP/zombie-identity.pid"
      ps_token "$zpid" >"$TMP/zombie-identity.token"
      if proc_identity_matches "$TMP/zombie-identity.pid" "$TMP/zombie-identity.token" \
         && ! proc_alive "$TMP/zombie-identity.pid" "$TMP/zombie-identity.token"; then
        report 0 "$ilabel"
      else
        report 1 "$ilabel" \
          "the zombie either lost its recorded identity or was incorrectly reported live"
      fi
      # The negative control, run everywhere: shadow `kill` so the signal probe
      # inside group_alive succeeds, which is exactly what the bare check did on
      # the kernel where this was reproduced. The state reader must still refuse
      # the group -- otherwise this platform's pass above was the gate's doing
      # alone and the ladder itself is untested here.
      (
        kill() { case "$*" in -0*) return 0 ;; *) command kill "$@" ;; esac; }
        if ! kill -0 -- "-$zpid"; then
          exit 3   # the shadow did not take; the control tested nothing
        fi
        group_alive "$zpid" && exit 1
        exit 0
      )
      case $? in
        0) report 0 "$clabel" ;;
        3) report 1 "$clabel" 'the `kill` shadow did not take effect' ;;
        *) report 1 "$clabel" \
             "with the signal probe forced alive, group_alive called a zombie-only group alive" ;;
      esac
      ;;
    *)
      report 1 "$zlabel" \
        "the child never reached state Z (saw '${zstate:-gone}'), so the leg tested nothing"
      report 1 "$clabel" \
        "the child never reached state Z (saw '${zstate:-gone}'), so the leg tested nothing"
      report 1 "$ilabel" \
        "the child never reached state Z (saw '${zstate:-gone}'), so identity was not tested"
      ;;
  esac
fi
# Let the parent reap its own child rather than orphaning the zombie, then check
# we really left nothing behind.
kill -CONT "$zparent" 2>/dev/null
wait "$zparent" 2>/dev/null
zparent=""
zleft=""
if [ -n "$zpid" ]; then
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    zleft="$(pstate "$zpid")"
    [ -z "$zleft" ] && break
    sleep 0.1
  done
fi
if [ -z "$zleft" ]; then
  report 0 "$rlabel"
else
  report 1 "$rlabel" "pid $zpid is still present as '$zleft'"
fi
fi
}
harness_leg_run '4: a zombie-only group reads dead #group-alive' leg_4

# ---------------------------------------------------------------------------
# Leg 5: only a positive decimal integer is a pgid
# ---------------------------------------------------------------------------
# A corrupted or forged pgid file must never reach kill: `kill -0 -- -0` targets
# the CALLER's own group (which is alive, so the answer would be a confident
# yes) and a negative reading broadcasts.
leg_5() {
bad=""
for candidate in "" "0" "12x" "-1" "abc" " 7"; do
  if group_alive "$candidate"; then bad="$bad '$candidate'"; fi
done
if [ -z "$bad" ]; then
  report 0 "a pgid that is not a positive decimal integer is refused"
else
  report 1 "a pgid that is not a positive decimal integer is refused" \
    "accepted:$bad"
fi
}
harness_leg_run '5: only a positive decimal integer is a pgid #group-alive' leg_5


# Use the queued checkout as the original subject both when deriving
# STOP_SRC and in leg 8. A regression at either site must see the launch.
shared_queued
SRC=$q_root/tools/test-run.sh shared_through stop
leg_6_7() {
[ -n "$stop_last" ] || { harness_abandon "stop: paths last named no pointer under $STOP_RUNS"; return; }
if [ -n "$stop_skip" ]; then
  skip "$l_ignored" "$stop_skip"
  skip "$l_killed" "$stop_skip"
  skip "$l_took" "$stop_skip"
else
  # -------------------------------------------------------------------------
  # Leg 6: the leader ignores TERM
  # -------------------------------------------------------------------------
  if stop_probe ignores "$body_ignores" "$STOP_SRC" "$stop_last"; then
    said "$l_ignored" \
      "orphaned process group $stop_pg survived TERM (possibly only as unreaped exited processes); escalated to KILL"
    # The sentence is a claim about what stop DID, so the doing is checked too:
    # an escalation that only announced itself would leave the group holding the
    # worktree lock, which is the whole reason stop reaches for KILL here.
    if [ "$have_state" = 0 ]; then
      skip "$l_killed" "no way to read a process's state on this system"
    else
      # Both members, so a KILL that reached only the leader fails here.
      k_left=""
      for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        k_left=""
        for k_pid in $stop_pg $stop_member; do
          case "$(pstate "$k_pid")" in '' | Z*) ;; *) k_left="$k_left $k_pid" ;; esac
        done
        [ -z "$k_left" ] && break
        sleep 0.1
      done
      if [ -z "$k_left" ]; then
        report 0 "$l_killed"
      else
        report 1 "$l_killed" \
          "still running two seconds after the escalation:$k_left (group $stop_pg)"
      fi
    fi
  else
    report 1 "$l_ignored" "$stop_err"
    report 1 "$l_killed" "$stop_err"
  fi
  end_leader

  # -------------------------------------------------------------------------
  # Leg 7: the leader takes the TERM
  # -------------------------------------------------------------------------
  # The difference from leg 6 is one `trap` in the leader and nothing else, so
  # a stop that reported both the same way would fail exactly one of them.
  if stop_probe takes "$body_takes" "$STOP_SRC" "$stop_last"; then
    said "$l_took" "sent TERM to the orphaned process group $stop_pg; re-run stop to confirm"
  else
    report 1 "$l_took" "$stop_err"
  fi
  end_leader
fi
}
harness_leg_run '6-7: the sentences stop prints #stop' leg_6_7

# The real refusal and its unrelated-exit-2 subject (leg 39) share this predicate.
query_refusal_matches() { # RC STDOUT STDERR_FILE REASON
  [ "$1" = 2 ] && [ -z "$2" ] && grep -qF -- "$4" "$3"
}

# ---------------------------------------------------------------------------
# Leg 8: a run directory without a `runs` record is refused without reading
# an in-tree `.test-run.lock`
# ---------------------------------------------------------------------------
# Every managed run records its state root in `runs` (gh-ocannl-606); a run
# directory without `runs` is only retention leftover. `paths` (all fields,
# including `run` and `executed`), `lock-status`, `status` and `stop` must
# refuse it (exit 2, empty stdout) and never look up or reap a held in-tree
# `.test-run.lock`.
leg_8() {
  [ -n "$stop_last" ] || { harness_abandon "stop: paths last named no pointer under $STOP_RUNS"; return; }
  local l_refuse="no-runs run dir: paths, lock-status, status and stop refuse without reading in-tree lock"
  local no_runs_dir=$STOP_RUNS/19700101-000000-no-runs no_runs_real
  local bad= ref verb cmd_out cmd_rc cmd_err probe_rc
  # Stand in for the developer's checkout without advertising a queued
  # launch there to other workers. Both readers use the same state root.
  local SRC=$q_root/tools/test-run.sh q_runs=$STOP_RUNS release=$TMP/scans.release
  q_wrap "$q_root" "$release" refuse "$SRC" run build @test/operations/scans
  if q_until 30 q_ready "$release" "$q_wrap_pid"; then
    q_capture "$q_root" status last
    if [ "$q_rc" != 3 ] || ! grep -q '^queued:' <<<"$q_out"; then
      bad="subject status last: exit $q_rc (want 3/queued): $q_out"
    fi
  else
    bad="the scans wrapper did not become ready"
  fi
  rm -rf "$no_runs_dir"
  mkdir -p "$no_runs_dir" "$STOP_WT"
  no_runs_real=$(cd "$no_runs_dir" && pwd -P)
  printf 'runtest (the harness fixture no-runs)\n' >"$no_runs_dir/cmd"
  printf '0\n' >"$no_runs_dir/cap"
  printf '%s\n' "$STOP_WT" >"$no_runs_dir/wt"
  : >"$no_runs_dir/log"
  printf '%s\n' "$no_runs_real" >"$STOP_WT/.test-run.lock.owner"
  printf '%s\n' "$no_runs_real" >"$stop_last"
  rm -f "$TMP/no-runs.pid" "$TMP/no-runs.ready"
  perl -e 'use Fcntl ":flock";
           open(my $fh, ">>", $ARGV[0]) or exit 1;
           flock($fh, LOCK_EX | LOCK_NB) or exit 1;
           $| = 1; print "$$\n"; open(my $r, ">", $ARGV[2]) or exit 1; close $r;
           sleep 1 while getppid == $ARGV[1] && kill 0, $ARGV[1]' \
    "$STOP_WT/.test-run.lock" "$$" "$TMP/no-runs.ready" >"$TMP/no-runs.pid" 2>/dev/null </dev/null &
  # Registered in cleanup_fixture's shared slot (tools/test-test-run-common.sh).
  legacy_holder=$!
  if ! await_fixture_ready "$TMP/no-runs.ready" || ! kill -0 "$legacy_holder" 2>/dev/null; then
    bad="the fixture holder did not take the in-tree lock"
  else
    for verb in 'paths run' 'paths executed'; do
      cmd_rc=0
      # shellcheck disable=SC2086
      cmd_out=$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$STOP_SRC" $verb 2>"$TMP/no-runs.err") || cmd_rc=$?
      cmd_err=$(cat "$TMP/no-runs.err" 2>/dev/null)
      if ! query_refusal_matches "$cmd_rc" "$cmd_out" "$TMP/no-runs.err" \
           "run has unavailable or invalid path metadata: $no_runs_real"; then
        bad="$verb (default last): rc=$cmd_rc out=$cmd_out err=$cmd_err"; break
      fi
    done
    for ref in last "$no_runs_real"; do
      [ -z "$bad" ] || break
      for verb in 'paths run' 'paths executed' 'paths worktree' 'paths runs' 'paths lock' 'paths owner' 'paths last' 'lock-status'; do
        cmd_rc=0
        # shellcheck disable=SC2086
        cmd_out=$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$STOP_SRC" $verb "$ref" 2>"$TMP/no-runs.err") || cmd_rc=$?
        cmd_err=$(cat "$TMP/no-runs.err" 2>/dev/null)
        if ! query_refusal_matches "$cmd_rc" "$cmd_out" "$TMP/no-runs.err" \
             "run has unavailable or invalid path metadata: $no_runs_real"; then
          bad="$verb $ref: rc=$cmd_rc out=$cmd_out err=$cmd_err"; break
        fi
      done
      [ -z "$bad" ] || break
      for verb in status stop; do
        cmd_rc=0
        cmd_out=$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$STOP_SRC" "$verb" "$ref" 2>"$TMP/no-runs.err") || cmd_rc=$?
        cmd_err=$(cat "$TMP/no-runs.err" 2>/dev/null)
        if ! query_refusal_matches "$cmd_rc" "$cmd_out" "$TMP/no-runs.err" \
             "run has no state root (not a managed run): $no_runs_real"; then
          bad="$verb $ref: rc=$cmd_rc out=$cmd_out err=$cmd_err"; break
        fi
      done
      [ -z "$bad" ] || break
    done
    if [ -z "$bad" ]; then
      if ! kill -0 "$legacy_holder" 2>/dev/null; then
        bad="in-tree lock holder $legacy_holder was killed by stop"
      elif [ ! -f "$STOP_WT/.test-run.lock" ] || [ ! -f "$STOP_WT/.test-run.lock.owner" ]; then
        bad="in-tree lock or owner file was removed"
      else
        probe_rc=0
        perl -e 'use Fcntl ":flock"; open my $f, "+<", $ARGV[0] or exit 2; exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 3)' \
          "$STOP_WT/.test-run.lock" || probe_rc=$?
        if [ "$probe_rc" != 3 ]; then
          bad="$STOP_WT/.test-run.lock probe exited $probe_rc (want 3/held)"
        fi
      fi
    fi
  fi
  if kill -0 "$legacy_holder" 2>/dev/null; then kill -KILL "$legacy_holder" 2>/dev/null; fi
  wait "$legacy_holder" 2>/dev/null
  legacy_holder=""
  q_refuse "$release" || bad="${bad:-the scans wrapper or its guardian did not drain}"
  rm -f "$STOP_WT/.test-run.lock" "$STOP_WT/.test-run.lock.owner" "$TMP/no-runs.pid" "$TMP/no-runs.ready" "$TMP/no-runs.err"
  if [ -z "$bad" ]; then
    report 0 "$l_refuse"
  else
    report 1 "$l_refuse" "$bad"
  fi
}
harness_leg_run '8: run without runs metadata is refused without reading in-tree locks #stop' leg_8

# ---------------------------------------------------------------------------
# Leg 67: a lock its acquirer left behind, held through an inherited descriptor
# ---------------------------------------------------------------------------
# The shape every run's lock has (gh-ocannl-1107): the launcher opens fd 9,
# take_lock's perl -- a child sharing that description -- takes the flock and
# exits, and the lock lives on in the description the supervisor, dune and
# dune's leftovers hold. On Linux /proc/locks may keep naming the ACQUIRER --
# dead, or 0 from inside a pid namespace -- and a census that trusted any name
# it gave returned that pid, never swept fdinfo, and `stop` reaped none of the
# live holders; other kernels drop the row once the acquirer exits. The census
# `stop` shares with the supervisor (lock_census_perl, gh-ocannl-1906) reads
# no name: it sweeps fdinfo on Linux, and elsewhere asks lsof for the file's
# openers, so the reap is asserted wherever either answers. The fixture is
# that shape: a run directory with no pid, no pgid and no verdict (only the
# lock can attribute anything), the owner pointer naming it, and a perl
# HOLDER -- this shell's own child, so it stays reapable under a PID 1 that
# reaps nothing -- that opens the lock file, forks the ACQUIRER to flock the
# shared description, and reaps it. The negative control, leg 67b, runs the
# census that went by the name -- the shipping script with the sweep's
# processes replaced by the pids /proc/locks names -- and must leave the
# holder running. Both legs build the fixture, so each passes run alone.
inherit_fixture() {
l_inherit="stop: a leftover holding the lock through an inherited descriptor, its acquirer gone, is reaped"
l_inherit_nc="negative control: a census that goes by /proc/locks' named acquirer misses that holder"
inherit_skip= inherit_nc_skip=
if [ ! -d /proc/self/fdinfo ] && ! command -v lsof >/dev/null 2>&1; then
  inherit_skip="neither /proc fdinfo nor lsof here: \`stop\` has no lock census"
elif [ "$have_state" = 0 ]; then
  inherit_skip="no way to read a process's state, so a reaped holder cannot be told from a zombie"
elif [ ! -r /proc/locks ] || [ ! -d /proc/self/fdinfo ]; then
  inherit_nc_skip="/proc/locks or /proc fdinfo cannot be read here, so the census that goes by the name cannot be run"
fi
inherit_dir=$STOP_RUNS/19700101-000000-inherited
mkdir -p "$inherit_dir" "$STOP_WT"
printf 'runtest (the harness fixture inherited)\n' >"$inherit_dir/cmd"
printf '0\n' >"$inherit_dir/cap"
printf '%s\n' "$STOP_WT" >"$inherit_dir/wt"
printf '%s\n' "$STOP_RUNS" >"$inherit_dir/runs"
: >"$inherit_dir/log"
inherit_lock=$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$SRC" paths lock "$inherit_dir") || inherit_lock=
inherit_owner=$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$SRC" paths owner "$inherit_dir") || inherit_owner=

# The pids /proc/locks names for the fixture lock, matched by device AND inode
# as the shipping census matches them: inode numbers repeat across
# filesystems, and another mount's flock must not pass for the acquirer.
inherit_named() {
  perl -e '
    my @st = stat($ARGV[0]) or exit 1;
    my $dev = $st[0];
    my ($maj, $min) = (($dev >> 8) & 0xfff, ($dev & 0xff) | (($dev >> 12) & ~0xff));
    open my $fh, "<", "/proc/locks" or exit 1;
    while (<$fh>) {
      my @f = split;
      next unless defined $f[1] && $f[1] eq "FLOCK";
      my ($lmaj, $lmin, $ino) = split /:/, $f[5];
      print "$f[4]\n"
        if defined $ino && $ino == $st[1] &&
           hex($lmaj) == $maj && hex($lmin) == $min;
    }
  ' "$inherit_lock" 2>/dev/null
}
inherit_kill() { # the holder is this shell's child: unreaped, its pid cannot be recycled
  [ -n "${inherit_holder:-}" ] || return 0
  kill -KILL "$inherit_holder" 2>/dev/null
  wait "$inherit_holder" 2>/dev/null
  inherit_holder=
  return 0
}
inherit_err= inherit_acquirer= inherit_named_pids=
inherit_start() { # sets inherit_holder, inherit_acquirer, inherit_named_pids, or inherit_err
  local line
  inherit_holder= inherit_acquirer= inherit_named_pids= inherit_err=
  printf '%s\n' "$inherit_dir" >"$inherit_owner" || { inherit_err="cannot write $inherit_owner"; return 1; }
  rm -f "$TMP/inherited.pids" "$TMP/inherited.ready"
  perl -e 'use Fcntl ":flock"; use POSIX ();
           open(my $fh, ">>", $ARGV[0]) or exit 1;
           defined(my $kid = fork) or exit 1;
           POSIX::_exit(flock($fh, LOCK_EX | LOCK_NB) ? 0 : 1) if !$kid;
           waitpid($kid, 0) == $kid && $? == 0 or exit 1;
           $| = 1; print "$$ $kid\n"; open(my $r, ">", $ARGV[2]) or exit 1; close $r;
           sleep 1 while getppid == $ARGV[1] && kill 0, $ARGV[1]' \
    "$inherit_lock" "$$" "$TMP/inherited.ready" >"$TMP/inherited.pids" 2>/dev/null </dev/null &
  inherit_holder=$!
  await_fixture_ready "$TMP/inherited.ready" # its report is judged below, a missing one too
  read -r line inherit_acquirer <"$TMP/inherited.pids" 2>/dev/null
  if [ "${line:-}" != "$inherit_holder" ] || [ -z "${inherit_acquirer:-}" ]; then
    inherit_err="the holder did not report taking the lock through a reaped acquirer"; return 1
  fi
  # The premise, checked: the lock is held, its acquirer is gone, and
  # /proc/locks does not name the live holder -- whatever else it names.
  if [ "$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$SRC" lock-status "$inherit_dir")" != held ]; then
    inherit_err="the fixture lock is not held"; return 1
  fi
  kill -0 "$inherit_acquirer" 2>/dev/null && { inherit_err="the acquirer $inherit_acquirer is still alive"; return 1; }
  inherit_named_pids=$(inherit_named)
  if printf '%s\n' "$inherit_named_pids" | grep -qx "$inherit_holder"; then
    inherit_err="/proc/locks names the live holder $inherit_holder, not its acquirer"; return 1
  fi
  return 0
}
inherit_stop() { # <script>
  stop_out="$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$1" stop "$inherit_dir" 2>"$TMP/inherited.stderr")"
  stop_rc=$?
  stop_diag="$(cat "$TMP/inherited.stderr" 2>/dev/null)"
}
inherit_gone() { # 0 iff the holder is dead (a zombie: it is ours to reap) within two seconds
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    case "$(pstate "$inherit_holder")" in '' | Z*) return 0 ;; esac
    sleep 0.1
  done
  return 1
}
}
leg_67() {
inherit_fixture
if [ -n "$inherit_skip" ]; then
  skip "$l_inherit" "$inherit_skip"
elif [ -z "$inherit_lock" ] || [ -z "$inherit_owner" ]; then
  report 1 "$l_inherit" "\`paths lock\`/\`paths owner\` did not name the fixture run's lock"
else
  if ! inherit_start; then
    report 1 "$l_inherit" "$inherit_err"
  else
    inherit_stop "$SRC"
    said "$l_inherit" \
      "run is dead without a verdict, but its leftover processes held the worktree lock; reaped them"
    if ! inherit_gone; then
      report 1 "$l_inherit (the holder is gone and the lock is free)" \
        "pid $inherit_holder still holds $inherit_lock after stop"
    elif [ "$(OCANNL_TOOL_TEST_RUNS="$STOP_RUNS" "$SRC" lock-status "$inherit_dir")" = idle ]; then
      report 0 "$l_inherit (the holder is gone and the lock is free)"
    else
      report 1 "$l_inherit (the holder is gone and the lock is free)" \
        "$inherit_lock is still locked after stop"
    fi
  fi
  inherit_kill
fi
[ -z "$inherit_lock" ] || rm -f "$inherit_lock" "$inherit_owner"
}
harness_leg_run '67: a lock held through an inherited descriptor is reaped #stop' leg_67

# Whether the /proc under ROOT can show what leg 67b pins: prints `absent`
# when it holds neither the lock table (ROOT/locks) nor the per-descriptor one
# (ROOT/self/fdinfo). That answer alone makes 67b not applicable
# (gh-ocannl-1930): with no fdinfo the shipping census never runs the sweep
# 67b mutates -- it asks lsof for the file's openers -- and with no
# /proc/locks there is no named acquirer for a census to go by, so the control
# has no subject there and nothing is lost. A /proc holding either table
# leaves 67b to run, or to skip where the other cannot be read.
proc_lock_tables_probe() { # ROOT
  [ -e "$1/locks" ] || [ -e "$1/self/fdinfo" ] || echo absent
}
leg_67b() {
if [ "$(proc_lock_tables_probe /proc)" = absent ]; then
  harness_not_applicable "this system has neither /proc/locks nor /proc fdinfo: \`stop\`'s census reads lsof's openers and no name, so a census that goes by /proc/locks' named acquirer does not exist here"
  return
fi
inherit_fixture
if [ -n "$inherit_skip" ]; then
  skip "$l_inherit_nc" "$inherit_skip"
elif [ -z "$inherit_lock" ] || [ -z "$inherit_owner" ]; then
  report 1 "$l_inherit_nc" "\`paths lock\`/\`paths owner\` did not name the fixture run's lock"
else
  # The census before gh-ocannl-1107, near enough: the processes /proc/locks
  # names for any FLOCK, each still asked for the FLOCK in its fdinfo. The
  # sweep's line is replaced whole, and checked to be the only change, so a
  # sweep that moved leaves this control failing rather than testing the
  # shipping code. A kernel that names nobody once the acquirer exits gives
  # that census nothing to ask, which is the miss all the same.
  inherit_root=$TMP/inherit-repo
  mkdir -p "$inherit_root/tools"
  stage_sourced "$inherit_root" || { harness_abandon "$stage_error"; return; }
  awk -v named='    for my $p (do { my @n; if (open my $lf, "<", "/proc/locks") { @n = map { (split)[4] } grep { ((split)[1] // "") eq "FLOCK" } <$lf> } @n }) {' '
    $0 == "    for my $p (grep { /\\A[0-9]+\\z/ && !$skip{$_} } readdir $pd) {" { print named; n++; next }
    { print }
    END { exit n == 1 ? 0 : 1 }
  ' "$SRC" >"$inherit_root/tools/test-run.sh" && chmod +x "$inherit_root/tools/test-run.sh"
  inherit_mut_rc=$?
  inherit_changed=$(diff "$SRC" "$inherit_root/tools/test-run.sh" | grep -c '^[<>]')
  if [ -n "$inherit_nc_skip" ]; then
    skip "$l_inherit_nc" "$inherit_nc_skip"
  elif [ "$inherit_mut_rc" != 0 ] || [ "$inherit_changed" != 2 ]; then
    report 1 "$l_inherit_nc" "the census sweep's line was not found once in $SRC"
  elif ! inherit_start; then
    report 1 "$l_inherit_nc" "$inherit_err"
  else
    inherit_stop "$inherit_root/tools/test-run.sh"
    if inherit_gone; then
      report 1 "$l_inherit_nc" \
        "the unfiltered census reaped the holder too (stop printed: ${stop_out:-<nothing>}), so the leg cannot tell the fix"
    else
      report 0 "$l_inherit_nc"
    fi
  fi
  inherit_kill
fi
[ -z "$inherit_lock" ] || rm -f "$inherit_lock" "$inherit_owner"
}
harness_leg_run "67b: a census that goes by /proc/locks' named acquirer misses that holder #stop" leg_67b

leg_67c() {
  local d=$TMP/67c ok=1
  # Stand-ins for the /proc a host shows: both tables (Linux), one of them, none.
  mkdir -p "$d/both/self/fdinfo" "$d/locks-only" "$d/fdinfo-only/self/fdinfo" "$d/neither"
  : >"$d/both/locks"
  : >"$d/locks-only/locks"
  for stand_in in "$d/both" "$d/locks-only" "$d/fdinfo-only"; do
    [ "$(proc_lock_tables_probe "$stand_in")" != absent ] || ok=0
  done
  [ "$(proc_lock_tables_probe "$d/neither")" = absent ] || ok=0
  if [ "$ok" = 1 ]; then
    report 0 "67c: only a /proc observed without both lock tables makes 67b not applicable (negative control)"
  else
    report 1 "67c: only a /proc observed without both lock tables makes 67b not applicable (negative control)" \
      "the probe answered a /proc holding a table as absent, or one holding neither as present"
  fi
}
harness_leg_run '67c: only a /proc observed without both lock tables makes 67b not applicable #stop' leg_67c

# ---------------------------------------------------------------------------
# Leg 101: one rendering of a start token (gh-ocannl-1944)
# ---------------------------------------------------------------------------
# Start tokens are compared as strings across writers: the supervisor and the
# group leader record their own (`ptoken`, `gtoken`) through census_token, the
# shell re-checks them through ps_token, and a launch chain (`launchers`) holds
# the tokens proc_table_perl joined out of one bulk process table. A rendering
# that differs in one of them makes a live run read as dead. So the three are
# read here from the script under test -- ps_token's function, and the two
# Perl programs by their assignments -- for the same pids: this shell and each
# ancestor above it, the rows `chain` prints (an ancestor started on a
# one-digit day carries the padded lstart the squeeze is for). The negative
# controls are that script with ps_token's rendering, then the bulk join's,
# changed on both of its branches (another stat field under /proc, another
# time zone for lstart): each must be told from census_token. The fourth
# renderer the issue counted, the supervisor's own, is gone: the last check
# is a count of the current literal spellings: $f[19] followed by a colon
# in the Perl reads, and lstart= before any comment marker. It does not
# recognize other stat parsers, ps options, indirection, or renamed fields.
# A new spelling needs its own relationship check against census_token.
# lock_census's own bulk join needs no row: it pairs a pid only while
# census_same holds on the token it joined, so a rendering that differs finds
# no holder, which leg 67 decides wherever lsof is the census.
token_views() { # <script>: "PID<TAB>CENSUS<TAB>SHELL<TAB>BULK" for this shell and each ancestor above it
  (
    unset -f ps_token
    unset lock_census_perl proc_table_perl
    sed -n '/^ps_token() {/,/^}/p' "$1" >"$TMP/token-views.sh" || exit 2
    # shellcheck disable=SC1091
    . "$TMP/token-views.sh" || exit 2
    eval "$(sed -n "/^lock_census_perl='\$/,/^'\$/p" "$1")" || exit 2
    eval "$(sed -n "/^proc_table_perl='\$/,/^'\$/p" "$1")" || exit 2
    [ "$(type -t ps_token)" = function ] && [ -n "${lock_census_perl:-}" ] && [ -n "${proc_table_perl:-}" ] || exit 2
    perl -e "$proc_table_perl" chain >"$TMP/token-chain" 2>/dev/null || exit 2
    while read -r pid rest; do
      # "PID TOKEN ARGV-MD5": the token holds spaces where it is an lstart.
      case $rest in *' '*) bulk=${rest% *} ;; *) bulk= ;; esac
      census=$(perl -e "$lock_census_perl"'print census_token($ARGV[0])' "$pid" 2>/dev/null)
      shell=$(ps_token "$pid")
      # An ancestor that exited since the table was read has no token to compare.
      [ "$pid" = "$$" ] || [ -n "$census$shell" ] || continue
      printf '%s\t%s\t%s\t%s\n' "$pid" "$census" "$shell" "$bulk"
    done <"$TMP/token-chain"
  )
}
token_diff() { # <script>; sets token_rows, token_self (this shell's row), token_bad (rows not one string)
  token_rows=$(token_views "$1") || token_rows=
  token_self=$(awk -F '\t' -v p="$$" '$1 == p' <<<"$token_rows")
  token_bad=$(awk -F '\t' 'NF && !($2 == $3 && $3 == $4)' <<<"$token_rows")
}
leg_101() {
local l_one="start tokens: ps_token, the launch chain's bulk join and census_token render one string for this shell and each ancestor"
local l_shell_nc="negative control: a ps_token that renders differently is told from census_token"
local l_bulk_nc="negative control: a bulk join that renders differently is told from census_token"
local l_only="start tokens: the renderers are census_token, ps_token and the two bulk joins, and no other"
local tok_skip=
[ -n "$(ps_token $$)" ] || tok_skip="this system records no start token, so there is no rendering to compare"
if [ -n "$tok_skip" ]; then
  skip "$l_one" "$tok_skip"
  skip "$l_shell_nc" "$tok_skip"
  skip "$l_bulk_nc" "$tok_skip"
else
  token_diff "$SRC"
  if [ -n "$(cut -f2 <<<"$token_self")" ] && [ -z "$token_bad" ]; then
    report 0 "$l_one"
  else
    report 1 "$l_one" "this shell's row (pid, census_token, ps_token, bulk join): ${token_self:-none}; rows that differ: ${token_bad:-none}"
  fi
  harness_line_mutant "$SRC" "$TMP/token-shell-mutant.sh" \
    '      print defined $f[19] ? $f[19] : "";' '      print defined $f[20] ? $f[20] : "";' \
    '    LC_ALL=C TZ=UTC ps -o lstart= -p "$1" 2>/dev/null |' '    LC_ALL=C TZ=UTC-13 ps -o lstart= -p "$1" 2>/dev/null |' ||
    { harness_abandon "ps_token's two renderings could not be changed in a copy of $SRC; the mutant is broken"; return; }
  token_diff "$TMP/token-shell-mutant.sh"
  if awk -F '\t' '$2 != "" && $2 == $4 && $2 != $3 { ok = 1 } END { exit !ok }' <<<"$token_self"; then
    report 0 "$l_shell_nc"
  else
    report 1 "$l_shell_nc" "this shell's row (pid, census_token, ps_token, bulk join): ${token_self:-none}"
  fi
  harness_line_mutant "$SRC" "$TMP/token-bulk-mutant.sh" \
    '    $tok{$p} = defined $f[19] ? $f[19] : "";' '    $tok{$p} = defined $f[20] ? $f[20] : "";' \
    '  $ENV{TZ} = "UTC";' '  $ENV{TZ} = "UTC-13";' ||
    { harness_abandon "the bulk join's two renderings could not be changed in a copy of $SRC; the mutant is broken"; return; }
  token_diff "$TMP/token-bulk-mutant.sh"
  if awk -F '\t' '$2 != "" && $2 == $3 && $2 != $4 { ok = 1 } END { exit !ok }' <<<"$token_self"; then
    report 0 "$l_bulk_nc"
  else
    report 1 "$l_bulk_nc" "this shell's row (pid, census_token, ps_token, bulk join): ${token_self:-none}"
  fi
fi
# Every line that reads a start time, by the two things a token is made of:
# stat's starttime (census_token, ps_token, the chain's table) and an lstart
# (census_token, lock_census's table, ps_token, the chain's table).
local tok_stat tok_lstart
tok_stat=$(grep -c -F '$f[19] :' "$SRC")
tok_lstart=$(grep -c -E '^[^#]*lstart=' "$SRC")
if [ "$tok_stat" = 3 ] && [ "$tok_lstart" = 4 ]; then
  report 0 "$l_only"
else
  report 1 "$l_only" "$tok_stat line(s) render stat's starttime (want 3), $tok_lstart an lstart (want 4): $(grep -n -E '\$f\[19\] :|^[^#]*lstart=' "$SRC" | cut -c1-90 | tr '\n' ';')"
fi
}
harness_leg_run '101: one rendering of a start token #stop' leg_101

shared_through repeat_root
# Read-only query contract: no state store, no first run, and no lock file yet.
# The fixture root (not the caller's cwd) owns all omitted-RUN queries.
# Uses query_refusal_matches (defined above leg 8) for both real and control checks.
query_refused() { # REASON; query_rc/query_out/query-error are the real result
  if query_refusal_matches "$query_control_rc" "$query_control_out" "$TMP/query-unrelated-error" "$1"; then
    report 1 "negative control: query refusal rejects unrelated exit 2: $1"
    return 1
  fi
  report 0 "negative control: query refusal rejects unrelated exit 2: $1"
  query_refusal_matches "$query_rc" "$query_out" "$TMP/query-error" "$1"
}
leg_39() {
cat >"$TMP/query-unrelated" <<'STUB'
#!/bin/bash
echo 'unrelated refusal control' >&2
exit 2
STUB
chmod +x "$TMP/query-unrelated"
# Cache the fixed subject's result; every reason still exercises the predicate.
query_control_rc=0
query_control_out=$("$TMP/query-unrelated" 2>"$TMP/query-unrelated-error") || query_control_rc=$?
if [ "$query_control_rc" != 2 ] || [ -n "$query_control_out" ] \
   || ! grep -qxF 'unrelated refusal control' "$TMP/query-unrelated-error"; then
  report 1 'negative control: unrelated query subject ran' "exit $query_control_rc; $query_control_out"
  return
fi
report 0 'negative control: unrelated query subject ran'
query_runs=$TMP/query-state/runs
query_expected=$(cd "$TMP" && pwd -P)/query-state/runs
query() {
  OCANNL_TOOL_TEST_RUNS=$query_runs "$repeat_root/tools/test-run.sh" "$@"
}
query_rc=0
query_out=$(query paths runs) || query_rc=$?
query_wt=$(query paths worktree)
query_lock=$(query paths lock)
query_owner=$(query paths owner)
query_last=$(query paths last)
query_idle=$(query lock-status) || query_rc=$?
if [ "$query_rc" = 0 ] && [ "$query_out" = "$query_expected" ] \
   && [ "$query_wt" = "$(cd "$repeat_root" && pwd -P)" ] \
   && [ "$query_idle" = idle ] && [ ! -e "$TMP/query-state" ] \
   && [ -n "$query_lock" ] && [ -n "$query_owner" ] && [ -n "$query_last" ]; then
  report 0 "queries: absent state resolves physically without creating files"
else
  report 1 "queries: absent state resolves physically without creating files" \
    "rc=$query_rc runs=$query_out worktree=$query_wt lock=$query_lock idle=$query_idle"
fi
query_bad=
for args in 'paths' 'paths bogus' 'paths lock last extra' 'paths run' \
            'paths run missing' 'paths lock missing' 'lock-status last' \
            'lock-status last extra'; do
  case $args in
    paths | 'paths lock last extra') query_reason='usage: paths FIELD [RUN|last]' ;;
    'paths bogus') query_reason='unknown path field: bogus (run, executed, worktree, runs, lock, owner, last)' ;;
    'paths run' | 'lock-status last') query_reason='no runs recorded for this worktree' ;;
    'paths run missing' | 'paths lock missing') query_reason="no such run: missing (neither a directory nor an entry under $query_expected)" ;;
    'lock-status last extra') query_reason='usage: lock-status [RUN|last]' ;;
  esac
  query_out=$(query $args 2>"$TMP/query-error")
  query_rc=$?
  if ! query_refused "$query_reason"; then
    query_bad="$args: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
  fi
done
if [ -z "$query_bad" ] && [ ! -e "$TMP/query-state" ]; then
  report 0 "queries: malformed arguments and missing runs fail without state mutation"
else
  report 1 "queries: malformed arguments and missing runs fail without state mutation" "$query_bad"
fi

# Three or more leading slashes are a local root, not a UNC host/share.
query_slash_root=ocannl-query-slashes-${TMP##*/}
query_out=$(OCANNL_TOOL_TEST_RUNS="///$query_slash_root/runs" \
  "$repeat_root/tools/test-run.sh" paths runs)
query_rc=$?
query_root=$(cd / && pwd -P)
if [ "$query_rc" = 0 ] && [ "$query_out" = "${query_root%/}/$query_slash_root/runs" ] \
   && [ ! -e "/$query_slash_root" ]; then
  report 0 "queries: redundant leading slashes preserve the local root without writes"
else
  report 1 "queries: redundant leading slashes preserve the local root without writes" \
    "rc=$query_rc runs=$query_out root=$query_root"
fi

case $(uname -s) in
  MSYS* | MINGW*) skip "queries: double slashes preserve the POSIX local root without writes" "Windows reserves UNC roots" ;;
  *)
    query_out=$(OCANNL_TOOL_TEST_RUNS="//$query_slash_root/runs" \
      "$repeat_root/tools/test-run.sh" paths runs)
    query_rc=$?
    if [ "$query_rc" = 0 ] && [ "$query_out" = "${query_root%/}/$query_slash_root/runs" ] \
       && [ ! -e "/$query_slash_root" ]; then
      report 0 "queries: double slashes preserve the POSIX local root without writes"
    else
      report 1 "queries: double slashes preserve the POSIX local root without writes" "rc=$query_rc runs=$query_out"
    fi ;;
esac

query_bad=
for query_break in $'\n' $'\r'; do
  query_break_root=$TMP/query-break${query_break}root
  for query_command in 'paths runs' 'lock-status'; do
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_break_root" \
      "$repeat_root/tools/test-run.sh" $query_command 2>"$TMP/query-error")
    query_rc=$?
    if [ "$query_rc" != 2 ] || [ -n "$query_out" ] \
       || ! grep -q 'single-line paths' "$TMP/query-error" \
       || [ -e "$query_break_root" ]; then
      query_bad="$query_command: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
    fi
  done
  [ -z "$query_bad" ] || break
done
if [ -z "$query_bad" ]; then
  report 0 "queries: CR and LF roots fail loudly without state writes"
else
  report 1 "queries: CR and LF roots fail loudly without state writes" "$query_bad"
fi

# A competing CDPATH location must neither redirect the identity nor leak cd's
# announcement into the one-path stdout contract.
mkdir -p "$repeat_root/query-relative" "$TMP/query-cdpath/query-relative"
query_out=$(CDPATH="$TMP/query-cdpath" OCANNL_TOOL_TEST_RUNS=query-relative/missing \
  "$repeat_root/tools/test-run.sh" paths runs)
query_rc=$?
if [ "$query_rc" = 0 ] && [ "$query_out" = "$query_wt/query-relative/missing" ] \
   && [ ! -e "$repeat_root/query-relative/missing" ] \
   && [ ! -e "$TMP/query-cdpath/query-relative/missing" ]; then
  report 0 "queries: CDPATH cannot redirect relative state roots or add stdout"
else
  report 1 "queries: CDPATH cannot redirect relative state roots or add stdout" \
    "rc=$query_rc runs=$query_out"
fi

# Physical normalization must agree with launch even when the caller uses a
# symlinked script or state root. MSYS may copy rather than create a symlink.
ln -s "$repeat_root" "$TMP/query-repo-link" 2>/dev/null
ln -s "$repeat_root" "$TMP/query-state-link" 2>/dev/null
if [ -L "$TMP/query-repo-link" ] && [ -L "$TMP/query-state-link" ]; then
  query_out=$(OCANNL_TOOL_TEST_RUNS="$TMP/query-state-link/nonexistent/runs" \
    "$TMP/query-repo-link/tools/test-run.sh" paths runs)
  query_rc=$?
  if [ "$query_rc" = 0 ] && [ "$query_out" = "$query_wt/nonexistent/runs" ] \
     && [ ! -e "$repeat_root/nonexistent" ]; then
    report 0 "queries: symlink spellings identify the same physical worktree and state root"
  else
    report 1 "queries: symlink spellings identify the same physical worktree and state root" \
      "rc=$query_rc runs=$query_out expected=$query_wt/nonexistent/runs"
  fi
else
  skip "queries: symlink spellings identify the same physical worktree and state root" \
    "native symlinks unavailable"
fi

# Missing children of a symlink/.. prefix can differ between logical cd and
# mkdir's physical traversal. Refuse that prediction, but accept a resolved root.
mkdir -p "$TMP/query-parent-outside/child"
ln -s "$TMP/query-parent-outside/child" "$repeat_root/query-parent-link" 2>/dev/null
if [ -L "$repeat_root/query-parent-link" ]; then
  query_bad=
  for query_command in 'paths runs' 'lock-status'; do
    query_out=$(OCANNL_TOOL_TEST_RUNS=query-parent-link/../fresh \
      "$repeat_root/tools/test-run.sh" $query_command 2>"$TMP/query-error")
    query_rc=$?
    if ! query_refused "cannot resolve missing state path with ambiguous symlink parent traversal"; then
      query_bad="$query_command: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
    fi
  done
  [ ! -e "$TMP/query-parent-outside/fresh" ] && [ ! -e "$repeat_root/fresh" ] || query_bad="query created state"
  mkdir "$TMP/query-parent-outside/fresh"
  query_out=$(OCANNL_TOOL_TEST_RUNS=query-parent-link/../fresh \
    "$repeat_root/tools/test-run.sh" paths runs)
  query_rc=$?
  query_want=$(cd "$repeat_root" && cd query-parent-link/../fresh && pwd -P)
  if [ -z "$query_bad" ] && [ "$query_rc" = 0 ] && [ "$query_out" = "$query_want" ]; then
    report 0 "queries: ambiguous missing symlink parents refuse while resolved paths match launch"
  else
    report 1 "queries: ambiguous missing symlink parents refuse while resolved paths match launch" "$query_bad rc=$query_rc output=$query_out expected=$query_want"
  fi
else
  skip "queries: ambiguous missing symlink parents refuse while resolved paths match launch" "native symlinks unavailable"
fi

# A plain symlink name can hide a physical path ending in LF. Refuse it
# before command substitution trims that character into a different path.
case $(uname -s) in MSYS* | MINGW*) query_line_paths=0 ;; *) query_line_paths=1 ;; esac
if [ "$query_line_paths" = 1 ] && [ -L "$TMP/query-state-link" ]; then
  query_line_target=$TMP/query-physical$'\n'
  mkdir "$query_line_target"
  ln -s "$query_line_target" "$TMP/query-line-link"
  query_out=$(OCANNL_TOOL_TEST_RUNS="$TMP/query-line-link" \
    "$repeat_root/tools/test-run.sh" paths runs 2>"$TMP/query-error")
  query_rc=$?
  if [ "$query_rc" = 2 ] && [ -z "$query_out" ] \
     && grep -q 'single-line paths' "$TMP/query-error"; then
    report 0 "queries: physical line breaks behind symlinks are refused before capture"
  else
    report 1 "queries: physical line breaks behind symlinks are refused before capture" "rc=$query_rc runs=$query_out"
  fi
else
  skip "queries: physical line breaks behind symlinks are refused before capture" "requires POSIX symlink filenames"
fi

# Exercise UNC preservation portably: the launch shell's physical-prefix
# reader reports a network root. The query must retain that exact prefix,
# not run it through a separate filesystem grammar that collapses // to /.
query_unc_root=$TMP/query-unc
mkdir "$query_unc_root"
query_unc_root=$(cd "$query_unc_root" && pwd -P)
cat >"$TMP/query-unc-env" <<'EOF'
pwd() {
  if [ "$PWD" = "$QUERY_TEST_UNC_ROOT" ]; then printf '//query-host/share\n';
  else builtin pwd "$@"; fi
}
EOF
query_out=$(BASH_ENV="$TMP/query-unc-env" QUERY_TEST_UNC_ROOT="$query_unc_root" \
  OCANNL_TOOL_TEST_RUNS="$query_unc_root/missing/runs" \
  "$repeat_root/tools/test-run.sh" paths runs)
query_rc=$?
if [ "$query_rc" = 0 ] && [ "$query_out" = //query-host/share/missing/runs ] \
   && [ ! -e "$query_unc_root/missing" ]; then
  report 0 "queries: the launch shell's UNC prefix survives missing-suffix normalization"
else
  report 1 "queries: the launch shell's UNC prefix survives missing-suffix normalization" \
    "rc=$query_rc runs=$query_out"
fi

# Parent traversal is resolved only by the filesystem, never by a second
# path grammar. Test both sides for local and shell-reported UNC prefixes.
mkdir "$query_unc_root/existing"
for query_style in local unc; do
  query_env=$TMP/query-empty-env
  : >"$query_env"
  [ "$query_style" != unc ] || query_env=$TMP/query-unc-env
  query_want=$query_unc_root/runs
  [ "$query_style" != unc ] || query_want=//query-host/share/runs
  query_good=$(BASH_ENV="$query_env" QUERY_TEST_UNC_ROOT="$query_unc_root" \
    OCANNL_TOOL_TEST_RUNS="$query_unc_root/existing/../runs" \
    "$repeat_root/tools/test-run.sh" paths runs)
  query_good_rc=$?
  query_bad=
  for query_command in 'paths runs' 'lock-status'; do
    query_out=$(BASH_ENV="$query_env" QUERY_TEST_UNC_ROOT="$query_unc_root" \
      OCANNL_TOOL_TEST_RUNS="$query_unc_root/missing/../../target" \
      "$repeat_root/tools/test-run.sh" $query_command 2>"$TMP/query-error")
    query_rc=$?
    if [ "$query_rc" != 2 ] || [ -n "$query_out" ] \
       || ! grep -q 'missing state path containing ..' "$TMP/query-error"; then
      query_bad="$query_command: rc=$query_rc runs=$query_out"; break
    fi
  done
  if [ "$query_good_rc" = 0 ] && [ "$query_good" = "$query_want" ] \
     && [ -z "$query_bad" ] && [ ! -e "$query_unc_root/missing" ] \
     && [ ! -e "$query_unc_root/runs" ] && [ ! -e "$TMP/target" ]; then
    report 0 "queries: $query_style existing parent traversal resolves; missing traversal refuses without writes"
  else
    report 1 "queries: $query_style existing parent traversal resolves; missing traversal refuses without writes" \
      "resolved=$query_good_rc:$query_good expected=$query_want $query_bad"
  fi
done

# MSYS accepts both /c/... and C:/... at launch. Its Perl File::Spec does
# not necessarily share that interpretation, so compare both against Bash.
case $(uname -s) in
  MSYS* | MINGW*)
    # Reach the drive root itself, not just an existing temporary prefix.
    query_drive=$(cygpath -m "$TMP")
    query_drive=${query_drive%%/*}/
    query_drive_physical=$(cd "$query_drive" && pwd -P)
    query_drive_runs=${query_drive}ocannl-query-root-${TMP##*/}
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_drive_runs" "$repeat_root/tools/test-run.sh" paths runs)
    query_rc=$?
    if [ "$query_rc" = 0 ] && [ "$query_out" = "$query_drive_physical/ocannl-query-root-${TMP##*/}" ] \
       && [ ! -e "$query_drive_runs" ]; then
      report 0 "queries: missing state directly below a drive root matches the launch shell without writes"
    else
      report 1 "queries: missing state directly below a drive root matches the launch shell without writes" \
        "rc=$query_rc runs=$query_out root=$query_drive_physical"
    fi
    query_native=$(cygpath -m "$query_expected")
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_native" "$repeat_root/tools/test-run.sh" paths runs)
    query_rc=$?
    if [ "$query_rc" = 0 ] && [ "$query_out" = "$query_expected" ] \
       && [ ! -e "$TMP/query-state" ]; then
      report 0 "queries: absent Windows drive spelling matches the launch shell"
    else
      report 1 "queries: absent Windows drive spelling matches the launch shell" \
        "rc=$query_rc runs=$query_out expected=$query_expected"
    fi
    query_native=$(cygpath -m "$query_unc_root")
    query_good=$(OCANNL_TOOL_TEST_RUNS="$query_native/existing/../runs" \
      "$repeat_root/tools/test-run.sh" paths runs)
    query_good_rc=$?
    # Native C:/ paths resolve missing/.. through Windows before Bash cd.
    # Match that actual launch-shell identity, not POSIX lexical semantics.
    query_native_parent=$(cd "$query_native/missing/.." && pwd -P)
    query_native_parent_rc=$?
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_native/missing/../runs" \
      "$repeat_root/tools/test-run.sh" paths runs)
    query_rc=$?
    if [ "$query_good_rc" = 0 ] && [ "$query_good" = "$query_unc_root/runs" ] \
       && [ "$query_native_parent_rc" = 0 ] && [ "$query_rc" = 0 ] \
       && [ "$query_out" = "$query_native_parent/runs" ] \
       && [ ! -e "$query_unc_root/missing" ] && [ ! -e "$query_unc_root/runs" ]; then
      report 0 "queries: drive parent traversal matches the native launch shell without writes"
    else
      report 1 "queries: drive parent traversal matches the native launch shell without writes" \
        "resolved=$query_good_rc:$query_good parent=$query_native_parent_rc:$query_native_parent runs=$query_rc:$query_out"
    fi
    ;;
  *) skip "queries: missing state directly below a drive root matches the launch shell without writes" "requires Windows drive paths"
     skip "queries: absent Windows drive spelling matches the launch shell" "requires Windows drive paths"
     skip "queries: drive parent traversal matches the native launch shell without writes" "requires Windows drive paths" ;;
esac

# The pointer returned by paths last must feed the SAME resolver as status and
# stop; the published fixture has deliberately no live pid and no verdict.
mkdir -p "$query_expected/fixture"
query_runs=$query_expected
query_dir=$query_expected/fixture
printf 'fixture\n' >"$query_dir/cmd"
printf '0\n' >"$query_dir/cap"
printf '%s\n' "$query_wt" >"$query_dir/wt"
printf '%s\n' "$query_runs" >"$query_dir/runs"
printf '%s\n' "$query_dir" >"$query_last"
case $(uname -s) in
  MSYS* | MINGW*)
    query_native=$(cygpath -m "$query_runs")
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_native" "$repeat_root/tools/test-run.sh" paths runs)
    query_rc=$?
    if [ "$query_rc" = 0 ] && [ "$query_out" = "$(cd "$query_native" && pwd -P)" ]; then
      report 0 "queries: existing Windows drive spelling matches the launch shell"
    else
      report 1 "queries: existing Windows drive spelling matches the launch shell" \
        "rc=$query_rc runs=$query_out"
    fi
    ;;
  *) skip "queries: existing Windows drive spelling matches the launch shell" "requires Windows drive paths" ;;
esac
query_bad=
for ref in last fixture "$query_dir"; do
  [ "$(query paths run "$ref")" = "$query_dir" ] \
    && [ "$(query paths lock "$ref")" = "$query_lock" ] \
    && [ "$(query paths owner "$ref")" = "$query_owner" ] \
    && [ "$(query paths worktree "$ref")" = "$query_wt" ] \
    && [ "$(query paths runs "$ref")" = "$query_runs" ] \
    && [ "$(query paths last "$ref")" = "$query_last" ] \
    || query_bad="$ref did not resolve the published fixture"
done
query_out=$(query lock-status last); query_rc=$?
if [ -z "$query_bad" ] && [ "$query_rc" = 0 ] && [ "$query_out" = idle ] \
   && [ ! -e "$query_lock" ] && [ ! -e "$query_owner" ]; then
  report 0 "queries: last, bare id and absolute run share recorded paths without creating locks"
else
  report 1 "queries: last, bare id and absolute run share recorded paths without creating locks" "$query_bad"
fi

# Absolute references remain useful after the caller's ambient root changes.
# Omitted and bare-id references still require that current root to be valid.
printf 'not a directory\n' >"$TMP/query-ambient-file"
query_bad=
for query_ambient in "$TMP/query-ambient-file" "$TMP/query-ambient-missing/../runs"; do
  for field in run worktree runs lock owner last; do
    case $field in
      run) query_want=$query_dir ;; worktree) query_want=$query_wt ;;
      runs) query_want=$query_runs ;; lock) query_want=$query_lock ;;
      owner) query_want=$query_owner ;; last) query_want=$query_last ;;
    esac
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_ambient" \
      "$repeat_root/tools/test-run.sh" paths "$field" "$query_dir" 2>"$TMP/query-error")
    query_rc=$?
    if [ "$query_rc" != 0 ] || [ "$query_out" != "$query_want" ]; then
      query_bad="$field: rc=$query_rc output=$query_out expected=$query_want"; break
    fi
  done
  query_out=$(OCANNL_TOOL_TEST_RUNS="$query_ambient" \
    "$repeat_root/tools/test-run.sh" lock-status "$query_dir" 2>"$TMP/query-error")
  query_rc=$?
  [ "$query_rc" = 0 ] && [ "$query_out" = idle ] || query_bad="lock-status: $query_rc:$query_out"
  case $query_ambient in
    "$TMP/query-ambient-file") query_reason="not a directory: $query_ambient" ;;
    "$TMP/query-ambient-missing/../runs")
      query_reason="cannot resolve missing state path containing ..: $query_ambient" ;;
  esac
  for query_command in 'paths runs' 'paths runs fixture' 'lock-status'; do
    query_out=$(OCANNL_TOOL_TEST_RUNS="$query_ambient" \
      "$repeat_root/tools/test-run.sh" $query_command 2>"$TMP/query-error")
    query_rc=$?
    if ! query_refused "$query_reason"; then
      query_bad="$query_command: rc=$query_rc stdout=$query_out stderr=$(cat "$TMP/query-error")"
      break
    fi
  done
  [ -z "$query_bad" ] || break
done
if [ -z "$query_bad" ] && [ -f "$TMP/query-ambient-file" ] \
   && [ ! -e "$TMP/query-ambient-missing" ] && [ ! -e "$query_lock" ]; then
  report 0 "queries: absolute runs ignore unrelated ambient state while current references validate it"
else
  report 1 "queries: absolute runs ignore unrelated ambient state while current references validate it" "$query_bad"
fi

# A missing absolute reference must not select a matching state-root suffix.
query_missing_absolute=/ocannl-query-missing-$$
mkdir -p "$query_runs/$query_missing_absolute"
cp "$query_dir/cmd" "$query_dir/cap" "$query_dir/wt" "$query_dir/runs" "$query_runs/$query_missing_absolute/"
query_bad=
for query_command in 'paths run' 'paths lock' 'lock-status'; do
  query_out=$(query $query_command "$query_missing_absolute" 2>"$TMP/query-error")
  query_rc=$?
  if ! query_refused "no such run: $query_missing_absolute"; then
    query_bad="$query_command: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
  fi
done
if [ -z "$query_bad" ] && [ ! -e "$query_missing_absolute" ] && [ ! -e "$query_lock" ]; then
  report 0 "queries: missing absolute references never fall back under the state root"
else
  report 1 "queries: missing absolute references never fall back under the state root" "$query_bad"
fi

# Explicit references use the same host-absolute grammar as recorded paths.
case $(uname -s) in
  MSYS* | MINGW*) query_drive_ref=$(cygpath -m "$query_dir"); query_drive_ref_rc=0 ;;
  *)
    query_drive_ref=C:/fixture
    mkdir -p "$repeat_root/$query_drive_ref"
    cp "$query_dir/cmd" "$query_dir/cap" "$query_dir/wt" "$query_dir/runs" "$repeat_root/$query_drive_ref/"
    query_drive_ref_rc=2 ;;
esac
query_out=$(env -u HOME -u OCANNL_TOOL_TEST_RUNS \
  "$repeat_root/tools/test-run.sh" paths run "$query_drive_ref" 2>"$TMP/query-error")
query_rc=$?
query_drive_lock=$(env -u HOME -u OCANNL_TOOL_TEST_RUNS \
  "$repeat_root/tools/test-run.sh" lock-status "$query_drive_ref" 2>"$TMP/query-error")
query_drive_lock_rc=$?
query_bad=
[ "$query_rc" = "$query_drive_ref_rc" ] && [ "$query_drive_lock_rc" = "$query_drive_ref_rc" ] || query_bad="rc=$query_rc lock=$query_drive_lock_rc"
if [ "$query_drive_ref_rc" = 0 ]; then
  [ "$query_out" = "$query_dir" ] && [ "$query_drive_lock" = idle ] || query_bad="native reference changed identity"
else
  [ -z "$query_out" ] && [ -z "$query_drive_lock" ] || query_bad="relative reference bypassed current state"
  [ "$(query paths run "$query_drive_ref")" = "$query_wt/$query_drive_ref" ] || query_bad="relative reference no longer resolves with valid state"
fi
if [ -z "$query_bad" ] && [ ! -e "$query_lock" ]; then
  report 0 "queries: explicit drive references follow host absolute-path semantics"
else
  report 1 "queries: explicit drive references follow host absolute-path semantics" "$query_bad"
fi

query_out=$(env -u HOME -u OCANNL_TOOL_TEST_RUNS \
  "$repeat_root/tools/test-run.sh" paths runs "$query_dir" 2>"$TMP/query-error")
query_rc=$?
query_home_lock=$(env -u HOME -u OCANNL_TOOL_TEST_RUNS \
  "$repeat_root/tools/test-run.sh" lock-status "$query_dir" 2>"$TMP/query-error")
query_home_lock_rc=$?
query_home_current=$(env -u HOME -u OCANNL_TOOL_TEST_RUNS \
  "$repeat_root/tools/test-run.sh" paths runs 2>"$TMP/query-error")
query_home_current_rc=$?
if [ "$query_rc" = 0 ] && [ "$query_out" = "$query_runs" ] \
   && [ "$query_home_lock_rc" = 0 ] && [ "$query_home_lock" = idle ] \
   && [ "$query_home_current_rc" = 2 ] && [ -z "$query_home_current" ] \
   && [ ! -e "$query_lock" ]; then
  report 0 "queries: HOME is required only when its current-root default is used"
else
  report 1 "queries: HOME is required only when its current-root default is used" \
    "runs=$query_rc:$query_out lock=$query_home_lock_rc:$query_home_lock current=$query_home_current_rc:$query_home_current"
fi

# A held lock needs no process metadata to be reported held. Run the holder
# synchronously; Perl closes its nonstandard descriptors when execing the query.
query_out=$(perl -MFcntl=:flock -e '
  open my $fh, ">>", $ARGV[0] or die $!;
  flock($fh, LOCK_EX | LOCK_NB) or die $!;
  system @ARGV[1..$#ARGV];
  exit($? >> 8);
' "$query_lock" env OCANNL_TOOL_TEST_RUNS="$query_runs" \
  "$repeat_root/tools/test-run.sh" lock-status last)
query_rc=$?
query_after=$(query lock-status); query_after_rc=$?
if [ "$query_rc" = 3 ] && [ "$query_out" = held ] \
   && [ "$query_after_rc" = 0 ] && [ "$query_after" = idle ] \
   && [ ! -s "$query_lock" ]; then
  report 0 "queries: occupied and released locks have distinct statuses without writes"
else
  report 1 "queries: occupied and released locks have distinct statuses without writes" \
    "held=$query_rc:$query_out released=$query_after_rc:$query_after"
fi
rm "$query_lock"
mkdir "$query_lock"
query_out=$(query lock-status 2>"$TMP/query-error"); query_rc=$?
if query_refused "cannot inspect worktree lock" && [ -d "$query_lock" ]; then
  report 0 "queries: an uninspectable lock is an error, never idle"
else
  report 1 "queries: an uninspectable lock is an error, never idle" "rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"
fi
rmdir "$query_lock"
# Drive-form records are absolute only on Windows. Both recorded path fields
# follow host semantics rather than accepting a foreign relative spelling.
query_bad=
for query_record_field in wt runs; do
  case $query_record_field in wt) query_record_path=$query_wt; query_field=worktree ;; runs) query_record_path=$query_runs; query_field=runs ;; esac
  case $(uname -s) in
    MSYS* | MINGW*) query_drive_record=$(cygpath -m "$query_record_path"); query_drive_rc=0 ;;
    *) query_drive_record=C:/foreign-state; query_drive_rc=2 ;;
  esac
  printf '%s\n' "$query_drive_record" >"$query_dir/$query_record_field"
  query_out=$(query paths "$query_field" "$query_dir" 2>"$TMP/query-error")
  query_rc=$?
  query_drive_lock=$(query lock-status "$query_dir" 2>"$TMP/query-error")
  query_drive_lock_rc=$?
  if [ "$query_rc" != "$query_drive_rc" ] || [ "$query_drive_lock_rc" != "$query_drive_rc" ]; then
    query_bad="$query_record_field: path=$query_rc:$query_out lock=$query_drive_lock_rc:$query_drive_lock"
  elif [ "$query_drive_rc" = 0 ]; then
    [ "$query_out" = "$query_drive_record" ] && [ "$query_drive_lock" = idle ] || query_bad="native record changed identity"
  else
    [ -z "$query_out" ] && [ -z "$query_drive_lock" ] || query_bad="foreign record produced output"
  fi
  printf '%s\n' "$query_record_path" >"$query_dir/$query_record_field"
  [ -z "$query_bad" ] || break
done
if [ -z "$query_bad" ] && [ ! -e "$query_lock" ]; then
  report 0 "queries: recorded drive paths follow host absolute-path semantics"
else
  report 1 "queries: recorded drive paths follow host absolute-path semantics" "$query_bad"
fi

# Missing or malformed runs metadata is an error.
query_bad=
for query_metadata in missing empty relative multiline directory trailing_blank unterminated nul; do
  rm -f "$query_dir/runs"
  case $query_metadata in
    missing) ;;
    empty) : >"$query_dir/runs" ;;
    relative) printf 'relative/runs\n' >"$query_dir/runs" ;;
    multiline) printf '%s\nextra\n' "$query_runs" >"$query_dir/runs" ;;
    directory) mkdir "$query_dir/runs" ;;
    trailing_blank) printf '%s\n\n' "$query_runs" >"$query_dir/runs" ;;
    unterminated) printf '%s' "$query_runs" >"$query_dir/runs" ;;
    nul) printf '%s\000\n' "$query_runs" >"$query_dir/runs" ;;
  esac
  for query_ref in last "$query_dir"; do
    for query_command in 'paths run' 'paths executed' 'paths runs' 'paths lock' 'lock-status'; do
      query_out=$(query $query_command "$query_ref" 2>"$TMP/query-error")
      query_rc=$?
      if ! query_refused "run has unavailable or invalid path metadata: $query_dir"; then
        query_bad="$query_metadata $query_command $query_ref: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
      fi
    done
    [ -z "$query_bad" ] || break
  done
  [ ! -d "$query_dir/runs" ] || rmdir "$query_dir/runs"
  [ -z "$query_bad" ] || break
done
if [ -z "$query_bad" ] && [ ! -e "$query_lock" ] && [ ! -e "$query_owner" ]; then
  report 0 "queries: missing or malformed state metadata is refused"
else
  report 1 "queries: missing or malformed state metadata is refused" "$query_bad"
fi
printf '%s\n' "$query_runs" >"$query_dir/runs"

# The regular last pointer is a record too; shell capture must not repair it.
query_bad=
for query_pointer_kind in trailing_blank unterminated; do
  case $query_pointer_kind in
    trailing_blank) printf '%s\n\n' "$query_dir" >"$query_last" ;;
    unterminated) printf '%s' "$query_dir" >"$query_last" ;;
  esac
  for query_command in 'paths run' 'paths runs' 'lock-status'; do
    query_out=$(query $query_command last 2>"$TMP/query-error")
    query_rc=$?
    if ! query_refused "no runs recorded for this worktree"; then
      query_bad="$query_pointer_kind $query_command: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
    fi
  done
  [ -z "$query_bad" ] || break
done
printf '%s\n' "$query_dir" >"$query_last"
if [ -z "$query_bad" ] && [ "$(query paths run last)" = "$query_dir" ] \
   && [ "$(query lock-status last)" = idle ] && [ ! -e "$query_lock" ]; then
  report 0 "queries: last pointer records are validated before capture"
else
  report 1 "queries: last pointer records are validated before capture" "$query_bad"
fi

# A copied directory at LAST is not a legacy symlink or a regular pointer.
rm "$query_last"
mkdir "$query_last"
cp "$query_dir/cmd" "$query_dir/cap" "$query_dir/wt" "$query_dir/runs" "$query_last/"
query_bad=
for query_command in 'paths run' 'paths lock' 'lock-status'; do
  query_out=$(query $query_command last 2>"$TMP/query-error")
  query_rc=$?
  if ! query_refused "no runs recorded for this worktree"; then
    query_bad="$query_command: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
  fi
done
if [ -z "$query_bad" ] && [ -d "$query_last" ] && [ ! -e "$query_lock" ]; then
  report 0 "queries: a directory at the last pointer is refused without mutation"
else
  report 1 "queries: a directory at the last pointer is refused without mutation" "$query_bad"
fi
rm "$query_last/cmd" "$query_last/cap" "$query_last/wt" "$query_last/runs"
rmdir "$query_last"
printf '%s\n' "$query_dir" >"$query_last"

# Legacy pointer symlinks must preserve physical identity before capture too.
if [ "$query_line_paths" = 1 ] && [ -L "$TMP/query-state-link" ]; then
  query_bad=
  query_pointer_target=$query_dir$'\n'
  mkdir "$query_pointer_target"
  rm "$query_last"
  ln -s "$query_pointer_target" "$query_last"
  for query_command in 'paths run' 'paths lock' 'lock-status'; do
    query_out=$(query $query_command last 2>"$TMP/query-error")
    query_rc=$?
    if ! query_refused "no runs recorded for this worktree"; then
      query_bad="$query_command: rc=$query_rc output=$query_out stderr=$(cat "$TMP/query-error")"; break
    fi
  done
  [ -L "$query_last" ] || query_bad="query replaced the legacy pointer"
  rm "$query_last"
  ln -s "$query_dir" "$query_last"
  if [ -z "$query_bad" ] && [ "$(query paths run last)" = "$query_dir" ] \
     && [ "$(query lock-status last)" = idle ] && [ -L "$query_last" ] \
     && [ ! -e "$query_lock" ]; then
    report 0 "queries: legacy pointer symlinks retain physical identity before capture"
  else
    report 1 "queries: legacy pointer symlinks retain physical identity before capture" "$query_bad"
  fi
  rm "$query_last"
  printf '%s\n' "$query_dir" >"$query_last"
else
  skip "queries: legacy pointer symlinks retain physical identity before capture" "requires POSIX symlink filenames"
fi
}
harness_leg_run '39: read-only paths and lock-status queries #queries' leg_39

test_run_close
