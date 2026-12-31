#!/usr/bin/env bash
# Tests for tools/test-run.sh: `wait last` and `status last` beside launches still in flight
# and sibling worktrees.
#
#   tools/test-test-run-last.sh          # run every leg of this member
#   tools/test-test-run-last.sh --keep   # keep the temp dir for inspection
#   tools/test-test-run-last.sh --only '^99:'   # only the legs whose names match
#   tools/test-test-run-last.sh --subject FILE   # test FILE alone (working-tree siblings)
#   tools/test-test-run-last.sh --subject-rev REV   # test test-run.sh and its siblings from REV
#
# One member of the harness of tools/test-run.sh (gh-ocannl-2002), whose
# others `tools/test-test-run.sh --members` lists; that script runs them all,
# or the ones holding the legs an --only names. The conventions every member
# shares -- --subject, how a leg is named, gated and abandoned, what is tested
# and the fixtures the legs run against -- are tools/test-test-run-common.sh's
# header. Leg numbers are the harness's, not this file's: they stayed as they
# were when it was one file, so a member's are not consecutive.
#
# Readiness (99): fixture markers, the waiter's own queued sighting, run
# records, and owned process lifetime govern release and teardown. Poll limits
# fail the fixture if an event never arrives. Explicit wait budgets check the
# runner's timeout responses while the fixture holds the corresponding state.
# Shape-reading boundary (99b): only ps pid/ppid/exact command fields;
# no shell text, fleet source, or environments. This pins guardian/child
# topology while a fixture holds publication, not guardian signal handling.
# Readiness (99c): release the wrapper after its ready marker, then keep its
# parent from reaping until state Z and guardian exit have both been checked.
# Teardown asks the parent to reap, killing its own child if still running.
# The parent does the same at its deadline if the harness cannot signal it.
#
# Groups: #lifecycle (99, 99b, 99c, 105b, 105c), #queries (100), #hermetic (70).
#
# Legs:
#  99. `wait last` and `status last` follow a launch still in flight
#      (gh-ocannl-1830): one queued behind a wrapper that waits before it runs
#      this script (the fleet slot's `--wait-window`, stood in for) is `queued:`
#      (status 3) and a wait for it times out (124), never the previous run's
#      green verdict, which `wait RUN` still reads by name; released, the wait
#      follows it to its own red verdict. One that ends without publishing (its
#      slot refused) is refused (`unpublished:`, wait 2, status 1) until a run
#      publishes, and so is one seen queued behind a live run. A run's own
#      chain alive after its verdict is no launch in flight, a later run
#      published or not; with its `launchers` record emptied it is (the
#      negative control). A launch published before its supervisor
#      recorded itself is no launch to come, and its verdict is not refused
#      afterwards. A launch queued behind a run that died without a verdict
#      is followed, never answered with that death. A launcher past its `cd`
#      to the root (`cd tools && bash ./test-run.sh run`) is still a launch. A
#      shell that execs a slot wrapper for its next launch after its run is a
#      launch to come, and a script path holding a space still names its
#      worktree. A queued prepush is a launch, a queued `prepush --list` is
#      not, and a launch behind `timeout -k 5 60`, `env -u X` or `nice -n 5`
#      is one. A detached wrapper and its guardian (both orphans of parent 1,
#      one argv) are one launch, a later one with that argv after the first
#      run's verdict is another, and a `--` inside a `-c` string is no
#      separator. The wrappers are the fleet's exec-argv shape (`q-slot.sh ... --
#      CMD`): a `-c` string is never parsed. The slot this script takes itself is taken after
#      publication: a run waiting for it is `last`, live, and its wait times
#      out on it.
#  99b. Real fleet --bg: queued status, wait through publication to red, then
#      its own verdict without unpublished; compare guardian/child topology
#      to q-slot, with a guardian-free negative control. Skips off fleet/CI.
#  99c. The stand-in guardian exits even while its wrapper remains a zombie.
# 100. every `last` lookup stays in its own worktree: beside a sibling's newer
#      red run in the same state root, `wait last`, `status last` and `paths
#      run last` name the worktree's own, `list` lists only its runs (`--all`
#      lists the sibling's too, the control), a launch queued in the sibling
#      holds no wait here, and one queued there with the very argv of a
#      detached one queued here hides nothing here.
# 105b. two simultaneous unknown-directory fixtures identify their state roots
#      in exec argv: both see their own queued launch, an independent observer
#      sees neither. The former unqualified argv is the contamination control.
# 105c. a fake at the census/pointer seam publishes a completed repeat on
#      either side of the pointer read; its verdict is never marked queued.
#      The no-retry control covers the before seam. The after seam also pins
#      the sighting's mark on the first run, with an omitted-mark control.
#      Only the census and pointer are faked; follow_last and its mark readers
#      are extracted from the subject. The extraction allowlist is follow_last,
#      note_queued and queued_unpublished: an exact top-level function header
#      through the next unindented closing brace. No shell text or process
#      environment is interpreted by these fixtures or the production census.

# Preserve the caller's fleet choice before common makes ordinary fixtures hermetic.
last_fleet_worker=${OCANNL_TOOL_FLEET_WORKER-}
. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"

shared_through renamed_dune
# ---------------------------------------------------------------------------
# Legs 99-100: `last` is this worktree's, and a launch still in flight is not
# yet `last` (gh-ocannl-1830)
# ---------------------------------------------------------------------------
# A launch is published only once this script runs it, so one queued behind a
# wrapper that waits first -- `fleet-worker.sh execution slot --wait-window --
# tools/test-run.sh run ...`, waiting out a measurement or a slot -- left
# `wait last` answering with the previous run's verdict: a false green. The
# wrapper here is a bash that carries the launch's words in its argv, as the
# slot's Python does, and waits for a release file before it execs them. The
# previous run is green and the queued one red, so a stale answer is told from
# the right one by its exit status alone. Two fixture checkouts share one
# state root; their dune passes, or fails on `@red`.
shared_queued
# The other stand-in runs CMD first and then lives on, in a subshell, until
# RELEASE: the shape of a wrapper winding down after its batch.
q_linger_sh=$TMP/q-linger.sh
cat >"$q_linger_sh" <<'EOF'
#!/usr/bin/env bash
release=$1
shift 2
"$@" >/dev/null 2>&1
(: >"$release.ready"; while [ ! -e "$release" ]; do sleep .1; done)
EOF
chmod +x "$q_linger_sh"

q_zombie_release=$TMP/zombie.slot q_zombie_parent=
lifecycle_cleanup() {
  [ -n "$q_zombie_parent" ] || return 0
  local rc=0
  kill -USR1 "$q_zombie_parent" 2>/dev/null || :
  wait "$q_zombie_parent" || rc=$?
  q_zombie_parent=
  return "$rc"
}
q_is_zombie() { [ "$(pstate "$1")" = Z ]; }
q_guardian_ended() {
  # Observe the recorded guardian without using its own exit predicate.
  case $(pstate "$1") in
    Z) return 0 ;;
    '') ! kill -0 "$1" 2>/dev/null ;;
    *) return 1 ;;
  esac
}
leg_99c() {
  local label='the queued guardian exits while its wrapper is still unreaped'
  local wrapper guardian= detail=
  if [ "$have_state" = 0 ]; then
    skip "$label" "no way to read a process's state on this system"
    return
  fi
  # Bash can reap its background children before wait. This parent calls
  # waitpid only after the harness has checked the guardian.
  perl -MPOSIX=WNOHANG -e '
    my ($slot, $release) = @ARGV;
    my $reap = 0;
    $SIG{USR1} = sub { $reap = 1 };
    my $child = fork();
    die "fork: $!" unless defined $child;
    if (!$child) {
      exec "bash", $slot, $release, "refuse", "--";
      die "exec bash: $!";
    }
    # Leave time for the three bounded observations, even if no signal arrives.
    for (1..1000) {
      last if $reap;
      select undef, undef, undef, .1;
    }
    my $waited = waitpid($child, WNOHANG);
    my $status = $?;
    if ($waited == 0) {
      kill "KILL", $child;
      waitpid($child, 0);
    }
    exit !($reap && $waited == $child && $status == (75 << 8));
  ' "$q_slot" "$q_zombie_release" &
  q_zombie_parent=$!
  if ! q_until 30 test -s "$q_zombie_release.ready" ||
     ! read -r wrapper <"$q_zombie_release.ready" ||
     ! read -r guardian <"$q_zombie_release.guardian" || ! [[ $guardian =~ ^[1-9][0-9]*$ ]]; then
    guardian=
    detail='the wrapper never published its guardian and ready markers'
  elif q_guardian_ended "$guardian"; then
    detail='the guardian exited before the wrapper was released'
  elif ! touch "$q_zombie_release" || ! q_until 30 q_is_zombie "$wrapper"; then
    detail='the wrapper never reached state Z'
  elif ! q_until 30 q_guardian_ended "$guardian"; then
    detail='the guardian outlived its unreaped wrapper'
  elif ! q_is_zombie "$wrapper"; then
    detail='the wrapper was reaped before the guardian exited'
  fi
  lifecycle_cleanup || detail=${detail:-'the parent did not reap a wrapper that exited 75'}
  # A failed assertion can leave the guardian waiting for that reap.
  if [ -n "$detail" ]; then
    [ -z "$guardian" ] || q_until 30 q_guardian_ended "$guardian"
    report 1 "$label" "$detail"
  else
    report 0 "$label"
  fi
}

leg_99() {
q_label="wait last and status last follow a launch queued before it publishes"
q_unpub_label="a launch seen in flight that ends unpublished is refused, not answered with the run before it"
q_own_label="a run's own launch chain alive after its verdict is no launch in flight"
q_own_nc_label="negative control: with its launchers record emptied, that chain is a launch in flight"
q_slot_label="the slot this script takes itself waits after the publication"
q_detail=
q_capture "$q_root" run build @ok
q_green=$(q_last "$q_root")
[ "$q_rc" = 0 ] && [ -n "$q_green" ] || { harness_abandon "the green run: exit $q_rc: $q_out"; return; }
q_wrap "$q_root" "$TMP/queued.release1" exec tools/test-run.sh run build @red
q_red_wrap=$q_wrap_pid
# The stale answer is green, by name: what `wait last` used to return.
q_capture "$q_root" wait "$q_green" --timeout 5
[ "$q_rc" = 0 ] || q_detail="wait on the green run by name: exit $q_rc (want 0): $q_out"
if [ -z "$q_detail" ] && ! q_until 30 q_ready "$TMP/queued.release1" "$q_red_wrap"; then
  q_detail="the red wrapper never reached its release gate"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" status last
  { [ "$q_rc" = 3 ] && grep -qF "queued: a launch in this worktree has not published its run yet: $q_red_wrap " <<<"$q_out" &&
    grep -qF "not that launch's: $q_green" <<<"$q_out" && ! grep -qF 'verdict:' <<<"$q_out"; } ||
    q_detail="status last while queued: exit $q_rc (want 3, queued, wrapper $q_red_wrap): $q_out"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 1
  { [ "$q_rc" = 124 ] && grep -qF 'wait timed out after 1s: a launch in this worktree has not published its run yet' <<<"$q_out" &&
    ! grep -qF 'verdict:' <<<"$q_out"; } ||
    q_detail="wait last while queued: exit $q_rc (want 124): $q_out"
fi
# One wait spans the queue, the publication and the run: started while the
# launch is queued, it ends with the queued run's red verdict.
if [ -z "$q_detail" ]; then
  # Clear the foreground queries' mark so only this waiter can recreate it.
  # note_queued in tools/test-run.sh owns the marker.
  mv "$q_green/queued-after" "$TMP/queued.status-sighting" ||
    q_detail="the foreground queries did not mark the queued launch"
fi
if [ -z "$q_detail" ]; then
  q "$q_root" wait last --timeout 60 >"$TMP/queued-follow.out" 2>&1 &
  q_follow=$!
  q_until 30 test -e "$q_green/queued-after" ||
    q_detail="the waiter never marked the queued launch before release"
  touch "$TMP/queued.release1"
  wait "$q_follow"
  q_rc=$?
  q_follow=
  q_out=$(cat "$TMP/queued-follow.out")
  q_red=$(q_last "$q_root")
  if [ -z "$q_detail" ]; then
    { [ "$q_rc" = 1 ] && [ -n "$q_red" ] && [ "$q_red" != "$q_green" ] && grep -qF "$q_red" <<<"$q_out" &&
      grep -qF '@red' "$q_red/cmd"; } ||
      q_detail="wait last across the release: exit $q_rc (want 1, the queued run's); last: ${q_red:-none}: $q_out"
  fi
fi
q_release_all
if [ -z "$q_detail" ]; then report 0 "$q_label"; else report 1 "$q_label" "$q_detail"; fi

# A launch refused before it ran -- its slot never came -- leaves `last` on the
# run before it, green here: once it is gone, that verdict is still not its own.
q_detail=
q_capture "$q_root" run build @ok
q_green=$(q_last "$q_root")
[ "$q_rc" = 0 ] || q_detail="the second green run: exit $q_rc: $q_out"
if [ -z "$q_detail" ]; then
  q_wrap "$q_root" "$TMP/queued.release2" refuse tools/test-run.sh run build @red
  if q_until 30 q_ready "$TMP/queued.release2" "$q_wrap_pid"; then
    q_capture "$q_root" wait last --timeout 1
    [ "$q_rc" = 124 ] || q_detail="wait last while the refused launch is queued: exit $q_rc (want 124): $q_out"
  else
    q_detail="the refused wrapper never reached its release gate"
  fi
  q_refuse "$TMP/queued.release2" || q_detail="${q_detail:-the refused wrapper or its guardian did not drain}"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 5
  { [ "$q_rc" = 2 ] && grep -qF "unpublished: a launch seen in flight in this worktree after $q_green ended without publishing a run" <<<"$q_out" &&
    ! grep -qF 'verdict:' <<<"$q_out"; } ||
    q_detail="wait last after the refused launch: exit $q_rc (want 2, unpublished): $q_out"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" status last
  { [ "$q_rc" = 1 ] && grep -qF 'unpublished:' <<<"$q_out"; } ||
    q_detail="status last after the refused launch: exit $q_rc (want 1, unpublished): $q_out"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait "$q_green" --timeout 5
  [ "$q_rc" = 0 ] || q_detail="the run before it, by name: exit $q_rc (want 0): $q_out"
fi
# A run published since makes the note inert.
if [ -z "$q_detail" ]; then
  q_capture "$q_root" run build @ok
  q_capture "$q_root" wait last --timeout 5
  { [ "$q_rc" = 0 ] && grep -qF 'verdict: pass' <<<"$q_out"; } ||
    q_detail="wait last after a later run: exit $q_rc (want 0): $q_out"
fi
# Queued behind a run still live, then refused (by the worktree lock that run
# holds, say): seen while the run is live, so its verdict is not the launch's
# either once both are over.
if [ -z "$q_detail" ]; then
  Q_HOLD=$TMP/queued.hold q_capture "$q_root" start build @hold
  q_held=$(q_last "$q_root")
  { [ "$q_rc" = 0 ] && [ -n "$q_held" ] && q_until 30 test -e "$TMP/queued.hold.ready" &&
    [ ! -f "$q_held/exit" ]; } ||
    q_detail="the held build did not reach its gate: exit $q_rc; last ${q_held:-none}: $q_out"
fi
if [ -z "$q_detail" ]; then
  q_wrap "$q_root" "$TMP/queued.release5" refuse tools/test-run.sh run build @red
  if q_until 30 q_ready "$TMP/queued.release5" "$q_wrap_pid"; then
    q_capture "$q_root" wait last --timeout 1
    { [ "$q_rc" = 124 ] && grep -qxF "wait timed out after 1s: $q_held" <<<"$q_out"; } ||
      q_detail="wait last on the live run, a launch queued behind it: exit $q_rc (want 124 on $q_held): $q_out"
  else
    q_detail="the wrapper behind the held build never reached its release gate"
  fi
  q_refuse "$TMP/queued.release5" || q_detail="${q_detail:-the refused wrapper or its guardian did not drain}"
  touch "$TMP/queued.hold"
  q_until 30 q_finished "$q_root" "" ||
    q_detail="${q_detail:-the held run never finished: $q_held}"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 10
  { [ "$q_rc" = 2 ] && grep -qF "unpublished: a launch seen in flight in this worktree after $q_held ended" <<<"$q_out"; } ||
    q_detail="wait last after the held run and the launch refused behind it: exit $q_rc (want 2, unpublished): $q_out"
fi
touch "$TMP/queued.hold"
q_release_all
if [ -z "$q_detail" ]; then report 0 "$q_unpub_label"; else report 1 "$q_unpub_label" "$q_detail"; fi

# The chain a run recorded at launch: a wrapper that ran it and lives on after
# its verdict (in a subshell, its fork) carries its launch's words, and is that
# run's, not one to come.
q_detail= q_nc_detail=
q_before=$(q_last "$q_root")
(cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
  exec bash "$q_linger_sh" "$TMP/queued.release3" -- tools/test-run.sh run build @ok) &
q_wraps+=("$!:$TMP/queued.release3")
if ! q_until 30 test -e "$TMP/queued.release3.ready" || ! q_finished "$q_root" "$q_before"; then
  q_detail="the lingering shell never reached its post-run gate: last: $(q_last "$q_root")"
else
  q_linger=$(q_last "$q_root")
  q_capture "$q_root" wait last --timeout 2
  { [ "$q_rc" = 0 ] && grep -qF "$q_linger" <<<"$q_out"; } ||
    q_detail="wait last with the run's own shell alive: exit $q_rc (want 0): $q_out"
  if [ -z "$q_detail" ]; then
    q_capture "$q_root" status last
    { [ "$q_rc" = 0 ] && grep -qF 'verdict: pass' <<<"$q_out"; } ||
      q_detail="status last with the run's own shell alive: exit $q_rc (want 0): $q_out"
  fi
  # Still that run's once a later run has published: every run's chain counts.
  if [ -z "$q_detail" ]; then
    q_capture "$q_root" run build @ok
    q_later=$(q_last "$q_root")
    q_capture "$q_root" wait last --timeout 2
    { [ "$q_rc" = 0 ] && [ "$q_later" != "$q_linger" ] && grep -qF "$q_later" <<<"$q_out"; } ||
      q_detail="wait last after a later run, the earlier run's shell alive: exit $q_rc (want 0 on ${q_later:-none}): $q_out"
  fi
  grep -q . "$q_linger/launchers" ||
    q_nc_detail="the run recorded no launch chain: $(cat "$q_linger/launchers" 2>&1)"
  if [ -z "$q_nc_detail" ]; then
    cp "$q_linger/launchers" "$TMP/queued-launchers"
    : >"$q_linger/launchers"
    q_capture "$q_root" wait last --timeout 1
    [ "$q_rc" = 124 ] || q_nc_detail="wait last with no chain on record: exit $q_rc (want 124): $q_out"
    cp "$TMP/queued-launchers" "$q_linger/launchers"
  fi
fi
q_release_all
# The control's own sighting noted the run; a run published since clears it.
q "$q_root" run build @ok >/dev/null 2>&1
if [ -z "$q_detail" ]; then report 0 "$q_own_label"; else report 1 "$q_own_label" "$q_detail"; fi
if [ -z "$q_nc_detail" ] && [ -z "$q_detail" ]; then report 0 "$q_own_nc_label"
else report 1 "$q_own_nc_label" "${q_nc_detail:-not reached: $q_detail}"; fi


# The milliseconds between a launch's publication and its supervisor's first
# record, held open: a perl on PATH that waits for a release file before it
# becomes the supervisor (the one perl started with OCANNL_TOOL_TESTRUN_BG).
# The launcher is `last`'s already, so it is no launch to come, and no note
# taken then may refuse the run's own verdict once it has one.
q_window_label="a launch published before its supervisor recorded itself is no launch to come"
q_detail=
q_perlbin=$TMP/queued-perl-bin
mkdir -p "$q_perlbin"
cat >"$q_perlbin/perl" <<EOF
#!/usr/bin/env bash
if [ -n "\${OCANNL_TOOL_TESTRUN_BG:-}" ] && [ -n "\${Q_SUP_DELAY:-}" ]; then
  while [ ! -e "\$Q_SUP_DELAY" ]; do sleep .1; done
fi
# The launcher's preflight, before anything is recorded (Q_PREFLIGHT_HOLD).
if [ -n "\${Q_PREFLIGHT_HOLD:-}" ] && [ "\$*" = '-e use Fcntl ":flock"; exit 0' ]; then
  : >"\$Q_PREFLIGHT_HOLD.ready"
  while [ ! -e "\$Q_PREFLIGHT_HOLD" ]; do sleep .1; done
fi
exec "$(command -v perl)" "\$@"
EOF
chmod +x "$q_perlbin/perl"
q_before=$(q_last "$q_root")
Q_PATH_PREFIX=$q_perlbin Q_SUP_DELAY=$TMP/queued.sup q "$q_root" start build @ok >/dev/null 2>&1 &
q_follow=$!
q_moved() { local d; d=$(q_last "$q_root") && [ "$d" != "$q_before" ]; }
if ! q_until 30 q_moved; then
  q_detail="the delayed launch never published: last: $(q_last "$q_root")"
else
  q_window=$(q_last "$q_root")
  q_capture "$q_root" status last
  { [ "$q_rc" = 3 ] && grep -qF 'launch in progress' <<<"$q_out" && [ ! -f "$q_window/pid" ]; } ||
    q_detail="status last before the supervisor: exit $q_rc (want 3, launch in progress): $q_out"
fi
touch "$TMP/queued.sup"
wait "$q_follow"
q_follow=
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  { [ "$q_rc" = 0 ] && grep -qF "$q_window" <<<"$q_out"; } ||
    q_detail="wait last once the run passed: exit $q_rc (want 0, not unpublished): $q_out"
fi
if [ -z "$q_detail" ]; then report 0 "$q_window_label"; else report 1 "$q_window_label" "$q_detail"; fi

# A run that died without a verdict, a launch queued behind it: the dead run's
# missing verdict is not that launch's answer, and the wait follows on.
q_dead_label="a launch queued behind a run that died without a verdict is followed"
q_detail=
Q_HOLD=$TMP/queued.hold2 q_capture "$q_root" start build @hold
q_dead=$(q_last "$q_root")
q_idle() { q "$q_root" idle >/dev/null 2>&1; }
if [ "$q_rc" != 0 ] || [ -z "$q_dead" ] || ! q_until 30 test -e "$TMP/queued.hold2.ready" ||
   [ ! -s "$q_dead/pgid" ] || [ ! -s "$q_dead/pid" ]; then
  q_detail="the run to kill did not reach its build gate: exit $q_rc; last ${q_dead:-none}: $q_out"
else
  # A live supervisor can reap its killed child and record 137. Keep the
  # group blocked until the supervisor is gone, then kill the group.
  q_dead_pid=$(cat "$q_dead/pid")
  if ! proc_identity_matches "$q_dead/pid" "$q_dead/ptoken" ||
     ! kill -KILL "$q_dead_pid" 2>/dev/null || ! q_until 30 q_exited "$q_dead_pid"; then
    q_detail="the run's supervisor did not die"
  elif ! proc_identity_matches "$q_dead/pgid" "$q_dead/gtoken" ||
       ! kill -KILL -- "-$(cat "$q_dead/pgid")" 2>/dev/null; then
    q_detail="the held build's group could not be killed"
  fi
fi
touch "$TMP/queued.hold2"
q_until 30 q_idle || q_detail="${q_detail:-the lock of the killed run never cleared}"
if [ -z "$q_detail" ]; then
  [ ! -f "$q_dead/exit" ] || q_detail="the killed run recorded a verdict: $(cat "$q_dead/exit")"
fi
if [ -z "$q_detail" ]; then
  q_wrap "$q_root" "$TMP/queued.release7" exec tools/test-run.sh run build @red
  if q_until 30 q_ready "$TMP/queued.release7" "$q_wrap_pid"; then
    q_capture "$q_root" status last
    { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out"; } ||
      q_detail="status last, the dead run then a queued launch: exit $q_rc (want 3, queued): $q_out"
  else
    q_detail="the wrapper behind the dead run never reached its release gate"
  fi
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 3
  { [ "$q_rc" = 124 ] && grep -qF 'has not published its run yet' <<<"$q_out"; } ||
    q_detail="wait last, the dead run then a queued launch: exit $q_rc (want 124): $q_out"
fi
touch "$TMP/queued.release7"
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  { [ "$q_rc" = 1 ] && ! grep -qF "$q_dead" <<<"$q_out" && grep -qF 'verdict:' <<<"$q_out"; } ||
    q_detail="wait last once the queued launch ran: exit $q_rc (want 1, its own verdict): $q_out"
fi
q_release_all
if [ -z "$q_detail" ]; then report 0 "$q_dead_label"; else report 1 "$q_dead_label" "$q_detail"; fi

# A launcher that has already made its `cd` to the root still names this
# worktree's script by its relative word.
q_fork_label="a launcher past its cd to the root is still a launch in flight"
q_detail=
if [ -z "$q_detail" ]; then
  q_before=$(q_last "$q_root")
  (cd "$q_root/tools" && Q_PATH_PREFIX=$q_perlbin Q_PREFLIGHT_HOLD=$TMP/queued.preflight \
    OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_perlbin:$q_bin:$PATH exec bash ./test-run.sh run build @red) >/dev/null 2>&1 &
  q_wraps+=("$!:$TMP/queued.preflight")
  if ! q_until 30 test -e "$TMP/queued.preflight.ready"; then
    q_detail="the launcher from tools/ never reached its preflight in the repo root"
  else
    q_capture "$q_root" status last
    { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out" && [ "$(q_last "$q_root")" = "$q_before" ]; } ||
      q_detail="status last, a launcher from tools/ held at its preflight: exit $q_rc (want 3, queued): $q_out"
  fi
fi
q_release_all
if [ -z "$q_detail" ]; then report 0 "$q_fork_label"; else report 1 "$q_fork_label" "$q_detail"; fi

# A run's credit is for the argv it was recorded under: a shell that ran one
# batch and then `exec`s a slot wrapper for the next keeps its pid and start token,
# and its new words are a launch no run has credited. And a script path that
# holds a space, flattened apart in the table, still names its worktree.
q_exec_label="a shell that execs a wrapper after its run is a launch to come; a spaced path still resolves"
q_detail=
q_before=$(q_last "$q_root")
(cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH exec bash -c '
  tools/test-run.sh run build @ok >/dev/null 2>&1
  exec bash "$2" "$1" exec -- tools/test-run.sh run build @red' q-exec "$TMP/queued.release9" "$q_slot") >/dev/null 2>&1 &
q_execed=$!
q_wraps+=("$q_execed:$TMP/queued.release9")
if ! q_until 30 q_ready "$TMP/queued.release9" "$q_execed" || ! q_finished "$q_root" "$q_before"; then
  q_detail="the exec'ing shell's first run never finished, or it never exec'd: last: $(q_last "$q_root")"
else
  q_capture "$q_root" wait last --timeout 1
  { [ "$q_rc" = 124 ] && grep -qF 'has not published its run yet' <<<"$q_out"; } ||
    q_detail="wait last after the shell exec'd its next wrapper: exit $q_rc (want 124): $q_out"
fi
touch "$TMP/queued.release9"
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  [ "$q_rc" = 1 ] || q_detail="wait last once the exec'd launch ran: exit $q_rc (want 1): $q_out"
fi
q_release_all
if [ -z "$q_detail" ]; then
  (cd "$TMP" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
    exec bash "$q_slot" "$TMP/queued.release10" exec -- "$q_spaced/tools/test-run.sh" run build @red) >/dev/null 2>&1 &
  q_spaced_wrap=$!
  q_wraps+=("$q_spaced_wrap:$TMP/queued.release10")
  if q_until 30 q_ready "$TMP/queued.release10" "$q_spaced_wrap"; then
    q_capture "$q_spaced" status last
    { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out"; } ||
      q_detail="status last in a spaced worktree, its launch queued elsewhere: exit $q_rc (want 3): $q_out"
  else
    q_detail="the spaced-worktree wrapper never reached its release gate"
  fi
fi
q_release_all
if [ -z "$q_detail" ]; then report 0 "$q_exec_label"; else report 1 "$q_exec_label" "$q_detail"; fi

# Each command gets its own release gate. Once observed, refuse the launch
# and drain its guardian before the next case can see that prior argv.
q_detail= q_pp_index=0
# Each: the status wanted, then the command queued behind the wrapper; the
# prefixed ones peel their options and those options' operands.
for q_pp_case in "3|tools/test-run.sh prepush --since base build" "0|tools/test-run.sh prepush --since base --list" \
  "3|timeout -k 5 60 tools/test-run.sh run build @red" "3|env -u X A=1 tools/test-run.sh run build @red" \
  "3|nice -n 5 bash tools/test-run.sh run build @red"; do
  IFS='|' read -r q_pp_want q_pp_arg <<<"$q_pp_case"
  # A fresh green run clears the prior sighting and distinguishes idle from queued.
  q_capture "$q_root" run build @ok
  if [ "$q_rc" != 0 ]; then
    q_detail="the green run before $q_pp_arg: exit $q_rc: $q_out"
    break
  fi
  q_pp_index=$((q_pp_index + 1))
  q_pp_release=$TMP/queued.prepush.$q_pp_index
  # shellcheck disable=SC2086 # the queued command's words, split on purpose
  q_wrap "$q_root" "$q_pp_release" refuse $q_pp_arg
  if q_until 30 q_ready "$q_pp_release" "$q_wrap_pid"; then
    q_capture "$q_root" status last
    q_pp_answer='verdict: pass'
    if [ "$q_pp_want" = 3 ]; then
      q_pp_answer="queued: a launch in this worktree has not published its run yet: $q_wrap_pid "
    fi
    { [ "$q_rc" = "$q_pp_want" ] && grep -qF "$q_pp_answer" <<<"$q_out"; } ||
      q_detail="status last beside a queued $q_pp_arg: exit $q_rc (want $q_pp_want): $q_out"
  else
    q_detail="the wrapper for $q_pp_arg never reached its release gate"
  fi
  q_refuse "$q_pp_release" || q_detail="${q_detail:-the wrapper or guardian for $q_pp_arg did not drain}"
  [ -z "$q_detail" ] || break
done
q_release_all
if [ -z "$q_detail" ]; then report 0 "$q_pp_label"; else report 1 "$q_pp_label" "$q_detail"; fi

# A wrapper detached from its caller is an orphan of parent 1 just as its
# guardian is, the two carrying one argv: they are one launch, not none. And
# a `--` inside a `-c` string is script text, no wrapper's separator.
q_orphan_label="a detached wrapper and its guardian are one launch, a later identical one another; a -- in script text is none"
q_detail=
( (cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
  exec bash "$q_slot" "$TMP/queued.release11" exec -- tools/test-run.sh run build @red) </dev/null >/dev/null 2>&1 &
  echo $! >"$TMP/queued.orphan")
q_orphan=$(cat "$TMP/queued.orphan")
q_wraps+=("$q_orphan:$TMP/queued.release11")
q_orphaned() { [ "$(ps -o ppid= -p "$q_orphan" 2>/dev/null | tr -d ' ')" = 1 ]; }
if ! q_until 10 q_orphaned || ! q_until 30 q_ready "$TMP/queued.release11" "$q_orphan"; then
  q_detail="the detached wrapper never reached its release gate as an orphan of parent 1"
else
  q_capture "$q_root" status last
  { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out"; } ||
    q_detail="status last, a detached wrapper queued: exit $q_rc (want 3): $q_out"
fi
touch "$TMP/queued.release11"
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  [ "$q_rc" = 1 ] || q_detail="wait last once the detached wrapper ran: exit $q_rc (want 1): $q_out"
fi
q_release_all
if [ -z "$q_detail" ]; then
  q "$q_root" run build @ok >/dev/null 2>&1
  (cd "$q_root" && exec bash -c ': -- tools/test-run.sh run build @red
    : >"$1.ready"
    while [ ! -e "$1" ]; do sleep .1; done' q-text "$TMP/queued.release12") >/dev/null 2>&1 &
  q_wraps+=("$!:$TMP/queued.release12")
  if q_until 30 test -e "$TMP/queued.release12.ready"; then
    q_capture "$q_root" status last
    { [ "$q_rc" = 0 ] && grep -qF 'verdict: pass' <<<"$q_out"; } ||
      q_detail="status last beside a -- in script text: exit $q_rc (want 0): $q_out"
  else
    q_detail="the script-text fixture never reached its release gate"
  fi
  q_release_all
  if [ -z "$q_detail" ]; then
    q_capture "$q_root" wait last --timeout 5
    [ "$q_rc" = 0 ] || q_detail="wait last once that shell ended: exit $q_rc (want 0, not unpublished): $q_out"
  fi
fi
# A later detached wrapper with the very argv of one whose run has its
# verdict is a new launch: the argv credit is bounded by that verdict.
if [ -z "$q_detail" ]; then
  q_detached() { # [orphaned]: starts the detached wrapper, its pid in q_orphan
    ( (cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
      exec bash "$q_slot" "$TMP/queued.release13" exec -- tools/test-run.sh run build @ok) </dev/null >/dev/null 2>&1 &
      echo $! >"$TMP/queued.orphan")
    q_orphan=$(cat "$TMP/queued.orphan")
    q_wraps+=("$q_orphan:$TMP/queued.release13")
    [ -z "${1:-}" ] || q_until 10 q_orphaned
  }
  q_before=$(q_last "$q_root")
  touch "$TMP/queued.release13"
  q_detached
  if ! q_until 30 q_exited "$q_orphan" || ! q_finished "$q_root" "$q_before"; then
    q_detail="the first detached wrapper never finished its run: last: $(q_last "$q_root")"
  elif ! q_drain_guardian "$TMP/queued.release13"; then
    q_detail="the first detached wrapper's guardian still carried its argv"
  else
    # The reader compares whole-second start times with the verdict's mtime.
    # /proc adds two rounded-down times, so its estimate can be a second early.
    q_first=$(q_last "$q_root")
    if ! q_until 30 perl -e 'my @st = stat $ARGV[0]; exit !(@st && time > $st[9] + 1)' "$q_first/exit"; then
      q_detail="the first detached run's verdict was not old enough to distinguish the next launch"
    elif ! q_detached orphaned || ! q_until 30 q_ready "$TMP/queued.release13" "$q_orphan"; then
      q_detail="the second detached wrapper never reached its release gate as an orphan of parent 1"
    else
      q_capture "$q_root" status last
      { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out"; } ||
        q_detail="status last, an identical detached wrapper queued after the first run's verdict: exit $q_rc (want 3): $q_out"
    fi
  fi
  # Released, it runs: no child of this shell, so it is waited out by pid.
  q_release_all
  q_until 30 q_exited "$q_orphan" || q_detail="${q_detail:-the second detached wrapper never ended}"
  q "$q_root" wait last --timeout 30 >/dev/null 2>&1
fi
if [ -z "$q_detail" ]; then report 0 "$q_orphan_label"; else report 1 "$q_orphan_label" "$q_detail"; fi

# The other wait: the fleet slot this script takes itself, through a fake
# fleet-worker.sh that holds the batch until a release file appears. The run
# is published before it asks for the slot, so `last` is that run, live.
q_detail=
q_fw=$TMP/queued-fleet-worker.sh
cat >"$q_fw" <<'FAKE'
#!/usr/bin/env bash
if [ "$1 $2 $3" = "execution slot --probe" ]; then echo "EXECUTION SLOT PROBE fakebox 4 4"; exit 0; fi
while [ "$1" != -- ]; do shift; done
shift
: >"$Q_SLOT_RELEASE.ready"
while [ ! -e "$Q_SLOT_RELEASE" ]; do sleep .1; done
exec "$@"
FAKE
chmod +x "$q_fw"
q_before=$(q_last "$q_root")
OCANNL_TOOL_FLEET_WORKER=$q_fw Q_SLOT_RELEASE=$TMP/queued.slot q_capture "$q_root" start build @red
q_slotted=$(q_last "$q_root")
{ [ "$q_rc" = 0 ] && [ -n "$q_slotted" ] && [ "$q_slotted" != "$q_before" ] &&
  q_until 30 test -e "$TMP/queued.slot.ready" && [ ! -f "$q_slotted/exit" ]; } ||
  q_detail="start did not reach the held slot: exit $q_rc; last: ${q_slotted:-none} (before: $q_before): $q_out"
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 1
  { [ "$q_rc" = 124 ] && grep -qxF "wait timed out after 1s: $q_slotted" <<<"$q_out"; } ||
    q_detail="wait last on the run waiting for its slot: exit $q_rc (want 124 on $q_slotted): $q_out"
fi
touch "$TMP/queued.slot"
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  { [ "$q_rc" = 1 ] && grep -qF "$q_slotted" <<<"$q_out"; } ||
    q_detail="wait last once the slot came: exit $q_rc (want 1): $q_out"
else
  q "$q_root" wait last --timeout 30 >/dev/null 2>&1
fi
if [ -z "$q_detail" ]; then report 0 "$q_slot_label"; else report 1 "$q_slot_label" "$q_detail"; fi
}
harness_leg_run '99: wait last and status last follow a launch still in flight #lifecycle' leg_99

# 99b reads only the renamed_dune shared stage and the local queued fixtures.
shared_through renamed_dune
# Shape boundary: ps pid/ppid/command fields only. A blocked command has a
# distinct parent and an orphan of parent 1 with that parent's exact argv.
# No shell text, fleet source, or process environment is parsed. This pins
# the guardian/child topology, not the guardian's signal-handling internals.
q_child_shape() { # command pid
  local parent argv
  parent=$(ps -o ppid= -p "$1" 2>/dev/null | tr -d ' ')
  [ -n "$parent" ] && [ "$parent" != 1 ] || return 1
  argv=$(ps -ww -o command= -p "$parent" 2>/dev/null) || return 1
  [ -n "$argv" ] || return 1
  ps -axww -o ppid= -o command= | awk -v wanted="$argv" '
    $1 == 1 { sub(/^[[:space:]]*[0-9]+[[:space:]]+/, ""); if ($0 == wanted) found=1 }
    END { exit !found }'
}
# Status boundary: exit 0, the exact red verdict, and no queued/unpublished
# prefix. Other output is opaque. Both sides of the public reap use this check.
q_failed_verdict() { # root state-root output
  local root=$1 runs=$2 out=$3 rc
  OCANNL_TOOL_TEST_RUNS=$runs "$root/tools/test-run.sh" status last >"$out" 2>&1
  rc=$?
  [ "$rc" = 0 ] && grep -qxF 'verdict: FAIL (exit 1)' "$out" &&
    ! grep -qE '^(queued:|unpublished:)' "$out"
}
leg_99b() {
  local label='real fleet slot --bg follows queued last and matches the stand-in guardian shape'
  local fw real_root real_runs real_bg real_pid real_dir real_rc real_green real_red shape_pid real_detail=
  . "$HERE/fleet-worker-candidates.sh"
  # --ci-shell hides fleet tables but the host can still answer by hostname.
  # Its explicit no-toolchain mode is also the no-real-fleet boundary.
  if [ "${OCANNL_TOOL_HARNESS_NO_DUNE:-0}" = 1 ] ||
    ! OCANNL_TOOL_FLEET_WORKER=$last_fleet_worker fleet_slot_probe "$TMP/real-probe"; then
    skip "$label" 'no real fleet slot probe (or CI shell mode)'
    return
  fi
  fw=$fleet_slot_fw
  q_real_waiter=$(dirname "$fw")/bg-run.sh
  real_root=$TMP/real-fleet-repo real_runs=$TMP/real-fleet-runs real_bg=$TMP/real-fleet-bg
  mkdir -p "$real_root/tools" "$real_root/test/config" "$real_root/arrayjit/test" "$real_runs" "$real_bg"
  cp "$SRC" "$real_root/tools/test-run.sh"
  stage_sourced "$real_root" || { harness_abandon "$stage_error"; return; }
  OCANNL_TOOL_TEST_RUNS=$real_runs PATH="$q_bin:$PATH" "$real_root/tools/test-run.sh" run build @ok >"$TMP/real-green" 2>&1 ||
    { harness_abandon "green fixture run failed: $(cat "$TMP/real-green")"; return; }
  real_green=$(OCANNL_TOOL_TEST_RUNS=$real_runs "$real_root/tools/test-run.sh" paths run last)
  # A nested --bg reuses the enclosing slot and starts immediately. Hold the
  # fixture BEFORE publication, rather than racing it or taking extra slots.
  # --deadline makes even a nested slot supervise a child and guardian.
  # Keep the state root in wrapper argv and qualify the script's worktree:
  # environment-only/relative launches over-read other parallel fixtures.
  { printf '%s\n' '#!/usr/bin/env bash' \
      'if [ "${1-}" = run ]; then' \
      '  echo $$ >"$Q_REAL_PID"' \
      '  while [ ! -e "$Q_REAL_RELEASE" ]; do sleep .1; done' \
      'fi'; cat "$SRC"; } >"$real_root/tools/test-run.sh"
  chmod +x "$real_root/tools/test-run.sh"
  (cd "$real_root" && env OCANNL_TOOL_TEST_RUNS="$real_runs" OCANNL_TOOL_FLEET_WORKER=none \
    PATH="$q_bin:$PATH" Q_REAL_PID="$TMP/real.pid" Q_REAL_RELEASE="$TMP/real.release" \
    "$fw" execution slot --bg "$real_bg" --cpu --deadline 60 -- \
      env "OCANNL_TOOL_TEST_RUNS=$real_runs" "$real_root/tools/test-run.sh" run build @red) \
    >"$TMP/real-launch.out" 2>&1
  real_rc=$?
  if [ "$real_rc" != 0 ] || ! q_until 20 test -s "$TMP/real.pid"; then
    touch "$TMP/real.release"
    real_dir=$(tail -n 1 "$TMP/real-launch.out")
    [ ! -d "$real_dir" ] || "$q_real_waiter" wait "$real_dir" >/dev/null 2>&1
    harness_abandon "real fleet launch did not become ready: exit $real_rc: $(cat "$TMP/real-launch.out")"
    return
  fi
  read -r real_pid <"$TMP/real.pid"
  q_until 5 q_child_shape "$real_pid" || real_detail='real wrapper lacks guardian/child topology'
  # Both modes retain the command child. Only the stand-in has a guardian.
  cat >"$TMP/shape-child.sh" <<'EOF'
#!/usr/bin/env bash
echo $$ >"$1"
while [ ! -e "$2" ]; do sleep .1; done
EOF
  q_wrap "$q_root" "$TMP/shape.slot" exec bash "$TMP/shape-child.sh" "$TMP/shape.pid" "$TMP/shape.release"
  touch "$TMP/shape.slot"
  q_until 5 test -s "$TMP/shape.pid"
  if [ -s "$TMP/shape.pid" ]; then
    read -r shape_pid <"$TMP/shape.pid"
    q_until 5 q_child_shape "$shape_pid" || real_detail='stand-in lacks real guardian/child topology'
  else real_detail='stand-in child never started'; fi
  q_wrap "$q_root" "$TMP/control.slot" exec-without-guardian \
    bash "$TMP/shape-child.sh" "$TMP/control.pid" "$TMP/control.release"
  touch "$TMP/control.slot"
  q_until 5 test -s "$TMP/control.pid"
  if [ -s "$TMP/control.pid" ]; then
    read -r shape_pid <"$TMP/control.pid"
    q_until 2 q_child_shape "$shape_pid" && real_detail='negative control accepted guardian-free stand-in'
  else real_detail='negative control child never started'; fi
  touch "$TMP/shape.release" "$TMP/control.release"
  q_release_all
  OCANNL_TOOL_TEST_RUNS=$real_runs "$real_root/tools/test-run.sh" status last >"$TMP/real-status" 2>&1
  real_rc=$?
  { [ "$real_rc" = 3 ] && grep -q '^queued:' "$TMP/real-status"; } ||
    real_detail="queued status: exit $real_rc: $(cat "$TMP/real-status")"
  # Clear status's observation; only the new waiter can recreate this mark.
  mv "$real_green/queued-after" "$TMP/status-observed" || real_detail='status did not mark the queued launch'
  OCANNL_TOOL_TEST_RUNS=$real_runs "$real_root/tools/test-run.sh" wait last --timeout 40 >"$TMP/real-wait" 2>&1 &
  q_follow=$!
  q_until 5 test -e "$real_green/queued-after" || real_detail='waiter never observed the queued launch'
  touch "$TMP/real.release"
  wait "$q_follow"; real_rc=$?; q_follow=
  real_red=$(OCANNL_TOOL_TEST_RUNS=$real_runs "$real_root/tools/test-run.sh" paths run last)
  { [ "$real_rc" = 1 ] && [ "$real_red" != "$real_green" ] && grep -qF "$real_red" "$TMP/real-wait"; } ||
    real_detail="wait last: exit $real_rc: $(cat "$TMP/real-wait")"
  q_failed_verdict "$real_root" "$real_runs" "$TMP/real-status" ||
    real_detail="status before background reap: $(cat "$TMP/real-status")"
  # Reap the detached record through its public waiter before returning.
  real_dir=$(tail -n 1 "$TMP/real-launch.out")
  if [ -z "$real_dir" ]; then
    real_detail="no bg run directory: $(cat "$TMP/real-launch.out")"
  else
    "$q_real_waiter" wait "$real_dir" >"$TMP/real-bg-wait" 2>&1
    [ "$?" = 0 ] && [ "$(cat "$real_dir/rc")" = 1 ] || real_detail="bg wait: $(cat "$TMP/real-bg-wait")"
  fi
  q_failed_verdict "$real_root" "$real_runs" "$TMP/real-status" ||
    real_detail="final status: $(cat "$TMP/real-status")"
  printf '  real fleet run: %s; background record: %s\n' \
    "$(OCANNL_TOOL_TEST_RUNS=$real_runs "$real_root/tools/test-run.sh" paths run last)" "$real_dir"
  if [ -z "$real_detail" ]; then report 0 "$label"; else report 1 "$label" "$real_detail"; fi
}
harness_leg_run '99b: real fleet slot and stand-in shape #lifecycle' leg_99b
harness_leg_run '99c: queued guardian exits before wrapper reap #lifecycle' leg_99c


leg_105b() {
local foreign=$TMP/isolation-foreign-runs observer=$TMP/isolation-observer-runs
local detail= rc
mkdir -p "$foreign" "$observer"
# Each state root has its own completed green run before the two fixtures
# queue. The observer reads the same worktree under its own independent root.
for state in "$q_runs" "$foreign" "$observer"; do
  OCANNL_TOOL_TEST_RUNS=$state PATH=$q_bin:$PATH "$q_root/tools/test-run.sh" run build @ok >/dev/null 2>&1 ||
    { harness_abandon "cannot seed isolation state $state"; return; }
done
q_unknown_chdir "$q_runs"
q_wrap "$TMP" "$TMP/isolation-a" exec "${q_unknown[@]}"
q_unknown_chdir "$foreign"
q_wrap "$TMP" "$TMP/isolation-b" exec "${q_unknown[@]}"
q_until 10 test -e "$TMP/isolation-a.ready" && q_until 10 test -e "$TMP/isolation-b.ready" ||
  { harness_abandon "the two isolation wrappers did not become ready"; q_kill_all; return; }
# Reading queued proves each wrapper reached the census; no timing-only
# assumption that its argv was installed before the observer reads it.
for state in "$q_runs" "$foreign"; do
  rc=0
  OCANNL_TOOL_TEST_RUNS=$state PATH=$q_bin:$PATH "$q_root/tools/test-run.sh" status last >"$TMP/isolation.out" 2>&1 || rc=$?
  [ "$rc" = 3 ] && grep -qF "[unknown directory (shell text in env -C); state root: $state (env assignment)]" "$TMP/isolation.out" || detail="${detail:+$detail; }own fixture $state: exit $rc: $(cat "$TMP/isolation.out")"
done
rc=0
OCANNL_TOOL_TEST_RUNS=$observer PATH=$q_bin:$PATH "$q_root/tools/test-run.sh" status last >"$TMP/isolation.out" 2>&1 || rc=$?
[ "$rc" = 0 ] || detail="${detail:+$detail; }independent observer: exit $rc (want 0): $(cat "$TMP/isolation.out")"
if [ -z "$detail" ]; then
  report 0 "two simultaneous unknown-directory fixtures are invisible under another state root"
else
  report 1 "two simultaneous unknown-directory fixtures are invisible under another state root" "$detail"
fi
# Replay the former argv only in this reader's process-table snapshot. A
# genuinely unqualified wrapper on the host would contaminate OTHER workers
# while this control ran, recreating precisely the flake being fixed.
local control=$TMP/isolation-control.sh
Q_OLD_ARGV='  @w = grep { length } map { s/OCANNL_TOOL_TEST_RUNS=\Q$ENV{Q_OLD_RUNS}\E(?: )?//g; $_ } @w;' \
  perl -0777 -pe '
    BEGIN { $n = 0 }
    $n += s/^(  my \(\$at, \$ww\) = positions\(\@w\);)$/$ENV{Q_OLD_ARGV}."\n".$1/me;
    END { die "no unique census seam\n" unless $n == 1 }
  ' "$q_root/tools/test-run.sh" >"$control"
if [ "$?" != 0 ]; then
  harness_abandon "cannot build the former-argv census control"; q_kill_all; return
fi
cp "$control" "$q_root/tools/test-run.sh"
rc=0
Q_OLD_RUNS=$foreign OCANNL_TOOL_TEST_RUNS=$observer PATH=$q_bin:$PATH "$q_root/tools/test-run.sh" status last >"$TMP/isolation.out" 2>&1 || rc=$?
cp "$SRC" "$q_root/tools/test-run.sh"
if [ "$rc" = 3 ] && grep -q '^queued:' "$TMP/isolation.out"; then
  report 0 "negative control: the former unqualified fixture contaminates another state root"
else
  report 1 "negative control: the former unqualified fixture contaminates another state root" "exit $rc: $(cat "$TMP/isolation.out")"
fi
q_kill_all
}
harness_leg_run '105b: simultaneous fixtures isolate unknown directories by state root #lifecycle' leg_105b

leg_105c() {
local fn extracted=$TMP/follow-extracted.sh
: >"$extracted"
for fn in follow_last note_queued queued_unpublished; do
  sed -n "/^$fn() {/,/^}/p" "$SRC" >"$TMP/follow-one.sh"
  if ! grep -q "^$fn() {" "$TMP/follow-one.sh" || [ "$(tail -n1 "$TMP/follow-one.sh")" != '}' ]; then
    harness_abandon "cannot extract $fn from $SRC"; return
  fi
  cat "$TMP/follow-one.sh" >>"$extracted"
done
# Execute the real reader against a deterministic census/pointer seam. One
# publication happens before the second pointer read; the other just after
# that read. The next read must follow the completed repeat in either case.
local seam rc variant source
# This mutation changes only the retry, leaving the same census and pointers.
# On the before seam it must mark the newly published repeat and fail.
sed 's/    \[ "$run_dir" != "$before" \] || break/    break/' "$extracted" >"$TMP/follow-no-retry.sh"
if cmp -s "$extracted" "$TMP/follow-no-retry.sh"; then
  harness_abandon "cannot remove the follow_last retry for its control"; return
fi
sed 's/  \[ -z "$pending_out" \] || note_queued "$run_dir"/  :/' "$extracted" >"$TMP/follow-no-mark.sh"
if cmp -s "$extracted" "$TMP/follow-no-mark.sh"; then
  harness_abandon "cannot remove the sighting mark for its control"; return
fi
for variant in before after no-retry no-mark; do
  seam=$variant source=$extracted
  if [ "$variant" = no-retry ]; then seam=before; source=$TMP/follow-no-retry.sh; fi
  if [ "$variant" = no-mark ]; then seam=after; source=$TMP/follow-no-mark.sh; fi
  (
    . "$source"
    first=$TMP/follow-$variant/first repeat=$TMP/follow-$variant/repeat
    mkdir -p "$first" "$repeat"
    QUEUED=$TMP/follow-$variant/queued
    pointer=$first seen=0 reads=0
    last_quietly() {
      run_dir=$pointer
      reads=$((reads + 1))
      if [ "$seam" = after ] && [ "$reads" = 2 ]; then pointer=$repeat; fi
    }
    pending_launches() {
      pending_out=
      if [ "$seen" = 0 ]; then
        seen=1 pending_out='123 queued repeat'
        [ "$seam" != before ] || pointer=$repeat
      fi
    }
    follow_last
    if [ "$seam" = after ] && [ ! -e "$first/queued-after" ]; then
      echo "the sighting was not marked on the first run"
      exit 1
    fi
    follow_last
    [ "$run_dir" = "$repeat" ] && [ -z "$pending_out" ] && ! queued_unpublished "$repeat"
  ) >"$TMP/follow-$variant.out" 2>&1
  rc=$?
  if [ "$variant" = no-retry ] || [ "$variant" = no-mark ]; then
    local label="negative control: removing the pointer retry queues a published repeat"
    if [ "$variant" = no-mark ]; then label="negative control: omitting the sighting mark loses the first run's refusal"; fi
    if [ "$rc" = 1 ]; then report 0 "$label"
    else report 1 "$label" "exit $rc (want 1)"; fi
  else
    report "$rc" "a completed repeat published $seam the pointer read is never queued" "$(cat "$TMP/follow-$variant.out")"
  fi
done
}
harness_leg_run '105c: publication across the census and pointer read never queues the completed repeat #lifecycle' leg_105c

leg_100() {
q_sib_label="every last lookup stays in its own worktree beside a sibling's newer run"
q_detail=
q_capture "$q_root" run build @ok
q_own=$(q_last "$q_root")
sleep 1 # the sibling's run is NEWER, by name too
q_capture "$q_sib" run build @red
q_theirs=$(q_last "$q_sib")
{ [ "$q_rc" = 1 ] && [ -n "$q_own" ] && [ -n "$q_theirs" ] && [ "$q_own" != "$q_theirs" ]; } ||
  { harness_abandon "the two runs: sibling exit $q_rc, own ${q_own:-none}, theirs ${q_theirs:-none}: $q_out"; return; }
q_capture "$q_root" wait last --timeout 5
{ [ "$q_rc" = 0 ] && grep -qF "$q_own" <<<"$q_out"; } || q_detail="wait last: exit $q_rc (want 0, $q_own): $q_out"
if [ -z "$q_detail" ]; then
  q_capture "$q_root" status last
  { [ "$q_rc" = 0 ] && grep -qF "$q_own" <<<"$q_out" && ! grep -qF "$q_theirs" <<<"$q_out"; } ||
    q_detail="status last: exit $q_rc (want its own $q_own): $q_out"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_root" list
  q_list=$q_out
  q_capture "$q_root" list --all
  q_all=$q_out
  { grep -qF "$(basename "$q_own")" <<<"$q_list" && ! grep -qF "$(basename "$q_theirs")" <<<"$q_list" &&
    grep -qF "$(basename "$q_theirs")" <<<"$q_all" && grep -qF "$(basename "$q_own")" <<<"$q_all"; } ||
    q_detail="list: $q_list; list --all (the control: both): $q_all"
fi
if [ -z "$q_detail" ]; then
  q_capture "$q_sib" list
  { grep -qF "$(basename "$q_theirs")" <<<"$q_out" && ! grep -qF "$(basename "$q_own")" <<<"$q_out"; } ||
    q_detail="the sibling's list: $q_out"
fi
# A launch queued in the sibling is the sibling's, and holds no wait here.
if [ -z "$q_detail" ]; then
  q_wrap "$q_sib" "$TMP/queued.release4" exec tools/test-run.sh run build @ok
  q_capture "$q_root" wait last --timeout 2
  { [ "$q_rc" = 0 ] && grep -qF "$q_own" <<<"$q_out"; } ||
    q_detail="wait last here with the sibling's launch queued: exit $q_rc (want 0): $q_out"
  if [ -z "$q_detail" ]; then
    q_capture "$q_sib" status last
    { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out"; } ||
      q_detail="the sibling's status last, its launch queued: exit $q_rc (want 3): $q_out"
  fi
fi
q_release_all
q "$q_sib" wait last --timeout 30 >/dev/null 2>&1
# One argv in two worktrees is two launches: a wrapper queued in the sibling
# with the very argv of a detached one queued here hides nothing here. Never
# released: killed, and a run published after clears the sightings.
if [ -z "$q_detail" ]; then
  ( (cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
    exec bash "$q_slot" "$TMP/queued.never2" exec -- tools/test-run.sh run build @red) </dev/null >/dev/null 2>&1 &
    echo $! >"$TMP/queued.orphan2")
  q_here=$(cat "$TMP/queued.orphan2")
  q_wrap "$q_sib" "$TMP/queued.never2" exec tools/test-run.sh run build @red
  q_there=$q_wrap_pid
  q_orphan2() { [ "$(ps -o ppid= -p "$q_here" 2>/dev/null | tr -d ' ')" = 1 ]; }
  if ! q_until 10 q_orphan2; then
    q_detail="the detached wrapper here is no orphan of parent 1"
  else
    sleep .5
    q_capture "$q_root" status last
    { [ "$q_rc" = 3 ] && grep -qF 'queued:' <<<"$q_out"; } ||
      q_detail="status last here, the sibling queuing the very same argv: exit $q_rc (want 3): $q_out"
  fi
  kill -KILL "$q_here" "$q_there" 2>/dev/null
  wait "$q_there" 2>/dev/null
  sleep 1.5 # their guardians, alone for a second
  q "$q_root" run build @ok >/dev/null 2>&1
  q "$q_sib" run build @ok >/dev/null 2>&1
fi
if [ -z "$q_detail" ]; then report 0 "$q_sib_label"; else report 1 "$q_sib_label" "$q_detail"; fi
}
harness_leg_run '100: every last lookup stays in its own worktree #queries' leg_100

test_run_close
