#!/usr/bin/env bash
# Tests for tools/test-run.sh: `wait last` and `status last` beside launches still in flight
# and sibling worktrees, and --subject, which this member is run with.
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
# Shape-reading boundary (102): the one prepush --list rule in proc_table_perl
# is the mutation seam. The nested run must fail at exactly the shared claim.
# Shape-reading boundary (102b): the stock-source check reads the literal
# stock path in one physical line. The mutant inserts that path immediately
# before the member's normal footer. The revision fixture compares commit IDs,
# the committed blob's checksum, revision-staged siblings (including a sibling
# absent from the working tree and a commit predating a sibling), missing-
# sibling refusal without working-tree fallback, and list_sourced_siblings'
# closed column-0 source-line allowlist.
# affected-reads: tools/test-test-run.sh --only '^102b:'
# Shape-reading boundary (99b): only ps pid/ppid/exact command fields;
# no shell text, fleet source, or environments. This pins guardian/child
# topology while a fixture holds publication, not guardian signal handling.
# Readiness (99c): release the wrapper after its ready marker, then keep its
# parent from reaping until state Z and guardian exit have both been checked.
# Teardown asks the parent to reap, killing its own child if still running.
# The parent does the same at its deadline if the harness cannot signal it.
#
# Groups: #lifecycle (99, 99b, 99c, 105, 105b, 105c), #queries (100), #harness (102, 102b), #hermetic (70).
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
# 105. the residuals of following a queued launch (gh-ocannl-1913): a
#      relative script word behind `env -C DIR` (`--chdir=DIR`, a relative
#      DIR, a nested env's `-C`, the last of two `-C` in one env, BSD env's
#      `-P` operand, a `-S STRING` holding the command) is DIR's worktree's,
#      not the wrapper's directory's,
#      and released, the moved launch is followed to its own verdict; a launch
#      a shell's own control flow still holds (`run A; <wait>; run B` in one
#      `-c` string) is seen once its own process runs it, `last` being A till
#      then (the stated boundary, pinned); a launch under another
#      OCANNL_TOOL_TEST_RUNS named by an `env` assignment in its argv (a `--`
#      or an interpreter's `--` after it; a symlink then `..` in it, read as
#      a logical cd does and as a physical one, a launch under either) is no
#      launch under this root and
#      one under that, an `env -i` (or a bare `-`) clears an exported root,
#      `-u` (spaced or attached, or in a cluster) with a HOME assignment is a
#      launch under that HOME's default root, `-u` alone one under every
#      root asked (its root is unknown), a `~` in a root is literal, a value
#      or `-C` operand still holding shell text (`${HOME}` in an `-S` string)
#      is unknown and so here, a root holding whitespace is read exact from
#      /proc and never excludes a launch elsewhere, and one exported alone is
#      the loud over-read on every host (environments are never read).
#      Provenance pins read the one queued line through status, naming script
#      path, env -C, cwd, unknown directory and known/unknown state roots;
#      the same cross-worktree/root status matrix pins classification. They
#      interpret neither process environments nor shell control flow.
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
# 102 sits last: this harness, run on leg 99 with --subject naming a copy of
#      the script whose `prepush --list` rule is taken out of proc_table_perl,
#      exits 1 with exactly the one check that rule answers failed, having
#      printed the copy's digest; the option outranks the variable, and a
#      subject that is no file, or no value, is refused (gh-ocannl-1925).
# 102b. A committed subject survives an ambient foreign checkout, invalid
#      selectors refuse before the legs, and every dispatcher member uses the
#      first commit even if the ref moves. A literal stock read fails a member.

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
q_last() { q "$1" paths run last 2>/dev/null; }
# An unknown directory intentionally belongs to every possible worktree, but
# its fixture still has a known state root. Put that identity in EXEC ARGV:
# exporting it alone would make this wrapper a launch in every parallel fixture.
q_unknown_chdir() { # state root -> q_unknown argv (the unread operand stays literal)
  # Only the unread directory goes through -S. The root stays one exact argv
  # word even when its path holds whitespace (/proc preserves those words).
  q_unknown=(env -S '-C ${QUEUED_REPO}' "OCANNL_TOOL_TEST_RUNS=$1" tools/test-run.sh run build @red)
}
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
q_release_all() {
  local w
  for w in ${q_wraps[@]+"${q_wraps[@]}"}; do
    touch "${w#*:}"
    wait "${w%%:*}" 2>/dev/null
  done
  q_wraps=()
}
q_finished() { local d; d=$(q_last "$1") && [ -f "$d/exit" ] && [ "$d" != "${2:-}" ]; }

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

q_pp_label="a queued prepush or prefixed launch is in flight; a queued prepush --list is not"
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

# ---------------------------------------------------------------------------
# Leg 105: the residuals of following a queued launch (gh-ocannl-1913)
# ---------------------------------------------------------------------------
# The fixtures are leg 99's (q_root, q_sib, the wrappers). Three forms the
# reader missed or over-read: a relative script word behind `env -C DIR` is
# DIR's, not the wrapper's directory's; a launch a shell's own control flow
# still holds is seen once its own process runs it (the stated boundary,
# pinned); a launch under another OCANNL_TOOL_TEST_RUNS is no launch here
# where its argv says so (environments are never read).
leg_105() {
q_cd_label="a launch queued behind env -C DIR is DIR's worktree's, not the wrapper's directory's"
q_held_label="a launch a shell's own control flow holds is seen once its own process runs it, not before"
q_root_label="a launch under another OCANNL_TOOL_TEST_RUNS named in its argv is no launch here; one exported alone is the loud over-read"
q_detail=
q_other=$TMP/queued-other-runs
q_home=$TMP/queued-home
mkdir -p "$q_other" "$q_home/.ocannl-test-runs"
q_under() { # runs root subcommand [argv...]: that checkout's script under the named state root
  local runs=$1 root=$2
  shift 2
  OCANNL_TOOL_TEST_RUNS=$runs PATH=$q_bin:$PATH "$root/tools/test-run.sh" "$@"
}
q "$q_root" run build @ok >/dev/null 2>&1 || { harness_abandon "the green run before the env -C cases"; return; }
q "$q_sib" run build @ok >/dev/null 2>&1 || { harness_abandon "the sibling's green run"; return; }
q_under "$q_other" "$q_root" run build @ok >/dev/null 2>&1 || { harness_abandon "the green run under the other root"; return; }
# One wrapper, killed and never released, read from both worktrees under this
# state root and, unless `-` is wanted, from this worktree under the other
# (q_other, or Q_OTHER_RUNS); the runs published afterwards clear the
# sightings it leaves. The wrapper exports Q_ENV_RUNS as its state root, the
# harness's by default.
q_case() { # want-root want-sib want-other dir argv...: the statuses wanted in q_root, in q_sib, in q_root under the other root
  local want_root=$1 want_sib=$2 want_other=$3 dir=$4 pid rc_root out_root rc_sib out_sib other=${Q_OTHER_RUNS:-$q_other}
  shift 4
  (cd "$dir" && OCANNL_TOOL_TEST_RUNS=${Q_ENV_RUNS:-$q_runs} PATH=$q_bin:$PATH \
    exec bash "$q_slot" "$TMP/queued.never" exec -- "$@") >/dev/null 2>&1 &
  pid=$!
  q_wraps+=("$pid:$TMP/queued.never") # for the harness's interrupted exit (q_kill_all)
  sleep .5
  q_capture "$q_root" status last
  rc_root=$q_rc out_root=$q_out
  q_capture "$q_sib" status last
  rc_sib=$q_rc out_sib=$q_out
  if [ "$want_other" = - ]; then
    q_rc=- q_out=
  else
    q_under "$other" "$q_root" status last >"$TMP/queued.out" 2>&1
    q_rc=$?
    q_out=$(cat "$TMP/queued.out")
  fi
  kill -KILL "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  local w kept=()
  for w in ${q_wraps[@]+"${q_wraps[@]}"}; do [ "${w%%:*}" = "$pid" ] || kept+=("$w"); done
  q_wraps=(${kept[@]+"${kept[@]}"})
  sleep 1.5 # its guardian, alone for a second once its wrapper is gone
  q "$q_root" run build @ok >/dev/null 2>&1
  q "$q_sib" run build @ok >/dev/null 2>&1
  q_under "$other" "$q_root" run build @ok >/dev/null 2>&1
  if [ -n "${Q_WHY:-}" ]; then
    if [ "$(grep -c '^queued:' <<<"$out_root")" != 1 ] || ! grep -qF "$Q_WHY" <<<"$out_root"; then
      q_detail="queued provenance wanted $Q_WHY: $out_root"; return 1
    fi
  fi
  if [ -n "${Q_OTHER_WHY:-}" ]; then
    if [ "$(grep -c '^queued:' <<<"$q_out")" != 1 ] || ! grep -qF "$Q_OTHER_WHY" <<<"$q_out"; then
      q_detail="other-root provenance wanted $Q_OTHER_WHY: $q_out"; return 1
    fi
  fi
  [ "$rc_root" = "$want_root" ] && [ "$rc_sib" = "$want_sib" ] && [ "$q_rc" = "$want_other" ] && return 0
  q_detail="status last beside a queued \`$*\` from $dir: $rc_root in the worktree, $rc_sib in the sibling, $q_rc under the other root (want $want_root, $want_sib, $want_other): $out_root | $out_sib | $q_out"
  return 1
}
# One queued line per ground, alongside the unchanged classification matrix.
# Only exec-argv assignments name a known root; exported values stay unknown.
q_provenance_root=$(cd "$q_root" && pwd -P)
q_provenance() {
  local label=$1
  shift
  q_detail=
  if q_case "$@"; then report 0 "queued provenance: $label"
  else report 1 "queued provenance: $label" "$q_detail"; fi
}
Q_WHY="[worktree: $q_provenance_root (script path); state root: $q_runs (env assignment)]" \
  q_provenance 'script path and explicit state root' 3 0 0 "$TMP" env "OCANNL_TOOL_TEST_RUNS=$q_runs" "$q_root/tools/test-run.sh" run build @red
Q_WHY="[worktree: $q_provenance_root (env -C); state root: $q_runs (env assignment)]" \
  q_provenance 'env -C' 3 0 0 "$TMP" env -C "$q_root" "OCANNL_TOOL_TEST_RUNS=$q_runs" tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); state root: $q_runs (env assignment)]" \
  q_provenance 'cwd' 3 0 0 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_runs" tools/test-run.sh run build @red
q_unknown_chdir "$q_runs"
Q_WHY="[unknown directory (shell text in env -C); state root: $q_runs (env assignment)]" \
  q_provenance 'unknown directory' 3 3 0 "$TMP" "${q_unknown[@]}"
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (default HOME not named in exec argv)]" \
  q_provenance 'unknown default HOME' 3 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (shell text in OCANNL_TOOL_TEST_RUNS)]" \
  q_provenance 'shell text in state root' 3 0 3 "$q_root" env -S 'OCANNL_TOOL_TEST_RUNS=${HOME}/queued-unread tools/test-run.sh run build @red'
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (not named in exec argv)]" \
  q_provenance 'exported root stays unknown' 3 0 3 "$q_root" tools/test-run.sh run build @red
Q_OTHER_WHY="[worktree: $q_provenance_root (cwd); state root: $q_other (env assignment)]" \
  q_provenance 'explicit other root excludes this reader' 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other" tools/test-run.sh run build @red
Q_OTHER_RUNS=$q_home/.ocannl-test-runs \
Q_OTHER_WHY="[worktree: $q_provenance_root (cwd); state root: $q_home/.ocannl-test-runs (default under argv HOME)]" \
  q_provenance 'default under argv HOME' 0 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS "HOME=$q_home" tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (default HOME cleared in exec argv)]" \
  q_provenance 'cleared default HOME' 3 0 3 "$q_root" env -i tools/test-run.sh run build @red
Q_WHY="[worktree: $q_provenance_root (cwd); unknown state root (default HOME holds shell text)]" \
  q_provenance 'shell text in default HOME' 3 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS -S 'HOME=${QUEUED_HOME} tools/test-run.sh run build @red'
q_detail=
# A wrapper outside any worktree, its command moved into this one; one in
# this worktree, its command moved into the sibling (over-read before: the
# relative word resolved against the wrapper's directory); a `--chdir=DIR`
# relative to the wrapper's directory; a nested env's `-C`, relative to the
# outer one's; two `-C` in one env, the last winning, relative to the
# directory env was entered in (as GNU env does); BSD env's `-P` operand; a
# `-S STRING` whose string is the command, spaced or attached.
q_case 3 0 - "$TMP" env -C "$q_root" tools/test-run.sh run build @red &&
  q_case 0 3 - "$q_root" env -C "$q_sib" tools/test-run.sh run build @red &&
  q_case 3 0 - "$TMP" env --chdir=queued-repo tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_sib" env -C "$TMP" env -C queued-repo tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_root" env -C "$TMP" -C . tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_root" env -P /usr/bin tools/test-run.sh run build @red &&
  q_case 3 0 - "$q_root" env -S 'tools/test-run.sh run build @red' &&
  q_case 3 0 - "$q_root" env '-Stools/test-run.sh run build @red' || :
# Released, the moved launch publishes its run in this worktree, and the
# wait that followed it ends with that run's verdict.
if [ -z "$q_detail" ]; then
  q_before=$(q_last "$q_root")
  (cd "$TMP" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH \
    exec bash "$q_slot" "$TMP/queued.release14" exec -- env -C "$q_root" tools/test-run.sh run build @red) >/dev/null 2>&1 &
  q_wraps+=("$!:$TMP/queued.release14")
  sleep .5
  q "$q_root" wait last --timeout 60 >"$TMP/queued-follow.out" 2>&1 &
  q_follow=$!
  sleep 1
  touch "$TMP/queued.release14"
  wait "$q_follow"
  q_rc=$?
  q_follow=
  q_out=$(cat "$TMP/queued-follow.out")
  q_red=$(q_last "$q_root")
  { [ "$q_rc" = 1 ] && [ -n "$q_red" ] && [ "$q_red" != "$q_before" ] && grep -qF "$q_red" <<<"$q_out"; } ||
    q_detail="wait last across the release of an env -C launch: exit $q_rc (want 1, its own); last: ${q_red:-none}: $q_out"
  q_release_all
fi
if [ -z "$q_detail" ]; then report 0 "$q_cd_label"; else report 1 "$q_cd_label" "$q_detail"; fi

# A shell running `run A; <wait>; run B` from one `-c` string: once A has its
# verdict and B is still the shell's text, `last` is A and its verdict is the
# answer (a `-c` string is never parsed); once B's own process runs, `wait
# last` follows it to B's verdict.
q_detail=
q_before=$(q_last "$q_root")
(cd "$q_root" && OCANNL_TOOL_TEST_RUNS=$q_runs PATH=$q_bin:$PATH exec bash -c '
  tools/test-run.sh run build @ok >/dev/null 2>&1
  while [ ! -e "$1" ]; do sleep .1; done
  tools/test-run.sh run build @red' q-held "$TMP/queued.release15") >/dev/null 2>&1 &
q_wraps+=("$!:$TMP/queued.release15")
if ! q_until 30 q_finished "$q_root" "$q_before"; then
  q_detail="the held shell's first run never finished: last: $(q_last "$q_root")"
else
  q_capture "$q_root" status last
  { [ "$q_rc" = 0 ] && grep -qF 'verdict: pass' <<<"$q_out"; } ||
    q_detail="status last while the shell holds its second launch: exit $q_rc (want 0, the first run's): $q_out"
  if [ -z "$q_detail" ]; then
    q_capture "$q_root" wait last --timeout 1
    [ "$q_rc" = 0 ] || q_detail="wait last while the shell holds its second launch: exit $q_rc (want 0, the first run's): $q_out"
  fi
fi
q_green=$(q_last "$q_root")
q_release_all
if [ -z "$q_detail" ]; then
  q_capture "$q_root" wait last --timeout 30
  { [ "$q_rc" = 1 ] && [ "$(q_last "$q_root")" != "$q_green" ]; } ||
    q_detail="wait last once the held launch ran: exit $q_rc (want 1, its own): $q_out"
fi
if [ -z "$q_detail" ]; then report 0 "$q_held_label"; else report 1 "$q_held_label" "$q_detail"; fi

# A launch of this worktree under another state root: named by an `env`
# assignment in its argv (a trailing slash, an `-u` before it, a `--` after
# it, an interpreter and its `--` after it, a symlink then `..` in it, which
# the launch shell's logical cd resolves beside the link, or, the logical
# destination absent, beside the link's target: a launch is one under either
# reading) it is no launch under this root
# and one under that (the control); an `env -i` clears the exported root (the
# default root: none of these); the default root is under the launch's HOME,
# so `-u OCANNL_TOOL_TEST_RUNS HOME=DIR` is a launch under DIR's default
# root and none here, spaced or attached (`-uNAME`), and so is the cluster
# `-iC WORKTREE HOME=DIR` from outside the worktree and `env - HOME=DIR`
# (a bare `-` is `-i`); `-u` with no HOME named is a launch under an unknown
# root, so it is one everywhere it could be asked about; a root is read
# literally, so `~/queued-tilde` is the directory `~` of the worktree, as the
# script's own `cd "$RUNS"` reads it; the harness's own default root is never
# read, so the `-i` case is checked under the two roots that are not it.
# A root holding whitespace (a trailing space) is read exact where /proc
# gives the words, and where the table flattens them a reader whose own root
# holds whitespace excludes no launch by its root: either way the launch is
# one under that root and none under the harness roots.
# A value still holding shell text (`${HOME}/...` inside an `-S` string,
# which env expands and the reader does not) names an unknown root, and an
# unknown `-C` operand an unknown directory: the launch is here, in every
# worktree asked. Exported alone, the root is over-read: environments are never read
# (/proc/PID/environ is the exec-time one, stale under a wrapper that exports
# before it runs its command), so the launch is in flight here, loud: a wait
# that times out and then `unpublished:`, as stated.
q_detail=
q_home=$TMP/queued-home
mkdir -p "$q_home" "$TMP/queued-actual/child"
ln -sfn "$TMP/queued-actual/child" "$TMP/queued-link"
q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other" tools/test-run.sh run build @red &&
  q_case 0 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS "OCANNL_TOOL_TEST_RUNS=$q_other/" -- tools/test-run.sh run build @red &&
  q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$TMP/queued-link/../${q_other##*/}" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$TMP/queued-actual/queued-absent q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$TMP/queued-link/../queued-absent" tools/test-run.sh run build @red &&
  q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other" bash -- tools/test-run.sh run build @red &&
  q_case 0 0 0 "$q_root" env -i "HOME=$HOME" "PATH=$PATH" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS "HOME=$q_home" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$q_root" env -uOCANNL_TOOL_TEST_RUNS "HOME=$q_home" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$TMP" env -iC "$q_root" "HOME=$q_home" "PATH=$PATH" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 0 0 3 "$q_root" env - "HOME=$q_home" "PATH=$PATH" tools/test-run.sh run build @red &&
  Q_OTHER_RUNS=$q_home/.ocannl-test-runs q_case 3 0 3 "$q_root" env -u OCANNL_TOOL_TEST_RUNS tools/test-run.sh run build @red &&
  Q_OTHER_RUNS="$q_root/~/queued-tilde" q_case 0 0 3 "$q_root" env 'OCANNL_TOOL_TEST_RUNS=~/queued-tilde' tools/test-run.sh run build @red &&
  Q_OTHER_RUNS="$q_other " q_case 0 0 3 "$q_root" env "OCANNL_TOOL_TEST_RUNS=$q_other " tools/test-run.sh run build @red &&
  q_case 3 0 3 "$q_root" env -S 'OCANNL_TOOL_TEST_RUNS=${HOME}/queued-unread tools/test-run.sh run build @red' &&
  q_unknown_chdir "$q_runs" && q_case 3 3 - "$TMP" "${q_unknown[@]}" &&
  Q_ENV_RUNS=$q_other q_case 3 0 3 "$q_root" tools/test-run.sh run build @red || :
if [ -z "$q_detail" ]; then report 0 "$q_root_label"; else report 1 "$q_root_label" "$q_detail"; fi
}
harness_leg_run '105: the residuals of following a queued launch: env -C, a shell-held launch, another state root #lifecycle' leg_105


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

# ---------------------------------------------------------------------------
# Leg 102: --subject tests the named file in place of tools/test-run.sh
# (gh-ocannl-1925)
# ---------------------------------------------------------------------------
# The control every change to the script wants -- "this leg fails against the
# script without it" -- as one option. The subject here is the script with one
# rule of proc_table_perl taken out: the line that keeps a queued `prepush
# --list` (which launches nothing) from reading as a launch in flight. This
# harness, run on leg 99 against it, must exit 1 with exactly one FAIL, the
# check that rule answers, and every other check of the leg passed: a subject
# that reached no fixture root would pass them all, one staged without what it
# sources would fail them all. The run's header carries the mutant's digest,
# and its variable names a file that does not exist, which the option
# outranks. The refusals are the same harness stopped before any leg.
subj_label="--subject tests the named copy: without the prepush --list rule, leg 99 fails in that one check alone"
subj_refuse_label="a subject that is no file, or no value, is refused before any leg, by the option and by the variable"
subj_run() { # MEMBER [NAME=VALUE...] -- [harness argv...]: sets subj_rc, subj_out
  local member=$1 envs=()
  shift
  while [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  subj_rc=0
  (
    unset OCANNL_TOOL_HARNESS_STRICT OCANNL_TOOL_HARNESS_EXPECTED_SKIPS \
      OCANNL_TOOL_HARNESS_NAME OCANNL_TOOL_HARNESS_SKIP_RECORD OCANNL_TOOL_HARNESS_DUNE_SKIP_RECORD \
      OCANNL_TOOL_HARNESS_SUBJECT
    mkdir -p "$TMP/subj/tmp"
    env ${envs[@]+"${envs[@]}"} TMPDIR="$TMP/subj/tmp" bash "$member" "$@"
  ) >"$TMP/subj/out" 2>&1 || subj_rc=$?
  subj_out=$(cat "$TMP/subj/out")
}
leg_102() {
local mutant=$TMP/subj/mutant.sh absent=$TMP/subj/no-such-script.sh digest fails detail=
mkdir -p "$TMP/subj"
awk 'index($0, "next if $w[$i + 1] eq \"prepush\" && grep") { n++; next }
     { print } END { exit n == 1 ? 0 : 1 }' "$SRC" >"$mutant" && bash -n "$mutant" ||
  { harness_abandon "the prepush --list rule is not in $SRC exactly once; the mutant is broken"; return; }
digest=$(cksum <"$mutant")
subj_run "$SELF" "OCANNL_TOOL_HARNESS_SUBJECT=$absent" -- --subject "$mutant" --only '^99:'
fails=$(grep '^FAIL  ' <<<"$subj_out")
if [ "$subj_rc" != 1 ]; then detail="exit $subj_rc (want 1)"
elif [ "$fails" != "FAIL  $q_pp_label" ]; then detail="the checks failed are not that one alone"
elif ! grep -q '^PASS  ' <<<"$subj_out"; then detail="no check passed"
elif ! grep -qxF "  digest $digest" <<<"$subj_out"; then detail="the header does not carry the mutant's digest $digest"
elif ! grep -qF "ran 1 leg(s):" <<<"$subj_out"; then detail="the run did not account for its one leg"
fi
if [ -z "$detail" ]; then report 0 "$subj_label"; else report 1 "$subj_label" "$detail: $subj_out"; fi
detail=
subj_run "$SELF" -- --subject "$absent" --only '^99:'
{ [ "$subj_rc" = 2 ] && [ "$subj_out" = "no $absent" ]; } ||
  detail="--subject on a missing file: exit $subj_rc (want 2): $subj_out"
if [ -z "$detail" ]; then
  subj_run "$SELF" "OCANNL_TOOL_HARNESS_SUBJECT=$absent" -- --only '^99:'
  { [ "$subj_rc" = 2 ] && [ "$subj_out" = "no $absent" ]; } ||
    detail="the variable on a missing file: exit $subj_rc (want 2): $subj_out"
fi
if [ -z "$detail" ]; then
  subj_run "$SELF" -- --only '^99:' --subject
  { [ "$subj_rc" = 2 ] && [ "$subj_out" = "${SELF##*/}: --subject needs a file" ]; } ||
    detail="--subject with no value: exit $subj_rc (want 2): $subj_out"
fi
if [ -z "$detail" ]; then
  subj_run "$SELF" "OCANNL_TOOL_HARNESS_SUBJECT=$mutant" -- --subject= --only '^99:'
  { [ "$subj_rc" = 2 ] && [ "$subj_out" = "${SELF##*/}: --subject needs a file" ]; } ||
    detail="--subject= with an empty value: exit $subj_rc (want 2): $subj_out"
fi
if [ -z "$detail" ]; then report 0 "$subj_refuse_label"; else report 1 "$subj_refuse_label" "$detail"; fi
}
harness_leg_run '102: --subject tests the named copy in place of the script #harness' leg_102

# Each repository has a "selected" ref. Their blobs, and the target's two
# versions of its own blob, differ from one another.
subj_commit() { # CHECKOUT MESSAGE
  local add_dirs=(tools)
  [ ! -d "$1/scripts" ] || add_dirs+=(scripts)
  harness_git -C "$1" add -A -- "${add_dirs[@]}" &&
    harness_git -C "$1" -c user.name=harness -c user.email=harness@example.com \
      -c commit.gpgsign=false -c core.hooksPath=/dev/null commit -qm "$2" &&
    harness_git -C "$1" rev-parse HEAD
}

leg_102b() {
  local target=$TMP/subj/checkout foreign=$TMP/subj/foreign member probe_member
  local empty before_sib first missing_sib bad_source bad_group next other digest group_digest stock mutant line
  local sib_check_file sib_out sib_rc bad_line first_file
  mkdir -p "$target/tools" "$target/scripts" "$foreign/tools"
  harness_git init -q "$target"
  harness_git init -q "$foreign"

  # Closed-form controls on list_sourced_siblings: non-conforming column-0
  # `. ` or `source ` lines fail naming the line; indented lines are ignored.
  sib_check_file=$TMP/subj/sib-check.sh
  for bad_line in \
    'source tools/box-jobs.sh' \
    '. "tools/box-jobs.sh"' \
    '. tools/box-jobs.sh # trailing comment' \
    '. ' \
    '. ../escape.sh' \
    '. /etc/passwd'; do
    printf '#!/usr/bin/env bash\n. tools/box-jobs.sh\n%s\n' "$bad_line" >"$sib_check_file"
    sib_rc=0
    sib_out=$(list_sourced_siblings "$sib_check_file" 2>&1) || sib_rc=$?
    [ "$sib_rc" = 1 ]
    grep -Fq "$sib_check_file:3:" <<<"$sib_out"
    grep -Fq -- "$bad_line" <<<"$sib_out"
  done
  printf '#!/usr/bin/env bash\n  . "$runner_root/tools/opam-env.sh"\n  source tools/ignored.sh\n. tools/box-jobs.sh\n' >"$sib_check_file"
  sib_out=$(list_sourced_siblings "$sib_check_file")
  [ "$sib_out" = 'tools/box-jobs.sh' ]
  report 0 "list_sourced_siblings refuses non-conforming column-0 source lines and ignores indented ones"

  printf 'root\n' >"$target/tools/marker"
  empty=$(subj_commit "$target" no-runner)

  # Commit predating fixture-sibling.sh (its test-run.sh does not list it,
  # and the commit does not contain it, while the later working tree does).
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  before_sib=$(subj_commit "$target" before-fixture-sibling)

  # Commit missing a listed sibling (tools/fixture-sibling.sh absent from the
  # commit even though it is added to the working tree below).
  cp "$SRC" "$target/tools/test-run.sh"
  printf '\n[ -r tools/fixture-sibling.sh ] || die "cannot read tools/fixture-sibling.sh"\n. tools/fixture-sibling.sh\n' >>"$target/tools/test-run.sh"
  missing_sib=$(subj_commit "$target" missing-sibling)

  # Commit whose test-run.sh contains a non-conforming column-0 source line.
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '\nsource tools/box-jobs.sh\n' >>"$target/tools/test-run.sh"
  bad_source=$(subj_commit "$target" bad-source-line)

  # Commit whose scripts/process-group.sh drops group_alive() while the working
  # tree keeps an intact copy (pins direct GROUP_SRC reads under --subject-rev).
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '# broken group_alive fixture\n' >"$target/scripts/process-group.sh"
  bad_group=$(subj_commit "$target" bad-group)

  # Commit `first`: has its own tools/fixture-sibling.sh, scripts/process-group.sh
  # and tools/box-jobs.sh text, plus a legacy sibling deleted in `next`.
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '[ "${REVPROBE:-}" != 1 ] || echo "sibling:from-first"\n' >"$target/tools/fixture-sibling.sh"
  printf '[ "${REVPROBE:-}" != 1 ] || echo "legacy:from-first"\n' >"$target/tools/legacy-sibling.sh"
  printf '\n# first group fixture\n' >>"$target/scripts/process-group.sh"
  printf '\n# first box-jobs fixture\n' >>"$target/tools/box-jobs.sh"
  printf '\n[ -r tools/fixture-sibling.sh ] || die "cannot read tools/fixture-sibling.sh"\n. tools/fixture-sibling.sh\n' >>"$target/tools/test-run.sh"
  printf '[ -r tools/legacy-sibling.sh ] || die "cannot read tools/legacy-sibling.sh"\n. tools/legacy-sibling.sh\n' >>"$target/tools/test-run.sh"
  printf '\n# first subject fixture\n' >>"$target/tools/test-run.sh"
  digest=$(cksum <"$target/tools/test-run.sh")
  group_digest=$(cksum <"$target/scripts/process-group.sh")
  first=$(subj_commit "$target" first)

  # Commit `next` (and the working tree): deletes legacy-sibling.sh and changes
  # fixture-sibling.sh's marker to from-worktree.
  rm -f "$target/tools/legacy-sibling.sh"
  stage_sourced "$target"
  cp "$SRC" "$target/tools/test-run.sh"
  printf '[ "${REVPROBE:-}" != 1 ] || echo "sibling:from-worktree"\n' >"$target/tools/fixture-sibling.sh"
  printf '\n[ -r tools/fixture-sibling.sh ] || die "cannot read tools/fixture-sibling.sh"\n. tools/fixture-sibling.sh\n' >>"$target/tools/test-run.sh"
  printf '\n# second subject fixture\n' >>"$target/tools/test-run.sh"
  next=$(subj_commit "$target" next)
  harness_git -C "$target" update-ref refs/heads/selected "$first"

  printf '# foreign subject fixture\n' >"$foreign/tools/test-run.sh"
  other=$(subj_commit "$foreign" foreign)
  harness_git -C "$foreign" update-ref refs/heads/selected "$other"

  cp "$SELF" "$HERE/test-test-run-common.sh" "$HERE/test-test-run.sh" "$JOBS_SRC" "$SWEEP_SRC" "$target/tools/"
  cp "$HERE/../scripts/harness-support.sh" "$HERE/../scripts/fake-dune-prelude.sh" "$GROUP_SRC" "$HOOK_SRC" "$target/scripts/"
  member=$target/tools/${SELF##*/}
  probe_member=$target/tools/test-test-run-revprobe.sh
  cat >"$probe_member" <<'REVPROBE_MEMBER'
#!/usr/bin/env bash
. "$(cd "$(dirname "$0")" && pwd)/test-test-run-common.sh"
leg_revprobe() {
  local fx=$TMP/revprobe-fx runs=$TMP/revprobe-runs direct_out fx_out
  mkdir -p "$fx/tools" "$runs"
  cp "$SRC" "$fx/tools/test-run.sh"
  chmod +x "$fx/tools/test-run.sh"
  stage_sourced "$fx" || { harness_abandon "$stage_error"; return; }
  direct_out=$(OCANNL_TOOL_TEST_RUNS=$runs REVPROBE=1 "$SRC" paths runs 2>&1) ||
    { report 1 "direct run" "$direct_out"; return; }
  fx_out=$(OCANNL_TOOL_TEST_RUNS=$runs REVPROBE=1 "$fx/tools/test-run.sh" paths runs 2>&1) ||
    { report 1 "fixture run" "$fx_out"; return; }
  printf 'DIRECT:%s\n' "$(tr '\n' '|' <<<"$direct_out")"
  printf 'FIXTURE:%s\n' "$(tr '\n' '|' <<<"$fx_out")"
  ! grep -qxF '# first box-jobs fixture' "$JOBS_SRC" || printf 'JOBS_SRC:from-first\n'
  [ ! -e "${SRC%/*}/fixture-sibling.sh" ] || printf 'HAS_FIXTURE_SIB:src\n'
  [ ! -e "$fx/tools/fixture-sibling.sh" ] || printf 'HAS_FIXTURE_SIB:fx\n'
  report 0 "revprobe"
}
harness_leg_run '1: revprobe #probe' leg_revprobe
finish
REVPROBE_MEMBER

  subj_run "$member" "GIT_DIR=$foreign/.git" "GIT_WORK_TREE=$foreign" -- \
    --subject-rev selected --list-legs
  [ "$subj_rc" = 0 ]
  grep -qxF "  subject revision: $first" <<<"$subj_out"
  grep -qxF "  digest $digest" <<<"$subj_out"
  grep -qxF "  group digest $group_digest" <<<"$subj_out"
  grep -q 'listed .* leg(s); no leg ran' <<<"$subj_out"
  report 0 "the committed subject comes from the harness checkout despite a foreign Git environment"

  subj_run "$member" -- --subject "$SRC" --subject-rev "$first" --list-legs
  [ "$subj_rc" = 2 ]
  [ "$subj_out" = "${SELF##*/}: choose --subject or --subject-rev" ]
  subj_run "$member" -- --subject-rev no-such-subject --list-legs
  [ "$subj_rc" = 2 ]
  grep -qxF "${SELF##*/}: cannot resolve subject revision no-such-subject" <<<"$subj_out"
  subj_run "$member" -- --subject-rev "$empty" --list-legs
  [ "$subj_rc" = 2 ]
  grep -qxF "${SELF##*/}: revision $empty contains no tools/test-run.sh" <<<"$subj_out"
  if grep -q '^LEG  ' <<<"$subj_out"; then
    echo 'a missing subject reached a leg'
    exit 1
  fi
  subj_run "$member" -- --subject-rev "$missing_sib" --list-legs
  [ "$subj_rc" = 2 ]
  grep -qxF "${SELF##*/}: revision $missing_sib contains no tools/fixture-sibling.sh" <<<"$subj_out"
  if grep -q '^LEG  ' <<<"$subj_out"; then
    echo 'a missing sibling reached a leg'
    exit 1
  fi
  subj_run "$member" -- --subject-rev "$bad_source" --list-legs
  [ "$subj_rc" = 2 ]
  grep -Fq 'source tools/box-jobs.sh' <<<"$subj_out"
  if grep -q '^LEG  ' <<<"$subj_out"; then
    echo 'a non-conforming source line reached a leg'
    exit 1
  fi
  report 0 "conflicting selectors, an unknown revision, a missing runner or sibling and a bad source line refuse"

  # Revision whose siblings differ from (or no longer exist in) the working tree
  # runs with the revision's sibling text in both direct and staged fixture runs,
  # even when scripts/process-group.sh and tools/box-jobs.sh have been removed
  # from the working tree.
  rm -f "$target/scripts/process-group.sh" "$target/tools/box-jobs.sh"
  subj_run "$member" -- --subject-rev "$first" --list-legs
  [ "$subj_rc" = 0 ]
  grep -qxF "  group digest $group_digest" <<<"$subj_out"
  subj_run "$probe_member" -- --subject-rev "$first"
  [ "$subj_rc" = 0 ]
  grep -q '^DIRECT:.*sibling:from-first' <<<"$subj_out"
  grep -q '^DIRECT:.*legacy:from-first' <<<"$subj_out"
  grep -q '^FIXTURE:.*sibling:from-first' <<<"$subj_out"
  grep -q '^FIXTURE:.*legacy:from-first' <<<"$subj_out"
  grep -qxF 'JOBS_SRC:from-first' <<<"$subj_out"
  if grep -q 'sibling:from-worktree' <<<"$subj_out"; then
    echo "--subject-rev leaked working-tree sibling text: $subj_out"
    exit 1
  fi
  cp "$GROUP_SRC" "$target/scripts/process-group.sh"
  cp "$JOBS_SRC" "$target/tools/box-jobs.sh"
  report 0 "--subject-rev stages and runs the revision's own siblings, including ones differing from or absent in the working tree"

  # Revision predating a sibling works and does not stage the later sibling.
  subj_run "$probe_member" -- --subject-rev "$before_sib"
  [ "$subj_rc" = 0 ]
  if grep -q 'HAS_FIXTURE_SIB:' <<<"$subj_out" || grep -q 'sibling:from-' <<<"$subj_out"; then
    echo "--subject-rev staged a sibling absent from the revision: $subj_out"
    exit 1
  fi
  report 0 "--subject-rev on a revision predating a sibling works without staging the working tree's sibling"

  # Direct sibling reader control: a revision whose scripts/process-group.sh
  # drops group_alive() fails the real member's group_alive extraction even
  # though the working tree's scripts/process-group.sh is intact.
  subj_run "$member" -- --subject-rev "$bad_group" --only '^100:'
  [ "$subj_rc" = 1 ]
  grep -q '^FAIL  group_alive: extracted' <<<"$subj_out"
  report 0 "--subject-rev routes direct GROUP_SRC reads through the revision's staged sibling"

  # --subject FILE stays a single-file subject paired with working-tree siblings.
  first_file=$TMP/subj/standalone-subject.sh
  cp "$target/tools/test-run.sh" "$first_file"
  subj_run "$probe_member" -- --subject "$first_file"
  [ "$subj_rc" = 0 ]
  grep -q '^DIRECT:.*sibling:from-worktree' <<<"$subj_out"
  grep -q '^FIXTURE:.*sibling:from-worktree' <<<"$subj_out"
  report 0 "--subject FILE stays a single-file subject paired with working-tree siblings"

  # This is a fixture-owned manifest. Keep its basename split so the reach
  # census does not treat it as a read of the live manifest.
  local manifest=$target/tools/test-'harnesses.sh' script
  printf 'printf "%%s\\n" tools/test-test-run-first.sh tools/test-test-run-next.sh\n' \
    >"$manifest"
  for script in first next; do
    cat >"$target/tools/test-test-run-$script.sh" <<'MEMBER'
set -eu
printf 'subject argv %s\n' "$1"
case ${0##*/} in
  test-test-run-first.sh)
    git -C "$(dirname "$0")" update-ref refs/heads/selected "$NEXT_SUBJECT" ;;
esac
MEMBER
  done
  subj_run "$target/tools/test-test-run.sh" "NEXT_SUBJECT=$next" -- --subject-rev=selected
  [ "$subj_rc" = 0 ]
  [ "$(harness_git -C "$target" rev-parse selected)" = "$next" ]
  [ "$(grep '^subject argv ' <<<"$subj_out")" = "$(printf 'subject argv --subject-rev=%s\n' "$first" "$first")" ]
  report 0 "the dispatcher passes the same resolved commit to both members after the ref moves"

  stock='$HERE/'test-run.sh
  mutant=$target/tools/stock-reader-mutant.sh
  line=$(printf 'cksum <"%s" >/dev/null\ntest_run_close' "$stock")
  harness_line_mutant "$member" "$mutant" test_run_close "$line"
  subj_run "$mutant" -- --list-legs
  [ "$subj_rc" = 1 ]
  grep -qxF 'FAIL  the harness uses its selected source' <<<"$subj_out"
  grep -Fq 'cksum <"'"$stock"'" >/dev/null' <<<"$subj_out"
  report 0 "a stock runner read outside the default assignment fails the member"
}
harness_leg_run_errexit '102b: committed subjects stay pinned and stock runner bypasses fail #harness' leg_102b

test_run_close
