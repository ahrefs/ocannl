#!/usr/bin/env bash
# Sourced by sweep_remote.sh: execute the sweep's emitted remote shell text
# in cloned fixture homes. No backend or real host runs. The text is unchanged but for one name:
# `nvidia-smi` becomes the fixture's own by path, since a WSL destination's PATH prefix would find
# the real one first on a WSL host with a GPU.
remote_root=$tmp/remote
remote_bin=$tmp/remote-bin
mkdir -p "$remote_root" "$remote_bin"
remote_driver=$remote_bin/driver
cat >"$remote_driver" <<'DRIVER'
#!/bin/sh
set -eu
while [ "$1" = -o ]; do shift 2; done
host=$1
shift
[ "$#" -eq 1 ] || exit 97
case $host in minix-amd-linux|minix-amd-wsl|rog-nv-linux|rog-nv-wsl|elite-nv-wsl) ;; *) exit 97 ;; esac
fixture_home=$SWEEP_TEST_REMOTE_ROOT/$host
[ -d "$fixture_home/ocannl-staging/.git" ] || exit 97
# What Linux does with a single argument of 128 KiB, on any box this runs on (gh-ocannl-3176).
if [ "$(printf '%s' "$1" | wc -c)" -ge 131072 ]; then
  echo 'fixture ssh: Argument list too long' >&2
  exit 126
fi
stage=work
case $1 in
  *'"$HOME"'*) stage=probe ;;
  *window-bounds*) stage=window ;;
  'cat /proc/sys/kernel/random/boot_id 2>/dev/null') stage=identity ;;
esac
if [ "$stage" = probe ]; then
  epoch=$(date +%s)
  echo "$epoch" >"$fixture_home/probe-epoch"
  awk -F '\t' -v epoch="$epoch" 'BEGIN {OFS="\t"} {$1 += epoch; print}' \
    "$fixture_home/journal-template" >"$fixture_home/journal"
  # A box whose clock says nothing to the start probe.
  [ "$SWEEP_TEST_REMOTE_CASE" != clockless ] || : >"$fixture_home/probe-epoch"
fi
printf '%s\t%s\t%s\n' "$host" "$stage" "$(date +%s)" >>"$SWEEP_TEST_REMOTE_ROOT/transport"
# A connection lost while the box's switch check runs on over there. What runs on is another box's,
# so it holds neither the sweep's worktree lock (fd 9) nor its lab reservation (fd 8): on macOS, with
# no /proc for the lane to end it through, it outlives the sweep that started it.
case $SWEEP_TEST_REMOTE_CASE:$1 in
  switch-lost:*tools/switch-floors.pl*)
    SWEEP_TEST_REMOTE_CASE=switch-held "$0" "$host" "$1" </dev/null 8>&- 9>&- &
    waited=0
    until grep -q 'tools/switch-floors.pl' "$SWEEP_TEST_REMOTE_ROOT/commands" 2>/dev/null; do
      sleep 0.05
      waited=$((waited + 1))
      [ "$waited" -lt "$SWEEP_TEST_WAIT_TICKS" ] || exit 97
    done
    exit 255
    ;;
esac
case $SWEEP_TEST_REMOTE_CASE:$stage in
  replaced:window|unavailable:window) exit 255 ;;
  replaced:identity)
    attempts=$fixture_home/identity-attempts
    count=0
    [ ! -f "$attempts" ] || read -r count <"$attempts"
    count=$((count + 1))
    echo "$count" >"$attempts"
    [ "$count" -gt 2 ] || exit 255
    ;;
esac
# A harness may itself run inside a WSL sweep, whose PATH already contains
# these prefixes. Remove them before executing the generated command so only
# that command can supply the destination-specific prefix being asserted.
remote_path=
saved_ifs=$IFS
IFS=:
set -f
for path_entry in $PATH; do
  case $path_entry in /usr/local/cuda/bin|/usr/lib/wsl/lib|'') continue ;; esac
  remote_path=${remote_path}${remote_path:+:}$path_entry
done
IFS=$saved_ifs
# A leg whose script comes on standard input (gh-ocannl-3176): its size is on record, and only its
# beginning arrives in the script-cut case, or for the completion pass alone in script-cut-completion.
leg=argument
case $1 in
  *'=$(cat)'*)
    leg=script
    script=$fixture_home/leg-script
    cat >"$script"
    wc -c <"$script" >>"$SWEEP_TEST_REMOTE_ROOT/script-sizes"
    cut_leg=
    case $SWEEP_TEST_REMOTE_CASE in
      script-cut) cut_leg=1 ;;
      script-cut-completion) ! grep -qF '=== suite completion ===' "$script" || cut_leg=1 ;;
    esac
    if [ -n "$cut_leg" ]; then
      dd if="$script" of="$script.cut" bs=1000 count=1 2>/dev/null
      script=$script.cut
    fi
    exec <"$script"
    ;;
esac
# HOME changes only in this child environment; the controller never assigns it.
exec env HOME="$fixture_home" TMPDIR="$fixture_home" SWEEP_TEST_REMOTE_STAGE="$stage" \
  SWEEP_TEST_REMOTE_LEG="$leg" SWEEP_TEST_REMOTE_HOST="$host" PATH="$(dirname "$0"):$remote_path" \
  /bin/sh -c "$(printf '%s\n' "$1" | sed "s#nvidia-smi#$(dirname "$0")/nvidia-smi#g")"
DRIVER
cat >"$remote_bin/cat" <<EOF_CAT
#!/bin/sh
if [ "\$#" -eq 1 ] && [ "\$1" = /proc/sys/kernel/random/boot_id ]; then
  case \$SWEEP_TEST_REMOTE_CASE:\$SWEEP_TEST_REMOTE_STAGE in
    replaced:identity|replaced-ok:window|clockless:window) echo fixture-new-boot ;;
    *) echo fixture-boot ;;
  esac
  exit 0
fi
exec "$(command -v cat)" "\$@"
EOF_CAT
cat >"$remote_bin/mkdir" <<EOF_MKDIR
#!/bin/sh
# A box where a rerun's per-test cap cannot make its directory, as on a full filesystem.
case \$SWEEP_TEST_REMOTE_CASE:\$SWEEP_TEST_REMOTE_LEG:\$* in
  no-cap-dir:script:*.test-cap) echo "mkdir: cannot create directory: No space left on device" >&2; exit 1 ;;
esac
exec "$(command -v mkdir)" "\$@"
EOF_MKDIR
cat >"$remote_bin/date" <<EOF_DATE
#!/bin/sh
# The fixture probe and its journal share one captured clock reading, avoiding
# a second boundary between fixture creation and the emitted probe's date call.
if [ "\$SWEEP_TEST_REMOTE_STAGE" = probe ] && [ "\$*" = +%s ]; then
  exec "$(command -v cat)" "\$HOME/probe-epoch"
fi
exec "$(command -v date)" "\$@"
EOF_DATE
# macOS has no util-linux flock: implement the emitted `flock -n 9` operation
# on the inherited descriptor with the real OS flock (no lock-result stub).
cat >"$remote_bin/flock" <<'EOF_FLOCK'
#!/bin/sh
[ "$*" = '-n 9' ] || exit 97
exec perl -e 'use Fcntl ":flock"; open(my $h, ">&=9") or exit 1; exit(flock($h, LOCK_EX | LOCK_NB) ? 0 : 1)'
EOF_FLOCK
cat >"$remote_bin/systemd-inhibit" <<'EOF_HOLD'
#!/bin/sh
while [ "$1" != -- ]; do shift; done
shift
exec "$@"
EOF_HOLD
cat >"$remote_bin/journalctl" <<'EOF_JOURNAL'
#!/bin/sh
set -eu
printf '%s\t%s\n' "$SWEEP_TEST_REMOTE_HOST" "$*" >>"$SWEEP_TEST_REMOTE_ROOT/journal-queries"
start=0
end=9999999999
probe=0
while [ "$#" -gt 0 ]; do
  case $1 in
    -b) echo 'fixture current-boot kernel entry'; exit 0 ;;
    --since) start=${2#@}; shift ;;
    --until) end=${2#@}; shift ;;
    -n) probe=1; shift ;;
  esac
  shift
done
awk -F '\t' -v start="$start" -v end="$end" -v probe="$probe" \
  '$1 >= start && $1 <= end { sub(/^[^\t]*\t/, ""); print; if (probe) exit }' \
  "$HOME/journal" "$HOME/journal-nvidia-smi"
EOF_JOURNAL
cat >"$remote_bin/dmesg" <<'EOF_DMESG'
#!/bin/sh
# An empty dxg journal follows the real ring fallback. Native collection must
# instead accept its current-boot journal probe.
printf '%s\t%s\n' "$SWEEP_TEST_REMOTE_HOST" "$*" >>"$SWEEP_TEST_REMOTE_ROOT/ring-queries"
exit 0
EOF_DMESG
cat >"$remote_bin/opam" <<EOF_OPAM
#!/bin/sh
set -eu
case \$1 in var) exit 1 ;; esac
# A box whose switch has no dune left by the time of the rerun.
case \$SWEEP_TEST_REMOTE_CASE:\$* in no-dune:*' dune build -j 1 '*) exit 127 ;; esac
# ...or by the time of the completion pass alone, which the case's name gives its status.
case \$SWEEP_TEST_REMOTE_CASE:\$* in
  no-dune-completion-*:*' dune build -j 1 @runtest '*) exit "\${SWEEP_TEST_REMOTE_CASE##*-}" ;;
esac
# The scrubbing \`opam exec -- sh -c\` form: the fake opam plays opam's half and comes back here.
if [ "\$1" = exec ] && [ "\$#" -ge 4 ] && [ "\$3" = sh ] && [ "\$4" = -c ]; then
  SWEEP_TEST_OPAM_SELF=\$0 exec "$fake_bin/opam" "\$@"
fi
# The box's own switch, for the sweep's switch check.
[ ! -d "\$HOME/switch" ] || export SWEEP_TEST_SWITCH="\$HOME/switch"
lock=\$(pwd).lock
# A fresh open must be refused: the real far-side lock remains held during
# clean, suite, serial rerun and completion, rather than only during prep.
# The switch check alone takes no lock: it must never hold one against the suite.
case \$* in
  *tools/switch-floors.pl*) ;;
  *) perl -e 'use Fcntl ":flock"; open(my \$h, ">>", \$ARGV[0]) or exit 96; exit(flock(\$h, LOCK_EX | LOCK_NB) ? 96 : 0)' "\$lock" || exit 96 ;;
esac
# Keep this unquoted heredoc body within the shell scanner's supported contract.
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "\$SWEEP_TEST_REMOTE_HOST" "\${OCANNL_BACKEND:--}" "\$(pwd)" "\$(git rev-parse HEAD)" "\$PATH" "\$*" >>"\$SWEEP_TEST_REMOTE_ROOT/commands"
[ -z "\$(git status --porcelain)" ] || exit 95
# Which of the box's slot files are flocked while this dune runs (gh-ocannl-1177): a GPU leg that
# took its token runs with that token's slot held, by its own leg's open file, not by a marker.
slot_dir=\$HOME/.local/state/fleet-execution-slots/\$SWEEP_TEST_REMOTE_HOST
if [ -d "\$slot_dir" ]; then
  printf '%s\t%s\n' "\$*" "\$(perl -e 'use Fcntl ":flock"; my @held;
    for my \$i (1 .. 4) { open(my \$h, ">>", "\$ARGV[0]/slot.\$i") or next;
      push @held, \$i unless flock(\$h, LOCK_EX | LOCK_NB) }
    print join(" ", @held)' "\$slot_dir")" >>"\$SWEEP_TEST_REMOTE_ROOT/token-states"
fi
exec "$fake_bin/opam" "\$@"
EOF_OPAM
# RTC diagnostics also stay within the fixture even on a host with GPU tools.
cat >"$remote_bin/rocminfo" <<'EOF_ROCM'
#!/bin/sh
echo 'Runtime Version: fixture'
echo 'Name: gfx_fixture'
EOF_ROCM
cat >"$remote_bin/nvidia-smi" <<'EOF_NVIDIA'
#!/bin/sh
printf '%s\t%s\n' "$SWEEP_TEST_REMOTE_HOST" "$*" >>"$SWEEP_TEST_REMOTE_ROOT/nvidia-smi-calls"
# A bridge refusal met by nvidia-smi itself, where the case asks for one: stamped with the clock, or
# just inside the unit's window once the start probe has opened it.
if [ -e "$HOME/refuse-nvidia-smi" ]; then
  at=$(date +%s)
  [ ! -e "$HOME/probe-epoch" ] || at=$(($(cat "$HOME/probe-epoch") + 1))
  printf '%s\tkernel: misc dxg: dxgvmb_send_sync_msg: vmbus_sendpacket failed: fffffff5\n' "$at" \
    >>"$HOME/journal-nvidia-smi"
fi
case $* in
  *memory.free,memory.total*) echo '3962 MiB, 4096 MiB' ;;
  *) echo 'fixture GPU, fixture driver, fixture compute capability' ;;
esac
EOF_NVIDIA
cat >"$remote_bin/ldd" <<'EOF_LDD'
#!/bin/sh
exit 1
EOF_LDD
chmod +x "$remote_bin"/*

remote_reset() {
  local host
  remote_root=$(mktemp -d "$tmp/remote.XXXXXX")
  remote_root=$(cd "$remote_root" && pwd -P)
  for host in minix-amd-linux minix-amd-wsl rog-nv-linux rog-nv-wsl elite-nv-wsl; do
    mkdir -p "$remote_root/$host"
    git clone -q "$origin" "$remote_root/$host/ocannl-staging"
    : >"$remote_root/$host/journal-nvidia-smi"
    # In-window and outside lines: the fixture query obeys the supplied bounds.
    printf '%s\t%s\n' 1 'kernel: misc dxg: dxgvmb_send_sync_msg: vmbus_sendpacket failed: fffffff5' \
      1 'kernel: amdgpu: process pid 4242 DQM create queue type 1 failed. ret -12' \
      -100 'kernel: misc dxg: dxgvmb_send_sync_msg: vmbus_sendpacket failed: old' \
      10000 'kernel: amdgpu: process pid 4243 DQM create queue type 1 failed. ret -12' \
      >"$remote_root/$host/journal-template"
  done
}
remote_sweep() {
  SWEEP_TEST_SSH_MODE=local SWEEP_TEST_REMOTE_DRIVER=$remote_driver \
    SWEEP_TEST_REMOTE_ROOT=$remote_root run_sweep_args "$@"
}
remote_row() { awk -F '\t' '$1 == "unit" && $2 == "minix" {print $4 ":" $9 ":" $10}' "$1"; }
remote_failure='File "test/dune", lines 1-4, characters 0-0:
1 | (rule
2 | (alias runtest-state-probe)
unit.exe: segmentation fault'

# Prep, forced clean, collection, serial rerun and completion through one path
# on both boots. No runtime name buys this rerun: only the kernel refusal can.
for boot in linux wsl; do
  remote_reset
  # The box's own environment carries credentials (gh-ocannl-1280): the fixture's remote shell
  # inherits these, as a box's login environment exports its token, and the switch's environment
  # sets them again inside `opam exec`. Every dune the legs' emitted text runs must be scrubbed
  # inside it -- clean, @check, suite, serial rerun, completion, RTC context.
  local_remote=$(SWEEP_TEST_HOSTS=$tmp/hosts-$boot.sh SWEEP_TEST_OPAM_RC=1 \
    GH_TOKEN=fixture-not-a-token FOO_API_KEY=fixture-not-a-key SWEEP_TEST_CREDENTIAL_PLAIN=kept \
    SWEEP_TEST_CREDENTIALS=$remote_root/credentials SWEEP_TEST_SWITCH_CREDENTIALS=1 \
    SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only hip --force)
  local_record=$(sed -n 's/^run:  *//p' <<<"$local_remote")
  local_log=$(awk -F '\t' '$1 == "unit" && $2 == "minix" {print $6}' "$local_record")
  kind=native
  [ "$boot" != wsl ] || kind=dxg
  [ "$(remote_row "$local_record")" = "fail:1:$kind" ]
  grep -q '^  minix/hip: serial rerun: all clean$' <<<"$local_remote"
  grep -q '^  minix/hip: serial rerun: suite completed$' <<<"$local_remote"
  # A HIP unit whose suite ran asks for the WMMA probe (gh-ocannl-1658), and a swept ref without
  # tools/hip-wmma-probe.sh says so -- the controls after this loop give the fixture one.
  grep -q '^  minix/hip: wmma probe: not at ' <<<"$local_remote"
  grep -q '^=== .* window: 1 ' "$(window_sidecar "$local_log")"
  grep -q '^=== serial rerun @test/runtest-state-probe: exit 0 ===$' "$local_log"
  grep -q '^=== suite completion: exit 0 ===$' "$local_log"
  # The cleared unit's per-action verdict records came back over the same
  # transport, from beside the far-side worktree (gh-ocannl-1114).
  [ -d "$remote_root/minix-amd-$boot/ocannl-staging-worktrees/sweep.verdict-records" ]
  grep -q '^OCANNL_TOOL_VERDICT_ACTION' "${local_log%.log}.verdict-records"
  absent 'skip evidence unavailable' <<<"$local_remote"
  [ "$(git -C "$remote_root/minix-amd-$boot/ocannl-staging-worktrees/sweep" rev-parse HEAD)" = \
    "$(git -C "$main" rev-parse HEAD)" ]
  [ "$(awk -F '\t' '$1 == "minix-amd-'"$boot"'" && $6 == "exec -- dune clean" {n++} END {print n+0}' "$remote_root/commands")" -eq 1 ]
  jobs=$(box_jobs_sweep_jobs minix hip minix-amd-$boot)
  awk -F '\t' -v host="minix-amd-$boot" -v jobs="$jobs" -v sha="$(git -C "$main" rev-parse HEAD)" -v cwd="$remote_root/minix-amd-$boot/ocannl-staging-worktrees/sweep" \
    '$1 == host {
      if ($4 != sha || $3 != cwd) exit 1
      if ($6 == "exec -- dune build -j " jobs " --force @runtest @train @bin/twin-tile-dry") suite++
      if ($6 == "exec -- dune build -j 1 @test/runtest-state-probe") serial++
      if ($6 == "exec -- dune build -j 1 @runtest @train @bin/twin-tile-dry") completion++
    }
    END {if (suite != 1 || serial != 1 || completion != 1) exit 1}' "$remote_root/commands"
  prefix=/usr/local/cuda/bin:
  [ "$boot" != wsl ] || prefix=$prefix/usr/lib/wsl/lib:
  awk -F '\t' -v prefix="$prefix" '$2 == "hip" {if (index($5, prefix) != 1) exit 1; seen++} END {if (!seen) exit 1}' "$remote_root/commands"
  if [ "$boot" = linux ]; then absent '/usr/lib/wsl/lib' "$remote_root/commands"; fi
  # After this boot's other assertions, so the controls below still meet their own oracles first.
  credential_free "$remote_root/credentials" 6
  grep -q '^exec -- dune clean	' "$remote_root/credentials"
  grep -q '^exec -- dune build @arrayjit/test/runtest-test_hip_compile_options --force	' \
    "$remote_root/credentials"
  grep -q '^exec -- dune build -j 1 @runtest @train @bin/twin-tile-dry	' "$remote_root/credentials"
  # Dirty reused worktree is reset, including untracked strays. multidev_cc's environment is not
  # hip's, so it has a worktree of its own beside hip's `sweep` (unit_worktree_name).
  remote_wt=$remote_root/minix-amd-$boot/ocannl-staging-worktrees/sweep-multidev_cc
  local_remote=$(SWEEP_TEST_HOSTS=$tmp/hosts-$boot.sh SWEEP_TEST_JOBS=3 \
    remote_sweep --only multidev_cc --target remote-width)
  grep -q '^  minix/multidev_cc: incremental-pass ' <<<"$local_remote"
  awk -F '\t' -v host="minix-amd-$boot" -v cwd="$remote_wt" \
    '$1 == host && $2 == "multidev_cc" {if ($3 != cwd) exit 1; seen++} END {if (!seen) exit 1}' \
    "$remote_root/commands"
  echo dirty >"$remote_wt/fixture"
  echo stray >"$remote_wt/untracked"
  local_remote=$(SWEEP_TEST_HOSTS=$tmp/hosts-$boot.sh SWEEP_TEST_JOBS=3 \
    remote_sweep --only multidev_cc --target remote-width)
  grep -q '^  minix/multidev_cc: incremental-pass ' <<<"$local_remote"
  [ ! -e "$remote_wt/untracked" ]
  [ -z "$(git -C "$remote_wt" status --porcelain)" ]
  grep -q 'exec -- dune runtest -j 3 remote-width$' "$remote_root/commands"
done

# elite's cuda unit, up (gh-ocannl-3034): its suite runs in the WSL guest, at the width of the bridge,
# and the unit says the device memory it started with, which a card of 4 GB needs beside an
# out-of-memory failure. A box that measures nothing has no measurement prerequisites, so unlike
# rog's its lane says nothing of a box check.
remote_reset
elite_unit=$(SWEEP_TEST_ELITE_STATUS=up remote_sweep --only cuda --target test/operations)
grep -q '^  elite/cuda: incremental-pass ' <<<"$elite_unit"
for local_unit in elite rog-nv; do
  grep -qx "  $local_unit/cuda: device memory at start: 3962 MiB free of 4096 MiB" <<<"$elite_unit"
done
[ "$(grep 'memory.free,memory.total' "$remote_root/nvidia-smi-calls" | cut -f 1 | sort)" = \
  "$(printf 'elite-nv-wsl\nrog-nv-linux')" ]
absent '^  elite: box check' <<<"$elite_unit"
grep -q '^  rog-nv: box check: not at ' <<<"$elite_unit"
awk -F '\t' '$1 == "elite-nv-wsl" && $6 == "exec -- dune runtest -j 2 test/operations" && \
  index($5, "/usr/local/cuda/bin:/usr/lib/wsl/lib:") == 1 {seen++} END {exit seen != 1}' \
  "$remote_root/commands"
[ "$(awk -F '\t' '$1 == "unit" && $2 == "elite" {print $4 ":" $9 ":" $10 ":" $11}' \
  "$(sed -n 's/^run:  *//p' <<<"$elite_unit")")" = 'incremental-pass:1:dxg:discrete/sm_86' ]
# The switch check on the far side (gh-ocannl-3208), in the weekly sweep's own mode: minix's switch
# is behind, so neither of its units starts dune and the second is not dialled at all; rog's is at
# the pin, and its unit runs.
commit_switch_check
remote_reset
plant_switch "$remote_root/minix-amd-linux/switch" behind
plant_switch "$remote_root/rog-nv-linux/switch" at
switch_behind=$(remote_sweep --slow --force --only minix:hip --only multidev_cc --only rog-nv:cuda)
grep -q "^  minix: switch check: OPAM SWITCH BEHIND the swept commit -- this box's failure" <<<"$switch_behind"
grep -q "^    switch-floors: binding: switch switch was built from ${switch_old:0:7}, which does not contain the pinned ${switch_pinned:0:7}, " \
  <<<"$switch_behind"
for local_unit in hip multidev_cc; do
  grep -q "^  minix/$local_unit: error (the box's opam switch is behind" <<<"$switch_behind"
done
# The unit that met it was dialled, so it has its kernel window, on a log that says why it ended.
switch_record=$(sed -n 's/^run:  *//p' <<<"$switch_behind")
[ "$(remote_row "$switch_record")" = "$(printf 'error:1:native\nerror:-:-')" ]
grep -q '^switch-floors: binding: .*this tree needs it' \
  "$(awk -F '\t' '$1 == "unit" && $2 == "minix" && $3 == "hip" {print $6}' "$switch_record")"
grep -q '^  rog-nv: switch check: no package behind -- ' <<<"$switch_behind"
grep -q '^  rog-nv/cuda: pass ' <<<"$switch_behind"
[ "$(awk -F '\t' '$1 == "minix-amd-linux" {print $6}' "$remote_root/commands")" = \
  'exec -- perl tools/switch-floors.pl .' ]
[ "$(awk -F '\t' '$1 == "rog-nv-linux" {print $6; exit}' "$remote_root/commands")" = \
  'exec -- perl tools/switch-floors.pl .' ]
[ "$(awk -F '\t' '$1 == "minix-amd-linux" && $2 == "probe" {n++} END {print n+0}' "$remote_root/transport")" -eq 1 ]
# The connection drops while the check hangs over there: the suite still gets the worktree, and runs.
remote_reset
switch_unasked=$(SWEEP_TEST_REMOTE_CASE=switch-lost SWEEP_TEST_SWITCH_CHECK=hang SWEEP_TEST_SWITCH_CAP=30 \
  remote_sweep --force --only rog-nv:cuda)
grep -q '^  rog-nv: switch check: could not run (exit 255), units run unchecked -- ' <<<"$switch_unasked"
grep -q '^  rog-nv/cuda: pass ' <<<"$switch_unasked"
drop_switch_check
# The reading's own bridge refusal is not the unit's: read before the window opens, it leaves the
# count at zero and buys an ordinary red no serial rerun.
remote_reset
: >"$remote_root/elite-nv-wsl/journal-template"
: >"$remote_root/elite-nv-wsl/refuse-nvidia-smi"
elite_unit=$(SWEEP_TEST_ELITE_STATUS=up SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$remote_failure" \
  remote_sweep --only elite:cuda --target test/operations)
grep -qx '  elite/cuda: device memory at start: 3962 MiB free of 4096 MiB' <<<"$elite_unit"
grep -q 'vmbus_sendpacket failed' "$remote_root/elite-nv-wsl/journal-nvidia-smi"
absent 'serial rerun' <<<"$elite_unit"
[ "$(awk -F '\t' '$1 == "unit" {print $4 ":" $9 ":" $10}' \
  "$(sed -n 's/^run:  *//p' <<<"$elite_unit")")" = 'fail:0:dxg' ]

# The WMMA probe's verdict is the box's, never the unit's (gh-ocannl-1658): through the same remote
# path, in the unit's own worktree, a stand-in at the swept ref prints the real script's verdict
# line, which is said on the unit's summary -- a broken same-sign rule as a WARNING -- while the
# unit's row stays its suite's outcome either way; a CPU unit on the same box asks for no probe.
mkdir -p "$main/tools"
cat >"$main/tools/hip-wmma-probe.sh" <<'EOF_WMMA'
#!/bin/sh
echo "probe ran in $PWD"
case ${SWEEP_TEST_WMMA_RC:-0} in
  0) echo 'hip-wmma-probe: verdict: holds (gfx-fixture)' ;;
  1) echo 'hip-wmma-probe: verdict: SAME-SIGN RULE BROKE at -O3 (gfx-fixture)' ;;
esac
exit "${SWEEP_TEST_WMMA_RC:-0}"
EOF_WMMA
git -C "$main" add tools/hip-wmma-probe.sh
git -C "$main" commit -qm 'stand-in wmma probe'
git -C "$main" push -q origin master
remote_reset
wmma_holds=$(remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$wmma_holds")
[ "$(remote_row "$local_record" | cut -d: -f1)" = incremental-pass ]
grep -q "^  minix/hip: wmma probe: holds (gfx-fixture) -- $state/logs/[^ ]*-minix-hip-wmma-probe.log\$" \
  <<<"$wmma_holds"
wmma_log=$(sed -n 's/^  minix\/hip: wmma probe: holds (gfx-fixture) -- //p' <<<"$wmma_holds")
grep -qx "probe ran in $remote_root/minix-amd-linux/ocannl-staging-worktrees/sweep" "$wmma_log"
wmma_broke=$(SWEEP_TEST_WMMA_RC=1 remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$wmma_broke")
[ "$(remote_row "$local_record" | cut -d: -f1)" = incremental-pass ]
grep -q '^  minix/hip: WARNING -- wmma probe: SAME-SIGN RULE BROKE at -O3 (gfx-fixture): the bitwise HIP tensorized claims rest on that rule ' \
  <<<"$wmma_broke"
wmma_broke=$(SWEEP_TEST_WMMA_RC=5 remote_sweep --only hip --target test/operations)
grep -q '^  minix/hip: wmma probe: could not run (exit 5) -- ' <<<"$wmma_broke"
wmma_cpu=$(remote_sweep --only multidev_cc --target remote-cpu)
grep -q '^  minix/multidev_cc: incremental-pass ' <<<"$wmma_cpu"
absent 'wmma probe' <<<"$wmma_cpu"
git -C "$main" rm -q tools/hip-wmma-probe.sh
git -C "$main" commit -qm 'drop the stand-in wmma probe'
git -C "$main" push -q origin master

# The other diagnostic legs (gh-ocannl-1705), each a stand-in at the swept ref printing its real
# script's verdict line, started under opam in the unit's worktree with the row's arguments: on a
# CUDA unit the vendor-ident check, the tf32 parity and -- after a green suite only -- the native-PTX
# rerun; on a HIP unit the vendor-ident check beside the WMMA probe; on a CPU unit none. Each says
# its verdict on the unit's summary, a WARNING where its condition holds (its own negative
# control: quiet with status 0, firing with 1), and never moves the unit's row.
mkdir -p "$main/tools"
for leg in vendor-idents-check:vendor-idents cuda-tf32-parity:cuda-tf32-parity \
  cuda-native-ptx-rerun:cuda-native-ptx; do
  cat >"$main/tools/${leg%%:*}.sh" <<EOF_LEG
#!/bin/sh
echo "leg ran in \$PWD with: \$*"
# A hung test under the leg's dune, as the fake opam's hang_test starts one: perl renamed dune,
# its child leading its own group, so the per-test cap's watcher takes it as a test.
if [ ${leg%%:*} = cuda-native-ptx-rerun ] && [ -n "\${SWEEP_TEST_DIAG_HANG:-}" ]; then
  exec perl -e '\$0 = "dune"; my (\$pidf, \$secs) = @ARGV;
    my \$c = fork(); die "fork: \$!" unless defined \$c;
    if (!\$c) { setpgrp(0, 0); open my \$f, ">", "\$pidf.tmp" or die; print \$f "\$\$\\n"; close \$f;
               rename "\$pidf.tmp", \$pidf; exec "sleep", \$secs; exit 127 }
    \$SIG{TERM} = sub { kill "KILL", -\$c; exit 143 };
    waitpid(\$c, 0); exit 0' "\$SWEEP_TEST_DIAG_HANG_PID" "\$SWEEP_TEST_DIAG_HANG"
fi
case \${SWEEP_TEST_DIAG_RC:-0} in
  0) echo '${leg#*:}: verdict: holds (fixture)' ;;
  1) echo '${leg#*:}: verdict: BROKE (fixture)' ;;
esac
exit "\${SWEEP_TEST_DIAG_RC:-0}"
EOF_LEG
done
git -C "$main" add tools
git -C "$main" commit -qm 'stand-in diagnostic legs'
git -C "$main" push -q origin master
remote_reset
rog_wt=$remote_root/rog-nv-linux/ocannl-staging-worktrees/sweep
: >"$fleet_calls"
diag_holds=$(remote_sweep --only rog-nv:cuda --target test/operations)
# rog's tokens bind: the suite and the two legs that hold the device each take one, the
# vendor-ident check -- nvrtc compiles, no device work -- takes none.
[ "$(grep -c '^execution slot --gpu --wait 1800 -- sh -c ' "$fleet_calls")" -eq 3 ]
local_record=$(sed -n 's/^run:  *//p' <<<"$diag_holds")
[ "$(awk -F '\t' '$1 == "unit" && $3 == "cuda" {print $4}' "$local_record")" = incremental-pass ]
for line in 'vendor idents: holds (fixture)' 'tf32 parity: holds (fixture)' \
  'native ptx: holds (fixture)'; do
  grep -q "^  rog-nv/cuda: $line -- $state/logs/[^ ]*-rog-nv-cuda-[a-z0-9-]*\.log\$" <<<"$diag_holds"
done
absent 'WARNING' <<<"$diag_holds"
diag_log() { sed -n "s/^  rog-nv\/cuda: $1: .* -- //p" <<<"$2"; }
grep -qx "leg ran in $rog_wt with: cuda" "$(diag_log 'vendor idents' "$diag_holds")"
grep -qx "leg ran in $rog_wt with: --fixture-dir $remote_root/rog-nv-linux/ocannl-staging/benchmarks/fixtures" \
  "$(diag_log 'tf32 parity' "$diag_holds")"
grep -qx "leg ran in $rog_wt with: -j $(box_jobs_sweep_jobs rog-nv cuda rog-nv-linux) @test/operations/runtest" \
  "$(diag_log 'native ptx' "$diag_holds")"
grep -q '	exec -- bash tools/cuda-native-ptx-rerun.sh -j ' "$remote_root/commands"
diag_fires=$(SWEEP_TEST_DIAG_RC=1 remote_sweep --only rog-nv:cuda --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$diag_fires")
[ "$(awk -F '\t' '$1 == "unit" && $3 == "cuda" {print $4}' "$local_record")" = incremental-pass ]
grep -q '^  rog-nv/cuda: WARNING -- vendor idents: BROKE (fixture): a routine named like ' <<<"$diag_fires"
grep -q '^  rog-nv/cuda: WARNING -- tf32 parity: BROKE (fixture): a tensorized conv seed ' <<<"$diag_fires"
grep -q '^  rog-nv/cuda: WARNING -- native ptx: BROKE (fixture): green at the floor PTX target ' \
  <<<"$diag_fires"
diag_odd=$(SWEEP_TEST_DIAG_RC=5 remote_sweep --only rog-nv:cuda --target test/operations)
[ "$(grep -c '^  rog-nv/cuda: [a-z0-9 ]*: could not run (exit 5) -- ' <<<"$diag_odd")" -eq 3 ]
# A red suite compares nothing at the native target: the rerun is not asked, the others are.
: >"$remote_root/commands"
diag_red=$(SWEEP_TEST_OPAM_RC=1 remote_sweep --only rog-nv:cuda --target test/operations)
grep -q '^  rog-nv/cuda: fail ' <<<"$diag_red"
grep -q '^  rog-nv/cuda: vendor idents: holds (fixture) -- ' <<<"$diag_red"
grep -q '^  rog-nv/cuda: tf32 parity: holds (fixture) -- ' <<<"$diag_red"
absent 'native ptx' <<<"$diag_red"
absent 'cuda-native-ptx-rerun' "$remote_root/commands"
diag_hip=$(remote_sweep --only hip --target test/operations)
grep -q '^  minix/hip: vendor idents: holds (fixture) -- ' <<<"$diag_hip"
grep -qx "leg ran in $remote_root/minix-amd-linux/ocannl-staging-worktrees/sweep with: hip" \
  "$(sed -n 's/^  minix\/hip: vendor idents: .* -- //p' <<<"$diag_hip")"
absent 'tf32 parity\|native ptx' <<<"$diag_hip"
diag_cpu=$(remote_sweep --only multidev_cc --target remote-cpu)
grep -q '^  minix/multidev_cc: incremental-pass ' <<<"$diag_cpu"
absent 'vendor idents\|tf32 parity\|native ptx\|wmma probe' <<<"$diag_cpu"
# A --slow sweep's native rerun takes `@slow` as the unit did, and with it only the leg's cap.
diag_slow=$(remote_sweep --only rog-nv:cuda --slow --target test/operations)
grep -qx "leg ran in $rog_wt with: -j $(box_jobs_sweep_jobs rog-nv cuda rog-nv-linux) @test/operations/runtest @slow" \
  "$(diag_log 'native ptx' "$diag_slow")"
# A test the native rerun hangs on ends the leg at the per-test cap, named, as the unit's own would
# (the watcher is the unit's, test_cap_start_cmd); the leg's timeout never moves the unit's row.
case $(perl -e '$0 = "dune"; print qx{ps -o comm= -p $$}' 2>/dev/null) in
  *dune*)
    diag_hang_pid=$tmp/diag-hung-test.pid
    rm -f "$diag_hang_pid"
    diag_hang=$(SWEEP_TEST_DIAG_HANG=60 SWEEP_TEST_DIAG_HANG_PID=$diag_hang_pid SWEEP_TEST_TEST_CAP=2 \
      remote_sweep --only rog-nv:cuda --target test/operations)
    local_record=$(sed -n 's/^run:  *//p' <<<"$diag_hang")
    [ "$(awk -F '\t' '$1 == "unit" && $3 == "cuda" {print $4}' "$local_record")" = incremental-pass ]
    grep -q "^  rog-nv/cuda: native ptx: timeout (exit 142), hung test past the per-test cap: pid $(cat "$diag_hang_pid") has run [0-9]*s, past the 2s cap: sleep 60" \
      <<<"$diag_hang"
    if hung_test_survives "$diag_hang_pid" remote; then exit 1; fi
    ;;
esac
git -C "$main" rm -q tools/vendor-idents-check.sh tools/cuda-tf32-parity.sh \
  tools/cuda-native-ptx-rerun.sh
git -C "$main" commit -qm 'drop the stand-in diagnostic legs'
git -C "$main" push -q origin master

# Quiet kernel and no runtime name: test failure buys no serial call. A CPU
# remote unit has no window and uses the default width.
remote_reset
: >"$remote_root/minix-amd-linux/journal-template"
local_control=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$remote_failure" \
  remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_control")
[ "$(remote_row "$local_record")" = fail:0:native ]
absent 'serial rerun:' <<<"$local_control"
absent ' -j 1 ' "$remote_root/commands"
local_remote=$(remote_sweep --only multidev_cc --target remote-cpu)
grep -q '^  minix/multidev_cc: incremental-pass ' <<<"$local_remote"
grep -q 'exec -- dune runtest remote-cpu$' "$remote_root/commands"
local_record=$(sed -n 's/^run:  *//p' <<<"$local_remote")
[ "$(remote_row "$local_record")" = incremental-pass:-:- ]

# Name, status-qualified name and runtime-assertion decisions take the same
# remote command path even when the collected window is clean. A launch status
# that describes a test defect stays red without buying the rerun.
for trigger in name status assertion logic-status; do
  case $trigger in
    name) diagnostic='Fatal error: exception hip_init: HIP_ERROR_UNKNOWN' ;;
    status) diagnostic='Fatal error: exception cu_launch_kernel:
CUDA_ERROR_OUT_OF_MEMORY' ;;
    assertion) diagnostic="unit.exe: runtime.cpp:2003: rocr::AMD::GpuAgent::ReleaseQueueMainScratch(): Assertion scratch.main_queue_base failed." ;;
    logic-status) diagnostic='Fatal error: exception cu_launch_kernel: CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES' ;;
  esac
  local_control=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$remote_failure
$diagnostic" remote_sweep --only hip --target test/operations)
  if [ "$trigger" = logic-status ]; then
    absent 'serial rerun:' <<<"$local_control"
  else
    grep -q '^  minix/hip: serial rerun: all clean$' <<<"$local_control"
  fi
done
# Successful collection from a different boot reaches the replacement arm of
# environment_red, distinct from recovery after a refused collection.
local_control=$(SWEEP_TEST_REMOTE_CASE=replaced-ok SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_control")
[ "$(remote_row "$local_record")" = fail:vm-replaced:native ]
grep -q '^  minix/hip: serial rerun: all clean$' <<<"$local_control"
# Failure to collect from an unchanged guest certifies nothing; unavailable is
# recorded, and the same unnamed userspace failure gets no environment rerun.
local_control=$(SWEEP_TEST_REMOTE_CASE=unavailable SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_control")
[ "$(remote_row "$local_record")" = fail:unavailable:native ]
absent 'serial rerun:' <<<"$local_control"

# Failed collection, two refused identity connections, then recovered guest:
# one expensive collection, three cheap probes spaced by the real pauses.
remote_reset
local_replaced=$(SWEEP_TEST_REMOTE_CASE=replaced SWEEP_TEST_OPAM_RC=255 \
  SWEEP_TEST_HOSTS=$tmp/hosts-wsl.sh remote_sweep --only rog-nv:cuda --target remote-replaced)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_replaced")
[ "$(awk -F '\t' '$1 == "unit" {print $4 ":" $9 ":" $10}' "$local_record")" = error:vm-replaced:dxg ]
grep -q 'exec -- dune runtest remote-replaced$' "$remote_root/commands"
[ "$(awk -F '\t' '$2 == "window" {n++} END {print n+0}' "$remote_root/transport")" -eq 1 ]
[ "$(awk -F '\t' '$2 == "identity" {n++} END {print n+0}' "$remote_root/transport")" -eq 3 ]
awk -F '\t' '$2 == "identity" {if (n++ && $3 - last < 10) exit 1; last=$3} END {if (n != 3) exit 1}' "$remote_root/transport"
grep -q 'the guest was REPLACED mid-unit' <<<"$local_replaced"

# Real held remote worktree lock refuses prep before opam; release permits reuse.
remote_reset
mkdir -p "$remote_root/minix-amd-linux/ocannl-staging-worktrees"
exec 8>"$remote_root/minix-amd-linux/ocannl-staging-worktrees/sweep-multidev_cc.lock"
perl -e 'use Fcntl ":flock"; exit(flock(STDIN, LOCK_EX | LOCK_NB) ? 0 : 1)' <&8
local_busy=$(remote_sweep --only multidev_cc --target remote-busy)
exec 8>&-
grep -q '^  minix/multidev_cc: error (cannot pin ' <<<"$local_busy"
[ ! -e "$remote_root/commands" ]
local_remote=$(remote_sweep --only multidev_cc --target remote-busy)
grep -q '^  minix/multidev_cc: incremental-pass ' <<<"$local_remote"
# Broken Git remote fails prep through its real fetch, still collects evidence.
git -C "$remote_root/minix-amd-linux/ocannl-staging" remote set-url origin "$tmp/absent-origin"
local_prep_error=$(remote_sweep --only hip --target remote-prep-error)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_prep_error")
[ "$(remote_row "$local_record")" = error:1:native ]
grep -q '^  minix/hip: error (cannot pin ' <<<"$local_prep_error"

# The per-test cap (gh-ocannl-1211) on the far side: test_cmd's watcher signals the `sh -c` running
# its text's parent ("$PPID"), which is the unit's supervisor only while remote_capped starts that
# `sh -c` as the supervisor's direct child; the supervisor's 142 must then cross the ssh hop to read
# as `timeout`, and the watcher's record line reach the unit's log. The local metal leg in
# sweep_harness.sh pins the same for capped_bg. Skipped where a `$0`-renamed process does not read
# back as `dune` in ps, as that leg is.
remote_hang_probe=$(perl -e '$0 = "dune"; print qx{ps -o comm= -p $$}' 2>/dev/null)
case $remote_hang_probe in
  *dune*)
    remote_reset
    : >"$remote_root/minix-amd-linux/journal-template"
    remote_hang_pid=$tmp/remote-hung-test.pid
    rm -f "$remote_hang_pid"
    local_remote=$(SWEEP_TEST_OPAM_HANG=60 SWEEP_TEST_OPAM_HANG_PID=$remote_hang_pid \
      SWEEP_TEST_TEST_CAP=2 remote_sweep --only hip)
    grep -q '^  minix/hip: timeout ' <<<"$local_remote"
    grep -q "^  minix/hip: hung test, past the per-test cap: pid $(cat "$remote_hang_pid") has run [0-9]*s, past the 2s cap: sleep 60" \
      <<<"$local_remote"
    if hung_test_survives "$remote_hang_pid" remote; then exit 1; fi
    ;;
  *) printf 'sweep harness: remote per-test cap leg skipped: ps does not read a renamed process as dune here\n' >&2 ;;
esac

# The device probe on the far side (gh-ocannl-1252): test_cmd's probe runs where the worktree is,
# from its test/config, before any test leg, and its 69 crosses the ssh hop to read as `error`
# named DEVICE UNHEALTHY, the suite never started there.
remote_reset
: >"$remote_root/minix-amd-linux/journal-template"
: >"$tmp/probe.calls"
local_remote=$(SWEEP_TEST_DEVICE_PROBE=$fake_bin/fake-device-probe SWEEP_TEST_DEVICE_PROBE_CAP=1 \
  SWEEP_TEST_PROBE_HANG_AT=1 remote_sweep --only hip)
grep -q '^  minix/hip: error ' <<<"$local_remote"
grep -q '^  minix/hip: DEVICE UNHEALTHY, dune not started: a fresh device query for hip did not answer within 1s$' \
  <<<"$local_remote"
grep -qx "$remote_root/minix-amd-linux/ocannl-staging-worktrees/sweep/test/config --ocannl_backend=hip" "$tmp/probe.calls"
absent '@runtest' "$remote_root/commands"

# The fleet's GPU tokens (gh-ocannl-1177). rog-nv-linux's fake fleet-worker.sh answers four slots
# and two tokens, so its cuda unit takes one around every GPU leg -- a REAL flock on the box's slot
# file, which the remote opam above sees held while each dune runs -- while minix's four and four
# bind nothing and its hip unit takes none. Each unit also records the box's token holders at its
# start and after its suite, as the box's `fleet-worker.sh execution slot --holders` lists them
# (gh-ocannl-1417): the fake one tests the slot files' real flocks and names the holder each fixture
# batch records beside its slot file; sweep_components.sh holds the reader to the fleet's format.
# A holder lives as long as this harness, not for a fixed time: how long the units before its kill
# take is the runner's, and a holder that ended first freed its slot under a later case
# (gh-ocannl-3224). So a failed or killed run leaves none behind. The hour bounds what that misses:
# a harness killed before its holder has read its parent, and a host that does not reparent.
token_holder() { # slot-file -- a batch holding that slot until killed; its pid in token_holder_pid
  perl -e 'use Fcntl ":flock"; open(my $h, ">>", $ARGV[0]) or die; flock($h, LOCK_EX) or die;
    open(my $p, ">", "$ARGV[0].holder") or die; print $p "$$\n"; close $p;
    my ($parent, $end) = (getppid, time + 3600);
    open(my $r, ">", "$ARGV[0].ready") or die; close $r;
    sleep 1 while getppid == $parent && time < $end' "$1" &
  token_holder_pid=$!
  local waited=0
  until [ -e "$1.ready" ]; do
    [ "$waited" -lt "$wait_ticks" ] || break
    sleep 0.05
    waited=$((waited + 1))
  done
  rm -f "$1.ready"
}
remote_reset
rog_slots=$remote_root/rog-nv-linux/.local/state/fleet-execution-slots/rog-nv-linux
mkdir -p "$rog_slots"
token_holder "$rog_slots/slot.1"
holder_one=$token_holder_pid
: >"$fleet_calls"
# One worker batch holds the first token: the unit takes the second around its suite, its serial
# rerun (the native window's refusal makes it environment-red) and its completion pass, and its
# summary, record and fingerprint attribute the contention to that batch.
local_tokens=$(SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only rog-nv:cuda --force)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_tokens")
local_log=$(awk -F '\t' '$1 == "unit" && $3 == "cuda" {print $6}' "$local_record")
grep -q '^  rog-nv/cuda: fail ' <<<"$local_tokens"
grep -q '^  rog-nv/cuda: serial rerun: all clean$' <<<"$local_tokens"
grep -q '^  rog-nv/cuda: serial rerun: suite completed$' <<<"$local_tokens"
grep -q "^  rog-nv/cuda: gpu tokens: 1 of 2 held by other batches at opened on rog-nv-linux -- slot 1 pid $holder_one " \
  <<<"$local_tokens"
grep -q "^  rog-nv/cuda: gpu tokens: 1 of 2 held by other batches at closed on rog-nv-linux -- slot 1 pid $holder_one " \
  <<<"$local_tokens"
[ "$(head -1 "$local_record")" = "$(printf 'schema\t6')" ]
[ "$(awk -F '\t' '$1 == "unit" {print $12}' "$local_record")" = 'opened=1/2,closed=1/2' ]
grep -qx 'gpu tokens: other batches held the GPU' "${local_log%.log}.fingerprint"
[ "$(grep -c '^execution slot --gpu --wait 1800 -- sh -c ' "$fleet_calls")" -eq 3 ]
[ "$(grep -cx 'sweep: gpu token: EXECUTION SLOT rog-nv-linux: slot 2 of 4, GPU token 2 of 2 held' "$local_log")" -eq 3 ]
# ...and nothing of the command it held it for, whose text carries the rerun's own verdict echoes.
absent '^sweep: gpu token: .*serial rerun' "$local_log"
# Each GPU leg's dune ran with the unit's token held beside the worker's; the RTC context, which
# runs no GPU test, took none.
awk -F '\t' -v holds='1 2' '
  $1 ~ / --force @runtest @train @bin\/twin-tile-dry$/ ||
  $1 ~ / -j 1 @test\/runtest-state-probe$/ ||
  $1 ~ / -j 1 @runtest @train @bin\/twin-tile-dry$/ {
    if ($2 != holds) exit 1; legs++ }
  $1 ~ /test_cuda_compile_options/ { if ($2 != "1") exit 1; rtc++ }
  END { if (legs != 3 || rtc != 1) exit 1 }' "$remote_root/token-states"
# ...and released it: the slot is free again once the unit is done.
perl -e 'use Fcntl ":flock"; open(my $h, ">>", $ARGV[0]) or exit 1; exit(flock($h, LOCK_EX | LOCK_NB) ? 0 : 1)' \
  "$rog_slots/slot.2"
# The sidecar is the fleet's co-tenant vocabulary: box, event, at; pid, user, command per holder.
perl -MJSON::PP -e 'my $pid = shift; while (my $l = <>) { my $r = JSON::PP->new->decode($l);
    next unless $r->{event} eq "opened"; my ($h) = @{ $r->{token_holders} };
    exit !($r->{box} eq "rog-nv-linux" && $r->{at} =~ /\+00:00$/ && $h->{pid} == $pid
      && $h->{kind} eq "gpu" && $h->{gpu} && $h->{slot} == 1 && length $h->{command}) } exit 1' \
  "$holder_one" "${local_log%.log}.gpu-tokens"

# A widely red GPU unit gets its serial rerun (gh-ocannl-3176): 30 failing stanzas make a script past
# Linux's 128 KiB for one argument, and every stanza of it runs, inside the token's wrapper too.
wide_red=
wide_aliases=
for n in $(seq 101 130); do
  wide_red="${wide_red}File \"test/dune\", lines $n-$((n + 3)), characters 0-0:
1 | (rule
2 | (alias runtest-wide-$n)
unit.exe: segmentation fault
"
  wide_aliases="$wide_aliases @test/runtest-wide-$n"
done
: >"$remote_root/commands"
local_tokens=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$wide_red" \
  remote_sweep --only rog-nv:cuda --target wide-red)
grep -q '^  rog-nv/cuda: environment-red, 30 stanzas and 0 directory fallbacks rerun at -j 1 ' \
  <<<"$local_tokens"
grep -q '^  rog-nv/cuda: serial rerun: all clean$' <<<"$local_tokens"
absent 'did not start' <<<"$local_tokens"
[ "$(sed -n 's/^.*	exec -- dune build -j 1 //p' "$remote_root/commands" | tr '\n' ' ')" = \
  "${wide_aliases# } " ]
[ "$(sort -n "$remote_root/script-sizes" | tail -1)" -gt 131072 ]

# A rerun that could not start says so, and does not read as one that failed: here only the beginning
# of the script arrives, and the far side runs no part of it. The suite's own
# output has a clean rerun's lines for the same stanzas, as this harness prints them.
suite_lines=
for n in $(seq 101 130); do
  suite_lines="$suite_lines=== serial rerun @test/runtest-wide-$n: exit 0 ===
"
done
: >"$remote_root/commands"
local_tokens=$(SWEEP_TEST_REMOTE_CASE=script-cut SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$suite_lines$wide_red" remote_sweep --only rog-nv:cuda --target wide-red)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_tokens")
local_log=$(awk -F '\t' '$1 == "unit" && $3 == "cuda" {print $6}' "$local_record")
grep -q '^  rog-nv/cuda: environment-red, 30 stanzas and 0 directory fallbacks NOT rerun at -j 1 ' \
  <<<"$local_tokens"
grep -qx '  rog-nv/cuda: serial rerun: did not start (exit 126), no stanza ran' <<<"$local_tokens"
absent 'serial rerun: still red' <<<"$local_tokens"
absent 'serial rerun: all clean' <<<"$local_tokens"
grep -qx 'serial rerun: did not start (exit 126), no stanza ran' "${local_log%.log}.fingerprint"
grep -qx 'sweep: the script of this leg did not arrive whole, so none of it ran' "$local_log"
absent 'dune build -j 1 ' "$remote_root/commands"
# Nor does one that got as far as its first stanza and could not start dune there.
for unstarted in no-cap-dir:126 no-dune:127; do
  local_tokens=$(SWEEP_TEST_REMOTE_CASE=${unstarted%:*} SWEEP_TEST_OPAM_RC=1 \
    SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only rog-nv:cuda --target "$unstarted")
  grep -q ' 1 stanzas and 0 directory fallbacks NOT rerun at -j 1 ' <<<"$local_tokens"
  grep -qx "  rog-nv/cuda: serial rerun: did not start (exit ${unstarted#*:}), no stanza ran" \
    <<<"$local_tokens"
  grep -qx "  rog-nv/cuda: serial rerun: unjudged (exit ${unstarted#*:}): @test/runtest-state-probe" \
    <<<"$local_tokens"
  absent 'serial rerun: still red' <<<"$local_tokens"
done
# Nor does a completion pass that could not start dune read as a red suite (gh-ocannl-3205), and the
# unit stays out of the skip evidence, as after a red one.
for unstarted in 126 127; do
  local_tokens=$(SWEEP_TEST_REMOTE_CASE=no-dune-completion-$unstarted SWEEP_TEST_OPAM_RC=1 \
    SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only rog-nv:cuda --force)
  grep -qx '  rog-nv/cuda: serial rerun: all clean' <<<"$local_tokens"
  grep -qx "  rog-nv/cuda: serial rerun: suite completion did not start (exit $unstarted), no stanza ran" \
    <<<"$local_tokens"
  absent 'suite completion red' <<<"$local_tokens"
  local_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$local_tokens" | tail -1)
  grep -qx 'completed backends: <none>' "$local_report"
done
# A completion pass whose leg did not arrive has no verdict, though the suite and the rerun before it
# each printed a completed pass's lines, as this harness does (gh-ocannl-3221).
completion_lines='=== suite completion ===
=== suite completion: exit 0 ==='
: >"$remote_root/commands"
local_tokens=$(SWEEP_TEST_REMOTE_CASE=script-cut-completion SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$completion_lines
$remote_failure" SWEEP_TEST_OPAM_OUT_RETRY="$completion_lines" \
  remote_sweep --only rog-nv:cuda --force)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_tokens")
local_log=$(awk -F '\t' '$1 == "unit" && $3 == "cuda" {print $6}' "$local_record")
awk '$0 == "=== suite completion: exit 0 ===" {n++} /^=== serial rerun: 1 stanzas / {suite=n}
  END {exit !(suite && n > suite)}' "$local_log"
grep -qx 'sweep: the script of this leg did not arrive whole, so none of it ran' "$local_log"
absent 'dune build -j 1 @runtest ' "$remote_root/commands"
grep -qx '  rog-nv/cuda: serial rerun: all clean' <<<"$local_tokens"
absent 'serial rerun: suite completed' <<<"$local_tokens"
grep -qx '  rog-nv/cuda: serial rerun: suite completion unjudged' <<<"$local_tokens"
local_report=$(sed -n 's/^skip coverage: .* -- //p' <<<"$local_tokens" | tail -1)
grep -qx 'completed backends: <none>' "$local_report"

# Both tokens held past the unit's wait: a `skip` naming the holders, and no suite started.
token_holder "$rog_slots/slot.2"
holder_two=$token_holder_pid
: >"$remote_root/commands"
local_tokens=$(SWEEP_TEST_TOKEN_WAIT=1 \
  remote_sweep --only rog-nv:cuda --target token-busy)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_tokens")
grep -q '^  rog-nv/cuda: skip (no GPU token on rog-nv-linux: no GPU token came free within 1s; [0-9]*s)$' \
  <<<"$local_tokens"
grep -q "^  rog-nv/cuda: gpu tokens: 2 of 2 held by other batches at refused on rog-nv-linux -- slot 1 pid $holder_one .*; slot 2 pid $holder_two " \
  <<<"$local_tokens"
[ "$(awk -F '\t' '$1 == "unit" {print $4 ":" $12}' "$local_record")" = 'skip:opened=2/2,refused=2/2' ]
absent 'token-busy' "$remote_root/commands"
kill "$holder_one" "$holder_two" 2>/dev/null || true
wait "$holder_one" "$holder_two" 2>/dev/null || true

# A take the fleet's machinery cannot answer (an anchor whose registry did not) fails OPEN, as the
# sweep's registry read does: the leg runs without a token, and the summary says so.
local_tokens=$(SWEEP_TEST_SLOT_UNREACHABLE=1 \
  remote_sweep --only rog-nv:cuda --target token-unreachable)
grep -q '^  rog-nv/cuda: incremental-pass ' <<<"$local_tokens"
grep -qF '  rog-nv/cuda: gpu token: WARNING: not taken (execution slot exited 4), so this leg runs WITHOUT one' \
  <<<"$local_tokens"
grep -q 'token-unreachable$' "$remote_root/commands"

# Where the tokens do not bind (minix: four and four), the unit records its readings and takes none.
: >"$fleet_calls"
local_tokens=$(remote_sweep --only hip --target token-free)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_tokens")
[ "$(awk -F '\t' '$1 == "unit" && $2 == "minix" {print $12}' "$local_record")" = 'opened=0/4,closed=0/4' ]
absent -- '--gpu' "$fleet_calls"
absent 'gpu tokens:' <<<"$local_tokens"

# A system sleep inside a native unit's window (gh-ocannl-1039): the boot id survives it, the
# power-management core's lines in the window do not. A red unit is environment-red for it and gets
# its serial rerun; a unit the sleep ended unjudged is said to be about the box.
remote_reset
printf '%s\t%s\n' 1 'kernel: PM: suspend entry (s2idle)' 1 'kernel: PM: suspend exit' \
  1 'kernel: amdgpu 0000:c5:00.0: ring sdma0 uses VM inv eng 12 on hub 0' \
  >"$remote_root/minix-amd-linux/journal-template"
local_control=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$remote_failure" \
  remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_control")
[ "$(remote_row "$local_record")" = fail:suspended:native ]
grep -q '^  minix/hip: serial rerun: all clean$' <<<"$local_control"
git -C "$remote_root/minix-amd-linux/ocannl-staging" remote set-url origin "$tmp/absent-origin"
local_control=$(remote_sweep --only hip --target remote-slept)
grep -q '^  minix/hip: error (cannot pin ' <<<"$local_control"
grep -q '^  minix/hip: the box SUSPENDED mid-unit' <<<"$local_control"
# ...but the dGPU's own runtime resume, which re-prints the same ring table all day, is no sleep.
remote_reset
printf '%s\t%s\n' 1 'kernel: amdgpu 0000:c5:00.0: ring sdma0 uses VM inv eng 12 on hub 0' \
  >"$remote_root/minix-amd-linux/journal-template"
local_control=$(SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$remote_failure" \
  remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_control")
[ "$(remote_row "$local_record")" = fail:0:native ]
absent 'serial rerun' <<<"$local_control"

# A box that gave no start clock has no window to bound, but its boot id still says it went down
# (gh-ocannl-1039): the replacement outranks `unavailable`, and the unit gets its serial rerun.
remote_reset
local_control=$(SWEEP_TEST_REMOTE_CASE=clockless SWEEP_TEST_OPAM_RC=1 \
  SWEEP_TEST_OPAM_OUT="$remote_failure" remote_sweep --only hip --target test/operations)
local_record=$(sed -n 's/^run:  *//p' <<<"$local_control")
[ "$(remote_row "$local_record")" = fail:vm-replaced:native ]
grep -q '^  minix/hip: serial rerun: all clean$' <<<"$local_control"
grep -q '^  minix/hip: box evidence: .*; kernel lines: not available$' <<<"$local_control"
local_log=$(awk -F '\t' '$1 == "unit" && $2 == "minix" {print $6}' "$local_record")
grep -qx 'collection failed: no clock reading from minix-amd-linux' "$(window_sidecar "$local_log")"

# A red hip unit's rtc-context block carries the tile matrix capability its own device probe read
# back (gh-ocannl-1039): advertised or absent as the backend prints it, and `not available` with the
# probe off, though the last unit's answer still lies beside the reused worktree.
remote_reset
: >"$remote_root/minix-amd-linux/journal-template"
printf '#!/bin/sh\ncat "%s"\n' "$tmp/mma-answer" >"$fake_bin/fake-mma-probe"
chmod +x "$fake_bin/fake-mma-probe"
tile_line() { # device-probe -- the unit's `tile matrix units:` line
  local out log
  out=$(SWEEP_TEST_DEVICE_PROBE=$1 SWEEP_TEST_OPAM_RC=1 SWEEP_TEST_OPAM_OUT="$remote_failure" \
    remote_sweep --only hip --target test/operations)
  log=$(awk -F '\t' '$1 == "unit" && $2 == "minix" {print $6}' "$(sed -n 's/^run:  *//p' <<<"$out")")
  grep '^tile matrix units: ' "$log"
}
printf 'limits.mma = ()\n' >"$tmp/mma-answer"
[ "$(tile_line "$fake_bin/fake-mma-probe")" = 'tile matrix units: limits.mma = ()' ]
printf 'limits.mma.mma_simd_width = 32\nlimits.mma.mma_tile = 16 16 16\n' >"$tmp/mma-answer"
[ "$(tile_line "$fake_bin/fake-mma-probe")" = 'tile matrix units: limits.mma.mma_tile = 16 16 16' ]
grep -q mma_tile \
  "$remote_root/minix-amd-linux/ocannl-staging-worktrees/sweep.device-probe/device-probe-hip.out"
[ "$(tile_line none)" = 'tile matrix units: not available' ]

# The former SSH fake and broken shipping commands must lose these oracles.
# Children isolate the remote cases and never recurse into the controls.
if [ "$remote_controls" = 1 ]; then
  # The children run under this very bash, by path: on Windows a bare `bash` from Python resolves
  # to System32's WSL launcher, not Git Bash.
  this_bash=$BASH
  if command -v cygpath >/dev/null 2>&1; then this_bash=$(cygpath -w "$BASH"); fi
  remote_hang_legs=0
  case $remote_hang_probe in *dune*) remote_hang_legs=1 ;; esac
  python3 - "$this_bash" "$remote_hang_legs" "$0" "$sweep" "$aggregate" "$verdict_probe" "$tmp/remote-controls" <<'PY_CONTROLS'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
this_bash = sys.argv[1]
remote_hang_legs = sys.argv[2] == '1'
harness, sweep, aggregate, verdict, scratch = map(lambda p: Path(p).resolve(), sys.argv[3:])
controls = [
    ('old-ssh', 'sweep_harness_fixture.sh', 'local) exec "$SWEEP_TEST_REMOTE_DRIVER" "$@" ;;', 'local) exit 1 ;;', 'remote_row'),
    ('no-evidence', 'sweep', '  window_red "$1" && return 0', '  : # lost evidence arm', 'serial rerun: all clean'),
    ('no-lock', 'sweep', '''  printf 'mkdir -p "$(dirname "%s")" && exec 9>"%s.lock" && flock -n 9 || exit 126; ' "$1" "$1"''', "  printf ':; '", 'remote_row'),
    ('no-retry', 'sweep', '    [ -n "$GUEST_ID" ] && return 0', '    return 0 # lost identity retry', 'error:vm-replaced:dxg'),
    ('no-credential-scrub', 'sweep', '''  printf 'opam exec -- sh -c %s sweep-dune dune' \\''', "  printf 'opam exec -- dune'; : \\", 'credentials reached dune'),
    # A suite leg that skips its GPU token (gh-ocannl-1177): the rerun's legs still take one, so
    # only the count of held legs can tell (the diagnostic legs' count, gh-ocannl-1705, is the
    # first to).
    # The native-PTX rerun after a red floor suite (gh-ocannl-1705), and diagnostic legs that hold
    # the device without a token.
    ('native-on-red', 'sweep', '      ran:pass | ran:incremental-pass | ran:fail | green:pass | green:incremental-pass) ;;', '      ran:* | green:*) ;;', 'unexpected match for native ptx'),
    ('diag-leg-without-token', 'sweep', '    if [ -n "$TOKEN_TAKE" ] && [ "$gpu" = gpu ]; then', '    if [ -n "$TOKEN_TAKE" ] && [ "$leg" = serial-rerun ]; then', 'execution slot --gpu --wait 1800'),
    ('suite-without-token', 'sweep', '''    [ -z "$TOKEN_TAKE" ] || remote=$(gpu_token_take_cmd "$TOKEN_FW" "$TOKEN_WAIT" "$wt.gpu-token" "$remote")''', '    :', 'execution slot --gpu --wait 1800'),
]
# A shell between the far-side supervisor and test_cmd's `sh -c`: its watcher's "$PPID" is then
# that shell, so the hung test outlives the unit. Only the remote per-test cap leg sees it, and
# only where that leg runs.
if remote_hang_legs:
    controls.append(('remote-cap-not-parent', 'sweep-supervisor.sh',
        '''    printf 'perl -e %s -- --hold %s %s sh -c %s' "$(sq "$capped_perl")" "$(sq "$3")" "$1" "$(sq "$2")"''',
        '''    printf 'perl -e %s -- --hold %s %s sh -c %s %s' "$(sq "$capped_perl")" "$(sq "$3")" "$1" "$(sq 'sh -c "$0"; exit $?')" "$(sq "$2")"''',
        'remote hung test outlived'))
# Derive sourced helpers from the sweep rather than carrying a second list.
helpers = re.findall(r'^\. "\$SWEEP_TOOLS/([^"\n]+)"$', sweep.read_text(), re.M)
if not helpers:
    raise RuntimeError('no sweep helpers discovered')
parts = re.findall(r'^\. "\$\(dirname "\$0"\)/([^"\n]+)"$', harness.read_text(), re.M)
if len(parts) < 2:
    raise RuntimeError('no harness parts discovered')
def caught(control):
    name, target, old, new, oracle = control
    dest = scratch / name
    for directory in ['test/operations', 'scripts', 'tools', 'benchmarks', 'bin']:
        (dest / directory).mkdir(parents=True)
    for helper in [sweep.name] + helpers:
        shutil.copy2(sweep.parent / helper, dest / 'tools' / helper)
    shutil.copy2(aggregate, dest / 'tools' / aggregate.name)
    # And every other tool the sweep resolves beside itself (the bypass-rate reader, gh-ocannl-996),
    # plus any sibling helper those tools source via $TOOLS_DIR (e.g. sweep-summary.sh, gh-ocannl-2553).
    for resolved in re.findall(r'^[A-Z_]+=\$SWEEP_TOOLS/([^\s"]+)$', sweep.read_text(), re.M):
        if resolved != aggregate.name:
            shutil.copy2(sweep.parent / resolved, dest / 'tools' / resolved)
        resolved_text = (sweep.parent / resolved).read_text()
        for sub_helper in re.findall(r'^\. "\$TOOLS_DIR/([^"\n]+)"$', resolved_text, re.M):
            sub_dest = dest / 'tools' / sub_helper
            if not sub_dest.exists():
                shutil.copy2(sweep.parent / sub_helper, sub_dest)
        for prog_helper in re.findall(r'dirname[^)]*\)/([A-Za-z0-9_.-]+\.(?:pl|py))', resolved_text):
            prog_dest = dest / 'tools' / prog_helper
            if not prog_dest.exists():
                shutil.copy2(sweep.parent / prog_helper, prog_dest)
    shutil.copy2(sweep.parent.parent / 'benchmarks/check-box.sh', dest / 'benchmarks/check-box.sh')
    shutil.copy2(sweep.parent.parent / 'benchmarks/fixture_digest.py', dest / 'benchmarks/fixture_digest.py')
    shutil.copy2(harness.parent.parent.parent / 'bin/dune', dest / 'bin/dune')
    # The script the fixture's swept ref gets for the switch check, with the modules it loads.
    for script in ['switch-floors.pl', 'pin-depends.pl', 'dune-sexp.pl']:
        shutil.copy2(sweep.parent / script, dest / 'tools' / script)
    for part in [harness.name] + parts:
        shutil.copy2(harness.parent / part, dest / 'test/operations' / part)
    for support in ['harness-support.sh', 'process-group.sh']:
        destination = dest / 'scripts' / support
        # A sourced sweep helper may already have staged this support file,
        # with Dune's read-only mode. Do not overwrite that copy.
        if not destination.exists():
            shutil.copy2(harness.parent.parent.parent / 'scripts' / support, destination)
    # A target is a file the harness sources, the sweep, or one of the helpers it sources, by name.
    file = dest / ('test/operations/' + target if target in parts
                   else 'tools/' + (sweep.name if target == 'sweep' else target))
    text = file.read_text()
    if text.count(old) != 1:
        raise RuntimeError('ambiguous mutation anchor: ' + name)
    file.chmod(file.stat().st_mode | 0o200)
    file.write_text(text.replace(old, new))
    command = [this_bash, (dest / 'test/operations' / harness.name).as_posix(), '--no-controls',
               (dest / 'tools' / sweep.name).as_posix(), aggregate.as_posix(), verdict.as_posix(),
               'fixture', 'fixture', 'fixture']
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (scratch / (name + '.log')).write_text(result.stdout)
    if result.returncode != 1 or oracle not in result.stdout:
        print(result.stdout, file=sys.stderr)
        raise RuntimeError(f'{name}: expected oracle rejection, got {result.returncode}')
    return name
# Each child has a scratch tree and fixture homes of its own, and mostly waits: three at a time.
with ThreadPoolExecutor(max_workers=3) as pool:
    for name in pool.map(caught, controls):
        print(f'local remote negative control {name}: caught', flush=True)
PY_CONTROLS
fi
