#!/usr/bin/env bash
# The sweep's process supervisor and the quoting it is shipped with (gh-ocannl-1380), sourced by
# tools/sweep.sh, tools/machine-verify.sh (gh-ocannl-2540) and their fixtures and live witnesses,
# so they all drive this text rather than a copy of it. Sourcing defines `sq`, `capped_perl`,
# `capped`, `capped_bg`, `remote_capped`, `remote_leg`, `leg_stop_perl` and `remote_leg_stop` and
# runs nothing; it needs no caller-owned variable.
# `capped_bg` replaces the calling shell, so it is valid only backgrounded (see below).
# `$capped_perl` is a perl program, run as
# `perl -e "$capped_perl" -- [--hold <why>] <cap> <command...>`.

# POSIX single-quoting, so a generated command can be handed to `sh -c` on the
# far side without the remote shell re-splitting or re-expanding any of it.
sq() { printf "'%s'" "$(printf %s "$1" | sed "s/'/'\\\\''/g")"; }

# Cap a local command, killing its whole process group when the cap expires.
# `perl -e 'alarm N; exec ...'` is not enough on its own: alarm survives exec, so
# SIGALRM reaches only the immediate child while dune and every compiler it
# spawned keep running -- holding _build locks that the NEXT unit on this machine
# (the local backends share one worktree) would then contend with, turning one timeout
# into a cascade. Exits 142 on expiry, matching the outcome mapping of
# tools/sweep.sh (run_unit).
#
# INT, TERM and HUP are forwarded to that group and REAPED before this exits.
# Putting the child in its own group is what makes forwarding necessary: a signal
# sent to the sweep's group (a terminal Ctrl-C, the scheduler cancelling the
# task) reaches bash and this supervisor but not the child, so without this dune
# would survive while the caller's trap released the lock -- letting the next
# sweep reset the worktree under a still-running build, which is the corruption
# the lock exists to prevent.
#
# The TERM->KILL grace is measured on the GROUP, not on the leader. The leader is
# a `sh -c` that dies on the first TERM, so waiting for IT to exit would end the
# grace in ~0.1s -- and the descendants are the entire reason to escalate: a dune
# worker or a compiler with a TERM handler wants a moment to unlink its
# temporaries and drop its _build lock cleanly. `kill 0, -$pid` counts what is
# still in the group, and the leader is reaped on each pass so its zombie does
# not read as a survivor and hold the grace open for the full interval.
#
# THE SLEEP GUARD (gh-ocannl-1035). With a leading `--hold <why>` the supervisor
# first takes a logind BLOCK inhibitor on sleep:idle, and the child runs only
# once it is held. On a native-Ubuntu box nothing else stops a suspend from
# taking the box mid-unit -- another session's `wake-lab.sh sleep`, or the
# laptop's own idle policy -- because the lab lock is advisory and binds only
# tools that go through wake-lab.sh; with a block inhibitor held, systemd's
# `--check-inhibitors=yes suspend` (wake-lab's path) and logind itself refuse.
# The WSL lanes do not take it: a guest's inhibitor cannot stop its Windows host
# from sleeping, and their Windows-side holder is what keeps them alive.
#
# It is the design of fleet-worker.sh's `execution hold` (ludics-lite#317),
# restated here rather than called, and both halves of that are deliberate:
#   - the inhibitor is held by a HELPER BESIDE the unit, never a wrapper around
#     it. A wrapping `systemd-inhibit -- <unit>` closes every descriptor above 2
#     in its child (the far-side worktree lock is fd 9), turns a signal death into
#     exit 1 (the outcome mapping reads 142 as `timeout`), and is itself the
#     process an ssh drop hangs up on -- so a dropped connection that kills it
#     either takes the unit with it or, if the unit outlives it, leaves the unit
#     running unguarded. The helper is `systemd-inhibit ... sh -c 'echo HELD; exec
#     cat'` reading a LIFETIME PIPE whose write end this supervisor and the unit
#     inherit, in its own session so no signal aimed at the unit's session reaches
#     it: the inhibitor lives exactly as long as anything in the unit's process
#     tree does, and the kernel ends it however the tree ends.
#   - it is not `fleet-worker.sh execution hold`, because the sweep must not
#     depend on a box's skills checkout being current: a box outside the fleet's
#     worker roster is never refreshed by the fleet's preflight, and on
#     2026-09-23 tuf's (the box this guard matters most on -- a laptop) was at a
#     revision with no `execution hold` at all, where the call would have exited 2
#     and filed every unit as a red suite. perl, which this supervisor already
#     is, carries no such dependency.
# Fail-open and loud, as `hold` is: no systemd-inhibit, or a refusal (the polkit
# grant self-improve's Linux bootstrap installs is missing), prints a
# `sweep-hold: WARNING` line into the unit's log -- the sweep repeats it on the
# unit's summary line -- and runs the unit bare. A run refused over a setup step
# would cost the coverage the guard exists to protect. No `--no-ask-password`:
# systemd-inhibit gained it in v257 and Ubuntu 24.04's 255 rejects it; with pipes
# for stdio there is no terminal to start a polkit agent on, so a denial is
# immediate anyway.
# INT, TERM and HUP are blocked across fork() and unblocked only after the child
# is in its own process group (POSIX::setpgid in both child and parent) and the
# handlers are installed: without the mask, a cancellation arriving between
# fork() and `$SIG{TERM} = ...` kills the supervisor on SIG_DFL and orphans the
# child in its own group (gh-ocannl-2066); without parent-side setpgid, a signal
# pending across fork() could run `$reap` before the child calls setpgid(0, 0).
# The child resets ALRM/INT/TERM/HUP to DEFAULT before unblocking so an inherited
# SIG_IGN from a caller cannot make the supervised command (or a non-interactive
# shell trap like machine-verify-far.sh) ignore its own cap signal. `$reap`
# checks whether the child was already reaped before signalling `-$pid`
# (preserving a completed command's exit status on a late ALRM once the process
# group is gone, while still cleaning up surviving descendants in `-$pid`)
# and bounds post-KILL reaping with WNOHANG (so a direct child stuck in
# uninterruptible I/O cannot hold the supervisor past its cap; gh-ocannl-2540).
capped_perl='
  use POSIX ();
  use Fcntl ();
  my $why;
  if (@ARGV && $ARGV[0] eq "--hold") { shift; $why = shift; }
  my $cap = shift;
  my $life = defined $why ? hold_sleep($why) : undef;
  my $sigmask = POSIX::SigSet->new(POSIX::SIGINT(), POSIX::SIGTERM(), POSIX::SIGHUP());
  my $oldmask = POSIX::SigSet->new();
  POSIX::sigprocmask(POSIX::SIG_BLOCK(), $sigmask, $oldmask) or die "sigprocmask: $!";
  my $pid = fork();
  if (!defined $pid) {
    POSIX::sigprocmask(POSIX::SIG_SETMASK(), $oldmask);
    die "fork: $!";
  }
  if (!$pid) {
    POSIX::setpgid(0, 0);
    $SIG{ALRM} = $SIG{INT} = $SIG{TERM} = $SIG{HUP} = "DEFAULT";
    POSIX::sigprocmask(POSIX::SIG_SETMASK(), $oldmask);
    exec @ARGV;
    POSIX::_exit(127);
  }
  POSIX::setpgid($pid, $pid);
  my $done;
  my $reap = sub {
    my $code = shift;
    alarm 0;
    $SIG{ALRM} = $SIG{INT} = $SIG{TERM} = $SIG{HUP} = "IGNORE";
    my ($reaped, $completed) = (0, undef);
    if (defined $done) {
      ($reaped, $completed) = (1, $done);
    } else {
      my $saved = $?;
      my $w0 = waitpid($pid, POSIX::WNOHANG());
      if ($w0 == $pid) {
        my $st = $?;
        ($reaped, $completed) = (1, $st & 127 ? 128 + ($st & 127) : $st >> 8);
      } elsif ($w0 < 0 && $! == POSIX::ECHILD()) {
        ($reaped, $completed) = (1, $saved & 127 ? 128 + ($saved & 127) : $saved >> 8);
      }
    }
    exit $completed if $reaped && !kill(0, -$pid);
    kill "TERM", -$pid;
    for (1 .. 100) {
      if (!$reaped) {
        my $w = waitpid($pid, POSIX::WNOHANG());
        $reaped = 1 if $w == $pid || ($w < 0 && $! == POSIX::ECHILD());
      }
      last if $reaped && !kill 0, -$pid;
      select undef, undef, undef, 0.1;
    }
    if (!$reaped || kill 0, -$pid) {
      kill "KILL", -$pid;
      if (!$reaped) {
        for (1 .. 50) {
          my $w = waitpid($pid, POSIX::WNOHANG());
          last if $w == $pid || ($w < 0 && $! == POSIX::ECHILD());
          select undef, undef, undef, 0.1;
        }
      }
    }
    exit $code;
  };
  $SIG{ALRM} = sub { $reap->(142) };
  $SIG{INT} = sub { $reap->(130) };
  $SIG{TERM} = sub { $reap->(143) };
  $SIG{HUP} = sub { $reap->(129) };
  POSIX::sigprocmask(POSIX::SIG_SETMASK(), $oldmask) or die "sigprocmask: $!";
  alarm $cap;
  my $r;
  do { $r = waitpid($pid, 0) } while $r < 0 && $! == POSIX::EINTR();
  my $st = $?;
  $done = ($st & 127 ? 128 + ($st & 127) : $st >> 8);
  alarm 0;
  exit $done;
  sub unheld {
    my ($reason) = @_;
    print STDERR "sweep-hold: WARNING: running WITHOUT a sleep guard, so nothing at the OS level"
      . " stops a suspend under this run -- $reason\n";
    return undef;
  }
  sub hold_sleep {
    my ($why) = @_;
    my ($dir) = grep { length && -x "$_/systemd-inhibit" } split /:/, ($ENV{PATH} // "");
    return unheld("no systemd-inhibit on PATH") unless defined $dir;
    my $inhibitor = "$dir/systemd-inhibit";
    pipe(my $life_r, my $life_w) or return unheld("pipe: $!");
    pipe(my $ready_r, my $ready_w) or return unheld("pipe: $!");
    my $middle = fork();
    return unheld("fork: $!") unless defined $middle;
    if (!$middle) {
      POSIX::setsid();
      my $helper = fork();
      if (defined $helper && !$helper) {
        POSIX::dup2(fileno($life_r), 0);
        POSIX::dup2(fileno($ready_w), 1);
        POSIX::dup2(fileno($ready_w), 2);
        POSIX::close($_) for 3 .. 255;
        exec {$inhibitor} $inhibitor, "--what=sleep:idle", "--mode=block", "--who=ocannl-sweep",
          "--why=$why", "--", "sh", "-c", "echo HELD; exec cat >/dev/null";
        POSIX::_exit(127);
      }
      # The helper is no child of this supervisor (the double fork), so its pid is reported up the
      # readiness pipe: a helper that never answers is killed by pid, not left behind.
      syswrite($ready_w, "PID $helper\n") if defined $helper;
      POSIX::_exit(0);
    }
    waitpid($middle, 0);
    close $life_r;
    close $ready_w;
    my $wait = ($ENV{OCANNL_TOOL_SWEEP_HOLD_WAIT} // "") =~ /^[1-9][0-9]*$/
      ? $ENV{OCANNL_TOOL_SWEEP_HOLD_WAIT} : 30;
    my ($text, $held, $deadline) = ("", 0, time + $wait);
    while (!$held) {
      my $left = $deadline - time;
      last if $left <= 0;
      my $rin = "";
      vec($rin, fileno($ready_r), 1) = 1;
      last unless select($rin, undef, undef, $left) > 0;
      my $n = sysread($ready_r, my $chunk, 4096);
      last unless $n;
      $text .= $chunk;
      $held = 1 if $text =~ /^HELD$/m;
    }
    close $ready_r;
    if (!$held) {
      close $life_w;
      my ($helper) = $text =~ /^PID ([0-9]+)$/m;
      kill "TERM", $helper if $helper;
      $text =~ s/^PID [0-9]+\n?//mg;
      $text =~ s/\s+/ /g;
      $text =~ s/^ | $//g;
      $text = "no answer after ${wait}s" if $text eq "";
      return unheld("$inhibitor refused: " . substr($text, 0, 200));
    }
    my $flags = fcntl($life_w, Fcntl::F_GETFD(), 0);
    fcntl($life_w, Fcntl::F_SETFD(), $flags & ~Fcntl::FD_CLOEXEC());
    print STDERR "sweep-hold: sleep:idle block inhibitor held for: $why\n";
    return $life_w;
  }
'
# First argument is the budget in seconds, so the remote path can allow for
# far-side cleanup and ssh teardown on top of its own cap.
capped() { perl -e "$capped_perl" -- "$@"; }

# The same supervisor, for the backgrounded unit calls. `exec` is the point:
# backgrounding a shell FUNCTION runs it in a subshell, so `capped ... &` would
# put the SUBSHELL's pid in $! -- and a relayed signal would kill that wrapper
# while the supervisor, and dune under it, carried on. exec replaces the subshell
# so $! names the supervisor itself. Valid only backgrounded: called
# synchronously it would replace this script.
capped_bg() { exec perl -e "$capped_perl" -- "$@"; }

# The FAR-SIDE cap, emitted as shell text for the remote shell to run. It is the
# same perl supervisor, and for the same reason: `timeout -k` is not a
# group-killing bound everywhere it exists. uutils coreutils -- Ubuntu's default
# since 25.10, and what rog-nv's WSL side runs -- delivers the TERM phase to the
# group but escalates the -k KILL to the DIRECT CHILD only, so a descendant that
# ignores or outlives TERM (a wedged pool worker, a CUDA call that never returns)
# is reparented and keeps running while `timeout` reports 137 (gh-ocannl-727).
# The unit would then be filed as `timeout` -- coverage lost -- while still
# holding the GPU and the remote worktree lock that the NEXT sweep's preparation
# must take. perl(1) is a firmer assumption than GNU-vs-uutils semantics: the
# sweep hosts are Ubuntu (native or WSL), where it is part of the base system, and
# tools/test-run.sh already requires it there.
#
# The supervisor exits 142 on expiry -- capped()'s code, which the outcome
# mapping in tools/sweep.sh already reads as `timeout` -- so both sides now report a hang
# identically. It reaps on HUP too, where one arrives; losing the ssh does not send
# one to a leg, which has no terminal (`remote_leg` below is what ends those).
#
# A third argument is the sleep guard's `why` (see capped_perl): sleep_guard_why
# gives one for a native-Ubuntu destination and nothing otherwise, so a call site
# passes it unconditionally and the transport decides.
remote_capped() { # cap command [sleep-guard-why]
  if [ -n "${3:-}" ]; then
    printf 'perl -e %s -- --hold %s %s sh -c %s' "$(sq "$capped_perl")" "$(sq "$3")" "$1" "$(sq "$2")"
  else
    printf 'perl -e %s -- %s sh -c %s' "$(sq "$capped_perl")" "$1" "$(sq "$2")"
  fi
}

# ENDING A CANCELLED LEG ON ITS BOX (gh-ocannl-3173). Killing the local ssh ends nothing over there.
# A leg has no terminal, so sshd sends it no HUP, and its supervisor, dune and tests run on. The
# first write dune then makes to the dead connection kills dune before it can end its actions, and
# those lead process groups of their own (dune gives each one), so they outlive the supervisor's
# group too, holding the worktree lock, the GPU token and the sleep guard they inherited. So neither
# a group nor a surviving parent can name them; what they were started with can.
#
# THE RULE: a process is ended when the environment it was started with (/proc/<pid>/environ) holds
# the exact entry `leg_mark <token>` prints, and for no other reason.
#   - What it matches: everything `remote_leg <token>` started, through any fork, exec, new process
#     group, new session or reparenting. The entry's name is outside OCANNL_, since tests start
#     children without any OCANNL_ variable (Fresh_process.strip_ocannl_env), and it is the token's
#     own, since a sweep's suite runs the sweep's harness: a leg started inside another carries both.
#   - What it cannot match: another wave's test, another sweep's leg, a person's shell in the same
#     worktree. The caller makes the token unique to one lane of one run, and only `remote_leg` puts
#     it in an environment. A reused pid: the process is held by a pidfd, its environment is read
#     again after the pidfd is open, and every signal goes through the pidfd, which names that
#     process alone.
#   - What it misses: a process whose environment was cleared on the way (`env -i`), or that another
#     user owns. Either is left running, never guessed at.
# Linux only, as the legs are: without /proc or pidfds (Linux 5.3) it ends nothing and fails.
#
# A leg dispatched just before the cancellation may not have started yet when the box is asked, its
# far shell still reading its profile. So the token is closed first: the stop makes the directory
# ocannl-sweep-ended.<token> under TMPDIR (else /tmp) and only then looks for processes, and a leg
# looks for that directory once it carries the token. Either it finds it and runs nothing, or it is
# found itself. The empty directory is left to /tmp's own cleaning; a token is never used again.
leg_mark() { # token -- the environment entry of its legs
  printf 'SWEEP_LEG_%s=%s' "${1//[!A-Za-z0-9]/_}" "$1"
}
remote_leg() { # token command -- the command as a leg `remote_leg_stop <token>` can end
  printf 'exec env %s sh -c %s' "$(sq "$(leg_mark "$1")")" \
    "$(sq "[ ! -d \"\${TMPDIR:-/tmp}\"/$(sq "ocannl-sweep-ended.$1") ] || exit 126; $2")"
}

# `perl -e "$leg_stop_perl" <token> <mark> <grace> <kill-wait>`: TERM to each process of the leg as
# it is found, KILL from <grace> seconds on, and a failure naming the survivors <kill-wait> later.
# TERM first, so that dune, the slot wrapper and the supervisor end as they do at the unit's cap.
# It returns only once each has EXITED, which its pidfd says: a process gone from /proc/<pid>/environ
# may still be closing the descriptors that hold the lock, the token and the GPU. And only after two
# passes in a row with none in sight, since a process can fork behind one pass and exit before its end.
leg_stop_perl='
  use strict;
  use warnings;
  use POSIX ();
  use Time::HiRes qw(time sleep);
  my ($token, $mark, $grace, $kill_wait) = @ARGV;
  my ($pidfd_send_signal, $pidfd_open) = (424, 434);
  my $slurp = sub {
    open(my $f, "<", $_[0]) or return "";
    local $/;
    return <$f> // "";
  };
  my $ours = sub {
    return scalar grep { $_ eq $mark } split /\0/, $slurp->("/proc/$_[0]/environ");
  };
  my $door = ($ENV{TMPDIR} || "/tmp") . "/ocannl-sweep-ended.$token";
  my $refused = mkdir($door) || -d $door ? "" : "cannot make $door: $!";
  my %live;
  my ($ended, $clear) = (0, 0);
  my $start = time;
  while (1) {
    my $now = time;
    $clear = %live ? 0 : $clear + 1;
    my $signal = $now - $start < $grace ? POSIX::SIGTERM() : POSIX::SIGKILL();
    opendir(my $proc, "/proc") or die "cannot list /proc: $!\n";
    for my $pid (grep { /\A[0-9]+\z/ && !$live{$_} } readdir $proc) {
      next unless $ours->($pid);
      my $fd = syscall($pidfd_open, 0 + $pid, 0);
      if ($fd < 0) {
        next if $!{ESRCH};
        die "pidfd_open: $!\n";
      }
      if (!$ours->($pid)) {
        POSIX::close($fd);
        next;
      }
      (my $args = $slurp->("/proc/$pid/cmdline")) =~ s/\s+|\0/ /g;
      $live{$pid} = { fd => $fd, args => substr($args, 0, 80), sent => 0 };
      $clear = 0;
    }
    for my $pid (keys %live) {
      my $p = $live{$pid};
      my $exited = "";
      vec($exited, $p->{fd}, 1) = 1;
      if (select($exited, undef, undef, 0) > 0) {
        POSIX::close($p->{fd});
        delete $live{$pid};
        $ended++;
      } elsif ($p->{sent} != $signal) {
        syscall($pidfd_send_signal, $p->{fd}, $signal, 0, 0);
        $p->{sent} = $signal;
      }
    }
    last if $clear >= 2;
    last if %live && $now - $start >= $grace + $kill_wait;
    sleep 0.1;
  }
  if (%live) {
    print "still running after KILL:", (map { " pid $_ ($live{$_}{args})" } sort { $a <=> $b } keys %live), "\n";
    exit 1;
  }
  print "processes ended: $ended\n";
  if ($refused) {
    print "a leg that was still starting may run: $refused\n";
    exit 1;
  }
'
remote_leg_stop() { # token grace kill-wait
  printf 'exec perl -e %s %s %s %s %s' "$(sq "$leg_stop_perl")" "$(sq "$1")" \
    "$(sq "$(leg_mark "$1")")" "$2" "$3"
}
