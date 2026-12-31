#!/usr/bin/env bash
# The owed-run record (gh-ocannl-2218): evidence, read by the merge build, that a run the merge
# build does not make itself -- a cross-cutting change's full CPU suite, the `train-` aliases a
# change reaches -- ran on the PR's head.
# Usage:
#   tools/owed-run.sh record [RUN|last] [--print]  # publish a finished tools/test-run.sh run
#   tools/owed-run.sh preflight run --expect-backend cc [--cap N] DUNE_ARGS...
#   tools/owed-run.sh add LINE                     # publish a line `record --print` printed
#   tools/owed-run.sh waive --head SHA --reason TEXT  # publish a waiver for exactly that head
#   tools/owed-run.sh check HEAD NEED...           # the merge build's reader (NEED: runtest | train |
#                                                  #   @test/training/train-NAME | slow |
#                                                  #   @<DIR>/slow-<NAME> | linux:harnesses |
#                                                  #   linux:member:<MEMBER> | linux:@<DIR>/runtest-<NAME>)
#   tools/owed-run.sh list                         # inventory remote records by class (read-only)
#   tools/owed-run.sh prune [--dry-run] [HEAD...]              # delete the records of merged heads
#   tools/owed-run.sh prune [--dry-run] --superseded-by HEAD   # delete earlier heads' records/waivers of a merged PR
#   tools/owed-run.sh prune [--dry-run] --pr N                 # same, naming the merged PR directly
#   tools/owed-run.sh url                          # the repository the records live in
#
# Where a record lives: the ref refs/owed-runs/<head sha> on OWED_RUN_URL (below; the environment
# variable OCANNL_TOOL_OWED_RUN_URL overrides it, for the test harness and for a fork). The ref
# names a commit whose ONLY parent is the head and whose tree is the head's tree, so it neither
# moves the PR's head (no CI run, review round or checkpoint is re-triggered) nor carries code;
# its message holds the records, one line each:
#   owed-run: v2 run head=<sha> writer=<writer> exit=0 clean=yes backend=cc source=<host>:<run dir> cmd=<dune argv>
#   owed-run: v2 linux-shell head=<sha> writer=<writer> exit=0 clean=yes os=Linux source=<host>:<run dir> targets=<t1,t2,...>
#   owed-run: v2 waiver head=<sha> writer=<writer> by=<who> reason=<text>
# Run and linux-shell writers are record, relay, or leg:<hostname> (ASCII letters, digits, dot,
# hyphen and underscore); waiver writers are waive or relay. Existing v1 lines omit the writer and
# are admitted as writer=legacy. `add` rewrites any version as v2 with writer=relay.
# Whoever can push to that repository can write one (the decision recorded on gh-ocannl-2218:
# attestation, as the PR-body citation it replaces was, now machine-checked); any box with network
# can read one, anonymously. Each write keeps the head's earlier records and adds its own.
#
# What `record` certifies:
#   - For a tools/test-run.sh run record (under ~/.ocannl-test-runs or a private
#     OCANNL_TOOL_TEST_RUNS): `exit` present (the run finished) and 0; `dirty` present and empty
#     (clean at launch); `head`, the commit; `expect-backend` exactly `cc`; and `cmd`, dune's
#     argv, one of FULL, TRAIN or SLOW below (or a combination of them in one `build` command).
#   - For a tools/linux-shell-leg.sh receipt (`kind` = `linux-shell`, gh-ocannl-2414): `exit`
#     present and 0; `dirty` present and empty; `os` exactly `Linux`; `head`, the commit; and
#     `targets`, a comma-separated canonical list of `harnesses`, `member:<MEMBER>` and/or
#     `@<DIR>/runtest-<NAME>`.
# Refused otherwise, nothing published.
# `preflight` reads only the literal argv after `tools/test-run.sh` in a proposed fleet
# request, in the spaced `run --expect-backend cc` form followed by the Dune allowlist below.
# One `--cap N` may stand between the two (gh-ocannl-3267), N in seconds without leading zeros and
# at least the run cap tools/test-run.sh gives those targets by default, so it can only lengthen the
# run. `leg-record` reads the same words of the finished leg's request by the same rule
# (request_cover). Refused by both: a smaller cap, `--cap 0` (a leg needs a bound), `--cap=N`, a
# second `--cap`, `--cap` anywhere else, and every other option of tools/test-run.sh (`--test-cap`
# bounds each test, which only shortens a cc run; `--targets-file` hides the targets). `record RUN`
# reads no cap: a run that exited 0 under any cap ran all its targets.
# It prints the eligible coverage (exit 0) or a diagnostic (exit 1), a command too short to count
# included: the fleet reads 2 as "could not say" and starts the run (.github/fleet-leg). Exit 2 is
# left for a call that gives no command at all. It runs nothing, writes nothing, and reads no
# targets file, environment prefix or wrapper command. It checks command eligibility only. Alias
# availability, backend selection, receipt binding, checkout state and the test result are
# determined when the run takes place.
# `leg-record` (invoked by `tools/owed-run-report.sh`, gh-ocannl-2359, gh-ocannl-2468,
# gh-ocannl-2504) reads `FLEET_LEG_RECEIPT_DIR` (supplied by the fleet from
# `FLEET_LEG_RECEIPT_LINK`) and never falls back to `tools/test-run.sh paths run last` or the
# worktree's `linux-shell` pointer. When `FLEET_LEG_RECEIPT_DIR` is unset, it logs `recorded
# nothing (no receipt registered for this leg)` and exits 0 (assuming the fleet reports an
# unresolvable `FLEET_LEG_RECEIPT_LINK` itself rather than leaving `FLEET_LEG_RECEIPT_DIR`
# unset). A validly bound, clean, exit-0 receipt for this leg and observed SHA whose backend is
# not `cc` or whose recorded request is not a FULL/TRAIN/SLOW command logs `ineligible leg` instead of
# `record refused`; malformed or missing `FLEET_LEG_RECEIPT_DIR` values, broken bindings, stale
# receipts, wrong heads, and dirty/failed runs log `record refused`.
#
# What `check HEAD NEED...` admits (exit 0, one `owed-run: admitted ...` line per record it
# used), as a fail-closed allowlist. NEED is `runtest` (the full suite), `train` (every `train-`
# alias: `@train`), `@test/training/train-NAME`, `slow` (every `slow-` alias: `@slow`),
# `@<DIR>/slow-<NAME>` (canonical directory path, no dot segments or `..`, suffix `[A-Za-z0-9_-]+`),
# `linux:harnesses`, `linux:member:<MEMBER>`, or `linux:@<DIR>/runtest-<NAME>`. The ref must exist
# on OWED_RUN_URL and be fetched within FETCH_CAP seconds; its commit must have HEAD as its only
# parent and HEAD's tree; every `owed-run:` line in its message must parse as v1 or v2 and name
# HEAD; and together the run records must cover every NEED, or one waiver must stand:
#   FULL   cmd `runtest [-j N]`, or `build @runtest ... [-j N]`: covers `runtest`;
#          (in every form, `-j N` and `--no-buffer` may stand anywhere after the subcommand, as
#          tools/test-run.sh injects them: neither filters what runs; a `fresh` run's injected
#          `--build-dir=...` is refused like any other option, so record a `run`);
#   TRAIN  cmd `build @train ... [-j N]` (alone or combined with FULL/SLOW targets): covers `train`
#          and every `@test/training/train-*` alias;
#          cmd `build @test/training/train-NAME... [-j N]` covers the aliases it names;
#   SLOW   cmd `build @slow ... [-j N]` (alone or combined with FULL/TRAIN targets): covers `slow`
#          and every `@<DIR>/slow-<NAME>` alias;
#          cmd `build @<DIR>/slow-<NAME>... [-j N]` (alone or combined with FULL/TRAIN targets in one
#          `build` command) covers the slow aliases it names. The `run` record's `cmd=` field carries
#          the exact slow targets that ran. Deliberately refused (fail-closed): any extra `runtest-`
#          alias, directory-scoped `@<DIR>/slow`, root-level `@slow-<NAME>`, non-recursive `@@...`,
#          path traversal / dot segments, glob characters, filters, `--force`, or `@...` operands
#          under `runtest`;
#   LINUX  `linux-shell` record with `os=Linux`: `targets` entry `harnesses` covers
#          `linux:harnesses` and every `linux:member:<MEMBER>`; `member:<MEMBER>` covers
#          `linux:member:<MEMBER>`; `@<DIR>/runtest-<NAME>` covers `linux:@<DIR>/runtest-<NAME>`.
#          A `run` record carries no OS field, so a `run` record from any OS (e.g. macOS or Linux)
#          admits `runtest`, `train`, `@test/training/train-*`, `slow` and `@<DIR>/slow-<NAME>` on
#          a merge build running on any OS, and never covers a `linux:*` NEED; a `linux-shell`
#          record requires `os=Linux` and never covers `runtest`, `train`, `@test/training/train-*`,
#          `slow` or `@<DIR>/slow-<NAME>`.
# Refused (exit 1, saying why and naming OWED_RUN_URL): no ref (missing); a commit whose parent is
# not HEAD, whose tree is another, or a ref pointing to a non-commit (foreign: a record of another
# head, i.e. of an older push or another PR, is under that head's own name and is never read for
# this one); a malformed or unknown line, a record of another head; a run that is not exit 0, clean
# and cc, or whose cmd is any other form (a target list, a directory, a `runtest-` alias, an option:
# a filtered or first-tier run); a NEED no record covers.
# Transport unreadable (exit 3, saying why and naming OWED_RUN_URL): a ref read or object fetch
# that could not complete within FETCH_CAP seconds, or a fetched ref whose commit object is missing
# (unreadable). On expiry, unattended Git commands get TERM then KILL in their private process
# group, with a short grace and a bounded reap. This covers helpers that stay in that group.
# Detached helpers and uninterruptible kernel waits require separate operator recovery.
# A manual push with terminal prompts enabled retains its foreground group and direct Git alarm
# so Git or SSH can read the controlling terminal. Set GIT_TERMINAL_PROMPT=0 for group cleanup.
# Reads always run in the private group. A transport that opens the controlling terminal
# itself, such as SSH asking for a passphrase or host-key confirmation, can be stopped by
# job control until FETCH_CAP. Provide credentials and host keys for unattended reads.
# `check` does not retry transport failures. Callers decide whether to fail closed (the main
# merge build) or withhold a verdict (`--plan-merge`).
# Writer and source are informational. The writer identifies the publication path. Anyone with
# push access can still craft a line claiming any writer. The record certifies the checkout at
# launch and the backend held. Other ambient settings and edits undone mid-run fall outside it.
#
# Publishing retries (gh-ocannl-2436): `publish` (used by `record`, `leg-record`, `add`, `waive`)
# and `leg-record`'s `on_record_master` check retry non-auth transport, remote-rejection and
# lease-contention failures up to PUSH_RETRIES times (default 3, override via
# OCANNL_TOOL_OWED_RUN_PUSH_RETRIES) with exponential backoff (PUSH_BACKOFF * 2^(attempt-1) seconds;
# default 2s -> 2s, 4s, 8s, override via OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF, 0 for no sleep). Each
# publish retry re-reads refs/owed-runs/<head> and merges earlier lines before pushing with
# --force-with-lease. Authentication and authorization errors (credential prompts, permission or
# authorization denials, HTTP 401/403, host-key failures — owned by `is_auth_failure`'s closed
# case-insensitive line-substring denylist on C-locale git stderr) fail immediately with no retry.
# Other stderr shapes retry up to the bound. `check` and `prune` fail immediately on these errors.
#
# The waiver is the way through for a head no record can certify (a run on a box the record
# cannot reach, a release hotfix): `waive --head SHA --reason '<the run it cites, or the decision
# and who made it>'`. It covers every NEED for exactly that head, and the merge build prints it,
# so the merge log carries the decision. ship-pr's `--override` does not pass a refusal of this
# reader: the merge build names the merged tree in it, which the base alone never shares.
#
# `prune [--dry-run] [HEAD...]` deletes refs/owed-runs/<head> for each existing remote record whose
# head is already reachable from the repository's master (all of them when no HEAD is named;
# positional HEADs are deduplicated and intersected with the remote refs/owed-runs/* inventory):
# `post-merge` runs it after each merge, so the refs do not accumulate. Every delete push carries
# `--force-with-lease=refs/owed-runs/<head>:<oid>` against the remote ref OID observed when the
# inventory was read. A concurrent deletion or replacement can fail that ref's lease (exit 2).
# The push failure names the prune form. Repeat that form to re-read the ref leases.
# A replacement survives, and the non-atomic push can still delete refs with valid leases.
# A fresh prune inventories the refs again and skips absent ones. An
# unmerged head's record is kept; this form does not query open PR heads (and needs no `gh`)
# because a commit already reachable from master has nothing left to merge into master.
# `--dry-run` prints the refs that would be deleted and pushes nothing.
#
# `prune [--dry-run] --superseded-by HEAD` and `prune [--dry-run] --pr N` (gh-ocannl-2884) delete
# refs/owed-runs/<sha> (both run records and waivers, which share that ref) for earlier,
# superseded heads of a PR merged into master (for instance, heads overwritten by a force-push
# before merge).
# Recognized sources and boundary (fail-closed; scope decision on ahrefs/ocannl#2884):
#   - With `--superseded-by HEAD`, HEAD must be a full 40-hex SHA matching the `head` or `merge`
#     commit of exactly one merged PR on the repository (resolved via GitHub GraphQL
#     `Commit.associatedPullRequests` pinned to `--hostname github.com`).
#   - With `--pr N`, a valid `merged=false` reply for PR N gets one retry after two seconds.
#     Cleanup still requires a merged reply. Lookup errors fail immediately.
#   - The PR must be merged into `master` (`baseRefName == "master"`) with its `mergeCommit`
#     reachable from refs/heads/master on OWED_RUN_URL. Any PR merged into a non-master branch
#     or whose merge commit is not on master is refused (exit 2, nothing deleted).
#   - Candidates are strictly the commits GitHub itself recorded on the PR's GraphQL timeline
#     (`HEAD_REF_FORCE_PUSHED_EVENT` before/after commits and `PULL_REQUEST_COMMIT` commits).
#     `prune` does NOT walk git ancestry (`git rev-list`), so git ancestry alone cannot introduce
#     another branch's commits (a commit explicitly recorded on this PR's own timeline is protected
#     only when it is the PR's merged head, reachable from master, or the current head of an open
#     PR).
#   - Never deleted (explicitly kept): the PR's merged head (and merge commit / `--superseded-by`
#     argument), any commit reachable from refs/heads/master on OWED_RUN_URL (read and fetched once
#     after `open-pr-heads` and used for both merge eligibility and candidate protection, so a head
#     merging concurrently or a master rewind during lookup cannot slip through), and the current
#     head of any open PR (`pullRequests(states:[OPEN])`, read right before deletion; every delete
#     push carries `--force-with-lease=refs/owed-runs/<sha>:<oid>` against the observed remote ref
#     OID).
#   - Refused (exit 2, nothing deleted): an unmerged (open or closed-unmerged) PR, a PR targeting
#     a non-master base or whose merge commit is not on master, an unknown, non-head or ambiguous
#     `--superseded-by` SHA, a shallow clone (cannot trust master ancestry), missing `gh` or a
#     non-GitHub OWED_RUN_URL when no lookup override is set, or any failing or malformed lookup
#     output.
#   - Deliberately not covered: commits buried below a force-pushed-over tip on a multi-commit
#     branch (for example `878f7facc` under #2714's `b524816c`), commits force-pushed before the
#     PR opened (GitHub records no PR timeline event for pre-PR force-pushes, e.g. #2812), refs
#     of closed-unmerged (abandoned) PRs, and refs outside refs/owed-runs/*.
#   - Offline test seam: `OCANNL_TOOL_OWED_RUN_PR_LOOKUP` names an executable that replaces the
#     `gh api` calls, invoked under `bounded read` with these subcommands and closed line
#     grammars:
#       resolve-head <sha>  -> `pr <N> merged=<true|false> head=<sha|none> merge=<sha|none> base=<ref|none>`
#       pr-info <N>         -> same `pr ...` line (identical across pages), plus
#                              `force-push-before <sha>`, `force-push-after <sha>`, `pr-commit <sha>`
#       open-pr-heads       -> `open-head <sha>`
#
# `list` reads only full-SHA refs/owed-runs/<sha> names, remote master ancestry, and GitHub
# PR head OIDs and direct timeline commit OIDs (PR commits and force-push endpoints).
# It does not read record messages or infer membership from PR branch ancestry, buried commits,
# or pre-PR pushes. It prints one tab-separated row per ref, sorted by class and SHA:
# class, SHA, PR (#N/head or #N/earlier, or -), commit time (UTC), age (whole days), subject.
# Master reachability takes priority, then open PRs, then merged timelines, then unattached.
# Ties prefer a current head and then the lowest PR number. The classes do not authorize
# deletion; in particular a merged PR's head or a PR merged outside master can be superseded.
# `list` fetches master objects without updating refs or FETCH_HEAD. It pushes and deletes nothing.
# The offline lookup also accepts `list-info prs [N]` (all PRs, or all pages for PR N):
#   `match <sha> <N> <OPEN|MERGED|CLOSED> <head|earlier>` or `more <N>` (timeline needs paging).
# `list-info commit <sha>` gives `missing` or `date <UTC time>` and `subject <one line>`.
# Failed or malformed lookups stop the list. A missing commit only makes its metadata unknown.
#
# Exit status: 0 done or admitted, 1 record refused (`check`), 2 usage or write/certification error,
#              3 transport unreadable (`check`).
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484):
# with neither LANG nor LC_ALL set, Homebrew Bash's libintl calls CoreFoundation when tearing
# down a local or temporary locale assignment, which can SIGSEGV inside forked subshells.
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=owed-run
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 2
# The repository the records live in: the PR repository (AGENTS.md, Pull Requests).
OWED_RUN_URL=${OCANNL_TOOL_OWED_RUN_URL:-https://github.com/lukstafi/ocannl-staging.git}
# The longest a read or write of the repository may take, in seconds
# (OCANNL_TOOL_OWED_RUN_FETCH_CAP overrides it, for the harness's hanging-transport row).
FETCH_CAP=${OCANNL_TOOL_OWED_RUN_FETCH_CAP:-60}
case $FETCH_CAP in '' | *[!0-9]* | 0 | 0?*) echo "$me: OCANNL_TOOL_OWED_RUN_FETCH_CAP must be a positive integer" >&2; exit 2 ;; esac
PUSH_RETRIES=${OCANNL_TOOL_OWED_RUN_PUSH_RETRIES:-3}
case $PUSH_RETRIES in '' | *[!0-9]* | 0?*) echo "$me: OCANNL_TOOL_OWED_RUN_PUSH_RETRIES must be a non-negative integer" >&2; exit 2 ;; esac
PUSH_BACKOFF=${OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF:-2}
case $PUSH_BACKOFF in '' | *[!0-9]* | 0?*) echo "$me: OCANNL_TOOL_OWED_RUN_PUSH_BACKOFF must be a non-negative integer" >&2; exit 2 ;; esac
SCHEMA=v2
_owed_scratch=
ensure_scratch() {
  [ -n "$_owed_scratch" ] && return 0
  _owed_scratch=$(mktemp -d "${TMPDIR:-/tmp}/owed-run.XXXXXX") || die "could not create a temporary directory"
  trap 'rm -rf "${_owed_scratch:-}"' EXIT
}

die() { echo "$me: $*" >&2; exit 2; }
refuse() { echo "$me: REFUSED -- $* (records on $OWED_RUN_URL)"; exit 1; }
unreadable() { echo "$me: REFUSED -- $* (records on $OWED_RUN_URL)"; exit 3; }
is_sha() { case $1 in *[!0-9a-f]* | '') return 1 ;; esac; [ "${#1}" = 40 ]; }
# macOS has no timeout(1). The group leader holds its identity until the supervisor
# accepts Git's status or finishes escalation, even if Git exits on the cap boundary.
bounded() {
  perl -MPOSIX -MTime::HiRes=sleep -e '
    my ($cap, $mode) = splice @ARGV, 0, 2;
    if ($mode eq "push" && ($ENV{GIT_TERMINAL_PROMPT} // "1") ne "0" &&
        open(my $tty, "<", "/dev/tty")) {
      my $foreground = tcgetpgrp(fileno($tty));
      if (defined $foreground && $foreground == getpgrp()) {
        close $tty;
        alarm $cap;
        exec { $ARGV[0] } @ARGV or exit 127;
      }
    }
    pipe(my $result_r, my $result_w) or die "Git result pipe: $!";
    pipe(my $life_r, my $life_w) or die "Git group lifetime pipe: $!";
    my $blocked = POSIX::SigSet->new(SIGINT, SIGTERM, SIGHUP);
    my $old = POSIX::SigSet->new();
    sigprocmask(SIG_BLOCK, $blocked, $old) or die "block signals: $!";
    my $stop;
    $SIG{HUP}  = sub { $stop //= 129 };
    $SIG{INT}  = sub { $stop //= 130 };
    $SIG{ALRM} = sub { $stop //= 142 };
    $SIG{TERM} = sub { $stop //= 143 };
    my $pid = fork();
    defined $pid or die "fork: $!";
    if (!$pid) {
      close $result_r;
      close $life_w;
      # EOF before the start byte leaves Git unlaunched.
      sysread($life_r, my $start, 1) or exit 126;
      my $git = fork();
      defined $git or die "fork Git: $!";
      if (!$git) {
        close $result_w;
        close $life_r;
        $SIG{$_} = "DEFAULT" for qw(INT TERM HUP ALRM);
        sigprocmask(SIG_SETMASK, $old) or die "restore signals: $!";
        exec { $ARGV[0] } @ARGV or exit 127;
      }
      $SIG{$_} = "IGNORE" for qw(INT TERM HUP);
      sigprocmask(SIG_SETMASK, $old) or die "restore signals: $!";
      waitpid($git, 0) == $git or die "wait for Git: $!";
      my $status = $?;
      syswrite($result_w, chr($status & 127 ? 128 + ($status & 127) : $status >> 8));
      close $result_w;
      # Git may have exited while a helper stayed behind. The supervisor owns the decision.
      sysread($life_r, my $released, 1);
      exit 0;
    }
    close $result_w;
    close $life_r;
    # Concurrent setpgid calls can return EPERM on macOS. The supervisor alone creates the group.
    {
      local $SIG{PIPE} = "IGNORE";
      if (!setpgid($pid, $pid) || !syswrite($life_w, "1")) {
        my $error = $!;
        kill "KILL", $pid;
        waitpid($pid, 0);
        die "isolate Git transport: $error";
      }
    }
    alarm $cap;
    sigprocmask(SIG_SETMASK, $old) or die "restore signals: $!";
    my $status;
    my $readable = "";
    vec($readable, fileno($result_r), 1) = 1;
    until (defined $stop) {
      my $ready = $readable;
      my $count = select($ready, undef, undef, 0.05);
      next if $count == 0 || ($count < 0 && $!{EINTR});
      sysread($result_r, $status, 1) if $count > 0;
      last;
    }
    alarm 0;
    if (defined $stop || !length($status // "")) {
      $stop //= 126;
      kill "TERM", -$pid;
      sleep 0.25;
      kill "KILL", -$pid;
    }
    close $life_w;
    for (1 .. 25) {
      my $reaped = waitpid($pid, WNOHANG);
      last if $reaped == $pid || ($reaped < 0 && !$!{EINTR});
      sleep 0.02;
    }
    exit($stop // ord($status));
  ' -- "$FETCH_CAP" "$@"
}
# A read never prompts, reads no ambient credential helper's prompt, and keeps English diagnostics.
rgit() { LC_ALL=C GIT_TERMINAL_PROMPT=0 bounded read git -C "$root" "$@"; }

# is_auth_failure STDERR: true when any line matches the closed auth/authorization denylist.
is_auth_failure() {
  local lc l
  [ -n "$1" ] || return 1
  lc=$(printf '%s\n' "$1" | env LC_ALL=C tr '[:upper:]' '[:lower:]')
  while IFS= read -r l; do
    case $l in
      *'authentication failed'* | \
      *'authentication required'* | \
      *'could not read username'* | \
      *'could not read password'* | \
      *'terminal prompts disabled'* | \
      *'permission denied'* | \
      *'permission to '*' denied'* | \
      *'access denied'* | \
      *'write access to repository not granted'* | \
      *'invalid username or password'* | \
      *'invalid username or token'* | \
      *'bad credentials'* | \
      *'password authentication is not supported'* | \
      *'password authentication was removed'* | \
      *'host key verification failed'* | \
      *'returned error: 401'* | \
      *'returned error: 403'* | \
      *'http 401'* | \
      *'http 403'* | \
      *'401 unauthorized'* | \
      *'403 forbidden'*)
        return 0 ;;
    esac
  done <<<"$lc"
  return 1
}

# retry_or_die PREFIX STEP ERR RC: shared retry tail for publish and on_record_master.
# Uses caller's `attempt`, `max_attempts`, and `delay`.
retry_or_die() {
  local prefix=$1 step=$2 err=$3 rc=$4
  if is_auth_failure "$err"; then
    [ -z "$err" ] || printf '%s\n' "$err" >&2
    die "${prefix}could not $step: authentication/authorization failed (not retried)"
  fi
  if [ "$attempt" -ge "$max_attempts" ]; then
    [ -z "$err" ] || printf '%s\n' "$err" >&2
    die "${prefix}could not $step after $attempt attempt(s)"
  fi
  echo "$me: ${prefix}could not $step (attempt $attempt/$max_attempts, exit $rc); retrying in ${delay}s" >&2
  [ -z "$err" ] || printf '%s\n' "$err" >&2
  [ "$delay" = 0 ] || sleep "$delay"
  attempt=$((attempt + 1))
  delay=$((delay * 2))
}

# remote_ref REF: sets `remote_sha` to what REF names on OWED_RUN_URL, empty when it names nothing.
# Nonzero status when the repository could not be read; sets `remote_err` to stderr on failure.
# A scratch file keeps the read independent of pipe EOF, including from detached helpers.
remote_ref() {
  local rc=0
  remote_sha=
  remote_err=
  ensure_scratch
  rgit ls-remote "$OWED_RUN_URL" "$1" >"$_owed_scratch/out" 2>"$_owed_scratch/err" || rc=$?
  if [ "$rc" != 0 ]; then
    remote_err=$(cat "$_owed_scratch/err" 2>/dev/null)
    return "$rc"
  fi
  remote_sha=$(awk -v r="$1" '$2 == r { print $1 }' "$_owed_scratch/out")
  return 0
}
# fetch_objects REF...: the objects of REF... into this repository; no ref or FETCH_HEAD written.
# Sets `remote_err` to captured output on failure. Uses a scratch file to stay independent of pipe EOF.
fetch_objects() {
  local rc=0
  remote_err=
  ensure_scratch
  rgit fetch --quiet --no-tags --no-write-fetch-head --refmap= "$OWED_RUN_URL" "$@" >"$_owed_scratch/err" 2>&1 || rc=$?
  [ "$rc" = 0 ] || remote_err=$(cat "$_owed_scratch/err" 2>/dev/null)
  return "$rc"
}

# valid_train_alias ALIAS: strict allowlist for canonical `@test/training/train-<NAME>` operands.
valid_train_alias() {
  local LC_ALL=C
  case $1 in
    @test/training/train-?*)
      case ${1#@test/training/train-} in *[!A-Za-z0-9_]*) return 1 ;; esac ;;
    *) return 1 ;;
  esac
}

# valid_slow_alias ALIAS: strict allowlist for canonical `@<DIR>/slow-<NAME>` operands (gh-ocannl-2776).
valid_slow_alias() {
  local LC_ALL=C dir name
  case $1 in
    '' | *[!A-Za-z0-9_@./-]* | *..* | *//* | @/* | @.* | */.* | *@*@*) return 1 ;;
    @?*/slow-?*) ;;
    *) return 1 ;;
  esac
  name=${1##*/}
  case $name in
    slow-?*)
      case ${name#slow-} in *[!A-Za-z0-9_-]*) return 1 ;; esac ;;
    *) return 1 ;;
  esac
  dir=${1%/*} dir=${dir#@}
  [ -n "$dir" ]
}

# cmd_cover CMD: sets `cover` to what a run of dune argv CMD covers (`runtest`, `train`, `slow`,
# aliases, space-separated), or fails when CMD is not an allowlisted form. Exposed as the
# `cmd-cover` subcommand so `tools/test-run.sh` shares the single allowlist.
cmd_cover() {
  local w full=0 train=0 slow=0 names= slow_names= sub= jwant=0
  cover=
  directory_slow=
  # No token may carry a quote, an escape, an expansion or a newline: `cmd` is printf %q output, never eval'd.
  case $1 in *[\'\"\\\$\`]* | *$'\n'*) return 1 ;; esac
  set -f
  # shellcheck disable=SC2086 # the argv, split on purpose
  set -- $1
  set +f
  [ $# -gt 0 ] || return 1
  sub=$1
  shift
  case $sub in
    runtest | build) ;;
    *) return 1 ;;
  esac
  for w do
    if [ "$jwant" = 1 ]; then
      case $w in '' | *[!0-9]*) return 1 ;; esac
      jwant=0
      continue
    fi
    case $w in
      # What tools/test-run.sh injects into the argv it records: a width, and --no-buffer for a
      # single per-test build (capped_stderr). Neither filters what runs. Match whole words
      # directly so path-bearing options like `--build-dir=/tmp/--no-buffer` cannot match `*/...`.
      --no-buffer) continue ;;
      -j) jwant=1; continue ;;
      -j[0-9]*) case ${w#-j} in *[!0-9]*) return 1 ;; esac; continue ;;
    esac
    case $sub/$w in
      build/@runtest) full=1 ;;
      build/@train) train=1 ;;
      build/@slow) slow=1 ;;
      build/@*)
        case ${w##*/} in
          train-?*)
            valid_train_alias "$w" || return 1
            names="$names $w" ;;
          slow-?*)
            valid_slow_alias "$w" || return 1
            slow_names="$slow_names $w" ;;
          slow)
            if valid_slow_alias "$w-NAME"; then
              directory_slow=$w
            fi
            return 1 ;;
          *) return 1 ;;
        esac ;;
      *) return 1 ;;
    esac
  done
  [ "$jwant" = 0 ] || return 1
  case $sub in
    runtest) full=1 ;;
    build) [ "$full$train$slow" != 000 ] || [ -n "$names" ] || [ -n "$slow_names" ] || return 1 ;;
    *) return 1 ;;
  esac
  [ "$full" = 0 ] || cover="$cover runtest"
  [ "$train" = 0 ] || cover="$cover train"
  [ "$slow" = 0 ] || cover="$cover slow"
  cover="$cover$names$slow_names"
  cover=${cover# }
}

# request_cover REQUEST: `cover` for a request's words after `run --expect-backend cc` (printf %q
# output): an optional leading `--cap N` that does not shorten the run, then a cmd_cover command.
# Exit 2 when the default caps cannot be read. A refusal over the cap leaves its reason in `cap_why`.
request_cover() {
  local request=$1 cap= least
  cap_why=
  if [[ $request =~ ^--cap\ ([1-9][0-9]{0,8})\ (.*)$ ]]; then
    cap=${BASH_REMATCH[1]} request=${BASH_REMATCH[2]}
  fi
  if ! cmd_cover "$request"; then
    case " $request" in *' --cap'*) cap_why="the one form a cap may take is 'run --expect-backend cc --cap N DUNE_ARGS...', N a positive number of seconds" ;; esac
    return 1
  fi
  [ -n "$cap" ] || return 0
  # shellcheck source=per-test-cap.sh
  . "$root/tools/per-test-cap.sh" && [ -n "${RUN_CAP_DEFAULT:-}" ] || return 2
  # The coverage, not test_cap_reaches: cmd_cover has already reduced the command to these words.
  case " $cover " in
    *' slow '* | */slow-*) least=$SLOW_RUN_CAP_DEFAULT ;;
    *' train '* | */train-*) least=$TRAIN_RUN_CAP_DEFAULT ;;
    *) least=$RUN_CAP_DEFAULT ;;
  esac
  [ "$cap" -ge "$least" ] || {
    cap_why="--cap $cap is below the ${least}s these targets get without it; name at least that, or leave --cap out"
    cover=
    return 1
  }
}

# valid_harness_member / valid_runtest_alias / linux_targets_cover: strict allowlist for
# scoped Linux shell-leg targets (gh-ocannl-2414).
valid_harness_member() {
  local LC_ALL=C
  case $1 in
    '' | /* | *..* | *//* | *[!A-Za-z0-9_./-]*) return 1 ;;
    *.sh) return 0 ;;
    *) return 1 ;;
  esac
}
valid_runtest_alias() {
  local LC_ALL=C name
  case $1 in
    '' | *[!A-Za-z0-9_@./-]* | *..* | *//* | @/* | *@*@*) return 1 ;;
    @?*/runtest-?*) ;;
    *) return 1 ;;
  esac
  name=${1##*/}
  case $name in runtest-?*) return 0 ;; *) return 1 ;; esac
}
linux_targets_cover() {
  local rest=$1 tok seen=' '
  linux_cover=
  [ -n "$rest" ] || return 1
  case $rest in ,* | *, | *,,* | *[[:space:]]* | *[\'\"\\\$\`]*) return 1 ;; esac
  while [ -n "$rest" ]; do
    case $rest in
      *,*) tok=${rest%%,*} rest=${rest#*,} ;;
      *) tok=$rest rest= ;;
    esac
    case $tok in
      harnesses) ;;
      member:*) valid_harness_member "${tok#member:}" || return 1 ;;
      @*) valid_runtest_alias "$tok" || return 1 ;;
      *) return 1 ;;
    esac
    case $seen in *" $tok "*) return 1 ;; esac
    seen="$seen$tok "
    linux_cover="$linux_cover linux:$tok"
  done
  linux_cover=${linux_cover# }
  [ -n "$linux_cover" ]
}

# parse_line LINE: sets kind, head, writer, and for a run exit_, clean, backend, source, cmd;
# for a linux-shell run exit_, clean, os, source, targets; for a waiver by, reason.
parse_line() {
  local rest schema
  kind= head= writer=legacy exit_= clean= backend= os= source= cmd= targets= by= reason=
  case $1 in *$'\n'*) return 1 ;; esac
  case $1 in
    'owed-run: v1 run head='* | 'owed-run: v1 waiver head='*) schema=v1 ;;
    "owed-run: $SCHEMA run head="* | "owed-run: $SCHEMA linux-shell head="* | "owed-run: $SCHEMA waiver head="*) schema=$SCHEMA ;;
    *) return 1 ;;
  esac
  rest=${1#"owed-run: $schema "}
  kind=${rest%% *} rest=${rest#* }
  head=${rest%% *} head=${head#head=} rest=${rest#* }
  is_sha "$head" || return 1
  if [ "$schema" = "$SCHEMA" ]; then
    case $rest in writer=*' '*) ;; *) return 1 ;; esac
    writer=${rest%% *} writer=${writer#writer=} rest=${rest#* }
    case $kind/$writer in
      run/record | run/relay | linux-shell/record | linux-shell/relay | waiver/waive | waiver/relay) ;;
      run/leg:* | linux-shell/leg:*) valid_host "${writer#leg:}" || return 1 ;;
      *) return 1 ;;
    esac
  fi
  case $kind in
    run)
      case $rest in exit=*' clean='*' backend='*' source='*' cmd='*) ;; *) return 1 ;; esac
      exit_=${rest%% *} exit_=${exit_#exit=} rest=${rest#* }
      clean=${rest%% *} clean=${clean#clean=} rest=${rest#* }
      backend=${rest%% *} backend=${backend#backend=} rest=${rest#* }
      source=${rest%% cmd=*} source=${source#source=}
      cmd=${rest#* cmd=}
      [ -n "$source" ] && [ -n "$cmd" ] ;;
    linux-shell)
      case $rest in exit=*' clean='*' os='*' source='*' targets='?*) ;; *) return 1 ;; esac
      exit_=${rest%% *} exit_=${exit_#exit=} rest=${rest#* }
      clean=${rest%% *} clean=${clean#clean=} rest=${rest#* }
      os=${rest%% *} os=${os#os=} rest=${rest#* }
      source=${rest%% targets=*} source=${source#source=}
      targets=${rest#* targets=}
      [ -n "$source" ] && [ -n "$targets" ] && linux_targets_cover "$targets" ;;
    waiver)
      case $rest in by=*' reason='?*) ;; *) return 1 ;; esac
      by=${rest%% reason=*} by=${by#by=}
      reason=${rest#* reason=}
      [ -n "$by" ] ;;
    *) return 1 ;;
  esac
}

valid_host() {
  local LC_ALL=C
  case $1 in '' | *[!A-Za-z0-9._-]*) return 1 ;; esac
}

run_line() {
  printf 'owed-run: %s run head=%s writer=%s exit=0 clean=yes backend=cc source=%s cmd=%s' \
    "$SCHEMA" "$1" "$2" "$3" "$4"
}

linux_shell_line() {
  printf 'owed-run: %s linux-shell head=%s writer=%s exit=0 clean=yes os=Linux source=%s targets=%s' \
    "$SCHEMA" "$1" "$2" "$3" "$4"
}

waiver_line() {
  printf 'owed-run: %s waiver head=%s writer=%s by=%s reason=%s' "$SCHEMA" "$1" "$2" "$3" "$4"
}

# publish HEAD LINE: adds LINE to refs/owed-runs/HEAD on OWED_RUN_URL, keeping the head's earlier
# lines; the push is leased on the ref as it was read, so two writers do not drop each other's.
# Retries non-auth read/fetch/push failures up to PUSH_RETRIES times with exponential backoff,
# re-reading the remote ref before each attempt so lease-contended or dropped pushes merge cleanly.
publish() {
  local h=$1 line=$2 ref="refs/owed-runs/$1" old msg existing tree commit
  local max_attempts=$((PUSH_RETRIES + 1)) attempt=1 delay=$PUSH_BACKOFF rc err step
  git -C "$root" cat-file -e "$h^{commit}" 2>/dev/null || die "$h is not a commit in this checkout"
  tree=$(git -C "$root" rev-parse "$h^{tree}") || die "no tree for $h"
  ensure_scratch
  while :; do
    rc=0 step= err=
    remote_ref "$ref" || rc=$?
    if [ "$rc" != 0 ]; then
      step="read $ref on $OWED_RUN_URL"
      err=$remote_err
    else
      old=$remote_sha
      msg="owed-run record for $h"$'\n\n'
      if [ -n "$old" ]; then
        fetch_objects "$ref" || rc=$?
        if [ "$rc" = 0 ] && ! git -C "$root" cat-file -e "$old" 2>/dev/null; then
          rc=1
        fi
        if [ "$rc" != 0 ]; then
          step="fetch $ref from $OWED_RUN_URL"
          err=$remote_err
        elif git -C "$root" cat-file -e "$old^{commit}" 2>/dev/null; then
          existing=$(git -C "$root" log -1 --format=%B "$old" | grep '^owed-run: ' | grep -vxF -- "$line" || true)
          [ -z "$existing" ] || msg+="$existing"$'\n'
        fi
      fi
      if [ "$rc" = 0 ]; then
        msg+=$line
        commit=$(printf '%s\n' "$msg" | git -C "$root" commit-tree "$tree" -p "$h") || die "could not write the record commit"
        LC_ALL=C bounded push git -C "$root" push --quiet --force-with-lease="$ref:$old" "$OWED_RUN_URL" "$commit:$ref" >"$_owed_scratch/err" 2>&1 || rc=$?
        if [ "$rc" != 0 ]; then
          err=$(cat "$_owed_scratch/err" 2>/dev/null)
          step="push $ref to $OWED_RUN_URL"
        fi
      fi
    fi
    if [ "$rc" = 0 ]; then
      echo "$me: published $ref on $OWED_RUN_URL: $line"
      return 0
    fi
    retry_or_die '' "$step" "$err" "$rc"
  done
}

# Callers supply their observed master tip and handle Git's three outcomes in context.
head_on_master() {
  git -C "$root" merge-base --is-ancestor "$1" "$2"
}

on_record_master() {
  local h=$1 master rc max_attempts=$((PUSH_RETRIES + 1)) attempt=1 delay=$PUSH_BACKOFF err step
  while :; do
    rc=0 step= err=
    remote_ref refs/heads/master || rc=$?
    if [ "$rc" != 0 ]; then
      step="read master on $OWED_RUN_URL"
      err=$remote_err
    else
      master=$remote_sha
      [ -n "$master" ] || return 1
      if ! git -C "$root" cat-file -e "$master^{commit}" 2>/dev/null; then
        fetch_objects refs/heads/master || rc=$?
        if [ "$rc" = 0 ] && ! git -C "$root" cat-file -e "$master^{commit}" 2>/dev/null; then
          rc=1
        fi
        if [ "$rc" != 0 ]; then
          step="fetch master on $OWED_RUN_URL"
          err=$remote_err
        fi
      fi
    fi
    if [ "$rc" = 0 ]; then
      head_on_master "$h" "$master"
      rc=$?
      [ "$rc" -le 1 ] || die "record: could not compare $h with master on $OWED_RUN_URL"
      return "$rc"
    fi
    retry_or_die 'record: ' "$step" "$err" "$rc"
  done
}

record_run() {
  local run=$1 print=$2 leg_record=${3-} observed_head=${4-}
  local requested_cmd requested_cover exp_backend h c host line checkout writer=record
  case $run in
    '' | last) run=$(cd "$root" && "${BASH:-bash}" tools/test-run.sh paths run last) || die "record: no last run of this worktree" ;;
  esac
  [ -d "$run" ] || die "record: no run directory $run"
  if [ -n "$leg_record" ]; then
    cmp -s "$run/fleet-leg-run-record" <(printf '%s\n' "$leg_record") ||
      die "record: $run does not match this fleet leg's run record"
  fi
  [ -f "$run/exit" ] || die "record: $run has no exit status: it has not finished"
  [ "$(cat "$run/exit")" = 0 ] || die "record: $run exited $(cat "$run/exit"), not 0"
  [ -f "$run/dirty" ] || die "record: $run recorded no checkout state"
  [ ! -s "$run/dirty" ] || die "record: $run ran a dirty checkout"
  h=$(sed -n 1p "$run/head" 2>/dev/null)
  is_sha "$h" || die "record: $run recorded no head commit"
  if [ -n "$leg_record" ]; then
    [ "$h" = "$observed_head" ] || die "record: $run is for a different head than the fleet leg observed"
    [ "$h" = "$(git -C "$root" rev-parse HEAD)" ] || die "record: $run is for a different head"
    checkout=$(git -C "$root" status --porcelain --untracked-files=all --ignore-submodules=none) ||
      die "record: could not read the fleet worktree's checkout state"
    [ -z "$checkout" ] || die "record: the fleet worktree is dirty"
  fi
  exp_backend=$(cat "$run/expect-backend" 2>/dev/null)
  if [ "$exp_backend" != cc ]; then
    if [ -n "$leg_record" ]; then
      printf '%s\n' "$me: recorded nothing (ineligible leg: $run was not run with --expect-backend cc; expect-backend is '${exp_backend:-none}')"
      return 0
    fi
    c=$(sed -n 1p "$run/cmd" 2>/dev/null) c=${c% }
    die "record: $run was not run with --expect-backend cc (its expect-backend: '$exp_backend'); re-run the same targets with that option, as 'env OCANNL_BACKEND=cc tools/test-run.sh run --expect-backend cc <targets>' (this run's dune arguments: '$c'), then 'tools/owed-run.sh record <that run's directory>'"
  fi
  if [ -n "$leg_record" ]; then
    if [ ! -f "$run/fleet-leg-command" ]; then
      if [ -f "$run/fleet-leg-ineligible" ]; then
        printf '%s\n' "$me: recorded nothing (ineligible leg: $run did not request an owed-run command via explicit spaced --expect-backend cc)"
        return 0
      fi
      die "record: $run did not request an owed-run command (missing fleet-leg-command)"
    fi
    requested_cmd=$(cat "$run/fleet-leg-command" 2>/dev/null) ||
      die "record: could not read $run/fleet-leg-command"
    [[ $requested_cmd != *$'\n'* ]] && [ -n "${requested_cmd% }" ] ||
      die "record: $run did not request an owed-run command"
    request_cover "$requested_cmd"
    case $? in
      0) ;;
      1)
        printf '%s\n' "$me: recorded nothing (ineligible leg: $run did not request an owed-run command: '${requested_cmd% }'${cap_why:+; $cap_why})"
        return 0 ;;
      *) die "record: cannot read the default run caps in tools/per-test-cap.sh" ;;
    esac
    requested_cover=$cover
  fi
  c=$(sed -n 1p "$run/cmd" 2>/dev/null) c=${c% }
  cmd_cover "$c" || die "record: $run ran '$c', none of the forms a record covers (tools/owed-run.sh's header)"
  host=$(hostname -s 2>/dev/null || hostname)
  if [ -n "$leg_record" ]; then
    [ "$cover" = "$requested_cover" ] || die "record: $run does not cover the fleet leg's requested targets"
    # Integration runs at merged heads owe no record and can leave a ref that no PR will prune.
    if on_record_master "$h"; then
      printf '%s\n' "$me: recorded nothing (head is on master at $OWED_RUN_URL)"
      return 0
    fi
    valid_host "$host" || die "record: cannot use '$host' as a leg writer hostname"
    writer=leg:$host
  fi
  line=$(run_line "$h" "$writer" "$host:$run" "$c")
  if [ "$print" = 1 ]; then printf '%s\n' "$line"; else publish "$h" "$line"; fi
}

linux_shell_last_pointer() {
  local base wt key target_root=${1:-$root}
  base=${OCANNL_TOOL_TEST_RUNS:-${HOME:-}/.ocannl-test-runs}
  [ -n "$base" ] && [ "$base" != "/.ocannl-test-runs" ] || return 1
  case $base in /*) ;; *) base=$target_root/$base ;; esac
  wt=$(CDPATH= cd -- "$target_root" && pwd -P) || return 1
  key="$(basename -- "$wt" | tr -c 'A-Za-z0-9' '_')$(printf %s "$wt" | cksum | awk '{print $1}')"
  printf '%s/linux-shell-last-%s\n' "$base" "$key"
}

record_linux_shell() {
  local run=$1 print=$2 leg_record=${3-} observed_head=${4-}
  local requested_targets h os_val targets host line checkout writer=record
  [ -d "$run" ] || die "record: no receipt directory $run"
  [ "$(cat "$run/kind" 2>/dev/null)" = linux-shell ] || die "record: $run is not a linux-shell receipt"
  if [ -n "$leg_record" ]; then
    cmp -s "$run/fleet-leg-run-record" <(printf '%s\n' "$leg_record") ||
      die "record: $run does not match this fleet leg's run record"
    requested_targets=$(cat "$run/fleet-leg-targets" 2>/dev/null) &&
      [[ $requested_targets != *$'\n'* ]] && linux_targets_cover "$requested_targets" ||
      die "record: $run did not request valid linux-shell targets"
  fi
  [ -f "$run/exit" ] || die "record: $run has no exit status: it has not finished"
  [ "$(cat "$run/exit")" = 0 ] || die "record: $run exited $(cat "$run/exit"), not 0"
  [ -f "$run/dirty" ] || die "record: $run recorded no checkout state"
  [ ! -s "$run/dirty" ] || die "record: $run ran a dirty checkout"
  os_val=$(sed -n 1p "$run/os" 2>/dev/null)
  [ "$os_val" = Linux ] || die "record: $run ran on '$os_val', not Linux"
  h=$(sed -n 1p "$run/head" 2>/dev/null)
  is_sha "$h" || die "record: $run recorded no head commit"
  targets=$(cat "$run/targets" 2>/dev/null)
  [[ $targets != *$'\n'* ]] && linux_targets_cover "$targets" ||
    die "record: $run recorded invalid linux-shell targets '$targets'"
  host=$(hostname -s 2>/dev/null || hostname)
  if [ -n "$leg_record" ]; then
    [ "$targets" = "$requested_targets" ] || die "record: $run targets do not match the fleet leg's requested targets"
    [ "$h" = "$observed_head" ] || die "record: $run is for a different head than the fleet leg observed"
    [ "$h" = "$(git -C "$root" rev-parse HEAD)" ] || die "record: $run is for a different head"
    checkout=$(git -C "$root" status --porcelain --untracked-files=all --ignore-submodules=none) ||
      die "record: could not read the fleet worktree's checkout state"
    [ -z "$checkout" ] || die "record: the fleet worktree is dirty"
    if on_record_master "$h"; then
      printf '%s\n' "$me: recorded nothing (head is on master at $OWED_RUN_URL)"
      return 0
    fi
    valid_host "$host" || die "record: cannot use '$host' as a leg writer hostname"
    writer=leg:$host
  fi
  line=$(linux_shell_line "$h" "$writer" "$host:$run" "$targets")
  if [ "$print" = 1 ]; then printf '%s\n' "$line"; else publish "$h" "$line"; fi
}

is_pos_int() {
  case $1 in '' | *[!0-9]* | 0 | 0?*) return 1 ;; esac
}

valid_github_repo() {
  local LC_ALL=C owner name
  case $1 in
    */*/* | */ | /* | '' | *[!A-Za-z0-9_./-]*) return 1 ;;
    */*) ;;
    *) return 1 ;;
  esac
  owner=${1%%/*} name=${1#*/}
  [ "$owner" != . ] && [ "$owner" != .. ] && [ "$name" != . ] && [ "$name" != .. ]
}

github_repo_of_url() {
  local u=$1 repo=
  case $u in
    https://github.com/*) repo=${u#https://github.com/} ;;
    git@github.com:*) repo=${u#git@github.com:} ;;
    ssh://git@github.com/*) repo=${u#ssh://git@github.com/} ;;
    *) return 1 ;;
  esac
  repo=${repo%.git}
  valid_github_repo "$repo" || return 1
  printf '%s\n' "$repo"
}

parse_pr_header() {
  local line=$1 rest tok
  ph_num= ph_merged= ph_head= ph_merge= ph_base=
  case $line in
    *$'\t'* | *$'\r'* | *$'\n'*) return 1 ;;
    'pr '*' merged='*' head='*' merge='*' base='*) ;;
    *) return 1 ;;
  esac
  rest=${line#'pr '}
  ph_num=${rest%% *} rest=${rest#"$ph_num "}
  is_pos_int "$ph_num" || return 1
  case $rest in 'merged='*' '*) ;; *) return 1 ;; esac
  tok=${rest%% *} rest=${rest#"$tok "}
  ph_merged=${tok#'merged='}
  case $ph_merged in true | false) ;; *) return 1 ;; esac
  case $rest in 'head='*' '*) ;; *) return 1 ;; esac
  tok=${rest%% *} rest=${rest#"$tok "}
  ph_head=${tok#'head='}
  [ "$ph_head" = none ] || is_sha "$ph_head" || return 1
  case $rest in 'merge='*' '*) ;; *) return 1 ;; esac
  tok=${rest%% *} rest=${rest#"$tok "}
  ph_merge=${tok#'merge='}
  [ "$ph_merge" = none ] || is_sha "$ph_merge" || return 1
  case $rest in 'base='*) ;; *) return 1 ;; esac
  ph_base=${rest#'base='}
  case $ph_base in '' | *' '*) return 1 ;; esac
}

pr_lookup_init() {
  local action=${1:-prune}
  local gh_repo
  pr_lookup_cmd=${OCANNL_TOOL_OWED_RUN_PR_LOOKUP:-}
  pr_lookup_owner= pr_lookup_repo=
  if [ -n "$pr_lookup_cmd" ]; then
    case $pr_lookup_cmd in *$'\n'*) die "$action: OCANNL_TOOL_OWED_RUN_PR_LOOKUP must be a single line" ;; esac
    [ -x "$pr_lookup_cmd" ] && [ ! -d "$pr_lookup_cmd" ] ||
      die "$action: OCANNL_TOOL_OWED_RUN_PR_LOOKUP is not an executable file: $pr_lookup_cmd"
    return 0
  fi
  gh_repo=$(github_repo_of_url "$OWED_RUN_URL") ||
    die "$action: cannot derive GitHub owner/repo from $OWED_RUN_URL (set OCANNL_TOOL_OWED_RUN_PR_LOOKUP to override)"
  pr_lookup_owner=${gh_repo%%/*}
  pr_lookup_repo=${gh_repo#*/}
  command -v gh >/dev/null 2>&1 ||
    die "$action: 'gh' is required for PR lookup (or set OCANNL_TOOL_OWED_RUN_PR_LOOKUP)"
}

pr_lookup() {
  local sub=$1 q jq_expr
  ensure_scratch
  if [ -n "$pr_lookup_cmd" ]; then
    LC_ALL=C bounded read "$pr_lookup_cmd" "$@" >"$_owed_scratch/lookup.out" 2>"$_owed_scratch/lookup.err"
    return $?
  fi
  case $sub in
    resolve-head)
      q='query($owner:String!, $repo:String!, $sha:GitObjectID!, $endCursor:String) {
        repository(owner:$owner, name:$repo) {
          object(oid:$sha) {
            ... on Commit {
              associatedPullRequests(first:100, after:$endCursor) {
                pageInfo { hasNextPage endCursor }
                nodes {
                  number
                  merged
                  headRefOid
                  baseRefName
                  mergeCommit { oid }
                }
              }
            }
          }
        }
      }'
      jq_expr='.data.repository.object.associatedPullRequests.nodes[]? | select(. != null) | "pr " + (.number|tostring) + " merged=" + (.merged|tostring) + " head=" + (.headRefOid // "none") + " merge=" + (.mergeCommit.oid // "none") + " base=" + (.baseRefName // "none")'
      LC_ALL=C bounded read gh api graphql --hostname github.com --paginate \
        -f owner="$pr_lookup_owner" -f repo="$pr_lookup_repo" -f sha="$2" \
        -f query="$q" --jq "$jq_expr" >"$_owed_scratch/lookup.out" 2>"$_owed_scratch/lookup.err" ;;
    pr-info)
      q='query($owner:String!, $repo:String!, $pr:Int!, $endCursor:String) {
        repository(owner:$owner, name:$repo) {
          pullRequest(number:$pr) {
            number
            merged
            headRefOid
            baseRefName
            mergeCommit { oid }
            timelineItems(first:100, after:$endCursor, itemTypes:[HEAD_REF_FORCE_PUSHED_EVENT, PULL_REQUEST_COMMIT]) {
              pageInfo { hasNextPage endCursor }
              nodes {
                __typename
                ... on HeadRefForcePushedEvent {
                  beforeCommit { oid }
                  afterCommit { oid }
                }
                ... on PullRequestCommit {
                  commit { oid }
                }
              }
            }
          }
        }
      }'
      jq_expr='.data.repository.pullRequest | if . == null then "not-found" else ("pr " + (.number|tostring) + " merged=" + (.merged|tostring) + " head=" + (.headRefOid // "none") + " merge=" + (.mergeCommit.oid // "none") + " base=" + (.baseRefName // "none")), (.timelineItems.nodes[]? | select(. != null) | if .__typename == "HeadRefForcePushedEvent" then ((.beforeCommit.oid // empty | "force-push-before " + .), (.afterCommit.oid // empty | "force-push-after " + .)) elif .__typename == "PullRequestCommit" then (.commit.oid // empty | "pr-commit " + .) else empty end) end'
      LC_ALL=C bounded read gh api graphql --hostname github.com --paginate \
        -f owner="$pr_lookup_owner" -f repo="$pr_lookup_repo" -F pr="$2" \
        -f query="$q" --jq "$jq_expr" >"$_owed_scratch/lookup.out" 2>"$_owed_scratch/lookup.err" ;;
    open-pr-heads)
      q='query($owner:String!, $repo:String!, $endCursor:String) {
        repository(owner:$owner, name:$repo) {
          pullRequests(first:100, states:[OPEN], after:$endCursor) {
            pageInfo { hasNextPage endCursor }
            nodes { headRefOid }
          }
        }
      }'
      LC_ALL=C bounded read gh api graphql --hostname github.com --paginate \
        -f owner="$pr_lookup_owner" -f repo="$pr_lookup_repo" \
        -f query="$q" --jq '.data.repository.pullRequests.nodes[]? | select(. != null) | .headRefOid // empty | "open-head " + .' \
        >"$_owed_scratch/lookup.out" 2>"$_owed_scratch/lookup.err" ;;
    list-info)
      if [ "$2" = commit ]; then
        q='query($owner:String!, $repo:String!, $sha:GitObjectID!) {
          repository(owner:$owner, name:$repo) {
            object(oid:$sha) { ... on Commit { committedDate message } }
          }
        }'
        jq_expr='.data.repository
          | if type != "object" or (has("object") | not) then error("missing commit lookup result")
            elif .object == null then "missing"
            elif (.object.committedDate | type) != "string" or (.object.message | type) != "string"
              then error("malformed commit metadata")
            else "date " + .object.committedDate,
              "subject " + (.object.message | sub("^([ \t\r]*\n)+"; "") | split("\n")
                | map(sub("[ \t\r]+$"; "")) | .[:(index("") // length)] | join(" ") | gsub("[[:cntrl:]]"; " "))
            end'
        LC_ALL=C bounded read gh api graphql --hostname github.com \
          -f owner="$pr_lookup_owner" -f repo="$pr_lookup_repo" -f sha="$3" \
          -f query="$q" --jq "$jq_expr" >"$_owed_scratch/lookup.out" 2>"$_owed_scratch/lookup.err"
        return $?
      fi
      local fields next_cursor='' page_args=() cursor_expr pr_expr pr_arg='' header_expr=''
      fields='
            nodes {
              __typename
              ... on HeadRefForcePushedEvent { beforeCommit { oid } afterCommit { oid } }
              ... on PullRequestCommit { commit { oid } }
            }'
      # A long timeline is paginated on its own, using the same fields and response decoder.
      if [ $# = 3 ]; then
        pr_arg=$3
        q='query($owner:String!, $repo:String!, $pr:Int!, $endCursor:String) {
            repository(owner:$owner, name:$repo) {
              pullRequest(number:$pr) {
                number state headRefOid
                timelineItems(first:100, after:$endCursor, itemTypes:[HEAD_REF_FORCE_PUSHED_EVENT, PULL_REQUEST_COMMIT]) {
                  pageInfo { hasNextPage endCursor }
                  '"$fields"'
                }
              }
            }
          }'
        cursor_expr='.data.repository.pullRequest.timelineItems'
        pr_expr='.data.repository.pullRequest'
        header_expr='("pr \($pr.number) \($pr.state) \($pr.headRefOid | sha)"),'
      else
        q='query($owner:String!, $repo:String!, $endCursor:String) {
            repository(owner:$owner, name:$repo) {
              pullRequests(first:100, after:$endCursor) {
                pageInfo { hasNextPage endCursor }
                nodes {
                  number state headRefOid
                  timelineItems(first:100, itemTypes:[HEAD_REF_FORCE_PUSHED_EVENT, PULL_REQUEST_COMMIT]) {
                    timelinePage: pageInfo { hasNextPage endCursor }
                    '"$fields"'
                  }
                }
              }
            }
          }'
        cursor_expr='.data.repository.pullRequests'
        pr_expr='.data.repository.pullRequests.nodes[]'
      fi
      # Limit output to the requested refs, but validate every page before accepting it.
      local wanted
      wanted=$(awk '{ printf "%s\"%s\"", sep, $2; sep="," }' "$_owed_scratch/owed-refs") || return 2
      jq_expr='
          def sha: if type == "string" and test("^[0-9a-f]{40}$") then . else error("malformed commit OID") end;
          def connection($page):
            if (.nodes | type) == "array" and ($page.hasNextPage | type) == "boolean"
              and (if $page.hasNextPage then ($page.endCursor | type) == "string" and $page.endCursor != "" else true end)
            then . else error("malformed PR connection") end;
          (('"$cursor_expr"') | connection(.pageInfo).pageInfo |
            if .hasNextPage then "cursor " + .endCursor else "done" end),
          (['"$wanted"'] as $wanted | ('"$pr_expr"') as $pr
          | if ($pr.number | type) != "number" or
               ($pr.state != "OPEN" and $pr.state != "MERGED" and $pr.state != "CLOSED")
            then error("malformed PR header") else . end
          | def match($kind): . as $oid | select($wanted | index($oid))
              | "match \($oid) \($pr.number) \($pr.state) \($kind)";
            '"$header_expr"'
            ($pr.headRefOid | sha | match("head")),
            ($pr.timelineItems | connection(.timelinePage // .pageInfo)
              | (.nodes[] | if .__typename == "PullRequestCommit" then .commit.oid | sha
                elif .__typename == "HeadRefForcePushedEvent" then
                  if has("beforeCommit") and has("afterCommit") then
                    (.beforeCommit, .afterCommit) | select(. != null) | .oid | sha
                  else error("malformed force-push event") end
                else error("malformed PR timeline item") end | select(. != $pr.headRefOid) | match("earlier")),
                (select(.timelinePage.hasNextPage == true) | "more \($pr.number)")))'
      : >"$_owed_scratch/lookup.out"
      local page_header previous_cursor pr_header='' page_pr
      # Bound each request independently: the full inventory can take longer than FETCH_CAP.
      while :; do
        page_args=(-f "owner=$pr_lookup_owner" -f "repo=$pr_lookup_repo")
        [ -z "${pr_arg:-}" ] || page_args+=(-F "pr=$pr_arg")
        [ -z "$next_cursor" ] || page_args+=(-f "endCursor=$next_cursor")
        LC_ALL=C bounded read gh api graphql --hostname github.com "${page_args[@]}" \
          -f query="$q" --jq "$jq_expr" >"$_owed_scratch/lookup.page" 2>"$_owed_scratch/lookup.err" || return $?
        {
          IFS= read -r page_header || return 2
          if [ -n "$pr_arg" ]; then
            IFS= read -r page_pr || return 2
            case $page_pr in "pr $pr_arg "*) ;; *) return 2 ;; esac
            [ -z "$pr_header" ] || [ "$pr_header" = "$page_pr" ] || {
              printf 'inconsistent header across timeline pages for PR #%s\n' "$pr_arg" >"$_owed_scratch/lookup.err"
              return 2
            }
            pr_header=$page_pr
          fi
          cat >>"$_owed_scratch/lookup.out" || return 2
        } <"$_owed_scratch/lookup.page"
        previous_cursor=$next_cursor
        case $page_header in
          done) return 0 ;;
          'cursor '?*) next_cursor=${page_header#'cursor '} ;;
          *) return 2 ;;
        esac
        [ "$previous_cursor" != "$next_cursor" ] || return 2
      done ;;
    *) die "prune: internal error: unknown lookup '$sub'" ;;
  esac
}

add_prune_cand() {
  case $prune_seen_cand in *" $1 "*) return 0 ;; esac
  prune_seen_cand="$prune_seen_cand$1 "
  prune_cand_list+=("$1")
}

# load_remote_owed_refs: lists refs/owed-runs/* on OWED_RUN_URL into $_owed_scratch/owed-refs
# (`<oid> <head>` per line) and populates space-padded `remote_owed` for membership checks.
load_remote_owed_refs() {
  local action=${1:-prune}
  local oid sha
  remote_owed=' '
  ensure_scratch
  rgit ls-remote "$OWED_RUN_URL" 'refs/owed-runs/*' >"$_owed_scratch/out" 2>"$_owed_scratch/err" ||
    die "$action: could not list refs/owed-runs on $OWED_RUN_URL"
  awk '$2 ~ /^refs\/owed-runs\// { sub("^refs/owed-runs/", "", $2); print $1, $2 }' "$_owed_scratch/out" >"$_owed_scratch/owed-refs"
  while IFS=' ' read -r oid sha || [ -n "${oid:-}${sha:-}" ]; do
    if ! is_sha "$oid" || ! is_sha "$sha"; then
      [ "$action" != list ] || die "list: malformed owed-run ref '$sha'"
      continue
    fi
    remote_owed="$remote_owed$sha "
  done <"$_owed_scratch/owed-refs"
}

list_lookup() {
  local rc=0
  pr_lookup list-info "$@" || rc=$?
  if [ "$rc" != 0 ]; then
    cat "$_owed_scratch/lookup.err" >&2
    die "list: lookup failed for $* (exit $rc)"
  fi
}

list_pr_matches() {
  local requested=${1:-} line sha number state relation rank
  local match_re='^match ([0-9a-f]{40}) ([1-9][0-9]*) (OPEN|MERGED|CLOSED) (head|earlier)$'
  local more_re='^more ([1-9][0-9]*)$'
  while IFS= read -r line || [ -n "$line" ]; do
    if [[ $line =~ $match_re ]]; then
      sha=${BASH_REMATCH[1]} number=${BASH_REMATCH[2]}
      state=${BASH_REMATCH[3]} relation=${BASH_REMATCH[4]}
      [ -z "$requested" ] || [ "$requested" = "$number" ] ||
        die "list: lookup returned PR #$number for requested PR #$requested"
      case $remote_owed in
        *" $sha "*) ;;
        *) die "list: lookup returned unrequested commit $sha" ;;
      esac
      case $state in OPEN) rank=0 ;; MERGED) rank=2 ;; CLOSED) rank=4 ;; esac
      [ "$relation" = head ] || rank=$((rank + 1))
      printf '%s %s %s %s %s\n' "$sha" "$rank" "$number" "$state" "$relation" >>"$_owed_scratch/matches"
    elif [ -z "$requested" ] && [[ $line =~ $more_re ]]; then
      printf '%s\n' "${BASH_REMATCH[1]}" >>"$_owed_scratch/more"
    else
      die "list: malformed PR lookup line: $line"
    fi
  done <"$_owed_scratch/lookup.out"
}

list_commit_details() {
  local h=$1 details subject date age
  if git -C "$root" cat-file -e "$h^{commit}" 2>/dev/null; then
    details=$(TZ=UTC git -C "$root" show -s --no-show-signature --no-notes \
      --date=format-local:%Y-%m-%dT%H:%M:%SZ --format='date %cd%nsubject %s' "$h") ||
      die "list: could not read commit $h"
  else
    list_lookup commit "$h"
    details=$(cat "$_owed_scratch/lookup.out")
  fi
  if [ "$details" = missing ]; then
    printf 'unknown\tunknown\tunknown'
    return
  fi
  local details_re=$'^date ([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z)\nsubject ([^\n]*)$'
  [[ $details =~ $details_re ]] || die "list: malformed commit metadata for $h"
  date=${BASH_REMATCH[1]} subject=${BASH_REMATCH[2]}
  age=$(perl -MTime::Local=timegm -e '
    my ($year, $month, $day, $hour, $min, $sec) = split /[-T:Z]/, shift;
    my $seconds = time - timegm($sec, $min, $hour, $day, $month - 1, $year);
    printf "%dd", $seconds > 0 ? int($seconds / 86400) : 0;
  ' "$date") || die "list: invalid commit time for $h"
  subject=$(printf '%s' "$subject" | LC_ALL=C tr '\000-\037\177' ' ')
  printf '%s\t%s\t%s' "$date" "$age" "${subject:-unknown}"
}

list_records() {
  local tip shallow oid h anc_rc class number state relation pr details
  load_remote_owed_refs list
  [ -s "$_owed_scratch/owed-refs" ] || return 0
  shallow=$(git -C "$root" rev-parse --is-shallow-repository) ||
    die "list: could not determine whether $root is a shallow clone"
  [ "$shallow" = false ] || die "list: cannot verify master ancestry in a shallow clone"
  pr_lookup_init list
  : >"$_owed_scratch/matches"
  : >"$_owed_scratch/more"
  list_lookup prs
  list_pr_matches
  if [ -s "$_owed_scratch/more" ]; then
    # The complete lookup replaces the first-page observations for each of these PRs.
    awk 'NR == FNR { more[$1]; next } !($3 in more)' "$_owed_scratch/more" "$_owed_scratch/matches" \
      >"$_owed_scratch/complete-matches" &&
      mv -- "$_owed_scratch/complete-matches" "$_owed_scratch/matches" ||
      die "list: could not discard partial PR matches"
    while IFS= read -r number; do
      list_lookup prs "$number"
      list_pr_matches "$number"
    done <"$_owed_scratch/more"
  fi
  LC_ALL=C sort -k1,1 -k2,2n -k3,3n "$_owed_scratch/matches" >"$_owed_scratch/ranked" ||
    die "list: could not sort PR matches"

  # A PR can merge during the inventory walk. Give master precedence at the later tip.
  remote_ref refs/heads/master || die "list: could not read master from $OWED_RUN_URL"
  tip=$remote_sha
  is_sha "$tip" || die "list: $OWED_RUN_URL has no master"
  # Fetch the observed tip by OID so a move of the branch cannot change the comparison.
  fetch_objects "$tip" || die "list: could not fetch master at $tip from $OWED_RUN_URL"

  : >"$_owed_scratch/rows"
  while read -r oid h; do
    read -r number state relation <<<"$(awk -v h="$h" '$1 == h { print $3, $4, $5; exit }' "$_owed_scratch/ranked")"
    pr=-
    [ -z "$number" ] || pr="#$number/$relation"
    case $state in
      OPEN) class=open-pr ;;
      MERGED) class=superseded ;;
      *) class=unattached ;;
    esac
    if git -C "$root" cat-file -e "$h^{commit}" 2>/dev/null; then
      anc_rc=0
      head_on_master "$h" "$tip" || anc_rc=$?
      case $anc_rc in
        0) class=on-master ;;
        1) ;;
        *) die "list: could not compare $h with master at $tip (exit $anc_rc)" ;;
      esac
    fi
    details=$(list_commit_details "$h") || exit $?
    printf '%s\t%s\t%s\t%s\n' "$class" "$h" "$pr" "$details" >>"$_owed_scratch/rows"
  done <"$_owed_scratch/owed-refs"
  LC_ALL=C sort "$_owed_scratch/rows"
}

# queue_prune_del HEAD / push_prune_dels FORM: shared leased-delete helpers for positional/master-reachable
# prune and prune_superseded (gh-ocannl-3068). Every delete is leased against the OID read by
# load_remote_owed_refs so a concurrently replaced record survives and the push exits 2.
queue_prune_del() {
  local h=$1 oid
  oid=$(awk -v h="$h" '$2 == h { print $1; exit }' "$_owed_scratch/owed-refs")
  is_sha "$oid" || die "prune: could not read observed OID for refs/owed-runs/$h"
  prune_leases+=("--force-with-lease=refs/owed-runs/$h:$oid")
  prune_dels+=(":refs/owed-runs/$h")
  prune_del_heads+=("$h")
}

push_prune_dels() {
  [ ${#prune_dels[@]} -gt 0 ] || return 0
  bounded push git -C "$root" push --quiet "${prune_leases[@]}" "$OWED_RUN_URL" "${prune_dels[@]}" ||
    die "prune: the delete push to $OWED_RUN_URL failed ($1)"
}

prune_superseded() {
  local dry_run=$1 superseded_by=$2 pr_num=$3
  local tip rc line kind_tok sha h
  local match_merged='' match_unmerged='' match_count=0
  local pr_header='' pr_merged='' pr_head='' pr_merge='' pr_base_ref=''
  local fp_tips=() pr_commits=() open_heads=' '
  prune_dels=()
  prune_leases=()
  prune_del_heads=()
  remote_owed=' '
  prune_cand_list=()
  prune_seen_cand=' '

  local shallow anc_rc
  shallow=$(git -C "$root" rev-parse --is-shallow-repository 2>/dev/null) ||
    die "prune: could not determine whether $root is a shallow clone"
  [ "$shallow" = false ] || die "prune: cannot verify master ancestry in a shallow clone"
  pr_lookup_init
  ensure_scratch

  if [ -n "$superseded_by" ]; then
    rc=0
    pr_lookup resolve-head "$superseded_by" || rc=$?
    if [ "$rc" != 0 ]; then
      cat "$_owed_scratch/lookup.err" >&2 2>/dev/null || true
      die "prune: PR lookup failed for commit ${superseded_by:0:8} (exit $rc)"
    fi
    while IFS= read -r line || [ -n "$line" ]; do
      [ -n "$line" ] || continue
      parse_pr_header "$line" || die "prune: malformed resolve-head line from PR lookup: $line"
      if [ "$ph_head" = "$superseded_by" ] || [ "$ph_merge" = "$superseded_by" ]; then
        if [ "$ph_merged" = true ]; then
          case " $match_merged " in
            *" $ph_num "*) ;;
            *) match_merged="${match_merged:+$match_merged }$ph_num"; match_count=$((match_count + 1)) ;;
          esac
        else
          case " $match_unmerged " in
            *" $ph_num "*) ;;
            *) match_unmerged="${match_unmerged:+$match_unmerged }$ph_num" ;;
          esac
        fi
      fi
    done <"$_owed_scratch/lookup.out"
    if [ "$match_count" -gt 1 ]; then
      die "prune: multiple merged PRs match ${superseded_by:0:8} ($match_merged); pass --pr N"
    elif [ "$match_count" = 0 ]; then
      if [ -n "$match_unmerged" ]; then
        die "prune: PR #$match_unmerged matching ${superseded_by:0:8} is not merged"
      fi
      die "prune: no merged PR has head or merge commit ${superseded_by:0:8}"
    fi
    pr_num=$match_merged
  fi

  # Ship-pr confirms the merge through REST. GraphQL may still report merged=false
  # for that PR, so give a valid unmerged answer one retry when called by number.
  local attempt
  for attempt in 1 2; do
    pr_header=
    fp_tips=()
    pr_commits=()
    rc=0
    pr_lookup pr-info "$pr_num" || rc=$?
    if [ "$rc" != 0 ]; then
      cat "$_owed_scratch/lookup.err" >&2 2>/dev/null || true
      die "prune: could not read PR #$pr_num (exit $rc)"
    fi
    while IFS= read -r line || [ -n "$line" ]; do
      [ -n "$line" ] || continue
      case $line in
        'pr '*)
          parse_pr_header "$line" || die "prune: malformed pr-info line: $line"
          [ "$ph_num" = "$pr_num" ] || die "prune: pr-info returned PR #$ph_num for requested PR #$pr_num"
          if [ -z "$pr_header" ]; then
            pr_header=$line
            pr_merged=$ph_merged
            pr_head=$ph_head
            pr_merge=$ph_merge
            pr_base_ref=$ph_base
          elif [ "$line" != "$pr_header" ]; then
            die "prune: inconsistent pr-info header across pages for PR #$pr_num"
          fi ;;
        'force-push-before '* | 'force-push-after '*)
          kind_tok=${line%% *}
          sha=${line#"$kind_tok "}
          is_sha "$sha" || die "prune: malformed pr-info line: $line"
          fp_tips+=("$sha") ;;
        'pr-commit '*)
          sha=${line#'pr-commit '}
          is_sha "$sha" || die "prune: malformed pr-info line: $line"
          pr_commits+=("$sha") ;;
        not-found)
          die "prune: PR #$pr_num not found" ;;
        *) die "prune: malformed pr-info line: $line" ;;
      esac
    done <"$_owed_scratch/lookup.out"

    [ -n "$pr_header" ] || die "prune: PR #$pr_num not found"
    [ "$pr_merged" = false ] && [ -z "$superseded_by" ] && [ "$attempt" = 1 ] || break
    sleep 2
  done
  [ "$pr_merged" = true ] || die "prune: PR #$pr_num is not merged"
  is_sha "$pr_head" || die "prune: PR #$pr_num has no valid head SHA"
  if [ -n "$superseded_by" ] && [ "$superseded_by" != "$pr_head" ] && [ "$superseded_by" != "$pr_merge" ]; then
    die "prune: PR #$pr_num head (${pr_head:0:8}) and merge (${pr_merge:0:8}) do not match ${superseded_by:0:8}"
  fi
  [ "$pr_base_ref" = master ] ||
    die "prune: PR #$pr_num targeted base '$pr_base_ref', not 'master'"
  is_sha "$pr_merge" ||
    die "prune: PR #$pr_num has no merge commit on master"

  # Candidates are strictly the PR's GitHub timeline commits (no git rev-list ancestry walk).
  if [ ${#fp_tips[@]} -gt 0 ]; then
    for sha in "${fp_tips[@]}"; do
      add_prune_cand "$sha"
    done
  fi
  if [ ${#pr_commits[@]} -gt 0 ]; then
    for sha in "${pr_commits[@]}"; do
      add_prune_cand "$sha"
    done
  fi
  add_prune_cand "$pr_head"

  # Load remote ref OIDs, snapshot open PR heads, and read/fetch master once afterwards so the
  # same tip validates both PR merge reachability and candidate master protection.
  load_remote_owed_refs
  rc=0
  pr_lookup open-pr-heads || rc=$?
  if [ "$rc" != 0 ]; then
    cat "$_owed_scratch/lookup.err" >&2 2>/dev/null || true
    die "prune: could not list open PR heads (exit $rc)"
  fi
  while IFS= read -r line || [ -n "$line" ]; do
    [ -n "$line" ] || continue
    case $line in
      'open-head '*)
        sha=${line#'open-head '}
        is_sha "$sha" || die "prune: malformed open-pr-heads line: $line"
        open_heads="$open_heads$sha " ;;
      *) die "prune: malformed open-pr-heads line: $line" ;;
    esac
  done <"$_owed_scratch/lookup.out"

  remote_ref refs/heads/master || die "prune: could not read $OWED_RUN_URL"
  tip=$remote_sha
  is_sha "$tip" || die "prune: $OWED_RUN_URL has no master"
  fetch_objects refs/heads/master || die "prune: could not fetch master from $OWED_RUN_URL"

  if ! git -C "$root" cat-file -e "$pr_merge^{commit}" 2>/dev/null; then
    die "prune: PR #$pr_num merge commit ${pr_merge:0:8} is not on master at ${tip:0:8}"
  fi
  anc_rc=0
  head_on_master "$pr_merge" "$tip" || anc_rc=$?
  if [ "$anc_rc" = 1 ]; then
    die "prune: PR #$pr_num merge commit ${pr_merge:0:8} is not on master at ${tip:0:8}"
  elif [ "$anc_rc" != 0 ]; then
    die "prune: could not compare merge commit ${pr_merge:0:8} with master at ${tip:0:8} (exit $anc_rc)"
  fi

  if [ ${#prune_cand_list[@]} -gt 0 ]; then
    for h in "${prune_cand_list[@]}"; do
      case $remote_owed in *" $h "*) ;; *) continue ;; esac
      if [ "$h" = "$pr_head" ] || [ "$h" = "$pr_merge" ] ||
         { [ -n "$superseded_by" ] && [ "$h" = "$superseded_by" ]; }; then
        echo "$me: kept refs/owed-runs/$h: ${h:0:8} is the merged head of PR #$pr_num"
        continue
      fi
      if git -C "$root" cat-file -e "$h^{commit}" 2>/dev/null; then
        anc_rc=0
        head_on_master "$h" "$tip" || anc_rc=$?
        if [ "$anc_rc" = 0 ]; then
          echo "$me: kept refs/owed-runs/$h: ${h:0:8} is on master at ${tip:0:8}"
          continue
        elif [ "$anc_rc" != 1 ]; then
          die "prune: could not compare ${h:0:8} with master at ${tip:0:8} (exit $anc_rc)"
        fi
      fi
      case $open_heads in
        *" $h "*)
          echo "$me: kept refs/owed-runs/$h: ${h:0:8} is the current head of an open PR"
          continue ;;
      esac
      queue_prune_del "$h"
    done
  fi

  if [ "$dry_run" = 1 ]; then
    if [ ${#prune_del_heads[@]} -gt 0 ]; then
      for h in "${prune_del_heads[@]}"; do
        echo "$me: dry-run: would prune refs/owed-runs/$h (superseded by PR #$pr_num)"
      done
    fi
    echo "$me: dry-run: would prune ${#prune_dels[@]} superseded record(s) of PR #$pr_num on $OWED_RUN_URL"
    return 0
  fi
  if [ -n "$superseded_by" ]; then
    push_prune_dels "prune --superseded-by $superseded_by"
  else
    push_prune_dels "prune --pr $pr_num"
  fi
  echo "$me: pruned ${#prune_dels[@]} superseded record(s) of PR #$pr_num on $OWED_RUN_URL"
}

verb=${1-}
[ $# -gt 0 ] && shift
case $verb in
  url) printf '%s\n' "$OWED_RUN_URL" ;;
  valid-target)
    [ $# -ge 2 ] || die "valid-target: expected --member|--alias VALUE..."
    mode=$1
    shift
    for val do
      case $mode in
        --member) valid_harness_member "$val" || exit 1 ;;
        --alias) valid_runtest_alias "$val" || exit 1 ;;
        *) die "valid-target: unknown mode '$mode'" ;;
      esac
    done ;;
  linux-shell-pointer)
    [ $# -le 1 ] || die "linux-shell-pointer: at most one WORKTREE"
    linux_shell_last_pointer "${1:-$root}" || die "linux-shell-pointer: cannot determine receipt pointer (set HOME or OCANNL_TOOL_TEST_RUNS)" ;;
  preflight)
    [ $# -gt 0 ] || die "preflight: expected run --expect-backend cc [--cap N] DUNE_ARGS..."
    # DUNE_ARGS are required though `run` defaults them to `runtest`: tools/test-run.sh binds no
    # creditable request to a leg that leaves them out (its `fleet_leg_cmd`).
    if [ $# -lt 4 ] || [ "$1" != run ] || [ "$2" != --expect-backend ] || [ "$3" != cc ]; then
      printf '%s\n' "$me: preflight: use the spaced 'run --expect-backend cc [--cap N] DUNE_ARGS...' form" >&2
      exit 1
    fi
    shift 3
    request_cover "$(printf '%q ' "$@")"
    rc=$?
    [ "$rc" -lt 2 ] || die "preflight: cannot read the default run caps in tools/per-test-cap.sh"
    if [ "$rc" != 0 ]; then
      if [ -n "$cap_why" ]; then
        printf '%s\n' "$me: preflight: $cap_why." >&2
      elif [ -n "$directory_slow" ]; then
        printf "%s\n" "$me: preflight: $directory_slow is ineligible. Use @slow or explicit ${directory_slow}-NAME aliases." >&2
      else
        printf '%s\n' "$me: preflight: ineligible Dune arguments. See the FULL, TRAIN and SLOW forms in tools/owed-run.sh --help." >&2
      fi
      exit 1
    fi
    printf '%s\n' "$cover" ;;
  cmd-cover)
    [ $# = 1 ] || die "cmd-cover: expected one CMD"
    cmd_cover "$1" || exit 1
    printf '%s\n' "$cover" ;;
  qualifies-receipt)
    # Used by tools/test-run.sh's register_fleet_leg_receipt to preserve a merge-gating
    # (FULL/TRAIN, including supersets with slow-) receipt when a non-gating or slow-only
    # run follows in the same fleet leg.
    [ $# = 1 ] && [ -d "$1" ] || exit 1
    [ -f "$1/exit" ] && [ "$(cat "$1/exit" 2>/dev/null)" = 0 ] || exit 1
    [ -f "$1/dirty" ] && [ ! -s "$1/dirty" ] || exit 1
    [ "$(cat "$1/expect-backend" 2>/dev/null)" = cc ] || exit 1
    [ -f "$1/fleet-leg-command" ] || exit 1
    req_cmd=$(cat "$1/fleet-leg-command" 2>/dev/null) || exit 1
    [[ $req_cmd != *$'\n'* ]] && [ -n "${req_cmd% }" ] && request_cover "$req_cmd" || exit 1
    req_cover=$cover
    eff_cmd=$(sed -n 1p "$1/cmd" 2>/dev/null) eff_cmd=${eff_cmd% }
    cmd_cover "$eff_cmd" && [ "$cover" = "$req_cover" ] || exit 1
    gating=0
    set -f
    for tok in $cover; do
      case $tok in
        runtest | train) gating=1 ;;
        @*) valid_train_alias "$tok" && gating=1 ;;
      esac
    done
    set +f
    [ "$gating" = 1 ] || exit 1 ;;
  record)
    run= print=0
    for a do
      case $a in
        --print) print=1 ;;
        -*) die "record: unknown option '$a'" ;;
        *) [ -z "$run" ] || die "record: one RUN at most"; run=$a ;;
      esac
    done
    if [ -n "$run" ] && [ -d "$run" ] && [ "$(cat "$run/kind" 2>/dev/null)" = linux-shell ]; then
      record_linux_shell "$run" "$print"
    else
      record_run "$run" "$print"
    fi ;;
  leg-record)
    [ $# = 3 ] && [[ $1 = /* ]] && [ -n "$2" ] && is_sha "$3" ||
      die "leg-record: expected an absolute leg record path, request ID and observed SHA"
    if [ -n "${FLEET_LEG_RECEIPT_DIR+x}" ]; then
      if [[ $FLEET_LEG_RECEIPT_DIR != /* ]] || [[ $FLEET_LEG_RECEIPT_DIR = *$'\n'* ]]; then
        printf '%s\n' "$me: record: FLEET_LEG_RECEIPT_DIR must be a single-line absolute path: '$FLEET_LEG_RECEIPT_DIR'"
        printf '%s\n' "$me: recorded nothing (record refused)"
      elif [ -d "$FLEET_LEG_RECEIPT_DIR" ] &&
           [ "$(cat "$FLEET_LEG_RECEIPT_DIR/kind" 2>/dev/null)" = linux-shell ]; then
        if ! ( export GIT_TERMINAL_PROMPT=0; record_linux_shell "$FLEET_LEG_RECEIPT_DIR" 0 "$1" "$3" ) </dev/null 2>&1; then
          printf '%s\n' "$me: recorded nothing (record refused)"
        fi
      else
        if ! ( export GIT_TERMINAL_PROMPT=0; record_run "$FLEET_LEG_RECEIPT_DIR" 0 "$1" "$3" ) </dev/null 2>&1; then
          printf '%s\n' "$me: recorded nothing (record refused)"
        fi
      fi
    else
      printf '%s\n' "$me: recorded nothing (no receipt registered for this leg)"
    fi ;;
  add)
    [ $# = 1 ] || die "add: one LINE"
    parse_line "$1" || die "add: not an owed-run line: $1"
    if [ "$kind" = run ]; then
      [ "$exit_/$clean/$backend" = 0/yes/cc ] && cmd_cover "$cmd" || die "add: a record no check admits: $1"
      line=$(run_line "$head" relay "$source" "$cmd")
    elif [ "$kind" = linux-shell ]; then
      [ "$exit_/$clean/$os" = 0/yes/Linux ] && linux_targets_cover "$targets" || die "add: a record no check admits: $1"
      line=$(linux_shell_line "$head" relay "$source" "$targets")
    else
      line=$(waiver_line "$head" relay "$by" "$reason")
    fi
    publish "$head" "$line" ;;
  waive)
    h= why=
    while [ $# -gt 0 ]; do
      case $1 in
        --head) h=${2-}; shift ;;
        --reason) why=${2-}; shift ;;
        *) die "waive: unknown argument '$1'" ;;
      esac
      shift
    done
    is_sha "$h" || die "waive: --head takes a full 40-hex commit"
    case $why in '' | *$'\n'*) die "waive: --reason takes one non-empty line" ;; esac
    who=$(git -C "$root" var GIT_AUTHOR_IDENT 2>/dev/null) || who=
    who=${who%% <*} who=${who:-$(id -un)} who=${who// /_}
    publish "$h" "$(waiver_line "$h" waive "$who" "$why")" ;;
  check)
    [ $# -ge 2 ] || die "usage: tools/owed-run.sh check HEAD NEED... (NEED: runtest | train | @test/training/train-NAME | slow | @<DIR>/slow-<NAME> | linux:harnesses | linux:member:<MEMBER> | linux:@<DIR>/runtest-<NAME>)"
    h=$1
    shift
    is_sha "$h" || die "check: HEAD must be a full 40-hex commit"
    for n do
      case $n in
        runtest | train | slow | linux:harnesses) ;;
        linux:member:*) valid_harness_member "${n#linux:member:}" || die "check: unknown NEED '$n'" ;;
        linux:@*) valid_runtest_alias "${n#linux:}" || die "check: unknown NEED '$n'" ;;
        @*)
          case ${n##*/} in
            train-?*) valid_train_alias "$n" || die "check: unknown NEED '$n'" ;;
            slow-?*) valid_slow_alias "$n" || die "check: unknown NEED '$n'" ;;
            *) die "check: unknown NEED '$n'" ;;
          esac ;;
        *) die "check: unknown NEED '$n'" ;;
      esac
    done
    ref=refs/owed-runs/$h
    remote_ref "$ref" || unreadable "$ref could not be read within ${FETCH_CAP}s: unreadable"
    [ -n "$remote_sha" ] || refuse "no $ref: the head has no record (missing)"
    fetch_objects "$ref" ||
      unreadable "$ref (${remote_sha:0:8}) could not be fetched within ${FETCH_CAP}s: unreadable"
    git -C "$root" cat-file -e "$remote_sha" 2>/dev/null ||
      unreadable "$ref (${remote_sha:0:8}) could not be fetched within ${FETCH_CAP}s: unreadable"
    git -C "$root" cat-file -e "$remote_sha^{commit}" 2>/dev/null ||
      refuse "$ref (${remote_sha:0:8}) is not a commit: foreign"
    [ "$(git -C "$root" rev-list --parents -n 1 "$remote_sha")" = "$remote_sha $h" ] ||
      refuse "$ref's commit is not a child of ${h:0:8} alone: foreign"
    [ "$(git -C "$root" rev-parse "$remote_sha^{tree}")" = "$(git -C "$root" rev-parse "$h^{tree}" 2>/dev/null)" ] ||
      refuse "$ref's commit carries another tree than ${h:0:8}'s: foreign"
    got=" " admitted= waived= nlines=0
    while IFS= read -r l; do
      case $l in owed-run:*) ;; *) continue ;; esac
      nlines=$((nlines + 1))
      parse_line "$l" || refuse "$ref holds a line no v1 or $SCHEMA record reads: $l"
      [ "$head" = "$h" ] || refuse "$ref holds a record of another head (${head:0:8}): foreign"
      if [ "$kind" = waiver ]; then
        waived="owed-run: admitted waiver for ${h:0:8} by $by (writer=$writer): $reason"
        continue
      fi
      [ "$exit_" = 0 ] || refuse "$ref holds a run that exited $exit_"
      [ "$clean" = yes ] || refuse "$ref holds a run of a dirty checkout"
      if [ "$kind" = linux-shell ]; then
        [ "$os" = Linux ] || refuse "$ref holds a linux-shell run on OS $os, not Linux"
        linux_targets_cover "$targets" || refuse "$ref holds invalid linux-shell targets '$targets'"
        got="$got$linux_cover "
        admitted+="owed-run: admitted linux-shell targets '$targets' for ${h:0:8} ($source, writer=$writer)"$'\n'
        continue
      fi
      [ "$backend" = cc ] || refuse "$ref holds a run on backend $backend, not cc"
      cmd_cover "$cmd" || refuse "$ref holds a run of '$cmd', which is no full, train- or slow- run (a filtered or first-tier run)"
      got="$got$cover "
      admitted+="owed-run: admitted run of '$cmd' for ${h:0:8} ($source, writer=$writer)"$'\n'
    done <<EOF
$(git -C "$root" log -1 --format=%B "$remote_sha")
EOF
    [ "$nlines" -gt 0 ] || refuse "$ref holds no record line"
    if [ -n "$waived" ]; then printf '%s\n' "$waived"; exit 0; fi
    missing=
    for n do
      case $got in *" $n "*) continue ;; esac
      case $n in
        linux:member:*) case $got in *' linux:harnesses '*) continue ;; esac ;;
        @*)
          case ${n##*/} in
            train-?*) case $got in *' train '*) continue ;; esac ;;
            slow-?*) case $got in *' slow '*) continue ;; esac ;;
          esac ;;
      esac
      missing="$missing $n"
    done
    [ -z "$missing" ] || refuse "$ref covers no run of:$missing"
    printf '%s' "$admitted" ;;
  list)
    [ $# = 0 ] || die "list: takes no arguments"
    list_records ;;
  prune)
    dry_run=0 superseded_by= pr_num=
    pos_heads=()
    while [ $# -gt 0 ]; do
      case $1 in
        --dry-run) dry_run=1 ;;
        --superseded-by)
          [ $# -ge 2 ] || die "prune: --superseded-by takes a full 40-hex commit"
          [ -z "$superseded_by" ] || die "prune: --superseded-by may be given only once"
          superseded_by=$2
          is_sha "$superseded_by" || die "prune: --superseded-by '$superseded_by' is not a full 40-hex commit"
          shift ;;
        --pr)
          [ $# -ge 2 ] || die "prune: --pr takes a positive PR number"
          [ -z "$pr_num" ] || die "prune: --pr may be given only once"
          pr_num=$2
          is_pos_int "$pr_num" || die "prune: --pr '$pr_num' is not a positive integer"
          shift ;;
        -*) die "prune: unknown option '$1'" ;;
        *) pos_heads+=("$1") ;;
      esac
      shift
    done
    if [ -n "$superseded_by" ] && [ -n "$pr_num" ]; then
      die "prune: --superseded-by and --pr are mutually exclusive"
    fi
    if { [ -n "$superseded_by" ] || [ -n "$pr_num" ]; } && [ ${#pos_heads[@]} -gt 0 ]; then
      die "prune: --superseded-by/--pr takes no positional HEAD arguments"
    fi
    if [ -n "$superseded_by" ] || [ -n "$pr_num" ]; then
      prune_superseded "$dry_run" "$superseded_by" "$pr_num"
    else
      remote_ref refs/heads/master || die "prune: could not read $OWED_RUN_URL"
      tip=$remote_sha
      is_sha "$tip" || die "prune: $OWED_RUN_URL has no master"
      load_remote_owed_refs
      if [ ${#pos_heads[@]} = 0 ]; then
        while IFS=' ' read -r _oid h || [ -n "${_oid:-}${h:-}" ]; do
          is_sha "$h" && pos_heads+=("$h")
        done <"$_owed_scratch/owed-refs"
      fi
      fetch_objects refs/heads/master || die "prune: could not fetch master from $OWED_RUN_URL"
      prune_dels=()
      prune_leases=()
      prune_del_heads=()
      seen_pos=' '
      if [ ${#pos_heads[@]} -gt 0 ]; then
        for h in "${pos_heads[@]}"; do
          is_sha "$h" || die "prune: '$h' is not a full 40-hex commit"
          case $seen_pos in *" $h "*) continue ;; esac
          seen_pos="$seen_pos$h "
          case $remote_owed in
            *" $h "*) ;;
            *)
              echo "$me: no refs/owed-runs/$h on $OWED_RUN_URL"
              continue ;;
          esac
          if git -C "$root" cat-file -e "$h^{commit}" 2>/dev/null; then
            anc_rc=0
            head_on_master "$h" "$tip" || anc_rc=$?
            if [ "$anc_rc" = 0 ]; then
              queue_prune_del "$h"
              continue
            elif [ "$anc_rc" != 1 ]; then
              die "prune: could not compare ${h:0:8} with master at ${tip:0:8} (exit $anc_rc)"
            fi
          fi
          echo "$me: kept refs/owed-runs/$h: ${h:0:8} is not on master at ${tip:0:8} (or not in this checkout)"
        done
      fi
      if [ "$dry_run" = 1 ]; then
        if [ ${#prune_del_heads[@]} -gt 0 ]; then
          for h in "${prune_del_heads[@]}"; do
            echo "$me: dry-run: would prune refs/owed-runs/$h (on master at ${tip:0:8})"
          done
        fi
        echo "$me: dry-run: would prune ${#prune_dels[@]} record(s) of merged heads on $OWED_RUN_URL"
      elif [ ${#prune_dels[@]} -gt 0 ]; then
        push_prune_dels 'prune [HEAD...]'
        echo "$me: pruned ${#prune_dels[@]} record(s) of merged heads on $OWED_RUN_URL"
      fi
    fi ;;
  -h | --help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "usage: tools/owed-run.sh preflight|record|add|waive|check|list|prune|url ... (--help)" ;;
esac
