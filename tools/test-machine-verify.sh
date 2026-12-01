#!/usr/bin/env bash
# Hermetic loopback tests for the working-tree machine-verify.sh, its
# verification procedure machine-verify-far.sh and the remote-verify.sh shim.
# Usage: tools/test-machine-verify.sh [--keep] [--help] [--only REGEX] [--list-legs]
# Each leg is a function run by `harness_leg_run 'N: ...' leg_N`
# (scripts/harness-support.sh) over the shared fixtures built below, and
# passes run alone: the helpers a later leg reuses (the credential oracles)
# are defined outside the legs.
# Real Git repositories exercise fetch, detached worktrees and source status;
# fake SSH, opam and Dune require no network, compiler or backend hardware.
# BOX placement is driven through the fake `ssh -G`: 192.0.2.1 (TEST-NET-1,
# never assigned) is elsewhere, 127.0.0.1 is this machine.
# Run directly (Ubuntu CI does), never from a Dune action.
set -u
. "$(cd "$(dirname "$0")/../scripts" && pwd)/harness-support.sh"
. "$(cd "$(dirname "$0")/../scripts" && pwd)/process-group.sh"
harness_args "$@"
harness_require git perl bash
harness_scratch test-machine-verify
TMP=$(cd "$TMP" && pwd -P)
HERE=$(cd "$(dirname "$0")" && pwd)
REAL_GIT=$(command -v git)
REAL_PERL=$(command -v perl)
for f in machine-verify.sh machine-verify-far.sh remote-verify.sh box-jobs.sh batch-backends.sh \
  credential-env.sh per-test-cap.sh device-probe.sh sweep-supervisor.sh; do
  printf 'testing %s (cksum %s)\n' "$HERE/$f" "$(cksum <"$HERE/$f")"
done
# The subjects run from a scratch copy of tools/: the scripts unchanged, and
# the width table they pass to the far side with one line appended, which
# points its device probes and the backend readers (the OCANNL_TOOL_* overrides
# of tools/box-jobs.sh and tools/batch-backends.sh) at the case's fixture file.
# The far side clears every ambient OCANNL_* variable, as it must, so only a
# file can fake a box's GPU; every width decision is still those files' own.
mkdir -p "$TMP/tools" || exit 2
cp "$HERE/machine-verify.sh" "$HERE/machine-verify-far.sh" "$HERE/remote-verify.sh" \
  "$HERE/box-jobs.sh" "$HERE/batch-backends.sh" "$HERE/credential-env.sh" "$HERE/per-test-cap.sh" \
  "$HERE/device-probe.sh" "$HERE/sweep-supervisor.sh" "$TMP/tools/" || exit 2
printf '. %q\n' "$TMP/fixture.env" >>"$TMP/tools/box-jobs.sh" || exit 2
SRC=$TMP/tools/machine-verify.sh
FAR=$TMP/tools/machine-verify-far.sh
SHIM=$TMP/tools/remote-verify.sh
BOX_JOBS=$TMP/tools/box-jobs.sh
BATCH_BACKENDS=$TMP/tools/batch-backends.sh
CREDENTIAL_ENV=$TMP/tools/credential-env.sh
PER_TEST_CAP=$TMP/tools/per-test-cap.sh
DEVICE_PROBE=$TMP/tools/device-probe.sh
SUPERVISOR=$TMP/tools/sweep-supervisor.sh
# Identity-checked cleanup for supervisor race fixtures that spawn children in
# separate process groups (registered before any signal is injected so an
# interrupted harness never leaves a fixture loop behind; gh-ocannl-2540).
MV_SUP_CLEANUP_SPECS=()
kill_fixture_pid() { # PID TAG
  local pid=$1 tag=$2 args pgid
  case $pid in '' | *[!0-9]* | 0) return 0 ;; esac
  pid_alive "$pid" || return 0
  args=$(ps -o args= -p "$pid" 2>/dev/null) || return 0
  case $args in *"$tag"*) ;; *) return 0 ;; esac
  pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]') || pgid=
  if [ "$pgid" = "$pid" ]; then
    kill -KILL -- "-$pid" "$pid" 2>/dev/null || true
  else
    kill -KILL "$pid" 2>/dev/null || true
  fi
}
register_fixture_pid() { # PID_FILE TAG
  MV_SUP_CLEANUP_SPECS+=("$1|$2")
}
cleanup_fixture() {
  local spec pid_file tag pid
  [ "${#MV_SUP_CLEANUP_SPECS[@]}" -gt 0 ] || return 0
  for spec in ${MV_SUP_CLEANUP_SPECS[@]+"${MV_SUP_CLEANUP_SPECS[@]}"}; do
    pid_file=${spec%%|*}
    tag=${spec#*|}
    pid=$(cat "$pid_file" 2>/dev/null | tr -d '[:space:]') || pid=
    [ -n "$pid" ] && kill_fixture_pid "$pid" "$tag"
  done
}
# Isolate Git configuration, hooks, identity and URL rewriting. Every Git
# mutation is confined to this newly allocated scratch directory.
mkdir -p "$TMP/stubs" "$TMP/home" "$TMP/runs"
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=$TMP/gitconfig
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
unset GIT_CONFIG_COUNT GIT_CONFIG_PARAMETERS
export GIT_AUTHOR_NAME=Fixture GIT_AUTHOR_EMAIL=fixture@example.invalid
export GIT_COMMITTER_NAME=$GIT_AUTHOR_NAME GIT_COMMITTER_EMAIL=$GIT_AUTHOR_EMAIL
"$REAL_GIT" init -q "$TMP/seed" || exit 2
printf '_build/\nocannl_config\n' >"$TMP/seed/.gitignore"
printf 'original\n' >"$TMP/seed/value.expected"
printf 'source\n' >"$TMP/seed/source.ml"
# The directories whose configuration tools/batch-backends.sh reads, as the
# real tree carries them.
mkdir -p "$TMP/seed/test/config" "$TMP/seed/arrayjit/test" &&
  : >"$TMP/seed/test/config/dune" && : >"$TMP/seed/arrayjit/test/dune" || exit 2
"$REAL_GIT" -C "$TMP/seed" add . && "$REAL_GIT" -C "$TMP/seed" commit -qm seed || exit 2
SHA=$("$REAL_GIT" -C "$TMP/seed" rev-parse HEAD)
"$REAL_GIT" -C "$TMP/seed" branch fixture "$SHA" || exit 2
"$REAL_GIT" clone -q --bare "$TMP/seed" "$TMP/pushed.git" || exit 2
touch "$GIT_CONFIG_GLOBAL"
# A commit no branch of the remote contains, for the commit form of BRANCH: the
# remote holds its object unreachable, and the `unpushed` mode gives the
# checkout a local branch at it -- neither may certify it.
UNPUSHED=$("$REAL_GIT" -C "$TMP/seed" commit-tree -p "$SHA" -m unpushed "$SHA^{tree}") &&
  "$REAL_GIT" -C "$TMP/seed" branch unpushed "$UNPUSHED" &&
  "$REAL_GIT" -C "$TMP/pushed.git" fetch -q "$TMP/seed" unpushed:refs/dangling &&
  "$REAL_GIT" -C "$TMP/pushed.git" update-ref -d refs/dangling || exit 2
cat >"$TMP/stubs/ssh" <<'SH'
#!/usr/bin/env bash
if [ "$1" = -G ]; then
  # Configuration lookup only: what the alias would connect to, no connection.
  printf 'ssh -G %s\n' "$2" >>"$SSH_LOG"
  printf 'user fixture\nhostname %s\nport %s\n' "$ENDPOINT" "$ENDPOINT_PORT"
  [ -z "$ENDPOINT_PROXY" ] || printf 'proxyjump %s\n' "$ENDPOINT_PROXY"
  exit 0
fi
printf 'ssh trip\n' >>"$SSH_LOG"
case $MODE in
  transport) echo 'fixture: transport refused' >&2; exit 255 ;;
  ssh-timeout) echo 'fixture: transport stalled' >&2; exec perl -e 'sleep 4' ;;
esac
# A real SSH session starts from the remote login environment, not the caller's.
unset OPAMSWITCH DUNE_BUILD_DIR
# And that environment may export the box's own credentials (gh-ocannl-1280): fake values, beside
# a plain variable that must still reach the build.
if [ "${FIXTURE_REMOTE_CREDENTIALS:-}" = 1 ]; then
  export GH_TOKEN=fixture-not-a-token FOO_API_KEY=fixture-not-a-key FIXTURE_REMOTE_PLAIN=kept
fi
# SSH concatenates its command operands; retain the shipped quoting and stdin.
while [ "$#" -gt 1 ]; do shift; done
exec /bin/sh -c "$1"
SH
cat >"$TMP/stubs/opam" <<'SH'
#!/usr/bin/env bash
if [ "$1" = switch ]; then
  [ "$PWD" = "$FIXTURE_REPO" ] || exit 91
  # Like real opam, a caller's OPAMSWITCH outranks the checkout's selection.
  printf '%s\n' "${OPAMSWITCH:-fixture-switch}"; exit 0
fi
[ "$1" = exec ] && [ "$2" = --switch=fixture-switch ] && [ "$3" = -- ] || {
  echo "fixture: wrong opam switch: $2" >&2; exit 92;
}
shift 3
export OCANNL_PROFILE=switch-secret OCANNL_BACKEND=hip
# A switch whose environment updates set credentials (gh-ocannl-1280): fake values.
if [ "${FIXTURE_SWITCH_CREDENTIALS:-}" = 1 ]; then
  export GH_TOKEN=fixture-switch-token FOO_API_KEY=fixture-switch-key
fi
exec "$@"
SH
cat >"$TMP/stubs/dune" <<'SH'
#!/usr/bin/env bash
if [ "$1" = --version ]; then echo "$FIXTURE_DUNE_VERSION"; exit 0; fi
# This is an independent observation of the environment and actual checkout
# received by the fake compiler, not a restatement of verifier log messages.
[ -z "${OCANNL_PROFILE:-}" ] && [ -z "${OCANNL_PRINT_DECIMALS_PRECISION:-}" ] || {
  echo 'fixture: configuration leaked' >&2; exit 93;
}
[ -z "${DUNE_BUILD_DIR:-}" ] || { echo 'fixture: caller environment leaked' >&2; exit 89; }
# No credential reaches dune, whichever environment it came from (gh-ocannl-1280); where the remote
# login environment exported some, its plain variable did reach it, so the absence means a scrub.
[ -z "${GH_TOKEN+x}${FOO_API_KEY+x}" ] || { echo 'fixture: credentials reached dune' >&2; exit 88; }
[ "${FIXTURE_REMOTE_CREDENTIALS:-}" != 1 ] || [ "${FIXTURE_REMOTE_PLAIN:-}" = kept ] || {
  echo 'fixture: the remote login environment did not reach dune' >&2; exit 87;
}
if [ "$1" = build ]; then wanted_backend=$WANT_BACKEND; else wanted_backend=; fi
[ "${OCANNL_BACKEND:-}" = "$wanted_backend" ] || { echo 'fixture: backend not isolated' >&2; exit 94; }
[ "$PWD" != "$FIXTURE_REPO" ] && [ "$(git rev-parse HEAD)" = "$FIXTURE_SHA" ] || exit 95
if git symbolic-ref -q HEAD >/dev/null; then exit 96; fi
[ -f ocannl_config ] && [ ! -s ocannl_config ] || { echo 'fixture: boundary missing' >&2; exit 97; }
printf '%s|%s|%s\n' "$PWD" "${OCANNL_BACKEND:-none}" "$*" >>"$AUDIT"
mkdir -p _build/default/test/config
if [ "$1" = build ]; then
  for arg in "$@"; do
    case $arg in
      @check)
        case $MODE in
          build-fail) echo 'fixture: compiler failed' >&2; exit 37 ;;
          timeout) echo 'fixture: compiler stalled' >&2; exec perl -e 'sleep 4' ;;
          trip-timeout)
            echo 'fixture: compiler stalled' >&2
            printf '%s\n' "$$" >"$AUDIT.trip-pid"
            exec perl -e 'sleep 15' "$AUDIT" ;;
          source-change) printf 'changed\n' >>source.ml ;;
          lib-*)
            # What dune leaves for an optional backend: its objects, and the
            # `select` result naming the arm it copied (the stub, when absent).
            case $WANT_BACKEND in cuda) arm=cudajit ;; hip) arm=hipjit ;; *) arm=$WANT_BACKEND ;; esac
            [ "$MODE" != lib-stub ] || arm=missing
            lib=_build/default/arrayjit/lib
            mkdir -p "$lib/.${WANT_BACKEND}_backend.objs/byte"
            [ "$MODE" = lib-absent ] || touch "$lib/.${WANT_BACKEND}_backend.objs/byte/${WANT_BACKEND}_backend.cmi"
            printf '# 1 "arrayjit/lib/%s_backend_impl.%s.ml"\n' "$WANT_BACKEND" "$arm" >"$lib/${WANT_BACKEND}_backend_impl.ml"
            if [ "$MODE" = lib-other ]; then
              mkdir -p "$lib/.hip_backend.objs/byte" && touch "$lib/.hip_backend.objs/byte/hip_backend.cmi"
            fi ;;
        esac ;;
      # A hung test (gh-ocannl-1252), or a slow one: the alias's action, started as dune starts
      # one -- a child leading its own process group, killed on TERM -- by perl renamed `dune`,
      # since the per-test cap's watcher finds tests as the children of a process named dune.
      # `@fixture/slow-fixture` is the same action under a name reaching the slow tests.
      @fixture | @fixture/slow-fixture)
        case $MODE in
          hung-test | slow-test)
            [ "$MODE" = hung-test ] && secs=60 || secs=4
            exec perl -e '$0 = "dune"; my ($pidf, $secs) = @ARGV;
              my $c = fork(); die "fork: $!" unless defined $c;
              if (!$c) { setpgrp(0, 0); open my $f, ">", $pidf or die; print $f "$$\n"; close $f;
                         exec "sleep", $secs; exit 127 }
              $SIG{TERM} = sub { kill "KILL", -$c; exit 143 };
              waitpid($c, 0); exit 0' "$AUDIT.hung-pid" "$secs" ;;
        esac ;;
      bin/device_props.exe)
        # The backend's own capability readback, as each mode's backend would
        # print it: the backend is the one it observes pinned, and a HIP device
        # carries the per-device eligibility the tile-MMA check reads. A wedged
        # device's never answers (gh-ocannl-1252): the query records its pid and spins.
        mkdir -p _build/default/bin
        if [ "$MODE" = probe-hang ]; then
          printf '#!/usr/bin/env bash\necho "$$ $*" >%q\nexec sleep 30\n' "$AUDIT.probe" \
            >_build/default/bin/device_props.exe
          chmod +x _build/default/bin/device_props.exe
          continue
        fi
        eligible=true mma=advertised
        case $MODE in
          lib-mma-none | lib-no-rocwmma) mma=none ;;
          lib-ineligible) eligible=false mma=none ;;
          lib-no-eligibility) eligible= ;;
          lib-mma-unparsed) mma=garbled ;;
        esac
        { printf '#!/usr/bin/env bash\n'
          printf '[ "${OCANNL_BACKEND:-}" = %q ] || { echo "fixture: probe backend not pinned" >&2; exit 94; }\n' "$WANT_BACKEND"
          printf 'echo "backend = $OCANNL_BACKEND"\n'
          [ "$WANT_BACKEND" != hip ] || [ -z "$eligible" ] ||
            printf 'echo "static.device[0].tile_mma_eligible = %s"\n' "$eligible"
          [ "$mma" != advertised ] || printf 'echo "limits.mma.mma_tile = 16 16 16"\n'
          [ "$mma" != none ] || printf 'echo "limits.mma = ()"\n'
          [ "$mma" != garbled ] || printf 'echo "limits.mma.mma_tile: 16 16 16"\n'
        } >_build/default/bin/device_props.exe
        chmod +x _build/default/bin/device_props.exe ;;
      test/config/ocannl_backend.txt)
        if [ "$MODE" = backend-mismatch ]; then echo hip; else echo "$WANT_BACKEND"; fi >_build/default/test/config/ocannl_backend.txt ;;
      @golden)
        if [ ! -f _build/applied ]; then touch _build/pending; exit 1; fi
        [ "$MODE" != rerun-fail ] || { echo 'fixture: unrelated rerun failure' >&2; exit 38; } ;;
    esac
  done
elif [ "$1" = promotion ]; then
  case $2 in
    list) if [ -f _build/pending ]; then
      if [ "$MODE" = nongolden ]; then echo source.ml; else echo value.expected; fi
      fi ;;
    show) printf 'corrected\n' ;;
    apply)
      printf 'corrected\n' >value.expected
      [ "$MODE" != golden-source-change ] || printf 'changed\n' >>source.ml
      rm -f _build/pending; touch _build/applied ;;
    *) exit 98 ;;
  esac
else exit 99
fi
SH
# The ROCm tool's own answer to "where is HIP", which the tile-MMA check reads
# its header expectation from; the trees below stand for a complete rocWMMA
# install and the distro's umbrella-only one (gh-ocannl-1032).
cat >"$TMP/stubs/hipconfig" <<'SH'
#!/usr/bin/env bash
[ "$1" = --path ] || exit 98
printf '%s\n' "$FIXTURE_HIP_ROOT"
SH
mkdir -p "$TMP/hip-complete/include/rocwmma/internal" "$TMP/hip-partial/include/rocwmma"
touch "$TMP/hip-complete/include/rocwmma/rocwmma.hpp" "$TMP/hip-complete/include/rocwmma/internal/types.hpp" \
  "$TMP/hip-partial/include/rocwmma/rocwmma.hpp"
# The kernel name, which decides whether the far side probes the device (never on macOS): a case
# that pins FIXTURE_UNAME gets that answer to `uname -s`; every other question is the real uname's.
cat >"$TMP/stubs/uname" <<'SH'
#!/bin/sh
if [ "$*" = -s ] && [ -n "${FIXTURE_UNAME:-}" ]; then echo "$FIXTURE_UNAME"; exit 0; fi
exec /usr/bin/uname "$@"
SH
chmod +x "$TMP/stubs/ssh" "$TMP/stubs/opam" "$TMP/stubs/dune" "$TMP/stubs/hipconfig" "$TMP/stubs/uname"
# A private Git wrapper is only for deterministic transport/cleanup failures;
# every other operation is the real executable, including source assertions.
cat >"$TMP/stubs/git" <<'SH'
#!/usr/bin/env bash
fetching=0
args=()
for arg in "$@"; do
  [ "$arg" != fetch ] || fetching=1
  if [ "$fetching" = 1 ] && [ "$arg" = origin ]; then arg=$FIXTURE_PUSHED; fi
  args+=("$arg")
  if [ "$MODE" = fetch-fail ] && [ "$arg" = fetch ]; then exit 44; fi
  if [ "$MODE" = cleanup-fail ] && [ "$arg" = remove ]; then exit 45; fi
  # What a verifier killed past its cleanup leaves for a later one that draws
  # the same PID: its heads namespace, holding a branch since deleted. Planted
  # at the first read of the namespace, before anything could have emptied it.
  case $MODE:$arg in
    stale-heads:refs/machine-verify/heads-*/)
      [ -e "$SSH_LOG.stale" ] || {
        : >"$SSH_LOG.stale"
        "$REAL_GIT" -C "$FIXTURE_REPO" update-ref "${arg}deleted-branch" "$FIXTURE_UNPUSHED" || exit 46
      } ;;
  esac
done
exec "$REAL_GIT" "${args[@]}"
SH
chmod +x "$TMP/stubs/git"
# The fakes read their controls from a file rather than the environment: the
# local transport clears the environment exactly as an SSH session starts
# without the caller's, so only a file reaches a fake on both transports.
for fake in ssh opam dune git hipconfig uname; do
  { sed -n 1p "$TMP/stubs/$fake"; printf '. %q\n' "$TMP/fixture.env"; sed 1d "$TMP/stubs/$fake"; } >"$TMP/fake" &&
    cat "$TMP/fake" >"$TMP/stubs/$fake" || exit 2
done
rm -f "$TMP/fake"

# The fixture BOX's devices, as tools/box-jobs.sh probes them: a WSL2 bridge
# node, a KFD topology (one GPU node whose SDMA pool is minix's 1 x 6 or tuf's
# 2 x 6) and a native NVIDIA control node. `absent` names nothing.
touch "$TMP/device-present" || exit 2
for pool in small:1 wide:2; do
  mkdir -p "$TMP/kfd-${pool%%:*}/1" &&
    printf 'simd_count 32\nnum_sdma_engines %s\nnum_sdma_queues_per_engine 6\n' "${pool#*:}" \
      >"$TMP/kfd-${pool%%:*}/1/properties" || exit 2
done

# Stand-ins for the backend readers tools/batch-backends.sh builds: the
# configuration resolves the pinned backend, and the reachability tool names
# the backends of FIXTURE_NAMES (`<backend>:<why>;...`), or fails.
cat >"$TMP/stubs/fake-read-config" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "${OCANNL_BACKEND:-}"
SH
cat >"$TMP/stubs/fake-slot-kind" <<'SH'
#!/usr/bin/env bash
[ "$FIXTURE_NAMES" != fail ] || exit 3
IFS=';' read -r -a names <<<"$FIXTURE_NAMES"
for n in "${names[@]}"; do [ -z "$n" ] || printf 'names %s: %s\n' "${n%%:*}" "${n#*:}"; done
echo end
SH
chmod +x "$TMP/stubs/fake-read-config" "$TMP/stubs/fake-slot-kind" || exit 2

# Placement of the fixture BOX, read by the fake `ssh -G`, and the transport a
# case expects; the devices BOX shows and its fleet name. A case overrides them
# with a prefix assignment on its call.
ENDPOINT=192.0.2.1 ENDPOINT_PORT=22 ENDPOINT_PROXY= TRANSPORT=ssh BACKEND=cc HIP_TREE=hip-complete
DXG=absent KFD=absent NVIDIA=absent FLEET_BOX=fixture-box READERS=stand-in NAMES= DUNE_VERSION=3.24.2
# Whether BOX's login environment exports credentials (the fake ssh reads it), and whether its
# opam switch's environment sets them (the fake opam reads it).
REMOTE_CREDS= SWITCH_CREDS=
# The BRANCH operand, and the commit the fake dune requires the worktree at.
REF=fixture WANT_SHA=$SHA
# The far side's `uname -s`, empty for the real one.
UNAME=

fixture_device() { # absent|present|small|wide -> the path a probe reads
  case $1 in
    absent) printf '%s' "$TMP/no-such-device" ;;
    present) printf '%s' "$TMP/device-present" ;;
    *) printf '%s' "$TMP/kfd-$1" ;;
  esac
}
fixture_reader() { # stand-in name -> its path, or nothing: batch-backends.sh builds the real one
  [ "$READERS" != stand-in ] || printf '%s' "$TMP/stubs/$1"
}
run_case() { # SUBJECT NAME MODE [verifier args]; MV_CAP= omits the --cap 10 every trip gets
  local subject=$1 name=$2 mode=$3
  shift 3
  [ -z "${MV_CAP-10}" ] || set -- --cap "${MV_CAP-10}" "$@"
  local run=$TMP/runs/$name rc=0
  mkdir -p "$run/worktrees"
  : >"$run/ssh-log"
  "$REAL_GIT" clone -q "$TMP/pushed.git" "$run/repo" || return 1
  "$REAL_GIT" -C "$run/repo" remote set-url origin https://github.com/lukstafi/ocannl-staging.git || return 1
  printf 'do not touch\n' >"$run/repo/untouched"
  printf 'fetch head sentinel\n' >"$run/repo/.git/FETCH_HEAD"
  # Remote-tracking refs are the checkout's, and only the named branch's may
  # move: with origin/master gone, a verifier fetching every head into them
  # would bring it back.
  "$REAL_GIT" -C "$run/repo" update-ref -d refs/remotes/origin/HEAD &&
    "$REAL_GIT" -C "$run/repo" update-ref -d refs/remotes/origin/master || return 1
  local tracking
  tracking=$("$REAL_GIT" -C "$run/repo" for-each-ref refs/remotes/)
  # A poisonous parent config must be blocked by the empty root boundary.
  printf 'backend=hip\n' >"$run/ocannl_config"
  case $mode in
    wrong-remote) "$REAL_GIT" -C "$run/repo" remote set-url origin https://example.invalid/wrong.git ;;
    nested) touch "$run/dune-project" ;;
    unpushed | stale-heads) "$REAL_GIT" -C "$run/repo" fetch -q --no-write-fetch-head "$TMP/seed" unpushed:refs/heads/unpushed ;;
  esac
  local var
  for var in GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL="$GIT_CONFIG_GLOBAL" REAL_GIT="$REAL_GIT" \
    FIXTURE_PUSHED="$TMP/pushed.git" MODE="$mode" FIXTURE_REPO="$run/repo" FIXTURE_SHA="$WANT_SHA" \
    AUDIT="$run/audit" SSH_LOG="$run/ssh-log" ENDPOINT="$ENDPOINT" ENDPOINT_PORT="$ENDPOINT_PORT" \
    ENDPOINT_PROXY="$ENDPOINT_PROXY" WANT_BACKEND="$BACKEND" FIXTURE_HIP_ROOT="$TMP/$HIP_TREE" \
    FIXTURE_UNPUSHED="$UNPUSHED" OCANNL_TOOL_DXG_DEVICE="$(fixture_device "$DXG")" \
    OCANNL_TOOL_KFD_TOPOLOGY="$(fixture_device "$KFD")" \
    OCANNL_TOOL_NVIDIA_DEVICE="$(fixture_device "$NVIDIA")" FLEET_LOCAL_BOX="$FLEET_BOX" \
    OCANNL_TOOL_READ_CONFIG="$(fixture_reader fake-read-config)" \
    OCANNL_TOOL_SLOT_KIND="$(fixture_reader fake-slot-kind)" FIXTURE_NAMES="$NAMES" \
    FIXTURE_DUNE_VERSION="$DUNE_VERSION" FIXTURE_REMOTE_CREDENTIALS="$REMOTE_CREDS" \
    FIXTURE_SWITCH_CREDENTIALS="$SWITCH_CREDS" FIXTURE_UNAME="$UNAME"; do
    printf 'export %s=%q\n' "${var%%=*}" "${var#*=}"
  done >"$TMP/fixture.env"
  # OPAMSWITCH and DUNE_BUILD_DIR stand for the caller's session: an SSH
  # session never sees them, and the local transport must not either.
  local launcher=(bash "$subject")
  if [ "${IGNORE_TERM:-0}" = 1 ]; then
    launcher=("$REAL_PERL" -e '$SIG{TERM} = "IGNORE"; exec @ARGV' bash "$subject")
  fi
  env -i PATH="$TMP/stubs:/usr/bin:/bin:/usr/sbin:/sbin" HOME="$TMP/home" \
    GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL="$GIT_CONFIG_GLOBAL" \
    OCANNL_PRINT_DECIMALS_PRECISION=ambient-secret OCANNL_BACKEND=cuda \
    OPAMSWITCH=caller-switch DUNE_BUILD_DIR=caller-build \
    "${launcher[@]}" loopback "$REF" --backend "$BACKEND" --repo "$run/repo" \
    --worktree-root "$run/worktrees" --trip-cap 30 "$@" >"$run/stdout" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$run/rc"
  # Prove ownership: the original checkout, its dirty file and FETCH_HEAD stay
  # intact. Inspect actual Git registration and filesystem after every outcome.
  [ "$(cat "$run/repo/untouched")" = 'do not touch' ] &&
    [ "$(cat "$run/repo/.git/FETCH_HEAD")" = 'fetch head sentinel' ] &&
    [ "$("$REAL_GIT" -C "$run/repo" rev-parse HEAD)" = "$SHA" ] &&
    [ "$("$REAL_GIT" -C "$run/repo" for-each-ref refs/remotes/)" = "$tracking" ] || return 1
  if [ "$mode" = cleanup-fail ]; then
    local owned
    owned=$(sed -n 's/^worktree:      //p' "$run/stdout")
    case $owned in "$run/worktrees/machine-verify."*) ;; *) return 1 ;; esac
    [ -d "$owned" ] || return 1
    "$REAL_GIT" -C "$run/repo" worktree remove --force "$owned" || return 1
  fi
  [ -z "$("$REAL_GIT" -C "$run/repo" for-each-ref refs/machine-verify/)" ] &&
    [ -z "$(ls -A "$run/worktrees")" ] &&
    [ "$("$REAL_GIT" -C "$run/repo" worktree list --porcelain | grep -c '^worktree ')" = 1 ]
}
# Which transport carried the trip, observed at the fake ssh rather than read
# from the verifier's own report of it: no SSH session means none was used.
used_transport() { # RUN
  if grep -q '^ssh trip$' "$TMP/runs/$1/ssh-log"; then echo ssh; else echo local; fi
}
check_case() { # NAME MODE RC DIAGNOSTIC [args]
  local name=$1 mode=$2 expected=$3 pattern=$4 ok=0
  shift 4
  run_case "$SRC" "$name" "$mode" "$@" || ok=1
  [ "$(cat "$TMP/runs/$name/rc")" = "$expected" ] || ok=1
  grep -qE "$pattern" "$TMP/runs/$name/stdout" || ok=1
  [ "$(used_transport "$name")" = "$TRANSPORT" ] || ok=1
  grep -qx "machine-verify: $TRANSPORT exit: $expected" "$TMP/runs/$name/stdout" || ok=1
  case $mode in
    transport | ssh-timeout | trip-timeout) ;;
    *) grep -qx "machine-verify: exit: $expected" "$TMP/runs/$name/stdout" || ok=1 ;;
  esac
  if [ "$expected" != 0 ] && [ "$mode" != cleanup-fail ] && grep -q '^machine-verify: verified ' "$TMP/runs/$name/stdout"; then ok=1; fi
  report "$ok" "$name: verdict, reason, transport and checkout cleanup" "$TMP/runs/$name"
}
# A placement refusal happens before any trip: no session, no build, no sentinel.
check_refusal() { # NAME DIAGNOSTIC [args]
  local name=$1 pattern=$2 ok=0
  shift 2
  run_case "$SRC" "$name" success "$@" || ok=1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] || ok=1
  grep -qE "$pattern" "$TMP/runs/$name/stdout" || ok=1
  ! grep -q '^ssh trip$' "$TMP/runs/$name/ssh-log" || ok=1
  [ ! -e "$TMP/runs/$name/audit" ] || ok=1
  if grep -qE '^machine-verify: (verified |exit: |(ssh|local) exit: )' "$TMP/runs/$name/stdout"; then ok=1; fi
  report "$ok" "$name: refused before any trip" "$TMP/runs/$name"
}
leg_1() {
check_case success success 0 "verified .*commit=$SHA backend=cc" --test @fixture \
  --run 'test -z "$(cat)" && printf "probe quote: '\'' preserved\n"'
if grep -q "resolved commit: $SHA" "$TMP/runs/success/stdout" &&
  grep -q 'fixture-switch' "$TMP/runs/success/stdout" &&
  grep -q 'probe quote:' "$TMP/runs/success/stdout" &&
  grep -q '|cc|build -j 4 @fixture' "$TMP/runs/success/audit" &&
  grep -qx 'ssh -G loopback' "$TMP/runs/success/ssh-log" &&
  ! grep -qE 'ambient-secret|switch-secret' "$TMP/runs/success/stdout"; then
  report 0 'success: observed source, switch, pinned environment and stdin isolation'
else report 1 'success: observed source, switch, pinned environment and stdin isolation'; fi
check_case build-failure build-fail 37 'fixture: compiler failed'
check_case command-timeout timeout 142 '^machine-verify: exit: 142$' --cap 1
check_case transport-failure transport 255 'fixture: transport refused'
check_case transport-timeout ssh-timeout 142 '^machine-verify: ssh exit: 142$' --trip-cap 1
check_case former-cap-name ssh-timeout 142 '^machine-verify: ssh exit: 142$' --ssh-cap 1
check_case wrong-remote wrong-remote 2 'no remote .* points to lukstafi/ocannl-staging'
check_case nested-root nested 2 'nested under Dune root'
check_case failed-fetch fetch-fail 2 'cannot fetch pushed branch'
check_case backend-provenance backend-mismatch 2 'requested backend cc resolved as hip'
check_case source-mutation source-change 2 'source changed after @check'
check_case cleanup-failure cleanup-fail 125 'cleanup: FAIL'
check_case golden-success golden 0 'golden: RECORDED and re-run PASS' --record-golden @golden
if grep -q '^+corrected$' "$TMP/runs/golden-success/stdout" &&
  grep -q 'source assertion: PASS (after restoring recorded golden' "$TMP/runs/golden-success/stdout"; then
  report 0 'golden: apply-ready patch and restored source'
else report 1 'golden: apply-ready patch and restored source'; fi
check_case nongolden-refusal nongolden 2 'produced a non-golden correction: source.ml' --record-golden @golden
check_case golden-mutation golden-source-change 2 'non-golden source change during golden recording:  M source.ml' --record-golden @golden
check_case golden-rerun-failure rerun-fail 38 'fixture: unrelated rerun failure' --record-golden @golden
}
harness_leg_run '1: each outcome'\''s verdict, reason, transport and checkout cleanup' leg_1

leg_2() {
# The commit form of BRANCH: certified exactly when a branch of the remote,
# fetched now, contains it; the provenance names one, preferring master.
REF=$SHA check_case commit-success success 0 "verified .*commit=$SHA backend=cc" --test @fixture
if grep -qx "pushed commit: $SHA" "$TMP/runs/commit-success/stdout" &&
  grep -qx 'reachable from: origin/master (2 branch head(s) contain it)' "$TMP/runs/commit-success/stdout" &&
  grep -qx "resolved commit: $SHA" "$TMP/runs/commit-success/stdout" &&
  grep -q '|cc|build -j 4 @fixture' "$TMP/runs/commit-success/audit"; then
  report 0 'commit: provenance names the commit and a branch containing it'
else report 1 'commit: provenance names the commit and a branch containing it' "$TMP/runs/commit-success"; fi
REF=$(printf %s "$SHA" | tr a-f A-F) check_case commit-uppercase success 0 "verified .*commit=$SHA backend=cc"
REF=$UNPUSHED check_case commit-dangling success 2 \
  "commit $UNPUSHED is not reachable from any branch of origin"
REF=$UNPUSHED check_case commit-unpushed unpushed 2 \
  "commit $UNPUSHED is not reachable from any branch of origin"
REF=$UNPUSHED check_case commit-stale-namespace stale-heads 2 \
  "commit $UNPUSHED is not reachable from any branch of origin"
[ -e "$TMP/runs/commit-stale-namespace/ssh-log.stale" ]
report $? 'commit: a leftover heads namespace was planted and did not certify' "$TMP/runs/commit-stale-namespace"
REF=$SHA check_case commit-failed-fetch fetch-fail 2 'cannot fetch the branch heads of origin'
REF=$SHA ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-commit success 0 \
  "verified .*commit=$SHA backend=cc" --test @fixture
}
harness_leg_run '2: the commit form of BRANCH' leg_2

leg_3() {
# The local transport: BOX's endpoint is an address of this machine, so the
# same procedure runs here with no SSH session, from a cleared environment
# (the caller's OPAMSWITCH/DUNE_BUILD_DIR would otherwise fail the fakes).
ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-success success 0 \
  "verified .*commit=$SHA backend=cc" --test @fixture
if grep -qx 'machine-verify: transport: local, no ssh (loopback -> 127.0.0.1:22; on this machine: 127.0.0.1)' \
  "$TMP/runs/local-success/stdout" &&
  grep -q '^transport:     local, no ssh' "$TMP/runs/local-success/stdout" &&
  grep -q '|cc|build -j 4 @fixture' "$TMP/runs/local-success/audit"; then
  report 0 'local: placement evidence reaches the provenance block'
else report 1 'local: placement evidence reaches the provenance block' "$TMP/runs/local-success"; fi
ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-forced success 0 "verified .*backend=cc" --local
ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-build-failure build-fail 37 'fixture: compiler failed'
ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-source-mutation source-change 2 'source changed after @check'
ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-golden golden 0 'golden: RECORDED and re-run PASS' \
  --record-golden @golden
# The whole-trip cap bounds the local trip too, and the procedure still
# removes its worktree when the supervisor signals it (run_case checks).
ENDPOINT=127.0.0.1 TRANSPORT=local check_case local-trip-timeout trip-timeout 142 \
  '^machine-verify: local exit: 142$' --trip-cap 1
# --ssh overrides a local endpoint.
ENDPOINT=127.0.0.1 check_case ssh-forced success 0 "verified .*backend=cc" --ssh
# A proxied endpoint is resolved from the proxy, so it is never this machine.
ENDPOINT=127.0.0.1 ENDPOINT_PROXY=jump.example.invalid check_case proxied success 0 "verified .*backend=cc"
check_refusal local-mismatch '^machine-verify: --local refused: BOX loopback is not this machine .*elsewhere: 192\.0\.2\.1$' --local
ENDPOINT=127.0.0.1 ENDPOINT_PORT=2222 check_refusal forwarded-port \
  '^machine-verify: ambiguous placement: .*127\.0\.0\.1:2222.* pass --local or --ssh$'
ENDPOINT=127.0.0.1 ENDPOINT_PROXY=jump.example.invalid check_refusal local-proxied \
  '^machine-verify: --local refused: .* via proxy jump\.example\.invalid$' --local
check_refusal exclusive-flags '^machine-verify: --local and --ssh are mutually exclusive$' --local --ssh
}
harness_leg_run '3: the local transport, and placement refused before any trip' leg_3

leg_4() {
# Optional-backend provenance: the vendor library's objects, the `select` arm
# that names it, and the other two GPU backends' objects absent on that build.
BACKEND=metal ENDPOINT=127.0.0.1 TRANSPORT=local check_case lib-metal lib-ok 0 \
  'verified .*backend=metal' --expect-lib metal --test @fixture
if grep -q '^machine-verify: optional-library evidence: PASS _build/default/arrayjit/lib/.metal_backend.objs/byte/metal_backend.cmi$' \
  "$TMP/runs/lib-metal/stdout" &&
  grep -q '^machine-verify: select-arm evidence: PASS # 1 "arrayjit/lib/metal_backend_impl.metal.ml"$' \
    "$TMP/runs/lib-metal/stdout" &&
  grep -q '^machine-verify: other-backend negative control: PASS absent: .*cuda_backend.cmi .*hip_backend.cmi$' \
    "$TMP/runs/lib-metal/stdout" &&
  grep -q '|metal|build -j 4 @fixture' "$TMP/runs/lib-metal/audit"; then
  report 0 'metal: library, select arm and negative controls are observed'
else report 1 'metal: library, select arm and negative controls are observed' "$TMP/runs/lib-metal"; fi
BACKEND=cuda check_case lib-cudajit lib-ok 0 'other-backend negative control: PASS absent: .*hip_backend.cmi .*metal_backend.cmi$' \
  --expect-lib cudajit
BACKEND=metal check_case lib-stub-arm lib-stub 2 'metal_backend_impl.ml selected the wrong arm: # 1 "arrayjit/lib/metal_backend_impl.missing.ml"' \
  --expect-lib metal
BACKEND=metal check_case lib-missing lib-absent 2 'metal evidence missing: .*metal_backend.cmi' --expect-lib metal
BACKEND=metal check_case lib-other-present lib-other 2 "negative control failed: another backend's artifact exists at .*hip_backend.cmi" \
  --expect-lib metal
# The tile-MMA capability (gh-ocannl-1070): stated for every optional library,
# asserted for hipjit where the device is eligible and hipconfig's tree holds a
# complete rocWMMA install, reported as scalar-only where either half is absent.
if grep -q '^machine-verify: tile-MMA capability (metal): 16x16x16 (reported, not asserted for metal)$' \
  "$TMP/runs/lib-metal/stdout" &&
  grep -q "^machine-verify: verified .*backend=metal tile_mma=16x16x16$" "$TMP/runs/lib-metal/stdout"; then
  report 0 'metal: tile-MMA capability stated and carried on the verdict'
else report 1 'metal: tile-MMA capability stated and carried on the verdict' "$TMP/runs/lib-metal"; fi
BACKEND=hip check_case lib-hipjit lib-ok 0 \
  "^machine-verify: tile-MMA capability: PASS 16x16x16 \\(devices eligible; rocWMMA under $TMP/hip-complete/include\\)$" \
  --expect-lib hipjit
grep -q '^machine-verify: verified .*backend=hip tile_mma=16x16x16$' "$TMP/runs/lib-hipjit/stdout"
report $? 'hipjit: the verdict carries the asserted capability' "$TMP/runs/lib-hipjit"
BACKEND=hip check_case lib-mma-missing lib-mma-none 2 \
  'tile-MMA capability missing: every device is eligible and .*/hip-complete/include holds rocWMMA, but the backend advertises none' \
  --expect-lib hipjit
BACKEND=hip check_case lib-ineligible lib-ineligible 0 \
  'tile-MMA capability: NONE -- every Tile_mma renders the scalar fallback here \(a device is not tile-MMA eligible' \
  --expect-lib hipjit
BACKEND=hip HIP_TREE=hip-partial check_case lib-partial-rocwmma lib-no-rocwmma 0 \
  'tile-MMA capability: NONE -- .*\(no complete rocWMMA header tree under hipconfig --path=.*/hip-partial\)$' \
  --expect-lib hipjit
grep -q '^machine-verify: verified .*backend=hip tile_mma=none$' "$TMP/runs/lib-partial-rocwmma/stdout"
report $? 'hipjit: a scalar-only box says so on the verdict' "$TMP/runs/lib-partial-rocwmma"
BACKEND=hip check_case lib-no-eligibility lib-no-eligibility 2 \
  'reported no per-device tile_mma_eligible; the tile-MMA check would be vacuous' --expect-lib hipjit
# A probe that states neither the tile nor its absence fails rather than
# reading as scalar-only, for a reported library as much as an asserted one.
BACKEND=metal check_case lib-mma-unparsed lib-mma-unparsed 2 \
  'printed neither a limits\.mma\.mma_tile line nor limits\.mma = \(\); the tile-MMA capability is unreadable, not none$' \
  --expect-lib metal
BACKEND=cc check_refusal lib-backend-conflict '^machine-verify: --expect-lib metal conflicts with --backend cc$' --expect-lib metal
}
harness_leg_run '4: optional-backend library provenance and the tile-MMA capability' leg_4

leg_5() {
# The dune width (gh-ocannl-986): with no -j, the far side runs every build at
# the tightest width tools/box-jobs.sh gives the box it probes for any backend
# the trip can hold -- the pinned one, any a reached stanza names, every one
# for a --run probe or an unreadable answer -- the per-slot cap
# tools/test-run.sh injects there; an explicit -j wins; where no backend meets
# a cap the width is 4. Observed at the fake dune, every build of the trip (the
# backend readers' own build, when there is one, is compile-only and runs at
# dune's width), not read from the verifier's report of its width.
width_case() { # NAME WIDTH PROVENANCE-ERE [args]
  local name=$1 width=$2 story=$3 ok=0
  shift 3
  check_case "$name" success 0 "verified .*backend=$BACKEND" --test @fixture "$@"
  grep -q "|$BACKEND|build -j $width @fixture\$" "$TMP/runs/$name/audit" || ok=1
  ! grep -v -e "|build -j $width " -e '|build ./test/config/ocannl_read_config.exe ' \
    "$TMP/runs/$name/audit" | grep -q . || ok=1
  grep -qE "^dune jobs:     $width $story" "$TMP/runs/$name/stdout" || ok=1
  report "$ok" "$name: every build ran at -j $width, and the provenance says why" "$TMP/runs/$name"
}
BACKEND=cuda NVIDIA=present width_case width-native-cuda 8 \
  "\(this box's width for cuda, which this trip can hold -- .*: tools/box-jobs.sh hazard nvidia\)$"
BACKEND=hip KFD=small width_case width-small-sdma 4 "\(.*for hip, .*hazard sdma\)$"
BACKEND=hip KFD=wide width_case width-wide-sdma 8 "\(.*for hip, .*hazard wide-sdma\)$"
# The bridge outranks the pool, and the local transport reads the same table.
BACKEND=hip DXG=present KFD=wide ENDPOINT=127.0.0.1 TRANSPORT=local width_case width-dxg-local 2 \
  "\(.*for hip, .*hazard dxg\)$"
BACKEND=cuda NVIDIA=present width_case width-explicit 3 '\(explicit -j\)$' -j 3
BACKEND=hip KFD=wide width_case width-explicit-long 12 '\(explicit -j\)$' --jobs 12
# A CPU backend beside a GPU is uncapped, except on the fleet's rog-nv-linux.
NVIDIA=present width_case width-cpu-default 4 \
  "\(default; tools/box-jobs.sh names no cap here for any backend this trip can hold\)$"
NVIDIA=present FLEET_BOX=rog-nv-linux width_case width-cpu-rog 8 "\(.*for cc, .*hazard nvidia-cpu\)$"
# Codex review round 1 on PR #902: a CPU trip still holds the GPU a reached
# stanza names, and a --run probe or an unread answer may hold any backend.
BACKEND=cc DXG=present NAMES='cuda:arrayjit/test/dune names it' width_case width-reached-gpu 2 \
  "\(this box's width for cuda, which this trip can hold -- arrayjit/test/dune names it: tools/box-jobs.sh hazard dxg\)$"
grep -q '^machine-verify: batch: holds cuda: arrayjit/test/dune names it$' "$TMP/runs/width-reached-gpu/stdout"
report $? 'width-reached-gpu: the resolution is in the provenance' "$TMP/runs/width-reached-gpu"
BACKEND=cc NVIDIA=present width_case width-probe 8 \
  "\(.*for cuda, .*its backends are unread \(a --run probe may pick its own backend\).*hazard nvidia\)$" \
  --run 'printf "probe width: %s\n" "${DUNE_JOBS:-unset}"'
# The probe's own dune invocations inherit the width (round 2 on PR #902).
grep -qx 'probe width: 8' "$TMP/runs/width-probe/stdout" &&
  grep -q '^machine-verify: probe (cc, DUNE_JOBS=8): ' "$TMP/runs/width-probe/stdout"
report $? 'width-probe: the probe runs with DUNE_JOBS at the trip width' "$TMP/runs/width-probe"
# A dune older than 3.22 ignores DUNE_JOBS, and the probe line says so.
BACKEND=cc NVIDIA=present DUNE_VERSION=3.21.0 width_case width-probe-old-dune 8 "\(.*for cuda, .*\)$" \
  --run true
grep -q "^machine-verify: probe (cc, DUNE_JOBS=8, which dune 3.21.0 ignores (it reads DUNE_JOBS from 3.22): a bare dune in the probe runs at dune's default width): true$" \
  "$TMP/runs/width-probe-old-dune/stdout"
report $? 'width-probe-old-dune: an ignored DUNE_JOBS is named, not certified' "$TMP/runs/width-probe-old-dune"
BACKEND=cc NVIDIA=present NAMES=fail width_case width-unread 8 "\(.*for cuda, .*its backends are unread .*hazard nvidia\)$"
# No stand-ins: the pushed tree's readers are built there (a fixture tree has
# none, so the answer is unread and every backend counts).
BACKEND=cc NVIDIA=present READERS=absent width_case width-readers-built 8 "\(.*for cuda, .*its backends are unread .*\)$"
grep -q '|cc|build ./test/config/ocannl_read_config.exe ./test/config/ocannl_slot_kind.exe$' \
  "$TMP/runs/width-readers-built/audit"
report $? 'width-readers-built: the readers were built in the pushed worktree' "$TMP/runs/width-readers-built"
check_refusal width-zero '^machine-verify: jobs must be a positive integer$' -j 0
check_refusal width-word '^machine-verify: jobs must be a positive integer$' --jobs auto
}
harness_leg_run '5: the dune width' leg_5

leg_6() {
# Whether a process is still running: a zombie is not. Where PID 1 reaps no orphans, a test its
# fake dune killed stays a zombie, which `kill -0` still answers for (Codex review round 2 on PR
# #1172).
running() { # pid
  local st
  st=$(ps -o stat= -p "$1" 2>/dev/null) || return 1
  case $st in '' | Z*) return 1 ;; esac
}
# The two bounds of a GPU trip (gh-ocannl-1252). The per-test cap: a test past it ends the trip
# with 142 long before the per-command cap (10s here) would, the hung test named and killed; the
# default is a GPU backend's alone, and --test-cap 0 lifts any. The device probe: one query of the
# pinned GPU backend before its first operation, from the worktree's test/config; one that does
# not answer within --probe-cap ends the trip as DEVICE UNHEALTHY (69) with no operation built,
# the query killed; one that answers lets the trip run. Never a CPU backend's, never on macOS.
check_case test-cap-hung hung-test 142 \
  '^machine-verify: per-test cap: pid [0-9]+ has run [0-9]+s, past the 2s cap: sleep 60' --test @fixture --test-cap 2
mv_ok=0
mv_hung=$(cat "$TMP/runs/test-cap-hung/audit.hung-pid" 2>/dev/null)
[ -n "$mv_hung" ] || mv_ok=1
if [ -n "$mv_hung" ] && running "$mv_hung"; then kill -KILL "$mv_hung"; mv_ok=1; fi
grep -qx 'per-test cap:  2s for each process an operation'\''s dune starts (--test-cap); one past it ends the trip' \
  "$TMP/runs/test-cap-hung/stdout" || mv_ok=1
report "$mv_ok" "test-cap-hung: killed at the per-test cap, not the per-command one, and the test is gone" \
  "$TMP/runs/test-cap-hung"
# The defaults, as the provenance states them.
BACKEND=hip UNAME=Darwin check_case test-cap-gpu-default success 0 'verified .*backend=hip' --test @fixture
grep -q '^per-test cap:  1500s for each process dune starts in a --test or --record-golden alias not reaching @slow (the default for a trip holding a GPU backend: hip); none for --run' \
  "$TMP/runs/test-cap-gpu-default/stdout" &&
  grep -qx 'device probe:  none on macOS (a freshly linked bin/device_props can sit in dlopen for minutes under XProtect, which would read as a hung device)' \
    "$TMP/runs/test-cap-gpu-default/stdout" &&
  ! grep -q '^machine-verify: device probe: ' "$TMP/runs/test-cap-gpu-default/stdout"
report $? 'test-cap-gpu-default: a GPU trip states the default cap, and no probe on macOS' "$TMP/runs/test-cap-gpu-default"
check_case test-cap-cpu-default success 0 'verified .*backend=cc' --test @fixture
grep -qx 'per-test cap:  none (no default for a trip holding no GPU backend; --test-cap N sets one)' "$TMP/runs/test-cap-cpu-default/stdout" &&
  grep -qx 'device probe:  none (no GPU backend)' "$TMP/runs/test-cap-cpu-default/stdout"
report $? 'test-cap-cpu-default: a CPU trip has neither bound by default' "$TMP/runs/test-cap-cpu-default"
# The bounds follow every GPU backend the trip can hold, not the pinned one alone: a stanza naming
# cuda under --backend cc gets the default cap and a probe of cuda (Codex review round 2 on PR #1172).
BACKEND=cc NVIDIA=present NAMES='cuda:arrayjit/test/dune names it' UNAME=Linux \
  check_case bounds-reached-gpu success 0 'verified .*backend=cc' --test @fixture
grep -q '^per-test cap:  1500s .*(the default for a trip holding a GPU backend: cuda)' \
  "$TMP/runs/bounds-reached-gpu/stdout" &&
  grep -qx 'device probe:  cuda, through bin/device_props before the first device use, bounded at 60s' \
    "$TMP/runs/bounds-reached-gpu/stdout" &&
  grep -q '^machine-verify: device probe: cuda: answered in ' "$TMP/runs/bounds-reached-gpu/stdout"
report $? 'bounds-reached-gpu: a CPU pin over a reached GPU stanza gets both bounds for that GPU' \
  "$TMP/runs/bounds-reached-gpu"
BACKEND=hip UNAME=Linux check_case test-cap-lifted slow-test 0 'verified .*backend=hip' --test @fixture --test-cap 0
grep -qx 'per-test cap:  none (--test-cap 0)' "$TMP/runs/test-cap-lifted/stdout"
report $? 'test-cap-lifted: --test-cap 0 lets a GPU trip'\''s slow test finish' "$TMP/runs/test-cap-lifted"
check_refusal test-cap-word '^machine-verify: test cap must be a non-negative integer$' --test-cap 2x
check_refusal probe-cap-zero '^machine-verify: probe cap must be a positive integer$' --probe-cap 0
BACKEND=hip UNAME=Linux check_case probe-hang probe-hang 69 \
  '^machine-verify: device probe: a fresh device query for hip did not answer within 1s: the$' --test @fixture \
  --probe-cap 1
mv_ok=0
! grep -q '@fixture' "$TMP/runs/probe-hang/audit" || mv_ok=1
grep -q '^  hip: NO ANSWER within 1s; the query was killed$' "$TMP/runs/probe-hang/stdout" || mv_ok=1
read -r mv_query mv_args <"$TMP/runs/probe-hang/audit.probe" || mv_ok=1
[ "$mv_args" = --ocannl_backend=hip ] || mv_ok=1
if [ -n "${mv_query:-}" ] && running "$mv_query"; then kill -KILL "$mv_query"; mv_ok=1; fi
report "$mv_ok" 'probe-hang: the wedged device ends the trip before any operation, the query killed' "$TMP/runs/probe-hang"
# A per-command cap shorter than --probe-cap ends the query first: the device is unjudged, and the
# trip stops there with the cap's 142 rather than going on to use it (Codex review round 1 on PR
# #1172).
BACKEND=hip UNAME=Linux check_case probe-past-command-cap probe-hang 142 \
  '^machine-verify: device probe: the query did not finish \(exit 142\); nothing more runs on an unjudged device$' \
  --test @fixture --probe-cap 60 --cap 2
! grep -q '@fixture' "$TMP/runs/probe-past-command-cap/audit"
report $? 'probe-past-command-cap: no operation ran after the unfinished query' "$TMP/runs/probe-past-command-cap"
read -r mv_query mv_args <"$TMP/runs/probe-past-command-cap/audit.probe" &&
  if running "$mv_query"; then kill -KILL "$mv_query"; fi
BACKEND=hip UNAME=Linux check_case probe-answer success 0 'verified .*backend=hip' --test @fixture
grep -q '^machine-verify: device probe: hip: answered in [0-9.]*s$' "$TMP/runs/probe-answer/stdout" &&
  grep -q '|hip|build -j 4 @fixture$' "$TMP/runs/probe-answer/audit"
report $? 'probe-answer: an answering device is recorded and the trip runs' "$TMP/runs/probe-answer"
}
harness_leg_run '6: the per-test cap and the device probe' leg_6

leg_7() {
# The deprecated name forwards every argument and says so on stderr.
shim_case() { # NAME
  local ok=0
  run_case "$SHIM" "$1" success --test @fixture || ok=1
  [ "$(cat "$TMP/runs/$1/rc")" = 0 ] || ok=1
  grep -qx 'remote-verify.sh: deprecated name; forwarding to tools/machine-verify.sh' "$TMP/runs/$1/stdout" || ok=1
  grep -q "^machine-verify: verified .*commit=$SHA backend=cc" "$TMP/runs/$1/stdout" || ok=1
  grep -q '|cc|build -j 4 @fixture' "$TMP/runs/$1/audit" || ok=1
  report "$ok" "$1: forwards to machine-verify.sh with a deprecation line" "$TMP/runs/$1"
}
shim_case shim-ssh
ENDPOINT=127.0.0.1 shim_case shim-local
[ "$(used_transport shim-local)" = local ] && [ "$(used_transport shim-ssh)" = ssh ]
report $? 'shim: placement is decided by machine-verify.sh, not by the old name'
}
harness_leg_run '7: the deprecated remote-verify.sh name forwards' leg_7

# The per-command cap's slow budget (gh-ocannl-2106) and its oracles: leg 10 runs them, and the
# negative controls (leg 9) run them against mutants. A trip copy whose SLOW_RUN_CAP_DEFAULT is 2s
# makes the budget observable: the fake action of `@fixture` and `@fixture/slow-fixture` takes 4s
# in the slow-test mode, so a kill at 142 is the slow budget applied, and a pass is the ordinary
# 5400s (or an explicit --cap) applied. Every other bound stays clear of 4s (CPU backend: no
# per-test cap; the trip cap is 30s).
shrunk_slow_budget() { # SUBJECT NAME -> the driver of a copy of SUBJECT's tools with a 2s slow budget
  local from=${1%/*} dir=$TMP/slow-budget/$2
  mkdir -p "$dir" && cp "$from"/*.sh "$dir/" || return 1
  sed 's/^SLOW_RUN_CAP_DEFAULT=.*/SLOW_RUN_CAP_DEFAULT=2/' "$from/per-test-cap.sh" >"$dir/per-test-cap.sh" &&
    grep -qx 'SLOW_RUN_CAP_DEFAULT=2' "$dir/per-test-cap.sh" || return 1
  printf '%s' "$dir/machine-verify.sh"
}
slow_budget_line='^machine-verify: per-command cap: 2s for @fixture/slow-fixture \(the slow default, SLOW_RUN_CAP_DEFAULT of tools/per-test-cap.sh\)$'
# By default a slow alias's commands get the slow budget, not the ordinary 5400s.
slow_cap_oracle() {
  local subject name=$2
  subject=$(shrunk_slow_budget "$1" "$name") || return 1
  MV_CAP= run_case "$subject" "$name" slow-test --test @fixture/slow-fixture || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 142 ] && grep -qx 'machine-verify: exit: 142' "$TMP/runs/$name/stdout" &&
    grep -qE "$slow_budget_line" "$TMP/runs/$name/stdout"
}
# An explicit --cap bounds a slow alias too, above the slow budget here.
explicit_cap_oracle() {
  local subject name=$2
  subject=$(shrunk_slow_budget "$1" "$name") || return 1
  run_case "$subject" "$name" slow-test --test @fixture/slow-fixture --cap 10 || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] &&
    grep -q "^machine-verify: verified .*commit=$SHA backend=cc" "$TMP/runs/$name/stdout" &&
    grep -qx 'per-command cap: 10s (--cap)' "$TMP/runs/$name/stdout" &&
    ! grep -q '^machine-verify: per-command cap: ' "$TMP/runs/$name/stdout"
}

# The credential probe and its oracles: leg 8 runs them, and the negative
# controls (leg 9) run them against mutants.
credential_probe='test -z "${GH_TOKEN+x}${FOO_API_KEY+x}" && test "${FIXTURE_REMOTE_PLAIN:-}" = kept && echo "probe credentials: absent, plain variable kept"'
credential_oracle() {
  local subject=$1 name=$2
  REMOTE_CREDS=1 run_case "$subject" "$name" success --test @fixture --run "$credential_probe" || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] &&
    grep -qx 'probe credentials: absent, plain variable kept' "$TMP/runs/$name/stdout"
}
switch_credential_oracle() {
  local subject=$1 name=$2
  REMOTE_CREDS=1 SWITCH_CREDS=1 run_case "$subject" "$name" success --test @fixture \
    --run "$credential_probe" || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] &&
    grep -qx 'probe credentials: absent, plain variable kept' "$TMP/runs/$name/stdout"
}

leg_8() {
# Credentials in BOX's login environment reach neither dune nor a --run probe (gh-ocannl-1280),
# while a plain variable of that environment reaches both. The fake dune refuses a credential on
# every build of every case; this one is where the far side has some to remove.
REMOTE_CREDS=1 check_case credentials-ssh success 0 "verified .*commit=$SHA backend=cc" --test @fixture \
  --run "$credential_probe"
grep -qx 'probe credentials: absent, plain variable kept' "$TMP/runs/credentials-ssh/stdout" &&
  grep -qx 'credential variables: removed inside every opam exec (tools/credential-env.sh)' \
    "$TMP/runs/credentials-ssh/stdout" &&
  grep -q '|cc|build -j 4 @fixture' "$TMP/runs/credentials-ssh/audit"
report $? 'credentials-ssh: the probe and every build ran without the box credentials' "$TMP/runs/credentials-ssh"
# And where the opam switch's own environment sets them: `opam exec` rebuilds the environment, so
# the far side scrubs inside it.
REMOTE_CREDS=1 SWITCH_CREDS=1 check_case credentials-switch success 0 "verified .*commit=$SHA backend=cc" \
  --test @fixture --run "$credential_probe"
grep -qx 'probe credentials: absent, plain variable kept' "$TMP/runs/credentials-switch/stdout" &&
  grep -q '|cc|build -j 4 @fixture' "$TMP/runs/credentials-switch/audit"
report $? 'credentials-switch: credentials the opam switch sets reach neither the probe nor a build' \
  "$TMP/runs/credentials-switch"
}
harness_leg_run '8: credentials reach neither dune nor a probe' leg_8

# Process supervisor cancellation races (gh-ocannl-2540): CORE::GLOBAL::fork,
# kill, and waitpid hooks drive the exact supervisor program that
# machine-verify.sh runs locally and ships to machine-verify-far.sh into the
# fork-window, reap-reentry, late-alarm, and uninterruptible-post-KILL paths
# without relying on CPU load.
cat >"$TMP/ForkHook.pm" <<'PERL'
package ForkHook;
use strict;
use warnings;
use POSIX ();
my ($child_pid, $reentry_sent, $kill_sent, $post_kill_polls);
BEGIN {
  $post_kill_polls = 0;
  *CORE::GLOBAL::fork = sub () {
    my $mode = $ENV{MV_SUP_MODE} // "";
    my $p = CORE::fork();
    return $p unless defined $p;
    if (!$p) {
      $child_pid = $$;
      if (my $pf = $ENV{MV_SUP_CHILD_PID}) {
        if (open my $fh, ">", "$pf.tmp") {
          print $fh "$$\n";
          close $fh;
          rename "$pf.tmp", $pf;
        }
      }
      if ($mode eq "child_term") {
        CORE::kill("TERM", $$);
        select undef, undef, undef, 0.05;
        if (my $af = $ENV{MV_SUP_AFTER_KILL}) {
          if (open my $fh, ">", $af) { print $fh "survived\n"; close $fh; }
        }
      } elsif ($mode eq "delay_child" && $ENV{MV_SUP_GATE}) {
        for (1 .. 1000) {
          last if -e $ENV{MV_SUP_GATE};
          select undef, undef, undef, 0.01;
        }
      }
      return 0;
    }
    if ($mode eq "parent_term_after_ready") {
      my $ready = $ENV{MV_SUP_READY};
      for (1 .. 400) {
        last if -e $ready;
        select undef, undef, undef, 0.01;
      }
      CORE::kill("TERM", $$);
    } elsif ($mode eq "delay_child") {
      if (my $pf = $ENV{MV_SUP_CHILD_PID}) {
        for (1 .. 400) {
          last if -e $pf;
          select undef, undef, undef, 0.01;
        }
      }
      CORE::kill("TERM", $$);
    }
    return $p;
  };
  *CORE::GLOBAL::kill = sub {
    my ($sig, @pids) = @_;
    my $mode = $ENV{MV_SUP_MODE} // "";
    if ($mode eq "unreapable_kill" && ($sig eq "TERM" || $sig eq "KILL") && @pids && $pids[0] < 0) {
      if ($sig eq "KILL") {
        $kill_sent = 1;
        if (my $kf = $ENV{MV_SUP_KILL_SENT}) {
          if (open my $fh, ">", $kf) { print $fh "sent\n"; close $fh; }
        }
      }
      return 1;
    }
    my $r = CORE::kill($sig, @pids);
    if ($sig eq "TERM" && @pids && $pids[0] < 0) {
      if ($mode eq "delay_child" && $ENV{MV_SUP_GATE}) {
        if (open my $fh, ">", $ENV{MV_SUP_GATE}) { close $fh; }
      }
      if (my $kl = $ENV{MV_SUP_KILL_LOG}) {
        if (open my $fh, ">>", $kl) { print $fh "$sig @pids rc=$r\n"; close $fh; }
      }
      if ($mode eq "reentry_hup") {
        if (!$reentry_sent) {
          $reentry_sent = 1;
          if (my $hf = $ENV{MV_SUP_HUP_SENT}) {
            if (open my $fh, ">", $hf) { print $fh "sent\n"; close $fh; }
          }
          CORE::kill("HUP", $$);
          select undef, undef, undef, 0.05;
        }
        if (my $rf = $ENV{MV_SUP_RELEASE}) {
          if (open my $fh, ">", $rf) { print $fh "release\n"; close $fh; }
        }
      }
    }
    return $r;
  };
  *CORE::GLOBAL::waitpid = sub ($$) {
    my ($p, $flags) = @_;
    my $mode = $ENV{MV_SUP_MODE} // "";
    if ($mode eq "unreapable_kill") {
      if ($flags & POSIX::WNOHANG()) {
        if ($kill_sent) {
          $post_kill_polls++;
          if (my $pf = $ENV{MV_SUP_POST_KILL_POLLS}) {
            if (open my $fh, ">", $pf) { print $fh "$post_kill_polls\n"; close $fh; }
          }
        }
        return 0;
      }
      if ($kill_sent && $flags == 0) {
        if (my $bf = $ENV{MV_SUP_BLOCKING_WAIT}) {
          if (open my $fh, ">", $bf) { print $fh "blocking\n"; close $fh; }
        }
        POSIX::_exit(99);
      }
    }
    my $r = CORE::waitpid($p, $flags);
    if ($mode eq "late_alarm" && $flags == 0 && $r > 0) {
      if (my $af = $ENV{MV_SUP_ALRM_SENT}) {
        if (open my $fh, ">", $af) { print $fh "sent\n"; close $fh; }
      }
      CORE::kill("ALRM", $$);
      select undef, undef, undef, 0.02;
    } elsif ($mode eq "leader_exited_descendant" && $flags == 0 && $r > 0) {
      if (my $sf = $ENV{MV_SUP_TERM_SENT}) {
        if (open my $fh, ">", $sf) { print $fh "sent\n"; close $fh; }
      }
      CORE::kill("TERM", $$);
      select undef, undef, undef, 0.02;
    }
    return $r;
  };
}
END {
  # Runs only on normal Perl exit (e.g. an inherited $reap handler calling exit),
  # never on default-action kernel SIGTERM death or POSIX::_exit.
  if (defined $child_pid && $$ == $child_pid && $ENV{MV_SUP_CHILD_END}) {
    if (open my $fh, ">", $ENV{MV_SUP_CHILD_END}) { print $fh "end\n"; close $fh; }
  }
}
1;
PERL
mv_sq() { printf "'%s'" "$(printf %s "$1" | sed "s/'/'\\\\''/g")"; }
# Capture the exact Perl supervisor program SUBJECT executes locally AND ships
# as positional arg 12 to machine-verify-far.sh, asserting both are non-empty
# and byte-identical without reading sweep-supervisor.sh directly.
capture_supervisor() { # SUBJECT RUN_DIR
  local subject=$1 dir=$2 from=${1%/*} git_dir=${REAL_GIT%/*}
  mkdir -p "$dir/tools" "$dir/bin" || return 1
  cp "$from"/*.sh "$dir/tools/" || return 1
  cat >"$dir/tools/machine-verify-far.sh" <<SH
#!/bin/sh
printf '%s' "\${12}" >$(mv_sq "$dir/far-supervisor.pl")
exit 0
SH
  cat >"$dir/bin/perl" <<SH
#!/usr/bin/env bash
if [ "\${1:-}" = -e ] && [ \$# -ge 2 ] && [ ! -e $(mv_sq "$dir/local-supervisor.pl") ]; then
  printf '%s' "\$2" >$(mv_sq "$dir/local-supervisor.pl")
fi
exec $(mv_sq "$REAL_PERL") "\$@"
SH
  cat >"$dir/bin/ssh" <<'SH'
#!/usr/bin/env bash
while [ "$#" -gt 1 ]; do shift; done
exec /bin/sh -c "$1"
SH
  chmod +x "$dir/tools/machine-verify-far.sh" "$dir/bin/perl" "$dir/bin/ssh" || return 1
  env -i PATH="$dir/bin:$git_dir:/usr/bin:/bin:/usr/sbin:/sbin" HOME="$TMP/home" \
    bash "$dir/tools/machine-verify.sh" loopback fixture --ssh --trip-cap 30 \
    >"$dir/capture.stdout" 2>&1 || return 1
  # sq() strips trailing newlines via command substitution; compare modulo that.
  [ -s "$dir/local-supervisor.pl" ] && [ -s "$dir/far-supervisor.pl" ] &&
    [ "$(cat "$dir/local-supervisor.pl")" = "$(cat "$dir/far-supervisor.pl")" ]
}
# 1. Signal arriving in the child inside fork() before handler reset or setpgid:
# must stay masked across fork(), never invoke Perl $reap/END, and terminate
# cleanly on default SIGTERM before exec @ARGV once unmasked.
supervisor_child_term_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 cpid after_kill child_end execd alive=no
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  register_fixture_pid "$run/child.pid" "$run"
  MV_SUP_MODE=child_term MV_SUP_CHILD_PID=$run/child.pid \
    MV_SUP_AFTER_KILL=$run/after-kill MV_SUP_CHILD_END=$run/child-end \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 30 \
      /bin/sh -c ': >"$1"' _ "$run/execd" 2>"$run/stderr" || rc=$?
  cpid=$(cat "$run/child.pid" 2>/dev/null || true)
  after_kill=$([ -e "$run/after-kill" ] && echo yes || echo no)
  child_end=$([ -e "$run/child-end" ] && echo yes || echo no)
  execd=$([ -e "$run/execd" ] && echo yes || echo no)
  if [ -n "$cpid" ] && pid_alive "$cpid"; then
    alive=yes
    kill_fixture_pid "$cpid" "$run"
  fi
  printf 'rc=%s cpid=%s after_kill=%s child_end=%s execd=%s alive=%s\n' \
    "$rc" "${cpid:-missing}" "$after_kill" "$child_end" "$execd" "$alive" >"$run/stdout"
  [ "$rc" -eq 143 ] && [ -n "$cpid" ] && [ "$after_kill" = yes ] &&
    [ "$child_end" = no ] && [ "$execd" = no ] && [ "$alive" = no ]
}
# 2. Signal arriving in the parent inside fork() after child execs: must be
# masked across fork() so the supervisor reaps the child rather than exiting
# with $pid unset or dying on SIG_DFL and orphaning it.
supervisor_parent_term_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 cpid alive=no
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  register_fixture_pid "$run/proc.pid" "$run"
  MV_SUP_MODE=parent_term_after_ready MV_SUP_READY=$run/proc.ready \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 30 \
      /bin/sh -c 'printf "%s\n" "$$" >"$1.pid"; : >"$1.ready"; exec "$2" -e '\''sleep 30'\'' "$1"' \
      _ "$run/proc" "$REAL_PERL" 2>"$run/stderr" || rc=$?
  cpid=$(cat "$run/proc.pid" 2>/dev/null || true)
  if [ -n "$cpid" ] && pid_alive "$cpid"; then
    alive=yes
    kill_fixture_pid "$cpid" "$run"
  fi
  printf 'rc=%s cpid=%s alive=%s\n' "$rc" "${cpid:-missing}" "$alive" >"$run/stdout"
  [ "$rc" -eq 143 ] && [ -n "$cpid" ] && [ "$alive" = no ]
}
# 3. Signal arriving in the parent while child is held before setpgid(0, 0):
# parent-side setpgid puts the child into -$pid before unblocking, so group
# TERM hits -$pid and reaps the child before exec @ARGV runs.
supervisor_delay_child_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 cpid execd group_hit=no alive=no
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  register_fixture_pid "$run/child.pid" "$run"
  MV_SUP_MODE=delay_child MV_SUP_CHILD_PID=$run/child.pid \
    MV_SUP_GATE=$run/gate MV_SUP_KILL_LOG=$run/kills \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 30 \
      /bin/sh -c ': >"$1"' _ "$run/execd" 2>"$run/stderr" || rc=$?
  cpid=$(cat "$run/child.pid" 2>/dev/null || true)
  execd=$([ -e "$run/execd" ] && echo yes || echo no)
  grep -qE '^TERM -[0-9]+ rc=[1-9]' "$run/kills" 2>/dev/null && group_hit=yes
  if [ -n "$cpid" ] && pid_alive "$cpid"; then
    alive=yes
    kill_fixture_pid "$cpid" "$run"
  fi
  printf 'rc=%s cpid=%s group_hit=%s execd=%s alive=%s\n' \
    "$rc" "${cpid:-missing}" "$group_hit" "$execd" "$alive" >"$run/stdout"
  [ "$rc" -eq 143 ] && [ -n "$cpid" ] && [ "$group_hit" = yes ] &&
    [ "$execd" = no ] && [ "$alive" = no ]
}
# 4. Another termination signal (HUP) delivered from inside the reap hook during
# the first group TERM does not re-enter cleanup or overwrite exit 143.
supervisor_reentry_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 sup waited rc=0 hup_sent=no term_kills=0 cpid alive=no
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  register_fixture_pid "$run/sup.pid" "$run"
  register_fixture_pid "$run/proc.pid" "$run"
  MV_SUP_MODE=reentry_hup MV_SUP_KILL_LOG=$run/kills \
    MV_SUP_HUP_SENT=$run/hup-sent MV_SUP_RELEASE=$run/proc.release \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 30 \
      /bin/sh -c 'trap "i=0; while [ ! -e \"\$1.release\" ] && [ \"\$i\" -lt 200 ]; do sleep 0.02; i=\$((i + 1)); done; exit 0" TERM; printf "%s\n" "$$" >"$1.pid"; : >"$1.ready"; j=0; while [ "$j" -lt 600 ]; do sleep 0.05; j=$((j + 1)); done' \
      _ "$run/proc" 2>"$run/stderr" &
  sup=$!
  printf '%s\n' "$sup" >"$run/sup.pid"
  waited=0
  until [ -e "$run/proc.ready" ] || [ "$waited" -ge 200 ]; do
    sleep 0.02
    waited=$((waited + 1))
  done
  kill -TERM "$sup" 2>/dev/null || true
  wait "$sup" || rc=$?
  cpid=$(cat "$run/proc.pid" 2>/dev/null || true)
  [ -e "$run/hup-sent" ] && hup_sent=yes
  if [ -f "$run/kills" ]; then term_kills=$(grep -c '^TERM ' "$run/kills" 2>/dev/null || true); fi
  : "${term_kills:=0}"
  if [ -n "$cpid" ] && pid_alive "$cpid"; then
    alive=yes
    kill_fixture_pid "$cpid" "$run"
  fi
  printf 'rc=%s hup_sent=%s term_kills=%s cpid=%s alive=%s\n' \
    "$rc" "$hup_sent" "$term_kills" "${cpid:-missing}" "$alive" >"$run/stdout"
  [ "$rc" -eq 143 ] && [ "$hup_sent" = yes ] && [ "$term_kills" -eq 1 ] &&
    [ -n "$cpid" ] && [ "$alive" = no ]
}
# 5. A direct child that stays unreapable past SIGKILL (uninterruptible I/O) is
# polled with WNOHANG for a bounded interval and the supervisor exits 142 rather
# than blocking forever in waitpid($pid, 0).
supervisor_unreapable_kill_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 cpid kill_sent=no blocking_wait=no polls=0
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  register_fixture_pid "$run/child.pid" "$run"
  MV_SUP_MODE=unreapable_kill MV_SUP_CHILD_PID=$run/child.pid \
    MV_SUP_KILL_SENT=$run/kill-sent MV_SUP_BLOCKING_WAIT=$run/blocking-wait \
    MV_SUP_POST_KILL_POLLS=$run/post-kill-polls \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 1 \
      "$REAL_PERL" -e 'sleep 30' "$run" 2>"$run/stderr" || rc=$?
  cpid=$(cat "$run/child.pid" 2>/dev/null || true)
  [ -n "$cpid" ] && kill_fixture_pid "$cpid" "$run"
  [ -e "$run/kill-sent" ] && kill_sent=yes
  [ -e "$run/blocking-wait" ] && blocking_wait=yes
  polls=$(cat "$run/post-kill-polls" 2>/dev/null || echo 0)
  printf 'rc=%s cpid=%s kill_sent=%s blocking_wait=%s post_kill_polls=%s\n' \
    "$rc" "${cpid:-missing}" "$kill_sent" "$blocking_wait" "$polls" >"$run/stdout"
  [ "$rc" -eq 142 ] && [ -n "$cpid" ] && [ "$kill_sent" = yes ] &&
    [ "$blocking_wait" = no ] && [ "$polls" -ge 1 ]
}
# 6. A late ALRM arriving immediately after main waitpid reaps a child that
# exited 42 preserves exit 42 without signalling the process group.
supervisor_late_alarm_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 alrm_sent=no term_kills=0
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  MV_SUP_MODE=late_alarm MV_SUP_ALRM_SENT=$run/alrm-sent MV_SUP_KILL_LOG=$run/kills \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 30 \
      /bin/sh -c 'exit 42' 2>"$run/stderr" || rc=$?
  [ -e "$run/alrm-sent" ] && alrm_sent=yes
  if [ -f "$run/kills" ]; then term_kills=$(grep -c '^TERM ' "$run/kills" 2>/dev/null || true); fi
  : "${term_kills:=0}"
  printf 'rc=%s alrm_sent=%s term_kills=%s\n' "$rc" "$alrm_sent" "$term_kills" >"$run/stdout"
  [ "$rc" -eq 42 ] && [ "$alrm_sent" = yes ] && [ "$term_kills" -eq 0 ]
}
# 6b. Cancellation arriving right after the leader exited while a descendant
# still runs in -$pid must still signal and clean up the process group rather
# than returning the leader's status with the descendant left alive.
supervisor_leader_exited_descendant_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 term_sent=no term_kills=0 dpid desc_alive=no
  mkdir -p "$run" || return 1
  if ! capture_supervisor "$subject" "$run"; then
    printf 'capture=failed\n' >"$run/stdout"
    return 1
  fi
  register_fixture_pid "$run/desc.pid" "$run"
  MV_SUP_MODE=leader_exited_descendant MV_SUP_TERM_SENT=$run/term-sent MV_SUP_KILL_LOG=$run/kills \
    "$REAL_PERL" -I"$TMP" -MForkHook "$run/local-supervisor.pl" 30 \
      /bin/sh -c '"$2" -e '\''open my $f, ">", "$ARGV[0].tmp" or die; print $f "$$\n"; close $f; rename "$ARGV[0].tmp", $ARGV[0]; sleep 30'\'' "$1.pid" "$1" & while [ ! -e "$1.pid" ]; do sleep 0.01; done; exit 0' \
      _ "$run/desc" "$REAL_PERL" 2>"$run/stderr" || rc=$?
  dpid=$(cat "$run/desc.pid" 2>/dev/null || true)
  [ -e "$run/term-sent" ] && term_sent=yes
  if [ -f "$run/kills" ]; then term_kills=$(grep -c '^TERM ' "$run/kills" 2>/dev/null || true); fi
  : "${term_kills:=0}"
  if [ -n "$dpid" ] && pid_alive "$dpid"; then
    desc_alive=yes
    kill_fixture_pid "$dpid" "$run"
  fi
  printf 'rc=%s term_sent=%s term_kills=%s dpid=%s desc_alive=%s\n' \
    "$rc" "$term_sent" "$term_kills" "${dpid:-missing}" "$desc_alive" >"$run/stdout"
  [ "$rc" -eq 143 ] && [ "$term_sent" = yes ] && [ "$term_kills" -ge 1 ] &&
    [ -n "$dpid" ] && [ "$desc_alive" = no ]
}
# 7. Launching local trip-timeout with TERM ignored on entry still delivers
# DEFAULT TERM to machine-verify-far.sh so its cleanup trap removes the worktree.
supervisor_ignore_term_oracle() { # SUBJECT NAME
  local subject=$1 name=$2 run=$TMP/runs/$2 rc=0 run_ok=0 cleanup_pass=no wt_left=no tpid wt
  mkdir -p "$run" || return 1
  register_fixture_pid "$run/audit.trip-pid" "$run"
  IGNORE_TERM=1 ENDPOINT=127.0.0.1 TRANSPORT=local run_case "$subject" "$name" trip-timeout --trip-cap 1 || run_ok=$?
  tpid=$(cat "$run/audit.trip-pid" 2>/dev/null || true)
  [ -n "$tpid" ] && kill_fixture_pid "$tpid" "$run"
  rc=$(cat "$run/rc" 2>/dev/null || echo missing)
  grep -q '^machine-verify: cleanup: PASS' "$run/stdout" 2>/dev/null && cleanup_pass=yes
  if [ -n "$(ls -A "$run/worktrees" 2>/dev/null)" ]; then
    wt_left=yes
    for wt in "$run/worktrees"/machine-verify.*; do
      [ -e "$wt" ] && "$REAL_GIT" -C "$run/repo" worktree remove --force "$wt" 2>/dev/null || true
    done
  fi
  printf 'run_ok=%s rc=%s cleanup_pass=%s wt_left=%s\n' "$run_ok" "$rc" "$cleanup_pass" "$wt_left" >>"$run/stdout"
  [ "$run_ok" -eq 0 ] && [ "$rc" = 142 ] && [ "$cleanup_pass" = yes ] && [ "$wt_left" = no ]
}

leg_9() {
# Negative controls run the same shipping oracle with one guard disabled. They
# must reach certification (or the leak the guard exists for) erroneously,
# rather than merely fail to parse/start. The pair is copied so the driver finds
# its procedure beside it, with exactly one of the files mutated.
mutant_pair() { # NAME driver|far|supervisor AWK_PROGRAM -> path of the pair's driver
  local dir=$TMP/mutants/$1 target
  case $2 in driver) target=$SRC ;; far) target=$FAR ;; supervisor) target=$SUPERVISOR ;; *) return 1 ;; esac
  mkdir -p "$dir" && cp "$SRC" "$FAR" "$BOX_JOBS" "$BATCH_BACKENDS" "$CREDENTIAL_ENV" "$PER_TEST_CAP" \
    "$DEVICE_PROBE" "$SUPERVISOR" "$dir/" || return 1
  awk "$3" "$target" >"$dir/${target##*/}" || return 1
  bash -n "$dir/${target##*/}" || return 1
  ! cmp -s "$target" "$dir/${target##*/}" || return 1
  printf '%s' "$dir/machine-verify.sh"
}
mutation_oracle() {
  local subject=$1 name=$2
  run_case "$subject" "$name" source-change || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] &&
    grep -q 'source changed after @check' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-source-assertion far '/^assert_source_state\(\) \{/ { print; print "  return 0"; next } { print }') ||
  { harness_abandon "cannot build the no-source-assertion mutant"; return; }
expect_rejected 'source assertion removed' "$mutated" mutation_oracle '^machine-verify: verified '
golden_mutation_oracle() {
  local subject=$1 name=$2
  run_case "$subject" "$name" golden-source-change --record-golden @golden || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] &&
    grep -q 'non-golden source change during golden recording' "$TMP/runs/$name/stdout"
}
# The containment check dropped: a commit that exists only in BOX's checkout,
# on a local branch, certifies as though the staging remote held it.
containment_oracle() {
  local subject=$1 name=$2
  REF=$UNPUSHED WANT_SHA=$UNPUSHED run_case "$subject" "$name" unpushed || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] &&
    grep -q 'is not reachable from any branch of origin' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-containment far '/^  \[ -n "\$containing" \] \|\|$/ { getline; next } { print }') ||
  { harness_abandon "cannot build the no-containment mutant"; return; }
expect_rejected 'commit containment removed' "$mutated" containment_oracle "^machine-verify: verified .*commit=$UNPUSHED "
# The namespace not emptied before the fetch: a leftover head from a killed
# verifier with the same PID certifies a commit no live branch contains.
stale_heads_oracle() {
  local subject=$1 name=$2
  REF=$UNPUSHED WANT_SHA=$UNPUSHED run_case "$subject" "$name" stale-heads || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] &&
    grep -q 'is not reachable from any branch of origin' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-namespace-clear far '/^  drop_heads \|\| fail "cannot clear leftover refs/ { next } { print }') ||
  { harness_abandon "cannot build the no-namespace-clear mutant"; return; }
expect_rejected 'leftover heads namespace kept' "$mutated" stale_heads_oracle "^machine-verify: verified .*commit=$UNPUSHED "
mutated=$(mutant_pair no-golden-scope far '/^assert_only_promoted_goldens\(\) \{/ { print; print "  return 0"; next } { print }') ||
  { harness_abandon "cannot build the no-golden-scope mutant"; return; }
expect_rejected 'golden scope removed' "$mutated" golden_mutation_oracle '^machine-verify: verified '
# The capability assertion dropped: an eligible device beside a complete
# rocWMMA tree certifies a scalar-only backend, the gh-ocannl-1070 blind spot.
tile_mma_oracle() {
  local subject=$1 name=$2
  BACKEND=hip run_case "$subject" "$name" lib-mma-none --expect-lib hipjit || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] &&
    grep -q 'tile-MMA capability missing' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-tile-mma-assertion far '/^    \[ "\$tile_mma" != none \] \|\|$/ { getline; next } { print }') ||
  { harness_abandon "cannot build the no-tile-mma-assertion mutant"; return; }
expect_rejected 'tile-MMA assertion removed' "$mutated" tile_mma_oracle '^machine-verify: verified .*tile_mma=none$'
# Every address counted as this machine's: --local then runs on the wrong box.
mismatch_oracle() {
  local subject=$1 name=$2
  run_case "$subject" "$name" success --local || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 2 ] &&
    grep -q '^machine-verify: --local refused' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-address-check driver '/print "\$ip ", \(bind/ { print "    print \"$ip here\\n\";"; next } { print }') ||
  { harness_abandon "cannot build the no-address-check mutant"; return; }
expect_rejected 'local-address check removed' "$mutated" mismatch_oracle '^machine-verify: verified '
# The caller's environment passed through: its opam switch outranks the
# checkout's, which an SSH session would never have seen.
leak_oracle() {
  local subject=$1 name=$2
  ENDPOINT=127.0.0.1 run_case "$subject" "$name" success || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] &&
    grep -q '^machine-verify: verified ' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-env-clear driver '/^  local_env=\(env -i\)$/ { print "  local_env=(env)"; next } { print }') ||
  { harness_abandon "cannot build the no-env-clear mutant"; return; }
expect_rejected 'local environment clearing removed' "$mutated" leak_oracle 'fixture: wrong opam switch: --switch=caller-switch'
# The box's width dropped for the former flat default: a GPU leg run without
# -j goes back to running above the box's cap, the case this issue was filed on.
width_oracle() {
  local subject=$1 name=$2
  BACKEND=cuda NVIDIA=present run_case "$subject" "$name" success --test @fixture || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] &&
    grep -q '|cuda|build -j 8 @fixture$' "$TMP/runs/$name/audit"
}
mutated=$(mutant_pair no-box-width far '/^if \[ -n "\$jobs" \]; then$/ { print "jobs=${jobs:-4}" } { print }') ||
  { harness_abandon "cannot build the no-box-width mutant"; return; }
expect_rejected 'box width ignored' "$mutated" width_oracle '^dune jobs:     4 \(explicit -j\)$'
# The width judged over the pinned backend alone: a reached stanza's GPU runs
# above the bridge's cap again.
reached_oracle() {
  local subject=$1 name=$2
  BACKEND=cc DXG=present NAMES='cuda:arrayjit/test/dune names it' run_case "$subject" "$name" success \
    --test @fixture || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] &&
    grep -q '|cc|build -j 2 @fixture$' "$TMP/runs/$name/audit"
}
mutated=$(mutant_pair pinned-backend-only far '/batch_resolve dune "\$log" build/ { print "      :"; next } { print }') ||
  { harness_abandon "cannot build the pinned-backend-only mutant"; return; }
expect_rejected 'reached backends ignored' "$mutated" reached_oracle '^dune jobs:     4 \(default; '
# The width withheld from a --run probe: its bare dune runs at dune's default.
probe_width_oracle() {
  local subject=$1 name=$2
  BACKEND=cc NVIDIA=present run_case "$subject" "$name" success \
    --run 'printf "probe width: %s\n" "${DUNE_JOBS:-unset}"' || return 1
  [ "$(cat "$TMP/runs/$name/rc")" = 0 ] && grep -qx 'probe width: 8' "$TMP/runs/$name/stdout"
}
mutated=$(mutant_pair no-probe-width far '{ sub(/ "DUNE_JOBS=\$jobs" sh -c/, " sh -c"); print }') ||
  { harness_abandon "cannot build the no-probe-width mutant"; return; }
expect_rejected 'probe width withheld' "$mutated" probe_width_oracle '^probe width: unset$'
# The credential scrub cut out of opam_exec: BOX's own token, and one its switch sets, reach dune.
mutated=$(mutant_pair no-credential-scrub far '{ sub(/ -- sh -c "\$switch_scrub" machine-verify-switch "\$@"$/, " -- env \"$@\""); print }') ||
  { harness_abandon "cannot build the no-credential-scrub mutant"; return; }
expect_rejected 'credential scrub removed (login environment)' "$mutated" credential_oracle \
  '^fixture: credentials reached dune$'
expect_rejected 'credential scrub removed (switch environment)' "$mutated" switch_credential_oracle \
  '^fixture: credentials reached dune$'
# The slow selection cut out: a slow alias keeps the ordinary 5400s and certifies past the budget.
mutated=$(mutant_pair no-slow-budget far '{ sub(/^    cap=\$SLOW_RUN_CAP_DEFAULT$/, "    cap=$ordinary_cap"); print }') ||
  { harness_abandon "cannot build the no-slow-budget mutant"; return; }
expect_rejected 'slow budget not selected' "$mutated" slow_cap_oracle '^machine-verify: verified '
# The explicit --cap not marked as explicit: the slow budget overrides the caller's cap.
mutated=$(mutant_pair no-explicit-cap driver '{ sub(/^      cap_explicit=1$/, "      :"); print }') ||
  { harness_abandon "cannot build the no-explicit-cap mutant"; return; }
expect_rejected 'explicit --cap ignored for a slow alias' "$mutated" explicit_cap_oracle '^machine-verify: exit: 142$'
# The supervisor's signal mask, parent-side setpgid, and reap re-entry guard
# (gh-ocannl-2540): mutating sweep-supervisor.sh proves both that the ForkHook
# oracles catch each race and that machine-verify.sh executes the shared file.
mutated=$(mutant_pair no-supervisor-mask supervisor '{ sub(/POSIX::sigprocmask\(POSIX::SIG_BLOCK\(\), \$sigmask, \$oldmask\) or die "sigprocmask: \$!";/, "# mutant: mask removed"); print }') ||
  { harness_abandon "cannot build the no-supervisor-mask mutant"; return; }
expect_rejected 'supervisor signal mask removed (child window)' "$mutated" supervisor_child_term_oracle \
  'after_kill=no'
expect_rejected 'supervisor signal mask removed (parent window)' "$mutated" supervisor_parent_term_oracle \
  'alive=yes'
mutated=$(mutant_pair no-supervisor-setpgid supervisor '{ sub(/POSIX::setpgid\(\$pid, \$pid\);/, "# mutant: parent setpgid removed"); print }') ||
  { harness_abandon "cannot build the no-supervisor-setpgid mutant"; return; }
expect_rejected 'supervisor parent setpgid removed' "$mutated" supervisor_delay_child_oracle \
  'group_hit=no execd=yes'
mutated=$(mutant_pair no-supervisor-reentry supervisor '{ sub(/\$SIG\{ALRM\} = \$SIG\{INT\} = \$SIG\{TERM\} = \$SIG\{HUP\} = "IGNORE";/, "# mutant: ignore removed"); print }') ||
  { harness_abandon "cannot build the no-supervisor-reentry mutant"; return; }
expect_rejected 'supervisor reap signal ignore removed' "$mutated" supervisor_reentry_oracle \
  'rc=129 .*term_kills=2'
mutated=$(mutant_pair blocking-post-kill-wait supervisor '/for \(1 \.\. 50\) \{/ { print "          1 while waitpid($pid, 0) < 0 && $! == POSIX::EINTR();"; skip=4; next } skip > 0 { skip--; next } { print }') ||
  { harness_abandon "cannot build the blocking-post-kill-wait mutant"; return; }
expect_rejected 'supervisor post-KILL wait made blocking' "$mutated" supervisor_unreapable_kill_oracle \
  'rc=99 .*blocking_wait=yes'
mutated=$(mutant_pair no-supervisor-late-alarm supervisor '{ sub(/exit \$completed if \$reaped && !kill\(0, -\$pid\);/, "# mutant: late-alarm exit removed"); print }') ||
  { harness_abandon "cannot build the no-supervisor-late-alarm mutant"; return; }
expect_rejected 'supervisor late-alarm status check removed' "$mutated" supervisor_late_alarm_oracle \
  'rc=142 .*term_kills=1'
mutated=$(mutant_pair skip-descendant-cleanup supervisor '{ sub(/exit \$completed if \$reaped && !kill\(0, -\$pid\);/, "exit $completed if $reaped;"); print }') ||
  { harness_abandon "cannot build the skip-descendant-cleanup mutant"; return; }
expect_rejected 'supervisor group liveness check removed on reaped leader' "$mutated" \
  supervisor_leader_exited_descendant_oracle 'rc=0 .*term_kills=0 .*desc_alive=yes'
mutated=$(mutant_pair no-supervisor-child-default supervisor '{ sub(/\$SIG\{ALRM\} = \$SIG\{INT\} = \$SIG\{TERM\} = \$SIG\{HUP\} = "DEFAULT";/, "# mutant: child default reset removed"); print }') ||
  { harness_abandon "cannot build the no-supervisor-child-default mutant"; return; }
expect_rejected 'supervisor child signal reset removed' "$mutated" supervisor_ignore_term_oracle \
  'cleanup_pass=no wt_left=yes'
}
harness_leg_run '9: negative controls: each guard removed loses its oracle' leg_9

leg_10() {
# Slow test operands get the slow budget (gh-ocannl-2106), as tools/test-run.sh classifies them; an
# ordinary alias and the trip's own commands keep the 5400s default; an explicit --cap wins.
slow_cap_oracle "$SRC" slow-cap-default
report $? 'slow-cap-default: a slow --test alias is bounded by SLOW_RUN_CAP_DEFAULT, not 5400s' \
  "$TMP/runs/slow-cap-default"
mv_slow=$(shrunk_slow_budget "$SRC" slow-cap-golden) &&
  MV_CAP= run_case "$mv_slow" slow-cap-golden slow-test --record-golden @fixture/slow-fixture &&
  [ "$(cat "$TMP/runs/slow-cap-golden/rc")" = 142 ] &&
  grep -qE "$slow_budget_line" "$TMP/runs/slow-cap-golden/stdout"
report $? 'slow-cap-golden: a slow --record-golden alias is bounded by the slow budget too' \
  "$TMP/runs/slow-cap-golden"
mv_slow=$(shrunk_slow_budget "$SRC" ordinary-cap-default) &&
  MV_CAP= run_case "$mv_slow" ordinary-cap-default slow-test --test @fixture &&
  [ "$(cat "$TMP/runs/ordinary-cap-default/rc")" = 0 ] &&
  grep -q "^machine-verify: verified .*commit=$SHA backend=cc" "$TMP/runs/ordinary-cap-default/stdout" &&
  grep -qx 'per-command cap: 5400s (the default; 2s for each command of a --test or --record-golden alias reaching @slow)' \
    "$TMP/runs/ordinary-cap-default/stdout" &&
  ! grep -q '^machine-verify: per-command cap: ' "$TMP/runs/ordinary-cap-default/stdout"
report $? 'ordinary-cap-default: an alias not reaching @slow keeps the ordinary 5400s' \
  "$TMP/runs/ordinary-cap-default"
explicit_cap_oracle "$SRC" slow-cap-explicit
report $? 'slow-cap-explicit: an explicit --cap bounds a slow alias instead of the slow budget' \
  "$TMP/runs/slow-cap-explicit"
}
harness_leg_run '10: the per-command cap'\''s slow budget' leg_10

leg_11() {
# Process supervisor signal races (gh-ocannl-2540) and zero-cap mode: the exact
# supervisor program machine-verify.sh runs locally and ships to
# machine-verify-far.sh masks INT/TERM/HUP across fork(), resets child signal
# dispositions to DEFAULT before unblocking, establishes -$pid on both sides,
# preserves a completed child's status on late ALRM, bounds post-KILL reaping,
# and ignores further signals while reaping.
supervisor_child_term_oracle "$SRC" supervisor-child-term
report $? 'supervisor-child-term: TERM in child across fork stays masked and never runs $reap' \
  "$(cat "$TMP/runs/supervisor-child-term/stdout" 2>/dev/null) ($TMP/runs/supervisor-child-term)"
supervisor_parent_term_oracle "$SRC" supervisor-parent-term
report $? 'supervisor-parent-term: TERM in parent across fork reaps the child without orphaning' \
  "$(cat "$TMP/runs/supervisor-parent-term/stdout" 2>/dev/null) ($TMP/runs/supervisor-parent-term)"
supervisor_delay_child_oracle "$SRC" supervisor-delay-child
report $? 'supervisor-delay-child: parent-side setpgid reaps a child signalled before setpgid(0, 0)' \
  "$(cat "$TMP/runs/supervisor-delay-child/stdout" 2>/dev/null) ($TMP/runs/supervisor-delay-child)"
supervisor_reentry_oracle "$SRC" supervisor-reentry
report $? 'supervisor-reentry: second signal during reap does not re-enter cleanup' \
  "$(cat "$TMP/runs/supervisor-reentry/stdout" 2>/dev/null) ($TMP/runs/supervisor-reentry)"
supervisor_unreapable_kill_oracle "$SRC" supervisor-unreapable-kill
report $? 'supervisor-unreapable-kill: bounded WNOHANG post-KILL reap exits 142 on an unreapable child' \
  "$(cat "$TMP/runs/supervisor-unreapable-kill/stdout" 2>/dev/null) ($TMP/runs/supervisor-unreapable-kill)"
supervisor_late_alarm_oracle "$SRC" supervisor-late-alarm
report $? 'supervisor-late-alarm: late ALRM after waitpid preserves child exit status 42' \
  "$(cat "$TMP/runs/supervisor-late-alarm/stdout" 2>/dev/null) ($TMP/runs/supervisor-late-alarm)"
supervisor_leader_exited_descendant_oracle "$SRC" supervisor-leader-exited-descendant
report $? 'supervisor-leader-exited-descendant: cancellation after leader exit still cleans up live descendants' \
  "$(cat "$TMP/runs/supervisor-leader-exited-descendant/stdout" 2>/dev/null) ($TMP/runs/supervisor-leader-exited-descendant)"
supervisor_ignore_term_oracle "$SRC" supervisor-ignore-term
report $? 'supervisor-ignore-term: local trip-cap cleanup succeeds even when launcher ignores TERM' \
  "$(tail -n 1 "$TMP/runs/supervisor-ignore-term/stdout" 2>/dev/null) ($TMP/runs/supervisor-ignore-term)"
MV_CAP= check_case zero-caps success 0 "verified .*commit=$SHA backend=cc" --cap 0 --trip-cap 0 --test @fixture
}
harness_leg_run '11: process supervisor signal races and zero-cap mode' leg_11

finish
