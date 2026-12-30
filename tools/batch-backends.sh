#!/usr/bin/env bash
# Which backends a tools/test-run.sh batch can hold -- the one resolution both
# of the runner's per-batch decisions read (gh-ocannl-1066): the dune width the
# batch runs at (the tightest cap any of its backends meets on this box,
# tools/box-jobs.sh) and the fleet slot it takes (`--cpu` only when none of its
# backends holds a GPU; gh-ocannl-1004). Sourced by tools/test-run.sh after
# tools/box-jobs.sh, from the repository root; never executed.
#
# Why one resolution: the width used to read OCANNL_BACKEND alone, while the
# slot resolved the backend properly, so the two answered "which backend does
# this batch hold" differently. A batch whose backend came from a test
# configuration rather than the environment got the right slot and the wrong
# width -- on a native minix hip batch, dune's default width, the SDMA
# exhaustion of gh-ocannl-1029.
#
# The backends are RESOLVED, not guessed, and an answer that cannot be read is
# every backend. Three sources, each adding to the set:
#   - The dune argv: `exec` runs a program that may pick any backend, so it is
#     every backend; a command-line `--ocannl_backend=<name>` adds that name.
#   - The stanzas the argv reaches that NAME a backend (`; ocannl-backend: cuda
#     -- …`, which env_var_deps enforces on every stanza that does not read the
#     configuration): they hold it whatever the configuration says.
#     `ocannl_slot_kind` (test/config, over Test_scan.Slot_kind) lists each
#     named backend with the first stanza naming it, says whether the
#     configuration counts (`reads config`), or answers unknown for an argv it
#     does not model.
#   - The configuration, which counts for every batch but two shapes
#     (gh-ocannl-1227): one whose targets are all on Slot_kind's short list of
#     configuration-free aliases (`@test/operations/scans`, `@metal-codegen`),
#     which holds only what their stanzas name, and a plain build of
#     compilation products (`build bin/x.exe`), which runs nothing.
#     test/operations/slot_kind_live keeps both true of the tree: no listed
#     alias reaches a configuration reader, what compilation builds first
#     reaches no backend, and every reader reads a configuration one of the
#     directories below resolves (gh-ocannl-1249). `ocannl_read_config`
#     (test/config, the same Utils resolution a test run makes: config file,
#     environment, command line), asked from each directory whose
#     `ocannl_config` a test can read -- test/config (copied by every test/*
#     directory and by bin/) and arrayjit/test (its own). No backend at all is
#     not cc: `Context.auto` then tries metal, cuda and hip, so it adds all
#     three.
# A reader that does not build, a read that fails, a name this does not know
# and an answer cut short are each every backend. So a misreading costs a
# narrower width or a wait for a GPU token, never a GPU batch at dune's default
# width or outside the tokens. For a run, test-run.sh also checks the final
# reader build's output on dune exit 1 for a located OCaml compiler error.
# That stops the run before the slot. The resolution stays unknown for plan
# and machine verification, and a failed read never counts as a build error.
#
# One answer is neither: a tree carrying a backend marker env_var_deps refuses
# (malformed, misplaced, or a second one on a stanza). ocannl_slot_kind then
# answers one `refused: <dune file>:<line>: <why>` line per such marker -- the
# decision is Scan.backend_marker_contract's, the one env_var_deps fails the
# tree on -- and batch_refused carries them. Reading that as every backend
# would take a GPU slot and a capped width for a typo the scan reports
# loudly; tools/test-run.sh refuses the batch instead (MARKER REFUSED, exit 2,
# before the slot and dune). batch_unknown is set beside it, so every reader
# of the resolution that does not refuse still fails closed.
#
# The readers are built by the run's first phase (tools/test-run.sh's
# `_resolve`, the supervisor's child), so the worktree lock, the run's cap, its
# process group and its signal handling cover them as they cover dune -- they
# are plain foreground commands here (gh-ocannl-1106). A few seconds warm, and
# their libraries are the batch's own anyway. OCANNL_TOOL_READ_CONFIG and
# OCANNL_TOOL_SLOT_KIND (both, or neither) name stand-ins for them, which is
# how tools/test-test-run.sh drives this without a build.
# The runner's own helper builds -- these readers, and tools/test-run.sh's
# device probe -- go through batch_helper_build (gh-ocannl-2742): without the
# caller's OCAMLPARAM, so its flags reach only the requested build, while
# Slot_kind still classifies the caller's environment, including its closed
# allowlist of OCAMLPARAM diagnostics. Both link arrayjit.ir (the readers
# through test_scan), so the constructor probe's temporary constructor
# (docs/agent-notes/build-and-test.md) rebuilds them with warning 8 fatal:
# where the caller set OCAMLPARAM, a build that failed is retried once with
# warnings non-fatal -- a value chosen here, never the caller's. The readers'
# output reaches the run's log only when they did not build, so a probe's
# warnings there are the requested build's alone.

# The directories whose `ocannl_config` a test run can read, relative to the
# repository root: the shared test configuration, and arrayjit's own.
BATCH_CONFIG_DIRS="test/config arrayjit/test"

# Every backend a batch could hold, for an answer that cannot be read.
BATCH_ALL_BACKENDS="cuda hip metal cc multidev_cc"

batch_known_backend() { # <name>; 0 iff it is a backend (a deprecated alias included)
  case ${1:-} in cc | multidev_cc | sync_cc | multicore_cc | cuda | hip | metal) return 0 ;; esac
  return 1
}

batch_canonical() { # <name>; the canonical name of a deprecated alias
  case $1 in
    sync_cc) printf 'cc' ;;
    multicore_cc) printf 'multidev_cc' ;;
    *) printf '%s' "$1" ;;
  esac
}

batch_holds=    # one line per backend the batch can hold: `<backend> <why>`
batch_unknown=  # non-empty: the set could not be read, and why -- every backend
batch_refused=  # the refused backend markers, one `<dune file>:<line>: <why>` per line
# shellcheck disable=SC2034  # read by tools/test-run.sh, which sources this file
batch_resolved= # non-empty once batch_resolve ran
batch_reader_failure= # optional destination for the final exit-1 output

batch_add() { # <backend> <why>; the first reason for a backend is kept
  local b
  b=$(batch_canonical "$1")
  case $'\n'$batch_holds in *$'\n'"$b "*) return 0 ;; esac
  batch_holds="$batch_holds$b $2"$'\n'
}

# The resolution's reasons, one line per backend, go to the run's log (where
# triage reads them) rather than the terminal, which gets the summary the width
# and slot announcements carry.
batch_say() { # <log> <line>
  printf 'test-run: batch: %s\n' "$2" >>"$1"
}

batch_summary() { # the batch's backends, for an announcement
  if [ -n "$batch_unknown" ]; then
    printf 'any backend (its backends are unread: %s)' "$batch_unknown"
  elif [ -z "$batch_holds" ]; then
    printf 'no backend'
  else
    batch_backends | paste -s -d ' ' - | sed 's/ /, /g'
  fi
}

# Whether this box has anything the resolution could change: a backend that
# meets a width cap here. A box with none (every macOS box, a Linux box without
# a GPU) needs the backends only for a fleet slot.
batch_box_has_hazard() {
  local b
  for b in $BATCH_ALL_BACKENDS; do
    [ -z "$(box_jobs_local_hazard "$b")" ] || return 0
  done
  return 1
}

# Resolves the batch's backends into batch_holds / batch_unknown, and says what
# it found. <dune> builds the readers, and its output is appended to <log>.
# The readers' answers go through files beside <log>, not pipes: a reader that
# leaves a background descendant holding its output must not hold the read.
batch_helper_build() { # <out> <dune> build <target>...; dune's output to <out>
  local out=$1 rc=0
  shift
  env -u OCAMLPARAM "$@" </dev/null >"$out" 2>&1 || rc=$?
  [ "$rc" != 0 ] && [ -n "${OCAMLPARAM:-}" ] || return "$rc"
  OCAMLPARAM=_,warn-error=-a "$@" </dev/null >"$out" 2>&1
}

# Whether the dune output in FILE is its refusal to start beside another dune
# holding the build directory's lock, in the wordings
# tools/typecheck-scan-cases.sh explains.
batch_dune_lock_held() { # FILE
  grep -qE 'Another Dune instance is currently running|instance has locked the (_build|build) directory|Build requests require a watch-mode server' "$1"
}

batch_build_readers() { # <dune> <log>; dune's status, 75 when another dune holds the lock
  local dune=$1 out=$2.readers rc=0
  batch_helper_build "$out" "$dune" build ./test/config/ocannl_read_config.exe ./test/config/ocannl_slot_kind.exe \
    || rc=$?
  [ "$rc" = 0 ] || cat "$out" >>"$2"
  [ "$rc" = 0 ] || ! batch_dune_lock_held "$out" || rc=75
  if [ "$rc" = 1 ] && [ -n "$batch_reader_failure" ]; then
    mv "$out" "$batch_reader_failure"
  else
    rm -f "$out"
  fi
  return "$rc"
}

batch_resolve() { # <dune> <log> dune-argv...
  local dune=$1 log=$2 a v reader reach out line rest b ended= d reads=
  shift 2
  batch_holds= batch_unknown= batch_refused= batch_resolved=1
  if [ "${1:-}" = exec ]; then
    batch_unknown="dune exec runs a program that may pick its own backend"
  fi
  # The argv the reachability tool reads: the caller's, less the backend
  # flags read here, which its closed grammar would take as unmodelled
  # (Codex review round 6 on PR #832).
  local -a reach_argv=()
  for a; do
    [ -z "$batch_unknown" ] || break
    case $a in
      --ocannl[_-]backend=*) v=${a#*=} ;;
      *ocannl[_-]backend*) v= ;;
      *) reach_argv+=("$a"); continue ;;
    esac
    if batch_known_backend "$v"; then
      batch_add "$v" "the command line names it ($a)"
    else
      batch_unknown="the command line names a backend this does not read ($a)"
    fi
  done
  if [ -z "$batch_unknown" ]; then
    # Where dune puts the readers: DUNE_BUILD_DIR moves the build tree (as
    # tools/ci-compiler-test.sh does), and a copy left under _build/default
    # would be missing -- or stale (Codex review round 4 on PR #803).
    local build_dir=${DUNE_BUILD_DIR:-_build}
    local built=0
    case $build_dir in /*) ;; *) build_dir=$PWD/$build_dir ;; esac
    if [ -n "${OCANNL_TOOL_READ_CONFIG:-}" ] && [ -n "${OCANNL_TOOL_SLOT_KIND:-}" ]; then
      reader=$OCANNL_TOOL_READ_CONFIG reach=$OCANNL_TOOL_SLOT_KIND
    else
      reader=$build_dir/default/test/config/ocannl_read_config.exe
      reach=$build_dir/default/test/config/ocannl_slot_kind.exe
      batch_build_readers "$dune" "$log" || built=$?
      case $built in
        0) ;;
        75) batch_unknown="another dune holds the lock of $build_dir; run this again once it is done" ;;
        *) batch_unknown="the backend readers did not build (the run's log has dune's output)" ;;
      esac
    fi
  fi
  if [ -z "$batch_unknown" ]; then
    if "$reach" ${reach_argv[@]+"${reach_argv[@]}"} </dev/null >"$log.reach" 2>/dev/null; then
      out=$(cat "$log.reach" 2>/dev/null)
    else
      # A failed read is not an answer, however complete what it printed
      # looks (Codex review round 5 on PR #832).
      batch_unknown="ocannl_slot_kind failed (exit $?)"
    fi
    rm -f "$log.reach"
  fi
  if [ -z "$batch_unknown" ]; then
    while IFS= read -r line; do
      [ -z "$ended" ] || { batch_unknown="ocannl_slot_kind answered past its end: '$line'"; break; }
      case $line in
        'names '*': '*)
          rest=${line#names }
          b=${rest%%: *}
          batch_known_backend "$b" ||
            { batch_unknown="ocannl_slot_kind named a backend this does not know: '$line'"; break; }
          batch_add "$b" "${rest#*: }"
          ;;
        'reads config: '*) reads=${line#reads config: } ;;
        # A refusal is kept whatever follows it: cut short or not, the tool
        # found a marker the contract refuses.
        'refused: '*) batch_refused="$batch_refused${line#refused: }"$'\n' ;;
        end) ended=1 ;;
        'unknown: '*) batch_unknown=${line#unknown: }; break ;;
        *) batch_unknown="ocannl_slot_kind answered '${line}'"; break ;;
      esac
    done <<<"$out"
    [ -n "$batch_unknown" ] || [ -n "$ended" ] ||
      batch_unknown="ocannl_slot_kind's answer was cut short: '${out}'"
    [ -z "$batch_refused" ] ||
      batch_unknown="the tree carries a backend marker env_var_deps refuses"
  fi
  if [ -z "$batch_unknown" ] && [ -n "$reads" ]; then
    batch_say "$log" "reads the configuration: $reads"
    for d in $BATCH_CONFIG_DIRS; do
      if ! (cd "$d" && exec "$reader" --read=backend --output=stdout) </dev/null >"$log.read" 2>/dev/null; then
        rm -f "$log.read"
        batch_unknown="the backend $d resolves is unreadable"
        break
      fi
      b=$(cat "$log.read" 2>/dev/null)
      rm -f "$log.read"
      if [ -z "$b" ]; then
        for v in metal cuda hip; do
          batch_add "$v" "$d resolves no backend, so Context.auto tries the GPUs first"
        done
      elif batch_known_backend "$b"; then
        if [ -n "${OCANNL_BACKEND:-}" ] && [ "$(batch_canonical "$OCANNL_BACKEND")" = "$(batch_canonical "$b")" ]; then
          batch_add "$b" "$d resolves backend=$b, from OCANNL_BACKEND"
        else
          batch_add "$b" "$d resolves backend=$b"
        fi
      else
        batch_unknown="$d resolves backend=$b, which this does not know"
        break
      fi
    done
  fi
  if [ -n "$batch_refused" ]; then
    while IFS= read -r line; do
      [ -z "$line" ] || batch_say "$log" "refused marker: $line"
    done <<<"$batch_refused"
  fi
  if [ -n "$batch_unknown" ]; then
    batch_say "$log" "its backends are unread, so it is taken to hold any: $batch_unknown"
  elif [ -z "$batch_holds" ]; then
    batch_say "$log" "holds no backend: it reaches no stanza that names one or reads the configuration"
  else
    [ -n "$reads" ] ||
      batch_say "$log" "reads no configuration: no stanza it reaches selects its backend from one"
    while IFS=' ' read -r b rest; do
      [ -z "$b" ] || batch_say "$log" "holds $b: $rest"
    done <<<"$batch_holds"
  fi
  return 0
}

# The backends the width and the kind are judged over, one per line: the
# resolved ones, or every backend for an unread answer.
batch_backends() {
  local b rest
  if [ -n "$batch_unknown" ]; then
    # shellcheck disable=SC2086  # the list is word-split on purpose
    printf '%s\n' $BATCH_ALL_BACKENDS
  else
    while IFS=' ' read -r b rest; do [ -z "$b" ] || printf '%s\n' "$b"; done <<<"$batch_holds"
  fi
}

batch_kind() { # prints cpu when no backend of the batch holds a GPU, else gpu
  local b
  while IFS= read -r b; do
    box_jobs_cpu_backend "$b" || { printf 'gpu'; return 0; }
  done < <(batch_backends)
  printf 'cpu'
}

# The tightest width any of the batch's backends meets here, with the backend
# and hazard that set it (the first to reach that width). Empty when none does.
batch_width_cap= batch_width_backend= batch_width_hazard=
batch_width() {
  local b hazard c
  batch_width_cap= batch_width_backend= batch_width_hazard=
  while IFS= read -r b; do
    hazard=$(box_jobs_local_hazard "$b")
    c=$(box_jobs_hazard_cap "$hazard")
    [ -n "$c" ] || continue
    if [ -z "$batch_width_cap" ] || [ "$c" -lt "$batch_width_cap" ]; then
      batch_width_cap=$c batch_width_backend=$b batch_width_hazard=$hazard
    fi
  done < <(batch_backends)
}

batch_why() { # <backend>; why the batch holds it
  local b rest
  if [ -n "$batch_unknown" ]; then
    printf 'its backends are unread (%s)' "$batch_unknown"
    return 0
  fi
  while IFS=' ' read -r b rest; do
    [ "$b" = "$1" ] && { printf '%s' "$rest"; return 0; }
  done <<<"$batch_holds"
}
