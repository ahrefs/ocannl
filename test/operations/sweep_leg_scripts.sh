#!/usr/bin/env bash
# The diagnostic legs' own scripts (gh-ocannl-1705) run against a fake `dune` on PATH, which records
# each call's arguments and the environment the leg pins, and answers with a canned report and
# status. The fixture checks each wrapper's documented verdict and exit status, including when
# the WARNING arm fires, and checks that no credential reaches Dune. No backend runs.
# The missing-Python control removes only the literal command-v/verdict guard from a scratch copy.
set -Eeuo pipefail
. "$(dirname "$0")/../../scripts/harness-support.sh"
harness_args
harness_scratch ocannl-sweep-legs
trap 'printf "sweep_leg_scripts: line %s failed: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR
tmp=$TMP
leg_tools=$(cd "$(dirname "$0")/../../tools" && pwd)
absent() {
  local rc=0
  grep -q "$@" || rc=$?
  [ "$rc" -eq 1 ]
}

leg_root=$tmp/leg-scripts
leg_bin=$tmp/leg-bin
mkdir -p "$leg_root/tools" "$leg_bin"
for leg in vendor-idents-check.sh cuda-tf32-parity.sh cuda-native-ptx-rerun.sh ci-failed-rules.sh \
  credential-env.sh environment-refusals.sh opam-env.sh; do
  cp "$leg_tools/$leg" "$leg_root/tools/$leg"
done
leg_calls=$tmp/leg-dune.calls
cat >"$leg_bin/dune" <<'EOF_LEG_DUNE'
#!/bin/sh
printf '%s | backend=%s ptx=%s tf32=%s parity=%s materialize=%s fixture=%s credentials=%s\n' "$*" \
  "${OCANNL_BACKEND:-}" "${OCANNL_CUDA_PTX_TARGET:-}" "${OCANNL_TF32_MATMULS:-}" \
  "${BENCH_PARITY:-}" "${BENCH_MATERIALIZE:-}" "${BENCH_FIXTURE:-}" \
  "${GH_TOKEN+GH_TOKEN}${FOO_API_KEY+FOO_API_KEY}" >>"$LEG_DUNE_CALLS"
# The parity's separate build step answers on its own.
case " $* " in
  " build --no-print-directory "*) exit "${LEG_DUNE_PREBUILD_RC:-0}" ;;
esac
[ -z "${LEG_DUNE_OUT:-}" ] || printf '%s\n' "$LEG_DUNE_OUT"
exit "${LEG_DUNE_RC:-0}"
EOF_LEG_DUNE
chmod +x "$leg_bin/dune"
run_leg() { # script args... -- its output in leg_out, its status in leg_rc
  # Unset what the legs pin: an ambient one (the native-PTX leg reruns this very harness) would
  # otherwise read as the leg's own.
  # Clear the inherited ERR trap inside the command substitution as well as guarding with `if`:
  # under `set -E`, Bash 3.2 (macOS `/bin/bash`) fires ERR inside `$(...)` on expected non-zero
  # probes even on the left of `||` or inside an `if` condition.
  # A Bash startup hook could also restore host tools to a fixture PATH.
  if leg_out=$(trap - ERR; env -u BASH_ENV -u OCANNL_BACKEND -u OCANNL_CUDA_PTX_TARGET -u OCANNL_TF32_MATMULS -u BENCH_PARITY \
    -u BENCH_MATERIALIZE -u BENCH_FIXTURE PATH="${leg_path:-$leg_bin:$PATH}" LEG_DUNE_CALLS="$leg_calls" \
    GH_TOKEN=fixture-not-a-token FOO_API_KEY=fixture-not-a-key \
    bash "$leg_root/tools/$1" "${@:2}" 2>&1); then
    leg_rc=0
  else
    leg_rc=$?
  fi
}
leg_verdict() { printf '%s\n' "$leg_out" | tail -n 1; }

# vendor-idents: the tool's own verdict and counts, its status mapped; a status with no verdict line
# of the tool's is a build's or a crash's, never a stale table.
: >"$leg_calls"
LEG_DUNE_OUT='fail, yet kernel_ident passes them through (missing from the table): 0
in the table, yet compile as kernel names (superfluous): 0
verdict: the cuda table holds for this toolchain' LEG_DUNE_RC=0 run_leg vendor-idents-check.sh cuda
[ "$leg_rc" -eq 0 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: holds (the cuda table holds for this toolchain)' ]
grep -qx 'exec --no-print-directory tools/vendor_idents.exe -- cuda | .* credentials=' "$leg_calls"
LEG_DUNE_OUT='fail, yet kernel_ident passes them through (missing from the table): 2
in the table, yet compile as kernel names (superfluous): 1
verdict: the hip table differs from this toolchain'"'"'s measurement' LEG_DUNE_RC=1 \
  run_leg vendor-idents-check.sh hip
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = "vendor-idents: verdict: TABLE STALE (the hip table differs from this toolchain's measurement: 2 missing, 1 superfluous; regenerate arrayjit/lib/vendor_idents_hip.ml from this report)" ]
# An older toolkit accepts names the newest rejects: the table must keep them.
LEG_DUNE_OUT='fail, yet kernel_ident passes them through (missing from the table): 0
in the table, yet compile as kernel names (superfluous): 6
verdict: the cuda table differs from this toolchain'"'"'s measurement' LEG_DUNE_RC=1 \
  run_leg vendor-idents-check.sh cuda
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = "vendor-idents: verdict: TABLE STALE (the cuda table differs from this toolchain's measurement: 0 missing, 6 superfluous; no name is missing: do not regenerate from this report, as another supported toolkit may reject the superfluous names)" ]
LEG_DUNE_OUT='Error: Library "cudajit" not found.' LEG_DUNE_RC=1 run_leg vendor-idents-check.sh cuda
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: unavailable: dune exec tools/vendor_idents.exe exited 1 before a verdict' ]
LEG_DUNE_OUT='verdict: no measurement of the cuda headers was taken' LEG_DUNE_RC=2 \
  run_leg vendor-idents-check.sh cuda
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: unavailable: no measurement of the cuda headers was taken' ]
LEG_DUNE_OUT='vendor_idents: unexpected argument --bogus' LEG_DUNE_RC=64 \
  run_leg vendor-idents-check.sh cuda
[ "$leg_rc" -eq 64 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: usage refusal: dune exec tools/vendor_idents.exe rejected its arguments (exit 64)' ]
LEG_DUNE_OUT='Fatal error: exception Failure("boom")' LEG_DUNE_RC=2 \
  run_leg vendor-idents-check.sh cuda
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: unavailable: dune exec tools/vendor_idents.exe exited 2 before a verdict' ]
absent 'credentials=[A-Z]' "$leg_calls"

# Real vendor_idents.exe usage refusal probes: bad arguments exit 64 (EX_USAGE), never 2.
vendor_idents_exe=$leg_tools/vendor_idents.exe
[ -f "$vendor_idents_exe" ]
probe_vendor_idents_usage() { # expected_stderr args...
  local want=$1 rc=0 err
  shift
  if err=$(trap - ERR; "$vendor_idents_exe" "$@" 2>&1 >/dev/null); then
    rc=0
  else
    rc=$?
  fi
  [ "$rc" -eq 64 ]
  printf '%s\n' "$err" | grep -qF -- "$want"
}
probe_vendor_idents_usage 'vendor_idents: unexpected argument --bogus' --bogus
probe_vendor_idents_usage 'vendor_idents: unexpected argument extra' cuda extra
probe_vendor_idents_usage 'vendor_idents: --batch needs a positive integer, got 0' --batch 0 cc

# Start with no Dune and let the real opam-env helper take its PATH from a stub opam.
leg_opam_bin=$tmp/leg-opam-bin
mkdir "$leg_opam_bin"
(
  export MSYS=winsymlinks:sys
  for tool in bash sh dirname env mktemp cat sed tail rm uname; do
    ln -s "$(command -v "$tool")" "$leg_opam_bin/$tool"
  done
  if command -v cygpath >/dev/null 2>&1; then
    ln -s "$(command -v cygpath)" "$leg_opam_bin/cygpath"
  fi
)
cat >"$leg_opam_bin/opam" <<'EOF_LEG_OPAM'
#!/bin/sh
case "$*" in
  'var root') printf '/tmp\n' ;;
  'env --shell=sh')
    [ -n "${LEG_OPAM_DUNE_DIR:-}" ] || exit 1
    printf 'PATH="%s:$PATH"; export PATH; FOO_API_KEY=fixture-from-opam; export FOO_API_KEY;\n' "$LEG_OPAM_DUNE_DIR" ;;
  *) exit 1 ;;
esac
EOF_LEG_OPAM
chmod +x "$leg_opam_bin/opam"
env -u BASH_ENV PATH="$leg_opam_bin" bash -c '! command -v dune >/dev/null 2>&1'
: >"$leg_calls"
leg_path=$leg_opam_bin LEG_OPAM_DUNE_DIR=$leg_bin \
  LEG_DUNE_OUT='verdict: the metal table holds for this toolchain' run_leg vendor-idents-check.sh metal
[ "$leg_rc" -eq 0 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: holds (the metal table holds for this toolchain)' ]
grep -qx 'exec --no-print-directory tools/vendor_idents.exe -- metal | .* credentials=' "$leg_calls"
: >"$leg_calls"
leg_path=$leg_opam_bin LEG_OPAM_DUNE_DIR= run_leg vendor-idents-check.sh metal
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = 'vendor-idents: verdict: unavailable: dune not found (opam environment not set up?)' ]
[ ! -s "$leg_calls" ]

# tf32 parity: the fixture first, then the build on its own, then the step under the pinned regime.
: >"$leg_calls"
leg_fixtures=$tmp/leg-fixtures
mkdir -p "$leg_fixtures"
run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = "cuda-tf32-parity: verdict: unavailable: no $leg_fixtures/cifar_resnet.safetensors" ]
[ ! -s "$leg_calls" ]
# Use the real stdlib-only parser and a tiny safetensors file; Dune alone is fake.
mkdir -p "$leg_root/benchmarks/fixtures"
cp "$leg_tools/../benchmarks/fixture_digest.py" "$leg_root/benchmarks/"
printf '# measurement-boxes: rog-nv\n' >"$leg_root/benchmarks/fixtures/DIGESTS.txt"
python3 - "$leg_fixtures/cifar_resnet.safetensors" <<'EOF_LEG_FIXTURE'
import json, struct, sys
from pathlib import Path
header = json.dumps({"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}).encode()
Path(sys.argv[1]).write_bytes(struct.pack("<Q", len(header)) + header + b"x")
EOF_LEG_FIXTURE
python3 "$leg_root/benchmarks/fixture_digest.py" --record --origin rog-nv \
  --digests "$leg_root/benchmarks/fixtures/DIGESTS.txt" \
  "$leg_fixtures/cifar_resnet.safetensors" >/dev/null

# A private allowlist also excludes macOS's /usr/bin/python3 shim.
leg_python_free=$tmp/leg-python-free
mkdir "$leg_python_free"
(
  # Git Bash's default copies executables away from their DLLs.
  export MSYS=winsymlinks:sys
  for tool in bash sh dirname env mktemp cat grep tail rm; do
    ln -s "$(command -v "$tool")" "$leg_python_free/$tool"
  done
  ln -s "$leg_bin/dune" "$leg_python_free/dune"
)
env -u BASH_ENV PATH="$leg_python_free" bash -c '! command -v python3 >/dev/null 2>&1'

leg_missing_python_refused() {
  [ "$leg_rc" -eq 2 ] &&
    [ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: unavailable: no python3 (fixture digest unverified)' ] &&
    [ ! -s "$leg_calls" ]
}
leg_path=$leg_python_free run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
leg_missing_python_refused
printf 'PASS missing Python: exit %s, no Dune calls, %s\n' "$leg_rc" "$(leg_verdict)"

awk '
  /^command -v python3 .* \|\| verdict 2 "unavailable: no python3 .+"$/ { removed++; next }
  { print }
  END { if (removed != 1) exit 1 }
' "$leg_root/tools/cuda-tf32-parity.sh" >"$leg_root/tools/cuda-tf32-parity-no-guard.sh"
leg_path=$leg_python_free run_leg cuda-tf32-parity-no-guard.sh --fixture-dir "$leg_fixtures"
rm -- "$leg_root/tools/cuda-tf32-parity-no-guard.sh"
if leg_missing_python_refused; then
  echo 'missing-Python fixture accepted a script without the guard' >&2
  exit 1
fi
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = "cuda-tf32-parity: verdict: unavailable: fixture digest check failed for $leg_fixtures/cifar_resnet.safetensors" ]
[ ! -s "$leg_calls" ]
printf 'PASS rejected missing-Python guard removal: exit %s, %s\n' "$leg_rc" "$(leg_verdict)"

# Corrupt the payload, not its structure. Even a stale record beside the fixture must not win.
cp "$leg_root/benchmarks/fixtures/DIGESTS.txt" "$leg_fixtures/DIGESTS.txt"
python3 - "$leg_fixtures/cifar_resnet.safetensors" <<'EOF_LEG_MUTATE'
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_bytes(p.read_bytes()[:-1] + b"y")
EOF_LEG_MUTATE
python3 "$leg_root/benchmarks/fixture_digest.py" --record --origin rog-nv \
  --digests "$leg_fixtures/DIGESTS.txt" "$leg_fixtures/cifar_resnet.safetensors" >/dev/null
run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = "cuda-tf32-parity: verdict: unavailable: fixture digest check failed for $leg_fixtures/cifar_resnet.safetensors" ]
[ ! -s "$leg_calls" ]
# Restore the recorded payload: the existing success and failure controls must still reach Dune.
python3 - "$leg_fixtures/cifar_resnet.safetensors" <<'EOF_LEG_RESTORE'
from pathlib import Path
import sys
p = Path(sys.argv[1])
p.write_bytes(p.read_bytes()[:-1] + b"x")
EOF_LEG_RESTORE
LEG_DUNE_OUT='parity seed 1 F_sketch[x]: MATCH worst 1e-06
parity (seeds as proposed): backend cuda, 32 seeds, 0 failed at tolerance 0.001' LEG_DUNE_RC=0 \
  run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 0 ]
[ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: holds ((seeds as proposed): backend cuda, 32 seeds, 0 failed at tolerance 0.001)' ]
grep -qx "exec --no-build --no-print-directory benchmarks/runners/ocannl/bench_conv_diag.exe | backend=cuda ptx= tf32=true parity=1 materialize=1 fixture=$leg_fixtures/cifar_resnet.safetensors credentials=" \
  "$leg_calls"
LEG_DUNE_OUT='autotune-seeding: census only' LEG_DUNE_RC=0 \
  run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: NO PARITY SUMMARY (bench_conv_diag exited 0 without a `parity (` line)' ]
LEG_DUNE_OUT='parity seed 1 F_sketch[x]: MISMATCH worst 0.7
parity (seeds as proposed): backend cuda, 32 seeds, 1 failed at tolerance 0.001' LEG_DUNE_RC=4 \
  run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: SEED PARITY FAILED ((seeds as proposed): backend cuda, 32 seeds, 1 failed at tolerance 0.001)' ]
LEG_DUNE_OUT='parity (seeds as proposed): backend cuda, 0 seeds' LEG_DUNE_RC=5 \
  run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: NO SEED EXECUTED ((seeds as proposed): backend cuda, 0 seeds)' ]
LEG_DUNE_OUT='Fatal error: exception Shape_error: occurs check failed
Raised at Fixture' LEG_DUNE_RC=2 run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: STEP BROKE (bench_conv_diag exited 2: Fatal error: exception Shape_error: occurs check failed)' ]
: >"$leg_calls"
LEG_DUNE_PREBUILD_RC=1 run_leg cuda-tf32-parity.sh --fixture-dir "$leg_fixtures"
[ "$leg_rc" -eq 2 ]
[ "$(leg_verdict)" = 'cuda-tf32-parity: verdict: unavailable: bench_conv_diag.exe did not build' ]
absent 'exec --no-build' "$leg_calls"

# native ptx: the whole suite (by default) at the native target, its failed rules counted and named.
: >"$leg_calls"
LEG_DUNE_RC=0 run_leg cuda-native-ptx-rerun.sh
[ "$leg_rc" -eq 0 ]
[ "$(leg_verdict)" = 'cuda-native-ptx: verdict: holds (dune build @runtest @train: the suite passes at the native PTX target)' ]
grep -qx 'build --build-dir _build-native-ptx @runtest @train | backend=cuda ptx=native tf32= parity= materialize= fixture= credentials=' \
  "$leg_calls"
# The shape of the 2026-11-06 rog-nv log (gh-ocannl-2005): two failing rules in one dune file and a
# golden between them, each named, the header dune repeated for the golden counted once.
LEG_DUNE_OUT='File "test/operations/dune", line 5816, characters 7-24:
5816 |  (name branchless_select)
              ^^^^^^^^^^^^^^^^^
FAIL: bs_where_zero: no conditional branch on the select'"'"'s lines: false
File "test/operations/cache_key_agreement.expected", line 1, characters 0-0:
--- a/test/operations/cache_key_agreement.expected
+++ b/test/operations/cache_key_agreement.exe.output
File "test/operations/cache_key_agreement.expected", line 1, characters 0-0:
--- a/test/operations/cache_key_agreement.expected
+++ b/test/operations/cache_key_agreement.exe.output
File "test/operations/dune", lines 5835-5846, characters 0-308:
5835 | (rule
5836 |  (target branchless_select-no_hip_fast_math.actual)
5837 |  (package neural_nets_lib)
......
5845 |    %{target}
5846 |    (run %{dep:branchless_select.exe} --ocannl_hip_fast_math=false))))
FAIL: bs_where_zero: no conditional branch on the select'"'"'s lines: false' LEG_DUNE_RC=1 \
  run_leg cuda-native-ptx-rerun.sh -j 3 @test/operations/runtest
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-native-ptx: verdict: NATIVE TARGET RED (dune exited 1; 3 failed rules: branchless_select, cache_key_agreement.expected, branchless_select-no_hip_fast_math)' ]
grep -q '^build --build-dir _build-native-ptx -j 3 @test/operations/runtest | backend=cuda ptx=native ' "$leg_calls"
LEG_DUNE_OUT='File "a.ml", line 1, characters 0-1:
Error: Unbound value a
File "b.ml", line 1, characters 0-1:
Error: Unbound value b
File "c.ml", line 1, characters 0-1:
Error: Unbound value c
File "d.ml", line 1, characters 0-1:
Error: Unbound value d' LEG_DUNE_RC=1 run_leg cuda-native-ptx-rerun.sh
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-native-ptx: verdict: NATIVE TARGET RED (dune exited 1; 4 failed rules: a.ml, b.ml, c.ml, ...)' ]
LEG_DUNE_OUT='Error: Alias "nope" specified on the command line is empty.' LEG_DUNE_RC=1 \
  run_leg cuda-native-ptx-rerun.sh
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-native-ptx: verdict: NATIVE TARGET RED (dune exited 1; 1 failed rule: Error: Alias "nope" specified on the command line is empty.)' ]
# gh-ocannl-2219: the launch-memory refusal from the native sweep is not a target verdict.
# Both the binding's split status and a same-line status are recognized; sticky faults and
# ordinary test failures still take the target-red arm above, never the refusal arm.
for leg_status_layout in split inline; do
  leg_refusal='Fatal error: exception cu_launch_kernel:'
  if [ "$leg_status_layout" = split ]; then
    leg_refusal+=$'\n  CUDA_ERROR_OUT_OF_MEMORY'
  else
    leg_refusal+=' CUDA_ERROR_OUT_OF_MEMORY'
  fi
  LEG_DUNE_OUT=$'File "test/operations/dune", line 1, characters 0-1:\n1 | (name online_softmax_block_mma)\n'"$leg_refusal" \
    LEG_DUNE_RC=1 run_leg cuda-native-ptx-rerun.sh -j 8 @test/operations/runtest-online_softmax_block_mma
  [ "$leg_rc" -eq 2 ]
  [ "$(leg_verdict)" = 'cuda-native-ptx: verdict: unavailable: runtime refusal (cu_launch_kernel CUDA_ERROR_OUT_OF_MEMORY; native target unjudged; rerun affected stanzas at -j 1 in _build-native-ptx)' ]
done
for leg_launch_status in CUDA_ERROR_ILLEGAL_ADDRESS CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES INVALID_VALUE; do
  LEG_DUNE_OUT=$'Fatal error: exception cu_launch_kernel:\n  '"$leg_launch_status" \
    LEG_DUNE_RC=1 run_leg cuda-native-ptx-rerun.sh
  [ "$leg_rc" -eq 1 ]
  [ "$(leg_verdict)" = 'cuda-native-ptx: verdict: NATIVE TARGET RED (dune exited 1; no failed rule in its output)' ]
done

# Red stays red where nothing can be named: a dune that died mid-run, and the reader itself gone.
LEG_DUNE_OUT='Killed' LEG_DUNE_RC=137 run_leg cuda-native-ptx-rerun.sh
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-native-ptx: verdict: NATIVE TARGET RED (dune exited 137; no failed rule in its output)' ]
mv "$leg_root/tools/ci-failed-rules.sh" "$leg_root/ci-failed-rules.sh.aside"
LEG_DUNE_OUT='File "a.ml", line 1, characters 0-1:
Error: Unbound value a' LEG_DUNE_RC=1 run_leg cuda-native-ptx-rerun.sh
mv "$leg_root/ci-failed-rules.sh.aside" "$leg_root/tools/ci-failed-rules.sh"
[ "$leg_rc" -eq 1 ]
[ "$(leg_verdict)" = 'cuda-native-ptx: verdict: NATIVE TARGET RED (dune exited 1; no failed rule in its output)' ]
absent 'credentials=[A-Z]' "$leg_calls"
report 0 'sweep diagnostic leg scripts'
finish
