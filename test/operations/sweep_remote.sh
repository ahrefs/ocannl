#!/usr/bin/env bash
# The remote command path of tools/sweep.sh over cloned local homes (sweep_remote_fixture.sh), and
# the mutants its cases must reject. The rest of the sweep is sweep_harness.sh's.
# Run `dune build @test/operations/runtest-sweep_remote`, or, for the cases without the mutants,
#   bash test/operations/sweep_remote.sh --no-controls SWEEP AGGREGATE VERDICT METAL HIP NVRTC
set -Eeuo pipefail
remote_controls=1
if [ "${1:-}" = --no-controls ]; then remote_controls=0; shift; fi
. "$(dirname "$0")/sweep_harness_common.sh"
. "$(dirname "$0")/sweep_harness_fixture.sh"
. "$(cd "$(dirname "$sweep")" && pwd)/box-jobs.sh"
. "$(cd "$(dirname "$sweep")" && pwd)/kernel-window.sh"
. "$(dirname "$0")/sweep_remote_fixture.sh"
printf 'local remote sweep command path: PASS\n'
