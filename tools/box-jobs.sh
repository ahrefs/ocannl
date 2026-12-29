#!/usr/bin/env bash
# The single source of the dune width caps for a GPU suite: the one behind a
# WSL2 `/dev/dxg` bridge, and the native ones the three native GPU boxes'
# measured batch widths set -- sourced by tools/sweep.sh (whose
# `unit_jobs` decides a sweep unit's width) and by tools/test-run.sh (which
# injects the local one into a manual run that expressed no width at all, the
# tightest any backend the batch can hold meets) -- and evaluated on the far
# side of tools/machine-verify.sh, whose trip without -j takes the local one
# for its backend on the verified box (gh-ocannl-986). Sourced, never executed.
#
# Why one file rather than a constant in each: the cap was sweep policy, written
# into `unit_jobs` and a bullet of
# docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals, and
# every other way into a GPU suite on such a box -- a manual run, a wave
# worker's verification leg, a PR author validating a backend change -- ran at
# dune's default width (32 jobs on minix) and came back red in the same stanzas
# a real regression lands in. An hour of box time and a misleading bisect went
# into rediscovering it (gh-ocannl-983). Two copies of a number nobody reads
# until it is wrong is how that repeats.
#
# The hazard: the GPU is reached over a Hyper-V VM-bus ring, and every
# allocation and module load is a synchronous message on it. The ring overflows
# when the suite's test executables hold the device at once, and the runtime
# reports the lost messages as device/binary/stream-creation refusals -- see the
# dxg bullet in docs/agent-notes/build-and-test.md#gpu-boxes-job-caps-and-runtime-refusals
# for the signature, the kernel evidence (`dmesg | grep 'misc dxg'`) and the
# recovery.

# Measured on minix's degraded bridge, 2026-09-05: dune's default width lost 67
# stanzas (356 kernel-side refusals), `-j 4` still lost 27 (120), and `-j 2` ran
# a forced full `@runtest @train` unit clean in 18.5 minutes. A single GPU
# serialises the kernels anyway, so the cap costs the test phase little; the
# compile phase is never capped.
BOX_JOBS_DXG_CAP=2

# A native boot has no bridge, but minix's iGPU has a pool of its own that the
# suite's width can drain: the amdgpu driver has 8 SDMA (copy-engine) queues
# for the whole device, not per process, and every HIP process that copies
# takes one. Measured on minix's native Ubuntu 26.04 boot, 2026-09-23
# (gh-ocannl-1029), over a forced full `@runtest @train` hip unit at each width:
# dune's default (32) lost `schedule_conv_gemm` to a ROCr assertion
# (`GpuAgent::ReleaseQueueMainScratch`), with the kernel logging `No more SDMA
# queue to allocate (8 total queues)` and `DQM create queue type 1 failed.
# ret -12` in that window, while `-j 8`, `-j 4` and `-j 2` logged no GPU kernel
# line at all. The width that cannot oversubscribe the pool is its size, and it
# costs nothing: the test phase ran 921 s at 32, 939 s at 8, 1059 s at 4 and
# 1138 s at 2. (All four widths share seven red stanzas that no width
# changes; the width is not what they are about.) This is the sweep's width:
# lukstafi/ludics-lite#344 ran the same unit green at 16 as well (1223 s, no
# kernel line, 2026-09-24), which is no faster, so the sweep keeps 8.
BOX_JOBS_SDMA_CAP=8

# tuf-amd-linux's hip unit (gh-ocannl-1035) is the fleet's one DISCRETE-memory
# AMD GPU (RX 7700S, gfx1102, 8 GiB, 16 threads). lukstafi/ludics-lite#344's
# ladder ran the forced full hip unit green at dune's default (16) and at 8 --
# test phase 1046 s and 1105 s, no red stanza, no GPU kernel line, at most 6 of
# its 12 SDMA queues in use (2026-09-24) -- with the box to itself; its sweep
# unit takes the per-token width all the same (box_jobs_sweep_cap says why).

# The GPU backends subject to a width hazard here (the WSL /dev/dxg bridge or
# native Linux GPU-slot caps). Metal is excluded on purpose -- macOS has neither
# hazard, and `batch_kind` still classifies Metal as GPU by negating
# `box_jobs_cpu_backend` (`test/operations/marker_backend_vocabulary.ml` pins
# this as a named exception against `Backends`'s hardware-grid backends). A CPU
# backend on the same box runs at full width, except on rog-nv-linux (below).
box_jobs_gpu_backend() { # <backend>; 0 iff it holds a GPU
  case ${1:-} in cuda | hip) return 0 ;; *) return 1 ;; esac
}

# The CPU backends, their deprecated aliases included; any other name (a typo,
# or metal) is neither, and meets no hazard.
box_jobs_cpu_backend() { # <backend>; 0 iff it runs on the CPU
  case ${1:-} in cc | multidev_cc | sync_cc | multicore_cc) return 0 ;; *) return 1 ;; esac
}

# How the sweep reached a box, from the ssh destination it used: `dxg` for a
# WSL2 boot's endpoint, `native` for a native Linux boot's, nothing for a name
# that says neither (a local unit, or a destination overridden by hand). The
# two lab boxes dual-boot, and each boot answers on its own endpoint -- the
# `-wsl` alias is the WSL guest's sshd, the `-linux` alias the native install's
# (lukstafi/ludics-lite#313) -- so the name the sweep connected through IS the
# boot it tested, known before the unit starts, with no extra round trip and
# no probe that can itself fail (gh-ocannl-1029).
box_jobs_dest_transport() { # <ssh-destination>; prints dxg, native, or nothing
  case ${1:-} in
    *-wsl) printf 'dxg' ;;
    *-linux) printf 'native' ;;
    *) ;;
  esac
}

# The sweep's view. It runs units on boxes it never stats, so the cap is a
# property of the (machine, backend, transport) triple here rather than
# something probed on the box.
#
# Across the bridge, minix's hip unit and elite's cuda unit are capped, and
# rog-nv's cuda unit is not. rog-nv reached its CUDA device through the same bridge under WSL, and one `vmbus_sendpacket` burst
# was recorded there (2026-09-13), but nothing measured what width its discrete
# GPU tolerated there, and halving the width of a daily unit that had been green
# at full width is not a change to make from an analogy. A MANUAL run on a dxg
# boot is capped all the same (box_jobs_local_cap below probes the device, not
# this table): that caller expressed no width, is about to read a red suite, and
# has no 5400-second budget riding on the answer.
#
# On a native boot, minix's hip unit takes the SDMA cap above instead of the
# bridge's. tuf's hip unit and rog-nv's cuda unit take their boxes' per-token
# widths (the local view below), because a sweep unit shares the box with
# whatever batches hold its correctness slots -- rog-nv's cuda unit now as one
# of them, inside one of the box's two GPU tokens (gh-ocannl-1177,
# tools/gpu-tokens.sh), the other units beside them, holding none: their
# ladders ran one forced full unit green at dune's default width alone (tuf 16,
# rog 24, 8, 4 and 2, with no NVRM/Xid line; gh-ocannl-1029), but nothing ran
# a default-width unit beside three `-j 8` hip batches on tuf (40 GPU-holding
# processes where 24 is the measured budget), or beside two `-j 8` cuda batches
# on rog, whose third concurrent GPU batch is what ran out of device memory.
# The per-token width keeps a unit inside the measured budget whatever else
# runs, at a cost the ladders put at 6% on tuf (1105 s against 1046 s), and it
# bounds how many tests a wedged device hangs at once: on 2026-10-14 (sweep
# 20261014T051751Z) sixteen tuf hip tests hung together until the unit's cap.
# The values are the local view's constants, read here rather than restated, so
# the two widths cannot drift. minix keeps the one-unit SDMA cap rather than its
# slot width of 4: its pool, not a budget over slots, is the bound there, and 8
# cannot drain it.
#
# elite's cuda unit takes the bridge's cap, the width a manual batch gets on that box: elite boots
# nothing but WSL, and at 2 its suite cost about 16% over its best width, with the same results at
# every width from 1 to 8 (ahrefs/ocannl#2609).
#
# An unrecognised destination keeps the WSL measurement: running a native unit
# at the bridge's width costs minutes, while running a dxg one at full width
# costs a red unit that reads like a backend regression.
box_jobs_sweep_cap() { # <machine> <backend> [<ssh-destination>]; prints the cap, or nothing
  case "${1:-}:${2:-}:$(box_jobs_dest_transport "${3:-}")" in
    minix:hip:native) printf '%s' "$BOX_JOBS_SDMA_CAP" ;;
    minix:hip:*) printf '%s' "$BOX_JOBS_DXG_CAP" ;;
    tuf:hip:native) box_jobs_hazard_cap wide-sdma ;;
    rog-nv:cuda:native) box_jobs_hazard_cap nvidia ;;
    elite:cuda:*) box_jobs_hazard_cap dxg ;;
    *) ;;
  esac
}

# Dune's job count for the TEST phase of a unit, empty for dune's default (one
# per core). The cap itself, which boxes it covers and why it is the number it
# is now live in tools/box-jobs.sh, the single source this and tools/test-run.sh
# both read: the same bridge overflows a MANUAL GPU suite on such a box, and a
# cap only the sweep knew about was rediscovered the hard way (gh-ocannl-983).
# Applied to the test phase only -- the compile phase stays uncapped, since
# the sweep's `test_cmd` runs `@check` first and the cap bounds GPU-holding processes, not
# the build. Override for one run with OCANNL_TOOL_SWEEP_JOBS=<n>, which then
# applies to every unit. The third argument is the unit's ssh destination
# (empty for a local unit): the two lab boxes dual-boot, and the width a WSL
# boot's bridge needs is not the one a native boot needs (gh-ocannl-1029).
box_jobs_sweep_jobs() { # machine backend [ssh-destination]
  if [ -n "${OCANNL_TOOL_SWEEP_JOBS:-}" ]; then
    printf '%s' "$OCANNL_TOOL_SWEEP_JOBS"
    return
  fi
  box_jobs_sweep_cap "$1" "$2" "${3:-}"
}

# The device a dxg host publishes. Overridable so the detection is testable off
# such a host: tools/test-test-run.sh points it at a file it creates (a faked
# bridge) and at a path that does not exist (a faked ordinary box). An empty
# value is not a way to disable the probe -- it falls back to the real device,
# so a caller cannot unset its way past the cap by accident.
box_jobs_dxg_device() { printf '%s' "${OCANNL_TOOL_DXG_DEVICE:-/dev/dxg}"; }

box_jobs_dxg_host() { # 0 iff this box reaches its GPU through the bridge
  [ -e "$(box_jobs_dxg_device)" ]
}

# A native boot has neither table entry to key on nor a bridge to find, so the
# local view probes the two things that make a native GPU batch's width
# matter, each overridable the way the dxg device is (tools/test-test-run.sh
# fakes both, present and absent), and each falling back to the real path when
# empty.
#
# First, the SDMA pool, from the KFD topology: one directory per node, each
# with a `properties` file, a GPU node being one with SIMDs. The pool a node
# hands to processes is `num_sdma_engines` x `num_sdma_queues_per_engine` as
# topology reports them -- the queues KFD can allocate, which leaves out the
# ones the driver reserves (so minix's gfx1151 reports 1 x 6 while the kernel's
# refusal counts "8 total queues"). Read on the fleet's boxes, 2026-09-23:
# minix-amd-linux (gfx1151 iGPU) reports 1 x 6, tuf-amd-linux (gfx1102
# discrete) 2 x 6; rog-nv-linux has no KFD node at all.
box_jobs_kfd_topology() {
  printf '%s' "${OCANNL_TOOL_KFD_TOPOLOGY:-/sys/class/kfd/kfd/topology/nodes}"
}

box_jobs_sdma_pool() { # prints the smallest GPU node's allocatable SDMA queues, or nothing
  local topo
  topo=$(box_jobs_kfd_topology)
  [ -d "$topo" ] || return 0
  # One awk over every node: FNR resets per file, so each file's values are
  # judged at its own end. A node that does not report both counts (an older
  # kernel), or reports no SDMA engine at all, has no pool this can judge, so
  # it is skipped rather than read as a pool of zero.
  awk '
    function judge() {
      if (simd > 0 && eng > 0 && per > 0) {
        pool = eng * per
        if (best == "" || pool < best) best = pool
      }
    }
    FNR == 1 { if (NR > 1) judge(); simd = 0; eng = ""; per = "" }
    $1 == "simd_count" { simd = $2 + 0 }
    $1 == "num_sdma_engines" { eng = $2 + 0 }
    $1 == "num_sdma_queues_per_engine" { per = $2 + 0 }
    END { if (NR > 0) judge(); if (best != "") printf "%d", best }
  ' "$topo"/*/properties 2>/dev/null
}

# The pool the SDMA measurement was made on: minix's topology, 1 engine x 6.
# A device whose pool is no larger takes minix's per-slot width; a larger one
# (tuf's 12) takes tuf's, the only larger pool anything has measured.
BOX_JOBS_SDMA_MEASURED_POOL=6

box_jobs_sdma_pool_size() { # prints small, wide, or nothing (no KFD GPU with a pool)
  local pool
  pool=$(box_jobs_sdma_pool)
  [ -n "$pool" ] || return 0
  if [ "$pool" -le "$BOX_JOBS_SDMA_MEASURED_POOL" ]; then printf 'small'; else printf 'wide'; fi
}

# Second, a native NVIDIA driver: its control device exists on a native Linux
# boot and on no other (a WSL boot reaches the GPU through /dev/dxg instead,
# and Windows and macOS have no such node).
box_jobs_nvidia_device() { printf '%s' "${OCANNL_TOOL_NVIDIA_DEVICE:-/dev/nvidiactl}"; }

box_jobs_native_nvidia_host() { # 0 iff this is a native NVIDIA boot
  [ -e "$(box_jobs_nvidia_device)" ]
}

# Third, whether this is the fleet's rog-nv-linux, by the fleet's own
# identity rule (lukstafi/ludics-lite's fleet-worker.sh `detect_local_box`):
# FLEET_LOCAL_BOX when it is set, otherwise the lowercased short hostname
# against FLEET_HOSTNAME_MAP's `<glob>=<box>` pairs, first match wins. Where
# that map is unset only its rog entries are restated here -- the one answer
# this file asks for is whether the box is rog-nv-linux. It is the machine's
# name, not the slot state the fleet keeps, which a box has before its first
# slot and keeps across a cleanup.
box_jobs_fleet_box() { # prints this host's fleet name, or nothing
  local host pair
  local -a pairs=()
  if [ -n "${FLEET_LOCAL_BOX+x}" ]; then
    printf '%s' "$FLEET_LOCAL_BOX"
    return 0
  fi
  host=$(hostname -s 2>/dev/null | tr '[:upper:]' '[:lower:]')
  [ -n "$host" ] || return 0
  read -r -d '' -a pairs <<<"${FLEET_HOSTNAME_MAP:-rog-nv*=rog-nv-linux rog=rog-nv-linux}" || :
  for pair in "${pairs[@]}"; do
    # shellcheck disable=SC2254  # the map's keys are globs by design
    case $host in ${pair%%=*}) printf '%s' "${pair#*=}"; return 0 ;; esac
  done
  return 0
}

box_jobs_fleet_rog_host() { # 0 iff this is the fleet's rog-nv-linux, natively booted
  box_jobs_native_nvidia_host && [ "$(box_jobs_fleet_box)" = rog-nv-linux ]
}

# How many correctness batches the fleet runs at once on each native GPU box
# (`execution slot` slots, lukstafi/ludics-lite's FLEET_BOX_CORRECTNESS_SLOTS,
# and how many of them may hold the GPU, its FLEET_BOX_GPU_TOKENS), and the
# width each batch takes so that all of them at once stay within what was
# measured. Restated here rather than read from the fleet, because a run
# launched outside `execution slot` -- by hand, or by a worker that skipped
# the slot -- must get the same width, and the width must be the same number
# the concurrent batches were measured at. Every width below is a hip or cuda batch's,
# except rog-nv-linux's CPU width; a CPU batch elsewhere is never capped.
# Measured by lukstafi/ludics-lite#316 (2026-09-23) and #344 (2026-09-24), each box under an exclusive reservation,
# with 1-4 concurrent targeted batches of 26 backend-exercising stanzas; every
# batch compiled the tree (dune's trace showed ~396 ocamlopt runs even in a
# batch meant to restore them from the cache), so these are compile-inclusive.
#
# minix-amd-linux (unified-memory gfx1151, 32 cores): four slots of -j 4. The
# pool of 6 allocatable SDMA queues is device-wide, and only dune's default
# width (32) has exhausted it (gh-ocannl-1029). #344 ran 16 hip-width at once
# three ways -- four `-j 4` batches (16 GPU-holding processes), two `-j 8`,
# and one full unit at `-j 16` -- and 12 twice, all green with no kernel GPU
# line; the SDMA queues in use peaked at 6 (four `-j 2` batches), still clean.
# So the budget is 16 hip-width (#316 had stopped at the 8 it measured), and
# four slots of 4 fill it: a four-batch rung took 87-108 s per batch against
# 69 s alone, 2.6x the serial throughput.
BOX_JOBS_SDMA_BUDGET=16
BOX_JOBS_SDMA_SLOTS=4
BOX_JOBS_SDMA_SLOT_CAP=$((BOX_JOBS_SDMA_BUDGET / BOX_JOBS_SDMA_SLOTS))

# tuf-amd-linux (discrete gfx1102, 8 GiB, 16 threads, a pool of 12): three
# GPU tokens at -j 8 each. The divisor tracks FLEET_BOX_GPU_TOKENS
# (lukstafi/ludics#1985). In #344 three `-j 8` hip batches ran at once green (22
# GPU-holding processes, 4.6 GB of VRAM, 132-143 s per batch against 97-106 s
# alone), and four `-j 4`, with no kernel GPU line and at most 6 SDMA queues
# in use in any rung. Uncapped, a tuf batch runs 16 wide, and three of those
# (48) were never run, so the width is injected here as on minix.
BOX_JOBS_WIDE_SDMA_BUDGET=24
BOX_JOBS_WIDE_SDMA_TOKENS=3
BOX_JOBS_WIDE_SDMA_TOKEN_CAP=$((BOX_JOBS_WIDE_SDMA_BUDGET / BOX_JOBS_WIDE_SDMA_TOKENS))

# rog-nv-linux (RTX 5070 Ti Laptop, 12 GiB, 24 cores): four slots, two of them
# GPU tokens, every batch at -j 8. The bound there is the GPU's memory, not the
# box. Two concurrent `-j 8` cuda batches (14 GPU-holding processes) were green
# in every rung, beside one or two cc batches too. Three or more concurrent
# cuda batches failed 2 of 6 rungs, both times `fused_classifier` dying on
# `cu_launch_kernel: CUDA_ERROR_OUT_OF_MEMORY` with an empty kernel window:
# three `-j 8` in #316, four `-j 6` in #344, with device memory peaking at
# 10.0-10.2 GiB. So two batches may hold the GPU, and the fleet expresses that
# as GPU tokens (lukstafi/ludics-lite#391, FLEET_BOX_GPU_TOKENS=rog-nv-linux=2):
# four slots, of which a batch holding the GPU may take only the first two,
# and a batch declared `execution slot --cpu` takes any. The #391 witness ran
# two cuda and two cc batches at once, green, peaking at 6038 of 12227 MiB. One
# cuda batch alone was green at every width (gh-ocannl-1029), and `-j 8` was
# its fastest.
#
# A CPU batch is capped here too, unlike on the other boxes, because rog is
# the one box whose slot count grew past what it was measured at with CPU
# batches in it: #344 and the #391 witness only ever ran cc at `-j 8`, and
# uncapped four cc batches would run 96 jobs on 24 cores. `-j 8` keeps the
# four slots at the 32 jobs the two-and-two rungs ran, whatever the mix.
# Unlike the GPU caps this is not a device hazard but the fleet's slot
# policy, so it is keyed on the fleet's own name for the box
# (box_jobs_fleet_rog_host below), never on the NVIDIA device alone: an
# unrelated NVIDIA workstation keeps its CPU batches at full width.
# shellcheck disable=SC2034  # read by tools/test-run.sh, which sources this file
BOX_JOBS_NATIVE_NVIDIA_SLOTS=4
# shellcheck disable=SC2034  # read by tools/test-run.sh, which sources this file
BOX_JOBS_NATIVE_CUDA_TOKENS=2
BOX_JOBS_NATIVE_CUDA_CAP=8
BOX_JOBS_NATIVE_CPU_CAP=8

# The local view, for a run on THIS box: which hazard, if any, a batch of the
# selected backend meets here -- `dxg` (the bridge), `sdma` (a small copy-engine
# pool: minix's slots, hip only), `wide-sdma` (a larger one: tuf's GPU tokens, hip
# only), `nvidia` (a native CUDA box's GPU tokens, cuda only) or `nvidia-cpu`
# (rog-nv-linux's slots, for a CPU backend, where the fleet runs them). The bridge comes first: a WSL boot
# keeps its own cap whatever else it reports, and a CPU batch there none.
# The caller asks once per backend the batch can hold (tools/batch-backends.sh
# resolves them) and injects the tightest answer.
box_jobs_local_hazard() { # <backend>; prints dxg, sdma, wide-sdma, nvidia, nvidia-cpu, or nothing
  if box_jobs_cpu_backend "${1:-}"; then
    box_jobs_dxg_host || ! box_jobs_fleet_rog_host || printf 'nvidia-cpu'
    return 0
  fi
  box_jobs_gpu_backend "${1:-}" || return 0
  if box_jobs_dxg_host; then
    printf 'dxg'
    return 0
  fi
  case $1 in
    hip)
      case $(box_jobs_sdma_pool_size) in
        small) printf 'sdma' ;;
        wide) printf 'wide-sdma' ;;
      esac
      ;;
    cuda) box_jobs_native_nvidia_host && printf 'nvidia' ;;
  esac
  return 0
}

box_jobs_hazard_cap() { # <hazard>; prints its cap, or nothing
  case ${1:-} in
    dxg) printf '%s' "$BOX_JOBS_DXG_CAP" ;;
    sdma) printf '%s' "$BOX_JOBS_SDMA_SLOT_CAP" ;;
    wide-sdma) printf '%s' "$BOX_JOBS_WIDE_SDMA_TOKEN_CAP" ;;
    nvidia) printf '%s' "$BOX_JOBS_NATIVE_CUDA_CAP" ;;
    nvidia-cpu) printf '%s' "$BOX_JOBS_NATIVE_CPU_CAP" ;;
    *) ;;
  esac
}

box_jobs_local_cap() { # <backend>; prints the cap, or nothing
  box_jobs_hazard_cap "$(box_jobs_local_hazard "${1:-}")"
}
