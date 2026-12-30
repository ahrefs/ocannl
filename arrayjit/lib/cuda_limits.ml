open Base

(* The warp: the shuffles' width and the issue group the launch fill counts lanes in. *)
let warp = 32

let class_limits_with ~max_resident_threads ~multiprocessors ~device_wavefronts ~cc =
  let mma_peaks = Cuda_mma.mma_peaks ~cc in
  {
    (* Queried: the backend fills these from the attached devices' attributes. *)
    Device_description.max_threads_per_workgroup = None;
    max_workgroup_memory_bytes = None;
    workgroup_residency = [];
    max_workgroup_dims = None;
    max_grid_x = None;
    (* gh-ocannl-1341: on the RTX 5070 Ti Laptop, NVRTC 13.5 and the driver JIT accepted two-block
       kernels through 1 MiB per thread, past the documented 512 KiB. No compiler refusal to predict
       here. [check_linked_kernel] compares the actual frame, spills included, with total memory /
       resident threads (175593 B there). *)
    max_thread_private_bytes = None;
    max_bound_pools = None;
    max_work_items_per_dim = None;
    (* CUDA's Compute Capability tables give 65535 for both gridDim.y and gridDim.z. *)
    max_grid_yz = Some 65535;
    (* Tensor cores: the descriptor of the attached devices' minimum compute capability, from
       [Cuda_mma.capability], whose cutoffs are tested against the arm floors of the backend's hooks
       on both sides of each one (gh-ocannl-1214). *)
    mma = Cuda_mma.capability ~cc;
    simd_vector = Vector_file.none;
    native_fp16_arithmetic = false;
    simdgroup_width = Some warp;
    (* gh-ocannl-1124: measured true on the RTX of rog-nv; see the field. *)
    lane_scalar_recompute_cheap = true;
    (* gh-ocannl-1168, gh-ocannl-1256: measured on the RTX of rog-nv -- heads of 64 and 128 on the
       cross-simdgroup all-reduce train 16-63% faster; see the field. *)
    lane_all_reduce_simdgroups = 4;
    (* gh-ocannl-1194: the tuned f32 transformer loses with the block fold on the measured RTX,
       while the two-pass rewrite keeps the tf32 gain. Keep unmeasured CUDA devices conservative
       too; an explicit block size still requests the fold. *)
    online_softmax_auto_block = 0;
    worker_pool_tag = None;
    (* Filled fresh by the backend's accessor, not here: both inputs are process-mutable
       ([Train.CDSL.enable_all_debugs] flips the debug settings at any point), and this record is
       memoized (Codex P1 on PR #337). *)
    codegen_tag = None;
    (* Advisory roofline envelope (gh-ocannl-491): documented rough constants for the sm_70+ class.
       Flops: RTX-30/40 mid-range ~15 fp32 TFLOP/s — the model only ranks, so a class-typical number
       suffices. Bandwidth is a class CEILING per the [hardware_limits] contract (gh-ocannl-578): an
       RTX 4090 already sustains ~1 TB/s (above the previous 4.5e11) and HBM3e datacenter parts
       reach ~8 TB/s. Per-device queries (SM count x clock, memory clock x bus width) remain
       calibration follow-up work. *)
    peak_flops = Some 1.5e13;
    peak_memory_bandwidth = Some 8.0e12;
    untimed =
      Device_description.seal_untimed
        {
          max_resident_threads;
          multiprocessors;
          device_wavefronts;
          (* gh-ocannl-1253: the ranking score's two tiers and residency, read only by the untimed
             choosers (Untimed, outside the schedule-cache key). Residency is queried --
             multiprocessors times resident threads per multiprocessor, minimum over devices. The
             capacity and the cache bandwidth come from benchmarks/gh1253_cells.sh on the RTX 5070
             Ti of rog-nv (2026-10-19, 84b727ea): the untiled weight gradient's requested rate stays
             on a 1.8 TB/s cache plateau up to a 4.6 GB working set and is still at 1.26 TB/s at 9.3
             GB, falling towards the 582 GB/s DRAM rate by 18.6 GB (1.04 TB/s there, at the split
             threshold); the fit put the capacity near 13 GB. *)
          cache_capacity_bytes = Some (12 * 1024 * 1024 * 1024);
          cache_bandwidth = Some 1.8e12;
          (* gh-ocannl-2574: after gh-ocannl-1661 partitioned the staging copies, the seeded 512 x
             512 sweep on rog-nv's RTX 5070 Ti Laptop (2026-12-23, 346e4017) gives 8.193e12 ops/s
             over eight extents (max relative residual 0.048). The launch sweep still fits 256
             threads/SM (max residual 0.195) and STREAM gives 604 GB/s. Refit copy and barrier costs
             with issue: changing issue alone loses a decided pair at outproj b256. See
             training-and-performance.md for the joint fit. Overridable by model_issue_rate and
             model_dram_bandwidth. *)
          issue_rate = Some 8.2e12;
          dram_bandwidth = Some 6.0e11;
          (* gh-ocannl-1663: pooled over the fp8 matmul and f16 QKV projection on rog-nv's RTX 5070
             Ti Laptop. The rate includes delivery at the reference tile's reuse
             (Cost_model.ranking_mma_terms). Only fp8 had positive device-gather residuals. See
             training-and-performance.md for the fit and its limits. *)
          mma_rate = Some 1.38e13;
          device_gather_rate = Some 4.1e10;
          (* gh-ocannl-1479: the launch fill -- the multiprocessor count, queried, and the threads
             per multiprocessor at which scalar issue saturates, fitted by
             tools/calibrate_issue_rate.exe's launch sweep on rog-nv's RTX 5070 Ti Laptop GPU (46
             multiprocessors; 2026-10-25, ffeac5f8). The 512 x 512 calibration kernel launches 16384
             threads, full under it, so issue_rate above needs no normalization. One device's
             constant for the class, overridable by model_fill_threads. *)
          fill_threads = Some 256;
          (* gh-ocannl-1639: the launch fill's ILP cap stays unset (the thread-only fill). Fitted
             rank-only on rog's RTX 5070 Ti against gh-1821's five gh-1479 cells (EXPLAIN_ONLY,
             FILL_CHAINS=1..16, 65a02428; L=1 reproduces that window's shipped ranks exactly): no
             cap above 1 raised any cell's pairwise agreement or moved an admitted+coalesced argmin,
             and 16 lowered outproj b8's (84.9% -> 83.3%). The cap does fit the under-filled 2x2/4x4
             pairs at equal block tile -- mean |log(model/measured)| over 21 pairs 0.54 at L=1, 0.37
             at 8, 0.31 at 12 -- but those leaves sit far from every argmin, so it changes no
             ranking decision; set it with evidence from a site where an under-filled
             one-accumulator candidate competes near the argmin. *)
          fill_chains = None;
          (* gh-ocannl-1600: the memory-transaction rate, fitted (benchmarks/gh1600_txn_fit.py) on
             the gh-ocannl-1479 cells on rog-nv's RTX 5070 Ti (2026-10-26, 630016bd): once a lane's
             innermost run counts as one footprint (L1 serves it), the qkv and outproj kernels carry
             no excess, and only the weight gradient's transposed operand does; agreement there
             rises 50.0 -> 58.3% over 7.9e11-1.6e12, everywhere else unchanged. Since the count
             takes a block's lane groups together (after gh-ocannl-1661's partitioned copies, whose
             sibling warps read the halves of the same sectors), no candidate at those cells carries
             excess. At fp8mm the gh-ocannl-2574 refit keeps this rate inside the best agreement
             plateau. Overridable by model_transaction_rate. *)
          transaction_rate = Some 1.0e12;
          (* gh-ocannl-1600: no occupancy capacity. At the gh-ocannl-1479 outproj cells on rog the
             physical 100 KiB per SM leaves the deep-K coalesced argmin 1.23x slower, and at b8 (64
             blocks over 46 SMs) residency does not bind at all. With the staged-copy term below it
             still hurts (gh-ocannl-1821: outproj b256 then picks a 64x64x32 coal-k tile 1.21x
             slower than the fastest leaf), so the coalesced layouts enter model_default through the
             copy rate instead. Overridable by model_workgroup_bytes_per_multiprocessor. *)
          workgroup_bytes_per_multiprocessor = None;
          (* gh-ocannl-1821/2574: bytes/s for staged copies, including the launch tail. The auto
             gate also prices direct reads at this rate. Joint fit on rog-nv's RTX 5070 Ti Laptop
             (2026-12-23, 346e4017), with the barrier rate below: qkv b8 goes from 6 to 3 misordered
             pairs out of 113 on median times, with the same winning sketch. Overridable by
             model_staged_copy_rate. *)
          staged_copy_rate = Some 1.6e12;
          (* gh-ocannl-2280: unset on CUDA -- guarded 64x64x8/4x4 leaves run faster on rog (L2
             traffic dominates, gh-ocannl-1821). Overridable by model_staged_idle_rate. *)
          staged_idle_rate = None;
          (* gh-ocannl-2262: the register-reuse rate and the fill in warps, fitted together on the
             gh-ocannl-1479 cells' timings on rog-nv's RTX 5070 Ti (gh-ocannl-1821's window rows,
             re-scored by EXPLAIN_ONLY listings; benchmarks/gh1600_txn_fit.py --shared-rate). At one
             block tile the 2x2 and 4x4 register tiles tied; measured, the 2x2/4x4 ratio is
             1.16-1.28 at 32x32 (256 against 64 threads) and 0.50-0.53 at 16x16 (64 against 16): the
             two terms put it at 1.24 and 0.59. No argmin of the five cells moves, agreement rises
             at every cell (mean 81% -> 96%) across 1.3e12-3.2e12 loads/s, about half the shared
             memory's 5.5e12 cells/s. Within that plateau the rate is where the saturated pairs'
             ratios fit best (mean |log error| 0.08 at 2.5e12, 0.12 at its log-midpoint 2e12; the
             minimum, 0.06 at 4e12, is past the plateau). The gh-ocannl-2574 joint fit retains this
             rate. Overridable by model_shared_load_rate and model_fill_lane_width. *)
          shared_load_rate = Some 2.5e12;
          fill_lane_width = Some warp;
          (* gh-ocannl-2516/2574: thread-barriers/s. Joint fit on rog-nv's RTX 5070 Ti Laptop
             (2026-12-23, 346e4017) cuts outproj b8's median-time ordering errors from 26 to 23 of
             412 and preserves 198/203 correct at b256. The smaller barrier count still favours
             64x64x64/4x4 coal-k over 64x64x8/4x4 there. Overridable by model_barrier_rate. *)
          barrier_rate = Some 2.5e11;
        };
    reporting =
      Device_description.seal_reporting
        {
          (* gh-ocannl-1092: advisory per-format dense tensor-core peaks (reporting-only, never
             feeds autotune ranking or bound pruning), gated by attached devices' minimum compute
             capability via [Cuda_mma.mma_peaks]. *)
          mma_peak_f16 = mma_peaks.f16;
          mma_peak_bf16 = mma_peaks.bf16;
          mma_peak_tf32 = mma_peaks.tf32;
          mma_peak_fp8 = mma_peaks.fp8;
          mma_uses_scalar_peak = false;
        };
  }

let class_limits =
  class_limits_with ~max_resident_threads:None ~multiprocessors:None ~device_wavefronts:[]
