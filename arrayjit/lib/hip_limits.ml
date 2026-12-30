open Base

type device_summary = {
  integrated : bool;
  gcn_arch_name : string;
  warp_size : int;
  multiprocessor_count : int;
  max_threads_per_multiprocessor : int;
  shared_mem_per_multiprocessor : int;
}
[@@deriving sexp_of, equal]

let is_rdna_wave32 { gcn_arch_name; warp_size; _ } =
  (String.is_prefix gcn_arch_name ~prefix:"gfx11" || String.is_prefix gcn_arch_name ~prefix:"gfx12")
  && warp_size = 32

let all_rdna_wave32 devices =
  (not (Array.is_empty devices)) && Array.for_all devices ~f:is_rdna_wave32

type ranking_rates = {
  cache_capacity : int option;
  cache_rate : float option;
  scalar_rate : float option;
  dram_rate : float option;
  saturation_threads : int option;
  sector_rate : float option;
  workgroup_capacity : int option;
  copy_rate : float option;
  idle_rate : float option;
  shared_rate : float option;
  lane_width : int option;
  sync_rate : float option;
}
[@@deriving sexp_of, equal]

let ranking_rates ~wave devices =
  let all_integrated =
    (not (Array.is_empty devices)) && Array.for_all devices ~f:(fun d -> d.integrated)
  in
  let all_discrete =
    (not (Array.is_empty devices)) && Array.for_all devices ~f:(fun d -> not d.integrated)
  in
  let rdna_wave32 = all_rdna_wave32 devices in
  let discrete_rdna_wave32 = all_discrete && rdna_wave32 in
  {
    (* gh-ocannl-1253: the ranking score's two tiers and residency, read only by the untimed
       choosers (Untimed, outside the schedule-cache key). The capacity and the cache bandwidth are
       per class, from benchmarks/gh1253_cells.sh (2026-10-18, d818474a): on a discrete part (tuf,
       RX 7700S, gfx1102) the requested rate of the untiled weight gradient falls to DRAM between
       working sets of 1.5 and 3.0 GB across two runs, on a 1.3 TB/s cache plateau against 261 GB/s
       DRAM; on a unified one (minix, gfx1151) it never reaches DRAM up to the 10.8 GB swept, at 1.7
       TB/s against 235 GB/s -- so an integrated part has no capacity (no DRAM tier), rather than an
       invented one. Mixed machines take the discrete class. *)
    cache_capacity = (if all_integrated then None else Some (2 * 1024 * 1024 * 1024));
    cache_rate = Some (if all_integrated then 1.7e12 else 1.3e12);
    (* gh-ocannl-1442: the ranking score's own rates, below the envelope's ceilings, per class from
       benchmarks/gh1253_cells.sh (2026-10-21, 46d84231): STREAM triad and the seeded
       register-blocktiled sketch's scalar operation rate (its 512 x 512 sweep) -- 235 GB/s and
       2.81e12 on the unified gfx1151 (minix), 261 GB/s and 1.93e12 on the discrete gfx1102 (tuf).
       They predicted the seeded weight gradient at b8 and b256 within 1.14-1.35x on both; at b1,
       0.69x on minix and 0.28x on tuf, whose small kernels sit on an erratic 0.1-0.4 ms floor the
       score does not price. Mixed machines take the discrete class. Override per machine with
       model_dram_bandwidth / model_issue_rate. *)
    scalar_rate = Some (if all_integrated then 2.8e12 else 1.9e12);
    dram_rate = Some (if all_integrated then 2.35e11 else 2.6e11);
    (* gh-ocannl-1479: the threads per multiprocessor at which scalar issue saturates, fitted by
       tools/calibrate_issue_rate.exe's launch sweep on the unified gfx1151 (minix, 20
       multiprocessors; 2026-10-25, ffeac5f8), and on the discrete gfx1102 (tuf, 16 multiprocessors
       as HIP reports them; 2026-10-26, 03369cfe, gh-ocannl-1638): 512, over 8 points with 3
       latency-starved ones left out, largest relative residual 0.164. Both classes' 512 x 512
       calibration kernels are full under them, so issue_rate above needs no normalization (tuf's
       fill-normalized rate came out 1.99e12). Mixed machines take the discrete class. Overridable
       by model_fill_threads. *)
    saturation_threads = Some (if all_integrated then 384 else 512);
    (* gh-ocannl-1600 / gh-ocannl-2280: the memory-transaction rate, fitted
       (benchmarks/gh1600_txn_fit.py) on the gh-ocannl-1479 cells on the unified gfx1151 (minix,
       2026-10-26, 630016bd): the qkv and outproj kernels carry no excess (a lane's innermost run is
       one footprint), the weight gradient's agreement rises 50 -> 75% at rates up to 2e11 and falls
       back above. Only under all_rdna_wave32 (the fit is the 32-lane wavefront's; a CDNA wave64
       part's count groups its 64-lane wavefront, gh-ocannl-2567, unmeasured). Since the count takes
       a block's lane groups together, no candidate at the gh-ocannl-1479 cells on discrete RX 7700S
       (tuf) carries excess, so 1e11 is inert there while opening model_default's coalesced menu
       beside the occupancy capacity and copy rate below. Mixed integrated+discrete hosts stay None
       alongside the staging rates below. Overridable by model_transaction_rate. *)
    sector_rate = (if (all_integrated || all_discrete) && rdna_wave32 then Some 1.0e11 else None);
    (* gh-ocannl-1600: the occupancy factor's capacity, physical: 128 KiB of LDS per WGP (the unit
       multiprocessor_count counts) on the RDNA wave32 parts. With it the deep-K coalesced leaves
       rank as measured at the gh-ocannl-1479 outproj cells on minix (argmin 1.00x of the fastest at
       b8 and b256, against 3.6x and 3.3x without) and tuf (keeping 64x64x128 coal-k behind 64x64x32
       coal-k). Overridable by model_workgroup_bytes_per_multiprocessor. *)
    workgroup_capacity = (if rdna_wave32 then Some 131072 else None);
    (* gh-ocannl-1821 / gh-ocannl-2280: the staged-copy and partition-guarded staged-idle rates,
       fitted jointly on the discrete RX 7700S (tuf, five-replicate exclusive gh-1479 window,
       2026-11-27; benchmarks/gh1600_txn_fit.py --staged-rate sweep --idle-rate sweep) beside the
       physical occupancy capacity and shared-load rate below. On discrete RDNA3, staging volume
       orders 64x64x32 coal-k ahead of 32x32x8 (outproj b8/b256 argmin 1.001x/1.000x of fastest,
       pick 0.56x/0.20x of seeded), while 64x64x8/4x4's Workgroup i < 8 partition guard leaves half
       the block idle across the phase barrier and trails 32x32x8 on every cell (1.29x at wgrad b8
       with 0 VGPR spills; 2.55x at outproj b8 and 2.88x / 4.51x at outproj b256). Across 5e11 B/s
       copy rate, any idle rate in 1.58e11-5.0e11 B/s passes all five cells (3.0e11 is the
       log-midpoint, keeping shared_load_rate 6.3e11 centered in its plateau). The unified class
       (minix) and mixed integrated+discrete hosts keep both unset so an integrated GPU is never
       moved by discrete staging rates. Overridable by model_staged_copy_rate and
       model_staged_idle_rate. *)
    copy_rate = (if discrete_rdna_wave32 then Some 5.0e11 else None);
    idle_rate = (if discrete_rdna_wave32 then Some 3.0e11 else None);
    (* gh-ocannl-2262 / gh-ocannl-2532: the register-reuse rate and the fill in wavefronts, fitted
       together on the discrete RX 7700S (tuf, gh-ocannl-1600's M3 rows at ecb13bb8, re-scored by
       EXPLAIN_ONLY listings; benchmarks/gh1600_txn_fit.py --shared-rate). Measured, 2x2 register
       tiles run 1.45-1.86x slower than 4x4 at a 32x32 block tile, and 16-thread 4x4 blocks
       0.89-1.0x as fast as 64-thread 2x2 ones at 16x16; the two terms put them at 1.75x and 0.88x.
       The outproj argmin moves off the plain 32x32x16/2x2 leaf (2.3x/3.3x slower than the fastest)
       to 32x32x8/4x4 bgrid (1.35x/1.54x), agreement rising at every cell (mean 41% -> 82%) across
       5e11-5e12 loads/s. Within that plateau the rate is where the saturated pairs' ratios fit best
       (mean |log error| 0.10 at 6.3e11, the minimum; 0.32 at its log-midpoint 1.6e12). On unified
       gfx1151 (minix, gh-ocannl-2351), shared loads alone improve six sites and tie at fp8mm in
       both samples. Use the log midpoint of the stable 10^13.6 to 10^14.2 interval. Neither 32 nor
       64 lanes wins at both qkv sizes. Mixed hosts keep both terms unset. Overridable by
       model_shared_load_rate and model_fill_lane_width. *)
    shared_rate =
      (if discrete_rdna_wave32 then Some 6.3e11
       else if all_integrated && rdna_wave32 then Some 7.9e13
       else None);
    lane_width = (if discrete_rdna_wave32 then Some wave else None);
    (* gh-ocannl-2516: explicit workgroup-barrier rate, fitted on the exclusive gh-1479 window on
       discrete RX 7700S (tuf, gfx1102; benchmarks/gh1600_txn_fit.py --barrier-rate sweep). Across
       8e9-5e10 thread-barriers/s (log-midpoint 2.0e10), all five cells pick their fastest leaf
       (argmin 1.000x): 64x64x32/4x4 bgrid coal-k (0.040 ms at b8, 0.987 ms at b256) strictly beats
       guard-free 64x64x8/4x4 bgrid (0.054 ms / 1.150 ms), while qkv b8/b256 and wgrad b8 keep their
       fastest leaves with agreement rising across qkv (93.5 -> 97.8%, 89.2 -> 97.3%) and outproj
       (70.8 -> 77.2%, 72.4 -> 78.3%). Gated on [discrete_rdna_wave32] alongside the other discrete
       staging rates; unified (minix) and mixed hosts stay None. Overridable by
       model_barrier_rate. *)
    sync_rate = (if discrete_rdna_wave32 then Some 2.0e10 else None);
  }

(* The compile-side half (gh-ocannl-1313): LLVM AMDGPU refuses a kernel whose stack frame exceeds
   this many bytes, and hiprtc reports it only after compiling the whole kernel, as an untyped
   [HIPRTC_ERROR_COMPILATION] — "stack frame size (360544) exceeds limit (262136)", measured on
   gfx1102 after 52 s; gh-ocannl-533 saw the same limit on gfx1151. Published as
   [hardware_limits.max_thread_private_bytes], so [Schedule.check_hardware_limits_classified]
   declines such a kernel from its declared [Local] scratch before codegen. A compiler limit, not a
   budget model like the post-link check below, so [hip_scratch_validation] does not lift it: past
   it there is no kernel to validate.

   What is compared is the DECLARED arrays, and the frame holds more than them: 92 bytes more on
   that kernel, and a kernel that spills registers puts its spill slots there too. So the published
   budget keeps a reserve below the compiler's limit, for the same reason [hip_scratch_budget]'s
   near-limit fixture sizes itself about 2 KB under it: a kernel whose arrays land just under 262136
   bytes would otherwise pass the gate and still die in hiprtc, untyped (Codex P1 on PR #1115). A
   kernel whose non-array frame exceeds the reserve can still reach that failure; the reserve
   narrows the band, it cannot close it before codegen. *)
let compiler_frame_limit_bytes = 262136
let frame_reserve_bytes = 1024
let declared_frame_limit_bytes = compiler_frame_limit_bytes - frame_reserve_bytes

(* Total scratch the runtime backs = per-work-item size, rounded up to the allocation granule, times
   the device's maximum resident work-items. The experiment behind both constants is described at
   [Hip_backend]'s launchability validator (gh-ocannl-533). *)
let scratch_granule_bytes = 64
let scratch_total_cap_bytes = 4 * 1024 * 1024 * 1024

let scratch_allocated_per_work_item bytes =
  (bytes + scratch_granule_bytes - 1) / scratch_granule_bytes * scratch_granule_bytes

let scratch_limit_per_work_item ~resident_threads =
  if resident_threads <= 0 then None
  else
    (* Largest granule-aligned size whose full-occupancy total still fits the cap. *)
    let granules_per_work_item =
      scratch_total_cap_bytes / resident_threads / scratch_granule_bytes
    in
    if granules_per_work_item <= 0 then None
    else Some (granules_per_work_item * scratch_granule_bytes)
