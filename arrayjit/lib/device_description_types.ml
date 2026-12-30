(** The types of {!Device_description}, stated once: [device_description.ml] includes this module
    and [device_description.mli] includes its signature. Besides types it holds only their derived
    converters and comparisons. It has no [.mli]: its implementation is its interface. *)

open Base

(** Element formats tensor-core instructions accept for their multiplicand operands, and (reusing
    the same constructors) for their accumulator. This is deliberately NOT [Ops.prec]: formats like
    tf32 have no byte layout of their own, so they must never appear as a tensor node's storage
    precision. *)
type mma_input_format =
  | Mma_f32  (** Genuine f32 multiply-accumulate (Metal [simdgroup_float8x8]). *)
  | Mma_tf32
      (** f32 storage computed with a 10-bit mantissa (CUDA wmma [precision::tf32], sm_80+). Not a
          storage precision — data lives in memory as ordinary f32; only tensor-core loads truncate.
          Gated by {!Numerics.t.tf32_matmuls}. *)
  | Mma_f16
  | Mma_bf16
  | Mma_fp8_e5m2
      (** OCANNL's single fp8 today ([Ops.Fp8_prec], e5m2). An e4m3 constructor slots in here when
          the precision exists (gh-ocannl-481 item 2); descriptor entries are keyed per operand
          pair, so mixed e5m2×e4m3 combinations need no interface change. *)
[@@deriving sexp_of, equal, enumerate]

(** Where an advisory per-format MMA peak constant in {!hardware_limits} came from (gh-ocannl-1092).
    Carried on the constant itself so reports name the source alongside the FLOP/s figure rather
    than flattening datasheet peaks and measured figures into one label. *)
type mma_peak_provenance =
  | Datasheet_class of string
      (** Class-level dense matrix-unit peak cited from vendor architecture documentation; the
          string names the architecture class and source. *)
  | Measured_run of string
      (** Peak derived from a measuring run; the string names the hardware and run. *)
[@@deriving sexp_of]

(** Which accumulator widths an advisory {!mma_peak} constant describes (gh-ocannl-1092). On
    consumer GeForce RTX, dense FP16 with FP16 accumulation runs at twice the FP32-accumulate rate,
    so an f32-accumulate datasheet peak must not score a narrow-accumulate arm ([Wmma_f16_f16]). On
    RDNA3 [v_wmma], both accumulator widths share the same 512 FLOP/cycle/CU rate. *)
type mma_peak_accum = F32_accum_only | Any_accum [@@deriving sexp_of]

type mma_peak = {
  mma_peak_flops : float;
      (** Advisory peak dense matrix-unit throughput in FLOP/s (FMA counted as two, matching
          {!Ir.Cost_model}'s [2*m*n*k] op count). Reporting-only: never feeds autotune ranking or
          bound pruning. *)
  mma_peak_provenance : mma_peak_provenance;
  mma_peak_accum : mma_peak_accum;
}
[@@deriving sexp_of]

(** A physical layout the backend's tensor-core loads can consume for a cooperatively staged operand
    tile, beyond the plain row-major one (gh-ocannl-481 item 3, D3). *)
type mma_staged_layout =
  | Mma_swizzled_b128
      (** {!Low_level.Swizzle_b128}: the CUDA inline-PTX [mma.sync] arms read it with
          [ldmatrix.sync.aligned.m8n8] or swizzle-aware byte gathers where [ldmatrix.b16] cannot
          form the register. Metal banks too but has no [ldmatrix] analogue; a later [simdgroup]-era
          entry would reuse this type. *)
[@@deriving sexp_of, equal]

(** Where a tensor-unit rendering keeps its accumulator. The distinction is observable whenever a
    reduction is split into outer [k] blocks: {!Mma_per_statement} crosses only the intrinsic's own
    [k] extent, while {!Mma_fragment_scope} crosses the enclosing serial reduction. *)
type mma_emission_scope =
  | Mma_per_statement
      (** One {!Low_level.Tile_mma} emitted by the backend's [mma_syntax] hook. In a staged schedule
          this form reloads and stores [d] at every outer [k] block. *)
  | Mma_fragment_scope
      (** A persistent accumulator emitted by [mma_fragment_syntax], loaded before and stored after
          the enclosing serial reduction. *)
[@@deriving sexp, compare, equal, enumerate]

type mma_capability = {
  mma_simd_width : int;
      (** Threads cooperating in one tile-MMA instruction (CUDA warp / Metal simdgroup width). *)
  mma_tile : int * int * int;
      (** The canonical intrinsic tile shape [(m, n, k)] (8×8×8 for Metal [simdgroup_matrix],
          16×16×16 for CUDA wmma), used where schedule construction has no typed operand site; a
          {!Low_level.t.Tile_mma}'s block extents must be multiples of the tile of the format
          actually emitted. Typed matmul/conv sketch seeds use [mma_format_tiles] below. *)
  mma_format_tiles :
    ((mma_input_format * mma_input_format * mma_input_format) * (int * int * int)) list;
      (** Per (a-operand, b-operand, accumulator) format intrinsic tile shapes, for formats whose
          tile diverges from [mma_tile] as well as the ones matching it (e.g. CUDA fp8 16×8×32, tf32
          16×16×8). Typed autotune seeds use the matching entry for divisibility; whether a given
          call ultimately emits is still decided by the backend's [mma_syntax] hook plus the
          {!Numerics} policy.

          The accumulator format is part of the key because it is NOT free to choose: the operand
          pair that a backend supports against an f32 accumulator is generally not the pair it
          supports against a narrow one. CUDA is the case that made this explicit (gh-ocannl-545):
          [nvcuda::wmma] pairs bf16 operands with a [float] accumulator only, so keying on the
          operands alone made the autotuner seed — and time, and rank — 36 candidates per arm on a
          uniformly-bf16 network that every one of them rendered as the lane-0 scalar fallback. *)
  mma_f16_wide_acc_scopes : mma_emission_scope list;
      (** The emission scopes in which the backend's uniform-f16 arm — an f16-storage destination
          with f16 operands — holds the accumulator in f32 and converts once at that scope's [d]
          boundary, as {!Numerics.Fp16_wide} requires (gh-ocannl-680, gh-ocannl-836).

          CUDA sm_80+ advertises both: {!Mma_per_statement} through its inline-PTX
          [mma.sync.m16n8k16] arm, and {!Mma_fragment_scope} since gh-ocannl-925 through
          [nvcuda::wmma] [float] accumulator fragments whose f16 [d] crosses a converted boundary
          addressed by a coordinate table (wmma's element order is unspecified, so no fragment-to-
          fragment copy). HIP advertises both scopes since gh-ocannl-789 (rocWMMA's
          [(f16, f16, f32)] fragments and converted boundary), and Metal advertises both since
          gh-ocannl-837 (mixed-type [simdgroup_multiply_accumulate] plus a converted destination
          boundary, staged through per-simdgroup threadgroup scratch since gh-ocannl-2372).
          Withholding only the unsupported scope preserves legal tensorized schedules without
          letting an outer [k] split introduce extra f16 narrowing boundaries. *)
  mma_f16_auto_wide : bool;
      (** Whether {!Numerics.Fp16_auto} resolves wide on this backend — the backend's own
          [fp16_auto_wide] constant, which its [accum_prec] and mma arm table read through the same
          {!Numerics.fp16_accum_wide} (gh-ocannl-2195). Carried here because the seeding gates
          ([Sketch_families.wide_acc_withholding],
          {!Device_description.advertises_mma_format_in_scope}) see the descriptor, not the backend:
          under a wide-resolving auto they must withhold the uniform-f16 seeds of any scope missing
          from {!mma_f16_wide_acc_scopes}, exactly as under {!Numerics.Fp16_wide} (CUDA below sm_80
          lists none). [true] on CUDA and HIP, [false] on Metal. *)
  mma_f16_narrow_floored : bool; [@sexp_drop_default.equal] [@default false]
      (** Whether the backend floors {!Numerics.Fp16_prefer_narrow} (the [performance] and
          [approximate] profiles' request) to its {!Numerics.Fp16_auto} rather than resolving it as
          {!Numerics.Fp16_narrow} — the backend's own [fp16_narrow_floored] constant, read through
          the same {!Numerics.fp16_accum_wide} as its [accum_prec] and arm table, and carried here
          for the same seeding gates as {!mma_f16_auto_wide} (gh-ocannl-2233). [true] on HIP,
          [false] on CUDA and Metal. Rendered only when [true], so the descriptors that do not floor
          keep the schedule-cache key they had (the descriptor is a [Key] field of the limits). *)
  mma_bf16_wide_acc_scopes : mma_emission_scope list;
      (** The bf16 twin of {!mma_f16_wide_acc_scopes}: the emission scopes in which the backend's
          uniform-bf16 arm holds the accumulator in f32 and converts once at that scope's [d]
          boundary, as {!Numerics.Bf16_wide} requires (gh-ocannl-838). HIP advertises both scopes
          (rocWMMA's [(bf16, bf16, f32)] fragments behind the same converted boundary as the wide
          f16 arm); CUDA sm_80+ both (its inline-PTX [m16n8k16] arm, whose accumulate is f32 in
          hardware, per statement, and since gh-ocannl-1063 that arm's per-lane registers held
          across the outer reduction); Metal both (a [simdgroup_float8x8] accumulator over bfloat
          operand fragments behind the wide-f16 arm's converted destination boundary, gh-ocannl-923,
          gh-ocannl-2372). *)
  mma_staged_layouts :
    ((mma_input_format * mma_input_format * mma_input_format) * mma_staged_layout) list;
      (** Format triples whose cooperatively staged operand tiles the backend can read in a
          non-row-major layout, and which layout (gh-ocannl-481 item 3, D3). Autotune's {e staged}
          mma sketches seed a swizzled twin per staged seed exactly for the advertised triples — the
          tuner, not a heuristic, then decides whether the bank-conflict fix beats the plain tile.

          Keyed by format triple for the same reason as [mma_format_tiles], and pre-filtered for the
          same reason (gh-ocannl-479): eligibility is per operand AND per orientation, and the
          orientation the staged sketches mint is each role's own. CUDA's fp8 arm, for instance,
          feeds A from [ldmatrix] in that orientation; B's four bytes per register are strided, so
          its row-major staged tile uses swizzle-aware byte gathers instead (gh-ocannl-1073). Both
          operands tensorize, allowing the advertised swizzled twin. Empty everywhere the question
          does not arise. *)
  mma_pipeline_depths : int list;
      (** Software-pipelining depths beyond the unpipelined 1 that autotune's {e staged} mma/conv
          sketches propose as twins of each staged seed ([Schedule.Stage ~pipeline_depth],
          gh-ocannl-487) — a list, not a flag, so the search has a dimension. The portable
          double-buffered rendering is backend-generic, but a depth is advertised only where the arm
          has been validated on hardware: Metal ([[2]], phase 1, portable form) and CUDA ([[2]] on
          sm_80+, phase 2, the [cp.async] arm); HIP stays empty until its LDS async-copy arm lands.
          Empty on CPU backends (cooperative staging is not renderable there). *)
}
[@@deriving sexp_of, equal]
(** Tensor-core capability descriptor (docs/design/tensorize-mma.md §6). Which operand precisions
    are supported is decided per call by the backend's [mma_syntax] hook (the emission is the source
    of truth); this record carries what schedule construction needs. *)

type timing_identity = { device_signature : string; toolchain_signature : Sexp.t option }
[@@deriving sexp_of, equal]
(** Concrete device capabilities and optional observed toolchain metadata for timing evidence.
    Separate from conservative construction limits. Include model/throughput properties or stable
    physical identity, not just an ordinal. Toolchain metadata is intentionally partial: its absence
    does not disable caching or claim that all driver/runtime/compiler inputs are represented. The
    toolchain signature is structured (a [Sexp.message] on CUDA and HIP, cc's list of observations),
    or an atom where the backend observes one opaque string (Metal's OS build). *)

type mp_residency_limits = {
  mp_count : int;
  mp_max_threads : int;
  mp_max_blocks : int option; [@sexp.option]
  mp_warp_size : int option; [@sexp.option]
  mp_workgroup_memory_bytes : int;
  mp_workgroup_memory_reserve_bytes : int;
  mp_integrated : bool; [@sexp_drop_default.equal] [@default false]
}
[@@deriving compare, sexp_of]
(** Physical per-multiprocessor (SM / WGP / CU) workgroup-residency geometry (gh-ocannl-2518): the
    multiprocessor count, resident thread slots per multiprocessor, optional hardware
    blocks-per-multiprocessor cap, optional physical warp/wavefront width for rounding resident
    workgroups (falling back to [simdgroup_width] when omitted; transaction pricing reads
    {!untimed_limits.device_wavefronts} independently of residency classification, gh-ocannl-2864),
    shared-memory capacity per multiprocessor in bytes, and per-block driver/hardware shared-memory
    reservation in bytes (CUDA [reserved_shared_memory_per_block], 0 on HIP), all in the same
    hardware unit (SM on CUDA, WGP on RDNA3/4 wave32 HIP, CU on CDNA wave64 HIP). Distinct from the
    [Untimed] cost-model advisories ([multiprocessors], [max_resident_threads],
    [workgroup_bytes_per_multiprocessor]), which may be unset or overridden for ranking calibration
    without altering the seed space. [mp_integrated] keeps the memory model with the device whose
    residency it qualifies for bank-padding sibling selection (gh-ocannl-2576). *)

type hip_device_residency_query = {
  hip_gcn_arch_name : string;
  hip_warp_size : int;
  hip_multiprocessor_count : int;
  hip_max_threads_per_multiprocessor : int;
  hip_shared_mem_per_multiprocessor : int;
  hip_integrated : bool;
}
(** Raw HIP device attributes needed to classify one device's physical LDS accounting unit
    independently of MMA support (gh-ocannl-2518). *)

type untimed_limits = {
  cache_capacity_bytes : int option; [@sexp.option]
      (** [Untimed] (see {!Device_description.limits_key}): the cache capacity of the cost model's
          ranking score (gh-ocannl-1253, {!Ir.Cost_model.ranking_seconds_of}) — once a kernel's
          working set, per-block global read bytes times resident blocks, exceeds it, global reads
          are charged per block rather than as distinct cells. A FITTED constant of that proxy, not
          the device's L2 size: the working set sums per-block footprints that resident blocks
          share, so the value that separates cache-resident from DRAM-bound kernels sits well above
          any physical cache. Per-class advisories on CUDA and HIP, and a fitted one on the C
          backends (gh-ocannl-1687, [Schedulers.cpu_mma_limits]), overridable by config
          [model_cache_capacity]; [None] elsewhere: no DRAM tier (see {!field-cache_bandwidth}).
          Read only by the untimed choosers, never by schedule construction, codegen or timing — so
          it is not in the schedule-cache key ({!Device_description.limits_key}). *)
  max_resident_threads : int option; [@sexp.option]
      (** [Untimed]: how many threads the whole device keeps resident at once (multiprocessors times
          threads per multiprocessor), which divided by a kernel's workgroup size is the ranking
          score's resident-block count. [None] where unknown: every block then counts as resident.
          Same readers and same cache identity as {!field-cache_capacity_bytes}. *)
  cache_bandwidth : float option; [@sexp.option]
      (** [Untimed]: the rate, in bytes/s, at which the cache serves re-reads within capacity — the
          ranking score's second tier (gh-ocannl-1253): cross-block re-reads of a kernel whose
          working set fits {!field-cache_capacity_bytes} are charged at this rate rather than for
          free; it is the requested-rate plateau of the capacity sweep below the capacity
          ([tools/calibrate_cache_capacity.exe]). Overridable by config [model_cache_bandwidth];
          [None] where unmeasured, which leaves re-reads within capacity uncharged. Same readers and
          same cache identity as {!field-cache_capacity_bytes}. *)
  issue_rate : float option; [@sexp.option]
      (** [Untimed]: the effective scalar operation rate, in operations/s ([summary.flops]' units,
          an FMA counting two), of a register-blocktiled kernel, its operand staging included — the
          ranking score's compute leg for scalar work (gh-ocannl-1442,
          {!Ir.Cost_model.ranking_seconds_of}), where {!hardware_limits.peak_flops} stays the
          bound's ceiling; accepted [Tile_mma] work is priced at {!field-mma_rate}. The slope of
          [tools/calibrate_issue_rate.exe]'s sweep of the seeded weight-gradient sketch — or, where
          {!field-fill_threads} is set, the full-fill rate its launch sweep fits jointly with it
          (gh-ocannl-1479): the two are one calibration, and a pre-fill rate under a fill model
          double-counts the calibration kernel's partial fill. Read as at most
          {!hardware_limits.peak_flops}. Overridable by config [model_issue_rate]; [None] where
          unmeasured, which prices scalar work at {!hardware_limits.peak_flops} as before. Same
          readers and same cache identity as {!field-cache_capacity_bytes}. *)
  dram_bandwidth : float option; [@sexp.option]
      (** [Untimed]: the DRAM rate kernels achieve, in bytes/s — the ranking score's DRAM tier and
          distinct-byte charge (gh-ocannl-1442), where {!hardware_limits.peak_memory_bandwidth}
          stays the bound's class ceiling. The STREAM fit of [tools/calibrate_bandwidth.exe]. Read
          as at most {!hardware_limits.peak_memory_bandwidth}. Overridable by config
          [model_dram_bandwidth]; [None] where unmeasured, which prices DRAM traffic at
          {!hardware_limits.peak_memory_bandwidth} as before. Same readers and same cache identity
          as {!field-cache_capacity_bytes}. *)
  mma_rate : float option; [@sexp.option]
      (** [Untimed]: the effective rate, in operations/s (an FMA counting two), of [Tile_mma] work
          the backend's [mma_accepts] hook accepts — the ranking score's compute leg for work on the
          matrix units (gh-ocannl-1495, {!Ir.Cost_model.ranking_seconds_of}). A FITTED constant of
          the emitted tensorized kernels, operand staging and shared-memory loads included, not the
          units' datasheet peak: the geometric mean of the rates the staged tensorized leaves of a
          site achieve ([benchmarks/gh1442_agreement.py --fit-mma]). Read as at most
          {!hardware_limits.peak_flops}. Overridable by config [model_mma_rate]; [None] where
          unmeasured, which prices tile-MMA work at {!hardware_limits.peak_flops} as before. Same
          readers and same cache identity as {!field-cache_capacity_bytes}. *)
  device_gather_rate : float option; [@sexp.option]
      (** [Untimed]: how many per-lane operand gather instructions a lane group issues per second
          from DEVICE memory — the rate of the ranking score's device-gather term (gh-ocannl-1495,
          {!Ir.Cost_model.device_operand_gathers}): a [Tile_mma] operand the arm gathers element by
          element straight from global memory (an unstaged inline-PTX operand) costs its count over
          this rate, at the [Tile_mma] contexts' fill. Its unit is the operand-load count's
          (executions per lane group times instructions per lane). Shared-memory gathers, [ldmatrix]
          and whole-fragment loads are not counted. A FITTED constant: the rate that makes a site's
          unstaged tensorized leaves' excess over {!field-mma_rate} come out as measured
          ([benchmarks/gh1442_agreement.py --fit-mma]). Overridable by config
          [model_device_gather_rate]; [None] where unmeasured, which adds no term. Same readers and
          same cache identity as {!field-cache_capacity_bytes}. *)
  multiprocessors : int option; [@sexp.option]
      (** [Untimed]: the device's multiprocessor (SM / CU / GPU core) count — the [P] of the ranking
          score's launch fill (gh-ocannl-1479, {!Ir.Cost_model.context_fill}). Queried on CUDA and
          HIP; on Metal, which publishes none, read from the IORegistry's [gpu-core-count]
          (gh-ocannl-1638; [None] on a non-AGX GPU); [None] elsewhere. Overridable by config
          [model_multiprocessors]. The launch fill applies only when both this and
          {!field-fill_threads} resolve. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  fill_threads : int option; [@sexp.option]
      (** [Untimed]: the threads per multiprocessor at which a register-blocktiled kernel's scalar
          issue saturates — the [t] of the launch fill (gh-ocannl-1479). A FITTED constant of the
          launch sweep of [tools/calibrate_issue_rate.exe], jointly with {!field-issue_rate}, which
          it normalizes (the rate is then a full-fill rate); not the physical residency. Per-class
          advisories where measured, overridable by config [model_fill_threads]; [None] elsewhere,
          which leaves the compute leg as before. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  fill_chains : int option; [@sexp.option]
      (** [Untimed]: the independent accumulation chains a thread must carry to count as a whole
          thread in the launch fill -- the cap [L] of its per-thread ILP credit (gh-ocannl-1639,
          {!Ir.Cost_model.context_fill}'s [fm_chains]): a context whose threads carry [c < L] chains
          ({!Ir.Cost_model.launch_contexts}' census: a register tile's [rm * rn] private
          accumulators) counts [T * c / L] threads. {!field-fill_threads} was fitted on 4x4 register
          tiles (16 chains a thread), so at any [L <= 16] every calibration kernel's fill, and with
          it {!field-fill_threads} and {!field-issue_rate}, is unchanged: the cap needs no refit of
          either, and above 16 they would need one. A FITTED constant, per device class,
          ranking-only (the launch sweep cannot identify it: its threads all carry 16 chains).
          Overridable by config [model_fill_chains]; [None] where unfitted, which is [L = 1], the
          thread-only fill -- every backend today: the rog fit moved no ranking decision
          (cuda_backend.ml has the evidence). Read wherever the fill model is, the [auto] seeding
          gate included. Same cache identity as {!field-cache_capacity_bytes}. *)
  transaction_rate : float option; [@sexp.option]
      (** [Untimed]: how many excess 32-byte memory sectors a device serves per second -- the rate
          of the ranking score's memory-transaction term (gh-ocannl-1600,
          {!Ir.Cost_model.memory_transactions}): per launch block (its lane groups of wavefront
          lanes, gh-ocannl-2567, gh-ocannl-2864, sharing what L1 serves), the sectors a global
          access touches beyond the compact count for the same distinct bytes, at the access's own
          context fill, added to the compute leg. What orders a layout whose lanes read contiguous
          cells against a twin whose lanes stride. A FITTED constant
          ([benchmarks/gh1600_txn_fit.py]), per device class. Overridable by config
          [model_transaction_rate]; [None] where unmeasured, which adds no term and keeps the
          coalesced layouts out of [model_default]'s candidate set. Same readers and same cache
          identity as {!field-cache_capacity_bytes}. *)
  device_wavefronts : int option list; [@sexp.list]
      (** [Untimed] (see {!Device_description.limits_key}): the deduplicated physical warp/wavefront
          width of every queried device ([Some w] when positive, [None] when a queried device
          reports no positive width), carried independently of whether
          {!hardware_limits.workgroup_residency} classifies the device's LDS residency unit
          (gh-ocannl-2864). Read only by [Autotune.pricing_wavefront] (through
          {!Device_description.val-untimed_limits}) for the ranking score's memory-transaction count
          and [Autotune.model_explain]'s transaction columns: one common positive width across all
          queried devices is used, falling back to {!hardware_limits.simdgroup_width} when devices
          disagree, any width is missing, or no device width was queried (Metal, CPU, synthetic
          limits). Residency rounding in {!Device_description.resident_blocks_per_mp} keeps reading
          {!mp_residency_limits.mp_warp_size}. Omitted from the sexp when [[]], so schedule-cache
          keys are unchanged. *)
  workgroup_bytes_per_multiprocessor : int option; [@sexp.option]
      (** [Untimed]: the workgroup-shared memory one multiprocessor (SM / WGP) holds for all its
          resident blocks -- the capacity of the ranking score's occupancy factor (gh-ocannl-1600,
          {!Ir.Cost_model.val-occupancy}): a kernel declaring [W] workgroup bytes in blocks of [T]
          threads keeps [min (capacity / W) (threads per multiprocessor / T)] blocks resident, and
          its compute leg is divided by the fraction of the multiprocessor's thread slots they fill
          (the threads per multiprocessor are {!field-max_resident_threads} over
          {!field-multiprocessors}). Also the second half of [model_default]'s gate on the coalesced
          layouts, beside {!field-transaction_rate}: their deep-K tiles are told apart only by it.
          The physical value where advisory (HIP's RDNA wave32 parts: 128 KiB of LDS per WGP, the
          unit HIP counts as a multiprocessor); [None] where the occupancy does not explain the
          measured order (CUDA, gh-ocannl-1600) or is unmeasured. Overridable by config
          [model_workgroup_bytes_per_multiprocessor]. Same readers and same cache identity as
          {!field-cache_capacity_bytes}. *)
  staged_copy_rate : float option; [@sexp.option]
      (** [Untimed]: how many bytes per second a launch's operand staging copies move into workgroup
          memory -- the rate of the ranking score's staged-copy term (gh-ocannl-1821,
          {!Ir.Cost_model.type-operand_census}'s [oc_staged]): the bytes a scalar blocktile's copies
          write into its staged tiles over every block and k-step
          ([M * N * K * (BM + BN) / (BM * BN)] cells), each context's over its fill, added to the
          compute leg. What orders a site's staged block tiles (64-, 32- and 16-wide) against each
          other, which the flat compute leg tied and the k-block depth does not explain. Where it
          resolves, the launch fill also takes the launch tail ({!Ir.Cost_model.context_fill}'s
          [tail]): the two were fitted together, on top of {!field-issue_rate} -- refit one, refit
          both. The [auto] seeding gate also prices direct global scalar operand reads at this rate
          (gh-ocannl-2279). It is the second half of [model_default]'s gate on the coalesced
          layouts, beside {!field-transaction_rate}, as an alternative to
          {!field-workgroup_bytes_per_multiprocessor}. A FITTED constant
          ([benchmarks/gh1600_txn_fit.py --staged-rate], [benchmarks/gh1821_geometry_fit.py] on
          listings without the kernels' [stg=]), per device class, in bytes of the staged node's
          storage precision (fitted at f32). Overridable by config [model_staged_copy_rate]; [None]
          where unmeasured, which adds no term, leaves the fill continuous and admits nothing. Read
          by [model_default]'s ranking only: the [auto] seeding gate, which weighs a staged sketch
          against an unstaged preset the term was not fitted for, prices neither the term nor the
          tail. Same cache identity as {!field-cache_capacity_bytes}. *)
  staged_idle_rate : float option; [@sexp.option]
      (** [Untimed]: how many refused bytes per second a launch's partition-guarded operand staging
          copies pay for workgroup lanes left idle across the phase barrier (gh-ocannl-2280,
          {!Ir.Cost_model.type-operand_census}'s [oc_idle]): when a [Workgroup] [i < c] guard
          encloses a staged copy (e.g. a 64x64x8/4x4 blocktile whose 16-thread workgroup axis copies
          an 8-deep k-tile), the refused lanes' bytes over their fill are added to the compute leg
          over this rate. A FITTED constant ([benchmarks/gh1600_txn_fit.py --idle-rate]), per device
          class. Overridable by config [model_staged_idle_rate]; [None] where unmeasured, which adds
          no term. Read by the leaf ranking ([model_default], [model_explain]); the [auto] seeding
          gate prices no idle bytes. Same cache identity as {!field-cache_capacity_bytes}. *)
  shared_load_rate : float option; [@sexp.option]
      (** [Untimed]: how many workgroup-memory cells per second a launch's threads load beyond the
          calibration register tile's reuse -- the rate of the ranking score's register-reuse term
          (gh-ocannl-2262, {!Ir.Cost_model.type-operand_census}'s [oc_shared]): per k-step a thread
          of an [rm x rn] register tile reads [rm + rn] staged cells for [rm * rn] multiply-adds,
          and the loads beyond {!Ir.Cost_model.reference_loads_per_op} per scalar operation (the 4x4
          tile {!field-issue_rate} was fitted on, whose loads that rate already carries), each
          context's over its fill, are added to the compute leg. What orders a 2x2 register tile
          against a 4x4 one at one block tile, which every other term ties. A FITTED constant
          ([benchmarks/gh1600_txn_fit.py --shared-rate]), per device class. Overridable by config
          [model_shared_load_rate]; [None] where unmeasured, which adds no term. Read by the leaf
          ranking ([model_default], [model_explain]); the [auto] seeding gate prices no shared
          loads. Same cache identity as {!field-cache_capacity_bytes}. *)
  fill_lane_width : int option; [@sexp.option]
      (** [Untimed]: the lane group a block's threads issue in, as the launch fill counts them
          (gh-ocannl-2262, {!Ir.Cost_model.context_fill}'s [lane_width]): a block of [T] threads
          occupies [W * ceil (T / W)] lanes, and saturated, does [T] lanes' work of them -- a
          16-thread block on 32-lane groups half a full group's. Unsaturated launches, and blocks of
          a multiple of [W] threads (every calibration kernel's), fill as without it. Not fitted:
          the hardware's issue width, stated where the score's evidence supports it, from the
          binding {!hardware_limits.simdgroup_width} reads. Overridable by config
          [model_fill_lane_width]; [None], which is [W = 1], the thread-only fill. Read wherever the
          fill model is but the [auto] seeding gate, which keeps the thread-only fill. Same cache
          identity as {!field-cache_capacity_bytes}. *)
  barrier_rate : float option; [@sexp.option]
      (** [Untimed]: how many explicit workgroup thread-barriers per second the device retires --
          the rate of the ranking score's workgroup-barrier term (gh-ocannl-2516,
          {!Ir.Cost_model.type-operand_census}'s [oc_barriers]): explicit
          {!Low_level.t.Workgroup_barrier} arrivals scaled by launch [block_threads] over their
          launch fill, added to the compute leg before occupancy. Separates deeper K-tiles (fewer
          barriers per output tile) from guard-free shallow K-tiles without confounding block-tile
          area. A FITTED constant ([benchmarks/gh1600_txn_fit.py --barrier-rate]), per measured
          device class. Overridable by config [model_barrier_rate]; [None] where unmeasured, which
          adds no term. Read by the leaf ranking ([model_default], [model_explain], and
          model-ordered [seeded_params]); the [auto] seeding gate's preset comparison prices no
          barriers. Same cache identity as {!field-cache_capacity_bytes}. *)
}
[@@deriving sexp_of]
(** The [Untimed] fields of {!hardware_limits} (see {!Device_description.limits_key}): what only the
    untimed choosers read. The record holds them sealed, as {!sealed_untimed}. *)

type reporting_limits = {
  mma_peak_f16 : mma_peak option; [@sexp.option]
      (** [Reporting] (see {!Device_description.limits_key}): advisory dense matrix-unit peak for
          FP16 operands, in FLOP/s (FMA counted as two), with its provenance (gh-ocannl-1092).
          Reporting-only: used by the benchmark report's [kernel %peak] column through
          {!Autotune_core.mma_peak_leg} and [Bench_json.choose_ceiling]; never consulted by schedule
          construction, codegen, timing, autotune bound pruning, or untimed model ranking.
          Overridable by config [model_peak_mma_f16]; [None] where no separate matrix-unit constant
          applies (e.g. Metal, where {!field-mma_uses_scalar_peak} maps tensorized kernels to the
          scalar ceiling, and the C backends). *)
  mma_peak_bf16 : mma_peak option; [@sexp.option]
      (** [Reporting]: advisory dense matrix-unit peak for BF16 operands, in FLOP/s, with its
          provenance (gh-ocannl-1092). Overridable by config [model_peak_mma_bf16]. Same contract as
          {!field-mma_peak_f16}. *)
  mma_peak_tf32 : mma_peak option; [@sexp.option]
      (** [Reporting]: advisory dense matrix-unit peak for TF32 operands (f32 storage truncated to
          10-bit mantissa on CUDA sm_80+ tensor cores), in FLOP/s, with its provenance
          (gh-ocannl-1092). Overridable by config [model_peak_mma_tf32]. Same contract as
          {!field-mma_peak_f16}. *)
  mma_peak_fp8 : mma_peak option; [@sexp.option]
      (** [Reporting]: advisory dense matrix-unit peak for FP8 operands (CUDA sm_89+ e5m2), in
          FLOP/s, with its provenance (gh-ocannl-1092). Overridable by config [model_peak_mma_fp8].
          Same contract as {!field-mma_peak_f16}. *)
  mma_uses_scalar_peak : bool; [@sexp_drop_default.equal] [@default false]
      (** [Reporting] (see {!Device_description.limits_key}): whether GPU [Tile_mma] intrinsics
          execute on the same shader ALUs as scalar f32 arithmetic, so the scalar
          {!hardware_limits.peak_flops} ceiling (and any [model_peak_flops] override) applies
          directly to tensorized kernels when no per-format [model_peak_mma_*] override is set
          (gh-ocannl-1092). [true] on Apple Silicon Metal ([simdgroup_matrix] runs on the shader
          ALUs on M1-M4); [false] elsewhere. Never consulted by scheduling, codegen, timing, or
          autotune ranking. *)
}
[@@deriving sexp_of]
(** The [Reporting] fields of {!hardware_limits} (see {!Device_description.limits_key}). The record
    holds them sealed, as {!sealed_reporting}. *)

(* Sealed here and not in [device_description.ml]: this module has no interface of its own and is
   reachable as [Ir.Device_description_types], so a representation visible in it is visible
   everywhere. *)
include (
  struct
    type sealed_untimed = untimed_limits [@@deriving sexp_of]
    type sealed_reporting = reporting_limits [@@deriving sexp_of]

    let seal_untimed = Fn.id
    let seal_reporting = Fn.id
    let untimed_limits = Fn.id
    let reporting_limits = Fn.id
  end :
    sig
      type sealed_untimed [@@deriving sexp_of]
      (** The [Untimed] fields as {!hardware_limits} carries them. Abstract, so that a definition
          which decides something the schedule cache does not key on has to say so, by calling
          {!val-untimed_limits}. *)

      type sealed_reporting [@@deriving sexp_of]

      val seal_untimed : untimed_limits -> sealed_untimed
      val seal_reporting : reporting_limits -> sealed_reporting

      val untimed_limits : sealed_untimed -> untimed_limits
      [@@alert
        untimed_limits
          "Not in the schedule cache's key: what a searched, compiled or replayed schedule depends \
           on must not read it. An untimed chooser waives this alert where it reads"]

      val reporting_limits : sealed_reporting -> reporting_limits
      [@@alert
        reporting_limits
          "Not in the schedule cache's key and in no ranking score. A report waives this alert \
           where it reads"]
    end)

type hardware_limits = {
  max_bound_pools : int option;
      (** Maximum number of distinct device-memory pools one routine may bind. [None] when the
          backend imposes no pool binding budget. Counts pools, not tensor nodes: host uploads and
          device copies into one context share arenas. Metal enforces this at link time. *)
  max_threads_per_workgroup : int option;
      (** Upper bound on the number of threads in one workgroup (CUDA thread block / Metal
          threadgroup); [None] when the backend imposes no limit (the C backends render annotated
          loops serially). *)
  max_workgroup_memory_bytes : int option;
      (** Capacity in bytes of the workgroup-shared memory (CUDA [__shared__] / Metal
          [threadgroup]); [None] when the backend imposes no limit. *)
  workgroup_residency : mp_residency_limits list; [@sexp.list]
      (** Per-device physical multiprocessor workgroup-residency geometry (gh-ocannl-2518),
          consulted by [Sketch_families] to detect when +16 B bank padding crosses an integer
          workgroups-per-MP residency tier on a saturated launch for any visible device and emit a
          [" nopad"] sibling candidate. Keeping each device's tuple intact prevents cross-device
          minima from hiding a residency drop on a heterogeneous host. [Key]-class because it shapes
          both [Autotune.tune]'s and [Autotune.model_default]'s candidate menus; omitted from the
          sexp when [[]] (Metal, CPU, unknown HIP unit, synthetic limits). *)
  max_thread_private_bytes : int option; [@sexp.option]
      (** The per-work-item budget for one kernel's declared scratch arrays: the largest private
          (stack) frame the backend's compiler accepts, less a reserve for what else lands on the
          frame (gh-ocannl-1313). The kernel's routine-scoped scratch, the function-scope arrays of
          its [Local]-placed nodes ([Schedule.thread_private_bytes]), is checked against it
          pre-driver by [Schedule.check_hardware_limits_classified], as
          [Schedule_outcome.Thread_scratch]. Without the check, a kernel over the limit reaches the
          device compiler, which refuses it untyped after compiling the whole kernel: HIP's hiprtc
          took 52 s to report [stack frame size (360544) exceeds limit (262136)] on the serial base
          form of a GPT-2 training step, whose 89 [Local] arrays declare 360452 bytes, and under
          strict failure classification that ended the search (outcome [pre-search-failure]). HIP:
          LLVM AMDGPU's frame limit of 262136 bytes, on every AMD part seen (gfx1102, gfx1151), less
          a 1 KiB reserve (that kernel's frame held 92 bytes beyond its arrays; spills add more),
          independent of the post-link scratch-budget check that HIP applies to what does compile.
          [None] where unmeasured, which checks nothing, and on the C backends. Omitted from the
          record's sexp when [None], so adding it moved no other backend's schedule-cache key. *)
  max_workgroup_dims : (int * int * int) option;
      (** Per-dimension upper bounds on the launch's workgroup shape — the caps on [.x], [.y] and
          [.z] of {!Low_level.type-launch_dims}' [block], in that order. Beside, not instead of,
          {!field-max_threads_per_workgroup}: that one caps the {e product}, and the two are not the
          same fact. CUDA's [maxThreadsDim] is [(1024, 1024, 64)] — the [.z] component is 16x
          smaller than the product cap — so a workgroup of [2 x 2 x 128] has a perfectly legal
          512-thread product and is still an invalid launch configuration (gh-ocannl-679).
          [Workgroup] slots are capped at 3 and the innermost binds [.x], so the outermost annotated
          loop's extent lands on [.z] directly; no fold is involved.

          Unlike {!field-max_grid_yz} this carries all three bounds rather than one shared one,
          because here the dimensions genuinely differ: on CUDA [.z] is the odd one out, while HIP
          (queried [max_threads_dim]) and Metal ([maxThreadsPerThreadgroup]'s three components)
          report three equal values. [None] on the C backends, which render annotated loops
          serially.

          A tuple rather than an [int array], on two independent grounds. It is the shape
          {!field-mma_tile} already uses for a 3-D quantity here; and it is {e immutable}, which
          this record needs from every field it has. The GPU backends memoize their
          [hardware_limits] behind a [lazy] and [Context.hardware_limits] returns that record
          itself, so one mutable cell anywhere in it would let a caller deriving tighter limits for
          a custom schedule write through into the process-wide singleton — after which compiles
          reject legal kernels or admit illegal ones, with nothing to point at. A tuple also makes
          the arity exactly the three [Workgroup] slots, so no reader has to bounds-check a length
          the type does not promise.

          Enforced pre-driver by [Schedule.check_hardware_limits_classified] (as
          [Schedule_outcome.Workgroup_x_extent] / [_y_] / [_z_extent]); [Schedule.default_gpu] and
          [Schedule.zero_expansion] clamp their block size against the [.x] entry too, and check the
          [.y]/[.z] entries a widened workgroup reaches, so the gate is a backstop rather than the
          first line of defence. *)
  max_grid_x : int option; [@sexp.option]
      (** Maximum number of groups on [.x]. CUDA and HIP query this device limit separately from the
          unsigned 32-bit width of each launch argument (gh-ocannl-3151). Metal's is in
          {!Device_description.metal_grid_limits}. *)
  max_work_items_per_dim : int option; [@sexp.option]
      (** Maximum grid extent times workgroup extent along each axis, inclusive. HIP imposes this
          additional bound even when both arguments separately fit. *)
  max_grid_yz : int option;
      (** Upper bound on {e each} of the launch's [.y] and [.z] grid dimensions: the row-block count
          ([grid.(1)]) and the folded batch-extent product ([grid.(2)], the dimension [Grid] slots
          [>= 2] fold onto — gh-ocannl-643, [Low_level]'s hardware-axis section comment). CUDA caps
          both at 65535. HIP takes the smaller queried component (both 65536 on gfx1151 Linux). What
          a caller does about an excess differs per dimension, and that distinction lives in the
          typed cause instead ([Schedule_outcome.Grid_y_extent] vs. [Grid_z_extent]). Metal's is in
          {!Device_description.metal_grid_limits}, the same as on [.x]. [None] when the backend
          imposes no such limit (the C backends). Both dimensions are checked pre-driver by
          [Schedule.check_hardware_limits_classified]; the autotune batch-grid twins also consult
          the [.z] reading at seeding so an over-cap candidate is never proposed. *)
  mma : mma_capability option;
      (** Tile-MMA units ([simdgroup_matrix] / tensor cores); [None] when the backend has none wired
          — [Tile_mma] statements then render their scalar fallback. *)
  simd_vector : Vector_file.t;
      (** The vector register file of the C backends' explicit vector-extension renderings
          ([Vectorized] loops, the register-tiled [Tile_mma] micro-kernel): its width in bytes and
          its register count, one value so that neither can be stated without the other
          (gh-ocannl-1399). {!Vector_file.none} when the backend does no such rendering (GPU
          backends bind hardware axes instead). Carried here so schedule construction (autotune's
          seeding pre-filter, gh-ocannl-479) can statically rule out candidates the renderer must
          decline, e.g. a micro-kernel column extent below one vector's lane count.

          The count is 32 on AArch64 and on AVX-512 targets (at every width, since AVX-512VL gives
          the narrower forms the same 32), 16 on other x86 targets (SSE, AVX2) -- the target the
          kernels are compiled for, probed under their flags. It is not a function of the width: a
          16-byte file is 32 registers on NEON and 16 on SSE, and {!Register_tile.rn_cap} fits the
          register tile's columns to the count (gh-ocannl-1285), so the seeding and the renderer
          must read the same file. *)
  peak_flops : float option;
      (** Advisory peak arithmetic throughput in FLOP/s (single-precision, FMA counted as two), the
          hardware envelope of the analytic cost model (gh-ocannl-491): rough documented constants
          or cheap device queries — the model ranks candidate schedules, it does not predict
          runtimes. Never gates compilation and never overrides a measured timing; [None] when the
          backend offers no estimate. Known single-precision bias (gh-ocannl-575): a pure-fp16
          kernel on a {!native_fp16_arithmetic} target has twice this ceiling, so its roofline flops
          leg over-estimates — harmless for ranking because a site's candidates all share one
          policy-resolved compute precision (footprint widths, by contrast, are exact: they come off
          each node's own storage precision). *)
  peak_memory_bandwidth : float option;
      (** Advisory peak main-memory bandwidth in bytes/s, the other leg of the roofline envelope
          (gh-ocannl-491). Same contract as [peak_flops] — advisory, rough, never load-bearing for
          correctness; [None] when the backend offers no estimate — with one bias requirement
          (gh-ocannl-578): the value must be a {e class ceiling}, at least what any machine of the
          backend's class can sustain. Streaming kernels with exact byte counts are routine now (the
          calibration pass, packed initializations), and each one achieving more than the advisory
          trips the gh-514 agreement warning — while under [autotune_bound_pruning] an understated
          leg over-prunes. Overstatement only loosens an advisory bound; calibrated [model_peak_*]
          overrides beat these wherever fidelity matters. *)
  untimed : sealed_untimed;
  reporting : sealed_reporting;
  native_fp16_arithmetic : bool;
      (** Whether 16-bit float arithmetic executes natively at twice f32's lane count
          (gh-ocannl-516: ARMv8.2-FP16, AVX512-FP16). [false] covers both "no [_Float16] on this
          target" and the middle case that matters for ranking: the type exists and computes
          correctly, but the compiler implements it by promoting to float, so the lane count does
          {e not} double and candidates must not be seeded as if it did. Whether the type exists at
          all is a separate, purely textual question the emitted C answers for itself
          ([HAS_NATIVE_FLOAT16]); this field is about throughput.

          Always [false] on the GPU backends, whose 16-bit story is their native types and
          tensor-core shapes rather than a CPU vector width. *)
  simdgroup_width : int option;
      (** The SIMD-group (warp) width the backend's warp-shuffle renderings assume -- its [C_syntax]
          configuration's [warp_size]: 32 on Metal, CUDA and HIP (whose shuffles pass an explicit
          width of 32, wave64 CDNA parts included). [None] where kernels render no shuffles (the C
          backends). The default GPU schedule retypes a cooperative lane reduction only at a
          multiple of this width, at most [lane_all_reduce_simdgroups] of them (gh-ocannl-1124,
          gh-ocannl-1168). Not the hardware wavefront: the memory-transaction count
          ({!untimed_limits.transaction_rate}) groups lanes by {!untimed_limits.device_wavefronts}
          where every queried device agrees on one positive width, by this width otherwise
          (disagreement, a missing device width, or none queried; gh-ocannl-2567, gh-ocannl-2864,
          [Autotune.pricing_wavefront]), and counts nothing where this is [None]. *)
  lane_scalar_recompute_cheap : bool;
      (** Device economics (gh-ocannl-1124): whether scalar work every lane of a lane geometry
          recomputes redundantly -- the per-pair preamble a lane nest repeats in each of its lanes
          (the fused attention backward's [p], [dp], [ds]) -- is cheap relative to a thread's serial
          walk over the channel loop that the plain plan pays it once for. Measured: true on Metal
          (M4 Max) and CUDA (RTX, rog-nv), whose dK and dQ nests on lanes cut the D1 training step
          by 2-9%; false on HIP (gfx1151), where the same lanes cost 7-20% against the plain dK
          plan. [false] -- today's behaviour, the plain plan -- wherever unmeasured, and on the C
          backends, which run no lane geometry. Read by the default GPU schedule's
          [gpu_lane_preamble_reduction = auto] and its [gpu_serial_lanes = auto] (gh-ocannl-1167):
          where false, the stage-1 lanes of gh-ocannl-1003 are still taken in a kernel that admits
          them (the forward value pass won on gfx1151), but are no reason to cut a kernel (the fused
          backward's dV cut from dK for them lost to the merged plain kernel). *)
  lane_all_reduce_simdgroups : int;
      (** Device economics (gh-ocannl-1168): the most simdgroups a cooperative lane all-reduce is
          worth spanning. At one simdgroup the all-reduce is a register butterfly; across [k > 1] it
          stages each simdgroup's partial in workgroup-shared memory between two barriers per
          (query, key) pair, which may eat the lanes' win -- so a head wider than [simdgroup_width]
          (GPT-2's 64) gets lanes only where that was measured to pay. [1] (one simdgroup, the
          gh-ocannl-1124 rule) wherever unmeasured, and on the C backends, which run no lane
          geometry. Measured: 4 on Metal (M4 Max; the D1 training step at head width 64 0.97x /
          0.92x / 0.82x at seq 128 / 512 / 1024, at width 128 0.69x at seq 512, against the plain
          plan: benchmarks/gh1133_cells.sh [d1ar4] vs [d1ar1]); 4 on CUDA (RTX, rog-nv; at head
          width 64 0.84x / 0.52x / 0.41x at seq 128 / 512 / 1024, at width 128 0.37x at seq 512, the
          same A/B, gh-ocannl-1256). Read by the default GPU schedule's
          [gpu_lane_all_reduce_simdgroups = auto]. *)
  online_softmax_auto_block : int;
      (** Automatic key-block size for [online_softmax_block=auto] (gh-ocannl-1171); 0 selects the
          two-pass rewrite. Metal and CPU keep 16 from the gh-ocannl-1003 block sweep
          ([benchmarks/report-gh1003-block-fold.md]). CUDA's tuned f32 transformer measured 4.49 ms
          at 16 versus 2.44 ms at 0 with tf32 retained (gh-ocannl-1194); CUDA and unmeasured devices
          conservatively select 0. HIP gfx1151 unified measured 7.22 ms at 16 versus 4.72 ms at 0;
          other HIP and unmeasured targets conservatively select 0. Explicit numeric sizes bypass
          this policy. Consumed before lowering analyses, so the resolved choice is in the code
          digest. *)
  worker_pool_tag : string option;
      (** Compact signature of the worker pool timings execute on ([w8P], [w24], ...), filled by the
          CPU backends from the pool-uniformity policy (gh-ocannl-530). Enters the autotune
          disk-cache key the way the numerics tag does: schedules crowned on one pool do not
          transfer to another, so a policy flip or a different external pinning must re-tune rather
          than replay. [None] (GPU backends) leaves the cache key unchanged. *)
  codegen_tag : string option;
      (** Compact signature of this backend's {e codegen} configuration: the settings the backend
          consults when rendering and compiling a kernel, which are therefore invisible to the
          canonical digest of the lowered code (gh-ocannl-572). Same contract as
          {!field-worker_pool_tag} — it enters the autotune disk-cache key, so a knob flip re-tunes
          instead of replaying a winner crowned in another codegen regime, which is the hazard
          gh-ocannl-568 measured at 5.9x. Fill it from resolved values, not raw settings: what
          ["auto"] resolves to is a per-machine fact, and crowns do not transfer across machines
          either. [None] where the backend has no such knobs. *)
}
[@@deriving sexp_of]

(* The components are how the code reads the record, not what it says: printed, their fields stand
   where they stood when the record was flat, which [bin/device_props] and the goldens show. *)
let sexp_of_hardware_limits limits =
  match sexp_of_hardware_limits limits with
  | Sexp.Atom _ as atom -> atom
  | Sexp.List fields ->
      Sexp.List
        (List.concat_map fields ~f:(function
          | Sexp.List [ Sexp.Atom ("untimed" | "reporting"); Sexp.List component ] -> component
          | field -> [ field ]))

type mma_arm = {
  arm_name : string;
      (** The arm's own marker, as its rendering comment carries it (e.g. [wmma-tf32], [mma-bf16]):
          which arm, not only what it accumulates at. *)
  arm_accumulator : Ops.prec;  (** The precision the arm's accumulator resides at. *)
  arm_floor : int option;
      (** The device-architecture floor the arm itself checks before emitting, in the backend's own
          numbering (CUDA compute capability). [None] where the backend gates tensor units at the
          device level only ({!hardware_limits.mma}). *)
}
(** The tensor-unit arm a backend's mma emission resolves one storage-precision triple to, in one
    emission scope, under the current numerics policy (gh-ocannl-1153). What [accum_prec] cannot
    say: an arm the policy chooses whose operands are consumed in a format no storage precision
    names — CUDA's tf32 arm reads f32 storage as tf32, and accumulates at exactly the f32 that
    [accum_prec] already reports for f32 with the policy off. *)

type mma_operand_place = [ `Device | `Shared | `Thread ] * [ `Plain | `Swizzled_b128 ]
(** Where a tile-MMA input operand lives and how it is laid out, as the emission hooks see it: the
    address space the renderer classifies the node into (workgroup-shared, device-resident, or a
    per-thread array) and its physical layout ([`Swizzled_b128] for a [Low_level.Swizzle_b128]
    staged tile). What {!codegen_capabilities.mma_operand_loads} decides the load path by. *)

(** How an mma arm's emission brings an operand's fragments into registers. *)
type mma_operand_load =
  | Ldmatrix of { lane_bytes : int }
      (** A warp-cooperative matrix load ([ldmatrix] on CUDA) delivering [lane_bytes] to each lane
          per instruction. *)
  | Fragment_load
      (** A whole fragment loaded by one cooperative call (CUDA's wmma and rocWMMA's
          [load_matrix_sync], Metal's [simdgroup_load]). *)
  | Gather of { elt_bytes : int }  (** Per-lane gathers, one load per [elt_bytes]-wide element. *)
[@@deriving sexp_of]

(* Both operands gathered element by element, each at its own storage width: what a backend without
   mma arms answers {!codegen_capabilities.mma_operand_loads} with. *)
let gathered_operands ~a_prec ~b_prec =
  let gather prec = Gather { elt_bytes = Ops.prec_in_bytes prec } in
  (gather a_prec, gather b_prec)

type mma_fragments = {
  mf_tile : int * int * int;
      (** The intrinsic tile [(tm, tn, tk)] the arm emits: an [a] fragment is [tm x tk], a [b]
          fragment [tk x tn]. *)
  mf_reloads : bool;
      (** [true]: both fragments are loaded inside the [m/tm x n/tn x k/tk] tile loops, so each is
          reloaded for every tile of the other operand's free axis (CUDA's inline-PTX arms);
          [false]: each fragment loads once per reduction step and is reused across that axis
          (CUDA's wmma arms). *)
}
(** An mma arm's fragment structure, as its emission loops load operands (gh-ocannl-1254). *)

type legality_facts = {
  binds_grid : bool;
      (** Whether the backend binds [Grid] loops to hardware indices
          ([Option.is_some (C_syntax_config.hardware_index ~kind:`Grid ~slot:0)]). *)
  binds_workgroup : bool;
      (** Whether the backend binds [Workgroup] / [Workgroup_reduce] loops to hardware indices
          ([Option.is_some (C_syntax_config.hardware_index ~kind:`Workgroup ~slot:0)]). *)
  fork_join_default : bool;
      (** Default [Low_level.parallel_violation ~fork_join] mode ([not binds_grid]): true on
          host-pool CPU backends when no workgroup-shared staging is present. *)
  warp_size : int;
      (** Hardware warp/simdgroup shuffle width ([0] on CPU; [32] on CUDA, Metal, and HIP —
          [builtins_hip.ml] passes an explicit width of [32] to [__shfl_xor] even on wave64
          devices). *)
  has_workgroup_staging : bool;
      (** Whether the backend provides hardware workgroup-shared declarations and barriers
          ([Option.is_some shared_decl_prefix && Option.is_some barrier_syntax]). *)
  accum_prec : Ops.prec -> Ops.prec;
      (** Resolved accumulator residency for a storage precision, from [C_syntax_config.accum_prec],
          read dynamically under the current numerics policy. *)
}
(** Stable per-backend legality facts derived once from {!Ir.C_syntax.C_syntax_config}
    (gh-ocannl-1463 §3), separated from per-program resolved bindings. *)

type codegen_capabilities = {
  supports_f64 : bool;
      (** Whether the backend dialect can represent f64 tensor storage. This is explicit rather than
          an exception probe against [typ_of_prec]. *)
  compute_prec : Ops.prec -> Ops.prec;
      (** The resolved compute precision for a storage precision, from the same
          [C_syntax_config.compute_prec] function code generation uses. *)
  accum_prec : Ops.prec -> Ops.prec;
      (** The resolved accumulator precision for a storage precision, from the same
          [C_syntax_config.accum_prec] function code generation uses. *)
  asynchronous_staging_copy : bool;
      (** Whether eligible pipelined staging copies use a dialect-specific asynchronous copy arm. A
          portable synchronous depth-2 pipeline is not this capability. *)
  compiler_contraction_off : unit -> bool;
      (** Whether the backend's kernel compile pins contraction off, from the same
          [C_syntax_config.compiler_contraction_off] code generation reads (gh-ocannl-1457): then a
          [Tile_mma] fallback, and the register tile, keep the serial loop's two roundings. Read per
          call, since the settings behind it are mutable within a process. *)
  mma_arm :
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    d_prec:Ops.prec ->
    scope:mma_emission_scope ->
    mma_arm option;
      (** The arm the backend's [mma_syntax] (for {!Mma_per_statement}) or [mma_fragment_syntax]
          (for {!Mma_fragment_scope}) selects for these storage precisions, derived from the same
          combination table those hooks consult; [None] where the table has no arm for them. Only
          the precision- and policy-level choice: extents, strides, address spaces, layouts and the
          device can still make a call decline. *)
  mma_operand_loads :
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    d_prec:Ops.prec ->
    scope:mma_emission_scope ->
    ta:bool ->
    tb:bool ->
    a:mma_operand_place ->
    b:mma_operand_place ->
    mma_operand_load * mma_operand_load;
      (** How the backend's mma arm for these storage precisions, in this emission scope, loads the
          [a] and the [b] operand, given each operand's place and whether it is stored transposed
          (gh-ocannl-1254). The very rule the emission and its rendering census apply (CUDA:
          [Cuda_mma.operand_loads] over [Cuda_mma.arm_ldmatrix_operands]), so a cost model reading
          it reads the decision the kernel makes. Like {!field-mma_arm}, only the arm- and
          operand-level choice: a call the hook declines on extents or the device renders the scalar
          fallback whatever this says. Meaningful only for precisions that resolve to an arm: a
          backend without mma arms answers {!gathered_operands}, one whose arms load every operand
          the same way may answer that for any precisions, arm or not. *)
  mma_accepts :
    d_prec:Ops.prec ->
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    ta:bool ->
    tb:bool ->
    m:int ->
    n:int ->
    k:int ->
    fragment_target:(int * mma_operand_place) option ->
    d:int * mma_operand_place ->
    a:int * mma_operand_place ->
    b:int * mma_operand_place ->
    bool;
      (** Whether the backend's mma hook accepts a statement with these storage precisions,
          orientations, extents and, per operand, leading dimension and place — asked of the hook
          itself (a C backend's [C_syntax_config.mma_syntax], which decides acceptance without the
          operand addresses), so it holds every condition the emission checks: layouts, spaces,
          strides, extents, the device's floor (gh-ocannl-1254). With [fragment_target] — the
          backing target of a persistent accumulator, its leading dimension and place — the question
          is the fragment-scope rendering, in the renderer's order: the enclosing
          [mma_fragment_syntax] hook accepting that target and the operands, then the update-only
          statement ([d]'s own leading dimension) against the fragment array. [false] on a backend
          without the hook. *)
  mma_operand_fragments :
    a_prec:Ops.prec ->
    b_prec:Ops.prec ->
    d_prec:Ops.prec ->
    scope:mma_emission_scope ->
    mma_fragments option;
      (** How the backend's mma arm for these storage precisions, in this emission scope, brings its
          operands into registers: its intrinsic tile and whether it reloads each operand fragment
          for every tile of the other's free axis (gh-ocannl-1254). The arm's own description, read
          by the cost model's operand-load count, which has no count where this is [None]: no arm,
          or a backend that does not describe its emission (the default). *)
  mma_kernel_workgroup_bytes :
    workgroup_threads:int -> triples:(Ops.prec * Ops.prec * Ops.prec) list -> int;
      (** Static workgroup-shared bytes a kernel declares beyond the staged tiles for its tile-MMA
          emission scopes, given the launch's workgroup thread count and the scopes' [(d, a, b)]
          storage triples: the backend's [C_syntax_config.mma_kernel_workgroup_bytes], which it
          derives from the same predicate as the kernel-scope declaration
          ([C_syntax_config.mma_kernel_prologue]). A per-KERNEL term, not a per-scope one, scaling
          with the number of hardware simdgroups in the workgroup: non-zero only for Metal's
          converted destination boundary, whose per-simdgroup 64-float staging scratch is declared
          once per kernel however many scopes reuse it (gh-ocannl-1205, gh-ocannl-1255,
          gh-ocannl-2372). [Schedule.check_hardware_limits_classified] adds it once to the staged
          tiles. *)
  workgroup_allocation_alignment : int;
      (** The granule the device's allocator rounds each workgroup-shared array up to, in bytes: the
          backend's [C_syntax_config.workgroup_allocation_alignment]. Metal rounds every
          [threadgroup] array to 4 bytes (measured on an M4 Max: two odd-length [half] tiles whose
          exact bytes total the limit are refused, the driver requesting 4 bytes more,
          gh-ocannl-1226), so [Schedule.workgroup_memory_bytes] rounds each allocation it counts up
          to this before laying out the arrays (gh-ocannl-1330); [1] where array sizes stay exact.
      *)
  workgroup_start_alignment : int;
      (** Upper bound on the start alignment of a workgroup-shared array, in bytes. HIP's LLVM
          AMDGPU compiler can align an array to 16 bytes (gh-ocannl-2465). This can add padding
          between arrays. The size of the last array is charged at {!workgroup_allocation_alignment}
          alone. [1] adds no padding between allocations. *)
  workgroup_reporting_granule : int;
      (** The granule, in bytes, the driver rounds a compiled kernel's reported static
          workgroup-shared total ({!Compiled_kernels.record.static_workgroup_bytes}) up to
          (gh-ocannl-2426): the backend's [C_syntax_config.workgroup_reporting_granule]. Metal's
          [staticThreadgroupMemoryLength] rounds the kernel's 4 B-rounded total up to 16 B, while
          CUDA's [CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] and HIP's
          [HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES] report to 1 B. Distinct from
          {!workgroup_allocation_alignment} and {!workgroup_start_alignment}, which the schedule
          gate uses to charge the arrays. *)
  lane_all_reduce_workgroup_bytes : extent:int -> prec:Ops.prec -> int;
      (** Static workgroup-shared bytes one lane all-reduce site declares for its per-simdgroup
          partials (gh-ocannl-1168): a reduction of [extent] lanes into a scope local residing at
          [prec], rendered across more than one simdgroup. The renderer
          ([C_syntax.try_lane_all_reduce]) decides by this same field, so the two cannot drift; 0
          where the site renders within one simdgroup, serially, or on a backend without shuffles,
          barriers or shared declarations. Only the backend-level half: whether a site may stage
          partials at all is [Low_level.lane_all_reduce_sites]' structural predicate, which
          [Schedule.workgroup_memory_bytes] reads beside it. *)
  warp_reduce_workgroup_bytes : extent:int -> prec:Ops.prec -> int;
      (** Static workgroup-shared bytes one warp-shuffle reduction into a cell declares for its
          per-warp partials (gh-ocannl-1452): a [Workgroup_reduce] accumulation of [extent] lanes
          whose shuffles stage at the accumulator residency [prec], rendered across more than one
          warp ([C_syntax.try_warp_reduce]'s [wred_partials_] array, one slot per warp). The
          renderer checks its declaration against this same field, so the two cannot drift; 0 where
          the reduction fits one warp, or where the multi-warp form cannot render (no shuffles,
          barriers or shared declarations, an extent not a power-of-two count of at most warp-size
          whole warps, a narrow residency) — the renderer refuses those loudly, so no kernel
          declares them. Only the backend-level half: which statements are such reductions is
          [Low_level.warp_reduce_cell_sites]' structural predicate, which
          [Schedule.workgroup_memory_bytes] reads beside it. *)
  select_blend : Ops.prec -> [ `Blend_truth | `Blend_over_locals ] option;
      (** Whether and how the backend's [C_syntax_config.select_blend_syntax] blends a value select
          at this compute precision (gh-ocannl-2386), derived from that hook rather than restated
          per backend: [Some `Blend_truth] for a truth-separated blend (cc),
          [Some `Blend_over_locals] for a blend binding arms to locals before the dialect's ternary
          (CUDA, HIP), and [None] where the dialect short-circuits. Read per call, so it reflects
          any {!Device_description.with_select_blend} override in effect on the calling domain. *)
  legality_facts : legality_facts option;
      (** Stable schedule-legality facts derived from the backend's {!Ir.C_syntax.C_syntax_config}
          (gh-ocannl-1463). [None] on {!Device_description.no_codegen_capabilities} (missing-toolkit
          placeholders and mocks without a dialect), so callers without a real dialect retain
          backend-free behaviour. *)
}
(** Stable code-generation facts callers need before compiling. Actual rendering decisions stay on
    the compiled routine's censuses. *)

(** Where a routine's [Grid] loops execute. Exactly one of the two by construction: a caller phrased
    [if binds_hardware_grid ... else ...] cannot take the CPU branch for a backend that is neither
    (gh-ocannl-706). *)
type grid_execution =
  | Hardware_grid
      (** [Grid] loops bind the device's hardware indices (workgroups and threads): the GPU default
          presets and sketch family, zero segments as their own kernels, and code binding no
          hardware dimension running the whole routine on one thread (gh-ocannl-532). *)
  | Host_pool
      (** [Grid] loops render as fork-join dispatches over the host CPU worker pool: the CPU default
          preset, zero segments as [memset], the register-tiled matmul rendering. *)
[@@deriving equal, sexp_of]

(** The queued timing objective's policy ([Autotune]'s queued batches, and the cache key's [timing]
    component). *)
type queued_timing =
  | Queued_legacy
      (** Batches capped at the historical depth 200; the key spells the objective bare ([queued]).
      *)
  | Queued_deep
      (** Batches capped at depth 2048, so a sub-microsecond device kernel still amortizes the host
          round trip; the policy is versioned, and the key spells its generation ([queued-v<N>],
          [Schedule_cache.queued_objective_version]). *)
[@@deriving equal, sexp_of]

type select_blend_policy = No_blend | Blend_load_free | Blend_serial_loop | Blend_speculable
[@@deriving equal, sexp_of]

type backend_facts = {
  grid_execution : grid_execution;
  workgroup_shared_placement : bool;
      (** A node can be placed in hardware workgroup-shared memory (the shared epilogue placement of
          [Schedule]'s [Fuse_epilogue]): the premise of [Schedule.may_keep_off_device]. CPU backends
          keep this [false] (their serial barrier-fission lowering of [workgroup_shared] is for
          emulation/parity, not production shared placement). *)
  seeds_untuned_default : bool;
      (** The untuned compile seeds contraction sketches ([Autotune.seeded_default],
          gh-ocannl-1183). Also scopes the seeded plan's numerics gate in
          [Schedule_cache.codegen_tag] (gh-ocannl-1405) and gates ordered row-owned embedding
          scatter packets in [Schedule.scatter_packets_enabled] (gh-ocannl-2443, gh-ocannl-2494). *)
  sinks_untuned_reductions : bool;
      (** The untuned compile can interchange plain-cell reductions before GPU mapping
          ([Autotune.reduction_sink], gh-ocannl-1348 and gh-ocannl-2507). *)
  splits_untuned_reductions : bool;
      (** The untuned compile splits long, narrow reductions before fissioning
          ([Autotune.seeded_split_sites], gh-ocannl-1325, gh-ocannl-1412, gh-ocannl-2506). *)
  queued_timing : queued_timing;
  retries_contended_window : bool;
      (** A queued timing window refused as contended is retried once: the device scheduler's
          transient bursts (Metal). *)
  host_load_attributable : bool;
      (** A dispersed timing window is attributed through the host-load signal rather than refused
          outright (gh-ocannl-1558): the device's co-tenants are host processes, which host CPU
          accounting sees. *)
  node_ident_prefix : string;
      (** The dialect's tensor-node identifier prefix ([C_syntax_config.node_ident_prefix],
          gh-ocannl-1338): ["t_"] where the vendor headers declare global names outside the reserved
          namespace. *)
  source_extension : string;
      (** The extension, dot included, of the routine source a backend writes as its [build_files/]
          artifact: what each backend's artifact writer appends, and what
          [test/config/config_reads.ml]'s [code_extension] -- linked by tests that link no backend
          -- is held equal to by [test/operations/marker_backend_vocabulary]. *)
  select_blend_policy : select_blend_policy;
      (** Which speculable value selects the renderer may blend at supported precisions. cc
          speculates loaded arms too (gh-ocannl-1622). HIP speculates only load-free arms
          (gh-ocannl-2427). CUDA emits short-circuiting selects by default. Metal blends speculable
          selects inside single-threaded serial-loop kernels and keeps parallel kernels
          short-circuiting (gh-ocannl-2400). *)
  renders_lane_bounds_check : bool;
      (** The dialect renders [debug_check_lane_bounds]'s run-time bound check of a packed-uniform
          lane extract's lane operand (gh-ocannl-1867): cc's [OCANNL_CHECKED_LANE], which aborts
          past the block. A GPU kernel has no abort to raise, so the GPU dialects render none, and a
          compile on them under the key says so, once per process, on stderr
          ([Backends.warn_unchecked_lane_bounds], gh-ocannl-1990). *)
  disables_barrier_loop_unroll : bool;
      (** Whether the dialect prefixes multi-iteration guarded barrier-carrying serial loops
          ({!Low_level.contains_barrier} and {!Low_level.contains_if}) with a no-unroll pragma
          ({!C_syntax.C_syntax_config.barrier_loop_nounroll_pragma}, gh-ocannl-2535). On HIP/RDNA3,
          hiprtc otherwise unrolls short outer reduction loops across guarded staging copies and
          [__syncthreads()], exploding live ranges and spilling VGPRs, whereas branchless barrier
          loops fold offsets under unroll with lower VGPR pressure and stay unannotated. [true] on
          HIP; [false] on CUDA, Metal and CPU backends. *)
}
[@@deriving equal, sexp_of]

module Limits_key = struct
  type t = {
    max_bound_pools : int option;
    max_threads_per_workgroup : int option;
    max_workgroup_memory_bytes : int option;
    workgroup_residency : mp_residency_limits list; [@sexp.list]
    max_thread_private_bytes : int option; [@sexp.option]
    max_workgroup_dims : (int * int * int) option;
    max_grid_x : int option; [@sexp.option]
    max_work_items_per_dim : int option; [@sexp.option]
    max_grid_yz : int option;
    mma : mma_capability option;
    simd_vector : Vector_file.t;
    peak_flops : float option;
    peak_memory_bandwidth : float option;
    native_fp16_arithmetic : bool;
    simdgroup_width : int option;
    lane_scalar_recompute_cheap : bool;
    lane_all_reduce_simdgroups : int;
    online_softmax_auto_block : int;
    worker_pool_tag : string option;
    codegen_tag : string option;
  }
  [@@deriving sexp_of]
  (** The [Key]-class projection of {!hardware_limits}: the same fields, in the same order, with the
      same sexp attributes, so its sexp is the full record's with the two components' fields (each
      omitted when unset) absent. *)
end

type device_dump = {
  group : string;  (** The group atom naming the dump, e.g. ["cuda_devices"]. *)
  devices : (string * Sexp.t) list list;
      (** One [(key, value)] assoc per device, in ordinal order. *)
}
[@@deriving sexp_of]
(** A parsed {!Backend_intf.Backend_device_common.static_properties} dump: see
    {!Device_description.parse_static_properties}. *)
