(** {1 Structured schedule candidates}

    Site recognition, composed matmul and convolution pipelines, and the refinement trees consumed
    by {!Autotune_core}. Construction depends on the lowering, hardware limits and current
    configuration; this module does not compile or time candidates. {!sketch_seed_params} combines
    the families into the search's seed list. *)

(** {2 Recognizing sites and describing candidates} *)

(** Which pair of a matmul site the coalesced tuner branch ({!coalesced_seed_params}) merges into
    one loop with {!Ir.Schedule.optop.Coalesce}. One pair per site and layout. *)
type coalesce_layout =
  | Coalesce_columns
      (** gh-ocannl-1165: the innermost interior batch loop into the column role —
          [Coalesce { outer = last m_bi; inner = m_j }], plus the zeroing nest's own last two loops
          alike — so the q/k/v projections' column tile spans several heads. *)
  | Coalesce_contraction
      (** gh-ocannl-1279: the two innermost contraction loops into one k —
          [Coalesce { outer = last m_ko; inner = m_k }] — so the attention out projection
          [d[b,s,j] += w[j,h,e] * x[b,s,h,e]] contracts over one loop of extent [h * e], and its
          k-tile can span several heads. Output coordinates are untouched, so the zeroing nest is
          not coalesced. Its seeds come from a bounded K menu of their own (depths 256 down to 32
          over 16x16, 32x32 and 64x64 scalar blocks and 16- or 32-row staged tensorized ones,
          gh-ocannl-1459, under the usual workgroup-memory, thread, pad and launch judgments), not
          the family's 8/16-deep tiles. *)
[@@deriving sexp]

type sketch_params = {
  sk_gpu : bool;  (** Register blocktiling with shared staging vs. CPU operand packing. *)
  sk_mma : bool;
      (** Tensorized (tile-MMA) pipeline instead of the scalar blocktiling/packing one: on GPU,
          Split → (optional cooperative shared Stage) → Tensorize targeting [simdgroup_matrix] /
          tensor cores; on cc, the whole-triple [Tile_mma] rendered register-tiled (gh-ocannl-469),
          optionally Grid-parallel over row blocks — or, with [sk_bk > 0], the cache-blocked packed
          composition (packing Stages feeding the register-tiled kernel;
          [cpu_mma_pack_sketch_schedule]), itself optionally Grid-parallel ([sk_grid]: hoisted
          packing runs Grid-outermost; in-kernel packing relies on the renderer's per-chunk tile
          privatization). Seeded directly because the greedy menu cannot reach the composition: a
          bare [Tensorize] from the serial baseline (one simdgroup, everything else serial) loses
          round 1 and the beam discards it before Grid retypes could join it. *)
  sk_simd : int;  (** MMA lane width ([hardware_limits.mma_simd_width]); 0 when [not sk_mma]. *)
  sk_warps : int;
      (** Staged GPU matmul mma sketches only (gh-ocannl-3107): how many warps (simdgroups) divide
          the block's [sk_bm] rows, each holding its share of the accumulator and copying its share
          of both staged tiles; a divisor of [sk_bm]. [1] everywhere else: the workgroup is one
          warp. *)
  sk_bm : int;
  sk_bn : int;
  sk_bk : int;
      (** For GPU MMA sketches, [sk_bk = 0] = unstaged (one full-K [Tile_mma] block). For conv GPU
          seeds, [sk_bn]/[sk_bk] are re-purposed as the pad-to multiples of the column/reduction
          extents (gh-ocannl-485; 0 = already an intrinsic-tile multiple). *)
  sk_tm : int;
      (** Register-tile factors; unused on CPU. For conv GPU seeds, [sk_tm] is re-purposed as the
          row pad-to multiple of the unblocked flavor (gh-ocannl-485; 0 = no pad). *)
  sk_tn : int;
  sk_hoist : bool;
      (** CPU packing only: pack compile-time-constant operands out of the routine, into the
          per-device constant pool (gh-ocannl-470). Proposed alongside the in-kernel packing variant
          so the choice stays measured; applied per operand, only to hoistable (known-constant,
          host-init-backed) sources. *)
  sk_grid : bool;
      (** CPU packed composition only ([sk_mma] with [sk_bk > 0]): split [i] into pool-parallel
          [Grid] row blocks instead of Serial ones. Four shapes, keyed by [sk_hoist] and
          [sk_pack_rest]:

          - With [sk_hoist] alone, hoisted-only packing: only hoistable operands are packed (at link
            time, into the constant pool) and the rest are read in place, leaving the kernel body
            all-materialized; the Grid loop stays outermost (one dispatch spanning the whole GEBP
            triple). The typical inference GEMM: activations (in place) x constant weights.
          - With [sk_hoist] and [sk_pack_rest], the mixed grid-outermost shape (gh-ocannl-473):
            hoistable operands still pack at link time, but a non-hoistable operand gets an
            in-kernel packing Stage instead of being read in place — its tile lands inside the Grid
            body and is privatized to per-chunk block-scope storage by the renderer. For the
            inference GEMM this recovers the A~ pack the hoisted-only shape forfeits (a per-chunk
            [bm x bk] tile) while keeping the single outermost dispatch.
          - With [sk_pack_rest] alone, grid-outermost in-kernel packing (gh-ocannl-475): both
            operands pack inside the Grid body and privatize per chunk — each chunk re-packs its own
            B~ panel (redundant copies, but one dispatch instead of one per k-block). Needs the
            tiles under the renderer's per-chunk privatization cap (config
            [cc_grid_private_bytes_cap]). All three grid-outermost shapes also privatize the
            [bm x bn] accumulator fragment their contraction mints inside the Grid body
            ({!matmul_fragment_certain}), which seeding weighs against the same cap
            (gh-ocannl-1793).
          - Without [sk_hoist] or [sk_pack_rest], in-kernel packing: the per-row-block A~ packing
            Stage lands inside the Grid body — its tile is privatized to per-chunk block-scope
            storage by the renderer ([C_syntax.parallel_grid_safe]'s privatization rule) — while the
            B~ panel packs at the k-block loop outside the Grid and is read-only inside (shared
            across the row-block chunks, behind a pointer alias under the blocks extension),
            re-entering the parallel construct once per k-block.

          Proposed alongside the serial flavors so the choice stays measured. *)
  sk_pack_rest : bool;
      (** Grid-outermost packed compositions only (with [sk_grid]): give non-hoistable operands a
          non-hoisted in-kernel packing Stage instead of reading them in place, relying on the
          renderer's per-chunk tile privatization. With [sk_hoist], the mixed shape of gh-ocannl-473
          (hoisted constant panel + per-chunk pack of the rest); without [sk_hoist], the per-chunk
          B~ re-packing shape of gh-ocannl-475 — the Grid loop stays outermost (one dispatch
          spanning the GEBP triple) and every operand packs inside the Grid body. No effect on the
          serial flavors or the hoisted-only Grid flavor, whose stages are already determined. *)
  sk_conv : bool;
      (** Convolution site (gh-ocannl-493): the seed instantiates the implicit-GEMM conv pipeline
          ([cpu_conv_sketch_schedule] / [gpu_conv_sketch_schedule] via [detect_conv]) instead of a
          matmul one. The packing [Stage] serves as im2col and the micro-kernel is the ordinary
          [Tile_mma] ([sk_mma] is set so the census expectations apply). On CPU, [sk_grid]
          pool-parallelizes the outermost batch/spatial loop — on merged segments with the aligned
          whole-segment geometry of the default preset ([conv_aligned_grid]). On GPU backends with
          an mma capability ([sk_gpu] with [sk_simd] the lane width), the staged pipeline: outer
          loops [Grid]-typed, cooperative shared-tile staging, the accumulator fragment resident
          across the kernel window (gh-ocannl-480). *)
  sk_epilogue : bool;
      (** Epilogue fusion (gh-ocannl-486): append [Sched.Fuse_epilogue] on the site's output, so the
          sole-consumer elementwise tail (bias add / activation / residual) folds into the
          store-back and the whole routine is one kernel — the fused competitor to the fissioned
          two-kernel form. The matmul family tree's root level (gh-ocannl-613): the fused flavor is
          refuted with the recognizer's own reason ([Sched.fuse_epilogue_witness]) when the base
          code has no fusable tail, and otherwise enumerates after every unfused leaf; a candidate
          whose scheduled form no longer admits the fusion (e.g. materializing unrolls duplicating
          the store-back) fails its compile and is skipped like any other invalid candidate. On GPU
          the accumulator moves to workgroup-shared memory (the [shared] flag) so the Metal fragment
          intrinsics keep firing after placement makes it routine-local. *)
  sk_batch_grid : bool;
      (** GPU matmul pipelines on batched (rank-3+) sites only (gh-ocannl-643): [Retype] the site's
          batch loops — [m_bo] and the hoisted [m_bi] — to [Grid], so a batched/multi-head GEMM's
          batch and head axes launch as grid blocks (folded onto the hardware [.z] dimension, see
          [Low_level]'s hardware-axis section comment) instead of running as serial loops inside
          each block. The zeroing nest and every companion nest carry the same per-position
          annotation, with interior batch loops hoisted identically, so the cross-nest positional
          thread identity is preserved. Seeded as a {e twin} of each geometry — the serial-batch
          flavor stays measured, because block-count curves are non-monotone (gh-ocannl-569's probe
          peaked near 128 blocks and regressed by 1024): the tuner, not a heuristic, decides whether
          the extra parallelism beats the occupancy it costs. Refuted at the leaf, like every other
          launch dimension, when the batch extents' product exceeds the backend's [.z] limit
          ([Schedule.launch_geometry_excess] over [hardware_limits.max_grid_yz], with
          [max_grid_fold_extent] standing in where the backend advertises none) — the same reading
          [Schedule.check_hardware_limits_classified] enforces pre-driver for schedules that do not
          come from these seeds. *)
  sk_batch_inner : bool;
      (** With [sk_batch_grid], on sites with interior batch loops ([m_bi], the q/k/v projections'
          heads) only (gh-ocannl-728): bind the interior batch loops {e inside} the row blocks —
          grid nest order [m_bo; row blocks; m_bi; column blocks] instead of
          [m_bo; m_bi; row blocks; column blocks]. The interior batch then takes the grid slot next
          to the column blocks, and the row blocks fold with [m_bo] onto [.z]: consecutive blocks in
          launch order sweep the heads of one row block, the order the heads-merged twin of the same
          site launches in (heads on the column grid axis). Move 0 of gh-ocannl-728 measured most of
          that twin's gain at an unchanged tile and block count — i.e. from this launch order. A
          third batch flavor rather than the [sk_batch_grid] twin's order, for the same reason the
          twin is one: the tuner measures, not a heuristic. Always [false] where [sk_batch_grid] is,
          and on sites without interior batch loops, where the two orders are the same schedule. *)
  sk_coalesce : coalesce_layout option;
      (** GPU scalar blocktile pipeline only: [Some layout] when the seed was enumerated on — and
          its schedule is built over — the site with that layout's pair coalesced
          ({!coalesce_prefix}): the interior batch loop into the column role (gh-ocannl-1165), so
          the column tile spans useful columns of several heads, or the contraction pair into one k
          (gh-ocannl-1279), so the k-tile spans several heads. The schedule is that structural
          prefix followed by the ordinary pipeline over the coalesced site; every tile field of the
          record describes the coalesced site ([sk_bk] a tile of the merged k). [None] for the
          family's own seeds. *)
  sk_swizzle : Ir.Low_level.swizzle_kind option;
      (** Staged GPU mma sketches only ([sk_mma] with [sk_bk > 0]): store both cooperative operand
          tiles in this XOR layout (gh-ocannl-481 item 3, D3). Seeded as a {e twin} of each staged
          seed — same tile sizes, both operands marked — and only for format triples the backend
          advertises in {!Ir.Device_description.mma_capability.mma_staged_layouts}, so a twin is
          never proposed where the emission would decline it back to the scalar fallback
          (gh-ocannl-479). The tuner, not a heuristic, decides whether the bank-conflict fix beats
          the plain tile: the same "propose both, measure" pattern as hoisted packing. Unstaged
          seeds have no shared tile to swizzle and are never twinned. *)
  sk_depth : int;
      (** Staged GPU mma/conv sketches: the cooperative stages' software-pipelining depth
          ([Schedule.Stage ~pipeline_depth], gh-ocannl-487); 1 = unpipelined. Depths > 1 are seeded
          as {e twins} of each staged seed — same tile sizes, same pipeline, so a timing difference
          between the two is the prefetch overlap's (against the halved occupancy from the doubled
          shared-memory footprint), and nothing else's — for exactly the depths the backend
          advertises in {!Ir.Device_description.mma_capability.mma_pipeline_depths}, and only for
          staged operands of at least 4-byte storage — the async arms' element floor
          ([C_syntax_config.async_copy]); a narrower twin could only render the portable synchronous
          form, whose occupancy cost phase 1 measured. The rendering is bitwise identical to the
          plain sibling, so the tuner's choice is free of numerics concerns. Unstaged seeds have no
          cooperative copy to pipeline and are never twinned. *)
  sk_pack_prec : Ir.Ops.prec option;
      (** CPU packing compositions only: the compute precision the site's register-tiled
          micro-kernel runs at, resolved by the seeding pre-filter through
          {!Ir.Numerics.cpu_compute_prec} (gh-ocannl-575). The packing [Stage]s mint their tiles at
          this precision ([Stage.tile_prec]) where it differs from an operand's storage precision,
          folding the narrow-storage widening into the packing copy — packed panels become e.g. f32
          scratch, converted once per element at pack time instead of once per read inside the
          micro-kernel. [None] for GPU seeds and for CPU sites whose storage already is the compute
          precision. Recorded in the params (rather than re-derived at build time) because schedule
          construction has no [hardware_limits] and the instantiated schedule must reproduce the
          seed-time decision exactly. *)
  sk_tile : Ir.Register_tile.t option;
      (** CPU tensorized pipelines only: the register-tile geometry the [Tensorize] carries
          (gh-ocannl-619). [None] lets the renderer's ranking model choose
          ({!Ir.Register_tile.default}); the family tree twins each CPU tensorized leaf with the
          {!Ir.Register_tile.alternatives} of its micro-kernel extents (the "register-tile" level),
          so the width the tuner ships is measured rather than modelled. *)
  sk_no_bank_pad : bool;
      (** GPU scalar blocktile pipeline only (gh-ocannl-1842, gh-ocannl-2518): suppress the 16-byte
          shared-tile stride padding ([Stage.pad_stride]) either when the padded tiles would exceed
          the device's [max_workgroup_memory_bytes] while the unpadded tiles fit (e.g. Metal's 32
          KiB on 64x64x64 f32, HIP's 64 KiB on 64x64x128 f32), or on the [" nopad"] sibling leaf
          emitted when bank padding lowers an integer workgroups-per-MP residency tier on a
          saturated launch. Recorded in the params for the same reason as [sk_pack_prec]: schedule
          construction has no [hardware_limits] and must reproduce the seed-time decision. [false]
          on every other pipeline and on standard padded leaves. *)
}
[@@deriving sexp]
(** Parameters of one sketch seed candidate (matmul or convolution). Exposed for tests (the seeding
    pre-filter of gh-ocannl-479 and the mixed grid-outermost shape of gh-ocannl-473 are asserted on
    directly). *)

type matmul_site = {
  m_i : Ir.Indexing.symbol;
  m_j : Ir.Indexing.symbol;
  m_k : Ir.Indexing.symbol;
      (** The innermost contraction loop — the one a pipeline's k-split divides; its extent is
          [m_nk]. *)
  m_ni : int;
  m_nj : int;
  m_nk : int;
  m_ko : (Ir.Indexing.symbol * int) list;
      (** Contraction loops enclosing [m_k], in nest order (gh-ocannl-683): a multi-axis contraction
          — attention's out projection, whose weight carries two input axes — is a k-loop lowering
          has already split, and every pipeline treats these as k-block loops above the one its own
          k-split mints. Empty on single-axis contractions. *)
  m_bo : (Ir.Indexing.symbol * int) list;  (** Batch loops outside the row loop. *)
  m_bi : (Ir.Indexing.symbol * int) list;  (** Batch loops inside the row loop. *)
  m_row_axis : int;
  m_row_stride : int;
      (** [m_a]'s coefficient on [m_i]: greater than [1] on a strided row only a compacting [Stage]
          of [m_a] can tile (gh-ocannl-1148), which the classifier picks where no unit-stride row
          exists or where it is strictly taller than the unit-stride one (gh-ocannl-1397); [1]
          otherwise. *)
  m_d : Ir.Tnode.t;
  m_a : Ir.Tnode.t;
  m_b : Ir.Tnode.t;
  m_a_round : Ir.Ops.prec option;
      (** Precision of a rounded read of a wider source. Such an operand only tiles through an
          in-kernel [Stage], whose load nest performs the rounding. *)
  m_b_round : Ir.Ops.prec option;  (** {!field-m_a_round}, for [m_b]. *)
  m_zeroed : bool;
  m_tb : bool option;
  m_fma : bool;
  m_guarded : bool;
}
(** A recognized matmul accumulation site: separates the innermost contraction from its enclosing
    contraction and batch loops, with extents and operand roles read from the serial lowering.
    Exposed for tests (gh-ocannl-683 asserts on the contraction nest directly). *)

val detect_matmul : Ir.Low_level.t -> matmul_site option
(** Recognize a matmul accumulation nest: a perfectly nested all-serial accumulation whose
    contraction loops are the innermost suffix absent from the accumulator's index map, every other
    loop owning a distinct accumulator axis, with the 2-D tile roles assigned per
    [classify_matmul]'s operand rules and everything else batch; [None] when its access relations
    cannot supply distinct row, column and contraction roles. Reads off the extracted access
    relations like {!detect_conv}, with the same [legality_crosscheck] soak. Exposed for tests. *)

val count_matmul_detections : (unit -> 'a) -> 'a * int
(** Count calls to {!detect_matmul} in this domain during the callback. For tests. *)

val detect_matmul_canonical :
  Ir.Low_level.optimized -> (matmul_site * Ir.Schedule.schedule * Ir.Low_level.optimized) option
(** The matmul site every seeding and schedule-construction entry point uses (gh-ocannl-1183): the
    site, the enabling-interchange prefix every schedule built from it carries, and the code it was
    detected on. The prefix is empty, and the code the argument, for a site {!detect_matmul} finds;
    otherwise it is an adjacent-[Swap] chain, each [Op_legal], sinking the contraction loops of the
    first accumulation-of-a-product statement below its write loops (the backward contractions
    backprop lowers with the contraction loops outermost or interleaved), and the code is the
    interchanged one. [None] when the plain matcher fails and {!detect_conv} succeeds: the conv
    family keeps its segments. Exposed for tests. *)

val reduction_sink :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) -> Ir.Low_level.optimized -> Ir.Schedule.schedule
(** The interchange {!Autotune_core.Make.seeded_default} gives a segment it does not seed
    (gh-ocannl-1348): for each perfectly nested serial accumulation whose reduction loops (those
    absent from the accumulator's index map) enclose a write loop, the adjacent-[Swap] chain of
    {!detect_matmul_canonical}'s contraction sink, taking the reduction loops below the write loops
    in their original relative order, so the default preset maps the write loops and code generation
    keeps the accumulator in a register instead of reading and writing device memory every step.
    Statement by statement, each chain kept only when every [Swap] is [Op_legal] after the chains
    kept before it. A statement qualifies only when every write loop owns an accumulator axis as a
    plain iterator (so the interchange keeps each cell's summation order: values are unchanged
    bitwise) and its storage precision is its own accumulator precision under [accum_prec]. Empty
    where nothing qualifies. Exposed for tests. *)

type conv_axis = {
  cx_o : Ir.Indexing.symbol;  (** Output spatial symbol (a plain iterator of the output). *)
  cx_no : int;
  cx_k : Ir.Indexing.symbol;  (** Kernel-window symbol (read by the kernel, not the output). *)
  cx_nk : int;
  cx_stride : int;
  cx_dilation : int;
  cx_offset : int;  (** Padding offset on the input access ([<= 0] for padded convs). *)
}

module Conv_window : sig
  type t = private
    | Repeats
        (** A detected conv's kernel window repeats: some window loop runs two or more iterations
            (gh-ocannl-2774). Only {!detect_conv} mints it, so [Tensorize]'s accumulator contraction
            on the conv pipelines always has its loop site, never the statement site: the readers
            that rely on that ({!conv_fragment_certain}, {!conv_pad_scratch_certain}, the conv MMA
            emission scope) match on [Repeats]. *)
end

type conv_site = private {
  c_loops : Ir.Indexing.symbol list;
  c_outer : (Ir.Indexing.symbol * int) list;
  c_kernel : Ir.Indexing.symbol list;
  c_axes : conv_axis list;
  c_window : Conv_window.t;
  c_row : Ir.Indexing.symbol;
  c_nrow : int;
  c_oc : Ir.Indexing.symbol;
  c_noc : int;
  c_red : Ir.Indexing.symbol;
  c_nred : int;
  c_d : Ir.Tnode.t;
  c_d_syms : Ir.Indexing.symbol list;
  c_a : Ir.Tnode.t;
  c_b : Ir.Tnode.t;
  c_a_round : Ir.Ops.prec option;  (** {!field-m_a_round}, for the conv input. *)
  c_b_round : Ir.Ops.prec option;  (** {!field-m_a_round}, for the conv kernel. *)
  c_zeroed : bool;
  c_fma : bool;
}
(** A recognized convolution accumulation site (gh-ocannl-493): the implicit-GEMM row, output
    channel and reduction channel, together with outer output and kernel-window loops. [c_axes]
    retains the spatial access coefficients. Private: only {!detect_conv} builds one, so a record
    update cannot change [c_axes] under the [c_window] witness. Exposed for tests. *)

val detect_conv : Ir.Low_level.t -> conv_site option
(** Recognize a convolution accumulation nest: the output written at plain distinct iterators, one
    operand carrying affine components that mix an output symbol with a kernel-window symbol (the
    projections carry the strides, dilations, and padding offsets), the other operand reading the
    kernel window, exactly one out-channel and one reduction-channel symbol, with the out-channel at
    the output's last axis and a conv axis at its second-to-last (the implicit-GEMM row). Reads off
    the extracted access relations ([Ir.Low_level.affine_accesses] — the gh-494 artifact the
    op-legality oracle also consumes); under config [legality_crosscheck] the retained procedural
    matcher runs alongside and any divergence raises. Exposed for tests.

    {b Boundary} (gh-ocannl-912): rank-generic — any number of batch axes and of spatial axes (1-D,
    2-D, 3-D) beyond the row become outer loops — but it refuses every SINGLETON axis, because
    lowering drops extent-1 loops and indexes the axis at a literal [Fixed_idx]: a batch of one or
    an output spatial extent of one (the output is no longer written at plain iterators), a single
    input channel or a k-by-1 window (the kernel is no longer read at plain iterators; with one
    input channel no reduction-channel loop remains for [Tensorize (row, oc, ic)]). A channel row of
    several axes is refused too (exactly one reduction channel). An all-singleton window (1x1, any
    stride) is a plain GEMM: {!detect_matmul} owns it. Hand-built code can keep the window loops at
    one iteration each; such a nest is refused as well, so every detected site's window repeats
    ({!Conv_window.t}). Refused sites get no matmul or conv sketch seeds (the preset and
    split-reduce candidates are unaffected); [test/operations/conv_detection_boundary] is the
    witness. *)

(** {2 Judging capability and launch geometry}

    These queries let the harness and tests consult the family builders' judgments before
    constructing or compiling a candidate. *)

val matmul_launch_geometry : matmul_site -> sketch_params -> Ir.Schedule.launch_geometry
(** The launch geometry a GPU matmul seed will have, predicted from the parameters alone
    (gh-ocannl-709) — the grid's row-block [.y] extent and folded batch [.z] product, and the
    workgroup's register-split extents — so seeding can consult the same
    {!Ir.Schedule.launch_geometry_excess} the pre-driver gate does and never propose a candidate the
    device would refuse. {!Ir.Schedule.unknown_launch_geometry} for parameters that name no block
    geometry (every CPU pipeline: the C backends render annotated loops serially). Exposed for
    tests, which cross-check the prediction against an applied schedule's
    {!Ir.Low_level.val-launch_dims} — a prediction that drifted from what the builders emit would
    withhold legal candidates. *)

val conv_launch_geometry : conv_site -> sketch_params -> Ir.Schedule.launch_geometry
(** The launch geometry a GPU convolution seed will have (gh-ocannl-739): the site's outer output
    loops followed by the blocked flavor's row-block loop in grid nest order, and the tensorization
    lane as the sole workgroup loop. This lets convolution seeding consult
    {!Ir.Schedule.launch_geometry_excess} before compiling a candidate. The prediction is a lower
    bound on the applied schedule's geometry; tests derive a real conv site through
    {!Ir.Schedule.fission_scheduled} and cross-check every GPU seed against
    {!Ir.Low_level.val-launch_dims}. {!Ir.Schedule.unknown_launch_geometry} for CPU parameters. *)

val mma_format_triples :
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  (Ir.Device_description.mma_input_format
  * Ir.Device_description.mma_input_format
  * Ir.Device_description.mma_input_format)
  list
(** The (operand, operand, accumulator) format triples a site with these storage precisions resolves
    to, in preference order — the key the typed seeds look up in [mma_format_tiles] and
    [mma_staged_layouts]. Single-precision operands read as tf32 first only under
    {!Ir.Numerics.t.tf32_matmuls}. Exposed for tests, which derive the storage precisions of an
    advertised triple from it rather than restating the format table. *)

val tensorized_capability_refutation :
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  string option
(** Why the backend and the configuration withhold the tensorized family from a matmul site with
    these operand and destination storage precisions, before any geometry or site structure is
    consulted — [None] when they do not (gh-ocannl-1115). {!matmul_sketch_tree} refutes its
    tensorized branch with exactly this witness. On GPU: routine logging, an mma lane wider than the
    workgroup, no advertised format tile; on CPU, the register tiling's shape-independent rules: a
    usable vector file, two lanes at the compute precision, uniform vector-capable compute
    precisions, a register file holding a four-row tile ({!Ir.Register_tile.rn_cap}), routine
    logging. Exposed so a test claims a tensorized seed's PRESENCE exactly where the seeder's own
    capability judgment admits it, never gating on the seed list under test. *)

val mma_tile_for_precisions_in_scope :
  Ir.Device_description.mma_capability ->
  scope:Ir.Device_description.mma_emission_scope ->
  a_prec:Ir.Ops.prec ->
  b_prec:Ir.Ops.prec ->
  d_prec:Ir.Ops.prec ->
  (int * int * int) option
(** The advertised intrinsic tile a site with these storage precisions seeds in this emission scope
    under the current policy, [None] where the descriptor withholds it (no advertised format triple,
    or a wide-accumulator lifetime the scope lists exclude). Used by the placement enablement
    analysis for its whole-contraction candidate, and exposed for tests: it is the descriptor's
    verdict as seeding reads it, which [cuda_mma_cutoffs] compares against the arm resolver's floors
    at every cutoff (gh-ocannl-1214). *)

(** {2 Enumerating and refining the candidate families}

    Decisions carry data; labels are for display. The search can refine lazy subtrees, lift geometry
    exclusions and price committed traffic without parsing labels. *)

module Family_decision : sig
  (** {1 What a commitment on the matmul family tree is (gh-ocannl-591)}

      The family tree's levels commit to values of {!t}, not to display strings. A consumer that
      reads a decision back off a path — the certain-traffic floor {!sketch_path_traffic_floor}, the
      lattice lift {!lift_geometry_lattice}, a ranking or profitability pass over the search's
      paths, the tests — matches on the datum. {!to_label} is the rendering, used by logs, decline
      reports and goldens; nothing parses it back, so rewording a label (or renaming a level, which
      {!level} derives from the datum) changes what is printed and nothing else.

      This replaced a [Printf.sprintf] / [Scanf.sscanf] protocol whose failure mode was silent: a
      reworded geometry label made every scan arm fall through, so the traffic floor's increment was
      [0] on every path — a sound bound, so nothing raised, no golden moved, and the family bound
      quietly stopped differentiating the tree. *)

  type geometry = { g_bm : int; g_bn : int; g_bk : int; g_tm : int; g_tn : int; g_warps : int }
  (** A committed tile geometry. Which fields are meaningful is the {!geometry_choice} constructor's
      business: [g_bm]/[g_bk] always; [g_bn] is [0] for {!Cpu_packed}'s unsplit full column extent
      and the mma lane width for {!Gpu_mma}; [g_tm]/[g_tn] are the per-thread tile of
      {!Gpu_blocktile} and [0] elsewhere. [g_bk = 0] in {!Gpu_mma} is the unstaged full-K block.
      [g_warps] is {!sketch_params.sk_warps} in {!Gpu_mma} and [1] elsewhere. *)

  type geometry_choice =
    | Gpu_blocktile of geometry
        (** The GPU scalar blocktile menu: both operand tiles staged in kernel. *)
    | Gpu_mma of geometry
        (** The GPU tensorized menu: [g_bk > 0] stages both operand tiles in kernel, [g_bk = 0] is
            the unstaged full-K block. *)
    | Cpu_blocktile of int  (** The CPU blocktile menu's single block size (bm = bn = bk). *)
    | Cpu_packed of geometry
        (** The CPU packed composition; what it costs depends on the {!Packing_shape} above it. *)
    | Lattice
        (** The staged tile-size lattice beyond the curated menu (gh-ocannl-514 phase 5), excluded
            by default policy and lifted by {!lift_geometry_lattice}; its axes commit as
            {!Lattice_box}. *)

  (** One committed decision. Each constructor belongs to exactly one level ({!level}) and carries
      the whole identity of the commitment: no consumer needs the level name, or the label, to know
      what was decided. *)
  type t =
    | Family of [ `Matmul | `Conv ]
        (** The combined view's root ({!sketch_family_tree}, gh-ocannl-1488): which family the
            site's own shape admits, the other refuted with its witness. The per-family trees
            ({!matmul_sketch_tree}, {!conv_sketch_tree}) carry no such level. *)
    | Fusion of [ `Unfused | `Fused ]
        (** A family's root: the epilogue-fusion flavor (gh-ocannl-613). *)
    | Pipeline of [ `Blocktile | `Tensorized ]  (** Which composed pipeline. *)
    | Batch of [ `Serial | `Grid | `Grid_inner ]
        (** The batch-geometry twin (gh-ocannl-643), GPU only; [`Grid_inner] binds the interior
            batch loops inside the row blocks (gh-ocannl-728, [sk_batch_inner]). *)
    | Packing of [ `In_kernel | `Hoisted ]
        (** The CPU blocktile pipeline's link-time packing twin (gh-ocannl-470). *)
    | Geometry of geometry_choice  (** The tile geometry, per the pipeline's own menu. *)
    | Lattice_box of { lb_axis : [ `Bm | `Bk ]; lb_lo : int; lb_hi : int }
        (** One binary interval refinement of a lattice axis: the value range still open below the
            commitment, [lb_lo = lb_hi] at a singleton. A box prices at [lb_lo], its most favorable
            corner. *)
    | Twin of [ `Plain | `Swizzled | `Depth of int | `No_bank_pad ]
        (** The per-staged-geometry twins: the swizzled staged layout, the pipelined depths, and the
            unpadded bank-stride sibling emitted when +16 B padding drops a saturated residency tier
            (gh-ocannl-2518). *)
    | Tensorized_form of [ `Whole_triple | `Packed ]  (** The CPU tensorized composition. *)
    | Row_block of int
        (** The CPU whole-triple row block; [0] is the unsplit form, [> 0] a pool-rendered Grid
            split. *)
    | Packing_shape of
        [ `Serial | `Hoisted | `Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid ]
        (** Which CPU packed composition: where the panels are packed (in kernel, at link time, per
            Grid chunk) — what makes a packed geometry's traffic additional or merely relocated. *)
    | Register_tile of Ir.Register_tile.t option
        (** The CPU tensorized micro-kernel's C-tile geometry (gh-ocannl-619): [None] is the
            renderer's own ranking-model choice, [Some] a schedule-carried alternative the renderer
            honours exactly. The level appears only where {!Ir.Register_tile.alternatives} offers
            one. *)
    | Conv_leg of [ `Cpu | `Gpu ]
        (** The conv family's route (gh-ocannl-697): the CPU register-tiled implicit-GEMM pipeline
            or the GPU staged one; the leg the backend kind does not take is refuted. *)
    | Conv_shape of [ `Serial | `Grid | `Row_block of int ]
        (** The CPU conv pipeline's flavor: serial, Grid-parallel, or row panels of that many rows
            (gh-ocannl-500). *)
    | Conv_staging of [ `Plain | `Pipelined ]
        (** The GPU conv pipeline's staging: single-copy tiles, or rotating copies whose depth the
            [twin] level below each geometry commits (gh-ocannl-487). *)
    | Conv_rows of int
        (** The GPU conv geometry: the GEMM row in Grid blocks of that many rows, [0] the whole
            (intrinsic-tile padded) extent. *)

  type path = (string * t) list
  (** What {!Ir.Schedule_space.enumerate} and the [~path] of {!Ir.Schedule_space.search} carry at
      this label type: the committed vector, outermost level first. The [string] is the level's
      display name; the decision is the identity. *)

  val equal : t -> t -> bool

  val level : t -> string
  (** The level a decision belongs to — the name {!Ir.Schedule_space.Choice} carries. Derived from
      the datum, so a node's level and its children's identities cannot drift apart. *)

  val to_label : t -> string
  (** The display rendering. Nothing reads it back. *)

  val render_path : path -> string
  (** A path as ["level=label > level=label > …"], for logs and reports. *)
end

(** Typed identities for search-economy exclusions ({!Ir.Schedule_space.child.Excluded}) in the
    sketch-family trees. Drivers and tests select which exclusions to lift or inspect by matching
    this tag rather than parsing witness prose. *)
type exclusion_policy =
  | Pad_waste  (** Relative pad-waste search-economy threshold ({!pad_waste_max}, gh-ocannl-740). *)
  | Cpu_companions
      (** CPU hardware-dimension flavor beside materialized companions on the fork-join model
          (gh-ocannl-1609). *)
  | Geometry_lattice
      (** Staged tile-size lattice beyond the curated GPU MMA menu (gh-ocannl-514 phase 5). *)
  | No_prefetch_iteration
      (** Padded GPU MMA geometry with a single inner K block (no next staging iteration to
          prefetch). *)
  | Async_element_width
      (** Pipelined GPU MMA/conv depth twin below the async arms' 4-byte element floor. *)
  | Packed_footprint
      (** CPU packed geometry exceeding the 256 KiB stack/cache-economy threshold. *)
  | Nothing_to_pack
      (** [Hoisted_grid_pack_rest] when both operands are hoistable (degenerates to [hoisted-grid]).
      *)
  | Hoisted_alternative
      (** [Grid_pack_rest] when a hoistable operand already provides a one-dispatch hoisted shape.
      *)
[@@deriving sexp]

val equal_exclusion_policy : exclusion_policy -> exclusion_policy -> bool

val matmul_sketch_tree_of_canonical :
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  matmul_site * Ir.Schedule.schedule * Ir.Low_level.optimized ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree
(** Build the tree on the lowering returned with the site by {!detect_matmul_canonical}, which may
    have interchanged the original loops. *)

val matmul_sketch_tree :
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree option
(** The lazy matmul sketch family as a refinement tree (gh-ocannl-514 phase 1): decision levels —
    epilogue fusion, pipeline, packing shape, geometry, twins — whose lazily-refined choices depend
    on earlier commitments, and whose {!Ir.Schedule_space.leaves} are exactly the family's
    {!sketch_seed_params}, in enumeration order. [None] when no matmul site is detected. The root
    level is the [Fuse_epilogue] flavor (gh-ocannl-613): [unfused] first, then [fused] — refuted
    with the fusion recognizer's reason ([Schedule.fuse_epilogue_witness]) when the site's output
    feeds no fusable tail — so the twins enumerate after every unfused leaf and each flavor's
    construction-time verdicts are its own (gh-ocannl-577: companion coverage can pass fused where
    it fails unfused). Statically-decidable builder preconditions refute at the pipeline level —
    above the geometry menus and the tile lattice, so a family whose every completion must fail its
    candidate build never expands (gh-ocannl-577). The workgroup-memory refutations charge what the
    gate charges a seed's built kernel ([Schedule.kernel_workgroup_bytes] over the staged tiles, the
    masked accumulator tile, and in the fused tensorized flavor the fusion target [Fuse_epilogue]
    places in workgroup memory; the tile-MMA scratch on staged and unstaged tensorized geometries
    alike, gh-ocannl-1530): [capabilities] (the compiling context's [codegen_capabilities], through
    the autotuner's driver) supplies the backend's allocation rounding and tile-MMA scratch; the
    default, {!Ir.Device_description.no_codegen_capabilities}, charges the exact tile sizes alone —
    a weaker floor, never a wrong one (gh-ocannl-1255). The conv family is its own tree under the
    same root, {!conv_sketch_tree} (gh-ocannl-697). Exposed for tests and as the phase-4 search
    driver's entry into the family space. *)

val conv_sketch_tree :
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree option
(** The lazy convolution family (gh-ocannl-697); [None] when {!detect_conv} recognizes no site. The
    root is the same epilogue-fusion level as {!matmul_sketch_tree}'s, each flavor judged under its
    own preconditions; below it the [conv-leg] (CPU, then GPU, the other refuted), the CPU
    [conv-shape] menu, and the GPU [conv-staging] then [conv-rows] menus with the pipelined
    geometries' depth [twin]s. Every leaf is judged against the launch caps
    ([launch_geometry_refutation]'s witness). [capabilities] as for {!matmul_sketch_tree}. Exposed
    for tests. *)

val sketch_family_tree :
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree option
(** The combined view (gh-ocannl-1488): a [family = matmul | conv] root above the tree of whichever
    family claims the lowering — the matmul family ({!matmul_sketch_tree}) where a matmul site is
    detected (directly or through the enabling interchange), else the convolution family
    ({!conv_sketch_tree}) — unforced below that family's root; [None] when neither does. Each family
    is judged on the site's own shape, so the family choice is a decision with a witness: the other
    child is refuted with {!no_matmul_site_witness} or {!no_conv_site_witness}, or with the
    matmul-precedence witness should both detectors claim the site. {!sketch_seed_params} is its
    leaves, and {!Autotune_core.model_family_search} walks it. *)

val no_matmul_site_witness : string
(** The combined view's refutation of the matmul family on a lowering with no matmul site. *)

val no_conv_site_witness : string
(** The combined view's refutation of the conv family on a lowering with no conv site. *)

val sketch_seed_params :
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  sketch_params list
(** The composed seed list proposed for the given lowering: parameterized instantiations of the
    composed pipelines with dividing tile sizes, pre-filtered against rules that statically imply a
    declined rendering (gh-ocannl-479) — on GPU backends: the (operand, operand, accumulator) format
    tile advertised by [limits.mma.mma_format_tiles], including policy-enabled TF32 and excluding
    combinations the backend supports at one accumulator width but not the other (gh-ocannl-545:
    CUDA's bf16 has no wmma accumulator of its own); on the C backends: operand-precision uniformity
    (f32/f64), the fused accumulation form, micro-kernel column extent at least one vector of lanes
    ([limits.simd_vector]), and transposed-B storage for shapes that read B in place. Builder
    preconditions the schedule builders settle identically for every tile completion — the
    zero-expansion row-axis rule, and the GPU sketches' companion-coverage rule per fusion flavor —
    also pre-filter here, as the family tree's construction-time refutations (gh-ocannl-577): a seed
    list never proposes a candidate that statically must fail its build. This list {e is}
    {!Ir.Schedule_space.leaves} of {!sketch_family_tree} — the matmul family's tree where a matmul
    site is detected, else the convolution family's (gh-ocannl-697) — epilogue twins included, empty
    when neither family detects a site. [capabilities] is the compiling context's
    [Context.codegen_capabilities]: the workgroup-memory refutations charge the staged tiles by it
    as the gate does ([Schedule.kernel_workgroup_bytes]: allocation rounding, tile-MMA scratch,
    gh-ocannl-1255); the default charges exact tile sizes, a weaker floor. Exposed for tests. *)

(** {2 The seeding census (gh-ocannl-1407)}

    Seeding refusals are decided before a candidate exists, so the decline report and
    [schedule_log_declines] (render and compile declines) cannot hold them. The census reads them
    off the judgment the seeds come from; config [autotune_log_seeding] prints it for every lowering
    {!Autotune_core.Make.tune} and {!Autotune_core.Make.model_default} seed, and one line per
    segment of the plan the untuned seeded default chooses.

    The census is the families' seeding. A driver's own filters and lifts after it are not seeding
    gates and are not in it: {!Autotune_core.Make.tune}'s keep-fraction model pre-filter, and
    {!Autotune_core.Make.model_default}'s numerics restriction on CUDA/HIP and its geometry-lattice
    lift (which re-proposes branches the head line counts in [excluded=N]). *)

type family_seeding =
  | Seeding_matmul of {
      site : matmul_site;
      tree : (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree;
    }  (** The matmul family claimed the lowering; its refusals are the tree's refutations. *)
  | Seeding_conv of {
      site : conv_site;
      real_stmts : int;
          (** The lowering's real top-level statements besides the site's own covering zero — the
              count the CPU leg's companion caps judge. The GPU leg judges companion coverage
              instead ([companion_geometry], gh-ocannl-1406). *)
      tree : (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree;
    }  (** No matmul site, a conv site; its refusals are the tree's refutations (gh-ocannl-697). *)
  | Seeding_none  (** Neither family detects a site. *)

val family_seeding :
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  family_seeding * sketch_params list
(** {!sketch_seed_params} with the family tree its seeds are the leaves of: the seed list is the
    second component. *)

type coalesced_verdict = {
  cv_layout : coalesce_layout;
  cv_output_dims : (int * int) option;
      (** Output rows and columns of the prepared site, present exactly when it supplies seeds. *)
  cv_seeds : sketch_params list;
  cv_refusal : string option;  (** Set exactly when the layout proposes no seed. *)
}
(** One layout of the coalesced tuner branch ({!coalesced_seed_params}): its seeds or why it
    proposes none. *)

type seeding_census = {
  sc_stmts : int;  (** Top-level statements, glue excluded. *)
  sc_whole_zeros : int;
      (** Of those, whole-node zero initializers: a [Zero_out] or its expanded covering nest
          ([Low_level.zero_initializer_target]). *)
  sc_conv_nests : (Ir.Tnode.t * bool) list;
      (** Every top-level statement {!detect_conv} recognizes, with whether one of the whole-node
          zero initializers above targets its output — listed whatever family claims the lowering.
      *)
  sc_family : family_seeding;
  sc_seeds : sketch_params list;  (** Exactly {!sketch_seed_params}' list. *)
  sc_coalesced : coalesced_verdict list option;
      (** The coalesced branch's verdicts, when the census was asked for them ([~coalesced:true], as
          {!Autotune_core.Make.tune}'s seeding enumerates that branch beside the families). *)
}
(** What seeding makes of one lowering, refusals included: the evidence a decline report cannot
    hold, since a refused seed never becomes a candidate. *)

val seeding_census :
  ?coalesced:bool ->
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  seeding_census
(** Hermetic: the symbols any probe mints are rewound. *)

val seeding_census_prefix : string
(** ["autotune-seeding:"], the prefix every census line carries. *)

val seeding_census_lines : where:string -> seeding_census -> string list
(** The census rendered for stderr: a head line
    [where="…" stmts=N whole_zeros=N family=matmul|conv|none [site=…] seeds=N [refuted=N
     excluded=N]], then indented detail lines — the claiming tree's refutations grouped by witness
    with the first refuted path, after a conv site's zeroing and real-statement count — then, for a
    census taken with [~coalesced:true], one line per coalesced layout (its refusal, or its seed
    count and the leaves' distinct geometries, gh-ocannl-1459), and the lowering's conv nests.
    Before the coalesced lines, one line per distinct pad reason among the seeds, with its seed
    count: the roles {!seeding_seed_pads} names (gh-ocannl-1736). On the same prefix,
    [autotune_log_seeding] also reports [gate] and [plan] when {!Autotune_core.val-seeded_plan}
    derives a plan or retains the configured preset, and [preset-digest] when
    {!Autotune_core.Make.tune} resolves the configured preset's timing identity (gh-ocannl-2335). *)

(** gh-ocannl-1736: a GEMM role a GPU tensorized seed pads. A row or column pad masks the
    accumulator's fragment transfers; a reduction pad masks nothing ([Tensorize] discharges its
    guard against the zero-fringe staged tiles). *)
type pad_role = Ir.Schedule.pad_role = Pad_row | Pad_column | Pad_reduction

type seed_pad = { pad_role : pad_role; pad_extent : int; pad_block : int }
(** One padded role: the site's extent along it and the block it pads to. *)

val pad_masks_accumulator : pad_role -> bool

val seeding_seed_pads : family_seeding -> sketch_params -> seed_pad list option
(** The roles a seed pads, judged on its family's site by the predicates the seeding charges the
    masked accumulator tile's workgroup memory by; the census's pad lines print them. [None] for a
    seed they do not judge: a CPU or scalar seed, or a coalesced layout's. *)

val coalesce_prefix :
  layout:coalesce_layout -> Ir.Low_level.optimized -> Ir.Schedule.schedule option
(** A coalesced layout's structural prefix, when the detected matmul site has that layout's pair and
    the op accepts it. [Coalesce_columns] (gh-ocannl-1165): [Coalesce (last m_bi, m_j)], preceded,
    when the site's output is zeroed in the routine, by that [Zero_out]'s expansion with its last
    two loops coalesced alike — or, for a covering per-cell zero nest (a GPU fission segment's
    folded zero, gh-ocannl-1175), by that nest's own coalescing. [Coalesce_contraction]
    (gh-ocannl-1279): [Coalesce (last m_ko, m_k)] alone, prepared by [coalesce_reduction_pair], and
    kept only when the prepared code re-detects as the expected site — the merged loop as [m_k] over
    the pair's product, the pair gone from [m_ko], every output role unchanged. [None] when there is
    no such pair, or when the op declines (a per-head operand, a padded inner axis, a weight storing
    the pair apart, any access not reading the pair as adjacent plain iterators) — probed. Mints
    fresh symbols, which the returned ops carry. Exposed for tests. *)

val bank_pad_drops_residency_tier :
  limits:Ir.Device_description.hardware_limits ->
  grid_blocks:int ->
  wg_threads:int ->
  unpadded_bytes:int ->
  padded_bytes:int ->
  min_gain:float ->
  bool
(** Whether +16 B bank padding drops an integer workgroups-per-MP residency tier on a launch whose
    [grid_blocks] exceeds the padded residency across the device's multiprocessors (gh-ocannl-2518).
    On discrete devices dropping the padding must raise residency by a fraction of at least
    [min_gain] relative to the padded tier (gh-ocannl-2576). Exposed for unit tests. *)

val coalesced_seeding :
  ?site:matmul_site ->
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  coalesced_verdict list
(** Per-layout verdicts underlying {!coalesced_seed_params}, in the same order and with the same
    precondition on [site]. *)

val coalesced_seed_params :
  ?site:matmul_site ->
  ?capabilities:Ir.Device_description.codegen_capabilities ->
  is_gpu:bool ->
  is_cpu:bool ->
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  sketch_params list
(** The coalesced tuner branch, which {!Autotune_core.Make.tune} seeds beside
    {!sketch_seed_params}'s candidates, whole-routine and per fission segment: per layout (columns,
    then contraction), the matmul family's GPU leaves enumerated over the code {!coalesce_prefix}
    produces — every refutation judged on the coalesced site — each stamped
    [sk_coalesce = Some layout]. Which leaves follows from what the layout flattens: the columns
    layout flattens the accumulator, which [Tensorize] declines, so it keeps the scalar-blocktile
    leaves and, where the site's elementwise tail flattens alike, their [Fuse_epilogue] twins
    (gh-ocannl-1306); beside a tail it has only the twins, since a tail nest left on its own cannot
    follow the merged chain; the contraction layout flattens only the operands, which every pipeline
    it seeds stages first, so it admits the scalar and the STAGED tensorized leaves and both their
    [Fuse_epilogue] twins (gh-ocannl-1459; its mma menu has no unstaged geometry, whose in-place
    flattened reads [Tensorize] declines). Empty off GPU and where no prefix applies. [site], if
    supplied, must be the match on the argument itself (no interchange prefix). Its winners persist
    as ordinary saved schedules whose leading {!Ir.Schedule.optop.Coalesce} ops name their loops
    structurally. *)

val geometry_lattice_witness : string
(** The exclusion witness marking the tile-size lattice branches beyond the curated geometry menus
    (gh-ocannl-514 phase 5): binary interval refinements over the staged tile sizes — every
    intrinsic-tile multiple of the row block crossed with every staged depth block — whose boxes
    carry corner-judged verdicts (a workgroup-memory floor at the most favorable corner refutes the
    whole box pre-expansion). {!Ir.Schedule_space.leaves} never enumerates an excluded branch, so
    the tuner's seed lists are unchanged by the lattice's existence. *)

val pad_waste_max : unit -> float
(** The pad-waste threshold of the matmul family's geometry menus (gh-ocannl-740), as this process
    resolves config [autotune_pad_waste_max] (at least 1; a malformed or NaN value raises
    [Utils.Invalid_config_value], gh-ocannl-1332). A geometry's pad-waste ratio is its padded work
    over the site's: the product, over the axes it pads to its block sizes, of padded over real
    extent. A geometry whose ratio is at least this many times that of the least-padded geometry its
    own menu proposes is {!Ir.Schedule_space.child.Excluded} with a witness naming both ratios:
    valid, never proposed by default, re-proposed exactly by {!Ir.Schedule_space.lift_excluded}. The
    least-padded geometry is never excluded, and legality refutations take precedence. Judged in the
    GPU blocktile menu, the GPU tensorized curated menu and the CPU packed menu of each packing
    shape, and in the conv family's CPU shape menu and GPU row-geometry menus (gh-ocannl-1393),
    where nothing is excluded at the default threshold: a row block needs two or more blocks, so its
    waste stays under 2x, and the GPU channel pads are site-wide, so they cancel. Exposed so a test
    judges the tree against the threshold the tree was built with. *)

val lift_pad_waste :
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree
(** Lift every {!Pad_waste} exclusion in the family tree (gh-ocannl-740), via
    {!Ir.Schedule_space.lift_where}: laziness preserved, the lifted geometries still subject to
    legality, other policies' exclusions kept. Its {!Ir.Schedule_space.leaves} are what the menus
    may propose with the pad-waste economy off. *)

val lift_cpu_companions :
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree
(** Lift every {!Cpu_companions} exclusion (gh-ocannl-1609) — the flavors whose site binds a
    hardware dimension beside a materialized companion, valid on the C backends' fork-join model and
    excluded as search economy — via {!Ir.Schedule_space.lift_where}: laziness preserved, lifted
    branches still subject to legality, other policies' exclusions kept. Matmul and conv trees
    alike. *)

val lift_geometry_lattice :
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree ->
  (Family_decision.t, exclusion_policy, sketch_params) Ir.Schedule_space.tree
(** Lift every {!Geometry_lattice} exclusion via {!Ir.Schedule_space.lift_where}, preserving the
    laziness of everything else; lifted branches remain subject to legality (the box refutations),
    and other exclusions stay excluded. {!Autotune_core.Make.model_default}'s family search applies
    this under config [model_default_geometry_lattice]. Exposed for tests. *)

val cpu_pack_grid_outermost : sk_grid:bool -> sk_hoist:bool -> sk_pack_rest:bool -> bool
(** Whether the CPU packed composition keeps its row-block loop outermost — above the
    reduction-block loops instead of sunk under them: the hoisted-only Grid shape and the two
    per-chunk packing shapes. The loop order [cpu_mma_pack_sketch_schedule] builds, and what the
    certain-traffic floor reads off a path's packing shape (gh-ocannl-1676). *)

val cpu_pack_fused_partial_witness : matmul_site -> sketch_params -> string option
(** Why [Schedule.Fuse_epilogue] refuses the fused twin of every completion of the CPU packed
    geometry and packing shape [p] carries (gh-ocannl-1612), or [None] where it may admit one. Only
    the shapes that sink the row-block loop under the reduction-block loops are concerned (not
    {!cpu_pack_grid_outermost}): there the micro-kernel writes the accumulator once per reduction
    block, so a repeating reduction-block loop, a k-block [Partition] whose segments share an outer
    contraction loop that runs twice, or a row- or column-block edge split off beside a k
    [Partition] leaves no exactly-once store-back (enclosing loops that index the accumulator, such
    as a batch loop, pass [Fuse_epilogue]'s dependence check, gh-ocannl-1844). [None] off the CPU
    packed matmul sketches. The family tree refutes the fused flavor's geometries with it. Exposed
    for tests, which check it two-sided against the applied fused schedules. *)

val matmul_fragment_certain : Ir.Low_level.optimized -> sketch_params -> bool
(** Whether every application of the matmul tensorized sketch [p] to [opt] has
    [Schedule.contract_tensorized_accumulator] mint the fresh [bm x bn] accumulator fragment, at the
    output's storage precision, that {!sketch_path_traffic_floor} prices (gh-ocannl-1676,
    gh-ocannl-1706). Certain where a reduction-block loop of two or more iterations encloses the
    micro-kernel without indexing the accumulator — an outer contraction loop ([m_ko]) on every
    tensorized form; the k-block loop of a staged GPU geometry; on the CPU packed composition,
    either one only under the grid-outermost loop order ({!cpu_pack_grid_outermost}) — and wherever
    pad masks on the row or column force the contraction (a staged geometry whose row or column
    block does not divide its extent, every operand staged). The same predicates the builders' loop
    order and staging read. [false] off the uncoalesced matmul tensorized sketches. Exposed for
    tests, which check it against the applied schedules. *)

val matmul_pad_scratch_certain : Ir.Low_level.optimized -> sketch_params -> bool
(** Whether every application of the GPU tensorized matmul sketch [p] to [opt] also has
    [Schedule.contract_tensorized_accumulator] mint the padded [pad_scratch] tile (gh-ocannl-1736) —
    a second fresh [bm x bn] node at the output's storage precision, which
    {!sketch_path_traffic_floor} prices beside the fragment (gh-ocannl-1856): a staged geometry
    whose row or column block does not divide its extent, contracted at a loop (a reduction-block
    loop of two or more iterations). The statement site keeps one masked tile, the CPU pipelines a
    local array. [false] off the uncoalesced GPU matmul tensorized sketches. Exposed for tests. *)

val conv_acc_masked : conv_site -> sketch_params -> bool
(** Whether the conv geometry [p] pad-masks its accumulator: a row or column pad on the GPU leg (a
    reduction pad masks nothing), a row panel not dividing the row on the CPU leg — what the
    builders pad (gh-ocannl-1856). Exposed for tests. *)

val conv_fragment_certain : conv_site -> bool
(** Whether every completion of a conv geometry mints the accumulator fragment: always, contracted
    at the window loop every detected site repeats ({!Conv_window.t}; gh-ocannl-1601,
    gh-ocannl-1856). *)

val conv_pad_scratch_certain : conv_site -> gpu:bool -> masked:bool -> bool
(** Whether it also mints the padded scratch tile: a masked window-loop site on the GPU leg
    (gh-ocannl-1736, gh-ocannl-1856). *)

val cpu_pack_grid_chunk_bytes :
  matmul_site ->
  shape:[ `Serial | `Hoisted | `Hoisted_grid | `Hoisted_grid_pack_rest | `Grid_pack_rest | `Grid ] ->
  prec_bytes:int ->
  sketch_params ->
  int
(** The known per-chunk locals of a CPU packed shape's row-block [Grid] body, in bytes, at the
    packing element size [prec_bytes]: its in-kernel packed tiles plus the accumulator fragment its
    contraction mints there, by the loop order or the pad masks — on the plain [grid] shape a
    pad-masked statement-site tile (gh-ocannl-1706). What the seeding pre-filter weighs against
    [cc_grid_private_bytes_cap], and what the renderer's Grid record reports (gh-ocannl-1793,
    gh-ocannl-1856); [0] for a shape without a Grid loop. Exposed for tests. *)

val cpu_conv_panel_chunk_bytes : conv_site -> sketch_params -> int
(** The two staged tiles and any accumulator fragment a direct CPU row-panel Grid privatizes.
    Exposed to compare the pre-filter with the renderer's Grid record. *)

val cpu_mma_grid_updates_bound :
  ?epilogue_cell_updates:int -> matmul_site -> sketch_params -> cap:int -> int
(** Saturating upper bound on the CPU tensorized site's per-Grid-launch update count. A fused
    epilogue adds [epilogue_cell_updates] per output cell and lane iteration. Serial shapes and
    fused shapes with unknown epilogue cost return [cap]. Exposed to compare the seeding predicate
    with the renderer's [Grid_below_min_updates] payload. *)

val sketch_path_traffic_floor :
  limits:Ir.Device_description.hardware_limits ->
  Ir.Low_level.optimized ->
  Family_decision.path ->
  int
(** The certain-traffic increment (bytes) of a family-tree decision path (gh-ocannl-514 phase 5):
    traffic every completion below the path moves beyond the schedule-invariant
    {!Ir.Cost_model.completion_floor}, read off the path's committed staging decisions as {e data}
    ({!Family_decision}, gh-ocannl-591; the decision also says which pipeline minted it, so the
    caller's backend kind is not needed alongside the path) — a committed staged geometry
    contributes its operand tiles' distinct-cell footprints exactly as {!Ir.Cost_model.analyze}
    charges them on every leaf (in-kernel GPU stages read and write; CPU packed panels only under
    in-kernel [serial] packing — a hoisted panel replaces the original operand's reads rather than
    adding traffic), and a lattice box contributes its most favorable (smallest-tiles) corner priced
    at the same per-format intrinsic tile the lattice is built from, so the increment is monotone in
    refinement. On a conv lowering (no matmul site, a {!detect_conv} one — the family that claims
    it, gh-ocannl-1489) a committed row geometry ([conv-shape] on the CPU leg, [conv-rows] on the
    GPU leg) contributes both staged operand tiles, written and read, at the tiles' own precisions
    (the CPU packing precision where it widens; GPU reduction and column extents padded to the
    selected format's intrinsic tile), one copy whatever the pipelined depth; every prefix above the
    row geometry prices [0]. Both families add [Tensorize]'s accumulator fragment, written and read
    at the output's storage width, where every completion below the path contracts the accumulator
    (gh-ocannl-1601): a conv row geometry whose window has a loop of two or more iterations
    ([rows x out-channels]), a staged GPU mma geometry whose reduction runs in two or more blocks
    ([bm x bn]; a lattice box only once its largest [bk] leaves two blocks), and wherever
    {!matmul_fragment_certain} says every completion contracts: an outer contraction loop of two or
    more iterations, the grid-outermost CPU packed shapes' repeated reduction blocks, pad masks on a
    staged row or column, the CPU whole-triple row block under an outer contraction loop
    (gh-ocannl-1676, gh-ocannl-1706). [0] when neither family has a site or nothing is certain.
    Composed with the floor's legs, this is what makes the family bound non-uniform across the tree
    — the schedule-invariant floor differentiates only placements (phase 3), the increments
    differentiate the sketch-geometry subtrees. Detection runs once at partial application; the
    returned closure is cheap per path. Exposed for tests. *)

(** {2 Constructing schedules and inspecting reductions} *)

val sketch_schedule :
  accum_prec:(Ir.Ops.prec -> Ir.Ops.prec) ->
  p:sketch_params ->
  Ir.Low_level.optimized ->
  (Ir.Schedule.schedule, Ir.Schedule.refusal) Result.t
(** Re-detect the site and instantiate the composed pipeline a seed parameterizes. A builder
    precondition that does not hold -- no site of the family's kind is recognized, or the parameters
    do not fit -- returns [Error cause] ([Illegal_schedule] at check ["Autotune.sketch"], or
    [Unsupported] for a companion-coverage or output-rank limitation); any other exception escaping
    the builder is a builder bug and propagates untyped, fatal under [strict_failure_classification]
    (gh-ocannl-1390, gh-ocannl-1463). [accum_prec] is the rendering backend's accumulator resolution
    ([(Context.codegen_capabilities ctx).accum_prec]): the scalar pipelines' [Privatize] mints its
    tile at it ({!Ir.Schedule.privatize}, gh-ocannl-1116). Exposed for tests (the pad-composition
    seeding of gh-ocannl-485 is executed directly). *)

val with_sketch_builder_fault :
  (sketch_params -> (unit, Ir.Schedule.refusal) Result.t) -> (unit -> 'a) -> 'a
(** Test seam (gh-ocannl-1390, gh-ocannl-1463), the sketch-level twin of
    {!Ir.Schedule.with_transform_fault}: [with_sketch_builder_fault fault body] runs [body] with
    [fault] called on the parameters at the start of each {!sketch_schedule}, inside the builder.
    Returning [Error cause] injects a deliberate typed builder refusal; raising injects an untyped
    builder bug. The calling domain's previous fault is restored on return or exception; the default
    returns [Ok ()]. *)

(**/**)

(* Harness-internal helpers consumed by [autotune.ml]; hidden from published docs while included
   through [Sketch_families]' signature. *)

val matmul_mma_scope : matmul_site -> bk:int -> Ir.Device_description.mma_emission_scope
(** The accumulator lifetime of a matmul candidate: enclosing contraction loops and, for [bk > 0],
    the staged reduction blocks determine whether it spans multiple statements. Used by
    {!Autotune_core}'s placement enablement analysis. *)

val coalesce_reduction_pair :
  ?static_indices:Ir.Indexing.static_symbol list ->
  Ir.Low_level.optimized ->
  outer:Ir.Indexing.symbol ->
  inner:Ir.Indexing.symbol ->
  (Ir.Indexing.symbol * Ir.Low_level.optimized) option
(** gh-ocannl-1414: the loops [outer] and [inner] merged by a {!Ir.Schedule.optop.Coalesce}, as the
    merged loop's fresh symbol and the coalesced code, or [None] where the op declines: the pair is
    not a perfect nest of two [Serial] loops, or some access does not read it as two adjacent plain
    iterators over unpadded axes. A split-reduce site it prepares records the pair in [sr_coalesce],
    so the candidate's prelude replays the same op (under the same merged symbol) before the split.
    The one preparation of a reduction pair: the split-reduce sites of a two-loop band
    ([Autotune.split_reduce_sites]) and the contraction layout ([Coalesce_contraction],
    gh-ocannl-1279) both prepare through it. *)

val collect_gets : Ir.Low_level.scalar_t -> (Ir.Tnode.t * Ir.Indexing.Index_vec.t) list
(** Collect ordinary reads through scalar arithmetic, retaining their index maps. Dynamic reads
    contribute the reads of their index expression; local scopes are opaque. Used by the harness's
    reduction-site and placement analyses. *)
