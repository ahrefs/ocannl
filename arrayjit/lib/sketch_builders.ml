(** Private schedule builders and packing predicates behind {!Sketch_families}. *)

open Base
open Sketch_sites
open Sketch_geometry
module Sched = Ir.Schedule
module LL = Ir.Low_level
module Idx = Ir.Indexing

(* The register-blocktiled GPU matmul (schedule_register_matmul.ml): each output dimension split
   twice (block tile -> Grid, register tile -> Workgroup), register loops sunk innermost, operands
   staged through workgroup-shared tiles at the k-block loop, output privatized, register loops
   materially unrolled. The zeroing nest gets the same geometry (barriers need slot-uniform
   workgroup extents), and companion nests the matching per-position split pair
   ([companion_geometry], gh-ocannl-521). *)
let gpu_sketch_schedule ~accum_prec ~(opt : LL.optimized) (site : matmul_site)
    ({
       sk_bm = bm;
       sk_bn = bn;
       sk_bk = bk;
       sk_tm = tm;
       sk_tn = tn;
       sk_epilogue;
       sk_batch_grid;
       sk_no_bank_pad;
       sk_coalesce;
       _;
     } as p) : (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  let layout = batch_layout_of p in
  let split_wg_x = gpu_blocktile_split_wg_x ~bm ~bn ~bk ~tm ~tn in
  (* One geometry description drives the accumulation nest, the expanded zeroing nest and the
     companion nests: per row/column chain position, the block split (Grid) and the register split
     (Workgroup), which is what makes their slots and workgroup extents agree by construction; batch
     positions stay [Serial] (gh-ocannl-528), or become whole-loop [Grid] axes under the
     [sk_batch_grid] twins (gh-ocannl-643), placed by the [batch_layout]. *)
  let split_pair ~blk ~reg ?(wg_split = false) sym =
    let sp, _, inner = Sched.split ~axis:sym ~factor:blk ~outer:LL.Grid ~inner:LL.Serial in
    let sp2, wg, _ = Sched.split ~axis:inner ~factor:reg ~outer:LL.Workgroup ~inner:LL.Serial in
    if wg_split then
      let sp3, _, _ = Sched.split ~axis:wg ~factor:bk ~outer:LL.Workgroup ~inner:LL.Workgroup in
      { rp_block = [ sp ]; rp_inner = inner; rp_rest = [ sp2; sp3 ] }
    else { rp_block = [ sp ]; rp_inner = inner; rp_rest = [ sp2 ] }
  in
  let row_parts ?extent sym =
    let rp = split_pair ~blk:bm ~reg:tm sym in
    match extent with
    | None -> rp
    | Some extent -> { rp with rp_block = pad_to ~axis:sym ~extent bm @ rp.rp_block }
  in
  let annotate_role role sym =
    match role with
    | `Batch -> if sk_batch_grid then [ Sched.Retype { axis = sym; ty = LL.Grid } ] else []
    | (`Row | `Col) as rc ->
        let blk, reg, wg_split =
          match rc with `Row -> (bm, tm, false) | `Col -> (bn, tn, split_wg_x)
        in
        let rp = split_pair ~blk ~reg ~wg_split sym in
        rp.rp_block @ rp.rp_rest
  in
  let roles = Array.of_list (matmul_chain_roles site) in
  let annotate = companion_role_ops ~roles ~annotate_role ~row_parts ~layout in
  let* coverage_opt, skip =
    match matmul_coverage_view ~coalesced:sk_coalesce ~fused:sk_epilogue ~opt site with
    | Ok view -> Ok view
    | Error why -> refuse ("Autotune sketch: no epilogue to fuse: " ^ why)
  in
  let* cops =
    match
      companion_geometry ~site_syms:(matmul_site_chain site) ~skip
        ~expanded_zeros:(if site.m_zeroed then [ site.m_d ] else [])
        ~annotate coverage_opt
    with
    | Ok ops -> Ok ops
    | Error why -> companion_coverage_unsupported ~tensorized:false why
  in
  let* zops =
    zero_geometry ~layout site ~mk_zops:(fun ~zi ~zj ~interior ->
        let rp = row_parts ?extent:(if List.is_empty interior then None else Some site.m_ni) zi in
        rp.rp_block @ hoist_above ~outer:rp.rp_inner interior @ rp.rp_rest @ annotate_role `Col zj)
  in
  let zops = cops @ zops @ site_batch_ops ~layout site in
  let sp_i, _, i_i = Sched.split ~axis:site.m_i ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
  let hoists_before, hoists_after = row_hoists ~layout site ~i_i in
  let sp_i2, i_w, i_t = Sched.split ~axis:i_i ~factor:tm ~outer:LL.Workgroup ~inner:LL.Serial in
  let sp_j, j_o, j_i = Sched.split ~axis:site.m_j ~factor:bn ~outer:LL.Grid ~inner:LL.Serial in
  let sp_j2, j_w, j_t = Sched.split ~axis:j_i ~factor:tn ~outer:LL.Workgroup ~inner:LL.Serial in
  let sp_j_wg, j_wg_syms =
    if split_wg_x then
      let sp_j3, j_w_hi, j_w_lo =
        Sched.split ~axis:j_w ~factor:bk ~outer:LL.Workgroup ~inner:LL.Workgroup
      in
      ([ sp_j3 ], [ j_w_hi; j_w_lo ])
    else ([], [ j_w ])
  in
  let sp_k, k_o, k_i = Sched.split ~axis:site.m_k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
  let kb = k_blocks site [ k_o ] in
  let swaps = sink i_t ((j_o :: j_wg_syms) @ [ j_t ] @ kb @ [ k_i ]) @ sink j_t (kb @ [ k_i ]) in
  (* Pad composition (gh-ocannl-485, gh-ocannl-730): this pipeline stages BOTH operands through
     zero-fringe workgroup tiles at every geometry, so non-multiple extents pad to the block sizes
     instead of refuting — the same argument the tensorized family has used since gh-ocannl-485,
     with the leaf guards discharged by [Privatize]'s mask classification rather than by
     [Tensorize]. Identity pads are omitted, so a dividing site keeps a byte-identical schedule. *)
  let pads =
    if not (pad_composition_ok ~n_staged:(if bk > 0 then 2 else 0) ~n_operands:2) then []
    else
      pad_to ~axis:site.m_i ~extent:site.m_ni bm
      @ pad_to ~axis:site.m_j ~extent:site.m_nj bn
      @ pad_to ~axis:site.m_k ~extent:site.m_nk bk
  in
  let a_pad_stride =
    if sk_no_bank_pad then None else gpu_stage_bank_pad_stride ~prec:(operand_prec site site.m_a) bk
  and b_pad_stride =
    if sk_no_bank_pad then None else gpu_stage_bank_pad_stride ~prec:(operand_prec site site.m_b) bn
  in
  Ok
    (hoists_before @ pads @ zops @ [ sp_i ] @ hoists_after @ [ sp_i2; sp_j; sp_j2 ] @ sp_j_wg
   @ [ sp_k ] @ swaps
    @ [
        Sched.stage ~source:site.m_a ~tile_loops:[ i_w; i_t; k_i ] ~shared:true
          ?pad_stride:a_pad_stride ();
        Sched.stage ~source:site.m_b
          ~tile_loops:((k_i :: j_wg_syms) @ [ j_t ])
          ~shared:true ?pad_stride:b_pad_stride ();
        Sched.privatize ~accum_prec ~target:site.m_d ~over:(List.hd_exn kb);
        Sched.Unroll { axis = i_t; materialize = true };
        Sched.Unroll { axis = j_t; materialize = true };
      ])

(* A constant operand eligible for hoisted (out-of-routine) packing (gh-ocannl-470). The same
   predicate enters the canonical digest ([Schedule_cache.canonicalize]), so a cached winner for a
   same-shape program of different operand constancy never replays here — hoisted candidates are
   always measured for constant sites. *)
let hoistable = Sched.hoistable_constant

(* Whether the matmul pipelines pack operand [tn] of [site] at link time (gh-ocannl-1148): a
   hoistable constant, unless it is the A of a strided-row site, whose tile must be compacted --
   which hoisted staging refuses (v1) -- so it packs in kernel instead. Every pipeline and every
   family-tree verdict asks this, never [hoistable] directly, so a shape the tree proposes stages
   its operands exactly as the builder will. *)
let site_hoistable (site : matmul_site) tn =
  hoistable tn
  && (site.m_row_stride = 1 || not (phys_equal tn site.m_a))
  &&
  let round = if phys_equal tn site.m_a then site.m_a_round else site.m_b_round in
  Option.for_all round ~f:(fun round_prec ->
      Option.is_some (Sched.hoisted_read_rounding ~source:tn ~round_prec))

(* Why a strided-row site whose only constant operand is its A packs nothing at link time
   (gh-ocannl-1148). *)
let strided_row_link_time_witness (site : matmul_site) =
  Printf.sprintf
    "the only host-init-backed constant operand is A, whose stride-%d row needs a compacting \
     Stage, which link-time packing refuses (v1)"
    site.m_row_stride

(* The family tree's witness for a strided-row site's geometries that would read A in place
   (gh-ocannl-1148). *)
let strided_row_in_place_witness (site : matmul_site) ~what =
  Printf.sprintf
    "the row is a stride-%d window of A: %s reads A in place, and Tensorize needs the row at unit \
     coefficient, which only a compacting Stage of A gives"
    site.m_row_stride what

(* The CPU operand-packing matmul (schedule_cpu_pack_matmul.ml): all-serial tiling with the tile
   loops sunk to [i_o j_o k_o k_i i_i j_i], operands packed into contiguous stack scratch, output
   privatized across the k-block loop. With [sk_hoist], constant operands are instead packed once at
   link time into the per-device constant pool. Companions take {!cpu_companion_geometry}
   ([family_schedule]). *)
let cpu_sketch_schedule ~accum_prec (site : matmul_site)
    { sk_bm = bm; sk_bn = bn; sk_bk = bk; sk_hoist; _ } : Sched.schedule =
  let sp_i, _, i_i = Sched.split ~axis:site.m_i ~factor:bm ~outer:LL.Serial ~inner:LL.Serial in
  let sp_j, j_o, j_i = Sched.split ~axis:site.m_j ~factor:bn ~outer:LL.Serial ~inner:LL.Serial in
  let sp_k, k_o, k_i = Sched.split ~axis:site.m_k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
  let kb = k_blocks site [ k_o ] in
  batch_hoist_swaps site @ [ sp_i; sp_j; sp_k ]
  @ sink i_i ([ j_o; j_i ] @ kb @ [ k_i ])
  @ sink j_i (kb @ [ k_i; i_i ])
  @ [
      Sched.stage ~source:site.m_a ~tile_loops:[ i_i; k_i ]
        ~hoisted:(sk_hoist && site_hoistable site site.m_a)
        ();
      Sched.stage ~source:site.m_b ~tile_loops:[ k_i; j_i ]
        ~hoisted:(sk_hoist && site_hoistable site site.m_b)
        ();
      Sched.privatize ~accum_prec ~target:site.m_d ~over:(List.hd_exn kb);
    ]

(* Tensorized (tile-MMA) GPU matmul (docs/design/tensorize-mma.md; the pinned pipelines of
   schedule_mma_matmul.ml): Split the output dims into Grid blocks, then [Tensorize] the inner
   micro-kernel into a [Tile_mma] block statement. Stage-only composition — [Privatize] must NOT
   join it: it would relocate the accumulator into thread-local scratch, which the MMA loads cannot
   address ([mma_syntax] declines thread-space operands, silently costing the whole tensorization),
   and [Tile_mma]'s block semantics already keep the accumulator fragments register-resident across
   the reduction. With [sk_bk = 0] the single block statement spans the full reduction, streaming
   operand tiles from device memory and amortizing [d] traffic entirely; with [sk_bk > 0] both
   operands are staged through cooperative shared tiles at the k-block loop (lane-aware Stage),
   costing one [d] fragment load/store per k-block. The zeroing nest mirrors the accumulation's grid
   geometry, with an inner Workgroup loop of extent [sk_simd] covering the lane slot
   (barrier-strength uniformity: every workgroup extent must equal the lane width once a [Tile_mma]
   is present) — the seeds constrain [sk_bn = sk_simd] so the zeroing's grid blocks align with
   [j]'s. Companion nests (a bias/relu tail; the elementwise statements an aligned-merged fission
   segment carries) get the same geometry, which is what lets an UNFUSED tensorized candidate
   compile at all (gh-ocannl-521): before, only the [Fuse_epilogue] twin could survive a companion,
   and when the fusion declined the seed had no surviving form.

   With [sk_warps > 1] (gh-ocannl-3107) that many warps divide the block's rows, in every nest
   alike: a [Workgroup] loop directly inside the row and column blocks, above the reduction. *)
let gpu_mma_sketch_schedule ~(opt : LL.optimized) (site : matmul_site)
    ({
       sk_bm = bm;
       sk_bn = bn;
       sk_bk = bk;
       sk_simd = w;
       sk_warps = warps;
       sk_epilogue;
       sk_swizzle;
       sk_depth;
       sk_batch_grid;
       _;
     } as p) : (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  let* () =
    if warps < 1 || (warps > 1 && bm % warps <> 0) then
      refuse (Printf.sprintf "%d warps do not divide the %d-row block" warps bm)
    else Ok ()
  in
  let layout = batch_layout_of p in
  (* The column role splits at the lane width, not at [bn]: the inner loop IS the workgroup slot the
     [Tile_mma]'s lane occupies, and a barrier-carrying kernel requires equal extents at a slot. The
     seeds constrain [sk_bn = sk_simd], so this is also the accumulation nest's column block. Batch
     positions stay [Serial] (gh-ocannl-528), or become whole-loop [Grid] axes under the
     [sk_batch_grid] twins (gh-ocannl-643), placed by the [batch_layout]. *)
  (* The rows of a block, divided between its warps (gh-ocannl-3107): the warp loop, a [Workgroup]
     axis above the lane's slot, and the rows of one warp's share. *)
  let warp_split rows =
    if warps = 1 then ([], [], rows)
    else
      let sp, warp, share =
        Sched.split ~axis:rows ~factor:(bm / warps) ~outer:LL.Workgroup ~inner:LL.Serial
      in
      ([ sp ], [ warp ], share)
  in
  let row_parts ?extent sym =
    let sp, _, inner = Sched.split ~axis:sym ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
    let pad = match extent with None -> [] | Some extent -> pad_to ~axis:sym ~extent bm in
    let sp_warps, _, _ = warp_split inner in
    { rp_block = pad @ [ sp ]; rp_inner = inner; rp_rest = sp_warps }
  in
  let annotate_role role sym =
    match role with
    | `Batch -> if sk_batch_grid then [ Sched.Retype { axis = sym; ty = LL.Grid } ] else []
    | `Row ->
        let rp = row_parts sym in
        rp.rp_block @ rp.rp_rest
    | `Col ->
        let sp, _, _ = Sched.split ~axis:sym ~factor:w ~outer:LL.Grid ~inner:LL.Workgroup in
        [ sp ]
  in
  let roles = Array.of_list (matmul_chain_roles site) in
  let annotate = companion_role_ops ~roles ~annotate_role ~row_parts ~layout in
  let* cops =
    match
      companion_geometry ~site_syms:(matmul_site_chain site)
        ~skip:(if sk_epilogue then epilogue_tail_loop_syms ~target:site.m_d opt else [])
        ~expanded_zeros:(if site.m_zeroed then [ site.m_d ] else [])
        ~annotate opt
    with
    | Ok ops -> Ok ops
    | Error why -> companion_coverage_unsupported ~tensorized:true why
  in
  let* folded = shared_folded_zero ~p ~target:site.m_d opt in
  let* zops =
    zero_geometry ~layout ?folded site ~mk_zops:(fun ~zi ~zj ~interior ->
        let rp = row_parts ?extent:(if List.is_empty interior then None else Some site.m_ni) zi in
        rp.rp_block @ hoist_above ~outer:rp.rp_inner interior @ rp.rp_rest @ annotate_role `Col zj)
  in
  let zops = cops @ zops @ site_batch_ops ~layout site in
  let sp_i, _, i_i = Sched.split ~axis:site.m_i ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
  let hoists_before, hoists_after = row_hoists ~layout site ~i_i in
  let sp_j, j_o, j_i = Sched.split ~axis:site.m_j ~factor:bn ~outer:LL.Grid ~inner:LL.Serial in
  (* The warp loop stays above every reduction-block loop: each warp keeps its share of the
     accumulator across the whole reduction, and the warps meet at the k-block barrier. *)
  if bk = 0 then
    let sp_warps, _, share = warp_split i_i in
    (* Unsplit: the block statement spans [m_k]; a site's outer contraction loops stay above it. *)
    let kb = k_blocks site [] in
    let tz, _lane = Sched.tensorize ~i:share ~j:j_i ~k:site.m_k ~simd_width:w () in
    Ok
      (hoists_before @ zops @ [ sp_i ] @ hoists_after @ [ sp_j ] @ sink i_i [ j_o ] @ sp_warps
     @ sink j_i kb @ sink share kb @ [ tz ])
  else
    let sp_k, k_o, k_i = Sched.split ~axis:site.m_k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
    let kb = k_blocks site [ k_o ] in
    let sp_warps, warp, share = warp_split i_i in
    let tz, _lane = Sched.tensorize ~i:share ~j:j_i ~k:k_i ~simd_width:w () in
    (* Pad-composition seeding (gh-ocannl-485): with both operands staged through zero-fringe
       cooperative tiles, non-multiple extents pad to the block sizes — the guards land on the leaf
       accumulation, [Tensorize] moves the row/column masks to the fragment transfers and discharges
       the reduction mask against the staged tiles. *)
    let pads =
      if not (pad_composition_ok ~n_staged:(if bk > 0 then 2 else 0) ~n_operands:2) then []
      else
        pad_to ~axis:site.m_i ~extent:site.m_ni bm
        @ pad_to ~axis:site.m_j ~extent:site.m_nj bn
        @ pad_to ~axis:site.m_k ~extent:site.m_nk bk
    in
    Ok
      (hoists_before @ pads @ zops @ [ sp_i ] @ hoists_after @ [ sp_j; sp_k ] @ sink i_i [ j_o ]
     @ sp_warps @ sink j_i kb @ sink share kb
      @ [
          (* The swizzled twin (gh-ocannl-481 item 3, D3) marks BOTH operand tiles: the tile sizes
             and the whole rest of the pipeline are identical to its plain sibling, so a timing
             difference between the two is the layout's, and nothing else's. *)
          Sched.stage ~source:site.m_a
            ~tile_loops:(warp @ [ share; k_i ])
            ~shared:true ~cooperative:w ?swizzle:sk_swizzle ~pipeline_depth:sk_depth ();
          Sched.stage ~source:site.m_b ~tile_loops:[ k_i; j_i ] ~shared:true ~cooperative:w
            ?swizzle:sk_swizzle ~pipeline_depth:sk_depth ();
          tz;
        ])

(* Whole-triple tensorized CPU matmul (gh-ocannl-469; bin/schedule_bench.ml's [tensorize] variant):
   one [Tile_mma] statement the C backends render tinyBLAS-style — the C-tile in an RM×RN grid of
   vector registers held across the k-loop, edges as narrower tiles. The zeroing's column loop
   becomes the Workgroup axis with the lane width matching its extent (coverage rule; the lane loop
   renders serially on the C backends). With [sk_bm > 0] the row loops split into pool-parallel Grid
   blocks; [sk_bm = 0] keeps the single-statement form. Companions take {!cpu_companion_geometry}
   ([family_schedule]). *)
let cpu_mma_sketch_schedule (site : matmul_site) { sk_bm = bm; sk_tile = tile; _ } :
    (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  let* zops =
    zero_geometry site ~mk_zops:(fun ~zi ~zj ~interior:_ ->
        let rz = Sched.Retype { axis = zj; ty = LL.Workgroup } in
        if bm = 0 then [ rz ]
        else
          let sp_zi, _, _ = Sched.split ~axis:zi ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
          [ sp_zi; rz ])
  in
  let kb = k_blocks site [] in
  if bm = 0 then
    let tz, _lane =
      Sched.tensorize ?tile ~i:site.m_i ~j:site.m_j ~k:site.m_k ~simd_width:site.m_nj ()
    in
    Ok (batch_hoist_swaps site @ zops @ sink site.m_j kb @ sink site.m_i kb @ [ tz ])
  else
    let sp_i, _, i_i = Sched.split ~axis:site.m_i ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
    let tz, _lane = Sched.tensorize ?tile ~i:i_i ~j:site.m_j ~k:site.m_k ~simd_width:site.m_nj () in
    Ok (batch_hoist_swaps site @ zops @ [ sp_i ] @ sink site.m_j kb @ sink i_i kb @ [ tz ])

(* gh-ocannl-1676 / gh-ocannl-1706: the CPU packed composition's loop order and what it implies, one
   spelling for the family tree (which sets a leaf's flags from its packing shape), the builder
   (which orders the loops and stages the operands by them) and the traffic floor (which prices the
   accumulator fragment off them).

   [cpu_pack_grid_outermost]: the row-block loop [i_o] stays outermost — the hoisted-only Grid shape
   and the two per-chunk packing shapes — instead of sinking under the reduction-block loops ([m_ko]
   and [k_o], {!k_blocks}). Then nothing inside the outermost reduction-block loop indexes the
   accumulator, so [Sched.contract_tensorized_accumulator] (the authority) contracts there, minting
   a fresh [bm x bn] fragment, once one of those loops runs at least twice ([cpu_pack_contracts],
   the predicate {!matmul_mma_scope} already reads for the format scope). In the other shapes [i_o]
   sits inside every reduction-block loop and no loop qualifies.

   [cpu_pack_stage]: how the shape stages an operand — hoisted (packed at link time), in kernel, or
   not at all (read in place, only in the grid-outermost shapes). Pads need every operand staged
   ({!pad_composition_ok}), and a padded row or column block masks the accumulator: [Tensorize] then
   forces the contraction — at a qualifying loop, or else at the statement site (confined to the
   edge blocks by [full_block_split] where it can be) — so a fragment is minted whatever the loop
   order ([cpu_pack_acc_masked]). *)
let packing_shape_flags = function
  | `Serial -> (false, false, false)
  | `Hoisted -> (true, false, false)
  | `Hoisted_grid -> (true, true, false)
  | `Hoisted_grid_pack_rest -> (true, true, true)
  | `Grid_pack_rest -> (false, true, true)
  | `Grid -> (false, true, false)

let with_packing_shape shape (p : sketch_params) =
  let sk_hoist, sk_grid, sk_pack_rest = packing_shape_flags shape in
  { p with sk_hoist; sk_grid; sk_pack_rest }

let cpu_pack_grid_outermost ~sk_grid ~sk_hoist ~sk_pack_rest = sk_grid && (sk_hoist || sk_pack_rest)

(* Whether some reduction-block loop enclosing the micro-kernel runs at least twice: an outer
   contraction loop ([m_ko]) or the k-block loop a [bk > 0] split mints. *)
let reduction_blocks_repeat (site : matmul_site) ~bk =
  Ir.Device_description.equal_mma_emission_scope (matmul_mma_scope site ~bk)
    Ir.Device_description.Mma_fragment_scope

let cpu_pack_contracts (site : matmul_site) ~grid_outermost ~bk =
  grid_outermost && reduction_blocks_repeat site ~bk

let cpu_pack_stage (site : matmul_site) ~sk_hoist ~sk_grid ~sk_pack_rest src :
    [ `Hoisted | `In_kernel ] option =
  if cpu_pack_grid_outermost ~sk_grid ~sk_hoist ~sk_pack_rest then
    if site_hoistable site src then Some `Hoisted
    else if sk_pack_rest then Some `In_kernel
    else None
  else if sk_hoist && site_hoistable site src then Some `Hoisted
  else Some `In_kernel

let cpu_pack_acc_masked (site : matmul_site) ~sk_hoist ~sk_grid ~sk_pack_rest ~bm ~bn =
  let staged = cpu_pack_stage site ~sk_hoist ~sk_grid ~sk_pack_rest in
  pad_composition_ok
    ~n_staged:(List.count [ site.m_a; site.m_b ] ~f:(fun tn -> Option.is_some (staged tn)))
    ~n_operands:2
  && matmul_acc_masked site ~bm ~bn:(if bn = 0 then site.m_nj else bn)

(* gh-ocannl-1706: whether every completion of a CPU packed geometry mints the accumulator fragment:
   by the loop order, or forced by the pad masks. One fragment either way. *)
let cpu_pack_fragment (site : matmul_site) ~sk_hoist ~sk_grid ~sk_pack_rest ~bm ~bn ~bk =
  cpu_pack_contracts site
    ~grid_outermost:(cpu_pack_grid_outermost ~sk_grid ~sk_hoist ~sk_pack_rest)
    ~bk
  || cpu_pack_acc_masked site ~sk_hoist ~sk_grid ~sk_pack_rest ~bm ~bn

(* gh-ocannl-1706: the GPU tensorized pipeline keeps its row and column blocks on [Grid] loops above
   every reduction-block loop ([gpu_mma_sketch_schedule]), so the outermost one that runs twice
   contracts — the k-block loop of a staged geometry, or an outer contraction loop ([m_ko]) even
   over the unstaged whole-K block. A staged geometry pads a non-dividing row or column block, which
   forces the contraction where no loop qualifies. *)
let gpu_mma_fragment (site : matmul_site) ~bm ~bn ~bk =
  reduction_blocks_repeat site ~bk || (bk > 0 && matmul_acc_masked site ~bm ~bn)

(* gh-ocannl-1856: whether every completion of a GPU tensorized geometry also mints the padded
   scratch tile ([Sched.contract_tensorized_accumulator]'s [pad_scratch], gh-ocannl-1736): a masked
   contraction at a LOOP site of a staged pipeline (workgroup-shared tiles: [shared_frag]). The loop
   qualifies exactly where [gpu_mma_fragment]'s first disjunct holds; without one the masks contract
   at the statement site, which keeps the single masked tile. *)
let gpu_mma_pad_scratch (site : matmul_site) ~bm ~bn ~bk =
  bk > 0 && matmul_acc_masked site ~bm ~bn && reduction_blocks_repeat site ~bk

(* gh-ocannl-1786: whether the k-block loop a staged geometry's [bk > 0] split mints runs at least
   twice — the loop a depth twin's stages rotate on. Unlike [reduction_blocks_repeat], an outer
   contraction loop ([m_ko]) does not count: it keeps the accumulator live but gives the rotor no
   next block to prefetch. *)
let inner_k_blocks_repeat (site : matmul_site) ~bk = bk > 0 && blocks_of site.m_nk bk >= 2

(* Whether a staged GPU geometry pads anything: the reduction ([bk] not dividing [m_nk]) or the
   accumulator's rows or columns ([matmul_acc_masked]). *)
let gpu_mma_padded (site : matmul_site) ~bm ~bn ~bk =
  (bk > 0 && site.m_nk % bk <> 0) || matmul_acc_masked site ~bm ~bn

(* gh-ocannl-1706: the CPU whole-triple form ([cpu_mma_sketch_schedule]) sinks its rows and columns
   under the outer contraction loops, which then enclose the [Tile_mma] without indexing the
   accumulator: an [m_ko] loop of two or more iterations contracts it into a [rows x m_nj] fragment.
   It never pads (its menu requires divisibility). *)
let whole_triple_fragment (site : matmul_site) = reduction_blocks_repeat site ~bk:0

let matmul_fragment_certain (opt : LL.optimized) (p : sketch_params) =
  if (not p.sk_mma) || p.sk_conv || Option.is_some p.sk_coalesce then false
  else
    match detect_matmul_canonical opt with
    | None -> false
    | Some (site, _, _) ->
        if p.sk_gpu then gpu_mma_fragment site ~bm:p.sk_bm ~bn:p.sk_bn ~bk:p.sk_bk
        else if p.sk_bk > 0 then
          cpu_pack_fragment site ~sk_hoist:p.sk_hoist ~sk_grid:p.sk_grid
            ~sk_pack_rest:p.sk_pack_rest ~bm:p.sk_bm ~bn:p.sk_bn ~bk:p.sk_bk
        else whole_triple_fragment site

(* gh-ocannl-1856: whether every application of the GPU tensorized matmul sketch [p] also mints the
   padded scratch tile ({!gpu_mma_pad_scratch}); [false] on every other sketch, which keeps one tile
   (the CPU masked tile is a local array, the statement site a single masked tile). *)
let matmul_pad_scratch_certain (opt : LL.optimized) (p : sketch_params) =
  if (not (p.sk_mma && p.sk_gpu)) || p.sk_conv || Option.is_some p.sk_coalesce then false
  else
    match detect_matmul_canonical opt with
    | None -> false
    | Some (site, _, _) -> gpu_mma_pad_scratch site ~bm:p.sk_bm ~bn:p.sk_bn ~bk:p.sk_bk

(* [Sched.contract_tensorized_accumulator] mints the fragment at its accumulator target's precision,
   even when the register tile computes at a wider precision. *)
let matmul_fragment_bytes (site : matmul_site) ~bm ~bn =
  bm * bn * Ir.Ops.prec_in_bytes (Lazy.force site.m_d.Ir.Tnode.storage_prec)

(* A packed geometry's fragment costs 0 where [cpu_pack_fragment] does not imply one
   (gh-ocannl-1706: the loop order or the pad masks). [bn = 0] is the full column extent. One
   spelling for its two readers: the traffic floor charges its init-load and store-back, and the
   seeding pre-filter weighs it against the per-chunk privatization cap, since under a
   grid-outermost shape it lives inside the row-block [Grid] loop's body and the renderer privatizes
   it per chunk (gh-ocannl-1793). *)
let cpu_pack_fragment_bytes (site : matmul_site) ~shape ~bm ~bn ~bk =
  let sk_hoist, sk_grid, sk_pack_rest = packing_shape_flags shape in
  if cpu_pack_fragment site ~sk_hoist ~sk_grid ~sk_pack_rest ~bm ~bn ~bk then
    matmul_fragment_bytes site ~bm ~bn:(if bn = 0 then site.m_nj else bn)
  else 0

(* gh-ocannl-1856: the in-kernel packed tiles a packing [shape] places inside its row-block [Grid]
   loop's body, which the renderer privatizes per chunk, at the packing element size [prec_bytes]:
   the plain [grid] shape's per-row-block A~ tile (its read-only B~ panel sits above the row blocks
   and is shared); the per-chunk packing shapes' non-hoistable tiles (the builder hoists every
   hoistable source in the grid-outermost form whatever [sk_hoist]: both tiles on a no-hoistable
   site, the in-kernel one on a one-hoistable site); nothing for the hoisted-only Grid shape, whose
   panels live in the constant pool, and nothing for the shapes with no Grid loop. *)
let cpu_pack_grid_chunk_tiles (site : matmul_site) ~shape ~prec_bytes (p : sketch_params) =
  let bn_eff = if p.sk_bn = 0 then site.m_nj else p.sk_bn in
  let a_tile = p.sk_bm * p.sk_bk * prec_bytes and b_tile = p.sk_bk * bn_eff * prec_bytes in
  match shape with
  | `Grid -> a_tile
  | `Grid_pack_rest | `Hoisted_grid_pack_rest ->
      (if site_hoistable site site.m_a then 0 else a_tile)
      + if site_hoistable site site.m_b then 0 else b_tile
  | `Hoisted_grid | `Serial | `Hoisted -> 0

(* The known per-chunk locals of a Grid packing shape's row-block body, the sum the renderer's
   [Grid_private_over_cap] / [Grid_pool] report (gh-ocannl-1793): its in-kernel tiles plus the
   accumulator fragment its contraction mints inside that body, by the loop order or the pad masks
   ([cpu_pack_fragment_bytes]; on the plain [grid] shape a pad-masked statement-site tile, since
   gh-ocannl-1706). One spelling for the seeding pre-filter and its test. *)
let cpu_pack_grid_chunk_bytes (site : matmul_site) ~shape ~prec_bytes (p : sketch_params) =
  cpu_pack_grid_chunk_tiles site ~shape ~prec_bytes p
  + cpu_pack_fragment_bytes site ~shape ~bm:p.sk_bm ~bn:p.sk_bn ~bk:p.sk_bk

(* On the fused probe's scalar accumulation nest, the relocated tail writes below the same row axis.
   Weigh its stores for one output cell, including any scalar local scopes. Saturation here leaves
   the estimate unknown even if a caller later uses a higher floor. *)
let cpu_mma_epilogue_cell_updates (site : matmul_site) (opt : LL.optimized) =
  let cap = Int.max_value / 2 in
  let rec go in_row (llc : LL.t) =
    match llc with
    | For_loop { index; body; _ } -> go (in_row || Idx.equal_symbol index site.m_i) body
    | If { body; _ } -> go in_row body
    | Seq (a, b) -> Int.min cap (go in_row a + go in_row b)
    | Set { tn; _ } when in_row && not (Ir.Tnode.equal tn site.m_d) ->
        Ir.Cost_model.fork_join_updates ~cap llc
    | _ -> 0
  in
  let updates = go false opt.llc in
  Option.some_if (updates > 0 && updates < cap) updates

(* Upper bound on the renderer's [Cost_model.fork_join_updates] for a CPU tensorized site's Grid
   launch (gh-ocannl-1857, gh-ocannl-2352), saturated at the resolved floor. This reads the
   builder's geometry, not the whole routine: the plain packed Grid launches once per enclosing
   column/reduction block. Grid-outermost shapes instead contain those blocks. Packing stores and
   accumulator transfers count as well as [Tile_mma]'s discounted MACs. Pads/edge partitions can
   only remove stores from this full-block estimate.

   [Sched.contract_tensorized_accumulator] places a loop-site fragment's init-load and store-back
   outside the outermost repeating reduction-block loop (before [pad_edge_partition] splits [k_o]),
   so those transfers run once per output tile rather than repeating per reduction block. Statement-
   site shapes (plain Grid, or a single reduction block) already have [reductions = 1]. Only a
   pre-existing [If] guard inside the detected row loop ([m_guarded], which [Schedule.Tensorize]
   skims into an accumulator mask and which can block loop-site contraction if it mentions a
   reduction symbol, or force a statement-site fragment on a dividing shape) can fall back to
   statement-site transfers inside the reduction loop; such sites conservatively keep per-reduction
   fragment charges. (An accumulator aliasing a staged operand is refused by [Stage] and by masked
   [Tensorize], so it needs no separate branch.)

   The fused epilogue runs once per output tile after the last reduction block. The renderer charges
   full padded extents and every lane iteration of its lane-0 guard. A serial shape or unknown
   epilogue cost yields [cap]. The zeroing nest has its own Grid decision. *)
let cpu_mma_grid_updates_bound ?epilogue_cell_updates (site : matmul_site) (p : sketch_params) ~cap
    =
  let cap = Int.max 1 cap in
  let add a b = if a >= cap - b then cap else a + b in
  let mul a b = if a = 0 || b = 0 then 0 else if a > cap / b then cap else a * b in
  let product ns = List.fold ns ~init:1 ~f:mul in
  let blocks n b = if n = 0 then 0 else 1 + ((n - 1) / b) in
  let bm = p.sk_bm in
  let epilogue_cell_updates =
    if p.sk_epilogue then Option.value epilogue_cell_updates ~default:cap else 0
  in
  if epilogue_cell_updates >= cap || bm <= 0 || (p.sk_bk > 0 && not p.sk_grid) then cap
  else
    let packed = p.sk_bk > 0 in
    let bn = if p.sk_bn = 0 then site.m_nj else p.sk_bn in
    let bk = if packed then p.sk_bk else site.m_nk in
    (* All current row-block geometries divide the discount exactly. Rounding UP here keeps this an
       upper bound even if a future row-block menu does not. *)
    let mac_rows = blocks bm Ir.Cost_model.tile_mma_macs_per_update in
    let mma = product [ mac_rows; bn; bk ] in
    let grid_outermost =
      packed
      && cpu_pack_grid_outermost ~sk_grid:p.sk_grid ~sk_hoist:p.sk_hoist
           ~sk_pack_rest:p.sk_pack_rest
    in
    let in_kernel src =
      Option.exists
        (cpu_pack_stage site ~sk_hoist:p.sk_hoist ~sk_grid:p.sk_grid ~sk_pack_rest:p.sk_pack_rest
           src)
        ~f:(Poly.equal `In_kernel)
    in
    let packing =
      if not packed then 0
      else
        add
          (if in_kernel site.m_a then mul bm bk else 0)
          (if grid_outermost && in_kernel site.m_b then mul bk bn else 0)
    in
    let fragment =
      if
        site.m_guarded
        ||
        if packed then
          cpu_pack_fragment site ~sk_hoist:p.sk_hoist ~sk_grid:p.sk_grid
            ~sk_pack_rest:p.sk_pack_rest ~bm ~bn:p.sk_bn ~bk
        else whole_triple_fragment site
      then product [ 2; bm; bn ]
      else 0
    in
    let body = add packing (add mma (if site.m_guarded then fragment else 0)) in
    let once_per_tile =
      add (if site.m_guarded then 0 else fragment) (product [ bm; bn; epilogue_cell_updates ])
    in
    let reductions =
      if grid_outermost then product (blocks site.m_nk bk :: List.map site.m_ko ~f:snd)
      else if packed then 1
      else product (List.map site.m_ko ~f:snd)
    in
    let row_blocks = blocks site.m_ni bm in
    let col_blocks = if grid_outermost then blocks site.m_nj bn else 1 in
    (* Whole-triple [Tensorize] wraps its statement and transfers in an n-wide Workgroup loop. Its
       fused tail inherits that lane width. *)
    let lanes = if packed then 1 else site.m_nj in
    add
      (product [ row_blocks; col_blocks; lanes; reductions; body ])
      (product [ row_blocks; col_blocks; lanes; once_per_tile ])

let cpu_pack_partitions_k (site : matmul_site) ~bk =
  Option.is_some (Sched.pad_edge_breakpoint ~extent:site.m_nk ~block:bk)

(* gh-ocannl-1612: why [Sched.Fuse_epilogue] refuses the fused twin of EVERY completion of a CPU
   packed geometry, or [None] where it may admit one. Only the shapes that sink the row-block loop
   under the reduction-block loops are concerned ([cpu_pack_grid_outermost] false: Serial, Hoisted
   and the plain Grid shape): there [i_o] sits inside every reduction-block loop, so no contraction
   mints a fragment above them, and the micro-kernel writes the accumulator once per reduction
   block. The grid-outermost shapes contract at the outermost repeating reduction loop and store
   back once per output tile. Each clause mirrors one of [fuse_at_fragment]'s exactly-once rules;
   [cpu_seed_validity] pins the verdict two-sided against the op itself.

   - No k [Partition] ([Sched.pad_edge_partition], the builder's own k split, which these shapes
   always take with the k pad since they stage both operands): the last writer is one nest whose
   site sits under every reduction-block loop, so one running twice ([reduction_blocks_repeat]) is a
   surplus loop. - With the Partition, the edge segment is single-trip and the last writer, whose
   store-back follows the whole reduction: [fuse_at_fragment] takes the last site (gh-ocannl-1733).
   A loop enclosing both segments that indexes the accumulator -- a batch loop, the column-block
   loop of dividing column blocks -- passes its dependence check (gh-ocannl-1844); an outer
   contraction loop that runs twice does not index it, and re-runs the last segment's store-back
   with partial sums (the surplus-loop rule). - So is an edge block: under the reduction loop
   [Tensorize]'s statement-site contraction splits a Serial block loop at its last full block
   ([full_block_split]) where one axis alone is masked -- the row-block loop, or the column-block
   loop of a non-dividing column block -- and the site [fuse_at_fragment] reaches covers only part
   of the output. *)
let cpu_pack_fused_partial_witness (site : matmul_site)
    ({ sk_bm = bm; sk_bn = bn; sk_bk = bk; sk_hoist; sk_grid; sk_pack_rest; _ } as p :
      sketch_params) : string option =
  if
    (not p.sk_mma) || p.sk_gpu || p.sk_conv || Option.is_some p.sk_coalesce || bk <= 0
    || cpu_pack_grid_outermost ~sk_grid ~sk_hoist ~sk_pack_rest
  then None
  else
    let partitioned = cpu_pack_partitions_k site ~bk in
    let why =
      if not partitioned then
        if reduction_blocks_repeat site ~bk then
          Some
            (Printf.sprintf
               "the micro-kernel writes the accumulator once per reduction block (%s in blocks of \
                %d%s), under loops that do not index it"
               (k_extent_label site) bk
               (if List.is_empty site.m_ko then "" else ", below the outer contraction loops"))
        else None
      else
        let enclosing =
          List.filter_map site.m_ko ~f:(fun (s, e) ->
              if e > 1 then Some (Idx.symbol_ident s) else None)
        in
        if not (List.is_empty enclosing) then
          Some
            (Printf.sprintf
               "the k-block loop is partitioned at its last full block (%s, bk=%d), and outer \
                contraction loop(s) %s enclose both segments without indexing the accumulator, so \
                the last segment's store-back runs once per outer contraction block"
               (k_extent_label site) bk
               (String.concat ~sep:", " enclosing))
        else if bn > 0 && site.m_nj > bn && site.m_nj % bn <> 0 && block_divides bm site.m_ni then
          Some
            (Printf.sprintf
               "the k-block loop is partitioned (%s, bk=%d) and the column-block loop's edge \
                (n=%d, bn=%d) is split off from the full blocks, so no one site's store-back \
                covers the output"
               (k_extent_label site) bk site.m_nj bn)
        else if
          (not sk_grid) && site.m_ni > bm
          && site.m_ni % bm <> 0
          && (bn = 0 || block_divides bn site.m_nj)
        then
          Some
            (Printf.sprintf
               "the k-block loop is partitioned (%s, bk=%d) and the serial row-block loop's edge \
                (m=%d, bm=%d) is split off from the full blocks, so no one site's store-back \
                covers the output"
               (k_extent_label site) bk site.m_ni bm)
        else None
    in
    Option.map why ~f:(fun why ->
        Printf.sprintf
          "fused epilogue (gh-ocannl-1612): %s; Fuse_epilogue's exactly-once rule refuses every \
           completion -- the tail needs the whole-K accumulation, which this packing shape's loop \
           order completes only after the last reduction block"
          why)

(* Cache-blocked, operand-packed tensorized CPU matmul: [Tile_mma] composed with the S4 packing
   pipeline (the remaining piece of gh-ocannl-469). GEBP loop structure, all-Serial: [j_o? { k_o {
   pack B~[bk x bn]; i_o { pack A~[bm x bk]; Tile_mma(bm, bn, bk) } } }] — the packing [Stage]s land
   at their own anchors (B~ at [k_o], once per (j_o, k_o) block; A~ at [i_o]) and the register-tiled
   micro-kernel streams the contiguous, cache-resident tiles ([lda = bk], [ldb = bn]). [tile_loops]
   are passed in micro-kernel order ([k_i; j_i] for B), so a transposed source packs into the
   normalized layout and [Tensorize] sees [ta = tb = false]. [sk_bn = 0] leaves [j] unsplit (one B~
   row panel of [bk x nj] per k-block). The lane width is 1: the C backends render the lane loop
   serially, and a unit lane keeps the kernel's parallel geometry trivial. Hoisted packing (constant
   operands, gh-ocannl-470) is proposed per operand like the scalar S4 pipeline.

   With [sk_grid], the row-block loop [i_o] is [Grid]-typed and pool-parallelizes; the whole-node
   [Zero_out] of the output — no longer legal beside a hardware-annotated loop ([validate_parallel])
   — expands into a nest whose row loop Grid-splits with the same [bm] geometry ([zero_geometry];
   the unit-lane Workgroup axis has extent 1, stays inactive, and needs no coverage from the zeroing
   nest). Four shapes (see [sk_grid]):

   - [sk_hoist]: hoisted-only packing — hoistable operands are packed at link time into the constant
   pool, the rest are read in place, so the kernel body touches only materialized buffers; the Grid
   loop stays outermost (one dispatch spanning the whole GEBP triple). The typical inference GEMM:
   activations (in place) x constant weights (hoisted-packed panel). - [sk_hoist] with
   [sk_pack_rest]: the mixed grid-outermost shape (gh-ocannl-473) — same loop structure, but
   non-hoistable operands get a non-hoisted in-kernel Stage; their tiles land inside the Grid body
   and rely on the renderer's per-chunk privatization (an in-place read forfeits the pack entirely;
   an A~ tile is [bm x bk], comfortably per-chunk). - [sk_pack_rest] alone: grid-outermost in-kernel
   packing (gh-ocannl-475) — both operands pack inside the Grid body, each chunk re-packing its own
   B~ panel; one dispatch, tiles under the renderer's per-chunk cap. - Otherwise, in-kernel packing:
   [i_o] sinks under [j_o]/[k_o] exactly as in the serial shape, so the B~ panel packs outside the
   Grid body (read-only inside, shared across the row-block chunks) while the per-row-block A~ tile
   is privatized to per-chunk block-scope storage by the renderer ([C_syntax.parallel_grid_safe]'s
   privatization rule). *)
let cpu_mma_pack_sketch_schedule (site : matmul_site)
    {
      sk_bm = bm;
      sk_bn = bn;
      sk_bk = bk;
      sk_hoist;
      sk_grid;
      sk_pack_rest;
      sk_pack_prec;
      sk_tile = tile;
      _;
    } : (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  let outer_i = if sk_grid then LL.Grid else LL.Serial in
  let grid_outermost = cpu_pack_grid_outermost ~sk_grid ~sk_hoist ~sk_pack_rest in
  let sp_i, i_o, i_i = Sched.split ~axis:site.m_i ~factor:bm ~outer:outer_i ~inner:LL.Serial in
  let sp_k, k_o, k_i = Sched.split ~axis:site.m_k ~factor:bk ~outer:LL.Serial ~inner:LL.Serial in
  let splits, j_col, j_swaps =
    if bn = 0 then ([ sp_i; sp_k ], site.m_j, [])
    else
      let sp_j, j_o, j_i =
        Sched.split ~axis:site.m_j ~factor:bn ~outer:LL.Serial ~inner:LL.Serial
      in
      ([ sp_i; sp_j; sp_k ], j_i, sink i_i [ j_o ] @ if grid_outermost then [] else sink i_o [ j_o ])
  in
  let stage ~hoisted source tile_loops =
    (* [sk_pack_prec] is the site's compute precision; mint the packed tile there where the source
       stores narrower (gh-ocannl-575) — the widening rides the packing copy and the register-tiled
       micro-kernel reads uniform compute-precision panels. Normalized to [None] when the source
       already reaches the site at it, keeping the [Stage] canonical. *)
    let tile_prec =
      Option.bind sk_pack_prec ~f:(fun p ->
          if Ir.Ops.equal_prec p (operand_prec site source) then None else Some p)
    in
    Sched.stage ~source ~tile_loops ~hoisted ?tile_prec ()
  in
  let stages =
    List.filter_map
      [ (site.m_b, [ k_i; j_col ]); (site.m_a, [ i_i; k_i ]) ]
      ~f:(fun (src, tls) ->
        Option.map (cpu_pack_stage site ~sk_hoist ~sk_grid ~sk_pack_rest src) ~f:(fun kind ->
            stage ~hoisted:(Poly.equal kind `Hoisted) src tls))
  in
  let* zops =
    if not sk_grid then Ok []
    else
      zero_geometry site ~mk_zops:(fun ~zi ~zj:_ ~interior:_ ->
          let sp_zi, _, _ = Sched.split ~axis:zi ~factor:bm ~outer:LL.Grid ~inner:LL.Serial in
          [ sp_zi ])
  in
  (* Pad-composition seeding (gh-ocannl-485), only when both operands are staged (hoisted packing
     zero-fills its pad slots, so it qualifies): non-multiple extents pad to the block sizes and
     [Tensorize] masks the fragment transfers. An in-place operand read cannot absorb a pad, so the
     grid-outermost hoisted-only shape pads only if every operand packs. *)
  let both_staged = pad_composition_ok ~n_staged:(List.length stages) ~n_operands:2 in
  let k_pad = if both_staged then pad_to ~axis:site.m_k ~extent:site.m_nk bk else [] in
  let pads =
    if not both_staged then []
    else
      pad_to ~axis:site.m_i ~extent:site.m_ni bm
      @ (if bn = 0 then [] else pad_to ~axis:site.m_j ~extent:site.m_nj bn)
      @ k_pad
  in
  (* The k-block split of a padded k (gh-ocannl-1670, measured in the bench builder by
     gh-ocannl-1631): the k pad leaves a [bk*k_o + k_i < nk] edge guard on every element the packing
     nests copy, in every k block, though only the last block's can fail. Partitioning [k_o] at its
     last full block folds them in the full segment and keeps them in the edge block alone; the
     micro-kernel's reduction mask is discharged against the zero-fringe tiles either way, so values
     are unchanged. It applies in every packing shape, after [Tensorize] (so the [Tile_mma] is
     copied into both segments), and only with the k pad: an unpadded k divides or is refuted. *)
  let k_split =
    if List.is_empty k_pad then []
    else Sched.pad_edge_partition ~block_loop:k_o ~extent:site.m_nk ~block:bk
  in
  let tz, _lane = Sched.tensorize ?tile ~i:i_i ~j:j_col ~k:k_i ~simd_width:1 () in
  let kb = k_blocks site [ k_o ] in
  Ok
    (batch_hoist_swaps site @ pads @ zops @ splits @ j_swaps @ sink j_col kb @ sink i_i kb
    @ (if grid_outermost then [] else sink i_o kb)
    @ stages @ [ tz ] @ k_split)

(* Adjacent-transposition reorder of a perfect serial nest: [Swap]s that turn [current] (nest order,
   outermost first) into [target]. Selection sort — for each target position, bubble the wanted loop
   outward one level at a time (each [Swap] exchanges a directly-nested pair). *)
let reorder_swaps ~current ~target : Sched.schedule =
  let cur = Array.of_list current in
  let swaps = ref [] in
  let not_a_permutation () =
    (* invariant: every caller derives [current] and [target] from one detected site's loops, so a
       loop of [target] missing from [current], or wanted twice, is a builder bug. *)
    invalid_arg "Autotune.reorder_swaps: not a permutation"
  in
  List.iteri target ~f:(fun p want ->
      match Array.findi cur ~f:(fun _ s -> Idx.equal_symbol s want) with
      | (None | Some (0, _)) when p > 0 -> not_a_permutation ()
      | None -> not_a_permutation ()
      | Some (q, _) ->
          if q < p then not_a_permutation ();
          for r = q downto p + 1 do
            swaps := Sched.Swap { outer = cur.(r - 1); inner = cur.(r) } :: !swaps;
            let tmp = cur.(r - 1) in
            cur.(r - 1) <- cur.(r);
            cur.(r) <- tmp
          done);
  List.rev !swaps

(* The segment's real top-level statements as the conv seeding counts them: glue excluded, and the
   conv site's own covering zero initializer excluded (the pipeline's zero geometry handles it);
   every other statement is a companion nest. *)
let conv_real_stmts (site : conv_site) (opt : LL.optimized) : LL.t list =
  List.filter (LL.flat_lines [ opt.LL.llc ]) ~f:(function
    | LL.Noop | LL.Comment _ -> false
    | stmt -> not (Option.exists (LL.zero_initializer_target stmt) ~f:(Ir.Tnode.equal site.c_d)))

(* The conv output's epilogue tail (see [epilogue_tail_loop_syms]): the fused twins on
   aligned-merged segments omit the preset's [Retype] on that nest (fuse-before-annotate,
   gh-ocannl-501). *)
let conv_tail_loop_syms (site : conv_site) (opt : LL.optimized) : Idx.symbol list =
  epilogue_tail_loop_syms ~target:site.c_d opt

(* The chain the GPU conv pipeline annotates, as [companion_geometry] wants it: the outer output
   loops, the GEMM row, the out-channel column — the conv analog of [matmul_site_chain]. *)
let conv_site_chain (site : conv_site) =
  site.c_outer @ [ (site.c_row, site.c_nrow); (site.c_oc, site.c_noc) ]

(* The GPU conv pipeline's companion query, one spelling for the builder and the seeding witness:
   the fused flavor skips the epilogue tail nest [Fuse_epilogue] consumes, and a zeroed site's
   whole-node [Zero_out] is the pipeline's own ([conv_zero_geometry]). *)
let conv_companion_geometry ~(opt : LL.optimized) ~(fused : bool) ~annotate (site : conv_site) =
  companion_geometry ~site_syms:(conv_site_chain site)
    ~skip:(if fused then conv_tail_loop_syms site opt else [])
    ~expanded_zeros:(if site.c_zeroed then [ site.c_d ] else [])
    ~annotate opt

(* The statically-decidable companion-coverage verdict of the GPU conv seeds (gh-ocannl-1406), the
   conv analog of [matmul_coverage_witness]: [companion_geometry]'s Ok/Error never depends on the
   geometry [annotate] emits, so one query with a trivial annotator settles buildability for every
   flavor of the leg. It replaces a [real_stmts <= 2] count cap, which refused aligned-merged
   segments (conv + bias/relu + pooling, 3-6 statements) whose companions the pipeline already
   annotates, and admitted segments whose single companion it cannot. Flavor-indexed: the conv
   family tree (gh-ocannl-697) judges each fusion flavor by its own verdict, before any geometry —
   skipping the epilogue tail can empty the demand, so a fused flavor can build where the unfused
   one is refuted. The fused demand is a subset of the unfused one, so an unfused [None] implies the
   fused one. The builder's raise stays as the safety net for parameters replayed against another
   lowering. *)
let conv_coverage_witness ~(opt : LL.optimized) ~(fused : bool) (site : conv_site) : string option =
  match conv_companion_geometry ~opt ~fused ~annotate:(fun _ -> []) site with
  | Ok _ -> None
  | Error why -> Some (Printf.sprintf "GPU conv companion coverage (gh-521): %s" why)

(* The CPU conv pipeline's direct flavors — the Grid flavor and the row panels where the segment
   holds at most one statement besides the conv (more, and they adopt the preset's whole-segment
   geometry, [conv_aligned_grid]) — Grid-type a loop of the conv nest itself, slot 0, with a unit
   [Tensorize] lane. Their companions: the companion demand, with the fused flavor's tail skipped
   (the fusion relocates it under the Grid loop) and a whole-node zero of the output excluded (the
   pipeline expands and annotates it). Before the fork-join validator (gh-ocannl-1458) a
   materialized companion outside the Grid loop failed [validate_parallel] and the flavor was
   refuted (gh-ocannl-697); on the fork-join model the companions take {!cpu_companion_geometry} and
   the flavor is valid ({!cpu_companion_exclusion}, gh-ocannl-1609). *)
let conv_cpu_companion_args ~(opt : LL.optimized) ~(fused : bool) (site : conv_site) =
  ( conv_site_chain site,
    (if fused then conv_tail_loop_syms site opt else []),
    if site.c_zeroed then [ site.c_d ] else [] )

let conv_direct_companion_writes ~(opt : LL.optimized) ~(fused : bool) (site : conv_site) :
    string option =
  let site_syms, skip, expanded_zeros = conv_cpu_companion_args ~opt ~fused site in
  cpu_companion_writes ~site_syms ~skip ~expanded_zeros opt

let conv_direct_companion_geometry ~(opt : LL.optimized) ~(fused : bool) (site : conv_site) :
    Sched.schedule =
  let site_syms, skip, expanded_zeros = conv_cpu_companion_args ~opt ~fused site in
  cpu_companion_geometry ~site_syms ~skip ~expanded_zeros opt

(* Whole-segment Grid alignment for the conv pipeline on merged segments (gh-ocannl-493): the
   pipeline's own [Retype] covers only the conv nest, so on an aligned-merged segment (lenet's
   conv+bias/relu+pooling) the companions would stay serial. Reuse the default CPU preset's per-nest
   analysis instead of re-proving it: [Sched.default_cpu ~min_work:0] Grid-retypes, per nest, the
   one loop it proves independent (gh-ocannl-1458; a companion it cannot prove stays serial, which
   [validate_parallel]'s fork-join mode admits on the C backends) — exactly the whole-segment
   geometry the fissioned default runs, ungated. Accept it as the conv sketch's grid ops when it
   covers the conv nest at its outermost loop (which must be an outer output loop of extent >= 2, so
   the pipeline's reorder keeps it outermost and pool chunking has work to split). *)
let conv_aligned_grid (site : conv_site) (opt : LL.optimized) : Sched.schedule option =
  match (site.c_outer, site.c_loops) with
  | (outermost, n) :: _, first :: _ when n >= 2 && Idx.equal_symbol outermost first -> (
      match Sched.default_cpu ~min_work:0 opt with
      | [] -> None
      | sched ->
          if
            List.exists sched ~f:(function
              | Sched.Retype { axis; ty = LL.Grid } -> Idx.equal_symbol axis outermost
              | _ -> false)
          then Some sched
          else None)
  | _ -> None

(* The current nest order after a [Split] of the GEMM row into [row_o { row_i }] (in place, as
   [rewrite_loop] produces it), for feeding [reorder_swaps]. A dividing block factor keeps the split
   guard-free (see [Schedule.apply_split]), so the nest stays a perfect serial nest and the
   subsequent [Swap]s are well-formed. *)
let conv_split_row_current (site : conv_site) ~row_o ~row_i : Idx.symbol list =
  List.concat_map site.c_loops ~f:(fun s ->
      if Idx.equal_symbol s site.c_row then [ row_o; row_i ] else [ s ])

(* The implicit-GEMM conv pipeline (gh-ocannl-493), CPU route: reorder the accumulation nest to
   [outer..; kernel..; row; oc; ic], pack the input's [row × ic] strided-window slice and the
   kernel's [ic × oc] slice (both anchor under the innermost kernel-window loop; the packing IS
   im2col, one window slice at a time, and normalizes the kernel's stored layout), then [Tensorize
   (row, oc, ic)] — the register-tiled [Tile_mma] micro-kernel, with the accumulator contracted to a
   fragment resident across the whole kernel-window chain (gh-ocannl-480, gh-ocannl-501: one
   fragment init/store per output tile). With [sk_grid], the outermost output loop is [Grid]-typed
   and pool-parallelizes; a whole-node [Zero_out] of the output then expands with the matching
   geometry, and a remaining companion statement (the unfused tail) takes its own per-nest geometry
   ({!conv_direct_companion_geometry}, gh-ocannl-1609; the row-panel flavor alike). On a segment
   with more than one companion statement the grid ops come from [conv_aligned_grid] instead, so
   every companion nest is annotated with the aligned whole-segment geometry (such segments carry no
   [Zero_out] — the preset's analysis bails on those, and the seeds gate accordingly).

   With [sk_bm > 0] (gh-ocannl-500) the GEMM row is split into panels of [sk_bm] rows before the
   reorder — cache-blocked GEBP-style panels, the conv analog of [cpu_mma_sketch_schedule]'s
   row-block split — and the in-panel [row_i × oc] micro-kernel is tensorized (the register tiling
   covers its own sub-tile edges). [sk_bm] must divide [c_nrow] so the split stays guard-free (a
   remainder guard would break the reorder's perfect nesting). The panel loop's parallelism source
   depends on the segment: on a conv-alone segment the panel loop is [Grid]-typed directly (one pool
   chunk per row-block); on an aligned-merged segment (conv + materialized companions, e.g. lenet's
   conv+bias/relu+pooling) the whole-segment [Grid] geometry comes from [conv_aligned_grid] as for
   the unblocked flavor and the panel loop stays [Serial] — pure cache blocking within each pool
   chunk. Both cases exclude whole-node [Zero_out] (the seeds gate accordingly). A covering per-cell
   zero companion follows the segment's aligned Grid geometry. *)
let cpu_conv_sketch_schedule ~(opt : LL.optimized) (site : conv_site)
    { sk_grid; sk_bm; sk_epilogue; sk_pack_prec; sk_tile = tile; _ } :
    (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  (* Both operands use an in-kernel Stage. A new in-place or hoisted flavor must refute [c_*_round]
     sites at seeding, as matmul's [reads_rounded] gates do. *)
  let stage source tile_loops =
    (* Mint the im2col/panel tiles at the site's compute precision where the source reads narrower
       (gh-ocannl-575); see [cpu_mma_pack_sketch_schedule]. *)
    let tile_prec =
      Option.bind sk_pack_prec ~f:(fun p ->
          if Ir.Ops.equal_prec p (conv_operand_prec site source) then None else Some p)
    in
    Sched.stage ~source ~tile_loops ?tile_prec ()
  in
  (* Fuse-before-annotate (gh-ocannl-501): the fused twin of an aligned-merged seed omits the preset
     [Retype] on the tail nest [Fuse_epilogue] consumes — see [conv_tail_loop_syms]. *)
  let drop_tail_retypes sched =
    if not sk_epilogue then sched
    else
      let tail_syms = conv_tail_loop_syms site opt in
      List.filter sched ~f:(function
        | Sched.Retype { axis; _ } -> not (List.mem tail_syms axis ~equal:Idx.equal_symbol)
        | _ -> true)
  in
  if sk_bm > 0 then
    (* A non-dividing row block pads the row to the block size (gh-ocannl-485): the pad's
       leaf-statement guards keep the nest perfectly nested for the reorder's [Swap]s, and both
       operands pack through zero-fringe tiles, so [Tensorize] masks the fragment transfers. *)
    let row_pads = pad_to ~axis:site.c_row ~extent:site.c_nrow sk_bm in
    (* On a merged segment the aligned whole-segment [Grid] annotation parallelizes; the panel loop
       is a serial cache block. On a conv-alone segment the panel loop is the parallel [Grid]. *)
    let* grid_ops, panel_axis =
      if List.length (conv_real_stmts site opt) > 2 then
        match conv_aligned_grid site opt with
        | Some sched -> Ok (drop_tail_retypes sched, LL.Serial)
        | None -> refuse "Autotune conv sketch: companion nests do not align for Grid"
      else Ok (conv_direct_companion_geometry ~opt ~fused:sk_epilogue site, LL.Grid)
    in
    let sp_row, row_o, row_i =
      Sched.split ~axis:site.c_row ~factor:sk_bm ~outer:panel_axis ~inner:LL.Serial
    in
    let current = conv_split_row_current site ~row_o ~row_i in
    let target =
      List.map site.c_outer ~f:fst @ [ row_o ] @ site.c_kernel @ [ row_i; site.c_oc; site.c_red ]
    in
    let tz, _lane = Sched.tensorize ?tile ~i:row_i ~j:site.c_oc ~k:site.c_red ~simd_width:1 () in
    Ok
      (row_pads @ grid_ops
      @ (sp_row :: reorder_swaps ~current ~target)
      @ [ stage site.c_a [ row_i; site.c_red ]; stage site.c_b [ site.c_red; site.c_oc ]; tz ])
  else
    let loop_syms =
      List.map site.c_outer ~f:fst @ site.c_kernel @ [ site.c_row; site.c_oc; site.c_red ]
    in
    let tz, _lane =
      Sched.tensorize ?tile ~i:site.c_row ~j:site.c_oc ~k:site.c_red ~simd_width:1 ()
    in
    let* zops, grid_ops =
      if not sk_grid then
        (* The serial flavor: the conv nest stays serial, its companions take their own per-nest
           geometry (gh-ocannl-1843). *)
        Ok ([], conv_direct_companion_geometry ~opt ~fused:sk_epilogue site)
      else if List.length (conv_real_stmts site opt) > 2 then
        match conv_aligned_grid site opt with
        | Some sched -> Ok ([], drop_tail_retypes sched)
        | None -> refuse "Autotune conv sketch: companion nests do not align for Grid"
      else
        match site.c_outer with
        | [] -> refuse "Autotune conv sketch: no outer loop to Grid-parallelize"
        | (outermost, _) :: _ ->
            let zops =
              if not site.c_zeroed then []
              else
                let ez, zsyms = Sched.expand_zero ~tn:site.c_d in
                match zsyms with
                | z0 :: _ -> [ ez; Sched.Retype { axis = z0; ty = LL.Grid } ]
                | [] -> [ ez ]
            in
            Ok
              ( zops,
                Sched.Retype { axis = outermost; ty = LL.Grid }
                :: conv_direct_companion_geometry ~opt ~fused:sk_epilogue site )
    in
    Ok
      (zops @ grid_ops
      @ reorder_swaps ~current:site.c_loops ~target:loop_syms
      @ [ stage site.c_a [ site.c_row; site.c_red ]; stage site.c_b [ site.c_red; site.c_oc ]; tz ]
      )

(* The conv-rank generalization of [zero_geometry] (gh-ocannl-503): on a whole-routine lowering
   ([c_zeroed]) the conv output's whole-node [Zero_out] shares the annotated kernel, where
   [validate_parallel] rejects a bare whole-node write. Expand it into a per-cell nest, reorder that
   nest into the site's chain order (the expansion's loops follow [d]'s axis order, [c_d_syms]; the
   site's chain follows its nest order, which positional thread identity across nests is read in),
   and give it the geometry [annotate] gives every companion: Grid on the outer output loops, the
   row-block split, and the column distributed over the [Tensorize] lane width as a [Workgroup] loop
   — barrier-strength uniformity against the lane loops of [Tensorize] and the cooperative [Stage]s.
   That is exactly the geometry a GPU fission segment's folded per-cell zero companion takes
   (gh-ocannl-1175); the renderers' workgroup barrier before every accumulator load of [d] orders
   the zero against the fragment load, as for the companions ([companion_geometry]).

   [folded] (gh-ocannl-1453) is that folded per-cell zero where the fused twin places a
   non-materialized [d] in workgroup-shared storage and companion geometry therefore leaves it to
   this pipeline ({!shared_folded_zero}): it gets the same reorder and geometry, minus the
   expansion. Empty when the site is not zeroed and nothing is folded. *)
let conv_zero_geometry ?folded (site : conv_site) ~(site_syms : (Idx.symbol * int) list)
    ~(annotate : (Idx.symbol * int) list -> Sched.schedule) : Sched.schedule =
  let place ~ez ~current zsyms =
    let by_axis = List.zip_exn site.c_d_syms zsyms in
    let zchain =
      List.map site_syms ~f:(fun (s, n) ->
          (List.Assoc.find_exn by_axis s ~equal:Idx.equal_symbol, n))
    in
    ez @ reorder_swaps ~current ~target:(List.map zchain ~f:fst) @ annotate zchain
  in
  if site.c_zeroed then
    let ez, zsyms = Sched.expand_zero ~tn:site.c_d in
    place ~ez:[ ez ] ~current:zsyms zsyms
  else
    match folded with
    | None -> []
    | Some (nest_order, axis_order) -> place ~ez:[] ~current:nest_order axis_order

(* The GPU staged leg of the implicit-GEMM conv pipeline (gh-ocannl-493): the same loop
   re-association as the CPU route, with the outer output loops [Grid]-typed (one threadgroup per
   outer coordinate, the kernel-window loops serial inside it) and both slices staged through
   cooperative workgroup-shared tiles at the kernel-window anchor (lane-aware [Stage], the lane
   width matching [Tensorize]'s — barrier-strength uniformity). Reusing [Tensorize] inherits the
   accumulator contraction (gh-ocannl-480) unchanged: the [row × oc] fragment stays resident across
   the whole kernel-window chain (gh-ocannl-501), on Metal in simdgroup registers. GPU fission
   expands eligible covering zeros into per-cell companions, which take the same Grid and lane
   geometry; a whole-routine lowering's whole-node [Zero_out] is expanded here into the same nest
   with the same geometry ([conv_zero_geometry], gh-ocannl-503).

   With [sk_bm > 0] (gh-ocannl-500) the GEMM row is additionally split into [Grid] blocks of [sk_bm]
   rows: one threadgroup per (outer.., row-block) coordinate instead of one per outer coordinate, so
   small-spatial sites fill the device better. [sk_bm] must divide [c_nrow] (a remainder guard would
   push the cooperative-load barriers under divergent control flow, rejected by
   [validate_parallel]). Only the row is blocked — a 2-D conv already binds two outer [Grid] loops
   (batch, the non-row output spatial axis), so a second [Grid] block on [oc] would exceed the
   three-slot budget; [oc] stays the tensorized column extent. Every materialized companion,
   including the covering zero, follows the site's outer Grid coordinates, row-block split and
   tensorization lane through [companion_geometry]. *)
let gpu_conv_sketch_schedule ~(opt : LL.optimized) (site : conv_site)
    ({ sk_simd = w; sk_bm; sk_bn; sk_bk; sk_tm; sk_depth; sk_epilogue; _ } as p) :
    (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  (* Both operands use an in-kernel Stage. A new in-place or hoisted flavor must refute [c_*_round]
     sites at seeding, as matmul's [reads_rounded] gates do. *)
  let stage source tile_loops =
    Sched.stage ~source ~tile_loops ~shared:true ~cooperative:w ~pipeline_depth:sk_depth ()
  in
  (* The expanded zero and other companions use the site's output chain. Tensorize adds one
     workgroup lane but no column Grid slot: distribute companion columns over that same lane width,
     keeping any column blocks serial. Outer output coordinates and row blocks have the same Grid
     roles in every nest. *)
  let site_syms = conv_site_chain site in
  let annotate chain =
    List.concat_mapi chain ~f:(fun pos (sym, extent) ->
        if pos < List.length site.c_outer then [ Sched.Retype { axis = sym; ty = LL.Grid } ]
        else if pos = List.length site.c_outer then
          if sk_bm = 0 then []
          else
            let sp, _, _ = Sched.split ~axis:sym ~factor:sk_bm ~outer:LL.Grid ~inner:LL.Serial in
            pad_to ~axis:sym ~extent sk_bm @ [ sp ]
        else
          let sp, _, _ = Sched.split ~axis:sym ~factor:w ~outer:LL.Serial ~inner:LL.Workgroup in
          [ sp ])
  in
  let* companions =
    match conv_companion_geometry ~opt ~fused:sk_epilogue ~annotate site with
    | Ok ops -> Ok ops
    | Error why -> companion_coverage_unsupported ~tensorized:true why
  in
  let* folded = shared_folded_zero ~p ~target:site.c_d opt in
  let companions = conv_zero_geometry ?folded site ~site_syms ~annotate @ companions in
  let outer_grid =
    List.map site.c_outer ~f:(fun (s, _) -> Sched.Retype { axis = s; ty = LL.Grid })
  in
  (* Pad-composition seeding (gh-ocannl-485): the conv seeds carry the intrinsic-tile pad multiples
     for the column ([sk_bn]) and reduction ([sk_bk]) extents, and — in the unblocked flavor — the
     row ([sk_tm]); a non-dividing row block pads to the block size. Both operand slices stage
     through zero-fringe cooperative tiles, so [Tensorize] masks the fragment transfers and
     discharges the reduction mask. *)
  let col_red_pads =
    (if sk_bn > 0 then pad_to ~axis:site.c_oc ~extent:site.c_noc sk_bn else [])
    @ if sk_bk > 0 then pad_to ~axis:site.c_red ~extent:site.c_nred sk_bk else []
  in
  if sk_bm > 0 then
    let pads = pad_to ~axis:site.c_row ~extent:site.c_nrow sk_bm @ col_red_pads in
    let sp_row, row_o, row_i =
      Sched.split ~axis:site.c_row ~factor:sk_bm ~outer:LL.Grid ~inner:LL.Serial
    in
    let current = conv_split_row_current site ~row_o ~row_i in
    let target =
      List.map site.c_outer ~f:fst @ [ row_o ] @ site.c_kernel @ [ row_i; site.c_oc; site.c_red ]
    in
    let tz, _lane = Sched.tensorize ~i:row_i ~j:site.c_oc ~k:site.c_red ~simd_width:w () in
    Ok
      (companions @ pads @ (outer_grid @ [ sp_row ]) @ reorder_swaps ~current ~target
      @ [ stage site.c_a [ row_i; site.c_red ]; stage site.c_b [ site.c_red; site.c_oc ]; tz ])
  else
    let pads =
      (if sk_tm > 0 then pad_to ~axis:site.c_row ~extent:site.c_nrow sk_tm else []) @ col_red_pads
    in
    let loop_syms =
      List.map site.c_outer ~f:fst @ site.c_kernel @ [ site.c_row; site.c_oc; site.c_red ]
    in
    let tz, _lane = Sched.tensorize ~i:site.c_row ~j:site.c_oc ~k:site.c_red ~simd_width:w () in
    Ok
      (companions @ pads @ outer_grid
      @ reorder_swaps ~current:site.c_loops ~target:loop_syms
      @ [ stage site.c_a [ site.c_row; site.c_red ]; stage site.c_b [ site.c_red; site.c_oc ]; tz ]
      )

(* Building a sketch is a narrow phase seam of its own (gh-ocannl-536). An applicability
   precondition -- no matmul site, a companion nest whose geometry the family cannot cover -- is the
   same verdict as a [Schedule.apply] precondition: this candidate is not applicable, and the search
   is better off recording a decline. Escaping untyped they were unclassified and therefore FATAL
   under strict classification, so a single inapplicable GPU sketch family ended the whole search
   (reproducible on Metal with test/operations/autotune_fission_sketch before gh-ocannl-536). Each
   returns [Error] at its own site ([refuse], [companion_coverage_unsupported], [zero_geometry]'s
   [Unsupported]) since gh-ocannl-1463, rather than raising; an arbitrary exception escaping a
   builder stays fatal, as one escaping a transform does. *)
let family_schedule ~accum_prec ~p (opt : LL.optimized) : (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  let* sched, d =
    if p.sk_conv then
      match detect_conv opt.LL.llc with
      | None -> refuse "Autotune sketch: no convolution site detected"
      | Some site ->
          let+ sched =
            if p.sk_gpu then gpu_conv_sketch_schedule ~opt site p
            else cpu_conv_sketch_schedule ~opt site p
          in
          (sched, site.c_d)
    else
      match detect_matmul_canonical opt with
      | None -> refuse "Autotune sketch: no matmul micro-kernel detected"
      | Some (site, prefix, opt) ->
          (* [opt] is now the code the site was detected on; [prefix] (the enabling interchange,
             empty for a site the plain matcher finds) takes the caller's code there. *)
          let+ sched =
            if p.sk_gpu then
              if p.sk_mma then gpu_mma_sketch_schedule ~opt site p
              else gpu_sketch_schedule ~accum_prec ~opt site p
            else
              (* Every CPU flavor's companions take the default preset's per-nest geometry
                 (gh-ocannl-1609, gh-ocannl-1843): the packed shapes, the whole-triple form and the
                 scalar blocktile alike ({!cpu_companion_geometry}). *)
              let+ core =
                if not p.sk_mma then Ok (cpu_sketch_schedule ~accum_prec site p)
                else if p.sk_bk > 0 then cpu_mma_pack_sketch_schedule site p
                else cpu_mma_sketch_schedule site p
              in
              core @ cpu_mma_companion_geometry ~opt ~fused:p.sk_epilogue site
          in
          (prefix @ sched, site.m_d)
  in
  Ok
    (if p.sk_epilogue then
       (* [shared] is the fragment-site knob: only the GPU MMA sketches store through the contracted
          fragment; the block-tiling pipeline stores through [Privatize], where [Fuse_epilogue]
          rejects [shared] outright and the twin would fail for the wrong reason. *)
       sched @ [ Sched.Fuse_epilogue { target = d; shared = epilogue_shared p } ]
     else sched)

(* {2 The coalesced layouts (gh-ocannl-1165, gh-ocannl-1279)}

   The q/k/v projections' site [d[b,s,h,e] += w[h,e,k] * x[b,s,k]] carries the heads as an interior
   batch loop ([m_bi]) right above the column role [m_j = e], so its column tile is at most one head
   wide: #915's bgrid-in flavor recovered the launch order of the heads-merged layout, not its tile
   width. Every access reads [h; e] as adjacent plain iterators over unpadded axes, so the pair is
   one loop to the compiler ([Sched.Coalesce]): the merged column role ranges over all the heads'
   columns, and a 64-wide tile spans two heads of useful columns. That is [Coalesce_columns].

   Attention's out projection [d[b,s,j] += w[j,h,e] * x[b,s,h,e]] has the same pair on the other
   side of the product: a contraction nest ([m_ko = [h]], [m_k = e]), whose k-tile the innermost
   extent caps at one head. Both operands read [(h, e)] as adjacent plain iterators and the
   accumulator reads neither, so [Coalesce (last m_ko, m_k)] makes the contraction one k loop of
   extent [h * e]. That is [Coalesce_contraction]. It leaves every output coordinate alone, so the
   zeroing nest is not coalesced: [d]'s cells are the same cells.

   A coalesced site is a different lowering, so it is prepared once, and the family is enumerated
   over the prepared code: [coalesced] returns the structural prefix and the code it produces. The
   prefix is a function of the site alone. For the columns, [Coalesce (last m_bi, m_j)], preceded,
   where [d]'s whole-node [Zero_out] shares the routine, by its expansion with the zeroing nest's
   own last two loops coalesced alike, and where a covering per-cell zero nest of [d] shares it (the
   folded zero of a GPU fission segment, gh-ocannl-1175), by that nest's coalescing: either way the
   zeroing takes the merged chain's geometry as an ordinary companion ([companion_geometry]), where
   an uncoalesced one would keep the old chain. For the contraction, the one [Coalesce], prepared by
   [coalesce_reduction_pair] — the preparation the split-reduce sites of a two-loop reduction band
   share (gh-ocannl-1414), so a k-split of the merged loop composes with this prefix. Whether a
   prefix applies is the op's own verdict, probed: a per-head operand, a padded inner axis, a weight
   storing the pair apart ([w[h, j, e]]) or any other access shape declines there, and no coalesced
   seed exists. The prepared code is then RE-DETECTED, and a contraction prefix is kept only where
   the re-detected site is the expected one: the merged loop as [m_k], of extent the pair's product,
   with the pair removed from [m_ko] and the output roles unchanged. *)

(* gh-ocannl-1414: the reduction pair [(outer, inner)] of [opt] merged into one loop, as the merged
   loop's fresh symbol and the coalesced code, or [None] where [Sched.Coalesce] declines -- the pair
   is not a perfect nest of two [Serial] loops, or some access does not read it as two adjacent
   plain iterators over unpadded axes. The op's own recognizer decides, as for the split. Shared by
   the split-reduce sites ({!Autotune_core.split_reduce_sites}) and the contraction layout
   ([coalesced], gh-ocannl-1279), so the two prepare one pair identically. *)
let coalesce_reduction_pair ?(static_indices = []) (opt : LL.optimized) ~outer ~inner :
    (Idx.symbol * LL.optimized) option =
  let op, merged = Sched.coalesce ~outer ~inner in
  (* [?facts] omitted: [Coalesce] introduces no hardware-binding annotation. *)
  match Sched.op_legality opt op with
  | Sched.Op_illegal _ | Sched.Op_unknown _ -> None
  | Sched.Op_legal -> (
      match Sched.apply_classified ~static_indices [ op ] opt with
      | Ok coalesced -> Some (merged, coalesced)
      | Error _ -> None)

(* Only enter preparation for a pair the raw site actually has. Contraction preparation validates
   the merged role by re-detection, so keep that match for seeding. *)
let coalesced_at_site ~layout (site : matmul_site option) (opt : LL.optimized) =
  match site with
  | None -> None
  | Some site -> (
      match layout with
      | Coalesce_contraction -> (
          match List.last site.m_ko with
          | None -> None
          | Some (h, nh) -> (
              match coalesce_reduction_pair opt ~outer:h ~inner:site.m_k with
              | None -> None
              | Some (merged, prepared) -> (
                  let batch_equal =
                    List.equal (fun (s1, n1) (s2, n2) -> Idx.equal_symbol s1 s2 && n1 = n2)
                  in
                  match detect_matmul prepared.LL.llc with
                  | Some re
                    when Idx.equal_symbol re.m_k merged
                         && re.m_nk = nh * site.m_nk
                         && batch_equal re.m_ko (List.drop_last_exn site.m_ko)
                         && Idx.equal_symbol re.m_i site.m_i && Idx.equal_symbol re.m_j site.m_j
                         && batch_equal re.m_bo site.m_bo && batch_equal re.m_bi site.m_bi
                         && phys_equal re.m_d site.m_d ->
                      Some
                        ( [ Sched.Coalesce { outer = h; inner = site.m_k; merged } ],
                          prepared,
                          Some re )
                  | _ -> None)))
      | Coalesce_columns -> (
          match List.last site.m_bi with
          | None -> None
          | Some (h, _) -> (
              (* A per-cell zeroing nest's own last two loops (rank >= 3 here: an interior batch
                 axis sits between the row and column axes). *)
              let coalesce_last_two zsyms =
                match List.rev zsyms with
                | zj :: zh :: _ -> [ fst (Sched.coalesce ~outer:zh ~inner:zj) ]
                | _ -> []
              in
              let zero_ops =
                if site.m_zeroed then
                  let ez, zsyms = Sched.expand_zero ~tn:site.m_d in
                  ez :: coalesce_last_two zsyms
                else
                  (* The covering per-cell zero nest a GPU fission segment carries beside its site
                     (gh-ocannl-1175's folded zero): coalesced alike, or it would keep the
                     uncoalesced chain and refute the branch on companion coverage. *)
                  List.concat_map (LL.flat_lines [ opt.LL.llc ]) ~f:(fun stmt ->
                      match (LL.zero_initializer_target stmt, stmt) with
                      | Some tn, LL.For_loop _ when Ir.Tnode.equal tn site.m_d ->
                          coalesce_last_two (List.map (fst (serial_nest_of stmt)) ~f:fst)
                      | _ -> [])
              in
              let prefix = zero_ops @ [ fst (Sched.coalesce ~outer:h ~inner:site.m_j) ] in
              match Sched.apply_classified prefix opt with
              | Error _ -> None
              | Ok prepared -> Some (prefix, prepared, None))))

let coalesced ~layout (opt : LL.optimized) =
  Option.map
    (coalesced_at_site ~layout (detect_matmul opt.LL.llc) opt)
    ~f:(fun (prefix, prepared, _) -> (prefix, prepared))

let coalesce_prefix ~layout (opt : LL.optimized) : Sched.schedule option =
  Option.map (coalesced ~layout opt) ~f:fst

let coalesce_layout_name = function
  | Coalesce_columns -> "interior batch loop coalesces into the column role (gh-ocannl-1165)"
  | Coalesce_contraction -> "two innermost contraction loops coalesce into one k (gh-ocannl-1279)"

(* gh-ocannl-1390: the builder's fault-injection seam, the sketch-level twin of
   [Schedule.with_transform_fault]: a test makes the builder raise what a builder bug raises, since
   a genuine one has no stable trigger. Per domain; the default is a no-op. *)
let builder_fault : (sketch_params -> (unit, Sched.refusal) Result.t) Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () _ -> Ok ())

let with_sketch_builder_fault fault body =
  let previous = Stdlib.Domain.DLS.get builder_fault in
  Stdlib.Domain.DLS.set builder_fault fault;
  Exn.protect ~f:body ~finally:(fun () -> Stdlib.Domain.DLS.set builder_fault previous)

let sketch_schedule ~accum_prec ~p (opt : LL.optimized) : (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  let* () = Stdlib.Domain.DLS.get builder_fault p in
  match p.sk_coalesce with
  | None -> family_schedule ~accum_prec ~p opt
  | Some layout -> (
      match coalesced ~layout opt with
      | None -> refuse ("Autotune sketch: no matmul site whose " ^ coalesce_layout_name layout)
      | Some (prefix, prepared) ->
          let+ sched = family_schedule ~accum_prec ~p prepared in
          prefix @ sched)
