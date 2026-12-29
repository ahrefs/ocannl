(** Private batch, companion, zero and launch geometry helpers behind {!Sketch_families}. *)

open Base
open Sketch_sites
module Sched = Ir.Schedule
module Sspace = Ir.Schedule_space
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Outcome = Ir.Schedule_outcome

(* The statically-decidable precondition of {!zero_geometry}, shared with the family tree's
   construction-time verdicts (gh-ocannl-577): a zeroed site whose output lacks a row axis before
   the minor axis fails every pipeline's zero expansion, whatever the tile geometry. *)
let zero_rank_ok (site : matmul_site) =
  let rank = Ir.Indexing.Dims.length (Lazy.force site.m_d.Ir.Tnode.dims) in
  rank >= 2 && site.m_row_axis < rank - 1

let zero_expansion_witness (site : matmul_site) : string option =
  if site.m_zeroed && not (zero_rank_ok site) then
    Some "zero expansion needs a row axis before the minor axis (autotune_sketch_output_rank)"
  else None

(* {3 Where a GPU matmul pipeline binds its batch loops (gh-ocannl-643, gh-ocannl-728)}

   [`Serial]: the batch loops run inside each block. [`Grid]: every batch loop is a whole-loop
   [Grid] axis above the row blocks — interior ones ([m_bi]) hoisted above [m_i] — so the batch
   product folds onto [.z]. [`Grid_inner]: interior batch loops stay BELOW the row blocks, hoisted
   only above the row's in-block remainder, so they bind the grid slot beside the column blocks and
   the row blocks fold with the outer batch onto [.z] ([sk_batch_inner]). The site nest, the zeroing
   nest and every companion nest apply the same layout to the same chain positions, which is what
   keeps the positional thread identity across nests. *)
type batch_layout = [ `Serial | `Grid | `Grid_inner ]

let batch_layout_of (p : sketch_params) : batch_layout =
  if not p.sk_batch_grid then `Serial else if p.sk_batch_inner then `Grid_inner else `Grid

let batch_grid_of : batch_layout -> bool = function `Serial -> false | `Grid | `Grid_inner -> true

let batch_inner_of : batch_layout -> bool = function
  | `Grid_inner -> true
  | `Serial | `Grid -> false

(* A pipeline's row-role geometry in two halves, so a [`Grid_inner] layout can hoist the interior
   batch loops between them: the block split whose outer loop is the row's [Grid] axis, the in-block
   remainder loop it leaves ([rp_inner]), and the ops refining that remainder (the blocktile's
   register split; nothing for the tensorized pipeline). A pipeline's [row_parts ?extent] pads the
   row loop to the block first when given the loop's [extent] and the block does not divide it: a
   non-dividing [Split] wraps the remainder loop's body in its guard, which a [Swap] cannot pass,
   while [Pad] guards the leaves and keeps the nest perfect — the site nest's own row loop is padded
   by the pipeline at such geometries anyway ([pad_composition_ok]), so the zeroing and companion
   nests keep its block count and slot extents. *)
type row_parts = { rp_block : Sched.schedule; rp_inner : Idx.symbol; rp_rest : Sched.schedule }

(* Hoist [syms] (perfectly nested below [outer], in nest order) above [outer] with sequential
   adjacent [Swap]s: after each, [outer] is directly above the next one. *)
let hoist_above ~(outer : Idx.symbol) (syms : Idx.symbol list) : Sched.schedule =
  List.map syms ~f:(fun inner -> Sched.Swap { outer; inner })

(* Whether a sketch's fused-epilogue twin places its target in workgroup-shared storage: the
   [shared] knob [family_schedule] passes to [Sched.Fuse_epilogue]. *)
let epilogue_shared (p : sketch_params) = p.sk_gpu && p.sk_mma

(* The covering per-cell zero nest of [target] that a fused-epilogue twin must give the site's
   geometry itself (gh-ocannl-1453). [Sched.Fuse_epilogue] with [shared] — the GPU tensorized
   twins', [epilogue_shared] — places a target not already on device in workgroup-shared storage,
   one copy per workgroup that all its threads write. [companion_geometry] covers only nests writing
   a MATERIALIZED node (routine-local scratch is otherwise per-thread), so where the target is not
   materialized — an intermediate whose only consumer is the fused tail — the per-cell zero a GPU
   fission segment folds in beside the site (gh-ocannl-1175) stayed bare: every thread of the
   workgroup stored every cell, which gh-ocannl-959's binding legality refuses at render time. The
   whole-routine twins never hit this, because the whole-node [Zero_out] they expand always takes
   the site's geometry ([zero_geometry], [conv_zero_geometry]); this gives the folded zero the same.

   [Some (nest_order, axis_order)]: the zero nest's loop symbols in nest order and in [target]'s
   axis order. [None] when there is nothing to annotate: no shared placement, a materialized target
   (whose zero [companion_geometry] covers), or no folded zero of [target] in the lowering. A folded
   zero that is not a perfect nest storing [target] at its own loop symbols, one per axis, has no
   positional mapping onto the site's chain, and declines the candidate. *)
let shared_folded_zero ~(p : sketch_params) ~(target : Ir.Tnode.t) (opt : LL.optimized) :
    ((Idx.symbol list * Idx.symbol list) option, Sched.refusal) Result.t =
  if
    (not (p.sk_epilogue && epilogue_shared p))
    || Ir.Tnode.equal_decision
         (Ir.Tnode.Placements.seal_node opt.LL.optimize_ctx.LL.placements target)
         Ir.Tnode.On_device
  then Ok None
  else
    let real llc =
      List.filter (LL.flat_lines [ llc ]) ~f:(function
        | LL.Noop | LL.Comment _ -> false
        | _ -> true)
    in
    match
      List.filter (real opt.LL.llc) ~f:(function
        | LL.Zero_out _ -> false
        | stmt -> Option.exists (LL.zero_initializer_target stmt) ~f:(Ir.Tnode.equal target))
    with
    | [] -> Ok None
    | nest :: rest -> (
        let rec perfect loops (llc : LL.t) =
          match (llc, real llc) with
          | LL.For_loop { index; from_ = 0; body; _ }, _ -> perfect (index :: loops) body
          | _, [ LL.Set { tn; idcs; _ } ] when Ir.Tnode.equal tn target -> (
              let loops = List.rev loops in
              let axis_order =
                Idx.Index_vec.to_list idcs
                |> List.map ~f:(function Idx.Iterator s -> Some s | _ -> None)
                |> Option.all
              in
              match axis_order with
              | Some axis_order
                when List.is_empty rest
                     && List.length axis_order = List.length loops
                     && List.for_all loops ~f:(List.mem axis_order ~equal:Idx.equal_symbol) ->
                  Some (loops, axis_order)
              | _ -> None)
          | _ -> None
        in
        match perfect [] nest with
        | Some _ as found -> Ok found
        | None ->
            refuse
              (Stdlib.Format.asprintf
                 "Autotune sketch: the fused twin places %a in workgroup-shared storage, but its \
                  folded zero is not a single perfect nest storing it at its own loop symbols, so \
                  the site's geometry cannot be mapped onto it (gh-ocannl-1453)"
                 Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name target)))

(* Zero-geometry ops shared by the sketch pipelines: expand the whole-node [Zero_out] of the output
   and give the resulting nest a compatible parallel geometry, via [mk_zops] on its two fresh loop
   symbols and — under a [`Grid_inner] layout only — the interior batch zero loops [mk_zops] must
   hoist under the row's block split ([~interior]; empty otherwise). When the site is NOT zeroed — a
   fission exposes a covering zero as an ordinary per-cell companion, and other whole-node zeros
   land in their own [`Zeros] segment — there is nothing to expand here. Companion geometry maps the
   per-cell zero with the site; [Privatize] can forward it into the accumulator tile using the
   shared zero-seed proof. Otherwise the tile/fragment loads the initialized target.

   [folded] (gh-ocannl-1453) is that per-cell zero where the caller, not companion geometry, owns
   its annotation ({!shared_folded_zero}): it takes exactly the ops the expanded whole-node zero
   would, minus the expansion. Its loops must nest in [m_d]'s axis order, as [Expand_zero] nests
   them. *)
let zero_geometry ?(layout : batch_layout = `Serial) ?folded (site : matmul_site)
    ~(mk_zops : zi:Idx.symbol -> zj:Idx.symbol -> interior:Idx.symbol list -> Sched.schedule) :
    (Sched.schedule, Sched.refusal) Result.t =
  let open Result_syntax in
  if (not site.m_zeroed) && Option.is_none folded then Ok []
  else if not (zero_rank_ok site) then
    (* This is a known limitation of the generated sketch, not an arbitrary exception from a user
       transform. Preserve that distinction at the narrow site so strict candidate failure
       classification records a decline and continues trying the remaining seeds. *)
    Error
      (Outcome.Unsupported
         {
           feature = "autotune_sketch_output_rank";
           detail = "Autotune sketch: zero expansion needs a row axis before the minor axis";
         })
  else
    let* ez, zsyms =
      match folded with
      | Some (nest_order, axis_order) when not site.m_zeroed ->
          if not (List.equal Idx.equal_symbol nest_order axis_order) then
            refuse
              "Autotune sketch: the folded zero's loops do not nest in the output's axis order \
               (gh-ocannl-1453)"
          else Ok ([], axis_order)
      | _ ->
          let ez, zsyms = Sched.expand_zero ~tn:site.m_d in
          Ok ([ ez ], zsyms)
    in
    (* Batched outputs (gh-ocannl-528): the row/column zero loops get the accumulation's geometry;
       the batch-axis zero loops stay [Serial], like the batch loops of the accumulation nest —
       except under the [sk_batch_grid] twins (gh-ocannl-643), where they mirror the accumulation
       nest's batch geometry: interior-batch zero loops (node axes between the row axis and the
       minor axis) hoist above the row loop with the same sequential adjacent [Swap]s as
       [batch_hoist_swaps], and every batch zero loop retypes to [Grid] — the zero nest's loop order
       and per-position geometry then match the accumulation nest's by construction, which is what
       keeps a hardware thread zeroing exactly the cells it accumulates. The row loop precedes the
       column loop in the zero nest ([m_row_axis < rank - 1]), matching the accumulation's
       positional hardware-slot order. Under [`Grid_inner] (gh-ocannl-728) the interior-batch zero
       loops are instead handed to [mk_zops], which hoists them only above the row's in-block
       remainder, exactly where the accumulation nest's interior batch loops sit. *)
    let zi = List.nth_exn zsyms site.m_row_axis and zj = List.last_exn zsyms in
    let rank = List.length zsyms in
    let interior = List.filteri zsyms ~f:(fun ax _ -> ax > site.m_row_axis && ax < rank - 1) in
    let batch_ops =
      match layout with
      | `Serial -> []
      | (`Grid | `Grid_inner) as layout ->
          List.concat_mapi zsyms ~f:(fun ax zs ->
              if ax = site.m_row_axis || ax = rank - 1 then []
              else
                (match layout with
                  | `Grid when ax > site.m_row_axis -> [ Sched.Swap { outer = zi; inner = zs } ]
                  | _ -> [])
                @ [ Sched.Retype { axis = zs; ty = LL.Grid } ])
    in
    let interior = match layout with `Grid_inner -> interior | `Serial | `Grid -> [] in
    Ok (ez @ batch_ops @ mk_zops ~zi ~zj ~interior)

(* The [For_loop] symbols of a statement, at statement positions ({!LL.write_demand}): loops beneath
   a [Scan_loop] included, the scan's own binder not -- it is no schedulable loop. *)
let nest_loop_syms (llc : LL.t) =
  List.filter_map (LL.write_demand llc).binders ~f:(fun b ->
      Option.map b.LL.Access_fold.axis ~f:(fun _ -> b.LL.Access_fold.index))

(* The would-be epilogue tail's loop symbols: the first real statement after the last statement
   writing [target] — the nest [Sched.Fuse_epilogue] consumes (its perfect-Serial-nest and
   sole-consumer vetting happens in the op itself). Used by the fused twins to leave that nest
   unannotated (fuse-before-annotate, gh-ocannl-501): [sketch_schedule] appends the fusion op last,
   by which point an annotated tail nest — [Fuse_epilogue] requires a perfect Serial tail — would be
   rejected. The relocated tail write lands under the accumulation nest's own geometry instead, so
   coverage is preserved without the dropped annotation. *)
let epilogue_tail_loop_syms ~(target : Ir.Tnode.t) (opt : LL.optimized) : Idx.symbol list =
  let stmts =
    List.filter (LL.flat_lines [ opt.LL.llc ]) ~f:(function
      | LL.Noop | LL.Comment _ -> false
      | _ -> true)
  in
  let writes_target s = List.mem (LL.write_demand s).written target ~equal:Ir.Tnode.equal in
  match List.filter_mapi stmts ~f:(fun i s -> Option.some_if (writes_target s) i) |> List.last with
  | None -> []
  | Some r -> ( match List.nth stmts (r + 1) with Some tail -> nest_loop_syms tail | None -> [])

(* Companion geometry for the GPU matmul sketches (gh-ocannl-521).

   A GPU sketch builds hardware geometry for the accumulation nest alone. Launch dimensions are
   global to the kernel, so every OTHER materialized-writing nest in the same routine — the
   bias/relu tail of a classifier head, the elementwise companions an aligned-merged fission segment
   carries — must be nested under loops covering the same active slots, or
   [Low_level.validate_parallel] rejects it and the whole candidate fails to compile. The GPU seeds
   used to leave those nests bare and depend on [Sched.Fuse_epilogue] absorbing the companion into
   the accumulation nest; when the fusion declines (a guarded reduction output, a whole-K [Tile_mma]
   accumulator), the seed had no surviving form at all — the cascade that left every GPU backend
   with tensorized candidates seeded in bulk and none ever timed.

   The precedent is [conv_aligned_grid], which reuses the default CPU preset's aligned cross-nest
   analysis rather than re-proving alignment. The same analysis extends to workgroup geometry: it is
   {!Sched.aligned_chains} that decides WHICH loops may be annotated and that chain position [k]
   means the same thread coordinate in every linked nest; only the geometry per position is the
   sketch's own, which is what a preset cannot supply for a tensorized nest (two [Grid] slots plus a
   [Workgroup] lane). Emitting a positionally identical geometry on each companion nest therefore
   preserves the alignment the analysis proved, and covers the same slots the site's nest binds.

   [site_syms] is the accumulation nest's chain, [annotate chain] the ops for one companion nest's
   whole chain (the chain is passed entire, in nest order with extents, so the caller can also emit
   the positional loop-reorder [Swap]s that mirror the site pipeline's interior-batch hoisting —
   gh-ocannl-643; positional identity across nests is preserved because the permutation and the
   per-position geometry are functions of the shared chain-position roles alone), [skip] the loop
   symbols of a nest to leave alone (the fused twins' epilogue tail, which the fusion relocates
   under the accumulation nest's geometry — annotating it would make [Fuse_epilogue] reject the
   candidate for the wrong reason), and [expanded_zeros] the nodes whose whole-node [Zero_out] the
   caller expands with the same geometry.

   [None] when the analysis bails, when the site's own chain was trimmed below [site_syms] (the
   nests could not be aligned at this arity — a companion annotated anyway would read cells another
   thread wrote, with no intra-kernel synchronization to order them), or when a companion's chain
   does not match the site's in arity and extents. A [None] must fail the candidate rather than fall
   back to a bare companion: on GPU there is no all-serial fallback.

   The query runs at the site's own arity ([max_chain = length site_syms], gh-ocannl-569): the
   analysis' default cap of 2 is the two-loop presets' Grid+Workgroup shape, and under it a batched
   (rank-3+) site could never match its full chain — every seed for gpt2's FFN-class kernels
   declined here, serializing the minor output axis. A companion that genuinely cannot follow the
   full arity (a reduction over the site's minor axis, e.g. the lm_head's max-logits row) still
   trims the component's common prefix below [site_syms] and correctly declines.

   Ordering, shared with the zeroing geometry this reuses: a tensorized nest's workgroup slot is the
   [Tensorize] lane, whose per-lane element ownership is architecture-opaque, so the accumulator
   fragment loads cells other lanes wrote in a companion (the folded zero of gh-ocannl-1175), and a
   later companion reads cells the fragment store wrote. The GPU renderers order both: every
   accumulator load of [d] from memory (the per-call intrinsic, the resident-fragment scope opening,
   the lane-0 fallback) opens with a workgroup barrier, and every store-back closes with one --
   [threadgroup_barrier(mem_threadgroup | mem_device)] on Metal, [__syncthreads()] on CUDA and HIP.
   The barrier spans the whole workgroup, so the ordering holds for any lane width the renderer
   emits; [qkv_zero_init] executes every seed of a folded projection against a materialized run. *)
(* The materialized nodes a statement writes: whether there are any is decided on this list, never
   on the names below (gh-ocannl-1783). *)
let materialized_written ~plc (stmt : LL.t) : Ir.Tnode.t list =
  List.filter (LL.write_demand stmt).written ~f:(fun tn ->
      Ir.Tnode.equal_decision (Ir.Tnode.Placements.seal_node plc tn) Ir.Tnode.On_device)

(* The same nodes by debug name: what a companion witness names. *)
let materialized_writes ~plc (stmt : LL.t) : string =
  List.map (materialized_written ~plc stmt) ~f:(fun tn ->
      Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name tn))
  |> List.dedup_and_sort ~compare:String.compare
  |> String.concat ~sep:","

(* The companion nests a parallel site geometry must cover: the top-level statements writing a
   MATERIALIZED node — [validate_parallel]'s rule is about shared memory, and routine-local scratch
   is per-thread by construction — other than the site's own nest (it mentions the site's loops),
   the nests [skip] names (a fused flavor's epilogue tail) and the [expanded_zeros] the pipeline
   expands itself. Settled at construction: a node's placement is read as [Placements.seal] will
   decide it. The walk enters [Scan_loop] bodies, as [validate_parallel]'s does (gh-ocannl-1134): a
   scan's row writes (the online softmax's max and normalizer) are a companion's writes like any
   other. *)
let companion_demand ~(site_syms : (Idx.symbol * int) list) ~(skip : Idx.symbol list)
    ~(expanded_zeros : Ir.Tnode.t list) (opt : LL.optimized) : LL.t list =
  let plc = opt.LL.optimize_ctx.LL.placements in
  let mentions syms stmt =
    List.exists (nest_loop_syms stmt) ~f:(fun s -> List.mem syms s ~equal:Idx.equal_symbol)
  in
  let site_sym_list = List.map site_syms ~f:fst in
  List.filter (LL.flat_lines [ opt.LL.llc ]) ~f:(fun stmt ->
      match stmt with
      | LL.Noop | LL.Comment _ -> false
      | LL.Zero_out tn when List.exists expanded_zeros ~f:(Ir.Tnode.equal tn) -> false
      | _ ->
          (not (List.is_empty (materialized_written ~plc stmt)))
          && (not (mentions site_sym_list stmt))
          && not (mentions skip stmt))

let companion_geometry ~(site_syms : (Idx.symbol * int) list) ~(skip : Idx.symbol list)
    ~(expanded_zeros : Ir.Tnode.t list) ~(annotate : (Idx.symbol * int) list -> Sched.schedule)
    (opt : LL.optimized) : (Sched.schedule, string) Result.t =
  let plc = opt.LL.optimize_ctx.LL.placements in
  (* Restricting the demand to materialized writes also keeps the query out of the way of the
     pipelines it never needed to constrain: a site with nothing to cover neither consults the
     analysis nor can be failed by it. An aligned scan nest takes the site's geometry on its
     enclosing loops and runs serially per thread; a scan over the site's own column axis trims
     below the site's arity and is refuted. *)
  let needs = companion_demand ~site_syms ~skip ~expanded_zeros opt in
  if List.is_empty needs then Ok []
  else
    let shape cs = String.concat ~sep:"x" (List.map cs ~f:(fun (_, e) -> Int.to_string e)) in
    let same_shape cs =
      List.length cs = List.length site_syms
      && List.for_all2_exn cs site_syms ~f:(fun (_, e) (_, e') -> e = e')
    in
    let written stmt = materialized_writes ~plc stmt in
    match Sched.aligned_chains ~max_chain:(List.length site_syms) ~expanded_zeros opt with
    | None ->
        Error
          (Printf.sprintf
             "the cross-nest race analysis bails on this routine, so the %d companion nest(s) (%s) \
              cannot be given aligned geometry"
             (List.length needs)
             (String.concat ~sep:"; " (List.map needs ~f:written)))
    | Some chains ->
        (* The site's own nest must keep the analysis' full chain: a trimmed one means the nests
           could not be aligned at this arity, and a companion annotated anyway would read cells
           another thread wrote, with no intra-kernel synchronization to order them. *)
        let own_ok =
          List.exists chains ~f:(fun (_, cs) ->
              List.equal (fun (a, _) (b, _) -> Idx.equal_symbol a b) cs site_syms && same_shape cs)
        in
        (* Loop symbols are unique per loop construct, so a nest is identified by its chain's
           outermost symbol occurring among the statement's loops. *)
        let chain_of stmt =
          let syms = nest_loop_syms stmt in
          List.find_map chains ~f:(fun (_, cs) ->
              match cs with
              | (s, _) :: _ when List.mem syms s ~equal:Idx.equal_symbol -> Some cs
              | _ -> None)
        in
        if not own_ok then
          Error
            (Printf.sprintf
               "the accumulation nest's aligned chain was trimmed below its %s geometry, so its \
                companions cannot share it"
               (shape site_syms))
        else
          List.fold_until needs ~init:[]
            ~f:(fun acc stmt ->
              match chain_of stmt with
              | Some cs when same_shape cs -> Continue (acc @ annotate cs)
              | Some cs ->
                  Stop
                    (Error
                       (Printf.sprintf
                          "companion nest writing %s has aligned chain %s, the accumulation nest %s"
                          (written stmt) (shape cs) (shape site_syms)))
              | None ->
                  Stop
                    (Error
                       (Printf.sprintf "companion nest writing %s has no aligned parallel chain"
                          (written stmt))))
            ~finish:(fun acc -> Ok acc)

(* A companion nest that cannot take the accumulation nest's aligned geometry is a limitation of the
   generated sketch, not an arbitrary exception from a user transform — the same distinction
   [zero_geometry] draws for non-rank-2 outputs. Raise it at the narrow site as a typed
   [Unsupported] cause so strict candidate failure classification records a decline and keeps trying
   the remaining seeds; a plain [invalid_arg] here aborts the whole search under the default
   [strict_failure_classification=true]. *)
let companion_coverage_unsupported ~tensorized why =
  Error
    (Outcome.Unsupported
       {
         feature = "autotune_sketch_companion_coverage";
         detail =
           Printf.sprintf "Autotune sketch: %sGPU matmul companion coverage (gh-521): %s"
             (if tensorized then "tensorized " else "")
             why;
       })

(* The chain the GPU matmul sketches annotate, as [companion_geometry] wants it: the accumulation
   nest's own outer loops in nest order — batch loops included (gh-ocannl-528) — which is exactly
   what {!Sched.aligned_chains} reports for that nest when the site is parallelizable at full
   arity. *)
let matmul_site_chain (site : matmul_site) =
  site.m_bo @ ((site.m_i, site.m_ni) :: site.m_bi) @ [ (site.m_j, site.m_nj) ]

(* The code a GPU matmul flavor's companions are analyzed on, and the nest to leave alone in it.

   A fused twin leaves its epilogue tail out of the demand, but the alignment analysis still reads
   the tail's nest. That is harmless where the tail aligns with the site's chain. On the coalesced
   columns layout it never does: the tail ranges over the pair the site merged, so its chain trims
   the site's own and refutes every companion, the coalesced zero nest first (gh-ocannl-1306). There
   the analysis reads the code the fusion makes, where the tail's accesses run inside the site's
   nest and nothing is left to skip. [fused_opt] is that code where the caller has it. The error is
   the recognizer's reason: no tail fuses here. *)
let matmul_coverage_view ?fused_opt ~(coalesced : coalesce_layout option) ~(fused : bool)
    ~(opt : LL.optimized) (site : matmul_site) : (LL.optimized * Idx.symbol list, string) Result.t =
  match coalesced with
  | Some Coalesce_columns when fused ->
      let view =
        match fused_opt with
        | Some view -> Ok view
        | None -> Idx.discarding_symbols (fun () -> Sched.fuse_epilogue_result ~target:site.m_d opt)
      in
      Result.map view ~f:(fun view -> (view, []))
  | Some (Coalesce_columns | Coalesce_contraction) | None ->
      Ok (opt, if fused then epilogue_tail_loop_syms ~target:site.m_d opt else [])

(* The statically-decidable component of the GPU sketches' companion-coverage rule, decided once at
   tree-construction time (gh-ocannl-577). [companion_geometry]'s Ok/Error verdict never depends on
   the geometry [annotate] emits — only the lowering, the site's chain, the fused flavor's [skip]
   and the zeroing expansion select it — so one query with a trivial annotator settles buildability
   for every tile completion of the flavor: curated menus, twins and the whole tile lattice alike.
   [fused] selects the [Fuse_epilogue] twins' flavor, which skips the epilogue tail nest — coverage
   can pass fused where it fails unfused (the tail was the failing companion, or its exclusion
   empties the demand before the alignment analysis is consulted), the pre-gh-521 "only the fused
   twin survives" regime, so the two flavors are judged separately — though not independently: the
   fused demand is a subset of the unfused one and the alignment analysis itself does not depend on
   [skip], so an unfused-Ok verdict implies the fused one ([matmul_family_tree] shares it, paying
   the analysis twice only where the unfused flavor is refuted). The coalesced columns layout is the
   exception: its fused flavor is analyzed on other code ({!matmul_coverage_view}), so its verdict
   is always its own. The raise sites in the schedule builders stay as the safety net for parameters
   replayed against a different lowering (fission recombination). *)
let matmul_coverage_witness ?fused_opt ?coalesced ~(opt : LL.optimized) ~(fused : bool)
    (site : matmul_site) : string option =
  let coverage =
    Result.bind (matmul_coverage_view ?fused_opt ~coalesced ~fused ~opt site)
      ~f:(fun (view, skip) ->
        companion_geometry ~site_syms:(matmul_site_chain site) ~skip
          ~expanded_zeros:(if site.m_zeroed then [ site.m_d ] else [])
          ~annotate:(fun _ -> [])
          view)
  in
  match coverage with
  | Ok _ -> None
  | Error why -> Some (Printf.sprintf "GPU matmul companion coverage (gh-521): %s" why)

(* {3 CPU companions under the fork-join model (gh-ocannl-1458, gh-ocannl-1609)}

   The C backends run each pool-parallel [Grid] loop as one synchronous dispatch joined before the
   next statement, and everything outside [Grid] loops once, on the calling thread
   ([Low_level.validate_parallel ~fork_join], which the cc compile path and the tuner's validation
   both pass). A companion nest beside a CPU sketch site therefore needs no alignment with the
   site's geometry: a serial companion runs once, after the site's dispatch joined, and a companion
   with a [Grid] loop of its own is its own dispatch. The GPU rule above ([companion_geometry]) is
   the one that needs alignment, because launch dimensions are kernel-global there.

   [cpu_companion_writes]: the companions a CPU sketch site leaves beside it — the GPU rule's demand
   ({!companion_demand}: materialized writes, the fused flavor's epilogue tail skipped, the site's
   own expanded zero excluded) — as their materialized writes, [None] when there are none. It scopes
   the policy exclusion of the CPU flavors whose site binds a hardware dimension
   ({!cpu_companion_exclusion}); it is no legality verdict. *)
let cpu_companion_writes ~(site_syms : (Idx.symbol * int) list) ~(skip : Idx.symbol list)
    ~(expanded_zeros : Ir.Tnode.t list) (opt : LL.optimized) : string option =
  match companion_demand ~site_syms ~skip ~expanded_zeros opt with
  | [] -> None
  | needs ->
      let plc = opt.LL.optimize_ctx.LL.placements in
      (* Node names deduplicated: a companion reduction's zero and its accumulation write one
         node. *)
      Some
        (Printf.sprintf "%d companion nest(s) writing materialized %s" (List.length needs)
           (String.concat ~sep:"; "
              (List.dedup_and_sort ~compare:String.compare
                 (List.map needs ~f:(materialized_writes ~plc)))))

(* The CPU companion geometry (gh-ocannl-1609, gh-ocannl-1843): the default CPU preset's own
   per-nest geometry for each companion nest — the [Grid] [Retype]s of [Sched.default_cpu] whose
   loop belongs to a statement of the companion demand. One hazard-proven loop per nest, or none: a
   companion the preset cannot prove stays serial, which the fork-join model admits. Gated at the
   configured work threshold ([cpu_schedule_min_work]), as the untuned default is: the threshold
   counts what the renderer's launch floor ([cc_grid_min_updates]) counts, so a companion too small
   to pay a fork/join keeps its serial code, and the cost model, which reads a [Grid] iteration as a
   resident block ([Cost_model.reuse_traffic]), prices a seed's companions as the default's own
   (ungated, a companion below the threshold charged a seed for a dispatch the default never makes,
   and [cost_model_selection]'s capacity pick went to the default).

   Sound for any site geometry on a fork-join renderer: the proof is over the companion's OWN
   iterations, on a statement the site's ops do not touch (they rewrite the site nest and the tiles
   they mint; the fused flavor's tail, which [Fuse_epilogue] moves, is [skip]ped), and statements
   are ordered by the joins. On [validate_parallel ~fork_join]'s side a write's only concurrent slot
   is its own dispatch (gh-ocannl-1843): the site's [Workgroup] lanes and [Grid] loops render
   serially or in the site's own dispatch, so every CPU flavor takes it — the all-serial ones (the
   packed Serial / Hoisted shapes, the scalar blocktile, the conv serial flavor), the whole-triple
   form beside its [Workgroup] lane at [m_nj], and the Grid shapes. *)
let cpu_companion_geometry ~(site_syms : (Idx.symbol * int) list) ~(skip : Idx.symbol list)
    ~(expanded_zeros : Ir.Tnode.t list) (opt : LL.optimized) : Sched.schedule =
  match companion_demand ~site_syms ~skip ~expanded_zeros opt with
  | [] -> []
  | needs ->
      let syms = List.concat_map needs ~f:nest_loop_syms in
      List.filter (Sched.default_cpu opt) ~f:(function
        | Sched.Retype { axis; ty = LL.Grid } -> List.mem syms axis ~equal:Idx.equal_symbol
        | _ -> false)

(* The matmul site's companion query, one spelling for the builder and the tree. *)
let matmul_cpu_companion_args ~(opt : LL.optimized) ~(fused : bool) (site : matmul_site) =
  ( matmul_site_chain site,
    (if fused then epilogue_tail_loop_syms ~target:site.m_d opt else []),
    if site.m_zeroed then [ site.m_d ] else [] )

let cpu_mma_companion_writes ~(opt : LL.optimized) ~(fused : bool) (site : matmul_site) :
    string option =
  let site_syms, skip, expanded_zeros = matmul_cpu_companion_args ~opt ~fused site in
  cpu_companion_writes ~site_syms ~skip ~expanded_zeros opt

let cpu_mma_companion_geometry ~(opt : LL.optimized) ~(fused : bool) (site : matmul_site) :
    Sched.schedule =
  let site_syms, skip, expanded_zeros = matmul_cpu_companion_args ~opt ~fused site in
  cpu_companion_geometry ~site_syms ~skip ~expanded_zeros opt

(* The policy exclusion of a CPU flavor whose site binds a hardware dimension, beside companions
   (gh-ocannl-1609). Before the fork-join validator (gh-ocannl-1458) such a flavor failed
   [validate_parallel] at every compile and the tree refuted it (gh-ocannl-1561); on the fork-join
   model it is valid — its companions take {!cpu_companion_geometry} (gh-ocannl-1843) — so it is
   [Excluded], a search-economy verdict a driver may lift, with [child] its payload. Companion-free
   sites are untouched. *)
let cpu_companion_exclusion ~what companions
    (child : unit -> ('l, exclusion_policy, 'a) Sspace.child) =
  match companions with
  | None -> child ()
  | Some c ->
      Sspace.Excluded
        {
          policy = Cpu_companions;
          witness =
            Printf.sprintf
              "CPU companions (gh-ocannl-1609): %s binds a hardware dimension beside %s; valid on \
               the fork-join model, excluded as search economy -- measured: no win (M4 Pro, see \
               ahrefs/ocannl#1609)"
              what c;
          payload = lazy (child ());
        }

(* Chain-position roles matching [matmul_site_chain]: row/column positions get the pipeline's
   geometry; batch positions stay [Serial] by default (serial loops above hardware loops are legal:
   hardware loops bind, not iterate) and become whole-loop [Grid] axes under the [sk_batch_grid]
   twins (gh-ocannl-643) — the row/column blocks keep grid slots 0 and 1, and the batch grid axes
   land on slots [>= 2], which fold onto the hardware [.z] dimension (see [Low_level]'s
   hardware-axis section comment). *)
let matmul_chain_roles (site : matmul_site) : [ `Batch | `Row | `Col ] list =
  List.map site.m_bo ~f:(fun _ -> `Batch)
  @ (`Row :: List.map site.m_bi ~f:(fun _ -> `Batch))
  @ [ `Col ]

(* One companion nest's schedule under the shared chain-position roles: the interior batch loops
   (the [`Batch] positions after the [`Row] one) are hoisted above the nest's own row loop with the
   same sequential adjacent [Swap]s as [batch_hoist_swaps] applies to the site nest, then each chain
   position gets its role's annotation. Emitted per companion because the swaps name the companion's
   own symbols; positional thread identity across nests is preserved because the permutation and the
   per-position geometry are functions of the role list alone (gh-ocannl-643). With batch positions
   unannotated the hoists are omitted: they would be dead reordering. Under [`Grid_inner]
   (gh-ocannl-728) the interior batch loops hoist only above the row's in-block remainder, between
   the two halves of the row's geometry ([row_parts]), as the site nest's do. *)
let companion_role_ops ~(roles : [ `Batch | `Row | `Col ] array)
    ~(annotate_role : [ `Batch | `Row | `Col ] -> Idx.symbol -> Sched.schedule)
    ~(row_parts : ?extent:int -> Idx.symbol -> row_parts) ~(layout : batch_layout)
    (cs : (Idx.symbol * int) list) : Sched.schedule =
  let row_pos =
    Option.map ~f:fst (Array.findi roles ~f:(fun _ r -> match r with `Row -> true | _ -> false))
  in
  let interior =
    List.filter_mapi cs ~f:(fun pos (s, _) ->
        match (roles.(pos), row_pos) with `Batch, Some r when pos > r -> Some s | _ -> None)
  in
  let annotations () =
    List.concat (List.mapi cs ~f:(fun pos (s, _) -> annotate_role roles.(pos) s))
  in
  match (layout, row_pos) with
  | `Serial, _ | _, None -> annotations ()
  | `Grid, Some r -> hoist_above ~outer:(fst (List.nth_exn cs r)) interior @ annotations ()
  | `Grid_inner, Some _ ->
      List.concat
        (List.mapi cs ~f:(fun pos (s, extent) ->
             match roles.(pos) with
             | `Row ->
                 let rp = row_parts ?extent:(Some extent) s in
                 rp.rp_block @ hoist_above ~outer:rp.rp_inner interior @ rp.rp_rest
             | role -> annotate_role role s))

(* The batch loops of a site, in [matmul_site_chain] order (outer batch loops, then the interior
   ones the pipelines hoist above the row loop — the final nest order). *)
let matmul_batch_loops (site : matmul_site) : (Idx.symbol * int) list = site.m_bo @ site.m_bi

(* {3 The launch geometry a seed will have (gh-ocannl-709)}

   A GPU candidate's grid and workgroup extents are decided by the parameters, so the seeder can
   predict them and consult the SAME cap reading the pre-driver gate uses
   ([Schedule.launch_geometry_excess], whose rows are the device's per-dimension limits). What the
   seeder adds is only the prediction; before gh-ocannl-709 it also carried its own copy of one cap
   (the [.z] fold's), which is how the other four dimensions could only be learned one wasted
   compile at a time. *)

(* Seeding uses [hardware_limits.max_grid_yz] when advertised, as every GPU backend does (Metal
   since gh-ocannl-3155). The fallback, for a limits record that leaves it out, is for both
   dimensions CUDA's cap, at or below the HIP caps seen so far. The [.x] and per-axis work-item
   limits pass through unchanged, including when absent. *)
let max_grid_fold_extent = 65535

(* The limits a SEED is judged against: the backend's own, with an unadvertised grid cap saturated
   to the conservative fallback. The gate deliberately does not do this — there, an unadvertised cap
   is genuinely no cap. *)
let seeding_limits (limits : Ir.Device_description.hardware_limits) :
    Ir.Device_description.hardware_limits =
  {
    limits with
    Ir.Device_description.max_grid_yz =
      Some (Option.value limits.Ir.Device_description.max_grid_yz ~default:max_grid_fold_extent);
  }

(* The launch geometry of a nest whose hardware-annotated loops have these extents in NEST order
   (outermost first): the slot rule's one owner, [Sched.launch_geometry_of_nests] (shared with the
   default annotators' lane plans, gh-ocannl-1133), for a single nest. A fold whose product
   overflows predicts the largest [.z] extent there is, which every capped device refuses. *)
let predicted_launch_geometry ~(grid : int list) ~(block : int list) : Sched.launch_geometry =
  match Sched.launch_geometry_of_nests [ (grid, block) ] with
  | Some geometry -> geometry
  | None ->
      {
        (Option.value_exn (Sched.launch_geometry_of_nests [ ([], block) ])) with
        Sched.lg_grid_x = Some (Sched.slot_max [ grid ] 0);
        lg_grid_y = Some (Sched.slot_max [ grid ] 1);
        lg_grid_z = Some Int.max_value;
      }

(* Why a device refuses this predicted geometry, phrased as the seed's refutation witness: the same
   sentence [Schedule.check_hardware_limits_classified] would put in its decline, so a refutation
   log and a decline log read alike. *)
let launch_geometry_refutation ~(limits : Ir.Device_description.hardware_limits)
    (geom : Sched.launch_geometry) : string option =
  Option.map
    (Sched.launch_geometry_excess ~limits:(seeding_limits limits) geom)
    ~f:(fun x -> "the candidate " ^ x.Sched.lx_phrase)

(* Whether the [sk_batch_grid] twins are worth a decision level for this site: there are batch loops
   to spread, and their product is more than one block. A STRUCTURAL question only — whether the
   product fits the device's [.z] dimension is the launch predicate's business, and asking it here
   too is what gh-ocannl-709 found: the one dimension of five that seeding pre-filtered, in its own
   hand-written encoding of a cap the gate already held. The level now appears on every batched
   site, and an over-cap fold is refuted leaf by leaf with the gate's own sentence — the same
   treatment as the other four dimensions, and a reason where there used to be an absence. *)
let batch_grid_twin_ok (site : matmul_site) : bool =
  let product = List.fold (matmul_batch_loops site) ~init:1 ~f:(fun acc (_, n) -> acc * n) in
  (not (List.is_empty (matmul_batch_loops site))) && product >= 2

(* The launch geometry a GPU matmul sketch will have, from the parameters alone. Grid loops in nest
   order: the batch loops the [sk_batch_grid] twins retype (outermost), then the row-block loop,
   then the column-block loop — so the row blocks bind [.y] and the batch product folds onto [.z];
   under [sk_batch_inner] the interior batch loops sit between the row and column blocks instead,
   binding [.y] while the row blocks fold with the outer batch onto [.z]. Workgroup loops: the
   register splits [i_w] then [j_w] for the blocktile pipeline (so [bn/tn] binds [.x] and [bm/tm]
   binds [.y]), the tensorization lane for the mma pipeline, whose column block IS the lane width,
   under the loop of the warps that divide its rows, if several do (gh-ocannl-3107). Parameters that
   name no block geometry — every CPU pipeline — predict nothing: the C backends render annotated
   loops serially and have no launch to bound. *)
(* gh-ocannl-1842: 16-byte stride padding for GPU scalar blocktile shared tiles whose row stride is
   a multiple of 32 bytes (bank-conflicting on 32-bank x 4B CUDA/HIP shared memory). Padding by 16
   bytes (+4 f32, +8 f16/bf16, +16 fp8, +2 f64) keeps every row 16-byte aligned for [LDS.128]
   while shifting consecutive rows by 4 banks, unlocking coalesced source-minor staging copies
   without 8-way/16-way shared-store conflicts. *)
let gpu_stage_bank_pad_stride ~prec minor_extent =
  let elem_bytes = Ir.Ops.prec_in_bytes prec in
  if
    elem_bytes > 0 && elem_bytes <= 8
    && 16 % elem_bytes = 0
    && minor_extent >= 2
    && minor_extent * elem_bytes % 32 = 0
  then Some (minor_extent + (16 / elem_bytes))
  else None

let gpu_stage_padded_minor ~prec ~no_bank_pad minor_extent =
  if no_bank_pad then minor_extent
  else Option.value (gpu_stage_bank_pad_stride ~prec minor_extent) ~default:minor_extent

(* gh-ocannl-2518 / gh-ocannl-2576: one device must both saturate padded residency and gain enough
   resident workgroups to justify timing the unpadded sibling. At fixed workgroup size the relative
   gain in resident warps is the same. Keep integrated devices' full menu: the discrete measurements
   do not cover their memory path. *)
let bank_pad_drops_residency_tier ~(limits : Ir.Device_description.hardware_limits) ~grid_blocks
    ~wg_threads ~unpadded_bytes ~padded_bytes ~min_gain : bool =
  if padded_bytes <= unpadded_bytes || unpadded_bytes <= 0 || wg_threads <= 0 || grid_blocks <= 0
  then false
  else
    List.exists limits.workgroup_residency ~f:(fun mp ->
        let blocks_for bytes =
          Ir.Device_description.resident_blocks_per_mp ?simdgroup_width:limits.simdgroup_width
            ~workgroup_bytes:bytes ~wg_threads mp
        in
        match (blocks_for unpadded_bytes, blocks_for padded_bytes) with
        | Some res_unpadded, Some res_padded ->
            let blocks_per_mp = grid_blocks / mp.mp_count in
            res_padded > 0 && res_padded < res_unpadded
            && (blocks_per_mp > res_padded
               || (blocks_per_mp = res_padded && grid_blocks % mp.mp_count > 0))
            && (mp.mp_integrated
               || Float.(of_int Int.(res_unpadded - res_padded) / of_int res_padded >= min_gain))
        | _ -> false)

(* gh-ocannl-1842 / gh-ocannl-2516: when a GPU scalar blocktile has [bk < bn/tn] dividing [bn/tn]
   (e.g. 64x64x8/4x4 on qkv / outproj / standard matmuls: wg_x=16, bk=8), split the column workgroup
   axis into [(wg_x / bk, bk)] so hardware slot 0 (.x) has width [bk] and [Schedule.Stage]'s dense
   copy folds all three workgroup axes onto the tile with full thread participation and zero
   idle-lane [if (tx < bk)] / [if (ty < bk)] guards. The divisibility check [bm % (wg_y * factor) =
   0 && bn % (wg_y * factor) = 0] ensures that after slot 0 divides [k_i] (extent [bk]), the two
   remaining workgroup slots (widths [factor = wg_x / bk] and [wg_y]) divide the remaining spatial
   tile axis of both operands ([bm] on A and [bn] on B) evenly so both dense copies partition
   without guards. The cost model's explicit workgroup-barrier term separates 32-barrier [64x64x8]
   from larger-[bk] [coal-k] schedules without leaving multi-axis sites artificially guarded. *)
let gpu_blocktile_split_wg_x ~bm ~bn ~bk ~tm ~tn =
  if tm > 0 && tn > 0 && bk > 0 then
    let wg_y = bm / tm and wg_x = bn / tn in
    bk < wg_x
    && wg_x % bk = 0
    &&
    let factor = wg_x / bk in
    bm % (wg_y * factor) = 0 && bn % (wg_y * factor) = 0
  else false

let matmul_launch_geometry (site : matmul_site) (p : sketch_params) : Sched.launch_geometry =
  if not (p.sk_gpu && p.sk_bm > 0 && p.sk_bn > 0) then Sched.unknown_launch_geometry
  else
    let rows = blocks_of site.m_ni p.sk_bm and cols = blocks_of site.m_nj p.sk_bn in
    let grid =
      match batch_layout_of p with
      | `Serial -> [ rows; cols ]
      | `Grid -> List.map (matmul_batch_loops site) ~f:snd @ [ rows; cols ]
      | `Grid_inner -> List.map site.m_bo ~f:snd @ (rows :: List.map site.m_bi ~f:snd) @ [ cols ]
    in
    let block =
      if p.sk_mma then if p.sk_warps > 1 then [ p.sk_warps; p.sk_simd ] else [ p.sk_simd ]
      else if p.sk_tm > 0 && p.sk_tn > 0 then
        let wg_y = p.sk_bm / p.sk_tm and wg_x = p.sk_bn / p.sk_tn in
        if gpu_blocktile_split_wg_x ~bm:p.sk_bm ~bn:p.sk_bn ~bk:p.sk_bk ~tm:p.sk_tm ~tn:p.sk_tn then
          [ wg_y; wg_x / p.sk_bk; p.sk_bk ]
        else [ wg_y; wg_x ]
      else []
    in
    predicted_launch_geometry ~grid ~block

(* The launch geometry a GPU convolution sketch will have. The outer output loops are [Grid] in nest
   order; the blocked flavor appends its row-block loop, making those blocks the innermost grid
   coordinate ([.x]) and folding any excess outer coordinates onto [.z]. The tensorization lane is
   the pipeline's only [Workgroup] loop. As for the matmul prediction above, CPU parameters name no
   device launch and therefore predict nothing. *)
let conv_launch_geometry (site : conv_site) (p : sketch_params) : Sched.launch_geometry =
  if not p.sk_gpu then Sched.unknown_launch_geometry
  else
    let grid =
      List.map site.c_outer ~f:snd @ if p.sk_bm > 0 then [ blocks_of site.c_nrow p.sk_bm ] else []
    in
    predicted_launch_geometry ~grid ~block:[ p.sk_simd ]

(* The site nest's own batch geometry under [sk_batch_grid]: whole-loop [Grid] retypes of the batch
   loops (the hoists below have placed them). *)
let site_batch_ops ~(layout : batch_layout) (site : matmul_site) : Sched.schedule =
  match layout with
  | `Serial -> []
  | `Grid | `Grid_inner ->
      List.map (matmul_batch_loops site) ~f:(fun (g, _) -> Sched.Retype { axis = g; ty = LL.Grid })

(* Hoist interior batch loops above the [m_i] loop (gh-ocannl-528), making the [i x j x k]
   micro-kernel perfectly nested for the splits, sinks and [Tensorize] below. Sequential adjacent
   [Swap]s: after each, [m_i] is directly above the next interior batch loop. *)
let batch_hoist_swaps (site : matmul_site) : Sched.schedule =
  hoist_above ~outer:site.m_i (List.map site.m_bi ~f:fst)

(* The GPU pipelines' interior-batch hoists, split around the row's block split [sp_i] whose
   in-block remainder is [i_i]: [(before, after)]. Every layout but [`Grid_inner] hoists above [m_i]
   before any split; [`Grid_inner] (gh-ocannl-728) hoists above [i_i] right after [sp_i], leaving
   the interior batch loops between the row blocks and the column blocks. *)
let row_hoists ~(layout : batch_layout) (site : matmul_site) ~(i_i : Idx.symbol) :
    Sched.schedule * Sched.schedule =
  match layout with
  | `Grid_inner -> ([], hoist_above ~outer:i_i (List.map site.m_bi ~f:fst))
  | `Serial | `Grid -> (batch_hoist_swaps site, [])

(* The k-block loops of a pipeline, in nest order (gh-ocannl-683): the site's outer contraction
   loops followed by the loop the pipeline's own k-split minted ([k_o], or nothing for the unsplit
   whole-[m_k] forms). A multi-axis contraction is a k-loop lowering has already split, so wherever
   a pipeline names "the k-block loop" — the loops the output roles sink below, the anchor the
   staged tiles reload at, the loop the accumulator is privatized over (the OUTERMOST block loop, so
   the private tile stays resident across the whole reduction) — it names this list. Empty [m_ko]
   makes it exactly [k_o], so single-axis sites keep byte-identical schedules. *)
let k_blocks (site : matmul_site) (k_o : Idx.symbol list) : Idx.symbol list =
  List.map site.m_ko ~f:fst @ k_o

(* How a refutation names the extent a tile's k-extent is judged against (gh-ocannl-683). Only the
   INNERMOST contraction loop's extent [m_nk] takes part in the divisibility gates — the outer
   contraction loops are k-block loops the pipeline inherits already split ([k_blocks]) — so on a
   multi-axis site a bare "k=32" reads as the site's whole contraction and misleads anyone reading
   refutation logs or {!Ir.Schedule_space.refutations}: attention's out projection has [m_nk = 32]
   over a total K of 256. Single-axis sites render "k=%d" exactly as before, which the sketch
   goldens quote. *)
let k_extent_label (site : matmul_site) : string =
  if List.is_empty site.m_ko then Printf.sprintf "k=%d" site.m_nk
  else
    Printf.sprintf "innermost contraction extent k=%d (of K=%d over %d loops)" site.m_nk
      (List.fold site.m_ko ~init:site.m_nk ~f:(fun acc (_, n) -> acc * n))
      (1 + List.length site.m_ko)
