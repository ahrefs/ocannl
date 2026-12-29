(** {1 The sketch families: site detection and seed construction}

    The structured half of the autotuner's candidate space (gh-ocannl-580), factored out of
    {!Autotune_core}'s search harness: recognizing a matmul or convolution micro-kernel in a
    lowering, the composed schedule pipelines those sites parameterize ({!sketch_params}), and the
    refinement trees ({!Ir.Schedule_space.tree}) whose leaves {e are} the seed lists. Nothing here
    times, compiles or caches a candidate — the construction reads the site types, the backend's
    facts, limits and capabilities, a few configuration keys, and the {!Ir.Schedule},
    {!Ir.Schedule_space}, {!Ir.Register_tile} and {!Ir.Cost_model} helpers, so it is reviewable, and
    extensible, in isolation from the beam search that consumes it.

    {!sketch_seed_params} composes the families (the matmul tree's leaves, else the conv seeds
    crossed with their epilogue-fusion twins) into the seed list the search actually enumerates.

    Its interface bounds the construction contracts consumed by the search harness: [autotune.ml]
    {e includes} this module, so those contracts are in scope unqualified, and [autotune.mli]
    selects the public search and inspection API. Site detection and capability gates
    ([Sketch_sites]), batch/companion/zero/launch geometry ([Sketch_geometry]), and schedule
    builders ([Sketch_builders]) live in private modules included below; the refinement trees,
    seeding, census, lifts and traffic floors remain in this file. *)

open Base
include Sketch_sites
include Sketch_geometry
include Sketch_builders
module Sched = Ir.Schedule
module Sspace = Ir.Schedule_space
module LL = Ir.Low_level
module Idx = Ir.Indexing

(** {2 The matmul family tree's decisions}

    What a commitment on the matmul family tree {e is} (gh-ocannl-591). Every level's choices are
    values of {!Family_decision.t}, so a consumer that reads a decision back off a path — the
    certain-traffic floor {!sketch_path_traffic_floor}, the lattice lift {!lift_geometry_lattice},
    the tests, the enablement ranking to come — matches on data. The display strings are
    {!Family_decision.to_label}, a rendering of the datum and nothing else: rewording one moves what
    a log or a golden prints and cannot change what any consumer computes, which is the property the
    strings-plus-[Scanf] protocol did not have (a reworded geometry label silently made every scan
    arm fall through, zeroing the floor's increment on every path — a sound bound, so nothing
    raised).

    The level name ({!Family_decision.level}) is likewise derived from the decision, so a node's
    level and its children's identities cannot drift apart, and renaming a level is a rendering
    change too. *)

module Family_decision = struct
  type geometry = { g_bm : int; g_bn : int; g_bk : int; g_tm : int; g_tn : int; g_warps : int }
  (** A tile geometry as committed by a [geometry] level. Which fields are meaningful is the
      constructor's business ({!geometry_choice}), so the zero-encodings that the shared shape
      carries are read only where they mean something:

      - [g_bm], [g_bk]: the row and depth blocks, always meaningful.
      - [g_bn]: the column block; [0] in {!Cpu_packed} encodes the unsplit full column extent, and
        in {!Gpu_mma} it is pinned at the mma lane width.
      - [g_tm], [g_tn]: the per-thread tile of {!Gpu_blocktile}; [0] elsewhere.
      - [g_warps]: the warps dividing the rows of a {!Gpu_mma} block; [1] elsewhere.

      [g_bk = 0] in {!Gpu_mma} is the unstaged full-K block — the one distinction the traffic floor
      turns on, since an unstaged geometry reads its operands in place and stages nothing. *)

  (** How a [geometry] level was committed. The five forms are the five curated menus (plus the
      lattice branch), and they are distinct constructors rather than one shape because what a
      completion below them stages differs: the GPU pipelines stage both operand tiles in workgroup
      memory, the CPU packed shapes pack panels whose traffic depends on the packing shape above,
      and the CPU blocktile stages nothing. *)
  type geometry_choice =
    | Gpu_blocktile of geometry
        (** The GPU scalar blocktile menu: both operand tiles are staged in kernel. *)
    | Gpu_mma of geometry
        (** The GPU tensorized menu: [g_bk > 0] stages both operand tiles in kernel, [g_bk = 0] is
            the unstaged full-K block. *)
    | Cpu_blocktile of int  (** The CPU blocktile menu's single block size (bm = bn = bk). *)
    | Cpu_packed of geometry
        (** The CPU packed-composition menu; what it costs depends on the {!Packing_shape} above it.
        *)
    | Lattice
        (** The staged tile-size lattice beyond the curated menu (gh-ocannl-514 phase 5), excluded
            by default and lifted by {!lift_geometry_lattice}. Its own axes commit as
            {!Lattice_box}. *)

  (** One committed decision of the matmul family tree. Each constructor belongs to exactly one
      level ({!level}) and carries the whole identity of the commitment — no consumer needs the
      level name, or the label, to know what was decided. *)
  type t =
    | Family of [ `Matmul | `Conv ]
        (** The combined view's root ({!sketch_family_tree}, gh-ocannl-1488): which family the
            site's own shape admits, the other refuted with the witness of why. A per-family tree
            ({!matmul_family_tree}, {!conv_family_tree}) carries no such level. *)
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
        (** One binary interval refinement of a lattice axis: the value range still open below this
            commitment, [lb_lo = lb_hi] at a singleton. Boxes are priced at [lb_lo], their most
            favorable corner. *)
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
            one, so a site with a single affordable width keeps its pre-level leaf list. *)
    | Conv_leg of [ `Cpu | `Gpu ]
        (** The conv family's route (gh-ocannl-697): the CPU register-tiled implicit-GEMM pipeline
            or the GPU staged one; the leg the backend kind does not take is refuted. *)
    | Conv_shape of [ `Serial | `Grid | `Row_block of int ]
        (** The CPU conv pipeline's flavor: serial, Grid-parallel, or the row split into panels of
            that many rows (gh-ocannl-500). *)
    | Conv_staging of [ `Plain | `Pipelined ]
        (** The GPU conv pipeline's staging: single-copy tiles, or rotating copies whose depth the
            [twin] level below each geometry commits (gh-ocannl-487). Above the geometry, so the
            leaves keep the flat list's order (every plain geometry, then the depth twins). *)
    | Conv_rows of int
        (** The GPU conv geometry: the GEMM row blocked into Grid blocks of that many rows, [0] the
            whole (intrinsic-tile padded) extent. Column and reduction stay whole-extent, padded to
            the intrinsic tile — a site-wide property, not a decision. *)

  type path = (string * t) list
  (** The path a consumer reads: {!Ir.Schedule_space}'s [(level, decision)] vector at this label
      type. The level string is display; the decision is the identity. *)

  (* The decisions are pure data — variants over ints — and the [autotune] library derives no
     equality (its only ppx is [ppx_sexp_conv]), so structural [Poly] equality IS the intended
     equality here (no floats, no functions, no abstract payloads). *)

  (** Two decisions are the same commitment. *)
  let equal (a : t) (b : t) = Poly.equal a b

  (** The level a decision belongs to — the name {!Ir.Schedule_space.Choice} carries. Derived, so
      the tree cannot mint a node whose level disagrees with its children's decisions. *)
  let level = function
    | Family _ -> "family"
    | Fusion _ -> "fusion"
    | Pipeline _ -> "pipeline"
    | Batch _ -> "batch"
    | Packing _ -> "packing"
    | Geometry _ -> "geometry"
    | Lattice_box { lb_axis = `Bm; _ } -> "bm"
    | Lattice_box { lb_axis = `Bk; _ } -> "bk"
    | Twin _ -> "twin"
    | Tensorized_form _ -> "tensorized-form"
    | Row_block _ -> "row-block"
    | Packing_shape _ -> "packing-shape"
    | Register_tile _ -> "register-tile"
    | Conv_leg _ -> "conv-leg"
    | Conv_shape _ -> "conv-shape"
    | Conv_staging _ -> "conv-staging"
    | Conv_rows _ -> "conv-rows"

  (** The display rendering — for logs, decline reports and goldens. Nothing reads it back. *)
  let to_label =
    let geom { g_bm; g_bn; g_bk; g_tm; g_tn; _ } =
      Printf.sprintf "bm%d bn%d bk%d tm%d tn%d" g_bm g_bn g_bk g_tm g_tn
    in
    let geom3 { g_bm; g_bn; g_bk; _ } = Printf.sprintf "bm%d bn%d bk%d" g_bm g_bn g_bk in
    function
    | Family `Matmul -> "matmul"
    | Family `Conv -> "conv"
    | Fusion `Unfused -> "unfused"
    | Fusion `Fused -> "fused"
    | Pipeline `Blocktile -> "blocktile"
    | Pipeline `Tensorized -> "tensorized"
    | Batch `Serial -> "batch-serial"
    | Batch `Grid -> "batch-grid"
    | Batch `Grid_inner -> "batch-grid-inner"
    | Packing `In_kernel -> "in-kernel"
    | Packing `Hoisted -> "hoisted"
    | Geometry (Gpu_blocktile g) -> geom g
    | Geometry (Gpu_mma g) ->
        geom3 g ^ if g.g_warps = 1 then "" else Printf.sprintf " warps%d" g.g_warps
    | Geometry (Cpu_blocktile b) -> Printf.sprintf "b%d" b
    | Geometry (Cpu_packed g) -> geom3 g
    | Geometry Lattice -> "lattice"
    | Lattice_box { lb_axis; lb_lo; lb_hi } ->
        let axis = match lb_axis with `Bm -> "bm" | `Bk -> "bk" in
        if lb_lo = lb_hi then Printf.sprintf "%s=%d" axis lb_lo
        else Printf.sprintf "%s %d..%d" axis lb_lo lb_hi
    | Twin `Plain -> "plain"
    | Twin `Swizzled -> "swizzled"
    | Twin (`Depth d) -> Printf.sprintf "depth%d" d
    | Twin `No_bank_pad -> "nopad"
    | Tensorized_form `Whole_triple -> "whole-triple"
    | Tensorized_form `Packed -> "packed"
    | Row_block bm -> Printf.sprintf "bm%d" bm
    | Packing_shape `Serial -> "serial"
    | Packing_shape `Hoisted -> "hoisted"
    | Packing_shape `Hoisted_grid -> "hoisted-grid"
    | Packing_shape `Hoisted_grid_pack_rest -> "hoisted-grid-pack-rest"
    | Packing_shape `Grid_pack_rest -> "grid-pack-rest"
    | Packing_shape `Grid -> "grid"
    | Register_tile None -> "auto"
    | Register_tile (Some t) -> Ir.Register_tile.to_string t
    | Conv_leg `Cpu -> "cpu"
    | Conv_leg `Gpu -> "gpu"
    | Conv_shape `Serial -> "serial"
    | Conv_shape `Grid -> "grid"
    | Conv_shape (`Row_block bm) -> Printf.sprintf "bm%d" bm
    | Conv_staging `Plain -> "plain"
    | Conv_staging `Pipelined -> "pipelined"
    | Conv_rows 0 -> "rows-whole"
    | Conv_rows bm -> Printf.sprintf "rows-bm%d" bm

  (** A decision path as ["level=label > …"], for logs and reports. *)
  let render_path (path : path) = Sspace.render_path ~label:to_label path
end

type family_tree = (Family_decision.t, exclusion_policy, sketch_params) Sspace.tree
(** The matmul family's trees and children at the decision label type. *)

type family_child = (Family_decision.t, exclusion_policy, sketch_params) Sspace.child

(* Every [Choice] node of the family tree. The level name is derived from the children's decisions —
   all children of one node commit the same level — so a node's level and its children's identities
   cannot drift apart (gh-ocannl-591). *)
let decided_choice (children : (Family_decision.t * family_child) list) : family_tree =
  match children with
  | [] -> invalid_arg "Sketch_families.decided_choice: a decision level with no children"
  | (d, _) :: _ -> Sspace.Choice { level = Family_decision.level d; children }

(* The matmul family as a refinement tree (gh-ocannl-514 phase 1): the hand-written seed
   enumeration factored into decision levels — pipeline, then per-pipeline shape/geometry levels,
   twins as their own level — with the seed list recovered as the tree's {!Sspace.leaves}, in the
   exact order the flat enumeration produced (enumeration order reaches candidate timing order and
   dedup keep-first, so the factoring must preserve it; levels therefore appear in emission order,
   e.g. the packing shape ABOVE its geometries). Children domains depend on earlier commitments —
   a packing shape constrains which geometries remain, a twin exists only for staged geometries —
   which is what makes this a tree of staged choices rather than a product of independent domains.
   Subtrees are lazy so a future fathom (phase 4) can prune a choice without forcing what is below
   it; a choice whose every child was filtered out is an infeasible node with no leaves. Pinned by
   test/operations/sketch_family_tree.ml against the pre-factoring golden. *)
(* CPU Grid shapes render on the pool only when the configuration allows it: an explicit
   [cc_parallel_grid=none] or [cc_parallel_chunks=1] makes [C_syntax.collect_parallel_grid]
   deterministically collect nothing, so the candidate runs serially under a Grid label. Only the
   explicit settings are mirrored here, read through the renderer's own parse — [auto] resolves
   through the backend's compiler probe and pool sizing, which stay render-settled (the same
   seeding-vs-builder boundary as companion coverage). Malformed values propagate from the
   renderer's parse rather than being swallowed into [None] (gh-ocannl-2920). *)
let cpu_grid_rendering_disabled =
  lazy
    (match Ir.Grid_policy.explicit_parallel_grid () with
    | Some `None ->
        Some
          "cc_parallel_grid=none: Grid loops render serially, the shape would time under a Grid \
           label"
    | Some (`Dispatch | `Openmp) | None -> (
        match Ir.Grid_policy.explicit_parallel_chunks () with
        | Some 1 ->
            Some
              "cc_parallel_chunks=1: a single chunk renders serially, the shape would time under a \
               Grid label"
        | Some _ | None -> None))

(* gh-ocannl-514 phase 5: the witness marking the tile-size lattice branches beyond the curated
   geometry menus. [leaves] (the tuner's seed lists) never enumerate an [Excluded] branch, so the
   lattice exists in the space without changing what is timed; [lift_geometry_lattice] (config
   [model_default_geometry_lattice]) is the driver's lift. *)
let geometry_lattice_witness =
  "beyond the curated menu (search economy): the staged tile-size lattice; config \
   model_default_geometry_lattice lifts it for the model-argmin search"

(* Binary interval refinement over a sorted axis menu (gh-ocannl-514 phase 5): interior choices
   split the value range in half — boxes labelled "<axis> <lo>..<hi>", singletons "<axis>=<v>" — and
   [box_verdict lo hi] judges a box by its extreme corners before it is built (a cap monotone in the
   axis refutes the whole box from its most favorable corner: the issue's "a tile-size interval
   whose minimum footprint exceeds shared memory refutes the whole box"). Subtrees stay lazy, so a
   refuted (or, during search, fathomed) half is never expanded — the property that makes searching
   the full lattice logarithmic-effective rather than enumerative. *)
let interval_axis ~(axis : [ `Bm | `Bk ]) ~(values : int array)
    ~(box_verdict : int -> int -> string option) ~(singleton : int -> family_child) : family_tree =
  let label lo hi =
    Family_decision.Lattice_box { lb_axis = axis; lb_lo = values.(lo); lb_hi = values.(hi) }
  in
  let rec child lo hi =
    match box_verdict values.(lo) values.(hi) with
    | Some w -> Sspace.Refuted w
    | None when lo = hi -> singleton values.(lo)
    | None -> Sspace.Child (lazy (split lo hi))
  and split lo hi =
    let mid = (lo + hi) / 2 in
    decided_choice [ (label lo mid, child lo mid); (label (mid + 1) hi, child (mid + 1) hi) ]
  in
  match Array.length values with
  | 0 -> invalid_arg "Autotune.interval_axis: empty axis"
  | 1 -> decided_choice [ (label 0 0, child 0 0) ]
  | n -> split 0 (n - 1)

let divides c n = c <= n && n % c = 0

let default_sketch_params =
  {
    sk_gpu = false;
    sk_mma = false;
    sk_simd = 0;
    sk_warps = 1;
    sk_bm = 0;
    sk_bn = 0;
    sk_bk = 0;
    sk_tm = 0;
    sk_tn = 0;
    sk_hoist = false;
    sk_grid = false;
    sk_pack_rest = false;
    sk_conv = false;
    sk_epilogue = false;
    sk_swizzle = None;
    sk_depth = 1;
    sk_batch_grid = false;
    sk_batch_inner = false;
    sk_coalesce = None;
    sk_pack_prec = None;
    sk_tile = None;
    sk_no_bank_pad = false;
  }

(* [subt] defers subtree construction into the child's lazy: verdicts are decided at parent
   construction (fathoming needs them without expansion), subtrees are not. *)
let subt t = Sspace.Child (lazy (t ()))

(* The register-tile level (gh-ocannl-619 for the matmul family; gh-ocannl-697 for conv): every CPU
   tensorized leaf is twinned with the geometries {!Ir.Register_tile.alternatives} proposes for ITS
   micro-kernel extents at the register tiling's compute precision, "auto" (the renderer's own
   choice) first, so a site with no alternative keeps its pre-level leaf. Under
   [autotune_register_tile_rm_twin] the level also carries {!Ir.Register_tile.rm_twin}
   (gh-ocannl-947). *)
let make_register_tile_leaf ~(limits : Ir.Device_description.hardware_limits) ~comp_prec ~leaf ~dims
    : sketch_params -> family_child =
  let rm_twin_seeded = Utils.registered_flag ~arg_name:"autotune_register_tile_rm_twin" in
  let file = limits.Ir.Device_description.simd_vector in
  let elt_bytes = max 1 (Ir.Ops.prec_in_bytes comp_prec) in
  fun (p : sketch_params) ->
    let m, n = dims p in
    match
      Ir.Register_tile.alternatives ~file ~elt_bytes ~m ~n
      @
      if rm_twin_seeded then Option.to_list (Ir.Register_tile.rm_twin ~file ~elt_bytes ~m ~n)
      else []
    with
    | [] -> leaf p
    | alts ->
        subt (fun () ->
            decided_choice
              ((Family_decision.Register_tile None, leaf p)
              :: List.map alts ~f:(fun t ->
                  (Family_decision.Register_tile (Some t), leaf { p with sk_tile = Some t }))))

(* Shared GPU tensorized workgroup-memory floor ({!Sched.kernel_workgroup_bytes}): charges
   [depth]-fold cooperative operand tiles when [staged_dims = Some (m, n, k)], the [m x n]
   pad-masked accumulator fragment when [masked_fragment] holds on a staged geometry, the per-kernel
   tile-MMA scratch of [(d_prec, a_prec, b_prec)] on staged and unstaged completions alike
   (gh-ocannl-1530), and any [shared_target] from epilogue fusion. Staged dimensions are passed
   explicitly so conv's [sk_bk = 0] (dividing extent, still staged) is never confused with matmul's
   [bk = 0] (unstaged). *)
let gpu_mma_workgroup_memory_witness ~(limits : Ir.Device_description.hardware_limits) ~capabilities
    ~workgroup_threads ~a_prec ~b_prec ~d_prec ~shared_target ~staged_dims ~masked_fragment ~depth
    ~format_witness =
  match limits.Ir.Device_description.max_workgroup_memory_bytes with
  | None -> None
  | Some cap ->
      let operand_tiles =
        match staged_dims with
        | Some (m, n, k) ->
            [
              depth * m * k * Ir.Ops.prec_in_bytes a_prec;
              depth * k * n * Ir.Ops.prec_in_bytes b_prec;
            ]
        | None -> []
      in
      let masked_arrays =
        match (staged_dims, masked_fragment) with
        | Some (m, n, _), true -> [ m * n * Ir.Ops.prec_in_bytes d_prec ]
        | _ -> []
      in
      let charge ~mma_triples =
        Sched.kernel_workgroup_bytes ~capabilities ~workgroup_threads
          ~arrays:(operand_tiles @ masked_arrays @ shared_target)
          ~mma_triples
      in
      let bytes = charge ~mma_triples:[ (d_prec, a_prec, b_prec) ] in
      if bytes > cap then
        let scratch = bytes - charge ~mma_triples:[] in
        Some
          (format_witness ~staged:(Option.is_some staged_dims) ~bytes ~depth ~scratch ~masked_arrays
             ~shared_target ~cap)
      else None

(* Shared GPU software-pipelined depth-twin judgment (gh-ocannl-487): enforces
   [1..Sched.max_pipeline_depth], the multiplied workgroup-memory floor, optional caller-specific
   exclusions, and the 4-byte async element floor (Codex P2 on PR #317). Callers supply their own
   async witness wording and whether [mk_twin d] is checked for a launch [Refuted] before applying
   exclusions (conv checks it eagerly; matmul keeps [mk_twin d] lazy inside exclusion payloads). *)
let judge_depth_twins ?(extra_exclusion = fun () -> None) ~memory_witness ~a_prec ~b_prec
    ~async_floor_witness ~refute_twin_before_exclude ~mk_twin depths =
  let async_narrow = Ir.Ops.prec_in_bytes a_prec < 4 || Ir.Ops.prec_in_bytes b_prec < 4 in
  List.map depths ~f:(fun d ->
      ( Family_decision.Twin (`Depth d),
        if d < 1 || d > Sched.max_pipeline_depth then
          (* The capability list is advisory; the implemented range is [Schedule.apply_stage]'s —
             the wait-all emission has single-step lookahead, deeper pipelines need
             commit_group/wait_group N. *)
          Sspace.Refuted
            (Printf.sprintf
               "pipeline depth %d is outside the implemented range 1..%d (Schedule.apply_stage)" d
               Sched.max_pipeline_depth)
        else
          match memory_witness ~depth:d with
          | Some w ->
              (* Legality beats policy: the multiplied footprint refutes before the measured-cost
                 exclusions apply. *)
              Sspace.Refuted w
          | None ->
              let check_exclusions payload =
                let after_async () =
                  if async_narrow then
                    Sspace.Excluded
                      { policy = Async_element_width; witness = async_floor_witness; payload }
                  else Lazy.force payload
                in
                match extra_exclusion () with
                | Some (policy, witness) ->
                    Sspace.Excluded { policy; witness; payload = lazy (after_async ()) }
                | None -> after_async ()
              in
              if refute_twin_before_exclude then
                match mk_twin d with
                | Sspace.Refuted _ as refuted -> refuted
                | twin -> check_exclusions (lazy twin)
              else check_exclusions (lazy (mk_twin d)) ))

(* The first failing conjunct is the witness: a refutation names the one constraint whose violation
   already refutes every completion, not the whole gate. *)
let refute_unless (conds : (bool * string) list) (ok : unit -> family_child) : family_child =
  match List.find conds ~f:(fun (c, _) -> not c) with
  | Some (_, witness) -> Sspace.Refuted witness
  | None -> ok ()

let ndiv what c ~into n = (divides c n, Printf.sprintf "%s=%d does not divide %s=%d" what c into n)

(* The k-extent gate names what it actually compares against ([k_extent_label]). *)
let ndiv_k (site : matmul_site) what c =
  (divides c site.m_nk, Printf.sprintf "%s=%d does not divide %s" what c (k_extent_label site))

(* The axes a site geometry blocks, for its pad-waste judgment ([pad_waste_witness]); a 0 block is
   an unsplit axis. *)
let site_pad_axes (site : matmul_site) ~bm ~bn ~bk =
  [ ("m", site.m_ni, bm); ("n", site.m_nj, bn); ("k", site.m_nk, bk) ]

let coalesced_k_depths = [ 256; 128; 64; 32 ]

(* A K-menu depth whose half already covers the merged extent in one block only adds zero fringe (K
   = 120 tiled 256 deep is more than half padding; 128 holds it): the shallower depth is in the
   menu. A depth just above K stays — K = 60 tiled 64 deep is one block with a 4-slot pad. The
   family's own menu never meets this: its depths are at most 16, and smaller extents pad there by
   design (gh-ocannl-730). *)
let k_menu_gate ~(coalesced : coalesce_layout option) (site : matmul_site) bk =
  match coalesced with
  | Some Coalesce_contraction ->
      [
        ( bk / 2 < site.m_nk,
          Printf.sprintf
            "bk=%d: half that depth already covers the coalesced contraction extent %s in one \
             block (a deeper tile only pads)"
            bk (k_extent_label site) );
      ]
  | Some Coalesce_columns | None -> []

type matmul_tree_ctx = {
  mt_site : matmul_site;
  mt_coalesced : coalesce_layout option;
  mt_capabilities : Ir.Device_description.codegen_capabilities;
  mt_is_gpu : bool;
  mt_is_cpu : bool;
  mt_limits : Ir.Device_description.hardware_limits;
  mt_cpu_companions : string option Lazy.t;
  mt_epilogue_cell_updates : int option Lazy.t;
  mt_shared_target : int list;
  mt_fused : bool;
  mt_base_params : sketch_params;
}

(* Every leaf is judged against the device's launch caps before it becomes a candidate
   (gh-ocannl-709), through the same {!Schedule.launch_geometry_excess} the pre-driver gate consults
   — so the refutation carries the gate's own sentence, and a search records WHY a geometry is
   unreachable on this device instead of paying a compile to be told. One hook rather than a
   predicate per pipeline: a pipeline added to this family is filtered by construction, as long as
   [matmul_launch_geometry] can predict its geometry. *)
let matmul_leaf (ctx : matmul_tree_ctx) p =
  match launch_geometry_refutation ~limits:ctx.mt_limits (matmul_launch_geometry ctx.mt_site p) with
  | Some witness -> Sspace.Refuted witness
  | None -> Sspace.Child (lazy (Sspace.Leaf p))

(* The GPU scalar blocktile geometries [(bm, bn, bk, tm, tn)]. The family's own menu keeps its
   k-tile at 8 or 16: on an uncoalesced multi-axis contraction the tile is judged against the
   innermost extent alone, one head. The contraction-coalesced site (gh-ocannl-1279) contracts over
   one merged k, so its menu is a bounded K menu instead: depths 256 down to 32 — 256 being
   gpt2_mini's whole [h * e], one k-block per output tile — over three block shapes, deepest first:
   a 16x16 tile of 2x2 register tiles and a 32x32 tile of 4x4 ones (64 threads each), and a 64x64
   tile of 4x4 ones (256 threads), the block the uncoalesced family's CUDA winner uses
   (gh-ocannl-1459). The usual judgments below bound it: the staged tiles' workgroup-memory floor
   (in f32, 16x16x256 needs 32 KiB, exactly Metal's threadgroup limit, 32x32x256 twice that; the
   64x64 block needs 32 KiB at depth 64, so CUDA's 48 KiB admits it at 64 and 32, HIP's 64 KiB at
   128 too, Metal's 32 KiB at 64 exactly), the thread cap, pad composition and pad waste, and the
   launch caps at the leaf. The shallow 8/16 depths are not repeated here: over a merged k they are
   the family's own tiles of the uncoalesced site, already seeded beside this branch. *)
let matmul_gpu_blocktile_child (ctx : matmul_tree_ctx) ~(batch : batch_layout) : family_child =
  let site = ctx.mt_site in
  let limits = ctx.mt_limits in
  let blocktile_geometries () =
    match ctx.mt_coalesced with
    | Some Coalesce_contraction ->
        List.concat_map coalesced_k_depths ~f:(fun bk ->
            [ (16, 16, bk, 2, 2); (32, 32, bk, 4, 4); (64, 64, bk, 4, 4) ])
    | Some Coalesce_columns | None ->
        [
          (64, 64, 8, 4, 4);
          (32, 32, 8, 4, 4);
          (16, 16, 8, 4, 4);
          (32, 32, 16, 2, 2);
          (16, 16, 8, 2, 2);
        ]
  in
  let a_prec = operand_prec site site.m_a in
  let b_prec = operand_prec site site.m_b in
  subt (fun () ->
      (* The menu's pad waste is judged relative to its least-padded proposed geometry
         (gh-ocannl-740, [judge_pad_waste]); a dividing geometry has ratio 1. *)
      decided_choice
      @@ judge_pad_waste
           (List.map (blocktile_geometries ()) ~f:(fun (bm, bn, bk, tm, tn) ->
                let wg_threads = if tm > 0 && tn > 0 then bm / tm * (bn / tn) else 1 in
                let staged_bytes ~no_bank_pad =
                  Sched.kernel_workgroup_bytes ~capabilities:ctx.mt_capabilities
                    ~workgroup_threads:wg_threads
                    ~arrays:
                      [
                        bm
                        * gpu_stage_padded_minor ~prec:a_prec ~no_bank_pad bk
                        * Ir.Ops.prec_in_bytes a_prec;
                        bk
                        * gpu_stage_padded_minor ~prec:b_prec ~no_bank_pad bn
                        * Ir.Ops.prec_in_bytes b_prec;
                      ]
                    ~mma_triples:[]
                in
                ( Family_decision.Geometry
                    (Gpu_blocktile
                       { g_bm = bm; g_bn = bn; g_bk = bk; g_tm = tm; g_tn = tn; g_warps = 1 }),
                  site_pad_axes site ~bm ~bn ~bk,
                  refute_unless
                    ((* Pad composition (gh-ocannl-730): [gpu_sketch_schedule] stages both operands
                        through zero-fringe workgroup tiles at every geometry, so the block extents
                        pad rather than gate — the tensorized family's gh-ocannl-485 argument,
                        measured on this pipeline. The REGISTER split is not padded: [tm]/[tn] still
                        divide their block tiles. *)
                     (if pad_composition_ok ~n_staged:(if bk > 0 then 2 else 0) ~n_operands:2 then
                        []
                      else
                        [
                          ndiv "bm" bm ~into:"m" site.m_ni;
                          ndiv "bn" bn ~into:"n" site.m_nj;
                          ndiv_k site "bk" bk;
                        ])
                    @ [ ndiv "tm" tm ~into:"bm" bm; ndiv "tn" tn ~into:"bn" bn ]
                    @ k_menu_gate ~coalesced:ctx.mt_coalesced site bk
                    (* The launch size is statically known — two Workgroup dimensions of [bm/tm] and
                       [bn/tn] threads — so a known thread cap refutes pre-compile what
                       [Schedule.check_hardware_limits_classified] would reject per candidate;
                       likewise the two [shared] operand stages' workgroup-memory floor. *)
                    @ (match limits.Ir.Device_description.max_threads_per_workgroup with
                      | Some cap when tm > 0 && tn > 0 && bm / tm * (bn / tn) > cap ->
                          [
                            ( false,
                              Printf.sprintf
                                "block tile launches %d threads per workgroup (bm/tm * bn/tn), \
                                 exceeding the %d-thread limit"
                                (bm / tm * (bn / tn))
                                cap );
                          ]
                      | _ -> [])
                    @
                    (* Charged as the gate charges them, each tile rounded to the backend's
                       allocation granule (gh-ocannl-1330); no tile-MMA scope here. Unpadded tiles
                       decide admissibility so limits like Metal's 32 KiB keep admitting exact-fit
                       geometries ([sk_no_bank_pad = true] when padded tiles exceed [cap],
                       gh-ocannl-1842). *)
                    let staged = staged_bytes ~no_bank_pad:true in
                    match limits.Ir.Device_description.max_workgroup_memory_bytes with
                    | Some cap when staged > cap ->
                        [
                          ( false,
                            Printf.sprintf
                              "staged operand tiles need %d bytes of workgroup memory, exceeding \
                               the %d-byte limit"
                              staged cap );
                        ]
                    | _ -> [])
                    (fun () ->
                      let unpadded = staged_bytes ~no_bank_pad:true in
                      let padded = staged_bytes ~no_bank_pad:false in
                      let exceeds_cap =
                        Option.exists limits.Ir.Device_description.max_workgroup_memory_bytes
                          ~f:(fun cap -> padded > cap)
                      in
                      let params ~sk_no_bank_pad =
                        {
                          ctx.mt_base_params with
                          sk_gpu = true;
                          sk_bm = bm;
                          sk_bn = bn;
                          sk_bk = bk;
                          sk_tm = tm;
                          sk_tn = tn;
                          sk_batch_grid = batch_grid_of batch;
                          sk_batch_inner = batch_inner_of batch;
                          sk_no_bank_pad;
                        }
                      in
                      if exceeds_cap then matmul_leaf ctx (params ~sk_no_bank_pad:true)
                      else
                        let sat_mul a b =
                          if a <= 0 || b <= 0 then 0
                          else if a > Int.max_value / b then Int.max_value
                          else a * b
                        in
                        let base_blocks =
                          sat_mul (blocks_of site.m_ni bm) (blocks_of site.m_nj bn)
                        in
                        let grid_blocks =
                          match batch with
                          | `Serial -> base_blocks
                          | `Grid | `Grid_inner ->
                              List.fold (matmul_batch_loops site) ~init:base_blocks
                                ~f:(fun acc (_, n) -> sat_mul acc (Int.max 1 n))
                        in
                        (* Narrow outproj losers gain at most 1/3, CUDA's deep-K winners 1/2. At
                           width 64 even 1/7 wins on discrete HIP (64x64x32). *)
                        let min_gain = if bn < 64 then 0.4 else 0. in
                        if
                          bank_pad_drops_residency_tier ~min_gain ~limits ~grid_blocks ~wg_threads
                            ~unpadded_bytes:unpadded ~padded_bytes:padded
                        then
                          subt (fun () ->
                              decided_choice
                                [
                                  ( Family_decision.Twin `Plain,
                                    matmul_leaf ctx (params ~sk_no_bank_pad:false) );
                                  ( Family_decision.Twin `No_bank_pad,
                                    matmul_leaf ctx (params ~sk_no_bank_pad:true) );
                                ])
                        else matmul_leaf ctx (params ~sk_no_bank_pad:false)) ))))

(* Hoisted vs in-kernel packing stays a measured choice (gh-ocannl-470): when a constant operand can
   be packed at link time, propose each tiling in both flavors. The packing level sits ABOVE its
   geometries: the flat enumeration emitted all in-kernel tilings before the hoisted twins.

   The divisibility gate is kept by MEASUREMENT, not by necessity (gh-ocannl-741). Both operands are
   staged through zero-fringe tiles ([shared = false] changes only where the tile lives), so
   [pad_composition_ok] holds and a [pad_to] triple would be sound: padded candidates match the
   serial reference bitwise and cost no more than their dividing control. But on cc the family loses
   to the CPU tensorized family even where it divides (attention's out projection at head_dim 16:
   18.0 ms vs 13.5 ms on an M-series Mac, 21.2 ms vs 17.3 ms on AVX2), and so at the sites padding
   would add too (head_dim 12, padded: 16.1 vs 13.1 ms and 20.8 vs 16.9 ms), so the padded leaves
   would only lengthen the search. Revisit if this family starts winning where it divides. *)
let matmul_cpu_blocktile_child (ctx : matmul_tree_ctx) : family_child =
  let site = ctx.mt_site in
  let geoms hoist =
    decided_choice
      (List.map [ 16; 8 ] ~f:(fun b ->
           ( Family_decision.Geometry (Cpu_blocktile b),
             refute_unless
               [ ndiv "b" b ~into:"m" site.m_ni; ndiv "b" b ~into:"n" site.m_nj; ndiv_k site "b" b ]
               (fun () ->
                 matmul_leaf ctx
                   { ctx.mt_base_params with sk_bm = b; sk_bn = b; sk_bk = b; sk_hoist = hoist }) )))
  in
  subt (fun () ->
      decided_choice
        [
          (Family_decision.Packing `In_kernel, subt (fun () -> geoms false));
          ( Family_decision.Packing `Hoisted,
            if site_hoistable site site.m_a || site_hoistable site site.m_b then
              subt (fun () -> geoms true)
            else
              Sspace.Refuted
                (if hoistable site.m_a then strided_row_link_time_witness site
                 else
                   "hoisted packing needs a host-init-backed constant operand; neither operand is \
                    one") );
        ])

let matmul_blocktile_child (ctx : matmul_tree_ctx) ~(batch : batch_layout) : family_child =
  if ctx.mt_is_gpu then matmul_gpu_blocktile_child ctx ~batch
  else if ctx.mt_is_cpu then matmul_cpu_blocktile_child ctx
  else Sspace.Refuted "backend kind seeds no scalar blocktile pipeline"

(* gh-ocannl-514 phase 5: the staged tile-size lattice beyond the curated menu — every
   intrinsic-tile multiple of bm crossed with every staged (> 0) multiple of bk, bn pinned at the
   lane width like the curated staged seeds. Boxes are judged at their most favorable corner
   (smallest tiles) against the workgroup-memory floor; the certain staging traffic of a box's
   completions makes the search bound non-uniform across the family ([sketch_path_traffic_floor]).
   Excluded so the tuner's seed list ([leaves]) stays the curated menu; the model-argmin driver
   lifts it under config [model_default_geometry_lattice]. Curated staged pairs reappear as lattice
   singletons — the search may re-score them, it never re-times anything. *)
let matmul_gpu_mma_lattice (ctx : matmul_tree_ctx) ~w ~tile:(tm_t, tn_t, tk_t) ~staged_tiles_exceed
    ~wide_scope_ok ~wide_scope_witness ~gpu_mma_params : family_child =
  let site = ctx.mt_site in
  let scope_of_bk bk = matmul_mma_scope site ~bk in
  if site.m_ni / tm_t = 0 || site.m_nk / tk_t = 0 then
    Sspace.Refuted
      (Printf.sprintf "no staged lattice: m=%d or %s is below one intrinsic tile (%dx%d)" site.m_ni
         (k_extent_label site) tm_t tk_t)
  else if w % tn_t <> 0 then
    (* The lattice pins bn at the lane width like the curated staged seeds, so the intrinsic column
       tile must divide it — the curated menu checks this per entry ([nmul "bn"]); here it refutes
       the whole branch. *)
    Sspace.Refuted
      (Printf.sprintf
         "lattice pins bn at the lane width %d, which is not a multiple of the intrinsic tile n=%d"
         w tn_t)
  else
    Sspace.Excluded
      {
        policy = Geometry_lattice;
        witness = geometry_lattice_witness;
        payload =
          lazy
            (Sspace.Child
               (lazy
                 (* The axis menus materialize only here, inside the exclusion's lazy payload: their
                    lengths are m and k over the intrinsic tile, so an un-lifted tree — every
                    ordinary autotuning run — must not pay for them (Codex P2 on PR #327). *)
                 (let mults t ~upto = List.init (upto / t) ~f:(fun i -> (i + 1) * t) in
                  let bms = Array.of_list (mults tm_t ~upto:site.m_ni) in
                  let bks = Array.of_list (mults tk_t ~upto:site.m_nk) in
                  interval_axis ~axis:`Bm ~values:bms
                    ~box_verdict:(fun bm_lo bm_hi ->
                      staged_tiles_exceed ~masked_fragment:(bm_lo = bm_hi) ~bm:bm_lo ~bn:w
                        ~bk:bks.(0) ~depth:1)
                    ~singleton:(fun bm ->
                      Sspace.Child
                        (lazy
                          (interval_axis ~axis:`Bk ~values:bks
                             ~box_verdict:(fun bk_lo _bk_hi ->
                               staged_tiles_exceed ~masked_fragment:true ~bm ~bn:w ~bk:bk_lo
                                 ~depth:1)
                             ~singleton:(fun bk ->
                               if not (wide_scope_ok (scope_of_bk bk)) then
                                 Sspace.Refuted (wide_scope_witness (scope_of_bk bk))
                               else matmul_leaf ctx (gpu_mma_params ~bm ~bn:w ~bk))))))));
      }

let matmul_gpu_mma_child (ctx : matmul_tree_ctx) ~(batch : batch_layout)
    ~(mma : Ir.Device_description.mma_capability) ~a_prec ~b_prec ~d_prec : family_child =
  let site = ctx.mt_site in
  let limits = ctx.mt_limits in
  let w = mma.Ir.Device_description.mma_simd_width in
  match mma_tile_for_precisions mma ~a_prec ~b_prec ~d_prec with
  | None ->
      (* [tensorized_capability_refutation] refuted this triple before calling here. *)
      assert false
  | Some ((tm_t, tn_t, tk_t) as tile) ->
      (* [bn = w] keeps the zeroing's column grid blocks aligned with [j]'s (see
         [gpu_mma_sketch_schedule]); [bk = 0] = unstaged full-K block. Staged seeds ([bk > 0]) no
         longer require the extents to be block multiples: the builder pads the non-multiple axes
         and [Tensorize] masks the edges (gh-ocannl-485) — block sizes must still be intrinsic-tile
         multiples. Unstaged seeds read the operands in place, so a pad cannot be absorbed and the
         full divisibility gates remain. *)
      (* The swizzled layout the emission can read for these formats, if any, and the tile extents
         it needs (gh-ocannl-481 item 3, D3): [Swizzle_b128] permutes whole 16-byte units, so each
         staged tile's minor extent — [bk] elements of A, [bn] of B — must span a power-of-two count
         > 1 of them. Judged here rather than left to raise inside [Schedule.apply]: an inapplicable
         twin is refuted with its witness, not merely failed. *)
      let staged_layout = mma_staged_layout_for_precisions mma ~a_prec ~b_prec ~d_prec in
      let scope_of_bk bk = matmul_mma_scope site ~bk in
      let scope_name = function
        | Ir.Device_description.Mma_per_statement -> "per-statement"
        | Ir.Device_description.Mma_fragment_scope -> "persistent-fragment"
      in
      let wide_scope_ok scope = not (wide_acc_withholds mma ~scope ~d_prec) in
      let wide_scope_witness scope =
        Printf.sprintf
          "%s accumulator in the %s emission scope, which the backend does not advertise"
          (Option.value ~default:"The wide policy requires a wide"
             (wide_acc_withholding mma ~scope ~d_prec))
          (scope_name scope)
      in
      let b128_units_ok prec extent =
        let bytes = extent * Ir.Ops.prec_in_bytes prec in
        bytes % 16 = 0
        &&
        let units = bytes / 16 in
        units > 1 && units land (units - 1) = 0
      in
      let nmul what c ~of_ n =
        ( c % n = 0,
          Printf.sprintf "%s=%d is not a multiple of the intrinsic tile %s=%d" what c of_ n )
      in
      (* A sound workgroup-memory floor for every geometry: any completion allocates at least the
         cooperative operand tiles of a staged geometry ([bm x bk] of A, [bk x bn] of B),
         [depth]-fold under software pipelining, the per-kernel tile-MMA scratch of the site's
         triple, which staged and unstaged completions' [Tile_mma] alike carry (gh-ocannl-1530: an
         unstaged geometry was not judged at all), and in the fused flavor the shared copy of the
         fusion target ([mt_shared_target]) — other shared allocations only add. Exceeding the
         advertised limit refutes every completion below the child pre-compile, where
         [Schedule.check_hardware_limits_classified] would otherwise reject it one candidate compile
         at a time. [None]/unknown limit refutes nothing. *)
      let staged_tiles_exceed ?(masked_fragment = true) ?(warps = 1) ~bm ~bn ~bk ~depth () =
        let staged_dims = if bk > 0 then Some (bm, bn, bk) else None in
        let masked_fragment = masked_fragment && bk > 0 && matmul_acc_masked site ~bm ~bn in
        gpu_mma_workgroup_memory_witness ~limits ~capabilities:ctx.mt_capabilities
          ~workgroup_threads:(w * warps) ~a_prec ~b_prec ~d_prec ~shared_target:ctx.mt_shared_target
          ~staged_dims ~masked_fragment ~depth
          ~format_witness:(fun ~staged ~bytes ~depth ~scratch ~masked_arrays ~shared_target ~cap ->
            Printf.sprintf
              "%s need %d bytes of workgroup memory%s%s%s%s, exceeding the %d-byte limit"
              (if staged then "staged operand tiles" else "the unstaged tile-MMA kernel")
              bytes
              (if depth > 1 then Printf.sprintf " at pipeline depth %d" depth else "")
              (if scratch > 0 then Printf.sprintf " (%d of them tile-MMA scratch)" scratch else "")
              (match masked_arrays with
              | [ f ] -> Printf.sprintf " (with the %d-byte pad-masked accumulator fragment)" f
              | _ -> "")
              (match shared_target with
              | [ t ] -> Printf.sprintf " (with the %d-byte shared fusion target)" t
              | _ -> "")
              cap)
      in
      let gpu_mma_params ?(warps = 1) ~bm ~bn ~bk () =
        {
          ctx.mt_base_params with
          sk_gpu = true;
          sk_mma = true;
          sk_simd = w;
          sk_warps = warps;
          sk_bm = bm;
          sk_bn = bn;
          sk_bk = bk;
          sk_batch_grid = batch_grid_of batch;
          sk_batch_inner = batch_inner_of batch;
        }
      in
      (* The curated geometries [(bm, bn, bk, warps)]; [bk = 0] is the unstaged full-K block. On the
         contraction-coalesced site (gh-ocannl-1459) the menu is a staged K menu like the scalar one
         ([blocktile_geometries]): depths 256 down to 32 over the two row blocks, deepest first,
         bounded by the same judgments (the staged-tile floor, [k_menu_gate], pad composition and
         waste). No unstaged geometry: it would read the operands in place through their flattened
         [Sub_axis] address, which [Tensorize] declines; staging normalizes them into dense
         cooperative tiles first, and the accumulator is the site's own, uncoalesced.

         The two-warp geometries (gh-ocannl-3107) are the 64-thread tiles that beat the scalar tile
         in benchmarks/runners/ocannl/bench_warp_tiles.ml: a 64-row block at the depth each
         backend's winners have (32 on CUDA, 16 on HIP), and a 32-row block for the outputs with no
         more rows. Unfused only: [Fuse_epilogue] refuses the warps' guarded store-back. *)
      let mma_geometries () =
        match ctx.mt_coalesced with
        | Some Coalesce_contraction ->
            List.concat_map coalesced_k_depths ~f:(fun bk -> [ (16, w, bk, 1); (32, w, bk, 1) ])
        | (Some Coalesce_columns | None) as coalesced ->
            [ (16, w, 0, 1); (32, w, 0, 1); (16, w, 32, 1); (32, w, 32, 1); (32, w, 16, 1) ]
            @
            if Option.is_none coalesced && not ctx.mt_base_params.sk_epilogue then
              [ (64, w, 32, 2); (64, w, 16, 2); (32, w, 32, 2) ]
            else []
      in
      let lattice_child =
        matmul_gpu_mma_lattice ctx ~w ~tile
          ~staged_tiles_exceed:(fun ~masked_fragment ~bm ~bn ~bk ~depth ->
            staged_tiles_exceed ~masked_fragment ~bm ~bn ~bk ~depth ())
          ~wide_scope_ok ~wide_scope_witness
          ~gpu_mma_params:(fun ~bm ~bn ~bk -> gpu_mma_params ~bm ~bn ~bk ())
      in
      subt (fun () ->
          decided_choice
            ((* The curated menu's pad waste is judged relative to its least-padded proposed
                geometry (gh-ocannl-740, [judge_pad_waste]), above the twins: a geometry not worth
                one compile is not worth its twins'. An unstaged geometry divides by the gates
                below, so its ratio is 1. The lattice is already excluded wholesale. *)
             judge_pad_waste
               (List.map (mma_geometries ()) ~f:(fun (bm, bn, bk, warps) ->
                    ( Family_decision.Geometry
                        (Gpu_mma
                           { g_bm = bm; g_bn = bn; g_bk = bk; g_tm = 0; g_tn = 0; g_warps = warps }),
                      site_pad_axes site ~bm ~bn ~bk,
                      refute_unless
                        ([
                           nmul "bm" bm ~of_:"m" tm_t;
                           nmul "bn" bn ~of_:"n" tn_t;
                           (wide_scope_ok (scope_of_bk bk), wide_scope_witness (scope_of_bk bk));
                         ]
                        @ (match staged_tiles_exceed ~warps ~bm ~bn ~bk ~depth:1 () with
                          | Some w -> [ (false, w) ]
                          | None -> [])
                        @ (if warps = 1 then []
                           else
                             [
                               nmul "a warp's rows" (bm / warps) ~of_:"m" tm_t;
                               ( not (matmul_acc_masked site ~bm ~bn),
                                 "the output's rows or columns are padded: the pad-masked \
                                  accumulator tile is one per workgroup, and the warps would share \
                                  it" );
                             ])
                        @
                        if bk = 0 then
                          [
                            ( not (reads_rounded site),
                              "an operand is read rounded: an unstaged GPU tile reads both \
                               operands in place, without a load nest to round them" );
                            ( site.m_row_stride = 1,
                              strided_row_in_place_witness site ~what:"an unstaged full-K block" );
                            ndiv "bm" bm ~into:"m" site.m_ni;
                            ndiv "bn" bn ~into:"n" site.m_nj;
                            ( site.m_nk % tk_t = 0,
                              Printf.sprintf
                                "unstaged full-K block: %s is not a multiple of the intrinsic tile \
                                 k=%d"
                                (k_extent_label site) tk_t );
                          ]
                        else
                          nmul "bk" bk ~of_:"k" tk_t
                          :: k_menu_gate ~coalesced:ctx.mt_coalesced site bk)
                        (fun () ->
                          let base = gpu_mma_params ~warps ~bm ~bn ~bk () in
                          (* The twins level (per staged geometry): the swizzled layout and the
                             pipelined depths, each measured against the shared plain sibling — see
                             the field docs on [sk_swizzle]/[sk_depth]. Unstaged geometries have no
                             cooperative copy, so the twin choices do not arise at all; ineligible
                             staged twins are refuted (emission constraint) or excluded
                             (measured-cost policy) with their witnesses (gh-ocannl-481 item 3 D3;
                             Codex P2 on PRs #303 and #317). A multi-warp geometry has none: no run
                             has measured one (gh-ocannl-3107). *)
                          let swizzle_twins =
                            match staged_layout with
                            | _ when warps > 1 -> []
                            | None -> []
                            | Some LL.Swizzle_elem -> []
                            | Some LL.Swizzle_b128 when bk = 0 -> []
                            | Some LL.Swizzle_b128 ->
                                [
                                  ( Family_decision.Twin `Swizzled,
                                    if b128_units_ok a_prec bk && b128_units_ok b_prec bn then
                                      matmul_leaf ctx
                                        { base with sk_swizzle = Some LL.Swizzle_b128 }
                                    else
                                      Sspace.Refuted
                                        "Swizzle_b128 permutes whole 16-byte units: each staged \
                                         tile's minor extent must span a power-of-two count > 1 of \
                                         them" );
                                ]
                          in
                          let depth_twins =
                            if
                              List.is_empty mma.Ir.Device_description.mma_pipeline_depths
                              || bk = 0 || warps > 1
                            then []
                            else
                              judge_depth_twins
                                ~memory_witness:(fun ~depth ->
                                  staged_tiles_exceed ~bm ~bn ~bk ~depth ())
                                ~a_prec ~b_prec
                                ~extra_exclusion:(fun () ->
                                  (* The stages rotate on the inner K block. An outer reduction can
                                     keep the accumulator live even when this rotor makes just one
                                     trip. *)
                                  if
                                    (not (inner_k_blocks_repeat site ~bk))
                                    && gpu_mma_padded site ~bm ~bn ~bk
                                  then
                                    Some
                                      ( No_prefetch_iteration,
                                        "padded geometry with a single inner K block: no next \
                                         staging iteration to prefetch" )
                                  else None)
                                ~async_floor_witness:
                                  "below the async arms' 4-byte element floor: only the \
                                   synchronous form would render — the occupancy cost phase 1 \
                                   measured, with no overlap to buy back (Codex P2 on PR #317)"
                                ~refute_twin_before_exclude:false
                                ~mk_twin:(fun d -> matmul_leaf ctx { base with sk_depth = d })
                                mma.Ir.Device_description.mma_pipeline_depths
                          in
                          subt (fun () ->
                              decided_choice
                                ((Family_decision.Twin `Plain, matmul_leaf ctx base)
                                 :: swizzle_twins
                                @ depth_twins))) )))
            @ [ (Family_decision.Geometry Lattice, lattice_child) ]))

(* Whole-triple [Tile_mma] reads both operands in place over the full column extent: the stored B
   orientation and [n = m_nj] reach the renderer as-is. *)
let matmul_cpu_mma_whole_child (ctx : matmul_tree_ctx) ~lanes ~lanes_fit ~tb_in_place ~leaf :
    family_child =
  let site = ctx.mt_site in
  let whole () =
    decided_choice
      (List.map [ 0; 64; 16 ] ~f:(fun bm ->
           ( Family_decision.Row_block bm,
             refute_unless
               ([
                  ( bm = 0 || divides bm site.m_ni,
                    Printf.sprintf "bm=%d does not divide m=%d" bm site.m_ni );
                ]
               (* [bm > 0] splits the rows into pool-rendered Grid blocks — which needs at least two
                  of them, or the Grid loop renders serially under a Grid label, like the packed
                  shapes' guard. *)
               @ (if bm > 0 && blocks_of site.m_ni bm < 2 then
                    [
                      ( false,
                        Printf.sprintf "bm=%d gives %d row block(s); a Grid split needs at least 2"
                          bm (blocks_of site.m_ni bm) );
                    ]
                  else [])
               @
               match (bm > 0, Lazy.force cpu_grid_rendering_disabled) with
               | true, Some w -> [ (false, w) ]
               | _ -> [])
               (fun () ->
                 (* Only the row split places the contracted fragment inside a Grid chunk. *)
                 let bytes =
                   if bm > 0 && whole_triple_fragment site then
                     matmul_fragment_bytes site ~bm ~bn:site.m_nj
                   else 0
                 in
                 let cap = Lazy.force Ir.Grid_policy.per_chunk_private_bytes_cap in
                 if bytes > cap then
                   Sspace.Refuted
                     (Printf.sprintf
                        "the contracted %dx%d accumulator fragment (%d bytes) exceeds the \
                         per-chunk privatization cap (%d, config cc_grid_private_bytes_cap)"
                        bm site.m_nj bytes cap)
                 else leaf { ctx.mt_base_params with sk_mma = true; sk_bm = bm }) )))
  in
  refute_unless
    [
      (site.m_row_stride = 1, strided_row_in_place_witness site ~what:"the whole-triple form");
      ( not (reads_rounded site),
        "an operand is read rounded: only a pack's load nest can round it, and the whole-triple \
         form reads both in place" );
      ( not tb_in_place,
        "stored B is transposed: whole-triple reads B in place, which the register tiling \
         statically declines" );
      ( lanes_fit site.m_nj,
        Printf.sprintf "column extent n=%d is below one vector of lanes (%d)" site.m_nj lanes );
    ]
    (fun () ->
      match site.m_tb with
      | None ->
          (* Per [m_tb]'s own contract, [None] means no role symbol occupies B's minor axis —
             in-place reads inherit that layout and Tensorize's role check rejects every one of them
             at candidate compile, deterministically. The packed forms stay available: a packing
             Stage normalizes the layout. *)
          Sspace.Refuted
            "stored B has no role symbol on its minor axis: whole-triple reads B in place and \
             cannot satisfy Tensorize's role check"
      | Some _ ->
          (* Every [bm] of the form keeps the [Workgroup] lane at [m_nj] beside its companions,
             which take their per-nest geometry — valid on the fork-join model (gh-ocannl-1843) —
             and the exclusion is the form's. *)
          cpu_companion_exclusion ~what:"the whole-triple form's Workgroup lane"
            (Lazy.force ctx.mt_cpu_companions) (fun () -> subt (fun () -> whole ())))

(* Per-chunk privatized-bytes floor for the CPU packed Grid shapes ([C_syntax]'s
   [per_chunk_private_bytes_cap], config [cc_grid_private_bytes_cap]): the known per-chunk locals of
   a shape's row-block [Grid] body exceeding the cap make [parallel_grid_safe] decline the Grid
   rendering — the candidate would be timed serially under a Grid label. The known locals are the
   shape's in-kernel packed tiles ([tiles]) plus, under a grid-outermost shape, the [bm x bn]
   accumulator fragment its contraction mints inside that body — by the loop order or the pad masks
   ([cpu_pack_fragment_bytes], gh-ocannl-1793, gh-ocannl-1706) — the renderer's
   [Grid_private_over_cap] sums the same locals ([cpu_pack_grid_chunk_bytes]; the plain [grid]
   shape's pad-masked statement-site tile included, gh-ocannl-1856, which
   test/operations/autotune_grid_record pins equal to the renderer's record). Other per-chunk locals
   could still trip the cap at render; passing here is necessary, not sufficient (the routine's Grid
   census and the decline diagnostics cover the rest). The renderer's own resolved cap, so the two
   cannot disagree about it. *)
let cpu_pack_over_chunk_cap site ~prec_bytes ~chunk_cap ~shape ~what p =
  let tiles = cpu_pack_grid_chunk_tiles site ~shape ~prec_bytes p in
  let bytes = cpu_pack_grid_chunk_bytes site ~shape ~prec_bytes p in
  let fragment = bytes - tiles in
  if bytes > chunk_cap then
    let fragment_what () =
      Printf.sprintf "the contracted %dx%d accumulator fragment" p.sk_bm
        (if p.sk_bn = 0 then site.m_nj else p.sk_bn)
    in
    let what =
      if fragment = 0 then Printf.sprintf "%s (%d bytes)" what bytes
      else if tiles = 0 then Printf.sprintf "%s (%d bytes)" (fragment_what ()) bytes
      else
        Printf.sprintf "%s plus %s (%d + %d = %d bytes)" what (fragment_what ()) tiles fragment
          bytes
    in
    Some
      (Printf.sprintf
         "%s exceeds the per-chunk privatization cap (%d, config cc_grid_private_bytes_cap)" what
         chunk_cap)
  else None

(* Shared geometry menu for the CPU packed shapes: pre-judges the vector-lane legality floor and the
   256 KiB stack/cache-economy footprint threshold per [(bm, bn, bk)], plus whether extents divide
   outright ([full_div]) for shapes that read an operand in place. *)
let cpu_pack_geometry_menu (ctx : matmul_tree_ctx) ~prec ~prec_bytes ~lanes ~lanes_fit =
  let site = ctx.mt_site in
  let pack_prec =
    (* Per-operand storage precs may differ (only the compute precs are uniform); the schedule
       builder normalizes back to [None] per [Stage] whose source already stores at the compute
       precision. *)
    if
      Ir.Ops.equal_prec prec (operand_prec site site.m_a)
      && Ir.Ops.equal_prec prec (operand_prec site site.m_b)
    then None
    else Some prec
  in
  let tile_bytes_cap = 256 * 1024 in
  List.map
    [ (64, 0, 64); (64, 0, 256); (128, 128, 128); (64, 128, 256); (16, 0, 16) ]
    ~f:(fun (bm, bn, bk) ->
      let bn_eff = if bn = 0 then site.m_nj else bn in
      let tiles_bytes = ((bm * bk) + (bk * bn_eff)) * prec_bytes in
      let verdict =
        (* The packed micro-kernel's column extent is the B~ panel width — a legality floor. The
           footprint threshold is search economy (roughly the L2 residency the blocking aims for —
           an oversized tile still compiles, and a hoisted panel is not even a stack array), so it
           excludes rather than refutes: a driver may lift it. *)
        if not (lanes_fit bn_eff) then
          Some
            (`Refute
               (Printf.sprintf "B~ panel width %d is below one vector of lanes (%d)" bn_eff lanes))
        else if tiles_bytes > tile_bytes_cap then
          Some
            (`Exclude
               (Printf.sprintf
                  "packed tiles (%d bytes) exceed the %d-byte stack/cache-economy threshold \
                   (heuristic, not a compiler limit)"
                  tiles_bytes tile_bytes_cap))
        else None
      in
      let full_div =
        divides bm site.m_ni && (bn = 0 || divides bn site.m_nj) && divides bk site.m_nk
      in
      ( Family_decision.Geometry
          (Cpu_packed { g_bm = bm; g_bn = bn; g_bk = bk; g_tm = 0; g_tn = 0; g_warps = 1 }),
        {
          ctx.mt_base_params with
          sk_mma = true;
          sk_bm = bm;
          sk_bn = bn;
          sk_bk = bk;
          sk_pack_prec = pack_prec;
        },
        verdict,
        full_div,
        tiles_bytes ))

(* Cache-blocked packed composition ([cpu_mma_pack_sketch_schedule]; [bk > 0] selects it): [bn = 0]
   = unsplit column panel. The packed tiles are function-scope stack arrays, so their combined
   footprint is capped — which is also roughly the L2 residency the blocking aims for. Non-multiple
   extents no longer gate the packed composition (gh-ocannl-485): both operands pack through
   zero-fringe tiles, so the builder pads the axes to the block sizes and [Tensorize] masks the
   edges. Shapes that read an operand in place cannot absorb a pad, so each geometry carries whether
   the extents divide outright ([full_div]) and those shapes refute non-dividing geometries. *)
let matmul_cpu_mma_packed (ctx : matmul_tree_ctx) ~prec ~lanes ~lanes_fit ~leaf () : family_tree =
  let site = ctx.mt_site in
  (* Packed tiles are minted at the COMPUTE precision (gh-ocannl-575: the widening folds into the
     packing copy), so the footprint caps are judged in its element size — an f32 panel over fp16
     storage is twice the storage bytes, and a pure-fp16 panel on a native target is half the f32
     one. *)
  let prec_bytes = Ir.Ops.prec_in_bytes prec in
  let menu = cpu_pack_geometry_menu ctx ~prec ~prec_bytes ~lanes ~lanes_fit in
  (* What refutes every Grid shape whatever its geometry: a configuration that renders Grid loops
     serially. *)
  let grid_refutation = Lazy.force cpu_grid_rendering_disabled in
  (* Beside companions every Grid shape is excluded alike ({!cpu_companion_exclusion}); the payload
     is the shape's own judgment, where the companions take {!cpu_companion_geometry}. *)
  let companion_excluded child =
    cpu_companion_exclusion ~what:"the packed Grid shape's row-block loop"
      (Lazy.force ctx.mt_cpu_companions)
      child
  in
  (* The fused flavor's packed shapes that sink the row-block loop under the reduction-block loops
     (gh-ocannl-1612): a geometry whose every fused completion [Fuse_epilogue] refuses on
     exactly-once ({!cpu_pack_fused_partial_witness}) is not offered. The unfused flavor and the
     grid-outermost shapes are untouched. *)
  let fused_partial ~shape p (ok : unit -> family_child) : family_child =
    match
      if ctx.mt_fused then cpu_pack_fused_partial_witness site (with_packing_shape shape p)
      else None
    with
    | Some w -> Sspace.Refuted w
    | None -> ok ()
  in
  let grid_ok p = blocks_of site.m_ni p.sk_bm >= 2 in
  let too_few_blocks p =
    Printf.sprintf "bm=%d gives %d row block(s); a Grid split needs at least 2" p.sk_bm
      (blocks_of site.m_ni p.sk_bm)
  in
  let chunk_cap = Lazy.force Ir.Grid_policy.per_chunk_private_bytes_cap in
  let over_chunk_cap = cpu_pack_over_chunk_cap site ~prec_bytes ~chunk_cap in
  (* One packing shape's geometries: the shared menu judged per shape. The shape level sits ABOVE
     the geometries, matching the flat enumeration's variant-major emission order. *)
  let geoms ~f =
    (* The shape's own judgment comes first (legality beats policy): a shape that reads an operand
       in place refutes a non-dividing geometry outright, and the ones that stage both operands pad
       it. Then the pad waste, judged per shape relative to its least-padded proposed geometry
       (gh-ocannl-740, [judge_pad_waste]); a geometry the footprint threshold excludes is not
       proposed, so it neither sets that minimum nor is judged against it. *)
    decided_choice
    @@ judge_pad_waste
         (List.map menu ~f:(fun (label, p, verdict, full_div, tiles_bytes) ->
              ( label,
                site_pad_axes site ~bm:p.sk_bm ~bn:p.sk_bn ~bk:p.sk_bk,
                match verdict with
                | Some (`Refute w) -> Sspace.Refuted w
                | Some (`Exclude witness) ->
                    (* The payload re-judges the geometry under the shape with only the economy
                       threshold lifted — it may still refute (block counts, per-chunk caps). *)
                    Sspace.Excluded
                      {
                        policy = Packed_footprint;
                        witness;
                        payload = lazy (f p full_div tiles_bytes);
                      }
                | None -> f p full_div tiles_bytes )))
  in
  let any_hoistable = site_hoistable site site.m_a || site_hoistable site site.m_b in
  let no_constant =
    if hoistable site.m_a then strided_row_link_time_witness site
    else "no host-init-backed constant operand to pack at link time"
  in
  (* See the flat enumeration's rationale, now attached to the shapes it judges: hoisted packing
     (gh-ocannl-470) needs a constant operand; the hoisted-only Grid shape reads non-hoistable
     operands in place (no pad absorption, and a transposed non-hoistable B statically declines the
     register tiling); the mixed grid-outermost shape (gh-ocannl-473) exists exactly when one
     operand is hoistable and the other is not; grid-outermost per-chunk re-packing (gh-ocannl-475)
     is proposed only where no hoistable operand leaves a one-dispatch alternative, and its tiles
     must fit the renderer's per-chunk privatization cap. Grid shapes need at least two row blocks
     (c_syntax.ml [collect_parallel_grid]). *)
  decided_choice
    [
      ( Family_decision.Packing_shape `Serial,
        subt (fun () ->
            geoms ~f:(fun p _ _ ->
                fused_partial ~shape:`Serial p (fun () -> leaf (with_packing_shape `Serial p)))) );
      ( Family_decision.Packing_shape `Hoisted,
        if any_hoistable then
          subt (fun () ->
              geoms ~f:(fun p _ _ ->
                  fused_partial ~shape:`Hoisted p (fun () -> leaf (with_packing_shape `Hoisted p))))
        else Sspace.Refuted no_constant );
      ( Family_decision.Packing_shape `Hoisted_grid,
        if not any_hoistable then Sspace.Refuted no_constant
        else if Option.is_some grid_refutation then
          Sspace.Refuted (Option.value_exn grid_refutation)
        else if site.m_row_stride > 1 then
          (* A strided-row site's A is never [site_hoistable], so this shape omits its stage. *)
          Sspace.Refuted (strided_row_in_place_witness site ~what:"the hoisted-grid shape")
        else if
          (Option.is_some site.m_a_round && not (site_hoistable site site.m_a))
          || (Option.is_some site.m_b_round && not (site_hoistable site site.m_b))
        then Sspace.Refuted "an operand is read rounded in place: this shape omits its pack"
        else if
          (* A non-hoistable B is read in place by this shape (its stage is omitted), so only the
             clean untransposed orientation survives: transposed B statically declines the register
             tiling, and [m_tb = None] means no role symbol occupies B's minor axis — Tensorize's
             role check rejects every in-place read deterministically. *)
          (not (site_hoistable site site.m_b))
          && not (Option.value_map site.m_tb ~default:false ~f:not)
        then
          Sspace.Refuted
            (match site.m_tb with
            | Some true ->
                "non-hoistable transposed B would be read in place, which the register tiling \
                 statically declines"
            | _ ->
                "stored B has no role symbol on its minor axis: the hoisted-grid shape reads \
                 non-hoistable B in place and cannot satisfy Tensorize's role check")
        else
          companion_excluded @@ fun () ->
          subt (fun () ->
              geoms ~f:(fun p full_div _ ->
                  if not (full_div || (site_hoistable site site.m_a && site_hoistable site site.m_b))
                  then
                    Sspace.Refuted
                      "extents do not divide the blocks: the non-hoistable operand is read in \
                       place and cannot absorb the zero-fringe pad"
                  else if not (grid_ok p) then Sspace.Refuted (too_few_blocks p)
                  else
                    (* No in-kernel tile: the hoisted panels live in the constant pool, and the rest
                       is read in place. *)
                    match over_chunk_cap ~shape:`Hoisted_grid ~what:"" p with
                    | Some w -> Sspace.Refuted w
                    | None -> leaf (with_packing_shape `Hoisted_grid p))) );
      ( Family_decision.Packing_shape `Hoisted_grid_pack_rest,
        if not any_hoistable then Sspace.Refuted no_constant
        else if Option.is_some grid_refutation then
          Sspace.Refuted (Option.value_exn grid_refutation)
        else if site_hoistable site site.m_a && site_hoistable site site.m_b then
          companion_excluded (fun () ->
              Sspace.Excluded
                {
                  policy = Nothing_to_pack;
                  witness =
                    "both operands are hoistable: nothing is left to pack in-kernel, the shape \
                     degenerates to hoisted-grid";
                  payload =
                    lazy
                      (subt (fun () ->
                           geoms ~f:(fun p _ _ ->
                               if not (grid_ok p) then Sspace.Refuted (too_few_blocks p)
                               else
                                 match over_chunk_cap ~shape:`Hoisted_grid_pack_rest ~what:"" p with
                                 | Some w -> Sspace.Refuted w
                                 | None -> leaf (with_packing_shape `Hoisted_grid_pack_rest p))));
                })
        else
          companion_excluded @@ fun () ->
          subt (fun () ->
              geoms ~f:(fun p _ _ ->
                  (* The non-hoistable operand's in-kernel packing Stage lands inside the Grid body
                     and privatizes per chunk ([cpu_pack_grid_chunk_tiles]). *)
                  if not (grid_ok p) then Sspace.Refuted (too_few_blocks p)
                  else
                    match
                      over_chunk_cap ~shape:`Hoisted_grid_pack_rest ~what:"per-chunk packed tile" p
                    with
                    | Some w -> Sspace.Refuted w
                    | None -> leaf (with_packing_shape `Hoisted_grid_pack_rest p))) );
      ( Family_decision.Packing_shape `Grid_pack_rest,
        (* The builder hoists every hoistable source in the grid-outermost form regardless of
           [sk_hoist], so only the non-hoistable tiles privatize per chunk — the cap judges exactly
           those (on a no-hoistable site this is both tiles; on a lifted one-hoistable site, just
           the in-kernel one: [cpu_pack_grid_chunk_tiles]). *)
        let judged () =
          geoms ~f:(fun p _ _ ->
              if not (grid_ok p) then Sspace.Refuted (too_few_blocks p)
              else
                match over_chunk_cap ~shape:`Grid_pack_rest ~what:"per-chunk packed tiles" p with
                | Some w -> Sspace.Refuted w
                | None -> leaf (with_packing_shape `Grid_pack_rest p))
        in
        if Option.is_some grid_refutation then Sspace.Refuted (Option.value_exn grid_refutation)
        else
          companion_excluded @@ fun () ->
          if any_hoistable then
            Sspace.Excluded
              {
                policy = Hoisted_alternative;
                witness =
                  "a hoistable operand exists: the hoisted shapes cover the one-dispatch role \
                   without per-chunk re-packing";
                payload = lazy (subt judged);
              }
          else subt judged );
      ( Family_decision.Packing_shape `Grid,
        match grid_refutation with
        | Some w -> Sspace.Refuted w
        | None ->
            companion_excluded @@ fun () ->
            subt (fun () ->
                geoms ~f:(fun p _ _ ->
                    (* The per-row-block A~ tile privatizes per chunk; the read-only B~ panel is
                       shared and does not count against the cap. The row blocks sit inside the
                       reduction blocks, so no loop contracts the accumulator, but a padded row or
                       column block forces a statement-site fragment inside the row-block body,
                       which is weighed with it ([cpu_pack_grid_chunk_bytes]). *)
                    if not (grid_ok p) then Sspace.Refuted (too_few_blocks p)
                    else
                      fused_partial ~shape:`Grid p @@ fun () ->
                      match over_chunk_cap ~shape:`Grid ~what:"per-chunk privatized A~ tile" p with
                      | Some w -> Sspace.Refuted w
                      | None -> leaf (with_packing_shape `Grid p))) );
    ]

(* The register-tiled [Tile_mma] rendering needs no MMA units (cc's [limits.mma] is a token 1x1x1
   capability). Statement rules the renderer checks per emission ([C_syntax.try_register_tile]) that
   are already decidable here judge the branch (gh-ocannl-479): a candidate that statically must
   render the scalar fallback refutes the family's tensorized promise — it would otherwise be timed,
   and possibly crowned and cached, under a tensorized label, making "the tensorized candidate lost"
   indistinguishable from "it never ran tensorized". Statically decidable: operand {e
   compute}-precision uniformity and vector-capability (gh-ocannl-575: resolved through the same
   [Numerics.cpu_compute_prec] the emission asks, so narrow storage computing in f32 seeds, and
   pure-fp16 seeds exactly where the probe reports native arithmetic), the fused accumulation form,
   the micro-kernel column extent vs. the vector lane count, and transposed-B storage for renderings
   that read B {e in place} (a packing Stage normalizes the layout, so the packed flavors are
   exempt). What is only knowable at emission (address spaces, footprint interactions with other
   locals) is covered by the decline diagnostics and the [C_syntax.mma_census]. *)
let matmul_cpu_mma_child (ctx : matmul_tree_ctx) ~d_prec : family_child =
  let site = ctx.mt_site in
  let limits = ctx.mt_limits in
  (* The capability-level rules (vector file, lanes, compute-precision uniformity, routine logging)
     were judged by [tensorized_capability_refutation] above; the site's own form and shape are
     judged here. *)
  let prec = cpu_register_tile_prec ~limits d_prec in
  (* [lanes] is the widest the register file offers, which is what the decline messages quote;
     whether a given extent can be tiled is [lanes_fit], which lets the renderer's per-extent
     halving ({!Ir.Device_description.simd_lanes_for}) through instead of gating every extent on the
     widest vector. *)
  let lanes = limits.Ir.Device_description.simd_vector.bytes / max 1 (Ir.Ops.prec_in_bytes prec) in
  let lanes_fit extent =
    Option.is_some
      (Ir.Device_description.simd_lanes_for
         ~vector_bytes:limits.Ir.Device_description.simd_vector.bytes
         ~elt_bytes:(max 1 (Ir.Ops.prec_in_bytes prec))
         ~extent)
  in
  let tb_in_place = Option.value site.m_tb ~default:false in
  let reg_leaf =
    make_register_tile_leaf ~limits ~comp_prec:prec ~leaf:(matmul_leaf ctx) ~dims:(fun p ->
        ((if p.sk_bm = 0 then site.m_ni else p.sk_bm), if p.sk_bn = 0 then site.m_nj else p.sk_bn))
  in
  let leaf (p : sketch_params) =
    let floor = Ir.Grid_policy.grid_min_updates () in
    let updates =
      cpu_mma_grid_updates_bound
        ?epilogue_cell_updates:(Lazy.force ctx.mt_epilogue_cell_updates)
        site p ~cap:floor
    in
    if floor > 0 && updates < floor then
      Sspace.Refuted
        (Printf.sprintf
           "site Grid launch has at most %d scalar updates, below cc_grid_min_updates=%d; %s"
           updates floor
           (if p.sk_epilogue then "this fused Grid launch would run serially"
            else if p.sk_bk > 0 then "the Serial packed shape keeps this geometry"
            else "the unsplit whole-triple shape stays serial"))
    else reg_leaf p
  in
  refute_unless
    [ (site.m_fma, "register tiling requires the fused accumulation form") ]
    (fun () ->
      let whole_child = matmul_cpu_mma_whole_child ctx ~lanes ~lanes_fit ~tb_in_place ~leaf in
      subt (fun () ->
          decided_choice
            [
              (Family_decision.Tensorized_form `Whole_triple, whole_child);
              ( Family_decision.Tensorized_form `Packed,
                subt (fun () -> matmul_cpu_mma_packed ctx ~prec ~lanes ~lanes_fit ~leaf ()) );
            ]))

let matmul_mma_child (ctx : matmul_tree_ctx) ~(batch : batch_layout) : family_child =
  let site = ctx.mt_site in
  let a_prec = operand_prec site site.m_a in
  let b_prec = operand_prec site site.m_b in
  let d_prec = Lazy.force site.m_d.Ir.Tnode.storage_prec in
  match
    ( tensorized_capability_refutation ~is_gpu:ctx.mt_is_gpu ~is_cpu:ctx.mt_is_cpu
        ~limits:ctx.mt_limits ~a_prec ~b_prec ~d_prec,
      ctx.mt_is_gpu,
      ctx.mt_limits.Ir.Device_description.mma )
  with
  | Some witness, _, _ -> Sspace.Refuted witness
  | None, true, Some mma -> matmul_gpu_mma_child ctx ~batch ~mma ~a_prec ~b_prec ~d_prec
  | None, _, _ when ctx.mt_is_cpu -> matmul_cpu_mma_child ctx ~d_prec
  | None, _, _ ->
      (* [tensorized_capability_refutation] refutes every other backend kind above. *)
      assert false

(* One epilogue-fusion flavor of the matmul family: the pipeline level and everything below it.
   [fused] selects the leaves' [sk_epilogue] and the flavor's own companion-coverage verdict
   ([coverage_witness], owned by {!matmul_family_tree} so that the flavors can share it), and the
   CPU tensorized flavors' ([cpu_companions], {!cpu_mma_companion_writes}). *)
let matmul_flavor_tree ?(coalesced : coalesce_layout option)
    ?(capabilities = Ir.Device_description.no_codegen_capabilities) ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) ~(coverage_witness : string option Lazy.t)
    ~(cpu_companions : string option Lazy.t) ~epilogue_cell_updates ~(shared_target : int list)
    ~(fused : bool) site : family_tree =
  (* Builder preconditions statically decidable at tree construction (gh-ocannl-577): rules the
     schedule builders settle identically for every tile completion refute here, with their
     witnesses, instead of failing candidate by candidate at build — the same lift phase 2 gave the
     hardware floors and configuration disables. The guard sits above the geometry menus and the
     tile lattice, so a refuted family never expands a lattice box (the gh-514 phase-6 finding: the
     lifted lattice priced spaces whose every member died at candidate build). The zero-expansion
     rule binds every pipeline; companion coverage only the GPU ones — but under [is_gpu] both
     pipeline branches are GPU pipelines, so one guard serves both preconditions. *)
  let precondition_witness =
    match zero_expansion_witness site with
    | Some _ as w -> w
    | None -> if is_gpu then Lazy.force coverage_witness else None
  in
  let precondition_guard child =
    match precondition_witness with Some w -> Sspace.Refuted w | None -> child
  in
  let base_params = { default_sketch_params with sk_epilogue = fused } in
  let ctx =
    {
      mt_site = site;
      mt_coalesced = coalesced;
      mt_capabilities = capabilities;
      mt_is_gpu = is_gpu;
      mt_is_cpu = is_cpu;
      mt_limits = limits;
      mt_cpu_companions = cpu_companions;
      mt_epilogue_cell_updates = epilogue_cell_updates;
      mt_shared_target = shared_target;
      mt_fused = fused;
      mt_base_params = base_params;
    }
  in
  (* The batch-geometry level (gh-ocannl-643), per GPU pipeline, ABOVE the geometry menus:
     "batch-serial" first, so an unbatched (or CPU) site's leaf list is byte-identical to the
     pre-level enumeration — the level only appears where there are batch loops to spread, and the
     grid twins follow all serial-batch geometries of their pipeline, like the other
     propose-both-measure levels. Whether the device can LAUNCH a twin's fold is not asked here: it
     is one dimension of the launch predicate every leaf passes through (gh-ocannl-709), so an
     over-cap fold refutes with a reason instead of vanishing with the level. The coverage witness
     is flavor-independent here ([companion_geometry]'s verdict never depends on the emitted
     geometry), so both flavors share the one precondition guard. *)
  let with_batch_twins mk =
    if is_gpu && batch_grid_twin_ok site then
      subt (fun () ->
          decided_choice
            ([
               (Family_decision.Batch `Serial, mk ~batch:`Serial);
               (Family_decision.Batch `Grid, mk ~batch:`Grid);
             ]
            @
            (* gh-ocannl-728: the interior-batch launch order, only where there are interior batch
               loops to place — elsewhere it is the [`Grid] twin's schedule. *)
            if List.is_empty site.m_bi then []
            else [ (Family_decision.Batch `Grid_inner, mk ~batch:`Grid_inner) ]))
    else mk ~batch:`Serial
  in
  decided_choice
    [
      ( Family_decision.Pipeline `Blocktile,
        precondition_guard (with_batch_twins (matmul_blocktile_child ctx)) );
      ( Family_decision.Pipeline `Tensorized,
        precondition_guard (with_batch_twins (matmul_mma_child ctx)) );
    ]

(* The matmul family: the epilogue-fusion level (gh-ocannl-613) above one {!matmul_flavor_tree} per
   flavor. Unfused first, so the leaves keep the seeds-then-twins order the flat enumeration
   established (candidate timing order, dedup keep-first), and the search's threshold tightens over
   the unfused leaves before the twins compete. The fused flavor is a construction-time verdict of
   the root: refuted with the fusion recognizer's own reason when the base code carries no fusable
   tail ([Sched.fuse_epilogue_result] — the check runs on the base code, where the plain
   accumulation-nest site applies), so a site that mints no twins says why. Each flavor's pipelines
   are then judged under the flavor's own preconditions — the fused coverage verdict is
   flavor-indexed (gh-ocannl-577) but implied by the unfused one ([matmul_coverage_witness]), so it
   is derived from it and the alignment analysis runs twice only where the unfused flavor is
   refuted (the coalesced columns layout's fused flavor is judged on its own code,
   [matmul_coverage_view]). Both flavors' subtrees stay lazy like every other level: nothing below
   the root is built before a consumer descends into it. *)
(* gh-ocannl-1530: the workgroup-shared copy of the fusion target a fused GPU tensorized twin's
   [Fuse_epilogue] places ([epilogue_shared]; [Sched.apply_fuse_epilogue]): the whole target, as
   the gate charges it, unless the target is settled on device, judged on the base code's
   placements as the op judges them. The GPU tensorized floors charge it in their fused flavor. *)
let fused_shared_target ~(opt : LL.optimized) ~fused target =
  if fused && not (Sched.settled_on_device opt.LL.optimize_ctx.placements target) then
    [ Ir.Tnode.size_in_bytes_peek target ]
  else []

let matmul_family_tree ?coalesced ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) ~(opt : LL.optimized) site : family_tree =
  let unfused_coverage = lazy (matmul_coverage_witness ?coalesced ~opt ~fused:false site) in
  let fused_coverage fused_opt =
    lazy
      (let own () = matmul_coverage_witness ~fused_opt ?coalesced ~opt ~fused:true site in
       match coalesced with
       | Some Coalesce_columns -> own ()
       | Some Coalesce_contraction | None ->
           Option.bind (Lazy.force unfused_coverage) ~f:(fun _ -> own ()))
  in
  let flavor ~fused ~coverage_witness ~epilogue_cell_updates =
    Sspace.Child
      (lazy
        (matmul_flavor_tree ?coalesced ?capabilities ~is_gpu ~is_cpu ~limits ~coverage_witness
           ~cpu_companions:(lazy (cpu_mma_companion_writes ~opt ~fused site))
           ~epilogue_cell_updates
           ~shared_target:(fused_shared_target ~opt ~fused site.m_d)
           ~fused site))
  in
  decided_choice
    [
      ( Family_decision.Fusion `Unfused,
        flavor ~fused:false ~coverage_witness:unfused_coverage
          ~epilogue_cell_updates:(Lazy.from_val None) );
      ( Family_decision.Fusion `Fused,
        match Sched.fuse_epilogue_result ~target:site.m_d opt with
        | Error w -> Sspace.Refuted w
        | Ok fused_opt ->
            let epilogue_cell_updates =
              if is_cpu then lazy (cpu_mma_epilogue_cell_updates site fused_opt)
              else Lazy.from_val None
            in
            flavor ~fused:true ~coverage_witness:(fused_coverage fused_opt) ~epilogue_cell_updates
      );
    ]

let matmul_seed_params ?coalesced ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) ~opt site : sketch_params list =
  Sspace.leaves (matmul_family_tree ?coalesced ?capabilities ~is_gpu ~is_cpu ~limits ~opt site)

(** {2 The convolution family tree (gh-ocannl-697)}

    The conv family as a refinement tree beside {!matmul_family_tree}, on the same decision type and
    under the same root: [fusion = unfused | fused], the fused child refuted with the fusion
    recognizer's reason where the site's output feeds no fusable tail. Each flavor is its own
    subtree, judged under its own preconditions, so a fused twin is no longer a flag flipped over
    the unfused seed list: it has a verdict of its own, and a refused fused flavor leaves its
    witness. Below the root, one level per decision the flat enumeration made implicitly:

    - [conv-leg = cpu | gpu]: the implicit-GEMM pipeline's two routes (gh-ocannl-493), the one that
      does not apply to the backend kind refuted. CPU first, the order the flat list had.
    - CPU: [conv-shape = serial | grid | bm8 | bm16 | bm32] — the serial pipeline, its Grid-parallel
      flavor, and the cache-blocked row panels (gh-ocannl-500).
    - GPU: [conv-staging = plain | pipelined] above [conv-rows = whole | bm8 | bm16 | bm32], the
      pipelined geometries then committing their [twin = depth<d>] (gh-ocannl-487). Staging sits
      ABOVE the geometry so the leaves keep the flat list's order for any advertised depth list:
      every plain geometry, then each geometry's depth twins in turn.

    Every leaf is judged against the device's launch caps through {!launch_geometry_refutation}
    (gh-ocannl-739), so an over-cap geometry is refuted with the gate's own sentence instead of
    being filtered out of the list. *)

let conv_offset_witness =
  "a conv axis carries a nonzero padding offset, at which the packing anchor would mispack"

(* The CPU conv leg's packing precision (gh-ocannl-575): the site's compute precision, resolved
   through the same [Numerics.cpu_compute_prec] the emission asks, carried as [sk_pack_prec] when
   either operand reads narrower — [cpu_conv_sketch_schedule]'s [Stage]s then mint that operand's
   tiles at it. Shared by the tree (which seeds it) and the traffic floor (which prices the tiles at
   it, gh-ocannl-1489), so the two cannot disagree on a staged tile's width. *)
let cpu_conv_pack_prec ~(limits : Ir.Device_description.hardware_limits) (site : conv_site) =
  let native_fp16 = limits.Ir.Device_description.native_fp16_arithmetic in
  let comp_prec p = Ir.Numerics.cpu_compute_prec ~native_fp16_arithmetic:native_fp16 p in
  let cprec = comp_prec (Lazy.force site.c_d.Ir.Tnode.storage_prec) in
  let a_prec = conv_operand_prec site site.c_a and b_prec = conv_operand_prec site site.c_b in
  if Ir.Ops.equal_prec cprec a_prec && Ir.Ops.equal_prec cprec b_prec then None else Some cprec

(* [Stage] defaults to the read's precision, including a rounding; an explicit CPU [pack_prec]
   widens it. Price the same cells the builder mints. *)
let staged_tile_elt_bytes ~pack_prec read_prec =
  Ir.Ops.prec_in_bytes (Option.value pack_prec ~default:read_prec)

let conv_staged_tiles_bytes (site : conv_site) ~pack_prec ~m ~k ~n =
  let wa = staged_tile_elt_bytes ~pack_prec (conv_operand_prec site site.c_a)
  and wb = staged_tile_elt_bytes ~pack_prec (conv_operand_prec site site.c_b) in
  (m * k * wa) + (k * n * wb)

let conv_fragment_bytes (site : conv_site) ~m ~n =
  m * n * Ir.Ops.prec_in_bytes (Lazy.force site.c_d.Ir.Tnode.storage_prec)

let cpu_conv_panel_chunk_bytes (site : conv_site) (p : sketch_params) =
  let m = p.sk_bm and n = site.c_noc in
  let tiles = conv_staged_tiles_bytes site ~pack_prec:p.sk_pack_prec ~m ~k:site.c_nred ~n in
  if conv_fragment_certain site then tiles + conv_fragment_bytes site ~m ~n else tiles

type conv_tree_ctx = {
  ct_site : conv_site;
  ct_opt : LL.optimized;
  ct_capabilities : Ir.Device_description.codegen_capabilities;
  ct_limits : Ir.Device_description.hardware_limits;
  ct_prec : Ir.Ops.prec;
  ct_a_prec : Ir.Ops.prec;
  ct_b_prec : Ir.Ops.prec;
  ct_offset_free : bool;
  ct_n_real : int;
  ct_aligned : bool Lazy.t;
  ct_gpu_coverage : fused:bool -> string option;
  ct_direct_grid : fused:bool -> string option;
  ct_base_params : sketch_params;
}

let conv_leaf (ctx : conv_tree_ctx) p =
  match launch_geometry_refutation ~limits:ctx.ct_limits (conv_launch_geometry ctx.ct_site p) with
  | Some witness -> Sspace.Refuted witness
  | None -> Sspace.Child (lazy (Sspace.Leaf p))

(* A guard names every failing conjunct, as the census has always reported them. *)
let conv_guard conds ok =
  let failing =
    List.filter_map conds ~f:(fun (holds, why) -> if holds then None else Some (Lazy.force why))
  in
  match failing with [] -> ok () | ws -> Sspace.Refuted (String.concat ~sep:"; " ws)

(* The CPU leg: the register-tiled implicit-GEMM pipeline ([cpu_conv_sketch_schedule]). *)
let conv_cpu_leg (ctx : conv_tree_ctx) ~fused : family_child =
  let site = ctx.ct_site in
  let limits = ctx.ct_limits in
  let prec = ctx.ct_prec in
  let a_prec = ctx.ct_a_prec and b_prec = ctx.ct_b_prec in
  (* Compute-precision uniformity and vector-capability, resolved through the same
     [Numerics.cpu_compute_prec] the emission asks (gh-ocannl-575). *)
  let cprec = cpu_register_tile_prec ~limits prec in
  let uniform_vec_capable = cpu_uniform_vec_capable ~limits ~a_prec ~b_prec ~d_prec:prec in
  (* The renderer fills the widest vector the out-channel extent allows, halving where it must
     ({!Ir.Device_description.simd_lanes_for}); seeding asks the same question, or it would withhold
     candidates the renderer would in fact tile. *)
  let lanes =
    Ir.Device_description.simd_lanes_for
      ~vector_bytes:limits.Ir.Device_description.simd_vector.bytes
      ~elt_bytes:(max 1 (Ir.Ops.prec_in_bytes cprec))
      ~extent:site.c_noc
  in
  conv_guard
    [
      ( limits.Ir.Device_description.simd_vector.bytes >= 8,
        lazy
          (Printf.sprintf "the %d-byte vector file is under 8 bytes"
             limits.Ir.Device_description.simd_vector.bytes) );
      ( Option.is_some lanes,
        lazy
          (Printf.sprintf "no SIMD lane count fits the out-channel extent %d at %s" site.c_noc
             (Ir.Ops.prec_string cprec)) );
      ( uniform_vec_capable,
        lazy
          "the operands' and the accumulator's compute precisions are not one vector-capable \
           precision" );
      (site.c_fma, lazy "the accumulation is not a fused multiply-add");
      (ctx.ct_offset_free, lazy conv_offset_witness);
    ]
    (fun () ->
      let base =
        {
          ctx.ct_base_params with
          sk_epilogue = fused;
          sk_pack_prec = cpu_conv_pack_prec ~limits site;
        }
      in
      let leaf =
        make_register_tile_leaf ~limits ~comp_prec:cprec ~leaf:(conv_leaf ctx) ~dims:(fun p ->
            ((if p.sk_bm = 0 then site.c_nrow else p.sk_bm), site.c_noc))
      in
      let outer_ok = match site.c_outer with (_, n) :: _ -> n >= 2 | [] -> false in
      let no_alignment =
        Printf.sprintf
          "%d real statements and the default preset's aligned analysis gives no whole-segment Grid"
          ctx.ct_n_real
      in
      (* Grid flavors: the conv pipeline's own [Retype] annotates the conv nest. At most one
         statement beside the conv (the would-be epilogue tail, which the fused twin relocates under
         the Grid loop) is the direct form: the companion, if one remains, takes its own per-nest
         geometry ({!conv_direct_companion_geometry}) — valid on the fork-join model, and excluded
         as search economy where a companion remains ([ct_direct_grid], {!cpu_companion_exclusion},
         gh-ocannl-1609). Segments with more companions (an aligned-merged segment, e.g. lenet's
         conv+bias/relu+pooling) are proposed when the default preset's analysis Grid-annotates the
         conv nest's outermost loop ([conv_aligned_grid]) — the pipeline then adopts that
         whole-segment geometry, and its fused twin omits the preset [Retype] on the tail nest the
         fusion consumes (fuse-before-annotate, gh-ocannl-501). *)
      let direct p =
        cpu_companion_exclusion ~what:"the conv nest's own Grid loop" (ctx.ct_direct_grid ~fused)
          (fun () -> leaf p)
      in
      let grid =
        if not outer_ok then Sspace.Refuted "no outer output loop of extent at least 2"
        else if ctx.ct_n_real <= 2 then direct { base with sk_grid = true }
        else if Lazy.force ctx.ct_aligned then leaf { base with sk_grid = true }
        else Sspace.Refuted no_alignment
      in
      (* Cache-blocked row-panel flavors (gh-ocannl-500): the GEMM row split into panels of [sk_bm]
         rows ([cpu_conv_sketch_schedule]'s [sk_bm] leg), at least two (possibly padded,
         gh-ocannl-485) panels. A conv-alone segment [Grid]-parallelizes the panel loop, an
         aligned-merged segment adopts the whole-segment [Grid] geometry and blocks the row serially
         for cache residency. The whole-routine zeroed graph keeps the serial and Grid flavors: its
         [Zero_out] is in the routine, so the aligned analysis bails. *)
      (* The builder Grid-types the panel loop itself at two or fewer real statements, so there the
         flavor's own companion demand decides ([direct]): the fused flavor, whose tail the fusion
         relocates into the conv nest, passes where the unfused one is refuted (Codex P2, round 1 on
         staging#1310 -- the pre-tree gate asked for the aligned whole-segment geometry there, which
         the builder does not use, and so withheld the fused panels of an unaligned conv+tail
         segment). With more statements the builder adopts that aligned geometry, so it must exist.
      *)
      let row_block bm =
        if site.c_zeroed then
          Sspace.Refuted "the conv output's whole-node Zero_out is in this lowering (c_zeroed)"
        else if blocks_of site.c_nrow bm < 2 then
          Sspace.Refuted
            (Printf.sprintf "a %d-row panel gives fewer than two panels of the %d rows" bm
               site.c_nrow)
        else if ctx.ct_n_real <= 2 then
          (* Both staged tiles are written under the panel Grid: A depends on the panel index and B
             on the window loops inside it. The accumulator fragment, when present, also lives
             there. The aligned-merged shape has a different Grid body. *)
          let panel = { base with sk_bm = bm } in
          let bytes = cpu_conv_panel_chunk_bytes site panel in
          let cap = Lazy.force Ir.Grid_policy.per_chunk_private_bytes_cap in
          if bytes > cap then
            Sspace.Refuted
              (Printf.sprintf
                 "the row panel's privatized tiles take %d bytes per chunk, over \
                  cc_grid_private_bytes_cap = %d"
                 bytes cap)
          else direct panel
        else if Lazy.force ctx.ct_aligned then leaf { base with sk_bm = bm }
        else Sspace.Refuted no_alignment
      in
      (* The shape menu's pad waste (gh-ocannl-1393, [judge_pad_waste]): a row panel that does not
         divide the row pads it, relative to the unsplit shapes' ratio of 1. It never fires at the
         default threshold — two or more panels keep the waste under 2x — but a lowered
         [autotune_pad_waste_max] judges the panels like any geometry menu. *)
      let row_axis bm = [ ("row", site.c_nrow, bm) ] in
      subt (fun () ->
          decided_choice
            (judge_pad_waste
               ([
                  (Family_decision.Conv_shape `Serial, row_axis 0, leaf base);
                  (Family_decision.Conv_shape `Grid, row_axis 0, grid);
                ]
               @ List.map [ 8; 16; 32 ] ~f:(fun bm ->
                   (Family_decision.Conv_shape (`Row_block bm), row_axis bm, row_block bm))))))

(* The GPU leg: the staged implicit-GEMM pipeline ([gpu_conv_sketch_schedule]). *)
let conv_gpu_leg (ctx : conv_tree_ctx) ~fused : family_child =
  let site = ctx.ct_site in
  let limits = ctx.ct_limits in
  let prec = ctx.ct_prec in
  let a_prec = ctx.ct_a_prec and b_prec = ctx.ct_b_prec in
  match limits.Ir.Device_description.mma with
  | None -> Sspace.Refuted "the backend advertises no mma capability"
  | Some ({ Ir.Device_description.mma_simd_width = w; _ } as mma) -> (
      let scope = conv_mma_scope site in
      match mma_tile_for_precisions_in_scope mma ~scope ~a_prec ~b_prec ~d_prec:prec with
      | None ->
          Sspace.Refuted
            (match wide_acc_withholding mma ~scope ~d_prec:prec with
            | Some policy ->
                policy
                ^ " accumulator in the conv's emission scope, which the backend does not advertise"
            | None ->
                Printf.sprintf
                  "the backend advertises no mma tile for operands (%s, %s) with accumulator %s"
                  (Ir.Ops.prec_string a_prec) (Ir.Ops.prec_string b_prec) (Ir.Ops.prec_string prec))
      | Some (tm_t, tn_t, tk_t) ->
          (* The site's covering zero is the pipeline's to annotate, whichever form it arrives in: a
             GPU fission segment's folded per-cell companion, or — on a whole-routine lowering
             ([c_zeroed]) — the whole-node [Zero_out], which [conv_zero_geometry] expands into that
             same nest (gh-ocannl-503). The coverage query ([conv_companion_geometry]) excludes it
             either way.

             Companion coverage (gh-ocannl-1406): the builder's own [companion_geometry] verdict,
             not a statement count, judged per fusion flavor ([ct_gpu_coverage], gh-ocannl-697): an
             unfused flavor whose tail cannot follow the accumulation nest's chain is refuted here,
             while its fused flavor, whose demand skips that tail, keeps its geometries. *)
          conv_guard
            [ (ctx.ct_offset_free, lazy conv_offset_witness) ]
            (fun () ->
              match ctx.ct_gpu_coverage ~fused with
              | Some w -> Sspace.Refuted w
              | None ->
                  (* Pad-composition seeding (gh-ocannl-485): non-multiple column, reduction and row
                     extents pad to the intrinsic tile (the seed carries the multiples in
                     [sk_bn]/[sk_bk]/[sk_tm], 0 = already a multiple) and [Tensorize] masks the
                     edges. The intrinsic-tile divisibility of the row is a PER-BLOCK property
                     (gh-ocannl-500): a blocked flavor's micro-kernel row is [sk_bm], a multiple of
                     the intrinsic row tile, while column and reduction stay whole-extent tensorized
                     (blocking them would exceed the three-[Grid]-slot budget on 2-D convs). *)
                  let noc_p = blocks_of site.c_noc tn_t * tn_t in
                  let nred_p = blocks_of site.c_nred tk_t * tk_t in
                  let rows_p = blocks_of site.c_nrow tm_t * tm_t in
                  let pad_m, pad_n, pad_k = conv_gpu_pad_multiples site (tm_t, tn_t, tk_t) in
                  (* The gate's own charge ([Sched.kernel_workgroup_bytes]): each tile one array of
                     [copies] rotating copies, rounded to the backend's allocation granule, plus the
                     per-kernel tile-MMA scratch of the site's triple, which every completion's
                     [Tile_mma] carries (gh-ocannl-1330, gh-ocannl-1255). Each tile at its own
                     operand's read precision, the precision [gpu_conv_sketch_schedule]'s [Stage]
                     (no [tile_prec]) declares it at: a mixed-precision site's narrow operand tiles
                     are not priced at its wide accumulator (gh-ocannl-1452). A geometry whose
                     accumulator is masked ([acc_masked]) also places its accumulator fragment,
                     [rows x noc_p] at the output's storage precision, in workgroup-shared memory
                     ([Sched.contract_tensorized_accumulator]'s [shared_frag]: a staged pipeline
                     under pad masks); otherwise it stays in simdgroup fragments. A reduction pad
                     alone masks nothing: [Tensorize] discharges its guard, the staged operands'
                     padded slots being exact zeros. The fused flavor also places the conv output,
                     whole, in workgroup-shared memory unless it is settled on device
                     ([fused_shared_target], gh-ocannl-1530). *)
                  let memory_witness ~copies ~acc_masked rows =
                    gpu_mma_workgroup_memory_witness ~limits ~capabilities:ctx.ct_capabilities
                      ~workgroup_threads:mma.Ir.Device_description.mma_simd_width ~a_prec ~b_prec
                      ~d_prec:prec
                      ~shared_target:(fused_shared_target ~opt:ctx.ct_opt ~fused site.c_d)
                      ~staged_dims:(Some (rows, noc_p, nred_p))
                      ~masked_fragment:acc_masked ~depth:copies
                      ~format_witness:(fun
                          ~staged:_
                          ~bytes
                          ~depth
                          ~scratch:_
                          ~masked_arrays:_
                          ~shared_target:_
                          ~cap
                        ->
                        Printf.sprintf
                          "staged tiles need %d bytes of workgroup memory%s, exceeding the %d-byte \
                           limit"
                          bytes
                          (if depth > 1 then Printf.sprintf " at pipeline depth %d" depth else "")
                          cap)
                  in
                  (* A geometry whose [Tensorize] masks the accumulator: a column pad, or a row pad
                     or row block that does not divide the row extent. *)
                  let acc_masked p = seed_pads_mask_accumulator (conv_pads site p) in
                  let gpu_base =
                    {
                      ctx.ct_base_params with
                      sk_gpu = true;
                      sk_simd = w;
                      sk_epilogue = fused;
                      sk_bn = pad_n;
                      sk_bk = pad_k;
                    }
                  in
                  (* One geometry of the menu: its single-copy judgment, then — under the pipelined
                     staging — its depth twins, each judged at its own footprint. Legality beats
                     policy: the multiplied footprint refutes before the measured-cost exclusions
                     apply. *)
                  let geometry ~pipelined bm =
                    let p0, rows =
                      if bm = 0 then ({ gpu_base with sk_tm = pad_m }, rows_p)
                      else ({ gpu_base with sk_bm = bm }, bm)
                    in
                    let single =
                      if bm > 0 && bm % tm_t <> 0 then
                        Some (Printf.sprintf "row block not a multiple of the %d-row mma tile" tm_t)
                      else if bm > 0 && blocks_of site.c_nrow bm < 2 then
                        Some
                          (Printf.sprintf "row block gives fewer than two blocks of the %d rows"
                             site.c_nrow)
                      else memory_witness ~copies:1 ~acc_masked:(acc_masked p0) rows
                    in
                    match single with
                    | Some w -> Sspace.Refuted w
                    | None when not pipelined -> conv_leaf ctx p0
                    | None ->
                        subt (fun () ->
                            decided_choice
                              (judge_depth_twins
                                 ~memory_witness:(fun ~depth ->
                                   memory_witness ~copies:depth ~acc_masked:(acc_masked p0) rows)
                                 ~a_prec ~b_prec
                                 ~async_floor_witness:
                                   "below the async arms' 4-byte element floor: only the \
                                    synchronous copy would render, so the twin could only pay the \
                                    doubled footprint (Codex P2 on PR #317)"
                                 ~refute_twin_before_exclude:true
                                 ~mk_twin:(fun d -> conv_leaf ctx { p0 with sk_depth = d })
                                 mma.Ir.Device_description.mma_pipeline_depths))
                  in
                  (* The geometry menu's pad waste (gh-ocannl-1393, [judge_pad_waste]): the row
                     padded to the row block (the intrinsic row tile for the whole extent), the
                     out-channel and reduction extents to the intrinsic tile. Those two are
                     site-wide — every geometry pads them alike — so they cancel in the relative
                     judgment: a small-channel site is never excluded for its channel pads, since
                     the menu has no less-padded sibling to replace it with, and the least-padded
                     geometry is never excluded. What the menu judges is the row: never at the
                     default threshold (two or more row blocks keep their waste under 2x), but under
                     a lowered [autotune_pad_waste_max]. *)
                  let menu ~pipelined () =
                    decided_choice
                      (judge_pad_waste
                         (List.map [ 0; 8; 16; 32 ] ~f:(fun bm ->
                              ( Family_decision.Conv_rows bm,
                                [
                                  ("row", site.c_nrow, if bm = 0 then tm_t else bm);
                                  ("oc", site.c_noc, tn_t);
                                  ("red", site.c_nred, tk_t);
                                ],
                                geometry ~pipelined bm ))))
                  in
                  subt (fun () ->
                      decided_choice
                        [
                          (Family_decision.Conv_staging `Plain, subt (menu ~pipelined:false));
                          ( Family_decision.Conv_staging `Pipelined,
                            if List.is_empty mma.Ir.Device_description.mma_pipeline_depths then
                              Sspace.Refuted "the backend advertises no pipelined staging depth"
                            else subt (menu ~pipelined:true) );
                        ])))

(* The conv family's verdicts on one site, decided once and shared by both fusion flavors: every
   gate below is flavor-independent, so each flavor's subtree reads the same judgments (forced on
   first use) and only its leaves' [sk_epilogue] differs. *)
let conv_family_tree ?(capabilities = Ir.Device_description.no_codegen_capabilities) ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) ~(opt : LL.optimized) (site : conv_site) :
    family_tree =
  let prec = Lazy.force site.c_d.Ir.Tnode.storage_prec in
  let a_prec = conv_operand_prec site site.c_a and b_prec = conv_operand_prec site site.c_b in
  (* Strided rows are seeded (gh-ocannl-502): the row's tile part in the input access is the single
     term [stride*row] — the kernel-window symbol lands in the outer part, at the staging anchor —
     so the compacting [Stage] packs the window densely, which satisfies [Tensorize]'s
     unit-coefficient index discipline. Every axis must still be offset-free — which padded convs
     from the tensor front end are: the halo is part of the physically padded buffer, buffer indices
     absorb the shift, and [Stage]'s edge guards compare against the padded [Tn.dims] (pinned by the
     cvp leg of schedule_conv_gemm). The gate is defense-in-depth against hand-built [Low_level]
     sites with genuine offsets, where the packing anchor would mispack (Codex P1 on PR #168).
     Candidates are timed, not value-checked, so unsound seeds must not be proposed at all; both
     legs pack through the same [Stage] decomposition. *)
  let offset_free = List.for_all site.c_axes ~f:(fun cx -> cx.cx_offset = 0) in
  let n_real = List.length (conv_real_stmts site opt) in
  let aligned = lazy (Option.is_some (conv_aligned_grid site opt)) in
  (* The flavor-indexed builder preconditions (gh-ocannl-697): each fusion flavor judged by its own
     companion demand. The fused demand is a subset of the unfused one (it skips the tail), so an
     unfused pass implies the fused one and the fused query runs only where the unfused one fails,
     as in [matmul_family_tree]. *)
  let flavor_indexed judge =
    let unfused = lazy (judge ~fused:false) in
    let fused = lazy (match Lazy.force unfused with None -> None | Some _ -> judge ~fused:true) in
    fun ~fused:f -> Lazy.force (if f then fused else unfused)
  in
  let gpu_coverage = flavor_indexed (fun ~fused -> conv_coverage_witness ~opt ~fused site) in
  let direct_grid = flavor_indexed (fun ~fused -> conv_direct_companion_writes ~opt ~fused site) in
  let base = { default_sketch_params with sk_mma = true; sk_conv = true } in
  let ctx =
    {
      ct_site = site;
      ct_opt = opt;
      ct_capabilities = capabilities;
      ct_limits = limits;
      ct_prec = prec;
      ct_a_prec = a_prec;
      ct_b_prec = b_prec;
      ct_offset_free = offset_free;
      ct_n_real = n_real;
      ct_aligned = aligned;
      ct_gpu_coverage = gpu_coverage;
      ct_direct_grid = direct_grid;
      ct_base_params = base;
    }
  in
  (* A target's absent leg is outside its search space. Reserve refutations for pipelines the target
     actually offers, so the census reports gates that can affect this search. *)
  let flavor ~fused =
    if not (is_cpu || is_gpu) then Sspace.Refuted "neither a CPU nor a GPU target"
    else
      Sspace.Child
        (lazy
          (let cpu =
             if is_cpu then [ (Family_decision.Conv_leg `Cpu, conv_cpu_leg ctx ~fused) ] else []
           in
           let gpu =
             if is_gpu then [ (Family_decision.Conv_leg `Gpu, conv_gpu_leg ctx ~fused) ] else []
           in
           decided_choice (cpu @ gpu)))
  in
  (* Unfused first, so the leaves keep the seeds-then-twins order the flat enumeration established
     (candidate timing order, dedup keep-first). The fused flavor is a construction-time verdict of
     the root, as in {!matmul_family_tree}: refuted with the fusion recognizer's own reason when the
     base code carries no fusable tail. The whole-window accumulator contraction
     ([contract_tensorized_accumulator], gh-ocannl-501) lands the fragment store-back after the full
     kernel window, so [Fuse_epilogue]'s exactly-once check passes by construction on every conv
     flavor, multi-window (2-D) convs included. *)
  decided_choice
    [
      (Family_decision.Fusion `Unfused, flavor ~fused:false);
      ( Family_decision.Fusion `Fused,
        match Sched.fuse_epilogue_witness ~target:site.c_d opt with
        | Some w -> Sspace.Refuted w
        | None -> flavor ~fused:true );
    ]

let conv_sketch_tree ?capabilities ~is_gpu ~is_cpu ~(limits : Ir.Device_description.hardware_limits)
    (opt : LL.optimized) : family_tree option =
  Option.map (detect_conv opt.LL.llc) ~f:(fun site ->
      conv_family_tree ?capabilities ~is_gpu ~is_cpu ~limits ~opt site)

(** {2 The composed seed list} *)

(* What one lowering's family seeding found (gh-ocannl-1407): the family that claimed it, with the
   tree its seeds are the leaves of. *)
type family_seeding =
  | Seeding_matmul of { site : matmul_site; tree : family_tree }
  | Seeding_conv of { site : conv_site; real_stmts : int; tree : family_tree }
  | Seeding_none

(* The families composed into the seed list the search enumerates: the matmul family when a matmul
   site is detected, else the convolution family. Both are refinement trees rooted at the
   epilogue-fusion level (gh-ocannl-613, gh-ocannl-697), so the seeds are the claiming tree's
   leaves, fused twins included, each flavor under its own preconditions. Returned beside the seeds,
   so the seeding census reports the verdicts the seeds came from. *)
let claimed_family ?capabilities ~is_gpu ~is_cpu ~(limits : Ir.Device_description.hardware_limits)
    (opt : LL.optimized) : family_seeding =
  match detect_matmul_canonical opt with
  | Some (site, _, opt) ->
      Seeding_matmul
        { site; tree = matmul_family_tree ?capabilities ~is_gpu ~is_cpu ~limits ~opt site }
  | None -> (
      match detect_conv opt.LL.llc with
      | None -> Seeding_none
      | Some site ->
          Seeding_conv
            {
              site;
              real_stmts = List.length (conv_real_stmts site opt);
              tree = conv_family_tree ?capabilities ~is_gpu ~is_cpu ~limits ~opt site;
            })

let family_seeding ?capabilities ~is_gpu ~is_cpu ~(limits : Ir.Device_description.hardware_limits)
    (opt : LL.optimized) : family_seeding * sketch_params list =
  let family = claimed_family ?capabilities ~is_gpu ~is_cpu ~limits opt in
  ( family,
    match family with
    | Seeding_matmul { tree; _ } | Seeding_conv { tree; _ } -> Sspace.leaves tree
    | Seeding_none -> [] )

let no_matmul_site_witness =
  "no matmul site: no accumulation nest classifies as a contraction, directly or through the \
   enabling interchange"

let no_conv_site_witness =
  "no conv site: no accumulation nest carries the implicit-GEMM convolution fingerprint"

(* The combined view's refutation of the conv family on a site both detectors claim: matmul keeps
   its precedence, so a lowering seeds one family. *)
let matmul_precedence_witness =
  "a conv site, but the matmul family claims the lowering first: a lowering seeds one family"

(* The combined view (gh-ocannl-1488): a [family = matmul | conv] root above the claiming family's
   own tree, so the family choice is a decision with witnesses like every level below it. Each
   family is judged on the site's own shape — its own detector — and a refuted family says why; the
   claiming family's child is the tree {!family_seeding} built, so the leaves (the seed list) are
   unchanged. Both detectors can only agree on a site the matmul classifier admits and the conv one
   does too, which [classify_matmul]'s rules close (a 1x1 window is a plain GEMM, and the conv
   detector refuses singleton kernel axes); should both claim one, matmul keeps its precedence and
   the conv child is refuted with that witness rather than seeding a second family. [None] when
   neither family has a site, as before. The search driver's entry into the family space
   ({!Autotune_core.model_family_search}), unforced below the claiming family's root. *)
let sketch_family_tree ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized) : family_tree option =
  let root ~matmul ~conv =
    Some
      (decided_choice
         [ (Family_decision.Family `Matmul, matmul); (Family_decision.Family `Conv, conv) ])
  in
  match claimed_family ?capabilities ~is_gpu ~is_cpu ~limits opt with
  | Seeding_matmul { tree; _ } ->
      root
        ~matmul:(Sspace.Child (Lazy.from_val tree))
        ~conv:
          (Sspace.Refuted
             (match detect_conv opt.LL.llc with
             | None -> no_conv_site_witness
             | Some _ -> matmul_precedence_witness))
  | Seeding_conv { tree; _ } ->
      root ~matmul:(Sspace.Refuted no_matmul_site_witness) ~conv:(Sspace.Child (Lazy.from_val tree))
  | Seeding_none -> None

let sketch_seed_params ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized) : sketch_params list =
  snd (family_seeding ?capabilities ~is_gpu ~is_cpu ~limits opt)

(* The coalesced branch's seeds (gh-ocannl-1165, gh-ocannl-1279): per layout, the matmul family
   enumerated over the prepared coalesced code ([coalesced]), so every refutation — launch caps,
   companion coverage of the merged chain, divisibility, workgroup memory — is judged on the site
   the schedule will actually build, and each leaf is stamped with its layout. A separate branch
   beside {!sketch_seed_params}, not a level of its tree: the tree is over one lowering, this branch
   over others. Columns first, then the contraction, whose leaves come from its own K menu
   ([matmul_flavor_tree ~coalesced]); a site has at most one pair of each. GPU leaves only.

   What each layout admits follows from WHAT it flattens. The columns layout flattens the
   accumulator: [Tensorize] reads the output fragment axis by axis and declines a [Sub_axis] there,
   so it keeps the scalar blocktile leaves (the residual it targets is the scalar family's tile
   extent anyway: #915 closed the tensorized gap on CUDA tf32), and their fused twins where the
   tail's own pair flattens alike (gh-ocannl-1306). Beside such a tail the twins are all it has: the
   tail left as a nest of its own cannot follow the merged chain, which refutes the unfused
   flavor. The contraction layout flattens only the
   operands, and every pipeline it seeds stages them first, so the micro-kernel reads dense tiles
   and the accumulator is the site's own (gh-ocannl-1459): it admits the scalar leaves, the STAGED
   tensorized ones (its mma menu has no unstaged geometry, [matmul_flavor_tree]), and both their
   fused twins. The CPU pipelines' hoisted packing is not reached: its link-time packing program
   addresses each source axis by its own dim, and refuses a flattened source. The probe's minted
   symbols are discarded: the seeds carry none, and a seeding pass must not shift the names every
   later compile mints. *)
(* Each layout's verdict, for the seeding census (gh-ocannl-1407): its seeds, and [cv_refusal]
   exactly when it has none. Empty off GPU. *)
type coalesced_verdict = {
  cv_layout : coalesce_layout;
  cv_output_dims : (int * int) option;
  cv_seeds : sketch_params list;
  cv_refusal : string option;
}

(* [coalesced_seed_params] per layout, columns then contraction, refusals named; empty off GPU.
   Hermetic like it. *)
let coalesced_seeding ?site ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized) : coalesced_verdict list
    =
  if not is_gpu then []
  else
    Idx.discarding_symbols (fun () ->
        let site = match site with Some _ -> site | None -> detect_matmul opt.LL.llc in
        List.map [ Coalesce_columns; Coalesce_contraction ] ~f:(fun layout ->
            let refused why =
              { cv_layout = layout; cv_output_dims = None; cv_seeds = []; cv_refusal = Some why }
            in
            let admitted, admits =
              match layout with
              | Coalesce_columns ->
                  ((fun p -> p.sk_gpu && not p.sk_mma), "GPU scalar-blocktile leaf")
              | Coalesce_contraction ->
                  (* The menu proposes no unstaged tensorized geometry; the filter restates the
                     boundary so a menu change cannot cross it silently. *)
                  ((fun p -> p.sk_gpu && ((not p.sk_mma) || p.sk_bk > 0)), "staged GPU leaf")
            in
            match coalesced_at_site ~layout site opt with
            | None -> refused "no such loop pair at a matmul site, or the Coalesce op declines it"
            | Some (_, prepared, checked) -> (
                let detected =
                  match checked with Some _ -> checked | None -> detect_matmul prepared.LL.llc
                in
                match detected with
                | None -> refused "the coalesced code re-detects no matmul site"
                | Some site -> (
                    let seeds =
                      matmul_seed_params ~coalesced:layout ?capabilities ~is_gpu ~is_cpu ~limits
                        ~opt:prepared site
                      |> List.filter_map ~f:(fun p ->
                          if admitted p then Some { p with sk_coalesce = Some layout } else None)
                    in
                    match seeds with
                    | [] -> refused ("the coalesced site's family has no " ^ admits)
                    | _ ->
                        {
                          cv_layout = layout;
                          cv_output_dims = Some (site.m_ni, site.m_nj);
                          cv_seeds = seeds;
                          cv_refusal = None;
                        }))))

let coalesced_seed_params ?site ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized) : sketch_params list =
  List.concat_map (coalesced_seeding ?site ?capabilities ~is_gpu ~is_cpu ~limits opt) ~f:(fun v ->
      v.cv_seeds)

(* gh-ocannl-1736: a seed's pads, judged on the site of the family that seeded it: [None] for a seed
   the predicates do not judge (a CPU or scalar seed, a coalesced layout's). *)
let seeding_seed_pads (family : family_seeding) (p : sketch_params) : seed_pad list option =
  match family with
  | Seeding_matmul { site; _ } -> matmul_seed_pads site p
  | Seeding_conv { site; _ } -> conv_seed_pads site p
  | Seeding_none -> None

(** {2 The seeding census (gh-ocannl-1407)}

    Seeding refusals are decided before any candidate exists, so neither the decline report nor
    [schedule_log_declines] (render and compile declines) can see them. The census reads them off
    the judgment the seeds came from: per lowering, the statements and whole-node zeros it holds,
    every top-level conv nest, the family that claimed it, and that family's refusing gates. *)

type seeding_census = {
  sc_stmts : int;
  sc_whole_zeros : int;
  sc_conv_nests : (Ir.Tnode.t * bool) list;
  sc_family : family_seeding;
  sc_seeds : sketch_params list;
  sc_coalesced : coalesced_verdict list option;
}

let seeding_census ?(coalesced = false) ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized) : seeding_census =
  (* A dry run: the symbols any probe mints are rewound, so taking a census never shifts the names
     later compiles mint. *)
  Idx.discarding_symbols (fun () ->
      let sc_family, sc_seeds = family_seeding ?capabilities ~is_gpu ~is_cpu ~limits opt in
      let stmts = strip_stmts (LL.flat_lines [ opt.LL.llc ]) in
      (* A whole-node [Zero_out] or its expanded covering nest, as the seeding's companion
         accounting reads it. *)
      let zeroed = List.filter_map stmts ~f:LL.zero_initializer_target in
      let sc_conv_nests =
        List.filter_map stmts ~f:(fun stmt ->
            Option.map (detect_conv stmt) ~f:(fun site ->
                (site.c_d, List.exists zeroed ~f:(Ir.Tnode.equal site.c_d))))
      in
      {
        sc_stmts = List.length stmts;
        sc_whole_zeros = List.length zeroed;
        sc_conv_nests;
        sc_family;
        sc_seeds;
        sc_coalesced =
          (if coalesced then Some (coalesced_seeding ?capabilities ~is_gpu ~is_cpu ~limits opt)
           else None);
      })

let seeding_census_prefix = "autotune-seeding:"

let seeding_census_lines ~where (c : seeding_census) : string list =
  let line fmt = Printf.ksprintf (fun s -> seeding_census_prefix ^ " " ^ s) fmt in
  let detail fmt = Printf.ksprintf (fun s -> seeding_census_prefix ^ "   " ^ s) fmt in
  let verdicts tree =
    Printf.sprintf " refuted=%d excluded=%d"
      (List.length (Sspace.refutations tree))
      (List.length (Sspace.exclusions tree))
  in
  let family, site, verdicts =
    match c.sc_family with
    | Seeding_none -> ("none", "", "")
    | Seeding_matmul { site; tree } ->
        ( "matmul",
          Stdlib.Format.asprintf " site=%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name site.m_d),
          verdicts tree )
    | Seeding_conv { site; tree; _ } ->
        ( "conv",
          Stdlib.Format.asprintf " site=%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name site.c_d),
          verdicts tree )
  in
  let head =
    line "where=%S stmts=%d whole_zeros=%d family=%s%s seeds=%d%s%s" where c.sc_stmts
      c.sc_whole_zeros family site (List.length c.sc_seeds) verdicts
      (match c.sc_coalesced with
      | None -> ""
      | Some vs ->
          Printf.sprintf " coalesced_seeds=%d"
            (List.sum (module Int) vs ~f:(fun v -> List.length v.cv_seeds)))
  in
  (* One line per distinct witness, in traversal order, with its multiplicity and the first refuted
     commitment's path — the same rendering for both families, whose refusals are both their trees'
     refutations (gh-ocannl-697). *)
  let refutation_lines tree =
    let counts = Hashtbl.create (module String) in
    let firsts =
      List.filter (Sspace.refutations tree) ~f:(fun (_, witness) ->
          let seen = Hashtbl.mem counts witness in
          Hashtbl.incr counts witness;
          not seen)
    in
    List.map firsts ~f:(fun (path, witness) ->
        detail "refuted x%d at %s: %s" (Hashtbl.find_exn counts witness)
          (Sspace.render_path ~label:Family_decision.to_label path)
          witness)
  in
  let family_details =
    match c.sc_family with
    | Seeding_none -> []
    | Seeding_matmul { tree; _ } -> refutation_lines tree
    | Seeding_conv { site; real_stmts; tree } ->
        detail "conv site %s: zeroed=%b real_stmts=%d"
          (Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name site.c_d))
          site.c_zeroed real_stmts
        :: refutation_lines tree
  in
  (* gh-ocannl-1736: the axes that padded each seed, one line per distinct reason with its seed
     count, from the very predicates the seeding charged the masked accumulator tile by
     ({!seeding_seed_pads}). A row or column pad masks the accumulator; a reduction pad alone masks
     nothing, and is reported apart so it is never read as one. *)
  let pad_lines =
    let role_name = function
      | Pad_row -> "row"
      | Pad_column -> "column"
      | Pad_reduction -> "reduction"
    in
    let reason pads =
      let axis sp =
        Printf.sprintf "the %s axis (extent %d, padded to the %d-wide block)"
          (role_name sp.pad_role) sp.pad_extent sp.pad_block
      in
      let acc, red = List.partition_tf pads ~f:(fun sp -> Sched.acc_masked sp.pad_role) in
      let red_note =
        match red with
        | [] -> ""
        | red ->
            "; "
            ^ String.concat ~sep:" and " (List.map red ~f:axis)
            ^ " is discharged by the zero-fringe staged tiles"
      in
      match acc with
      | [] ->
          "reduction pad only, no accumulator mask: "
          ^ String.concat ~sep:" and " (List.map red ~f:axis)
      | acc ->
          "pad-masked accumulator, forced by "
          ^ String.concat ~sep:" and " (List.map acc ~f:axis)
          ^ red_note
    in
    let counts = Hashtbl.create (module String) in
    let order =
      List.filter_map c.sc_seeds ~f:(fun p ->
          match seeding_seed_pads c.sc_family p with
          | None | Some [] -> None
          | Some pads ->
              let r = reason pads in
              let seen = Hashtbl.mem counts r in
              Hashtbl.incr counts r;
              if seen then None else Some r)
    in
    List.map order ~f:(fun r -> detail "%s (x%d)" r (Hashtbl.find_exn counts r))
  in
  let nests =
    match c.sc_conv_nests with
    | [] -> []
    | nests ->
        [
          detail "conv nests ([Z] = zeroed in this lowering): %s"
            (String.concat ~sep:" "
               (List.map nests ~f:(fun (tn, z) ->
                    Stdlib.Format.asprintf "%a%s" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name tn)
                      (if z then "[Z]" else ""))));
        ]
  in
  let coalesced =
    List.map (Option.value c.sc_coalesced ~default:[]) ~f:(fun v ->
        let layout =
          match v.cv_layout with
          | Coalesce_columns -> "columns"
          | Coalesce_contraction -> "contraction"
        in
        match v.cv_refusal with
        | Some why -> detail "coalesced %s: refused: %s" layout why
        | None ->
            (* The leaves' distinct geometries, in seeding order (gh-ocannl-1459): the batch,
               epilogue and twin flavors of one geometry share its entry, so the line says which
               tiles the layout seeds without restating every flavor. *)
            let geometry (q : sketch_params) =
              if q.sk_mma then Printf.sprintf "mma %dx%dx%d" q.sk_bm q.sk_bn q.sk_bk
              else Printf.sprintf "%dx%dx%d/%dx%d" q.sk_bm q.sk_bn q.sk_bk q.sk_tm q.sk_tn
            in
            let geometries =
              List.fold v.cv_seeds ~init:[] ~f:(fun acc q ->
                  let g = geometry q in
                  if List.mem acc g ~equal:String.equal then acc else g :: acc)
              |> List.rev
            in
            detail "coalesced %s: %d seeds: %s" layout (List.length v.cv_seeds)
              (String.concat ~sep:" " geometries))
  in
  (head :: family_details) @ pad_lines @ coalesced @ nests

(* The exported tree view of the matmul family alone (site detection included);
   {!sketch_family_tree} is the view of whichever family claims the lowering. *)
let matmul_sketch_tree_of_canonical ?capabilities ~is_gpu ~is_cpu ~limits (site, _, opt) =
  matmul_family_tree ?capabilities ~is_gpu ~is_cpu ~limits ~opt site

let matmul_sketch_tree ?capabilities ~is_gpu ~is_cpu
    ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized) : family_tree option =
  Option.map (detect_matmul_canonical opt)
    ~f:(matmul_sketch_tree_of_canonical ?capabilities ~is_gpu ~is_cpu ~limits)

(* gh-ocannl-514 phase 5 / gh-ocannl-740 / gh-ocannl-1609: selective policy lifts via
   {!Sspace.lift_where}, matching each exclusion's typed policy tag rather than witness prose.
   Laziness is preserved and lifted branches remain subject to legality and other policies. *)
let lift_geometry_lattice (tree : family_tree) : family_tree =
  Sspace.lift_where ~f:(equal_exclusion_policy Geometry_lattice) tree

let lift_pad_waste (tree : family_tree) : family_tree =
  Sspace.lift_where ~f:(equal_exclusion_policy Pad_waste) tree

let lift_cpu_companions (tree : family_tree) : family_tree =
  Sspace.lift_where ~f:(equal_exclusion_policy Cpu_companions) tree

(* gh-ocannl-1489: the conv family's certain-traffic increment. Both legs end in the same staging
   ([cpu_conv_sketch_schedule], [gpu_conv_sketch_schedule]): [Stage c_a [row; red]] and [Stage c_b
   [red; oc]], then [Tensorize]. Each [Stage] mints a FRESH tile node — absent from the base
   program, so whatever [Cost_model.analyze] charges it is additional to the base nodes the
   schedule-invariant floor already counts — sized by the tile part's range over the tile loops (a
   strided row is compacted by [Schedule.stage_compaction_factor], so the stride does not enlarge
   it). The load nest writes every slot (edge guards store 0 into the fringe), and the micro-kernel
   reads every slot through [Tile_mma]'s fallback, which [Low_level.affine_accesses] walks.
   [analyze] charges a node [min (node bytes, sum of its per-access images)], guarded accesses
   counted taken — an upper bound on its distinct cells — so each tile node is charged at least one
   whole tile written and one read: [2 * (M*K*wA + K*N*wB)]. The accumulator fragment adds [2 *
   M*N*wD] where its contraction is certain (gh-ocannl-1601, [fragment] below).

   - CPU leg: M is the GEMM row ([Conv_shape `Serial | `Grid]) or the panel's [bm] rows ([`Row_block
   bm], the row padded to a multiple of it); K and N the reduction and out-channel extents,
   unpadded; the widths those of the tiles' own precision ([cpu_conv_pack_prec]: the packing
   precision where an operand stores narrower, [Stage] admitting exact widenings only). - GPU leg: K
   and N padded to the selected format's intrinsic tile (the tree's own resolver,
   [mma_tile_for_precisions_in_scope] at [conv_mma_scope]); M the row block, or the row padded to
   the intrinsic row tile at [Conv_rows 0]; the operands' storage widths ([tile_prec = None]). No
   format tile refutes the leg, and the increment is then vacuous: zero.

   Zero until the row geometry commits — every prefix above it, whatever the leg, prices nothing —
   so the increment is monotone along every path without restating the menus' feasibility here.
   Below it the fusion flavor, the staging, the register tile and the pipelined depth change
   nothing: a rotating tile keeps its logical dimensions ([Schedule.apply_stage] records the depth
   in [opt.pipelined]), and its extra copies are not counted. Pinned by test/operations/
   conv_family_tree against every leaf's scheduled [analyze] (the soundness oracle). *)
let conv_path_traffic_floor ~(limits : Ir.Device_description.hardware_limits) (site : conv_site) :
    Family_decision.path -> int =
  (* gh-ocannl-1601 / gh-ocannl-1856: the accumulator fragment. [Tensorize]'s contraction
     ([Sched.contract_tensorized_accumulator]) mints a fresh [m x n] node at the output's storage
     precision wherever a serial loop of more than one iteration encloses the micro-kernel without
     indexing the accumulator — on the conv pipelines, the outermost kernel-window loop, which every
     detected site has ([conv_fragment_certain]). Its init-load writes every slot and its store-back
     reads every slot, so [analyze] charges it at least one whole fragment written and one read,
     counted guards-taken. A masked loop site of the staged GPU pipeline also stages it through a
     padded scratch tile ([pad_scratch], gh-ocannl-1736; [conv_acc_masked]: on the GPU leg a row or
     column pad): a second such node. *)
  let accumulator ~gpu ~masked ~m ~n =
    let tile certain = if certain then 2 * conv_fragment_bytes site ~m ~n else 0 in
    tile (conv_fragment_certain site) + tile (conv_pad_scratch_certain site ~gpu ~masked)
  in
  let tiles ~pack_prec ~m ~k ~n = 2 * conv_staged_tiles_bytes site ~pack_prec ~m ~k ~n in
  let cpu =
    lazy
      (let pack_prec = cpu_conv_pack_prec ~limits site in
       fun bm ->
         let m = if bm = 0 then site.c_nrow else bm in
         tiles ~pack_prec ~m ~k:site.c_nred ~n:site.c_noc
         + accumulator ~gpu:false ~masked:(cpu_conv_acc_masked site ~bm) ~m ~n:site.c_noc)
  in
  let gpu =
    lazy
      (Option.bind limits.Ir.Device_description.mma ~f:(fun mma ->
           let d_prec = Lazy.force site.c_d.Ir.Tnode.storage_prec in
           let a_prec = conv_operand_prec site site.c_a
           and b_prec = conv_operand_prec site site.c_b in
           mma_tile_for_precisions_in_scope mma ~scope:(conv_mma_scope site) ~a_prec ~b_prec ~d_prec)
      |> Option.map ~f:(fun ((tm_t, tn_t, tk_t) as tile) ->
          let pad n t = blocks_of n t * t in
          let k = pad site.c_nred tk_t and n = pad site.c_noc tn_t in
          let sk_tm, sk_bn, sk_bk = conv_gpu_pad_multiples site tile in
          fun bm ->
            let m = if bm = 0 then pad site.c_nrow tm_t else bm in
            (* [conv_pads] ignores [sk_tm] under a row block, so the multiples pass as seeded. *)
            let masked = gpu_conv_acc_masked site ~bm ~tm:sk_tm ~bn:sk_bn ~bk:sk_bk in
            tiles ~pack_prec:None ~m ~k ~n + accumulator ~gpu:true ~masked ~m ~n))
  in
  fun path ->
    List.fold path ~init:0 ~f:(fun acc (_, d) ->
        match d with
        | Family_decision.Conv_shape (`Serial | `Grid) -> Lazy.force cpu 0
        | Family_decision.Conv_shape (`Row_block bm) -> Lazy.force cpu bm
        | Family_decision.Conv_rows bm ->
            Option.value_map (Lazy.force gpu) ~default:0 ~f:(fun f -> f bm)
        | _ -> acc)

(* gh-ocannl-514 phase 5: the certain-traffic increment of a family-tree decision path — bytes that
   {e every} completion below the path moves beyond the schedule-invariant
   [Cost_model.completion_floor], mirroring [Cost_model.analyze]'s counting downward so the composed
   bound stays below every leaf's model score. The committed staging decisions are READ OFF THE
   PATH'S DATA (gh-ocannl-591): each entry is a [Family_decision.t], so a geometry commitment is the
   geometry, a lattice box is its own interval, and the display labels this used to re-parse are
   nothing but a rendering — rewording one can no longer make the arms fall through and zero the
   increment. A box contributes its most favorable (smallest-tiles) corner, so the increment is
   monotone in refinement like the floor it extends. Staged operand tiles are distinct nodes whose
   distinct-cell footprints [analyze] charges on every staged leaf (reads and writes for the
   in-kernel GPU stages; reads only for the CPU packed panels, whose hoisted flavors write at link
   time); everything not certain contributes zero. The decision also says which pipeline minted it
   (a [Gpu_mma] geometry is a GPU tensorized commitment by construction), so the floor no longer
   needs the caller's backend kind alongside the path. *)
let sketch_path_traffic_floor ~(limits : Ir.Device_description.hardware_limits) (opt : LL.optimized)
    : Family_decision.path -> int =
  match detect_matmul_canonical opt with
  | None -> (
      (* [claimed_family]'s order: the conv family claims a lowering only where no matmul site does,
         so the conv branch prices exactly the paths of the tree that lowering seeds. *)
      match detect_conv opt.LL.llc with
      | None -> fun _path -> 0
      | Some site -> conv_path_traffic_floor ~limits site)
  | Some (site, _, _) -> (
      let a_prec = operand_prec site site.m_a in
      let b_prec = operand_prec site site.m_b in
      let pa = Ir.Ops.prec_in_bytes a_prec and pb = Ir.Ops.prec_in_bytes b_prec in
      let tile_bytes ~bm ~bn ~bk = (bm * bk * pa) + (bk * bn * pb) in
      let w =
        Option.value_map limits.Ir.Device_description.mma ~default:0 ~f:(fun m ->
            m.Ir.Device_description.mma_simd_width)
      in
      (* The same per-format tile selection [matmul_family_tree] builds the lattice from — the
         canonical [mma_tile] can be coarser than the selected format's (CUDA's TF32 16x16x8 against
         16x16x16), and an open-axis corner priced at the coarser minimum would overstate the floor
         over the finer completions (Codex P1 on PR #327). No format tile means the tensorized
         branch is refuted and no staged completion exists; the increment is then vacuous, priced at
         the canonical tile. *)
      let tile_min =
        Option.value_map limits.Ir.Device_description.mma ~default:(1, 1, 1) ~f:(fun m ->
            let d_prec = Lazy.force site.m_d.Ir.Tnode.storage_prec in
            match mma_tile_for_precisions m ~a_prec ~b_prec ~d_prec with
            | Some tile -> tile
            | None -> m.Ir.Device_description.mma_tile)
      in
      (* gh-ocannl-1601 / gh-ocannl-1706: the accumulator fragment.
         [Sched.contract_tensorized_accumulator] mints one fresh [bm x bn] node at the output's
         storage precision — written by the init-load, read by the store-back, so [analyze] charges
         it at least [2 * bm * bn * pd] — wherever every completion contracts: a reduction-block
         loop of two or more iterations enclosing the micro-kernel without indexing the accumulator
         ([k_o], or an outer [m_ko] loop), or pad masks on the row or column, which force the
         contraction at the statement site where no loop qualifies. The pipelines' own predicates
         say which: [gpu_mma_fragment], [cpu_pack_fragment], [whole_triple_fragment]. One node
         however many reasons force it. *)
      let pd = Ir.Ops.prec_in_bytes (Lazy.force site.m_d.Ir.Tnode.storage_prec) in
      let fragment ~bm ~bn certain = if certain then 2 * bm * bn * pd else 0 in
      fun path ->
        let decisions = List.map path ~f:snd in
        let committed =
          List.find_map decisions ~f:(function Family_decision.Geometry g -> Some g | _ -> None)
        in
        match committed with
        | Some (Family_decision.Gpu_blocktile { g_bm = bm; g_bn = bn; g_bk = bk; _ }) ->
            (* The scalar blocktile pipeline stages both operand tiles in kernel: written and
               read. *)
            2 * tile_bytes ~bm ~bn ~bk
        | Some (Family_decision.Gpu_mma { g_bm = bm; g_bn = bn; g_bk = bk; g_warps = warps; _ }) ->
            (* Staged mma geometries (bk > 0) stage both operand tiles in kernel; unstaged read in
               place, but still contract under an outer reduction loop. *)
            (if bk > 0 then 2 * tile_bytes ~bm ~bn ~bk else 0)
            (* The fragment node is one warp's share of the block, the same for every warp. *)
            + fragment ~bm:(bm / warps) ~bn (gpu_mma_fragment site ~bm ~bn ~bk)
            (* gh-ocannl-1856: a masked loop site also stages the fragment through a padded scratch
               tile, a second fresh [bm x bn] node written and read the same way. *)
            + fragment ~bm ~bn (gpu_mma_pad_scratch site ~bm ~bn ~bk)
        | Some (Family_decision.Cpu_packed { g_bm = bm; g_bn = bn; g_bk = bk; _ }) ->
            (* CPU packed shapes: only in-kernel packing of both panels ([Packing_shape `Serial])
               certainly ADDS panel traffic — the packing nest reads the original operands (already
               in the base floor) and writes the panels, which the micro-kernel then reads. A
               hoisted panel is packed at link time and REPLACES the original operand's reads, so
               its bytes are not additional (with both operands hoisted the addition can be exactly
               zero — Codex P1 on PR #327); the hoisted-only Grid and mixed grid-outermost shapes
               likewise replace or split. Zero for all of those. bn = 0 encodes the full column
               extent.

               The fragment (gh-ocannl-1676, gh-ocannl-1706): the grid-outermost shapes keep the
               row-block loop outside every reduction-block loop, so the outermost one running twice
               contracts the accumulator; on any shape a padded row or column block forces the
               contraction ([cpu_pack_fragment], read by the builder's loop order and staging too).
               A padded serial shape therefore pays both its panels and the fragment. The packing
               shape sits above the geometry on every packed path. *)
            let shape =
              List.find_map decisions ~f:(function
                | Family_decision.Packing_shape sh -> Some sh
                | _ -> None)
            in
            let bn_eff = if bn = 0 then site.m_nj else bn in
            let panels =
              if Option.exists shape ~f:(Poly.equal `Serial) then tile_bytes ~bm ~bn:bn_eff ~bk
              else 0
            in
            panels
            + 2
              * Option.value_map shape ~default:0 ~f:(fun shape ->
                  cpu_pack_fragment_bytes site ~shape ~bm ~bn ~bk)
        | Some (Family_decision.Cpu_blocktile _) ->
            (* The CPU blocktile pipeline stages nothing: its tiles are registers, and its hoisted
               flavor packs at link time. *)
            0
        | Some Family_decision.Lattice ->
            (* Lattice boxes: bn is pinned at the lane width, bm/bk at their box minima (the most
               favorable corner), the intrinsic tile when the axis is not yet committed. All lattice
               leaves are staged, so entering the lattice already floors at the intrinsic corner. *)
            let tm_t, _, tk_t = tile_min in
            let corner axis default =
              List.fold decisions ~init:default ~f:(fun acc -> function
                | Family_decision.Lattice_box { lb_axis; lb_lo; _ } when Poly.equal lb_axis axis ->
                    lb_lo
                | _ -> acc)
            in
            (* A bk box's every completion contracts only when its LARGEST bk leaves two blocks;
               before any bk box commits, the menu reaches the whole reduction and the fragment is
               not certain. *)
            let bk_max =
              List.fold decisions ~init:site.m_nk ~f:(fun acc -> function
                | Family_decision.Lattice_box { lb_axis = `Bk; lb_hi; _ } -> min acc lb_hi
                | _ -> acc)
            in
            let bm = corner `Bm tm_t in
            (* Pad masks only where every completion pads: the pinned column block not dividing
               [m_nj], or a singleton row box not dividing [m_ni] (a wider box may hold dividing
               members, and divisibility is not monotone in the block size). *)
            let masked =
              (not (block_divides w site.m_nj))
              || List.exists decisions ~f:(function
                | Family_decision.Lattice_box { lb_axis = `Bm; lb_lo; lb_hi } ->
                    lb_lo = lb_hi && not (block_divides lb_lo site.m_ni)
                | _ -> false)
            in
            (* Every completion contracts at a loop exactly where the box's largest [bk] still
               repeats a reduction-block loop ([reduction_blocks_repeat] is antitone in [bk]). *)
            let loop_site = reduction_blocks_repeat site ~bk:bk_max in
            (2 * tile_bytes ~bm ~bn:w ~bk:(corner `Bk tk_t))
            + fragment ~bm ~bn:w (loop_site || masked)
            (* gh-ocannl-1856: the masked loop site's padded scratch tile ({!gpu_mma_pad_scratch}:
               every lattice leaf is staged). A box admitting a whole-K completion contracts that
               one at the statement site, which keeps a single tile. *)
            + fragment ~bm ~bn:w (loop_site && masked)
        | None ->
            (* The CPU whole-triple form commits a row block, not a geometry: it stages nothing, and
               its fragment ([rows x m_nj]) is certain under an outer contraction loop
               ([whole_triple_fragment]). *)
            List.find_map decisions ~f:(function
              | Family_decision.Row_block bm ->
                  Some
                    (fragment
                       ~bm:(if bm = 0 then site.m_ni else bm)
                       ~bn:site.m_nj (whole_triple_fragment site))
              | _ -> None)
            |> Option.value ~default:0)
