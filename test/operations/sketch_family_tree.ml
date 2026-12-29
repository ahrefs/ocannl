(* gh-ocannl-514 phase 1: the matmul sketch family as a refinement tree.

   The flat sections below pin the family's seed enumeration — originally recorded against the
   hand-written enumeration before the tree refactor (which reproduced it list-for-list, order
   included: enumeration order reaches candidate timing order and dedup keep-first); the phase-2
   pre-compile refutations have since deliberately removed statically-doomed entries (e.g. the
   single-row-block whole-triple Grid form), pinned here as behavior. Synthetic limits keep every
   leg machine-independent — seeding is a pure function of the lowering, so the GPU legs enumerate
   (and twin: swizzle, pipeline depth) without any GPU present.

   The site is a 64x64x64 f32 matmul: every GPU tile geometry in the curated menus divides it, so
   those menus enumerate in full. The CPU packed menu's 128- and 256-deep blocks exceed it and pad
   the site 4x to 8x, against the dividing 64- and 16-blocks beside them, so the pad-waste economy
   excludes them (gh-ocannl-740). *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Asgns = Ir.Assignments

(* Every section below is stated for the default fp16 and bf16 modes unless it names another, and
   the golden records them so. The stanza declares OCANNL_FP16_ARITHMETIC and
   OCANNL_BF16_ARITHMETIC, so the ambient modes are whatever the caller exported: pin the defaults
   for the whole run, as the legs naming a mode derive it from this base (gh-ocannl-1078 — under an
   ambient [Fp16_wide] the "default policy" f16 section withheld its mma seeds). *)
let () =
  Ir.Numerics.set_policy
    {
      (Ir.Numerics.get ()) with
      fp16_arithmetic = Ir.Numerics.Fp16_auto;
      bf16_arithmetic = Ir.Numerics.Bf16_auto;
    }

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

(* Compile [tensor], capturing the base lowering for the (pure) seeding calls. *)
let with_lowering ~name tensor =
  let captured = ref None in
  let _ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.auto ())
      (named name (Train.forward tensor))
      Ir.Indexing.Empty
  in
  Option.value_exn !captured

let cpu_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    simd_vector = { Ir.Vector_file.bytes = 32; registers = 16 };
  }

(* These small fragment-pricing fixtures need Grid geometries even below the launch floor. Isolate
   that economy gate only around them; floor eligibility is pinned against the renderer by
   [autotune_grid_record]. Restore it before the rest of the enumeration tests. *)
let without_launch_floor f = Scripted_search.with_settings [ ("cc_grid_min_updates", "0") ] f
let f32 = Ir.Backend_intf.Mma_f32

let gpu_plain_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    mma =
      Some
        {
          Ir.Backend_intf.minimal_mma_capability with
          mma_tile = (8, 8, 8);
          mma_format_tiles = [ ((f32, f32, f32), (8, 8, 8)) ];
        };
  }

(* Staged-layout and pipelining advertisements switch on the twin seeding: a swizzled twin per
   staged seed whose tile rows span power-of-two 16-byte units, and depth twins for eligible staged
   geometries, including padded loop sites. *)
let gpu_full_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    mma =
      Some
        {
          Ir.Backend_intf.minimal_mma_capability with
          mma_tile = (8, 8, 8);
          mma_format_tiles = [ ((f32, f32, f32), (8, 8, 8)) ];
          mma_staged_layouts = [ ((f32, f32, f32), Ir.Backend_intf.Mma_swizzled_b128) ];
          mma_pipeline_depths = [ 2 ];
        };
  }

let show (p : Autotune.sketch_params) =
  Printf.sprintf
    "gpu:%b mma:%b simd:%-2d bm:%-3d bn:%-3d bk:%-3d tm:%d tn:%d hoist:%b grid:%b packrest:%b \
     epi:%b swz:%s depth:%d%s"
    p.Autotune.sk_gpu p.Autotune.sk_mma p.Autotune.sk_simd p.Autotune.sk_bm p.Autotune.sk_bn
    p.Autotune.sk_bk p.Autotune.sk_tm p.Autotune.sk_tn p.Autotune.sk_hoist p.Autotune.sk_grid
    p.Autotune.sk_pack_rest p.Autotune.sk_epilogue
    (match p.Autotune.sk_swizzle with
    | None -> "-"
    | Some LL.Swizzle_b128 -> "b128"
    | Some LL.Swizzle_elem -> "elem")
    p.Autotune.sk_depth
    (* Appended only when set, so the f32 sections' lines are unchanged (gh-ocannl-575). *)
    (match p.Autotune.sk_pack_prec with
    | None -> ""
    | Some pr -> " packprec:" ^ Ir.Ops.prec_string pr)
  (* Likewise (gh-ocannl-619): only a schedule-carried geometry prints. *)
  ^ (match p.Autotune.sk_tile with None -> "" | Some t -> " tile:" ^ Ir.Register_tile.to_string t)
  ^
  (* Likewise (gh-ocannl-3107): only a tile several warps divide. *)
  if p.Autotune.sk_warps = 1 then "" else Printf.sprintf " warps:%d" p.Autotune.sk_warps

let report_seed_count ?fusion name seeds =
  match fusion with
  | None ->
      Stdio.eprintf "sketch_family_tree (not part of the golden): %s seeds=%d\n%!" name
        (List.length seeds)
  | Some (unfused, fused) ->
      Stdio.eprintf
        "sketch_family_tree (not part of the golden): %s seeds=%d (%d unfused + %d fused)\n%!" name
        (List.length seeds) (List.length unfused) (List.length fused)

let section name ~is_gpu ~is_cpu ~limits opt =
  let seeds = Autotune.sketch_seed_params ~is_gpu ~is_cpu ~limits opt in
  report_seed_count name seeds;
  Stdio.printf "== %s: %d seeds ==\n" name (List.length seeds);
  List.iteri seeds ~f:(fun i p -> Stdio.printf "%2d  %s\n" i (show p));
  seeds

(* The refinement-tree view of the same family (gh-ocannl-514 phases 1-2): decision levels with
   commitment-dependent domains, whose leaves are exactly the flat enumeration above, and whose
   children carry verdicts — [refuted]/[excluded] branches print their witness and contribute no
   leaves, [unknown] branches never fathom. *)
module Sspace = Ir.Schedule_space
module FD = Autotune.Family_decision

(* Every label printed below is [FD.to_label] of the path's decision datum (gh-ocannl-591): the
   tree's identities are data, the strings are this rendering. *)
let lbl = FD.to_label

let rec print_tree ~indent tree =
  match tree with
  | Sspace.Leaf p -> Stdio.printf "%s* %s\n" indent (show p)
  | Sspace.Choice { level; children } ->
      if List.is_empty children then Stdio.printf "%s%s: infeasible\n" indent level
      else
        List.iter children ~f:(fun (d, child) ->
            let label = lbl d in
            match child with
            | Sspace.Child sub ->
                Stdio.printf "%s%s = %s\n" indent level label;
                print_tree ~indent:(indent ^ "  ") (Lazy.force sub)
            | Sspace.Unknown (w, sub) ->
                Stdio.printf "%s%s = %s  [unknown: %s]\n" indent level label w;
                print_tree ~indent:(indent ^ "  ") (Lazy.force sub)
            | Sspace.Excluded { witness = w; _ } ->
                Stdio.printf "%s%s = %s  [excluded: %s]\n" indent level label w
            | Sspace.Refuted w -> Stdio.printf "%s%s = %s  [refuted: %s]\n" indent level label w)

(* The three verdict collectors: a shape's pre-compilation decline explanations (gh-ocannl-479), the
   policy-suppressed branches a driver could re-propose, and the branches only candidate compilation
   settles. *)
let verdict_reports tree =
  let pp (path, w) = Stdio.printf "  %s: %s\n" (FD.render_path path) w in
  let section name entries =
    if not (List.is_empty entries) then (
      Stdio.printf "-- %s --\n" name;
      List.iter entries ~f:pp)
  in
  section "refuted" (Sspace.refutations tree);
  section "excluded" (Sspace.exclusions tree);
  section "unknown" (Sspace.unknowns tree)

let tree_section name ~is_gpu ~is_cpu ~limits opt seeds =
  match Autotune.matmul_sketch_tree ~is_gpu ~is_cpu ~limits opt with
  | None -> Stdio.printf "== %s tree: no site detected ==\n" name
  | Some tree ->
      Stdio.printf "== %s tree: %d choice nodes, depth %d ==\n" name (Sspace.count_choices tree)
        (Sspace.depth tree);
      print_tree ~indent:"" tree;
      let paths = Sspace.enumerate tree in
      (match List.last paths with
      | Some (path, _) -> Stdio.printf "last leaf's decision path: %s\n" (FD.render_path path)
      | None -> Stdio.printf "no leaves\n");
      Verdict.p "tree leaves = flat enumeration"
        (List.equal (fun a b -> String.equal (show a) (show b)) (Sspace.leaves tree) seeds)

(* gh-ocannl-1488: the combined view ([Autotune.sketch_family_tree]) is a [family = matmul | conv]
   root above the claiming family's own tree, each family judged by its own detector on this site.
   On a matmul site the matmul child is [matmul_sketch_tree] unchanged — every path and leaf below
   the root is the per-family tree's, behind the one [family=matmul] commitment — and the conv child
   is refuted with the no-conv-site witness: the family choice is a witness like every level below
   it. The conv site's twin of these pins is in conv_family_tree. *)
let family_root_pins name ~is_gpu ~is_cpu ~limits opt =
  let matmul = FD.Family `Matmul and conv = FD.Family `Conv in
  match
    ( Autotune.sketch_family_tree ~is_gpu ~is_cpu ~limits opt,
      Autotune.matmul_sketch_tree ~is_gpu ~is_cpu ~limits opt )
  with
  | Some (Sspace.Choice { level; children } as combined), Some family ->
      let verdict = function
        | Sspace.Child _ -> "live"
        | Sspace.Unknown (w, _) -> "unknown: " ^ w
        | Sspace.Excluded { witness = w; _ } -> "excluded: " ^ w
        | Sspace.Refuted w -> "refuted: " ^ w
      in
      Stdio.printf "== %s: combined view, root level %s ==\n" name level;
      List.iter children ~f:(fun (d, c) -> Stdio.printf "  %s: %s\n" (FD.to_label d) (verdict c));
      let under d = List.map ~f:(fun (path, x) -> ((FD.level d, d) :: path, x)) in
      Verdict.p
        (name ^ ": the root commits the family, matmul then conv")
        (String.equal level (FD.level matmul)
        && List.equal FD.equal (List.map children ~f:fst) [ matmul; conv ]);
      Verdict.p
        (name ^ ": below the root, the matmul child is the matmul family's own tree")
        (Poly.equal (Sspace.enumerate combined) (under matmul (Sspace.enumerate family)));
      Verdict.p
        (name ^ ": the refutations are the matmul family's, then the conv family's no-site witness")
        (Poly.equal (Sspace.refutations combined)
           (under matmul (Sspace.refutations family)
           @ [ ([ (FD.level conv, conv) ], Autotune.no_conv_site_witness) ]));
      Verdict.p
        (name ^ ": the combined view's leaves are the seed list")
        (Poly.equal (Sspace.leaves combined)
           (Autotune.sketch_seed_params ~is_gpu ~is_cpu ~limits opt))
  | _ -> Verdict.p (name ^ ": a matmul site has a family root above its family tree") false

(* gh-ocannl-591: what the certain-traffic increment of a leaf's path MUST be, derived from the
   leaf's own sketch parameters and NOTHING on the path — no decision, no label. Cross-checking it
   against [sketch_path_traffic_floor] over paths walked out of the real tree is what pins the
   decision protocol end to end: a commitment the floor stops reading shows up as a mismatch, where
   the string protocol's silent fall-through showed up as a uniform (sound, useless) zero. The two
   families count differently, exactly as [Cost_model.analyze] charges them: the GPU pipelines stage
   both operand tiles in kernel (written and read), while the CPU packed composition adds traffic
   only where it packs in kernel — every other shape packs at link time or per Grid chunk, replacing
   the original operand's reads rather than adding to them. *)
let fragment_dims ~m_extent ~n_extent (p : Autotune.sketch_params) =
  (* Each warp of a block holds its own share of the rows (gh-ocannl-3107). *)
  ( (if p.Autotune.sk_bm = 0 then m_extent else p.Autotune.sk_bm / p.Autotune.sk_warps),
    if p.Autotune.sk_bn = 0 then n_extent else p.Autotune.sk_bn )

let expected_inc ~elt_bytes ~m_extent ~n_extent opt (p : Autotune.sketch_params) =
  let bm = p.Autotune.sk_bm and bk = p.Autotune.sk_bk in
  let bn = if p.Autotune.sk_bn = 0 then n_extent else p.Autotune.sk_bn in
  let tile = ((bm * bk) + (bk * bn)) * elt_bytes in
  (* gh-ocannl-1601 / gh-ocannl-1676 / gh-ocannl-1706: a tensorized leaf whose accumulator every
     application contracts — by an enclosing reduction-block loop of two or more iterations, or by
     pad masks — mints a fresh fragment, written and read once; [fragment_pins] checks the library
     predicate against the applied schedules. *)
  let fragment =
    if Autotune.matmul_fragment_certain opt p then
      let fm, fn = fragment_dims ~m_extent ~n_extent p in
      2 * fm * fn * elt_bytes
    else 0
  in
  (* gh-ocannl-1856: a GPU masked loop site also mints the padded scratch tile, a second such node
     ([fragment_pins] checks [Autotune.matmul_pad_scratch_certain] the same way). *)
  let scratch =
    if Autotune.matmul_pad_scratch_certain opt p then
      let fm, fn = fragment_dims ~m_extent ~n_extent p in
      2 * fm * fn * elt_bytes
    else 0
  in
  if p.Autotune.sk_gpu then (if bk > 0 then 2 * tile else 0) + fragment + scratch
  else if p.Autotune.sk_mma && bk > 0 then
    let panels =
      if not (p.Autotune.sk_hoist || p.Autotune.sk_grid || p.Autotune.sk_pack_rest) then tile else 0
    in
    panels + fragment
  else if p.Autotune.sk_mma then fragment
  else 0

let prefixes path =
  List.folding_map path ~init:[] ~f:(fun acc entry ->
      let acc = acc @ [ entry ] in
      (acc, acc))

(* The traffic floor judged against the tree it is supposed to price (gh-ocannl-591): the paths come
   from [Sspace.enumerate] of the real tree, never from literals. A renamed level or a reworded
   label moves the rendered lines below and no number; a level ADDED, REMOVED or re-parameterized
   moves the counts and the per-leaf agreement. *)
let traffic_pins name ~limits ~elt_bytes ~m_extent ~n_extent tree opt =
  let inc = Autotune.sketch_path_traffic_floor ~limits opt in
  let paths = Sspace.enumerate tree in
  let priced = List.count paths ~f:(fun (path, _) -> inc path > 0) in
  let levels =
    List.dedup_and_sort ~compare:String.compare
      (List.concat_map paths ~f:(fun (path, _) -> List.map path ~f:fst))
  in
  Stdio.printf "== %s: certain-traffic increments over %d leaf paths ==\n" name (List.length paths);
  Stdio.printf "  levels on the leaf paths: %s\n" (String.concat ~sep:", " levels);
  Stdio.printf "  priced above the schedule-invariant floor: %d; max increment %d bytes\n" priced
    (List.fold paths ~init:0 ~f:(fun acc (path, _) -> max acc (inc path)));
  Verdict.p_all (name ^ ": every leaf's increment is the traffic its own parameters imply") paths
    ~f:(fun (path, p) -> inc path = expected_inc ~elt_bytes ~m_extent ~n_extent opt p);
  Verdict.p_all (name ^ ": the increment is monotone along every path's prefixes") paths
    ~f:(fun (path, _) ->
      let incs = 0 :: List.map (prefixes path) ~f:inc in
      List.is_sorted incs ~compare:Int.compare);
  Verdict.p
    (name ^ ": the staging commitments price above the floor")
    (priced > 0
    && priced
       = List.count paths ~f:(fun (_, p) -> expected_inc ~elt_bytes ~m_extent ~n_extent opt p > 0));
  Verdict.p_all (name ^ ": every leaf path commits its pipeline's shape level") paths
    ~f:(fun (path, _) ->
      List.exists path ~f:(fun (_, d) ->
          match d with FD.Geometry _ | FD.Row_block _ -> true | _ -> false));
  (* One representative path per pricing regime, walked out of the tree and rendered here (the
     rendering is all that a label reword can move). *)
  let sample what f =
    match List.find paths ~f:(fun (path, _) -> f path) with
    | None -> Stdio.printf "  %-26s (none in this tree)\n" what
    | Some (path, _) ->
        Stdio.printf "  %-26s %d bytes\n    %s\n" what (inc path) (FD.render_path path)
  in
  sample "staged geometry" (fun path ->
      inc path > 0
      && List.exists path ~f:(fun (_, d) ->
          match d with FD.Geometry (FD.Gpu_mma _ | FD.Cpu_packed _) -> true | _ -> false));
  sample "unpriced geometry" (fun path -> inc path = 0);
  sample "lattice leaf" (fun path ->
      List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Geometry FD.Lattice)));
  (* The refinement chain of one lattice leaf: each interval commitment tightens the corner the box
     is priced at, so the increments grow monotonically down to the singleton. Pinning the chain off
     the tree replaces the hand-written box labels this test used to feed the parser. *)
  match
    (* The LAST lattice leaf: the largest corner, so the chain's tightening is visible — every box
       prices at its own minimum, which the refinement raises step by step. *)
    List.last
      (List.filter paths ~f:(fun (path, _) ->
           List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Geometry FD.Lattice))))
  with
  | None -> ()
  | Some (path, _) ->
      Stdio.printf "  lattice refinement chain:\n";
      List.iter (prefixes path) ~f:(fun pre ->
          match List.last pre with
          | Some (_, d) when match d with FD.Lattice_box _ -> true | _ -> false ->
              Stdio.printf "    %-14s -> %d bytes\n" (FD.to_label d) (inc pre)
          | _ -> ())

(* Awkward sites (phase 2): the tree's verdicts explain, before any compilation, why branches
   propose nothing — where the flat enumeration silently dropped them. Only the collector reports
   print here; the leaves are still the seeds the flat API proposes. *)
(* gh-ocannl-1601: the composed bound judged against the leaves it bounds — every leaf's schedule
   applied and [Cost_model.analyze]d, as [conv_family_tree] judges the conv family. The freshly
   minted nodes (staged tiles, the accumulator fragment) carry at least the path's increment, and at
   every prefix of the path, the root included, the schedule-invariant floor plus the prefix's
   increment stays within the leaf's analyzed bytes. *)
let soundness_pins name ~limits tree (opt : LL.optimized) =
  let inc = Autotune.sketch_path_traffic_floor ~limits opt in
  let floor = Ir.Cost_model.completion_floor opt.LL.llc in
  let base_nodes =
    Set.of_list (module Ir.Tnode) (List.map (Ir.Cost_model.analyze opt.LL.llc).per_node ~f:fst)
  in
  let paths = Sspace.enumerate tree in
  let applied =
    List.filter_map paths ~f:(fun (path, p) ->
        match
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p opt))
            opt
        with
        | post -> Some (path, p, Ir.Cost_model.analyze post.LL.llc)
        | exception _ -> None)
  in
  let fresh (s : Ir.Cost_model.summary) =
    List.sum
      (module Int)
      s.per_node
      ~f:(fun (tn, fp) -> if Set.mem base_nodes tn then 0 else fp.fp_read_bytes + fp.fp_write_bytes)
  in
  Stdio.printf "== %s: %d leaf paths, %d applied; floor %d bytes ==\n" name (List.length paths)
    (List.length applied) floor.fr_bytes;
  Verdict.p_all (name ^ ": the freshly minted nodes are charged at least the increment") applied
    ~f:(fun (path, _, s) -> fresh s >= inc path);
  Verdict.p_all (name ^ ": at every prefix the composed floor is within the leaf's analyzed bytes")
    applied ~f:(fun (path, _, s) ->
      let total = Ir.Cost_model.total_bytes s in
      List.for_all ([] :: prefixes path) ~f:(fun pre -> floor.fr_bytes + inc pre <= total))

(* gh-ocannl-1676 / gh-ocannl-1706: the fragment predicate ([Autotune.matmul_fragment_certain], over
   the loop orders and stagings the builders build) judged against what the applied schedules
   actually do — the authority being [Schedule.contract_tensorized_accumulator]. Over every
   tensorized leaf (CPU packed, CPU whole-triple, GPU mma): a contraction happened exactly where the
   predicate says, read structurally as a fresh member of the applied code's fragment sets
   ([simdgroup_fragments], [masked_fragments]), never by label; there the fragment (the persistent
   one where a GPU masked loop site also stages a pad scratch tile) is charged written and read once
   at its own storage width, [2 * rows * cols * width] for the leaf's own block. A leaf whose
   schedule fails to apply is counted, never silently passed, and each named regime must have a
   successful witness. *)
let fragment_pins ?(contracting = true) ?(scratching = false) name ~m_extent ~n_extent ~regimes tree
    (opt : LL.optimized) =
  let base_sets = Set.union opt.LL.simdgroup_fragments opt.LL.masked_fragments in
  let tensorized =
    List.filter (Sspace.enumerate tree) ~f:(fun (_, p) ->
        p.Autotune.sk_mma && (not p.Autotune.sk_conv) && Option.is_none p.Autotune.sk_coalesce)
  in
  let applied, refused =
    List.partition_map tensorized ~f:(fun (path, p) ->
        match
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p opt))
            opt
        with
        | post -> First (path, p, post, Ir.Cost_model.analyze post.LL.llc)
        | exception _ -> Second p)
  in
  let fresh set = Set.to_list (Set.diff set base_sets) in
  let contracted (post : LL.optimized) =
    not (List.is_empty (fresh post.LL.simdgroup_fragments @ fresh post.LL.masked_fragments))
  in
  let certain p = Autotune.matmul_fragment_certain opt p in
  Stdio.printf
    "== %s: %d tensorized leaves, %d applied, %d refused; %d contracting by the predicate, %d \
     contracted ==\n"
    name (List.length tensorized) (List.length applied) (List.length refused)
    (List.count applied ~f:(fun (_, p, _, _) -> certain p))
    (List.count applied ~f:(fun (_, _, post, _) -> contracted post));
  Verdict.p_all
    (name ^ ": a tensorized leaf contracts its accumulator exactly where the predicate says")
    applied ~f:(fun (_, p, post, _) -> Bool.equal (certain p) (contracted post));
  (* [contracting:false] names a fixture none of whose leaves contracts (the whole-K control), where
     the charge claim has nothing to judge; elsewhere it needs a contracting leaf. *)
  if contracting then
    Verdict.p_all
      (name ^ ": a contracting leaf's fragment is charged its block, written and read once")
      (List.filter applied ~f:(fun (_, p, _, _) -> certain p))
      ~f:(fun (_, p, (post : LL.optimized), (s : Ir.Cost_model.summary)) ->
        let fragment =
          match fresh post.LL.simdgroup_fragments with
          | [ tn ] -> Some tn
          | [] -> ( match fresh post.LL.masked_fragments with [ tn ] -> Some tn | _ -> None)
          | _ -> None
        in
        match
          Option.bind fragment ~f:(fun tn ->
              Option.map (List.Assoc.find s.per_node tn ~equal:Ir.Tnode.equal) ~f:(fun fp ->
                  (tn, fp)))
        with
        | Some (tn, fp) ->
            let w = Ir.Ops.prec_in_bytes (Lazy.force tn.Ir.Tnode.storage_prec) in
            let fm, fn = fragment_dims ~m_extent ~n_extent p in
            fp.Ir.Cost_model.fp_read_bytes + fp.Ir.Cost_model.fp_write_bytes = 2 * fm * fn * w
        | None -> false);
  (* gh-ocannl-1856: the padded scratch tile of a GPU masked loop site
     ([Autotune.matmul_pad_scratch_certain]), read structurally: a fresh pad-masked tile in
     workgroup-shared memory beside a fresh persistent fragment (the statement site's single masked
     tile is shared too, but no persistent fragment wraps it). Where minted it is charged written
     and read once, exactly, like the fragment it stages. *)
  let scratch_of = Ll_test.pad_scratch_of ~base:opt in
  let scratch_certain p = Autotune.matmul_pad_scratch_certain opt p in
  Stdio.printf "  %d staging a pad scratch by the predicate, %d staged one\n"
    (List.count applied ~f:(fun (_, p, _, _) -> scratch_certain p))
    (List.count applied ~f:(fun (_, _, post, _) -> Option.is_some (scratch_of post)));
  Verdict.p_all
    (name ^ ": a tensorized leaf stages a pad scratch tile exactly where the predicate says")
    applied ~f:(fun (_, p, post, _) ->
      Bool.equal (scratch_certain p) (Option.is_some (scratch_of post)));
  (* [scratching] names a fixture with masked loop-site leaves; elsewhere no leaf stages one and the
     charge claim has nothing to judge (the exactly-where claim above still covers them). *)
  if scratching then
    Verdict.p_all
      (name ^ ": a pad scratch tile is charged its block, written and read once")
      (List.filter applied ~f:(fun (_, p, _, _) -> scratch_certain p))
      ~f:(fun (_, p, post, s) ->
        let m, n = fragment_dims ~m_extent ~n_extent p in
        Option.exists (scratch_of post) ~f:(fun tn -> Ll_test.charged_once s tn ~m ~n));
  List.iter regimes ~f:(fun (regime, f) ->
      let witnesses = List.count applied ~f:(fun (_, p, _, _) -> f p) in
      Stdio.printf "  %-48s %d applied leaves\n" regime witnesses;
      Verdict.p (name ^ ": regime witnessed: " ^ regime) (witnesses > 0))

let certain opt p = Autotune.matmul_fragment_certain opt p
let scratches opt p = Autotune.matmul_pad_scratch_certain opt p

let cpu_packed (p : Autotune.sketch_params) =
  p.Autotune.sk_mma && (not p.Autotune.sk_gpu) && p.Autotune.sk_bk > 0

let whole_triple (p : Autotune.sketch_params) =
  p.Autotune.sk_mma && (not p.Autotune.sk_gpu) && p.Autotune.sk_bk = 0

let grid_outermost (p : Autotune.sketch_params) =
  Autotune.cpu_pack_grid_outermost ~sk_grid:p.Autotune.sk_grid ~sk_hoist:p.Autotune.sk_hoist
    ~sk_pack_rest:p.Autotune.sk_pack_rest

(* A staged leaf's row or column block not dividing its extent: the regime the pad masks force a
   contraction in (the regimes are coverage requirements, not the verdict, which is the
   library's). *)
let pads_output ~m_extent ~n_extent (p : Autotune.sketch_params) =
  let divides b n = b <= n && n % b = 0 in
  p.Autotune.sk_mma && p.Autotune.sk_bk > 0
  && ((not (divides p.Autotune.sk_bm m_extent))
     || (p.Autotune.sk_bn > 0 && not (divides p.Autotune.sk_bn n_extent)))

(* gh-ocannl-1676: the pick audit — the family walk under the bound the fragment now raises against
   the exhaustive answer, on a memory-dominated stand-in envelope (model-only: nothing executes).
   Every leaf is applied and scored as the walk scores it; the walk from an unbeatable incumbent
   must return the exhaustive first argmin, and must score no more leaves than the same walk under
   the schedule-invariant floor alone (a sound raised bound only fathoms more). *)
let pick_audit ?(is_gpu = false) name ~limits (opt : LL.optimized) =
  let limits =
    {
      limits with
      Ir.Backend_intf.peak_flops = Some 1e12;
      Ir.Backend_intf.peak_memory_bandwidth = Some 1e11;
    }
  in
  let rank (o : LL.optimized) =
    Cost_model_fixtures.ranking_seconds ?peak_flops:limits.peak_flops
      ?peak_memory_bandwidth:limits.peak_memory_bandwidth ~is_global:(Ir.Cost_model.global_in o)
      o.LL.llc
  in
  let score segs =
    List.fold segs ~init:(Some 0.) ~f:(fun acc o -> Option.map2 acc (rank o) ~f:Float.( + ))
  in
  match Autotune.sketch_family_tree ~is_gpu ~is_cpu:(not is_gpu) ~limits opt with
  | None -> Stdio.printf "== %s: no family claims the site ==\n" name
  | Some tree -> (
      let score_p p =
        match
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform (Autotune.sketch_schedule ~accum_prec:Fn.id ~p opt))
            opt
        with
        | post -> score [ post ]
        | exception _ -> None
      in
      let scored =
        List.filter_map (Sspace.enumerate tree) ~f:(fun (_, p) ->
            Option.map (score_p p) ~f:(fun s -> (p, s)))
      in
      let exhaustive =
        List.fold scored ~init:None ~f:(fun acc (p, s) ->
            match acc with Some (_, b) when Float.(s >= b) -> acc | _ -> Some (p, s))
      in
      let floor = Ir.Cost_model.completion_floor opt.LL.llc in
      let floor_bound =
        Ir.Cost_model.roofline_seconds ?peak_flops:limits.peak_flops
          ?peak_memory_bandwidth:limits.peak_memory_bandwidth ~flops:floor.Ir.Cost_model.fr_flops
          ~bytes:floor.Ir.Cost_model.fr_bytes ()
      in
      let _, zero_stats =
        Sspace.search
          ~bound:(fun ~path:_ _ -> floor_bound)
          ~incumbent:Float.infinity ~score:score_p tree
      in
      match
        Autotune.model_family_search ~capabilities:Ir.Backend_intf.no_codegen_capabilities ~is_gpu
          ~is_cpu:(not is_gpu) ~limits ~static_indices:[] ~peak_flops:limits.peak_flops
          ~peak_memory_bandwidth:limits.peak_memory_bandwidth ~score ~incumbent:Float.infinity opt
      with
      | None -> Verdict.p (name ^ ": the family walk runs") false
      | Some (pick, st, _) ->
          Stdio.printf
            "== %s: %d leaves scored exhaustively; the walk scores %d (%d fathomed), the \
             floor-only walk %d ==\n"
            name (List.length scored) st.Sspace.st_scored st.Sspace.st_fathomed
            zero_stats.Sspace.st_scored;
          Verdict.p
            (name ^ ": the walk's pick is the exhaustive first argmin")
            (Option.is_some exhaustive
            && Option.equal
                 (fun (p1, s1) (p2, s2) -> Poly.equal p1 p2 && Float.equal s1 s2)
                 pick exhaustive);
          Verdict.p
            (name ^ ": the raised bound scores no more leaves than the floor alone")
            (st.Sspace.st_scored <= zero_stats.Sspace.st_scored))

let awkward_section name ~is_gpu ~is_cpu ~limits opt =
  match Autotune.matmul_sketch_tree ~is_gpu ~is_cpu ~limits opt with
  | None -> Stdio.printf "== %s: no site detected ==\n" name
  | Some tree ->
      let seeds = Autotune.sketch_seed_params ~is_gpu ~is_cpu ~limits opt in
      report_seed_count name seeds;
      Stdio.printf "== %s: %d seeds ==\n" name (List.length seeds);
      Verdict.p "tree leaves = flat enumeration"
        (List.equal (fun a b -> String.equal (show a) (show b)) (Sspace.leaves tree) seeds);
      verdict_reports tree

(* The verdict collectors of a tree this test also prints in full: [tree_section] renders each
   witness inline at its branch, this renders it with the decision path that reached it. *)
let tree_verdicts name ~is_gpu ~is_cpu ~limits opt =
  match Autotune.matmul_sketch_tree ~is_gpu ~is_cpu ~limits opt with
  | None -> Stdio.printf "== %s verdicts: no site detected ==\n" name
  | Some tree ->
      Stdio.printf "== %s verdicts ==\n" name;
      verdict_reports tree

(* gh-ocannl-740: the pad-waste exclusion, judged against the threshold the tree was built with
   ([Autotune.pad_waste_max]) from each seed's own parameters and the site's extents -- never from
   the witnesses' prose, which only the golden reads. A block of 0 is an unsplit axis; a dividing
   block contributes 1. The judgment is relative to the least-padded geometry its own menu proposes,
   so the seeds are grouped by the menu that minted them: the GPU blocktile menu, the GPU tensorized
   menu, the CPU blocktile menu, the CPU whole-triple row blocks, and the CPU packed menu once per
   packing shape. Batch and fusion twins repeat a menu's geometries, so they share its minimum. *)
let pad_ratio ~m ~n ~k (p : Autotune.sketch_params) =
  let axis e b = if b <= 0 then 1. else Float.of_int ((e + b - 1) / b * b) /. Float.of_int e in
  axis m p.Autotune.sk_bm *. axis n p.Autotune.sk_bn *. axis k p.Autotune.sk_bk

let menu_key (p : Autotune.sketch_params) =
  let open Autotune in
  if p.sk_gpu then if p.sk_mma then "gpu-mma" else "gpu-blocktile"
  else if not p.sk_mma then "cpu-blocktile"
  else if p.sk_bk = 0 then "cpu-whole-triple"
  else
    String.concat ~sep:"/"
      [
        "cpu-packed";
        Bool.to_string p.sk_hoist;
        Bool.to_string p.sk_grid;
        Bool.to_string p.sk_pack_rest;
      ]

(* The payload of every pad-waste exclusion reachable without lifting another policy, lifted: the
   seeds the threshold suppressed. *)
let rec pad_waste_payloads tree =
  match tree with
  | Sspace.Leaf _ -> []
  | Sspace.Choice { children; _ } ->
      List.concat_map children ~f:(fun (_, child) ->
          match child with
          | Sspace.Child sub | Sspace.Unknown (_, sub) -> pad_waste_payloads (Lazy.force sub)
          | Sspace.Excluded { policy = Autotune.Pad_waste; _ } -> [ Sspace.lift_excluded child ]
          | Sspace.Excluded _ | Sspace.Refuted _ -> [])

let child_leaves = function
  | Sspace.Child sub | Sspace.Unknown (_, sub) -> Sspace.leaves (Lazy.force sub)
  | Sspace.Excluded _ | Sspace.Refuted _ -> []

let pad_waste_pins name ~is_gpu ~is_cpu ~limits ~m ~n ~k ~pads opt =
  match Autotune.matmul_sketch_tree ~is_gpu ~is_cpu ~limits opt with
  | None -> Stdio.printf "== %s pad waste: no site detected ==\n" name
  | Some tree ->
      let threshold = Autotune.pad_waste_max () in
      let ratio = pad_ratio ~m ~n ~k in
      let leaves = Sspace.leaves tree in
      let lifted = List.concat_map (pad_waste_payloads tree) ~f:child_leaves in
      let menu_min p =
        List.fold leaves ~init:Float.infinity ~f:(fun acc q ->
            if String.equal (menu_key q) (menu_key p) then Float.min acc (ratio q) else acc)
      in
      Stdio.printf
        "== %s pad waste (threshold %gx the menu's least): %d seeds proposed, %d excluded ==\n" name
        threshold (List.length leaves) (List.length lifted);
      List.iter lifted ~f:(fun p ->
          Stdio.printf "  %6.2fx (%.2fx its menu's least)  %s\n" (ratio p)
            (ratio p /. menu_min p)
            (show p));
      Verdict.p_all
        (name ^ ": no proposed seed pads at the threshold times its menu's least-padded seed")
        leaves ~f:(fun p ->
          Float.(ratio p < threshold * menu_min p) || Float.(ratio p <= menu_min p));
      (* The library's lift and this walker agree: lifting the policy re-proposes exactly the
         suppressed seeds beside the proposed ones. *)
      Verdict.p
        (name ^ ": lifting the pad-waste policy proposes the proposed seeds plus the excluded ones")
        (List.length (Sspace.leaves (Autotune.lift_pad_waste tree))
        = List.length leaves + List.length lifted);
      if pads then
        Verdict.p_all
          (name
         ^ ": every lifted pad-waste exclusion re-proposes only seeds at the threshold times their \
            menu's least-padded proposed seed") lifted ~f:(fun p ->
            Float.(ratio p > menu_min p) && Float.(ratio p >= threshold * menu_min p))
      else
        Verdict.p_empty
          (name ^ ": a site every geometry divides excludes nothing on pad waste")
          ~over:leaves lifted

let awkward ?mutable_ ~name () =
  let wa =
    NTDSL.init ?mutable_ ~l:"wa" ~prec:Ir.Ops.single ~o:[ 20; 20 ]
      ~f:(Ll_test.cycle ~dims:[| 20; 20 |] ~modulus:7 ~offset:0. ~stride:0.5)
      ()
  in
  (* Modulus 5 divides the row stride, so the row-major key would make [wb]'s rows identical. Radix
     7 also keeps the square operand distinct from its transpose (ahrefs/ocannl#1024). *)
  let wb =
    NTDSL.init ?mutable_ ~l:"wb" ~prec:Ir.Ops.single ~o:[ 20; 20 ]
      ~f:(Ll_test.cycle ~radix:7 ~dims:[| 20; 20 |] ~modulus:5 ~offset:(-2.) ~stride:1.)
      ()
  in
  let%op awk = wa +* "ik;kj=>ij" wb in
  with_lowering ~name awk

let () =
  let nn = 64 in
  (* Operand cells come from [Ll_test.cycle] throughout this file: that a cell varies with every
     index is not argued at each site but ENFORCED — the helper raises when the modulus divides a
     row-major stride, i.e. when an axis cancels and every row of the operand becomes identical
     (gh-ocannl-640, ahrefs/ocannl#1018).

     A non-hoistable, B hoistable (host-init-backed constant): the exactly-one-hoistable case, so
     the hoisted, hoisted-grid AND mixed grid-outermost ([sk_pack_rest]) packing shapes all
     enumerate. *)
  let av =
    NTDSL.init ~mutable_:true ~l:"av" ~prec:Ir.Ops.single ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:13 ~offset:(-6.) ~stride:0.25)
      ()
  in
  let bvv =
    Array.init (nn * nn)
      ~f:(Ll_test.cycle_flat ~dims:[| nn; nn |] ~modulus:17 ~offset:(-8.) ~stride:0.125)
  in
  let bv = TDSL.ndarray bvv ~label:[ "bv" ] ~output_dims:[ nn; nn ] () in
  let%op mm = av +* "ik;kj=>ij" bv in
  let opt = with_lowering ~name:"sft_mm" mm in
  let cpu_seeds = section "cpu simd32" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt in
  let _ = section "gpu plain" ~is_gpu:true ~is_cpu:false ~limits:gpu_plain_limits opt in
  let gpu_seeds =
    section "gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt
  in
  tree_section "cpu simd32" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt cpu_seeds;
  tree_section "gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt gpu_seeds;
  family_root_pins "cpu simd32" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt;
  family_root_pins "gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt;
  pad_waste_pins "cpu simd32" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits ~m:nn ~n:nn ~k:nn
    ~pads:true opt;
  pad_waste_pins "gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits ~m:nn ~n:nn
    ~k:nn ~pads:false opt;
  (* --- Awkward sites: witnesses for what is NOT proposed --- *)
  (* 20^3: no curated geometry divides it, so the pad composition decides which pipeline survives.
     Both GPU pipelines stage both operands and pad past 20 (gh-ocannl-485, gh-ocannl-730) — the
     blocktile family whole, the tensorized one at its staged geometries; the unstaged mma form
     reads its operands in place and is still refuted, as is the CPU blocktile pipeline, which packs
     into stack scratch outside that composition. CPU Grid shapes at bm=64 lack row blocks. What a
     pad may do is not what it should (gh-ocannl-740): a geometry doing [autotune_pad_waste_max]
     times the padded work of its menu's least-padded geometry -- 64x64 blocks padding the 20x20
     output, 12.3x the site's work with the k pad, 4x the 32x32 blocks' -- is excluded with both
     ratios as witness, not seeded to lose a timing. *)
  let opt_awk = awkward ~name:"sft_awk" () in
  awkward_section "awkward 20^3 gpu" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt_awk;
  awkward_section "awkward 20^3 cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_awk;
  pad_waste_pins "awkward 20^3 gpu" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits ~m:20 ~n:20
    ~k:20 ~pads:true opt_awk;
  pad_waste_pins "awkward 20^3 cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits ~m:20 ~n:20 ~k:20
    ~pads:true opt_awk;
  (* Half-precision operands (gh-ocannl-575): the seeding pre-filter resolves compute precision
     through the same [Numerics.cpu_compute_prec] the emission asks. Under the default
     [narrow_compute_f32] policy the site computes in f32, so the CPU tensorized families enumerate,
     with the packed seeds minting f32 panels ([sk_pack_prec], the packprec column); with the policy
     off the branch is refuted; with native-fp16 limits plus the [fp16_arithmetic] policy the seeds
     are pure-f16 (no packprec — panels stay half, at twice the lanes). The synthetic GPU capability
     still advertises only the f32 format triple, so the GPU leg stays a witness for "not proposed".

     Half storage, so the cells are chosen f16-exact: multiples of 1/2 in [0, 3] and the integers in
     [-2, 2]. *)
  let ha =
    NTDSL.init ~l:"ha" ~prec:Ir.Ops.half ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:7 ~offset:0. ~stride:0.5)
      ()
  in
  let hb =
    NTDSL.init ~l:"hb" ~prec:Ir.Ops.half ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:5 ~offset:(-2.) ~stride:1.)
      ()
  in
  let%op hmm = ha +* "ik;kj=>ij" hb in
  let opt_h = with_lowering ~name:"sft_half" hmm in
  let _ = section "half-prec cpu seeds" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_h in
  awkward_section "half-prec cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_h;
  awkward_section "half-prec gpu" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt_h;
  let module Numerics = Ir.Numerics in
  let saved_policy = Numerics.get () in
  Numerics.set_policy { saved_policy with narrow_compute_f32 = false };
  awkward_section "half-prec cpu, narrow_compute_f32 off" ~is_gpu:false ~is_cpu:true
    ~limits:cpu_limits opt_h;
  Numerics.set_policy { saved_policy with fp16_arithmetic = Numerics.Fp16_narrow };
  let cpu_native_fp16_limits = { cpu_limits with native_fp16_arithmetic = true } in
  let _ =
    section "half-prec cpu seeds, native fp16" ~is_gpu:false ~is_cpu:true
      ~limits:cpu_native_fp16_limits opt_h
  in
  (* The policy alone must not flip the resolution: on a merely promoted target ([cpu_limits],
     native_fp16_arithmetic = false) fp16 still computes in f32 and the packed seeds keep their f32
     panels. *)
  let _ =
    section "half-prec cpu seeds, fp16 policy on promoted target" ~is_gpu:false ~is_cpu:true
      ~limits:cpu_limits opt_h
  in
  Numerics.set_policy saved_policy;
  (* gh-ocannl-680/836: the wide-f16 seeding gate is per emission scope. A GPU capability
     advertising the uniform-f16 triple seeds every scope under the default policy. Under
     [Fp16_wide], no wide scope removes every uniform-f16 mma seed; the per-statement scope alone
     keeps only eligible single-statement seeds (CUDA sm_80+); both scopes keep the full family (HIP
     since gh-ocannl-789 and Metal since gh-ocannl-837). The mixed [(f16, f16, f32)] triple is
     advertised too, standing in for the f32-storage destinations the gate must NOT touch — the gate
     keys on the DESTINATION's storage precision, which for [opt_h] is f16. *)
  let f16t = Ir.Backend_intf.Mma_f16 in
  let gpu_f16_limits ?(auto_wide = false) ?(narrow_floored = false) ~wide_scopes () =
    {
      Ir.Backend_intf.no_hardware_limits with
      mma =
        Some
          {
            Ir.Backend_intf.minimal_mma_capability with
            mma_tile = (8, 8, 8);
            mma_format_tiles = [ ((f16t, f16t, f16t), (8, 8, 8)); ((f16t, f16t, f32), (8, 8, 8)) ];
            mma_f16_wide_acc_scopes = wide_scopes;
            mma_f16_auto_wide = auto_wide;
            mma_f16_narrow_floored = narrow_floored;
          };
    }
  in
  let has_unstaged_mma seeds =
    List.exists seeds ~f:(fun p -> p.Autotune.sk_mma && p.Autotune.sk_bk = 0)
  in
  let has_staged_mma seeds =
    List.exists seeds ~f:(fun p -> p.Autotune.sk_mma && p.Autotune.sk_bk > 0)
  in
  let no_mma seeds =
    (not (List.is_empty seeds)) && List.for_all seeds ~f:(fun p -> not p.Autotune.sk_mma)
  in
  let no_staged_mma seeds =
    (not (List.is_empty seeds))
    && List.for_all seeds ~f:(fun p -> (not p.Autotune.sk_mma) || p.Autotune.sk_bk = 0)
  in
  let f16_default =
    section "half-prec gpu, f16 tiles, default policy" ~is_gpu:true ~is_cpu:false
      ~limits:(gpu_f16_limits ~wide_scopes:[] ())
      opt_h
  in
  (* gh-ocannl-2195: a backend whose [Fp16_auto] resolves wide (CUDA, HIP) gates the default policy
     as [Fp16_wide] gates every backend — CUDA below sm_80 advertises no wide scope, so its
     auto-resolved uniform-f16 seeds are withheld — while [Fp16_narrow] keeps them. The same
     capability with [mma_f16_auto_wide = false] is the [f16_default] section above. *)
  let auto_wide_seeds ~wide_scopes =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false
      ~limits:(gpu_f16_limits ~auto_wide:true ~wide_scopes ())
      opt_h
  in
  let f16_auto_wide_no_arm = auto_wide_seeds ~wide_scopes:[] in
  let f16_auto_wide_both =
    auto_wide_seeds
      ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement; Ir.Backend_intf.Mma_fragment_scope ]
  in
  Numerics.set_policy { saved_policy with fp16_arithmetic = Numerics.Fp16_narrow };
  let f16_narrow_auto_wide_no_arm = auto_wide_seeds ~wide_scopes:[] in
  Numerics.set_policy saved_policy;
  Verdict.p
    "a backend whose Fp16_auto resolves wide withholds the default policy's uniform-f16 mma seeds \
     where it has no wide scope, keeps them in both scopes, and Fp16_narrow keeps them"
    (no_mma f16_auto_wide_no_arm
    && has_unstaged_mma f16_auto_wide_both
    && has_staged_mma f16_auto_wide_both
    && has_unstaged_mma f16_narrow_auto_wide_no_arm
    && has_staged_mma f16_narrow_auto_wide_no_arm);
  (* gh-ocannl-2233: the profiles' [Fp16_prefer_narrow] on a wide-resolving auto with no wide scope:
     a descriptor that floors it (HIP) withholds the uniform-f16 seeds as its auto does, one that
     does not (CUDA) keeps them as [Fp16_narrow] does. *)
  Numerics.set_policy { saved_policy with fp16_arithmetic = Numerics.Fp16_prefer_narrow };
  let prefer_seeds ~narrow_floored =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false
      ~limits:(gpu_f16_limits ~auto_wide:true ~narrow_floored ~wide_scopes:[] ())
      opt_h
  in
  let f16_prefer_floored = prefer_seeds ~narrow_floored:true in
  let f16_prefer_unfloored = prefer_seeds ~narrow_floored:false in
  Numerics.set_policy saved_policy;
  Verdict.p
    "Fp16_prefer_narrow withholds the uniform-f16 mma seeds with no wide scope where the \
     descriptor floors it, and keeps them where it does not"
    (no_mma f16_prefer_floored
    && has_unstaged_mma f16_prefer_unfloored
    && has_staged_mma f16_prefer_unfloored);
  Numerics.set_policy { saved_policy with fp16_arithmetic = Numerics.Fp16_wide };
  let f16_wide_no_arm =
    section "half-prec gpu, f16 tiles, wide policy, no wide-accumulate scope" ~is_gpu:true
      ~is_cpu:false
      ~limits:(gpu_f16_limits ~wide_scopes:[] ())
      opt_h
  in
  let f16_wide_no_arm_enablement, f16_wide_no_arm_disablement =
    Autotune.placement_enablement ~is_gpu:true
      ~limits:(gpu_f16_limits ~wide_scopes:[] ())
      ~static_indices:[] ~base:opt_h ~allmat:opt_h
  in
  let f16_wide_statement =
    section "half-prec gpu, f16 tiles, wide policy, per-statement scope only" ~is_gpu:true
      ~is_cpu:false
      ~limits:(gpu_f16_limits ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement ] ())
      opt_h
  in
  let f16_wide_both =
    section "half-prec gpu, f16 tiles, wide policy, both emission scopes" ~is_gpu:true ~is_cpu:false
      ~limits:
        (gpu_f16_limits
           ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement; Ir.Backend_intf.Mma_fragment_scope ]
           ())
      opt_h
  in
  (* A zero explicit k-block is only statement-scoped when the contraction has one axis. With an
     inherited outer contraction loop ([m_ko]), the tensorized accumulator survives across that loop
     even though [sk_bk = 0], so it needs the fragment-scope arm too. This multi-axis shape is the
     negative control for the old [bk]-only classification: a per-statement-only capability must not
     admit even its nominally unstaged MMA seeds. *)
  let check_wide_scope_edges () =
    Numerics.set_policy { saved_policy with fp16_arithmetic = Numerics.Fp16_wide };
    let per_statement = Ir.Backend_intf.Mma_per_statement in
    let fragment_scope = Ir.Backend_intf.Mma_fragment_scope in
    let round_tripped_scope =
      Ir.Backend_intf.mma_emission_scope_of_sexp
        (Ir.Backend_intf.sexp_of_mma_emission_scope per_statement)
    in
    let statement_limits = gpu_f16_limits ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement ] () in
    let both_limits =
      gpu_f16_limits
        ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement; Ir.Backend_intf.Mma_fragment_scope ]
        ()
    in
    let seeds limits opt = Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits opt in
    (* A staged split whose padded block count is one does not extend the accumulator beyond its
       single Tile_mma statement. *)
    let one_block_a =
      NTDSL.init ~l:"one_block_a" ~prec:Ir.Ops.half ~o:[ 32; 16 ] ~f:(fun _ -> 0.25) ()
    in
    let one_block_b =
      NTDSL.init ~l:"one_block_b" ~prec:Ir.Ops.half ~o:[ 16; 32 ] ~f:(fun _ -> 0.25) ()
    in
    let%op one_block = one_block_a +* "ik;kj=>ij" one_block_b in
    let one_block_statement =
      seeds statement_limits (with_lowering ~name:"sft_one_block" one_block)
    in
    let whh = 2 and wee = 8 in
    let wide_outer_w =
      NTDSL.init ~l:"wide_outer_w" ~prec:Ir.Ops.half ~o:[ nn ] ~i:[ whh; wee ] ~f:(fun _ -> 0.25) ()
    in
    let wide_outer_x =
      NTDSL.init ~l:"wide_outer_x" ~prec:Ir.Ops.half ~b:[ 2; 16 ] ~o:[ whh; wee ]
        ~f:(fun _ -> 0.25)
        ()
    in
    let%op wide_outer = wide_outer_w * wide_outer_x in
    let opt_wide_outer = with_lowering ~name:"sft_wide_outer" wide_outer in
    let wide_outer_statement = seeds statement_limits opt_wide_outer in
    (* Its innermost contraction extent is 8, so every staged k-block pads it at least 2x against
       the unstaged whole-K geometry, and the pad-waste economy excludes them (gh-ocannl-740). The
       claim is about the capability gate, so it reads the staged seeds with that policy lifted:
       legality still judges them. *)
    let wide_outer_both =
      match
        Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:both_limits opt_wide_outer
      with
      | None -> []
      | Some tree -> Sspace.leaves (Autotune.lift_pad_waste tree)
    in
    Numerics.set_policy saved_policy;
    Verdict.p "MMA emission-scope serialization and comparison distinguish accumulator lifetimes"
      (Ir.Backend_intf.equal_mma_emission_scope round_tripped_scope per_statement
      && Ir.Backend_intf.compare_mma_emission_scope per_statement fragment_scope <> 0);
    Verdict.p "a one-block staged matmul uses the per-statement wide-f16 capability"
      (has_staged_mma one_block_statement);
    Verdict.p
      "a multi-axis contraction requires fragment-scope wide-f16 accumulation even with no \
       explicit k-block"
      (no_mma wide_outer_statement && has_unstaged_mma wide_outer_both
     && has_staged_mma wide_outer_both)
  in
  (* The CPU register tiling has the same wide-policy divergence case: under [Fp16_wide] with
     [narrow_compute_f32 = false] on a native-fp16 target, compute resolves half while the
     accumulator residency ([Numerics.cpu_accum_prec]) is f32, so the C-tile cannot honor it and
     seeding must omit the tensorized candidates — mirroring [C_syntax.try_register_tile]'s
     residency-divergence decline (Codex P1 round 1 on staging PR #477). *)
  Numerics.set_policy
    { saved_policy with fp16_arithmetic = Numerics.Fp16_wide; narrow_compute_f32 = false };
  let f16_cpu_wide_nco =
    section "half-prec cpu seeds, wide policy + narrow_compute_f32 off, native fp16" ~is_gpu:false
      ~is_cpu:true ~limits:cpu_native_fp16_limits opt_h
  in
  Numerics.set_policy saved_policy;
  Verdict.p
    "the wide-f16 policy withholds uniform-f16 mma seeds exactly in unsupported emission scopes"
    (has_unstaged_mma f16_default && has_staged_mma f16_default && no_mma f16_wide_no_arm
    && has_unstaged_mma f16_wide_statement
    && no_staged_mma f16_wide_statement && has_unstaged_mma f16_wide_both
    && has_staged_mma f16_wide_both);
  Verdict.p "placement eligibility omits a wide-f16 site with no applicable MMA scope"
    (Set.is_empty f16_wide_no_arm_enablement && Set.is_empty f16_wide_no_arm_disablement);
  Verdict.p
    "the wide-f16 policy under narrow_compute_f32 off omits the CPU register-tiled candidates \
     (accumulator residency diverges from compute)"
    (no_mma f16_cpu_wide_nco);
  (* gh-ocannl-838: the bf16 twin of the gate, keyed on a bf16-storage destination and read from
     [mma_bf16_wide_acc_scopes]. The seeds are compared silently (the per-scope listing above
     already pins the menu's shape), and the wide-f16 policy must leave them alone: each gate asks
     only its own format's scope list. *)
  let bfa =
    NTDSL.init ~l:"bfa" ~prec:Ir.Ops.bfloat16 ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:7 ~offset:0. ~stride:0.5)
      ()
  in
  let bfb =
    NTDSL.init ~l:"bfb" ~prec:Ir.Ops.bfloat16 ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:5 ~offset:(-2.) ~stride:1.)
      ()
  in
  let%op bmm = bfa +* "ik;kj=>ij" bfb in
  Ir.Tnode.update_prec bmm.Tensor.value Ir.Ops.bfloat16;
  let opt_b = with_lowering ~name:"sft_bf16" bmm in
  let bf16t = Ir.Backend_intf.Mma_bf16 in
  let bf16_seeds ~wide_scopes =
    Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false
      ~limits:
        {
          Ir.Backend_intf.no_hardware_limits with
          mma =
            Some
              {
                Ir.Backend_intf.minimal_mma_capability with
                mma_tile = (8, 8, 8);
                mma_format_tiles =
                  [ ((bf16t, bf16t, bf16t), (8, 8, 8)); ((bf16t, bf16t, f32), (8, 8, 8)) ];
                mma_bf16_wide_acc_scopes = wide_scopes;
              };
        }
      opt_b
  in
  (* Every leg names its bf16 mode explicitly rather than leaning on the file-level pin above. *)
  let bf16_auto = { saved_policy with bf16_arithmetic = Numerics.Bf16_auto } in
  Numerics.set_policy bf16_auto;
  let bf16_default = bf16_seeds ~wide_scopes:[] in
  Numerics.set_policy { bf16_auto with fp16_arithmetic = Numerics.Fp16_wide };
  let bf16_under_f16_wide = bf16_seeds ~wide_scopes:[] in
  Numerics.set_policy { saved_policy with bf16_arithmetic = Numerics.Bf16_wide };
  let bf16_wide_no_arm = bf16_seeds ~wide_scopes:[] in
  let bf16_wide_statement = bf16_seeds ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement ] in
  let bf16_wide_both =
    bf16_seeds
      ~wide_scopes:[ Ir.Backend_intf.Mma_per_statement; Ir.Backend_intf.Mma_fragment_scope ]
  in
  Numerics.set_policy saved_policy;
  Verdict.p
    "the wide-bf16 policy withholds uniform-bf16 mma seeds exactly in unsupported emission scopes, \
     and the wide-f16 policy leaves them alone"
    (has_unstaged_mma bf16_default && has_staged_mma bf16_default
    && has_unstaged_mma bf16_under_f16_wide
    && has_staged_mma bf16_under_f16_wide
    && no_mma bf16_wide_no_arm
    && has_unstaged_mma bf16_wide_statement
    && no_staged_mma bf16_wide_statement && has_unstaged_mma bf16_wide_both
    && has_staged_mma bf16_wide_both);
  (* Transposed B (k on its minor axis): whole-triple and the hoisted-only Grid shape read B in
     place, which the register tiling statically declines; packing shapes normalize the layout. *)
  let tb =
    NTDSL.init ~l:"tb" ~prec:Ir.Ops.single ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:11 ~offset:0. ~stride:0.25)
      ()
  in
  let%op tmm = av +* "ik;jk=>ij" tb in
  let opt_t = with_lowering ~name:"sft_tb" tmm in
  awkward_section "transposed-B cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_t;
  (* A companion nest that cannot follow the site's full arity (gh-ocannl-577): the matmul's output
     feeds a row reduction in the same routine — the lm_head max-logits pattern. The GPU
     companion-coverage rule (gh-521) then fails for {e every} tile completion, a fact decidable
     from the site and the lowering alone, so the tree refutes both pipelines at construction —
     where each candidate previously died at build. The refutation sits above the geometry menus and
     the lattice: lifting the lattice over the refuted family expands nothing and scores nothing
     (the gh-514 phase-6 finding this pins). The CPU all-serial pipelines bind no launch geometry
     and still enumerate; the CPU tensorized shapes that do bind one (the whole-triple form, the
     packed Grid shapes) are excluded beside the same companion (gh-ocannl-1609: valid on cc's
     fork-join model, not proposed by default). Lifted, they are priced like every leaf: the
     certain-traffic increment stays a sound lower bound on each recovered leaf's applied bytes, its
     companion geometry included, and the production walk's pick is the exhaustive argmin. *)
  let%op cred = av +* "ik;kj=>ij" bv ++ "ij=>i" in
  let opt_c = with_lowering ~name:"sft_companion" cred in
  awkward_section "companion-reduction gpu" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt_c;
  awkward_section "companion-reduction cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_c;
  (match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_c with
  | None -> Stdio.printf "companion-reduction cpu: no site detected\n"
  | Some tree ->
      let lifted = Autotune.lift_cpu_companions tree in
      Stdio.printf "companion-reduction cpu: %d leaves, %d lifted\n"
        (List.length (Sspace.leaves tree))
        (List.length (Sspace.leaves lifted));
      soundness_pins "companion-reduction cpu lifted" ~limits:cpu_limits lifted opt_c);
  pick_audit "companion-reduction cpu pick audit" ~limits:cpu_limits opt_c;
  (match Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt_c with
  | None -> Stdio.printf "companion-reduction: no site detected\n"
  | Some tree ->
      let lifted = Autotune.lift_geometry_lattice tree in
      let _best, stats = Sspace.search ~score:(fun _ -> Some Float.infinity) lifted in
      Stdio.printf
        "lifted-lattice search over the refuted family: %d expanded, %d scored, %d refuted\n"
        stats.Sspace.st_expanded stats.Sspace.st_scored stats.Sspace.st_refuted);
  (* A multi-axis contraction (gh-ocannl-683): attention's out projection [d[b,s,j] += w[j,h,e] *
     x[b,s,h,e]], whose weight carries two input axes, so lowering splits the contraction into an
     outer head loop ([m_ko]) above the innermost per-head loop, and only the latter's extent
     ([m_nk]) is what the tile gates judge. Every site above contracts over a single axis, where a
     tile's k-extent and the site's whole K coincide; here they do not, and a refutation says which
     one it means ([Sketch_families.k_extent_label]) — head_dim 12 divides neither blocktile menu's
     k-extents (GPU 8 and 16, CPU 16 and 8), and where the gate still applies its witness names
     "innermost contraction extent k=12 (of K=48 over 2 loops)" rather than a bare "k=12" that reads
     as the site's contraction. Where it applies is now the CPU blocktile pipeline alone: since
     gh-ocannl-730 the GPU blocktile family stages both operands like the tensorized one and PADS
     past the same 12, so both GPU pipelines enumerate here in full — the ten k-gate refutations
     this golden used to record are ten leaves. The unstaged tensorized form reads its operands in
     place and keeps the intrinsic-tile gate. The batch axes give the GPU pipelines the batch-grid
     level ([sk_batch_grid], gh-ocannl-528) that the rank-2 sites above never show. *)
  let bb = 2 and ss = 64 and jj = 64 and hh = 4 and ee = 12 in
  let ov =
    NTDSL.init ~l:"ov" ~prec:Ir.Ops.single ~o:[ jj ] ~i:[ hh; ee ]
      ~f:(Ll_test.cycle ~dims:[| jj; hh; ee |] ~modulus:11 ~offset:(-5.) ~stride:0.5)
      ()
  in
  let oa =
    NTDSL.init ~l:"oa" ~prec:Ir.Ops.single ~b:[ bb; ss ] ~o:[ hh; ee ]
      ~f:(Ll_test.cycle ~dims:[| bb; ss; hh; ee |] ~modulus:13 ~offset:0. ~stride:0.25)
      ()
  in
  let%op oproj = ov * oa in
  let opt_o = with_lowering ~name:"sft_outproj" oproj in
  let o_cpu_seeds =
    section "out-projection cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_o
  in
  let o_gpu_seeds =
    section "out-projection gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits
      opt_o
  in
  Verdict.p_all "out-projection: a padded depth twin has another inner K block to prefetch"
    o_gpu_seeds ~f:(fun p -> p.Autotune.sk_depth = 1 || p.Autotune.sk_bk < ee);
  tree_section "out-projection cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_o o_cpu_seeds;
  tree_section "out-projection gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits
    opt_o o_gpu_seeds;
  tree_verdicts "out-projection cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_o;
  tree_verdicts "out-projection gpu staged+depth" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits
    opt_o;
  (* The epilogue-fusion level (gh-ocannl-613): the family's root decision. Every site above feeds
     its matmul output to nothing fusable, so their fused flavor is refuted AT THE ROOT with the
     fusion recognizer's own reason — the first line of each "-- refuted --" report above, where
     before the flavor left no witness anywhere. Here the output feeds a bias-add + relu tail: the
     fused flavor is feasible and enumerates after every unfused leaf (the seeds-then-twins order
     candidate timing relies on), geometry for geometry, under its own construction-time verdicts —
     one tree, where a flag-flip over the unfused leaves or a second build per flavor used to mint
     the twins outside it. *)
  let fbias =
    TDSL.ndarray
      (Array.init nn ~f:(fun x -> Float.of_int (x % 3) *. 0.5))
      ~label:[ "fbias" ] ~output_dims:[ nn ] ()
  in
  let%op fprod = av +* "ik;kj=>ij" bv in
  let%op fmm = relu (fprod + fbias) in
  let fmm = Tensor.with_forward_requests [ (fprod.Tensor.value, Materialize) ] fmm in
  let opt_f = with_lowering ~name:"sft_fusable" fmm in
  let fusable_section name ~is_gpu ~is_cpu ~limits opt =
    match Autotune.matmul_sketch_tree ~is_gpu ~is_cpu ~limits opt with
    | None -> Stdio.printf "== %s: no site detected ==\n" name
    | Some tree ->
        let seeds = Autotune.sketch_seed_params ~is_gpu ~is_cpu ~limits opt in
        let unfused, fused = List.partition_tf seeds ~f:(fun p -> not p.Autotune.sk_epilogue) in
        report_seed_count ~fusion:(unfused, fused) name seeds;
        Stdio.printf "== %s: %d seeds (%d unfused + %d fused), %d choice nodes, depth %d ==\n" name
          (List.length seeds) (List.length unfused) (List.length fused) (Sspace.count_choices tree)
          (Sspace.depth tree);
        (match tree with
        | Sspace.Choice { children; _ }
          when List.for_all children ~f:(fun (d, _) ->
                   match d with FD.Fusion _ -> true | _ -> false) ->
            List.iter children ~f:(fun (d, child) ->
                Stdio.printf "fusion = %s%s\n" (lbl d)
                  (match child with
                  | Sspace.Child _ -> ""
                  | Sspace.Unknown (w, _) -> "  [unknown: " ^ w ^ "]"
                  | Sspace.Excluded { witness = w; _ } -> "  [excluded: " ^ w ^ "]"
                  | Sspace.Refuted w -> "  [refuted: " ^ w ^ "]"))
        | _ -> Stdio.printf "root is not the fusion level\n");
        Verdict.p "tree leaves = flat enumeration"
          (List.equal (fun a b -> String.equal (show a) (show b)) (Sspace.leaves tree) seeds);
        Verdict.p_alli "every fused leaf follows every unfused leaf" seeds ~f:(fun i p ->
            Bool.equal p.Autotune.sk_epilogue (i >= List.length unfused));
        (* The flavors' companion demands differ by the tail the fusion relocates, so the fused
           flavor can keep leaves the unfused one does not offer -- on the C backends, the
           tensorized shapes binding a hardware dimension, which the unfused flavor excludes beside
           the tail as search economy (gh-ocannl-1609; valid on the fork-join model). And the fused
           flavor drops the k-blocked packed geometries whose every fused completion [Fuse_epilogue]
           refuses on exactly-once (gh-ocannl-1612, [Autotune.cpu_pack_fused_partial_witness]), with
           a refutation saying so. Every other unfused leaf still has its fused twin, in order, and
           any fused leaf without one is a hardware-binding shape, with the unfused flavor's
           exclusion naming why. *)
        (* The tiles several warps divide have no fused flavor: [Fuse_epilogue] refuses them
           (gh-ocannl-3107, pinned by mma_warp_tiles). *)
        let one_warp = List.filter unfused ~f:(fun u -> u.Autotune.sk_warps = 1) in
        Stdio.printf "unfused leaves several warps divide, which have no fused twin: %d\n"
          (List.length unfused - List.length one_warp);
        Verdict.p_none "no fused leaf asks for a matrix tile several warps divide" fused
          ~f:(fun f -> f.Autotune.sk_warps > 1);
        let site =
          match fst (Autotune.family_seeding ~is_gpu ~is_cpu ~limits opt) with
          | Autotune.Seeding_matmul { site; _ } -> Some site
          | Autotune.Seeding_conv _ | Autotune.Seeding_none -> None
        in
        let dropped, kept =
          List.partition_tf one_warp ~f:(fun u ->
              Option.exists site ~f:(fun site ->
                  Option.is_some
                    (Autotune.cpu_pack_fused_partial_witness site
                       { u with Autotune.sk_epilogue = true })))
        in
        Stdio.printf "unfused leaves whose fused twin is refuted on exactly-once: %d\n"
          (List.length dropped);
        (* Emptiness is the GPU section's passing case: no CPU packed geometry there. *)
        if not (List.is_empty dropped) then (
          Verdict.p_exists "the fused flavor refutes those geometries naming gh-ocannl-1612"
            (Sspace.refutations tree) ~f:(fun (path, w) ->
              List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Fusion `Fused))
              && String.is_substring w ~substring:"gh-ocannl-1612");
          Verdict.p_none "no such twin is a fused leaf" dropped ~f:(fun u ->
              List.mem (List.map fused ~f:show)
                (show { u with Autotune.sk_epilogue = true })
                ~equal:String.equal));
        let twins = List.map kept ~f:(fun u -> show { u with Autotune.sk_epilogue = true }) in
        let rec subsequence xs ys =
          match (xs, ys) with
          | [], _ -> true
          | _, [] -> false
          | x :: xs', y :: ys' ->
              if String.equal x y then subsequence xs' ys' else subsequence xs ys'
        in
        Verdict.p "every unfused leaf has its fused twin, in order"
          ((not (List.is_empty fused)) && subsequence twins (List.map fused ~f:show));
        let extras =
          List.filter fused ~f:(fun f -> not (List.mem twins (show f) ~equal:String.equal))
        in
        let companion_exclusion (path, policy, _) =
          List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Fusion `Unfused))
          && Autotune.equal_exclusion_policy policy Autotune.Cpu_companions
        in
        if List.is_empty extras then
          Verdict.p "the fused flavor twins the unfused leaves geometry for geometry"
            (List.equal String.equal twins (List.map fused ~f:show))
        else (
          Verdict.p_all
            "every fused leaf without an unfused twin is a CPU tensorized shape binding a hardware \
             dimension"
            extras ~f:(fun f ->
              f.Autotune.sk_mma && (not f.Autotune.sk_gpu)
              && (f.Autotune.sk_bk = 0 || f.Autotune.sk_grid));
          Verdict.p_exists "the unfused flavor excludes those shapes beside its companion"
            (Sspace.exclusions_with_policy tree)
            ~f:companion_exclusion);
        (* The fused flavor's own verdicts carry its path — on this fully-dividing site, the same
           refutations and exclusions the unfused flavor has, plus nothing, except where the unfused
           flavor's companion exclusion (gh-ocannl-1609) stands in for a subtree's. *)
        let flavor_of (path, _) =
          List.find_map path ~f:(fun (_, d) ->
              match d with FD.Fusion f -> Some (FD.Fusion f) | _ -> None)
        in
        let count flavor entries =
          List.count entries ~f:(fun e -> Option.equal FD.equal (flavor_of e) (Some flavor))
        in
        Stdio.printf "refuted: %d unfused, %d fused; excluded: %d unfused, %d fused\n"
          (count (FD.Fusion `Unfused) (Sspace.refutations tree))
          (count (FD.Fusion `Fused) (Sspace.refutations tree))
          (count (FD.Fusion `Unfused) (Sspace.exclusions tree))
          (count (FD.Fusion `Fused) (Sspace.exclusions tree))
  in
  fusable_section "fusable tail gpu" ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits opt_f;
  fusable_section "fusable tail cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_f;
  (* Tight hardware limits: the staged operand tiles are a sound workgroup-memory floor, so
     geometries whose depth-1 tiles exceed the cap refute outright and dividing geometries whose
     doubled tiles exceed it refute their depth twins; a blocktile geometry's launch size (bm/tm *
     bn/tn threads) is statically known, so the thread cap refutes bm64 bn64 tm4 tn4 (256 threads)
     at 128 — all pre-compile, where Schedule.check_hardware_limits_classified would otherwise
     reject candidate by candidate. 6144 bytes fits bm16 bn32 bk32 (2048 + 4096) exactly at depth
     1. *)
  let gpu_tight_limits =
    {
      gpu_full_limits with
      Ir.Backend_intf.max_workgroup_memory_bytes = Some 6144;
      max_threads_per_workgroup = Some 128;
      (* An advertised depth outside Schedule.apply_stage's implemented 1..2 range refutes rather
         than enumerating twins that fail every candidate compile. *)
      mma =
        Option.map gpu_full_limits.Ir.Backend_intf.mma ~f:(fun m ->
            { m with Ir.Backend_intf.mma_pipeline_depths = [ 2; 3 ] });
    }
  in
  awkward_section "gpu tight smem" ~is_gpu:true ~is_cpu:false ~limits:gpu_tight_limits opt;
  (* A wide output column extent: the unsplit B~ panel (bn = 0) of the (64, 0, 256) packed geometry
     spans 589824 bytes of tiles — above the 256 KiB stack/cache-economy threshold, which EXCLUDES
     (a driver may lift the policy) rather than refutes. *)
  let wn =
    NTDSL.init ~l:"wn" ~prec:Ir.Ops.single ~o:[ 64; 512 ]
      ~f:(Ll_test.cycle ~dims:[| 64; 512 |] ~modulus:9 ~offset:0. ~stride:0.25)
      ()
  in
  let%op wmm = av +* "ik;kj=>ij" wn in
  let opt_w = with_lowering ~name:"sft_wide" wmm in
  awkward_section "wide-N cpu" ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_w;
  (* The lift operation: an Excluded child's payload is the same judgment with only that policy
     lifted, still subject to legality — the serial shape's economy-capped geometry recovers a leaf,
     while the Grid shapes' lifted payloads re-refute on the single-row-block rule. *)
  (match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt_w with
  | None -> Stdio.printf "wide-N: no site\n"
  | Some tree ->
      let rec lift_all t =
        match t with
        | Sspace.Leaf p -> Sspace.Leaf p
        | Sspace.Choice { level; children } ->
            Sspace.Choice
              {
                level;
                children =
                  List.map children ~f:(fun (l, c) ->
                      ( l,
                        match Sspace.lift_excluded c with
                        | Sspace.Child sub -> Sspace.Child (lazy (lift_all (Lazy.force sub)))
                        | c -> c ));
              }
      in
      Stdio.printf "wide-N leaves: %d; with exclusions lifted: %d\n"
        (List.length (Sspace.leaves tree))
        (List.length (Sspace.leaves (lift_all tree))));
  (* --- The B&B driver's contract on a synthetic tree (phase 4): the bound fathoms Child subtrees
     against the tightening threshold (equality fathoms — displacement needs strict improvement),
     Unknown children are NEVER fathomed even when their bound would, Refuted and Excluded children
     are never entered (an excluded 0-cost leaf must not leak into the minimum), and without a bound
     the walk degenerates to the flat first-best scan. --- *)
  let leafv name v = Sspace.Child (lazy (Sspace.Leaf (name, v))) in
  let choice level children = Sspace.Choice { level; children } in
  let syn =
    choice "top"
      [
        ("a", leafv "a" 5.);
        ("b", Sspace.Child (lazy (choice "bsub" [ ("b1", leafv "b1" 3.); ("b2", leafv "b2" 2.) ])));
        ("u", Sspace.Unknown ("compile-settled", lazy (choice "usub" [ ("u1", leafv "u1" 1.) ])));
        ("r", Sspace.Refuted "illegal");
        ( "x",
          Sspace.Excluded { policy = `Synthetic; witness = "policy"; payload = lazy (leafv "x" 0.) }
        );
        ("c", Sspace.Child (lazy (choice "csub" [ ("c1", leafv "c1" 2.) ])));
      ]
  in
  let bound ~path:_ sub =
    match sub with
    | Sspace.Choice { level = "bsub"; _ } -> Some 2.5
    | Sspace.Choice { level = "usub"; _ } -> Some 100.
    | Sspace.Choice { level = "csub"; _ } -> Some 10.
    | _ -> None
  in
  let score (_, v) = Some v in
  let show_run name (best, stats) =
    Stdio.printf "%s: best=%s stats=%s\n" name
      (match best with Some ((n, _), v) -> Printf.sprintf "%s@%.1f" n v | None -> "none")
      (Sexp.to_string_hum (Sspace.sexp_of_search_stats stats))
  in
  show_run "search with bounds" (Sspace.search ~bound ~incumbent:5.5 ~score syn);
  show_run "search without bounds" (Sspace.search ~incumbent:5.5 ~score syn);
  show_run "ties: first best wins"
    (Sspace.search ~score (choice "tie" [ ("t1", leafv "t1" 2.); ("t2", leafv "t2" 2.) ]));
  (* Cost-fathoming vs verdict-fathoming: a bounded Child subtree CONTAINING an Unknown below is
     correctly fathomed by cost — bound soundness quantifies over every completion independently of
     how verdicts resolve, so a subtree that cannot beat the incumbent even where legal is pruned.
     Only a directly encountered Unknown skips the bound (its dominant unknown is legality, where a
     bound over possibly-nonexistent completions is vacuous). *)
  let nested =
    choice "top"
      [
        ("good", leafv "good" 3.);
        ( "deep",
          Sspace.Child
            (lazy
              (choice "dsub"
                 [ ("du", Sspace.Unknown ("compile-settled", lazy (Sspace.Leaf ("du", 1.)))) ])) );
      ]
  in
  let bound ~path:_ = function Sspace.Choice { level = "dsub"; _ } -> Some 5. | _ -> None in
  show_run "cost bound fathoms above a nested Unknown" (Sspace.search ~bound ~score nested);
  (* Path-dependent bounds (gh-ocannl-514, the placement-space search): the bound receives the
     committed (level, label) vector down to and including the judged child — the partial vector the
     subtree stands for — so a floor that tightens as commitments accumulate can price the exact
     node being judged. Here the bound prices by the committed labels alone: committing "mat" costs
     4 per level, so the mat/mat subtree (floor 8) is fathomed against the incumbent 7 while
     mat/keep (floor 4) and keep/* (floor 0) are entered. (The fathomed leaf scores 1 — this
     synthetic bound is deliberately dishonest about it, pinning the mechanics and the documented
     caveat that an unsound bound prunes true winners.) *)
  let placementish =
    choice "n1"
      [
        ( "mat",
          Sspace.Child (lazy (choice "n2" [ ("mat", leafv "mm" 1.); ("keep", leafv "mk" 6.) ])) );
        ( "keep",
          Sspace.Child (lazy (choice "n2" [ ("mat", leafv "km" 6.5); ("keep", leafv "kk" 6.9) ])) );
      ]
  in
  let bound ~path _sub =
    Some (4. *. Float.of_int (List.count path ~f:(fun (_, label) -> String.equal label "mat")))
  in
  show_run "path-dependent bound fathoms the doubly-committed subtree"
    (Sspace.search ~bound ~incumbent:7. ~score placementish);
  (* --- Phase 5: the tile-size lattice and the non-uniform family bound --- *)
  (* The lattice hides behind its exclusion: the un-lifted tree keeps the curated leaves (the
     seed-list identity above already pinned that), and lifting turns the exclusion into interval
     boxes over every intrinsic-tile multiple — 8 bm values x 8 staged bk values on the 64^3
     site — whose leaves join the enumeration without disturbing the curated ones' order. *)
  let mm2 =
    (* A fresh lowering of the same 64^3 site: [opt] is still live above, but a dedicated name keeps
       this section's output self-contained. *)
    with_lowering ~name:"sft_lattice"
      (let%op l2 = av +* "ik;kj=>ij" bv in
       l2)
  in
  (match Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_full_limits mm2 with
  | None -> Stdio.printf "lattice: no site detected\n"
  | Some tree ->
      let curated = List.length (Sspace.leaves tree) in
      let lifted = Autotune.lift_geometry_lattice tree in
      let lifted_leaves = List.length (Sspace.leaves lifted) in
      Stdio.printf "== lattice (64^3, tile 8x8x8) ==\n";
      Stdio.printf "curated leaves %d, lifted leaves %d (+%d lattice singletons), depth %d -> %d\n"
        curated lifted_leaves (lifted_leaves - curated) (Sspace.depth tree) (Sspace.depth lifted);
      Verdict.p "the lattice exclusion carries the lift instructions"
        (List.exists (Sspace.exclusions tree) ~f:(fun (_, w) ->
             String.equal w Autotune.geometry_lattice_witness));
      (* The certain-traffic increments that make the bound non-uniform: a committed staged geometry
         prices its operand tiles, an unstaged one prices nothing, and a lattice box prices its most
         favorable corner — monotone in refinement. Judged over the LIFTED tree's own paths
         (gh-ocannl-591), so the pin moves with the tree rather than with a list of literals this
         test wrote for itself. *)
      let inc = Autotune.sketch_path_traffic_floor ~limits:gpu_full_limits mm2 in
      traffic_pins "gpu staged lattice" ~limits:gpu_full_limits ~elt_bytes:4 ~m_extent:64
        ~n_extent:64 lifted mm2;
      soundness_pins "gpu staged lattice" ~limits:gpu_full_limits lifted mm2;
      fragment_pins ~scratching:true "gpu staged lattice" ~m_extent:64 ~n_extent:64
        ~regimes:
          [
            ( "staged, two or more k blocks: a fragment",
              fun p -> p.Autotune.sk_bk > 0 && p.Autotune.sk_bk < 64 );
            ("unstaged whole-K: no fragment", fun p -> p.Autotune.sk_bk = 0);
            ( "padded row box, k blocks repeat: a pad scratch",
              fun p -> Autotune.matmul_pad_scratch_certain mm2 p );
          ]
        lifted mm2;
      (* Search over the lifted tree with the increment itself as the bound and an incumbent between
         the small and large boxes' floors: large-tile boxes fathom without expansion, so the walk
         scores a fraction of the lattice — the logarithmic-effective regime. The score never
         displaces (infinity), pinning that fathoming alone dispatches the boxes. *)
      let bound ~path _sub = Some (Float.of_int (inc path)) in
      let score _p = Some Float.infinity in
      let _best, stats = Sspace.search ~bound ~incumbent:6000. ~score lifted in
      Stdio.printf
        "lifted search at incumbent 6000: %d expanded, %d scored, %d fathomed, %d refuted, %d \
         excluded\n"
        stats.Sspace.st_expanded stats.Sspace.st_scored stats.Sspace.st_fathomed
        stats.Sspace.st_refuted stats.Sspace.st_excluded);
  (* The CPU side of the same protocol, which no test priced before (gh-ocannl-591): the packed
     composition's traffic depends on the packing shape ABOVE its geometry — only in-kernel [serial]
     packing adds panel bytes, the hoisted and Grid shapes replace or split reads — and the
     blocktile pipeline stages nothing at all. Same tree-walked judgment, so the CPU arms of the
     floor are pinned by the tree rather than by a literal path. *)
  (match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt with
  | None -> Stdio.printf "cpu traffic: no site detected\n"
  | Some tree ->
      traffic_pins "cpu simd32" ~limits:cpu_limits ~elt_bytes:4 ~m_extent:64 ~n_extent:64 tree opt;
      soundness_pins "cpu simd32" ~limits:cpu_limits tree opt;
      fragment_pins "cpu simd32" ~m_extent:64 ~n_extent:64
        ~regimes:
          [
            ( "grid-outermost packed, k blocks repeat: a fragment",
              fun p -> cpu_packed p && grid_outermost p && p.Autotune.sk_bk < 64 );
            ("packed, no fragment", fun p -> cpu_packed p && not (certain opt p));
            ("whole-triple, no outer loop: no fragment", fun p -> whole_triple p);
          ]
        tree opt;
      pick_audit "cpu simd32 pick audit" ~limits:cpu_limits opt);
  (* The whole-K control (gh-ocannl-1676): a 64x16x64 site keeps the grid-outermost shapes, whose
     single 16-deep reduction block contracts nothing. *)
  without_launch_floor (fun () ->
      let a16 =
        NTDSL.init ~l:"a16" ~prec:Ir.Ops.single ~o:[ 64; 16 ]
          ~f:(Ll_test.cycle ~dims:[| 64; 16 |] ~modulus:13 ~offset:(-6.) ~stride:0.25)
          ()
      in
      let b16 =
        TDSL.ndarray
          (Array.init (16 * 64)
             ~f:(Ll_test.cycle_flat ~dims:[| 16; 64 |] ~modulus:17 ~offset:(-8.) ~stride:0.125))
          ~label:[ "b16" ] ~output_dims:[ 16; 64 ] ()
      in
      let mk16 =
        with_lowering ~name:"sft_k16"
          (let%op l16 = a16 +* "ik;kj=>ij" b16 in
           l16)
      in
      match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits mk16 with
      | None -> Stdio.printf "cpu k16: no site detected\n"
      | Some tree ->
          traffic_pins "cpu k16" ~limits:cpu_limits ~elt_bytes:4 ~m_extent:64 ~n_extent:64 tree mk16;
          soundness_pins "cpu k16" ~limits:cpu_limits tree mk16;
          fragment_pins "cpu k16" ~contracting:false ~m_extent:64 ~n_extent:64
            ~regimes:
              [
                ( "grid-outermost packed, one reduction block: no fragment",
                  fun p ->
                    cpu_packed p && grid_outermost p && p.Autotune.sk_bk >= 16
                    && not (certain mk16 p) );
              ]
            tree mk16;
          Verdict.p_none "cpu k16: no tensorized leaf contracts" (Sspace.enumerate tree)
            ~f:(fun (_, p) -> certain mk16 p);
          pick_audit "cpu k16 pick audit" ~limits:cpu_limits mk16);
  (* gh-ocannl-1706: the fragments the floor now prices beyond the loop-order case. Three sites:

     - an outer contraction axis, [a[i,h,e] * b[h,e,j] => d[i,j]] with [h = 2] ([m_ko]): with [e =
     16] ([m_k]) the grid-outermost CPU shapes' 16-deep block covers [e] in one block, which before
     gh-ocannl-1706 was predicted not to contract, while they and the whole-triple form contract at
     the [h] loop; with [e = 32] every GPU leaf contracts at it, staged or not; - the awkward 20^3
     site: row blocks that do not divide 20 (and, on GPU, the 32-wide column block) pad, so
     [Tensorize] forces the contraction — at the statement site where no loop qualifies (the CPU
     serial shape, a single GPU k block); - a 64x20x20 site: on GPU the 32-wide column block pads (a
     column-only mask); on CPU the 16-deep block pads the reduction alone, which masks nothing — the
     k-only control. *)
  let fixture ~name ~l ~a_dims ~b_dims ~spec =
    let nb = List.fold b_dims ~init:1 ~f:( * ) in
    let a =
      NTDSL.init ~l:(l ^ "a") ~prec:Ir.Ops.single ~o:a_dims
        ~f:(Ll_test.cycle ~dims:(Array.of_list a_dims) ~modulus:13 ~offset:(-6.) ~stride:0.25)
        ()
    in
    let b =
      TDSL.ndarray
        (Array.init nb
           ~f:
             (Ll_test.cycle_flat ~dims:(Array.of_list b_dims) ~modulus:17 ~offset:(-8.)
                ~stride:0.125))
        ~label:[ l ^ "b" ]
        ~output_dims:b_dims ()
    in
    with_lowering ~name (spec a b)
  in
  let mko =
    fixture ~name:"sft_mko" ~l:"mko" ~a_dims:[ 64; 2; 32 ] ~b_dims:[ 2; 32; 64 ] ~spec:(fun a b ->
        let%op d = a +* "ihe;hej=>ij" b in
        d)
  in
  let mko16 =
    fixture ~name:"sft_mko16" ~l:"mkw" ~a_dims:[ 64; 2; 16 ] ~b_dims:[ 2; 16; 64 ] ~spec:(fun a b ->
        let%op d = a +* "ihe;hej=>ij" b in
        d)
  in
  let awk =
    fixture ~name:"sft_awk_frag" ~l:"awf" ~a_dims:[ 20; 20 ] ~b_dims:[ 20; 20 ] ~spec:(fun a b ->
        let%op d = a +* "ik;kj=>ij" b in
        d)
  in
  let col =
    fixture ~name:"sft_col" ~l:"col" ~a_dims:[ 64; 20 ] ~b_dims:[ 20; 20 ] ~spec:(fun a b ->
        let%op d = a +* "ik;kj=>ij" b in
        d)
  in
  (* gh-ocannl-1856: a row-only pad, and the same under an outer contraction loop. *)
  let row =
    fixture ~name:"sft_row" ~l:"row" ~a_dims:[ 20; 64 ] ~b_dims:[ 64; 64 ] ~spec:(fun a b ->
        let%op d = a +* "ik;kj=>ij" b in
        d)
  in
  let mko_row =
    fixture ~name:"sft_mko_row" ~l:"mkr" ~a_dims:[ 20; 2; 32 ] ~b_dims:[ 2; 32; 64 ]
      ~spec:(fun a b ->
        let%op d = a +* "ihe;hej=>ij" b in
        d)
  in
  let pins ?scratching ~name ~is_gpu ~m_extent ~n_extent ~regimes opt =
    let limits = if is_gpu then gpu_full_limits else cpu_limits in
    match Autotune.matmul_sketch_tree ~is_gpu ~is_cpu:(not is_gpu) ~limits opt with
    | None -> Verdict.p (name ^ ": a matmul site is detected") false
    | Some tree ->
        traffic_pins name ~limits ~elt_bytes:4 ~m_extent ~n_extent tree opt;
        soundness_pins name ~limits tree opt;
        fragment_pins ?scratching name ~m_extent ~n_extent ~regimes:(regimes opt) tree opt;
        pick_audit ~is_gpu (name ^ " pick audit") ~limits opt
  in
  pins ~name:"cpu outer contraction" ~is_gpu:false ~m_extent:64 ~n_extent:64 mko16
    ~regimes:(fun opt ->
      [
        ( "grid-outermost packed, one k block, outer loop: a fragment",
          fun p -> cpu_packed p && grid_outermost p && p.Autotune.sk_bk >= 16 && certain opt p );
        ( "packed, rows inside the reduction: no fragment",
          fun p -> cpu_packed p && not (certain opt p) );
        ("whole-triple under the outer loop: a fragment", fun p -> whole_triple p && certain opt p);
      ]);
  pins ~name:"gpu outer contraction" ~is_gpu:true ~m_extent:64 ~n_extent:64 mko ~regimes:(fun opt ->
      [
        ( "unstaged whole-K under the outer loop: a fragment",
          fun p -> p.Autotune.sk_bk = 0 && certain opt p );
        ( "staged, one k block, outer loop: a fragment",
          fun p -> p.Autotune.sk_bk >= 32 && certain opt p );
      ]);
  pins ~name:"cpu awkward 20^3" ~is_gpu:false ~m_extent:20 ~n_extent:20 awk ~regimes:(fun opt ->
      [
        ( "padded rows, serial shape: a mask-forced fragment",
          fun p ->
            cpu_packed p
            && pads_output ~m_extent:20 ~n_extent:20 p
            && (not (grid_outermost p))
            && certain opt p );
      ]);
  pins ~scratching:true ~name:"gpu awkward 20^3" ~is_gpu:true ~m_extent:20 ~n_extent:20 awk
    ~regimes:(fun opt ->
      [
        ( "padded, one k block: a mask-forced fragment, no pad scratch",
          fun p ->
            pads_output ~m_extent:20 ~n_extent:20 p
            && p.Autotune.sk_bk >= 20 && certain opt p
            && not (scratches opt p) );
        ( "padded, k blocks repeat: a fragment and a pad scratch",
          fun p ->
            pads_output ~m_extent:20 ~n_extent:20 p
            && p.Autotune.sk_bk < 20 && certain opt p && scratches opt p );
      ]);
  pins ~scratching:true ~name:"gpu column-only pad" ~is_gpu:true ~m_extent:64 ~n_extent:20 col
    ~regimes:(fun opt ->
      [
        ( "column pad, one k block: a mask-forced fragment, no pad scratch",
          fun p ->
            pads_output ~m_extent:64 ~n_extent:20 p
            && p.Autotune.sk_bm > 0
            && 64 % p.Autotune.sk_bm = 0
            && p.Autotune.sk_bk >= 20 && certain opt p
            && not (scratches opt p) );
        ( "column pad, k blocks repeat: a fragment and a pad scratch",
          fun p ->
            pads_output ~m_extent:64 ~n_extent:20 p
            && p.Autotune.sk_bm > 0
            && 64 % p.Autotune.sk_bm = 0
            && p.Autotune.sk_bk < 20 && scratches opt p );
      ]);
  pins ~scratching:true ~name:"gpu row-only pad" ~is_gpu:true ~m_extent:20 ~n_extent:64 row
    ~regimes:(fun opt ->
      [
        ( "row pad, k blocks repeat: a fragment and a pad scratch",
          fun p ->
            pads_output ~m_extent:20 ~n_extent:64 p
            && p.Autotune.sk_bn > 0
            && 64 % p.Autotune.sk_bn = 0
            && p.Autotune.sk_bk < 64 && scratches opt p );
      ]);
  pins ~name:"gpu outer contraction, padded" ~scratching:true ~is_gpu:true ~m_extent:20 ~n_extent:64
    mko_row ~regimes:(fun opt ->
      [
        ( "row pad, one k block under the outer loop: a fragment and a pad scratch",
          fun p ->
            pads_output ~m_extent:20 ~n_extent:64 p && p.Autotune.sk_bk >= 32 && scratches opt p );
      ]);
  without_launch_floor (fun () ->
      pins ~name:"cpu k-only pad" ~is_gpu:false ~m_extent:64 ~n_extent:20 col ~regimes:(fun opt ->
          [
            ( "reduction pad alone: no fragment",
              fun p -> cpu_packed p && 20 % p.Autotune.sk_bk <> 0 && not (certain opt p) );
          ]));
  check_wide_scope_edges ();
  (* Corner-judged box refutations: a workgroup-memory cap that admits only the smallest staged
     tiles refutes the large-tile half-boxes at their most favorable corner, pre-expansion — the
     "tile-size interval whose minimum footprint exceeds shared memory" fathom of the issue. *)
  let gpu_tiny_smem =
    { gpu_full_limits with Ir.Backend_intf.max_workgroup_memory_bytes = Some 2048 }
  in
  match Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_tiny_smem mm2 with
  | None -> Stdio.printf "lattice under 2KB smem: no site detected\n"
  | Some tree -> (
      let lifted = Autotune.lift_geometry_lattice tree in
      let box_refutations =
        List.filter (Sspace.refutations lifted) ~f:(fun (path, _) ->
            List.exists path ~f:(fun (_, d) ->
                match d with FD.Lattice_box { lb_lo; lb_hi; _ } -> lb_lo <> lb_hi | _ -> false)
            && List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Geometry FD.Lattice)))
      in
      Stdio.printf "== lattice under a 2048-byte workgroup-memory cap ==\n";
      Stdio.printf "surviving lattice leaves %d; box-level refutations %d, e.g.:\n"
        (List.length
           (List.filter (Sspace.enumerate lifted) ~f:(fun (path, _) ->
                List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Geometry FD.Lattice)))))
        (List.length box_refutations);
      List.iter (List.take box_refutations 2) ~f:(fun (path, w) ->
          Stdio.printf "  %s: %s\n" (FD.render_path path) w);
      (* Review round (Codex P1 on PR #327): the lattice minima and the open-corner pricing must
         come from the same per-format tile selection the tree builds with — a canonical [mma_tile]
         coarser than the selected format's (CUDA's TF32 shape) must not inflate the open-axis
         corner. Canonical 16x16x16, f32 format tile 8x8x8: the open-corner increment prices 8s, and
         the lattice enumerates 8-step multiples. *)
      let gpu_coarse_canonical =
        {
          Ir.Backend_intf.no_hardware_limits with
          mma =
            Some
              {
                Ir.Backend_intf.minimal_mma_capability with
                mma_tile = (16, 16, 16);
                mma_format_tiles = [ ((f32, f32, f32), (8, 8, 8)) ];
              };
        }
      in
      match
        Autotune.matmul_sketch_tree ~is_gpu:true ~is_cpu:false ~limits:gpu_coarse_canonical mm2
      with
      | None -> Stdio.printf "coarse-canonical: no site detected\n"
      | Some tree ->
          let lifted = Autotune.lift_geometry_lattice tree in
          let lattice_leaves =
            List.filter (Sspace.enumerate lifted) ~f:(fun (path, _) ->
                List.exists path ~f:(fun (_, d) -> FD.equal d (FD.Geometry FD.Lattice)))
          in
          let inc = Autotune.sketch_path_traffic_floor ~limits:gpu_coarse_canonical mm2 in
          Stdio.printf "== coarse canonical mma_tile 16^3, format tile 8^3 ==\n";
          Verdict.pf "lattice leaves %d, all 8-step multiples of both axes"
            (List.length lattice_leaves)
            (List.for_all lattice_leaves ~f:(fun (_, p) ->
                 p.Autotune.sk_bm % 8 = 0 && p.Autotune.sk_bk % 8 = 0)
            && List.exists lattice_leaves ~f:(fun (_, p) -> p.Autotune.sk_bm = 8)
            && List.exists lattice_leaves ~f:(fun (_, p) -> p.Autotune.sk_bk = 8));
          Stdio.printf
            "  open-corner lattice increment (format 8s, not canonical 16s) -> %d bytes\n"
            (inc
               [
                 (FD.level (FD.Pipeline `Tensorized), FD.Pipeline `Tensorized);
                 (FD.level (FD.Geometry FD.Lattice), FD.Geometry FD.Lattice);
               ]))

let () =
  (* With both operands mutable, every link-time packing shape must still be refuted. *)
  awkward_section "awkward 20^3 cpu with mutable operands" ~is_gpu:false ~is_cpu:true
    ~limits:cpu_limits
    (awkward ~mutable_:true ~name:"sft_awk_mutable" ())
