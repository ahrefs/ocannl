open Base
open Sketch_families
open Autotune_types

open struct
  module Sched = Ir.Schedule
  module LL = Ir.Low_level
  module Idx = Ir.Indexing
  module SC = Ir.Schedule_cache
end

(* A beam-expansion candidate's provenance (gh-ocannl-1230): the parent it extends, by its digest
   tag ({!dshort}, the tag the round's beam log and every timing line print), the unit the move
   extends ([None] whole-routine, [Some i] the [i]th segment), and the appended move. Read only by
   {!spec_label}: the saved forms already end in the move, so compilation never consults it, but
   without it every round candidate of one parent prints the same label. [None] for a replay. *)
type move = { mv_parent : string; mv_segment : int option; mv_op : SC.saved_optop }

type whole_flavor =
  | W_saved of SC.saved_schedule * move option
  | W_preset of { block_size : int option }
  | W_sketch of sketch_params

type fiss_flavor =
  | F_preset of {
      block_size : int option;
      privatize : bool;
      config_thresholds : bool;
          (** Use the config-default thresholds ([min_parallel] on GPU, [min_work] on CPU) instead
              of the search's ungated presets ([min_parallel:1] / [min_work:0]) — with
              [block_size = None] this reproduces the untuned default pipeline
              ({!Sched.maybe_default_schedules}) exactly, so the candidate pool always contains the
              behavior the user gets without tuning: on launch-overhead-bound workloads the
              aggressive ungated presets can all lose to it. *)
    }
  | F_saved of SC.saved_segment list * move option
      (** Replay of a fissioned winner (gh-ocannl-1164): the routine is cut where the saved segments
          say ({!Sched.fission_replay}), never re-segmented under the current policy, and the [i]th
          segment gets the [i]th saved schedule — by position, never by digest — once its structural
          digest matches the saved [i]th; a segmentation that no longer fits, or a digest that
          differs, fails the candidate — for a cache entry, a re-search. Whichever mode derived the
          winner's segmentation (the finer [arity_cuts] one included, gh-ocannl-574) is in the data.
      *)
  | F_sketch of {
      plan : Sched.segmentation;
      entries : (seg_key * sketch_params) list;
      staff : (seg_key * sketch_params) list;
      fine : bool;
    }
      (** Per-segment matmul sketches over the segmentation the seed-time enumeration derived
          ([plan], replayed like [F_saved]'s, gh-ocannl-1243): each keyed segment gets the composed
          sketch pipeline instantiated with its entry's parameters, every other segment its kind's
          plain default preset — the pipeline the enumeration ran. Entries match segments by
          POSITION, the way a replay matches saved schedules, never by digest alone: the digest
          leaves placements out. A keyed segment whose digest differs from its key's degrades to the
          preset (the candidate then dedups away by digest); unlike [F_saved] it never replays a
          cache entry, so no loud drift guard is needed. [fine]: [plan] is the {e finer}
          [arity_cuts] segmentation, which frees a matmul site whose segment otherwise carries a
          companion that cannot follow the site's full arity (the lm_head's max-logits reduction,
          gh-ocannl-574). [staff] (gh-ocannl-1138): further keyed segments the candidate schedules
          by their entries' parameters, as [entries]' are -- the running composite's choices for the
          keys other than the one being swept, so a single is timed against the composite it would
          join rather than against every other segment's preset. [entries] stays the candidate's
          focus: what it is a single OF, what the search ranks it as, and the part of its label
          before [" | staff "]; empty [staff] is the bare single. *)
  | F_split of { sites : (sr_site * int) list; staff : (sr_site * int) list }
      (** Split-reduce seeds (gh-ocannl-484 task 3): per listed site, a
          [Sched.Split_reduce { axis = sr_axis; target = sr_target; num_blocks }] — applied
          {e whole-routine, before fission}, unlike the per-segment flavors: the two passes must
          compile as separate kernels (annotating the block loop with both passes in one kernel
          races — the combine needs grid-wide synchronization), and the partials producer/consumer
          pair is exactly the materialized cross-nest edge fission cuts at. Each resulting segment
          then gets the aggressive default preset — the block loop parallelizes pass 1, the combine
          nest annotates like any small kernel. [staff] (gh-ocannl-1138): further sites split by the
          same prelude, the running split composite's choices for the sites other than the one being
          swept; [sites] stays the candidate's focus, and empty [staff] is the bare single. *)
  | F_split_saved of SC.saved_schedule * SC.saved_segment list * move option
      (** Replay of a split-reduce winner: the whole-routine prelude (resolved against the base
          canonical form, re-minting the partials node and fresh symbols via [SC.of_saved]), then
          the saved segments of the {e post-prelude} routine, replayed exactly like [F_saved]. *)
  | F_seeded of seeded_plan
      (** The seeded untuned plan (gh-ocannl-1388): its split prelude whole-routine, as [F_split]'s,
          then its segments through {!seeded_replay}, the replay the recipes' untuned compile runs
          ({!seeded_default}), so the candidate is the step that ships untuned on CUDA and HIP
          (where [model_default_schedule] is off). Seeded FIRST, so the search's floor is that step
          by construction: a search cut short after its first timing, or one whose other candidates
          are all refused, still crowns it. *)
  | F_swap of {
      plan : seeded_plan;
      entries : (seg_key * sketch_params) list;
      staff : (seg_key * sketch_params) list;
    }
      (** A seeded single (gh-ocannl-1664, config [autotune_seeded_singles]): [plan] with the
          segments each keyed entry names decided [Seeded_sketch] of the entry's parameters
          ({!seeded_swap}), compiled as an [F_seeded] of the swapped plan but without its fallback
          to the default segments, so a sketch that does not apply declines the candidate. The keys
          address [plan]'s own segmentation, of the split routine ({!seeded_single_seeds}), so the
          candidate is the seeded plan with one segment code's choice changed and its reading is
          directly comparable with the plan's. [entries] is the focus, as an [F_sketch]'s; [staff],
          the other keys' choices the running seeded composite has changed. *)
  | F_resplit of { from : string; site : sr_site; blocks : int option; plan : seeded_plan }
      (** A seeded split single (gh-ocannl-1697, with [autotune_seeded_singles]): the running seeded
          plan, of digest [from], with the split-reduce site [site] at [blocks] blocks ([None]:
          unsplit), re-derived over the resulting split routine by the plan's own rule
          ({!seeded_resplit}): [plan]. Compiled as an [F_swap] of [plan] that swaps nothing -- its
          prelude, then its segments without the fallback -- so it times on the plan's basis, where
          an [F_split] single timed every segment on its preset. *)

type spec = Whole of whole_flavor | Fiss of fiss_flavor

(* The replayable/cacheable description of a compiled candidate: a fissioned one carries every
   segment of its segmentation in order (gh-ocannl-1164). *)
type form =
  | Whole_saved of SC.saved_schedule
  | Fiss_saved of SC.saved_segment list
  | Split_saved of SC.saved_schedule * SC.saved_segment list

type unit_gen = {
  u_segment : int option;
      (** [Some i] for the [i]th segment of a fissioned form; [None] whole-routine. *)
  u_saved : SC.saved_schedule;
  u_registry : SC.registry;
  u_opt : LL.optimized;  (** The transformed unit, for menu generation. *)
}

(* Log tag for a (possibly '+'-concatenated, fissioned) digest: a plain prefix only reflects the
   first segment — two fissioned programs identical in segment 1 would read as "the same digest"
   (misled the CUDA round-4 analysis on PR #140) — so fold the whole string into the tag. *)
let dshort d =
  String.prefix d 8 ^ "/" ^ String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string d)) 8

let digest_tag = dshort

(* A sketch's label renders EVERY field of its [sketch_params] (gh-ocannl-1230): the tuner seeds
   twins that differ in a single field — the swizzled, pipelined, widened-pack, batch-grid and
   register-tile twins of one geometry — so a field the label leaves out makes two candidates read
   identically in every search log, and either can be crowned under that one label.
   test/operations/autotune_labels enumerates the fields from the type's derived s-expression and
   checks that changing any one of them changes the label, so a new field fails there until it is
   rendered here. Tokens print only where a field departs from its common value, so a typical label
   stays short. *)
let sketch_params_label p =
  let flag b token = if b then token else "" in
  String.concat
    [
      flag p.sk_conv "conv-";
      flag p.sk_mma "mma-";
      (if p.sk_gpu then "gpu" else "cpu");
      Printf.sprintf " %dx%dx%d" p.sk_bm p.sk_bn p.sk_bk;
      (* Register-tile factors: the scalar GPU pipeline's; 0x0 (unused) elsewhere. *)
      (if p.sk_tm = 0 && p.sk_tn = 0 then "" else Printf.sprintf "/%dx%d" p.sk_tm p.sk_tn);
      (if p.sk_simd = 0 then "" else Printf.sprintf " simd%d" p.sk_simd);
      (* The warps dividing a tensorized block's rows (gh-ocannl-3107). *)
      (if p.sk_warps = 1 then "" else Printf.sprintf " warps%d" p.sk_warps);
      (* A widened-pack candidate (gh-ocannl-575) differs from a plain sibling only in the packed
         tiles' precision. *)
      (match p.sk_pack_prec with
      | Some pr -> Printf.sprintf " pack%s" (Ir.Ops.prec_string pr)
      | None -> "");
      (* The swizzled staged twin (gh-ocannl-481 item 3, D3). *)
      (match p.sk_swizzle with
      | None -> ""
      | Some LL.Swizzle_elem -> " swz-elem"
      | Some LL.Swizzle_b128 -> " swz-b128");
      (* The pipelined staged twin (gh-ocannl-487): the cooperative-stage depth; 1 = unpipelined. *)
      (if p.sk_depth = 1 then "" else Printf.sprintf " pd%d" p.sk_depth);
      flag p.sk_hoist " hoist";
      flag p.sk_grid " grid";
      flag p.sk_pack_rest " packrest";
      (* The batch flavors (gh-ocannl-643, gh-ocannl-728): [bgrid] for the batch-grid twin,
         [bgrid-in] for its interior-batch-inside-the-row-blocks order; [sk_batch_inner] is never
         seeded without [sk_batch_grid], and [bin] keeps that combination apart anyway. *)
      (match (p.sk_batch_grid, p.sk_batch_inner) with
      | false, false -> ""
      | true, false -> " bgrid"
      | true, true -> " bgrid-in"
      | false, true -> " bin");
      (* The coalesced layouts' seeds, whose tile fields describe the coalesced site: [coal-n] for
         the interior batch loop merged into the column role (gh-ocannl-1165), [coal-k] for the
         contraction pair merged into one k (gh-ocannl-1279). *)
      (match p.sk_coalesce with
      | None -> ""
      | Some Coalesce_columns -> " coal-n"
      | Some Coalesce_contraction -> " coal-k");
      flag p.sk_epilogue " ep";
      (* The register-tile twins of one CPU tensorized leaf (gh-ocannl-619, gh-ocannl-1166). *)
      (match p.sk_tile with
      | None -> ""
      | Some { Ir.Register_tile.rm; rn; lanes } -> Printf.sprintf " tile-rm%d-rn%d-l%d" rm rn lanes);
      (* Unpadded fallback when 16-byte shared-tile bank padding would exceed
         [max_workgroup_memory_bytes] (gh-ocannl-1842), or residency-tier sibling on saturated
         launches (gh-ocannl-2518). *)
      flag p.sk_no_bank_pad " nopad";
    ]

(* A segment key's tag: {!dshort} of the structural digest, then the keyed segments' first units.
   Segments of one structure but different placements share the digest and are keyed apart
   (gh-ocannl-1243), so the units are what tells their keys apart. *)
let seg_key_tag { key_units; key_digest } =
  Printf.sprintf "%s:u%s" (dshort key_digest)
    (String.concat ~sep:"+u" (List.map key_units ~f:Int.to_string))

(* A per-segment sketch candidate's label: each keyed entry renders its parameters and its segment's
   key tag. Two segments can admit the same parameters -- two matmul segments sharing a tile
   geometry -- and their one-entry candidates schedule different kernels, so without the key they
   would print alike (Codex P2 on PR #1108). A staffed candidate (gh-ocannl-1138) renders its staff
   after [" | staff "], so the focus part reads as it does bare. *)
let fiss_sketch_label ?(staff = []) ~fine entries =
  let render entries =
    String.concat ~sep:","
      (List.map entries ~f:(fun (key, p) -> sketch_params_label p ^ " @" ^ seg_key_tag key))
  in
  Printf.sprintf "F_sketch[%s%s%s]"
    (if fine then "fine " else "")
    (render entries)
    (match staff with [] -> "" | _ -> " | staff " ^ render staff)

(* A split-reduce candidate's label renders EVERY field of each [(site, num_blocks)] entry
   (post-wave task of gh-ocannl-1230), as {!sketch_params_label} does for a sketch: the target by
   its debug name AND its id, since two nodes can share a debug name (two [x.grad]s of one model),
   the split axis, and the interchange chain pair by pair, since two chains of equal length hoist
   different loops. test/operations/autotune_labels enumerates the fields from the type's derived
   s-expression, so a new field fails there until it is rendered here. No token contains [','], the
   entries' separator. *)
let split_site_label (s, num_blocks) =
  let name = Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name s.sr_target)
  and id = Ir.Tnode.id s.sr_target in
  Printf.sprintf "%s %s red%d out%d cost%d b%d%s%s%s%s"
    (if String.equal name id then name else name ^ "#" ^ id)
    (Idx.symbol_ident s.sr_axis) s.sr_red s.sr_out s.sr_cost num_blocks
    (if s.sr_dynamic then " dyn" else "")
    (match s.sr_swaps with
    | [] -> ""
    | swaps ->
        " swap:"
        ^ String.concat ~sep:"+"
            (List.map swaps ~f:(fun (outer, inner) ->
                 Idx.symbol_ident outer ^ "/" ^ Idx.symbol_ident inner)))
    (match s.sr_coalesce with
    | None -> ""
    | Some (outer, inner) -> " coalesce:" ^ Idx.symbol_ident outer ^ "*" ^ Idx.symbol_ident inner)
    (match s.sr_block_hoist with
    | [] -> ""
    | cells -> " hoist:" ^ String.concat ~sep:"+" (List.map cells ~f:Idx.symbol_ident))

let split_sites_label ?(staff = []) sites =
  let render sites = String.concat ~sep:"," (List.map sites ~f:split_site_label) in
  Printf.sprintf "F_split[%s%s]" (render sites)
    (match staff with [] -> "" | _ -> " | staff " ^ render staff)

(* gh-ocannl-1388: the seeded plan's identity, from its content: each split site by its target's
   debug name, extents, block count and interchange length (the ids and symbols {!split_site_label}
   prints are process-local), then the segmentation and every segment's decision with the structural
   digest it was decided on. A plan derived from the same lowering under the same settings renders
   alike in every process. *)
let seeded_plan_digest (plan : seeded_plan) =
  let split =
    List.map plan.sp_split ~f:(fun (s, b) ->
        Stdlib.Format.asprintf "split %a red%d out%d cost%d b%d swaps%d hoist%d%s"
          Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name s.sr_target) s.sr_red s.sr_out s.sr_cost b
          (List.length s.sr_swaps) (List.length s.sr_block_hoist)
          (if s.sr_dynamic then " dyn" else ""))
  in
  let segments =
    match plan.sp_segments with
    | None -> [ "default segments" ]
    | Some (segmentation, segs) ->
        Sexp.to_string_mach (Sched.sexp_of_segmentation segmentation)
        :: List.map segs ~f:(function
          | Seeded_preset -> "preset"
          | Seeded_sketch { digest; params } ->
              "sketch " ^ digest ^ " " ^ Sexp.to_string_mach (sexp_of_sketch_params params)
          | Seeded_sunk { digest; swaps } -> Printf.sprintf "sunk %s %d" digest swaps)
  in
  Stdlib.Digest.to_hex (Stdlib.Digest.string (String.concat ~sep:"\n" (split @ segments)))

let seeded_plan_label (plan : seeded_plan) =
  let count f = function None -> 0 | Some (_, segs) -> List.count segs ~f in
  Printf.sprintf "F_seeded[%s, %d seeded, %d sunk, %d split, plan %s]"
    (match plan.sp_segments with
    | None -> "default segs"
    | Some (segmentation, _) -> Printf.sprintf "%d segs" (List.length segmentation))
    (count (function Seeded_sketch _ -> true | _ -> false) plan.sp_segments)
    (count (function Seeded_sunk _ -> true | _ -> false) plan.sp_segments)
    (List.length plan.sp_split)
    (String.prefix (seeded_plan_digest plan) 8)

(* A seeded single's label: the swapped entries rendered as an [F_sketch]'s, then its staff, then
   the plan it swaps into by the same digest prefix its [F_seeded] label carries. *)
let seeded_swap_label ?(staff = []) (plan : seeded_plan) entries =
  let render entries =
    String.concat ~sep:","
      (List.map entries ~f:(fun (key, p) -> sketch_params_label p ^ " @" ^ seg_key_tag key))
  in
  Printf.sprintf "F_swap[%s%s; plan %s]" (render entries)
    (match staff with [] -> "" | _ -> " | staff " ^ render staff)
    (String.prefix (seeded_plan_digest plan) 8)

(* A seeded split single's label: the site at its new block count ([b0 unsplit] for none), then the
   plan it changes, by the digest prefix its [F_seeded] label carries. *)
let seeded_resplit_label ~from site blocks =
  Printf.sprintf "F_resplit[%s; plan %s]"
    (match blocks with
    | Some b -> split_site_label (site, b)
    | None -> split_site_label (site, 0) ^ " unsplit")
    (String.prefix from 8)

let spec_label =
  let bs_label = function None -> "cfg" | Some b -> Int.to_string b in
  (* A round candidate's suffix (gh-ocannl-1230): the parent's digest tag, then the unit the move
     extended and the move itself, printed from its derived s-expression so every field of the move
     shows: round candidates that differ in parent, unit or move print apart, where the bare
     [F_saved[N segs]] they all used to share named none of the three. A replay ([None]) prints
     nothing. *)
  let move_label = function
    | None -> ("", "")
    | Some { mv_parent; mv_segment; mv_op } ->
        ( " from " ^ mv_parent,
          Printf.sprintf "+%s%s"
            (Option.value_map mv_segment ~default:"" ~f:(Printf.sprintf "seg%d:"))
            (Sexp.to_string_mach (SC.sexp_of_saved_optop mv_op)) )
  in
  function
  | Whole (W_saved (s, move)) ->
      let from, extension = move_label move in
      Printf.sprintf "W_saved[%d ops%s]%s" (List.length s) from extension
  | Whole (W_preset { block_size }) -> Printf.sprintf "W_preset[bs=%s]" (bs_label block_size)
  | Whole (W_sketch p) -> Printf.sprintf "W_sketch[%s]" (sketch_params_label p)
  | Fiss (F_preset { block_size; privatize; config_thresholds }) ->
      Printf.sprintf "F_preset[bs=%s%s%s]" (bs_label block_size)
        (if privatize then " priv" else "")
        (if config_thresholds then " cfg-thresh" else "")
  | Fiss (F_saved (segs, move)) ->
      let from, extension = move_label move in
      Printf.sprintf "F_saved[%d segs%s]%s" (List.length segs) from extension
  | Fiss (F_sketch { entries; staff; fine; _ }) -> fiss_sketch_label ~staff ~fine entries
  | Fiss (F_split { sites; staff }) -> split_sites_label ~staff sites
  | Fiss (F_seeded plan) -> seeded_plan_label plan
  | Fiss (F_swap { plan; entries; staff }) -> seeded_swap_label ~staff plan entries
  | Fiss (F_resplit { from; site; blocks; _ }) -> seeded_resplit_label ~from site blocks
  | Fiss (F_split_saved (prelude, segs, move)) ->
      let from, extension = move_label move in
      Printf.sprintf "F_split_saved[%d prelude ops, %d segs%s]%s" (List.length prelude)
        (List.length segs) from extension

(* Which candidate [tune] attributes as the untuned default, by the label the measurement seam
   receives for it -- and the ONE place that decides it: the [default_seed_digest] attribution in
   [tune] reads this, so a test keyed on it cannot drift from what the report calls the default.
   With automatic scheduling inactive the untuned default is the unscheduled serial form, the
   baseline -- which a GPU backend never dispatches (gh-ocannl-532), so there the default reaches no
   seam at all; with it active, the [config_thresholds] seed reproduces the default pipeline
   exactly, but only when that pipeline fissions -- the whole-routine annotation it is otherwise has
   no reproducing candidate (Codex P1 on PR #279). *)
let default_seed_label ~facts =
  if not (Sched.automatic_schedule_active ~facts) then
    if Ir.Backend_intf.binds_hardware_grid facts then None else Some "baseline"
  else if Sched.default_pipeline_fissions () then
    Some
      (spec_label
         (Fiss (F_preset { block_size = None; privatize = false; config_thresholds = true })))
  else None
