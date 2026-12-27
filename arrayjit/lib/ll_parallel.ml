open Base
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_accum
open Ll_accum.For_low_level

(* gh-ocannl-1168 / gh-ocannl-1238. The [Workgroup_reduce] sites the renderer owns the communication
   of, and whether workgroup-uniform control reaches each: the lane all-reduce into a reassociable
   scope local ([C_syntax.try_lane_all_reduce]) and the warp-shuffle tree into a cell
   ([C_syntax.try_warp_reduce]). Both stage per-simdgroup partials between barriers past one
   simdgroup, and every lane of the workgroup must reach those barriers. Uniform is judged
   conservatively: no enclosing workgroup loop, and every enclosing [If] condition built from
   constants and index symbols no workgroup loop binds -- a scope local or a memory read could carry
   a lane-dependent value ([flag := lane < 32; if flag { ... }]), so either makes it non-uniform.

   gh-ocannl-1334: a site rendered within ONE warp inserts no barrier, but its [ocannl_shfl_xor]
   calls still need every lane of the warp: a full-mask [__shfl_xor_sync] with a lane missing is
   undefined on CUDA, and HIP's [__shfl_xor] and Metal's [simd_shuffle_xor] read undefined values
   from an inactive lane. Those sites answer to WARP uniformity ([wr_warp_uniform]): the same rule
   with the warp as the span. Both renderings bind the site to the workgroup's [.x] slot, require
   its extent to be the whole [.x] dimension and a multiple of the warp, so every warp lies within
   one [.x] row: a workgroup symbol at a slot above 0 (an enclosing workgroup loop always sits above
   the site's slot 0, and its own launch guard reads its symbol) is the same in every lane of a
   warp. Only a slot-0 workgroup symbol, a scope local or a memory read can part a warp's lanes. A
   site failing those rendering preconditions does not shuffle at all, so judging it as if it met
   them over-approximates only by statements that never render.

   Uniformity is decided per loop SYMBOL, not per occurrence: a materializing [Unroll] or a
   [Partition] copies a body with its nested loop symbols, so one symbol can name a copy under
   uniform control and a copy under a lane-dependent guard (staging#1028 review round 2). The
   renderer meets a loop by its symbol, so every copy counts as uniform only when every copy is. *)
type workgroup_reduce_form = Wr_scope_local of scope_id | Wr_cell of Tn.t

type workgroup_reduce_site = {
  wr_index : Indexing.symbol;
  wr_from : int;
  wr_extent : int;
  wr_form : workgroup_reduce_form;
  wr_uniform : bool;
  wr_warp_uniform : bool;
}

(* The warp-shuffle rendering's base: ONE accumulation statement at the level itself, no level or
   guard between -- code generation's [statement_accumulation] of its [decide_accum_width] (both
   local to the [pp_ll] group in c_syntax.ml, over {!decide_accum_width}), asked of the same peel. A
   single [Set] body reaches [peel_accum_nest]'s base directly, so no level, guard or loop bound
   enters the answer. *)
let warp_reduce_cell_statement ~index (stmts : t list) : Tn.t option =
  match stmts with
  | [ (Set { tn; _ } as st) ] -> (
      match peel_accum_nest ~loop_ranges:Affine.Loop_ranges.empty ~free_of:[ index ] st with
      | Some (_, _, `Update _, _, _) -> Some tn
      | Some (_, _, `Scope _, _, _) | None -> None)
  | _ -> None

(* The ONE recognizer for a licensed reassociable lane all-reduce into a scope local
   (gh-ocannl-1124, gh-ocannl-1463), shared by [workgroup_reduce_sites], [check_parallel], and
   [Serial_workgroup]. *)
let lane_all_reduce_local_stmts ~(reassociable : Tn.t -> bool) (stmts : t list) : scope_id option =
  match stmts with
  | [ Set_local (id, llsc) ]
    when reassociable id.tn && Option.is_some (accum_local_update_parts ~id llsc) ->
      Some id
  | _ -> None

let lane_all_reduce_local ~(reassociable : Tn.t -> bool) ~index ~extent (body : t) : scope_id option
    =
  lane_all_reduce_local_stmts ~reassociable (strip_launch_guard ~index ~extent body)

let workgroup_reduce_sites ~(reassociable : Tn.t -> bool) (llc : t) : workgroup_reduce_site list =
  let axes = hardware_axes llc in
  (* [lane]: the symbols that can differ across a workgroup; [warp_lane]: across one warp's lanes (a
     slot-0 workgroup symbol in any copy, see the comment above). *)
  let lane s =
    List.exists axes ~f:(fun a ->
        Poly.equal a.ha_kind `Workgroup && Indexing.equal_symbol a.ha_index s)
  in
  let warp_lane s =
    List.exists axes ~f:(fun a ->
        Poly.equal a.ha_kind `Workgroup && a.ha_slot = 0 && Indexing.equal_symbol a.ha_index s)
  in
  let index_uniform ~lane : Indexing.axis_index -> bool = function
    | Fixed_idx _ | Sub_axis -> true
    | Iterator s -> not (lane s)
    | Affine { symbols; _ } -> not (List.exists symbols ~f:(fun (_, s) -> lane s))
    | Concat syms -> not (List.exists syms ~f:lane)
  in
  let rec uniform_scalar ~lane (sc : scalar_t) =
    match sc with
    | Local_scope _ | Get_local _ | Get _ | Get_dynamic _ | Get_merge_buffer _ -> false
    | _ ->
        not
          (exists_scalar_children ~stmt:(Fn.const false)
             ~scalar:(Fn.non (uniform_scalar ~lane))
             ~idx:(Fn.non (index_uniform ~lane))
             sc)
  in
  let sites = ref [] in
  let rec walk ~uniform ~warp_uniform llc =
    match llc with
    | For_loop { index; from_; to_; axis; body; _ } -> (
        let site =
          match axis with
          | Workgroup_reduce ->
              Option.bind (checked_loop_width from_ to_) ~f:(fun extent ->
                  (* The loop's own launch guard is vacuous with respect to its iteration space. *)
                  let stmts = strip_launch_guard ~index ~extent body in
                  let form =
                    match lane_all_reduce_local_stmts ~reassociable stmts with
                    | Some id -> Some (Wr_scope_local id)
                    | None ->
                        Option.map (warp_reduce_cell_statement ~index stmts) ~f:(fun tn ->
                            Wr_cell tn)
                  in
                  Option.map form ~f:(fun wr_form ->
                      {
                        wr_index = index;
                        wr_from = from_;
                        wr_extent = extent;
                        wr_form;
                        wr_uniform = uniform;
                        wr_warp_uniform = warp_uniform;
                      }))
          | _ -> None
        in
        match site with
        | Some site -> sites := site :: !sites
        | None ->
            let lanes_diverge =
              Option.equal Poly.equal (hardware_kind_of_axis axis) (Some `Workgroup)
            in
            walk ~uniform:(uniform && not lanes_diverge)
              ~warp_uniform:(warp_uniform && not (lanes_diverge && warp_lane index))
              body)
    | If { cond = c, _; body } ->
        walk
          ~uniform:(uniform && uniform_scalar ~lane c)
          ~warp_uniform:(warp_uniform && uniform_scalar ~lane:warp_lane c)
          body
    | Tile_mma _ -> ()
    | _ ->
        fold_stmt_children
          ~stmt:(fun () s -> walk ~uniform ~warp_uniform s)
          ~scalar:(fun () _ -> ())
          ~init:() llc
  in
  walk ~uniform:true ~warp_uniform:true llc;
  let failing judged =
    List.filter_map !sites ~f:(fun site -> Option.some_if (not (judged site)) site.wr_index)
  in
  let divergent = failing (fun site -> site.wr_uniform)
  and warp_divergent = failing (fun site -> site.wr_warp_uniform) in
  let any_copy syms site = List.mem syms site.wr_index ~equal:Indexing.equal_symbol in
  List.rev_map !sites ~f:(fun site ->
      {
        site with
        wr_uniform = site.wr_uniform && not (any_copy divergent site);
        wr_warp_uniform = site.wr_warp_uniform && not (any_copy warp_divergent site);
      })

(* The lane all-reduce's sites (gh-ocannl-1168), and which of them may stage partials between
   barriers: besides workgroup-uniform control, the site must cover the whole [.x] dimension of a
   one-dimensional workgroup. Admission is all-or-none per symbol, like uniformity above. *)
let lane_all_reduce_sites_of ~axes (sites : workgroup_reduce_site list) : lane_all_reduce_site list
    =
  let slot_max = slot_max_extent axes `Workgroup 0 in
  let one_dimensional =
    List.for_all axes ~f:(fun a ->
        match a.ha_kind with `Workgroup -> a.ha_slot = 0 | `Grid -> true)
  in
  let sites =
    List.filter_map sites ~f:(fun site ->
        match site.wr_form with
        | Wr_cell _ -> None
        | Wr_scope_local id ->
            Some
              {
                lar_index = site.wr_index;
                lar_extent = site.wr_extent;
                lar_local = id;
                lar_cross_simdgroup =
                  site.wr_uniform && site.wr_from = 0 && site.wr_extent = slot_max
                  && one_dimensional;
              })
  in
  let refused =
    List.filter_map sites ~f:(fun site ->
        Option.some_if (not site.lar_cross_simdgroup) site.lar_index)
  in
  List.map sites ~f:(fun site ->
      if List.mem refused site.lar_index ~equal:Indexing.equal_symbol then
        { site with lar_cross_simdgroup = false }
      else site)

let lane_all_reduce_sites ~(reassociable : Tn.t -> bool) (llc : t) : lane_all_reduce_site list =
  lane_all_reduce_sites_of ~axes:(hardware_axes llc) (workgroup_reduce_sites ~reassociable llc)

type inserted_collective_form =
  | Lane_all_reduce_partials
  | Warp_reduce_partials
  | Lane_all_reduce_butterfly
  | Warp_reduce_shuffle
[@@deriving sexp_of, equal]

(** The two [_partials] forms; the other two insert warp shuffles only. *)
let inserts_barrier = function
  | Lane_all_reduce_partials | Warp_reduce_partials -> true
  | Lane_all_reduce_butterfly | Warp_reduce_shuffle -> false

type inserted_collective = {
  ic_index : Indexing.symbol;
  ic_extent : int;
  ic_form : inserted_collective_form;
  ic_uniform : bool;
}

(* gh-ocannl-1238 / gh-ocannl-1334. The statements whose rendering emits a lane collective the IR
   does not contain -- a workgroup barrier, or warp shuffles -- ONE notion, read by
   [validate_parallel] (which refuses such a collective under control flow that is not uniform
   across the lanes it spans, before anything renders) and by the renderer of each form. A backend
   without warp shuffles ([warp_size <= 0], the C backends) renders none of them.

   - The lane all-reduce shuffles only where its admission holds -- the butterfly within one
   simdgroup where every lane of the warp reaches the site ([wr_warp_uniform], gh-ocannl-1334), the
   staged partials past one simdgroup where [lar_cross_simdgroup] holds -- and elsewhere renders the
   serial loop in every lane, which needs neither a barrier nor a shuffle. Its entries are listed
   exactly where the admission holds, and the renderer shuffles exactly for a listed entry, so under
   divergent control this form declines to the serial loop and the validator refuses none of its
   entries. Each still carries the walk's own uniformity, so that the validator sees every
   collective the renderer inserts rather than only the ones known to be at risk.

   - The warp-shuffle tree into a cell has neither a barrier-free nor a shuffle-free fallback:
   binding the index instead would race every lane's read-modify-write of the one cell. So its
   entries carry the walk's uniformity, and a non-uniform one is a refusal: past one warp the
   per-warp partials between barriers answer to workgroup uniformity, within one warp the shuffles
   to warp uniformity. Listed whatever else the renderer requires of it (whole warps, a power-of-two
   count, slot 0, the whole [.x] dimension, a wide residency): a site failing those is refused by
   the renderer anyway, so the list over-approximates only by statements that never render. *)
let inserted_collectives ~(reassociable : Tn.t -> bool) ~(warp_size : int) (llc : t) :
    inserted_collective list =
  if warp_size <= 0 then []
  else
    let sites = workgroup_reduce_sites ~reassociable llc in
    let scope_sites =
      List.filter sites ~f:(fun site ->
          match site.wr_form with Wr_scope_local _ -> true | Wr_cell _ -> false)
    in
    let lane =
      List.filter_map
        (List.zip_exn scope_sites (lane_all_reduce_sites_of ~axes:(hardware_axes llc) sites))
        ~f:(fun (site, lar) ->
          let entry ic_form ic_uniform =
            Some { ic_index = lar.lar_index; ic_extent = lar.lar_extent; ic_form; ic_uniform }
          in
          if site.wr_from = 0 && lar.lar_extent = warp_size && site.wr_warp_uniform then
            entry Lane_all_reduce_butterfly site.wr_warp_uniform
          else if
            lar.lar_cross_simdgroup
            && lar.lar_extent % warp_size = 0
            && lar.lar_extent / warp_size > 1
          then entry Lane_all_reduce_partials site.wr_uniform
          else None)
    in
    let cell =
      List.filter_map sites ~f:(fun site ->
          match site.wr_form with
          | Wr_cell _ ->
              let ic_form, ic_uniform =
                if site.wr_extent > warp_size then (Warp_reduce_partials, site.wr_uniform)
                else (Warp_reduce_shuffle, site.wr_warp_uniform)
              in
              Some { ic_index = site.wr_index; ic_extent = site.wr_extent; ic_form; ic_uniform }
          | Wr_scope_local _ -> None)
    in
    lane @ cell

type warp_reduce_cell_site = { wrc_index : Indexing.symbol; wrc_extent : int; wrc_cell : Tn.t }

(* gh-ocannl-1452: the cell-form entries of [inserted_collectives] with their cells, at every extent
   (the backend's [warp_reduce_workgroup_bytes] says which extents stage partials): the statements
   [C_syntax.try_warp_reduce] renders as a warp-shuffle tree, read by [Schedule]'s workgroup-memory
   estimate. *)
let warp_reduce_cell_sites ~(reassociable : Tn.t -> bool) (llc : t) : warp_reduce_cell_site list =
  List.filter_map (workgroup_reduce_sites ~reassociable llc) ~f:(fun site ->
      match site.wr_form with
      | Wr_cell wrc_cell ->
          Some { wrc_index = site.wr_index; wrc_extent = site.wr_extent; wrc_cell }
      | Wr_scope_local _ -> None)

type parallel_violation =
  | Nonzero_start of { index : Indexing.symbol; from_ : int }
  | Too_many_workgroup_slots of { index : Indexing.symbol; slot : int }
  | Annotated_loop_in_local_scope
  | Barrier_workgroup_extent_mismatch of { slot : int; extent : int; max_extent : int }
  | Barrier_under_guard
  | Non_uniform_inserted_collective of {
      index : Indexing.symbol;
      form : inserted_collective_form;
      extent : int;
      warp_size : int;
    }
  | Outer_local_write_in_hardware_loop of {
      loop : Indexing.symbol;
      axis : axis_type;
      local : scope_id;
    }
  | Uncovered_materialized_write of {
      tn : Tn.t;
      missing : thread_slot list;
      is_host_constant : bool;
    }
  | Zero_out_in_parallel of { tn : Tn.t }
  | Tile_mma_lane_not_enclosing_workgroup of { lane : Indexing.symbol }
  | Tile_mma_base_mentions_lane of { lane : Indexing.symbol }
[@@deriving sexp_of, equal, variants]

let parallel_violation_message = function
  | Nonzero_start { index; from_ } ->
      "annotated loop " ^ Indexing.symbol_ident index ^ " must start at 0, starts at "
      ^ Int.to_string from_
  | Too_many_workgroup_slots { index; slot } ->
      "more than 3 " ^ hardware_kind_label `Workgroup ^ " axes in one kernel (loop "
      ^ Indexing.symbol_ident index ^ " needs slot " ^ Int.to_string slot ^ ")"
  | Annotated_loop_in_local_scope -> "hardware-annotated loop inside a Local_scope body"
  | Barrier_workgroup_extent_mismatch { slot; extent; max_extent } ->
      "kernel contains barriers but workgroup extents differ at slot " ^ Int.to_string slot
      ^ " (a barrier under divergent control flow is UB): " ^ Int.to_string extent ^ " vs "
      ^ Int.to_string max_extent
  | Barrier_under_guard -> "barrier under an If guard is divergent"
  | Non_uniform_inserted_collective { index; form; extent; warp_size } ->
      let renders =
        match form with
        | Warp_reduce_partials -> "the multi-warp warp-shuffle reduction into a cell"
        | Lane_all_reduce_partials -> "the cross-simdgroup lane all-reduce"
        | Warp_reduce_shuffle -> "the single-warp warp-shuffle reduction into a cell"
        | Lane_all_reduce_butterfly -> "the single-simdgroup lane butterfly"
      in
      Printf.sprintf "Workgroup_reduce loop %s renders as %s " (Indexing.symbol_ident index) renders
      ^
      if inserts_barrier form then
        Printf.sprintf
          "(extent %d past %d-lane warps), whose inserted workgroup barrier is under control flow \
           that is not workgroup-uniform (an enclosing workgroup loop, or a guard reading a scope \
           local, memory, or a workgroup symbol): lanes taking the other side would skip the \
           barrier the rest wait at"
          extent warp_size
      else
        Printf.sprintf
          "(extent %d within one %d-lane warp), whose inserted warp shuffles are under control \
           flow that is not uniform across a warp (a guard reading a scope local, memory, or a \
           slot-0 workgroup symbol): lanes taking the other side would leave the rest shuffling \
           with inactive lanes, undefined on every GPU backend"
          extent warp_size
  | Outer_local_write_in_hardware_loop { loop; axis; local } ->
      Stdlib.Format.asprintf
        "hardware-annotated loop %s (%s) writes scope local %a (scope %d) bound outside it: \
         binding the loop to hardware threads breaks loop-carried and escaping scalar state \
         (declare the local inside the loop, keep the loop Serial, or use a reassociable \
         Workgroup_reduce lane all-reduce)"
        (Indexing.symbol_ident loop)
        (Sexp.to_string (sexp_of_axis_type axis))
        Tn.Debug_name.pp (Tn.debug_name local.tn) local.scope_id
  | Uncovered_materialized_write { tn; missing; is_host_constant } ->
      let describe_pair (kind, slot) = hardware_kind_label kind ^ " slot " ^ Int.to_string slot in
      Stdlib.Format.asprintf
        "write to materialized node %a is not nested under annotated loops covering all active \
         hardware dimensions (missing: %s): every hardware index of an uncovered dimension \
         executes it, racing or repeating the update"
        Tn.Debug_name.pp (Tn.debug_name tn)
        (String.concat ~sep:", " (List.map missing ~f:describe_pair))
      ^
      (* gh-ocannl-633: a constant's in-kernel init normally moves to a link-time [Host_inits]
         upload before this check ([hosted_constant_inits_to_link_time]); when a bail-out kept it
         (e.g. a padded constant), name the actual culprit — the schedule is not at fault.
         [Broadcast] host-init data preserves scalar shape inference, so the escape also reaches
         one-element literals (gh-ocannl-641). *)
      if is_host_constant then
        ". The write is the in-kernel initialization of a constant that could not be moved to link \
         time; for ndarray literals, --ocannl_limit_constant_fill_size=0 forces host-side \
         initialization"
      else ""
  | Zero_out_in_parallel { tn } ->
      Stdlib.Format.asprintf
        "Zero_out of materialized node %a in a multi-threaded kernel: whole-node zeroing is not \
         distributed across hardware threads; zero via per-element writes under the annotated \
         loops instead (Schedule.Expand_zero expands the init into a loop nest the same geometry \
         ops can annotate)"
        Tn.Debug_name.pp (Tn.debug_name tn)
  | Tile_mma_lane_not_enclosing_workgroup { lane } ->
      "Tile_mma lane " ^ Indexing.symbol_ident lane
      ^ " must be bound by an enclosing Workgroup-typed loop"
  | Tile_mma_base_mentions_lane { lane } ->
      "Tile_mma base indices must not mention the lane axis " ^ Indexing.symbol_ident lane
      ^ " (the tile is jointly owned)"

(* Fast path for the outer-local check in {!check_parallel}: only a kernel holding at least one
   [Set_local] can write a scope local bound outside a hardware loop ([Scan_loop]'s implicit writes
   always target its own carried [prev] local). *)
let rec has_set_local (llc : t) =
  match llc with
  | Set_local _ -> true
  | _ -> exists_stmt_children ~stmt:has_set_local ~scalar:scalar_has_set_local llc

and scalar_has_set_local (sc : scalar_t) =
  exists_scalar_children ~stmt:has_set_local ~scalar:scalar_has_set_local sc

(* The walk of {!parallel_violation}. It raises [Parallel_violation] for a program the
   hardware-annotation rules refuse, and for nothing else, so that a failure beneath it -- a Base
   [_exn] in an analysis it calls, the internal-invariant [invalid_arg] below -- propagates as the
   bug it is instead of reading as a refused schedule. *)
exception Parallel_violation of parallel_violation

let outer_local_write_in_hardware_loop ~(reassociable : Tn.t -> bool)
    ~(active_loop :
       index:Indexing.symbol -> axis:axis_type -> from_:int -> to_:int -> body:t -> axis_type option)
    (llc : t) : (Indexing.symbol * axis_type * scope_id) option =
  if not (has_set_local llc) then None
  else
    let unlicensed_axis : axis_type Hashtbl.M(Scope_id).t Hashtbl.M(Indexing.Symbol).t =
      Hashtbl.create (module Indexing.Symbol)
    in
    let record_unlicensed ~loop_sym ~axis id =
      let per_loop =
        Hashtbl.find_or_add unlicensed_axis loop_sym ~default:(fun () ->
            Hashtbl.create (module Scope_id))
      in
      ignore (Hashtbl.add per_loop ~key:id ~data:axis)
    in
    let hooks =
      {
        (Access_fold.hooks ()) with
        statement =
          (fun _ctx stack stmt ->
            match classify_statement stmt with
            | Local_write -> (
                match stmt with
                | Set_local (id, _) ->
                    List.iter stack ~f:(function
                      | Some (loop_sym, axis, licensed_id)
                        when not (Option.equal Scope_id.equal licensed_id (Some id)) ->
                          record_unlicensed ~loop_sym ~axis id
                      | Some _ | None -> ());
                    Access_fold.Continue stack
                | _ -> Access_fold.Continue stack)
            | Structural -> (
                match stmt with
                | For_loop { index; from_; to_; axis; body; _ } ->
                    if to_ < from_ then Access_fold.Prune stack
                    else
                      let entry =
                        match active_loop ~index ~axis ~from_ ~to_ ~body with
                        | Some effective_axis ->
                            let licensed_id =
                              match effective_axis with
                              | Workgroup_reduce ->
                                  Option.bind (checked_loop_width from_ to_) ~f:(fun extent ->
                                      lane_all_reduce_local ~reassociable ~index ~extent body)
                              | Grid | Workgroup | Serial | Unrolled | Vectorized -> None
                            in
                            Some (index, effective_axis, licensed_id)
                        | None -> None
                      in
                      Access_fold.Continue (entry :: stack)
                | _ -> Access_fold.Continue stack)
            | Benign | Local_decl | Guard | Scan | Sync_effect | Opaque_effect | Zero_write _
            | Indexed_write _ | Dynamic_write _ | Cooperative_write _ ->
                Access_fold.Continue stack);
        after_statement =
          (fun _ctx stack stmt ->
            match stmt with
            | For_loop _ -> ( match stack with _ :: rest -> rest | [] -> [])
            | _ -> stack);
      }
    in
    ignore (Access_fold.fold ~policy:live ~hooks ~init:[] llc);
    if Hashtbl.is_empty unlicensed_axis then None
    else
      let _, effects = affine_relations llc in
      let binders = local_binders_of_effects effects in
      List.find_map effects ~f:(fun (e : _ Affine.statement_effect) ->
          match e.Affine.e_kind with
          | Affine.Local_write { local_tn; local_id } when Affine.loops_live e.Affine.e_loops ->
              let id = { tn = local_tn; scope_id = local_id } in
              List.find_map (Affine.Loop_chain.to_alist e.Affine.e_loops) ~f:(fun (sym, _) ->
                  match Hashtbl.find unlicensed_axis sym with
                  | Some by_id -> (
                      match Hashtbl.find by_id id with
                      | Some axis when not (local_bound_in_loop binders ~loop_index:sym id) ->
                          Some (sym, axis, id)
                      | _ -> None)
                  | None -> None)
          | Affine.Local_write _ | Affine.Local_declare _ | Affine.Local_read _ | Affine.Scope_body
          | Affine.Merge_read _ | Affine.Barrier | Affine.Staged | Affine.Mma ->
              None)

let check_parallel ~warp_size ~reassociable ~fork_join plc (llc : t) : unit =
  let violation v = raise (Parallel_violation v) in
  let axes = hardware_axes llc in
  if not (List.is_empty axes) then (
    List.iter axes ~f:(fun a ->
        if a.ha_from_ <> 0 then violation (Nonzero_start { index = a.ha_index; from_ = a.ha_from_ });
        (* Grid slots [>= 2] fold onto the hardware [.z] dimension (see the hardware-axis section
           comment), so any number of grid axes is renderable; workgroup slots stay capped at the
           three threadgroup dimensions. *)
        if a.ha_slot > 2 && Poly.equal a.ha_kind `Workgroup then
          violation (Too_many_workgroup_slots { index = a.ha_index; slot = a.ha_slot }));
    if scalar_scopes_have_annotated llc then violation Annotated_loop_in_local_scope;
    if contains_barrier llc then (
      List.iter axes ~f:(fun a ->
          match a.ha_kind with
          | `Workgroup ->
              let m = slot_max_extent axes `Workgroup a.ha_slot in
              if a.ha_extent <> m then
                violation
                  (Barrier_workgroup_extent_mismatch
                     { slot = a.ha_slot; extent = a.ha_extent; max_extent = m })
          | `Grid -> ());
      fold_statement_positions ~init:() llc ~statement:(fun _ () stmt ->
          match stmt with
          | If { body; _ } ->
              if contains_barrier body then violation Barrier_under_guard;
              Access_fold.Prune ()
          | _ -> Access_fold.Continue ()));
    (* gh-ocannl-1238 / gh-ocannl-1334: the guarded-barrier rule for the lane collectives the IR
       does not contain, inserted barriers and warp shuffles alike. An inserted collective is not
       held to the rule above -- no [If] at all -- but to uniformity over the lanes it spans, the
       question its renderer asks: the lane all-reduce keeps its cross-simdgroup form under a guard
       on a serial query symbol (gh-ocannl-1168), a [Workgroup_reduce] reduction under a padding or
       symbolic-extent guard on a [Grid] or serial symbol has every lane of the workgroup on one
       side of it, and a single-warp shuffle under a guard on an enclosing workgroup row (a slot
       above 0) has every lane of each warp on one side. Nor to the extent rule: an inserted
       collective sits inside its own loop's rendering, which covers the whole [.x] dimension, never
       under a guarded sibling workgroup loop. *)
    List.iter (inserted_collectives ~reassociable ~warp_size llc) ~f:(fun ic ->
        if not ic.ic_uniform then
          violation
            (Non_uniform_inserted_collective
               { index = ic.ic_index; form = ic.ic_form; extent = ic.ic_extent; warp_size }));
    (* Launch dimensions are global to the kernel, so a materialized write must be nested under
       annotated loops covering EVERY active (non-unit) hardware dimension -- a statement covering
       only some of them executes once per hardware index of each uncovered dimension, racing or
       repeating read-modify-write updates (PR #89 review). A whole-node [Zero_out] is never
       distributed across threads by nesting, so in a multi-threaded kernel it is rejected outright;
       distribute zeroing as ordinary per-element [Set]s instead. *)
    let pair_equal (k1, s1) (k2, s2) = Poly.equal k1 k2 && s1 = s2 in
    let active =
      List.filter_map axes ~f:(fun a ->
          if slot_max_extent axes a.ha_kind a.ha_slot > 1 then Some (a.ha_kind, a.ha_slot) else None)
      |> List.dedup_and_sort ~compare:Poly.compare
    in
    (* gh-ocannl-1463: under hardware-thread execution ([not fork_join]), an active
       ([slot_max_extent > 1]), live ([to_ >= from_]) hardware loop writing a scope local bound
       outside it breaks loop-carried and escaping scalar state — except for a [Workgroup_reduce]
       loop recognized by the shared lane all-reduce predicate ({!lane_all_reduce_local}). Extract
       [affine_relations] at most once for the kernel, and only when the kernel contains a
       [Set_local]. Under [fork_join], cc keeps its serial [Grid_scope_local_escapes] fallback and
       serial nested-Grid / Workgroup loops. *)
    if (not fork_join) && not (List.is_empty active) then
      Option.iter
        (outer_local_write_in_hardware_loop ~reassociable
           ~active_loop:(fun ~index:_ ~axis ~from_:_ ~to_:_ ~body ->
             match hardware_kind_of_axis axis with
             | Some kind ->
                 let slot = hardware_depth kind body in
                 if List.mem active (kind, slot) ~equal:pair_equal then Some axis else None
             | None -> None)
           llc)
        ~f:(fun (loop, axis, local) ->
          violation (Outer_local_write_in_hardware_loop { loop; axis; local }));
    let slot_of_index = List.map axes ~f:(fun a -> (a.ha_index, (a.ha_kind, a.ha_slot))) in
    let check_covered_write ~covered tn =
      let missing = List.filter active ~f:(fun p -> not (List.mem covered p ~equal:pair_equal)) in
      if
        (not (List.is_empty missing))
        && Tn.equal_decision (Tn.Placements.decided_exn plc tn) Tn.On_device
      then
        violation
          (Uncovered_materialized_write
             { tn; missing; is_host_constant = Tn.known_host_constant tn })
    in
    (* [fork_join] (gh-ocannl-1458, gh-ocannl-1843): the C backends launch nothing. They run each
       pool-parallel [Grid] loop as one synchronous dispatch joined before the next statement, and
       everything outside [Grid] loops once, on the calling thread. A write nested under no [Grid]
       loop therefore executes once, in program order, whatever loops are annotated elsewhere.

       A write under a [Grid] loop has exactly one concurrent dimension on such a renderer: its
       dispatch, the OUTERMOST [Grid] loop enclosing it -- the only loop of a statement path the
       renderer's pool collection considers (it does not descend into a [Grid] loop's body, and a
       loop it declines renders serial). Every other annotated loop renders serially: a nested
       [Grid] loop and a [Workgroup] or [Tile_mma] lane loop inside the chunk, and those of another
       nest in that nest's own dispatch. So no write executes once per index of an uncovered
       dimension, the only failure the coverage rule detects -- which is why it exists for
       kernel-global launch dimensions alone -- and the slot a fork-join write could miss is its own
       dispatch, which encloses it by definition. Under [fork_join] the coverage rule therefore
       counts nothing, for any write ([gpu_coverage_rule]). What stays: a whole-node [Zero_out]
       under a [Grid] loop (every iteration zeroes the whole node, a real race), and every
       structural rule above and in [Tile_mma]'s arm. Iteration independence within a dispatch was
       never this function's to prove: the annotating pass's hazard proof, [parallel_grid_safe] and
       the renderer's store-separation check decide it. *)
    let gpu_coverage_rule = not fork_join in
    (* [Access_fold] shares the same [ctx.loops] list across sibling statements in a nest, so
       caching by physical identity computes hardware-slot coverage once per loop context. *)
    let cached_loops = ref [] in
    let cached_covered = ref [] in
    let covered_for (loops : Access_fold.binder list) =
      if not (phys_equal loops !cached_loops) then (
        cached_loops := loops;
        cached_covered :=
          List.filter_map loops ~f:(fun (b : Access_fold.binder) ->
              if Option.is_some b.axis then
                List.Assoc.find slot_of_index ~equal:Indexing.equal_symbol b.index
              else None));
      !cached_covered
    in
    let check_writes () =
      fold_statement_positions ~init:() llc ~statement:(fun ctx () stmt ->
          match classify_statement stmt with
          | Zero_write tn ->
              let in_grid =
                List.exists ctx.loops ~f:(fun (b : Access_fold.binder) ->
                    Option.equal equal_axis_type b.axis (Some Grid))
              in
              if
                (in_grid || gpu_coverage_rule)
                && (not (List.is_empty active))
                && Tn.equal_decision (Tn.Placements.decided_exn plc tn) Tn.On_device
              then violation (Zero_out_in_parallel { tn });
              Access_fold.Continue ()
          | Indexed_write (tn, _) | Dynamic_write tn ->
              if gpu_coverage_rule then check_covered_write ~covered:(covered_for ctx.loops) tn;
              Access_fold.Continue ()
          | Cooperative_write { d = d_tn; _ } ->
              (match stmt with
              | Tile_mma { d = _, d_idcs; a = _, a_idcs; b = _, b_idcs; lane; _ } ->
                  (* The cooperating [lane] axis must be a real enclosing [Workgroup]-typed loop:
                     the launch needs its threads, hardware backends reach the intrinsic on all of
                     them together, and serial renderers key their once-per-simdgroup guard off its
                     index. *)
                  (match List.Assoc.find slot_of_index ~equal:Indexing.equal_symbol lane with
                  | Some (`Workgroup, _)
                    when List.exists ctx.loops ~f:(fun (b : Access_fold.binder) ->
                             Indexing.equal_symbol b.index lane) ->
                      ()
                  | _ -> violation (Tile_mma_lane_not_enclosing_workgroup { lane }));
                  (* The tile is jointly owned by the simdgroup: per-lane element ownership is
                     architecture-opaque, so no base index may mention the lane. *)
                  Indexing.Index_vec.iter
                    (Indexing.Index_vec.concat [ d_idcs; a_idcs; b_idcs ])
                    ~f:(fun idx ->
                      if axis_index_mentions_symbol lane idx then
                        violation (Tile_mma_base_mentions_lane { lane }));
                  (* The tile store covers the lane slot by decree (the statement is nested under
                     the lane loop, adding its slot to [covered]); under hardware-thread mode the
                     other active slots follow the ordinary rule, and under [fork_join] none is
                     counted. *)
                  if gpu_coverage_rule then
                    check_covered_write ~covered:(covered_for ctx.loops) d_tn
              | _ ->
                  (* [classify_statement] maps only [Tile_mma] to [Cooperative_write]: reaching this
                     arm is a bug in that classification, not a violation of the program. *)
                  invalid_arg
                    "Low_level.validate_parallel: unexpected non-Tile_mma Cooperative_write");
              Access_fold.Prune ()
          | Benign | Structural | Local_write | Local_decl | Guard | Scan | Sync_effect
          | Opaque_effect ->
              Access_fold.Continue ())
    in
    check_writes ())

let parallel_violation ?(warp_size = 0) ?(reassociable = fun _ -> false) ?(fork_join = false)
    (plc : Tn.Placements.sealed) (llc : t) : parallel_violation option =
  match check_parallel ~warp_size ~reassociable ~fork_join plc llc with
  | () -> None
  | exception Parallel_violation v -> Some v

let validate_parallel ?warp_size ?reassociable ?fork_join plc (llc : t) : unit =
  Option.iter (parallel_violation ?warp_size ?reassociable ?fork_join plc llc) ~f:(fun v ->
      invalid_arg ("Low_level.validate_parallel: " ^ parallel_violation_message v))

let validate_parallel_classified ~warp_size ~reassociable ~fork_join plc llc =
  Option.iter (parallel_violation ~warp_size ~reassociable ~fork_join plc llc) ~f:(fun v ->
      raise
        (Schedule_outcome.Cause_at
           ( Schedule_outcome.Backend_codegen,
             Schedule_outcome.Illegal_schedule
               {
                 check = "Low_level.validate_parallel";
                 detail = "Low_level.validate_parallel: " ^ parallel_violation_message v;
               } )))
