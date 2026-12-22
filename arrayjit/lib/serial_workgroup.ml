(* Serial lowering of workgroup barriers; the contract is in the interface. *)

open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Low_level

type serialized_workgroup = {
  sw_proc : optimized;
  sw_grid_loops : (Indexing.symbol * int) list;
  sw_minted_tns : Tn.t list;
}

(* {1 The five steps of [serialize_workgroup_barriers]}

   Each step runs once and hands its result forward. Besides the code, two values cross a step
   boundary: the fragments step 1 bracketed (read by steps 4 and 5) and the cell-target collective
   loops step 3 made serial (read by step 4). *)

let is_empty_stmts stmts = List.for_all stmts ~f:(function Noop | Comment _ -> true | _ -> false)

(* Synchronization in statement position. Unlike {!contains_barrier}, does not enter scope
   bodies. *)
let rec has_sync = function
  | Workgroup_barrier | Tile_mma _ -> true
  | c -> exists_stmt_children ~stmt:has_sync ~scalar:(Fn.const false) c

(* Substitutes a loop symbol through [idx], stopping where an inner loop rebinds it. *)
let subst_indices_bound ~sym ?on_embed ~idx (c : t) : t =
  let rec go_stmt = function
    | For_loop fc when Indexing.equal_symbol fc.index sym -> For_loop fc
    | Scan_loop sc when Indexing.equal_symbol sc.index sym ->
        Scan_loop
          { sc with carried = List.map sc.carried ~f:(fun c -> { c with init = go_sc c.init }) }
    | other -> map_stmt_children ~stmt:go_stmt ~scalar:go_sc ~idx other
  and go_sc = function
    | Embed_index i -> ( match on_embed with Some f -> f i | None -> Embed_index (idx i))
    | other ->
        map_scalar_children ~stmt:go_stmt ~scalar:go_sc
          ~read:(descend_read ~stmt:go_stmt ~scalar:go_sc ~idx)
          ~idx other
  in
  go_stmt c

(* Step 1: materialize implicit bracketing barriers of persistent [simdgroup_fragments] regions
   (matching [C_syntax.render_mma_fragment_scope]'s fallback contract). A [Tile_mma] targeting a
   fragment inside such a region guarantees only a trailing barrier per iteration, while a
   per-statement [Tile_mma] outside one is bracketed on both sides (matching [lane0_guarded] and
   [Schedule.ends_with_barrier]). Also returns the bracketed fragments. *)
let bracket_fragment_scopes (proc : optimized) : t * Set.M(Tn).t =
  if Set.is_empty proc.simdgroup_fragments then (proc.llc, Set.empty (module Tn))
  else
    let fragment_scope_tiles = ref (Set.empty (module Tn)) in
    let rec materialize (c : t) : t =
      match c with
      | Seq _ -> (
          match fragment_region c with
          | Some
              {
                fr_init;
                fr_reduction;
                fr_store;
                fr_rest;
                fr_fragment;
                fr_target = _;
                fr_target_base = _;
                fr_target_ld = _;
                fr_tile = _;
              }
            when Set.mem proc.simdgroup_fragments fr_fragment ->
              fragment_scope_tiles := Set.add !fragment_scope_tiles fr_fragment;
              unflat_lines
                ([
                   Workgroup_barrier; fr_init; materialize fr_reduction; fr_store; Workgroup_barrier;
                 ]
                @ [ materialize (unflat_lines fr_rest) ])
          | _ -> map_stmt_bodies ~stmt:materialize c)
      | Tile_mma _ -> c
      | _ -> map_stmt_bodies ~stmt:materialize c
    in
    let llc = materialize proc.llc in
    (llc, !fragment_scope_tiles)

type slot = { slot : int; sym : Indexing.symbol; extent : int }

type slots = { grid : slot list; workgroup : slot list }
(** Outermost first. *)

(* Step 2: allocate canonical slot symbols for every active [Grid] and [Workgroup] slot. *)
let allocate_slots (llc : t) : slots =
  let axes = hardware_axes llc in
  let max_slot kind =
    List.fold axes ~init:(-1) ~f:(fun m a ->
        if Poly.equal a.ha_kind kind then max m a.ha_slot else m)
  in
  let make_slots kind =
    let hi = max_slot kind in
    if hi < 0 then []
    else
      List.init (hi + 1) ~f:(fun k ->
          let slot = hi - k in
          { slot; sym = Indexing.get_symbol (); extent = slot_max_extent axes kind slot })
  in
  let grid = make_slots `Grid in
  let workgroup = make_slots `Workgroup in
  { grid; workgroup }

let workgroup_dims slots = Array.of_list_map slots.workgroup ~f:(fun s -> s.extent)
let workgroup_threads slots = Array.fold (workgroup_dims slots) ~init:1 ~f:( * )

let slot_info slots kind slot =
  let of_kind = match kind with `Grid -> slots.grid | `Workgroup -> slots.workgroup in
  List.find_exn of_kind ~f:(fun s -> s.slot = slot)

(* Classify a [Workgroup_reduce] loop using the exact provenance and accumulation checks shared with
   [workgroup_reduce_sites] / [C_syntax.try_lane_all_reduce] / [C_syntax.try_warp_reduce]: -
   [`Lane_all_reduce]: reassociable scope-local accumulation; every lane wants the whole total so
   the loop stays serial in every lane. - [`Cell_collective]: warp/workgroup shuffle reduction into
   a shared/materialized/lane-0 cell; must complete across all lanes before the following statement
   (e.g. a lane-0 store). - [`Ordinary]: keeps hardware binding to the workgroup coordinate. *)
let classify_workgroup_reduce ~reassociable ~index ~extent body =
  let stmts = strip_launch_guard ~index ~extent body in
  match lane_all_reduce_local_stmts ~reassociable stmts with
  | Some _ -> `Lane_all_reduce
  | None ->
      if Option.is_some (warp_reduce_cell_statement ~index stmts) then `Cell_collective
      else `Ordinary

(* Step 3: eliminate all [Grid], [Workgroup], and ordinary [Workgroup_reduce] loops by substituting
   their index symbols with the canonical slot coordinates (plus extent guards where an axis is
   narrower than its slot maximum). Also returns the cell-target collective [Workgroup_reduce] loops
   lowered to serial loops under [If (coord_sym == 0)], each mapped to its [coord_sym]: step 4
   indexes per-lane reads by the loop index while keeping the target accumulator cell at lane 0
   ([coord_sym]). *)
let eliminate_hardware_loops ~reassociable slots (llc : t) :
    t * Indexing.symbol Hashtbl.M(Indexing.Symbol).t =
  let iprec = Ops.index_prec () in
  let cell_reduce_loops = Hashtbl.create (module Indexing.Symbol) in
  let rename_sym sym_map s = Option.value (Map.find sym_map s) ~default:s in
  let rename_idx sym_map = Indexing.rename_symbols ~f:(rename_sym sym_map) in
  let rec elim_hw sym_map (c : t) : t =
    match c with
    | Tile_mma tm ->
        map_stmt_children ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
          ~idx:(rename_idx sym_map)
          (Tile_mma { tm with lane = rename_sym sym_map tm.lane })
    | Scan_loop { index; _ } ->
        (* The scan's binder shadows a hardware symbol in its body, not in its carried inits. *)
        map_stmt_children
          ~stmt:(elim_hw (Map.remove sym_map index))
          ~scalar:(elim_hw_scalar sym_map) ~idx:(rename_idx sym_map) c
    | For_loop { index; from_; to_; body; axis } -> (
        if to_ < from_ then Noop
        else
          match axis with
          | Workgroup_reduce -> (
              match
                classify_workgroup_reduce ~reassociable ~index ~extent:(to_ - from_ + 1) body
              with
              | `Lane_all_reduce ->
                  For_loop
                    {
                      index;
                      from_;
                      to_;
                      axis = Serial;
                      body = elim_hw (Map.remove sym_map index) body;
                    }
              | `Cell_collective ->
                  let slot = hardware_depth `Workgroup body in
                  let { sym = coord_sym; _ } = slot_info slots `Workgroup slot in
                  Hashtbl.set cell_reduce_loops ~key:index ~data:coord_sym;
                  let body' = elim_hw (Map.remove sym_map index) body in
                  let cond =
                    Binop
                      ( Ops.Cmpeq,
                        (Embed_index (Indexing.Iterator coord_sym), iprec),
                        (Constant 0.0, iprec) )
                  in
                  unflat_lines
                    [
                      Workgroup_barrier;
                      If
                        {
                          cond = (cond, iprec);
                          body = For_loop { index; from_; to_; axis = Serial; body = body' };
                        };
                      Workgroup_barrier;
                    ]
              | `Ordinary -> bind_to_slot sym_map `Workgroup ~index ~to_ body)
          | _ -> (
              match hardware_kind_of_axis axis with
              | Some kind -> bind_to_slot sym_map kind ~index ~to_ body
              | None ->
                  For_loop
                    { index; from_; to_; axis; body = elim_hw (Map.remove sym_map index) body }))
    | other ->
        map_stmt_children ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
          ~idx:(rename_idx sym_map) other
  (* Substitutes the canonical coordinate for the loop, guarded where the loop is narrower than its
     slot. *)
  and bind_to_slot sym_map kind ~index ~to_ body =
    let { sym = coord_sym; extent; _ } = slot_info slots kind (hardware_depth kind body) in
    let body = elim_hw (Map.set sym_map ~key:index ~data:coord_sym) body in
    if to_ + 1 < extent then
      let cond =
        Binop
          ( Ops.Cmplt,
            (Embed_index (Indexing.Iterator coord_sym), iprec),
            (Constant (Float.of_int (to_ + 1)), iprec) )
      in
      If { cond = (cond, iprec); body }
    else body
  and elim_hw_scalar sym_map (s : scalar_t) : scalar_t =
    map_scalar_children ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
      ~read:
        (descend_read ~stmt:(elim_hw sym_map) ~scalar:(elim_hw_scalar sym_map)
           ~idx:(rename_idx sym_map))
      ~idx:(rename_idx sym_map) s
  in
  let wg_body = elim_hw (Map.empty (module Indexing.Symbol)) llc in
  (wg_body, cell_reduce_loops)

let serial_wg_namespace = "serial_wg"

let fresh_serial_wg_id =
  let c = Stdlib.Atomic.make (-1) in
  fun () -> Stdlib.Atomic.fetch_and_add c 1 + 1

type replicated = {
  rep_proc : optimized;
  rep_fragment_scopes : Set.M(Tn).t;  (** Step 1's fragments, a replicated one as its replica. *)
  rep_minted_tns : Tn.t list;
}

(* Step 4: when the workgroup has multiple threads and contains synchronization points, replicate
   thread-private [Local] arrays and barrier-crossing statement-level locals per workgroup thread,
   and lower sync-bearing [Scan_loop]s into explicit carried-state arrays + serial loops. Every
   placement read and update of the lowering is in this step. *)
let replicate_per_thread ~scope_prec ~set_local_value_prec slots ~fragment_scopes ~cell_reduce_loops
    (proc : optimized) : replicated =
  let placements = Tn.Placements.copy proc.optimize_ctx.placements in
  let proc = { proc with optimize_ctx = { proc.optimize_ctx with placements } } in
  let wg_body = proc.llc in
  if workgroup_threads slots <= 1 || not (has_sync wg_body) then
    { rep_proc = proc; rep_fragment_scopes = fragment_scopes; rep_minted_tns = [] }
  else
    let wg_dims = workgroup_dims slots in
    let wg_idcs =
      Indexing.Index_vec.of_array
        (Array.of_list_map slots.workgroup ~f:(fun s -> Indexing.Iterator s.sym))
    in
    let minted_tns = ref [] in
    let record_minted tn = minted_tns := tn :: !minted_tns in
    let fragment_scope_tiles = ref fragment_scopes in
    let traced_store = ref proc.traced_store in
    let simdgroup_fragments = ref proc.simdgroup_fragments in
    let masked_fragments = ref proc.masked_fragments in
    let privatized_tiles = ref proc.privatized_tiles in
    let is_private_local tn =
      (not (Set.mem proc.workgroup_shared tn))
      && (not (Tn.Placements.is_virtual_force placements tn (Site "678:serial-wg-lowering")))
      && not (Tn.Placements.is_materialized_force placements tn (Site "678:serial-wg-lowering"))
    in
    let touched_private = ref [] in
    let seen_private = Hash_set.create (module Int) in
    let note_tn tn =
      if is_private_local tn && not (Hash_set.mem seen_private tn.Tn.uid) then (
        Hash_set.add seen_private tn.Tn.uid;
        touched_private := tn :: !touched_private)
    in
    iter_buffer_accesses ~touch:note_tn ~on_opaque:(fun () -> ()) wg_body;
    let tn_replicas : Tn.t Hashtbl.M(Int).t = Hashtbl.create (module Int) in
    List.iter (List.rev !touched_private) ~f:(fun tn ->
        if Map.mem proc.swizzled tn || Map.mem proc.pipelined tn then
          invalid_arg
            (Stdlib.Format.asprintf
               "Serial_workgroup.serialize_workgroup_barriers: non-shared swizzled or pipelined \
                local %a is not supported"
               Tn.Debug_name.pp (Tn.debug_name tn));
        let prec = Lazy.force tn.Tn.storage_prec in
        let orig_dims = Lazy.force tn.Tn.dims in
        let rep_id = fresh_serial_wg_id () in
        let rep =
          Tn.create ~namespace:serial_wg_namespace (Tn.Specified prec) ~id:rep_id
            ~label:(Tn.Label.of_string (Printf.sprintf "wg_priv_%d__" rep_id))
            ~unpadded_dims:(lazy (Array.append wg_dims orig_dims))
            ~padding:(lazy None)
            ()
        in
        record_minted rep;
        Tn.Placements.update placements rep Tn.Local (Site "678:serial-wg-lowering");
        let orig_traced = Map.find !traced_store tn in
        let rep_traced =
          match orig_traced with
          | None -> default_traced_array rep
          | Some node ->
              {
                (default_traced_array rep) with
                zero_initialized_by_code = node.zero_initialized_by_code;
              }
        in
        traced_store := Map.add_exn (Map.remove !traced_store tn) ~key:rep ~data:rep_traced;
        if Set.mem !fragment_scope_tiles tn then
          fragment_scope_tiles := Set.add (Set.remove !fragment_scope_tiles tn) rep;
        simdgroup_fragments := Set.remove !simdgroup_fragments tn;
        masked_fragments := Set.remove !masked_fragments tn;
        privatized_tiles :=
          List.map !privatized_tiles ~f:(fun (target, tile) ->
              (target, if Tn.equal tile tn then rep else tile));
        Hashtbl.set tn_replicas ~key:tn.Tn.uid ~data:rep);
    let promoted_locals : Tn.t Hashtbl.M(Scope_id).t = Hashtbl.create (module Scope_id) in
    let promote_scope_id id =
      if not (Hashtbl.mem promoted_locals id) then (
        let prec = scope_prec id in
        let loc_id = fresh_serial_wg_id () in
        let tn =
          Tn.create ~namespace:serial_wg_namespace (Tn.Specified prec) ~id:loc_id
            ~label:(Tn.Label.of_string (Printf.sprintf "wg_loc_%d__" loc_id))
            ~unpadded_dims:(lazy wg_dims)
            ~padding:(lazy None)
            ()
        in
        record_minted tn;
        Tn.Placements.update placements tn Tn.Local (Site "678:serial-wg-lowering");
        traced_store := Map.add_exn !traced_store ~key:tn ~data:(default_traced_array tn);
        Hashtbl.set promoted_locals ~key:id ~data:tn)
    in
    let rec collect_crossing_locals c =
      if has_sync c then
        match c with
        | Seq (a, b) ->
            List.iter
              (flat_lines [ a; b ])
              ~f:(function
                | Declare_local { id; _ } -> promote_scope_id id | s -> collect_crossing_locals s)
        | For_loop { body; _ } | If { body; _ } ->
            List.iter (flat_lines [ body ]) ~f:(function
              | Declare_local { id; _ } -> promote_scope_id id
              | s -> collect_crossing_locals s)
        | Scan_loop { carried; body; _ } ->
            List.iter carried ~f:(fun c ->
                promote_scope_id c.prev;
                promote_scope_id c.next);
            List.iter (flat_lines [ body ]) ~f:(function
              | Declare_local { id; _ } -> promote_scope_id id
              | s -> collect_crossing_locals s)
        | _ -> ()
    in
    collect_crossing_locals wg_body;
    (* Emit a promoted [Set_local] assignment preserving [set_local_value_prec]: when the original
       [Set_local] evaluates at a narrower precision than the local's residency (e.g. a narrowing
       init into a wide-residency bf16 accumulator), stage through a 1-element [Local] temporary at
       [val_prec] so the exact single-step narrowing conversion is preserved before widening into
       [tn[cur_wg_idcs]]. *)
    let rounding_temps : (Ops.prec * Tn.t) list ref = ref [] in
    let rounding_temp_for prec =
      match List.Assoc.find !rounding_temps ~equal:Ops.equal_prec prec with
      | Some tn -> tn
      | None ->
          let rnd_id = fresh_serial_wg_id () in
          let tn =
            Tn.create ~namespace:serial_wg_namespace (Tn.Specified prec) ~id:rnd_id
              ~label:(Tn.Label.of_string (Printf.sprintf "wg_rnd_%d__" rnd_id))
              ~unpadded_dims:(lazy [| 1 |])
              ~padding:(lazy None)
              ()
          in
          record_minted tn;
          Tn.Placements.update placements tn Tn.Local (Site "678:serial-wg-lowering");
          traced_store := Map.add_exn !traced_store ~key:tn ~data:(default_traced_array tn);
          rounding_temps := (prec, tn) :: !rounding_temps;
          tn
    in
    let emit_promoted_assign ~cur_wg_idcs ~id ~tn ~orig_llsc ~rewritten_llsc =
      let store_prec = scope_prec id in
      let val_prec = set_local_value_prec id orig_llsc in
      if Ops.equal_prec val_prec store_prec then
        Set { tn; idcs = cur_wg_idcs; llsc = rewritten_llsc; debug = "" }
      else
        let rnd_tn = rounding_temp_for val_prec in
        let z = Indexing.Index_vec.singleton (Indexing.Fixed_idx 0) in
        Seq
          ( Set { tn = rnd_tn; idcs = z; llsc = rewritten_llsc; debug = "" },
            Set { tn; idcs = cur_wg_idcs; llsc = Get (rnd_tn, z); debug = "" } )
    in
    let remap_tn_idcs ~cur_wg_idcs tn idcs =
      match Hashtbl.find tn_replicas tn.Tn.uid with
      | None -> (tn, idcs)
      | Some rep -> (rep, Indexing.Index_vec.append cur_wg_idcs idcs)
    in
    let subst_backward_index ~sym ~k ~to_ (c : t) : t =
      let by = Indexing.affine ~symbols:[ (-1, k) ] ~offset:to_ in
      let subst_idx = function
        | Indexing.Concat syms when List.mem syms sym ~equal:Indexing.equal_symbol ->
            invalid_arg
              "Serial_workgroup.serialize_workgroup_barriers: backward Scan_loop index in Concat"
        | idx -> Indexing.subst_symbol sym ~by idx
      in
      subst_indices_bound ~sym ~idx:subst_idx c
    in
    let rec rewrite_stmt ~cur_wg_idcs ?cell_target (stmt : t) : t =
      let descend () =
        map_stmt_children
          ~stmt:(rewrite_stmt ~cur_wg_idcs ?cell_target)
          ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read:None)
          stmt
      in
      match classify_statement stmt with
      | Benign | Sync_effect | Opaque_effect | Guard -> descend ()
      | Structural -> (
          match stmt with
          | For_loop fc -> (
              match Hashtbl.find cell_reduce_loops fc.index with
              | Some coord_sym ->
                  let lane_wg_idcs =
                    Indexing.Index_vec.map cur_wg_idcs ~f:(function
                      | Indexing.Iterator s when Indexing.equal_symbol s coord_sym ->
                          Indexing.Iterator fc.index
                      | idx -> idx)
                  in
                  (* Inside a cell-target collective reduction loop, the accumulator target (and its
                     self-read) stays at lane 0 ([cur_wg_idcs]), while any other per-lane private
                     array or promoted local reads lane [fc.index] ([lane_wg_idcs]). *)
                  For_loop
                    {
                      fc with
                      body = rewrite_stmt ~cur_wg_idcs:lane_wg_idcs ~cell_target:cur_wg_idcs fc.body;
                    }
              | None -> descend ())
          | _ -> descend ())
      | Zero_write tn -> (
          match Hashtbl.find tn_replicas tn.Tn.uid with
          | None -> stmt
          | Some rep ->
              loop_over_dims (Lazy.force tn.Tn.dims) ~body:(fun idcs ->
                  Set
                    {
                      tn = rep;
                      idcs = Indexing.Index_vec.append cur_wg_idcs idcs;
                      llsc = Constant 0.0;
                      debug = "";
                    }))
      | Indexed_write _ -> (
          match stmt with
          | Set { tn; idcs; llsc; debug } ->
              let target_wg = Option.value cell_target ~default:cur_wg_idcs in
              let tn', idcs' = remap_tn_idcs ~cur_wg_idcs:target_wg tn idcs in
              let target_read = Option.map cell_target ~f:(fun t_wg -> (tn, idcs, t_wg)) in
              Set
                {
                  tn = tn';
                  idcs = idcs';
                  llsc = rewrite_scalar ~cur_wg_idcs ~target_read llsc;
                  debug;
                }
          | Set_from_vec { tn; idcs; length; vec_unop; arg = v, vp; debug } ->
              let tn, idcs = remap_tn_idcs ~cur_wg_idcs tn idcs in
              Set_from_vec
                {
                  tn;
                  idcs;
                  length;
                  vec_unop;
                  arg = (rewrite_scalar ~cur_wg_idcs ~target_read:None v, vp);
                  debug;
                }
          | _ ->
              invalid_arg
                "Serial_workgroup.serialize_workgroup_barriers: unhandled indexed write in \
                 rewrite_stmt")
      | Dynamic_write _ -> (
          match stmt with
          | Set_dynamic { tn; idcs; dyn_axis; dyn_value = v, vp; llsc; debug } ->
              let tn, idcs, dyn_axis =
                match Hashtbl.find tn_replicas tn.Tn.uid with
                | None -> (tn, idcs, dyn_axis)
                | Some rep ->
                    ( rep,
                      Indexing.Index_vec.append cur_wg_idcs idcs,
                      dyn_axis + Indexing.Index_vec.length cur_wg_idcs )
              in
              Set_dynamic
                {
                  tn;
                  idcs;
                  dyn_axis;
                  dyn_value = (rewrite_scalar ~cur_wg_idcs ~target_read:None v, vp);
                  llsc = rewrite_scalar ~cur_wg_idcs ~target_read:None llsc;
                  debug;
                }
          | _ ->
              invalid_arg
                "Serial_workgroup.serialize_workgroup_barriers: unhandled dynamic write in \
                 rewrite_stmt")
      | Local_decl -> (
          match stmt with
          | Declare_local { id; needs_init } -> (
              match Hashtbl.find promoted_locals id with
              | None -> stmt
              | Some tn ->
                  if needs_init then Set { tn; idcs = cur_wg_idcs; llsc = Constant 0.0; debug = "" }
                  else Noop)
          | _ ->
              invalid_arg
                "Serial_workgroup.serialize_workgroup_barriers: unhandled local decl in \
                 rewrite_stmt")
      | Local_write -> (
          match stmt with
          | Set_local (id, orig_llsc) -> (
              let rewritten_llsc = rewrite_scalar ~cur_wg_idcs ~target_read:None orig_llsc in
              match Hashtbl.find promoted_locals id with
              | None -> Set_local (id, rewritten_llsc)
              | Some tn -> emit_promoted_assign ~cur_wg_idcs ~id ~tn ~orig_llsc ~rewritten_llsc)
          | _ ->
              invalid_arg
                "Serial_workgroup.serialize_workgroup_barriers: unhandled local write in \
                 rewrite_stmt")
      | Cooperative_write _ -> (
          match stmt with
          | Tile_mma ({ d = dt, di; a = at, ai; b = bt, bi; fallback; _ } as tm) ->
              Tile_mma
                {
                  tm with
                  d = remap_tn_idcs ~cur_wg_idcs dt di;
                  a = remap_tn_idcs ~cur_wg_idcs at ai;
                  b = remap_tn_idcs ~cur_wg_idcs bt bi;
                  fallback = rewrite_stmt ~cur_wg_idcs fallback;
                }
          | _ ->
              invalid_arg
                "Serial_workgroup.serialize_workgroup_barriers: unhandled cooperative write in \
                 rewrite_stmt")
      | Scan -> (
          match stmt with
          | Scan_loop { index; from_; to_; direction; carried; body } ->
              if not (has_sync body) then
                map_stmt_children ~stmt:(rewrite_stmt ~cur_wg_idcs)
                  ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read:None)
                  stmt
              else
                let inits =
                  List.map carried ~f:(fun c ->
                      let tn = Hashtbl.find_exn promoted_locals c.prev in
                      let rewritten_llsc = rewrite_scalar ~cur_wg_idcs ~target_read:None c.init in
                      emit_promoted_assign ~cur_wg_idcs ~id:c.prev ~tn ~orig_llsc:c.init
                        ~rewritten_llsc)
                in
                let rotations =
                  List.map carried ~f:(fun c ->
                      let prev_tn = Hashtbl.find_exn promoted_locals c.prev in
                      let next_tn = Hashtbl.find_exn promoted_locals c.next in
                      Set
                        {
                          tn = prev_tn;
                          idcs = cur_wg_idcs;
                          llsc = Get (next_tn, cur_wg_idcs);
                          debug = "";
                        })
                in
                let loop =
                  match direction with
                  | Forward ->
                      For_loop
                        {
                          index;
                          from_;
                          to_;
                          axis = Serial;
                          body = unflat_lines (rewrite_stmt ~cur_wg_idcs body :: rotations);
                        }
                  | Backward ->
                      let k = Indexing.get_symbol () in
                      let body_rev =
                        subst_backward_index ~sym:index ~k ~to_ (rewrite_stmt ~cur_wg_idcs body)
                      in
                      For_loop
                        {
                          index = k;
                          from_ = 0;
                          to_ = to_ - from_;
                          axis = Serial;
                          body = unflat_lines (body_rev :: rotations);
                        }
                in
                unflat_lines (inits @ [ loop ])
          | _ ->
              invalid_arg
                "Serial_workgroup.serialize_workgroup_barriers: unhandled scan in rewrite_stmt")
    and rewrite_read ~cur_wg_idcs ~target_read = function
      | Read_get (tn, idcs) ->
          let wg =
            match target_read with
            | Some (t_tn, t_idcs, t_wg) when same_cell (tn, idcs) (t_tn, t_idcs) -> t_wg
            | _ -> cur_wg_idcs
          in
          let tn, idcs = remap_tn_idcs ~cur_wg_idcs:wg tn idcs in
          Read_get (tn, idcs)
      | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = v, vp } ->
          let tn, idcs, dyn_axis =
            match Hashtbl.find tn_replicas tn.Tn.uid with
            | None -> (tn, idcs, dyn_axis)
            | Some rep ->
                ( rep,
                  Indexing.Index_vec.append cur_wg_idcs idcs,
                  dyn_axis + Indexing.Index_vec.length cur_wg_idcs )
          in
          Read_get_dynamic
            {
              tn;
              idcs;
              dyn_axis;
              dyn_value = (rewrite_scalar ~cur_wg_idcs ~target_read:None v, vp);
            }
      | Read_local id -> (
          match Hashtbl.find promoted_locals id with
          | None -> Read_local id
          | Some tn -> Read_get (tn, cur_wg_idcs))
      | other ->
          map_read_children ~stmt:(rewrite_stmt ~cur_wg_idcs)
            ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read)
            ~read:(rewrite_read ~cur_wg_idcs ~target_read)
            other
    and rewrite_scalar ~cur_wg_idcs ~target_read = function
      | Get (tn, idcs) ->
          scalar_of_read (rewrite_read ~cur_wg_idcs ~target_read (Read_get (tn, idcs)))
      | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
          scalar_of_read
            (rewrite_read ~cur_wg_idcs ~target_read
               (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
      | Get_local id -> scalar_of_read (rewrite_read ~cur_wg_idcs ~target_read (Read_local id))
      | other ->
          if Option.is_some (direct_read other) then
            invalid_arg
              "Serial_workgroup.serialize_workgroup_barriers: unhandled buffer read in \
               rewrite_scalar";
          map_scalar_children ~stmt:(rewrite_stmt ~cur_wg_idcs)
            ~scalar:(rewrite_scalar ~cur_wg_idcs ~target_read)
            ~read:(rewrite_read ~cur_wg_idcs ~target_read)
            other
    in
    let llc = rewrite_stmt ~cur_wg_idcs:wg_idcs wg_body in
    {
      rep_proc =
        {
          proc with
          traced_store = !traced_store;
          llc;
          simdgroup_fragments = !simdgroup_fragments;
          masked_fragments = !masked_fragments;
          privatized_tiles = !privatized_tiles;
        };
      rep_fragment_scopes = !fragment_scope_tiles;
      rep_minted_tns = List.rev !minted_tns;
    }

(* A statement list cut at its synchronization points. [head] precedes the first one and [tail]
   follows the last: both are phases still open, so their statements are bare and mention the
   workgroup coordinates free. [middle] is the closed phases between, in execution order, each
   inside its own coordinate loops, with serial loops and guards only outside those. {!concat}
   closes the one phase two adjacent splits share, and whoever ends a list closes the outer two, so
   no statement is wrapped twice. [No_barrier] is a single open phase. *)
type barrier_split =
  | No_barrier of t list
  | Has_barrier of { head : t list; middle : t list; tail : t list }

let wrap_workgroup slots stmts =
  if is_empty_stmts stmts then []
  else
    let body = unflat_lines stmts in
    [
      List.fold_right slots.workgroup ~init:body ~f:(fun { sym; extent; _ } inner ->
          For_loop { index = sym; from_ = 0; to_ = extent - 1; body = inner; axis = Serial });
    ]

let bind_single ~index k stmts =
  if is_empty_stmts stmts then []
  else [ For_loop { index; from_ = k; to_ = k; body = unflat_lines stmts; axis = Serial } ]

let concat slots s1 s2 =
  match (s1, s2) with
  | No_barrier a, No_barrier b -> No_barrier (a @ b)
  | No_barrier a, Has_barrier { head; middle; tail } ->
      Has_barrier { head = a @ head; middle; tail }
  | Has_barrier { head; middle; tail }, No_barrier b ->
      Has_barrier { head; middle; tail = tail @ b }
  | ( Has_barrier { head = h1; middle = m1; tail = t1 },
      Has_barrier { head = h2; middle = m2; tail = t2 } ) ->
      Has_barrier { head = h1; middle = m1 @ wrap_workgroup slots (t1 @ h2) @ m2; tail = t2 }

let rec scalar_is_wg_uniform slots = function
  | Get _ | Get_dynamic _ | Get_local _ | Get_merge_buffer _ | Local_scope _ -> false
  | sc ->
      not
        (exists_scalar_children ~stmt:(Fn.const false)
           ~scalar:(Fn.non (scalar_is_wg_uniform slots))
           ~idx:(fun idx ->
             List.exists slots.workgroup ~f:(fun s -> Indexing.axis_index_mentions_symbol s.sym idx))
           sc)

let negate_cond (cond_s, cond_p) =
  match cond_s with
  | Binop (Ops.Cmplt, a, b) -> (Binop (Ops.Cmple, b, a), cond_p)
  | Binop (Ops.Cmple, a, b) -> (Binop (Ops.Cmplt, b, a), cond_p)
  | Binop (Ops.Cmpeq, a, b) -> (Binop (Ops.Cmpne, a, b), cond_p)
  | Binop (Ops.Cmpne, a, b) -> (Binop (Ops.Cmpeq, a, b), cond_p)
  | other -> (Binop (Ops.Cmpeq, (other, cond_p), (Constant 0.0, cond_p)), cond_p)

let guard cond stmts =
  if is_empty_stmts stmts then [] else [ If { cond; body = unflat_lines stmts } ]

let try_shift_symbol_by_one ~sym (stmts : t list) : t list option =
  let exception Unshiftable_concat in
  let by = Indexing.affine ~symbols:[ (1, sym) ] ~offset:1 in
  let shift_idx = function
    | Indexing.Concat syms when List.mem syms sym ~equal:Indexing.equal_symbol ->
        raise Unshiftable_concat
    | idx -> Indexing.subst_symbol sym ~by idx
  in
  try Some (List.map stmts ~f:(subst_indices_bound ~sym ~idx:shift_idx))
  with Unshiftable_concat -> None

let rec strip_barriers = function
  | Workgroup_barrier -> Noop
  | other -> map_stmt_children ~stmt:strip_barriers ~scalar:Fn.id other

let rec has_conditional_sync = function
  | If { body; _ } -> has_sync body
  | Tile_mma _ -> false
  | c -> exists_stmt_children ~stmt:has_conditional_sync ~scalar:(Fn.const false) c

let rec has_unconditional_sync = function
  | Workgroup_barrier | Tile_mma _ -> true
  | Seq (a, b) -> has_unconditional_sync a || has_unconditional_sync b
  | For_loop { from_; to_; body; _ } -> from_ <= to_ && has_unconditional_sync body
  | If _ | Scan_loop _ | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Set _
  | Set_dynamic _ | Set_from_vec _ | Set_local _ | Declare_local _ ->
      false

let subst_symbol_const ~sym ~value (c : t) : t =
  let subst_idx = function
    | Indexing.Concat syms when List.mem syms sym ~equal:Indexing.equal_symbol ->
        invalid_arg
          "Serial_workgroup.serialize_workgroup_barriers: loop-variant conditional sync over \
           Concat index"
    | idx -> Indexing.subst_symbol sym ~by:(Indexing.Fixed_idx value) idx
  in
  let on_embed idx =
    match subst_idx idx with
    | Indexing.Fixed_idx v -> Constant (Float.of_int v)
    | other -> Embed_index other
  in
  subst_indices_bound ~sym ~on_embed ~idx:subst_idx c

(* Rewrite a statement tree so no [For_loop] encloses a conditional sync: hoist loop-invariant
   sync-bearing [If]s outside the loop (splitting into true/false loops) and unroll loop-variant
   ones into explicit per-iteration copies. *)
let rec expand_loop_cond_sync (c : t) : t =
  match c with
  | For_loop ({ index; from_; to_; body; _ } as fc) -> (
      let body = expand_loop_cond_sync body in
      if not (has_conditional_sync body) then For_loop { fc with body }
      else if to_ < from_ then Noop
      else
        let rec find_invariant_if = function
          | If { cond = cond_s, cond_p; body = ib }
            when has_sync ib && not (scalar_mentions_symbol index cond_s) ->
              Some (cond_s, cond_p)
          | Seq (a, b) -> (
              match find_invariant_if a with Some _ as r -> r | None -> find_invariant_if b)
          | If { body = ib; _ } -> find_invariant_if ib
          | _ -> None
        in
        let rec specialize_if ~target ~take = function
          | If { cond = cond_s, cond_p; body = ib } ->
              if phys_equal cond_s (fst target) && Ops.equal_prec cond_p (snd target) then
                if take then ib else Noop
              else If { cond = (cond_s, cond_p); body = specialize_if ~target ~take ib }
          | Seq (a, b) -> Seq (specialize_if ~target ~take a, specialize_if ~target ~take b)
          | other -> other
        in
        match find_invariant_if body with
        | Some cond ->
            let b_true =
              expand_loop_cond_sync
                (For_loop { fc with body = specialize_if ~target:cond ~take:true body })
            in
            let b_false =
              expand_loop_cond_sync
                (For_loop { fc with body = specialize_if ~target:cond ~take:false body })
            in
            Seq (If { cond; body = b_true }, If { cond = negate_cond cond; body = b_false })
        | None ->
            (* Loop-variant conditional sync: unroll per iteration substituting [index]. *)
            unflat_lines
              (List.init
                 (to_ - from_ + 1)
                 ~f:(fun step -> subst_symbol_const ~sym:index ~value:(from_ + step) body)))
  | Scan_loop _ | Tile_mma _ -> c
  (* Scalars are kept physically: [specialize_if] finds a guard by its condition's identity. *)
  | _ -> map_stmt_bodies ~stmt:expand_loop_cond_sync c

(* Step 5: fission the workgroup coordinate loops at each reached synchronization point. *)
let fission_at_barriers slots ~fragment_scopes (proc : optimized) : t =
  let wg_body = proc.llc in
  let iprec = Ops.index_prec () in
  let wrap_wg = wrap_workgroup slots in
  let concat = concat slots in
  let is_rotor sym =
    Map.exists proc.pipelined ~f:(fun { pt_rotor; _ } -> Indexing.equal_symbol pt_rotor sym)
  in
  (* Exact monoid split for statements with NO conditional sync. *)
  let rec split_plain (c : t) : barrier_split =
    match c with
    | Noop -> No_barrier []
    | Comment _ -> No_barrier [ c ]
    | Workgroup_barrier -> Has_barrier { head = []; middle = []; tail = [] }
    | Tile_mma { d = d_tn, _; _ } ->
        if Set.mem fragment_scopes d_tn then
          (* Inside a persistent fragment scope: only a trailing barrier per iteration. *)
          Has_barrier { head = [ c ]; middle = []; tail = [] }
        else
          (* Outside a fragment scope: bracketed on both sides. *)
          Has_barrier { head = []; middle = wrap_wg [ c ]; tail = [] }
    | Seq (a, b) -> concat (split_plain a) (split_plain b)
    | If { body; _ } ->
        if has_sync body then
          invalid_arg
            "Serial_workgroup.serialize_workgroup_barriers: unexpected conditional sync in \
             split_plain"
        else No_barrier [ c ]
    | For_loop { index; from_; to_; body; axis = _ } -> (
        if not (has_sync body) then No_barrier [ c ]
        else if to_ < from_ then No_barrier []
        else
          match split_plain body with
          | No_barrier stmts ->
              No_barrier
                [ For_loop { index; from_; to_; body = unflat_lines stmts; axis = Serial } ]
          | Has_barrier { head; middle; tail } when from_ = to_ ->
              Has_barrier
                {
                  head = bind_single ~index from_ head;
                  middle = bind_single ~index from_ middle;
                  tail = bind_single ~index from_ tail;
                }
          | Has_barrier { head; middle; tail } -> (
              if is_empty_stmts tail then
                let head' = bind_single ~index from_ head in
                let iter_body =
                  (if is_empty_stmts head then []
                   else
                     [
                       If
                         {
                           cond =
                             ( Binop
                                 ( Ops.Cmplt,
                                   (Constant (Float.of_int from_), iprec),
                                   (Embed_index (Indexing.Iterator index), iprec) ),
                               iprec );
                           body = unflat_lines (wrap_wg head);
                         };
                     ])
                  @ middle
                in
                let middle' =
                  if is_empty_stmts iter_body then []
                  else
                    [ For_loop { index; from_; to_; body = unflat_lines iter_body; axis = Serial } ]
                in
                Has_barrier { head = head'; middle = middle'; tail = [] }
              else if is_empty_stmts head then
                let iter_body =
                  middle
                  @ [
                      If
                        {
                          cond =
                            ( Binop
                                ( Ops.Cmplt,
                                  (Embed_index (Indexing.Iterator index), iprec),
                                  (Constant (Float.of_int to_), iprec) ),
                              iprec );
                          body = unflat_lines (wrap_wg tail);
                        };
                    ]
                in
                let middle' =
                  [ For_loop { index; from_; to_; body = unflat_lines iter_body; axis = Serial } ]
                in
                Has_barrier { head = []; middle = middle'; tail = bind_single ~index to_ tail }
              else
                match if is_rotor index then None else try_shift_symbol_by_one ~sym:index head with
                | None ->
                    (* Unroll when [index] cannot be shifted by +1 (pipelined rotor or Concat). *)
                    List.init
                      (to_ - from_ + 1)
                      ~f:(fun step ->
                        let k = from_ + step in
                        Has_barrier
                          {
                            head = bind_single ~index k head;
                            middle = bind_single ~index k middle;
                            tail = bind_single ~index k tail;
                          })
                    |> List.fold ~init:(No_barrier []) ~f:concat
                | Some shifted_head ->
                    let head' = bind_single ~index from_ head in
                    let back_edge = wrap_wg (tail @ shifted_head) in
                    let iter_body =
                      middle
                      @ [
                          If
                            {
                              cond =
                                ( Binop
                                    ( Ops.Cmplt,
                                      (Embed_index (Indexing.Iterator index), iprec),
                                      (Constant (Float.of_int to_), iprec) ),
                                  iprec );
                              body = unflat_lines back_edge;
                            };
                        ]
                    in
                    let middle' =
                      [
                        For_loop { index; from_; to_; body = unflat_lines iter_body; axis = Serial };
                      ]
                    in
                    Has_barrier
                      { head = head'; middle = middle'; tail = bind_single ~index to_ tail }))
    | Scan_loop { body; _ } ->
        if not (has_sync body) then No_barrier [ c ]
        else
          invalid_arg
            "Serial_workgroup.serialize_workgroup_barriers: unlowered sync-bearing Scan_loop"
    | Staged_compilation _ | Zero_out _ | Set _ | Set_dynamic _ | Set_from_vec _ | Set_local _
    | Declare_local _ ->
        No_barrier [ c ]
  in
  (* Finish a flat list of statements into barrier-fissioned workgroup phases. When a workgroup-
     uniform [If] encloses a synchronization point (e.g. a narrower [Grid] nest), split the
     surrounding phase conditionally so workgroups taking the false branch do NOT get a phantom
     barrier between statements before and after the skipped [If]. *)
  let rec finish_stmts (stmts : t list) : t list =
    let flat = flat_lines stmts in
    let rec find_cond_if acc = function
      | [] -> None
      | If { cond = cond_s, cond_p; body } :: rest when has_sync body ->
          if not (scalar_is_wg_uniform slots cond_s) then
            invalid_arg
              "Serial_workgroup.serialize_workgroup_barriers: synchronization under non-uniform If \
               guard";
          Some (List.rev acc, (cond_s, cond_p), body, rest)
      | stmt :: rest -> find_cond_if (stmt :: acc) rest
    in
    match find_cond_if [] flat with
    | None -> (
        match List.fold flat ~init:(No_barrier []) ~f:(fun acc s -> concat acc (split_plain s)) with
        | No_barrier stmts -> wrap_wg stmts
        | Has_barrier { head; middle; tail } -> wrap_wg head @ middle @ wrap_wg tail)
    | Some (before, cond, if_body, after) -> (
        let prefix_done, p_tail =
          match
            List.fold before ~init:(No_barrier []) ~f:(fun acc s -> concat acc (split_plain s))
          with
          | No_barrier stmts -> ([], stmts)
          | Has_barrier { head; middle; tail } -> (wrap_wg head @ middle, tail)
        in
        let rec split_until_uncond acc = function
          | [] -> (List.rev acc, None)
          | s :: rest when has_unconditional_sync s -> (List.rev acc, Some (s, rest))
          | s :: rest -> split_until_uncond (s :: acc) rest
        in
        let r_same, r_uncond = split_until_uncond [] after in
        match r_uncond with
        | None ->
            let true_branch = guard cond (finish_stmts (p_tail @ [ if_body ] @ r_same)) in
            let false_branch = guard (negate_cond cond) (finish_stmts (p_tail @ r_same)) in
            prefix_done @ true_branch @ false_branch
        | Some (u, r_after_u) ->
            let u_head, u_mid, u_tail =
              match split_plain u with
              | Has_barrier { head; middle; tail } -> (head, middle, tail)
              | No_barrier _ -> assert false
            in
            let true_branch = guard cond (finish_stmts (p_tail @ [ if_body ] @ r_same @ u_head)) in
            let false_branch = guard (negate_cond cond) (finish_stmts (p_tail @ r_same @ u_head)) in
            prefix_done @ true_branch @ false_branch @ u_mid @ finish_stmts (u_tail @ r_after_u))
  in
  if workgroup_threads slots <= 1 then unflat_lines (wrap_wg [ strip_barriers wg_body ])
  else if not (has_sync wg_body) then unflat_lines (wrap_wg [ wg_body ])
  else unflat_lines (finish_stmts [ expand_loop_cond_sync wg_body ])

let serialize_workgroup_barriers ~scope_prec ~set_local_value_prec ~reassociable (proc : optimized)
    : serialized_workgroup =
  let bracketed, fragment_scopes = bracket_fragment_scopes proc in
  let slots = allocate_slots bracketed in
  let llc, cell_reduce_loops = eliminate_hardware_loops ~reassociable slots bracketed in
  let { rep_proc; rep_fragment_scopes; rep_minted_tns } =
    replicate_per_thread ~scope_prec ~set_local_value_prec slots ~fragment_scopes ~cell_reduce_loops
      { proc with llc }
  in
  let llc = fission_at_barriers slots ~fragment_scopes:rep_fragment_scopes rep_proc in
  {
    sw_proc = { rep_proc with llc };
    sw_grid_loops = List.map slots.grid ~f:(fun { sym; extent; _ } -> (sym, extent));
    sw_minted_tns = rep_minted_tns;
  }
