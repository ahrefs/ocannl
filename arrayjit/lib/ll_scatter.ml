open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_interval.For_low_level
open Ll_queries
open Ll_gates
open Ll_routine
open Ll_routine.For_low_level
open Ll_placement
open Ll_placement.For_low_level

(* gh-ocannl-2444: widened accumulator nodes for narrow-float [Set_dynamic] add-scatters live in
   their own namespace (mirroring [footprint_namespace]), memoized weakly per [(target, acc_prec)]
   so sibling specializations and a search's lowering copies name one stable node without retaining
   dropped graphs (gh-ocannl-1859). *)
let scatter_accum_namespace = "scatter_acc"

let fresh_scatter_accum_id =
  let c = Stdlib.Atomic.make (-1) in
  fun () -> Stdlib.Atomic.fetch_and_add c 1 + 1

let scatter_accum_memo : (string, Tn.t) Hashtbl.t Tn.Weak_table.t = Tn.Weak_table.create 16
let clear_scatter_accum_memo () = Tn.Weak_table.reset scatter_accum_memo
let () = Tn.register_before_accessibility_snapshot clear_scatter_accum_memo

let scatter_accum_node ~(target : Tn.t) (acc_prec : Ops.prec) : Tn.t =
  let bucket =
    Tn.memo_bucket scatter_accum_memo target ~create:(fun () -> Hashtbl.create (module String))
  in
  Hashtbl.find_or_add bucket (Ops.prec_string acc_prec) ~default:(fun () ->
      let tn =
        Tn.Create.node ~namespace:scatter_accum_namespace
          ~kind:(Minted { role = Minted_device; by = Site "2444:scatter-accum" })
          (Tn.Specified acc_prec) ~id:(fresh_scatter_accum_id ())
          ~label:(Tn.Label.cons "scatter_acc" target.Tn.label)
          ~unpadded_dims:(lazy (Tn.dims_array target))
          ~padding:(lazy None)
          ()
      in
      (* Declared intent on the node rather than a lineage-table entry (gh-ocannl-1481), so a
         search's lowering copies keep it. [On_device] (like [Schedule.Split_reduce]'s partials)
         keeps vocab-sized tables off C stacks and per-thread GPU local memory while remaining
         [alias_eligible] in the working arena. *)
      tn)

(* gh-ocannl-2444: accumulate each allowlisted narrow-float [Set_dynamic] add-scatter into a
   temporary [accum_prec]-precision buffer [W], bracketed by an exact widening load [W = T] and a
   single narrowing store-back [T = W]. Because a scatter's target cell is data-dependent,
   {!sink_narrow_reduction_loops} and {!peel_accum_nest} cannot localize it in a register; without
   [W], repeated token hits round to [T]'s narrow storage on every hit.

   Fail-closed allowlist per top-level statement in [flat_lines [ llc ]]: -
   [Utils.debug_log_from_routines ()] is off (matches {!accum_update_widens} / gh-ocannl-2111); -
   the statement holds exactly one [Set_dynamic] in statement position (not inside a [Local_scope]),
   with no enclosing dead loop ([to_ < from_]), no non-[Serial] loop, and no [Staged_compilation],
   [Workgroup_barrier], [Scan_loop], or [Tile_mma]; - at least one enclosing [For_loop] has extent
   [> 1] and is not pinned as a plain [Iterator] on a non-[dyn_axis] axis of [idcs] (so multiple
   iterations can hit the same dynamic cell; provably single-hit scatters decline and avoid
   table-sized scratch); - the target [tn] is non-virtual, not a slice-alias view, has positive
   dims, and its storage precision is [Half_prec] or [Bfloat16_prec] (whose widening and write-back
   round-trip every bit pattern, including infinities and NaNs, losslessly — FP8 declines because
   CUDA's saturating E5M2 cast turns an untouched ±inf into ±57344 on write-back) strictly and
   exactly widened by [accum_prec]; - if [tn] is a routine [Local] (non-virtual and
   not-materialized), the statements preceding this statement cover the full-table widening load
   under {!reads_covered_query}, matching {!refuse_uncovered_local_reads}; - [llsc] is a
   self-accumulating [Add] or [FMA] reading [Get_dynamic] of [tn]'s own dynamic cell (including
   matching [dyn_value] precision), contains no RNG conversion, and neither [dyn_value], the
   contribution, nor any other sub-part of the statement touches [tn]. *)
let widen_narrow_scatters ~(accum_prec : Ops.prec -> Ops.prec) ?(static_indices = [])
    (plc : Tn.Placements.open_) (traced_store : traced_store) (llc : t) : t * traced_store =
  if Utils.debug_log_from_routines () then (llc, traced_store)
  else
    let store = ref traced_store in
    let exception Decline in
    let widen_stmt ~prefix_rev (stmt : t) : t list option =
      let found = ref None in
      let rec scan loops (c : t) =
        match c with
        | Noop | Comment _ | Declare_local _ | Zero_out _ | Set _ | Set_from_vec _ | Set_local _ ->
            ()
        | Staged_compilation _ | Workgroup_barrier | Scan_loop _ | Tile_mma _ -> raise Decline
        | Seq (a, b) ->
            scan loops a;
            scan loops b
        | For_loop { index; from_; to_; axis; body } ->
            if to_ < from_ || not (equal_axis_type axis Serial) then raise Decline;
            scan ((index, from_, to_) :: loops) body
        | If { body; _ } -> scan loops body
        | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } as node ->
            if Option.is_some !found then raise Decline;
            found := Some (node, loops, tn, idcs, dyn_axis, dyn_value, llsc, debug)
      in
      let rec touches_other ~site tn (c : t) =
        if phys_equal c site then false
        else
          match c with
          | Zero_out tn2 -> Tn.equal tn tn2
          | (Set { tn = tn2; _ } | Set_dynamic { tn = tn2; _ } | Set_from_vec { tn = tn2; _ })
            when Tn.equal tn tn2 ->
              true
          | Tile_mma { d = d_tn, _; a = a_tn, _; b = b_tn, _; _ }
            when Tn.equal tn d_tn || Tn.equal tn a_tn || Tn.equal tn b_tn ->
              true
          | _ ->
              exists_stmt_children ~stmt:(touches_other ~site tn)
                ~scalar:(scalar_mentions_tn ~merge_buffer:false tn)
                c
      in
      let rec replace_site ~site ~replacement (c : t) =
        if phys_equal c site then replacement
        else
          match c with
          | Scan_loop _ | Tile_mma _ -> c
          | _ -> map_stmt_bodies ~stmt:(replace_site ~site ~replacement) c
      in
      try
        scan [] stmt;
        match !found with
        | None -> None
        | Some (site, enclosing_loops, tn, idcs, dyn_axis, ((iv, iprec) as dyn_value), llsc, debug)
          ->
            if
              Option.is_some (Tn.Placements.alias_of_open plc tn)
              || Tn.Placements.known_virtual plc tn
            then raise Decline;
            let store_prec = Lazy.force tn.Tn.storage_prec in
            (* Restrict to IEEE narrow floats whose widening and write-back round-trip every bit
               pattern losslessly (CUDA's saturating FP8 E5M2 cast turns untouched ±inf into
               ±57344). *)
            (match store_prec with
            | Ops.Half_prec _ | Ops.Bfloat16_prec _ -> ()
            | _ -> raise Decline);
            let acc_prec = accum_prec store_prec in
            if
              Ops.equal_prec acc_prec store_prec
              || not (Ops.widens_exactly ~from:store_prec ~to_:acc_prec)
            then raise Decline;
            let dims = Lazy.force tn.Tn.dims in
            if
              Indexing.Dims.is_empty dims
              || Indexing.Dims.exists dims ~f:(fun d -> d <= 0)
              || dyn_axis < 0
              || dyn_axis >= Indexing.Dims.length dims
            then raise Decline;
            let has_multi_hit_loop =
              List.exists enclosing_loops ~f:(fun (s, from_, to_) ->
                  to_ > from_
                  && not
                       (Indexing.Index_vec.existsi idcs ~f:(fun ax idx ->
                            ax <> dyn_axis
                            &&
                            match idx with
                            | Indexing.Iterator s' -> Indexing.equal_symbol s s'
                            | _ -> false)))
            in
            if not has_multi_hit_loop then raise Decline;
            if mentions_rng_conversion llsc || scalar_mentions_tn ~merge_buffer:false tn iv then
              raise Decline;
            let is_self = function
              | Get_dynamic { tn = g; idcs = gi; dyn_axis = ga; dyn_value = gv, gprec } ->
                  Tn.equal g tn && ga = dyn_axis && Indexing.Index_vec.equal gi idcs
                  && Ops.equal_prec gprec iprec && equal_scalar_t gv iv
              | _ -> false
            in
            let retarget_llsc =
              match llsc with
              | Binop (Ops.Add, (a, _), (b, _))
                when is_self a && not (scalar_mentions_tn ~merge_buffer:false tn b) ->
                  fun get_acc -> Binop (Ops.Add, get_acc, (b, acc_prec))
              | Binop (Ops.Add, (a, _), (b, _))
                when is_self b && not (scalar_mentions_tn ~merge_buffer:false tn a) ->
                  fun get_acc -> Binop (Ops.Add, (a, acc_prec), get_acc)
              | Ternop (Ops.FMA, (a, pa), (b, pb), (c, _))
                when is_self c
                     && (not (scalar_mentions_tn ~merge_buffer:false tn a))
                     && not (scalar_mentions_tn ~merge_buffer:false tn b) ->
                  fun get_acc -> Ternop (Ops.FMA, (a, pa), (b, pb), get_acc)
              | _ -> raise Decline
            in
            if touches_other ~site tn stmt then raise Decline;
            let acc = scatter_accum_node ~target:tn acc_prec in
            let load_stmt =
              loop_over_extents (Indexing.Dims.to_list dims) ~body:(fun c ->
                  Set { tn = acc; idcs = c; llsc = Get (tn, c); debug = "" })
            in
            if routine_local plc tn then begin
              let live =
                live_view static_indices (unflat_lines (List.rev_append prefix_rev [ load_stmt ]))
              in
              let covered =
                reads_covered_query ~guards_dominate:true static_indices
                  (drop_dead_loop_accesses (affine_accesses live))
              in
              match covered tn with
              | `Covered -> ()
              | `Covered_rmw_exempt _ | `Unknown _ -> raise Decline
            end;
            let get_acc =
              (Get_dynamic { tn = acc; idcs; dyn_axis; dyn_value = (iv, iprec) }, acc_prec)
            in
            let replacement =
              Set_dynamic
                { tn = acc; idcs; dyn_axis; dyn_value; llsc = retarget_llsc get_acc; debug }
            in
            store :=
              Map.update !store acc ~f:(fun prev ->
                  {
                    (Option.value prev ~default:(default_traced_array acc)) with
                    has_assignment = true;
                    read_by_other = true;
                    is_accessing = true;
                  });
            let scatter_stmt = describe_operand_precisions (replace_site ~site ~replacement stmt) in
            let store_stmt =
              loop_over_extents (Indexing.Dims.to_list dims) ~body:(fun c ->
                  Set { tn; idcs = c; llsc = Get (acc, c); debug = "" })
            in
            Some [ load_stmt; scatter_stmt; store_stmt ]
      with Decline -> None
    in
    let changed = ref false in
    let rec walk prefix_rev acc_rev = function
      | [] -> List.rev acc_rev
      | stmt :: rest -> (
          match widen_stmt ~prefix_rev stmt with
          | Some widened ->
              changed := true;
              walk (List.rev_append widened prefix_rev) (List.rev_append widened acc_rev) rest
          | None -> walk (stmt :: prefix_rev) (stmt :: acc_rev) rest)
    in
    let stmts = walk [] [] (flat_lines [ llc ]) in
    if !changed then (unflat_lines stmts, !store) else (llc, traced_store)
