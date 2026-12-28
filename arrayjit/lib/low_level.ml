open Base
module Lazy = Utils.Lazy
module Nd = Ndarray
module Tn = Tnode

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_LOW_LEVEL=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_LOW_LEVEL"]

include Ll_ir
open Ll_ir.For_low_level
module Canonical_render = Canonical_render
include Ll_precision
include Ll_interval
open Ll_interval.For_low_level
include Ll_simplify
include Ll_queries
include Ll_accum
include Ll_parallel
include Ll_scope
include Ll_cse
include Ll_zero
include Ll_one_hot
include Ll_gates
open Ll_gates.For_low_level
include Ll_narrow
open Ll_narrow.For_low_level
include Ll_routine
open Ll_routine.For_low_level
include Ll_tracing
include Ll_capture
include Ll_replay
open Ll_replay.For_low_level
include Ll_virtualize
open Ll_virtualize.For_low_level
include Ll_placement
open Ll_placement.For_low_level
include Ll_analysis
include Ll_analysis.For_low_level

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
        Tn.create ~namespace:scatter_accum_namespace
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

(* gh-ocannl-1011: the passes virtualized code receives on its way to being the routine's schedule —
   cleanup's commitments and retractions, simplification under the routine's interval environment,
   the hosted-constant link-time conversion, the one-hot reduction rewrite, the scalar and the
   cross-statement CSE, then re-describing the operand annotations those rewrites left stale
   (gh-ocannl-1739, {!describe_operand_precisions}) — as one function, so the flip-candidate
   pricer's synthetic instantiation ({!instantiate_at_synthetic_read}) receives exactly the pipeline
   the emitted code does rather than a remembered subset of it. *)
let post_virtualization_pipeline ?retractable_observable_scopes plc traced_store ~input_scopes
    ~static_indices (llc : t) : t * traced_store * Tn.Placements.open_ =
  let llc, plc =
    cleanup_virtual_llc ?retractable_observable_scopes ~traced_store plc ~input_scopes
      ~static_indices llc
  in
  let llc = simplify_llc static_indices llc in
  let llc, traced_store = hosted_constant_inits_to_link_time plc traced_store llc in
  let llc =
    describe_operand_precisions @@ hoist_cross_statement_cse @@ eliminate_common_subexpressions
    @@ sink_narrow_reduction_loops
    @@ rewrite_one_hot_reductions ~static_indices llc
  in
  (llc, traced_store, plc)

let writes_node (self : Tn.t) (c : t) =
  fold_statement_positions ~init:false c ~statement:(fun _ found stmt ->
      if found then Access_fold.Prune true
      else
        match direct_write stmt with
        | Some tn when Tn.equal tn self -> Prune true
        | _ -> Continue false)

(* gh-ocannl-1152: stored templates and a setter re-walk must both validate every live read before
   offering an inline flip. The instantiations only validate: [placements] is left as given. *)
let computations_at_reads ~placements ~static_indices ~raw self computations =
  try
    (* The flip replays at every read the routine has of [self] — outside its own setters, whose
       self-reads the store turned into the scope local — and the first read the inliner cannot
       serve commits the node materialized (a consumption-time rejection, 13 and the like), so each
       is instantiated here at its own indices. *)
    let reads =
      List.concat_map (flat_lines [ raw ]) ~f:(fun stmt ->
          if writes_node self stmt then []
          else
            List.filter (affine_accesses stmt) ~f:(fun (a : Tn.t Affine.access) ->
                Tn.equal a.a_tn self && (not a.a_write) && Affine.loops_live a.a_loops))
    in
    if List.exists reads ~f:(fun a -> Option.is_some a.Affine.a_dyn_axis) then
      Error (`Read "dynamic-gather-read")
    else
      List.fold_result reads ~init:() ~f:(fun () (a : Tn.t Affine.access) ->
          Result.map ~f:ignore
            (instantiate_computations ~fresh_symbol:pricing_symbol ~placements
               ~call_range:(Affine.Loop_chain.find a.a_loops)
                 (* A flip candidate is a node [decide_placements] decides: the coverage rule, not
                    the inliner, proves its guards' fallback (gh-ocannl-1897). *)
               ~coverage_exempt:false ~id:(pricing_scope self) self computations static_indices
               a.a_map))
      |> Result.map ~f:(fun () -> (placements, computations))
      |> Result.map_error ~f:(fun code -> `Read code)
  with Utils.User_error m | Invalid_argument m | Failure m -> Error (`Read m)

(* gh-ocannl-1011: the computations the virtualizer stores for [self] when it is NOT materialized —
   for a node a heuristic cap materialized before the walk, whose computation the routine's walk
   therefore never stored — obtained by running that walk
   ({!Ll_virtualize.For_low_level.virtual_llc}) over the routine's raw statements writing [self], in
   a scratch world: copies of the lineage ([ctx]), of the placements as the routine's walk left them
   ([placements]) with [self] undecided, and of the footprint decisions, over the raw analysis'
   traced store ([traced_store]) — storing only [self] ([~only_store]), so every other node keeps
   the computation the routine's walk stored instead of gaining a second copy. So the walk decides
   everything a flip to inlining changes about the node's own computation — where it is captured,
   which refusals apply, the raw storage of a packed-uniform producer, and a footprint read its
   setter no longer hosts retracting to inlining or to the producer's materialization — then checks
   that every read site the routine has for the node is one the inliner can serve, and returns the
   scratch placements with the stored computations, the world a read of the flipped node is
   instantiated in. [Error] carries the rejection code, tagged by who refused (gh-ocannl-1093):
   [`Store] for the walk's own verdict on the node's computation — where it is captured, so it
   refuses every recompute reading, footprint-scoped as well as inlined — and [`Read] for a read
   site the inliner cannot serve, which refuses the inlined reading only. The scratch lineage
   already holds this routine's own templates, which the re-walk's entry snapshot takes for
   inherited ones; that changes nothing it prices — the reads of them it replays are ones the
   routine's walk already served — beyond turning a merge-reading template into a refusal, whose
   inlined merge read would have made the count opaque anyway. *)
let walked_computations ~(ctx : optimize_ctx) ~placements ~traced_store ~reverse_node_map
    ~footprint_scoped ~static_indices ~live_local ~raw (self : Tn.t) :
    ( Tn.Placements.open_ * (Indexing.Index_vec.t option * t) list,
      [ `Store of string | `Read of string ] )
    Result.t =
  match List.filter (flat_lines [ raw ]) ~f:(writes_node self) with
  | [] -> Error (`Store "12:no-setter")
  | stmts -> (
      let scratch =
        {
          ctx with
          placements = Tn.Placements.withdraw placements self;
          computations = Map.remove ctx.computations self;
        }
      in
      let guarded ~tag f =
        try f () with Utils.User_error m | Invalid_argument m | Failure m -> Error (tag m)
      in
      guarded ~tag:(fun m -> `Store m) @@ fun () ->
      let _, _, _, _, scratch =
        virtual_llc ~fresh_symbol:pricing_symbol ~fresh_scope:pricing_scope ~only_store:self
          ~live_local scratch traced_store reverse_node_map static_indices
          ~footprint_scoped:(Hashtbl.copy footprint_scoped)
          ~footprint_retracted:(Hash_set.create (module Tnode))
          (unflat_lines stmts)
      in
      let plc = scratch.placements in
      match Map.find scratch.computations self with
      | Some computations when not (Tn.Placements.known_non_virtual plc self) ->
          computations_at_reads ~placements:plc ~static_indices ~raw self computations
      | _ -> (
          match Tn.Placements.get plc self with
          | Some (_, Site code) -> Error (`Store code)
          | Some (_, prov) -> Error (`Store (Tn.provenance_to_string prov))
          | None -> Error (`Store "12:no-setter")))

(* gh-ocannl-1011: what ONE read of [self] executes, as code — [computations] instantiated by the
   inliner itself ({!Ll_replay.For_low_level.instantiate_computations}, the core of
   [inline_computation]) at a synthetic read site, wrapped as the scope a reader's statement would
   carry, and put through {!post_virtualization_pipeline}. The read site is the most general
   in-bounds reader: per axis, a fresh symbol ranging over the axis (so the interval folds any
   reader spanning the axis gets are taken, and none a narrower reader would add), except where
   every value-carrying computation writes the same position free of non-static symbols (a fixed
   slice, a static index), which is the only position a reader can be served at. Side-effect free:
   everything is decided on [placements] in which [self] is virtual — the reading being priced — and
   the symbols and scope ids are {!pricing_symbol}'s and {!pricing_scope}'s. [Error] carries the
   rejection code where the inliner or the pipeline refuses the read. *)
let instantiate_at_synthetic_read ~(placements : Tn.Placements.open_) ~static_indices (self : Tn.t)
    (computations : (Indexing.Index_vec.t option * t) list) : (t, string) Result.t =
  let statics = Indexing.statics_set static_indices in
  let nonstatic = Indexing.mentions_nonstatic ~statics in
  let ats = List.filter_map computations ~f:fst in
  let rank = List.fold ats ~init:0 ~f:(fun m at -> max m (Indexing.Index_vec.length at)) in
  let dims = Lazy.force self.Tn.dims in
  let reader = ref [] in
  let call_args =
    Indexing.Index_vec.init rank ~f:(fun a ->
        match
          List.filter_map ats ~f:(fun at ->
              if a < Indexing.Index_vec.length at then Some (Indexing.Index_vec.get at a) else None)
        with
        | p :: rest when (not (nonstatic p)) && List.for_all rest ~f:(Indexing.equal_axis_index p)
          ->
            p
        | _ ->
            let s = pricing_symbol () in
            let static_range =
              Option.some_if
                (a < Indexing.Dims.length dims && Indexing.Dims.get dims a > 0)
                (Indexing.Dims.get dims a)
            in
            reader := Indexing.make_static_symbol ?static_range s :: !reader;
            Indexing.Iterator s)
  in
  let id = pricing_scope self in
  let sink = pricing_scope self in
  try
    let plc =
      Tn.Placements.(update (withdraw placements self) self Virtual (Site "1011:synthetic-read"))
    in
    Result.map
      (* Its call indices are bare iterators, fixed positions or [Sub_axis] runs every component
         shares. A component whose layout differs is normalized to a common frame (gh-ocannl-1898),
         which can compose those iterators into a multi-term index; with no call-site range a
         multi-term structural match declines into unit solving, the sound direction
         (gh-ocannl-1896). A range guard from an unknown range is no false price: the pipeline below
         folds it against the reader's static ranges where the write sweeps the coordinate
         (gh-ocannl-1953). *)
      (instantiate_computations ~fresh_symbol:pricing_symbol ~placements:plc
         ~call_range:(fun _ -> None)
           (* [self] is virtual in [plc] only as the reading priced, so it is not taken for a
              coverage-exempt node: pricing prices the inlining, and legality stays with the walk
              (gh-ocannl-1897). *)
         ~coverage_exempt:false ~id self computations static_indices call_args)
      ~f:(fun { body; counter; active = _ } ->
        (* The commitment [inline_computation] makes for the body it keeps, so the pipeline below
           sees the placements the emitted code's does. *)
        let llc, _, _ =
          post_virtualization_pipeline
            (pin_lane_extract_counter counter plc)
            (Map.empty (module Tnode))
            ~input_scopes:(Set.empty (module Scope_id))
            ~static_indices:(static_indices @ List.rev !reader)
            (Set_local
               (sink, Local_scope { id; body; orig_indices = call_args; mint = Inlined_computation }))
        in
        llc)
  with Utils.User_error m | Invalid_argument m | Failure m -> Error m

(* gh-ocannl-637, gh-ocannl-1011: the modeled op count of one read of a flip candidate — the cost
   model's account ([Cost_model.modeled_recompute_flops]) of the node's computations instantiated at
   a synthetic read, in the world [specialize_proc] hands it per node (the stored computations under
   the placements the walk left, or {!walked_computations} for a node the walk never stored), [None]
   where the count is not exact. [Cost_model] sits above this module, so it registers the pricer at
   initialization; until then (or in a program linking no cost model) the traced proxy prices every
   candidate. *)
let recompute_pricer : recompute_pricer_fn ref = ref (fun ~static_indices:_ _world _tn -> None)

(* gh-ocannl-1113: memoize only the scalar price, after this specialization has validated its
   private world. Never retain a world's mutable placements. Analysis ownership separates raw
   routines; snapshot the mutable static domains too. The canonical templates already contain their
   inlined producers, so only the nodes they reference can affect synthetic instantiation. Include
   those nodes' effective placements and bounds/host facts the shared pipeline consults. Opaque
   templates remain uncached, just as opaque raw analyses do. *)
let recompute_price_key ~static_indices self world =
  let buf = Buffer.create 1024 in
  let add = Buffer.add_string buf in
  add (Sexp.to_string ([%sexp_of: Indexing.static_symbol list] static_indices));
  add (Int.to_string self.Tn.uid);
  add ";";
  match world with
  | Error code ->
      add (Sexp.to_string ([%sexp_of: string] code));
      Some (Buffer.contents buf)
  | Ok (placements, computations) ->
      let cacheable = ref true in
      let emit_tn tn =
        add
          (Sexp.to_string
             ([%sexp_of:
                int
                * (Tn.memory_mode * Tn.provenance) option
                * Interval.t option
                * bool
                * bool
                * bool]
                ( tn.Tn.uid,
                  Tn.Placements.get placements tn,
                  Tn.bounds_candidate tn,
                  Tn.Placements.is_observed_open placements tn,
                  Tn.known_host_constant tn,
                  Host_inits.mem tn )))
      in
      emit_tn self;
      List.iter computations ~f:(fun (at, code) ->
          add (Sexp.to_string ([%sexp_of: Indexing.Index_vec.t option] at));
          Canonical_render.emit ~buf
            {
              emit_tn;
              emit_free_sym = (fun s -> add (Indexing.symbol_ident s));
              on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then cacheable := false);
              mark_incomplete = (fun () -> cacheable := false);
              mma = Canonical_render.Opaque_mma;
              initial_tokens = [];
            }
            code);
      Option.some_if !cacheable (Buffer.contents buf)

let memoized_recompute_price (price_memo : price_memo) ~pricer ~static_indices ~world tn =
  if not (Option.exists price_memo.pm_pricer ~f:(phys_equal pricer)) then (
    price_memo.pm_entries <- [];
    price_memo.pm_pricer <- Some pricer);
  let resolved = Result.map_error (world tn) ~f:(function `Store code | `Read code -> code) in
  let compute () = pricer ~static_indices (fun _ -> resolved) tn in
  match recompute_price_key ~static_indices tn resolved with
  | None -> compute ()
  | Some key -> (
      match List.Assoc.find price_memo.pm_entries key ~equal:String.equal with
      | Some price ->
          price_memo.pm_entries <-
            (key, price) :: List.Assoc.remove price_memo.pm_entries key ~equal:String.equal;
          price
      | None ->
          let price = compute () in
          price_memo.pm_entries <- List.take ((key, price) :: price_memo.pm_entries) 128;
          price)

(* The searchable decision dimensions (gh-555), read off the now-committed placements of
   {!specialize_proc}: cleanup has committed the surviving virtual candidates, and the compile's
   {!seal} has not yet composed the cap provenances with its own. *)
let compute_flip_candidates ~read_multiplicity ~(input_ctx : optimize_ctx)
    ~(an_facts : analysis_facts) ~(price_memo : price_memo) ~traced_store ~walked_placements
    ~footprint_scoped ~footprint_retracted ~live_local ~program_position : flip_candidate list =
  let static_indices = an_facts.an_static_indices in
  let plc = input_ctx.placements in
  (* gh-ocannl-1777: equal-cost candidates are ordered by where the raw lowered code first touches
     them ([program_position]), never by node id. *)
  (* The world a read of a candidate is instantiated in, resolved once per node: both the pricer
     and the refusal below read it (gh-ocannl-1093). *)
  let worlds = Hashtbl.create (module Tnode) in
  let world tn =
    Hashtbl.find_or_add worlds tn ~default:(fun () ->
        match Map.find input_ctx.computations tn with
        | Some computations
          when observable_replay_reads_local ~static_indices
                 ~decide_where:(where_condition_decided static_indices)
                 walked_placements input_ctx.computations tn computations ->
            Error (`Store (Tn.provenance_to_string Tn.Observed_reader_reads_local))
        | Some computations ->
            computations_at_reads ~placements:walked_placements ~static_indices ~raw:an_facts.an_llc
              tn computations
        | None ->
            (* The raw code is walked again, so against the raw analysis' store: the reconciled one
               has lost the reads the final code dropped. *)
            walked_computations ~ctx:input_ctx ~placements:walked_placements
              ~traced_store:an_facts.an_traced_store ~reverse_node_map:an_facts.an_reverse_node_map
              ~footprint_scoped ~static_indices ~live_local ~raw:an_facts.an_llc tn)
  in
  let price =
    memoized_recompute_price price_memo ~pricer:!recompute_pricer ~static_indices ~world
  in
  (* gh-ocannl-1093: the refusal the world already shows for a recompute reading — the walk's own
     verdict refuses both (the node is captured the same way whichever reading serves its reads), an
     unservable read site only the inlined one, which a footprint-scoped reading serves from scratch
     instead. A [`Materialize] flip is never refused: it recomputes nothing. *)
  let refusal tn (flip : Tn.Search_request.t) =
    match (flip, world tn) with
    | Materialize, _ | _, Ok _ -> None
    | (Inline | Footprint), Error (`Store code) | Inline, Error (`Read code) -> Some code
    | Footprint, Error (`Read _) -> None
  in
  Map.fold traced_store ~init:[] ~f:(fun ~key:tn ~data:traced acc ->
      let one_hot = traced.prefers_virtual_one_hot && not traced.has_non_one_hot_setter in
      (* gh-ocannl-616: a node an earlier routine left virtual and this specialization
         footprint-scoped has no assignment here, yet its footprint reading is a decision the search
         may undo ([Context.decide_inline] restores ordinary inlining); its [`Materialize] direction
         is not open (no routine writes the buffer). *)
      let footprinted = Hashtbl.mem footprint_scoped tn in
      if
        ((not traced.has_assignment) && not footprinted)
        || one_hot || traced.is_scalar_constexpr || not traced.read_by_other
      then acc
      else
        (* gh-ocannl-616: the footprint form's standing for the node — chosen by this specialization
           ([footprinted]) or open to it ([cells]: every read footprintable and the scratch strictly
           smaller than the node, the payload the scratch cell count; a footprint as large as the
           node is a materialization under another name, and offering it would only crowd the
           surface's top-N budgets). A node whose footprint reading was retracted at a read site is
           not offered the flip again. The payload is the footprint reading's per-cell instantiation
           count, the basis the inlined reading's multiplicity is on. *)
        let per_cell =
          if
            (virtualize_settings ()).footprint_materialization
            && not (Hash_set.mem footprint_retracted tn)
          then
            match (Lazy.force an_facts.an_footprint) tn with
            | Footprint_cells { cells; per_cell; _ } when cells < Tn.num_elems tn -> Some per_cell
            | Footprint_cells _ | Not_footprintable _ -> None
          else None
        in
        let flips =
          (* Only policy decisions are flippable. A node whose virtuality is declared intent (e.g.
             Mixed_prec.Twin_virtual) would make [Context.decide_materialized] a no-op and waste a
             search slot, hence the guard below; no declared intent carries a cap provenance, so the
             [`Inline] side needs none. The default reading is decided HERE, where the placement and
             the footprint decision are both in hand (gh-ocannl-1017). *)
          match Tn.Placements.get plc tn with
          | Some (Virtual, _)
            when not
                   (Tn.known_virtual tn || Tn.known_constant tn
                   || Tn.Placements.is_require_virtual plc tn) ->
              (* A footprint-scoped node is virtual in the lineage; both of its neighbours in the
                 lattice are open. *)
              if footprinted then
                Some (Tn.Search_request.Footprint, Tn.Search_request.[ Materialize; Inline ])
              else Some (Tn.Search_request.Inline, Tn.Search_request.[ Materialize ])
          | Some (Never_virtual, p) when is_cap_provenance p ->
              Some
                ( Tn.Search_request.Materialize,
                  if Option.is_some per_cell then Tn.Search_request.[ Inline; Footprint ]
                  else Tn.Search_request.[ Inline ] )
          | _ -> None
        in
        match flips with
        | None -> acc
        | Some (fc_default, flips) -> (
            (* A node no routine of this specialization writes (the inherited footprint-scoped one)
               has no [Materialize] direction: nothing would write the buffer. Its default stays
               [Footprint] all the same — the reading is a field, not an inference from which
               alternatives survive this filter (gh-ocannl-1017). *)
            let flips =
              if traced.has_assignment then flips
              else List.filter flips ~f:(Tn.Search_request.equal Tn.Search_request.Inline)
            in
            let mult =
              max 1 (Option.value ((Lazy.force read_multiplicity) tn) ~default:Int.max_value)
            in
            (* One recompute per node, whichever alternatives it prices. *)
            let modeled = lazy (price tn) in
            let alternative (fa_flip : Tn.Search_request.t) =
              (* The instantiations the flip's recompute reading performs, per read cell: the read
                 multiplicity for an inlined reading, the sites' fiber cardinalities for a
                 footprint-scoped one (gh-ocannl-616: one instantiation per scratch cell, so per
                 distinct read cell the fiber of the site's map — 1 for an injective site — and only
                 the instantiating side knows that count). *)
              let instantiations =
                match fa_flip with
                | Footprint -> Option.value per_cell ~default:mult
                | Materialize when footprinted -> Option.value per_cell ~default:mult
                | Materialize | Inline -> mult
              in
              (* gh-ocannl-637: the modeled op count of one recompute, times the instantiations; the
                 traced proxy (reduction extent × instantiations × transitive fan-in) where the
                 model's count is not exact. *)
              let modeled = Lazy.force modeled in
              let fa_recompute_cost =
                (* A saturated visit count must not turn an expensive flip into a cheap one. *)
                let factors =
                  match modeled with
                  | Some flops -> [ flops; instantiations ]
                  | None -> [ traced.inline_reduction_extent; instantiations; traced.inline_fanin ]
                in
                Option.value (Indexing.Checked.Int.product ~lo:0 factors) ~default:Int.max_value
              in
              {
                fa_flip;
                fa_recompute_cost;
                fa_modeled = Option.is_some modeled;
                fa_refused = refusal tn fa_flip;
              }
            in
            match
              List.map flips ~f:alternative
              |> List.stable_sort ~compare:(fun a b ->
                  Int.compare b.fa_recompute_cost a.fa_recompute_cost)
            with
            | [] -> acc
            | fc_alternatives -> { fc_tn = tn; fc_default; fc_alternatives } :: acc))
  |> List.sort ~compare:(fun a b ->
      (* Most expensive first by the node's most expensive alternative; equal costs in program
         order. *)
      let top fc = (List.hd_exn fc.fc_alternatives).fa_recompute_cost in
      match Int.compare (top b) (top a) with
      | 0 -> compare_program_order (Lazy.force program_position) a.fc_tn b.fc_tn
      | c -> c)

(* Re-box the root constructor of [an_facts.an_llc] once per specialization so that [phys_equal
   seg.source into.source] identifies segments projected from the SAME specialization (through
   [Schedule.segment_optimized], etc.) and stays [false] across two distinct [specialize_proc]
   invocations even when both hit [analysis_cache] (where [an_facts.an_llc] is shared while each
   specialization allocates its own reconciled [traced_array] records). *)
let fresh_source_root = function
  | (Noop | Workgroup_barrier) as c -> c
  | Comment s -> Comment s
  | Staged_compilation f -> Staged_compilation f
  | Seq (a, b) -> Seq (a, b)
  | For_loop { index; from_; to_; body; axis } -> For_loop { index; from_; to_; body; axis }
  | Scan_loop { index; from_; to_; direction; carried; body } ->
      Scan_loop { index; from_; to_; direction; carried; body }
  | Zero_out tn -> Zero_out tn
  | Set { tn; idcs; llsc; debug } -> Set { tn; idcs; llsc; debug }
  | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } ->
      Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug }
  | Set_from_vec { tn; idcs; length; vec_unop; arg; debug } ->
      Set_from_vec { tn; idcs; length; vec_unop; arg; debug }
  | Set_local (id, sc) -> Set_local (id, sc)
  | Declare_local { id; needs_init } -> Declare_local { id; needs_init }
  | If { cond; body } -> If { cond; body }
  | Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback } ->
      Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback }

let%diagn2_sexp specialize_proc ?(blends_value_selects = false) ?(accum_prec = Fn.id)
    (input_ctx : optimize_ctx) ({ an_facts; an_price_memo } : analysis) : optimized =
  let static_indices = an_facts.an_static_indices in
  let llc = an_facts.an_llc in
  let traced_store = an_facts.an_traced_store in
  (* gh-ocannl-616: the footprint decisions of THIS specialization. Per routine rather than per
     lineage — a consumer routine can footprint-scope the reads of a node an earlier routine
     committed [Virtual] — so they live beside the placements table rather than in it; the payload
     is the cap a read the virtualizer cannot serve retracts to ([None]: fall back to inlining), and
     [footprint_retracted] records the nodes that happened to, so the decision surface does not
     offer the flip again. *)
  let footprint_scoped = Hashtbl.create (module Tnode) in
  let footprint_retracted = Hash_set.create (module Tnode) in
  (* gh-ocannl-1735: the scalar constexprs [decide_placements] preferred virtual, committed below
     once [virtual_llc] has asked every store and read site. *)
  let tentative_constexpr = Hash_set.create (module Tnode) in
  (* gh-ocannl-1620: the live reads of routine-local scratch, and whether this routine covers
     them. *)
  let local_read_covered tn =
    match (Lazy.force an_facts.an_live_coverage) tn with
    | `Covered -> true
    | `Covered_rmw_exempt _ | `Unknown _ -> false
  in
  let live_local tn =
    if not ((Lazy.force an_facts.an_live_reads) tn) then `Unread
    else if local_read_covered tn then `Covered
    else `Uncovered
  in
  (* gh-ocannl-1777, gh-ocannl-1877: where the raw lowered code first touches each node -- the order
     of the fan-in pass's traversal, and of equal-cost flip candidates below. *)
  let program_position = lazy (first_access_positions an_facts.an_llc) in
  (* Both the cap and flip pricing use the same pre-decision roots, even if the first demand for the
     query comes after cleanup. *)
  let read_multiplicity = lazy ((Lazy.force an_facts.an_visit_counts) input_ctx) in
  let traced_store, input_ctx =
    decide_placements ~blends_value_selects input_ctx traced_store
      ~reads_covered:an_facts.an_reads_covered ~read_multiplicity
      ~affine_replay_cap:an_facts.an_affine_replay_cap ~footprint:an_facts.an_footprint
      ~footprint_scoped ~tentative_constexpr ~live_local ~program_position
  in
  [%log "optimizing"];
  (* gh-ocannl-681: taken BEFORE virtualization, so cleanup can tell the scopes this pass was handed
     from the ones it mints and only retracts its own. *)
  let input_scopes = input_scope_ids llc in

  let virtual_llc_result, spliced_reads, retractable_observable_scopes, traced_store, optim_ctx =
    virtual_llc ~live_local input_ctx traced_store an_facts.an_reverse_node_map static_indices
      ~footprint_scoped ~footprint_retracted llc
  in
  (* gh-ocannl-1735: the deferred [40:scalar-constexpr] commitment. A preferred constant scalar that
     no site refused -- a refusal committed it [Never_virtual] in the walk, and the coverage rule
     may have placed it [On_device] -- is committed now, ahead of everything that reads the walk's
     placements: the snapshot below, the decision-coverage check and cleanup, which drops its
     setters. They see exactly what the commitment in [decide_placements] used to give them. *)
  let optim_ctx =
    Hash_set.fold tentative_constexpr ~init:optim_ctx ~f:(fun optim_ctx tn ->
        if Option.is_none (Tn.Placements.get optim_ctx.placements tn) then
          place optim_ctx tn Virtual (Site "40:scalar-constexpr")
        else optim_ctx)
  in
  (* gh-ocannl-1011: the placements as the walk left them, before cleanup commits its own reading of
     the surviving candidates — the state a read is instantiated against, in the routine and in the
     flip-candidate pricer's synthetic read alike. *)
  let walked_placements = optim_ctx.placements in
  validate_virtualization_decision_coverage ~retractable_observable_scopes optim_ctx.placements
    virtual_llc_result;
  let llc, traced_store, placements =
    post_virtualization_pipeline ~retractable_observable_scopes optim_ctx.placements traced_store
      ~input_scopes ~static_indices virtual_llc_result
  in
  let optim_ctx = { optim_ctx with placements } in
  let llc, traced_store =
    widen_narrow_scatters ~accum_prec ~static_indices optim_ctx.placements traced_store llc
  in
  refuse_uncovered_local_reads optim_ctx.placements ~static_indices llc;
  let uses_merge, spliced_rbw, traced_store =
    reconcile_traced_store optim_ctx.placements traced_store ~spliced_reads ~static_indices
      ~merge_node:an_facts.an_merge_node llc
  in
  (match llc with
  | Noop -> [%log "routine optimized to an empty schedule: every target virtualized (gh-611)"]
  | _ -> ());
  let flip_candidates =
    compute_flip_candidates ~read_multiplicity ~input_ctx:optim_ctx ~an_facts
      ~price_memo:an_price_memo ~traced_store ~walked_placements ~footprint_scoped
      ~footprint_retracted ~live_local ~program_position
  in
  let optimize_ctx = optim_ctx in
  {
    traced_store;
    optimize_ctx;
    llc;
    (* A raw-declared merge node whose read was deferred away is dropped: keeping it would make
       linking demand a transfer the final schedule never consumes. *)
    merge_node = (if uses_merge then an_facts.an_merge_node else None);
    workgroup_shared = Set.empty (module Tnode);
    simdgroup_fragments = Set.empty (module Tnode);
    masked_fragments = Set.empty (module Tnode);
    swizzled = Map.empty (module Tnode);
    pipelined = Map.empty (module Tnode);
    privatized_tiles = [];
    zero_fringe = Set.empty (module Tnode);
    flip_candidates;
    spliced_rbw;
    source = fresh_source_root an_facts.an_llc;
  }

(* gh-560: the identity of a routine's analysis inputs — a canonical rendering of the raw lowered
   code plus everything else [analyze_proc] (and the lazy queries it closes over) consults,
   digested. The code walk is [Canonical_render.emit]; what follows is its identity policy plus the
   analysis-specific preamble. Opposite identity choices to [Schedule_cache.canonicalize]'s: tensor
   nodes and static symbols enter by IDENTITY ([Tn.uid]; the symbol's unique ident, with the mutable
   range facts that feed coverage universalization) because a cache hit reuses the stored analysis'
   code verbatim — a same-shape routine over different nodes or differently-bound statics must not
   share an entry — while loop binders and local-scope ids (minted fresh on every lowering) are
   alpha-renamed by first occurrence so sibling lowerings of one routine agree. Comment text is
   skipped: identical code under different names shares one analysis. Store [debug] annotations
   enter a companion section because [an.an_llc] preserves them verbatim for routine-log rendering:
   programs with identical annotations (such as blank stores or [reset_padding_regions]) still share
   an entry, while programs differing in store annotations do not alias. [None] = not cacheable: an
   opaque statement ([Staged_compilation]) or a duplicated binder would make the rendering
   unfaithful. *)
let analysis_digest (static_indices : Indexing.static_symbol list) (llc : t) : string option =
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let cacheable = ref true in
  (* The read-modify-write exemption setting changes which reads the coverage and multiplicity
     queries count, so it is part of the analysis identity. *)
  if (virtualize_settings ()).inline_complex_computations then add "icc;";
  List.iter static_indices ~f:(fun ss ->
      add
        (Printf.sprintf "%s=[%s%s];"
           (Indexing.symbol_ident ss.Indexing.static_symbol)
           (Option.value_map ss.static_range ~default:"" ~f:Int.to_string)
           (if ss.used_as_extent then ";ext" else "")));
  Canonical_render.emit ~buf
    {
      (* Tensor nodes enter by identity: the stored analysis' code is reused verbatim. *)
      emit_tn = (fun tn -> add ("t" ^ Int.to_string tn.Tn.uid));
      (* Statics and any other free symbols render by their raw ident — see the preamble above. *)
      emit_free_sym = (fun s -> add (Indexing.symbol_ident s));
      on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then cacheable := false);
      mark_incomplete = (fun () -> cacheable := false);
      (* Schedule transforms construct [Tile_mma] after the optimization pipeline ran; it never
         reaches analysis. Defensive. *)
      mma = Canonical_render.Opaque_mma;
      initial_tokens = [];
    }
    llc;
  let rec emit_store_debug () (c : t) =
    (match c with
    | Set { debug; _ } | Set_dynamic { debug; _ } | Set_from_vec { debug; _ } ->
        add (Printf.sprintf "dbg%d:%s;" (String.length debug) debug)
    | Noop | Comment _ | Staged_compilation _ | Zero_out _ | Declare_local _ | Workgroup_barrier
    | Seq _ | For_loop _ | Scan_loop _ | If _ | Set_local _ | Tile_mma _ ->
        ());
    fold_stmt_children ~stmt:emit_store_debug ~scalar:emit_scalar_debug ~init:() c
  and emit_scalar_debug () (sc : scalar_t) =
    fold_scalar_children ~stmt:emit_store_debug ~scalar:emit_scalar_debug ~init:() sc
  in
  add "|dbg:";
  emit_store_debug () llc;
  if not !cacheable then None
  else Some (Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf)))

let alpha_digest ?(syms = []) ?(tn_token = fun tn -> "t" ^ Int.to_string tn.Tn.uid) (llc : t) :
    string =
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let free = Hashtbl.create (module Indexing.Symbol) in
  let free_token s =
    match Hashtbl.find free s with
    | Some tok -> tok
    | None ->
        let tok = "f" ^ Int.to_string (Hashtbl.length free) in
        Hashtbl.set free ~key:s ~data:tok;
        tok
  in
  List.iter syms ~f:(fun s -> ignore (free_token s : string));
  Canonical_render.emit ~buf
    {
      emit_tn = (fun tn -> add (tn_token tn));
      emit_free_sym = (fun s -> add (free_token s));
      on_bind_loop = (fun _ ~id:_ ~shadowed -> if shadowed then add "!shadowed");
      mark_incomplete = (fun () -> add "!incomplete");
      mma = Canonical_render.Structural_mma;
      initial_tokens = [];
    }
    llc;
  Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf))

(* gh-560: sibling candidate compiles of one routine (the placement A/B arms, flip refinements and
   schedule candidates of [Train.tune_placements] / [Autotune.tune] each re-lower the routine from
   the same assignments) share one [analyze_proc] result and replay only [specialize_proc]. Safe by
   the gh-555 hermeticity contract: the analysis facts are immutable and persistent,
   [specialize_proc] starts directly from [an_facts.an_traced_store] in O(1) without copying, and
   the bounded scalar-price memo is the only shared specialization state. Bounded, process-global,
   move-to-front on hit; entries keyed by stale [Tn.uid]s can never alias fresh nodes (uids are
   never reused), they just age out. *)
let analysis_cache_capacity = 8
let analysis_cache : (string * analysis) list ref = ref []
let analysis_cache_hits = ref 0
let analysis_cache_misses = ref 0
let analysis_cache_stats () = (!analysis_cache_hits, !analysis_cache_misses)
let clear_analysis_cache () = analysis_cache := []

(* Entries retain their routines' code, hence their tensor nodes: drop them before an accessibility
   snapshot — the diagnostic reports user-code liveness, not cache retention. *)
let () = Tn.register_before_accessibility_snapshot clear_analysis_cache

let cached_analyze_proc (static_indices : Indexing.static_symbol list) (llc : t) : analysis =
  match analysis_digest static_indices llc with
  | None -> analyze_proc static_indices llc
  | Some key -> (
      match List.Assoc.find !analysis_cache key ~equal:String.equal with
      | Some an ->
          Int.incr analysis_cache_hits;
          analysis_cache := (key, an) :: List.Assoc.remove !analysis_cache key ~equal:String.equal;
          (* Re-run the (cheap) written-bounds pinning: it is idempotent on this routine's nodes,
             but its raising guard — a writer compiled after a reader settled the written node's
             bounds — must fire regardless of the cache (see [pin_device_written_bounds]). *)
          pin_device_written_bounds an.an_facts.an_llc;
          an
      | None ->
          Int.incr analysis_cache_misses;
          let an = analyze_proc static_indices llc in
          analysis_cache := List.take ((key, an) :: !analysis_cache) analysis_cache_capacity;
          an)

let optimize_proc ~blends_value_selects ~accum_prec (input_ctx : optimize_ctx) static_indices llc =
  (* gh-ocannl-584: the pipeline's entry gate for scope purity, ahead of the analysis cache so a
     digest hit cannot skip it. Codegen's gate alone would not do: [hoist_cross_statement_cse] lifts
     a body shared by sibling statements to a top-level [Declare_local] + body, which moves an
     impure body's write out of any [Local_scope] -- past the later check, and executing once
     instead of once per user statement. Catch it while it is still visibly a body. *)
  validate_scope_bodies llc;
  (* gh-ocannl-2258: a read that can leave its node sits under an index guard of its own, same
     two-gate discipline (codegen holds the exit gate). *)
  validate_guarded_reads ~site:"Low_level.optimize_proc" ~inline_single_assignments:true
    ~static_indices llc;
  (* gh-ocannl-696: the scan contract, same two-gate discipline (codegen holds the exit gate). *)
  validate_scan_loops ~is_virtual:(Tn.Placements.known_virtual input_ctx.placements) llc;
  (* gh-ocannl-1402: one binder per loop symbol, no free symbol -- a lowering generator's defect,
     refused where it is still the generator's shape rather than misread downstream. *)
  validate_loop_binders static_indices llc;
  (* gh-ocannl-1485: no access of a bufferless slice-alias view, whoever built the code -- the
     assignments lowering, the rewrite tier, or a hand-built routine. *)
  validate_no_slice_aliases
    ~alias_of:(Tn.Placements.alias_of_open input_ctx.placements)
    ~site:"Low_level.optimize_proc" llc;
  (* gh-ocannl-1709: an operand annotation a homogeneous operator would ignore is a request, not a
     description, refused while it is still the builder's shape. *)
  validate_operand_precisions ~site:"Low_level.optimize_proc" llc;
  let llc = round_selected_reads llc in
  let llc = canonicalize_sub_accumulations llc in
  specialize_proc ~blends_value_selects ~accum_prec input_ctx
    (cached_analyze_proc static_indices llc)

include Ll_print

let%diagn2_sexp optimize ?(blends_value_selects = false) ?(accum_prec = Fn.id)
    (input_ctx : optimize_ctx) ~unoptim_ll_source ~ll_source ~(name : string)
    (static_indices : Indexing.static_symbol list) (llc : t) : optimized =
  Ll_print.For_optimize.dump unoptim_ll_source ~name ~static_indices llc;
  let result = optimize_proc ~blends_value_selects ~accum_prec input_ctx static_indices llc in
  Ll_print.For_optimize.dump ll_source ~name ~static_indices result.llc;
  result

(* The accumulator transfers [Schedule.contract_tensorized_accumulator] synthesizes around a
   persistent fragment's reduction: lane { if lane==0 { fragment <- target } } (the init) and lane {
   if lane==0 { target <- fragment } } (the store). Shared by the renderer's fragment-scope
   recognition ([C_syntax]) and the cost model's operand-load count, so both read the region the
   same way. *)
let is_lane0_guard lane = function
  | Binop (Ops.Cmpeq, (Embed_index (Indexing.Iterator guard_lane), _), (Constant zero, _))
  | Binop (Ops.Cmpeq, (Constant zero, _), (Embed_index (Indexing.Iterator guard_lane), _)) ->
      Indexing.equal_symbol lane guard_lane && Float.equal zero 0.
  | _ -> false

let fragment_transfer ~into_fragment = function
  | For_loop
      { index = lane; from_ = 0; to_; axis = Workgroup; body = If { cond = cond, _; body }; _ }
    when is_lane0_guard lane cond ->
      let rec descend syms = function
        | For_loop { index; axis = Serial; body; _ } -> descend (index :: syms) body
        | Set { tn = fragment; llsc = Get (target, target_idcs); _ } when into_fragment ->
            Some (lane, to_ + 1, fragment, target, target_idcs, syms)
        | Set { tn = target; llsc = Get (fragment, _); idcs = target_idcs; _ }
          when not into_fragment ->
            Some (lane, to_ + 1, fragment, target, target_idcs, syms)
        | _ -> None
      in
      descend [] body
  | _ -> None

let lane_selected_writes ?(shared = Set.empty (module Tn)) (llc : t) : Tn.t list =
  let acc = ref [] in
  let add tn = if not (List.mem !acc tn ~equal:Tn.equal) then acc := tn :: !acc in
  (* A cooperative copy can exchange cells with a differently partitioned companion too
     (gh-ocannl-1598). The fused tail shares its leaf. CSE may insert local bindings before or
     between the two writes. *)
  let handoff c =
    if Set.is_empty shared then false
    else
      let stmts =
        List.filter (nonempty_stmts c) ~f:(function
          | Declare_local _ | Set_local _ -> false
          | _ -> true)
      in
      match stmts with
      | [ Set { llsc = Get (src, _); _ } ] | [ Set { llsc = Get (src, _); _ }; Set _ ] ->
          Set.mem shared src
      | _ -> false
  in
  let rec walk ~lanes ~selected (c : t) =
    match c with
    | For_loop { index; axis = Workgroup; body; _ } ->
        walk ~lanes:(index :: lanes) ~selected:(selected || handoff body) body
    | If { cond = cond, _; body } ->
        walk ~lanes
          ~selected:
            (selected
            || List.exists lanes ~f:(fun l -> is_lane0_guard l cond)
            || ((not (List.is_empty lanes)) && handoff body))
          body
    | Tile_mma { d = tn, _; _ } -> if selected then add tn
    | _ ->
        if selected then Option.iter (direct_write c) ~f:add;
        fold_stmt_children
          ~stmt:(fun () s -> walk ~lanes ~selected s)
          ~scalar:(fun () _ -> ())
          ~init:() c
  in
  walk ~lanes:[] ~selected:false llc;
  List.rev !acc

(* The target's leading-dimension stride: the stride of the axis carrying the transfer nest's
   outermost (row) copy symbol — the minor dim in the plain case, larger when interior batch axes
   sit between the tile roles (gh-ocannl-528). *)
let fragment_target_ld ~(row_sym : Indexing.symbol option) ((tn : Tnode.t), idcs) =
  let dims = Lazy.force tn.Tnode.dims in
  let rank = Indexing.Dims.length dims in
  let default = if rank >= 1 then Indexing.Dims.get dims (rank - 1) else 1 in
  match row_sym with
  | None -> default
  | Some s -> (
      match
        Indexing.Index_vec.findi idcs ~f:(fun _ idx -> Indexing.axis_index_mentions_symbol s idx)
      with
      | Some (p, _) ->
          let ld = ref 1 in
          for x = p + 1 to rank - 1 do
            ld := !ld * Indexing.Dims.get dims x
          done;
          !ld
      | None -> default)

type fragment_region = {
  fr_init : t;
  fr_reduction : t;
  fr_store : t;
  fr_rest : t list;
  fr_fragment : Tnode.t;
  fr_target : Tnode.t;
  fr_target_base : Indexing.Index_vec.t;
  fr_target_ld : int;
  fr_tile : t;
}

(* The whole region: init transfer, reduction, store transfer (any following statements are
   [fr_rest]), the two transfers agreeing on fragment, target, lane, width and indices, and exactly
   one [Tile_mma] accumulating into the fragment inside the reduction. *)
let fragment_region (c : t) =
  let nonempty = nonempty_stmts c in
  let rec collect_fragment_tiles fragment acc = function
    | Tile_mma { d = d, _; _ } as tm when Tnode.equal d fragment -> tm :: acc
    | Seq (a, b) -> collect_fragment_tiles fragment (collect_fragment_tiles fragment acc a) b
    | For_loop { body; _ } | If { body; _ } -> collect_fragment_tiles fragment acc body
    | _ -> acc
  in
  let zero_symbols syms idx =
    let bound s = List.mem syms s ~equal:Indexing.equal_symbol in
    match idx with
    | Indexing.Iterator s when bound s -> Indexing.Fixed_idx 0
    | Indexing.Affine { symbols; offset } ->
        Indexing.affine ~symbols:(List.filter symbols ~f:(fun (_, s) -> not (bound s))) ~offset
    | other -> other
  in
  match nonempty with
  | init :: reduction :: store :: rest -> (
      match
        (fragment_transfer ~into_fragment:true init, fragment_transfer ~into_fragment:false store)
      with
      | ( Some (lane1, width1, fragment, target, init_idcs, init_syms),
          Some (lane2, width2, fragment2, target2, store_idcs, _) )
        when Tnode.equal fragment fragment2
             && same_cell (target, init_idcs) (target2, store_idcs)
             && width1 = width2 && Indexing.equal_symbol lane1 lane2 -> (
          match collect_fragment_tiles fragment [] reduction with
          | [ tile ] ->
              Some
                {
                  fr_init = init;
                  fr_reduction = reduction;
                  fr_store = store;
                  fr_rest = rest;
                  fr_fragment = fragment;
                  fr_target = target;
                  fr_target_base = Indexing.Index_vec.map init_idcs ~f:(zero_symbols init_syms);
                  (* [init_syms] is innermost-first, so its last element is the outermost (row) copy
                     symbol; [init_idcs] still carries it. *)
                  fr_target_ld =
                    fragment_target_ld ~row_sym:(List.last init_syms) (target, init_idcs);
                  fr_tile = tile;
                }
          | _ -> None)
      | _ -> None)
  | _ -> None

let mma_operand_layout (swizzle : swizzle_kind option) ~ld ~idcs ~dims =
  match swizzle with
  | None -> `Plain
  | Some Swizzle_elem -> `Decline "element-granularity swizzle (no intrinsic load form matches it)"
  | Some Swizzle_b128 ->
      if Indexing.Dims.length dims <> 2 then `Decline "b128-swizzled operand of rank <> 2"
      else if ld <> Indexing.Dims.get dims 1 then
        `Decline "b128-swizzled operand whose leading dimension is not its minor dim"
      else if
        not
          (Indexing.Index_vec.for_all idcs ~f:(function Indexing.Fixed_idx 0 -> true | _ -> false))
      then `Decline "b128-swizzled operand not accessed from the tile origin"
      else `Swizzled_b128

(* gh-ocannl-998, gh-ocannl-1457: the accumulation into [d[di]] in the fused form a tile
   multiply-accumulate computes. An [FMA] accumulating into [d[di]] is returned as is and a floating
   plain add of a product as the [FMA]; [None] for an integer accumulation (gh-ocannl-824) or no
   product accumulated into [d[di]]. *)
let fused_accumulation ~(d : Tn.t) ~(di : Indexing.Index_vec.t) (llsc : scalar_t) : scalar_t option
    =
  let is_d_read = is_get_cell ~tn:d ~idcs:di in
  match llsc with
  | Ternop (Ops.FMA, _, _, (acc, _)) when is_d_read acc -> Some llsc
  | _ when not (Ops.is_float (Lazy.force d.Tn.storage_prec)) -> None
  | Binop (Ops.Add, ((acc, _) as acc_arg), (Binop (Ops.Mul, x, y), _)) when is_d_read acc ->
      Some (Ternop (Ops.FMA, x, y, acc_arg))
  | Binop (Ops.Add, (Binop (Ops.Mul, x, y), _), ((acc, _) as acc_arg)) when is_d_read acc ->
      Some (Ternop (Ops.FMA, x, y, acc_arg))
  | _ -> None

let fuse_tile_fallback ~(d : Tn.t) (fallback : t) : t =
  let rec go (c : t) : t =
    match c with
    | Set ({ tn; idcs; llsc; _ } as set) when Tn.equal tn d ->
        Set { set with llsc = Option.value (fused_accumulation ~d ~di:idcs llsc) ~default:llsc }
    | Scan_loop _ | Tile_mma _ -> c
    | _ -> map_stmt_bodies ~stmt:go c
  in
  go fallback
