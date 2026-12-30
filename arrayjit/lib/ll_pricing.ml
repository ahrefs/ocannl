open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_interval.For_low_level
open Ll_simplify
open Ll_queries
open Ll_cse
open Ll_one_hot
open Ll_gates
open Ll_narrow
open Ll_routine
open Ll_replay.For_low_level
open Ll_virtualize.For_low_level
open Ll_placement
open Ll_placement.For_low_level
open Ll_analysis.For_low_level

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
      |> Result.map_error ~f:(fun code -> `Read (Tn.rejection_to_string (At_instantiation code)))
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
  let no_setter = `Store (Tn.rejection_to_string (At_capture No_setter)) in
  match List.filter (flat_lines [ raw ]) ~f:(writes_node self) with
  | [] -> Error no_setter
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
          | Some (_, prov) -> Error (`Store (Tn.provenance_to_string prov))
          | None -> Error no_setter))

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
      (Result.map_error ~f:(fun code -> Tn.rejection_to_string (At_instantiation code))
      @@ instantiate_computations ~fresh_symbol:pricing_symbol ~placements:plc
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

module For_low_level = struct
  let compute_flip_candidates = compute_flip_candidates
end
