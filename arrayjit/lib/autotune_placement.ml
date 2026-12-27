open Base
open Sketch_families
open Autotune_types
open Autotune_spec
module Sched = Ir.Schedule
module LL = Ir.Low_level
module SC = Ir.Schedule_cache

(** {2 The placement decision surface (gh-ocannl-514, the placement-space search)}

    The per-node inline/materialize levels of the joint decision space, prepared for search: the
    deduplicated flip candidates ranked enablement-first (the gh-ocannl-558 lesson — a flip's value
    includes which sketch families become expressible under it, which the recompute-cost bound has
    no term for), and the roofline floor of a partial placement vector (phase 3's
    [Cost_model.completion_floor] on the all-materialized specialization — the bound that
    differentiates placement commitments, where the family levels' floor is schedule-invariant). *)

(* Keep the placement prior's empty presets (gh-ocannl-2411). Adjacent unannotated segments
   coalesce, so this probe can miss matmuls that [sketch_segmentation] exposes after preparation. On
   gpt2_mini_train b8 CUDA, ranking on those extra sites left the depth-two model choice unchanged
   at tf32 and displaced the faster single cast materialization at bf16.

   Share the backend's mapping policy even here. cc also advertises [mma] and must not read
   [gpu_fission_keep_mapping] or [gpu_serial_lanes] (gh-ocannl-1430). A classified fission rejection
   falls back to whole-routine detection because this is only a ranking hint. *)
let mma_eligible_sites ~is_gpu ~(limits : Ir.Backend_intf.hardware_limits) ~static_indices
    (opt : LL.optimized) : matmul_site list =
  match limits.Ir.Backend_intf.mma with
  | None -> []
  | Some mma ->
      let segments =
        match
          Sched.fission_segmented
            ?keep_mapping:(Sched.fission_keep_mapping ~is_gpu ~limits)
            ~preset:(fun _ -> Ok [])
            ~zero_sched:(fun _ -> [])
            ~static_indices opt
        with
        | Ok (_, tuples) ->
            List.filter_map tuples ~f:(fun (kind, pre, _sched, _post) ->
                match kind with `Normal -> Some pre | `Zeros | `Solo -> None)
        | Error _ -> [ opt ]
      in
      List.filter_map segments ~f:(fun seg ->
          Option.map (detect_matmul_canonical seg) ~f:(fun (site, _, _) -> site))
      |> List.filter ~f:(fun site ->
          let a_prec = Lazy.force site.m_a.Ir.Tnode.storage_prec in
          let b_prec = Lazy.force site.m_b.Ir.Tnode.storage_prec in
          let d_prec = Lazy.force site.m_d.Ir.Tnode.storage_prec in
          Option.is_some
            (mma_tile_for_precisions_in_scope mma ~scope:(matmul_mma_scope site ~bk:0) ~a_prec
               ~b_prec ~d_prec))

let placement_enablement ~is_gpu ~limits ~static_indices ~(base : LL.optimized)
    ~(allmat : LL.optimized) =
  let site_tns sites =
    List.fold sites
      ~init:(Set.empty (module Ir.Tnode))
      ~f:(fun acc site -> Set.add (Set.add (Set.add acc site.m_a) site.m_b) site.m_d)
  in
  let base_sites = mma_eligible_sites ~is_gpu ~limits ~static_indices base in
  let allmat_sites = mma_eligible_sites ~is_gpu ~limits ~static_indices allmat in
  (* An all-materialized site whose destination already carries an eligible default-placement site
     is not enablement: the family is expressible either way, and promoting its operands would rank
     ordinary mma-adjacent flips above genuinely family-unlocking ones. *)
  let base_dests =
    List.fold base_sites
      ~init:(Set.empty (module Ir.Tnode))
      ~f:(fun acc site -> Set.add acc site.m_d)
  in
  let enabling_sites =
    List.filter allmat_sites ~f:(fun site -> not (Set.mem base_dests site.m_d))
  in
  (site_tns enabling_sites, site_tns base_sites)

(* gh-ocannl-579: the profitability term. The enablement prior above prices EXPRESSIBILITY — which
   sketch families a placement makes reachable — and nothing else, so it promotes a flip whose
   family this device has already been measured to lose with. The evidence that settles it is in
   hand at the only place the prior is consumed: [Train.tune_placements] searches arm B
   (materialize-all) — the very specialization [placement_enablement] derives [enablement] from —
   before the flip chain walks, and its report says what the tensorized family was worth here
   ([mma_best_ms] against [best_ms], same device, same computation, same session, already paid
   for). *)

(* Most favourable evidence wins: the prior is deleted only by evidence that contradicts it, never
   by the mere absence of a confirmation, and a single arm that measured a competitive family
   outranks another that measured a losing one (the arms search different placements; the promotion
   is a bet on the best placement reachable, not on the average). *)
let combine_family_profit a b =
  match (a, b) with
  | Unmeasured, x | x, Unmeasured -> x
  | Pays x, Pays y | Loses x, Loses y -> if Float.(x <= y) then a else b
  | (Pays _ as p), Loses _ | Loses _, (Pays _ as p) -> p

let flip_profit_margin_expected =
  "a finite ratio of at least 1.0 (how much worse than a search's best the best tensorized \
   candidate may be and still be worth a flip-budget slot)"

let flip_profit_margin_of_string raw =
  let raw = String.strip raw in
  let bad () =
    raise
      (Utils.Invalid_config_value
         { key = "tune_flip_profit_margin"; value = raw; expected = flip_profit_margin_expected })
  in
  (* An option, not a handler: a handler around the parse would also turn an interrupt into this
     refusal (gh-ocannl-2793). *)
  match Stdlib.float_of_string_opt raw with
  | Some m when Float.(is_finite m && m >= 1.) -> m
  | Some _ | None -> bad ()

let flip_profit_margin () =
  match Utils.registered_float ~arg_name:"tune_flip_profit_margin" with
  | m when Float.(is_finite m && m >= 1.) -> m
  | m ->
      raise
        (Utils.Invalid_config_value
           {
             key = "tune_flip_profit_margin";
             value = Float.to_string m;
             expected = flip_profit_margin_expected;
           })

let flip_abandon_ratio ?margin () =
  let margin = match margin with Some m -> m | None -> flip_profit_margin () in
  margin *. margin

(** What one completed search measured about the tensorized family's profitability. A search that
    timed no tensorized candidate measured nothing about it — including one that seeded many and
    timed none, the gh-ocannl-521 state, which is a fact about candidate compilation rather than
    about the family's speed.

    "Was one timed" is [mma_best_ms] being finite, NOT [mma_timed > 0]: those are deliberately
    different populations (see where [mma_best_ms] is set). [mma_timed] counts candidates whose
    LABEL promised a tensorized pipeline, while a beam round appending a [Tensorize] to a saved or
    preset incumbent promises nothing in its label and is exactly as tensorized — and can win. A
    search whose only tensorized measurement came that way has measured the family, and keying this
    guard on the label would keep the prior standing against a family that lost tenfold. *)
let family_profit_of_report ?margin (r : report) =
  let margin = match margin with Some m -> m | None -> flip_profit_margin () in
  if
    r.timings_contended > 0
    || (not (Float.is_finite r.mma_best_ms))
    || (not (Float.is_finite r.best_ms))
    || Float.(r.best_ms <= 0.)
  then Unmeasured
  else
    let ratio = r.mma_best_ms /. r.best_ms in
    if Float.(ratio <= margin) then Pays ratio else Loses ratio

let family_profit_of_reports ?margin reports =
  List.fold reports ~init:Unmeasured ~f:(fun acc r ->
      combine_family_profit acc (family_profit_of_report ?margin r))

let family_profit_summary = function
  | Unmeasured -> "the tensorized family was never timed, so the enablement prior stands"
  | Pays r ->
      Printf.sprintf "the tensorized family measured %.2fx the best time, within the profit margin"
        r
  | Loses r -> Printf.sprintf "the tensorized family measured %.2fx the best time, out of profit" r

(** The ordering a ranking actually uses. [`Profitable] is the prior weighed against the measured
    evidence: with none, or with evidence that the family is competitive, it IS [`Enablement]; with
    measured evidence that the family loses here, both of the prior's classes are void at once — the
    promotion of family-unlocking flips and the demotion of family-breaking ones are the same bet on
    the same family — and the ranking degenerates to [`Cost]. *)
let effective_flip_ordering ~ordering ~profit =
  match (ordering, profit) with
  | `Cost, _ -> `Cost
  | `Enablement, _ -> `Enablement
  | `Profitable, (Unmeasured | Pays _) -> `Enablement
  | `Profitable, Loses _ -> `Cost

let flip_ordering () =
  Utils.registered_keyword ~arg_name:"tune_flip_ordering" ~expected:"profitable, enablement or cost"
    ~parse:(function
    | "profitable" -> Some `Profitable
    | "enablement" -> Some `Enablement
    | "cost" -> Some `Cost
    | _ -> None)

let rank_flip_candidates ~ordering ?(profit = Unmeasured) ~enablement ~disablement candidates =
  let deduped =
    List.fold candidates ~init:[] ~f:(fun acc (fc : LL.flip_candidate) ->
        (* Identity is [Tn.uid] ([Tn.equal]), not the session [id], which can repeat across
           namespaces and reinitializations. A candidate is the whole node (gh-ocannl-1017), so a
           repeated node is a repeated candidate. *)
        if List.exists acc ~f:(fun c -> Ir.Tnode.equal c.LL.fc_tn fc.LL.fc_tn) then acc
        else fc :: acc)
    |> List.rev
    (* gh-ocannl-1093: a flip the pricer's world shows refused replays to the materialized
       placement, so it is no decision to rank; a node left with no other alternative is no
       candidate. The dedup runs first, so a refused repeat cannot resurrect a node's first
       record. *)
    |> List.filter_map ~f:(fun (fc : LL.flip_candidate) ->
        match List.filter fc.LL.fc_alternatives ~f:(fun fa -> Option.is_none fa.LL.fa_refused) with
        | [] -> None
        | fc_alternatives -> Some { fc with LL.fc_alternatives })
  in
  let effective = effective_flip_ordering ~ordering ~profit in
  (* An alternative's class: [`Cost] has one; [`Enablement] has three — family-unlocking
     [`Materialize] flips first (their acceptance changes the feasible set, not just the objective),
     neutral flips in the middle, family-breaking [`Inline] flips last — inlining an operand or
     destination of an eligible site (whether reached by default placements or only by further
     materialization) can only move away from the tensorized family. *)
  let cls tn (fa : LL.flip_alternative) =
    match (effective, fa.LL.fa_flip) with
    | `Cost, _ -> 1
    | `Enablement, Ir.Tnode.Search_request.Materialize when Set.mem enablement tn -> 0
    | `Enablement, (Inline | Footprint) when Set.mem enablement tn || Set.mem disablement tn ->
        (* A footprint-scoped node is virtual in the lineage like an inlined one: neither reading
           materializes the operand a tensorized site would stage. *)
        2
    | `Enablement, (Materialize | Inline | Footprint) -> 1
  in
  (* Class ascending, cost descending within a class. *)
  let by_rank tn_a (a : LL.flip_alternative) tn_b (b : LL.flip_alternative) =
    match Int.compare (cls tn_a a) (cls tn_b b) with
    | 0 -> Int.compare b.LL.fa_recompute_cost a.LL.fa_recompute_cost
    | c -> c
  in
  (* A node's alternatives in rank order, and the node ranked where its best-ranked alternative is:
     the position its first record held when the readings were separate records. *)
  List.map deduped ~f:(fun (fc : LL.flip_candidate) ->
      {
        fc with
        LL.fc_alternatives =
          List.stable_sort fc.LL.fc_alternatives ~compare:(fun a b ->
              by_rank fc.LL.fc_tn a fc.LL.fc_tn b);
      })
  (* Stable: equal ranks keep the input's order -- the surface's program order among ties
     (gh-ocannl-1777), never node id, which unrelated node minting moves. *)
  |> List.stable_sort ~compare:(fun (a : LL.flip_candidate) (b : LL.flip_candidate) ->
      by_rank a.LL.fc_tn
        (List.hd_exn a.LL.fc_alternatives)
        b.LL.fc_tn
        (List.hd_exn b.LL.fc_alternatives))

let offers_materialize (fc : LL.flip_candidate) =
  List.exists fc.LL.fc_alternatives ~f:(fun fa ->
      Ir.Tnode.Search_request.equal fa.LL.fa_flip Materialize)

(* A node that is not materialized by default and offers no [Materialize] alternative — the one an
   earlier routine left virtual and this consumer footprint-scoped (gh-ocannl-616), which no routine
   here writes — is one no materialize-all specialization reaches: that specialization keeps its
   prologue and the scratch's traffic, which its inline completion would not have. The floor is then
   not a lower bound over that node's completions, and no floor is better than a wrong one. Read off
   the candidate's default (gh-ocannl-1017), never off which alternatives exist: [Inline] alone is
   also what a cap-materialized node with no smaller footprint offers. *)
let placement_floor_withheld candidates =
  List.exists candidates ~f:(fun (fc : LL.flip_candidate) ->
      (not (Ir.Tnode.Search_request.equal fc.LL.fc_default Materialize))
      && not (offers_materialize fc))

(* gh-ocannl-1274: the flip chain's structural-twin identity of one alternative. The neighbourhood
   is every top-level statement of the raw program ([base.source], where a node the default policy
   inlines is still present) that sets or reads the flipped node: its producers and its consumers,
   backward ones included. Rendered by the schedule cache's canonical walk, so node, loop-binder and
   scope names are normalized by first occurrence and each node carries its dims, precision and
   constancy.

   What the identity claims is bounded, and stated here as a list rather than as "everything the
   flip's outcome depends on", which no local reading can be: per rendered node, the placement the
   lineage brought ([SC.lineage_tag]), the placement this specialization decided, the reading the
   chain has committed, the caller's [node_tag] (the flip chain's timing lineage; [None] refuses),
   observability (an
   observable buffer is never aliased), the surface's enablement classes, and the compile-time
   bounds candidate (the simplifier folds guards on it); then the flipped node's mark, its default
   and target readings, its recompute cost and whether the cost is modeled. No identity -- never a
   twin -- where the rendering cannot be the flip's whole local reading: an incomplete rendering (an
   opaque construct, a free symbol); a source holding an opaque construct anywhere (a
   [Staged_compilation] touches no node [code_mentions_tn] can see, so the filter would drop it); a
   flipped node no statement here assigns; and a rendered node with a computation an earlier routine
   of the lineage stored ([inherited]), whose replayed prefix the source does not show; and a
   statement-level local read that no statement defines ([close]).
   Whole-routine context -- where the neighbourhood sits, hence live ranges -- is deliberately out:
   per-layer twins differ in exactly that. A false twin costs one unmeasured flip, never a wrong
   value. *)
(* The scope locals a fragment reads ([Get_local]) and defines ([Set_local], [Declare_local], a
   [Local_scope]'s own id, a scan's carried state), everything visited. *)
let scope_locals (code : LL.t) =
  let module F = LL.Access_fold in
  let policy =
    {
      F.discarded_operands = F.Visit;
      gated_operands = F.Visit;
      dead_loops = F.Visit;
      local_scopes = F.Visit;
      guards = F.Ignore;
      scan_implicit = F.Visit;
    }
  in
  let empty = Set.empty (module LL.Scope_id) in
  let hooks =
    {
      (F.hooks ()) with
      F.statement =
        (fun _ (reads, defs) (st : LL.t) ->
          match st with
          | LL.Set_local (id, _) | LL.Declare_local { id; _ } -> F.Continue (reads, Set.add defs id)
          | _ -> F.Continue (reads, defs));
      scalar =
        (fun _ (reads, defs) (sc : LL.scalar_t) ->
          match sc with
          | LL.Get_local id -> F.Continue (Set.add reads id, defs)
          | LL.Local_scope { id; _ } -> F.Continue (reads, Set.add defs id)
          | _ -> F.Continue (reads, defs));
    }
  in
  F.fold ~policy ~hooks ~init:(empty, empty) code

let flip_twin_identity ~static_indices ~lineage ~inherited ~enablement ~disablement
    (base : LL.optimized) =
  let stmts = LL.flat_lines [ base.LL.source ] in
  (* A neighbourhood closed over the statement-level locals it reads: a top-level statement that
     defines one (the [Declare_local] + [Set_local] a rewrite such as online softmax emits) joins
     it, in source order, until every local read is defined inside; [None] when one never is. The
     filter by node cannot see those statements, and an unbound local would render as complete. *)
  let rec close hood =
    let reads, defs = scope_locals (LL.unflat_lines hood) in
    let unbound = Set.diff reads defs in
    if Set.is_empty unbound then Some hood
    else
      let defines st =
        (not (List.mem hood st ~equal:phys_equal))
        && not (Set.is_empty (Set.inter unbound (snd (scope_locals st))))
      in
      if not (List.exists stmts ~f:defines) then None
      else close (List.filter stmts ~f:(fun st -> List.mem hood st ~equal:phys_equal || defines st))
  in
  let octx = base.LL.optimize_ctx in
  let decided = octx.LL.placements in
  (* The whole source's completeness, read once per surface on first use. *)
  let source_complete = ref None in
  let source_complete () =
    match !source_complete with
    | Some c -> c
    | None ->
        let c =
          SC.complete (SC.canonicalize_code ~static_indices ~node_tag:(fun _ -> "") base.LL.source)
        in
        source_complete := Some c;
        c
  in
  fun ~node_tag:caller_tag ~chain (fc : LL.flip_candidate) (fa : LL.flip_alternative) ->
    let tn = fc.LL.fc_tn in
    let hood = close (List.filter stmts ~f:(LL.code_mentions_tn ~merge_buffer:false tn)) in
    let produced_here =
      Option.exists (Map.find base.LL.traced_store tn) ~f:(fun ta -> ta.LL.has_assignment)
    in
    (* The walk tags each node once, at its first occurrence: every rendered node passes here. *)
    let any_inherited = ref false in
    let node_tag n =
      if inherited n then any_inherited := true;
      SC.lineage_tag lineage octx n
      ^ (match caller_tag n with
        | Some tag -> tag
        | None ->
            any_inherited := true;
            "")
      ^ (if Ir.Tnode.Placements.is_effective_observable_open octx.LL.placements n then ";obs"
         else "")
      ^ (if Set.mem enablement n then ";en" else "")
      ^ (if Set.mem disablement n then ";dis" else "")
      ^ (match Ir.Tnode.bounds_candidate n with
        | None -> ""
        | Some iv -> ";b=" ^ Sexp.to_string (Ir.Interval.sexp_of_t iv))
      ^ (match Ir.Tnode.Placements.get decided n with
        | None -> ";d=u"
        | Some (m, _) -> ";d=" ^ Sexp.to_string (Ir.Tnode.sexp_of_memory_mode m))
      ^ (match chain n with
        | None -> ""
        | Some r -> ";chain=" ^ Ir.Tnode.Search_request.to_string r)
      ^ if Ir.Tnode.equal n tn then ";flip" else ""
    in
    Option.bind hood ~f:(fun hood ->
        let c = SC.canonicalize_code ~static_indices ~node_tag (LL.unflat_lines hood) in
        Option.some_if
          (produced_here && (not !any_inherited) && SC.complete c && source_complete ())
          (Printf.sprintf "%s;%s->%s;cost=%d;modeled=%b" (SC.digest c)
             (Ir.Tnode.Search_request.to_string fc.LL.fc_default)
             (Ir.Tnode.Search_request.to_string fa.LL.fa_flip)
             fa.LL.fa_recompute_cost fa.LL.fa_modeled))

(* gh-ocannl-1421: how a lowering's code accesses each tensor node -- ["r"], ["w"], ["rw"], or ["-"]
   for not at all. Stable under the drift between two lowerings of one lineage (folding a gather
   guard removes no accessed node), and per node, so a caller can tag nodes with it inside a
   canonically numbered key. *)
let lineage_accesses (opt : LL.optimized) =
  let table = Hashtbl.create (module Ir.Tnode) in
  List.iter (LL.affine_accesses opt.LL.llc) ~f:(fun (a : Ir.Tnode.t Ir.Affine.access) ->
      Hashtbl.update table a.a_tn ~f:(fun prev ->
          let r, w = Option.value prev ~default:(false, false) in
          if a.a_write then (r, true) else (true, w)));
  fun tn ->
    match Hashtbl.find table tn with
    | None -> "-"
    | Some (r, w) -> (if r then "r" else "") ^ if w then "w" else ""

(* gh-ocannl-1421: the identity two lowerings of the routine, from two lineages, must share for a
   schedule tuned on the one to apply to the other: the code, with loop binders canonically numbered
   and every tensor node anchored to its actual identity -- the canonical form alone alpha-renames
   nodes, so [u := x] against [u := y], or [u := x - y] against [u := y - x], would compare equal
   (review rounds 6-7). Process-local (node ids): for comparing two lowerings in one call, never for
   a persisted key. The two are lowered together, at the same moment: the code drifts between
   lowerings of one lineage taken at different times (a gather guard folds once a compile has
   settled its index tensor's bounds, so a lowering taken after the base compile folds what the base
   kept), but two lowerings taken together see the same bounds. *)
let lineage_identity ~static_indices (opt : LL.optimized) =
  SC.digest
    (SC.canonicalize_code ~static_indices ~node_tag:(fun tn -> "#" ^ Ir.Tnode.id tn) opt.LL.llc)

(* The label a placement pick prefixes the in-compile selection's with: that selection only names
   the pipeline it chose under those placements. *)
let partition_search_requests (decisions : (Ir.Tnode.t * Ir.Tnode.Search_request.t) list) =
  List.fold_right decisions ~init:([], [], []) ~f:(fun (tn, r) (mat, inl, fp) ->
      match r with
      | Ir.Tnode.Search_request.Materialize -> (tn :: mat, inl, fp)
      | Inline -> (mat, tn :: inl, fp)
      | Footprint -> (mat, inl, tn :: fp))

let placements_label decisions label =
  let mat, inl, fp = partition_search_requests decisions in
  let names tns =
    String.concat ~sep:","
      (List.map tns ~f:(fun tn ->
           Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name tn)))
  in
  Printf.sprintf "placements[mat:%s inl:%s fp:%s] %s" (names mat) (names inl) (names fp) label

(* The two forms' segment lists side by side when they segment alike -- the same form, and every
   segment of the same kind, length and pre-schedule digest, the identity a replay checks -- with
   the split-reduce preludes for a [Split_saved] pair; [None] when no unit-by-unit comparison exists
   (different forms, a different segmentation, or two whole-routine forms). *)
let aligned_segments (a : form) (b : form) =
  let same_cut (x : SC.saved_segment) (y : SC.saved_segment) =
    Poly.equal x.seg_kind y.seg_kind && x.seg_units = y.seg_units
    && String.equal x.seg_digest y.seg_digest
  in
  let aligned xs ys = List.length xs = List.length ys && List.for_all2_exn xs ys ~f:same_cut in
  match (a, b) with
  | Fiss_saved xs, Fiss_saved ys when aligned xs ys -> Some (None, List.zip_exn xs ys)
  | Split_saved (px, xs), Split_saved (py, ys) when aligned xs ys ->
      Some (Some (px, py), List.zip_exn xs ys)
  | _ -> None

(* The positions of the segments of [b] whose saved schedule differs from the same segment of [a],
   in the indexing [unit_gen.u_segment] uses; [None] when the two do not segment alike
   ([aligned_segments]). *)
let segments_differing (a : form) (b : form) =
  Option.map (aligned_segments a b) ~f:(fun (_, pairs) ->
      List.filter_mapi pairs ~f:(fun i ((x : SC.saved_segment), (y : SC.saved_segment)) ->
          if Poly.equal x.seg_saved y.seg_saved then None else Some i))

(* How many units of [b] carry a different saved schedule than the same unit of [a] (a split-reduce
   prelude counting as one); [None] when the two forms do not segment alike, so no unit-by-unit
   comparison exists. *)
let units_differing (a : form) (b : form) =
  let differ x y = if Poly.equal x y then 0 else 1 in
  match (a, b) with
  | Whole_saved x, Whole_saved y -> Some (differ x y)
  | _ ->
      Option.map (aligned_segments a b) ~f:(fun (preludes, pairs) ->
          List.sum
            (module Int)
            pairs
            ~f:(fun ((x : SC.saved_segment), (y : SC.saved_segment)) ->
              differ x.seg_saved y.seg_saved)
          + Option.value_map preludes ~default:0 ~f:(fun (px, py) -> differ px py))
