(* gh-ocannl-498 rematerialization: the budget-driven recompute-vs-store planner. The contract is in
   memory_budget.mli; this file holds the reasoning behind each step of the selection. *)

open Base
module Tn = Ir.Tnode
module Idx = Ir.Indexing
module LL = Ir.Low_level
module Backends = Context.Backends

type t = Bytes of int | Minimize [@@deriving sexp_of]

type plan = {
  bp_baseline : LL.footprint;
  bp_final : LL.footprint;
  bp_flips : (Tn.t * int * int) list;
  bp_considered : int;
  bp_dropped : int;
  bp_within_budget : bool;
}
[@@deriving sexp_of]

(* gh-ocannl-498: compare the rationals [ra/ca] and [rb/cb] EXACTLY, for ranking candidates by
   footprint relief per unit of recompute cost. [ca] and [cb] must be positive; the numerators are
   byte counts and may be negative, since inlining a node can lengthen other nodes' spans and cost
   footprint rather than free it.

   Cross-multiplying would be the obvious comparison and is wrong: both factors are legitimately
   large (bytes against reduction extent x read multiplicity), so the products can wrap and silently
   invert the order. The Euclidean/continued-fraction descent uses only division and remainder, so
   it cannot overflow, and stays bit-reproducible unlike a float ratio -- but it assumes
   NON-NEGATIVE numerators: OCaml's division truncates toward zero, so a negative numerator inverts
   the very comparison the descent is making ([-1/10] would rank above [1/10], and [0/1] above
   [-1/5]). The sign is therefore settled first, and two negatives are compared by reversed
   magnitude. *)
let compare_relief_ratio ra ca rb cb =
  let rec nonneg ra ca rb cb =
    (* Both numerators non-negative here; denominators positive. *)
    let qa = ra / ca and qb = rb / cb in
    if qa <> qb then Int.compare qa qb
    else
      let ma = ra - (qa * ca) and mb = rb - (qb * cb) in
      if ma = 0 then if mb = 0 then 0 else -1
      else if mb = 0 then 1
      else (* both fractional parts nonzero: compare ca/ma with cb/mb, inverted. *)
        nonneg cb mb ca ma
  in
  match (ra >= 0, rb >= 0) with
  | true, true -> nonneg ra ca rb cb
  | true, false -> 1
  | false, true -> -1
  (* Both negative: |ra|/ca vs |rb|/cb with the order reversed. *)
  | false, false -> nonneg (-rb) cb (-ra) ca

let log_memory_budget () = Utils.get_global_flag ~default:false ~arg_name:"log_memory_budget"

(* One hermetic analysis of [comp] from [ctx]'s lineage with [inline] additionally preferred inline:
   the footprint the resulting placement vector implies, plus the decision surface it reports.
   {!Context.lowered_for_decisions} forks the lineage state, so nothing here reaches [ctx] -- and
   the gh-560 analysis cache makes every call after the first one a specialization replay. *)
let analyze_footprint ?name ~(decisions : (Tn.t * Tn.Search_request.t) list) ctx comp bindings :
    LL.footprint * LL.flip_candidate list =
  let lowered = Context.lowered_for_decisions ?name ~decisions ctx comp bindings in
  ( Backends.score_footprint ~facts:(Context.backend_facts ctx)
      ~limits:(Context.hardware_limits ctx) ~static_indices:(Idx.bound_symbols bindings) lowered,
    lowered.LL.flip_candidates )

let footprint ?name ctx comp bindings =
  fst (analyze_footprint ?name ~decisions:[] ctx comp bindings)

(* A decision is a node with its direction (gh-ocannl-616): [Inline] recomputes at use, [Footprint]
   confines the node to a sub-image scratch filled at the producer; both relieve footprint,
   differently — an inlined reading keeps the template's leaves live up to the late consumer, a
   footprint-scoped one only the scratch. *)
type direction = [ `Inline | `Footprint ]

let direction_of (r : Tn.Search_request.t) : direction option =
  match r with Footprint -> Some `Footprint | Inline -> Some `Inline | Materialize -> None

let search_request_of_direction : direction -> Tn.Search_request.t = function
  | `Inline -> Inline
  | `Footprint -> Footprint

let direction_name (d : direction) = Tn.Search_request.to_string (search_request_of_direction d)

let decisions_of (decs : (Tn.t * direction) list) : (Tn.t * Tn.Search_request.t) list =
  List.map decs ~f:(fun (tn, d) -> (tn, search_request_of_direction d))

let fit ?name ?max_candidates ~budget ctx comp bindings =
  (* [Minimize] promises every flip that still relieves footprint, so it must not silently stop at a
     default cut -- and a config-only user (memory_budget=minimize) has no way to raise one. It
     therefore defaults to unbounded, paying two lowerings per candidate; a caller who wants that
     bounded passes [max_candidates] explicitly, which applies to both budget kinds. A byte budget
     stops as soon as it is met, so its default cut is a cost guard, not a semantic one. *)
  let max_candidates =
    match (max_candidates, budget) with
    | Some n, _ -> n
    | None, Minimize -> Int.max_value
    | None, Bytes _ -> 32
  in
  if not (Utils.get_global_flag ~default:false ~arg_name:"buffer_aliasing") then
    raise
    @@ Utils.User_error
         "Memory_budget.fit: a memory budget needs the liveness memory planner (config \
          buffer_aliasing=true) -- without it every node is always-live, the footprint score \
          degenerates to bump packing, and the relief of demoting an intermediate is unrelated to \
          what the allocator would do"
  else begin
    let logf fmt =
      Stdlib.Printf.ksprintf
        (fun s -> if log_memory_budget () then Stdio.eprintf "memory budget: %s\n%!" s)
        fmt
    in
    let score (decs : (Tn.t * direction) list) =
      fst (analyze_footprint ?name ~decisions:(decisions_of decs) ctx comp bindings)
    in
    let bp_baseline, surface = analyze_footprint ?name ~decisions:[] ctx comp bindings in
    (* The acceptance-stopping predicate: [Minimize] is never satisfied, so it keeps taking flips
       that still help. [within] is the reported outcome, where a target-less [Minimize] trivially
       holds -- there is no budget for it to miss. *)
    let met (fp : LL.footprint) =
      match budget with Minimize -> false | Bytes b -> fp.LL.fp_total <= b
    in
    let within (fp : LL.footprint) =
      match budget with Minimize -> true | Bytes b -> fp.LL.fp_total <= b
    in
    let done_ () =
      {
        bp_baseline;
        bp_final = bp_baseline;
        bp_flips = [];
        bp_considered = 0;
        bp_dropped = 0;
        bp_within_budget = within bp_baseline;
      }
    in
    if met bp_baseline then (
      logf "baseline %d bytes is already within budget; no flips" bp_baseline.LL.fp_total;
      (ctx, done_ ()))
    else
      (* The [`Inline] and [`Footprint] directions (gh-ocannl-616): demoting a materialized
         intermediate to recompute-at-use relieves footprint, and so does confining it to a
         sub-image scratch; a node offering both is scored in each, and they are decided as one
         group below. A candidate is the whole node (gh-ocannl-1017), so the [max_candidates] cut
         counts nodes and cannot split a node's directions. Ranked CHEAPEST-recompute-first by a
         node's cheapest direction for the pre-filter (the surface's own order is
         most-expensive-first, which the [Materialize]-direction search wants), so the cut keeps the
         nodes a budget would most want to pay for. *)
      let cheapest dirs =
        List.fold dirs ~init:Int.max_value ~f:(fun m (_, (fa : LL.flip_alternative)) ->
            min m fa.LL.fa_recompute_cost)
      in
      let all =
        List.filter_map surface ~f:(fun (fc : LL.flip_candidate) ->
            match
              (* gh-ocannl-1093: a refused flip relieves nothing — it replays to the materialization
                 — and its proxy cost would rank it among the cheapest. *)
              List.filter_map fc.LL.fc_alternatives ~f:(fun (fa : LL.flip_alternative) ->
                  if Option.is_some fa.LL.fa_refused then None
                  else Option.map (direction_of fa.LL.fa_flip) ~f:(fun d -> (d, fa)))
            with
            | [] -> None
            | dirs -> Some (fc.LL.fc_tn, dirs))
        (* Stable: equal costs keep the surface's order, which is program order among ties
           (gh-ocannl-1777) -- a node-id tie-break would let unrelated node minting move the cut and
           the acceptance order below. *)
        |> List.stable_sort ~compare:(fun (_, da) (_, db) ->
            Int.compare (cheapest da) (cheapest db))
      in
      let considered = List.take all max_candidates in
      let bp_dropped = List.length all - List.length considered in
      if bp_dropped > 0 then
        logf "%d of %d candidate nodes dropped by max_candidates=%d (cheapest recompute kept)"
          bp_dropped (List.length all) max_candidates;
      (* Round 1: each direction's relief against the ACTUAL baseline layout. A node whose span was
         already shared relieves nothing on its own (the gh-ocannl-558 lesson in reverse: relief is
         not a function of the node's own size). Solo relief only RANKS here -- a zero-relief
         candidate is kept, at the back, because relief is not additive in either direction: two
         nodes pinning the same arena peak each free nothing alone and the whole range together, so
         dropping them outright would report an otherwise reachable budget unreachable. Round 2
         picks those up jointly. *)
      let scored =
        List.map considered ~f:(fun (tn, dirs) ->
            ( tn,
              List.map dirs ~f:(fun (dir, (fa : LL.flip_alternative)) ->
                  let fp = score [ (tn, dir) ] in
                  let relief = bp_baseline.LL.fp_total - fp.LL.fp_total in
                  logf "candidate %s (%s): recompute cost %d, solo relief %d bytes"
                    (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
                    (direction_name dir) fa.LL.fa_recompute_cost relief;
                  (dir, fa.LL.fa_recompute_cost, relief)) ))
      in
      (* Descending by relief per unit of recompute cost, then by relief. *)
      let by_ratio (_, ca, ra) (_, cb, rb) =
        let ca = max 1 ca and cb = max 1 cb in
        (* Descending, so [b] against [a]. *)
        match compare_relief_ratio rb cb ra ca with
        | 0 -> Int.compare rb ra
        | c -> c
      in
      (* A node ranks where its best direction does. *)
      let ranked =
        (* Stable, as above: ties keep the cheapest-first order. *)
        List.stable_sort scored ~compare:(fun (_, da) (_, db) ->
            let best d = List.min_elt d ~compare:by_ratio |> Option.value_exn in
            by_ratio (best da) (best db))
      in
      (* Round 2: accept a prefix, re-scoring the CUMULATIVE vector each time. Inlining one node
         moves the others' live spans, so a candidate's solo relief is not what it is worth here. A
         candidate that adds nothing is held SPECULATIVELY rather than dropped: if a later one then
         relieves bytes on top of it, the whole speculative group is committed together (the
         two-nodes-at-one-peak case).

         Every candidate is therefore scored BOTH ways, with and without the held group, and the
         three outcomes are treated differently. Held flips are not merely unpaid, they can be
         actively HARMFUL — a flip whose marginal was negative moved someone's span the wrong way —
         and judging every later candidate only in their company would let one bad hold mask a
         candidate that pays on its own, losing it and, with it, a reachable budget.

         - joint strictly better: the group is load-bearing, so commit it with the candidate. -
         joint strictly worse: the group is harmful here, so commit the candidate alone and DISCARD
         the group (no group is reconsidered once discarded — this is a bounded planner, not a
         search over subsets). - equal: the group is merely neutral. Commit the candidate alone but
         KEEP holding it: committing it would pay recompute for zero bytes, and discarding it would
         throw away a flip that may still be half of a later pair. (The measurement once cited here,
         1196164 -> 1228932 bytes on test/operations/memory_budget_planner's step, was taken under
         proxy costs that depended on node uids, gh-ocannl-1777; with those fixed the step reaches
         1229060 bytes under either policy on cc, so the case rests on the pairing argument.)

         Speculatives never joined by a paying flip are discarded at the end, so no recompute is
         ever paid for zero bytes. The relief of a joint commit is reported on the flip that closed
         it, and the sum over [bp_flips] is exactly [bp_baseline - bp_final]. *)
      let accepted = ref [] and flips = ref [] and cur = ref bp_baseline in
      (* Held (node, recompute cost) pairs, most recently held first. *)
      let speculative = ref [] in
      let names l =
        String.concat ~sep:", "
          (List.map l ~f:(fun ((tn, _), _) ->
               Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
      in
      (* One node, one group (gh-ocannl-616 review round 6): a node offering both directions has
         them scored against the same incumbent — each alone and jointly with the held group — and
         the direction with the larger marginal relief (the cheaper recompute on a tie) is the one
         committed or held; the other is dropped. Visiting them one at a time would commit the first
         that pays and never see the sibling relieve more. *)
      let evaluate dec ~held =
        let cand_alone = dec :: !accepted in
        let fp_alone = score cand_alone in
        let cand_joint, fp_joint =
          if List.is_empty held then (cand_alone, fp_alone)
          else
            let c = (dec :: List.map held ~f:fst) @ !accepted in
            (c, score c)
        in
        let verdict =
          match compare_int fp_joint.LL.fp_total fp_alone.LL.fp_total with
          | c when c < 0 -> `Load_bearing
          | 0 -> `Neutral
          | _ -> `Harmful
        in
        let cand = match verdict with `Load_bearing -> cand_joint | _ -> cand_alone in
        let fp = match verdict with `Load_bearing -> fp_joint | _ -> fp_alone in
        (cand, fp, verdict, !cur.LL.fp_total - fp.LL.fp_total)
      in
      List.iter ranked ~f:(fun (tn, dirs) ->
          if met !cur then ()
          else begin
            let held = !speculative in
            let outcomes =
              List.map dirs ~f:(fun (dir, cost, solo) ->
                  let dec = (tn, dir) in
                  (dec, cost, solo, evaluate dec ~held))
            in
            let best =
              List.max_elt outcomes
                ~compare:(fun (_, ca, _, (_, _, _, ma)) (_, cb, _, (_, _, _, mb)) ->
                  match Int.compare ma mb with 0 -> Int.compare cb ca | c -> c)
              |> Option.value_exn
            in
            let dec, cost, solo, (cand, fp, verdict, marginal) = best in
            let dir = direction_name (snd dec) in
            let sibling_note =
              if List.length dirs > 1 then " (over the node's other direction)" else ""
            in
            if marginal > 0 then (
              logf "accept %s (%s)%s: %d bytes (solo %d), cost %d%s, footprint now %d"
                (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
                dir sibling_note marginal solo cost
                (match (verdict, held) with
                | _, [] -> ""
                | `Load_bearing, _ -> Printf.sprintf " jointly with %s" (names held)
                | `Neutral, _ -> Printf.sprintf " alone, still holding %s" (names held)
                | `Harmful, _ -> Printf.sprintf " alone, dropping harmful held %s" (names held))
                fp.LL.fp_total;
              (* [flips] is reverse-chronological until the final [List.rev]. A joint commit's held
                 flips carry 0 and the group's relief lands on the flip that made it pay. *)
              flips :=
                (tn, marginal, cost)
                ::
                (match verdict with
                | `Load_bearing -> List.map held ~f:(fun ((h, _), c) -> (h, 0, c))
                | `Neutral | `Harmful -> [])
                @ !flips;
              accepted := cand;
              (* A neutral group stays held: committing it would pay recompute for zero bytes, and
                 dropping it would discard a flip that may still be half of a later pair. *)
              (speculative := match verdict with `Neutral -> held | _ -> []);
              cur := fp)
            else (
              (* Neither direction pays yet: hold the one [best] chose — the best CURRENT marginal,
                 the cheaper recompute on a tie. The solo relief was measured against the original
                 baseline, which earlier accepted flips can have made stale. *)
              logf "hold %s (%s)%s: no marginal relief yet (solo was %d); speculative"
                (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
                (direction_name (snd dec))
                sibling_note solo;
              speculative := (dec, cost) :: held)
          end);
      (match !speculative with
      | [] -> ()
      | held ->
          logf "dropping %d speculative flip(s) that never paid: %s" (List.length held) (names held));
      let bp_final = !cur in
      let bp_within_budget = within bp_final in
      (match budget with
      | Minimize ->
          logf "minimized: %d -> %d bytes with %d flip(s)" bp_baseline.LL.fp_total
            bp_final.LL.fp_total (List.length !flips)
      | Bytes b ->
          logf "budget %d bytes: %d -> %d bytes with %d flip(s), %s" b bp_baseline.LL.fp_total
            bp_final.LL.fp_total (List.length !flips)
            (if bp_within_budget then "within budget" else "STILL OVER BUDGET"));
      let ctx = Context.decide_search ctx (decisions_of !accepted) in
      ( ctx,
        {
          bp_baseline;
          bp_final;
          bp_flips = List.rev !flips;
          bp_considered = List.length considered;
          bp_dropped;
          bp_within_budget;
        } )
  end
