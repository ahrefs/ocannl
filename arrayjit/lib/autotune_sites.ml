open Base
open Sketch_families
open Autotune_types
open Autotune_timing
module Sched = Ir.Schedule
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Outcome = Ir.Schedule_outcome
module SC = Ir.Schedule_cache

(* gh-ocannl-532: on a GPU backend, code that binds no hardware dimension runs the whole routine in
   a single work-item — every nest a serial scalar loop, at one lane's throughput. Such a candidate
   cannot win a search whose other candidates are parallel, so dispatching it is pure cost, and the
   cost is unbounded: a training step of a few GFLOP is minutes to hours per run, and [time_routine]
   does four of them (a warmup plus [autotune_repeats]). The dispatch is also uninterruptible and
   shares the device with the display — the sessions in gh-ocannl-532 produced driver-timeout
   reports and, once, loss of display output. So an unparallelized GPU candidate is never
   dispatched: not timed, and not eligible to win. This covers the identity-transform serial
   baseline, which is where it bites (the default annotator that parallelizes an untuned compile is
   bypassed whenever a [?lowered_transform] is supplied, so the tuner's base compile is always the
   unscheduled form). On CPU backends the serial form runs at full single-core speed and stays a
   legitimate competitor — the rule is GPU-only. *)
let binds_hardware_dims (opt : _ LL.optimized_over) =
  not (List.is_empty (LL.hardware_axes opt.LL.llc))

(* A candidate is dispatchable when it is on a CPU backend, or at least one of its kernels binds a
   hardware dimension. Whole-candidate rather than per-kernel: a fissioned candidate legitimately
   leaves small segments serial next to parallel ones, and only an entirely serial routine has the
   unbounded single-work-item cost. *)
let dispatchable ~is_gpu (opts : _ LL.optimized_over list) =
  (not is_gpu) || List.exists opts ~f:binds_hardware_dims

(* Whether a menu move could turn a form that binds no hardware dimension into one that does. Only
   two families can: a placement retype (or a [Split] whose halves are hardware-typed), and
   [Tensorize], whose lane loop is a fresh [Workgroup] axis — which is exactly the move the seeding
   comments call the beam's one path out of the serial baseline. The moves [menu] actually proposes
   otherwise rewrite serial loops into serial loops ([Split] Serial/Serial, [Swap], [Unroll],
   [Retype] to [Vectorized]), so extending an undispatchable incumbent with them yields another
   undispatchable candidate — provable without compiling it (gh-ocannl-543). Families [menu] does
   not emit answer [true]: not pruning is the conservative side, so a future menu addition is never
   silently dropped. *)
let optop_can_bind_hardware (op : SC.saved_optop) =
  match op with
  | SC.Split { outer; inner; _ } ->
      Option.is_some (LL.hardware_kind_of_axis outer)
      || Option.is_some (LL.hardware_kind_of_axis inner)
  | SC.Retype { ty; _ } -> Option.is_some (LL.hardware_kind_of_axis ty)
  | SC.Swap _ | SC.Unroll _ -> false
  | SC.Tensorize _ | SC.Partition _ | SC.Pad _ | SC.Coalesce _ | SC.Stage _ | SC.Privatize _
  | SC.Expand_zero _ | SC.Fuse_epilogue _ | SC.Split_reduce _ | SC.Fold_mma _ ->
      true

let optop_family (op : SC.saved_optop) =
  match op with
  | SC.Split _ -> "Split"
  | SC.Swap _ -> "Swap"
  | SC.Retype _ -> "Retype"
  | SC.Unroll _ -> "Unroll"
  | SC.Partition _ -> "Partition"
  | SC.Pad _ -> "Pad"
  | SC.Coalesce _ -> "Coalesce"
  | SC.Stage _ -> "Stage"
  | SC.Privatize _ -> "Privatize"
  | SC.Expand_zero _ -> "Expand_zero"
  | SC.Tensorize _ -> "Tensorize"
  | SC.Fuse_epilogue _ -> "Fuse_epilogue"
  | SC.Fold_mma _ -> "Fold_mma"
  | SC.Split_reduce _ -> "Split_reduce"

(** {2 The privatized fission flavor}

    A variant of the per-segment preset that contracts each materialized read-modify-write
    accumulator into a per-thread register tile ({!Sched.optop.Privatize}) over its serial reduction
    loop. A routine-local accumulator beats a device-memory RMW on every backend, and on Metal it
    additionally sidesteps the volatile-RMW miscompile workaround tax (c_syntax.ml
    [volatile_serial_accumulation]). Detection is permissive: each proposal is validated by
    try-applying against the segment (Privatize's own preconditions — single index vector, uniform
    iteration-invariant guards, etc.), and dropped rather than failing the candidate. *)

let rec subtree_has_hardware_loop (llc : LL.t) =
  match llc with
  | LL.For_loop { axis = LL.Grid | LL.Workgroup | LL.Workgroup_reduce; _ } -> true
  | LL.For_loop { body; _ } -> subtree_has_hardware_loop body
  | LL.Seq (a, b) -> subtree_has_hardware_loop a || subtree_has_hardware_loop b
  | LL.If { body; _ } -> subtree_has_hardware_loop body
  | _ -> false

(* Materialized RMW accumulation sites of the (post-preset) scheduled segment, each paired with the
   outermost enclosing Serial loop eligible to privatize over: the access vector must not mention
   its symbol (so the accumulation is carried across it), and no hardware-typed loop may sit inside
   its subtree (the private tile is per-thread; spanning other threads' iterations would store back
   their elements). *)
let privatize_proposals (post : LL.optimized) : (Ir.Tnode.t * Idx.symbol) list =
  let plc = post.LL.optimize_ctx.LL.placements in
  let proposals = ref [] in
  let rec walk stack (llc : LL.t) =
    match llc with
    | LL.Seq (a, b) ->
        walk stack a;
        walk stack b
    | LL.If { body; _ } -> walk stack body
    | LL.For_loop { index; from_; body; axis; _ } -> walk ((index, from_, axis, body) :: stack) body
    | LL.Set { tn; idcs; llsc; _ }
      when Ir.Tnode.equal_decision (Ir.Tnode.Placements.seal_node plc tn) Ir.Tnode.On_device
           && List.exists (collect_gets llsc) ~f:(fun (t, i) ->
               phys_equal t tn && Idx.Index_vec.equal i idcs) ->
        List.find (List.rev stack) ~f:(fun (index, from_, axis, body) ->
            LL.equal_axis_type axis LL.Serial && from_ = 0
            && (not (Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol index)))
            && not (subtree_has_hardware_loop body))
        |> Option.iter ~f:(fun (index, _, _, _) ->
            if
              not
                (List.exists !proposals ~f:(fun (t, s) ->
                     Ir.Tnode.equal t tn && Idx.equal_symbol s index))
            then proposals := (tn, index) :: !proposals)
    | _ -> ()
  in
  walk [] post.LL.llc;
  List.rev !proposals

(* gh-ocannl-1438: called with each proposal just before {!privatize_extension} validates it, inside
   the validation's refusal boundary, so a typed refusal raised here drops the proposal exactly as
   the op's own would. No workload in the tuning corpus reaches a real refusal on cc
   ([test/operations/privatize_census]), so this is how a test puts a dropped proposal through a
   real search. Not a production seam: default no-op, and no config key selects it. *)
let on_privatize_proposal :
    (target:Ir.Tnode.t -> over:Idx.symbol -> (unit, Outcome.cause) Result.t) Seam.t =
  Seam.make (fun ~target:_ ~over:_ -> Ok ())

(** The preset schedule extended with a [Privatize] per detected accumulator, beside the proposals
    it dropped. Proposals are detected on the preset-scheduled segment and validated one at a time
    by re-applying the growing schedule; a proposal violating an op precondition is dropped, with
    the refusal that dropped it. The exploratory applies' results are discarded and the abandoned
    tiles [Privatize] registered with them, so none reaches the code the caller gets by applying the
    returned schedule. *)
let privatize_extension ~accum_prec ~static_indices sched (seg : LL.optimized) :
    Sched.schedule * privatize_drop list =
  match Sched.apply_classified ~static_indices sched seg with
  | Error _ -> (sched, [])
  | Ok post ->
      let sched, drops =
        List.fold (privatize_proposals post) ~init:(sched, [])
          ~f:(fun (acc, drops) (target, over) ->
            let acc' = acc @ [ Sched.privatize ~accum_prec ~target ~over ] in
            match
              Result.bind
                ((Seam.get on_privatize_proposal) ~target ~over)
                ~f:(fun () -> Sched.apply_classified ~static_indices acc' seg)
            with
            | Ok (_ : LL.optimized) -> (acc', drops)
            | Error cause -> (acc, { pd_target = target; pd_over = over; pd_cause = cause } :: drops))
      in
      (sched, List.rev drops)

(** {2 Split-reduce site detection (gh-ocannl-484 task 3)}

    Reduction-dominated sites: an accumulation whose target has few cells (little output
    parallelism) fed by a long serial reduction loop — the bias/weight-gradient reductions of the
    conv benchmarks, softmax denominators, and skinny (split-K) GEMMs alike. The gh-476 sweep
    attribution: on both Metal and CUDA one such fission segment is 60-95% of the default conv
    training step, and the tuner had no move into the split-reduction region of the schedule space —
    [Sched.Split_reduce] existed but nothing seeded it. Detection is deliberately cheap and
    over-approximate: any rmw [Set] (or gh-466 [Set_dynamic] scatter) qualifies structurally, and
    each candidate axis is settled by the hermetic {!Sched.op_legality} probe — the op's own
    recognizer decides the static-form pinning discipline, never a re-implementation here.

    {3 The enabling interchange (gh-ocannl-537)}

    A bare [Split_reduce] reaches none of the conv-gradient accumulations it was filed for: OCANNL
    lowers them with the accumulated channel loop {e innermost} and the reduction loops (batch, y,
    x) outside it, so every axis is rejected for "the accumulation cell mentions a symbol not bound
    by a loop enclosing the reduction loop" — measured on HIP lenet, where that one segment is 89%
    of the step. That cause, and only that cause, a loop interchange removes. So a rejected
    candidate is re-probed after hoisting exactly the symbols {!Sched.split_reduce_hoist} names,
    each bubbled outside the reduction loop by adjacent [Swap]s (relative order preserved); the site
    records the chain and the [F_split] prelude replays it before the split. Every [Swap] is
    confirmed [Op_legal] on the code it is applied to — [Swap]'s reassociation license covers the
    accumulation it reorders, but it is checked per site, not assumed — and the [Split_reduce] is
    re-probed on the interchanged code, so a returned site is still seedable exactly as proposed.

    {3 The coalesced reduction pair (gh-ocannl-1414)}

    A reduction over two loops can be splittable on neither. Backprop lowers a small-batch parameter
    gradient as [for b, s, o: g[o] += dy[b,s,o]] with [b = 8]: [b] is below [sr_red_min], and
    splitting [s] fails because [b], a reduction loop, encloses it and pins no component of the
    cell. Where no single loop of a site splits, its two outermost reduction loops are tried
    together: the cell loops below the outer one are hoisted as above, the pair is merged by a
    [Coalesce] ({!coalesce_reduction_pair}), and the split is re-probed on the merged loop. The site
    records the pair; the prelude replays the interchange, then the coalescing, then the split. The
    mechanism knows nothing about batches: an attention out projection's [(h, e)] contraction over a
    small output is the same two-loop band. Where the coalescing declines -- an operand read along
    one loop of the pair only, such as the positional table [wpe[s, o]] inlined into the first
    layers' residual stream, has no flattened address -- the pair is interchanged instead, one more
    [Swap] in the chain, and the inner loop is split with the outer one running inside each block. A
    site that one loop already splits keeps that split, so every site detected before is proposed
    unchanged. *)

(* gh-ocannl-1697: whether two enumerations' sites are one site. By the split loop where it is a
   loop of the lowering; a coalesced site's [sr_axis] is the merged loop, which each enumeration
   mints afresh ({!coalesce_reduction_pair}), so it is matched by the pair it merges instead. *)
let same_split_site a b =
  Ir.Tnode.equal a.sr_target b.sr_target
  &&
  match (a.sr_coalesce, b.sr_coalesce) with
  | Some (o, i), Some (o', i') -> Idx.equal_symbol o o' && Idx.equal_symbol i i'
  | None, None -> Idx.equal_symbol a.sr_axis b.sr_axis
  | Some _, None | None, Some _ -> false

(* Sites with more output cells than this have enough output parallelism that the default presets
   already fill a device; splitting the reduction would only add combine traffic. *)
let sr_out_max = 4096

(* Reduction extents below this are not worth a second kernel pass (the combine reads [num_blocks]
   partial cells per output cell). *)
let sr_red_min = 64

(* The adjacent-interchange chain hoisting [needed] outside [axis] within the write's loop [path]
   (outermost first), or [None] when some symbol is not a loop of that path — e.g. a static index —
   and hence not hoistable. Each symbol is bubbled up one loop at a time until it encloses [axis];
   taking them in path order leaves their relative order intact, so the resulting enclosing prefix
   iterates the accumulation cell exactly as the original nest did. *)
let sr_hoist_swaps ~path ~axis ~needed : (Idx.symbol * Idx.symbol) list option =
  let pos order s = List.findi order ~f:(fun _ x -> Idx.equal_symbol x s) |> Option.map ~f:fst in
  match
    (pos path axis, List.map needed ~f:(fun s -> Option.map (pos path s) ~f:(fun i -> (i, s))))
  with
  | None, _ -> None
  | Some _, indexed -> (
      match Option.all indexed with
      | None -> None
      | Some indexed ->
          let ordered =
            List.sort indexed ~compare:(fun (a, _) (b, _) -> Int.compare a b) |> List.map ~f:snd
          in
          let order = ref path and swaps = ref [] in
          List.iter ordered ~f:(fun h ->
              let continue_ = ref true in
              while !continue_ do
                (* Both are in [order] by construction and interchange only permutes it. *)
                let ih = Option.value_exn (pos !order h) in
                let ia = Option.value_exn (pos !order axis) in
                if ih <= ia then continue_ := false
                else
                  let parent = List.nth_exn !order (ih - 1) in
                  swaps := (parent, h) :: !swaps;
                  order :=
                    List.mapi !order ~f:(fun i x ->
                        if i = ih - 1 then h else if i = ih then parent else x)
              done);
          Some (List.rev !swaps))

(* One site's prelude up to and including its split: the enabling interchange, the coalescing of its
   reduction pair (re-minting the merged loop under [axis]), then [split], the [Sched.Split_reduce]
   op. *)
let sr_split_ops ~swaps ~coalesce ~axis split : Sched.schedule =
  List.map swaps ~f:(fun (outer, inner) -> Sched.Swap { outer; inner })
  @ (match coalesce with
    | None -> []
    | Some (outer, inner) -> [ Sched.Coalesce { outer; inner; merged = axis } ])
  @ [ split ]

(* The adjacent interchanges hoisting the split's block loop [block] above [cells], the loops
   enclosing it outermost first: innermost first, so each [Swap] finds [block] directly below the
   loop it passes. *)
let sr_block_hoist_ops ~block cells : Sched.schedule =
  List.rev_map cells ~f:(fun outer -> Sched.Swap { outer; inner = block })

(* The loops enclosing the loop [sym] in [llc], outermost first, or [None] when no loop is [sym]. *)
let rec sr_loops_above sym (llc : LL.t) : Idx.symbol list option =
  match llc with
  | LL.For_loop { index; _ } when Idx.equal_symbol index sym -> Some []
  | LL.For_loop { index; body; _ } -> Option.map (sr_loops_above sym body) ~f:(fun l -> index :: l)
  | LL.Seq (a, b) -> (
      match sr_loops_above sym a with Some _ as r -> r | None -> sr_loops_above sym b)
  | LL.If { body; _ } -> sr_loops_above sym body
  | _ -> None

(* gh-ocannl-1412: the cell loops a static site's split leaves around its block loop, when hoisting
   the block loop above all of them is [Op_legal] on the split code; else none. The split puts its
   block loop where the reduction loop was, below the cell loops the pinning discipline requires
   ([for cells: for block: { init; for inner: .. }]), and the GPU presets map the outer loop of such
   a chain to the grid and the inner one to the lanes. The lanes then walked the blocks, [chunk]
   rows apart, so every lane of a wavefront loaded its own cache line on every row: on
   gpt2_mini_train b256 the bias-gradient first passes cost HIP's unified-memory gfx1151 about 400
   ms of a 1260 ms step, where CUDA's caches absorbed it. Hoisted, the lanes walk the cell axes, as
   the elementwise nests that produce the summed rows do. Each cell's contributions keep their
   order: a cell is one tuple of cell-loop values, accumulated in its own partials row by one
   block. *)
let sr_block_hoist ~static_indices (opt : LL.optimized) ~axis ~tn ~swaps ~coalesce =
  let split, block, _, _ = Sched.split_reduce ~axis ~target:tn ~num_blocks:2 in
  match Sched.apply_classified ~static_indices (sr_split_ops ~swaps ~coalesce ~axis split) opt with
  | Error _ -> []
  | Ok split_opt -> (
      match sr_loops_above block split_opt.LL.llc with
      | None | Some [] -> []
      | Some cells ->
          let ops = sr_block_hoist_ops ~block cells in
          (* [?facts] omitted: [sr_block_hoist_ops] emits [Swap]s only (no hardware-binding
             move). *)
          let verdicts = Sched.schedule_legality ~static_indices split_opt ops in
          if
            List.length verdicts = List.length ops
            && List.for_all verdicts ~f:(fun (_, v) -> Sched.equal_op_verdict v Sched.Op_legal)
          then cells
          else [])

(* [schedule ()] applied to [opt]: [None] where building the schedule or applying it refuses. *)
let apply_if_legal ~static_indices schedule opt =
  match Sched.apply_classified ~static_indices (schedule ()) opt with
  | Error _ -> None
  | Ok post -> Some post

(* [coalesce_reduction_pair] (gh-ocannl-1414) lives in {!Sketch_families}: the contraction layout of
   the coalesced sketch branch (gh-ocannl-1279) prepares its pair through it too, so a split of the
   merged loop and a tile of it start from one preparation. *)

let split_reduce_sites ?(static_indices = []) (opt : LL.optimized) : sr_site list =
  let acc = ref [] in
  (* Each loop's body, by its index: a site's split runs this body inside its block loop. *)
  let loop_body = Hashtbl.create (module Idx.Symbol) in
  (* The interchanged code, once every [Swap] of the chain is confirmed [Op_legal] against the code
     it is applied to ({!Sched.schedule_legality} walks the chain exactly as application will —
     [Swap]'s reassociation license covers accumulations, but each site is checked, not assumed).
     Anything short of all-legal drops the site. *)
  let apply_swaps swaps =
    let ops = List.map swaps ~f:(fun (outer, inner) -> Sched.Swap { outer; inner }) in
    (* [?facts] omitted: [Swap]-only chain (no hardware-binding move). *)
    let verdicts = Sched.schedule_legality ~static_indices opt ops in
    if
      List.length verdicts <> List.length ops
      || not (List.for_all verdicts ~f:(fun (_, v) -> Sched.equal_op_verdict v Sched.Op_legal))
    then None
    else apply_if_legal ~static_indices (fun () -> ops) opt
  in
  let splittable o ~axis ~tn =
    let op, _, _, _ = Sched.split_reduce ~axis ~target:tn ~num_blocks:2 in
    (* [?facts] omitted: [Split_reduce] introduces no hardware-binding annotation. *)
    match Sched.op_legality o op with
    | Sched.Op_legal -> `Legal
    | Sched.Op_illegal _ | Sched.Op_unknown _ -> (
        (* The one rejection an interchange removes; empty for every other cause. *)
        match Sched.split_reduce_hoist o op with
        | [] -> `No
        | needed -> `Hoist needed)
  in
  let consider ~enclosing ~tn ~idcs ~dynamic =
    (* Lowering forced the dims of every node a program writes ([simplify_llc]'s precision walk), so
       no ordinary exception arises here: a handler could only swallow a process-fatal one. *)
    let out = Ir.Tnode.num_elems tn in
    if out >= 1 && out <= sr_out_max then
      let path = List.map enclosing ~f:(fun (s, _, _) -> s) in
      let candidates =
        List.filter enclosing ~f:(fun (s, n, ty) ->
            LL.equal_axis_type ty LL.Serial && n >= sr_red_min
            && not (Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol s)))
        (* Largest extent first: the probe stops at the first legal candidate, and loops enclosing
           an inner reduction loop fail the pinning discipline anyway (an enclosing reduction loop
           pins no component), so outer/larger candidates dominate. *)
        |> List.sort ~compare:(fun (_, a, _) (_, b, _) -> Int.compare b a)
      in
      let single =
        List.find_map candidates ~f:(fun (s, n, _) ->
            match splittable opt ~axis:s ~tn with
            | `Legal -> Some (s, n, [], None)
            | `No -> None
            | `Hoist needed -> (
                (* gh-537: hoist and re-probe. Both the interchange and the split are settled on the
                   code they act on, so the recorded chain is replayable as recorded. *)
                match sr_hoist_swaps ~path ~axis:s ~needed with
                | None -> None
                | Some swaps -> (
                    match apply_swaps swaps with
                    | None -> None
                    | Some swapped -> (
                        match splittable swapped ~axis:s ~tn with
                        | `Legal -> Some (s, n, swaps, None)
                        | `No | `Hoist _ -> None))))
      in
      (* gh-ocannl-1414: no single loop splits, so try the two outermost reduction loops together,
         after hoisting the cell loops below the outer one, which leaves the pair adjacent: merged
         into one loop, or, where the coalescing declines, interchanged so that the inner loop leads
         and the outer one runs inside its split. Each step is settled on the code it acts on: the
         interchange and the coalescing by their own probes, the split on the loop it splits. *)
      let pair () =
        let mentioned s = Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol s) in
        match List.filter enclosing ~f:(fun (s, _, _) -> not (mentioned s)) with
        | (outer, p, ty) :: (inner, q, ty') :: _
          when LL.equal_axis_type ty LL.Serial && LL.equal_axis_type ty' LL.Serial -> (
            let below = List.drop_while path ~f:(fun s -> not (Idx.equal_symbol s outer)) in
            match sr_hoist_swaps ~path ~axis:outer ~needed:(List.filter below ~f:mentioned) with
            | None -> None
            | Some swaps -> (
                let merged () =
                  if p * q < sr_red_min then None
                  else
                    match apply_swaps swaps with
                    | None -> None
                    | Some swapped -> (
                        match coalesce_reduction_pair ~static_indices swapped ~outer ~inner with
                        | None -> None
                        | Some (merged, coalesced) -> (
                            match splittable coalesced ~axis:merged ~tn with
                            | `Legal -> Some (merged, p * q, swaps, Some (outer, inner))
                            | `No | `Hoist _ -> None))
                in
                (* A broadcast operand read along only one loop of the pair -- a positional table
                   [wpe[s, o]] inlined into a residual stream -- has no flattened address, but the
                   interchange needs none. *)
                let interchanged () =
                  if q < sr_red_min then None
                  else
                    let swaps = swaps @ [ (outer, inner) ] in
                    match apply_swaps swaps with
                    | None -> None
                    | Some swapped -> (
                        match splittable swapped ~axis:inner ~tn with
                        | `Legal -> Some (inner, q, swaps, None)
                        | `No | `Hoist _ -> None)
                in
                match merged () with Some _ as site -> site | None -> interchanged ()))
        | _ -> None
      in
      let legal = match single with Some _ -> single | None -> pair () in
      (* The split redirects only its target to partials: every other write under the loops it
         rewrites would keep running once per block, and the block loop is the one the presets
         parallelize, so blocks would race on it (or, kept serial, a non-additive write would see
         its iterations reordered). So a site whose outermost rewritten loop -- the outer loop of a
         pair, else the split loop -- encloses a write of any other node is declined. Lowering gives
         each assignment its own nest, so only hand-built or fused code meets this. *)
      let legal =
        Option.filter legal ~f:(fun (s, _, _, coalesce) ->
            let outermost = match coalesce with Some (o, _) -> o | None -> s in
            match Hashtbl.find loop_body outermost with
            | None -> false
            | Some body -> Set.for_all (Sched.written_nodes body) ~f:(Ir.Tnode.equal tn))
      in
      (* The loops a site's prelude rewrites: its split loop, and the pair a coalescing merges into
         it. Two accumulations in one nest find the same loops; a site sharing any with a site
         already taken would replay a rewrite of loops the first prelude has removed (two
         coalescings of one pair mint two merged symbols, so comparing the split loops alone would
         keep both). For two uncoalesced sites this is the split loop's identity, as before. *)
      let rewritten s coalesce =
        s :: (match coalesce with Some (o, i) -> [ o; i ] | None -> [])
      in
      Option.iter legal ~f:(fun (s, n, swaps, coalesce) ->
          let mine = rewritten s coalesce in
          if
            not
              (List.exists !acc ~f:(fun site ->
                   List.exists (rewritten site.sr_axis site.sr_coalesce) ~f:(fun x ->
                       List.mem mine x ~equal:Idx.equal_symbol)))
          then
            acc :=
              {
                sr_axis = s;
                sr_target = tn;
                sr_red = n;
                sr_out = out;
                sr_cost = List.fold enclosing ~init:1 ~f:(fun c (_, n, _) -> c * max 1 n);
                sr_dynamic = dynamic;
                sr_swaps = swaps;
                sr_coalesce = coalesce;
                sr_block_hoist =
                  (if dynamic then []
                   else sr_block_hoist ~static_indices opt ~axis:s ~tn ~swaps ~coalesce);
              }
              :: !acc)
  in
  let rec walk enclosing (llc : LL.t) =
    match llc with
    | LL.Seq (a, b) ->
        walk enclosing a;
        walk enclosing b
    | LL.If { body; _ } -> walk enclosing body
    | LL.For_loop { index; from_; to_; body; axis; _ } ->
        Hashtbl.set loop_body ~key:index ~data:body;
        (* An unrepresentable width cannot seed a split reduction. *)
        let extent = Option.value (LL.loop_trip_count from_ to_) ~default:0 in
        walk (enclosing @ [ (index, extent, axis) ]) body
    | LL.Set { tn; idcs; llsc; _ } ->
        (* rmw accumulation: the value re-reads the written node ([op_legality] then enforces the
           exact same-cell and operator discipline). *)
        if List.exists (collect_gets llsc) ~f:(fun (t, _) -> Ir.Tnode.equal t tn) then
          consider ~enclosing ~tn ~idcs ~dynamic:false
    | LL.Set_dynamic { tn; idcs; _ } -> consider ~enclosing ~tn ~idcs ~dynamic:true
    | _ -> ()
  in
  walk [] opt.LL.llc;
  (* Estimated segment cost, descending — the site with the most serial work to recover ranks first
     (gh-ocannl-541). Stable, so equal-cost sites keep detection (program) order. The
     candidate-volume cap is NOT applied here: it belongs to the search ([tune]'s
     [max_split_reduce_sites]), which records the sites it evicts in the decline census. *)
  List.stable_sort (List.rev !acc) ~compare:(fun a b -> Int.compare b.sr_cost a.sr_cost)

(* The whole-routine prelude splitting [sites], each at its block count: per site, the gh-537
   enabling interchange (empty for a site splittable as lowered), the gh-ocannl-1414 coalescing of
   its reduction pair (re-minting the merged loop under the symbol detection probed), the split
   itself, then the gh-ocannl-1412 interchange of the block loop above the cell loops
   ([sr_block_hoist]). Sites are distinct statements, so their preludes compose. Shared by the
   search's [F_split] seeds and the untuned plan's split ({!seeded_split_sites}, gh-ocannl-1325). *)
let split_reduce_prelude (sites : (sr_site * int) list) : Sched.schedule =
  List.concat_map sites ~f:(fun (s, num_blocks) ->
      let op, block, _, _ = Sched.split_reduce ~axis:s.sr_axis ~target:s.sr_target ~num_blocks in
      sr_split_ops ~swaps:s.sr_swaps ~coalesce:s.sr_coalesce ~axis:s.sr_axis op
      @ sr_block_hoist_ops ~block s.sr_block_hoist)
