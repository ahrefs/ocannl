open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_interval.For_low_level
open Ll_queries
open Ll_queries.For_low_level
open Ll_routine
open Ll_routine.For_low_level
open Ll_tracing
open Ll_tracing.For_low_level
open Ll_capture.For_low_level
open Ll_replay
open Ll_replay.For_low_level
open Ll_virtualize.For_low_level

let input_and_output_nodes (optimized : sealed_routine) =
  let plc = optimized.optimize_ctx.placements in
  ( Map.fold optimized.traced_store
      ~init:(Set.empty (module Tn), Set.empty (module Tn))
      ~f:(fun ~key ~data (inputs, outputs) ->
        let materialized = Tn.equal_decision (Tn.Placements.decided_exn plc key) Tn.On_device in
        let inputs =
          if materialized && (data.read_only || data.read_before_write) then Set.add inputs key
          else inputs
        in
        let outputs =
          if materialized && (data.zeroed_out || data.has_assignment) then Set.add outputs key
          else outputs
        in
        (inputs, outputs)),
    optimized.merge_node )

(* gh-ocannl-2461: an observable virtual result replays after the routine has returned. Its reads
   extend buffer lifetimes beyond the last use in the scheduled code. Follow the same stored
   computations and scope retractions as [Context.observability]; a materialized value shields its
   own inputs from replay. *)
let observable_replay_buffers (ctx : Tn.Placements.sealed optimize_ctx_over) =
  let { computations; placements; _ } = ctx in
  (* The computations are the lineage's, so they name nodes this routine does not hold: those are
     read as the next compile would read them. *)
  let placements = Tn.Placements.start placements in
  let reads = Hashtbl.create (module Tn) in
  (* A replay the host must refuse does not extend any lifetime. Cache both the refusal and the
     immediate reads so that shared virtual dependencies only need one analysis. *)
  let rec replay_reads tn =
    match Hashtbl.find reads tn with
    | Some result -> result
    | None ->
        (* Match the observation walk's in-progress mark. Stored replays are acyclic. *)
        Hashtbl.set reads ~key:tn ~data:(Some []);
        let result =
          List.fold_until (Map.find_multi computations tn) ~init:[] ~finish:Option.some
            ~f:(fun reads (_, code) ->
              let facts = replay_facts ~placements ~self:tn code in
              if
                facts.replay_merge_reads
                || (not (Set.is_empty facts.replay_free_symbols))
                || Set.exists facts.replay_reads ~f:read_blocked
              then Stop None
              else Continue (facts.replay_reads :: reads))
        in
        Hashtbl.set reads ~key:tn ~data:result;
        result
  and read_blocked tn =
    match Tn.Placements.get placements tn with
    | Some (Tn.Local, _) -> true
    | Some ((Tn.Virtual | Tn.Effectively_constant), _) ->
        (not (Host_inits.mem tn)) && Option.is_none (replay_reads tn)
    | Some ((Tn.On_device | Tn.Never_virtual), _) | None -> false
  in
  let visited = Hash_set.create (module Tn) in
  let buffers = Hash_set.create (module Tn) in
  let rec visit tn =
    if not (Hash_set.mem visited tn || Host_inits.mem tn) then (
      Hash_set.add visited tn;
      if Tn.Placements.known_non_virtual placements tn then Hash_set.add buffers tn
      else Option.iter (replay_reads tn) ~f:(List.iter ~f:(Set.iter ~f:visit)))
  in
  Map.iter_keys computations ~f:(fun tn ->
      if
        Tn.Placements.is_observed_open placements tn
        && not (Tn.Placements.known_non_virtual placements tn)
      then visit tn);
  buffers

let alias_eligible (routine : sealed_routine) =
  let ctx = routine.optimize_ctx in
  let replay_buffers = lazy (observable_replay_buffers ctx) in
  fun (tn : Tn.t) ->
    match Map.find routine.traced_store tn with
    | None -> false
    | Some node ->
        Tn.Placements.in_context ctx.placements tn
        && (not node.read_only) && (not node.read_before_write)
        && (node.zeroed_out || node.has_assignment)
        (* Written but never consumed in-routine means the write is an EXPORT for later routines
           (parameter initialization is the ubiquitous case) -- its lifetime extends past this
           routine, so it must keep dedicated bytes. *)
        && node.read_by_other
        && (not (Tn.Placements.is_observed ctx.placements tn))
        && (not (Host_inits.mem tn))
        && (not (Option.exists routine.merge_node ~f:(Tn.equal tn)))
        && not (Hash_set.mem (Lazy.force replay_buffers) tn)

(* Phase B v1 execution anchoring (interval-analysis proposal, binding constraint 3): every tensor
   node written by compiled code has its bounds candidate pinned to top at lowering time, BEFORE any
   interval consultation, so guard folds only ever rely on host-initialized, never-device-written
   data -- sidestepping the writer-runs-never/-later/-repeatedly hazards and read-modify-write
   cycles wholesale. Pinning a node whose bounds a previously-compiled reader already settled (to a
   non-top interval) raises, as required: that reader's generated code discharged an in-range guard
   the new writer could invalidate. Walks the unoptimized code so writes that later become virtual
   are included (conservative). *)
let rec pin_device_written_bounds (llc : t) : unit =
  Option.iter (direct_write llc) ~f:(Tn.pin_bounds_top ~what:"compiled device write");
  fold_stmt_children
    ~stmt:(fun () c -> pin_device_written_bounds c)
    ~scalar:(fun () s -> pin_scalar_written_bounds s)
    ~init:() llc

and pin_scalar_written_bounds (llsc : scalar_t) : unit =
  fold_scalar_children
    ~stmt:(fun () c -> pin_device_written_bounds c)
    ~scalar:(fun () s -> pin_scalar_written_bounds s)
    ~init:() llsc

(* The [inline_complex_computations] read-modify-write exemption over access records: a read at its
   enclosing statement's write position (same {!Ll_tracing.For_low_level.same_position} map as the
   write the read is subordinate to — [a_stmt_write] — whichever nodes are involved) is a self-read
   of the statement's own store, not a visit — exactly the reads the retired concrete tracer never
   recorded. A dynamic coordinate is a position only when read and write share it: a gather inside a
   static write, a static read inside a scatter, or a gather of another runtime row than the
   scatter's records no [a_stmt_write], and is never exempt (gh-ocannl-1244). Statement
   subordination, not program-path matching: an [If] condition's read shares its path with the
   guarded body's write but executes before it, so it is never exempt. Shared by
   {!reads_covered_query} and {!read_multiplicity_query} — but the two consumers read it differently
   (gh-ocannl-618): for per-cell visit counting the exemption is always right (the statement's own
   store is not a visit), while for the routine INTERFACE it is not a coverage fact — the cells an
   exempt read touches still carry their incoming values unless a prior write definitely covers
   them, so the coverage query reports exemption-dependent coverage as its own verdict rather than
   folding it into [`Covered]. *)
let rmw_exempt ~statics_set (r : _ Affine.access) =
  (virtualize_settings ()).inline_complex_computations
  && Option.exists r.Affine.a_stmt_write ~f:(fun w ->
      (* [a_stmt_write] is recorded only where the read's dynamic coordinate agrees with the write's
         ({!stmt_write_for_read}), so a dynamic read's own slot is the agreed row on both sides — a
         placeholder in each map, compared by neither. *)
      same_position ?dyn_axis:r.a_dyn_axis ~statics_set w r.a_map)

(* Whether every [If] guard enclosing [write] also encloses [read]: the write's path prefix up to
   its LAST [Body] component is a prefix of the read's path, so whenever the read executes, every
   guard admitting the write held (review round 8). Positional before-ness is the coverage query's
   separate job. *)
let write_guards_dominate ~(write : Tn.t Affine.access) ~(read : Tn.t Affine.access) : bool =
  match
    List.foldi write.Affine.a_path ~init:None ~f:(fun i acc comp ->
        match comp with Affine.Body -> Some i | _ -> acc)
  with
  | None -> true
  | Some i ->
      let prefix = List.take write.Affine.a_path (i + 1) in
      List.is_prefix read.Affine.a_path ~prefix ~equal:Affine.equal_path_comp

(* gh-494 waypoint 2 / gh-554: the read-before-write fact of the retired concrete-index tracer (its
   [Recurrent] classification), computed as containment queries — every read covered by prior
   writes. The tracer's semantics is mirrored: [If] guards are taken (guarded writes count as
   assignments, as the tracer traced [If] bodies unconditionally); a read at the enclosing
   statement's write position is exempt ({!rmw_exempt}); and static symbols are universalized over
   their declared ranges — the query is exact where the tracer sampled (loops truncated at the
   retired [virtualize_max_tracing_dim], statics pinned to 0).

   [affine_accesses] is not exhaustive on [Staged_compilation] (opaque), so in its presence the
   verdicts describe the visible accesses only — the same blindness the tracer had: a write hidden
   in staged code makes the query decline coverage (pessimize — the safe direction), a hidden read
   is invisible to both analyses. A node without affine accesses is vacuously covered
   ([affine_accesses] and [trace_node_facts] walk the same tree, so such a node has no traced reads
   either). *)
let reads_covered_query ?(guards_dominate = false) (static_indices : Indexing.static_symbol list)
    (accs : Tn.t Affine.access list) :
    Tn.t -> [ `Covered | `Covered_rmw_exempt of string | `Unknown of string ] =
  let by_tn = Hashtbl.create (module Tn) in
  List.iter accs ~f:(fun a -> Hashtbl.add_multi by_tn ~key:a.Affine.a_tn ~data:a);
  let statics_set = Indexing.statics_set static_indices in
  let static_range = static_bounds static_indices in
  (* The three-way verdict is the gh-ocannl-618 split, decided in one pass: [`Covered] holds without
     leaning on the read-modify-write exemption; [`Covered_rmw_exempt] means the only uncovered
     reads are {!rmw_exempt} ones — covered for the tracer-mirroring placement and multiplicity
     consumers, NOT covered for the routine interface ([read_before_write]), where a same-position
     read is a genuine read-modify-write whose cells require their entry values unless a prior
     definite write covers them (review round 6 of the gh-610/611 PR established this reading for
     spliced reads; the raw-side split followed). A strictly-uncovered read dominates an
     exemption-dependent one. *)
  fun tn ->
    match Hashtbl.find by_tn tn with
    | None -> `Covered
    | Some accs ->
        let accs = List.rev accs in
        let writes = List.filter accs ~f:(fun a -> a.Affine.a_write) in
        let exempt_witness = ref None in
        let rec go = function
          | [] -> ( match !exempt_witness with None -> `Covered | Some w -> `Covered_rmw_exempt w)
          | r :: rest when r.Affine.a_write -> go rest
          | r :: rest -> (
              let writes =
                if guards_dominate then
                  List.filter writes ~f:(fun w ->
                      (not w.Affine.a_guarded) || write_guards_dominate ~write:w ~read:r)
                else writes
              in
              match
                Affine.read_covered_before ~static_range ~dims:(Lazy.force tn.Tn.dims) ~read:r
                  ~writes ()
              with
              | `Covered -> go rest
              | `Unknown w when rmw_exempt ~statics_set r ->
                  if Option.is_none !exempt_witness then exempt_witness := Some w;
                  go rest
              | `Unknown w -> `Unknown w)
        in
        go accs

(* gh-554: per-cell read multiplicity upper bound — the abstract replacement for the retired
   tracer's sampled per-cell visit counts ([Visits i > max_visits]). A read site's own per-cell
   contribution is bounded by {!Affine.fiber_cardinality_ub} over its loop box; sites that can touch
   a common cell ({!Affine.may_touch_same_cell}) can stack, so a cell's total is bounded by a site's
   own bound plus the bounds of every site overlapping it — maximized over sites. Exemptions mirror
   the tracer: reads at the enclosing statement's write position are skipped ({!rmw_exempt});
   dynamic reads are skipped like the tracer's defensive [Get_dynamic] arm (the construct postdates
   this analysis); guarded reads count (guards-taken). The bound over-approximates where the engine
   cannot prove per-site exactness or pairwise disjointness — erring toward materialization, the
   safe direction for the visit cap. [None] exceeds even a cap of [Int.max_value]. *)
let read_multiplicity_query (static_indices : Indexing.static_symbol list)
    (accs : Tn.t Affine.access list) : Tn.t -> int option =
  let statics_set = Indexing.statics_set static_indices in
  let static_range = static_bounds static_indices in
  let exempt = rmw_exempt ~statics_set in
  let reads_by_tn = Hashtbl.create (module Tn) in
  List.iter accs ~f:(fun a ->
      if (not a.Affine.a_write) && Option.is_none a.a_dyn_axis && not (exempt a) then
        Hashtbl.add_multi reads_by_tn ~key:a.a_tn ~data:a);
  fun tn ->
    match Hashtbl.find reads_by_tn tn with
    | None -> Some 0
    | Some sites -> (
        let exception Overflow in
        let checked = function Some n -> n | None -> Stdlib.raise_notrace Overflow in
        try
          let sites = Array.of_list sites in
          let bounds =
            Array.map sites ~f:(fun a ->
                let domain =
                  List.map (Affine.Loop_chain.to_alist a.Affine.a_loops) ~f:(fun (s, (lo, hi)) ->
                      (s, checked (checked_loop_width lo hi)))
                in
                match Affine.fiber_cardinality_ub ~domain a.a_map with
                | `Exact n | `At_most n -> n
                | `Unknown -> Stdlib.raise_notrace Overflow)
          in
          Some
            (Array.foldi sites ~init:0 ~f:(fun i acc a ->
                 let total =
                   Array.foldi sites ~init:bounds.(i) ~f:(fun j acc' b ->
                       if
                         j = i
                         || not
                              (Affine.may_touch_same_cell ~static_range
                                 ~dims:(Lazy.force tn.Tn.dims) a b)
                       then acc'
                       else checked (Indexing.Checked.Int.add acc' bounds.(j)))
                 in
                 max acc total))
        with Overflow -> None)

(* An access under a dead loop ([to_ < from_]: the body never executes) never happens: drop it from
   the metric views, like the retired tracer, which never enumerated such loops — a dead write must
   not supply coverage and a dead read must not demand it or count as a visit. *)
let drop_dead_loop_accesses (accs : Tn.t Affine.access list) : Tn.t Affine.access list =
  List.filter accs ~f:(fun a -> Affine.loops_live a.Affine.a_loops)

(* The same convention for the effect rows of {!affine_relations}. *)
let drop_dead_loop_effects (effs : Tn.t Affine.statement_effect list) :
    Tn.t Affine.statement_effect list =
  List.filter effs ~f:(fun e -> Affine.loops_live e.Affine.e_loops)

(** gh-ocannl-616: whether every read of a node in this routine can be served from footprint-scoped
    scratch — a fresh routine-private node shaped like the READER's iteration box (one axis per
    enclosing loop the read's index vector mentions), filled by a prologue instantiating the node's
    stored template at the read's indices over that box — right after the producer's last top-level
    write for a local producer, ahead of the reader's statement for an inherited template — with the
    read rewritten to the scratch cell. The payload of [Footprint_cells] is the total scratch cell
    count over the read sites — equally the number of template instantiations the prologues perform
    — which the policy weighs against the node's element count: the footprint form is strictly
    cheaper than a full-domain materialization exactly when the readers touch a proper sub-image (a
    diagonal, a slice, a single cell read under a loop the index does not mention).

    A read qualifies when its index vector mentions only zero-based enclosing loops and static
    indices (the scratch box is those loops' box), it is unguarded and statically indexed (the
    prologue replays the instantiation over the whole box, unconditionally: a guard the read sits
    under — a symbolic-extent or clamped-window guard — could be what keeps an instance legal, the
    gh-651 lesson), and its top-level statement writes no node but the reader's own target: the
    prologue is hoisted ahead of that statement, so a write inside it — a shared-loop sibling —
    could be one the template depends on. A read inside the node's own setter statement is a
    read-modify-write self-read, part of the template rather than a read site. *)
type footprint_eligibility =
  | Footprint_cells of { cells : int; per_cell : int; readers : Set.M(Tn).t }
      (** [cells]: the scratch cells over the read sites — the instantiations the prologues perform,
          what the policy weighs against the node's element count; [per_cell]: those instantiations
          per distinct read cell, the sum over the sites of their read map's fiber cardinality (1
          for an injective site) — the same per-cell basis the inlined reading's multiplicity is on,
          so the two readings price alike; [readers]: the nodes the readers' statements write — what
          a template must not read, for a form whose prologue runs ahead of the reader rather than
          at the producer. *)
  | Not_footprintable of string
[@@deriving sexp_of]

(* A top-level statement's identity in an access path ({!Affine.stmt_head}): [None] is the routine's
   one statement when its root is not a sequence, ordered before every [Some] (gh-ocannl-1451). *)
module Stmt_key = struct
  type t = int option [@@deriving compare, sexp_of, hash]

  include Comparator.Make (struct
    type nonrec t = t

    let compare = compare
    let sexp_of_t = sexp_of_t
  end)
end

let footprint_eligibility_query (static_indices : Indexing.static_symbol list)
    (accs : Tn.t Affine.access list) (effs : Tn.t Affine.statement_effect list) :
    Tn.t -> footprint_eligibility =
  let statics_set = Indexing.statics_set static_indices in
  (* The top-level statements (indexed as the access paths index them) carrying any effect —
     [effectful] — and those carrying a LOCAL effect — [local_effects]: a [Set_local] between two of
     a producer's components is a snapshot hazard exactly like a tensor write there. Both are
     queries over the routine's relations (gh-ocannl-1016), which the caller passes with dead loops
     dropped: a dead loop has no effect, and a local write inside the producer's own statement is a
     hazard too — the template replays it from the local's state at the prologue, not from the value
     the materialized producer saw at each iteration. Only STATEMENT-level effects count: a
     [Local_scope] body's rows sit under its [Arg] path, and what such a body writes is either a
     tensor (a write access, counted by [writers_by_stmt] below) or a scope-private local no
     template outside the scope can read. *)
  let effectful, local_effects =
    let statement_level path = not (Affine.in_scope_body path) in
    let empty = Set.empty (module Stmt_key) in
    let from_writes =
      List.fold accs ~init:empty ~f:(fun eff (a : _ Affine.access) ->
          if a.a_write && statement_level a.a_path then Set.add eff (Affine.stmt_head a.a_path)
          else eff)
    in
    List.fold effs ~init:(from_writes, empty) ~f:(fun (eff, loc) (e : _ Affine.statement_effect) ->
        let s = Affine.stmt_head e.e_path in
        if not (statement_level e.e_path) then (eff, loc)
        else
          match e.e_kind with
          | Affine.Local_write _ | Affine.Local_declare _ -> (Set.add eff s, Set.add loc s)
          | Affine.Barrier | Affine.Staged | Affine.Mma -> (Set.add eff s, loc)
          (* A scope occurrence is no effect of its own (its body's rows are), and a merge-buffer or
             local read changes nothing. *)
          | Affine.Scope_body | Affine.Merge_read _ | Affine.Local_read _ -> (eff, loc))
  in
  let reads_by_tn = Hashtbl.create (module Tn) in
  let writes_by_tn = Hashtbl.create (module Tn) in
  let writers_by_stmt = Hashtbl.create (module Stmt_key) in
  List.iter accs ~f:(fun a ->
      if a.Affine.a_write then (
        Hashtbl.add_multi writes_by_tn ~key:a.a_tn ~data:a;
        Hashtbl.update writers_by_stmt (Affine.stmt_head a.a_path) ~f:(fun s ->
            Set.add (Option.value s ~default:(Set.empty (module Tn))) a.a_tn))
      else Hashtbl.add_multi reads_by_tn ~key:a.a_tn ~data:a);
  let symbols_of (idx : Indexing.axis_index) =
    match idx with
    | Indexing.Iterator s -> Ok [ s ]
    | Indexing.Affine { symbols; _ } -> Ok (List.map symbols ~f:snd)
    | Indexing.Fixed_idx _ -> Ok []
    | Indexing.Sub_axis -> Error "sub-axis index position"
    | Indexing.Concat _ -> Error "concatenated index position"
  in
  fun tn ->
    let own_writes = Hashtbl.find writes_by_tn tn |> Option.value ~default:[] in
    (* A read under a SCALAR gate — a [Where] arm, a gated binary operand ([a_gated]; [a_guarded] is
       the [If] statement) — short-circuits, while the prologue instantiates the template
       unconditionally over the whole box, where the gate may be exactly what kept an instance in
       range. Node-wide: any gated read of the node declines it, a self-read inside the producer's
       own statement included. *)
    let gated_node =
      Hashtbl.find reads_by_tn tn |> Option.value ~default:[]
      |> List.exists ~f:(fun (a : _ Affine.access) -> a.a_gated)
    in
    (* The prologue of a LOCAL producer runs right after the producer's last top-level statement —
       the position the materialized producer would have run at, so the scratch snapshots exactly
       what its buffer would have held — which a reader placed earlier could not see. *)
    (* [None] when the producer writes nothing here -- distinct from a headless statement's [None]
       key, which is a statement like any other (the routine's only one). *)
    let own_span =
      match List.map own_writes ~f:(fun w -> Affine.stmt_head w.Affine.a_path) with
      | [] -> None
      | h :: rest ->
          Some
            (List.fold rest ~init:(h, h) ~f:(fun (lo, hi) s ->
                 ( (if Stmt_key.compare s lo < 0 then s else lo),
                   if Stmt_key.compare s hi > 0 then s else hi )))
    in
    (* Between the producer's first and last top-level write statements, inclusive, every statement
       either writes exactly the producer or has no effect at all: the prologue replays every stored
       component after the last write, so anything mutated in that span — a shared loop's sibling
       write after the producer, a tensor or a LOCAL written between two accumulating components —
       would reach components the materialized execution ran before the mutation. *)
    let producer_span_clean =
      match own_span with
      | None -> true
      | Some (own_first, own_last) ->
          Set.for_all effectful ~f:(fun s ->
              Stmt_key.compare s own_first < 0
              || Stmt_key.compare s own_last > 0
              || (not (Set.mem local_effects s))
                 && Set.equal
                      (Hashtbl.find writers_by_stmt s
                      |> Option.value ~default:(Set.empty (module Tn)))
                      (Set.singleton (module Tn) tn))
    in
    let site (a : _ Affine.access) =
      if List.exists own_writes ~f:(fun w -> Affine.same_statement w.Affine.a_path a.a_path) then
        Ok (0, 0, Set.empty (module Tn))
      else if Option.is_some a.a_dyn_axis then Error "dynamically indexed read"
      else if a.a_guarded then Error "guarded read"
      else if gated_node then Error "read under a scalar gate"
      else if Set.mem local_effects (Affine.stmt_head a.a_path) then
        (* An inherited template's prologue runs ahead of the reader's statement: a local that
           statement writes before the read would be seen by the prologue as it was, by the inlined
           read as updated. *)
        Error "reader statement writes a local"
      else if
        Option.exists own_span ~f:(fun (_, own_last) ->
            Stmt_key.compare (Affine.stmt_head a.a_path) own_last <= 0)
      then Error "reader precedes the producer's last write"
      else if not producer_span_clean then
        Error "another node is written between the producer's first and last writes"
      else
        let writers =
          Hashtbl.find writers_by_stmt (Affine.stmt_head a.a_path)
          |> Option.value ~default:(Set.empty (module Tn))
        in
        if Set.length writers <> 1 || Set.mem writers tn then
          Error "reader statement writes more than its own target"
        else
          match Indexing.Index_vec.to_list a.a_map |> List.map ~f:symbols_of |> Result.all with
          | Error _ as e -> e
          | Ok syms ->
              let syms =
                List.concat syms
                |> List.filter ~f:(fun s -> not (Set.mem statics_set s))
                |> Set.of_list (module Indexing.Symbol)
              in
              (* Every symbol of this scratch box occurs in the read map, so its absent-symbol
                 product (the per-cell charge) is one. Decline a box we cannot size. *)
              Result.map ~f:(fun cells -> (cells, 1, writers))
              @@ Set.fold_result syms ~init:1 ~f:(fun cells s ->
                  match Affine.Loop_chain.find a.a_loops s with
                  | Some (0, hi) ->
                      Option.bind (checked_loop_width 0 hi) ~f:(Indexing.Checked.Int.mul cells)
                      |> Result.of_option ~error:"scratch cell count overflows int"
                  | Some _ -> Error "enclosing loop is not zero-based"
                  | None -> Error "index symbol bound by no enclosing loop")
    in
    match Hashtbl.find reads_by_tn tn with
    | None -> Not_footprintable "no read of the node"
    | Some sites -> (
        match
          List.fold_result sites
            ~init:(0, 0, Set.empty (module Tn))
            ~f:(fun (cells, per_cell, readers) a ->
              Result.bind (site a) ~f:(fun (c, f, w) ->
                  match Indexing.Checked.Int.add cells c with
                  | None -> Error "scratch cell count overflows int"
                  | Some total -> Ok (total, per_cell + f, Set.union readers w)))
        with
        | Ok (0, _, _) -> Not_footprintable "only read-modify-write self-reads"
        | Ok (cells, per_cell, readers) -> Footprint_cells { cells; per_cell; readers }
        | Error reason -> Not_footprintable reason)

(* gh-ocannl-616, the gh-573 corner: the facts the caps consult about a LOCAL producer, read off a
   stored template instead — a node an earlier routine of the lineage committed [Virtual] has no
   setter in this routine, so [trace_node_facts] recorded none. The reduction extent is the same
   fiber cardinality the tracer computes at a setter (the product of the widths of the template's
   loops the setter's index vector does not mention), and complexity the same [is_complex_comp]. *)
let template_facts (traced_store : traced_store) ~self (at : Indexing.Index_vec.t option) (body : t)
    : int * bool =
  let is_scalar_constexpr tn =
    Option.exists (Map.find traced_store tn) ~f:(fun t -> t.is_scalar_constexpr)
  in
  let is_accessing tn = Option.exists (Map.find traced_store tn) ~f:(fun t -> t.is_accessing) in
  let is_complex tn = Option.exists (Map.find traced_store tn) ~f:(fun t -> t.is_complex) in
  fold_statement_positions ~init:(1, false) body ~statement:(fun ctx (extent, complex) stmt ->
      match stmt with
      | Set { tn; idcs; llsc; _ } when Tn.equal tn self -> (
          match at with
          | Some at when not ([%equal: Indexing.Index_vec.t] at idcs) ->
              Access_fold.Continue (extent, complex)
          | _ ->
              let ranges = binder_widths ctx in
              let extent =
                match Affine.fiber_cardinality ~domain:(Map.to_alist ranges) idcs with
                | `Exact n | `At_least n -> max extent n
              in
              Access_fold.Continue
                ( extent,
                  complex || is_complex_comp ~is_scalar_constexpr ~is_accessing ~is_complex llsc ))
      | _ -> Access_fold.Continue (extent, complex))

(* gh-ocannl-616: the materialized nodes a stored template reads once instantiated — its own reads,
   through the templates of the virtual nodes it reads (spliced at instantiation). What a consumer
   routine's footprint prologue, which runs ahead of the reader's statement, must not find written
   by that statement. *)
let template_leaves (optim_ctx : optimize_ctx) (tn : Tn.t) : Set.M(Tnode).t =
  let plc = optim_ctx.placements in
  (* The body's live reads (gh-ocannl-1016: the read accesses of its relations — gated operands
     included, discarded projection operands and dead loops not), minus [self]'s own. *)
  let reads ~self body =
    List.fold (affine_accesses body)
      ~init:(Set.empty (module Tnode))
      ~f:(fun acc (a : _ Affine.access) ->
        if a.a_write || Tn.equal a.a_tn self || not (Affine.loops_live a.a_loops) then acc
        else Set.add acc a.a_tn)
  in
  let visited = Hash_set.create (module Tnode) in
  let rec go acc tn =
    if Hash_set.mem visited tn then acc
    else (
      Hash_set.add visited tn;
      match Map.find optim_ctx.computations tn with
      | None -> Set.add acc tn
      | Some comps ->
          List.fold comps ~init:acc ~f:(fun acc (_, body) ->
              Set.fold (reads ~self:tn body) ~init:acc ~f:(fun acc p ->
                  if Tn.Placements.known_virtual plc p then go acc p else Set.add acc p)))
  in
  go (Set.empty (module Tnode)) tn

(* gh-ocannl-1777: each node's first buffer access in [llc], in {!iter_buffer_accesses}' walk order
   (a statement's write before its reads), numbered from 0 -- a key the program fixes. A node's uid
   is fixed by when it was built: the same program built in another order (hand-built IR, or
   independent subterms constructed in a different sequence) would otherwise hand its equal-cost
   decisions to whichever node happened to be built first. *)
let first_access_positions (llc : t) : (Tn.t, int) Hashtbl.t =
  let first = Hashtbl.create (module Tnode) in
  iter_buffer_accesses llc
    ~on_opaque:(fun () -> ())
    ~touch:(fun tn ->
      if not (Hashtbl.mem first tn) then Hashtbl.set first ~key:tn ~data:(Hashtbl.length first));
  first

(* Program order over [first_access_positions]: nodes the code touches in access order, then the
   rest. A flip candidate is a node the raw code writes, or a footprint-scoped node it reads, so it
   has a position; the identity fallback only keeps the order total for anything else -- two store
   entries the code never accesses, which it lists in the order they were created in
   (gh-ocannl-1974: nothing in the program orders them). Not by label: labels are display, not
   identity (gh-ocannl-1783). *)
let compare_program_order positions a b =
  match (Hashtbl.find positions a, Hashtbl.find positions b) with
  | Some pa, Some pb -> Int.compare pa pb
  | Some _, None -> -1
  | None, Some _ -> 1
  | None, None -> Tn.compare a b

(* gh-ocannl-2051: the layout planners' input order -- program order over the routine's RAW code,
   which every schedule-transform copy inherits, so every record the scorer or the allocator lays
   out derives the same order (see the interface). *)
let layout_order (o : _ optimized_over) =
  let positions = first_access_positions o.source in
  compare_program_order positions

(* gh-ocannl-1011: the symbols and scope ids pricing mints. Negative, so never one the counters
   generated code is numbered by ([Indexing.get_symbol], [get_scope]) hands out, and never reset, so
   no two pricing instantiations share one. *)
let pricing_counter = ref 0

let pricing_symbol () =
  Int.decr pricing_counter;
  Indexing.Symbol !pricing_counter

let pricing_scope tn =
  Int.decr pricing_counter;
  { tn; scope_id = !pricing_counter }

(* A guarded update still visits every retained iteration. Divide the remaining budget down the nest
   so its inclusive loop widths and their product cannot overflow. *)
let rec replay_exceeds_reduction_cap budget = function
  | For_loop { from_; to_; body; _ } when from_ <= to_ ->
      let span = Int64.(of_int to_ - of_int from_) in
      let budget =
        if Int64.compare span (Int64.of_int budget) >= 0 then 0
        else budget / (Int64.to_int_exn span + 1)
      in
      replay_exceeds_reduction_cap budget body
  | Seq (a, b) -> replay_exceeds_reduction_cap budget a || replay_exceeds_reduction_cap budget b
  | Set_local _ -> budget = 0
  | _ -> false

(* gh-ocannl-2371: price a single, unconditional affine scatter with at most a whole-node
   initialization before it. Replays of a producer overwritten later can preserve an earlier value
   in a captured consumer, so leave multiple writes to the ordinary placement policy. A dummy setter
   gives the real binder the same write map and loop box without making a template or depending on
   which operands the placement walk will inline. *)
let affine_replay_cap_query ~static_indices ~live_accesses (accesses : Tn.t Affine.access list) =
  let ordinary_scatter (a : _ Affine.access) =
    a.a_write && (not a.a_whole) && (not a.a_vec_last) && Option.is_none a.a_dyn_axis
    && (not a.a_guarded)
    && List.for_all a.a_path ~f:(function Affine.Stmt _ | Write -> true | _ -> false)
    && Indexing.Index_vec.exists a.a_map ~f:(function
      | Indexing.Affine { symbols = _ :: _ :: _; _ } -> true
      | _ -> false)
  in
  let candidates = Hash_set.create (module Tnode) in
  List.iter accesses ~f:(fun a -> if ordinary_scatter a then Hash_set.add candidates a.a_tn);
  let sites =
    lazy
      (List.fold (Lazy.force live_accesses)
         ~init:(Hashtbl.create (module Tnode))
         ~f:(fun sites (a : _ Affine.access) ->
           if Hash_set.mem candidates a.a_tn then Hashtbl.add_multi sites ~key:a.a_tn ~data:a;
           sites))
  in
  let before (a : _ Affine.access) (b : _ Affine.access) =
    List.compare Affine.compare_path_comp a.a_path b.a_path < 0
  in
  let price ~cap ~reads tn (write : _ Affine.access) =
    let loops = Affine.Loop_chain.to_alist write.a_loops in
    let widths =
      Option.all
        (List.map loops ~f:(fun (s, (lo, hi)) ->
             Option.map (checked_loop_width lo hi) ~f:(fun width -> (s, width))))
    in
    Option.exists widths ~f:(fun widths ->
        let symbol_range s =
          List.Assoc.find widths s ~equal:Indexing.equal_symbol |> Option.value ~default:1
        in
        Indexing.Index_vec.affine_injective ~symbol_range write.a_map)
    &&
    let body =
      List.fold_right loops
        ~init:(Set { tn; idcs = write.a_map; llsc = Constant 1.; debug = "" })
        ~f:(fun (index, (from_, to_)) body -> For_loop { index; from_; to_; body; axis = Serial })
    in
    let placements = Tn.Placements.empty in
    List.exists reads ~f:(fun (read : _ Affine.access) ->
        Option.is_none read.a_dyn_axis
        && (not
              (Option.equal Int.equal (Affine.stmt_head write.a_path) (Affine.stmt_head read.a_path)))
        && before write read
        &&
        match
          instantiate_computations ~fresh_symbol:pricing_symbol ~placements
            ~call_range:(Affine.Loop_chain.find read.a_loops)
            ~coverage_exempt:false ~id:(pricing_scope tn) tn
            [ (Some write.a_map, body) ]
            static_indices read.a_map
        with
        | Ok { body = replay; _ } -> replay_exceeds_reduction_cap cap replay
        | Error _ -> false)
  in
  fun ~cap tn ->
    Hash_set.mem candidates tn
    &&
    let writes, reads =
      List.partition_tf
        (Hashtbl.find_multi (Lazy.force sites) tn)
        ~f:(fun (a : _ Affine.access) -> a.a_write)
    in
    match List.partition_tf writes ~f:(fun a -> a.a_whole) with
    | [], [ write ] when ordinary_scatter write -> price ~cap ~reads tn write
    | [ init ], [ write ]
      when ordinary_scatter write
           && Affine.Loop_chain.is_empty init.a_loops
           && (not init.a_guarded) && before init write ->
        price ~cap ~reads tn write
    | _ -> false

let is_cap_provenance : Tn.provenance -> bool = function
  | Visit_cap | Inline_reduction_cap | Inline_fanin_cap -> true
  | Observed_reader_reads_local | Read_before_write | Scope_local | Surviving_read | Rejected _
  | Site _ | Refined _ ->
      false

(* Total rather than defaulting through a wildcard, so a new cap has to say its key here. *)
let cap_provenance_setting : Tn.provenance -> string option = function
  | Visit_cap -> Some "virtualize_max_visits"
  | Inline_reduction_cap -> Some "virtualize_max_inline_reduction"
  | Inline_fanin_cap -> Some "virtualize_max_inline_fanin"
  | Observed_reader_reads_local | Read_before_write | Scope_local | Surviving_read | Rejected _
  | Site _ | Refined _ ->
      None

(* Generic Tarjan strongly connected components over a node-keyed graph, returning components
   dependencies first. [roots] fixes the outer traversal order. *)
let tarjan_scc (type a) (module M : Hashtbl.Key.S with type t = a) ~(roots : a list)
    ~(iter_neighbors : a -> f:(a -> unit) -> unit) : a list list =
  let index = Hashtbl.create (module M) in
  let on_stack = Hash_set.create (module M) in
  let stack = ref [] and finished = ref [] in
  let rec visit node =
    let i = Hashtbl.length index in
    Hashtbl.set index ~key:node ~data:i;
    Hash_set.add on_stack node;
    stack := node :: !stack;
    let low = ref i in
    iter_neighbors node ~f:(fun next ->
        match Hashtbl.find index next with
        | None -> low := Int.min !low (visit next)
        | Some j -> if Hash_set.mem on_stack next then low := Int.min !low j);
    (if !low = i then
       let rec pop members =
         match !stack with
         | [] -> assert false
         | top :: rest ->
             stack := rest;
             Hash_set.remove on_stack top;
             if M.compare top node = 0 then top :: members else pop (top :: members)
       in
       finished := pop [] :: !finished);
    !low
  in
  List.iter roots ~f:(fun node -> if not (Hashtbl.mem index node) then ignore (visit node : int));
  List.rev !finished

(* gh-ocannl-2171: whether a test hits a fan-in tie or a narrower alternative is a grep of this
   line. *)
let log_fanin_alternatives ~entered ~groups tn ~alts ~fanin ~capped =
  (* gh-ocannl-2196: the inlined contributors an evaluation reads at several sites, with the most
     sites any one level reads each at (a materialized one counts once, however many sites read
     it). *)
  let multi =
    let rec go m c =
      let m =
        Map.fold c.sites ~init:m ~f:(fun ~key ~data m ->
            (* An iterated site reads every alternative: ranked above any count. *)
            let k =
              if Set.exists data ~f:(function Read_site.Iterated _ -> true | _ -> false) then
                Int.max_value
              else Set.length data
            in
            if k < 2 || not (entered key) then m
            else Map.update m key ~f:(function None -> k | Some k' -> max k k'))
      in
      List.fold c.selects ~init:m ~f:(fun m s -> List.fold s.arms ~init:m ~f:go)
    in
    List.fold groups ~init:(Map.empty (module Tnode)) ~f:(fun m g -> List.fold g ~init:m ~f:go)
  in
  (* gh-ocannl-2228: the most setters one read replays in sequence. *)
  let sequenced = List.fold groups ~init:1 ~f:(fun k g -> Int.max k (List.length g)) in
  if List.length alts > 1 || sequenced > 1 || not (Map.is_empty multi) then
    Stdio.eprintf "fan-in alternatives: %a keeps %d (own charge %d%s%s%s)\n%!" Tn.Debug_name.output
      (Tn.debug_name tn) (List.length alts) fanin
      (if capped then ", capped" else "")
      (if sequenced > 1 then Printf.sprintf ", sequenced setters %d" sequenced else "")
      (String.concat
         (List.map (Map.to_alist multi) ~f:(fun (q, k) ->
              if k = Int.max_value then
                Stdlib.Format.asprintf ", multi-site %a iterated" Tn.Debug_name.pp (Tn.debug_name q)
              else Stdlib.Format.asprintf ", multi-site %a x%d" Tn.Debug_name.pp (Tn.debug_name q) k)))

type placement_env = {
  mutable optim_ctx : optimize_ctx;
  traced_store : traced_store;
  read_multiplicity : (Tn.t -> int option) Lazy.t;
  footprint : (Tn.t -> footprint_eligibility) Lazy.t;
  footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t;
  tentative_constexpr : Tn.t Hash_set.t;
  reduction_cap : int;
  footprint_on : bool;
}

(* Unboxed stage tokens enforcing the placement stage order at compile time.

   Stage 1 ([decide_per_node_caps]) classifies local caps, explicit preferences, scalar constexprs,
   read-only inputs and read-before-write nodes.

   Stage 2 ([land_inherited_footprints]) requires [per_node_caps_done]: it checks explicit
   [footprint_scoped] entries recorded by stage 1; [template_facts] is strictly read-only on
   [traced_store].

   Stage 3 ([guard_transitive_fanin]) requires [inherited_footprints_done]: its graph boundary stops
   at nodes materialized or landed on cap-backed footprints by stage 1 and respects tentative
   constexprs and [footprint_scoped] entries. *)
type per_node_caps_done = Per_node_caps_done of placement_env [@@unboxed]
type inherited_footprints_done = Inherited_footprints_done of placement_env [@@unboxed]

(* The pass's own cell: a node is decided on the placements the nodes before it left. *)
let decide_place (env : placement_env) tn mode provenance =
  env.optim_ctx <- place env.optim_ctx tn mode provenance

let exceeds_reduction_cap env extent = env.reduction_cap >= 0 && extent > env.reduction_cap

let subject_to_visit_cap ~is_complex =
  is_complex || not (virtualize_settings ()).inline_simple_computations

let exceeds_visit_cap multiplicity tn =
  match (Lazy.force multiplicity) tn with
  | None -> true
  | Some n -> n > (virtualize_settings ()).max_visits

(* gh-ocannl-1735: whether the per-node heuristics still have [tn] to decide -- an unspecified
   placement that is not a scalar constexpr awaiting its deferred commitment. *)
let placement_undecided env tn =
  Option.is_none (Tn.Placements.get env.optim_ctx.placements tn)
  && not (Hash_set.mem env.tentative_constexpr tn)

(* gh-ocannl-616: whether the footprint form is open to the node, and whether it beats a full
   materialization — fewer template instantiations and fewer scratch cells than the node has
   elements, the count comparison the caps' own verdict ("recompute is too expensive") reduces the
   profitability rule to: both forms pay the same per-instantiation cost. *)
let footprint_cells env tn =
  if env.footprint_on then
    match (Lazy.force env.footprint) tn with
    | Footprint_cells { cells; _ } -> Some cells
    | Not_footprintable _ -> None
  else None

(* An inherited node's prologue runs ahead of the reader's statement (there is no producer position
   to run at), so the reader's own write must not feed the template. *)
let inherited_readers_clear env tn =
  match (Lazy.force env.footprint) tn with
  | Footprint_cells { readers; _ } ->
      Set.is_empty (Set.inter readers (template_leaves env.optim_ctx tn))
  | Not_footprintable _ -> false

let footprint_profitable env tn =
  match footprint_cells env tn with Some c -> c < Tn.num_elems tn | None -> false

(* The cheaper landing spot of a cap (gh-ocannl-616): a LOCAL producer a cap would materialize whole
   is footprint-scoped instead when that is profitable — its placement is left undecided, so the
   virtualizer stores its template, and every read is served from scratch; the cap is remembered so
   a read the virtualizer cannot serve that way retracts to exactly the cap's materialization
   ([virtual_llc]). An inherited virtual node has no such retraction: its fallback is the inlining
   it would get anyway. *)
let land_on_cap env traced cap =
  let tn = traced.tn in
  if traced.has_assignment && footprint_profitable env tn then
    Hashtbl.set env.footprint_scoped ~key:tn ~data:(Some cap)
  else decide_place env tn Never_virtual cap

(* task-73617488: one-hot selector producers are exempt from the heuristic caps. The ordinary
   [virtual_llc]/[cleanup_virtual_llc] path will inline them so that [rewrite_one_hot_reductions]
   can fire at default [max_visits = 1]. gh-555: an explicit [Inline] decision
   ([inline_preferences]) is the same kind of exemption, searchable. *)
let cap_exempt (ctx : optimize_ctx) traced =
  (traced.prefers_virtual_one_hot && not traced.has_non_one_hot_setter)
  || Tn.Placements.is_inline_preferred ctx.placements traced.tn

let footprint_preferred (ctx : optimize_ctx) tn =
  (virtualize_settings ()).footprint_materialization
  && Tn.Placements.is_footprint_preferred ctx.placements tn
  && (Option.is_none (Tn.Placements.get ctx.placements tn)
     || (Tn.Placements.known_virtual ctx.placements tn && Map.mem ctx.computations tn))

let prefer_scalar_constexpr traced =
  (virtualize_settings ()).inline_scalar_constexprs && traced.is_scalar_constexpr

(* The same test before placement (visit roots) and after the reduction cap. A preferred scalar is
   still undecided in the placement table but already exempt from both caps. *)
let visit_cap_open (ctx : optimize_ctx) traced =
  subject_to_visit_cap ~is_complex:traced.is_complex
  && Option.is_none (Tn.Placements.get ctx.placements traced.tn)
  && not
       (prefer_scalar_constexpr traced || cap_exempt ctx traced || footprint_preferred ctx traced.tn)

(* Stage 1 of {!decide_placements}: per-node preferences, constexpr exemption, reduction and visit
   caps, read-only input classification, and read-before-write classification. *)
let decide_per_node_caps ~reads_covered ~affine_replay_cap
    ~(live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ]) (env : placement_env) :
    per_node_caps_done =
  let reduction_capped = env.reduction_cap >= 0 in
  (* gh-ocannl-1620: a node an earlier routine of the lineage placed as routine-local scratch
     ([Local] is only ever that routine's finalization decision). It has no incoming contents, so
     every read the routine EVALUATES must be covered by the routine's own earlier writes, and the
     raw reads [trace_node_facts] and the raw coverage verdicts see include arms the emit walk never
     evaluates (gh-ocannl-1469): its rules judge [live_local] -- the reads of {!live_view} and their
     strict coverage -- instead. A read the routine's writes cover executes on this routine's
     scratch; one they do not is refused here, ahead of the [Local -> On_device] promotion the
     read-before-write rule would otherwise attempt (an inconsistent transition). *)
  let routine_local tn = routine_local env.optim_ctx.placements tn in
  let refuse_uncovered_local tn =
    match live_local tn with
    | `Unread | `Covered -> ()
    | `Uncovered -> raise (Utils.User_error (inherited_local_read_rejection tn))
  in
  (* A committed observable writer has no placement fallback if its replay reaches a newly local
     buffer. Keep the whole routine on its existing policy when any such writer is present, since
     the replay cap runs before the transitive load analysis. *)
  let replay_cap_allowed =
    lazy
      (not
         (Map.exists env.traced_store ~f:(fun t ->
              t.has_assignment
              && Tn.Placements.is_observed_open env.optim_ctx.placements t.tn
              && Tn.Placements.known_virtual env.optim_ctx.placements t.tn)))
  in
  let traced_store =
    Map.fold env.traced_store ~init:env.traced_store ~f:(fun ~key:tn ~data:traced store ->
        (* Exemption-dependent coverage ([`Covered_rmw_exempt]) is NOT coverage here
           (gh-ocannl-793): its uncovered read is a statement reading its own store position before
           anything in the routine wrote it, i.e. the value the previous invocation left. Lowering
           emits that only from an accumulation that does not initialize -- [=:] reading its own
           lhs, [=+] and the other operators without the [=:] prefix -- since the initializing [=:+]
           family lowers to a plain store when injective and behind a neutral fill otherwise. Such a
           node is read-before-write, persistent state like an SGD momentum buffer, and virtualizing
           it would leave the read nothing to inline. *)
        let covered =
          lazy
            (match (Lazy.force reads_covered) tn with
            | `Covered -> true
            | `Covered_rmw_exempt _ | `Unknown _ -> false)
        in
        (* gh-ocannl-616: the explicit request for the footprint form, ahead of the caps — an
           undecided local producer, or an inherited virtual node with a stored template. The
           request exempts the node from the caps whether or not the form can serve its reads: where
           it cannot ([footprint_cells] declines, or an inherited template reads a reader's target),
           the node falls through to ordinary inlining, as [Context.decide_footprint] promises. *)
        let footprint_preferred = footprint_preferred env.optim_ctx tn in
        if
          footprint_preferred
          && Option.is_some (footprint_cells env tn)
          && (traced.has_assignment || inherited_readers_clear env tn)
        then Hashtbl.set env.footprint_scoped ~key:tn ~data:None;
        let cap_exempt = cap_exempt env.optim_ctx traced || footprint_preferred in
        (* gh-ocannl-1735: a constant scalar is PREFERRED virtual here, not committed. It is exempt
           from the heuristic caps below (and from the fan-in guard) exactly as a committed node
           would be, but it stays undecided through [virtual_llc], so a store-time or
           consumption-time refusal declines to materialization through the ordinary path instead of
           meeting a commitment it cannot retract ("already virtual"). The coverage rule still
           applies: a preference does not bypass legality. [specialize_proc] commits the survivors
           [40:scalar-constexpr] once the walk has asked every site. A node already committed
           [Virtual] (by declared intent or an earlier routine) needs no commitment. *)
        if
          prefer_scalar_constexpr traced
          && (not (Tn.Placements.known_non_virtual env.optim_ctx.placements tn))
          && (not (Tn.Placements.known_virtual env.optim_ctx.placements tn))
          && not (is_standalone_observed_zero env.optim_ctx.placements traced)
        then Hash_set.add env.tentative_constexpr tn;
        (* Recompute-cost guard: inlining a computation replays its reduction loops (loops enclosing
           a setter without appearing in its indices) at every read site, and the cost multiplies
           through chains of virtual consumers -- reads of the consumers replay the producer's
           reduction too. Cap the tolerated extent. One-hot selector producers are exempt like for
           the visit cap: they must stay virtual so [rewrite_one_hot_reductions] can fire (the
           rewrite itself removes the recompute cost). *)
        if traced.read_by_other && placement_undecided env tn && not cap_exempt then
          if exceeds_reduction_cap env traced.inline_reduction_extent then
            land_on_cap env traced Inline_reduction_cap
          else if
            reduction_capped && Lazy.force replay_cap_allowed
            && (Lazy.force affine_replay_cap) ~cap:env.reduction_cap tn
          then land_on_cap env traced Inline_reduction_cap;
        (* Visit cap (gh-554): the retired tracer's sampled per-cell counts, as an exact-or-upper
           cardinality bound; an uncovered read (the tracer's [Recurrent]) also trips the cap. *)
        if visit_cap_open env.optim_ctx traced then
          (* An uncovered read is an input's, whose buffer carries entry values no scratch can
             serve; only the multiplicity half of the cap has the footprint landing spot. *)
          if not (Lazy.force covered) then decide_place env tn Never_virtual Visit_cap
          else if exceeds_visit_cap env.read_multiplicity tn then land_on_cap env traced Visit_cap;
        let is_read_only_now = (not traced.zeroed_out) && not traced.has_assignment in
        if is_read_only_now then
          if
            (* The tensor node is read-only/recurrent for this computation, but maybe computed or
               specified as virtual by another routine (in this compilation lineage). However, if
               the placement is unspecified, we assume this will be the first computation involving
               the tensor node. *)
            Tn.Placements.mode_is_unspecified env.optim_ctx.placements tn
          then decide_place env tn On_device (Site "37:read-only-input")
          else if Tn.Placements.known_not_materialized env.optim_ctx.placements tn then (
            if
              (* A read-only node has no write to cover a read: any read the emitted code evaluates
                 is refused, and one only in a dead arm decides nothing (gh-ocannl-1620). *)
              routine_local tn
            then refuse_uncovered_local tn)
          else if Tn.Placements.known_non_virtual env.optim_ctx.placements tn then
            decide_place env tn On_device (Site "35:read-only-shared");
        let read_only = if is_read_only_now then true else traced.read_only in
        (* We allow sharing virtual nodes across routines. A node with an uncovered read (read
           before write within this routine — the tracer's [Recurrent]) must own a device buffer
           whose prior contents are preserved: it is an input of the routine. *)
        let read_before_write =
          if routine_local tn then (
            refuse_uncovered_local tn;
            traced.read_before_write)
          else if
            (not (Tn.Placements.known_virtual env.optim_ctx.placements tn))
            && not (Lazy.force covered)
          then (
            decide_place env tn On_device Read_before_write;
            true)
          else traced.read_before_write
        in
        if
          Bool.equal read_only traced.read_only
          && Bool.equal read_before_write traced.read_before_write
        then store
        else Map.set store ~key:tn ~data:{ traced with read_only; read_before_write })
  in
  Per_node_caps_done { env with traced_store }

(* Stage 2 of {!decide_placements}: inherited-footprint landing (gh-ocannl-616, the gh-573 corner).
   A node an earlier routine of the lineage committed [Virtual] has no setter here, so no cap can
   refuse its recompute — every read replays the stored template. Where the reads are footprintable
   and the caps' own thresholds, read off the template ([template_facts]) and this routine's reads,
   would have refused a local producer, the consumer lands the node on the footprint form itself.
   The reads stay inlined otherwise, and fall back to inlining if the virtualizer cannot serve a
   site — an inherited node has no materialization to retract to. The reduction and visit thresholds
   only: the fan-in guard below refuses local producers alone, and its accumulation for an inherited
   node is not consulted here. *)
let land_inherited_footprints (Per_node_caps_done env) : inherited_footprints_done =
  let plc = env.optim_ctx.placements in
  if env.footprint_on then
    Map.iter env.traced_store ~f:(fun traced ->
        let tn = traced.tn in
        if
          (not traced.has_assignment) && traced.read_by_other
          && (not (cap_exempt env.optim_ctx traced))
          && Tn.Placements.known_virtual plc tn
          && (not (Hashtbl.mem env.footprint_scoped tn))
          && footprint_profitable env tn && inherited_readers_clear env tn
        then
          match Map.find env.optim_ctx.computations tn with
          | None -> ()
          | Some comps ->
              let extent, complex =
                List.fold comps ~init:(1, false) ~f:(fun (extent, complex) (at, body) ->
                    let e, c = template_facts env.traced_store ~self:tn at body in
                    (max extent e, complex || c))
              in
              let refused =
                exceeds_reduction_cap env extent
                || subject_to_visit_cap ~is_complex:complex
                   && exceeds_visit_cap env.read_multiplicity tn
              in
              if refused then Hashtbl.set env.footprint_scoped ~key:tn ~data:None);
  Inherited_footprints_done env

(* Stage 3 of {!decide_placements}: transitive inline-fanin guard (gh-573) and observed-reader
   footprint guard (gh-ocannl-2325, gh-ocannl-2364).

   The per-node caps above cannot see chains. A running sum such as a transformer's residual stream
   has per-cell read multiplicity within the visit cap (its consumers' copy-position reads are
   read-modify-write-exempt) and no reduction loops, yet inlining it replays the entire prefix of
   the chain at every consumer — quadratic in depth. The per-evaluation cost that actually grows is
   the fan-in of the fully-inlined computation: the number of distinct materialized nodes it loads
   (the issue's triangular kernel signatures). Bottom-up over the setter-reads graph, a node still
   headed for inlining accumulates its virtual dependencies' fan-in sets; when the set outgrows the
   cap, the node is materialized (provenance 41 — a heuristic policy decision, [`Inline]-flippable
   like the other caps), which resets the fan-in of everything downstream: the chain materializes
   once per ~cap contributors instead of once per consumer. A read of one cell replays every setter
   whose write covers it, in program order -- an init and its read-modify-write updates -- so the
   setters are charged per write-overlap group ([setter_groups], gh-ocannl-2228): the union along a
   group, the maximum across groups, which write disjoint cells; tied maxima are unioned only for
   downstream expansion (Block/concat range-guarded setters, each component under an index-only
   guard no backend blends, one per group). Within a setter a value select is charged as the backend
   renders it (gh-ocannl-1775, {!resolve_charge} and {!resolve_alternatives} in [max_expansion]
   below): the union of its arms where it blends; where it short-circuits, the arm whose reads are
   the most AFTER transitive expansion (gh-ocannl-1874) -- an arm loading one virtual node can
   replay more than an arm loading three materialized ones; tied arms, like tied groups, are each a
   per-read charge and unioned downstream (gh-ocannl-2098). A dependency passes downstream its
   ALTERNATIVES, narrower groups and arms included, and a consumer is charged the maximum over them
   joined with its own loads (gh-ocannl-2128): a narrower arm can be the wider one once the
   consumer's loads overlap the other. The union of the tied maxima stays an alternative (a floor:
   no charge is below the one-set reading's), and the lists are bounded by
   {!max_fanin_alternatives}. A consumer reading a dependency at [k] distinct index sites in one
   evaluation runs [k] of its alternatives, and is charged the widest union of [k] of them,
   repetition allowed (gh-ocannl-2196, [Ll_tracing.site_multiplicity]): [a[j] + a[j+dim]] over a
   concat costs both slices, while an arm re-reading a site its statement already read costs nothing
   more (gh-ocannl-2228).

   A cycle of nodes still headed for inlining (gh-ocannl-1962) has no bottom to start from: a node
   with several setters can read, in one of them, a node reading the cells another of its setters
   wrote ([a] over its first half, [b] from it, [a]'s second half from [b]), every read covered. So
   the graph is condensed first and walked dependencies first, and a strongly connected component is
   charged as one: its members share the union of what all their charges load from outside it,
   across groups and across select arms, because both "one group per read" and "one arm per
   evaluation" hold per cell, and a chain through a cycle evaluates several cells. The set is
   finished before any member lands, each member lands on its own eligibility, and nothing reads the
   traversal: a component's set is a commutative union over facts of the program and finished
   dependencies.

   The same load sets carry the observed-reader guard (gh-ocannl-2325, gh-ocannl-2364): an
   observable consumer whose charge loads a cap-backed footprint is materialized below. That guard
   is about host readback, not recompute cost, so the walk also runs with the cap disabled whenever
   a cap-backed footprint exists to be loaded and an observable consumer could be guarded, and the
   guard skips no cap exemption. *)
let guard_transitive_fanin ~blends_value_selects ~(program_position : (Tn.t, int) Hashtbl.t Lazy.t)
    (Inherited_footprints_done env) : traced_store * optimize_ctx =
  let fanin_cap_on = (virtualize_settings ()).max_inline_fanin >= 0 in
  let guard_eligible traced =
    traced.has_assignment && traced.read_by_other && placement_undecided env traced.tn
    && not (Hashtbl.mem env.footprint_scoped traced.tn)
  in
  if
    not
      (fanin_cap_on
      || Hashtbl.exists env.footprint_scoped ~f:Option.is_some
         && Map.exists env.traced_store ~f:(fun traced ->
             Tn.Placements.is_observed_open env.optim_ctx.placements traced.tn
             && guard_eligible traced))
  then (env.traced_store, env.optim_ctx)
  else
    (* The reads a stored computation replays when [inline_computation] inlines it: the one read
       collector ({!read_charge_of_proc}, gh-ocannl-1451) that [trace_node_facts] uses for this
       routine's own setters. Used for a dependency this routine only READS whose definition an
       earlier routine in the lineage committed [Virtual] — its traced entry here has no setters,
       but its computation will be replayed all the same. A node committed [Virtual] by an earlier
       routine: its stored components' reads stand in for setters this routine does not see, grouped
       by write overlap as [setter_groups] are (gh-ocannl-2228: a component's writes are its code's
       affine writes of the node; the earlier routine's static ranges are unknown here, so a static
       symbol is unbounded -- conservative), each group charged as one. Computed even when this
       routine sets the node too — a read replays the stored definition AND the local updates, and
       the local update's excluded self-read must not hide the prefix — so the inherited maximum
       unions with the local one. Only prior routines' components exist here: this routine's are
       stored later, by the virtualizer this pass feeds. In the scalar three-routine probe (store a
       virtual producer, store a select reading it, then copy the select), the consumer charges the
       select's stored replay: the storage walk has already expanded the producer inside its arm.
       The two-routine phase 1d fixture in [virtual_chain_fanin] reaches the inherited fold with the
       expanded reads. *)
    let inherited_memo = Hashtbl.create (module Tnode) in
    let inherited_groups tn =
      Hashtbl.find_or_add inherited_memo tn ~default:(fun () ->
          if not (Tn.Placements.known_virtual env.optim_ctx.placements tn) then []
          else
            match Map.find env.optim_ctx.computations tn with
            | None -> []
            | Some comps ->
                let dims = Lazy.force tn.Tn.dims in
                (* Stored latest first ([instantiate_computations] replays them reversed). *)
                List.rev_map comps ~f:(fun (_, code) ->
                    let writes =
                      List.filter (affine_accesses code) ~f:(fun (a : _ Affine.access) ->
                          a.a_write && Tn.equal a.a_tn tn)
                    in
                    (writes, read_charge_of_proc ~self:tn code))
                |> write_overlap_groups ~touch:(fun w1 w2 ->
                    (* A component showing no write of the node cannot be placed: it overlaps. *)
                    List.is_empty w1 || List.is_empty w2
                    || List.exists w1 ~f:(fun a ->
                        List.exists w2 ~f:(fun b -> Affine.may_touch_same_cell ~dims a b))))
    in
    let setter_groups tn =
      match Map.find env.traced_store tn with Some traced -> traced.setter_groups | None -> []
    in
    let all_charges tn = List.concat (setter_groups tn @ inherited_groups tn) in
    (* Every node a charge can load, whichever way its selects go. *)
    let rec all_loads acc { loads; selects; sites = _ } =
      List.fold selects ~init:(Set.union acc loads) ~f:(fun acc { arms; _ } ->
          List.fold arms ~init:acc ~f:all_loads)
    in
    let charge_loads tn =
      List.fold (all_charges tn) ~init:(Set.empty (module Tnode)) ~f:all_loads
    in
    let footprint_has_cap tn =
      Option.exists (Hashtbl.find env.footprint_scoped tn) ~f:Option.is_some
    in
    (* A dependency already materialized contributes itself, and is not entered: expanding it could
       not change its decision (the cap only materializes), and the setter-reads graph of a whole
       step is cyclic through exactly such nodes — a parameter reads its gradient, which reads the
       activations that read the parameter (gh-ocannl-1777). The node's own set is still computed,
       as a root below. A cap-backed footprint (gh-ocannl-2325) is the same boundary: a reader loads
       its scratch or, if a stored template cannot refer to that scratch, the cap's whole buffer.
       Use the producer as the load identity for either. A footprint with no cap to retract to
       (inherited or explicitly preferred) can still inline, so keep expanding it. An otherwise
       undecided dependency expands as though it will be virtual, though inlining legality is only
       settled later ([check_and_store_virtual], inside the virtualizer this pass feeds) — an
       over-approximation erring toward materialization, the safe direction shared with the
       multiplicity bound; the opposite default would let a chain of undecided links through the cap
       on every first compile. A consumer spuriously materialized this way stays an [`Inline] flip
       candidate, the search's channel for undoing it. *)
    let entered p =
      not (Tn.Placements.known_non_virtual env.optim_ctx.placements p || footprint_has_cap p)
    in
    (* Tarjan over the entered graph, as this pass found it: nothing lands until it is done. The
       components come out dependencies first. In program order, never the map's, whose iteration
       follows the nodes' uids: no decision reads the order, but the placements land in it. *)
    let roots =
      Map.keys env.traced_store
      |> List.sort ~compare:(compare_program_order (Lazy.force program_position))
    in
    let components =
      tarjan_scc
        (module Tnode)
        ~roots
        ~iter_neighbors:(fun tn ~f ->
          Set.iter (charge_loads tn) ~f:(fun p -> if entered p then f p))
    in
    (* Each node's alternatives (gh-ocannl-2128): the load sets one read of one of its cells can
       run, an antichain under inclusion ({!resolve_alternatives}). *)
    let memo : (Tn.t, Set.M(Tn).t list) Hashtbl.t = Hashtbl.create (module Tnode) in
    let expand ~inside acc p =
      if not (entered p) then [ Set.add acc p ]
      else if inside p then [ acc ]
      else List.map (Hashtbl.find_exn memo p) ~f:(Set.union acc)
    in
    let union_all = List.fold ~init:(Set.empty (module Tnode)) ~f:Set.union in
    (* Over the write-overlap groups (see [setter_groups]), each group's setters resolved in
       sequence ({!Ll_tracing.For_low_level.resolve_alternatives_from}: a read of one cell replays
       every setter of its group, gh-ocannl-2228) under the backend's reading of a select with every
       load expanded first, so a short-circuiting select is charged by its arms' expansions
       (gh-ocannl-1874): every group's alternatives, the narrower ones included, so a consumer is
       charged the maximum over them joined with its own loads (gh-ocannl-2128), and the equal
       widest -- across groups (gh-ocannl-2047) and across a short-circuiting select's tied arms
       (gh-ocannl-2098) -- whose union stays a floor of what goes downstream, so commuting
       independent setters or respelling a select cannot change it. The node's own charge stays
       per-read: the union of ties can be wider than any one of them. *)
    let max_expansion groups =
      (* An absent side contributes no loads to a local/inherited pair. *)
      List.fold groups
        ~init:(0, [ Set.empty (module Tnode) ], [ Set.empty (module Tnode) ])
        ~f:(fun (width, best, all) group ->
          let alts =
            List.fold group
              ~init:[ Set.empty (module Tnode) ]
              ~f:(fun init charge ->
                resolve_alternatives_from ~blends:blends_value_selects
                  ~expand:(expand ~inside:(fun _ -> false))
                  ~init charge)
          in
          let wide = widest_alternatives alts in
          let n = Set.length (List.hd_exn wide) in
          let width, best =
            if n > width then (n, wide)
            else if n = width then (width, wide @ best)
            else (width, best)
          in
          (width, best, alts @ all))
      |> fun (_, best, all) -> (best, all)
    in
    let traced_store =
      List.fold components ~init:env.traced_store ~f:(fun store members ->
          let s, fanin =
            match members with
            | [ tn ]
              when Option.is_none (Map.find env.traced_store tn)
                   && List.is_empty (inherited_groups tn) ->
                ([ Set.singleton (module Tnode) tn ], 1)
            | [ tn ] ->
                let local_best, local = max_expansion (setter_groups tn) in
                let inherited_best, inherited = max_expansion (inherited_groups tn) in
                (* A read replays one local group and one inherited group: the pairs' unions are the
                   alternatives, and the widest is this node's per-read charge, taken before the cap
                   merges any tail (a concat of nine single-source slices still costs 1). The union
                   of all tied contributors stays a floor downstream (gh-ocannl-2047,
                   gh-ocannl-2098): choosing one tied pair would reintroduce order dependence. *)
                let pairs =
                  List.concat_map local ~f:(fun a -> List.map inherited ~f:(fun b -> Set.union a b))
                in
                let fanin = List.fold pairs ~init:0 ~f:(fun w s -> max w (Set.length s)) in
                let floor = union_all (local_best @ inherited_best) in
                let alts, capped = cap_alternatives (floor :: pairs) in
                if Utils.settings.log_level > 1 then
                  log_fanin_alternatives ~entered
                    ~groups:(setter_groups tn @ inherited_groups tn)
                    tn ~alts ~fanin ~capped;
                (alts, fanin)
            | _ ->
                let members_set = Set.of_list (module Tnode) members in
                let s =
                  List.fold members
                    ~init:(Set.empty (module Tnode))
                    ~f:(fun acc tn ->
                      Set.fold (charge_loads tn) ~init:acc ~f:(fun acc p ->
                          union_all (expand ~inside:(Set.mem members_set) acc p)))
                in
                ([ s ], Set.length s)
          in
          List.iter members ~f:(fun tn -> Hashtbl.set memo ~key:tn ~data:s);
          List.fold members ~init:store ~f:(fun store tn ->
              match Map.find store tn with
              | None -> store
              | Some traced ->
                  let store =
                    if fanin_cap_on then
                      let inline_fanin = max 1 fanin in
                      if Int.equal inline_fanin traced.inline_fanin then store
                      else Map.set store ~key:tn ~data:{ traced with inline_fanin }
                    else store
                  in
                  if guard_eligible traced then
                    if
                      Tn.Placements.is_observed_open env.optim_ctx.placements tn
                      && List.exists s ~f:(fun loads ->
                          Set.exists loads ~f:(fun p ->
                              footprint_has_cap p
                              && not (Tn.Placements.is_observed_open env.optim_ctx.placements p)))
                    then
                      (* A virtual reader would retract the footprint to a buffer lacking host
                         observation intent. Backend finalization may make it local or alias its
                         bytes. A materialized reader keeps its own observable buffer. This is a
                         readback verdict, not a heuristic cap: it holds with the fan-in cap
                         disabled and over an explicit [Inline] preference (gh-ocannl-2364), where
                         the ordinary path leaves the reader virtual over the cap's [Local] buffer
                         and [Context.observability] reports it [Unobservable_local]. It takes
                         precedence over the cap, whose provenance would offer an [`Inline] flip
                         this verdict then refuses. *)
                      decide_place env tn Never_virtual (Site "159:footprint-observed-reader")
                    else if
                      fanin_cap_on
                      && (not (cap_exempt env.optim_ctx traced))
                      && fanin > (virtualize_settings ()).max_inline_fanin
                    then land_on_cap env traced Inline_fanin_cap;
                  store))
    in
    (traced_store, env.optim_ctx)

let decide_placements ~blends_value_selects (optim_ctx : optimize_ctx) traced_store ~reads_covered
    ~read_multiplicity ~affine_replay_cap ~footprint
    ~(footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t)
    ~(tentative_constexpr : Tn.t Hash_set.t)
    ~(live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ])
    ~(program_position : (Tn.t, int) Hashtbl.t Lazy.t) : traced_store * optimize_ctx =
  let env =
    {
      optim_ctx;
      traced_store;
      read_multiplicity;
      footprint;
      footprint_scoped;
      tentative_constexpr;
      reduction_cap = (virtualize_settings ()).max_inline_reduction;
      footprint_on = (virtualize_settings ()).footprint_materialization;
    }
  in
  (* Stage order is enforced by [per_node_caps_done] and [inherited_footprints_done] above. *)
  env
  |> decide_per_node_caps ~reads_covered ~affine_replay_cap ~live_local
  |> land_inherited_footprints
  |> guard_transitive_fanin ~blends_value_selects ~program_position

module For_low_level = struct
  type nonrec footprint_eligibility = footprint_eligibility =
    | Footprint_cells of { cells : int; per_cell : int; readers : Set.M(Tn).t }
    | Not_footprintable of string

  let pin_device_written_bounds = pin_device_written_bounds
  let read_multiplicity_query = read_multiplicity_query
  let drop_dead_loop_accesses = drop_dead_loop_accesses
  let drop_dead_loop_effects = drop_dead_loop_effects
  let footprint_eligibility_query = footprint_eligibility_query
  let compare_program_order = compare_program_order
  let pricing_symbol = pricing_symbol
  let pricing_scope = pricing_scope
  let affine_replay_cap_query = affine_replay_cap_query
  let exceeds_visit_cap = exceeds_visit_cap
  let visit_cap_open = visit_cap_open
  let decide_placements = decide_placements
end
