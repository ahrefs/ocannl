open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision.For_low_level
open Ll_interval.For_low_level
open Ll_queries.For_low_level
open Ll_gates.For_low_level
open Ll_routine
open Ll_routine.For_low_level
open Ll_tracing.For_low_level
open Ll_capture.For_low_level
open Ll_replay.For_low_level

(* gh-ocannl-616: footprint-scoped scratch nodes live in their own namespace, like the schedule's
   tiles, so their session ids are independent of tensor-land ids — and so a test can tell them from
   the program's own nodes by the namespace alone. *)
let footprint_namespace = "footprint"

let fresh_footprint_id =
  let c = ref (-1) in
  fun () ->
    Int.incr c;
    !c

(* Whether a write of [tn] in [c] mentions [s] in its index: the symbols the inliner substitutes the
   read site's index for when [c] replays as [tn]'s template (all of [tn]'s write indices agree, or
   the store is refused with [Non_virtual 4]). *)
let write_index_mentions tn s (c : t) =
  fold_statement_positions ~init:false c ~statement:(fun _ found stmt ->
      if found then Access_fold.Prune true
      else
        match stmt with
        | (Set { tn = t; idcs; _ } | Set_from_vec { tn = t; idcs; _ })
          when Tn.equal t tn && Indexing.Index_vec.exists idcs ~f:(axis_index_mentions_symbol s) ->
            Prune true
        | _ -> Continue false)

let record_spliced_reads spliced_reads code =
  let open Access_fold in
  let policy =
    {
      discarded_operands = Skip;
      gated_operands = Visit;
      dead_loops = Visit;
      local_scopes = Visit;
      guards = Ignore;
      scan_implicit = Skip;
    }
  in
  let hooks =
    {
      (hooks ()) with
      scalar =
        (fun _ () sc ->
          (match sc with
          | Get (tn, _) | Get_dynamic { tn; _ } -> Hash_set.add spliced_reads tn
          | _ -> ());
          Continue ());
    }
  in
  fold ~policy ~hooks ~init:() code

(* The first read satisfying [f] in the right-hand sides of [tn]'s OWN setters in [code] -- the code
   a template of [tn] replays at a read site, since [instantiate_computations] drops sibling setters
   -- under [policy]. *)
let setter_read ~policy tn code ~f =
  let open Access_fold in
  let found = ref None in
  let in_scalar =
    {
      (hooks ()) with
      scalar =
        (fun _ () sc ->
          (match sc with
          | (Get (t, _) | Get_dynamic { tn = t; _ }) when Option.is_none !found && f t ->
              found := Some t
          | _ -> ());
          Continue ());
    }
  in
  let statement _ () (c : t) =
    match c with
    | (Set { tn = t; _ } | Set_from_vec { tn = t; _ }) when Tn.equal t tn ->
        (match c with
        | Set { llsc; _ } -> fold_scalar ~policy ~hooks:in_scalar ~init:() llsc
        | Set_from_vec { arg = a, _; _ } -> fold_scalar ~policy ~hooks:in_scalar ~init:() a
        | _ -> ());
        Prune ()
    | _ -> Continue ()
  in
  fold ~policy ~hooks:{ (hooks ()) with statement } ~init:() code;
  !found

(* Locals declared directly in a block's [Seq] spine; they go out of scope when the enclosing
   [For_loop]/[If]/[Scan_loop] exits, so [check_and_store_virtual] rejects templates whose retained
   statements reference them (gh-ocannl-2551). *)
let rec seq_declared_locals acc (llc : t) =
  match llc with
  | Seq (a, b) -> seq_declared_locals (seq_declared_locals acc a) b
  | Declare_local { id; _ } -> Set.add acc id
  | _ -> acc

(* gh-ocannl-1469: the loops whose extent may decide a [Where] condition in the walked code — every
   enclosing loop except the [opaque] ones. Code that executes where it stands holds every loop's
   extent; code the walk is producing as a node's stored template replays with the read site's index
   substituted for the template's write-index symbols, which need not lie in the producer's extent,
   so the capture of a [For_loop] candidate (phase 1 below) makes those symbols [opaque] (the rule
   [elide_unevaluated_operands] applies to a template, gh-ocannl-625). Any other enclosing loop --
   every loop around a statement stored on its own, its write-index loops included -- is outside the
   stored code, and a template mentioning its symbol is refused at its store ([Non_virtual 9] /
   [10]): an emitted decision resting on it never reaches a stored template, and its extent holds
   where the code runs. *)
let decision_loops ~opaque enclosing = List.filter enclosing ~f:(fun (s, _) -> not (opaque s))

let count_live_setters targets code =
  let counts = Hashtbl.create (module Tnode) in
  let bump tn =
    if Set.mem targets tn then Hashtbl.update counts tn ~f:(function None -> 1 | Some n -> n + 1)
  in
  fold_statement_positions ~init:() code ~statement:(fun _ () stmt ->
      match classify_statement stmt with
      | Structural -> (
          match stmt with
          | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune ()
          | _ -> Continue ())
      | Zero_write tn | Indexed_write (tn, _) ->
          bump tn;
          Continue ()
      (* [Set_dynamic] and [Tile_mma] are deliberately excluded from the phase-2 setter census. *)
      | Dynamic_write _ | Cooperative_write _ | Benign | Local_write | Local_decl | Guard | Scan
      | Sync_effect | Opaque_effect ->
          Continue ());
  counts

(* The nodes a top-level statement writes, for the single-writer test in [virtual_llc]. *)
let statement_writers init (llc : t) =
  fold_statement_positions ~init llc ~statement:(fun _ acc stmt ->
      match stmt with
      (* A dead loop writes nothing — the access relations the eligibility query read agree, and the
         prologue's position must not follow a writer that never runs. *)
      | For_loop { from_; to_; _ } when to_ < from_ -> Access_fold.Prune acc
      | _ -> Continue (Option.fold (direct_write stmt) ~init:acc ~f:Set.add))

(* Unlike an output-indexed capture, a fixed-index capture replays every iteration. Keep it to
   assignment nests owned by one node: sibling buffer OR statement-local writes can observe
   intermediate values. RHS scope bodies are pure and keep their own locals (scope purity). *)
let rec fixed_capture_body tn = function
  | Noop | Comment _ -> true
  | Seq (a, b) -> fixed_capture_body tn a && fixed_capture_body tn b
  | For_loop { body; _ } -> fixed_capture_body tn body
  | Set { tn = target; _ } | Set_from_vec { tn = target; _ } | Zero_out target -> Tn.equal tn target
  | Scan_loop _ | If _ | Set_local _ | Declare_local _ | Staged_compilation _ | Workgroup_barrier
  | Tile_mma _ | Set_dynamic _ ->
      false

let rec retract_proc retractable_observable_scopes (llc : t) : t =
  map_stmt_children
    ~stmt:(retract_proc retractable_observable_scopes)
    ~scalar:(retract_scalar retractable_observable_scopes)
    llc

and retract_read retractable_observable_scopes (r : read) : read =
  match r with
  | Read_local_scope { id; orig_indices; _ } when Set.mem retractable_observable_scopes id ->
      Read_get (id.tn, orig_indices)
  | _ ->
      map_read_children
        ~stmt:(retract_proc retractable_observable_scopes)
        ~scalar:(retract_scalar retractable_observable_scopes)
        ~read:(retract_read retractable_observable_scopes)
        r

and retract_scalar retractable_observable_scopes (llsc : scalar_t) : scalar_t =
  match llsc with
  | Local_scope { id; orig_indices; _ } when Set.mem retractable_observable_scopes id ->
      Get (id.tn, orig_indices)
  | _ ->
      map_scalar_children
        ~stmt:(retract_proc retractable_observable_scopes)
        ~scalar:(retract_scalar retractable_observable_scopes)
        ~read:(retract_read retractable_observable_scopes)
        llsc

(* gh-ocannl-1514, gh-ocannl-1551: active Phase-1 capture state, unifying the former [capture] and
   [capturing] refs that always agreed. [candidate] is the node whose template the walk produces;
   [owner] is the setter whose right-hand side is currently being walked (or [candidate] outside
   every setter); [hits] maps each owner to the first un-inlinable read met in its code. *)
type active_capture = {
  candidate : Tn.t;
  mutable owner : Tn.t;
  hits : (Tn.t, capture_hit) Hashtbl.t;
}

type phase2_entry = {
  remaining : int;
  started : bool;
  is_top_level : bool;
  after_comp : (Indexing.Index_vec.t option * t) list option;
}

(* Mutable and entry-time state threaded through {!virtual_llc}'s walk, in five groups: 1. Capture
   ledger: Phase-1 capture state, current RHS setter owner, emit-time local-scratch dependents, and
   inherited spliced reads. 2. Provisional stores: Phase-1 speculative per-statement stores and
   nested live-loop candidates deferred out of outer Phase 1, both cleared at the end of each
   Phase-1 candidate walk. 3. Phase-2 visibility: candidates whose Phase-1 computations are held
   back until their final setter in the loop body runs, top-level candidates that finished inside
   the current statement, and scopes minted after a node's final write that can retract if the node
   materializes. 4. Statement position and footprint prologues: current top-level statement index
   and writers, each node's last top-level writer, emitted prologues, top-level visible locals, and
   the caller's footprint tables. 5. Inputs and entry-time snapshots (read-only across the walk,
   save [optim_ctx] and [traced_store] mutations from storing templates and minting footprint
   scratch nodes). *)
type walk_env = {
  (* 1. Capture ledger *)
  mutable capture : active_capture option;
  mutable rhs_owner : Tn.t option;
  local_dependents : (Tn.t, capture_hit) Hashtbl.t;
  spliced_reads : Tnode.t Hash_set.t;
  (* 2. Provisional stores *)
  deferred_nested : Tnode.t Hash_set.t;
  (* 3. Phase-2 visibility *)
  phase2_pending : (Tn.t, phase2_entry) Hashtbl.t;
  phase2_finished_top : Tnode.t Hash_set.t;
  retractable_observable_scopes : Scope_id.t Hash_set.t;
  (* 4. Statement position and footprint prologues *)
  mutable current_stmt : int;
  mutable current_writers : Set.M(Tnode).t;
  last_writer : (Tn.t, int) Hashtbl.t;
  mutable prologues : ([ `Before of int | `After of int ] * t) list;
  top_visible_locals : Set.M(Scope_id).t ref;
  footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t;
  footprint_retracted : Tnode.t Hash_set.t;
  (* 5. Inputs and entry-time snapshots *)
  fresh_symbol : unit -> Indexing.symbol;
  fresh_scope : Tn.t -> scope_id;
  only_store : Tn.t option;
  live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ];
  mutable optim_ctx : optimize_ctx;
  mutable traced_store : traced_store;
  reverse_node_map : capture_candidate list Map.M(Indexing.Symbol).t;
  static_indices : Indexing.static_symbol list;
  statics : Set.M(Indexing.Symbol).t;
  inherited_tns : Tnode.t Hash_set.t;
  inherited_merge_tainted : Tnode.t Hash_set.t;
}

(* The walked code is the routine's raw code, whose live accesses
   {!Ll_tracing.For_low_level.trace_node_facts} registered, so a node without an entry there is a
   broken invariant. A node a replayed template mentions is another matter: it can be an earlier
   routine's alone, and then has no entry (gh-ocannl-3011). *)
let check_raw_node_traced env ~at tn =
  if not (Map.mem env.traced_store tn) then
    invalid_arg
      (Stdlib.Format.asprintf
         "BUG: Low_level.virtual_llc: the raw code's %s of %a has no entry in the traced store" at
         Tn.Debug_name.pp (Tn.debug_name tn))

(* gh-ocannl-1620: whether this routine's own writes strictly cover its live reads of the
   routine-local scratch [tn] (vacuously so when it has none). *)
let walk_local_read_covered env tn =
  match env.live_local tn with `Uncovered -> false | `Unread | `Covered -> true

(* gh-ocannl-1011: a pricing re-walk ([walked_computations]) stores only the node it prices; every
   other node keeps the computation the routine's own walk stored, rather than gaining a second copy
   of it. *)
let walk_stores env tn = match env.only_store with None -> true | Some self -> Tn.equal self tn
let walk_place env tn mode provenance = env.optim_ctx <- place env.optim_ctx tn mode provenance

let record_hit env hit =
  Option.iter env.capture ~f:(fun { owner; hits; _ } ->
      ignore (Hashtbl.add hits ~key:owner ~data:hit : [ `Ok | `Duplicate ]))

(* The direct read checks before footprint dispatch, whose retraction can leave it uninstantiated. A
   nested replay checks at its own read site. *)
let capture_reads_inherited_merge env tn =
  if Option.is_some env.capture && Hash_set.mem env.inherited_merge_tainted tn then (
    record_hit env (Capture_reads_merge tn);
    true)
  else false

let owner_hit env tn = Option.bind env.capture ~f:(fun { hits; _ } -> Hashtbl.find hits tn)

let record_local_dependent env tn =
  Option.iter env.rhs_owner ~f:(fun owner ->
      ignore
        (Hashtbl.add env.local_dependents ~key:owner ~data:(Capture_reads_local tn)
          : [ `Ok | `Duplicate ]))

(* The hit refusing a per-statement store of [tn]: a capture walk's own, or a covered scratch read
   the emit walk met in [tn]'s code. *)
let statement_hit env tn =
  Option.first_some (owner_hit env tn) (Hashtbl.find env.local_dependents tn)

(* gh-ocannl-1645: a scratch read a template of [owner] may carry after all. [owner] is already
   committed virtual, so refusing its store is a refusal of the routine (it has no materialization
   fallback), and recompiling a step in the lineage that ran it is the ordinary case: the first
   compile stored [owner]'s template while [tn] was undecided, and only its finalization placed [tn]
   [Local]. The read is admitted when this routine reads [tn] live and its own earlier writes
   strictly cover every such read. gh-ocannl-1646: the template's replays then read covered scratch
   wherever they land -- in this routine, and in a later one only if that routine covers them too,
   which [refuse_uncovered_local_reads] enforces on every routine's emitted code. So the lineage may
   gain the dependency (a declared-virtual consumer storing its first template reading the scratch,
   or an owner whose inherited template did not read it): a stored template's scratch reads are
   covered at replay or refused at replay, never silently uninitialized. An owner not yet committed
   virtual is not admitted: its store is refused and it materializes, the cheaper outcome, which
   pushes no refusal onto later routines. *)
let carried_local_read env ~owner tn =
  Tn.Placements.known_virtual env.optim_ctx.placements owner
  && match env.live_local tn with `Covered -> true | `Unread | `Uncovered -> false

(* A read of routine-local scratch in [tn]'s own setters in [code], which a RAW capture (a
   packed-uniform producer's, see [proc_contains_set_from_vec]) stores as written: no walk meets it,
   so the hit is read off the code (local review of the gh-ocannl-1620 PR). Every operand that may
   execute counts here, the safe direction for a refusal. *)
let raw_local_read env tn code =
  Option.map
    (setter_read ~policy:live tn code ~f:(fun t ->
         routine_local env.optim_ctx.placements t && not (carried_local_read env ~owner:tn t)))
    ~f:(fun t -> Capture_reads_local t)

(* Walks a setter's right-hand side with the setter as the owner of any hit in it. *)
let owning_rhs env tn f =
  let outer_rhs_owner = env.rhs_owner in
  env.rhs_owner <- Some tn;
  let result =
    match env.capture with
    | None -> f ()
    | Some cap ->
        let outer_owner = cap.owner in
        cap.owner <- tn;
        let result = f () in
        cap.owner <- outer_owner;
        result
  in
  env.rhs_owner <- outer_rhs_owner;
  result

let is_deferred_read env ~process_for tn =
  Set.mem process_for tn || Hash_set.mem env.deferred_nested tn

(* gh-ocannl-1551, gh-ocannl-2551: a statement of another node stored on its own inside a Phase-1
   capture walk (a bare non-loop-owned node; nested-loop candidates are deferred via
   [deferred_nested]) is PROVISIONAL: it exists so a later setter of the same walk can inline the
   node, and Phase 1 restores the pre-capture persistent [computations] map in O(1) when the capture
   walk ends so the emit walk's store is the one kept. *)
let store_statement env ~capture_hit ~guarded ~in_scan ~enclosing ~enclosing_locals tn llc =
  env.optim_ctx <-
    check_and_store_virtual env.optim_ctx ~capture_hit ~guarded ~in_scan ~enclosing
      ~enclosing_locals tn env.static_indices llc

(* A setter the capture walk will not store and that is not the candidate's -- a sibling of the
   shared loop, which [instantiate_computations] drops from the template -- never replays at a read
   site, so its right-hand side decides [Where] with every enclosing loop's extent, as the emit walk
   does ([decision_loops]). *)
let rhs_opaque env ~opaque ~will_store tn =
  match env.capture with
  | Some { candidate; _ } when (not (Tn.equal candidate tn)) && not will_store -> fun _ -> false
  | _ -> opaque

let decide env ~opaque ~enclosing arg =
  where_condition_decided env.static_indices ~loops:(decision_loops ~opaque enclosing) arg

let set_computations_opt env tn = function
  | None ->
      env.optim_ctx <-
        { env.optim_ctx with computations = Map.remove env.optim_ctx.computations tn }
  | Some data ->
      env.optim_ctx <-
        { env.optim_ctx with computations = Map.set env.optim_ctx.computations ~key:tn ~data }

let finish_phase2_setter env ~in_storage_pass tn =
  if not in_storage_pass then
    match Hashtbl.find env.phase2_pending tn with
    | None -> ()
    | Some ({ remaining; is_top_level; after_comp; _ } as entry) ->
        let remaining = remaining - 1 in
        if remaining <= 0 then (
          Hashtbl.remove env.phase2_pending tn;
          if is_top_level then Hash_set.add env.phase2_finished_top tn;
          set_computations_opt env tn after_comp)
        else Hashtbl.set env.phase2_pending ~key:tn ~data:{ entry with remaining; started = true }

let refuse_mid_write env tn =
  let plc = env.optim_ctx.placements in
  match Hashtbl.find env.phase2_pending tn with
  | Some { started = true; _ } ->
      if Tn.Placements.known_virtual plc tn || Hash_set.mem env.inherited_tns tn then (
        let placement = Tn.Placements.debug plc tn in
        if Option.is_some env.capture then record_hit env (Capture_mid_write_read (tn, placement))
        else raise (Utils.User_error (shared_loop_mid_write_rejection tn ~placement));
        true)
      else (
        walk_place env tn Never_virtual (Site "163:shared-loop-mid-write-read");
        true)
  | Some { started = false; _ } | None -> false

let retract_footprint_if_capped env tn =
  match Hashtbl.find env.footprint_scoped tn with
  | Some (Some cap) ->
      walk_place env tn Never_virtual cap;
      Hashtbl.remove env.footprint_scoped tn;
      Hash_set.add env.footprint_retracted tn;
      true
  | Some None | None -> false

let env_sibling_scope_binders env ~opaque ~enclosing ~prec (sc : scalar_t) =
  scalar_sibling_scope_binders
    ~scope_retracts:(scope_retracts_to_buffer env.optim_ctx.placements)
    ~decided:(decide env ~opaque ~enclosing) ~prec sc

let rhs_in_scope_locals env ~opaque ~enclosing ~visible_locals ~prec sc =
  Set.union !visible_locals (env_sibling_scope_binders env ~opaque ~enclosing ~prec sc)

(* gh-ocannl-2551: check a closed inherited replay body (after supersession, fixed-index component
   omission, [close_replay]'s dead-operand elision, and skipping [Local_scope] bodies that retract
   to buffer reads) for any free [Get_local]/[Set_local] not bound by [id] or in scope at the read
   site (allowing consumers that declare the same [scope_id] in scope, e.g.
   [footprint_materialization]'s [inherited-local] case, or supply it via a sibling [Local_scope] in
   the same statement, gh-ocannl-2258). *)
let check_inherited_free_locals env ?on_unbound_local ~opaque ~enclosing ~tn ~id ~in_scope_locals
    body =
  if Hash_set.mem env.inherited_tns tn then
    let bound_at_site = Set.add in_scope_locals id in
    let scope_retracts tn' =
      (not (Tn.equal tn' tn)) && scope_retracts_to_buffer env.optim_ctx.placements tn'
    in
    let decide_where ~loops arg = decide env ~opaque ~enclosing:loops arg in
    let has_unbound =
      Set.exists
        (computation_free_locals ~scope_retracts ~decide_where ~init_loops:enclosing ~self:tn body)
        ~f:(fun lid -> not (Set.mem bound_at_site lid))
    in
    if has_unbound then
      match on_unbound_local with
      | Some f ->
          f ();
          false
      | None -> (
          match env.capture with
          | Some _ ->
              record_hit env (Capture_read_uninlinable (tn, At_capture Declare_local));
              false
          | None ->
              raise
                (Utils.User_error
                   (inherited_uninlinable_rejection tn ~code:(At_capture Declare_local))))
    else true
  else true

let instantiate_read env ~tn indices ~enclosing ~id =
  let on_inherited_unservable =
    Option.map env.capture ~f:(fun _ code ->
        record_hit env (Capture_read_uninlinable (tn, At_instantiation code)))
  in
  let call_range s = List.Assoc.find enclosing s ~equal:Indexing.equal_symbol in
  let written_here =
    Option.exists (Map.find env.traced_store tn) ~f:(fun traced ->
        traced.has_assignment || traced.zeroed_out)
  in
  let inlined, optim_ctx =
    inline_computation ~fresh_symbol:env.fresh_symbol ?on_inherited_unservable ~call_range ~id
      ~inherited_merge_tainted:env.inherited_merge_tainted ~inherited_tns:env.inherited_tns
      ~written_here env.optim_ctx tn env.static_indices indices
  in
  env.optim_ctx <- optim_ctx;
  inlined

(* A [Local_scope] minted for [tn] after [tn]'s final write in this routine reads [tn]'s final
   value. If [materialize_observable_readers] commits [tn] to [On_device] at the end of the pass,
   retracting these scopes to [Get] keeps same-routine consumers aligned with [tn]'s buffer while
   earlier captures (before a later write, gh-ocannl-2415) keep their lexical scopes. *)
let can_retract_observable_scope env tn =
  match Hashtbl.find env.last_writer tn with
  | None -> false
  | Some lw ->
      env.current_stmt > lw
      || env.current_stmt = lw && Option.is_none env.capture
         && Hash_set.mem env.phase2_finished_top tn

let replay_scope env (id : scope_id) orig_indices body : read =
  if can_retract_observable_scope env id.tn then Hash_set.add env.retractable_observable_scopes id;
  Read_local_scope { id; body; orig_indices; mint = Inlined_computation }

(* gh-ocannl-2493, gh-ocannl-2510: a shared-loop capture leaves later candidates in [store_pf], so
   an earlier candidate's stored template can retain a [Get] of a later virtual candidate. Expand
   those retained reads whenever the template is instantiated -- locally or across routines -- after
   sibling setters and omitted components have been dropped, using the dependency's stored
   components visible at the consuming statement. Reads still in [outer_process_for] (not-yet-stored
   siblings during phase-1 capture, or the target of an enclosing setter) stay intact.
   [replay_stack] tracks the active [Set] component indices per node so disjoint cell replays (e.g.
   [a[1,i] -> b[i] -> a[0,i]]) succeed while genuine cycles re-entering an active component
   materialize an undecided local node ([162:cyclic-virtual-replay]) or refuse a committed-virtual /
   inherited node (deferred as a capture hit during speculative phase-1 capture so dead [Where] arms
   do not fail). During phase 2 of a shared loop, [phase2_pending] keeps each candidate on its
   pre-loop computations until its final setter in the loop body runs, preventing reads before a
   later sibling write from observing uninitialized inputs; a read between two writes of the same
   candidate inside one loop materializes an undecided local node ([163:shared-loop-mid-write-read])
   or refuses a committed-virtual / inherited node. *)
let rec close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
    ~in_scope_locals (code : t) : t =
  let proc =
    close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals
  in
  match code with
  | Seq (a, b) ->
      let a = proc a in
      let b = proc b in
      Seq (a, b)
  | For_loop ({ index; from_; to_; body; _ } as loop) ->
      let body =
        close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
          ~enclosing:((index, (from_, to_)) :: enclosing)
          ~in_scope_locals body
      in
      For_loop { loop with body }
  | Set_local (id, value) ->
      let prec = tn_prec id.tn in
      let rhs_locals =
        Set.union in_scope_locals (env_sibling_scope_binders env ~opaque ~enclosing ~prec value)
      in
      Set_local
        ( id,
          close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
            ~enclosing ~in_scope_locals:rhs_locals ~prec value )
  | Noop | Comment _ | Staged_compilation _ -> code
  | Scan_loop _ | Zero_out _ | Set _ | Set_dynamic _ | Set_from_vec _ | Declare_local _
  | Workgroup_barrier | Tile_mma _ | If _ ->
      (* Instantiation emits a scalar computation with local writes. *)
      assert false

and close_replay_read env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
    ~in_scope_locals (r : read) : read =
  let loop =
    close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals
  in
  let arg (value, prec) = (loop ~prec value, prec) in
  match r with
  | Read_get (tn, indices) when not (Tn.Placements.known_non_virtual env.optim_ctx.placements tn)
    -> (
      if is_deferred_read env ~process_for:outer_process_for tn then r
      else if
        capture_reads_inherited_merge env tn
        || retract_footprint_if_capped env tn
        || refuse_mid_write env tn
      then r
      else
        let id = env.fresh_scope tn in
        match instantiate_read env ~tn indices ~enclosing ~id with
        | None -> r
        | Some (body, active) ->
            let prev_active =
              Map.find replay_stack tn |> Option.value ~default:(Set.empty (module Int))
            in
            if not (Set.are_disjoint prev_active active) then (
              let plc = env.optim_ctx.placements in
              if Tn.Placements.known_virtual plc tn || Hash_set.mem env.inherited_tns tn then
                let placement = Tn.Placements.debug plc tn in
                if Option.is_some env.capture then
                  record_hit env (Capture_cyclic_replay (tn, placement))
                else raise (Utils.User_error (cyclic_virtual_replay_rejection tn ~placement))
              else walk_place env tn Never_virtual (Site "162:cyclic-virtual-replay");
              r)
            else
              let replay_stack =
                Map.set replay_stack ~key:tn ~data:(Set.union prev_active active)
              in
              let body =
                close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
                  ~enclosing ~in_scope_locals body
              in
              if
                not
                  (check_inherited_free_locals env ?on_unbound_local ~opaque ~enclosing ~tn ~id
                     ~in_scope_locals body)
              then r
              else (
                if Hash_set.mem env.inherited_tns tn then
                  record_spliced_reads env.spliced_reads body;
                replay_scope env id indices body))
  | Read_local_scope opts when not (scope_retracts_to_buffer env.optim_ctx.placements opts.id.tn) ->
      let body =
        close_replay env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
          ~in_scope_locals:(Set.add in_scope_locals opts.id) opts.body
      in
      Read_local_scope { opts with body }
  | Read_get_dynamic opts -> Read_get_dynamic { opts with dyn_value = arg opts.dyn_value }
  | Read_round (inner, t) ->
      Read_round
        ( close_replay_read env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
            ~enclosing ~in_scope_locals inner,
          t )
  | Read_constant _ | Read_constant_bits _ | Read_get _ | Read_local _ | Read_merge_buffer _
  | Read_local_scope _ ->
      r

and close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
    ~in_scope_locals ~prec (value : scalar_t) : scalar_t =
  let loop ~prec sc =
    close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals ~prec sc
  in
  let walk_read =
    close_replay_read env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack ~enclosing
      ~in_scope_locals
  in
  match value with
  | Get (tn, indices) -> scalar_of_read (walk_read (Read_get (tn, indices)))
  | Local_scope { id; body; orig_indices; mint } ->
      scalar_of_read (walk_read (Read_local_scope { id; body; orig_indices; mint }))
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      scalar_of_read (walk_read (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
  | Round_read (r, t) -> Round_read (walk_read r, t)
  | Binop (Arg1, (a, p1), (discarded, _)) ->
      strip_or_pin_projection ~op:Ops.Arg1 ~kept_arg:(loop ~prec a, p1) ~discarded
  | Binop (Arg2, (discarded, _), (a, p2)) ->
      strip_or_pin_projection ~op:Ops.Arg2 ~kept_arg:(loop ~prec a, p2) ~discarded
  | Ternop _ | Binop _ | Unop _ ->
      let walk_conditional ~prec sub =
        let sub_locals =
          Set.union in_scope_locals (env_sibling_scope_binders env ~opaque ~enclosing ~prec sub)
        in
        close_replay_scalar env ?on_unbound_local ~opaque ~outer_process_for ~replay_stack
          ~enclosing ~in_scope_locals:sub_locals ~prec sub
      in
      walk_scalar_operands ~walk_conditional ~decided:(decide env ~opaque ~enclosing) ~prec
        ~walk:loop value
  | Constant _ | Constant_bits _ | Get_local _ | Get_merge_buffer _ | Embed_index _ -> value

let instantiate_at_read env ?on_unbound_local ~opaque ~process_for ~tn indices ~enclosing
    ~in_scope_locals ~id =
  Option.bind (instantiate_read env ~tn indices ~enclosing ~id) ~f:(fun (body, active) ->
      let replay_stack = Map.singleton (module Tnode) tn active in
      let unbound = ref false in
      let on_unbound =
        Option.map on_unbound_local ~f:(fun f () ->
            unbound := true;
            f ())
      in
      let body =
        close_replay env ?on_unbound_local:on_unbound ~opaque ~outer_process_for:process_for
          ~replay_stack ~enclosing ~in_scope_locals body
      in
      if
        !unbound
        || not
             (check_inherited_free_locals env ?on_unbound_local:on_unbound ~opaque ~enclosing ~tn
                ~id ~in_scope_locals body)
      then None
      else (
        if Hash_set.mem env.inherited_tns tn then record_spliced_reads env.spliced_reads body;
        Some body))

let inline_get env ~opaque ~process_for tn indices ~enclosing ~in_scope_locals : read =
  if refuse_mid_write env tn then Read_get (tn, indices)
  else
    let id = env.fresh_scope tn in
    match
      instantiate_at_read env ~opaque ~process_for ~tn indices ~enclosing ~in_scope_locals ~id
    with
    | Some body -> replay_scope env id indices body
    | None -> Read_get (tn, indices)

(* gh-ocannl-616: footprint-scoped materialization of a read. The prologues minted while a top-level
   statement is walked are spliced ahead of it by the driver at the bottom; the scratch's box is the
   reader's box, so the prologue must run once, outside every loop of the reader — right after the
   producer's last top-level write for a local producer, ahead of the reader's statement for an
   inherited template — and [current_writers] (that statement's written nodes) is what lets the
   setter arms tell a single-writer nest, which may host a footprint read, from a shared loop, which
   may not. *)
let footprint_prologue env ~opaque ~process_for tn (indices : Indexing.Index_vec.t) ~enclosing =
  let mentioned =
    Indexing.Index_vec.fold indices
      ~init:(Set.empty (module Indexing.Symbol))
      ~f:(fun acc idx ->
        match idx with
        | Indexing.Iterator s -> if Set.mem env.statics s then acc else Set.add acc s
        | Indexing.Affine { symbols; _ } ->
            List.fold symbols ~init:acc ~f:(fun acc (_, s) ->
                if Set.mem env.statics s then acc else Set.add acc s)
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> acc)
  in
  (* The scratch axes: the enclosing loops the read mentions, outermost first (the reader's own
     traversal order, so the scratch is read row-major). *)
  let loops = List.filter (List.rev enclosing) ~f:(fun (s, _) -> Set.mem mentioned s) in
  (* Where the prologue runs: right after the top-level statement carrying a LOCAL producer's last
     write — the position its materialized buffer would have been complete at, so the scratch
     snapshots exactly what that buffer would have held, whatever later statements do to the
     template's inputs — and, for a node with no local write (an inherited template), ahead of the
     reader's statement, the recompute-at-read reading inlining gives it. *)
  let placement =
    match Hashtbl.find env.last_writer tn with
    | Some p when p < env.current_stmt -> Some (`After p)
    | Some _ -> None
    | None -> Some (`Before env.current_stmt)
  in
  match placement with
  | None -> `Unsupported
  | Some _
    when Set.length mentioned <> List.length loops
         || List.exists loops ~f:(fun (_, (from_, _)) -> from_ <> 0) ->
      `Unsupported
  | Some placement -> (
      let fresh = List.map loops ~f:(fun (s, (_, to_)) -> (s, env.fresh_symbol (), to_)) in
      let sym_env =
        Map.of_alist_exn (module Indexing.Symbol) (List.map fresh ~f:(fun (s, f, _) -> (s, f)))
      in
      let substitute (idx : Indexing.axis_index) : Indexing.axis_index =
        match idx with
        | Indexing.Iterator s -> (
            match Map.find sym_env s with Some f -> Indexing.Iterator f | None -> idx)
        | Indexing.Affine { symbols; offset } ->
            Indexing.affine
              ~symbols:
                (List.map symbols ~f:(fun (c, s) ->
                     (c, Option.value (Map.find sym_env s) ~default:s)))
              ~offset
        | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> idx
      in
      let call_args = Indexing.Index_vec.map indices ~f:substitute in
      let id = env.fresh_scope tn in
      let enclosing = List.rev_map fresh ~f:(fun (_, f, to_) -> (f, (0, to_))) in
      let unbound_local = ref false in
      match
        instantiate_at_read env
          ~on_unbound_local:(fun () -> unbound_local := true)
          ~opaque ~process_for ~tn call_args ~enclosing ~in_scope_locals:!(env.top_visible_locals)
          ~id
      with
      | None -> if !unbound_local then `Unsupported else `Rejected
      | Some body ->
          let dims =
            match fresh with
            | [] -> [| 1 |]
            | _ -> Array.of_list_map fresh ~f:(fun (_, _, to_) -> to_ + 1)
          in
          let scratch =
            Tn.Create.node ~namespace:footprint_namespace
              ~kind:(Minted { role = Minted_scratch; by = Site "153:footprint-scratch" })
              (Tn.Specified (Lazy.force tn.Tn.storage_prec))
              ~id:(fresh_footprint_id ())
              ~label:(Tn.Label.cons "footprint" tn.Tn.label)
              ~unpadded_dims:(lazy dims)
              ~padding:(lazy None)
              ()
          in
          (* Routine-private and unobservable: [Never_virtual] here, and backend finalization
             resolves it to [Local] (or [On_device] above the stack threshold, and across a fission
             boundary). The traced entry is minted now, ahead of [reconcile_traced_store], which
             would otherwise read the scratch's write-then-read as a fresh node's read-before-write
             and demand its contents from a prior context.

             The [Never_virtual] is the node's declared intent, not an entry in this lineage's table
             (gh-ocannl-1481): the scratch is a fresh node only this lowering's code mentions, and
             that code may be compiled under ANOTHER compile's fork of the lineage — every autotune
             candidate rebases the one base lowering's code onto its own fresh [optimize_ctx], whose
             lowering minted a scratch of its own. A table entry stayed behind in the base's fork,
             and the candidate's placement queries met a node with no placement at all. Intent
             travels with the node; finalization still settles it per fork. *)
          env.traced_store <-
            Map.add_exn env.traced_store ~key:scratch
              ~data:
                {
                  (default_traced_array scratch) with
                  has_assignment = true;
                  read_by_other = true;
                  is_accessing = true;
                  is_complex = true;
                };
          let write_idcs =
            match fresh with
            | [] -> Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
            | _ -> Indexing.Index_vec.of_list_map fresh ~f:(fun (_, f, _) -> Indexing.Iterator f)
          in
          let read_idcs =
            match loops with
            | [] -> Indexing.Index_vec.singleton (Indexing.Fixed_idx 0)
            | _ -> Indexing.Index_vec.of_list_map loops ~f:(fun (s, _) -> Indexing.Iterator s)
          in
          let stmt =
            Set
              {
                tn = scratch;
                idcs = write_idcs;
                llsc =
                  Local_scope { id; body; orig_indices = call_args; mint = Inlined_computation };
                debug = "";
              }
          in
          let nest =
            List.fold_right fresh ~init:stmt ~f:(fun (_, f, to_) body ->
                For_loop { index = f; from_ = 0; to_; body; axis = Serial })
          in
          env.prologues <- (placement, nest) :: env.prologues;
          `Footprinted (Read_get (scratch, read_idcs)))

(* A read of a footprint-scoped node. Outside a position that may host the footprint form
   ([footprint_ok]), or at a site the prologue builder cannot shape, the decision retracts: to the
   cap's own materialization for a local producer (recorded so the decision surface does not offer
   the flip again), to plain inlining for an inherited node or an explicit preference. *)
let footprint_get env ~opaque ~process_for ~footprint_ok tn indices ~enclosing ~in_scope_locals :
    read =
  let retract () =
    if retract_footprint_if_capped env tn then Read_get (tn, indices)
    else inline_get env ~opaque ~process_for tn indices ~enclosing ~in_scope_locals
  in
  if not footprint_ok then retract ()
  else
    match footprint_prologue env ~opaque ~process_for tn indices ~enclosing with
    | `Footprinted read -> read
    | `Rejected -> Read_get (tn, indices)
    | `Unsupported -> retract ()

let loop_candidates env ~process_for ~owned index body =
  match Map.find env.reverse_node_map index with
  | None | Some [] -> []
  | Some tns ->
      let writers = body_writers body in
      (* First-seen (trace) order is preserved by [track_symbol], so a forward provider is stored
         before its consumer below. *)
      List.filter_map tns ~f:(fun { candidate_tn = tn; fixed_index_capture } ->
          (* Only the new fixed-index registration requires an exclusive assignment nest. Keep the
             existing indexed capture rule, including for raw analysis probes whose nested scope
             writes [write_index_mentions] deliberately does not inspect. *)
          Option.some_if
            (Set.mem writers tn
            && (not @@ Set.mem process_for tn)
            && (not @@ Set.mem owned tn)
            && (not @@ Tn.Placements.known_non_virtual env.optim_ctx.placements tn)
            && ((not fixed_index_capture) || fixed_capture_body tn body))
            tn)

(* Position-dependent context re-passed down {!virtual_walk_proc} and {!virtual_walk_scalar}.
   [process_for] holds tensors whose [Get]s must be left untouched (self/recursive references,
   replaced by [Get_local] during the tensor's own [inline_computation]). [owned] holds tensors
   whose whole-loop computation is captured at an enclosing [For_loop]: their per-statement
   auto-store is suppressed and they are excluded from nested candidate lists, but -- unlike
   [process_for] -- reads of them are still inlined, so surviving sibling readers can inline a
   virtualized provider. [in_storage_pass] is set within a per-candidate storage sub-pass so it does
   not recursively re-store nested-loop candidates. See #134. *)
type walk_pos = {
  opaque : Indexing.symbol -> bool;
  process_for : Set.M(Tnode).t;
  owned : Set.M(Tnode).t;
  in_storage_pass : bool;
  guarded : bool;
  in_scan : bool;
  enclosing : (Indexing.symbol * (int * int)) list;
  enclosing_locals : Set.M(Scope_id).t;
  visible_locals : Set.M(Scope_id).t ref;
}

let can_store_stmt env (pos : walk_pos) ~deferred tn =
  (not @@ Set.mem pos.process_for tn)
  && (not @@ Set.mem pos.owned tn)
  && (not deferred)
  && (not @@ Tn.Placements.known_non_virtual env.optim_ctx.placements tn)
  && walk_stores env tn

let rec virtual_walk_proc env (pos : walk_pos) (llc : t) : t =
  match llc with
  | Noop -> Noop
  | Seq (c1, c2) ->
      let c1 = virtual_walk_proc env pos c1 in
      let c2 = virtual_walk_proc env pos c2 in
      Seq (c1, c2)
  (* Review round 13: dead loops are dropped at virtualization — they replay zero times, and
     descending into them could reject valid programs (a merge-tainted splice in code that never
     executes) or mint phantom parameters for identifiers only dead code renders. Aligns the
     consumer side with [inline_computation]'s spliced-body elision (round 10); stored computations
     lose their dead sub-loops at store time for the same reason. *)
  | For_loop { from_; to_; _ } when to_ < from_ -> Noop
  | Scan_loop ({ index; from_; to_; carried; body; _ } as scan_config) ->
      (* gh-ocannl-696: no candidate capture at the scan's binder. A node written in the body is
         refused wherever its store is attempted -- per statement here, through [in_scan] reaching
         [check_and_store_virtual], or at an enclosing loop's capture, whose validity walk meets the
         scan -- so inside a scan only reads inline. The inits evaluate once, outside the loop, in
         the enclosing context. *)
      let carried =
        List.map carried ~f:(fun c ->
            let prec = tn_prec c.prev.tn in
            let in_scope_locals =
              rhs_in_scope_locals env ~opaque:pos.opaque ~enclosing:pos.enclosing
                ~visible_locals:pos.visible_locals ~prec c.init
            in
            {
              c with
              init = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok:false ~prec c.init;
            })
      in
      let enclosing_locals =
        List.fold carried ~init:(seq_declared_locals pos.enclosing_locals body) ~f:(fun acc c ->
            Set.add (Set.add acc c.prev) c.next)
      in
      (* [C_syntax.pp_ll] closes each initializer's local-definition block before entering the loop,
         so only [c.prev] and [c.next] stay in scope inside [body]. *)
      let body_visible_locals =
        ref
          (List.fold carried ~init:!(pos.visible_locals) ~f:(fun acc c ->
               Set.add (Set.add acc c.prev) c.next))
      in
      Scan_loop
        {
          scan_config with
          carried;
          body =
            virtual_walk_proc env
              {
                pos with
                in_scan = true;
                enclosing = (index, (from_, to_)) :: pos.enclosing;
                enclosing_locals;
                visible_locals = body_visible_locals;
              }
              body;
        }
  | For_loop { index; from_; to_; body; axis } ->
      walk_for_loop env pos ~index ~from_ ~to_ ~axis ~body
  | Zero_out tn ->
      check_raw_node_traced env ~at:"zeroing" tn;
      if can_store_stmt env pos ~deferred:(Hash_set.mem env.deferred_nested tn) tn then
        store_statement env ~capture_hit:None ~guarded:pos.guarded ~in_scan:pos.in_scan
          ~enclosing:pos.enclosing ~enclosing_locals:pos.enclosing_locals tn llc;
      finish_phase2_setter env ~in_storage_pass:pos.in_storage_pass tn;
      llc
  | Set { tn; idcs; llsc; debug } ->
      (* gh-ocannl-1514: a store made inside a capture walk stores [result], so a hit in this node's
         own code refuses it like the capture's; gh-ocannl-1620: so does a covered scratch read met
         outside one. *)
      walk_setter env pos ~tn ~prec:(tn_prec tn) ~rhs:llsc
        ~rebuild:(fun llsc -> Set { tn; idcs; llsc; debug })
        ~stored_stmt:Fn.id
        ~capture_hit:(fun () -> statement_hit env tn)
  | Set_from_vec { tn; idcs; length; vec_unop; arg = arg_scalar, arg_prec; debug } ->
      (* gh-509 task 4: store the raw statement (argument not rewritten), see
         [proc_contains_set_from_vec]. The emitted statement remains [result]. The raw statement
         inlines nothing, so a capture's hit cannot reach it -- except a read of routine-local
         scratch, which the raw statement keeps (gh-ocannl-1620). *)
      walk_setter env pos ~tn ~prec:arg_prec ~rhs:arg_scalar
        ~rebuild:(fun arg_scalar ->
          Set_from_vec { tn; idcs; length; vec_unop; arg = (arg_scalar, arg_prec); debug })
        ~stored_stmt:(Fn.const llc)
        ~capture_hit:(fun () ->
          match statement_hit env tn with
          | Some (Capture_reads_local _ as hit) -> Some hit
          | _ -> None)
  | Set_local (id, llsc) ->
      let prec = tn_prec id.tn in
      let in_scope_locals =
        rhs_in_scope_locals env ~opaque:pos.opaque ~enclosing:pos.enclosing
          ~visible_locals:pos.visible_locals ~prec llsc
      in
      Set_local (id, virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok:false ~prec llsc)
  | Declare_local { id; _ } ->
      pos.visible_locals := Set.add !(pos.visible_locals) id;
      llc
  | Comment _ -> llc
  | Staged_compilation _ -> llc
  | Workgroup_barrier -> llc
  (* Unreachable pre-schedule (visit tracing already rejected it); kept opaque. *)
  | Tile_mma _ -> llc
  (* gh-466: unreachable — [Set_dynamic] is produced after virtualization; kept opaque. *)
  | Set_dynamic _ -> llc
  (* gh-651: a candidate captured inside the guard would be stored without it and replayed unguarded
     at every read site. The flag rides down into [check_and_store_virtual], which rejects such a
     candidate as [Non_virtual 142] — the same verdict the walk's own [If] arm gives an interior
     guard. The CONDITION is evaluated whenever this statement is reached, so it inherits the
     enclosing flag rather than the one this [If] establishes. Lifting this (prepending the guard to
     the stored computation) is adjacent to the Block virtualizer's range-guard machinery. *)
  | If { cond = c, prec; body } ->
      (* gh-ocannl-2052: the condition precedes the guarded body in program order; [C_syntax.pp_ll]
         emits the condition's [Local_scope] definitions and the [if] in one enclosing block, so
         live condition binders stay visible inside [body]. *)
      let in_scope_locals =
        rhs_in_scope_locals env ~opaque:pos.opaque ~enclosing:pos.enclosing
          ~visible_locals:pos.visible_locals ~prec c
      in
      let c = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok:false ~prec c in
      let enclosing_locals = seq_declared_locals pos.enclosing_locals body in
      let body =
        virtual_walk_proc env
          { pos with guarded = true; enclosing_locals; visible_locals = ref in_scope_locals }
          body
      in
      If { cond = (c, prec); body }

and walk_setter env (pos : walk_pos) ~tn ~prec ~rhs ~rebuild ~stored_stmt ~capture_hit =
  check_raw_node_traced env ~at:"write" tn;
  let known = Tn.Placements.known_non_virtual env.optim_ctx.placements tn in
  let next = if known then pos.process_for else Set.add pos.process_for tn in
  (* gh-ocannl-616: a footprint read may sit only in the right-hand side of a MATERIALIZED
     consumer's setter, in a top-level statement writing nothing else, unguarded, outside a scan,
     and not in a subtree being captured as a template — anywhere else the read would reach a stored
     template (which a later routine may replay, where the scratch does not exist), a statement
     cleanup drops, or a position the prologue cannot be hoisted from. *)
  let footprint_ok =
    known && (not pos.in_storage_pass) && (not pos.guarded) && (not pos.in_scan)
    && Set.equal env.current_writers (Set.singleton (module Tnode) tn)
  in
  let deferred = Hash_set.mem env.deferred_nested tn in
  let will_store = can_store_stmt env pos ~deferred tn in
  let rhs' =
    owning_rhs env tn (fun () ->
        let opaque = rhs_opaque env ~opaque:pos.opaque ~will_store tn in
        let in_scope_locals =
          rhs_in_scope_locals env ~opaque ~enclosing:pos.enclosing
            ~visible_locals:pos.visible_locals ~prec rhs
        in
        virtual_walk_scalar env
          { pos with opaque; process_for = next }
          ~in_scope_locals ~footprint_ok ~prec rhs)
  in
  let result = rebuild rhs' in
  if can_store_stmt env pos ~deferred tn then
    store_statement env ~capture_hit:(capture_hit ()) ~guarded:pos.guarded ~in_scan:pos.in_scan
      ~enclosing:pos.enclosing ~enclosing_locals:pos.enclosing_locals tn (stored_stmt result);
  finish_phase2_setter env ~in_storage_pass:pos.in_storage_pass tn;
  result

and walk_for_loop env (pos : walk_pos) ~index ~from_ ~to_ ~axis ~body =
  let wrap body = For_loop { index; from_; to_; axis; body } in
  (* What an inner candidate's capture would be replaying: this loop is outside any subtree stored
     below it (gh-651 loop half). *)
  let enclosing' = (index, (from_, to_)) :: pos.enclosing in
  let enclosing_locals' = seq_declared_locals pos.enclosing_locals body in
  let body_pos ~in_storage_pass =
    {
      pos with
      in_storage_pass;
      enclosing = enclosing';
      enclosing_locals = enclosing_locals';
      visible_locals = ref !(pos.visible_locals);
    }
  in
  if pos.in_storage_pass then (
    (* gh-ocannl-2551: defer candidates claimed by this nested live [For_loop] out of outer Phase 1
       in program order so bare inner setters do not hit per-statement [store_statement] without
       their binding loop, while later outer setters (direct or transitive via
       [close_replay_scalar]) retain [Get] for [close_replay] and earlier bare writes before this
       loop keep provisional capture. *)
    List.iter
      (loop_candidates env ~process_for:pos.process_for ~owned:pos.owned index body)
      ~f:(Hash_set.add env.deferred_nested);
    wrap (virtual_walk_proc env (body_pos ~in_storage_pass:true) body))
  else
    let candidates = loop_candidates env ~process_for:pos.process_for ~owned:pos.owned index body in
    match candidates with
    | [] -> wrap (virtual_walk_proc env (body_pos ~in_storage_pass:false) body)
    | _ ->
        let owned' = List.fold candidates ~init:pos.owned ~f:Set.add in
        let stored_candidates = List.filter candidates ~f:(walk_stores env) in
        let prior_comps =
          List.map stored_candidates ~f:(fun tn -> (tn, Map.find env.optim_ctx.computations tn))
        in
        (* Phase 1 -- store, sequentially in source order. For candidate [k], its stored loop is
           processed with [process_for] containing [k] AND every later (not-yet-stored) candidate.
           Keeping the not-yet-stored candidates in [process_for] leaves their [Get]s intact, so a
           sibling setter (e.g. an in-loop materialized consumer) that reads a later candidate does
           NOT trigger [inline_computation] before that candidate is stored (which would raise the
           stale optimize_ctx error). Earlier candidates are already stored and are left OUT, so
           [k]'s own setter can inline them (forward provider chains). [owned'] suppresses
           per-statement auto-store for outer shared-loop candidates; [deferred_nested] (populated
           in program order as Phase 1 enters each nested live [For_loop], gh-ocannl-2551) does the
           same for nested-loop candidates and retains later reads of them for [close_replay], while
           Phase 2 enters their owning loops with [in_storage_pass = false] and captures them
           normally. [check_and_store_virtual] stores the whole body, and [inline_computation] (via
           [instantiate_computations]) filters it to [k]'s own setters at replay, so the irrelevant
           sibling setters left un-rewritten here are dropped. A raw read of a later or nested-loop
           candidate in [k]'s own setter is served at consumption time by [close_replay]. *)
        List.iteri candidates ~f:(fun k tn ->
            if walk_stores env tn then (
              check_raw_node_traced env ~at:"loop-carried write" tn;
              let store_pf = List.fold (List.drop candidates k) ~init:pos.process_for ~f:Set.add in
              (* Snapshot the persistent computations map right before this candidate's capture walk
                 (including earlier accepted candidates) so provisional bare stores inside the
                 capture roll back in O(1) when the walk finishes. *)
              let pre_capture_computations = env.optim_ctx.computations in
              (* gh-ocannl-1514: the hits of this capture, [tn] owning the code outside every setter
                 (see [active_capture]). *)
              let hits = Hashtbl.create (module Tnode) in
              env.capture <- Some { candidate = tn; owner = tn; hits };
              let stored =
                (* gh-509 task 4: vector-store producers are stored raw, see
                   [proc_contains_set_from_vec]. *)
                if proc_contains_set_from_vec tn body then (
                  let raw = wrap body in
                  Option.iter (raw_local_read env tn raw) ~f:(fun hit ->
                      ignore (Hashtbl.add hits ~key:tn ~data:hit : [ `Ok | `Duplicate ]));
                  raw)
                else
                  (* gh-ocannl-1469: this walk becomes [tn]'s stored template, which replays with
                     the read site's index substituted for its write index's symbols — so their
                     loops decide no [Where] here (see [decision_loops]). *)
                  let opaque s = pos.opaque s || write_index_mentions tn s (wrap body) in
                  wrap
                    (virtual_walk_proc env
                       {
                         (body_pos ~in_storage_pass:true) with
                         opaque;
                         process_for = store_pf;
                         owned = owned';
                       }
                       body)
              in
              env.capture <- None;
              env.optim_ctx <- { env.optim_ctx with computations = pre_capture_computations };
              Hash_set.clear env.deferred_nested;
              (* The stored subtree is rooted AT this loop, so [pos.enclosing] (not [enclosing'])
                 and [pos.enclosing_locals] (not [enclosing_locals']) are what it fails to
                 contain. *)
              env.optim_ctx <-
                check_and_store_virtual env.optim_ctx ~capture_hit:(Hashtbl.find hits tn)
                  ~guarded:pos.guarded ~in_scan:pos.in_scan ~enclosing:pos.enclosing
                  ~enclosing_locals:pos.enclosing_locals tn env.static_indices stored));
        (* Phase 2 -- emit. Restore pre-loop computations for candidates still virtual and make each
           candidate's new computation visible only once its writes in [body] finish
           (gh-ocannl-2510), so a reader positioned before a sibling write cannot load inputs that
           are only initialized later in the loop body. *)
        let after_comps =
          List.map stored_candidates ~f:(fun tn -> (tn, Map.find env.optim_ctx.computations tn))
        in
        let live_candidates =
          let plc = env.optim_ctx.placements in
          List.filter stored_candidates ~f:(fun tn -> not (Tn.Placements.known_non_virtual plc tn))
          |> Set.of_list (module Tnode)
        in
        let setter_counts = count_live_setters live_candidates body in
        let is_top_level = List.is_empty pos.enclosing in
        List.iter2_exn prior_comps after_comps ~f:(fun (tn, prior) (_, after) ->
            if Set.mem live_candidates tn then
              match Hashtbl.find setter_counts tn with
              | Some count when count > 0 ->
                  set_computations_opt env tn prior;
                  Hashtbl.set env.phase2_pending ~key:tn
                    ~data:{ remaining = count; started = false; is_top_level; after_comp = after }
              | _ -> ());
        let emitted_body =
          Exn.protect
            ~f:(fun () ->
              virtual_walk_proc env { (body_pos ~in_storage_pass:false) with owned = owned' } body)
            ~finally:(fun () ->
              List.iter after_comps ~f:(fun (tn, after) ->
                  Hashtbl.remove env.phase2_pending tn;
                  set_computations_opt env tn after))
        in
        wrap emitted_body

and virtual_walk_read env (pos : walk_pos) ~in_scope_locals ~footprint_ok (r : read) : read =
  let loop = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok in
  match r with
  | Read_constant _ | Read_constant_bits _ | Read_local _ | Read_merge_buffer _ -> r
  | Read_get (tn, _) when is_deferred_read env ~process_for:pos.process_for tn ->
      (* [Get_local]/[Read_local] will replace this read during [inline_computation] if [tn] remains
         virtual. *)
      r
  | Read_get (tn, indices) ->
      check_raw_node_traced env ~at:"read" tn;
      let plc = env.optim_ctx.placements in
      if Tn.Placements.known_non_virtual plc tn then (
        (* Review round 13: [Local] is non-virtual yet does NOT persist across routines — a node an
           earlier routine materialized as routine-local scratch has no buffer a later routine can
           read. [Local] is only ever an earlier routine's finalization decision (never declared
           intent, never decided during optimization), so a [Local] node here is inherited, whether
           or not a computation of it is in the table. gh-ocannl-1620: a read this routine's own
           writes cover reads this routine's scratch and executes; no template may hold it (see
           [local_dependents]) unless its owner is already committed virtual ([carried_local_read],
           gh-ocannl-1645; its replays are judged where they land, gh-ocannl-1646). *)
        (if Tn.Placements.known_not_materialized plc tn then
           (* gh-ocannl-1551: during a capture walk, a hit (see [active_capture]), covered or
              not. *)
           match env.capture with
           | Some { owner; _ } ->
               if not (carried_local_read env ~owner tn) then
                 record_hit env (Capture_reads_local tn)
           | None ->
               if walk_local_read_covered env tn then (
                 if
                   not
                     (Option.exists env.rhs_owner ~f:(fun owner -> carried_local_read env ~owner tn))
                 then record_local_dependent env tn)
               else raise (Utils.User_error (inherited_local_read_rejection tn)));
        r)
      else if capture_reads_inherited_merge env tn then r
      else if Hashtbl.mem env.footprint_scoped tn then
        footprint_get env ~opaque:pos.opaque ~process_for:pos.process_for ~footprint_ok tn indices
          ~enclosing:pos.enclosing ~in_scope_locals
      else
        inline_get env ~opaque:pos.opaque ~process_for:pos.process_for tn indices
          ~enclosing:pos.enclosing ~in_scope_locals
  | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = v, prec } ->
      (* Review round 12: a dynamically-indexed read cannot be served by recomputation (the gather
         index is only known at runtime), so a LOCAL table materializes — but an INHERITED table has
         no setter left in any schedule, and letting it reach cleanup produces the cryptic
         already-virtual provenance collision. Fail actionably here. *)
      let plc = env.optim_ctx.placements in
      if
        Hash_set.mem env.inherited_tns tn
        && ((not (Tn.Placements.known_non_virtual plc tn))
           (* Round 13: [Local] passes [known_non_virtual] yet does not persist across routines —
              only a persistent materialized table can serve the gather. *)
           || Tn.Placements.known_not_materialized plc tn)
      then
        raise
          (Utils.User_error
             (Stdlib.Format.asprintf
                "the deferred computation of %a, stored by an earlier routine of this compilation \
                 lineage, is read as a dynamic-gather table in this routine: dynamically-indexed \
                 reads cannot be served by inlining, and no routine writes a persistent buffer for \
                 the node. %s"
                Tn.Debug_name.pp (Tn.debug_name tn) materialize_remedy));
      (* gh-ocannl-734: the LOCAL table's materialization, which the paragraph above always asserted
         but never performed. Leaving it undecided here let the node stay a virtualization
         candidate: its setter then reached [cleanup_virtual_llc]'s [Set] arm first, was committed
         [Virtual 152] and dropped as dead, and cleanup's own [Get_dynamic] arm hit the resulting
         [152 -> 17] collision. Deciding it here is what the sibling lane-extract gather already
         does for its counter ([Never_virtual 146]). *)
      if Tn.Placements.known_virtual plc tn then
        raise
          (Utils.User_error
             (virtualized_gather_table_rejection tn
                ~decided_by:"declared virtual, or committed virtual before this read"));
      walk_place env tn Never_virtual Surviving_read;
      Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = (loop ~prec v, prec) }
  | Read_local_scope opts ->
      let enclosing_locals = seq_declared_locals (Set.add pos.enclosing_locals opts.id) opts.body in
      Read_local_scope
        {
          opts with
          body =
            virtual_walk_proc env
              {
                pos with
                process_for = Set.add pos.process_for opts.id.tn;
                enclosing_locals;
                visible_locals = ref (Set.add in_scope_locals opts.id);
              }
              opts.body;
        }
  | Read_round (inner, t) ->
      Read_round (virtual_walk_read env pos ~in_scope_locals ~footprint_ok inner, t)

and virtual_walk_scalar env (pos : walk_pos) ~in_scope_locals ~footprint_ok ~prec (llsc : scalar_t)
    : scalar_t =
  let loop ~prec sc = virtual_walk_scalar env pos ~in_scope_locals ~footprint_ok ~prec sc in
  let walk_read = virtual_walk_read env pos ~in_scope_locals ~footprint_ok in
  match llsc with
  | Constant _ | Constant_bits _ | Get_local _ | Get_merge_buffer _ | Embed_index _ -> llsc
  | Get (tn, indices) -> scalar_of_read (walk_read (Read_get (tn, indices)))
  | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
      scalar_of_read (walk_read (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
  | Local_scope { id; body; orig_indices; mint } ->
      scalar_of_read (walk_read (Read_local_scope { id; body; orig_indices; mint }))
  | Round_read (r, t) -> Round_read (walk_read r, t)
  (* Projected operands never run, so do not instantiate their reads; preserve an RNG pin carried
     only by the discarded operand via {!Ll_interval.For_low_level.strip_or_pin_projection}
     (gh-ocannl-2946). *)
  | Binop (Arg1, (value, p1), (discarded, _)) ->
      strip_or_pin_projection ~op:Ops.Arg1 ~kept_arg:(loop ~prec value, p1) ~discarded
  | Binop (Arg2, (discarded, _), (value, p2)) ->
      strip_or_pin_projection ~op:Ops.Arg2 ~kept_arg:(loop ~prec value, p2) ~discarded
  | Ternop _ | Binop _ | Unop _ ->
      let walk_conditional ~prec sub =
        let sub_locals =
          Set.union in_scope_locals
            (env_sibling_scope_binders env ~opaque:pos.opaque ~enclosing:pos.enclosing ~prec sub)
        in
        virtual_walk_scalar env pos ~in_scope_locals:sub_locals ~footprint_ok ~prec sub
      in
      walk_scalar_operands ~walk_conditional
        ~decided:(decide env ~opaque:pos.opaque ~enclosing:pos.enclosing)
        ~prec ~walk:loop llsc

let virtual_llc ?(fresh_symbol = Indexing.get_symbol) ?(fresh_scope = get_scope) ?only_store
    ~(live_local : Tn.t -> [ `Unread | `Covered | `Uncovered ]) (optim_ctx : optimize_ctx)
    (traced_store : traced_store) reverse_node_map static_indices
    ~(footprint_scoped : (Tn.t, Tn.provenance option) Hashtbl.t)
    ~(footprint_retracted : Tnode.t Hash_set.t) (llc : t) :
    t * Tnode.t Hash_set.t * Set.M(Scope_id).t * traced_store * optimize_ctx =
  (* The entry-time snapshot of inherited and merge-tainted deferred computations: everything in the
     table at this point was stored by an earlier routine of the lineage (this routine's own
     computations are stored during the walk below). A node found here with a merge-buffer-reading
     body is a cross-routine merge splice waiting to happen — [inline_computation] rejects its
     consumption. *)
  let inherited_tns = Hash_set.create (module Tnode) in
  let inherited_merge_tainted = Hash_set.create (module Tnode) in
  Map.iteri optim_ctx.computations ~f:(fun ~key ~data ->
      Hash_set.add inherited_tns key;
      if List.exists data ~f:(fun (_, body) -> computation_reads_merge ~self:key body) then
        Hash_set.add inherited_merge_tainted key);
  (* Top-level statement by statement: a footprint prologue is spliced right after the statement of
     its producer's last write, or ahead of the reader's when the producer is inherited; the [Seq]
     spine is rebuilt flat, which every later pass reads through [flat_lines] anyway. *)
  let stmts = Array.of_list (flat_lines [ llc ]) in
  let last_writer = Hashtbl.create (module Tnode) in
  Array.iteri stmts ~f:(fun i stmt ->
      Set.iter
        (statement_writers (Set.empty (module Tnode)) stmt)
        ~f:(fun tn -> Hashtbl.set last_writer ~key:tn ~data:i));
  let env =
    {
      capture = None;
      rhs_owner = None;
      local_dependents = Hashtbl.create (module Tnode);
      spliced_reads = Hash_set.create (module Tnode);
      deferred_nested = Hash_set.create (module Tnode);
      phase2_pending = Hashtbl.create (module Tnode);
      phase2_finished_top = Hash_set.create (module Tnode);
      retractable_observable_scopes = Hash_set.create (module Scope_id);
      current_stmt = 0;
      current_writers = Set.empty (module Tnode);
      last_writer;
      prologues = [];
      top_visible_locals = ref (Set.empty (module Scope_id));
      footprint_scoped;
      footprint_retracted;
      fresh_symbol;
      fresh_scope;
      only_store;
      live_local;
      optim_ctx;
      traced_store;
      reverse_node_map;
      static_indices;
      statics = Indexing.statics_set static_indices;
      inherited_tns;
      inherited_merge_tainted;
    }
  in
  let top_pos =
    {
      opaque = (fun _ -> false);
      process_for = Set.empty (module Tnode);
      owned = Set.empty (module Tnode);
      in_storage_pass = false;
      guarded = false;
      in_scan = false;
      enclosing = [];
      enclosing_locals = Set.empty (module Scope_id);
      visible_locals = env.top_visible_locals;
    }
  in
  let processed =
    Array.mapi stmts ~f:(fun i stmt ->
        env.current_stmt <- i;
        env.current_writers <- statement_writers (Set.empty (module Tnode)) stmt;
        Hash_set.clear env.phase2_finished_top;
        virtual_walk_proc env top_pos stmt)
  in
  let newly_materialized, optim_ctx =
    materialize_observable_readers ~stores:(walk_stores env) ~static_indices env.optim_ctx
      env.traced_store
  in
  let retractable_observable_scopes =
    if List.is_empty newly_materialized then Set.empty (module Scope_id)
    else
      let retract_set = Set.of_list (module Tnode) newly_materialized in
      Hash_set.fold env.retractable_observable_scopes
        ~init:(Set.empty (module Scope_id))
        ~f:(fun acc id -> if Set.mem retract_set id.tn then Set.add acc id else acc)
  in
  let optim_ctx =
    if Set.is_empty retractable_observable_scopes then optim_ctx
    else
      (* Stored computations are not walked by [cleanup_virtual_llc], so retract their
         post-final-write observable scopes here; [processed] and [prologues] (spliced into [result]
         below) retract in [cleanup_virtual_llc]'s [Local_scope] arm via
         [retractable_observable_scopes]. *)
      {
        optim_ctx with
        computations =
          Map.map optim_ctx.computations ~f:(fun comps ->
              List.map comps ~f:(fun (idcs, body) ->
                  (idcs, retract_proc retractable_observable_scopes body)));
      }
  in
  let before = Array.map stmts ~f:(fun _ -> []) and after = Array.map stmts ~f:(fun _ -> []) in
  (* Consed in program order, statements and operands left to right; reversed per slot below. *)
  List.iter env.prologues ~f:(fun (placement, nest) ->
      match placement with
      | `Before j -> before.(j) <- nest :: before.(j)
      | `After p -> after.(p) <- nest :: after.(p));
  let result =
    Array.to_list processed
    |> List.concat_mapi ~f:(fun i stmt -> List.rev before.(i) @ [ stmt ] @ List.rev after.(i))
    |> unflat_lines
  in
  (result, env.spliced_reads, retractable_observable_scopes, env.traced_store, optim_ctx)

(* Cleanup may resolve [Never_virtual] to [Local] / [On_device] and commit setter-only candidates
   [Virtual] while dropping their stores, so it must not be the first phase to decide a surviving
   read: otherwise its source-order walk can drop an undecided node's setter as [Virtual] before
   reaching the read that asks for [Never_virtual], turning a missing virtualizer arm into an
   order-dependent provenance collision. The [proc] match on [t] is intentionally exhaustive so a
   new statement constructor must declare whether and where it can contain a surviving read. *)
let validate_virtualization_decision_coverage ?retractable_observable_scopes
    (plc : Tn.Placements.open_) (llc : t) : unit =
  let undecided = ref (Set.empty (module Tn)) in
  let check tn =
    if Option.is_none (Tn.Placements.get plc tn) then undecided := Set.add !undecided tn
  in
  let rec proc (llc : t) : bool =
    match llc with
    | Noop -> false
    | Comment _ | Staged_compilation _ | Workgroup_barrier | Declare_local _ -> true
    | Seq (a, b) ->
        let a_survives = proc a in
        let b_survives = proc b in
        a_survives || b_survives
    | For_loop { body; _ } -> proc body
    | Scan_loop { carried; body; _ } ->
        (* Kept whole by cleanup: the body's setters are all non-virtual and the rotation is an
           effect on the carried locals. *)
        List.iter carried ~f:(fun c -> scalar c.init);
        ignore (proc body : bool);
        true
    | Zero_out tn -> Tn.Placements.known_non_virtual plc tn
    | Set { tn; llsc; _ } ->
        let survives = Tn.Placements.known_non_virtual plc tn in
        if survives then scalar llsc;
        survives
    | Set_from_vec { tn; arg = llsc, _; _ } ->
        let survives = Tn.Placements.known_non_virtual plc tn in
        if survives then scalar llsc;
        survives
    | Set_local (_, llsc) ->
        scalar llsc;
        true
    | Set_dynamic { dyn_value = dyn, _; llsc; _ } ->
        scalar dyn;
        scalar llsc;
        true
    | If { cond = c, _; body } ->
        let survives = proc body in
        if survives then scalar c;
        survives
    | Tile_mma { fallback; _ } ->
        ignore (proc fallback : bool);
        true
  and scalar (llsc : scalar_t) : unit =
    match llsc with
    | Get (tn, _) -> check tn
    | Get_dynamic { tn; dyn_value = dyn, _; _ } ->
        check tn;
        scalar dyn
    | Local_scope { id; body; _ } ->
        if not (scope_id_retracts_to_buffer ?retractable_observable_scopes plc id) then
          ignore (proc body : bool)
    | _ ->
        fold_scalar_children
          ~stmt:(fun () b -> ignore (proc b : bool))
          ~scalar:(fun () s -> scalar s)
          ~init:() llsc
  in
  ignore (proc llc : bool);
  if not (Set.is_empty !undecided) then
    let names =
      List.map (Set.to_list !undecided) ~f:(fun tn ->
          Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
      |> String.concat ~sep:", "
    in
    invalid_arg
      [%string
        "Low_level.virtual_llc decision-coverage seam: the post-pass code retains a tensor read \
         with no virtualization decision for %{names}. Every surviving Get / Get_dynamic must be \
         decided before cleanup."]

(** gh-ocannl-681: the scope-TARGET contract, companion to the scope-BODY contract
    {!Ll_scope.validate_scope_bodies} enforces. A [Local_scope] over [X] denotes THE INLINED
    COMPUTATION OF [X], so it means something only while [X] is virtual. Over a materialized [X] the
    body is not what a read of [X] yields — [X]'s own setter writes the buffer — so the optimizer
    cannot honour it, and used to answer by discarding it: [Set (X, Local_scope ...)] became
    [Set (X, Get X)], silently. That is a false green waiting to happen, and it happened twice. Two
    [test/operations/accum_width.ml] legs ran kernels literally spelling [acc[0] = acc[0]] while
    claiming to pin an accumulation width — the identity copy reproduced the expected value. And a
    hand-built scope over a FRESH node collapses the same way, because a node with no setter is
    decided non-virtual: [test/operations/affine_extraction.ml]'s sibling-operand probe said in its
    own comment that its scope nodes were "fresh (virtualizable) ... so the program below also
    survives [specialize_proc]", and they did not.

    The shape IS legal on the far side of the pipeline — [Schedule]'s materializing [Unroll] and
    [Partition] mints and [C_syntax.try_localize_serial_reduce] build exactly it over a materialized
    accumulator, and codegen renders it. One IR, two meanings, with nothing saying which side of
    [optimize] a program was on. This is the statement of which side: localizing a materialized
    accumulator is codegen's accumulator peel (gh-ocannl-693), and rejecting here is what keeps that
    the ONE route. IR already in the scope form reaches a backend past the optimizer, through
    [Context.lowering_as_written] ([Ll_test.optimize_scoped]).

    The optimizer's OWN scopes are exempt, and only they — the exemption is a retraction of its own
    decision, not of the caller's program. [virtual_llc] mints a scope at a [Get] of a node still
    virtual at that point; a later refusal can commit that node [Never_virtual], and then the
    surviving setter writes the very value the body recomputes, so rewriting back to a [Get] is
    sound. Hence the ids the pass was HANDED are threaded in: a scope in that set may not be
    rewritten away.

    gh-ocannl-704 settled that the retraction is not hypothetical. [virtual_llc] walks statements in
    SOURCE ORDER while a node's placement is a single mutable cell shared by the whole walk, so a
    refusal decided at a statement reached AFTER a read that already minted flips the node under an
    existing scope, and nothing revisits that scope in between. Both rejection families reach it:
    store time ([check_and_store_virtual]'s [Non_virtual 142] on a guarded LATER setter of a node an
    earlier statement already read) and consumption time ([inline_computation]'s [Non_virtual 13] at
    a second read the producer's index map cannot serve). Dropping the exemption would make
    [optimize] refuse IR it built itself; [test/operations/scope_over_materialized.ml] pins one
    witness of each family, with executed parity against the materialized reading. *)
let scope_target_rejection (id : scope_id) : string =
  Stdlib.Format.asprintf
    "the program wraps a computation of %a in a Local_scope (v%d), but %a is materialized in this \
     routine. A Local_scope over a node denotes the INLINED computation of that node, which is \
     meaningful only while the node is virtual: materialized, its own setter writes the buffer, \
     the scope body is not what a read of it yields, and honouring the scope would mean discarding \
     the body. Note that a node with no setter at all is decided non-virtual, so a scope over a \
     freshly created node lands here too -- declare such a scope's node virtual. Localizing a \
     MATERIALIZED accumulator is codegen's accumulator peel (gh-ocannl-693), not the virtualizer's \
     business: hand that form to a backend past the optimizer, through the \
     Context.lowering_as_written seam (Ll_test.optimize_scoped)."
    Tn.Debug_name.pp (Tn.debug_name id.tn) id.scope_id Tn.Debug_name.pp (Tn.debug_name id.tn)

(** The [Local_scope] ids occurring anywhere in [llc], at any depth: the scopes the optimization was
    handed, as opposed to the ones it mints. See {!scope_target_rejection}. Ids are collected whole
    rather than by their integer, because hand-built IR can mint two locals sharing an integer while
    naming different tensor nodes. *)
let input_scope_ids (llc : t) : Set.M(Scope_id).t =
  let rec proc acc (llc : t) = fold_stmt_children ~stmt:proc ~scalar ~init:acc llc
  and scalar acc (llsc : scalar_t) =
    let acc = match llsc with Local_scope { id; _ } -> Set.add acc id | _ -> acc in
    fold_scalar_children ~stmt:proc ~scalar ~init:acc llsc
  in
  proc (Set.empty (module Scope_id)) llc

(* A standalone observed zeroing (e.g. [Train.zero_params_grads] compiled before accumulation
   micro-steps) has no [Set] to virtualize: keep its [Zero_out] out of [tentative_constexpr] and
   cleanup's default-to-[Virtual] arm when the node is undecided, non-constant, unread in this
   routine, and observed so [seal] resolves it to [On_device], while still dropping [Zero_out] on
   constant literals, already-[Virtual] nodes, and assignment-bearing virtual nodes. *)
let is_standalone_observed_zero (plc : Tn.Placements.open_) (traced : traced_array) : bool =
  Option.is_none (Tn.Placements.get plc traced.tn)
  && (not (Tn.known_constant traced.tn))
  && Tn.Placements.is_observed_open plc traced.tn
  && traced.zeroed_out && (not traced.has_assignment) && not traced.read_by_other

let cleanup_virtual_llc ?retractable_observable_scopes ~traced_store
    (placements : Tn.Placements.open_) ~input_scopes ~static_indices (llc : t) :
    t * Tn.Placements.open_ =
  (* The walk's own cell: placements are committed in visiting order, and later visits read them. *)
  let plc = ref placements in
  let place tn mode provenance = plc := Tn.Placements.update !plc tn mode provenance in
  let note_scope_local (id : scope_id) provenance =
    if not (keeps_observable_scope !plc id.tn) then (
      assert (not (Tn.Placements.known_non_virtual !plc id.tn));
      place id.tn Virtual provenance)
  in
  (* The current position is within scope of the definitions of the process_for virtual arrays. *)
  let rec loop_proc ~env_dom (llc : t) : t option =
    let loop = loop_proc ~env_dom in
    match llc with
    | Noop -> None
    | Seq _ ->
        let body = List.filter_map ~f:loop @@ flat_lines [ llc ] in
        if List.is_empty body then None else Some (unflat_lines body)
    | For_loop ({ index; body; _ } as for_config) ->
        (* Recurse into the loop body. A shared loop may compute several tensors: the per-statement
           cases below drop (and force [Virtual]) the setters of virtual tensors and keep those of
           non-virtual tensors, so we must not drop the whole loop just because its index has a
           virtual owner. The loop is elided only when its cleaned body is empty. See #134. *)
        let env_dom = Set.add env_dom index in
        Option.map ~f:(fun body : t -> For_loop { for_config with body }) @@ loop_proc ~env_dom body
    | Scan_loop ({ index; carried; body; _ } as scan_config) ->
        (* gh-ocannl-696: kept whole -- every setter in the body is non-virtual ([Non_virtual 148])
           and the rotation is an effect on the carried locals; the state node is committed
           [Virtual] like a scope local's. *)
        let carried =
          List.map carried ~f:(fun c ->
              assert (not @@ Tn.Placements.known_non_virtual !plc c.prev.tn);
              place c.prev.tn Virtual Scope_local;
              { c with init = loop_scalar ~env_dom c.init })
        in
        let env_dom = Set.add env_dom index in
        let body = Option.value ~default:Noop (loop_proc ~env_dom body) in
        Some (Scan_loop { scan_config with carried; body })
    | Zero_out tn ->
        if not @@ Tn.Placements.known_non_virtual !plc tn then
          if Option.exists (Map.find traced_store tn) ~f:(is_standalone_observed_zero !plc) then
            Some llc
          else (
            (* #296: a tnode still not [known_non_virtual] by cleanup was never forced
               [Never_virtual] during tracing/virtualization, so it has no materialized reader left
               -- its only uses were inlined into [Local_scope] bodies. We therefore commit it to
               [Virtual] and drop this now-dead initializer. Provenance 151 = dropped from the
               [Zero_out] cleanup arm. *)
            place tn Virtual (Site "151:cleanup-dropped-zero-out");
            None)
        else Some llc
    | Set { tn; idcs; llsc; debug } ->
        if not @@ Tn.Placements.known_non_virtual !plc tn then (
          (* #296: same default-to-[Virtual] policy as the [Zero_out] arm above -- an undecided
             tnode has no materialized reader left after inlining, so commit it [Virtual] and drop
             the store. Provenance 152 = dropped from the [Set]/[Set_from_vec] cleanup arms. *)
          place tn Virtual (Site "152:cleanup-dropped-set");
          None)
        else (
          assert (
            Indexing.Index_vec.for_all idcs ~f:(function
              | Indexing.Iterator s -> Set.mem env_dom s
              | _ -> true));
          Some (Set { tn; idcs; llsc = loop_scalar ~env_dom llsc; debug }))
    | Set_from_vec { tn; idcs; length; vec_unop; arg = arg_scalar, arg_prec; debug } ->
        if not @@ Tn.Placements.known_non_virtual !plc tn then (
          (* #296: same default-to-[Virtual] policy as [Set]. A vector op that genuinely cannot be
             scalar-inlined was already forced [Never_virtual] (via [Non_virtual 140] in
             [inline_computation]), so reaching here means the node stayed virtual-eligible and its
             vector store is dead -- drop it. Provenance 152. *)
          place tn Virtual (Site "152:cleanup-dropped-set");
          None)
        else (
          assert (
            Indexing.Index_vec.for_all idcs ~f:(function
              | Indexing.Iterator s -> Set.mem env_dom s
              | _ -> true));
          Some
            (Set_from_vec
               {
                 tn;
                 idcs;
                 length;
                 vec_unop;
                 arg = (loop_scalar ~env_dom arg_scalar, arg_prec);
                 debug;
               }))
    | Set_local (id, llsc) ->
        note_scope_local id Scope_local;
        Some (Set_local (id, loop_scalar ~env_dom llsc))
    | Declare_local _ -> Some llc
    | Comment _ -> Some llc
    | Staged_compilation _ -> Some llc
    | Workgroup_barrier -> Some llc
    (* Unreachable pre-schedule; kept opaque. *)
    | Tile_mma _ -> Some llc
    (* gh-466: defensive — [Set_dynamic] is produced after cleanup; a scatter target is always
       materialized. Keep, recursing like the [Set] arm. *)
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value = v, prec; llsc; debug } ->
        place tn Never_virtual Surviving_read;
        (* gh-ocannl-1974: last operand first, spelled -- the scalar walk commits placements and
           retracts scopes, so the order can decide a retraction and which error is raised. *)
        let llsc = loop_scalar ~env_dom llsc in
        let v = loop_scalar ~env_dom v in
        Some (Set_dynamic { tn; idcs; dyn_axis; dyn_value = (v, prec); llsc; debug })
    | If { cond = c, prec; body } ->
        (* The guard is elided when its cleaned body is empty, like an empty loop. *)
        Option.map (loop_proc ~env_dom body) ~f:(fun body : t ->
            If { cond = (loop_scalar ~env_dom c, prec); body })
  and loop_read ~env_dom (r : read) : read =
    let loop = loop_scalar ~env_dom in
    match r with
    | Read_constant _ | Read_constant_bits _ | Read_merge_buffer _ -> r
    | Read_get (a, indices) ->
        (* #296: keep the placement update here. A [Get] surviving into cleaned code reads a
           materialized array, but its target's mode is not guaranteed finalized before this point:
           cleanup is itself the phase that commits surviving reads to [Never_virtual] (a node read
           here but only written under a virtualized setter is decided right now), so this update is
           the commitment point, not a redundant re-assertion. Mirrors the [Get_dynamic] arm just
           below. Provenance 17. *)
        if Tn.Placements.known_virtual !plc a then
          raise
            (Utils.User_error
               (Stdlib.Format.asprintf
                  "a buffer read of %a survived inlining, but the node is virtual (%s) and has no \
                   buffer. %s"
                  Tn.Debug_name.pp (Tn.debug_name a) (Tn.Placements.debug !plc a) materialize_remedy));
        place a Never_virtual Surviving_read;
        assert (
          Indexing.Index_vec.for_all indices ~f:(function
            | Indexing.Iterator s -> Set.mem env_dom s
            | _ -> true));
        r
    | Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = v, prec } ->
        (* gh-343: defensive -- the table is a materialized read; recurse into the dynamic index. *)
        (* gh-ocannl-734: [virtual_llc]'s own [Get_dynamic] arm decides every table it walks, so a
           table still virtual here was never seen by that arm (a [Get_dynamic] minted after
           virtualization over a node this cleanup then virtualized). Report it rather than letting
           the update below answer with a bare provenance collision. *)
        if Tn.Placements.known_virtual !plc tn then
          raise
            (Utils.User_error
               (virtualized_gather_table_rejection tn
                  ~decided_by:"its setter was inlined into the read sites and dropped as dead"));
        place tn Never_virtual Surviving_read;
        Read_get_dynamic { tn; idcs; dyn_axis; dyn_value = (loop v, prec) }
    | Read_local_scope { id; body; orig_indices; mint } ->
        assert (
          Indexing.Index_vec.for_all orig_indices ~f:(function
            | Indexing.Iterator s -> Set.mem env_dom s
            | _ -> true));
        if scope_id_retracts_to_buffer ?retractable_observable_scopes !plc id then (
          (* gh-ocannl-681: the pass may retract a scope IT minted -- the node was a virtualization
             candidate at that read site and a later refusal committed it [Never_virtual], or
             [materialize_observable_readers] committed it [On_device] after its final write, so the
             setter that now survives writes the very value the body recomputes -- but never one it
             was handed. See {!scope_target_rejection}. *)
          if Set.mem input_scopes id then
            invalid_arg ("Low_level.cleanup_virtual_llc: " ^ scope_target_rejection id);
          Read_get (id.tn, orig_indices))
        else
          let body = Option.value_exn ~here:[%here] @@ loop_proc ~env_dom body in
          (* An observable reader's buffer holds its last value. An earlier capture can still
             require an older computation, which has its own lexical scope. *)
          note_scope_local id (Site "18:inlined-scope");
          Read_local_scope { id; orig_indices; body; mint }
    | Read_local id ->
        note_scope_local id Scope_local;
        r
    | Read_round (inner, t) -> Read_round (loop_read ~env_dom inner, t)
  and loop_scalar ~env_dom (llsc : scalar_t) : scalar_t =
    let loop = loop_scalar ~env_dom in
    match llsc with
    | Constant _ | Constant_bits _ | Get_merge_buffer _ -> llsc
    | Get (a, indices) -> scalar_of_read (loop_read ~env_dom (Read_get (a, indices)))
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value } ->
        scalar_of_read (loop_read ~env_dom (Read_get_dynamic { tn; idcs; dyn_axis; dyn_value }))
    | Local_scope { id; body; orig_indices; mint } ->
        scalar_of_read (loop_read ~env_dom (Read_local_scope { id; body; orig_indices; mint }))
    | Get_local id -> scalar_of_read (loop_read ~env_dom (Read_local id))
    | Round_read (r, t) -> Round_read (loop_read ~env_dom r, t)
    | Embed_index (Fixed_idx _ | Sub_axis) -> llsc
    | Embed_index (Iterator s) ->
        assert (Set.mem env_dom s);
        llsc
    | Embed_index (Affine { symbols; _ }) ->
        List.iter symbols ~f:(fun (_, s) -> assert (Set.mem env_dom s));
        llsc
    | Embed_index (Concat syms) ->
        List.iter syms ~f:(fun s -> assert (Set.mem env_dom s));
        llsc
    | Ternop (op, (llv1, prec1), (llv2, prec2), (llv3, prec3)) ->
        let v3 = loop llv3 in
        let v2 = loop llv2 in
        let v1 = loop llv1 in
        Ternop (op, (v1, prec1), (v2, prec2), (v3, prec3))
    | Binop (op, (llv1, prec1), (llv2, prec2)) ->
        let v2 = loop llv2 in
        let v1 = loop llv1 in
        Binop (op, (v1, prec1), (v2, prec2))
    | Unop (op, (llsc, prec)) -> Unop (op, (loop llsc, prec))
  in
  let static_indices = Indexing.statics_set static_indices in
  (* gh-611: a routine whose every statement virtualizes away is legal, not a crash — its runtime
     schedule is empty while its stored computations and placements persist in the lineage, awaiting
     consumption by later routines (the incremental flows: [Context.decide_inline], the as-written
     seam, the documented cross-routine computation sharing). *)
  let llc = Option.value ~default:Noop @@ loop_proc ~env_dom:static_indices llc in
  (llc, !plc)

module For_low_level = struct
  let statement_writers = statement_writers
  let virtual_llc = virtual_llc
  let input_scope_ids = input_scope_ids
  let is_standalone_observed_zero = is_standalone_observed_zero
  let cleanup_virtual_llc = cleanup_virtual_llc
end
