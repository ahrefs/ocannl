open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_precision
open Ll_precision.For_low_level
open Ll_interval.For_low_level
open Ll_queries.For_low_level
open Ll_gates.For_low_level
open Ll_routine
open Ll_tracing.For_low_level

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_LOW_LEVEL=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_LOW_LEVEL"]

(* Review round 2 of the gh-610/611 PR: the refusal of a cross-routine merge splice, shared by the
   consumption-time check ([inline_computation]) and the store that a capture walk's merge-tainted
   read refuses on a node that cannot fall back to materialization (gh-ocannl-1514). *)
let cross_routine_merge_splice_rejection (tn : Tn.t) : string =
  Stdlib.Format.asprintf
    "the deferred computation of %a was stored by an earlier routine of this compilation lineage \
     and reads a merge buffer: merge-buffer contents are transient to the routine receiving the \
     transfer, so the computation cannot be consumed across routines. %s"
    Tn.Debug_name.pp (Tn.debug_name tn) materialize_remedy

(* gh-ocannl-1551: the refusal of a read of an INHERITED node that an earlier routine of the lineage
   placed as routine-local ([Local]) scratch, shared by [virtual_llc]'s read arm and the store a
   capture walk's hit of it refuses on a node that cannot fall back to materialization, and the
   emitted-code check of every read of it ([refuse_uncovered_local_reads], gh-ocannl-1646, which
   also reaches the reads a stored template replays). *)
let inherited_local_read_rejection (tn : Tn.t) : string =
  Stdlib.Format.asprintf
    "the node %a was computed as routine-local scratch by an earlier routine of this compilation \
     lineage: its buffer does not persist, so a later routine can read it only where its own \
     earlier writes cover every cell read, and this routine reads it (directly, or through a \
     deferred computation that reads it) without such writes. Write %a in this routine before the \
     read, or request a materialized buffer with %s on the original producing compile."
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)
    (Tn.requests_phrase [ Materialize ])

(* gh-ocannl-793: an inlined read of a virtual node for which neither this routine nor an earlier
   routine of the lineage stored a computation. The decider never virtualizes a read-before-write
   node it decides itself, so a node this routine writes got here through a [Virtual] placement made
   elsewhere: an intent, or an earlier routine. *)
let missing_computation_rejection (plc : Tn.Placements.open_) ~written_here (tn : Tn.t) : string =
  let name = Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn) in
  let cause =
    if written_here then
      [%string
        "This routine writes %{name}, but reads it before it does, or reads its own previous value \
         -- an =: whose right-hand side names %{name}, or =+ and the other accumulations without \
         the =: prefix: such a node carries state from one run of the routine to the next, which a \
         virtual node has no buffer to hold."]
    else
      "No routine compiled into this context computes it: the context passed in does not descend \
       from the compilation of the routine that does."
  in
  [%string
    "the node %{name} is placed virtual (%{Tn.debug_memory_mode (Tn.Placements.get plc tn)}), but \
     neither this routine nor an earlier routine of its compilation lineage stored a computation \
     to inline at its reads. %{cause} Drop the placement that made it virtual or request \
     persistent storage. %{materialize_remedy}"]

(* Why [instantiate_computations] can refuse a read site, for the two refusals below, which name
   every cause beside the code. *)
let uninlinable_causes =
  "unsupported indexing or vector form for inlining, a guard of the computation that would fall \
   back, at a cell no write of it reaches, on a value no write put there, or a first write that \
   reads the cell's previous value, which only a buffer holds"

(* gh-ocannl-1551: the refusal of an INHERITED computation that cannot be instantiated at a read
   site ([code] is [instantiate_computations]' rejection), shared like the one above. *)
let inherited_uninlinable_rejection (tn : Tn.t) ~(code : Tn.rejection) : string =
  Stdlib.Format.asprintf
    "the deferred computation of %a, stored by an earlier routine of this compilation lineage, \
     could not be inlined at a read site of this routine (rejection %s: %s): no routine writes the \
     node's buffer, so the read cannot fall back to a materialized access. %s"
    Tn.Debug_name.pp (Tn.debug_name tn) (Tn.rejection_to_string code) uninlinable_causes
    materialize_remedy

(* gh-ocannl-1897: the same refusal for a node DECLARED virtual, which has no materialization to
   decline to either -- before, it surfaced as the placement table's "already virtual" collision. *)
let declared_uninlinable_rejection (tn : Tn.t) ~(code : Tn.instantiation_rejection) : string =
  Stdlib.Format.asprintf
    "%a is declared virtual, but its computation could not be inlined at a read site of this \
     routine (rejection %s: %s), and a node declared virtual has no buffer to read instead. \
     Initialize every cell the routine reads (e.g. with an =: assignment covering the node). Or \
     request a stored result. %s"
    Tn.Debug_name.pp (Tn.debug_name tn)
    (Tn.rejection_to_string (At_instantiation code))
    uninlinable_causes materialize_remedy

(* Storage refuses before any read site is considered. A virtual decision may be declared intent or
   an earlier routine's commitment; retain its provenance and give only the materialization remedy,
   since initializing cells cannot repair a store-time legality refusal (gh-ocannl-2048). *)
let virtual_unstorable_rejection (tn : Tn.t) ~(decided_by : Tn.provenance)
    ~(code : Tn.capture_rejection) : string =
  Stdlib.Format.asprintf
    "%a is virtual in this compilation lineage (decision %s), but its computation could not be \
     stored for inlining (rejection %s: store-time inlining check failed). %s"
    Tn.Debug_name.pp (Tn.debug_name tn)
    (Tn.provenance_to_string decided_by)
    (Tn.rejection_to_string (At_capture code))
    materialize_remedy

let virtual_replay_remedy (tn : Tn.t) ~(placement : string) : string =
  Stdlib.Format.asprintf "%a is virtual (%s) and has no buffer. %s" Tn.Debug_name.pp
    (Tn.debug_name tn) placement materialize_remedy

let cyclic_virtual_replay_rejection (tn : Tn.t) ~(placement : string) : string =
  Stdlib.Format.asprintf
    "cyclic virtual replay: expanding a retained read of %a reached %a itself, but %s"
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)
    (virtual_replay_remedy tn ~placement)

let shared_loop_mid_write_rejection (tn : Tn.t) ~(placement : string) : string =
  Stdlib.Format.asprintf
    "shared-loop mid-write read: cannot inline %a between two writes of %a in the same shared \
     loop, because %s"
    Tn.Debug_name.pp (Tn.debug_name tn) Tn.Debug_name.pp (Tn.debug_name tn)
    (virtual_replay_remedy tn ~placement)

(* gh-ocannl-1514, gh-ocannl-1551, gh-ocannl-2510: a read a capture walk (see [virtual_llc]'s
   [capture]) met and left un-inlined, because the read would refuse the routine where it executes
   -- a merge-tainted computation, routine-local scratch, an uninstantiable inherited computation, a
   cyclic virtual replay, or a mid-write shared-loop read -- and the walk cannot tell whether it
   executes. *)
type capture_hit =
  | Capture_reads_merge of Tn.t
  | Capture_reads_local of Tn.t
  | Capture_read_uninlinable of Tn.t * Tn.rejection
  | Capture_cyclic_replay of Tn.t * string
  | Capture_mid_write_read of Tn.t * string
[@@deriving sexp_of]

(* The refusal the hit's read raises where it executes. *)
let capture_hit_rejection = function
  | Capture_reads_merge tn -> cross_routine_merge_splice_rejection tn
  | Capture_reads_local tn -> inherited_local_read_rejection tn
  | Capture_read_uninlinable (tn, code) -> inherited_uninlinable_rejection tn ~code
  | Capture_cyclic_replay (tn, placement) -> cyclic_virtual_replay_rejection tn ~placement
  | Capture_mid_write_read (tn, placement) -> shared_loop_mid_write_rejection tn ~placement

(* gh-ocannl-1653: the components of [self]'s stored template that a newly stored component [c]
   supersedes. A template replays as one scope local written by each component in turn, oldest first
   ([instantiate_computations]), and before this every store prepended, so a recompile in the
   lineage that ran a step added a whole copy of each re-stored node's components: every later read
   -- the recompiled routine's own included -- replayed them all, and a single-setter node
   recompiled once replayed with the range guards of a multi-component one. Two rules, both
   value-preserving by construction; everything else is prepended as before.

   - A RESET supersedes everything older: a component whose first statement is [Zero_out self]
   replays as [local := 0] at every read site, unconditionally, and older components write nothing
   but that local (each component's other locals are its own). The template becomes [c] alone. - A
   PLAIN component supersedes its newest alpha-equivalent twin. Plain: no read of [self] anywhere in
   it (inlined scopes included) and no statement-level local, staged or exotic statement, so it
   replays as a masked assignment [local := cond ? v : local] whose [v] does not depend on the
   local. Its mask comes only from its [def_args] against the read site's indices (and the
   template-wide component count), so an equivalent twin has the same mask and the same [v]: the
   twin is overwritten wherever it wrote and the identity elsewhere. Only when every component
   between the two is plain too: dropping the twin must not leave an accumulation replaying ahead of
   the local's first write. An accumulation (which reads [self]) is never dropped this way: two
   identical accumulations both contribute.

   Applied at store time, so the recompiled routine's own reads already replay the reduced list.
   Boundary: a re-trace whose template differs (its decisions changed between the compiles) still
   prepends. *)
let rec first_effective_statement (c : t) =
  match c with
  | Seq (a, b) -> (
      match first_effective_statement a with
      | Some _ as r -> r
      | None -> first_effective_statement b)
  | Noop | Comment _ -> None
  | c -> Some c

let plain_overwrite self (c : t) =
  let rec stmt ~top (c : t) =
    match c with
    | Noop | Comment _ | Zero_out _ -> true
    | Seq (a, b) -> stmt ~top a && stmt ~top b
    | For_loop { body; _ } -> stmt ~top body
    | Set { llsc; _ } -> scalar llsc
    | Set_local (_, llsc) -> (not top) && scalar llsc
    | Set_from_vec _ | Set_dynamic _ | Declare_local _ | Staged_compilation _ | Scan_loop _ | If _
    | Workgroup_barrier | Tile_mma _ ->
        false
  and scalar (sc : scalar_t) =
    match sc with
    | Get (tn, _) | Get_merge_buffer (tn, _) -> not (Tn.equal tn self)
    | Get_dynamic { tn; _ } when Tn.equal tn self -> false
    | _ -> not (exists_scalar_children ~stmt:(Fn.non (stmt ~top:false)) ~scalar:(Fn.non scalar) sc)
  in
  stmt ~top:true c

let supersede ~self ((at, body) as c) (current : (Indexing.Index_vec.t option * t) list) =
  match first_effective_statement body with
  | Some (Zero_out tn) when Tn.equal tn self -> [ c ]
  | _ when plain_overwrite self body ->
      let equivalent (at', body') =
        let equal_t, _, idx_equal = alpha_comparators () in
        equal_t body body' && Option.equal (Indexing.Index_vec.equal_by idx_equal) at at'
      in
      let rec drop_newest acc = function
        | [] -> current
        | s :: rest ->
            if equivalent s then List.rev_append acc rest
            else if plain_overwrite self (snd s) then drop_newest (s :: acc) rest
            else current
      in
      c :: drop_newest [] current
  | _ -> c :: current

let keeps_observable_scope plc tn =
  Option.exists (Tn.Placements.get plc tn) ~f:(fun (_, provenance) ->
      Tn.equal_provenance (Tn.leading_provenance provenance) Tn.Observed_reader_reads_local)

let scope_retracts_to_buffer plc tn =
  Tn.Placements.known_non_virtual plc tn && not (keeps_observable_scope plc tn)

let scope_id_retracts_to_buffer ?retractable_observable_scopes plc (id : scope_id) =
  Tn.Placements.known_non_virtual plc id.tn
  && ((not (keeps_observable_scope plc id.tn))
     || Option.exists retractable_observable_scopes ~f:(fun s -> Set.mem s id))

(* gh-ocannl-2258, gh-ocannl-2551: [Local_scope] binders living directly in a statement's scalar
   expression (outside any nested [Local_scope] body). [C_syntax.pp_local_defs] declares them in the
   containing statement's shared block and orders their dependencies, so sibling operands of the
   same statement can read them regardless of operand order. Dead [Where]/gated/projected operands
   are skipped so an elided scope cannot authorize a live sibling read, using each operand's slot
   evaluation precision ([operand_eval_precisions]) rather than its raw annotation (gh-ocannl-1709).
   Shared by placement/free-local analysis and read-site replay. *)
let scalar_sibling_scope_binders ?(scope_retracts = fun _ -> false)
    ?(init = Set.empty (module Scope_id)) ~decided ~prec (sc : scalar_t) =
  let empty = Set.empty (module Scope_id) in
  let rec go acc ~prec (sc : scalar_t) =
    match sc with
    | Local_scope { id; _ } -> if scope_retracts id.tn then acc else Set.add acc id
    | Get_dynamic { dyn_value = v, p; _ } -> go acc ~prec:p v
    | Binop (Arg1, (v, _), _) | Binop (Arg2, _, (v, _)) -> go acc ~prec v
    | Ternop (op, (va, pa), (vb, pb), (vc, pc)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
        let acc = go acc ~prec:slots.(0) va in
        match Ops.ternop_conditionality op with
        | Ops.All_three -> go (go acc ~prec:slots.(1) vb) ~prec:slots.(2) vc
        | Ops.Cond_and_one_arm -> (
            let selection = match op with Ops.Where -> decided (va, slots.(0)) | _ -> None in
            match selection with
            | Some true -> go acc ~prec:slots.(1) vb
            | Some false -> go acc ~prec:slots.(2) vc
            | None ->
                let b_only = go empty ~prec:slots.(1) vb and c_only = go empty ~prec:slots.(2) vc in
                Set.union acc (Set.inter b_only c_only)))
    | Binop (op, ((va, pa) as a), (vb, pb)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
        match Ops.binop_conditionality op with
        | Ops.Both_operands -> go (go acc ~prec:slots.(0) va) ~prec:slots.(1) vb
        | Ops.Only_first -> go acc ~prec:slots.(0) va
        | Ops.Only_second -> go acc ~prec:slots.(1) vb
        | Ops.Gated_second ->
            let acc = go acc ~prec:slots.(0) va in
            if gate_open ~decided ~prec:slots.(0) op a then go acc ~prec:slots.(1) vb else acc)
    | Round_read (r, t) -> go acc ~prec:t (scalar_of_read r)
    | Unop (op, (va, pa)) ->
        let slots = operand_eval_precisions ~eval:prec (Ops.Unop op) [| pa |] in
        go acc ~prec:slots.(0) va
    | Constant _ | Constant_bits _ | Get _ | Get_local _ | Get_merge_buffer _ | Embed_index _ -> acc
  in
  go init ~prec sc

(* gh-ocannl-2551: scope locals ([Get_local] / [Set_local]) referenced by a stored computation of
   [self] that are not bound inside the computation itself, paired with the retained tensor reads
   [(dep, idcs_opt, read_loops, bound)] (the read's static index vector when present, the enclosing
   loop ranges, and the lexical local binders in scope at that read site). Keeps the same statements
   as [collect_replay_facts] / [instantiate_computations]: sibling setters of a shared-loop body are
   dropped when replayed, and retracted [Local_scope] bodies ([scope_retracts id.tn]) are skipped
   (turning into a buffer read of [id.tn]) just as [close_replay_scalar] skips them. *)
let computation_free_locals_and_reads ?(scope_retracts = fun _ -> false)
    ?(decide_where :
       (loops:(Indexing.symbol * (int * int)) list -> scalar_arg -> bool option) option)
    ?(init_bound = Set.empty (module Scope_id)) ?(init_loops = []) ~self code =
  let empty = Set.empty (module Scope_id) in
  let decided loops arg = Option.bind decide_where ~f:(fun dw -> dw ~loops arg) in
  let note_read loops bound (free, reads) tn idcs_opt =
    if Tn.equal tn self then (free, reads) else (free, (tn, idcs_opt, loops, bound) :: reads)
  in
  let rec scalar loops ~prec bound ((free, reads) as acc) (sc : scalar_t) =
    match sc with
    | Get_local id -> if Set.mem bound id then acc else (Set.add free id, reads)
    | Local_scope { id; body; _ } ->
        if scope_retracts id.tn then note_read loops bound acc id.tn None
        else fst (stmt loops (Set.add bound id) acc body)
    | Get (tn, idcs) -> note_read loops bound acc tn (Some idcs)
    | Get_dynamic { tn; dyn_value = v, vp; _ } ->
        scalar loops ~prec:vp bound (note_read loops bound acc tn None) v
    | Ternop (op, (va, pa), ((vb, pb) as b), ((vc, pc) as c)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Ternop op) [| pa; pb; pc |] in
        let acc = scalar loops ~prec:slots.(0) bound acc va in
        match Ops.ternop_conditionality op with
        | Ops.All_three ->
            scalar loops ~prec:slots.(2) bound (scalar loops ~prec:slots.(1) bound acc vb) vc
        | Ops.Cond_and_one_arm -> (
            let selection =
              match op with Ops.Where -> decided loops (va, slots.(0)) | _ -> None
            in
            let extra_rng = mentions_rng_conversion va in
            match selection with
            | Some true ->
                let acc = scalar loops ~prec:slots.(1) bound acc vb in
                if preserves_elision_types ~prec:slots.(2) ~where_arm:true ~extra_rng b c then acc
                else scalar_rhs loops ~prec:slots.(2) bound acc vc
            | Some false ->
                let acc =
                  if preserves_elision_types ~prec:slots.(1) ~where_arm:true ~extra_rng c b then acc
                  else scalar_rhs loops ~prec:slots.(1) bound acc vb
                in
                scalar loops ~prec:slots.(2) bound acc vc
            | None ->
                scalar_rhs loops ~prec:slots.(2) bound
                  (scalar_rhs loops ~prec:slots.(1) bound acc vb)
                  vc))
    | Binop (op, ((va, pa) as a), ((vb, pb) as b)) -> (
        let slots = operand_eval_precisions ~eval:prec (Ops.Binop op) [| pa; pb |] in
        match Ops.binop_conditionality op with
        | Ops.Both_operands ->
            scalar loops ~prec:slots.(1) bound (scalar loops ~prec:slots.(0) bound acc va) vb
        | Ops.Only_first -> scalar loops ~prec:slots.(0) bound acc va
        | Ops.Only_second -> scalar loops ~prec:slots.(1) bound acc vb
        | Ops.Gated_second ->
            let acc = scalar loops ~prec:slots.(0) bound acc va in
            let decided = decided loops in
            if gate_open ~decided ~prec:slots.(0) op a then
              scalar loops ~prec:slots.(1) bound acc vb
            else if
              gate_shut ~decided ~prec:slots.(0) op a
              && preserves_elision_types ~prec:slots.(0) ~gate_op:op a b
            then acc
            else scalar_rhs loops ~prec:slots.(1) bound acc vb)
    | Round_read (r, t) -> scalar loops ~prec:t bound acc (scalar_of_read r)
    | Unop (op, (va, pa)) ->
        let slots = operand_eval_precisions ~eval:prec (Ops.Unop op) [| pa |] in
        scalar loops ~prec:slots.(0) bound acc va
    | Get_merge_buffer _ | Constant _ | Constant_bits _ | Embed_index _ -> acc
  and scalar_rhs loops ~prec bound acc (sc : scalar_t) =
    let rhs_bound =
      scalar_sibling_scope_binders ~scope_retracts ~init:bound ~decided:(decided loops) ~prec sc
    in
    scalar loops ~prec rhs_bound acc sc
  and stmt loops bound acc (c : t) :
      (Set.M(Scope_id).t
      * (Tn.t
        * Indexing.Index_vec.t option
        * (Indexing.symbol * (int * int)) list
        * Set.M(Scope_id).t)
        list)
      * Set.M(Scope_id).t =
    match c with
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | Zero_out _ -> (acc, bound)
    | Declare_local { id; _ } -> (acc, Set.add bound id)
    | Seq (a, b) ->
        let acc, bound = stmt loops bound acc a in
        stmt loops bound acc b
    | For_loop { index; from_; to_; body; _ } ->
        if from_ > to_ then (acc, bound)
        else (fst (stmt ((index, (from_, to_)) :: loops) bound acc body), bound)
    | Scan_loop { index; from_; to_; carried; body; _ } ->
        if from_ > to_ then (acc, bound)
        else
          let acc =
            List.fold carried ~init:acc ~f:(fun acc c ->
                scalar_rhs loops ~prec:(tn_prec c.prev.tn) bound acc c.init)
          in
          (* [C_syntax.pp_ll] closes each initializer's local-definition block before entering the
             loop, so only [c.prev] and [c.next] stay in scope inside [body]. *)
          let inner_bound =
            List.fold carried ~init:bound ~f:(fun b c -> Set.add (Set.add b c.prev) c.next)
          in
          (fst (stmt ((index, (from_, to_)) :: loops) inner_bound acc body), bound)
    | If { cond = c, prec; body } ->
        let cond_bound =
          scalar_sibling_scope_binders ~scope_retracts ~init:bound ~decided:(decided loops) ~prec c
        in
        (fst (stmt loops cond_bound (scalar loops ~prec cond_bound acc c) body), bound)
    | Set { tn; llsc; _ } ->
        ( (if Tn.equal tn self then scalar_rhs loops ~prec:(tn_prec tn) bound acc llsc else acc),
          bound )
    | Set_dynamic { tn; dyn_value = v, vp; llsc; _ } ->
        ( (if Tn.equal tn self then
             let llsc_prec = tn_prec tn in
             let rhs_bound =
               scalar_sibling_scope_binders ~scope_retracts ~init:bound ~decided:(decided loops)
                 ~prec:vp v
             in
             let rhs_bound =
               scalar_sibling_scope_binders ~scope_retracts ~init:rhs_bound ~decided:(decided loops)
                 ~prec:llsc_prec llsc
             in
             scalar loops ~prec:llsc_prec rhs_bound (scalar loops ~prec:vp rhs_bound acc v) llsc
           else acc),
          bound )
    | Set_from_vec { tn; arg = a, arg_prec; _ } ->
        ((if Tn.equal tn self then scalar_rhs loops ~prec:arg_prec bound acc a else acc), bound)
    | Set_local (id, llsc) ->
        let free, reads = acc in
        let free = if Set.mem bound id then free else Set.add free id in
        (scalar_rhs loops ~prec:(tn_prec id.tn) bound (free, reads) llsc, bound)
    | Tile_mma { fallback; _ } -> (fst (stmt loops bound acc fallback), bound)
  in
  fst (stmt init_loops init_bound (empty, []) code)

let computation_free_locals ?scope_retracts ?decide_where ?init_loops ~self code =
  fst (computation_free_locals_and_reads ?scope_retracts ?decide_where ?init_loops ~self code)

(* {!Ll_interval.For_low_level.elide_unevaluated_operands} is applied to what is stored once the
   candidate is accepted (gh-ocannl-625). The legality walk judges the computation as captured: the
   elision changes what the table's readers see, not which candidates are accepted. This pass
   remains load-bearing even though [virtual_llc]'s [walk_scalar_operands] already elides decided
   [Where] arms and shut gates during capture (using the same precision-aware
   [preserves_elision_types] rule, so float-slot nested gates over [Where] elide in pass 1 and
   integer-slot ones stay aligned): (1) [Set_from_vec] producers are captured raw without walking
   their operands (gh-509 task 4), and (2) a shut gate whose operand is an [Arg1]/[Arg2] projection
   discarding an RNG conversion blocks pass 1 before [virtual_walk_scalar] strips the projection,
   after which this second pass elides the gate's operand.

   [capture_hit] (gh-ocannl-1514, gh-ocannl-1551) is an inherited read that the capture walk
   producing [top_llc] met in the candidate's own code and left un-inlined (see [virtual_llc]'s
   [capture]): such a capture is never stored. *)
let%diagn2_sexp check_and_store_virtual (optim_ctx : optimize_ctx)
    ~(capture_hit : capture_hit option) ~guarded ~in_scan ~enclosing ~enclosing_locals top_tn
    static_indices top_llc =
  let exception Non_virtual of Tn.capture_rejection in
  let statics_set = Indexing.statics_set static_indices in
  let at_idcs = ref None in
  let has_setter = ref false in
  let check_idcs loop_ranges indices =
    (match !at_idcs with
    | None -> at_idcs := Some indices
    | Some at ->
        if not @@ [%equal: Indexing.Index_vec.t] at indices then
          raise @@ Non_virtual Lhs_idcs_differ);
    (* gh-133 Stage A: repeated non-static symbols (diagonal [i;i] / partially-diagonal [i;j;i]) and
       covered single-symbol affine positions are supported. gh-133 Stage B: multi-symbol affine
       positions ([stride*oh+kh], [K*i+k], triangular [(s1, s1+s2)]) are also supported, but only
       when the whole LHS index map is proven injective over the producer loop widths -- otherwise
       dropping the producer loops in [inline_computation] would lose fold contributions. [Concat]
       ([Non_virtual 52]) remains rejected. *)
    let symbol_range s = Map.find loop_ranges s |> Option.value ~default:1 in
    (* Non-static symbols per position; a position with more than one non-static affine symbol is
       only admissible when the whole vector is injective. *)
    let has_multi_affine = ref false in
    let syms =
      Indexing.Index_vec.fold indices
        ~init:(Set.empty (module Indexing.Symbol))
        ~f:(fun acc -> function
          | Indexing.Fixed_idx _ | Indexing.Sub_axis -> acc
          | Indexing.Iterator s -> if Set.mem statics_set s then acc else Set.add acc s
          | Indexing.Affine { symbols; offset = _ } ->
              let nonstatic =
                List.filter_map symbols ~f:(fun (_, s) ->
                    Option.some_if (not @@ Set.mem statics_set s) s)
              in
              (match nonstatic with [] | [ _ ] -> () | _ -> has_multi_affine := true);
              List.fold nonstatic ~init:acc ~f:Set.add
          | Indexing.Concat _syms ->
              (* Concat indices should be eliminated before virtualization *)
              raise @@ Non_virtual Concat_index)
    in
    let injective = lazy (Indexing.Index_vec.affine_injective ~symbol_range indices) in
    (* A multi-symbol affine position is sound to drop only if the LHS map is injective. *)
    if !has_multi_affine && not (Lazy.force injective) then
      raise @@ Non_virtual Affine_not_injective;
    (* Non-static symbols appearing in a bare [Iterator] position. [inline_computation]'s pass 1
       binds only such positions from the call args; pass 2 grounds any affine occurrence via
       [subst]. *)
    let iter_syms =
      Indexing.Index_vec.fold indices
        ~init:(Set.empty (module Indexing.Symbol))
        ~f:(fun acc -> function
          | Indexing.Iterator s when not @@ Set.mem statics_set s -> Set.add acc s | _ -> acc)
    in
    (* Coverage check (replaces the old uniqueness check): every non-static symbol used must be
       groundable by [inline_computation]. A symbol that appears in a bare [Iterator] position is
       bound from the call args; otherwise (a symbol that occurs only inside affine positions, Stage
       B) the whole map must be affine-injective so its symbols are pinned/solvable. Repeated
       [Iterator] positions are allowed and produce equality guards. [inline_computation]
       re-validates per call site, so over-accepting here only risks a later [Non_virtual 13] fall
       back to materialization. *)
    if (not (Lazy.force injective)) && not (Set.is_subset syms ~of_:iter_syms) then
      raise @@ Non_virtual Index_not_groundable
  in
  (* A sibling tensor's access is fine as long as its indices are bound within the candidate's
     computation; only an escaping (unbound) non-static symbol disqualifies (see #134). gh-133 Stage
     B: inspect symbols hidden inside [Affine]/[Concat] too, not just bare [Iterator], so the
     relaxed affine path cannot admit an escaping symbol concealed in an affine index. *)
  let in_env_dom (ctx : Access_fold.context) s =
    Set.mem statics_set s
    || List.exists ctx.loops ~f:(fun (b : Access_fold.binder) -> Indexing.equal_symbol b.index s)
  in
  let check_sibling_escaping ?skip_axis ~ctx ~code idcs =
    Indexing.Index_vec.iteri idcs ~f:(fun i idx ->
        if not (Option.exists skip_axis ~f:(Int.equal i)) then
          List.iter (Indexing.symbols_of_index idx) ~f:(fun s ->
              if not (in_env_dom ctx s) then (
                [%log2
                  "INFO: Inlining candidate has an escaping variable",
                  (idx : Indexing.axis_index),
                  (top_llc : t)];
                raise @@ Non_virtual code)))
  in
  (* gh-ocannl-1628, gh-ocannl-2536: the legality walk runs on {!Access_fold} with
     {!Access_fold.structural} (every operand, dead loops, scope bodies; pre-order hooks preserve
     first-refusal provenance order), matching exhaustively on {!classify_statement} with no
     fail-open wildcard. *)
  let check_legality llc =
    let open Access_fold in
    let statement ctx () stmt =
      (match classify_statement stmt with
      | Scan ->
          (* gh-ocannl-696: a scan anywhere in the captured computation refuses the candidate.
             Writing the candidate inside it is the obvious case -- cell [i]'s value depends on the
             whole prefix through state the index does not parameterize, so replaying instance [i]
             cannot reproduce it -- but a scan that feeds the candidate through a scope local is the
             same recurrence one level down, and a sibling scan is dropped by the inline filter,
             which cannot keep it without re-minting its carried locals per replay. One verdict for
             the three, decided where the computation is captured. *)
          raise @@ Non_virtual Scan_recurrence
      | Zero_write tn -> if Tn.equal tn top_tn then has_setter := true
      | Indexed_write (tn, idcs) ->
          if Tn.equal tn top_tn then (
            check_idcs (binder_widths ctx) idcs;
            has_setter := true)
          else check_sibling_escaping ~ctx ~code:Sibling_escaping_write_index idcs
      (* #296, revised for gh-ocannl-483: this arm is LIVE, not defensive. Within [optimize_proc]
         nothing reaches it -- [hoist_cross_statement_cse] is the only pass here that mints
         [Declare_local] and it runs last, whereas capture happens during [virtual_llc] -- but the
         algebraic rewrite tier runs BEFORE [Low_level.optimize] ([Assignments.lower] calls
         [Rewrites.apply]), and [Online_softmax.hoist] declares its cached probability cell this way
         beside the statement consuming it, so with [online_softmax] on (the [approximate] profile)
         a candidate captured around one is refused here. The same pass's other [Declare_local], in
         [emit_normalizer]'s scan body, does not reach this arm: an enclosing [Scan_loop] is refused
         as 148 first. What is refused is the constructor, not that pass -- any hoisted local in the
         captured nest does it ([row_hoisted_local] in
         test/operations/virtual_rejection_boundary.ml). It also still guards a hoisted program
         re-entering virtualization. *)
      | Local_decl -> raise @@ Non_virtual Declare_local
      | Opaque_effect -> raise @@ Non_virtual Staged_compilation
      (* A barrier is an opaque effect: a computation containing one cannot be inlined/recomputed.
         Defensive: schedule transforms run after virtualization, so this should be unreachable. *)
      | Sync_effect -> raise @@ Non_virtual Workgroup_barrier
      (* Cooperative statements are barrier-strength opaque effects; defensive like the barrier. *)
      | Cooperative_write _ -> raise @@ Non_virtual Tile_mma
      (* gh-466: a dynamically-indexed write is never a definite write of a virtual candidate.
         Defensive: [rewrite_one_hot_reductions] runs after virtualization. *)
      | Dynamic_write _ -> raise @@ Non_virtual Dynamic_write
      (* Conservative in v1: a guarded computation is not inlined (a conditional write is not a
         definite write, so recomputing it at the read site could read an unset scope). This arm
         sees guards INTERIOR to the captured subtree; a guard ENCLOSING it is reported by the
         caller via [~guarded] (gh-651). Reachable pre-virtualization: [Assignments.to_low_level]
         emits interval guards for clamped-window pooling (gh-504) and extent guards for symbolic
         extents (gh-490), besides the launch-extent guards introduced at backend-compile time. *)
      | Guard -> raise @@ Non_virtual Guarded_computation
      | Local_write | Benign | Structural -> ());
      Continue ()
    in
    let scalar ctx () llsc =
      (match llsc with
      | Get (tn, idcs) | Get_merge_buffer (tn, idcs) ->
          if Tn.equal tn top_tn then check_idcs (binder_widths ctx) idcs
          else check_sibling_escaping ~ctx ~code:Sibling_escaping_read_index idcs
      | Get_dynamic { tn; idcs; dyn_axis; _ } ->
          (* gh-ocannl-1628: a dynamic gather's static coordinates ([i <> dyn_axis]) are rendered at
             the replay site like [Get], so an escaping loop symbol there would become unbound (e.g.
             under a width-1 enclosing loop exempt from rule 147); [Access_fold] descends into
             [dyn_value] next. A gather of the candidate itself never matches its static write
             position ([4:lhs-idcs-differ]). *)
          if Tn.equal tn top_tn then raise @@ Non_virtual Lhs_idcs_differ
          else
            check_sibling_escaping ~skip_axis:dyn_axis ~ctx ~code:Sibling_escaping_read_index idcs
      | Embed_index idx ->
          List.iter (Indexing.symbols_of_index idx) ~f:(fun s ->
              if not (in_env_dom ctx s) then (
                [%log2
                  "Inlining candidate has an escaping variable",
                  (s : Indexing.symbol),
                  (top_llc : t)];
                raise @@ Non_virtual Escaping_index_symbol))
      | _ -> ());
      Continue ()
    in
    fold ~policy:structural ~hooks:{ (hooks ()) with statement; scalar } ~init:() llc
  in
  try
    if Tn.Placements.known_non_virtual optim_ctx.placements top_tn then
      raise @@ Non_virtual Already_non_virtual;
    (* gh-ocannl-1514, gh-ocannl-1551: the capture met, in the candidate's own code, an inherited
       read that refuses the routine where it executes, in an arm the template cannot decide (its
       write-index loops are opaque to the capture). The candidate materializes instead, and the
       emit walk -- which holds those loops' extents -- decides the arm: a dead one is skipped
       there, a live one raises the read's own rejection as before. A node already committed virtual
       has no such fallback, so it keeps that rejection rather than a provenance collision; the one
       scratch read such a node's store may carry -- one this routine covers, whose replays are
       judged wherever they land ([refuse_uncovered_local_reads], gh-ocannl-1646) -- is never
       recorded as a hit ([virtual_llc]'s [carried_local_read], gh-ocannl-1645). *)
    Option.iter capture_hit ~f:(fun hit ->
        if Tn.Placements.known_virtual optim_ctx.placements top_tn then
          raise @@ Utils.User_error (capture_hit_rejection hit);
        match hit with
        | Capture_reads_merge _ -> raise @@ Non_virtual Capture_reads_merge
        | Capture_reads_local _ -> raise @@ Non_virtual Capture_reads_local
        | Capture_read_uninlinable _ -> raise @@ Non_virtual Capture_read_uninlinable
        | Capture_cyclic_replay _ -> raise @@ Non_virtual Capture_cyclic_replay
        | Capture_mid_write_read _ -> raise @@ Non_virtual Capture_mid_write_read);
    (* gh-651: the candidate's whole nest sits inside an enclosing [If], which is NOT part of
       [top_llc] — the walk below would never see it, and the stored computation would replay
       unguarded at every read site. Same verdict as the interior-guard arm, decided here because
       only the caller knows the context the subtree was captured from. *)
    if guarded then raise @@ Non_virtual Guarded_computation;
    (* gh-ocannl-696: the candidate's setter sits inside a [Scan_loop], which is outside [top_llc]
       like an enclosing guard, so only the caller can report it. Same verdict as a scan met inside
       the nest by the walk above. *)
    if in_scan then raise @@ Non_virtual Scan_recurrence;
    check_legality top_llc;
    (* gh-ocannl-2551: block-scoped locals declared in an enclosing [For_loop]/[If]/[Scan_loop] are
       never in scope outside that block. Check only [top_tn]'s retained statements (via
       [computation_free_locals]) so a discarded sibling setter in a shared loop referencing an
       enclosing local does not falsely reject a valid virtual candidate. Routine-level
       [Declare_local]s referenced directly or transitively by an observable output are instead
       caught by [materialize_observable_readers] ([replay_reads_local]) at the end of
       [virtual_llc], where final retained-dependency chains are known. *)
    (if not (Set.is_empty enclosing_locals) then
       let scope_retracts tn =
         (not (Tn.equal tn top_tn)) && scope_retracts_to_buffer optim_ctx.placements tn
       in
       if
         Set.exists
           (computation_free_locals ~scope_retracts ~self:top_tn top_llc)
           ~f:(Set.mem enclosing_locals)
       then raise @@ Non_virtual Declare_local);
    if not !has_setter then raise @@ Non_virtual No_setter;
    (* gh-651 (loop half): an enclosing [For_loop] whose symbol the candidate's index map does not
       mention replays the whole captured nest into the SAME cells — it is a reduction/repetition
       loop, and it is outside [top_llc], so inlining would replay the setter once instead of
       [width] times. [virtual_llc] captures at the outermost loop whose symbol occurs in the
       candidate's indices, so a reduction loop BELOW that point does ride along inside [top_llc]
       (the ordinary [x[t] += a[s]] shape, whose cost the [max_inline_reduction] cap governs); one
       ABOVE it does not. Symbol-free maps instead capture at the outermost enclosing loop
       (gh-ocannl-2149), keeping every repetition. Only widths above 1 matter: replaying a
       single-iteration loop once is exact. *)
    List.iter enclosing ~f:(fun (s, (from_, to_)) ->
        if
          to_ > from_
          && not
               (Option.exists !at_idcs
                  ~f:(Indexing.Index_vec.exists ~f:(axis_index_mentions_symbol s)))
        then raise @@ Non_virtual Enclosing_repetition_loop);
    let current_computations = Map.find optim_ctx.computations top_tn |> Option.value ~default:[] in
    let stored =
      elide_unevaluated_operands static_indices
        ~opaque:(fun s ->
          Option.exists !at_idcs ~f:(Indexing.Index_vec.exists ~f:(axis_index_mentions_symbol s)))
        top_llc
    in
    {
      optim_ctx with
      computations =
        Map.set optim_ctx.computations ~key:top_tn
          ~data:(supersede ~self:top_tn (!at_idcs, stored) current_computations);
    }
  with Non_virtual i -> (
    match Tn.Placements.get optim_ctx.placements top_tn with
    | Some (Virtual, decided_by) ->
        raise (Utils.User_error (virtual_unstorable_rejection top_tn ~decided_by ~code:i))
    | _ -> place optim_ctx top_tn Never_virtual (Rejected (At_capture i)))

module For_low_level = struct
  type nonrec capture_hit = capture_hit =
    | Capture_reads_merge of Tn.t
    | Capture_reads_local of Tn.t
    | Capture_read_uninlinable of Tn.t * Tn.rejection
    | Capture_cyclic_replay of Tn.t * string
    | Capture_mid_write_read of Tn.t * string

  let cross_routine_merge_splice_rejection = cross_routine_merge_splice_rejection
  let inherited_local_read_rejection = inherited_local_read_rejection
  let missing_computation_rejection = missing_computation_rejection
  let inherited_uninlinable_rejection = inherited_uninlinable_rejection
  let declared_uninlinable_rejection = declared_uninlinable_rejection
  let virtual_unstorable_rejection = virtual_unstorable_rejection
  let cyclic_virtual_replay_rejection = cyclic_virtual_replay_rejection
  let shared_loop_mid_write_rejection = shared_loop_mid_write_rejection
  let keeps_observable_scope = keeps_observable_scope
  let scope_retracts_to_buffer = scope_retracts_to_buffer
  let scope_id_retracts_to_buffer = scope_id_retracts_to_buffer
  let scalar_sibling_scope_binders = scalar_sibling_scope_binders
  let computation_free_locals_and_reads = computation_free_locals_and_reads
  let computation_free_locals = computation_free_locals
  let check_and_store_virtual = check_and_store_virtual
end
