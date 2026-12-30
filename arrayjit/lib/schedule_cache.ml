open Base
module Tn = Tnode
module Idx = Indexing
module LL = Low_level

type mint_role =
  | Split_outer
  | Split_inner
  | Expand_axis of int
  | Tensorize_lane
  | Partition_seg of int
  | Split_reduce_block
  | Split_reduce_inner
  | Split_reduce_combine of int
  | Fold_mma_lane
  | Fold_mma_block
  | Coalesce_merged
[@@deriving sexp, compare, equal, hash]

type sym_ref = Base of int | Static of int | Minted of int * mint_role
[@@deriving sexp, compare, equal]

module Sym_ref = struct
  module T = struct
    type t = sym_ref [@@deriving sexp, compare]
  end

  include T
  include Comparator.Make (T)
end

type saved_optop =
  | Split of { axis : sym_ref; factor : int; outer : LL.axis_type; inner : LL.axis_type }
  | Swap of { outer : sym_ref; inner : sym_ref }
  | Retype of { axis : sym_ref; ty : LL.axis_type }
  | Unroll of { axis : sym_ref; materialize : bool }
  | Partition of { axis : sym_ref; breakpoints : int list }
  | Pad of { axis : sym_ref; to_multiple_of : int }
  | Coalesce of { outer : sym_ref; inner : sym_ref }
  | Stage of {
      source : int;
      tile_loops : sym_ref list;
      shared : bool;
      cooperative : int option;
      hoisted : bool;
      swizzle : LL.swizzle_kind option; [@sexp.option]
      pad_stride : int option; [@sexp.option]
      pipeline_depth : int option; [@sexp.option]
      tile_prec : Ops.prec option; [@sexp.option]
    }
  | Privatize of { target : int; over : sym_ref; acc_prec : Ops.prec }
  | Expand_zero of { tn : int }
  | Tensorize of {
      i : sym_ref;
      j : sym_ref;
      k : sym_ref;
      simd_width : int;
      tile : Register_tile.t option; [@sexp.option]
    }
  | Fuse_epilogue of { target : int; shared : bool }
  | Split_reduce of { axis : sym_ref; target : int; num_blocks : int }
  | Fold_mma of { query : sym_ref; width : int }
[@@deriving sexp, compare, equal]

type saved_schedule = saved_optop list [@@deriving sexp, compare, equal]

type canonical = {
  digest : string;
  complete : bool;
  incomplete_reason : string option;
  base_syms : sym_ref Map.M(Idx.Symbol).t;
      (** Base and Static entries; binder symbols bound by more than one loop are excluded (their
          references would be ambiguous). *)
  tn_refs : int Map.M(Tn).t;
  ref_tns : Tn.t array;
}

let digest c = c.digest
let complete c = c.complete
let incomplete_reason c = c.incomplete_reason

(* On replay a dangling reference points to a stale or corrupt entry (gh-ocannl-1242). On save even
   a live schedule can name a binder omitted from an incomplete canonical form (gh-ocannl-2646). A
   typed refusal lets the tuner continue past either one under strict failure classification. *)
let unresolved_reference ~check detail = Error (Schedule_outcome.Illegal_schedule { check; detail })

let find_tn c i : (Tn.t, Schedule.refusal) Result.t =
  if i < 0 || i >= Array.length c.ref_tns then
    unresolved_reference ~check:"Schedule_cache.tn_of_ref"
      (Printf.sprintf "Schedule_cache.tn_of_ref: index %d out of range (%d tensor nodes)" i
         (Array.length c.ref_tns))
  else Ok c.ref_tns.(i)

let tn_of_ref c i = Schedule.or_raise_transform (find_tn c i)

(* The canonical identity of an optimized routine, for schedule replay: the code walk is
   [LL.Canonical_render.emit], with the identity policy below (everything alpha-renamed, so a
   schedule saved in one session replays onto an isomorphic lowering in another) plus this
   consumer's extras — the [base_syms]/[tn_refs] resolution maps and the codegen-companion sections.
   Opposite choices to [Low_level.analysis_digest]'s, which keys by identity; see
   [LL.Canonical_render]. *)
let decision_tag plc tn = Sexp.to_string (Tn.sexp_of_decision (Tn.Placements.seal_node plc tn))

(* Whether code generation drops [restrict] on a node's pointer, as the nodes are placed: as a
   candidate the lineage already registered, or by the allocator's own predicate
   ([Low_level.alias_eligible]), asked of a private seal. What a fission's promotion would change of
   it is not predicted here: the answer depends on the cut, and {!final_identity} reads it off what
   the backend made of the cut. *)
let aliasing_class (opt : LL.optimized) =
  let registered = Set.mem opt.LL.optimize_ctx.LL.alias_candidates in
  let eligible =
    if Utils.get_global_flag ~default:false ~arg_name:"buffer_aliasing" then
      LL.alias_eligible (LL.seal opt)
    else fun _ -> false
  in
  fun tn -> if registered tn || eligible tn then "/aliasable" else ""

(* What the digest renders of a node's placement (ahrefs/ocannl#1000 §4): where the compile's seal
   puts it, whatever spelling leads there -- a declaration, a constraint or the default -- and the
   further facts that change what a schedule can do with the node, or the kernel it gives.

   A [Local] is [committed] when an earlier routine of the lineage fixed it, so no fission can
   promote it: a plan that cuts between its accesses is refused where a revisable [Local] is
   promoted, and a search under the one never sees the other's winners.

   An [On_device] is [unsettled] when only the default puts it there, so a shared
   [Schedule.Fuse_epilogue] can still move it to workgroup memory, where the settled one stays. The
   conditions on the node are [Schedule.may_keep_off_device]'s: a node the routine only reads or
   only writes is no fusion target, and marking it would split two spellings of one layout.

   Both carry what {!aliasing_class} says of the node's pointer. *)
let placement_class ~aliasing (opt : LL.optimized) =
  let plc = opt.LL.optimize_ctx.LL.placements in
  fun tn ->
    let unsettled () =
      (not (Schedule.settled_on_device plc tn))
      && Option.exists (Map.find opt.LL.traced_store tn) ~f:(fun node ->
          node.LL.has_assignment && node.LL.read_by_other)
    in
    match Tn.Placements.seal_node plc tn with
    | Virtual -> ";Virtual"
    | Local ->
        ";Local" ^ (if Schedule.committed_scratch plc tn then "/committed" else "") ^ aliasing tn
    | On_device -> ";On_device" ^ (if unsettled () then "/unsettled" else "") ^ aliasing tn

(* The store entries the walk gave no number, so that nothing above describes them. The renderer
   still declares such a [Local] (zero-filled when its record says so), the hardware gate counts its
   bytes, and an [On_device] one is allocated and, in a staged routine, a kernel parameter. Rendered
   by content and sorted, since nothing in the program orders them; they take no number, which would
   make the numbering depend on placements. *)
let unnumbered_storage ~decision ~aliasing (opt : _ LL.optimized_over) ~add ~rank =
  let entry (tn, node) =
    if Option.is_some (rank tn) then None
    else
      match (decision tn : Tn.decision option) with
      | None | Some Tn.Virtual -> None
      | Some ((Tn.Local | Tn.On_device) as decision) ->
          let dims = Indexing.Dims.map (Lazy.force tn.Tn.dims) ~f:Int.to_string in
          Some
            (String.concat
               [
                 "[";
                 String.concat_array ~sep:"," dims;
                 ";";
                 Sexp.to_string (Ops.sexp_of_prec (Lazy.force tn.Tn.storage_prec));
                 (match decision with Local -> ";Local" | _ -> ";On_device");
                 (if node.LL.zero_initialized_by_code then ";zeroed" else "");
                 aliasing tn;
                 "]";
               ])
  in
  add "unnumbered:";
  Map.to_alist opt.LL.traced_store |> List.filter_map ~f:entry |> List.sort ~compare:String.compare
  |> List.iter ~f:add;
  add ";"

(* The one canonical walk behind both identities this module exports — {!canonicalize} for the
   decided program a schedule applies to, {!canonicalize_source} for the decision problem a
   placement decision answers (gh-ocannl-786). [node_tag] renders what a first-occurrence tensor
   node carries beside its dims and precision; [companions] renders the consumer's sections after
   the code, given the node emitter so they share the numbering. *)
let canonical_of ~static_indices ~node_tag ~companions (llc : LL.t) : canonical =
  (* Only rounded reads need the data-dependent admission bit. In particular, digesting a post-Stage
     packed panel must not force its host-init lazy just to classify an unused rounding. *)
  let half_reads =
    let open LL.Access_fold in
    let hooks =
      {
        (hooks ()) with
        scalar =
          (fun _ nodes -> function
            | LL.Round_read ((LL.Read_get (tn, _) | LL.Read_get_dynamic { tn; _ }), Ops.Half_prec _)
              ->
                Continue (Set.add nodes tn)
            | _ -> Continue nodes);
      }
    in
    fold
      ~policy:
        {
          discarded_operands = Visit;
          gated_operands = Visit;
          dead_loops = Visit;
          local_scopes = Visit;
          guards = Ignore;
          scan_implicit = Skip;
        }
      ~hooks
      ~init:(Set.empty (module Tn))
      llc
  in
  let buf = Buffer.create 4096 in
  let add = Buffer.add_string buf in
  let complete = ref true in
  (* What made it incomplete, for {!incomplete_reason}: re-bound binders are [dup_binders]. *)
  let free_syms = ref 0 and opaque = ref 0 in
  (* The exported resolution: the first binding of each symbol; duplicated binders are dropped. *)
  let first_bind = Hashtbl.create (module Idx.Symbol) in
  let dup_binders = Hash_set.create (module Idx.Symbol) in
  let initial_tokens =
    List.mapi static_indices ~f:(fun k ss ->
        let s = ss.Idx.static_symbol in
        Hashtbl.set first_bind ~key:s ~data:(Static k);
        (s, Printf.sprintf "s%d" k))
  in
  let tn_refs = Hashtbl.create (module Tn) in
  let rev_tns = ref [] in
  let emit_tn tn =
    match Hashtbl.find tn_refs tn with
    | Some i -> add ("t" ^ Int.to_string i)
    | None ->
        let i = Hashtbl.length tn_refs in
        Hashtbl.set tn_refs ~key:tn ~data:i;
        rev_tns := tn :: !rev_tns;
        let dims = Lazy.force tn.Tn.dims in
        (* Hoistability enters the digest alongside dims and precision (gh-ocannl-470): a
           hoisted-[Stage] winner is only valid against constant operands, and a non-hoisted winner
           cached for a same-shape non-constant program must not mask a constant program's hoisted
           candidates — so such programs must not share cache keys. *)
        let hc =
          if not (Schedule.hoistable_constant tn) then ""
          else if
            Set.mem half_reads tn
            && Option.is_some (Schedule.hoisted_read_rounding ~source:tn ~round_prec:Ops.half)
          then ";const;host-half"
          else ";const"
        in
        add
          (Printf.sprintf "t%d=[%s;%s%s%s]" i
             (String.concat_array ~sep:"," (Indexing.Dims.map dims ~f:Int.to_string))
             (Sexp.to_string (Ops.sexp_of_prec (Lazy.force tn.Tn.storage_prec)))
             hc (node_tag tn))
  in
  LL.Canonical_render.emit ~buf
    {
      emit_tn;
      (* A symbol free in the code cannot be resolved to a saved reference. *)
      emit_free_sym =
        (fun _ ->
          complete := false;
          Int.incr free_syms;
          add "?");
      on_bind_loop =
        (fun s ~id ~shadowed ->
          if shadowed then (
            Hash_set.add dup_binders s;
            complete := false)
          else Hashtbl.set first_bind ~key:s ~data:(Base id));
      mark_incomplete =
        (fun () ->
          complete := false;
          Int.incr opaque);
      mma = LL.Canonical_render.Structural_mma;
      initial_tokens;
    }
    llc;
  companions ~add ~emit_tn ~rank:(Hashtbl.find tn_refs);
  let incomplete_reason =
    if !complete then None
    else
      let rebound = Hash_set.to_list dup_binders |> List.map ~f:Idx.symbol_ident in
      let rebound = List.sort rebound ~compare:String.compare in
      let shown = List.take rebound 4 in
      Some
        (Printf.sprintf
           "%d loop symbol(s) bound by more than one loop%s, %d free symbol reference(s), %d \
            opaque construct(s)"
           (List.length rebound)
           (if List.is_empty shown then ""
            else
              " (" ^ String.concat ~sep:" " shown
              ^ (if List.length rebound > List.length shown then " ..." else "")
              ^ ")")
           !free_syms !opaque)
  in
  let base_syms =
    Hashtbl.fold first_bind
      ~init:(Map.empty (module Idx.Symbol))
      ~f:(fun ~key ~data acc ->
        if Hash_set.mem dup_binders key then acc else Map.set acc ~key ~data)
  in
  {
    digest = Stdlib.Digest.to_hex (Stdlib.Digest.string (Buffer.contents buf));
    complete = !complete;
    incomplete_reason;
    base_syms;
    tn_refs =
      Hashtbl.fold tn_refs
        ~init:(Map.empty (module Tn))
        ~f:(fun ~key ~data acc -> Map.set acc ~key ~data);
    ref_tns = Array.of_list_rev !rev_tns;
  }

(* Codegen-relevant companions of the decided code, sharing the code walk's node numbering.

   gh-ocannl-1974: each section lists its members by that numbering ([rank], the position of a
   node's first occurrence in the code), not in the order of the set or map holding them, which is
   uid order: the order the schedule minted its tiles in. Two schedules reaching one code with their
   tiles minted in a different order would digest apart otherwise. A member the code never names has
   no number yet; those follow the numbered ones, in uid order -- nothing in the program orders
   them. *)
let companions (opt : _ LL.optimized_over) ~add ~emit_tn ~rank =
  let in_code_order ~tn_of members =
    List.sort members ~compare:(fun a b ->
        let a = tn_of a and b = tn_of b in
        match (rank a, rank b) with
        | Some i, Some j -> Int.compare i j
        | Some _, None -> -1
        | None, Some _ -> 1
        | None, None -> Tn.compare a b)
  in
  add "shared:[";
  List.iter
    (in_code_order ~tn_of:Fn.id (Set.to_list opt.LL.workgroup_shared))
    ~f:(fun tn ->
      emit_tn tn;
      add ",");
  add "];fragments:[";
  List.iter
    (in_code_order ~tn_of:Fn.id (Set.to_list opt.LL.simdgroup_fragments))
    ~f:(fun tn ->
      emit_tn tn;
      add ",");
  (* Emitted only when non-empty, so a program without swizzled tiles digests as it did before the
     section existed. The layout kind is part of the entry (gh-ocannl-481 item 3: the two flavors
     are different physical layouts consumed by different renderings, so a cached winner must never
     alias across them), with the original element flavor keeping its bare rendering for the same
     reason the whole section is gated on non-emptiness. *)
  if not (Map.is_empty opt.LL.swizzled) then begin
    add "];swizzled:[";
    List.iter
      (in_code_order ~tn_of:fst (Map.to_alist opt.LL.swizzled))
      ~f:(fun (tn, kind) ->
        emit_tn tn;
        (match kind with LL.Swizzle_elem -> () | LL.Swizzle_b128 -> add ":b128");
        add ",")
  end;
  (* Gated on non-emptiness like [swizzled], and for the same reason. The depth is digest-relevant
     on its own: pipeline depths >= 2 produce identical IR (the prologue/prefetch restructuring does
     not mention the depth) and differ only in the renderer's rotation modulus, so without this
     section a depth-2 winner would alias a depth-3 program (gh-ocannl-487). The rotor needs no
     entry — it is the staging anchor loop, determined by the code itself. *)
  if not (Map.is_empty opt.LL.pipelined) then begin
    add "];pipelined:[";
    List.iter
      (in_code_order ~tn_of:fst (Map.to_alist opt.LL.pipelined))
      ~f:(fun (tn, { LL.pt_depth; pt_rotor = _ }) ->
        emit_tn tn;
        add (":" ^ Int.to_string pt_depth);
        add ",")
  end;
  add "];merge:";
  (match opt.LL.merge_node with None -> add "-" | Some tn -> emit_tn tn);
  add ";"

(* [canonicalize]'s placement-aware form, under a given rendering of the nodes. *)
let canonicalize_placed ~static_indices ~node_tag ~decision ~aliasing (opt : _ LL.optimized_over) :
    canonical =
  canonical_of ~static_indices ~node_tag
    ~companions:(fun ~add ~emit_tn ~rank ->
      companions opt ~add ~emit_tn ~rank;
      unnumbered_storage ~decision ~aliasing opt ~add ~rank)
    opt.LL.llc

let canonicalize ?(static_indices = []) ?(with_placements = true) (opt : LL.optimized) : canonical =
  (* The placement class enters the digest too: the optimized code can be identical while placements
     differ — [Local] scratch vs an [On_device] buffer — and the generated backend code then differs
     in kind and performance, so such programs must not share cache keys. In particular the
     placement-A/B arms of [Train.tune_placements] would otherwise cache-hit each other's entries
     whenever their code diverges only in placements, skipping the second arm's measurement.

     [with_placements = false] gives the structural identity: byte-identical segments can be placed
     differently across compilation lineages, so per-segment schedule matching in fissioned replays
     keys on structure only, while disk-cache keys and post-schedule dedup keep the placement-aware
     form. *)
  if with_placements then
    let aliasing = aliasing_class opt in
    let decision tn = Some (Tn.Placements.seal_node opt.LL.optimize_ctx.LL.placements tn) in
    canonicalize_placed ~static_indices ~node_tag:(placement_class ~aliasing opt) ~decision
      ~aliasing opt
  else canonical_of ~static_indices ~node_tag:(fun _ -> "") ~companions:(companions opt) opt.LL.llc

type final_identity = Recorded of string list | Unrecorded [@@deriving sexp, equal]

let unrecorded = Unrecorded

(* Read, never decided: the seal and the alias candidates are the ones the backend made for the
   whole routine, and the renderer reads the same records. No [committed] or [unsettled] mark: they
   say what a schedule could still do, and none is left to apply. One lineage can have decided what
   another leaves to the default, so they would also refuse a winner searched on a [timing_ctx] in
   the very kernels it was timed in. *)
let final_identity ~static_indices (segments : LL.sealed_routine list) =
  let digest (seg : LL.sealed_routine) =
    let { LL.placements; alias_candidates; _ } = seg.LL.optimize_ctx in
    let decision tn = Option.map (Tn.Placements.decided placements tn) ~f:fst in
    let aliasing tn = if Set.mem alias_candidates tn then "/aliasable" else "" in
    let node_tag tn =
      Option.value_map (decision tn) ~default:";-" ~f:(fun d ->
          ";" ^ Sexp.to_string (Tn.sexp_of_decision d))
      ^ aliasing tn
    in
    (canonicalize_placed ~static_indices ~node_tag ~decision ~aliasing seg).digest
  in
  Recorded (List.map segments ~f:digest)

let check_final_identity ~recorded ~found =
  let kernels = String.concat ~sep:"+" in
  let refused detail =
    Error (Schedule_outcome.Illegal_schedule { check = "Schedule_cache.final_identity"; detail })
  in
  match (recorded, found) with
  | Recorded recorded, Recorded found when List.equal String.equal recorded found -> Ok ()
  | Recorded recorded, Recorded found ->
      refused
        (Printf.sprintf
           "the final identity differs: the schedule produced other kernels than the ones timed \
            (recorded %s, found %s)"
           (kernels recorded) (kernels found))
  | Unrecorded, _ | _, Unrecorded ->
      refused
        "the entry records no final identity, so nothing says which kernels its times were \
         measured on"

let lineage_tag (plc : Tn.Placements.open_) (octx : LL.optimize_ctx) tn =
  (* Slice storage, per-compile placement requests, and test seed proposals are inputs to
     optimization, even when the fetch itself vanished or specialization later promotes a seed. No
     other decision of this specialization belongs in the key. *)
  let opt_plc = octx.LL.placements in
  let plc = if Tn.Placements.is_alias_parent opt_plc tn then opt_plc else plc in
  (match Tn.Placements.get plc tn with
    | None -> ";u>" ^ decision_tag plc tn
    | Some (m, p) -> (
        (";" ^ Sexp.to_string (Tn.sexp_of_memory_mode m))
        ^ (if LL.is_cap_provenance p then "/cap" else "")
        ^
        match m with
        | Never_virtual | Effectively_constant -> ">" ^ decision_tag plc tn
        | Virtual | Local | On_device -> ""))
  ^ (if Tn.Placements.is_inline_preferred opt_plc tn then ";i" else "")
  ^ (if Tn.Placements.is_footprint_preferred opt_plc tn then ";f" else "")
  ^ (if Tn.Placements.is_materialize_requested opt_plc tn then ";m" else "")
  ^ (if Tn.Placements.is_observed_open opt_plc tn then ";o" else "")
  ^ (if Tn.Placements.is_require_virtual opt_plc tn then ";v" else "")
  ^
  match Tn.Placements.seed_proposal_of opt_plc tn with
  | None -> ""
  | Some (`Local, _) -> ";s=l"
  | Some (`Never_virtual, prov) ->
      let cap = if LL.is_cap_provenance prov then "/cap" else "" in
      let resolved =
        if Tn.Placements.is_observed_open opt_plc tn then "On_device"
        else
          let seeded_plc =
            match Tn.Placements.propose_never_virtual plc tn prov with Ok p -> p | Error _ -> plc
          in
          decision_tag seeded_plc tn
      in
      ";s=nv" ^ cap ^ ">" ^ resolved

(* Nothing this specialization decided enters the decision problem's identity (gh-ocannl-786):
   [lineage] is the CONTEXT's placements table, not [opt]'s post-decision one, and requests / soft
   preferences / test seeds are inputs the optimizer reads and never writes. *)
let canonicalize_source ?(static_indices = []) ?(node_tag = fun _ -> "")
    ~(lineage : Tn.Placements.open_) (opt : LL.optimized) : canonical =
  let node_tag tn = lineage_tag lineage opt.LL.optimize_ctx tn ^ node_tag tn in
  let canonical =
    canonical_of ~static_indices ~node_tag
      ~companions:(fun ~add:_ ~emit_tn:_ ~rank:_ -> ())
      opt.LL.source
  in
  let unvisited_seeds =
    List.filter (Tn.Placements.seed_proposals opt.LL.optimize_ctx.placements) ~f:(fun (tn, _) ->
        not (Map.mem canonical.tn_refs tn))
  in
  if List.is_empty unvisited_seeds then canonical
  else
    let reason =
      Printf.sprintf "%d unvisited seed proposal node(s)" (List.length unvisited_seeds)
    in
    let incomplete_reason =
      match canonical.incomplete_reason with
      | None -> Some reason
      | Some prev -> Some (prev ^ "; " ^ reason)
    in
    { canonical with complete = false; incomplete_reason }

(* A code fragment's identity under the same walk (gh-ocannl-1274): the flip chain's structural-twin
   rule renders a flipped node's producer/consumer neighbourhood with it, the caller's [node_tag]
   carrying what the flip's pricing reads per node. *)
let canonicalize_code ?(static_indices = []) ~node_tag (llc : LL.t) : canonical =
  canonical_of ~static_indices ~node_tag ~companions:(fun ~add:_ ~emit_tn:_ ~rank:_ -> ()) llc

(** {2 Registries} *)

type registry = {
  canonical : canonical;
  fwd : sym_ref Map.M(Idx.Symbol).t;
  bwd : Idx.symbol Map.M(Sym_ref).t;
  n_ops : int;
}

let base_registry canonical =
  let bwd =
    Map.fold canonical.base_syms
      ~init:(Map.empty (module Sym_ref))
      ~f:(fun ~key ~data acc -> Map.set acc ~key:data ~data:key)
  in
  { canonical; fwd = canonical.base_syms; bwd; n_ops = 0 }

let resolve r s = Map.find r.fwd s
let resolve_tn r tn = Map.find r.canonical.tn_refs tn

let record r sym sref =
  { r with fwd = Map.set r.fwd ~key:sym ~data:sref; bwd = Map.set r.bwd ~key:sref ~data:sym }

let save_symbol r s =
  match resolve r s with
  | Some sref -> Ok sref
  | None ->
      unresolved_reference ~check:"Schedule_cache.to_saved"
        ("Schedule_cache.to_saved: cannot resolve symbol " ^ Idx.symbol_ident s
       ^ " (not a canonical loop binder, static index, or schedule-minted symbol)")

let save_node r tn =
  match resolve_tn r tn with
  | Some i -> Ok i
  | None ->
      unresolved_reference ~check:"Schedule_cache.to_saved"
        (Stdlib.Format.asprintf
           "Schedule_cache.to_saved: cannot resolve tensor node %a (absent from the canonicalized \
            code)"
           Tn.Debug_name.pp (Tn.debug_name tn))

let unresolve r sref : (Idx.symbol, Schedule.refusal) Result.t =
  match Map.find r.bwd sref with
  | Some s -> Ok s
  | None ->
      unresolved_reference ~check:"Schedule_cache.of_saved"
        (Printf.sprintf "Schedule_cache.of_saved: dangling reference %s"
           (Sexp.to_string (sexp_of_sym_ref sref)))

let minted_roles_of_op canonical (saved_op : saved_optop) : mint_role list =
  match saved_op with
  | Split _ -> [ Split_outer; Split_inner ]
  | Partition { breakpoints; _ } ->
      List.init (List.length breakpoints + 1) ~f:(fun j -> Partition_seg j)
  | Coalesce _ -> [ Coalesce_merged ]
  | Expand_zero { tn } ->
      let rank = Indexing.Dims.length (Lazy.force (tn_of_ref canonical tn).Tn.dims) in
      List.init rank ~f:(fun j -> Expand_axis j)
  | Tensorize _ -> [ Tensorize_lane ]
  | Fold_mma _ -> [ Fold_mma_lane; Fold_mma_block ]
  | Split_reduce { target; _ } ->
      let rank = Indexing.Dims.length (Lazy.force (tn_of_ref canonical target).Tn.dims) in
      Split_reduce_block :: Split_reduce_inner
      :: List.init rank ~f:(fun j -> Split_reduce_combine j)
  | Swap _ | Retype _ | Unroll _ | Pad _ | Stage _ | Privatize _ | Fuse_epilogue _ -> []

let minted_syms_of_op : Schedule.optop -> Idx.symbol list = function
  | Schedule.Split { outer_index; inner_index; _ } -> [ outer_index; inner_index ]
  | Schedule.Partition { segment_indices; _ } -> segment_indices
  | Schedule.Coalesce { merged; _ } -> [ merged ]
  | Schedule.Expand_zero { indices; _ } -> indices
  | Schedule.Tensorize { lane; _ } -> [ lane ]
  | Schedule.Fold_mma { lane; block; _ } -> [ lane; block ]
  | Schedule.Split_reduce { block_index; inner_index; combine_indices; _ } ->
      block_index :: inner_index :: combine_indices
  | Schedule.Swap _ | Schedule.Retype _ | Schedule.Unroll _ | Schedule.Pad _ | Schedule.Stage _
  | Schedule.Privatize _ | Schedule.Fuse_epilogue _ ->
      []

let record_minted ~where ~op_idx r roles syms =
  match
    List.fold2 roles syms ~init:r ~f:(fun r role sym -> record r sym (Minted (op_idx, role)))
  with
  | Ok r -> r
  | Unequal_lengths ->
      invalid_arg
        (Printf.sprintf "Schedule_cache.%s: op #%d minted %d symbol(s), expected %d role(s)" where
           op_idx (List.length syms) (List.length roles))

let to_saved r (sched : Schedule.schedule) : (saved_schedule * registry, Schedule.refusal) Result.t
    =
  let ( let* ) r f = Result.bind r ~f in
  let ( let+ ) r f = Result.map r ~f in
  let+ r, rev_saved =
    List.fold_result sched ~init:(r, []) ~f:(fun (r, acc) op ->
        let idx = r.n_ops in
        let sym = save_symbol r in
        let+ saved =
          match op with
          | Schedule.Split { axis; factor; outer; inner; outer_index = _; inner_index = _ } ->
              let+ axis = sym axis in
              Split { axis; factor; outer; inner }
          | Schedule.Swap { outer; inner } ->
              let* inner = sym inner in
              let+ outer = sym outer in
              Swap { outer; inner }
          | Schedule.Retype { axis; ty } ->
              let+ axis = sym axis in
              Retype { axis; ty }
          | Schedule.Unroll { axis; materialize } ->
              let+ axis = sym axis in
              Unroll { axis; materialize }
          | Schedule.Partition { axis; breakpoints; segment_indices = _ } ->
              let+ axis = sym axis in
              Partition { axis; breakpoints }
          | Schedule.Pad { axis; to_multiple_of } ->
              let+ axis = sym axis in
              Pad { axis; to_multiple_of }
          | Schedule.Coalesce { outer; inner; merged = _ } ->
              let* inner = sym inner in
              let+ outer = sym outer in
              Coalesce { outer; inner }
          | Schedule.Stage
              {
                source;
                tile_loops;
                shared;
                cooperative;
                hoisted;
                swizzle;
                pad_stride;
                pipeline_depth;
                tile_prec;
              } ->
              let* tile_loops = Result.all (List.map tile_loops ~f:sym) in
              let+ source = save_node r source in
              Stage
                {
                  source;
                  tile_loops;
                  shared;
                  cooperative;
                  hoisted;
                  swizzle;
                  pad_stride;
                  pipeline_depth = (if pipeline_depth = 1 then None else Some pipeline_depth);
                  tile_prec;
                }
          | Schedule.Privatize { target; over; acc_prec } ->
              let* over = sym over in
              let+ target = save_node r target in
              Privatize { target; over; acc_prec }
          | Schedule.Expand_zero { tn; indices = _ } ->
              let+ tn = save_node r tn in
              Expand_zero { tn }
          | Schedule.Tensorize { i; j; k; lane = _; simd_width; tile } ->
              let* k = sym k in
              let* j = sym j in
              let+ i = sym i in
              Tensorize { i; j; k; simd_width; tile }
          | Schedule.Fuse_epilogue { target; shared } ->
              let+ target = save_node r target in
              Fuse_epilogue { target; shared }
          | Schedule.Fold_mma { query; lane = _; block = _; width } ->
              let+ query = sym query in
              Fold_mma { query; width }
          | Schedule.Split_reduce
              { axis; target; num_blocks; block_index = _; inner_index = _; combine_indices = _ } ->
              let* target = save_node r target in
              let+ axis = sym axis in
              Split_reduce { axis; target; num_blocks }
        in
        let roles = minted_roles_of_op r.canonical saved in
        let syms = minted_syms_of_op op in
        let r = record_minted ~where:"to_saved" ~op_idx:idx r roles syms in
        ({ r with n_ops = idx + 1 }, saved :: acc))
  in
  (List.rev rev_saved, r)

(* gh-ocannl-3027: test seam in {!of_saved}, as [Schedule.transform_fault]: no input makes the
   decoder raise. *)
let decode_fault : (saved_optop -> unit) Stdlib.Domain.DLS.key =
  Stdlib.Domain.DLS.new_key (fun () _op -> ())

let with_decode_fault fault body =
  let previous = Stdlib.Domain.DLS.get decode_fault in
  Stdlib.Domain.DLS.set decode_fault fault;
  Exn.protect ~f:body ~finally:(fun () -> Stdlib.Domain.DLS.set decode_fault previous)

(* Only the two lookups refuse, so an [Error] is always the entry's fault; anything raised here
   escapes to the caller's boundary. An op's references are resolved before its builder mints a
   symbol, the last operand first: with several stale, that one is reported. *)
let of_saved canonical (saved : saved_schedule) :
    (Schedule.schedule * registry, Schedule.refusal) Result.t =
  let ( let* ) r f = Result.bind r ~f in
  let ( let+ ) r f = Result.map r ~f in
  let tn_of i = find_tn canonical i in
  let fault = Stdlib.Domain.DLS.get decode_fault in
  let+ r, rev_sched =
    List.fold_result saved
      ~init:(base_registry canonical, [])
      ~f:(fun (r, acc) saved_op ->
        fault saved_op;
        let idx = r.n_ops in
        let sym = unresolve r in
        let+ op =
          match saved_op with
          | Split { axis; factor; outer; inner } ->
              let+ axis = sym axis in
              let op, _, _ = Schedule.split ~axis ~factor ~outer ~inner in
              op
          | Swap { outer; inner } ->
              let* inner = sym inner in
              let+ outer = sym outer in
              Schedule.Swap { outer; inner }
          | Retype { axis; ty } ->
              let+ axis = sym axis in
              Schedule.Retype { axis; ty }
          | Unroll { axis; materialize } ->
              let+ axis = sym axis in
              Schedule.Unroll { axis; materialize }
          | Partition { axis; breakpoints } ->
              let+ axis = sym axis in
              fst (Schedule.partition ~axis ~breakpoints)
          | Pad { axis; to_multiple_of } ->
              let+ axis = sym axis in
              Schedule.Pad { axis; to_multiple_of }
          | Coalesce { outer; inner } ->
              let* inner = sym inner in
              let+ outer = sym outer in
              fst (Schedule.coalesce ~outer ~inner)
          | Stage
              {
                source;
                tile_loops;
                shared;
                cooperative;
                hoisted;
                swizzle;
                pad_stride;
                pipeline_depth;
                tile_prec;
              } ->
              let* tile_loops = Result.all (List.map tile_loops ~f:sym) in
              let+ source = tn_of source in
              Schedule.Stage
                {
                  source;
                  tile_loops;
                  shared;
                  cooperative;
                  hoisted;
                  swizzle;
                  pad_stride;
                  pipeline_depth = Option.value pipeline_depth ~default:1;
                  tile_prec;
                }
          | Privatize { target; over; acc_prec } ->
              let* over = sym over in
              let+ target = tn_of target in
              Schedule.Privatize { target; over; acc_prec }
          | Expand_zero { tn } ->
              let+ tn = tn_of tn in
              fst (Schedule.expand_zero ~tn)
          | Tensorize { i; j; k; simd_width; tile } ->
              let* k = sym k in
              let* j = sym j in
              let+ i = sym i in
              fst (Schedule.tensorize ?tile ~i ~j ~k ~simd_width ())
          | Fuse_epilogue { target; shared } ->
              let+ target = tn_of target in
              Schedule.Fuse_epilogue { target; shared }
          | Fold_mma { query; width } ->
              let+ query = sym query in
              let op, _, _ = Schedule.fold_mma ~query ~width in
              op
          | Split_reduce { axis; target; num_blocks } ->
              let* target = tn_of target in
              let+ axis = sym axis in
              let op, _, _, _ = Schedule.split_reduce ~axis ~target ~num_blocks in
              op
        in
        let roles = minted_roles_of_op canonical saved_op in
        let syms = minted_syms_of_op op in
        let r = record_minted ~where:"of_saved" ~op_idx:idx r roles syms in
        ({ r with n_ops = idx + 1 }, op :: acc))
  in
  (List.rev rev_sched, r)

(** {2 The disk cache} *)

(* gh-ocannl-568. Where the policy is consulted: [Numerics.get] in the backends' mma and
   narrow-arithmetic paths, and the autotune sketches' tile-shape choice. A winner replayed from
   another policy would also break [Numerics]'s invariant that sibling candidates share one
   policy. *)
let numerics_tag () =
  let policy = Numerics.fingerprint (Numerics.get ()) in
  String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string policy)) 8

(* gh-ocannl-572: the same argument as the numerics tag, for the rest of the settings a backend
   consults when it renders, compiles or dispatches a kernel. This is the backend-independent layer;
   the backend reports its own through [hardware_limits.codegen_tag], because only it knows which of
   its knobs reach its codegen. Why each configuration key reaches the tag is its row of
   [Utils.config_key_classification]; the comments below say only what the tag hashes and under
   which regime. *)
let codegen_tag ~(facts : Device_description.backend_facts)
    ~(limits : Device_description.hardware_limits)
    ~(capabilities : Device_description.codegen_capabilities) () =
  (* Every key is spelled out at its call site, as an explicit [arg_name] string literal, rather
     than passed through a helper: that literal IS how the consistency tests find a configuration
     read ([Test_scan.Config_key_scan]), so a wrapper taking the name as an argument would hide
     these keys from both the registration check and the classification check, as a negative control
     on this very function confirmed. (For the same reason, prose here avoids spelling the marker
     the scanner looks for.) *)
  let gate name value = if value then name else "no-" ^ name in
  let parts =
    [
      (* The whole limits record, not just the backend's [codegen_tag] field: the key's [backend]
         component is the backend NAME, so without this two GPUs of one backend -- differing in
         compute capability, mma formats, shared-memory capacity, thread limits -- share every key
         while generating, rendering and timing candidates differently. The record is exactly the
         device description schedule construction already consults, so hashing it keeps the key as
         discriminating as the decisions it stands for, and a device's own [codegen_tag] rides along
         in it. Its [Key]-class projection (gh-ocannl-1253): the fields only the untimed choosers
         read change neither how a stored winner compiles nor how fast it runs, and the projection
         renders exactly as the whole record did before they existed. *)
      Sexp.to_string
        (Device_description.Limits_key.sexp_of_t (Device_description.limits_key limits));
      (* What the numerics policy RESOLVES to on this backend (gh-ocannl-1117): the backend's own
         compute and accumulator resolution functions, tabulated over every precision, and its mma
         arm table (gh-ocannl-1153: CUDA's tf32 arm, which [accum_prec] cannot tell from no arm).
         The numerics tag hashes the configured mode, which is not the same fact — HIP's [Bf16_auto]
         went wide in gh-ocannl-1051 with the mode unchanged, and the component that kept its old
         winners from replaying was added by hand. Derived from the functions codegen calls, the
         identity now moves exactly when some backend's resolution does. *)
      Device_description.codegen_capabilities_fingerprint capabilities;
      (if Utils.settings.large_models then "wide-index" else "narrow-index");
      (* The EFFECTIVE predicate ([log_level > 1] included), neither the raw flag -- which would
         give the logged and the unlogged regime one key -- nor [log_level] itself. Its sibling
         [Utils.with_runtime_debug] is hashed in the CUDA and HIP tags instead ([--device-debug] /
         [-g]), since only their compilers read it. *)
      gate "routine-logs" (Utils.debug_log_from_routines ());
      (* Where routine logs go matters only when there are routine logs: with the gate off, nothing
         generated or timed depends on it, and hashing it would re-tune for nothing. *)
      gate "stream-logs"
        (Utils.debug_log_from_routines ()
        && Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files");
      (* Not which backend runs — how the C-family backends spell their logging expressions
         ([full_printf_support]: [%g] vs scaled integers). Reaches emitted code only through the
         logging statements, hence the same gate as the stream-log routing above. *)
      gate "uniform-logs"
        (Utils.debug_log_from_routines ()
        && Utils.get_global_flag ~default:false ~arg_name:"prefer_backend_uniformity");
      gate "buffer-aliasing" (Utils.get_global_flag ~default:false ~arg_name:"buffer_aliasing");
    ]
    (* The ON regime is the one hashed, on a GPU backend only: the gate switched off contributes
       nothing, as before the elision existed (gh-ocannl-1257), and a CPU backend, where the gate
       does nothing, keeps the tag it had. Whether an entry stored under the off regime still
       replays is [entry_version]'s question, not the tag's. *)
    @ (if
         Device_description.binds_hardware_grid facts
         && Utils.get_global_flag ~default:true ~arg_name:"gpu_elide_covered_zeros"
       then [ "zero-elision" ]
       else [])
    (* gh-ocannl-1663: the stricter OFF regime is the one hashed, on the backends that seed, so
       existing keys stay put at the built-in default. *)
    @ (if
         facts.Device_description.seeds_untuned_default
         && not (Utils.registered_flag ~arg_name:"model_default_tensorize")
       then [ "no-model-default-tensorize" ]
       else [])
    (* gh-ocannl-1308: the test-only forced Tile_mma decline renders every tensorized candidate as
       its scalar fallback, so a winner crowned under it is not the normal regime's, nor the
       reverse. The ON regime is the one hashed, so no key changes while the hook is off. *)
    @ if Utils.tile_mma_decline_forced () then [ "forced-tile-mma-decline" ] else []
  in
  String.prefix (Stdlib.Digest.to_hex (Stdlib.Digest.string (String.concat ~sep:"\000" parts))) 8

type trajectory = { search_shape : string; steps : (int * float) list } [@@deriving sexp]

type saved_segment = {
  seg_kind : Schedule.segment_kind;
  seg_units : int;
  seg_digest : string;
  seg_saved : saved_schedule;
}
[@@deriving sexp]

let save_segments ?static_indices segmentation tuples =
  let ( let+ ) r f = Result.map r ~f in
  List.map2_exn segmentation tuples ~f:(fun (seg_kind, seg_units) (_, pre, sched, _) ->
      let pre_canon = canonicalize ?static_indices ~with_placements:false pre in
      let+ seg_saved, registry = to_saved (base_registry pre_canon) sched in
      ({ seg_kind; seg_units; seg_digest = digest pre_canon; seg_saved }, registry))
  |> Result.all

let segmentation_of segs = List.map segs ~f:(fun s -> (s.seg_kind, s.seg_units))

(* gh-ocannl-1635: how the beam finals decided a crown, re-exported as [Autotune.finals_outcome];
   defined here so a cache entry can carry it (gh-ocannl-1725). See the interface. *)
type finals_outcome = Finals_not_run | Finals_kept | Finals_swapped | Finals_inconclusive
[@@deriving sexp, equal]

type finals_contender = {
  contender_label : string;
  contender_search_ms : float;
  contender_finals_ms : float option; [@sexp.option]
}
[@@deriving sexp, equal]

(* gh-ocannl-1725: the storing search's beam finals, as its entry keeps them. See the interface. *)
type finals_record = {
  outcome : finals_outcome;
  contenders : finals_contender list;
  playoff_extra : bool; [@sexp.bool]
      (** The last contender used the composite playoff's extra place. Older searches had none. *)
}
[@@deriving sexp, equal]

(* gh-ocannl-2797: a storing search's refused timing windows, by cause. See the interface. *)
type refusals = { refused : int; unbatched : int; unreadable : int } [@@deriving sexp]

type entry = {
  version : int;
  backend : string;
  numerics : string;
  codegen : string;
  objective : string;
  source_digest : string;
  saved : saved_schedule;
  segments : saved_segment list option; [@sexp.option]
  final_identity : final_identity;
  best_ms : float;
  baseline_ms : float;
  default_ms : float option; [@sexp.option]
  mma_best_ms : float option; [@sexp.option]
  best_spread : float option; [@sexp.option]
  default_fingerprint : string option; [@sexp.option]
  best_steps : trajectory option; [@sexp.option]
  budget_cut : bool; [@sexp.bool]
  finals : finals_record option; [@sexp.option]
  refusals : refusals option; [@sexp.option]
}
[@@deriving sexp]

module Version : sig
  type change = Gh of int * string | Staging of int * string
  type t

  val set_by : change -> change list -> t
  (** [set_by first later]: the changes that set values 1, 2, ..., oldest first. A bump appends one.
      Two branches that bump in parallel conflict in git, and keeping both entries gives each its
      own value. Never remove or reorder an entry: what was stored under a later value would read as
      another's. A retired change, or a value that never landed, keeps its place and says so.
      [test/operations/cache_versions] prints the numbering. *)

  val number : t -> int
  val changes : t -> change list
end = struct
  type change = Gh of int * string | Staging of int * string
  type t = { number : int; changes : change list }

  let set_by first later = { number = 1 + List.length later; changes = first :: later }
  let number t = t.number
  let changes t = t.changes
end

(* Bumped on a decode-incompatible payload change — and on a SEARCH-MENU change (gh-ocannl-728). A
   stored crown is the best of the menu that searched it; once the menu offers a candidate the
   search never timed, the entry is still a sound schedule but no longer the answer the key asks
   for, and a warm cache would replay it forever. Non-current entries read as misses; the next
   successful store for the key replaces them. An added optional field needs no bump -- older
   entries read it as absent -- unless every replay must carry it to keep a contract the searched
   report keeps: the finals record (gh-ocannl-1725), without which a replayed [best_ms] above
   another stored reading would be unexplained. *)
let entry_version =
  Version.set_by
    (Staging (103, "the first payload: canonical schedule identities and the disk cache"))
    [
      Staging (104, "a fissioned winner's per-segment schedules");
      Gh (470, "the hoisted [Stage] schedule directive");
      Gh (568, "the numerics policy the entry was tuned under");
      Gh (728, "the [bgrid-in] batch flavor of the GPU matmul sketches");
      Staging (934, "retired (gh-ocannl-1175, reverted): a menu bridging sibling reductions");
      Gh (1166, "the composite playoff, which times candidates the earlier search never did");
      Gh (1164, "a fissioned winner's [segments] carry the segmentation and each schedule");
      Gh (1183, "never landed: claimed on the branch that landed as 11");
      Gh (1165, "never landed: claimed on the branch that landed as 13");
      Gh (1183, "backprop's contractions become matmul sites through an interchange");
      Gh (1175, "a reduction's zero folds into its own segment's sketches");
      Gh (1165, "the coalesced layout's seeds, a search branch beside the sketch families");
      Gh (1325, "wte.grad / v.grad become matmul sites; the scalar blocktile ep twins compile");
      Gh (1414, "two-loop reduction bands become split-reduce sites, coalesced or interchanged");
      Gh (1388, "the seeded untuned plan seeds the search first, a floor older crowns lack");
      Gh (1279, "contraction-coalesced seeds: a two-axis contraction tiled along one merged k");
      Gh (697, "the CPU conv seeds' register-tile twins, a menu older crowns never searched");
      Gh (1397, "a strided 1x1 conv's GEMM row is the taller of b and ow: new seeds at b 2-8");
      Gh (1459, "the contraction-coalesced menu grows a 64x64 block, tensorized and fused leaves");
      Gh (1664, "per-segment singles timed inside the seeded plan, where one is seeded");
      Gh (1725, "the storing search's beam finals record, so every replay explains its times");
      Gh (1697, "split singles re-derived inside the seeded plan, unsplit and new sites too");
      Gh (2079, "NaN-free frozen f32 masters under half twins gain hoisted packing seeds");
      Gh (1843, "CPU seeds' companions take the default preset's per-nest Grid geometry");
      Gh (2275, "plain packed Grid with split k and over-cap conv Grid panels leave the menu");
      Gh (2443, "the GPU fission floor and candidates gain ordered row-owned scatter kernels");
      Gh (2507, "Metal's search gains the untuned plain-cell reduction sink as its floor");
      Gh (2324, "plain packed Grid with split k returns to the menu");
      Gh (2506, "Metal's untuned floor splits long reductions before GPU mapping");
      Gh
        ( 1842,
          "GPU scalar blocktiles use source-minor stage copies with 16-byte bank padding and 3D \
           workgroup split for shallow K" );
      Gh
        ( 2518,
          "GPU scalar blocktiles emit a nopad sibling when bank padding drops a saturated \
           residency tier" );
      Gh (2576, "narrow discrete GPU blocktiles lose low-gain nopad siblings");
      Gh (1000, "the winner's final identity, checked by every replay before the link");
      Gh (2578, "fallback Stage copies divide the smallest-stride source loop first");
      Gh (1306, "the coalesced columns layout gains its fused-epilogue twins");
      Gh (3107, "tensorized GPU matmul seeds whose block two warps divide, 64 threads");
    ]

let sanitize name =
  String.map name ~f:(fun c ->
      if Char.is_alphanum c || Char.equal c '-' || Char.equal c '_' then c else '_')

(* gh-ocannl-755, gh-ocannl-2623: the one parse of the autotuner's timing objective
   ([autotune_timing]), shared by cache keying ([objective_tag]) and [Autotune] ([configured_timing]
   / [timing_of_setting]). Read from configuration here the way the numerics and codegen tags read
   theirs, so a caller that has not resolved a mode of its own keys against the one a search in this
   process would use, and a malformed value fails everywhere with [Utils.Invalid_config_value]. A
   caller that HAS resolved one — [Autotune.tune] with an explicit [~timing] — passes it instead:
   the configuration is then not read. *)
let timing_objective_expected = "isolated or queued"

let parse_timing_objective s =
  match String.lowercase (String.strip s) with
  | "isolated" -> Some `Isolated
  | "queued" -> Some `Queued
  | _ -> None

let configured_timing_objective () =
  Utils.registered_keyword ~arg_name:"autotune_timing" ~expected:timing_objective_expected
    ~parse:parse_timing_objective

let objective_tag () =
  match configured_timing_objective () with `Isolated -> "isolated" | `Queued -> "queued"

(* The components of a cache key, in the order they are concatenated. [cache_key_components] renders
   each by an exhaustive match, so a component with no rendering does not compile, and a
   configuration key's [Utils.Keyed] class can only name one that exists (gh-ocannl-572). *)
let key_components = Utils.all_of_key_component

(* The generation of the CUDA/HIP queued timing policy, which {!cache_key} spells into the [timing]
   component as [queued-v<N>] so an old winner cannot bypass its repaired calibration. The public
   setting and the entry description stay [queued]; only the filename identity changes, and only on
   the backends whose policy changed -- those whose facts state [Queued_deep] (cc and Metal keep the
   bare [queued]). Generation 1 is that bare spelling, from before the policy was versioned. *)
let queued_objective_version =
  Version.set_by
    (Gh (755, "the queued objective, spelled bare [queued] on every backend"))
    [
      Gh (892, "the ~10 ms window premise restored from depth-200 windows");
      Gh (1144, "cap-directed validations; sub-5 us kernels had stayed at 2--5 ms windows");
    ]

(* One resolved cache regime per operation (gh-ocannl-2875): every mutable tag the key, the stored
   entry and the replay guard share is read once here, so a config or numerics change mid-operation
   cannot split them. *)
type regime = {
  backend : string;
  numerics : string;
  codegen : string;
  objective : string;
  pool : string option;
  key_objective : string;
}

let resolve_regime ?objective ~(facts : Device_description.backend_facts)
    ~(limits : Device_description.hardware_limits) ~capabilities ~backend () =
  let objective = match objective with Some o -> sanitize o | None -> objective_tag () in
  let key_objective =
    match (facts.Device_description.queued_timing, objective) with
    | Queued_deep, "queued" -> "queued-v" ^ Int.to_string (Version.number queued_objective_version)
    | (Queued_deep | Queued_legacy), _ -> objective
  in
  {
    backend;
    numerics = numerics_tag ();
    codegen = codegen_tag ~facts ~limits ~capabilities ();
    objective;
    pool = limits.worker_pool_tag;
    key_objective;
  }

let regime_backend r = r.backend
let regime_numerics r = r.numerics
let regime_codegen r = r.codegen
let regime_objective r = r.objective

(* gh-ocannl-2919: process-local operation guard over {!Utils.settings_generation}, kept separate
   from {!regime} so paths that read settings before {!resolve_regime} or build no regime share the
   exact same check. *)
type settings_guard = { operation : string; started_at : int }

let capture_settings_guard ~operation () = { operation; started_at = Utils.settings_generation () }

let check_settings_guard { operation; started_at } =
  let observed_at = Utils.settings_generation () in
  if observed_at <> started_at then
    raise (Utils.Settings_changed { operation; started_at; observed_at })

let entry_matches_regime (r : regime) ~digest (e : entry) =
  String.equal e.source_digest digest
  && String.equal e.backend r.backend
  && String.equal e.numerics r.numerics
  && String.equal e.codegen r.codegen
  && String.equal e.objective r.objective

(* Each component of the key under its constructor, in [key_components] order, an empty rendering
   kept: what [cache_key] concatenates, and what a check comparing two keys component by component
   reads (gh-ocannl-596: a flip has to move the component its classification names, not merely the
   key). *)
let cache_key_components ~timing_identity ~(regime : regime) canonical =
  Option.map timing_identity ~f:(fun identity ->
      let component : Utils.key_component -> string = function
        | Digest -> canonical.digest
        | Backend -> sanitize regime.backend
        | Numerics -> "n" ^ regime.numerics
        | Codegen -> "c" ^ regime.codegen
        (* The worker-pool signature (gh-ocannl-530): CPU crowns do not transfer across pools, so a
           pool change re-tunes instead of replaying. [None] (GPU backends) contributes nothing. *)
        | Pool -> ( match regime.pool with None -> "" | Some tag -> "p" ^ sanitize tag)
        | Device ->
            "d"
            ^ Stdlib.Digest.to_hex
                (Stdlib.Digest.string
                   (Sexp.to_string (Device_description.sexp_of_timing_identity_key identity)))
        (* The autotuner's timing objective (gh-ocannl-755). Isolated timing -- one launch plus one
           host sync -- and queued timing crown DIFFERENT candidates, measured, so an entry crowned
           under one is not the answer to a search asking the other, and its stored times are
           readings of a different quantity. Unlike the pool component this never contributes
           nothing: a key that omitted the objective on some path would let the two regimes share a
           file. *)
        | Timing -> "t" ^ regime.key_objective
      in
      List.map key_components ~f:(fun c -> (c, component c)))

let cache_key ~timing_identity ~regime canonical =
  Option.map (cache_key_components ~timing_identity ~regime canonical) ~f:(fun components ->
      String.concat ~sep:"-"
        (List.filter_map components ~f:(fun (_, part) ->
             Option.some_if (not (String.is_empty part)) part)))

let ensure_dir = Utils.Atomic_file.ensure_dir

(* An entry's filename is a fixed-length digest of its key, never the key itself (gh-ocannl-1228). A
   key grows with every component [key_components] adds, and a filename spelling it out grew past
   Windows' MAX_PATH (260 characters for the whole path, without [LongPathsEnabled]) and, for a long
   enough key, past every filesystem's 255-byte component limit: every store was then refused. The
   digest bounds the name whatever the key; the key itself is stored inside the entry
   ([stored_entry]), and a lookup compares it, so two keys that share a digest -- or that differ
   only in case, on a case-insensitive volume -- read as a miss, never as each other's entry. *)
let cache_file ~dir ~key =
  Stdlib.Filename.concat dir (Stdlib.Digest.to_hex (Stdlib.Digest.string key) ^ ".sexp")

(* The key REGIME is deliberately independent of [entry_version]. The latter says whether the
   payload at a key can be decoded; this stamp says whether the directory's filenames were minted by
   the same [key_components] schema. Bump this once when that schema changes — or when an input it
   leaves out changes what a key stands for. The next store's cache-open then discards the
   superseded generation wholesale, with no migration arm for each historical schema
   (gh-ocannl-835); a lookup reads it as misses and leaves it in place (gh-ocannl-1439). *)
let cache_regime_version =
  Version.set_by
    (Gh (835, "the regime stamp itself"))
    [
      Gh (594, "the [device] component: a concrete timing identity per device");
      Gh (1126, "the [fission] component; empty by default, but default segmentation moved");
      Gh (1124, "lanes for nests with a preamble reduction change the default segmentation");
      Gh (1167, "lane geometry gated per device: HIP segmentation moves under unchanged keys");
      Gh (1164, "[fission] is gone: a fissioned winner persists its own segmentation");
      Gh (1228, "an entry's filename is a digest of its key, which the entry now stores");
      Gh (998, "the licensed float algebra left the post-schedule simplifier for the raw tier");
      Gh (1000, "digests render sealed placement decisions, not the modes that lead to them");
    ]

let regime_stamp_filename = ".ocannl-schedule-cache-regime"
let regime_lock_filename = ".ocannl-schedule-cache.lock"
let regime_stamp_file dir = Stdlib.Filename.concat dir regime_stamp_filename
let regime_lock_file dir = Stdlib.Filename.concat dir regime_lock_filename

(* POSIX record locks are process-scoped, so two Domains of one process do not serialize each other
   through [lockf]. This mutex supplies that half; the permanent lock file supplies the
   cross-process half and is never unlinked, avoiding the unlink/recreate inode race. *)
let cache_open_mutex = Stdlib.Mutex.create ()

let remove_entry path =
  match Unix.unlink path with
  | () -> true
  | exception Unix.Unix_error (Unix.ENOENT, _, _) -> true
  | exception Unix.Unix_error _ -> false

let sweep_superseded_entries dir =
  match Stdlib.Sys.readdir dir with
  | exception Stdlib.Sys_error _ -> false
  | names ->
      Array.fold names ~init:true ~f:(fun removed name ->
          if String.is_suffix name ~suffix:".sexp" then
            remove_entry (Stdlib.Filename.concat dir name) && removed
          else removed)

let unix_refusal error fn arg = Printf.sprintf "%s %s: %s" fn arg (Unix.error_message error)

(* [Sys.file_exists] also answers false when the filesystem refuses the query. Only [ENOENT] and
   [ENOTDIR] can establish absence for a cache lookup or inventory. *)
let stat_path path =
  match Unix.stat path with
  | stats -> Ok (Some stats)
  | exception Unix.Unix_error ((Unix.ENOENT | Unix.ENOTDIR), _, _) -> Ok None
  | exception Unix.Unix_error (error, fn, arg) -> Error (unix_refusal error fn arg)

let probe path = Result.map (stat_path path) ~f:Option.is_some

type regime_stamp = Unstamped | Stamped of int | Unreadable_stamp

let read_regime_stamp dir =
  let path = regime_stamp_file dir in
  match stat_path path with
  | Ok None -> Unstamped
  | Ok (Some { Unix.st_kind = Unix.S_REG; _ }) -> (
      match Int.of_string (String.strip (Stdio.In_channel.read_all path)) with
      | version -> Stamped version
      | exception _ -> Unreadable_stamp)
  | Ok (Some _) | Error _ -> Unreadable_stamp

let write_regime_stamp dir =
  let stamp = regime_stamp_file dir in
  Utils.Atomic_file.write_all ~path:stamp
    ~data:(Int.to_string (Version.number cache_regime_version) ^ "\n")
    ~before_commit:(fun () ->
      Resource_fault_injection.hit
        ~artifact:(Cache_file { path = stamp })
        Schedule_cache_before_regime_commit)
    ()

(* What a cache-open is for (gh-ocannl-1439). Only a [Write] open sweeps: a read never deletes, so
   reading a directory another binary wrote -- inspecting it, replaying a recorded arm -- cannot
   destroy the entries it came to read. A [Read] open of a superseded generation admits nothing and
   changes nothing, and its lookup is a miss; the next store sweeps the generation. *)
type open_mode = Read | Write
type regime_open = Current | Superseded | Refused

let open_current_regime ~mode dir =
  match read_regime_stamp dir with
  | Stamped version when version = Version.number cache_regime_version -> Current
  | Stamped version when version > Version.number cache_regime_version -> Refused
  | Unreadable_stamp -> Refused
  | Unstamped | Stamped _ -> (
      match mode with
      | Read -> Superseded
      | Write ->
          (* Deletions precede the atomic stamp publication. A crash or refusal before publication
             leaves the old stamp in place, so the next writer retries; a current-regime operation
             is admitted only after every old entry is gone and the new stamp is visible. *)
          if sweep_superseded_entries dir then (
            write_regime_stamp dir;
            Current)
          else Refused)

(* Why a cache-open did not admit its operation: the directory is absent (a lookup's ordinary miss
   before the first store, a store's refusal), a [Read] open found a superseded generation (a
   lookup's ordinary miss, left for the next store to sweep), or the lock, the regime stamp or the
   sweep of a superseded regime refused it. *)
type open_refusal = Missing_dir | Superseded_regime | Refused_open of string

(* The record lock a cache-open holds through its operation (gh-ocannl-1492). A [Write] open creates
   the permanent lock file and takes it exclusively. A [Read] open creates and writes nothing: it
   opens an existing lock file read-only and takes it shared -- readers exclude writers, not each
   other -- and a missing lock file reads as unlocked, since every writer creates it before it
   touches the stamp or an entry. So a lookup in a directory it cannot write -- a read-only mount, a
   cache another account owns -- reads its entries rather than refusing to create the lock.

   An unlocked read is checked after the fact: a writer that arrived during it -- the first store
   into a populated directory that came without its lock file -- created the lock file before it
   could sweep or advance the stamp, so a lock file present once the read is done means the read may
   have straddled a regime transition, and it is discarded and repeated under the lock. One absent
   before and after spanned no writer. Only a [Read] open's [f] runs unlocked, and it changes
   nothing, so repeating it is safe. *)
let rec with_regime_lock ~mode dir f =
  let lock_file = regime_lock_file dir in
  let use_fd fd =
    Resource_fault_injection.hit
      ~artifact:(Cache_file { path = lock_file })
      Schedule_cache_before_lock;
    Unix.lockf fd (match mode with Read -> Unix.F_RLOCK | Write -> Unix.F_LOCK) 0;
    f ()
  in
  (* [Utils.with_acquired], not [Stdlib.Fun.protect]: neither acquiring [fd] nor unwinding an
     exception from [f] allocates before [Unix.close fd], so a [Sys.Break] there cannot leak the
     descriptor (gh-ocannl-2850). *)
  match mode with
  | Write ->
      Utils.with_acquired
        ~acquire:(fun () -> Unix.openfile lock_file [ Unix.O_CREAT; Unix.O_RDWR ] 0o666)
        ~release:Unix.close use_fd
  | Read -> (
      let opened = ref false in
      match
        Utils.with_acquired
          ~acquire:(fun () ->
            let fd = Unix.openfile lock_file [ Unix.O_RDONLY ] 0 in
            opened := true;
            fd)
          ~release:Unix.close use_fd
      with
      | result -> result
      | exception Unix.Unix_error (Unix.ENOENT, _, _) when not !opened ->
          let result = f () in
          if Stdlib.Sys.file_exists lock_file then with_regime_lock ~mode dir f else result)

let with_cache_lock ~mode ~dir f =
  Stdlib.Mutex.protect cache_open_mutex (fun () ->
      match with_regime_lock ~mode dir f with
      | result -> Ok result
      | exception Unix.Unix_error (error, fn, arg) -> Error (unix_refusal error fn arg)
      | exception Stdlib.Sys_error msg -> Error msg)

let open_cache ~mode ~dir f =
  match probe dir with
  | Ok false -> Error Missing_dir
  | Error msg -> Error (Refused_open msg)
  | Ok true -> (
      match
        with_cache_lock ~mode ~dir (fun () ->
            match open_current_regime ~mode dir with
            | Current -> Ok (f ())
            | Superseded -> Error Superseded_regime
            | Refused ->
                Error
                  (Refused_open
                     "regime refused: a newer or malformed stamp, or a superseded entry that could \
                      not be removed"))
      with
      | Ok result -> result
      | Error msg -> Error (Refused_open msg))

(* {2 The cache-I/O record} (gh-ocannl-1040) -- see the interface. *)
type cache_op = Store | Lookup [@@deriving sexp_of]

type cache_io = { op : cache_op; dir : string; key : string; refusal : string option }
[@@deriving sexp_of]

let io_recorders : cache_io Queue.t list ref = ref []
let io_recorders_mutex = Stdlib.Mutex.create ()

(* Every critical section releases the mutex on any exception: an [Out_of_memory] or [Sys.Break]
   inside one must not leave every later cache operation of the process blocked on it. *)
let with_recorders f = Stdlib.Mutex.protect io_recorders_mutex f
let note_io io = with_recorders (fun () -> List.iter !io_recorders ~f:(fun q -> Queue.enqueue q io))
let active_io_recorders_for_test () = with_recorders (fun () -> List.length !io_recorders)

let recording_cache_io f =
  let q = Queue.create () in
  let detach () =
    with_recorders (fun () ->
        io_recorders := List.filter !io_recorders ~f:(fun q' -> not (phys_equal q q')))
  in
  let attach () = with_recorders (fun () -> io_recorders := q :: !io_recorders) in
  let release () = Utils.finish_cleanup detach in
  let result = Utils.with_acquired ~acquire:attach ~release f in
  (result, Queue.to_list q)

(* The failures a cache read never absorbs: they are about the process, not the entry, and a miss
   that hides one turns Ctrl-C during a lookup into the start of a search it was meant to stop. *)
let process_level = function
  | Out_of_memory | Stdlib.Sys.Break | Stack_overflow -> true
  | _ -> false

(* What an entry file holds: the full key the filename is a digest of, beside the payload. *)
type stored_entry = { key : string; payload : Sexp.t } [@@deriving sexp]

let read_entry_file file =
  match stored_entry_of_sexp (Sexplib.Sexp.load_sexp file) with
  | { key; payload } -> Some (key, payload)
  | exception exn when not (process_level exn) -> None

let entry_keys ~dir =
  match Stdlib.Sys.readdir dir with
  | exception Stdlib.Sys_error _ -> []
  | names ->
      Array.to_list names
      |> List.filter ~f:(fun name ->
          String.is_suffix name ~suffix:".sexp" && not (Utils.Atomic_file.is_staging_file name))
      |> List.sort ~compare:String.compare
      |> List.filter_map ~f:(fun name ->
          let file = Stdlib.Filename.concat dir name in
          (* The inventory holds the cache lock. A stray pipe must never turn enumeration into a
             blocking open. Participating writers publish regular files under that lock. *)
          match stat_path file with
          | Ok (Some { Unix.st_kind = Unix.S_REG; _ }) -> Option.map (read_entry_file file) ~f:fst
          | Ok None | Ok (Some _) | Error _ -> None)

let entry_inventory ~dir =
  with_cache_lock ~mode:Read ~dir (fun () -> (read_regime_stamp dir, entry_keys ~dir))

(* One entry I/O protocol for every kind of entry the directory holds: schedule winners, abandoned
   searches and placement decisions (gh-ocannl-786) share the lock, the regime stamp, the locked
   read and the atomic commit, and differ only in payload and version check. *)
let read_locked ?before_read ~file ~key ~of_sexp ~current () =
  match probe file with
  | Ok false -> Ok None
  | Error msg -> Error msg
  | Ok true -> (
      try
        Option.iter before_read ~f:(fun f -> f ());
        let stored = stored_entry_of_sexp (Sexplib.Sexp.load_sexp file) in
        (* Another key's entry under this key's digest is a miss, decided before the payload is
           decoded: it is not this key's answer, however well it decodes. *)
        if not (String.equal stored.key key) then Ok None
        else
          let entry = of_sexp stored.payload in
          Ok (if current entry then Some entry else None)
      with
      (* The filesystem refusing an entry the directory listing just showed -- a Windows peer
         holding it without share-read -- is a refusal; an entry that fails to parse or decode is a
         miss the lookup decided. Both read as a miss. *)
      | Stdlib.Sys_error msg -> Error msg
      | exn when not (process_level exn) -> Ok None)

(* Uniqueness, failure cleanup and the Windows-safe commit all live in [Atomic_file]: the committed
   entry is either the old complete file or the new complete file, never an intention. The injection
   point sits in the staged-but-uncommitted window, which is what makes that guarantee testable. *)
let commit_locked ~file ~key sexp =
  try
    Utils.Atomic_file.write_all ~path:file
      ~data:(Sexp.to_string_hum (sexp_of_stored_entry { key; payload = sexp }))
      ~before_commit:(fun () ->
        Resource_fault_injection.hit
          ~artifact:(Cache_file { path = file })
          Schedule_cache_before_commit)
      ();
    None
  with Stdlib.Sys_error msg ->
    (* The cache is an optimization, so a filesystem refusal -- a directory that turned unwritable,
       a Windows peer still holding this entry open past the bounded commit retry -- means the
       tuning result is not saved, not that the run fails. [Atomic_file.write_all] has already
       removed the staging file; an earlier complete entry is still in place. *)
    Some msg

let store_sexp ~dir ~key sexp =
  Option.iter key ~f:(fun key ->
      ensure_dir dir;
      let refusal =
        match
          open_cache ~mode:Write ~dir (fun () ->
              (* A writer killed between staging and commit leaves its staging file behind; nothing
                 else in the process would ever remove it, and a cache directory is long-lived.
                 Sweep once per process, from the writers rather than on a timer. *)
              Utils.Atomic_file.cleanup_stale_once dir;
              commit_locked ~file:(cache_file ~dir ~key) ~key sexp)
        with
        | Ok refusal -> refusal
        | Error Missing_dir -> Some (dir ^ ": the cache directory could not be created")
        (* Unreachable: a [Write] open sweeps a superseded generation or refuses. *)
        | Error Superseded_regime -> Some (dir ^ ": a superseded regime was left unswept")
        | Error (Refused_open msg) -> Some msg
      in
      note_io { op = Store; dir; key; refusal })

(* The stores' reads take the [Version.t] itself, so a store cannot be versioned by a bare
   number. *)
let is_current ~version ~stamped entry = stamped entry = Version.number version

let lookup_sexp ~dir ~key ~of_sexp ~version ~stamped =
  Option.bind key ~f:(fun key ->
      let opened =
        (* A read never deletes (gh-ocannl-1439): neither a superseded generation, which a [Read]
           open leaves for the next store to sweep, nor crash-stale staging files, which the writers
           sweep. *)
        open_cache ~mode:Read ~dir (fun () ->
            let file = cache_file ~dir ~key in
            read_locked
              ~before_read:(fun () ->
                Resource_fault_injection.hit
                  ~artifact:(Cache_file { path = file })
                  Schedule_cache_before_replay)
              ~file ~key ~of_sexp ~current:(is_current ~version ~stamped) ())
      in
      (* A missing directory is the ordinary miss before the first store; a superseded generation is
         the ordinary miss after a regime bump, until a store sweeps it. *)
      let refusal =
        match opened with
        | Ok (Error msg) | Error (Refused_open msg) -> Some msg
        | Ok (Ok _) | Error (Missing_dir | Superseded_regime) -> None
      in
      note_io { op = Lookup; dir; key; refusal };
      match opened with Ok (Ok entry) -> entry | Ok (Error _) | Error _ -> None)

type 'a publication = Published | Kept_existing of 'a | Not_published of string option

(* gh-ocannl-2797, gh-ocannl-2874: [store_sexp]'s commit, decided under the same write lock as a
   read of the entry already there: an existing current entry [keep] accepts stays and is returned
   in [Kept_existing], and a read the filesystem refuses publishes nothing (an entry this process
   cannot read is not one it may assume absent). *)
let publish_sexp ~dir ~key ~of_sexp ~sexp_of ~version ~stamped ~keep entry =
  match key with
  | None -> Not_published None
  | Some key ->
      ensure_dir dir;
      let decided =
        open_cache ~mode:Write ~dir (fun () ->
            Utils.Atomic_file.cleanup_stale_once dir;
            let file = cache_file ~dir ~key in
            match read_locked ~file ~key ~of_sexp ~current:(is_current ~version ~stamped) () with
            | Error msg -> Not_published (Some msg)
            | Ok (Some e) when keep e -> Kept_existing e
            | Ok (Some _ | None) -> (
                match commit_locked ~file ~key (sexp_of entry) with
                | None -> Published
                | Some msg -> Not_published (Some msg)))
      in
      let result =
        match decided with
        | Ok r -> r
        | Error Missing_dir ->
            Not_published (Some (dir ^ ": the cache directory could not be created"))
        | Error Superseded_regime ->
            Not_published (Some (dir ^ ": a superseded regime was left unswept"))
        | Error (Refused_open msg) -> Not_published (Some msg)
      in
      (* A kept entry is what this call read, admitted: no store committed. *)
      (match result with
      | Kept_existing _ -> note_io { op = Lookup; dir; key; refusal = None }
      | Published -> note_io { op = Store; dir; key; refusal = None }
      | Not_published refusal -> note_io { op = Store; dir; key; refusal });
      result

let store ~dir ~key entry = store_sexp ~dir ~key (sexp_of_entry entry)

let publish ~dir ~key ~keep entry =
  publish_sexp ~dir ~key ~of_sexp:entry_of_sexp ~sexp_of:sexp_of_entry ~version:entry_version
    ~stamped:(fun e -> e.version)
    ~keep entry

let lookup ~dir ~key =
  lookup_sexp ~dir ~key ~of_sexp:entry_of_sexp ~version:entry_version ~stamped:(fun e -> e.version)

(** {2 Abandoned searches} *)

(* This is timed evidence, not a crowned schedule. Keep it beside the winner, under the very same
   key with a namespace prefix: adding this record changes no existing identity. *)
type abandonment_entry = { version : int; source_digest : string; trajectory : trajectory }
[@@deriving sexp]

let abandonment_key key = Option.map key ~f:(fun key -> "abandonment-" ^ key)

let store_abandonment ~dir ~key entry =
  store_sexp ~dir ~key:(abandonment_key key) (sexp_of_abandonment_entry entry)

let lookup_abandonment ~dir ~key =
  lookup_sexp ~dir ~key:(abandonment_key key) ~of_sexp:abandonment_entry_of_sexp
    ~version:entry_version ~stamped:(fun e -> e.version)

(** {2 The placement-decision store} *)

type placement_flip = { node : int; flip : Tnode.Search_request.t }
[@@deriving sexp, compare, equal]

type placement_decision = Default | Materialize_all | Refined of placement_flip list
[@@deriving sexp, compare, equal]

type placement_entry = {
  version : int;
  backend : string;
  numerics : string;
  codegen : string;
  objective : string;
  problem_digest : string;
  decision : placement_decision;
  outcome_digest : string;
  shipped_ms : float;
  arm_a_ms : float;
  arm_b_ms : float;
  call_budget_stopped_flips : bool;
}
[@@deriving sexp]

(* Versions [placement_entry] payloads the way [entry_version] versions schedule entries. *)
let placement_entry_version =
  Version.set_by
    (Gh (786, "the placement decision and the arm timings that chose it"))
    [
      Gh (1388, "decisions compared arm searches that lacked the seeded untuned floor");
      Gh (2507, "decisions compared Metal arm searches without the reduction-sink floor");
      Gh (2506, "decisions compared Metal arm searches without untuned split reductions");
      Gh
        ( 2874,
          "call_budget_stopped_flips marks a decision reached after the call budget stopped flips"
        );
    ]

let placement_matches_regime (r : regime) ~problem_digest (e : placement_entry) =
  String.equal e.problem_digest problem_digest
  && String.equal e.backend r.backend
  && String.equal e.numerics r.numerics
  && String.equal e.codegen r.codegen
  && String.equal e.objective r.objective

let placement_key ~timing_identity ~regime canonical =
  Option.map (cache_key ~timing_identity ~regime canonical) ~f:(fun key -> "placements-" ^ key)

let store_placements ~dir ~key entry = store_sexp ~dir ~key (sexp_of_placement_entry entry)

let publish_placements ~dir ~key ~keep entry =
  publish_sexp ~dir ~key ~of_sexp:placement_entry_of_sexp ~sexp_of:sexp_of_placement_entry
    ~version:placement_entry_version
    ~stamped:(fun e -> e.version)
    ~keep entry

let lookup_placements ~dir ~key =
  lookup_sexp ~dir ~key ~of_sexp:placement_entry_of_sexp ~version:placement_entry_version
    ~stamped:(fun e -> e.version)

let shipped_label = function Default -> "A" | Materialize_all -> "B" | Refined _ -> "flip"
