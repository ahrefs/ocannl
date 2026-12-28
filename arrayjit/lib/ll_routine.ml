open Base
module Lazy = Utils.Lazy
module Tn = Tnode
open Ll_ir
open Ll_ir.For_low_level
open Ll_queries

type virtualize_settings = {
  mutable max_visits : int;
  mutable max_inline_reduction : int;
  mutable max_inline_fanin : int;
  mutable inline_scalar_constexprs : bool;
  mutable inline_simple_computations : bool;
  mutable inline_complex_computations : bool;
  mutable footprint_materialization : bool;
}

(* Resolved on first use so linking [arrayjit.ir] without compiling reads no [virtualize_*] /
   [inline_*] keys and a typo does not stop an unrelated program (gh-ocannl-2920). Kept as a
   top-level [lazy] (so [Config_key_scan.process_lifetime_reads] tracks the 7 keys) behind a
   double-checked mutex + atomic memo so concurrent domains cannot hit [Lazy.Undefined]. *)
let virtualize_settings_lazy =
  lazy
    (let max_visits = Utils.registered_int ~arg_name:"virtualize_max_visits" in
     let max_inline_reduction = Utils.registered_int ~arg_name:"virtualize_max_inline_reduction" in
     let max_inline_fanin = Utils.registered_int ~arg_name:"virtualize_max_inline_fanin" in
     let inline_scalar_constexprs =
       Utils.get_global_flag ~default:true ~arg_name:"inline_scalar_constexprs"
     in
     let inline_simple_computations =
       Utils.get_global_flag ~default:true ~arg_name:"inline_simple_computations"
     in
     let inline_complex_computations =
       Utils.get_global_flag ~default:true ~arg_name:"inline_complex_computations"
     in
     let footprint_materialization =
       Utils.get_global_flag ~default:true ~arg_name:"virtualize_footprint_materialization"
     in
     {
       max_visits;
       max_inline_reduction;
       max_inline_fanin;
       inline_scalar_constexprs;
       inline_simple_computations;
       inline_complex_computations;
       footprint_materialization;
     })

let virtualize_settings =
  let lock = Stdlib.Mutex.create () and memo = Atomic.make None in
  fun () ->
    match Atomic.get memo with
    | Some s -> s
    | None ->
        Stdlib.Mutex.protect lock (fun () ->
            match Atomic.get memo with
            | Some s -> s
            | None ->
                let s = Lazy.force virtualize_settings_lazy in
                Atomic.set memo (Some s);
                s)

type read_charge = {
  loads : Set.M(Tnode).t;
  sites : Set.M(Read_site).t Map.M(Tnode).t;
  selects : select_charge list;
}
[@@deriving sexp_of]

and select_charge = { speculable : bool; arms : read_charge list }

type traced_array = {
  tn : Tn.t;
  has_assignment : bool;
  zero_initialized_by_code : bool;
  zeroed_out : bool;
  read_before_write : bool;
  read_only : bool;
  is_scalar_constexpr : bool;
  is_accessing : bool;
  is_complex : bool;
  prefers_virtual_one_hot : bool;
  has_non_one_hot_setter : bool;
  is_range_producer : bool;
  inline_reduction_extent : int;
  read_by_other : bool;
  setter_groups : read_charge list list;
  inline_fanin : int;
}
[@@deriving sexp_of]

let default_traced_array tn =
  {
    tn;
    has_assignment = false;
    zero_initialized_by_code = false;
    zeroed_out = false;
    read_before_write = false;
    read_only = false;
    is_scalar_constexpr = false;
    is_accessing = false;
    is_complex = false;
    prefers_virtual_one_hot = false;
    has_non_one_hot_setter = false;
    is_range_producer = false;
    inline_reduction_extent = 1;
    read_by_other = false;
    setter_groups = [];
    inline_fanin = 1;
  }

type 'plc optimize_ctx_over = {
  computations : (Indexing.Index_vec.t option * t) list Map.M(Tnode).t;
  placements : 'plc;
  alias_candidates : Tnode.t_set;
}
[@@deriving sexp_of]

type optimize_ctx = Tnode.Placements.open_ optimize_ctx_over [@@deriving sexp_of]

let empty_optimize_ctx () =
  {
    computations = Map.empty (module Tnode);
    placements = Tnode.Placements.empty;
    alias_candidates = Set.empty (module Tnode);
  }

let decide_materialized_on_plc ?(provenance = Tn.Site "31:decide-materialized") plc tn =
  if Tnode.Placements.is_require_virtual plc tn then plc
  else
    match Tnode.Placements.get plc tn with
    | None | Some ((Tnode.Never_virtual | Tnode.On_device), _) ->
        Tnode.Placements.update plc tn Tnode.On_device provenance
    | Some ((Tnode.Virtual | Tnode.Local | Tnode.Effectively_constant), _) -> plc

let decide_materialized ?(provenance = Tn.Site "31:decide-materialized") (optim_ctx : optimize_ctx)
    tns =
  let placements =
    List.fold tns ~init:optim_ctx.placements ~f:(decide_materialized_on_plc ~provenance)
  in
  { optim_ctx with placements }

let place (optim_ctx : optimize_ctx) tn mode provenance =
  { optim_ctx with placements = Tnode.Placements.update optim_ctx.placements tn mode provenance }

let decide_search ?(provenance = Tn.Site "31:decide-materialized") (optim_ctx : optimize_ctx)
    (decisions : (Tn.t * Tn.Search_request.t) list) =
  let placements =
    List.fold decisions ~init:optim_ctx.placements ~f:(fun plc (tn, d) ->
        match d with
        | Tn.Search_request.Materialize -> decide_materialized_on_plc ~provenance plc tn
        | Inline -> Tnode.Placements.set_soft_preference plc tn Pref_inline
        | Footprint -> Tnode.Placements.set_soft_preference plc tn Pref_footprint)
  in
  { optim_ctx with placements }

type traced_store = traced_array Map.M(Tn).t [@@deriving sexp_of]
type swizzle_kind = Swizzle_elem | Swizzle_b128 [@@deriving sexp, compare, equal]

type flip_alternative = {
  fa_flip : Tnode.Search_request.t;
  fa_recompute_cost : int;
  fa_modeled : bool;
  fa_refused : string option;
}
[@@deriving sexp_of]

type flip_candidate = {
  fc_tn : Tnode.t;
  fc_default : Tnode.Search_request.t;
  fc_alternatives : flip_alternative list;
}
[@@deriving sexp_of]

type pipelined_tile = { pt_depth : int; pt_rotor : Indexing.symbol } [@@deriving sexp_of]

type ('ctx, 'store) routine_over = {
  traced_store : 'store;
  optimize_ctx : 'ctx;
  llc : t;
  merge_node : Tnode.t option;
  workgroup_shared : Set.M(Tnode).t;
  simdgroup_fragments : Set.M(Tnode).t;
  masked_fragments : Set.M(Tnode).t;
  swizzled : swizzle_kind Map.M(Tnode).t;
  pipelined : pipelined_tile Map.M(Tnode).t;
  privatized_tiles : (Tnode.t * Tnode.t) list;
  zero_fringe : Set.M(Tnode).t;
  flip_candidates : flip_candidate list;
  spliced_rbw : Set.M(Tnode).t;
  source : t;
}
[@@deriving sexp_of]

type 'plc optimized_over = ('plc optimize_ctx_over, traced_store) routine_over [@@deriving sexp_of]
type kernel = (unit, Tnode.t_set) routine_over
type optimized = Tnode.Placements.open_ optimized_over [@@deriving sexp_of]
type sealed_routine = Tnode.Placements.sealed optimized_over [@@deriving sexp_of]

let with_placements (o : _ optimized_over) placements =
  { o with optimize_ctx = { o.optimize_ctx with placements } }

let store_nodes (o : _ optimized_over) = Set.of_list (module Tnode) (Map.keys o.traced_store)

(* Nodes written anywhere in [llc] (including inside [Local_scope] bodies, matching
   [trace_node_facts]'s [local_scopes = Visit] so raw analysis probes like [prelowered_seam] phase 6
   keep their registration while sibling loops reusing a symbol do not claim each other's
   candidates, gh-ocannl-2551). Skips dead loops and projection-discarded operands. *)
let body_writers (llc : t) : Tn.t_set =
  let open Access_fold in
  let statement _ acc stmt = Continue (Option.fold (direct_write stmt) ~init:acc ~f:Set.add) in
  fold ~policy:live ~hooks:{ (hooks ()) with statement } ~init:(Set.empty (module Tnode)) llc

let virtual_producers_of ~source_writers ~placements ~computations : Tn.t_set =
  Map.fold computations
    ~init:(Set.empty (module Tn))
    ~f:(fun ~key:tn ~data:_ acc ->
      if
        Set.mem source_writers tn
        && Tn.equal_decision (Tn.Placements.seal_node placements tn) Tn.Virtual
      then Set.add acc tn
      else acc)

let routine_written_nodes (o : optimized) : Tn.t_set =
  (* Shipped executable writes count directly; virtual producers count only when this compile both
     had a live write to the node in [source], retained its stored computation, and actually seals
     it [Virtual]. Dead loops and discarded operands are skipped by [body_writers]. *)
  let shipped_writers = body_writers o.llc in
  let source_writers = body_writers o.source in
  let virtual_producers =
    virtual_producers_of ~source_writers ~placements:o.optimize_ctx.placements
      ~computations:o.optimize_ctx.computations
  in
  Set.union shipped_writers virtual_producers

let settled_by = Tnode.Site "1000:routine-settlement"

let seal (o : optimized) : sealed_routine =
  with_placements o
    (Tnode.Placements.seal o.optimize_ctx.placements ~nodes:(store_nodes o)
       ~writers:(routine_written_nodes o) ~provenance:settled_by)

let reopen (o : sealed_routine) : optimized =
  with_placements o (Tnode.Placements.start o.optimize_ctx.placements)

module Scheduled = struct
  type code = t

  type 'plc t = {
    state : 'plc optimize_ctx_over;
    registry : traced_store;
    first : kernel;
    rest : kernel list;
  }

  type open_ = Tnode.Placements.open_ t
  type sealed = Tnode.Placements.sealed t

  let project (o : optimized) : kernel = { o with optimize_ctx = (); traced_store = store_nodes o }

  let whole (o : optimized) =
    { state = o.optimize_ctx; registry = o.traced_store; first = project o; rest = [] }

  (* The same node may occur in several projections, or in the original lowering and the result. Its
     record belongs to the analysis that produced the code. *)
  let register registry store =
    if phys_equal registry store then registry
    else
      Map.merge_skewed registry store ~combine:(fun ~key a b ->
          if phys_equal a b then a
          else
            invalid_arg
              (Stdlib.Format.asprintf "schedule modified existing traced_array record for %a"
                 Tn.Debug_name.pp (Tn.debug_name key)))

  let build state first rest ~f =
    let ( let* ) r f = Result.bind r ~f in
    let* o, info = f state (Map.empty (module Tn)) first in
    let rec loop (acc : open_) rev_info = function
      | [] -> Ok ({ acc with rest = List.rev acc.rest }, List.rev rev_info)
      | item :: items ->
          let* (o : optimized), info = f acc.state acc.registry item in
          let registry = register acc.registry o.traced_store in
          loop
            { acc with state = o.optimize_ctx; registry; rest = project o :: acc.rest }
            (info :: rev_info) items
    in
    loop (whole o) [ info ] rest

  let build_exn state items ~f =
    match items with
    | [] -> invalid_arg "Scheduled.build_exn: no kernels"
    | first :: rest -> (
        match build state first rest ~f:(fun state known item -> Ok (f state known item, ())) with
        | Ok (s, _) -> s
        | Error impossible -> Nothing.unreachable_code impossible)

  let cut (o : optimized) codes =
    build_exn o.optimize_ctx codes ~f:(fun optimize_ctx _ llc -> { o with optimize_ctx; llc })

  let kernels s = s.first :: s.rest

  let segments s =
    List.map (kernels s) ~f:(fun k ->
        let traced_store =
          if Set.length k.traced_store = Map.length s.registry then s.registry
          else
            Set.fold k.traced_store
              ~init:(Map.empty (module Tn))
              ~f:(fun acc key -> Map.add_exn acc ~key ~data:(Map.find_exn s.registry key))
        in
        { k with optimize_ctx = s.state; traced_store })

  let filter_map2 s values ~f =
    match
      List.filter_map
        (List.zip_exn (kernels s) values)
        ~f:(fun (k, v) ->
          Option.map (f k v) ~f:(fun k' ->
              if not (Set.is_subset k'.traced_store ~of_:k.traced_store) then
                invalid_arg "Scheduled.filter_map2: added store membership";
              k'))
    with
    | [] -> s
    | first :: rest ->
        let held =
          Set.union_list (module Tn) (List.map (first :: rest) ~f:(fun k -> k.traced_store))
        in
        { s with first; rest; registry = Map.filter_keys s.registry ~f:(Set.mem held) }

  let seal ~(lowered : optimized) (s : open_) =
    let nodes = Set.union (store_nodes lowered) (Set.of_list (module Tn) (Map.keys s.registry)) in
    let source_writers = body_writers lowered.source in
    let virtual_producers =
      virtual_producers_of ~source_writers ~placements:s.state.placements
        ~computations:s.state.computations
    in
    let kernel_writers = List.map (kernels s) ~f:(fun k -> body_writers k.llc) in
    let writers = Set.union_list (module Tn) (virtual_producers :: kernel_writers) in
    let placements = Tn.Placements.seal s.state.placements ~nodes ~writers ~provenance:settled_by in
    let state = { s.state with placements } in
    ( { lowered with optimize_ctx = state },
      { s with state },
      register lowered.traced_store s.registry )
end

type footprint = {
  fp_total : int;
  fp_working : int;
  fp_constants : int;
  fp_dedicated : int;
  fp_planned : int;
  fp_nodes : int;
}
[@@deriving sexp_of, equal]

(* gh-ocannl-1620: whether [tn] is routine-local scratch ([Local] is only ever an earlier routine's
   finalization decision, never declared intent or a mid-optimization placement). *)
let routine_local (plc : Tn.Placements.open_) (tn : Tn.t) =
  Tn.Placements.known_non_virtual plc tn && Tn.Placements.known_not_materialized plc tn

module For_low_level = struct
  let body_writers = body_writers
  let routine_local = routine_local
end
