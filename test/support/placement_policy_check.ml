(* What the default placement policy decides (ahrefs/ocannl#1000 §2.2), written out here
   independently of [Tnode.Placements]' resolver: {!expected} gives the decision and the provenance
   for a node's placement state, its observability and its size, and the checks hold
   [Tnode.Placements.seal_node] and [Tnode.Placements.seal] to it over a whole node domain, without
   changing the [open_] either starts from. Until Slice 6 the forcing readers were the oracle. *)

open Base
open Verdict.Claims
module Asgns = Ir.Assignments
module LL = Ir.Low_level
module Tn = Ir.Tnode

let test_prov = Tn.Site "99:test-setup"

type legacy_state =
  [ `Virtual | `Local | `On_device | `Never_virtual | `Effectively_constant | `None ]
[@@deriving equal, sexp_of]

let legacy_state_of (plc : Tn.Placements.open_) (tn : Tn.t) : legacy_state =
  match Tn.Placements.get plc tn with
  | None -> `None
  | Some (Tn.Virtual, _) -> `Virtual
  | Some (Tn.Local, _) -> `Local
  | Some (Tn.On_device, _) -> `On_device
  | Some (Tn.Never_virtual, _) -> `Never_virtual
  | Some (Tn.Effectively_constant, _) -> `Effectively_constant

(* [threshold] is the [stack_threshold_in_bytes] in force. A node constrained to storage goes on the
   stack up to it, inclusive; 0 lifts the limit. *)
let expected ~threshold (plc : Tn.Placements.open_) (tn : Tn.t) : Tn.decision * Tn.provenance =
  let fits_the_stack =
    threshold = 0
    || Tn.num_elems tn * Ir.Ops.prec_in_bytes (Lazy.force tn.storage_prec) <= threshold
  in
  match (Tn.Placements.get plc tn, Tn.Placements.is_observed_open plc tn) with
  | Some (Virtual, prov), _ -> (Virtual, prov)
  | Some (Local, prov), _ -> (Local, prov)
  | Some (On_device, prov), _ -> (On_device, prov)
  | Some (Effectively_constant, prov), _ -> (Virtual, Refined (prov, test_prov))
  | Some (Never_virtual, prov), observable ->
      ((if observable || not fits_the_stack then On_device else Local), Refined (prov, test_prov))
  | None, observable -> ((if observable then On_device else Virtual), test_prov)

let add_optimized (acc : Tn.t_set) (opt : LL.optimized) : Tn.t_set =
  let acc = List.fold (Map.keys opt.LL.traced_store) ~init:acc ~f:Set.add in
  let acc = List.fold (Map.keys opt.LL.optimize_ctx.LL.computations) ~init:acc ~f:Set.add in
  let acc = Set.union acc (Tn.Placements.nodes opt.LL.optimize_ctx.LL.placements) in
  let acc = List.fold (LL.touched_tns_in_order opt.LL.llc) ~init:acc ~f:Set.add in
  List.fold (LL.touched_tns_in_order opt.LL.source) ~init:acc ~f:Set.add

let domain_of ?comp ?lowered ?(segments = []) ?(extra = []) () : Tn.t_set =
  let acc = Set.empty (module Tn) in
  let acc =
    match comp with
    | None -> acc
    | Some (c : Asgns.comp) ->
        Set.union acc (Set.union (Asgns.collect_mentioned c.Asgns.asgns) c.Asgns.embedded_nodes)
  in
  let acc = Option.fold lowered ~init:acc ~f:add_optimized in
  let acc = List.fold segments ~init:acc ~f:(fun acc seg -> add_optimized acc (LL.reopen seg)) in
  List.fold extra ~init:acc ~f:Set.add

let entries_snapshot (plc : Tn.Placements.open_) =
  Set.to_list (Tn.Placements.nodes plc)
  |> List.map ~f:(fun tn -> (tn, Option.value_exn (Tn.Placements.get plc tn)))

let same_snapshot a b =
  List.equal
    (fun (ta, (ma, pa)) (tb, (mb, pb)) ->
      Tn.equal ta tb && Tn.equal_memory_mode ma mb && Tn.equal_provenance pa pb)
    a b

let check_node ~label ~threshold ~(plc : Tn.Placements.open_) ~(sealed : Tn.Placements.sealed)
    (tn : Tn.t) : bool =
  let want, want_prov = expected ~threshold plc tn in
  let sn = Tn.Placements.seal_node plc tn in
  let sealed_dec, sealed_prov =
    match Tn.Placements.decided sealed tn with
    | Some pair -> pair
    | None -> failwith "Placement_policy_check: sealed missing domain node"
  in
  let ok =
    Tn.equal_decision sn want && Tn.equal_decision sealed_dec want
    && Tn.equal_decision (Tn.Placements.decided_exn sealed tn) want
    && Tn.equal_provenance sealed_prov want_prov
    && Bool.equal
         (Tn.Placements.in_context sealed tn)
         (Option.is_none (Tn.Placements.alias_of_open plc tn) && Tn.equal_decision want On_device)
  in
  if not ok then
    Stdio.eprintf
      "placement policy mismatch (%s) node=%a state=%s observable=%b seal_node=%s sealed=%s \
       expected=%s sealed_prov=%s expected_prov=%s (not part of the golden)\n\
       %!"
      label Tn.Debug_name.output (Tn.debug_name tn)
      (Sexp.to_string (sexp_of_legacy_state (legacy_state_of plc tn)))
      (Tn.Placements.is_observed_open plc tn)
      (Sexp.to_string (Tn.sexp_of_decision sn))
      (Sexp.to_string (Tn.sexp_of_decision sealed_dec))
      (Sexp.to_string (Tn.sexp_of_decision want))
      (Tn.provenance_to_string sealed_prov)
      (Tn.provenance_to_string want_prov);
  ok

let check_placements ?(threshold = Utils.registered_int ~arg_name:"stack_threshold_in_bytes") ~label
    ~(plc : Tn.Placements.open_) ~(nodes : Tn.t_set) () : unit =
  let node_list = Set.to_list nodes in
  p (label ^ ": node domain is non-empty") (not (List.is_empty node_list));
  let before = entries_snapshot plc in
  let peek_before = List.map node_list ~f:(fun tn -> (tn, Tn.Placements.peek plc tn)) in
  let sealed = Tn.Placements.seal plc ~nodes ~writers:nodes ~provenance:test_prov in
  p_all
    (label ^ ": seal_node and seal decide what the policy says, and seal records why")
    node_list
    ~f:(check_node ~label ~threshold ~plc ~sealed);
  let after = entries_snapshot plc in
  let peek_after = List.map node_list ~f:(fun tn -> (tn, Tn.Placements.peek plc tn)) in
  p
    (label ^ ": source placement entries and peek answers are untouched")
    (same_snapshot before after
    && List.equal
         (fun (a, pa) (b, pb) -> Tn.equal a b && Option.equal Tn.equal_decision pa pb)
         peek_before peek_after)

let check_state_present ~label ~(plc : Tn.Placements.open_) ~(nodes : Tn.t_set)
    ~(state : legacy_state) (state_name : string) : unit =
  p_exists
    (label ^ ": domain visits legacy state " ^ state_name)
    (Set.to_list nodes)
    ~f:(fun tn -> equal_legacy_state (legacy_state_of plc tn) state)
