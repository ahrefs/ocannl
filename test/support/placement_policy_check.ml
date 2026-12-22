(* Differential policy-equivalence helper for ahrefs/ocannl#1000 Slice 3 (row Y1a): verifies that
   [Tnode.Placements.seal_node] and [Tnode.Placements.seal] over [open_of_legacy] agree with legacy
   forcing ([is_virtual_force] -> [is_materialized_force], [is_in_context_force], [is_local_peek])
   on concrete 3-way decisions, and with [default_to_most_local] on both decisions and [Refined]
   provenance, without mutating the source legacy table or [open_]'s [peek] answers. *)

open Base
open Verdict.Claims
module Asgns = Ir.Assignments
module LL = Ir.Low_level
module Tn = Ir.Tnode

let test_prov = Tn.Site "99:test-setup"

type legacy_state =
  [ `Virtual | `Local | `On_device | `Never_virtual | `Effectively_constant | `None ]
[@@deriving equal, sexp_of]

let legacy_state_of (plc : Tn.Placements.t) (tn : Tn.t) : legacy_state =
  match Tn.Placements.get plc tn with
  | None -> `None
  | Some (Tn.Virtual, _) -> `Virtual
  | Some (Tn.Local, _) -> `Local
  | Some (Tn.On_device, _) -> `On_device
  | Some (Tn.Never_virtual, _) -> `Never_virtual
  | Some (Tn.Effectively_constant, _) -> `Effectively_constant

let decision_of_mode_exn (m : Tn.memory_mode) : Tn.decision =
  match m with
  | Tn.Virtual -> Tn.Virtual
  | Tn.Local -> Tn.Local
  | Tn.On_device -> Tn.On_device
  | Tn.Never_virtual | Tn.Effectively_constant ->
      invalid_arg
        ("Placement_policy_check.decision_of_mode_exn: unresolved mode "
        ^ Sexp.to_string (Tn.sexp_of_memory_mode m))

let add_optimized (acc : Tn.t_set) (opt : LL.optimized) : Tn.t_set =
  let acc = List.fold (Map.keys opt.LL.traced_store) ~init:acc ~f:Set.add in
  let acc = List.fold (Map.keys opt.LL.optimize_ctx.LL.computations) ~init:acc ~f:Set.add in
  let acc =
    List.fold
      (Hashtbl.keys opt.LL.optimize_ctx.LL.placements.Tn.Placements.table)
      ~init:acc ~f:Set.add
  in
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
  let acc = List.fold segments ~init:acc ~f:add_optimized in
  List.fold extra ~init:acc ~f:Set.add

let table_snapshot (plc : Tn.Placements.t) =
  Hashtbl.to_alist plc.Tn.Placements.table
  |> List.sort ~compare:(fun (a, _) (b, _) -> Tn.compare a b)

let same_snapshot a b =
  List.equal
    (fun (ta, (ma, pa)) (tb, (mb, pb)) ->
      Tn.equal ta tb && Tn.equal_memory_mode ma mb && Tn.equal_provenance pa pb)
    a b

let check_node ~label ~(plc : Tn.Placements.t) ~(open_ : Tn.Placements.open_)
    ~(sealed : Tn.Placements.sealed) (tn : Tn.t) : bool =
  let p_force = Tn.Placements.copy plc in
  let is_virt = Tn.Placements.is_virtual_force p_force tn test_prov in
  let is_mat =
    if is_virt then false else Tn.Placements.is_materialized_force p_force tn test_prov
  in
  let forced_dec =
    match Tn.Placements.get p_force tn with
    | Some (m, _) -> decision_of_mode_exn m
    | None -> failwith "Placement_policy_check: forcing reader left node undecided"
  in
  let p_ctx = Tn.Placements.copy plc in
  let is_in_ctx = Tn.Placements.is_in_context_force p_ctx tn test_prov in
  let is_local_p = Tn.Placements.is_local_peek plc tn in
  let p_default = Tn.Placements.copy plc in
  Tn.Placements.default_to_most_local p_default tn test_prov;
  let default_dec, default_prov =
    match Tn.Placements.get p_default tn with
    | Some (m, prov) -> (decision_of_mode_exn m, prov)
    | None -> failwith "Placement_policy_check: default_to_most_local left node undecided"
  in
  let sn = Tn.Placements.seal_node open_ tn in
  let sealed_dec, sealed_prov =
    match Tn.Placements.decided sealed tn with
    | Some pair -> pair
    | None -> failwith "Placement_policy_check: sealed missing domain node"
  in
  let sealed_exn = Tn.Placements.decided_exn sealed tn in
  let ok =
    Tn.equal_decision sn forced_dec && Tn.equal_decision sealed_dec sn
    && Tn.equal_decision sealed_exn sn && Tn.equal_decision default_dec sn
    && Tn.equal_provenance sealed_prov default_prov
    && Bool.equal is_virt (Tn.equal_decision sn Tn.Virtual)
    && Bool.equal is_mat (Tn.equal_decision sn Tn.On_device)
    && Bool.equal is_local_p (Tn.equal_decision sn Tn.Local)
    && Bool.equal is_in_ctx ((not (Tn.is_alias tn)) && Tn.equal_decision sn Tn.On_device)
  in
  if not ok then
    Stdio.eprintf
      "placement policy mismatch (%s) node=%a legacy=%s observable=%b seal_node=%s forced=%s \
       default=%s sealed_prov=%s default_prov=%s (not part of the golden)\n\
       %!"
      label Tn.Debug_name.output (Tn.debug_name tn)
      (Sexp.to_string (sexp_of_legacy_state (legacy_state_of plc tn)))
      (Tn.is_observable tn)
      (Sexp.to_string (Tn.sexp_of_decision sn))
      (Sexp.to_string (Tn.sexp_of_decision forced_dec))
      (Sexp.to_string (Tn.sexp_of_decision default_dec))
      (Tn.provenance_to_string sealed_prov)
      (Tn.provenance_to_string default_prov);
  ok

let check_placements ~label ~(plc : Tn.Placements.t) ~(nodes : Tn.t_set) () : unit =
  let node_list = Set.to_list nodes in
  p (label ^ ": node domain is non-empty") (not (List.is_empty node_list));
  let before_table = table_snapshot plc in
  let open_ = Tn.Placements.open_of_legacy plc in
  let peek_before = List.map node_list ~f:(fun tn -> (tn, Tn.Placements.peek open_ tn)) in
  let sealed =
    match Tn.Placements.seal open_ ~nodes ~provenance:test_prov with
    | Ok s -> s
    | Error refusal ->
        failwith
          ("Placement_policy_check: seal refused: "
          ^ Sexp.to_string (Tn.Placements.sexp_of_refusal refusal))
  in
  p_all
    (label
   ^ ": seal_node and seal match legacy forcing decisions and default_to_most_local provenance")
    node_list
    ~f:(check_node ~label ~plc ~open_ ~sealed);
  let after_table = table_snapshot plc in
  let peek_after = List.map node_list ~f:(fun tn -> (tn, Tn.Placements.peek open_ tn)) in
  p
    (label ^ ": source legacy placements table and open_ peek answers are untouched")
    (same_snapshot before_table after_table
    && List.equal
         (fun (a, pa) (b, pb) -> Tn.equal a b && Option.equal Tn.equal_decision pa pb)
         peek_before peek_after)

let check_state_present ~label ~(plc : Tn.Placements.t) ~(nodes : Tn.t_set) ~(state : legacy_state)
    (state_name : string) : unit =
  p_exists
    (label ^ ": domain visits legacy state " ^ state_name)
    (Set.to_list nodes)
    ~f:(fun tn -> equal_legacy_state (legacy_state_of plc tn) state)
