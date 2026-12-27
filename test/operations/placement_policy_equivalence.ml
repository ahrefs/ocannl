(* ahrefs/ocannl#1000 (row Y1): [Tnode.Placements.seal_node] and [Tnode.Placements.seal] (through
   the effective declaration) against the default policy as [Placement_policy_check.expected] writes
   it out, for both decisions and [Refined] provenance.

   Covers: 1. Multi-pattern compiled corpus visiting every reachable placement state ([Virtual],
   [Never_virtual] small and large, [On_device], [Effectively_constant], [None]), checked before
   sealing and after compile. 2. Exhaustive synthetic matrix exercising every arm of the single
   internal resolver ([resolve_node] / [intent_of_node]), including [Effectively_constant] +
   observable, [Effectively_constant] + [Proposed_never_virtual], [Never_virtual] + observable /
   small / large / disabled stack threshold, [None] + observable / unobserved, entry-over-intent
   precedence, inherited overrides, and [update]'s rejection of an [Effectively_constant] entry. *)

open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Asgns = Ir.Assignments
module Idx = Ir.Indexing
module LL = Ir.Low_level
module Ops = Ir.Ops
module Tn = Ir.Tnode
module PPC = Placement_policy_check

let prov_a = Tn.Site "99:test-setup"
let prov_b = Tn.Site "991:test-setup"
let mk = Ll_test.node_factory ~first_id:80000 ~dims:[| 4 |] ()

(* Compare each constructor to a separate node carrying the old writer's declaration. [PPC.expected]
   alone would miss a mistaken role that moves get and seal together. *)
let () =
  let module P = Tn.Placements in
  let minted role = Tn.Minted { role; by = prov_a } in
  let legacy : (Tn.kind * Tn.memory_mode * Tn.provenance) list =
    [
      (Literal_constant { persistent = false }, Effectively_constant, Site "24:literal-constant");
      (Literal_constant { persistent = true }, Effectively_constant, Site "24:literal-constant");
      (Host_data { mutable_ = false }, On_device, Site "49:ndarray-backed");
      (Host_data { mutable_ = true }, On_device, Site "49:ndarray-backed");
      (Parameter, On_device, Site "241:param-value");
      (minted Minted_virtual, Virtual, prov_a);
      (minted Minted_scratch, Never_virtual, prov_a);
      (minted Minted_local, Local, prov_a);
      (minted Minted_device, On_device, prov_a);
      (minted Minted_packed_constant, Effectively_constant, prov_a);
    ]
  in
  let check tn request =
    let transition =
      try
        Option.iter request ~f:(fun mode -> Tn.update_memory_mode tn mode prov_b);
        `Accepted
      with
      | Invalid_argument _ -> `Incompatible
      | Utils.User_error _ -> `Refused
    in
    let nodes = Set.singleton (module Tn) tn in
    let sealed = P.seal P.empty ~nodes ~writers:nodes ~provenance:prov_b in
    let proposal d = Result.is_ok (P.propose P.empty tn d prov_b) in
    ( transition,
      P.get P.empty tn,
      P.seal_node P.empty tn,
      P.decided sealed tn,
      proposal Virtual,
      proposal Local,
      proposal On_device )
  in
  let cases =
    List.cartesian_product legacy
      (List.cartesian_product [ 4; 4096 ]
         (List.cartesian_product [ true; false ] [ None; Some Tn.On_device; Some Tn.Virtual ]))
  in
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "256") ]
    (fun () ->
      p_all "kinds match the legacy writers through requests, proposals and both seals" cases
        ~f:(fun ((kind, mode, by), (size, (obs, request))) ->
          let dims = [| size |] in
          let a = mk ~kind ~dims "kind" and b = mk ~dims "legacy" in
          Tn.update_memory_mode b mode by;
          if obs then (
            Tn.set_observable a;
            Tn.set_observable b);
          Option.is_none a.memory_mode_intent && Poly.equal (check a request) (check b request)));
  let raw = mk "fixed_raw" in
  p "a raw node is born fixed"
    (match Tn.promote_to_parameter raw with
    | () -> false
    | exception Invalid_argument _ -> Tn.equal_kind (Tn.kind raw) Computed)

(* 1. Multi-pattern compiled corpus covering parameters, ndarray inputs, literal constants,
   cap-materialized small and large [Never_virtual] nodes, virtualized intermediates, explicit
   [Require_virtual]/[Materialize], and undecided nodes. *)
let () =
  Tensor.unsafe_reinitialize ();
  let x_small =
    NTDSL.init ~l:"ppe_x_small" ~prec:Ops.single ~o:[ 4 ]
      ~f:(function [| i |] -> Float.of_int (i + 1) | _ -> assert false)
      ()
  in
  let w_param = TDSL.param ~value:0.5 "ppe_param" ~output_dims:[ 4 ] () in
  p "host data and parameters start settled on device"
    (Tn.equal_kind (Tn.kind x_small.value) (Host_data { mutable_ = false })
    && Tn.equal_kind (Tn.kind w_param.value) Parameter
    && Ir.Schedule.settled_on_device Tn.Placements.empty x_small.value
    && Ir.Schedule.settled_on_device Tn.Placements.empty w_param.value);
  p "forcing a parameter virtual is refused at the request"
    (match
       Tn.Placements.apply_requests Tn.Placements.empty
         ~requests:[ (w_param.value, Require_virtual) ]
         ()
     with
    | Error (Tn.Placements.Incompatible_constraint _) -> true
    | _ -> false);
  let lit = NTDSL.number ~label:[ "ppe_lit" ] 3.0 in
  let lit_obs = NTDSL.number ~label:[ "ppe_lit_obs" ] 7.0 in
  let%op virt_mid = x_small + lit in
  let%op explicit_virt = x_small + lit_obs in
  let%op explicit_mat = w_param + virt_mid in
  let%op out = explicit_mat + explicit_virt in
  let comp =
    Ocannl.Train.forward out
    |> Ir.Assignments.with_requests
         [
           (lit_obs.Tensor.value, Observe);
           (explicit_virt.Tensor.value, Require_virtual);
           (explicit_mat.Tensor.value, Materialize);
         ]
  in
  let root = Ocannl.Train.init_params (Context.auto ()) Idx.Empty out in
  let lowering = Context.lower ~name:"ppe_frontend" root comp Idx.Empty in
  let opt = Context.lowered lowering in
  (* Include uncompiled literal-constant and undecided nodes alongside the compiled graph so the
     frontend corpus exercises [Effectively_constant] (unobserved and observable) and [None]
     alongside compiled [Virtual] and [On_device] states. *)
  let lit_const = NTDSL.number ~label:[ "ppe_lit_const" ] 5.0 in
  let lit_const_obs = NTDSL.number ~label:[ "ppe_lit_const_obs" ] 9.0 in
  let extra_undecided = mk ~dims:[| 4 |] "ppe_undecided" in
  let extra_undecided_obs = mk ~dims:[| 4 |] "ppe_undecided_obs" in
  let dom_pre =
    PPC.domain_of ~comp ~lowered:opt
      ~extra:
        [
          lit.Tensor.value;
          lit_obs.Tensor.value;
          lit_const.Tensor.value;
          lit_const_obs.Tensor.value;
          extra_undecided;
          extra_undecided_obs;
        ]
      ()
  in
  let plc_pre =
    (Ll_test.admit
       ~requests:[ (lit_const_obs.Tensor.value, Observe); (extra_undecided_obs, Observe) ]
       opt.LL.optimize_ctx)
      .placements
  in
  PPC.check_placements ~label:"frontend corpus (before sealing)" ~plc:plc_pre ~nodes:dom_pre ();
  PPC.check_state_present ~label:"frontend corpus (before sealing)" ~plc:plc_pre ~nodes:dom_pre
    ~state:`Virtual "Virtual";
  PPC.check_state_present ~label:"frontend corpus (before sealing)" ~plc:plc_pre ~nodes:dom_pre
    ~state:`On_device "On_device";
  PPC.check_state_present ~label:"frontend corpus (before sealing)" ~plc:plc_pre ~nodes:dom_pre
    ~state:`Effectively_constant "Effectively_constant";
  PPC.check_state_present ~label:"frontend corpus (before sealing)" ~plc:plc_pre ~nodes:dom_pre
    ~state:`None "None";
  let ctx_post, routine = Context.link (Context.compile_lowered root lowering) in
  let dom_post = PPC.domain_of ~comp ~lowered:opt ~segments:routine.Context.segments () in
  PPC.check_placements ~label:"frontend corpus (post-compile)" ~plc:(Context.placements ctx_post)
    ~nodes:dom_post ();

  (* Hand-built IR corpus producing cap-materialized [Never_virtual] nodes (both small <= stack
     threshold -> Local and large > stack threshold -> On_device, plus observable Never_virtual ->
     On_device) before sealing, then compiling to concrete Local / On_device / Virtual. *)
  let small_cap = mk ~dims:[| 4 |] "ppe_small_cap" in
  let small_cap_obs = mk ~dims:[| 4 |] "ppe_small_cap_obs" in
  let large_cap = mk ~dims:[| 4096 |] "ppe_large_cap" in
  let src_small = mk ~dims:[| 4 |] "ppe_src_s" in
  let src_large = mk ~dims:[| 4096 |] "ppe_src_l" in
  let out_cap = mk ~dims:[| 4 |] "ppe_out_cap" in
  let out_cap_l = mk ~dims:[| 4096 |] "ppe_out_cap_l" in
  let open Ll_test in
  let make_multi_read ~src ~mid ~out dim =
    let i = sym () and j = sym () in
    seq
      (loop_n i dim (set mid [| iter i |] (add (get src [| iter i |]) (c 1.))))
      (loop_n j dim (set out [| iter j |] (add (get mid [| iter j |]) (get mid [| fixed 0 |]))))
  in
  let llc_cap =
    seq
      (make_multi_read ~src:src_small ~mid:small_cap ~out:out_cap 4)
      (seq
         (make_multi_read ~src:src_small ~mid:small_cap_obs ~out:out_cap 4)
         (make_multi_read ~src:src_large ~mid:large_cap ~out:out_cap_l 4096))
  in
  let opt_cap =
    Utils.with_stated_config
      [ ("stack_threshold_in_bytes", "256") ]
      (fun () ->
        Ll_test.optimize
          ~requests:
            [
              (small_cap_obs, Observe);
              (src_small, Materialize);
              (src_large, Materialize);
              (out_cap, Materialize);
              (out_cap_l, Materialize);
            ]
          ~name:"ppe_caps" llc_cap)
  in
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "256") ]
    (fun () ->
      let dom_cap = PPC.domain_of ~lowered:opt_cap () in
      let plc_cap = opt_cap.LL.optimize_ctx.placements in
      PPC.check_placements ~label:"cap-materialized corpus (before sealing)" ~plc:plc_cap
        ~nodes:dom_cap ();
      PPC.check_state_present ~label:"cap-materialized corpus (before sealing)" ~plc:plc_cap
        ~nodes:dom_cap ~state:`Never_virtual "Never_virtual";
      p "cap corpus: small unobserved Never_virtual resolves Local"
        (Tn.equal_decision (Tn.Placements.seal_node plc_cap small_cap) Tn.Local);
      p "cap corpus: small observable Never_virtual resolves On_device"
        (Tn.equal_decision (Tn.Placements.seal_node plc_cap small_cap_obs) Tn.On_device);
      p "cap corpus: large unobserved Never_virtual resolves On_device"
        (Tn.equal_decision (Tn.Placements.seal_node plc_cap large_cap) Tn.On_device))

(* 2. Exhaustive synthetic resolver matrix covering every arm of [resolve_node] and
   [intent_of_node]. *)
let () =
  let cases = ref [] in
  let entries = ref Tn.Placements.empty in
  let add_node ~label ?dims ?(obs = false) ?intent ?table () =
    let minted role = Some (Tn.Minted { role; by = prov_a }) in
    let kind, request =
      match intent with
      | None -> (None, None)
      | Some Tn.Effectively_constant -> (minted Minted_packed_constant, None)
      | Some Tn.Never_virtual -> (minted Minted_scratch, None)
      | Some Tn.Local -> (minted Minted_local, None)
      | Some Tn.On_device -> (None, Some Tn.Materialize)
      | Some Tn.Virtual -> (None, Some Tn.Require_virtual)
    in
    let tn = mk ?dims ?kind label in
    let requests =
      List.map (Option.to_list request) ~f:(fun r -> (tn, r))
      @ if obs then [ (tn, Tn.Observe) ] else []
    in
    (entries :=
       match Tn.Placements.apply_requests !entries ~requests () with
       | Ok plc -> plc
       | Error r -> failwith (Sexp.to_string (Tn.Placements.sexp_of_refusal r)));
    Option.iter table ~f:(fun m -> entries := Tn.Placements.update !entries tn m prov_b);
    cases := tn :: !cases;
    tn
  in
  (* Every intent arm x observable. *)
  let _n_none_u = add_node ~label:"m_none_u" ~dims:[| 4 |] ~obs:false () in
  let _n_none_o = add_node ~label:"m_none_o" ~dims:[| 4 |] ~obs:true () in
  let n_const_u =
    add_node ~label:"m_const_u" ~dims:[| 4 |] ~obs:false ~intent:Tn.Effectively_constant ()
  in
  let n_const_o =
    add_node ~label:"m_const_o" ~dims:[| 4 |] ~obs:true ~intent:Tn.Effectively_constant ()
  in
  let n_const_nv =
    add_node ~label:"m_const_nv" ~dims:[| 4 |] ~obs:false ~intent:Tn.Effectively_constant
      ~table:Tn.Never_virtual ()
  in
  let n_const_dev =
    add_node ~label:"m_const_dev" ~dims:[| 4 |] ~obs:false ~intent:Tn.Effectively_constant
      ~table:Tn.On_device ()
  in
  let _n_nv_small_u =
    add_node ~label:"m_nv_s_u" ~dims:[| 4 |] ~obs:false ~intent:Tn.Never_virtual ()
  in
  let _n_nv_small_o =
    add_node ~label:"m_nv_s_o" ~dims:[| 4 |] ~obs:true ~intent:Tn.Never_virtual ()
  in
  let _n_nv_large_u =
    add_node ~label:"m_nv_l_u" ~dims:[| 4096 |] ~obs:false ~intent:Tn.Never_virtual ()
  in
  let _n_tbl_nv_s_u =
    add_node ~label:"m_tnv_s_u" ~dims:[| 4 |] ~obs:false ~table:Tn.Never_virtual ()
  in
  let _n_tbl_nv_s_o =
    add_node ~label:"m_tnv_s_o" ~dims:[| 4 |] ~obs:true ~table:Tn.Never_virtual ()
  in
  let _n_tbl_nv_l_u =
    add_node ~label:"m_tnv_l_u" ~dims:[| 4096 |] ~obs:false ~table:Tn.Never_virtual ()
  in
  (* Table Never_virtual recorded before declared intent is later strengthened to On_device: legacy
     Placements.get gives an entry precedence over tn.memory_mode_intent, so the resolver must still
     resolve through the table Never_virtual arm (Local at threshold=256) with refined table
     provenance. *)
  let n_tbl_nv_then_dev =
    add_node ~label:"m_tnv_then_dev" ~dims:[| 4 |] ~obs:false ~table:Tn.Never_virtual ()
  in
  Tn.update_memory_mode n_tbl_nv_then_dev Tn.On_device prov_a;
  let _n_virt_u = add_node ~label:"m_virt_u" ~dims:[| 4 |] ~obs:false ~intent:Tn.Virtual () in
  let _n_virt_o = add_node ~label:"m_virt_o" ~dims:[| 4 |] ~obs:true ~intent:Tn.Virtual () in
  let _n_loc_u = add_node ~label:"m_loc_u" ~dims:[| 4 |] ~obs:false ~intent:Tn.Local () in
  let _n_dev_u = add_node ~label:"m_dev_u" ~dims:[| 4 |] ~obs:false ~intent:Tn.On_device () in
  let _n_tbl_virt_o = add_node ~label:"m_tvirt_o" ~dims:[| 4 |] ~obs:true ~table:Tn.Virtual () in
  let _n_tbl_loc_u = add_node ~label:"m_tloc_u" ~dims:[| 4 |] ~obs:false ~table:Tn.Local () in
  let _n_tbl_dev_u = add_node ~label:"m_tdev_u" ~dims:[| 4 |] ~obs:false ~table:Tn.On_device () in
  let nodes = Set.of_list (module Tn) !cases and plc = !entries in
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "256") ]
    (fun () ->
      PPC.check_placements ~label:"synthetic matrix (threshold=256)" ~plc ~nodes ();
      p "matrix: Effectively_constant stays Virtual even when observable"
        (Tn.equal_decision (Tn.Placements.seal_node plc n_const_u) Tn.Virtual
        && Tn.equal_decision (Tn.Placements.seal_node plc n_const_o) Tn.Virtual);
      p "matrix: Effectively_constant + Never_virtual (and table On_device) resolves On_device"
        (Tn.equal_decision (Tn.Placements.seal_node plc n_const_nv) Tn.On_device
        && Tn.equal_decision (Tn.Placements.seal_node plc n_const_dev) Tn.On_device);
      p
        "matrix: legacy table Never_virtual keeps precedence over later On_device intent (resolves \
         Local)"
        (Tn.equal_decision (Tn.Placements.seal_node plc n_tbl_nv_then_dev) Tn.Local));
  (* Disabled stack threshold (= 0): large Never_virtual resolves Local. *)
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "0") ]
    (fun () -> PPC.check_placements ~label:"synthetic matrix (threshold=0)" ~plc ~nodes ());

  (* Direct Proposed_never_virtual on Effectively_constant inside open_ resolves On_device even when
     small and unobserved (matching §2.1 and transition_memory_mode). *)
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "256") ]
    (fun () ->
      let c_small =
        mk
          ~kind:(Minted { role = Minted_packed_constant; by = prov_a })
          ~dims:[| 4 |] "m_direct_const_nv"
      in
      let o =
        match
          Tn.Placements.propose_never_virtual
            (Tn.Placements.start Tn.Placements.empty_sealed)
            c_small prov_b
        with
        | Ok o -> o
        | Error _ -> failwith "unexpected refusal"
      in
      let s =
        Tn.Placements.seal o
          ~nodes:(Set.singleton (module Tn) c_small)
          ~writers:(Set.singleton (module Tn) c_small)
          ~provenance:prov_a
      in
      p
        "direct open_: Proposed_never_virtual on small Effectively_constant resolves On_device \
         with Refined provenance"
        (Tn.equal_decision (Tn.Placements.seal_node o c_small) Tn.On_device
        &&
        match Tn.Placements.decided s c_small with
        | Some (Tn.On_device, prov) -> Tn.equal_provenance prov (Tn.Refined (prov_b, prov_a))
        | _ -> false);
      let verify plc tn expected holders =
        let base = Ll_test.optimize ~dump:false ~name:"policy_projection" LL.Noop in
        let record = LL.default_traced_array tn in
        let schedule =
          LL.Scheduled.build_exn { base.optimize_ctx with placements = plc } holders
            ~f:(fun optimize_ctx _ holds ->
              let traced_store =
                if holds then Map.singleton (module Tn) tn record else Map.empty (module Tn)
              in
              { base with optimize_ctx; traced_store })
        in
        let _, sealed, _ = LL.Scheduled.seal ~lowered:base schedule in
        match LL.Scheduled.segments sealed with
        | [ a; b ] ->
            List.for_all [ a; b ] ~f:(fun seg ->
                Tn.equal_decision
                  (Tn.Placements.decided_exn seg.LL.optimize_ctx.LL.placements tn)
                  expected)
        | _ -> false
      in
      let orders = [ [ true; false ]; [ false; true ]; [ true; true ] ] in
      p_all "direct open_: both kernels resolve the proposal On_device whichever holds the node"
        orders ~f:(verify o c_small Tn.On_device);
      (* A constraint recorded before the declaration was strengthened keeps its precedence over it;
         one proposed after yields to it. The origin decides storage, so it cannot follow the order
         of the segments. *)
      let split = mk ~dims:[| 4 |] "m_nv_origins" in
      let recorded = Tn.Placements.update Tn.Placements.empty split Tn.Never_virtual prov_a in
      Tn.update_memory_mode split Tn.On_device prov_a;
      let proposed =
        match Tn.Placements.propose_never_virtual Tn.Placements.empty split prov_b with
        | Ok o -> o
        | Error _ -> failwith "unexpected refusal"
      in
      p "premise: a recorded Never_virtual and a proposed one place the same node differently"
        (Tn.equal_decision (Tn.Placements.seal_node recorded split) Tn.Local
        && Tn.equal_decision (Tn.Placements.seal_node proposed split) Tn.On_device);
      p_all "each routine preserves its own constraint origin in both kernel orders" orders
        ~f:(fun holders ->
          verify recorded split Tn.Local holders && verify proposed split Tn.On_device holders));

  (* [Effectively_constant] is declared intent only, never a placement entry. *)
  let bad_tn = mk ~dims:[| 4 |] "m_bad_const_tbl" in
  p "update rejects an Effectively_constant entry"
    (match Tn.Placements.update Tn.Placements.empty bad_tn Tn.Effectively_constant prov_a with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"Effectively_constant")
