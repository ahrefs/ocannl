(* Context-scoped memory modes (docs/design/context-scoped-memory-modes.md): sibling compiles from
   the SAME context must be hermetic, each resolving placements in its own lineage. The same shared
   node [x] is compiled by two sibling routines: lineage A consumes it once (virtualizable), lineage
   B consumes it at two visits of the same cell (over the visit cap, so B must keep it non-virtual).
   Under the retired global [Tnode.memory_mode_intent] settlement this divergence was impossible:
   whichever sibling compiled first pinned the mode for the other. Both siblings also execute,
   pinning that the divergent placements produce correct values, and the tnode's declared intent
   stays untouched throughout. *)

open Base
module Idx = Ir.Indexing
module Asgns = Ir.Assignments
module Tn = Ir.Tnode
module Ops = Ir.Ops
open Verdict.Claims

let single = Ops.single
let next_id = ref 5000

let mk ~dims label =
  Int.incr next_id;
  Tn.create (Tn.Specified single) ~id:!next_id ~label:(Tn.Label.of_string label)
    ~unpadded_dims:(lazy dims)
    ~padding:(lazy None)
    ()

let dbg : Idx.projections_debug = { spec = ""; derived_for = Sexp.Atom ""; trace = [] }

(* Projection lhs[i] = f(rhs1[i], rhs2[i or 0]) over one axis of dim [n]. With [rhs2_fixed0] the
   second operand is read at the fixed cell 0: reading a cell different from the assigned cell is
   what the visit counter counts (under [inline_complex_computations]), so cell 0 of rhs2
   accumulates one visit per loop iteration and trips the [virtualize_max_visits = 1] cap. *)
let elementwise i ~n ~num_rhs ~rhs2_fixed0 : Idx.projections =
  {
    components = [| [ (n, i) ] |];
    lhs_dims = [| n |];
    rhs_dims = Array.init num_rhs ~f:(fun _ -> [| n |]);
    project_lhs = [| Idx.Iterator i |];
    project_rhs =
      Array.init num_rhs ~f:(fun k ->
          if rhs2_fixed0 && k = 1 then [| Idx.Fixed_idx 0 |] else [| Idx.Iterator i |]);
    extent_syms = [];
    debug_info = dbg;
  }

(* lhs[i] = rhs1[i] + rhs2[i], overwriting (accumulated from the Add neutral). *)
let add_asgn ~lhs ~rhs1 ~rhs2 proj =
  Asgns.Leaf
    (Asgns.Accum_op
       {
         initialize_neutral = true;
         accum = Ops.Add;
         lhs;
         rhs = Asgns.Binop { op = Ops.Add; rhs1 = Asgns.Node rhs1; rhs2 = Asgns.Node rhs2 };
         projections = lazy proj;
         projections_debug = "elementwise_add";
       })

let n = 4

(* One comp: x[i] = src[i] + src[i]; out[i] = x[i] + x[i or 0]. With [repeat_cell0] the consumer
   re-reads x's cell 0 at every iteration (over the visit cap: lineage keeps x non-virtual);
   otherwise each cell of x is read only at its own assignment position (virtualizable). *)
let make_comp ~name ~src ~x ~out ~repeat_cell0 =
  let i1 = Idx.get_symbol () and i2 = Idx.get_symbol () in
  let produce =
    add_asgn ~lhs:x ~rhs1:src ~rhs2:src (elementwise i1 ~n ~num_rhs:2 ~rhs2_fixed0:false)
  in
  let consume =
    add_asgn ~lhs:out ~rhs1:x ~rhs2:x (elementwise i2 ~n ~num_rhs:2 ~rhs2_fixed0:repeat_cell0)
  in
  let asgns = Asgns.Block_comment (name, Asgns.Seq (produce, consume)) in
  let embedded_nodes = Set.of_list (module Tn) [ x; out ] in
  Asgns.comp ~embedded:embedded_nodes asgns

let () =
  let src = mk ~dims:[| n |] "src" in
  let x = mk ~dims:[| n |] "x_shared" in
  let out1 = mk ~dims:[| n |] "out1" in
  let out2 = mk ~dims:[| n |] "out2" in
  Tn.update_memory_mode out1 Tn.On_device (Site "99:test-setup");
  Tn.update_memory_mode out2 Tn.On_device (Site "99:test-setup");
  (* Lineage A: x consumed at one visit per cell -> virtualizable. *)
  let comp_a = make_comp ~name:"sibling_a" ~src ~x ~out:out1 ~repeat_cell0:false in
  (* Lineage B: x's cell 0 re-read at every iteration -> over the visit cap, kept non-virtual. *)
  let comp_b = make_comp ~name:"sibling_b" ~src ~x ~out:out2 ~repeat_cell0:true in
  let ctx0 = Context.auto () in
  let ctx0 = Context.set_values ctx0 src [| 1.; 2.; 3.; 4. |] in
  (* Lower before compiling so we can check differential placement-policy equivalence against the
     unsealed lowering as well as the post-compile shipped segments. *)
  let low_a = Context.lower ~name:"sibling_a" ctx0 comp_a Idx.Empty in
  let low_b = Context.lower ~name:"sibling_b" ctx0 comp_b Idx.Empty in
  let opt_a = Context.lowered low_a and opt_b = Context.lowered low_b in
  let dom_a = Placement_policy_check.domain_of ~comp:comp_a ~lowered:opt_a () in
  let dom_b = Placement_policy_check.domain_of ~comp:comp_b ~lowered:opt_b () in
  Placement_policy_check.check_placements ~label:"sibling_a (before sealing)"
    ~plc:opt_a.Ir.Low_level.optimize_ctx.placements ~nodes:dom_a ();
  Placement_policy_check.check_placements ~label:"sibling_b (before sealing)"
    ~plc:opt_b.Ir.Low_level.optimize_ctx.placements ~nodes:dom_b ();
  Placement_policy_check.check_state_present ~label:"sibling_a (before sealing)"
    ~plc:opt_a.Ir.Low_level.optimize_ctx.placements ~nodes:dom_a ~state:`Virtual "Virtual";
  Placement_policy_check.check_state_present ~label:"sibling_b (before sealing)"
    ~plc:opt_b.Ir.Low_level.optimize_ctx.placements ~nodes:dom_b ~state:`Never_virtual
    "Never_virtual";
  (* Warm the independent display-name cache. Only sibling B emits a name for x. *)
  let shared = [ src; x ] in
  let names = Tn.Ident_minter.create (`Heuristic_ocannl `Under_grad) in
  List.iter shared ~f:(Tn.Ident_minter.visit names);
  let register = Tn.Ident_minter.finish ~register:true names in
  List.iter shared ~f:(fun tn -> ignore (register tn : string));
  (* The siblings classify x differently. Repeating one decision would miss a deduplicated
     diagnostic accumulated on the shared node. Compare each to the pre-compile state so a write
     made only by the first sibling is visible too. *)
  let shared_dump () = List.map shared ~f:Tn.sexp_of_t in
  let before = shared_dump () in
  let ctx_a, routine_a = Context.link (Context.compile_lowered ctx0 low_a) in
  let after_a = shared_dump () in
  let ctx_b, routine_b = Context.link (Context.compile_lowered ctx0 low_b) in
  p "divergent sibling compiles leave the shared node dumps identical"
    (List.equal Sexp.equal before after_a && List.equal Sexp.equal before (shared_dump ()));
  let dom_a_post =
    Placement_policy_check.domain_of ~comp:comp_a ~lowered:opt_a
      ~segments:routine_a.Context.segments ()
  in
  let dom_b_post =
    Placement_policy_check.domain_of ~comp:comp_b ~lowered:opt_b
      ~segments:routine_b.Context.segments ()
  in
  Placement_policy_check.check_placements ~label:"sibling_a (post-compile)"
    ~plc:(Context.placements ctx_a) ~nodes:dom_a_post ();
  Placement_policy_check.check_placements ~label:"sibling_b (post-compile)"
    ~plc:(Context.placements ctx_b) ~nodes:dom_b_post ();
  let ctx_a = Context.run ctx_a routine_a in
  let ctx_b = Context.run ctx_b routine_b in
  p "lineage A virtualized x" (Tn.Placements.known_virtual (Context.placements ctx_a) x);
  p "lineage B kept x non-virtual" (Tn.Placements.known_non_virtual (Context.placements ctx_b) x);
  p "x declared intent untouched" (Option.is_none x.Tn.memory_mode_intent);
  let show name values =
    Stdio.printf "%s:" name;
    Array.iter values ~f:(fun v -> Stdio.printf " %.1f" v);
    Stdio.printf "\n"
  in
  show "out1 (= 4*src)" (Context.get_values ctx_a out1);
  show "out2 (= 2*src + 2*src[0])" (Context.get_values ctx_b out2);

  (* ahrefs/ocannl#1000 Slice 3 (Y1a): sibling isolation, revisability, inherited finality, and
     refusal/fixed-intent constraints on [Tnode.Placements.open_] / [sealed]. *)
  let prov_a = Tn.Site "99:test-setup" and prov_b = Tn.Site "991:test-setup" in
  let p_inh_virt = mk ~dims:[| n |] "y1_inh_virt" in
  let p_inh_loc = mk ~dims:[| n |] "y1_inh_loc" in
  let p_inh_dev = mk ~dims:[| n |] "y1_inh_dev" in
  let p_div = mk ~dims:[| n |] "y1_div" in
  let p_rev = mk ~dims:[| n |] "y1_rev" in
  let p_nv = mk ~dims:[| n |] "y1_nv" in
  let p_extra = mk ~dims:[| n |] "y1_extra" in
  let p_outside = mk ~dims:[| n |] "y1_outside" in
  let ok_exn = function Ok v -> v | Error _ -> failwith "unexpected Placements refusal" in
  let is_already_sealed = function Error (Tn.Placements.Already_sealed _) -> true | _ -> false in
  let is_incompat = function
    | Error (Tn.Placements.Incompatible_constraint _) -> true
    | _ -> false
  in
  let o0 = Tn.Placements.start Tn.Placements.empty_sealed in
  let o0 = ok_exn (Tn.Placements.propose o0 p_inh_virt Tn.Virtual prov_a) in
  let o0 = ok_exn (Tn.Placements.propose o0 p_inh_loc Tn.Local prov_a) in
  let o0 = ok_exn (Tn.Placements.propose o0 p_inh_dev Tn.On_device prov_a) in
  let o0 = ok_exn (Tn.Placements.propose o0 p_outside Tn.On_device prov_a) in
  let s_parent =
    Tn.Placements.seal o0
      ~nodes:(Set.of_list (module Tn) [ p_inh_virt; p_inh_loc; p_inh_dev ])
      ~provenance:prov_a
  in
  p "Y1a: seal preserves proposed nodes even when absent from nodes set"
    (Option.equal Tn.equal_decision
       (Option.map (Tn.Placements.decided s_parent p_outside) ~f:fst)
       (Some Tn.On_device));
  (* Two sibling open_ values started from one sealed parent with divergent proposals. *)
  let sib_a = Tn.Placements.start s_parent in
  let sib_b = Tn.Placements.start s_parent in
  let sib_a1 = ok_exn (Tn.Placements.propose sib_a p_div Tn.Virtual prov_a) in
  let sib_b1 = ok_exn (Tn.Placements.propose sib_b p_div Tn.On_device prov_b) in
  let sib_a2 = ok_exn (Tn.Placements.propose sib_a1 p_rev Tn.Local prov_a) in
  let sib_a3 = ok_exn (Tn.Placements.propose sib_a2 p_rev Tn.On_device prov_b) in
  let sib_b2 = ok_exn (Tn.Placements.propose_never_virtual sib_b1 p_nv prov_b) in
  p "Y1a: sibling open_ proposals are isolated from each other and from parent"
    (Option.equal Tn.equal_decision (Tn.Placements.peek sib_a1 p_div) (Some Tn.Virtual)
    && Option.equal Tn.equal_decision (Tn.Placements.peek sib_b1 p_div) (Some Tn.On_device)
    && Option.is_none (Tn.Placements.peek sib_a p_div)
    && Option.is_none (Tn.Placements.peek sib_a3 p_nv)
    && Option.is_none (Tn.Placements.peek sib_b2 p_rev));
  p
    "Y1a: current-compile concrete proposal is revisable (Local -> On_device) leaving prior open_ \
     intact"
    (Option.equal Tn.equal_decision (Tn.Placements.peek sib_a2 p_rev) (Some Tn.Local)
    && Option.equal Tn.equal_decision (Tn.Placements.peek sib_a3 p_rev) (Some Tn.On_device));
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "256") ]
    (fun () ->
      p "Y1a: Never_virtual lives inside open_ only (peek is None, seal_node resolves)"
        (Option.is_none (Tn.Placements.peek sib_b2 p_nv)
        && Tn.equal_decision (Tn.Placements.seal_node sib_b2 p_nv) Tn.Local));
  (* Idempotency preserves original provenance and never demotes concrete non-virtual. *)
  let sib_idem = ok_exn (Tn.Placements.propose sib_a3 p_rev Tn.On_device prov_a) in
  let sib_idem_nv = ok_exn (Tn.Placements.propose_never_virtual sib_idem p_rev prov_a) in
  let s_idem =
    Tn.Placements.seal sib_idem_nv ~nodes:(Set.singleton (module Tn) p_rev) ~provenance:prov_a
  in
  p "Y1a: identical propose and propose_never_virtual over non-virtual are idempotent"
    (match Tn.Placements.decided s_idem p_rev with
    | Some (Tn.On_device, p_got) -> Tn.equal_provenance p_got prov_b
    | _ -> false);
  p "Y1a: seal preserves inherited entries outside child nodes set"
    (Tn.equal_decision (Tn.Placements.decided_exn s_idem p_inh_virt) Tn.Virtual
    && Tn.equal_decision (Tn.Placements.decided_exn s_idem p_outside) Tn.On_device);
  (* Inherited finality: incompatible proposals return Already_sealed and leave open_ usable. *)
  p "Y1a: incompatible propose against inherited Virtual/Local/On_device returns Already_sealed"
    (is_already_sealed (Tn.Placements.propose sib_a3 p_inh_virt Tn.On_device prov_b)
    && is_already_sealed (Tn.Placements.propose_never_virtual sib_a3 p_inh_virt prov_b)
    && is_already_sealed (Tn.Placements.propose sib_a3 p_inh_loc Tn.On_device prov_b)
    && is_already_sealed (Tn.Placements.propose sib_a3 p_inh_dev Tn.Local prov_b));
  p "Y1a: compatible propose and propose_never_virtual against inherited decisions succeed"
    (Result.is_ok (Tn.Placements.propose sib_a3 p_inh_virt Tn.Virtual prov_b)
    && Result.is_ok (Tn.Placements.propose_never_virtual sib_a3 p_inh_loc prov_b)
    && Result.is_ok (Tn.Placements.propose_never_virtual sib_a3 p_inh_dev prov_b));
  let sib_after_fail = ok_exn (Tn.Placements.propose sib_a3 p_extra Tn.Local prov_b) in
  p "Y1a: failed propose leaves its open_ argument usable for follow-on proposals and seal"
    (Option.equal Tn.equal_decision (Tn.Placements.peek sib_after_fail p_extra) (Some Tn.Local)
    && Tn.equal_decision (Tn.Placements.seal_node sib_after_fail p_div) Tn.Virtual);
  (* Refusal constraints and fixed-intent compatibility. *)
  let p_fix_dev = mk ~dims:[| n |] "y1_fix_dev" in
  let p_fix_virt = mk ~dims:[| n |] "y1_fix_virt" in
  let p_fix_nv = mk ~dims:[| n |] "y1_fix_nv" in
  Tn.update_memory_mode p_fix_dev Tn.On_device prov_a;
  Tn.update_memory_mode p_fix_virt Tn.Virtual prov_a;
  Tn.update_memory_mode p_fix_nv Tn.Never_virtual prov_a;
  p
    "Y1a: Never_virtual -> Virtual, Current_virtual -> Never_virtual, and fixed-intent violations \
     return Incompatible_constraint"
    (is_incompat (Tn.Placements.propose sib_b2 p_nv Tn.Virtual prov_a)
    && is_incompat (Tn.Placements.propose_never_virtual sib_a1 p_div prov_b)
    && is_incompat (Tn.Placements.propose sib_a p_fix_dev Tn.Virtual prov_b)
    && is_incompat (Tn.Placements.propose sib_a p_fix_dev Tn.Local prov_b)
    && is_incompat (Tn.Placements.propose sib_a p_fix_virt Tn.On_device prov_b)
    && is_incompat (Tn.Placements.propose_never_virtual sib_a p_fix_virt prov_b)
    && is_incompat (Tn.Placements.propose sib_a p_fix_nv Tn.Virtual prov_b));
  let is_incompat_nv = function
    | Error (Tn.Placements.Incompatible_constraint { prior = `Never_virtual; _ }) -> true
    | _ -> false
  in
  let is_obs_local = function
    | Error (Tn.Placements.Observable_cannot_be_local _) -> true
    | _ -> false
  in
  let p_nv_order1 = mk ~dims:[| n |] "y1_nv_ord1" in
  let p_nv_order2 = mk ~dims:[| n |] "y1_nv_ord2" in
  let p_obs_loc = mk ~dims:[| n |] "y1_obs_loc" in
  Tn.set_observable p_obs_loc;
  let o_ord1 =
    ok_exn
      (Tn.Placements.propose
         (ok_exn (Tn.Placements.propose_never_virtual sib_a p_nv_order1 prov_a))
         p_nv_order1 Tn.Local prov_b)
  in
  let o_ord2 =
    ok_exn
      (Tn.Placements.propose_never_virtual
         (ok_exn (Tn.Placements.propose sib_a p_nv_order2 Tn.Local prov_a))
         p_nv_order2 prov_b)
  in
  p
    "Y1a: Never_virtual constraint persists across concrete revisions in both orderings \
     (propose_never_virtual -> Local -> Virtual and Local -> propose_never_virtual -> Virtual)"
    (is_incompat_nv (Tn.Placements.propose o_ord1 p_nv_order1 Tn.Virtual prov_b)
    && is_incompat_nv (Tn.Placements.propose o_ord2 p_nv_order2 Tn.Virtual prov_b));
  p "Y1a: proposing Local for an observable node returns Observable_cannot_be_local"
    (is_obs_local (Tn.Placements.propose sib_a p_obs_loc Tn.Local prov_a));
  (* Idempotence of imported proposals/constraints after legacy intent strengthening
     (tnode.mli:568): repeating the already-recorded proposal/constraint succeeds and preserves
     original provenance. *)
  let p_imp_virt = mk ~dims:[| n |] "y1_imp_virt" in
  let p_imp_nv = mk ~dims:[| n |] "y1_imp_nv" in
  let o_imp = Tn.Placements.update Tn.Placements.empty p_imp_virt Tn.Virtual prov_a in
  let o_imp = Tn.Placements.update o_imp p_imp_nv Tn.Never_virtual prov_a in
  Tn.update_memory_mode p_imp_virt Tn.On_device prov_b;
  Tn.update_memory_mode p_imp_nv Tn.Virtual prov_b;
  let o_imp_v = ok_exn (Tn.Placements.propose o_imp p_imp_virt Tn.Virtual prov_b) in
  let o_imp_vnv = ok_exn (Tn.Placements.propose_never_virtual o_imp_v p_imp_nv prov_b) in
  Utils.with_stated_config
    [ ("stack_threshold_in_bytes", "256") ]
    (fun () ->
      let s_imp =
        Tn.Placements.seal o_imp_vnv
          ~nodes:(Set.of_list (module Tn) [ p_imp_virt; p_imp_nv ])
          ~provenance:prov_b
      in
      p
        "Y1a: repeating imported Virtual or Never_virtual after intent strengthening is idempotent \
         and preserves original provenance"
        ((match Tn.Placements.decided s_imp p_imp_virt with
           | Some (Tn.Virtual, got) -> Tn.equal_provenance got prov_a
           | _ -> false)
        &&
        match Tn.Placements.decided s_imp p_imp_nv with
        | Some (Tn.Local, got) -> Tn.equal_provenance got (Tn.Refined (prov_a, prov_b))
        | _ -> false));
  p "Y1a: decided_exn raises Invalid_argument on absent node"
    (match Tn.Placements.decided_exn s_parent p_extra with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"y1_extra");

  (* ahrefs/ocannl#1000 Slice 4 (Y1b): what a pass, a link, a pricing world and a segment join do to
     a placement value. *)
  let y1b label = mk ~dims:[| n |] ("y1b_" ^ label) in
  let decided_as plc tn d = Option.equal Tn.equal_decision (Tn.Placements.peek plc tn) (Some d) in
  let b_loc = y1b "loc" and b_nv = y1b "nv" and b_other = y1b "other" in
  let u0 = Tn.Placements.update Tn.Placements.empty b_loc Tn.Local prov_a in
  let u1 = Tn.Placements.update u0 b_nv Tn.Never_virtual prov_a in
  let u2 = Tn.Placements.update u1 b_other Tn.On_device prov_a in
  p "Y1b: update returns the updated value and leaves its argument as it was"
    (decided_as u2 b_other Tn.On_device
    && Option.is_none (Tn.Placements.get u1 b_other)
    && Option.is_none (Tn.Placements.get u0 b_nv)
    && Set.is_empty (Tn.Placements.nodes Tn.Placements.empty));
  let linked = Tn.Placements.commit u2 in
  p "Y1b: a committed Local is refused a promotion naming who placed it, a proposed one is not"
    ((match Tn.Placements.propose linked b_loc Tn.On_device prov_b with
       | Error (Tn.Placements.Already_sealed { inherited = Local; inherited_by; _ }) ->
           Tn.equal_provenance inherited_by prov_a
       | _ -> false)
    && decided_as (ok_exn (Tn.Placements.propose u2 b_loc Tn.On_device prov_b)) b_loc Tn.On_device
    && decided_as u2 b_loc Tn.Local);
  p "Y1b: commit leaves an unresolved Never_virtual open for a later compile to place"
    (Tn.Placements.known_non_virtual linked b_nv
    && Option.is_none (Tn.Placements.peek linked b_nv)
    && Result.is_ok (Tn.Placements.propose linked b_nv Tn.On_device prov_b));
  let module LL = Ir.Low_level in
  let schedule plc steps =
    LL.Scheduled.build_exn { opt_a.optimize_ctx with placements = plc } steps
      ~f:(fun ctx known (nodes, step) ->
        let traced_store =
          List.fold nodes
            ~init:(Map.empty (module Tn))
            ~f:(fun acc key ->
              Map.add_exn acc ~key
                ~data:
                  (Option.value_or_thunk (Map.find known key) ~default:(fun () ->
                       LL.default_traced_array key)))
        in
        {
          opt_a with
          llc = LL.Noop;
          traced_store;
          optimize_ctx = { ctx with placements = step ctx.placements };
        })
  in
  let views s = List.map (LL.Scheduled.segments s) ~f:(fun o -> o.LL.optimize_ctx.LL.placements) in
  let world = Tn.Placements.withdraw u2 b_loc in
  let refuses_world f = match f () with () -> false | exception Invalid_argument _ -> true in
  p "Y1b: a world with a decision withdrawn cannot become a routine's placement"
    (Option.is_none (Tn.Placements.get world b_loc)
    && decided_as u2 b_loc Tn.Local
    && refuses_world (fun () -> ignore (Tn.Placements.commit world : Tn.Placements.open_))
    && refuses_world (fun () ->
        let _, _, _ = LL.Scheduled.seal ~lowered:opt_a (schedule world [ ([ b_loc ], Fn.id) ]) in
        ())
    && refuses_world (fun () ->
        ignore (Tn.Placements.seal world ~nodes:dom_a ~provenance:prov_a : Tn.Placements.sealed)));
  let store = Set.of_list (module Tn) in
  let tile = y1b "tile" in
  let promote plc =
    Tn.Placements.update
      (ok_exn (Tn.Placements.propose plc b_loc Tn.On_device prov_b))
      tile Tn.Local prov_b
  in
  let decide plc = ok_exn (Tn.Placements.propose plc b_nv Tn.Local prov_b) in
  let steps = [ ([ b_loc; tile ], promote); ([ b_loc; b_nv ], decide); ([], Fn.id) ] in
  p_all "Y1b: both holders and the nonholder see one promotion, tile and decision in either order"
    [ steps; List.rev steps ]
    ~f:(fun order ->
      match views (schedule u2 order) with
      | [ first; second; third ] ->
          phys_equal first second && phys_equal second third && decided_as first tile Tn.Local
          && decided_as first b_loc Tn.On_device
          && decided_as first b_nv Tn.Local
          && decided_as first b_other Tn.On_device
      | _ -> false);
  let both = y1b "both" in
  let constrained = ok_exn (Tn.Placements.propose_never_virtual u2 both prov_a) in
  let inlined = ok_exn (Tn.Placements.propose u2 both Tn.Virtual prov_b) in
  p "Y1b: inlining and requiring storage conflict in either order"
    (is_incompat_nv (Tn.Placements.propose constrained both Tn.Virtual prov_b)
    && is_incompat (Tn.Placements.propose_never_virtual inlined both prov_a));
  let place plc = ok_exn (Tn.Placements.propose plc both Tn.Local prov_b) in
  p_all "Y1b: every view retains the routine's Never_virtual constraint beside a decision"
    (views (schedule constrained [ ([ both ], place); ([ both ], Fn.id) ]))
    ~f:(fun plc ->
      decided_as plc both Tn.Local
      && is_incompat_nv (Tn.Placements.propose plc both Tn.Virtual prov_b)
      && Result.is_ok (Tn.Placements.propose plc both Tn.On_device prov_b));
  (* Sealing records what a node only declares, so that the lineage started from it holds it as
     final. *)
  let declared d label =
    let tn = y1b label in
    Tn.update_memory_mode tn d prov_a;
    tn
  in
  let d_loc = declared Tn.Local "declared_loc"
  and d_dev = declared Tn.On_device "declared_dev"
  and d_nv_loc = declared Tn.Local "declared_nv_loc" in
  let unsettled = ok_exn (Tn.Placements.propose_never_virtual u2 d_nv_loc prov_b) in
  let sealed =
    Tn.Placements.seal unsettled
      ~nodes:(store [ d_loc; d_dev; d_nv_loc; b_loc; b_nv ])
      ~provenance:prov_b
  in
  p_all "Y1c: seal records a declared placement with the provenance of the declaration"
    [ (d_loc, (Tn.Local : Tn.decision)); (d_dev, On_device); (d_nv_loc, Local) ]
    ~f:(fun (tn, d) ->
      Option.is_none (Tn.Placements.peek unsettled tn)
      &&
      match Tn.Placements.decided sealed tn with
      | Some (got, prov) -> Tn.equal_decision got d && Tn.equal_provenance prov prov_a
      | None -> false);
  p_all "Y1c: a declared Local is promotable until it is sealed" [ d_loc; d_nv_loc ] ~f:(fun tn ->
      Result.is_ok (Tn.Placements.propose unsettled tn Tn.On_device prov_b)
      &&
      match Tn.Placements.propose (Tn.Placements.start sealed) tn Tn.On_device prov_b with
      | Error (Tn.Placements.Already_sealed { inherited = Local; inherited_by; _ }) ->
          Tn.equal_provenance inherited_by prov_a
      | _ -> false);
  (* A routine that does not hold a constrained node must not fix its storage. *)
  let sealed_elsewhere = Tn.Placements.seal u2 ~nodes:(store [ b_loc ]) ~provenance:prov_b in
  let next = Tn.Placements.start sealed_elsewhere in
  p "Y1c: seal leaves a constraint on a node outside the routine undecided, and start reinstates it"
    (Option.is_none (Tn.Placements.decided sealed_elsewhere b_nv)
    && Tn.Placements.known_non_virtual next b_nv
    && Result.is_error (Tn.Placements.propose next b_nv Tn.Virtual prov_b)
    && Result.is_ok (Tn.Placements.propose next b_nv Tn.On_device prov_b)
    && Option.is_some (Tn.Placements.decided sealed b_nv));
  (* A view's bytes are its parent's: the answer is about the node, whatever was decided for it, and
     holds of one no routine has decided. *)
  let owner = y1b "owner" and view = y1b "view" and stray = y1b "stray" in
  let batch_idx, _ = Idx.get_static_symbol ~static_range:2 Idx.Empty in
  let devices =
    List.fold [ owner; view ] ~init:Tn.Placements.empty ~f:(fun plc tn ->
        Tn.Placements.update plc tn Tn.On_device prov_a)
  in
  let alias plc tn =
    Tn.Placements.propose_alias plc tn ~parent:owner ~batch_idx ~provenance:prov_b |> ok_exn
  in
  let views_plc = alias (alias devices view) stray in
  let held = Tn.Placements.seal views_plc ~nodes:(store [ owner; view ]) ~provenance:prov_b in
  let maps_view plc =
    Option.exists (Tn.Placements.alias_of_open plc view) ~f:(fun (p, i) ->
        Tn.equal p owner && Idx.equal_static_symbol i batch_idx)
  in
  p "a view distinguishes placements with identical device decisions"
    ((not (Tn.Placements.equal devices views_plc))
    && Tn.Placements.equal views_plc (alias views_plc view));
  p "commit and seal/start carry the mapping"
    (maps_view (Tn.Placements.commit views_plc) && maps_view (Tn.Placements.start held));
  p "a view pins its backing proposal"
    (Result.is_error (Tn.Placements.propose views_plc owner Virtual prov_b)
    && Result.is_error (Tn.Placements.propose views_plc owner Local prov_b));
  p "a local proposal can back a view only before sealing"
    (let local = Tn.Placements.update Tn.Placements.empty owner Local prov_a in
     Option.equal Tn.equal_decision (Tn.Placements.peek (alias local view) owner) (Some On_device)
     && is_already_sealed
          (Tn.Placements.propose_alias (Tn.Placements.commit local) view ~parent:owner ~batch_idx
             ~provenance:prov_b));
  p "conflicting alias targets are refused"
    (match
       Tn.Placements.propose_alias views_plc view ~parent:b_nv ~batch_idx ~provenance:prov_b
     with
    | exception Invalid_argument _ -> true
    | _ -> false);
  p "an inherited virtual parent refuses atomically"
    (is_already_sealed
       (Tn.Placements.propose_alias sib_a stray ~parent:p_inh_virt ~batch_idx ~provenance:prov_b)
    && Option.is_none (Tn.Placements.alias_of_open sib_a stray));
  p "Y1c: (premise) a slice view and its parent are both decided On_device"
    (Tn.equal_decision (Tn.Placements.decided_exn held owner) Tn.On_device
    && Tn.equal_decision (Tn.Placements.decided_exn held view) Tn.On_device);
  p "Y1c: the parent owns a context buffer and a view never does, decided or not"
    (Tn.Placements.in_context held owner
    && (not (Tn.Placements.in_context held view))
    && not (Tn.Placements.in_context held stray));
  p_all "Y1b: inherited scratch remains pinned in every kernel"
    (views (schedule linked [ ([ b_loc ], Fn.id); ([ b_loc ], Fn.id) ]))
    ~f:(fun plc ->
      decided_as plc b_loc Tn.Local
      && is_already_sealed (Tn.Placements.propose plc b_loc On_device prov_b));

  (* ahrefs/ocannl#1000 Slice 3 (Y5b): persistent optimize_ctx.computations sibling isolation. *)
  let module LL = Ir.Low_level in
  let y5_src = mk ~dims:[| n |] "y5_src" in
  let y5_x = mk ~dims:[| n |] "y5_x" in
  let y5_out = mk ~dims:[| n |] "y5_out" in
  Tn.update_memory_mode y5_src Tn.On_device prov_a;
  Tn.update_memory_mode y5_out Tn.On_device prov_a;
  let y5_comp = make_comp ~name:"y5_sib" ~src:y5_src ~x:y5_x ~out:y5_out ~repeat_cell0:false in
  let y5_in_ctx = LL.empty_optimize_ctx () in
  let y5_opt =
    Asgns.lower y5_in_ctx ~unoptim_ll_source:None ~ll_source:None ~cd_source:None ~name:"y5_sib" []
      y5_comp.Asgns.asgns
  in
  p "Y5b: lowering leaves input optimize_ctx.computations untouched and populates returned map"
    (Map.is_empty y5_in_ctx.LL.computations && Map.mem y5_opt.LL.optimize_ctx.LL.computations y5_x)
