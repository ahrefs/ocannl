(* gh-ocannl-514, the placement decision surface: the enablement prior, the ranking, and the
   partial-vector floor.

   The matmul reads a policy-virtual operand ([mbs], a pointwise scale of [mb]) and its result
   ([mc]) inlines into the relu consumer, so the default-placement lowering carries no recognizable
   matmul site at all — the site exists only in the all-materialized specialization of the decision
   surface, reading [mbs] into [mc]. With synthetic GPU limits advertising an (f32, f32, f32) mma
   format tile (classification is a pure function of the lowerings, so no GPU is needed — the
   sketch_family_tree harness), the enablement prior must promote exactly the site's flip
   candidates: materializing them is what makes the tensorized family expressible.

   The decoy [us] (a pointwise scale read with a 256-fold per-cell multiplicity by a broadcast
   consumer) carries a larger recompute cost than the site candidates — the gh-558 shape, where cost
   ordering buries the family-unlocking flips below a candidate that unlocks nothing and enablement
   ordering does not. The multiplicity is what makes it the dearest flip under the modeled recompute
   cost (gh-ocannl-637), above the partial reduction [n12], whose one instantiation replays a row of
   the matmul. (The final scalar reduction's [`Inline] flip, at a traced proxy of 1048576, ranked
   above both until gh-ocannl-1093: the virtualizer refuses it, and the ranking drops refused
   flips.)

   The floor closure is asserted monotone in the committed materializations, under the envelope
   constants pinned by the rule's command line (cc carries none of its own).

   Printed candidate lists carry, per node (gh-ocannl-1017), its name, its default reading, the
   alternatives in rank order with their costs, and the enablement mark: the ranking is
   deterministic given the computation and the synthetic limits. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Asgns = Ir.Assignments
open Verdict.Claims

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let gpu_limits = Ll_test.f32_mma_limits

let materializing_flips candidates =
  List.filter_map candidates ~f:(fun fc ->
      Option.some_if
        (List.exists fc.LL.fc_alternatives ~f:(fun fa ->
             Tn.Search_request.equal fa.LL.fa_flip Materialize))
        fc.LL.fc_tn)

let n = 8
let m = 256

let enablement_fixture =
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let uv = Array.init m ~f:(fun i -> Float.of_int (i % 3) *. 0.25) in
  let wv =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:11 ~offset:0. ~stride:0.125)
  in
  let u = TDSL.ndarray uv ~label:[ "u" ] ~output_dims:[ m ] () in
  let w = TDSL.ndarray wv ~label:[ "w" ] ~output_dims:[ m; m ] () in
  (* The mma-site half: mbs and mc are policy-virtual. *)
  let%op mbs = mb *. 0.5 in
  let%op mc = ma * mbs in
  let%op t2 = relu mc in
  (* The decoy half: us is policy-virtual, read broadcast by every row of w. *)
  let%op us = u *. 2.0 in
  let%op d2 = w +* "ij; j => ij" us in
  (* The fixture ranks the mma-site nodes against the decoy. Hold aggregation placement fixed so
     legal scalar-reduction flips do not compete for that deliberately tiny budget. *)
  let%op dsum = d2 ++ "ij => 0" in
  let%op tsum = t2 ++ "ij => 0" in
  let%op total = tsum + dsum in
  let comp =
    named "ps" (Train.forward total)
    |> Ir.Assignments.with_requests
         [ (dsum.Tensor.value, Materialize); (tsum.Tensor.value, Materialize) ]
  in
  let ctx = Context.auto () in
  (* gh-ocannl-1430: on cc the surface uses the seeders' cc mapping policy, so it reads neither GPU
     lane key -- stated unparsable here, either would refuse the call naming itself. It comes first
     in the process: [gpu_fission_keep_mapping] is a process-lifetime lazy, which the synthetic GPU
     limits below force at its default. *)
  let gpu_lane_keys =
    [ ("gpu_fission_keep_mapping", "sideways"); ("gpu_serial_lanes", "sideways") ]
  in
  List.iter gpu_lane_keys ~f:(fun (key, data) -> Utils.state_config ~key ~data);
  let stated =
    List.map gpu_lane_keys ~f:(fun (key, data) ->
        ( key,
          Option.equal String.equal (Option.map (Utils.profile_key_source key) ~f:fst) (Some data)
        ))
  in
  let surface_under_unparsable =
    Exn.protect
      ~finally:(fun () -> List.iter gpu_lane_keys ~f:(fun (key, _) -> Utils.unstate_config key))
      ~f:(fun () ->
        match Autotune.placement_surface ~ordering:`Enablement ctx comp Ir.Indexing.Empty with
        | surface -> Ok surface
        | exception Utils.Invalid_config_value { key; _ } -> Error key)
  in
  p_all ~min:2 "the GPU lane keys are stated unparsable for the cc surface" stated ~f:snd;
  p "the cc surface reads neither GPU lane key"
    (match surface_under_unparsable with
    | Ok _ -> true
    | Error key ->
        Stdio.eprintf "the cc surface read %s\n%!" key;
        false);
  let base = Context.lowered_for_decisions ctx comp Ir.Indexing.Empty in
  let candidates = base.LL.flip_candidates in
  let to_materialize = materializing_flips candidates in
  let allmat =
    Context.lowered_for_decisions
      ~decisions:(List.map to_materialize ~f:(fun tn -> (tn, Tn.Search_request.Materialize)))
      ctx comp Ir.Indexing.Empty
  in
  let enablement, disablement =
    Autotune.placement_enablement ~is_gpu:true ~limits:gpu_limits ~static_indices:[] ~base ~allmat
  in
  let mem set (t : Tensor.t) = Set.mem set t.Tensor.value in
  let mem_tn (fc : LL.flip_candidate) (t : Tensor.t) = Tn.equal fc.LL.fc_tn t.Tensor.value in
  p "the enablement set is nonempty" (not (Set.is_empty enablement));
  p "it contains the site operand mbs" (mem enablement mbs);
  p "it contains the site destination mc" (mem enablement mc);
  p "it does not contain the decoy us" (not (mem enablement us));
  p "no site is eligible under default placements (empty disablement)" (Set.is_empty disablement);
  let show ordering =
    let ranked = Autotune.rank_flip_candidates ~ordering ~enablement ~disablement candidates in
    List.iter ranked ~f:(fun fc ->
        Stdio.printf "  %-12s %-11s -> %s%s\n"
          (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name fc.LL.fc_tn))
          (Tn.Search_request.to_string fc.LL.fc_default)
          (String.concat ~sep:", "
             (List.map fc.LL.fc_alternatives ~f:(fun fa ->
                  Printf.sprintf "%s cost %d"
                    (Tn.Search_request.to_string fa.LL.fa_flip)
                    fa.LL.fa_recompute_cost)))
          (if Set.mem enablement fc.LL.fc_tn then "  [enablement]" else ""));
    ranked
  in
  Stdio.printf "cost ranking:\n";
  let by_cost = show `Cost in
  Stdio.printf "enablement ranking:\n";
  let by_enablement = show `Enablement in
  let is_en fc = Set.mem enablement fc.LL.fc_tn in
  (* A candidate ranks where its best-ranked alternative does, and lists that one first. *)
  let leads fc r =
    match fc.LL.fc_alternatives with
    | fa :: _ -> Tn.Search_request.equal fa.LL.fa_flip r
    | [] -> false
  in
  p "cost ranking buries the enablement candidates below the decoy"
    (match by_cost with fc :: _ -> not (is_en fc) | [] -> false);
  p "enablement ranking puts the family-unlocking materialize flip first"
    (match by_enablement with fc :: _ -> is_en fc && leads fc Materialize | [] -> false);
  p "enablement ranking puts the family-breaking inline flip last"
    (match List.last by_enablement with Some fc -> is_en fc && leads fc Inline | None -> false);
  (* gh-ocannl-579, the profitability term: the prior above prices EXPRESSIBILITY only, so on a
     device where the family it unlocks has been MEASURED to lose, promoting its flips is pure
     opportunity cost — it displaces cheaper flips out of a small budget. The evidence is the
     placement A/B arms' own reports, here synthesized from gh-514's metal cell (best 7.5 ms, best
     tensorized 92 ms) and its hip cell (the arm's winner IS tensorized). *)
  let arm ~best_ms ~mma_timed ~mma_best_ms =
    {
      (Autotune.no_search_report ~timing:Autotune.Queued) with
      Autotune.best_ms;
      mma_timed;
      mma_best_ms;
    }
  in
  let losing =
    Autotune.family_profit_of_reports [ arm ~best_ms:7.5 ~mma_timed:3 ~mma_best_ms:92.0 ]
  in
  let paying =
    Autotune.family_profit_of_reports [ arm ~best_ms:1.28 ~mma_timed:16 ~mma_best_ms:1.28 ]
  in
  let ranked ordering profit =
    Autotune.rank_flip_candidates ~ordering ~profit ~enablement ~disablement candidates
  in
  let same a b = List.equal (fun x y -> Tn.equal x.LL.fc_tn y.LL.fc_tn) a b in
  p "a measured-losing family ranks the surface exactly as cost does"
    (same (ranked `Profitable losing) by_cost);
  p "a measured-paying family ranks it exactly as the enablement prior does"
    (same (ranked `Profitable paying) by_enablement);
  p "an unmeasured family leaves the enablement prior standing"
    (same (ranked `Profitable Autotune.Unmeasured) by_enablement);
  p "the pure enablement ordering ignores the evidence (the evaluation baseline)"
    (same (ranked `Enablement losing) by_enablement);
  (* The displacement, in miniature: the decoy is this surface's cheap-but-highest-cost flip, the
     analogue of metal's winning `inline n32_relu.grad` at cost 1024 / cost-rank 5. At a budget of
     one the promotion pushes it out of the chain; the profitability term hands the slot back. (The
     budget was two while a refused flip held a slot of it, gh-ocannl-1093.) *)
  let budget = 1 in
  let prefix_has l t = List.exists (List.take l budget) ~f:(fun fc -> mem_tn fc t) in
  p_none "the enablement prior pushes the decoy out of a budget-1 chain"
    (List.take by_enablement budget) ~f:(fun fc -> mem_tn fc us);
  p "under a measured-losing family the decoy is back in the budget-1 chain"
    (prefix_has (ranked `Profitable losing) us);
  p_none "under a measured-paying family the promotion keeps the budget slot"
    (List.take (ranked `Profitable paying) budget)
    ~f:(fun fc -> mem_tn fc us);
  (* The floor closure, under the rule's pinned envelope: monotone in the commitments, and strictly
     above the empty commitment once the site nodes' traffic is certain. *)
  (* An unconditional ordering reads no evidence at all — including the margin, which a run pinned
     to a baseline must not be able to fail on. *)
  p "an unconditional ordering records no profitability evidence"
    (Option.is_none
       (Autotune.placement_surface ~ordering:`Enablement ctx comp Ir.Indexing.Empty)
         .Autotune.ps_profit);
  p "the profitable ordering records the verdict it ranked by"
    (match
       (Autotune.placement_surface ~ordering:`Profitable
          ~evidence:[ arm ~best_ms:7.5 ~mma_timed:3 ~mma_best_ms:92.0 ]
          ctx comp Ir.Indexing.Empty)
         .Autotune.ps_profit
     with
    | Some (Autotune.Loses _) -> true
    | _ -> false);
  let surface = Autotune.placement_surface ~ordering:`Enablement ctx comp Ir.Indexing.Empty in
  p "the unparsable GPU lane keys left the cc surface's enablement and disablement as they are"
    (match surface_under_unparsable with
    | Ok s ->
        Set.equal s.Autotune.ps_enablement surface.Autotune.ps_enablement
        && Set.equal s.Autotune.ps_disablement surface.Autotune.ps_disablement
    | Error _ -> false);
  let f0 = surface.Autotune.ps_floor_ms ~materialized:[] in
  let f1 = surface.Autotune.ps_floor_ms ~materialized:[ mbs.Tensor.value ] in
  let f2 = surface.Autotune.ps_floor_ms ~materialized:[ mbs.Tensor.value; mc.Tensor.value ] in
  let ge a b = match (a, b) with Some a, Some b -> Float.(a >= b) | _ -> false in
  p "the floor is present under the pinned envelope" (Option.is_some f0);
  p "committing mbs does not lower the floor" (ge f1 f0);
  p "committing mc on top does not lower it either" (ge f2 f1);
  p "the two commitments strictly raise the floor"
    (match (f2, f0) with Some f2, Some f0 -> Float.(f2 > f0) | _ -> false);
  (comp, Set.of_list (module Tn) [ ma.Tensor.value; mbs.Tensor.value; mc.Tensor.value ])

(* A covering zero for [w2.grad] starts in the shared gradient initialization block
   (gh-ocannl-1985). Sinking lets the GPU sketch segmentation fold that zero into the
   weight-gradient matmul. The enablement prior passes empty presets to fission, which coalesces its
   unannotated segments. The independent forward computation provides an all-materialized-only site
   so both sets have a member to preserve when the weight gradient's zero sinks. *)
let () =
  let forward, expected_enablement = enablement_fixture in
  let n = 32 in
  let x =
    NTDSL.init ~l:"xs" ~prec:Ir.Ops.single ~b:[ n ] ~o:[ n ]
      ~f:(Ll_test.cycle ~dims:[| n; n |] ~modulus:9 ~offset:0. ~stride:0.125)
      ()
  in
  let%op w1 = { w1; o = [ n ] } in
  let%op matmul = w1 * x in
  let expected_disablement =
    Set.of_list (module Tn) [ w1.Tensor.value; x.Tensor.value; matmul.Tensor.value ]
  in
  let%op h = relu matmul in
  let%op w2 = { w2; o = [ n ] } in
  let%op y = exp (w2 * h) in
  let%op err = (y *. y) + relu y in
  let%op loss = err ++ "...|... => |->0" in
  let w2_grad = (Option.value_exn w2.Tensor.diff).grad in
  let bindings = Ir.Indexing.Empty in
  let comp = named "ps_training" (Asgns.sequence [ forward; Train.grad_update loss ]) in
  let ctx = Train.init_params (Context.auto ()) bindings loss in
  let target = Ll_test.cuda_model_target ~limits:gpu_limits () in
  let lowered ?materialized () =
    let decisions =
      Option.map materialized ~f:(List.map ~f:(fun tn -> (tn, Tn.Search_request.Materialize)))
    in
    Context.lowered_for_decisions ?decisions ~facts:target.mt_facts ~limits:target.mt_limits ctx
      comp bindings
  in
  let mma_target = Ll_test.synthetic_gpu ~limits:gpu_limits () in
  let matmul_has_cover lowering =
    let _, segments = Ll_test.tuner_segments ~target:mma_target lowering in
    List.find_map segments ~f:(function
      | `Normal, segment, _, _ -> (
          match Autotune.detect_matmul_canonical segment with
          | Some (site, _, _) when Tn.equal site.m_d w2_grad ->
              Some
                (List.exists (LL.flat_lines [ segment.LL.llc ]) ~f:(fun stmt ->
                     Option.exists (LL.zero_initializer_target stmt) ~f:(Tn.equal w2_grad)))
          | _ -> None)
      | (`Solo | `Zeros), _, _, _ -> None)
  in
  Exn.protect
    ~finally:(fun () ->
      Utils.unstate_config "buffer_aliasing";
      Utils.unstate_config "gpu_schedule_min_parallel")
    ~f:(fun () ->
      Utils.state_config ~key:"gpu_schedule_min_parallel" ~data:"1";
      List.iter [ false; true ] ~f:(fun aliasing ->
          Utils.state_config ~key:"buffer_aliasing" ~data:(Bool.to_string aliasing);
          let tag s = Printf.sprintf "[aliasing %b] %s" aliasing s in
          let base = lowered () in
          let allmat = lowered ~materialized:(materializing_flips base.LL.flip_candidates) () in
          let prepared_base = Context.lowered_transform_input base in
          let prepared_allmat = Context.lowered_transform_input allmat in
          let measure label ~base ~allmat =
            let en, dis =
              Autotune.placement_enablement ~is_gpu:true ~limits:gpu_limits ~static_indices:[] ~base
                ~allmat
            in
            Stdio.eprintf "%s enablement={%s} disablement={%s}\n%!" (tag label)
              (String.concat ~sep:", "
                 (List.map (Set.to_list en) ~f:(fun tn ->
                      Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))))
              (String.concat ~sep:", "
                 (List.map (Set.to_list dis) ~f:(fun tn ->
                      Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))));
            (en, dis)
          in
          let en, dis = measure "bare" ~base ~allmat in
          let prepared_en, prepared_dis =
            measure "prepared" ~base:prepared_base ~allmat:prepared_allmat
          in
          let surface =
            Autotune.placement_surface ~ordering:`Profitable ~target ctx comp bindings
          in
          p
            (tag "the GPU sketch segment for w2.grad starts without its covering zero")
            (Option.equal Bool.equal (matmul_has_cover allmat) (Some false));
          p
            (tag
               "preparation moves the covering zero into the w2.grad matmul segment under the gate")
            (Option.equal Bool.equal (matmul_has_cover prepared_allmat) (Some aliasing));
          p
            (tag "the coalesced prior intentionally excludes w2.grad from both sets")
            (not (Set.mem surface.ps_enablement w2_grad || Set.mem surface.ps_disablement w2_grad));
          p
            (tag "the surface's enablement is the same on the bare and prepared lowerings")
            (Set.equal en prepared_en && Set.equal surface.ps_enablement prepared_en);
          p
            (tag "only the operands and result of ma * mbs form the enablement set")
            (Set.equal surface.ps_enablement expected_enablement);
          p
            (tag "only the operands and result of w1 * x form the disablement set")
            (Set.equal surface.ps_disablement expected_disablement);
          p
            (tag "the surface's disablement is the same on the bare and prepared lowerings")
            (Set.equal dis prepared_dis && Set.equal surface.ps_disablement prepared_dis)))
