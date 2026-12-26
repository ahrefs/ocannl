(* A scratch proposal must affect only the compile carrying it. The same middle value can instead be
   inlined or stored without changing what the consumer computes. *)
open Base
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module L = Ll_test
module P = Ir.Tnode.Placements

let () =
  Tensor.unsafe_reinitialize ();
  let input = TDSL.range 4 in
  let%op mid = input ++ "i=>i" in
  let%op out = mid + 1 in
  let comp = Ocannl.Train.forward out in
  let scratch = Test_utils.with_scratch_proposals ~never_virtual:[ mid.value ] comp in
  let plc =
    Ir.Assignments.resolved_placements
      (Ir.Assignments.resolve_comp (Ir.Low_level.empty_optimize_ctx ()) scratch)
  in
  p "frontend scratch forbids inlining without deciding storage"
    (P.known_non_virtual plc mid.value && Option.is_none (P.peek plc mid.value));
  let name = "scratch_frontend_lowered" in
  let transform lowered =
    let i = L.sym () in
    let idx = [| L.iter i |] in
    L.seq lowered (L.loop ~upto:3 i (L.set out.value idx (L.add (L.get out.value idx) (L.c 2.))))
  in
  let opt = L.optimize_comp ~name ~transform scratch in
  let placements = opt.optimize_ctx.placements in
  p "lowering a frontend comp preserves root requests and intermediate scratch"
    (P.is_materialize_requested placements out.value
    && P.is_observed_requested placements out.value
    &&
    match P.seed_proposal_of placements mid.value with
    | Some (`Never_virtual, _) -> true
    | _ -> false);
  p_all2 "the rewrite runs on the lowered frontend result"
    (List.hd_exn (L.execute ~name opt ~seed:[] ~read:[ out.value ]))
    [| 3.; 4.; 5.; 6. |] ~f:Float.equal;
  let run name comp =
    let ctx, routine = Context.compile ~name (Context.auto ()) comp Ir.Indexing.Empty in
    let ctx = Context.run ctx routine in
    p_all2 (name ^ " computes the consumer")
      (Context.get_values ctx out.value)
      [| 1.; 2.; 3.; 4. |] ~f:Float.equal;
    let plc = Context.placements ctx in
    Context.release ctx;
    plc
  in
  let seeded = run "scratch_seeded" scratch in
  let plain = run "scratch_plain" comp in
  p "only the seeded frontend compile uses local scratch"
    (match P.get seeded mid.value with
    | Some (Local, _) -> P.known_virtual plain mid.value
    | _ -> false)

let () =
  let node = L.node_factory ~first_id:1000000 ~dims:[| 4 |] () in
  let mid = node "scratch_mid" and out = node "scratch_out" in
  let i = L.sym () and j = L.sym () in
  let llc =
    L.seq
      (L.loop ~upto:3 i (L.set mid [| L.iter i |] (L.tick i)))
      (L.loop ~upto:3 j (L.set out [| L.iter j |] (L.add (L.get mid [| L.iter j |]) (L.c 2.))))
  in
  let run ?locals ?never_virtual ?(read_mid = false) name requests =
    let o = L.optimize ?locals ?never_virtual ~requests:(L.stored out @ requests) ~name llc in
    let read = if read_mid then [ out; mid ] else [ out ] in
    L.execute_then ~name o ~seed:[] ~read (fun ctx _ values ->
        p_all2 (name ^ " computes the consumer") (List.hd_exn values) [| 3.; 4.; 5.; 6. |]
          ~f:Float.equal;
        if read_mid then
          p_all2 "the stored intermediate retains the producer values" (List.nth_exn values 1)
            [| 1.; 2.; 3.; 4. |] ~f:Float.equal;
        (o, L.linked_local ctx mid))
  in
  let local, is_local = run ~locals:[ mid ] "scratch_ll_local" [] in
  let constrained, also_local = run ~never_virtual:[ mid ] "scratch_ll_constrained" [] in
  let virtual_arm, _ = run "scratch_ll_virtual" (L.inlined mid) in
  let stored, stored_local = run ~read_mid:true "scratch_ll_stored" (L.stored mid) in
  let seed (o : Ir.Low_level.optimized) =
    Option.map (P.seed_proposal_of o.optimize_ctx.placements mid) ~f:fst
  in
  p "both scratch proposals seal local and retain distinct provenance"
    (is_local && also_local
    &&
    match (seed local, seed constrained) with
    | Some `Local, Some `Never_virtual -> true
    | _ -> false);
  p "independent arms can require inlining or a stored observable intermediate"
    (L.known_virtual virtual_arm mid
    && P.is_require_virtual virtual_arm.optimize_ctx.placements mid
    && (not stored_local)
    && P.is_materialize_requested stored.optimize_ctx.placements mid
    && P.is_observed_requested stored.optimize_ctx.placements mid)
