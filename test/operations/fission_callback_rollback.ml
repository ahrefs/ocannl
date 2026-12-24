(* gh-ocannl-1463 (row Y3): fission and replay callbacks return [Result.t], and a refused or failing
   fission leaves the caller's placements as they were. Since ahrefs/ocannl#1000 Slice 4 (row Y1b)
   the promotions are a returned value, so there is no rollback to run: the claims below that say
   "restores" hold because nothing was written, and section 8b covers what the value could still get
   wrong, a promotion that outlives its need. Sections 8c and 8d cover the promotion a link rules
   out. Untyped exceptions stay [Fatal] under [strict_failure_classification] (F3). *)

open Base
open Verdict.Claims
module LL = Ir.Low_level
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome
module SC = Ir.Schedule_cache
module Tn = Ir.Tnode

let is_on_device (opt : LL.optimized) tn =
  match Ll_test.placement_entry opt.LL.optimize_ctx.placements tn with
  | Some (Tn.On_device, _) -> true
  | _ -> false

(* Every segment of a fission's result, before and after its schedule, has [tn] on the device. *)
let on_device_in_segments result tn =
  match result with
  | Ok (_, segments) ->
      (not (List.is_empty segments))
      && List.for_all segments ~f:(fun (_kind, pre, _sched, post) ->
          is_on_device pre tn && is_on_device post tn)
  | Error _ -> false

let snapshot (opt : LL.optimized) =
  Sexp.to_string (Tn.Placements.sexp_of_open_ opt.LL.optimize_ctx.placements)

let same_placements before (opt : LL.optimized) = String.equal before (snapshot opt)

let build_fixture () =
  let n = 4 in
  let mk = Ll_test.node_factory ~first_id:9400 ~dims:[| n; n |] () in
  let src = mk "fcb_src" and mid = mk "fcb_mid" and mid2 = mk "fcb_mid2" and dst = mk "fcb_dst" in
  let i1 = Ll_test.sym () and j1 = Ll_test.sym () in
  let i2 = Ll_test.sym () and j2 = Ll_test.sym () in
  let i3 = Ll_test.sym () and j3 = Ll_test.sym () in
  let s1 =
    Ll_test.loop_n i1 n
      (Ll_test.loop_n j1 n
         (Ll_test.set mid
            [| Ll_test.iter i1; Ll_test.iter j1 |]
            (Ll_test.add (Ll_test.get src [| Ll_test.iter i1; Ll_test.iter j1 |]) (Ll_test.c 1.))))
  in
  let s2 =
    Ll_test.loop_n i2 n
      (Ll_test.loop_n j2 n
         (Ll_test.set mid2
            [| Ll_test.iter i2; Ll_test.iter j2 |]
            (Ll_test.add (Ll_test.get src [| Ll_test.iter i2; Ll_test.iter j2 |]) (Ll_test.c 2.))))
  in
  (* Transposed reads of [mid] and [mid2]: cross-workgroup dependency forces [fission_segmented] to
     cut before [s3] rather than aligned-merging all three nests into one kernel. *)
  let s3 =
    Ll_test.loop_n i3 n
      (Ll_test.loop_n j3 n
         (Ll_test.set dst
            [| Ll_test.iter i3; Ll_test.iter j3 |]
            (Ll_test.add
               (Ll_test.get mid [| Ll_test.iter j3; Ll_test.iter i3 |])
               (Ll_test.get mid2 [| Ll_test.iter j3; Ll_test.iter i3 |]))))
  in
  let ctx = Ll_test.place_all (LL.empty_optimize_ctx ()) [ mid; mid2 ] Tn.Local in
  let base_opt =
    Ll_test.optimize_in ~materialized:[ src; dst ] ~dump:false ctx ~name:"fission_cb_rollback"
      (Ll_test.seq s1 (Ll_test.seq s2 s3))
  in
  (base_opt, mid, mid2, i1, i2, i3)

let () =
  let base_opt, mid, mid2, i1, i2, i3 = build_fixture () in
  let three_normal : Sched.segmentation = [ (`Normal, 1); (`Normal, 1); (`Normal, 1) ] in
  let unroll axis = [ Sched.Retype { axis; ty = LL.Unrolled } ] in

  (* --- Premise and positive controls --- *)
  p "premise: both statement-crossing intermediates start Local"
    (Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2);

  let ok_pre_res =
    Sched.fission_replay ~promote_locals:true ~plan:three_normal
      ~schedule:(fun _ _ -> Ok (Some []))
      ~preset:(fun _ -> Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "control: succeeding fission_replay with promote_locals:true promotes both crossing locals"
    (on_device_in_segments ok_pre_res mid && on_device_in_segments ok_pre_res mid2);

  let ok_cross_res =
    Sched.fission_replay ~promote_locals:false ~plan:three_normal
      ~schedule:(fun _ _ -> Ok (Some []))
      ~preset:(fun _ -> Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "control: succeeding fission_replay with promote_locals:false promotes both crossing locals"
    (on_device_in_segments ok_cross_res mid && on_device_in_segments ok_cross_res mid2);

  let ok_seg_res =
    Sched.fission_segmented ~promote_locals:true
      ~preset:(fun o ->
        match Ll_test.nest_paths o.LL.llc with (outer :: _) :: _ -> Ok (unroll outer) | _ -> Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "control: succeeding fission_segmented with promote_locals:true promotes both crossing locals"
    (on_device_in_segments ok_seg_res mid && on_device_in_segments ok_seg_res mid2);

  (* --- 1. fission_replay callback Error after the statement-crossing promotions --- *)
  let before = snapshot base_opt in
  let saw_promoted = ref false and visited_seg2 = ref false and preset_called = ref false in
  let err_pre =
    Sched.fission_replay ~promote_locals:true ~plan:three_normal
      ~schedule:(fun i pre ->
        match i with
        | 0 -> Ok (Some [])
        | 1 ->
            saw_promoted := is_on_device pre mid && is_on_device pre mid2;
            Error
              (Outcome.Illegal_schedule
                 { check = "test.cb_pre"; detail = "refused after pre-promotion" })
        | _ ->
            visited_seg2 := true;
            Ok (Some []))
      ~preset:(fun _ ->
        preset_called := true;
        Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "fission_replay (promote_locals:true): callback Error observes promotion before rollback"
    !saw_promoted;
  p "fission_replay (promote_locals:true): callback Error returns exact refusal and short-circuits"
    ((match err_pre with
       | Error
           (Outcome.Illegal_schedule
              { check = "test.cb_pre"; detail = "refused after pre-promotion" }) ->
           true
       | _ -> false)
    && (not !visited_seg2) && not !preset_called);
  p "fission_replay (promote_locals:true): callback Error restores exact placement table"
    (Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
   && same_placements before base_opt);

  (* --- 2. fission_replay callback Error after the crossing promotions --- *)
  let before = snapshot base_opt in
  let saw_promoted = ref false and visited_seg2 = ref false and preset_called = ref false in
  let err_cross =
    Sched.fission_replay ~promote_locals:false ~plan:three_normal
      ~schedule:(fun i pre ->
        match i with
        | 0 -> Ok (Some [])
        | 1 ->
            saw_promoted := is_on_device pre mid && is_on_device pre mid2;
            Error
              (Outcome.Illegal_schedule
                 { check = "test.cb_cross"; detail = "refused after crossing promotion" })
        | _ ->
            visited_seg2 := true;
            Ok (Some []))
      ~preset:(fun _ ->
        preset_called := true;
        Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "fission_replay (promote_locals:false): callback Error observes promotion before rollback"
    !saw_promoted;
  p "fission_replay (promote_locals:false): callback Error returns exact refusal and short-circuits"
    ((match err_cross with
       | Error
           (Outcome.Illegal_schedule
              { check = "test.cb_cross"; detail = "refused after crossing promotion" }) ->
           true
       | _ -> false)
    && (not !visited_seg2) && not !preset_called);
  p "fission_replay (promote_locals:false): callback Error restores exact placement table"
    (Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
   && same_placements before base_opt);

  (* --- 3. fission_segmented ~preset Error after promotion --- *)
  let before = snapshot base_opt in
  let calls = ref 0 and saw_promoted = ref false in
  let err_preset =
    Sched.fission_segmented ~promote_locals:true
      ~preset:(fun o ->
        Int.incr calls;
        if !calls = 2 then (
          saw_promoted := is_on_device o mid && is_on_device o mid2;
          Error (Outcome.Illegal_schedule { check = "test.preset_err"; detail = "preset declined" }))
        else
          match Ll_test.nest_paths o.LL.llc with
          | (outer :: _) :: _ -> Ok (unroll outer)
          | _ -> Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "fission_segmented: preset Error observes promotion before rollback" !saw_promoted;
  p "fission_segmented: preset Error returns exact refusal"
    (match err_preset with
    | Error (Outcome.Illegal_schedule { check = "test.preset_err"; detail = "preset declined" }) ->
        true
    | _ -> false);
  p "fission_segmented: preset Error restores exact placement table"
    (Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
   && same_placements before base_opt);

  (* --- 4. finalize_segments apply_classified Error after surviving promotions --- *)
  let before = snapshot base_opt in
  (* The fault hook sees an op, not the code, so the promotions are read where the segments are
     scheduled, before any op is applied. *)
  let applied_ops = ref 0 and saw_promoted = ref false and scheduled_promoted = ref false in
  let err_finalize =
    Sched.with_transform_fault
      (fun _op ->
        Int.incr applied_ops;
        if !applied_ops = 2 then (
          saw_promoted := !scheduled_promoted;
          Error
            (Outcome.Illegal_schedule
               { check = "test.finalize_fault"; detail = "fault during finalize_segments" }))
        else Ok ())
      (fun () ->
        Sched.fission_replay ~promote_locals:true ~plan:three_normal
          ~schedule:(fun i pre ->
            scheduled_promoted := is_on_device pre mid && is_on_device pre mid2;
            match i with
            | 0 -> Ok (Some (unroll i1))
            | 1 -> Ok (Some (unroll i2))
            | _ -> Ok (Some (unroll i3)))
          ~preset:(fun _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] base_opt)
  in
  p "finalize_segments: transform Error observes surviving promotion before rollback" !saw_promoted;
  p "finalize_segments: transform Error returns exact refusal and short-circuits later segments"
    ((match err_finalize with
       | Error
           (Outcome.Illegal_schedule
              { check = "test.finalize_fault"; detail = "fault during finalize_segments" }) ->
           true
       | _ -> false)
    && !applied_ops = 2);
  p "finalize_segments: transform Error restores exact placement table"
    (Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
   && same_placements before base_opt);

  (* --- 5. Misfit plan Error after the statement-crossing promotions --- *)
  let before = snapshot base_opt in
  let replay opt plan =
    Sched.fission_replay ~promote_locals:true ~plan
      ~schedule:(fun _ _ -> Ok None)
      ~preset:(fun _ -> Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] opt
  in
  let refused opt plan ~substring =
    match replay opt plan with
    | Error (Outcome.Illegal_schedule { check = "Schedule.fission_segmented"; detail }) ->
        String.is_substring detail ~substring
    | _ -> false
  in
  (* The replica reads the original cell only if the cut precedes the overwrite. *)
  let scope_cut =
    let open Ll_test in
    let mk = node_factory ~first_id:9410 ~dims:[| 1 |] () in
    let src = mk "src" and dst = mk "dst" and v = LL.get_scope (mk "saved") in
    let cell = [| fixed 0 |] in
    let save = get src cell and overwrite = set src cell (c 0.) in
    optimize_scoped ~name:"fission_scope_cut" ~materialized:[ src; dst ] ~dump:false
      ~raw:(seq (set dst cell save) overwrite)
      (LL.unflat_lines
         [ declare_local v; LL.Set_local (v, save); overwrite; set dst cell (LL.Get_local v) ])
  in
  p "misfit plan: returns Illegal_schedule under Schedule.fission_segmented and restores placements"
    (refused scope_cut
       [ (`Normal, 3); (`Normal, 1) ]
       ~substring:"cuts a scope-local definition from its use"
    && Result.is_ok (replay scope_cut [ (`Normal, 2); (`Normal, 2) ])
    && refused base_opt [] ~substring:"does not cover"
    && Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
    && same_placements before base_opt);

  (* --- 6. Autotune.sketch_replay + Autotune.tuner_fission_replay with ~sketch Error --- *)
  let _, ref_tuples =
    Result.ok_or_failwith (Result.map_error ok_pre_res ~f:Outcome.detail_of_cause)
  in
  let _, seg1_pre, _, _ = List.nth_exn ref_tuples 1 in
  let seg1_key : Autotune.seg_key =
    {
      key_units = [ 1 ];
      key_digest = SC.digest (SC.canonicalize ~static_indices:[] ~with_placements:false seg1_pre);
    }
  in
  let dummy_params : Autotune.sketch_params =
    {
      sk_gpu = true;
      sk_mma = false;
      sk_simd = 1;
      sk_bm = 16;
      sk_bn = 16;
      sk_bk = 16;
      sk_tm = 1;
      sk_tn = 1;
      sk_hoist = false;
      sk_grid = false;
      sk_pack_rest = false;
      sk_conv = false;
      sk_epilogue = false;
      sk_batch_grid = false;
      sk_batch_inner = false;
      sk_coalesce = None;
      sk_swizzle = None;
      sk_depth = 1;
      sk_pack_prec = None;
      sk_tile = None;
      sk_no_bank_pad = false;
    }
  in
  let before = snapshot base_opt in
  let saw_promoted = ref false and preset_on_seg1 = ref false in
  let plan, schedule =
    Autotune.sketch_replay ~static_indices:[]
      ~sketch:(fun _p seg ->
        saw_promoted := is_on_device seg mid && is_on_device seg mid2;
        Error
          (Outcome.Illegal_schedule
             { check = "Autotune.sketch"; detail = "injected sketch refusal" }))
      three_normal
      [ (seg1_key, dummy_params) ]
  in
  let err_sketch =
    Autotune.tuner_fission_replay ~is_gpu:true ~limits:Ir.Backend_intf.no_hardware_limits ~plan
      ~schedule
      ~preset:(fun seg ->
        let d = SC.digest (SC.canonicalize ~static_indices:[] ~with_placements:false seg) in
        if String.equal d seg1_key.key_digest then preset_on_seg1 := true;
        Ok [])
      ~static_indices:[] base_opt
  in
  p "sketch_replay + tuner_fission_replay: ~sketch Error observes promotion and skips preset"
    (!saw_promoted && not !preset_on_seg1);
  p "sketch_replay + tuner_fission_replay: ~sketch Error returns exact refusal and restores table"
    ((match err_sketch with
       | Error
           (Outcome.Illegal_schedule
              { check = "Autotune.sketch"; detail = "injected sketch refusal" }) ->
           true
       | _ -> false)
    && Ll_test.known_local base_opt mid && Ll_test.known_local base_opt mid2
    && same_placements before base_opt);

  (* --- 7. Untyped exception propagates, restores placements, and stays Fatal under F3 --- *)
  let injected = "injected fission callback bug (gh-ocannl-1463)" in
  let before = snapshot base_opt in
  let saw_promoted = ref false in
  let exn_propagated =
    match
      Sched.fission_replay ~promote_locals:true ~plan:three_normal
        ~schedule:(fun i pre ->
          if i = 1 then (
            saw_promoted := is_on_device pre mid && is_on_device pre mid2;
            invalid_arg injected)
          else Ok (Some []))
        ~preset:(fun _ -> Ok [])
        ~zero_sched:(fun _ -> [])
        ~static_indices:[] base_opt
    with
    | _ -> false
    | exception Invalid_argument msg -> String.equal msg injected
  in
  p "untyped exception: propagates untyped, observes promotion, and restores exact placement table"
    (exn_propagated && !saw_promoted && Ll_test.known_local base_opt mid
   && Ll_test.known_local base_opt mid2 && same_placements before base_opt);

  let protect f =
    Outcome.protect ~strict:true
      ~classify_backend:(fun _ _ -> None)
      ~provenance:Outcome.Candidate ~phase:Outcome.Transform f
  in
  let f3_untyped =
    protect (fun () ->
        Sched.or_raise_transform
          (Sched.fission_replay ~promote_locals:true ~plan:three_normal
             ~schedule:(fun i _ -> if i = 1 then invalid_arg injected else Ok (Some []))
             ~preset:(fun _ -> Ok [])
             ~zero_sched:(fun _ -> [])
             ~static_indices:[] base_opt))
  in
  let f3_typed =
    protect (fun () ->
        Sched.or_raise_transform
          (Sched.fission_replay ~promote_locals:true ~plan:three_normal
             ~schedule:(fun i _ ->
               if i = 1 then
                 Error
                   (Outcome.Illegal_schedule
                      { check = "test.cb_pre"; detail = "refused after pre-promotion" })
               else Ok (Some []))
             ~preset:(fun _ -> Ok [])
             ~zero_sched:(fun _ -> [])
             ~static_indices:[] base_opt))
  in
  p "F3 (strict): untyped callback exception stays Fatal while callback Error is Classified"
    ((match f3_untyped with
       | Error (Outcome.Fatal { exn = Invalid_argument msg; _ }) -> String.equal msg injected
       | _ -> false)
    &&
    match f3_typed with
    | Error
        (Outcome.Classified
           {
             phase = Outcome.Transform;
             cause =
               Outcome.Illegal_schedule
                 { check = "test.cb_pre"; detail = "refused after pre-promotion" };
             _;
           }) ->
        true
    | _ -> false);

  (* --- 8. Interrupt sweep over the promotion steps of an Error path (gh-ocannl-1463) --- *)
  let in_any names frames =
    List.exists names ~f:(fun name -> Interrupt_sweep.in_function name frames)
  in
  let rollback_frames =
    [
      "Ir__Schedule.promote";
      "Ir__Schedule.promoted_placements";
      "Ir__Schedule.fission_state";
      "Ir__Schedule.promote_and_schedule";
    ]
  in
  let cur = ref base_opt in
  let before_sweep = ref (snapshot !cur) in
  let rollback_points = ref 0 in
  let rollback_sweep =
    Interrupt_sweep.run ~within:(in_any rollback_frames)
      ~after:(fun ~fired_at ->
        if in_any rollback_frames fired_at then Int.incr rollback_points;
        Ll_test.known_local !cur mid && Ll_test.known_local !cur mid2
        && same_placements !before_sweep !cur)
      (fun () ->
        cur := base_opt;
        before_sweep := snapshot base_opt;
        Sched.fission_replay ~promote_locals:true ~plan:three_normal
          ~schedule:(fun i _ ->
            if i = 1 then
              Error
                (Outcome.Illegal_schedule
                   { check = "test.cb_interrupt"; detail = "refused before interrupt sweep" })
            else Ok (Some []))
          ~preset:(fun _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] base_opt)
  in
  Interrupt_sweep.report "interrupt during Error-path rollback" rollback_sweep;
  p "interrupt during Error-path rollback escapes cleanly and restores exact placement table"
    (Interrupt_sweep.escapes rollback_sweep
    && !rollback_points > 0
    && rollback_sweep.Interrupt_sweep.unclean = 0
    &&
    match rollback_sweep.Interrupt_sweep.uninterrupted with
    | Ok
        (Error
           (Outcome.Illegal_schedule
              { check = "test.cb_interrupt"; detail = "refused before interrupt sweep" })) ->
        true
    | _ -> false);

  (* --- 8b. Only what a surviving boundary needs is promoted (ahrefs/ocannl#1000 Slice 4, Y1b) ---

     Controls: deriving the segments' placements, or the single kernel's, from the state with every
     tentative promotion instead of from the routine as given fails the first two claims. *)
  let keeps_local (o : LL.optimized) tn = Ll_test.known_local o tn in
  let partial_seen = ref false in
  let partial =
    Sched.fission_replay ~promote_locals:true
      ~plan:[ (`Normal, 1); (`Normal, 2) ]
      ~schedule:(fun _ pre ->
        partial_seen := is_on_device pre mid && is_on_device pre mid2;
        Ok (Some []))
      ~preset:(fun _ -> Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "a local whose accesses one segment holds is scheduled as promoted but stays Local"
    (!partial_seen && on_device_in_segments partial mid
    &&
    match partial with
    | Ok (_, segments) ->
        (not (List.is_empty segments))
        && List.for_all segments ~f:(fun (_, pre, _, post) ->
            keeps_local pre mid2 && keeps_local post mid2)
    | Error _ -> false);
  let coalesced_seen = ref false in
  let coalesced =
    Sched.fission_segmented ~promote_locals:true
      ~preset:(fun pre ->
        if is_on_device pre mid then coalesced_seen := true;
        Ok [])
      ~zero_sched:(fun _ -> [])
      ~static_indices:[] base_opt
  in
  p "segments that merge back to one kernel compile with the placements the routine was given"
    (!coalesced_seen
    &&
    match coalesced with
    | Ok (_, [ (_, pre, _, post) ]) ->
        same_placements (snapshot base_opt) pre && same_placements (snapshot base_opt) post
    | _ -> false);

  (* --- 8c. A Local an earlier routine's link committed cannot be promoted --- *)
  let linked_ctx, linked_opt =
    let (ctx, _), linked =
      Ll_test.link_finalized ~placements:[ mid; mid2 ] ~name:"fission_cb_linked" base_opt
    in
    (ctx, linked)
  in
  let inheriting = { base_opt with LL.optimize_ctx = linked_opt.LL.optimize_ctx } in
  p "premise: the producer's link committed both locals"
    (keeps_local inheriting mid
    && Result.is_error
         (Tn.Placements.propose inheriting.LL.optimize_ctx.placements mid On_device
            (Tn.Site "49:test-setup")));
  let scheduled = ref false in
  let refused ~promote_locals =
    match
      Sched.fission_replay ~promote_locals ~plan:three_normal
        ~schedule:(fun _ _ ->
          scheduled := true;
          Ok (Some []))
        ~preset:(fun _ -> Ok [])
        ~zero_sched:(fun _ -> [])
        ~static_indices:[] inheriting
    with
    | Error (Outcome.Illegal_schedule { check = "Schedule.fission_promotion"; detail }) ->
        String.is_substring detail ~substring:"fcb_mid"
        && String.is_substring detail ~substring:"49:test-setup"
    | Ok _ | Error _ -> false
  in
  p_all "a replayed plan splitting an inherited Local is refused, naming the node and who placed it"
    [ true; false ] ~f:(fun promote_locals -> refused ~promote_locals);
  p "and no segment is scheduled first" (not !scheduled);
  p_all "a derived fission keeps an inherited Local's accesses in one kernel" [ mid; mid2 ]
    ~f:(fun tn ->
      match
        Sched.fission_segmented ~promote_locals:true
          ~preset:(fun o ->
            match Ll_test.nest_paths o.LL.llc with
            | (outer :: _) :: _ -> Ok (unroll outer)
            | _ -> Ok [])
          ~zero_sched:(fun _ -> [])
          ~static_indices:[] inheriting
      with
      | Ok (_, segments) ->
          List.count segments ~f:(fun (_, pre, _, _) -> Map.mem pre.LL.traced_store tn) = 1
          && List.for_all segments ~f:(fun (_, pre, _, _) -> keeps_local pre tn)
      | Error _ -> false);
  Context.release linked_ctx;

  (* --- 8d. Nor can a Local that is only declared, once a routine using it is linked ---

     The producer writes its scratch and never reads it, so no pass places the node: before the link
     only the declaration does. Control: settling a routine without recording what its nodes declare
     fails every claim after the premise. *)
  let mk = Ll_test.node_factory ~first_id:9450 ~dims:[| 4; 4 |] () in
  let scratch = mk "fcb_declared" and first = mk "fcb_first" and second = mk "fcb_second" in
  Tn.update_memory_mode scratch Tn.Local (Tn.Site "49:test-setup");
  let fill tn v =
    let i = Ll_test.sym () and j = Ll_test.sym () in
    Ll_test.loop_n i 4
      (Ll_test.loop_n j 4 (Ll_test.set tn [| Ll_test.iter i; Ll_test.iter j |] (Ll_test.c v)))
  in
  let producer =
    Ll_test.optimize ~materialized:[ first ] ~dump:false ~name:"fission_cb_declared"
      (Ll_test.seq (fill scratch 1.) (fill first 2.))
  in
  let promotion (o : LL.optimized) =
    Tn.Placements.propose o.LL.optimize_ctx.placements scratch On_device
      (Tn.Site "49:test-promotion")
  in
  p "premise: compiled but not linked, a declared Local has no entry and is promotable"
    (Option.is_none (Ll_test.placement_entry producer.LL.optimize_ctx.placements scratch)
    && Result.is_ok (promotion producer));
  let (declared_ctx, _), producer =
    Ll_test.link_finalized ~placements:[ scratch ] ~name:"fission_cb_declared" producer
  in
  p "the producer's link makes the declared Local final, by the declaration's provenance"
    (match promotion producer with
    | Error (Tn.Placements.Already_sealed { inherited = Local; inherited_by; _ }) ->
        Tn.equal_provenance inherited_by (Tn.Site "49:test-setup")
    | _ -> false);
  let consumer =
    let i = Ll_test.sym () and j = Ll_test.sym () in
    Ll_test.optimize_in ~materialized:[ second ] ~dump:false producer.LL.optimize_ctx
      ~name:"fission_cb_declared_reader"
      (Ll_test.seq (fill scratch 3.)
         (Ll_test.loop_n i 4
            (Ll_test.loop_n j 4
               (Ll_test.set second
                  [| Ll_test.iter i; Ll_test.iter j |]
                  (Ll_test.get scratch [| Ll_test.iter j; Ll_test.iter i |])))))
  in
  p "a later routine's fission between its write and its read is refused, naming the node"
    (match
       Sched.fission_replay ~promote_locals:true
         ~plan:[ (`Normal, 1); (`Normal, 1) ]
         ~schedule:(fun _ _ -> Ok (Some []))
         ~preset:(fun _ -> Ok [])
         ~zero_sched:(fun _ -> [])
         ~static_indices:[] consumer
     with
    | Error (Outcome.Illegal_schedule { check = "Schedule.fission_promotion"; detail }) ->
        String.is_substring detail ~substring:"fcb_declared"
        && String.is_substring detail ~substring:"49:test-setup"
    | Ok _ | Error _ -> false);
  Context.release declared_ctx;

  (* --- 9. Zero-fold symbol minting order (gh-ocannl-1463 review checkpoint #1) --- *)
  (* Two independently foldable zero+reduction pairs separated by a cross-workgroup dependency
     (reduction 2 reads [z1] over its reduction axis). Right-to-left [fold_pass] commits the later
     fold's [Expand_zero] before the earlier fold's, so segment 1's expanded-zero loop receives a
     smaller symbol ID than segment 0's. *)
  let mk_2d = Ll_test.node_factory ~first_id:9500 ~dims:[| 4; 4 |] () in
  let mk_1d = Ll_test.node_factory ~first_id:9510 ~dims:[| 4 |] () in
  let x = mk_2d "zf_x" and z1 = mk_1d "zf_z1" and z2 = mk_1d "zf_z2" in
  let a = Ll_test.sym () and b = Ll_test.sym () and c = Ll_test.sym () and d = Ll_test.sym () in
  let red1 =
    Ll_test.loop_n a 4
      (Ll_test.loop_n b 4
         (Ll_test.set z1
            [| Ll_test.iter a |]
            (Ll_test.add
               (Ll_test.get z1 [| Ll_test.iter a |])
               (Ll_test.get x [| Ll_test.iter a; Ll_test.iter b |]))))
  in
  let red2 =
    Ll_test.loop_n c 4
      (Ll_test.loop_n d 4
         (Ll_test.set z2
            [| Ll_test.iter c |]
            (Ll_test.add
               (Ll_test.get z2 [| Ll_test.iter c |])
               (Ll_test.get z1 [| Ll_test.iter d |]))))
  in
  let two_fold_opt =
    Ll_test.optimize ~materialized:[ x; z1; z2 ] ~dump:false ~name:"two_fold_order"
      (Ll_test.seq (Ll_test.zero z1) (Ll_test.seq red1 (Ll_test.seq (Ll_test.zero z2) red2)))
  in
  let limits = Ir.Backend_intf.no_hardware_limits in
  let first_loop_sym (o : LL.optimized) =
    match List.hd (LL.flat_lines [ o.LL.llc ]) with
    | Some (LL.For_loop { index; _ }) -> Some index
    | _ -> None
  in
  let two_fold_order_ok =
    match
      Sched.fission_segmented ~fold_zeros:true
        ~preset:(fun o -> Ok (Sched.default_gpu ~min_parallel:1 ~limits o))
        ~zero_sched:(Sched.zero_expansion ~min_parallel:1 ~limits)
        ~static_indices:[] two_fold_opt
    with
    | Ok ([ (`Normal, 2); (`Normal, 2) ], [ (`Normal, pre0, _, _); (`Normal, pre1, _, _) ]) -> (
        match (first_loop_sym pre0, first_loop_sym pre1) with
        | Some sym0, Some sym1 -> Ir.Indexing.Symbol.compare sym1 sym0 < 0
        | _ -> false)
    | _ -> false
  in
  p "zero-fold pass preserves right-to-left Expand_zero symbol minting order across two folds"
    two_fold_order_ok
