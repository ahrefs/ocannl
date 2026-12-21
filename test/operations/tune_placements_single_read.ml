(* gh-ocannl-2953: [Train.tune_placements] reads the backend timing identity at most once and
   threads that single value through its placement store and every arm, flip and replay search,
   surfacing the resolved value on {!Autotune.report.timing_identity}. Direct [Autotune.tune] calls
   (without a caller identity) still read their own identity once per search (gh-ocannl-1026).

   Each leg injects a transient flip through {!Autotune.on_timing_identity} between what used to be
   the independent reads (placement store, Arm A, Arm B, flips, and placement-store replay) and
   asserts that every phase agrees on the single read and its cache I/O. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module BI = Ir.Backend_intf
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant

let cache_dir = "autotune_cache_tune_placements_single_read"

let clear_cache_dir dir =
  if Stdlib.Sys.file_exists dir && Stdlib.Sys.is_directory dir then
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f))

let concrete_id : BI.timing_identity option =
  Some
    {
      BI.device_signature = "tune-placements-single-read-device";
      toolchain_signature = Some (Sexp.Atom "tune-placements-single-read-toolchain");
    }

let equal_timing_identity (a : BI.timing_identity) (b : BI.timing_identity) =
  String.equal a.device_signature b.device_signature
  && Option.equal Sexp.equal a.toolchain_signature b.toolchain_signature

let equal_tid = Option.equal equal_timing_identity

let make_flipping ~first ~rest =
  let calls = ref 0 in
  let hook _ =
    Int.incr calls;
    if !calls = 1 then first else rest
  in
  (calls, hook)

let with_deterministic_timings ~measure f =
  Autotune.Seam.with_value Autotune.on_candidate_measured (fun ~label:_ ~digest:_ _ -> measure ())
  @@ fun () -> Autotune.with_uncontended_test_windows f

let has_store_for key (ios : SC.cache_io list) =
  List.exists ios ~f:(fun io ->
      match io.op with
      | SC.Store -> Option.equal String.equal (Some io.key) key
      | SC.Lookup -> false)

let is_placement_io (io : SC.cache_io) = String.is_prefix io.key ~prefix:"placements-"

let () =
  let a =
    TDSL.ndarray
      (Array.init 16 ~f:(fun i -> Float.of_int (i + 1) *. 0.25))
      ~label:[ "tpsr_a" ] ~output_dims:[ 4; 4 ] ()
  in
  let b =
    TDSL.ndarray
      (Array.init 16 ~f:(fun i -> Float.of_int (16 - i) *. 0.25))
      ~label:[ "tpsr_b" ] ~output_dims:[ 4; 4 ] ()
  in
  let c =
    TDSL.ndarray
      (Array.init 16 ~f:(fun i -> Float.of_int ((i % 4) + 1) *. 0.5))
      ~label:[ "tpsr_c" ] ~output_dims:[ 4; 4 ] ()
  in
  (* [d] is inlined in arm A and materialized in arm B, so the two arms have distinct keys and
     produce a flip candidate. *)
  let%op d = a + b in
  let%op loss = d * c in
  let comp = Train.forward loss in
  let ctx = Context.cpu () in
  Exn.protect
    ~finally:(fun () -> Context.release ctx)
    ~f:(fun () ->
      let mat_ctx = Context.decide_materialized ctx (Train.embedded_nodes loss) in
      Exn.protect
        ~finally:(fun () -> Context.release mat_ctx)
        ~f:(fun () ->
          let facts = Context.backend_facts ctx in
          let limits = Context.hardware_limits ctx in
          let capabilities = Context.codegen_capabilities ctx in
          let backend = Context.backend_name ctx in
          let regime = SC.resolve_regime ~facts ~limits ~capabilities ~backend () in
          let problem = Train.placement_problem ctx loss comp Ir.Indexing.Empty in
          let pl_key = SC.placement_key ~timing_identity:concrete_id ~regime problem in
          let arm_a_canon =
            SC.canonicalize (Context.lowered_for_decisions ctx comp Ir.Indexing.Empty)
          in
          let arm_b_canon =
            SC.canonicalize (Context.lowered_for_decisions mat_ctx comp Ir.Indexing.Empty)
          in
          let arm_a_key = SC.cache_key ~timing_identity:concrete_id ~regime arm_a_canon in
          let arm_b_key = SC.cache_key ~timing_identity:concrete_id ~regime arm_b_canon in
          p "precondition: arm A and arm B have distinct schedule-cache keys"
            (Option.is_some pl_key && Option.is_some arm_a_key && Option.is_some arm_b_key
            && not (Option.equal String.equal arm_a_key arm_b_key));

          let run_placements ?(placement_store = true) ?(inline_flips = 0) ~hook () =
            let reports = ref [] and flip_reports = ref [] and shipped = ref None in
            let n_arm = ref 0 in
            let (), ios =
              Autotune.Seam.with_value Autotune.on_timing_identity hook @@ fun () ->
              with_deterministic_timings
                ~measure:(fun () -> match !n_arm with 0 -> 4.0 | 1 -> 50.0 | _ -> 100.0)
                (fun () ->
                  SC.recording_cache_io (fun () ->
                      let out_ctx, _routine =
                        Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                          ~placement_store ~inline_flips
                          ~report:(fun r ->
                            Int.incr n_arm;
                            reports := r :: !reports)
                          ~flip_report:(fun r -> flip_reports := r :: !flip_reports)
                          ~on_ship:(fun s -> shipped := Some s)
                          ctx loss comp Ir.Indexing.Empty
                      in
                      Context.release out_ctx))
            in
            (List.rev !reports, List.rev !flip_reports, Option.value_exn !shipped, ios)
          in

          let ledger = Cache_plant.store_ledger () in

          (* --- Leg 1: Some -> None (transient error after first read) on cold placement tune
             --- *)
          clear_cache_dir cache_dir;
          let calls1, hook1 = make_flipping ~first:concrete_id ~rest:None in
          let reports1, _, shipped1, ios1 = run_placements ~hook:hook1 () in
          let (pl1, a1, b1), lookup1_ios =
            SC.recording_cache_io (fun () ->
                ( SC.lookup_placements ~dir:cache_dir ~key:pl_key,
                  SC.lookup ~dir:cache_dir ~key:arm_a_key,
                  SC.lookup ~dir:cache_dir ~key:arm_b_key ))
          in
          let p1 = { Cache_plant.keyed = true; ios = ios1 } in
          let p1_lookup = { Cache_plant.keyed = true; ios = lookup1_ios } in
          Cache_plant.charge ledger ~dir:cache_dir ~bound:3 p1;
          p "cold (Some -> None): timing_identity read exactly once across placement and both arms"
            (!calls1 = 1);
          p_all ~min:2 "cold (Some -> None): both arms report the first read's concrete identity"
            reports1 ~f:(fun r -> equal_tid r.Autotune.timing_identity concrete_id);
          p "cold (Some -> None): arm A won un-replayed"
            (String.equal shipped1.Train.ship_arm "A" && not shipped1.Train.ship_replayed);
          Cache_plant.rests_on [ p1; p1_lookup ]
            "cold (Some -> None): placement store and both arms committed under the first read's \
             key"
            (has_store_for pl_key ios1 && has_store_for arm_a_key ios1
           && has_store_for arm_b_key ios1 && Option.is_some pl1 && Option.is_some a1
           && Option.is_some b1);

          (* --- Leg 2: Warm placement-store replay (Some -> None) against Leg 1's directory --- *)
          let calls2, hook2 = make_flipping ~first:concrete_id ~rest:None in
          let reports2, _, shipped2, ios2 = run_placements ~hook:hook2 () in
          let p2 = { Cache_plant.keyed = true; ios = ios2 } in
          p "warm replay (Some -> None): timing_identity read exactly once across store and replay"
            (!calls2 = 1);
          Cache_plant.rests_on [ p1; p2 ]
            "warm replay (Some -> None): placement and schedule both replayed under the single read"
            (shipped2.Train.ship_replayed
            &&
            match reports2 with
            | [ r ] -> (
                equal_tid r.Autotune.timing_identity concrete_id
                && match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
            | _ -> false);

          (* --- Leg 3: None -> Some (transient error on first read, recovered before arms) --- *)
          clear_cache_dir cache_dir;
          let calls3, hook3 = make_flipping ~first:None ~rest:concrete_id in
          let reports3, _, _, ios3 = run_placements ~hook:hook3 () in
          let pl3 = SC.lookup_placements ~dir:cache_dir ~key:pl_key in
          let a3 = SC.lookup ~dir:cache_dir ~key:arm_a_key in
          let b3 = SC.lookup ~dir:cache_dir ~key:arm_b_key in
          p "cold (None -> Some): timing_identity read exactly once across placement and both arms"
            (!calls3 = 1);
          p_all ~min:2 "cold (None -> Some): both arms report None from the first read" reports3
            ~f:(fun r -> Option.is_none r.Autotune.timing_identity);
          p_empty ~over:reports3 "cold (None -> Some): neither placement nor arms attempt cache I/O"
            ios3;
          p "cold (None -> Some): no placement or arm schedule entry was stored"
            (Option.is_none pl3 && Option.is_none a3 && Option.is_none b3);

          (* --- Leg 4: placement_store=false (Some -> None): arm A reads once, arm B reuses it
             --- *)
          clear_cache_dir cache_dir;
          let calls4, hook4 = make_flipping ~first:concrete_id ~rest:None in
          let reports4, _, _, ios4 = run_placements ~placement_store:false ~hook:hook4 () in
          let (a4, b4), lookup4_ios =
            SC.recording_cache_io (fun () ->
                (SC.lookup ~dir:cache_dir ~key:arm_a_key, SC.lookup ~dir:cache_dir ~key:arm_b_key))
          in
          let p4 = { Cache_plant.keyed = true; ios = ios4 } in
          let p4_lookup = { Cache_plant.keyed = true; ios = lookup4_ios } in
          Cache_plant.charge ledger ~dir:cache_dir ~bound:2 p4;
          p "bypass (Some -> None): timing_identity read exactly once across both arms" (!calls4 = 1);
          p_all ~min:2 "bypass (Some -> None): both arms report the first read's concrete identity"
            reports4 ~f:(fun r -> equal_tid r.Autotune.timing_identity concrete_id);
          p_empty ~over:reports4 "bypass (Some -> None): placement store performed no I/O"
            (List.filter ios4 ~f:is_placement_io);
          Cache_plant.rests_on [ p4; p4_lookup ]
            "bypass (Some -> None): both arms stored under the single read's key"
            (has_store_for arm_a_key ios4 && has_store_for arm_b_key ios4 && Option.is_some a4
           && Option.is_some b4);

          (* --- Leg 5: inline_flips=1 (Some -> None): placement, arms and flip share one read
             --- *)
          clear_cache_dir cache_dir;
          let calls5, hook5 = make_flipping ~first:concrete_id ~rest:None in
          let reports5, flips5, _, _ = run_placements ~inline_flips:1 ~hook:hook5 () in
          p "flips (Some -> None): timing_identity read once across placement, arms and flips"
            (!calls5 = 1);
          p_all ~min:3 "flips (Some -> None): arms and flip all report the single concrete identity"
            (reports5 @ flips5) ~f:(fun r -> equal_tid r.Autotune.timing_identity concrete_id);

          (* --- Leg 6: direct Autotune.tune reads its own identity once per search (gh-ocannl-1026)
             --- *)
          clear_cache_dir cache_dir;
          let calls6, hook6 = make_flipping ~first:concrete_id ~rest:None in
          let run_direct () =
            let report = ref None in
            let (), ios =
              Autotune.Seam.with_value Autotune.on_timing_identity hook6 @@ fun () ->
              with_deterministic_timings
                ~measure:(fun () -> 1.0)
                (fun () ->
                  SC.recording_cache_io (fun () ->
                      let out_ctx, _routine =
                        Autotune.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                          ~report:(fun r -> report := Some r)
                          ctx comp Ir.Indexing.Empty
                      in
                      Context.release out_ctx))
            in
            (Option.value_exn !report, ios)
          in
          let r6a, ios6a = run_direct () in
          let calls6_after_first = !calls6 in
          let r6b, ios6b = run_direct () in
          let calls6_after_second = !calls6 in
          let p6a = { Cache_plant.keyed = true; ios = ios6a } in
          Cache_plant.charge ledger ~dir:cache_dir ~bound:1 p6a;
          p "direct Autotune.tune: first search reads once and surfaces the concrete identity"
            (calls6_after_first = 1 && equal_tid r6a.Autotune.timing_identity concrete_id);
          Cache_plant.rests_on [ p6a ]
            "direct Autotune.tune: first search stored under its concrete identity"
            (has_store_for arm_a_key ios6a);
          p "direct Autotune.tune: second search reads its own identity once and sees None"
            (calls6_after_second = 2 && Option.is_none r6b.Autotune.timing_identity);
          p_empty ~over:[ r6b ] "direct Autotune.tune: unkeyed second search attempts no cache I/O"
            ios6b;

          Cache_plant.judge_stores ledger ~dir:cache_dir
            "tune_placements_single_read: not every keyed store was refused"))
