(* Pin that a {!Autotune.tune_deferred} closure does not keep the search's timing snapshot or the
   search's lowering alive after the search returns (follow-up from lukstafi/ocannl-staging#2817,
   row G13 stage b).

   Checked with [Gc_witness] references recorded through an [Autotune.Make] wrapper around
   [Autotune.Context_driver] across three legs on [cc]: - Leg 1 ([tune_deferred ~timing_ctx]):
   separate search lineage holding an initialized written node so [D.to_host] snapshots it and
   [D.lower_outcome] lowers on [timing_ctx]; after [tune_deferred] returns and [timing_ctx] is
   released/dropped, [Gc_witness.reclaimed] collects both every timing-snapshot [Ir.Ndarray.t] and
   every [timing_ctx] lowering while [deferred] remains live (verified with a [Gc_witness.kept]
   live-witness control before compiling and running [deferred]). - Leg 2 ([tune_deferred] on warm
   cache hit, no [timing_ctx]): [replay_cache_entry]'s deferred [relink] closure keeps only the
   compiled code, not [base.held], so [Gc_witness.reclaimed] collects the base lowering while
   [deferred] remains live and subsequently relinks and computes the reference values. - Leg 3
   ([tune_deferred] in-place search on [ctx], no [timing_ctx], after clearing the cache directory so
   it performs a second independent keyed store): [ctx] already holds the written node so
   [D.to_host] snapshots it; after [tune_deferred] returns, [Gc_witness.reclaimed] collects every
   timing-snapshot [Ir.Ndarray.t] while [deferred] remains live and subsequently compiles and
   computes the reference values. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

let approx_tol _ = 1e-4
let n = 8

let () =
  let cache_dir = "autotune_cache_deferred_gc" in
  Scripted_search.clear_cache_dir cache_dir;
  let av =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let bv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let a = TDSL.ndarray av ~label:[ "adgc_a" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let b = TDSL.ndarray bv ~label:[ "adgc_b" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op c = a + b in
  (* [Ll_test.unowned_copy]: allows recompiling [comp] on a lineage that already initialized its
     output node so [timing_state_nodes] is non-empty and [D.to_host] takes a real snapshot. *)
  let comp = Ll_test.unowned_copy (Train.forward c) in

  let make_warm_ctx () =
    let root = Context.cpu () in
    let ctx, rt = Context.compile root comp Ir.Indexing.Empty in
    let ctx = Context.run ctx rt in
    (root, ctx)
  in
  let ref_root, ref_ctx = make_warm_ctx () in
  let expected = Context.get_values ref_ctx c.Tensor.value in
  Context.release ref_ctx;
  Context.release ref_root;

  let recording = ref false in
  let snapshot_weaks : Gc_witness.t list ref = ref [] in
  let lowering_weaks : Gc_witness.t list ref = ref [] in
  let reset_tracking () =
    snapshot_weaks := [];
    lowering_weaks := []
  in
  let module Tracking_driver : module type of Autotune.Context_driver = struct
    include Scripted_search.Driver

    let to_host ctx tn =
      let nd = Autotune.Context_driver.to_host ctx tn in
      if !recording then snapshot_weaks := Gc_witness.witness nd :: !snapshot_weaks;
      nd

    let lower_outcome ?name ~provenance ?candidate ctx comp bindings =
      let res =
        Autotune.Context_driver.lower_outcome ?name ~provenance ?candidate ctx comp bindings
      in
      (match res with
      | Ok lw when !recording -> lowering_weaks := Gc_witness.witness lw :: !lowering_weaks
      | Ok _ | Error _ -> ());
      res
  end
  in
  let module Wrapped = Autotune.Make (Tracking_driver) in
  let with_deterministic_search f = fst (Scripted_search.scripted ~measure:(fun _ -> 1.0) f) in
  let verify_shipped ~tag deferred =
    let shipped_ctx, shipped_routine = Wrapped.compile_deferred deferred in
    let shipped_ctx = Context.run shipped_ctx shipped_routine in
    let got = Context.get_values shipped_ctx c.Tensor.value in
    Context.release shipped_ctx;
    p_close
      (tag ^ ": deferred compile ships and computes reference values")
      got expected ~tol:approx_tol
  in

  (* --- Leg 1: tune_deferred with distinct timing_ctx holding written state --- *)
  (* Keep [timing_ctx] strictly inside this non-inlined helper so no stack slot in the outer frame
     can retain [timing_ctx], its snapshot, or its lowering across [Gc_witness.reclaimed]. *)
  let[@inline never] start_with_timing_ctx caller_ctx =
    let timing_root, timing_ctx = make_warm_ctx () in
    let rep = ref None in
    reset_tracking ();
    recording := true;
    let (deferred, observed), ios =
      Exn.protect
        ~finally:(fun () ->
          recording := false;
          Context.release timing_ctx;
          Context.release timing_root)
        ~f:(fun () ->
          SC.recording_cache_io (fun () ->
              Scripted_search.with_observed_identity (fun () ->
                  with_deterministic_search (fun () ->
                      Wrapped.tune_deferred ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                        ~timing_ctx
                        ~report:(fun r -> rep := Some r)
                        caller_ctx comp Ir.Indexing.Empty))))
    in
    let timing_id = Option.value_exn ~here:[%here] observed in
    (deferred, !rep, timing_id, ios)
  in
  let root1, caller1 = make_warm_ctx () in
  let deferred1, rep1, timing_id1, ios1 = start_with_timing_ctx caller1 in
  let snaps1 = !snapshot_weaks and lows1 = !lowering_weaks in
  let live_deferred1 = Gc_witness.witness deferred1 in
  p "timing_ctx deferred: cold search completed"
    (match rep1 with Some { Autotune.outcome = Autotune.Searched; _ } -> true | _ -> false);
  p "timing_ctx deferred: timing snapshot was taken via D.to_host" (not (List.is_empty snaps1));
  p "timing_ctx deferred: search lowering was captured via D.lower_outcome"
    (not (List.is_empty lows1));
  p_all "timing_ctx deferred: timing snapshot is collected while deferred is live" snaps1
    ~f:(fun w -> Gc_witness.reclaimed w);
  p_all "timing_ctx deferred: search lowering is collected while deferred is live" lows1
    ~f:(fun w -> Gc_witness.reclaimed w);
  (* Live-witness control: proves [Gc_witness] observes live objects as retained across collection
     rounds (while [verify_shipped] below genuinely consumes [deferred1]). *)
  Verdict.claim "timing_ctx deferred: live-witness control survives collection rounds"
    (Gc_witness.kept live_deferred1);
  verify_shipped ~tag:"timing_ctx deferred" deferred1;
  Context.release caller1;
  Context.release root1;

  (* --- Leg 2: tune_deferred on warm cache hit (no timing_ctx) --- *)
  let[@inline never] start_cache_hit caller_ctx =
    let rep = ref None in
    reset_tracking ();
    recording := true;
    let (deferred, observed), ios =
      Exn.protect
        ~finally:(fun () -> recording := false)
        ~f:(fun () ->
          SC.recording_cache_io (fun () ->
              Scripted_search.with_observed_identity (fun () ->
                  with_deterministic_search (fun () ->
                      Wrapped.tune_deferred ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                        ~report:(fun r -> rep := Some r)
                        caller_ctx comp Ir.Indexing.Empty))))
    in
    let caller_id = Option.value_exn ~here:[%here] observed in
    (deferred, !rep, caller_id, ios)
  in
  let root2, caller2 = make_warm_ctx () in
  let deferred2, rep2, caller_id2, ios2 = start_cache_hit caller2 in
  let lows2 = !lowering_weaks in
  let hit_identity = timing_id1 && caller_id2 and hit_ios = ios1 @ ios2 in
  Cache_plant.unless_unkeyed_or_refused ~identity:hit_identity hit_ios
    "cache-hit deferred: warm call hit the cache"
    (match rep2 with Some { Autotune.outcome = Autotune.Cache_replay; _ } -> true | _ -> false);
  p "cache-hit deferred: base lowering was captured via D.lower_outcome" (not (List.is_empty lows2));
  let gc_label = "cache-hit deferred: base lowering is collected while deferred relink is live" in
  let gc_on =
    if not hit_identity then Cache_plant.unkeyed_on
    else if Cache_plant.refused_in hit_ios gc_label then Cache_plant.refused_on
    else ""
  in
  Verdict.gated_all ~aggregation:`Environment ~when_:(String.is_empty gc_on) ~on:gc_on gc_label
    lows2 ~f:(fun w -> Gc_witness.reclaimed w);
  verify_shipped ~tag:"cache-hit deferred" deferred2;
  Context.release caller2;
  Context.release root2;

  (* --- Leg 3: tune_deferred in-place search on initialized ctx (no timing_ctx) --- *)
  (* Clear [cache_dir] so Leg 3 performs a second independent keyed store into [cache_dir],
     giving [Cache_plant.not_every_store_refused] two independent store attempts. *)
  Scripted_search.clear_cache_dir cache_dir;
  let[@inline never] start_in_place caller_ctx =
    let rep = ref None in
    reset_tracking ();
    recording := true;
    let (deferred, observed), ios =
      Exn.protect
        ~finally:(fun () -> recording := false)
        ~f:(fun () ->
          SC.recording_cache_io (fun () ->
              Scripted_search.with_observed_identity (fun () ->
                  with_deterministic_search (fun () ->
                      Wrapped.tune_deferred ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                        ~report:(fun r -> rep := Some r)
                        caller_ctx comp Ir.Indexing.Empty))))
    in
    let caller_id = Option.value_exn ~here:[%here] observed in
    (deferred, !rep, caller_id, ios)
  in
  let root3, caller3 = make_warm_ctx () in
  let deferred3, rep3, caller_id3, ios3 = start_in_place caller3 in
  let snaps3 = !snapshot_weaks in
  p "in-place deferred: cold search completed"
    (match rep3 with Some { Autotune.outcome = Autotune.Searched; _ } -> true | _ -> false);
  p "in-place deferred: timing snapshot was taken via D.to_host" (not (List.is_empty snaps3));
  p_all "in-place deferred: timing snapshot is collected while deferred is live" snaps3 ~f:(fun w ->
      Gc_witness.reclaimed w);
  verify_shipped ~tag:"in-place deferred" deferred3;
  Context.release caller3;
  Context.release root3;

  Cache_plant.not_every_store_refused ~expected:(timing_id1 && caller_id3)
    "deferred gc: not every schedule-cache store was refused" (ios1 @ ios3)
