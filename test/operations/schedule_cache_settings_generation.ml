(* gh-ocannl-2919: one monotonic settings generation counter, checked at every tuning and placement
   publication/return boundary.

   Covers: - Counter contract: [Ir.Numerics.set_policy] and [Utils.state_config] / [unstate_config]
   / [with_stated_config] (normal and exceptional exit) bump [Utils.settings_generation] for
   [Code_borne] and [Keyed _] keys (including [A -> B -> A]); idempotent same-value re-statement,
   absent-key withdrawal, rejected [state_config], and [Search_shaping] / [Execution_neutral] /
   [Placement_shaping] / [Untimed_model] keys do not bump; synchronized second-domain mutation is
   observed; [Schedule_outcome.must_propagate] preserves [Utils.Settings_changed] (bare and wrapped)
   while [is_process_fatal] is false. - Clean controls: unchanged [Autotune.tune] and
   [Train.tune_placements] store and replay normally (with independent two-producer
   [Cache_plant.store_ledger] checks); mid-search [Execution_neutral] flip and [Search_shaping]
   scope around [tune_deferred] with [compile_deferred] outside succeed cleanly. - All eight windows
   with [A -> B -> A] oscillation (plus policy and keyed pairs in both [Autotune] and
   [Train.tune_placements]): 1. Cache replay (flip+restore inside [compile_lowered_outcome] for
   [Cache_replay] provenance). 2. Pinned replay (same under [autotune_pin_dir]: strict refusal, no
   fallback search). 3. Before search ([buffer_aliasing] in [timing_identity] +
   [cc_grid_min_updates] in [hardware_limits]). 4. Restored search policy ([narrow_compute_f32] over
   narrow storage with emitted-code proof on cc via [Test_utils.Generated], scripting the B-compiled
   candidate to win) and restored keyed [buffer_aliasing] in [Autotune.tune]. 5. Pin publication
   ([FI.Autotune_before_winner_replay] flip+restore before [SC.publish]). 6. Abandonment replay
   ([FI.Schedule_cache_before_replay] flip+restore) and cold abandonment store refusal. 7. Placement
   between arms ([~report] after arm A, both [autotune_timing] and policy) and intra-arm ([~measure]
   inside arm A, both policy and [buffer_aliasing], verifying propagation through arm containment
   and zero stores of any kind). 8. Placement post-report pre-compile ([~report] after arm B before
   [deliver]), warm placement replay ([FI.Schedule_cache_before_replay]), and memoized
   [compile_deferred] refusal on keyed change after [tune_deferred]. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module SC = Ir.Schedule_cache
module SO = Ir.Schedule_outcome
module Numerics = Ir.Numerics
module Asgns = Ir.Assignments
module FI = Ir.Resource_fault_injection
module Cache_plant = Test_utils.Cache_plant
module Generated = Test_utils.Generated

let () = Utils.settings.output_debug_files_in_build_directory <- true
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let () = Generated.init ~backend_name
let on_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)
let cc_leg = Verdict.leg ~when_:on_cpu ~on:backend_name ()
let cache_dir = "autotune_cache_settings_generation"
let pin_cache_dir = "autotune_cache_settings_generation_pin"
let abandon_cache_dir = "autotune_cache_settings_generation_abandon"

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let is_store (io : SC.cache_io) = match io.op with SC.Store -> true | SC.Lookup -> false
let is_lookup (io : SC.cache_io) = not (is_store io)
let schedule_stores ios = List.filter (Cache_plant.of_kind `Schedule ios) ~f:is_store
let schedule_lookups ios = List.filter (Cache_plant.of_kind `Schedule ios) ~f:is_lookup
let placement_stores ios = List.filter (Cache_plant.of_kind `Placement ios) ~f:is_store
let placement_lookups ios = List.filter (Cache_plant.of_kind `Placement ios) ~f:is_lookup

let abandonment_ios ios =
  List.filter ios ~f:(fun (io : SC.cache_io) -> String.is_prefix io.SC.key ~prefix:"abandonment-")

let abandonment_stores ios = List.filter (abandonment_ios ios) ~f:is_store
let abandonment_lookups ios = List.filter (abandonment_ios ios) ~f:is_lookup
let has_schedule_lookup ios = not (List.is_empty (schedule_lookups ios))
let has_schedule_store ios = not (List.is_empty (schedule_stores ios))
let has_placement_lookup ios = not (List.is_empty (placement_lookups ios))
let has_placement_store ios = not (List.is_empty (placement_stores ios))
let has_abandonment_lookup ios = not (List.is_empty (abandonment_lookups ios))
let has_abandonment_store ios = not (List.is_empty (abandonment_stores ios))
let has_any_store ios = List.exists ios ~f:is_store

let replayed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

let is_settings_changed ~expected_op = function
  | `Settings_changed (op, started_at, observed_at) ->
      String.equal op expected_op && observed_at > started_at
  | `Ok _ | `Abandoned -> false

let with_auto_ctx f =
  let root = Context.auto () in
  Exn.protect ~f:(fun () -> f root) ~finally:(fun () -> Context.release root)

let counted tag f =
  let before = Ir.Alloc_census.snapshot () in
  let result = f () in
  let after = Ir.Alloc_census.snapshot () in
  let created = after.Ir.Alloc_census.contexts_created - before.Ir.Alloc_census.contexts_created
  and released =
    after.Ir.Alloc_census.contexts_released - before.Ir.Alloc_census.contexts_released
  in
  Stdio.eprintf "%s (not part of the golden): created %d, released %d\n%!" tag created released;
  (result, created, released)

let is_pre_search_failure = function
  | Some { Autotune.outcome = Autotune.Pre_search_failure _; _ } -> true
  | Some _ | None -> false

let initial_settings = [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]

(* Driver hooks for Windows 1, 2, 3, 4, 8f, and 9. *)
let timing_identity_hook : (unit -> unit) ref = ref Fn.id
let hardware_limits_hook : (unit -> unit) ref = ref Fn.id

let compile_lowered_hook :
    (SO.provenance -> string option -> (unit -> Context.code SO.outcome) -> Context.code SO.outcome)
    ref =
  ref (fun _ _ run -> run ())

let compile_outcome_hook :
    (SO.provenance ->
    (unit -> (Context.t * Context.routine) SO.outcome) ->
    (Context.t * Context.routine) SO.outcome)
    ref =
  ref (fun _ run -> run ())

let link_outcome_hook :
    (SO.provenance ->
    (unit -> (Context.t * Context.routine) SO.outcome) ->
    (Context.t * Context.routine) SO.outcome)
    ref =
  ref (fun _ run -> run ())

module Hooked_driver = struct
  include Autotune.Context_driver

  let timing_identity ctx =
    !timing_identity_hook ();
    Autotune.Context_driver.timing_identity ctx

  let hardware_limits ctx =
    !hardware_limits_hook ();
    Autotune.Context_driver.hardware_limits ctx

  let compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx lowered =
    !compile_lowered_hook provenance candidate (fun () ->
        Autotune.Context_driver.compile_lowered_outcome ?lowered_transform ~provenance ?candidate
          ctx lowered)

  let compile_outcome ?name ?lowered_transform ~provenance ?candidate ctx comp bindings =
    !compile_outcome_hook provenance (fun () ->
        Autotune.Context_driver.compile_outcome ?name ?lowered_transform ~provenance ?candidate ctx
          comp bindings)

  let link_outcome ~provenance ?candidate code =
    !link_outcome_hook provenance (fun () ->
        Autotune.Context_driver.link_outcome ~provenance ?candidate code)
end

module Hooked_autotune = Autotune.Make (Hooked_driver)

let with_ref r v f =
  let prev = !r in
  r := v;
  Exn.protect ~f ~finally:(fun () -> r := prev)

let run_tune_outcome ?(tune = Autotune.tune) ?(cache_dir = cache_dir) ?(extra_settings = [])
    ?(rounds = 1) ?(beam_width = 1) ?abandon ~policy ~measure comp =
  Test_utils.with_policy (fun _ -> policy) @@ fun () ->
  with_auto_ctx @@ fun ctx ->
  let identity = Option.is_some (Context.timing_identity ctx) in
  let report = ref None in
  let (outcome, ios), record =
    Scripted_search.scripted ~settings:(initial_settings @ extra_settings) ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            match
              tune ~beam_width ~rounds ~repeats:1 ~cache_dir ?abandon
                ~report:(fun r -> report := Some r)
                ctx comp Ir.Indexing.Empty
            with
            | child, _routine ->
                Context.release child;
                `Ok !report
            | exception Utils.Settings_changed { operation; started_at; observed_at } ->
                `Settings_changed (operation, started_at, observed_at)
            | exception Autotune.Search_abandoned _ -> `Abandoned))
  in
  (outcome, ios, record.windows, identity, !report)

let run_placements_outcome ?(cache_dir = cache_dir) ?report ?on_ship ~policy ~measure loss comp =
  Test_utils.with_policy (fun _ -> policy) @@ fun () ->
  with_auto_ctx @@ fun ctx ->
  let identity = Option.is_some (Context.timing_identity ctx) in
  let shipped = ref None in
  let (outcome, ios), record =
    Scripted_search.scripted ~settings:initial_settings ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            match
              Train.tune_placements ~beam_width:1 ~rounds:1 ~repeats:1 ~inline_flips:0 ~cache_dir
                ?report
                ~on_ship:(fun s ->
                  shipped := Some s;
                  Option.iter on_ship ~f:(fun f -> f s))
                ctx loss comp Ir.Indexing.Empty
            with
            | child, _routine ->
                Context.release child;
                `Ok (Option.value_exn ~here:[%here] !shipped)
            | exception Utils.Settings_changed { operation; started_at; observed_at } ->
                `Settings_changed (operation, started_at, observed_at)))
  in
  (outcome, ios, record.windows, identity, !shipped)

let () =
  let base_policy = Numerics.get () in
  let policy_a =
    { base_policy with Numerics.narrow_compute_f32 = true; fp16_arithmetic = Numerics.Fp16_auto }
  in
  let policy_b = { policy_a with Numerics.narrow_compute_f32 = false } in

  (* === Section 1: Counter & propagation unit claims === *)
  let g0 = Utils.settings_generation () in
  Test_utils.with_policy
    (fun _ -> policy_a)
    (fun () ->
      let g_after_a = Utils.settings_generation () in
      Numerics.set_policy policy_b;
      let g_after_b = Utils.settings_generation () in
      Numerics.set_policy policy_a;
      let g_after_restore = Utils.settings_generation () in
      p "unit: Numerics.set_policy A -> B -> A advances generation monotonically"
        (g_after_a > g0 && g_after_b > g_after_a && g_after_restore > g_after_b));

  (* Keyed and Code_borne state_config / unstate_config / with_stated_config *)
  Utils.with_stated_config
    [ ("buffer_aliasing", "false") ]
    (fun () ->
      let g1 = Utils.settings_generation () in
      Utils.state_config ~key:"buffer_aliasing" ~data:"false";
      let g_idem = Utils.settings_generation () in
      p "unit: idempotent same-value state_config does not bump generation" (g_idem = g1);
      Utils.state_config ~key:"buffer_aliasing" ~data:"true";
      let g_flip = Utils.settings_generation () in
      Utils.state_config ~key:"buffer_aliasing" ~data:"false";
      let g_back = Utils.settings_generation () in
      p "unit: keyed state_config A -> B -> A bumps generation twice"
        (g_flip = g1 + 1 && g_back = g1 + 2));

  let g_before_unstate = Utils.settings_generation () in
  Utils.unstate_config "buffer_aliasing";
  let g_absent_unstate = Utils.settings_generation () in
  p "unit: unstate_config on absent key does not bump generation"
    (g_absent_unstate = g_before_unstate);

  Utils.state_config ~key:"fp_contract" ~data:"true";
  let g_after_code_borne = Utils.settings_generation () in
  Utils.unstate_config "fp_contract";
  let g_after_withdraw = Utils.settings_generation () in
  p "unit: Code_borne state_config and unstate_config both bump generation"
    (g_after_code_borne > g_absent_unstate && g_after_withdraw > g_after_code_borne);

  let g_before_exn_scope = Utils.settings_generation () in
  let g_inside_exn_scope = ref 0 in
  let exn_caught =
    match
      Utils.with_stated_config
        [ ("buffer_aliasing", "true") ]
        (fun () ->
          g_inside_exn_scope := Utils.settings_generation ();
          failwith "simulated scope body failure")
    with
    | () -> false
    | exception Failure _ -> true
  in
  let g_after_exn_scope = Utils.settings_generation () in
  p "unit: exceptional with_stated_config bumps on entry and restoration"
    (exn_caught
    && !g_inside_exn_scope > g_before_exn_scope
    && g_after_exn_scope > !g_inside_exn_scope);

  let g_before_rejected = Utils.settings_generation () in
  let rejected_ok =
    match Utils.state_config ~key:"nonexistent_key_2919" ~data:"1" with
    | () -> false
    | exception Invalid_argument _ -> true
  in
  p "unit: rejected state_config does not bump generation"
    (rejected_ok && Utils.settings_generation () = g_before_rejected);

  let g_before_non_regime = Utils.settings_generation () in
  Utils.with_stated_config
    [
      ("autotune_log", "false");
      ("autotune_rounds", "1");
      ("tune_inline_flips", "0");
      ("model_default_schedule", "false");
    ]
    (fun () -> ());
  p "unit: Execution_neutral, Search_shaping, Placement_shaping and Untimed_model do not bump"
    (Utils.settings_generation () = g_before_non_regime);

  (* Synchronized second-domain mutation *)
  let g_before_dom = Utils.settings_generation () in
  let dom =
    Stdlib.Domain.spawn (fun () ->
        Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ()))
  in
  Stdlib.Domain.join dom;
  p "unit: second-domain keyed mutation is observed by main domain"
    (Utils.settings_generation () >= g_before_dom + 2);

  (* Schedule_outcome.must_propagate vs is_process_fatal *)
  let sc_exn = Utils.Settings_changed { operation = "test"; started_at = 1; observed_at = 2 } in
  let bt = Stdlib.Printexc.get_callstack 0 in
  let wrapped_exns =
    [
      sc_exn;
      Exn.Finally (sc_exn, Failure "cleanup");
      Exn.Finally (Failure "body", sc_exn);
      Stdlib.Fun.Finally_raised sc_exn;
      SO.Raised_at (SO.Transform, sc_exn, bt);
    ]
  in
  p_all "unit: Settings_changed satisfies must_propagate bare and wrapped" wrapped_exns
    ~f:SO.must_propagate;
  p_none "unit: Settings_changed is not process-fatal bare or wrapped" wrapped_exns
    ~f:SO.is_process_fatal;

  (* === Shared workloads === *)
  let vals8 = [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] in
  let vals8_rev = [| 8.; 7.; 6.; 5.; 4.; 3.; 2.; 1. |] in
  let a = TDSL.ndarray vals8 ~label:[ "sgsg_a" ] ~output_dims:[ 8 ] () in
  let b = TDSL.ndarray vals8_rev ~label:[ "sgsg_b" ] ~output_dims:[ 8 ] () in
  let%op c = relu (a + b) in
  let comp_replay = named "sgsg_replay" (Train.forward c) in
  let comp_pin_replay = named "sgsg_pin_replay" (Train.forward c) in
  let comp_pre_search = named "sgsg_pre_search" (Train.forward c) in
  let comp_pin_pub = named "sgsg_pin_pub" (Train.forward c) in
  let comp_place_1 = named "sgsg_place_1" (Train.forward c) in

  let vals12 = Array.init 12 ~f:(fun i -> Float.of_int (i + 1) *. 0.5) in
  let a2 = TDSL.ndarray vals12 ~label:[ "sgsg_a2" ] ~output_dims:[ 12 ] () in
  let b2 = TDSL.ndarray vals12 ~label:[ "sgsg_b2" ] ~output_dims:[ 12 ] () in
  let%op c2 = relu (a2 + b2) in
  let comp_place_2 = named "sgsg_place_2" (Train.forward c2) in
  let comp_neutral = named "sgsg_neutral" (Train.forward c2) in

  (* Narrow-storage multi-candidate matmul for Window 4 (changes emitted C code on cc when
     [narrow_compute_f32] flips) and abandonment (Window 6). *)
  let n = 16 in
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:11 ~offset:(-4.) ~stride:1.)
  in
  let nh_a =
    TDSL.ndarray ~prec:Ir.Ops.bfloat16 mav ~label:[ "sgsg_nh_a" ] ~input_dims:[ n ]
      ~output_dims:[ n ] ()
  in
  let nh_b =
    TDSL.ndarray ~prec:Ir.Ops.bfloat16 mbv ~label:[ "sgsg_nh_b" ] ~input_dims:[ n ]
      ~output_dims:[ n ] ()
  in
  let%op nh_c = nh_a * nh_b in
  let comp_narrow = named "sgsg_narrow_matmul" (Train.forward nh_c) in
  let comp_narrow_keyed = named "sgsg_narrow_keyed" (Train.forward nh_c) in
  let comp_abandon = named "sgsg_abandon" (Train.forward nh_c) in
  let comp_deferred = named "sgsg_deferred" (Train.forward c) in

  (* Prove [narrow_compute_f32] genuinely changes emitted C code on cc (via [Test_utils.Generated],
     reusing one routine name with [Generated.arm] under [Ir.Kernel_code_cache.with_cold_caches] and
     normalizing minted identifiers with [Generated.normalize_minted], plus a same-policy control so
     minted-id churn cannot make the diff vacuous). *)
  in_leg ~leg:cc_leg
    "precondition (cc): narrow_compute_f32 changes normalized emitted C code for bfloat16 matmul \
     (with same-policy control)" (fun label ->
      let probe_name = "sgsg_probe_narrow" in
      let emit_normalized policy =
        Test_utils.with_policy (fun _ -> policy) @@ fun () ->
        with_auto_ctx @@ fun ctx ->
        Ir.Kernel_code_cache.with_cold_caches (fun () ->
            Generated.arm probe_name;
            let cctx, _ = Context.compile ~name:probe_name ctx comp_narrow Ir.Indexing.Empty in
            Context.release cctx;
            Generated.normalize_minted ~facts:(Context.backend_facts ctx)
              (Generated.read probe_name))
      in
      let src_a1 = emit_normalized policy_a in
      let src_a2 = emit_normalized policy_a in
      let src_b = emit_normalized policy_b in
      p label
        (String.is_substring src_a1 ~substring:probe_name
        && String.is_substring src_b ~substring:probe_name
        && String.equal src_a1 src_a2
        && not (String.equal src_a1 src_b)));

  (* === Section 2: Clean controls + non-regime / Search_shaping controls === *)
  Scripted_search.clear_cache_dir cache_dir;
  let clean_sched_1, ios_cs1, _, id_cs1, rep_cs1 =
    run_tune_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) comp_replay
  in
  let warm_sched_1, ios_ws1, _, id_ws1, rep_ws1 =
    run_tune_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) comp_replay
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_cs1 && id_ws1)
    (schedule_stores ios_cs1 @ schedule_lookups ios_ws1)
    "clean control: unchanged Autotune.tune stores and warm call replays"
    ((match clean_sched_1 with `Ok _ -> true | _ -> false)
    && (match warm_sched_1 with `Ok _ -> true | _ -> false)
    && Option.exists rep_cs1 ~f:(fun r -> not (replayed r))
    && Option.exists rep_ws1 ~f:replayed);

  let neutral_flipped = ref false in
  let neutral_out, ios_neut, _, id_neut, _ =
    run_tune_outcome ~policy:policy_a
      ~measure:(fun _ ->
        if not !neutral_flipped then (
          neutral_flipped := true;
          Utils.with_stated_config [ ("autotune_log", "false") ] (fun () -> ()));
        1.0)
      comp_neutral
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:id_neut (schedule_stores ios_neut)
    "clean control: mid-search Execution_neutral flip succeeds and stores normally"
    (!neutral_flipped
    && (match neutral_out with `Ok _ -> true | _ -> false)
    && has_schedule_store ios_neut);

  (* Search_shaping scope around tune_deferred + compile_deferred outside succeeds. *)
  let search_shaping_deferred_ok =
    Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
    let ok, _ =
      Scripted_search.scripted ~settings:initial_settings
        ~measure:(fun _ -> 1.0)
        (fun () ->
          with_auto_ctx @@ fun ctx ->
          let deferred =
            Utils.with_stated_config
              [ ("autotune_rounds", "0") ]
              (fun () ->
                Autotune.tune_deferred ~beam_width:1 ~repeats:1 ~cache_dir:"" ctx comp_deferred
                  Ir.Indexing.Empty)
          in
          let child, _ = Autotune.compile_deferred deferred in
          Context.release child;
          true)
    in
    ok
  in
  p "clean control: Search_shaping scope exit between tune_deferred and compile_deferred succeeds"
    search_shaping_deferred_ok;

  (* Clean placement controls (two shapes so placement store ledger has >= 2 keyed producers). *)
  let clean_p1, ios_cp1, _, id_cp1, _ =
    run_placements_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) c comp_place_1
  in
  let warm_p1, ios_wp1, _, id_wp1, ship_wp1 =
    run_placements_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) c comp_place_1
  in
  let clean_p2, ios_cp2, _, id_cp2, _ =
    run_placements_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) c2 comp_place_2
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_cp1 && id_wp1)
    (placement_stores ios_cp1 @ placement_lookups ios_wp1)
    "clean control: unchanged Train.tune_placements stores and warm call replays"
    ((match clean_p1 with `Ok _ -> true | _ -> false)
    && (match warm_p1 with `Ok _ -> true | _ -> false)
    && Option.exists ship_wp1 ~f:(fun s -> s.Train.ship_replayed));
  Cache_plant.unless_unkeyed ~identity:(id_cp1 && id_cp2)
    "clean control: both keyed placement runs succeeded and attempted a placement store"
    ((match clean_p1 with `Ok _ -> true | _ -> false)
    && (match clean_p2 with `Ok _ -> true | _ -> false)
    && has_placement_store ios_cp1 && has_placement_store ios_cp2);

  let schedule_store_ledger = Cache_plant.store_ledger () in
  List.iter
    [
      { Cache_plant.keyed = id_cs1; ios = schedule_stores ios_cs1 };
      { Cache_plant.keyed = id_neut; ios = schedule_stores ios_neut };
      { Cache_plant.keyed = id_cp1; ios = schedule_stores ios_cp1 };
      { Cache_plant.keyed = id_cp2; ios = schedule_stores ios_cp2 };
    ]
    ~f:(Cache_plant.charge schedule_store_ledger ~dir:cache_dir ~bound:1);
  Cache_plant.judge_stores schedule_store_ledger ~dir:cache_dir
    "clean controls: not every schedule store attempted was refused";
  let placement_store_ledger = Cache_plant.store_ledger () in
  List.iter
    [
      { Cache_plant.keyed = id_cp1; ios = placement_stores ios_cp1 };
      { Cache_plant.keyed = id_cp2; ios = placement_stores ios_cp2 };
    ]
    ~f:(Cache_plant.charge placement_store_ledger ~dir:cache_dir ~bound:1);
  Cache_plant.judge_stores placement_store_ledger ~dir:cache_dir
    "clean controls: not every placement store attempted was refused";

  (* === Window 1: Cache replay (policy A -> B -> A inside compile_lowered_outcome) === *)
  let w1_fired = ref false in
  let w1_out, w1_ios, w1_windows, w1_id, _ =
    with_ref compile_lowered_hook
      (fun prov _candidate run ->
        match prov with
        | SO.Cache_replay ->
            w1_fired := true;
            Test_utils.with_policy (fun _ -> policy_b) run
        | SO.Candidate | SO.Advisory | SO.User_schedule -> run ())
      (fun () ->
        run_tune_outcome ~tune:Hooked_autotune.tune ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          comp_replay)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_cs1 && w1_id)
    (schedule_stores ios_cs1 @ schedule_lookups w1_ios)
    "window 1 (cache replay): policy A -> B -> A during replay compile refuses with \
     Settings_changed and stores nothing"
    (!w1_fired && has_schedule_lookup w1_ios && List.is_empty w1_windows
    && (not (has_schedule_store w1_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w1_out);

  (* === Window 2: Pinned replay (strict refusal under autotune_pin_dir) === *)
  Scripted_search.clear_cache_dir pin_cache_dir;
  let pin_seed_out, ios_pin_seed, _, id_pin_seed, _ =
    run_tune_outcome ~cache_dir:""
      ~extra_settings:[ ("autotune_pin_dir", pin_cache_dir) ]
      ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      comp_pin_replay
  in
  let w2_fired = ref false in
  let w2_out, w2_ios, w2_windows, w2_id, _ =
    with_ref compile_lowered_hook
      (fun prov _candidate run ->
        match prov with
        | SO.Cache_replay ->
            w2_fired := true;
            Test_utils.with_policy (fun _ -> policy_b) run
        | SO.Candidate | SO.Advisory | SO.User_schedule -> run ())
      (fun () ->
        run_tune_outcome ~tune:Hooked_autotune.tune ~cache_dir:""
          ~extra_settings:[ ("autotune_pin_dir", pin_cache_dir) ]
          ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          comp_pin_replay)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_pin_seed && w2_id)
    (schedule_stores ios_pin_seed @ schedule_lookups w2_ios)
    "window 2 (pinned replay): policy A -> B -> A during pinned replay refuses with \
     Settings_changed without searching over the pin"
    ((match pin_seed_out with `Ok _ -> true | _ -> false)
    && !w2_fired && has_schedule_lookup w2_ios && List.is_empty w2_windows
    && (not (has_schedule_store w2_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w2_out);

  (* === Window 3: Pre-search buffer_aliasing (timing_identity) & cc_grid_min_updates (limits)
     === *)
  Scripted_search.clear_cache_dir cache_dir;
  let w3a_fired = ref false in
  let w3a_out, w3a_ios, _, w3a_id, _ =
    with_ref timing_identity_hook
      (fun () ->
        if not !w3a_fired then (
          w3a_fired := true;
          Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ())))
      (fun () ->
        run_tune_outcome ~tune:Hooked_autotune.tune ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          comp_pre_search)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w3a_id (schedule_lookups w3a_ios)
    "window 3a (before search, buffer_aliasing): A -> B -> A in timing_identity refuses and stores \
     nothing"
    (!w3a_fired && has_schedule_lookup w3a_ios
    && (not (has_schedule_store w3a_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w3a_out);

  let w3b_fired = ref false in
  let w3b_out, w3b_ios, _, w3b_id, _ =
    with_ref hardware_limits_hook
      (fun () ->
        if not !w3b_fired then (
          w3b_fired := true;
          Utils.with_stated_config [ ("cc_grid_min_updates", "4096") ] (fun () -> ())))
      (fun () ->
        run_tune_outcome ~tune:Hooked_autotune.tune ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          comp_pre_search)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w3b_id (schedule_lookups w3b_ios)
    "window 3b (before search, hardware_limits): cc_grid_min_updates A -> B -> A refuses and \
     stores nothing"
    (!w3b_fired && has_schedule_lookup w3b_ios
    && (not (has_schedule_store w3b_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w3b_out);

  (* === Window 4: Mid-search A -> B -> A (policy with B-compiled winner + keyed buffer_aliasing)
     === *)
  Scripted_search.clear_cache_dir cache_dir;
  let w4_b_candidates : string list ref = ref [] in
  let w4_scripted_winner : string option ref = ref None in
  let w4_flipped = ref false in
  let w4_restored = ref false in
  let (w4_out, w4_ios, w4_windows, w4_id, w4_rep), w4_created, w4_released =
    counted "window 4a" @@ fun () ->
    with_ref compile_lowered_hook
      (fun _prov candidate run ->
        if Numerics.equal (Numerics.get ()) policy_b then
          Option.iter candidate ~f:(fun lbl -> w4_b_candidates := lbl :: !w4_b_candidates);
        run ())
      (fun () ->
        run_tune_outcome ~tune:Hooked_autotune.tune ~beam_width:2 ~rounds:1 ~policy:policy_a
          ~measure:(fun w ->
            if w.Scripted_search.ordinal = 1 && not !w4_flipped then (
              w4_flipped := true;
              Numerics.set_policy policy_b;
              10.0)
            else if w.Scripted_search.ordinal = 2 && !w4_flipped && not !w4_restored then (
              (* This candidate compiled under policy_b; script it to win, then restore policy_a. *)
              w4_restored := true;
              w4_scripted_winner := Some w.Scripted_search.label;
              Numerics.set_policy policy_a;
              0.1)
            else 10.0)
          comp_narrow)
  in
  let w4_winner_compiled_under_b =
    Option.exists !w4_scripted_winner ~f:(fun lbl ->
        List.mem !w4_b_candidates lbl ~equal:String.equal)
  in
  let w4_stores = schedule_stores w4_ios in
  let w4_persisted_entries =
    List.filter_map w4_stores ~f:(fun io ->
        Option.map (SC.lookup ~dir:cache_dir ~key:(Some io.SC.key)) ~f:(fun entry ->
            (io.SC.key, entry)))
  in
  if not (List.is_empty w4_persisted_entries) then
    Test_utils.with_policy
      (fun _ -> policy_a)
      (fun () ->
        let tag_a = SC.numerics_tag () in
        let rep_winner =
          Option.value_map w4_rep ~default:"<none>" ~f:(fun r -> r.Autotune.best_label)
        in
        let scripted_lbl = Option.value !w4_scripted_winner ~default:"<none>" in
        List.iter w4_persisted_entries ~f:(fun (key, (entry : SC.entry)) ->
            Stdio.eprintf
              "window 4a persisted entry (not part of the golden): key=%s entry.numerics=%s \
               policy_a_tag=%s best_ms=%.4f saved_ops=%d scripted_winner=%s report_winner=%s\n\
               %!"
              key entry.SC.numerics tag_a entry.SC.best_ms (List.length entry.SC.saved) scripted_lbl
              rep_winner));
  Cache_plant.unless_unkeyed_or_refused ~identity:w4_id (schedule_lookups w4_ios)
    "window 4a (search policy A -> B -> A): B-compiled candidate won, policy restored, refuses \
     with Settings_changed and balanced contexts"
    (has_schedule_lookup w4_ios && !w4_flipped && !w4_restored && w4_winner_compiled_under_b
    && List.length w4_windows >= 2
    && w4_created > 0 && w4_created = w4_released
    && is_settings_changed ~expected_op:"Autotune.tune" w4_out);
  Cache_plant.unless_unkeyed_or_refused ~identity:w4_id (schedule_lookups w4_ios)
    "window 4a (search policy A -> B -> A): no schedule entry persisted under policy A"
    ((not (has_schedule_store w4_ios)) && List.is_empty w4_persisted_entries);

  Scripted_search.clear_cache_dir cache_dir;
  let w4b_flipped = ref false in
  let w4b_out, w4b_ios, w4b_windows, w4b_id, _ =
    run_tune_outcome ~beam_width:2 ~rounds:1 ~policy:policy_a
      ~measure:(fun _ ->
        if not !w4b_flipped then (
          w4b_flipped := true;
          Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ()));
        1.0)
      comp_narrow_keyed
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w4b_id (schedule_lookups w4b_ios)
    "window 4b (search keyed state_config A -> B -> A): buffer_aliasing refuses and stores nothing"
    (has_schedule_lookup w4b_ios && !w4b_flipped
    && (not (List.is_empty w4b_windows))
    && (not (has_schedule_store w4b_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w4b_out);

  (* === Window 5: Pin publication (Autotune_before_winner_replay flip+restore before SC.publish)
     === *)
  Scripted_search.clear_cache_dir pin_cache_dir;
  let w5_fired = ref false in
  let w5_out, w5_ios, w5_windows, w5_id, _ =
    FI.with_callback
      (fun point ->
        if FI.equal_point point FI.Autotune_before_winner_replay && not !w5_fired then (
          w5_fired := true;
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a))
      ~f:(fun () ->
        run_tune_outcome ~cache_dir:""
          ~extra_settings:[ ("autotune_pin_dir", pin_cache_dir) ]
          ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          comp_pin_pub)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w5_id (schedule_lookups w5_ios)
    "window 5 (pin publication): policy A -> B -> A at Autotune_before_winner_replay refuses and \
     publishes nothing"
    (!w5_fired && has_schedule_lookup w5_ios
    && (not (List.is_empty w5_windows))
    && (not (has_schedule_store w5_ios))
    && List.is_empty (SC.entry_keys ~dir:pin_cache_dir)
    && is_settings_changed ~expected_op:"Autotune.tune" w5_out);

  (* === Window 6: Abandonment replay & cold abandonment store === *)
  Scripted_search.clear_cache_dir abandon_cache_dir;
  let abandon_rule = { Autotune.incumbent_steps = [ (1, 1.0) ]; trailing_ratio = 2.0 } in
  let ab_seed_out, ios_ab_seed, _, id_ab_seed, _ =
    run_tune_outcome ~cache_dir:abandon_cache_dir ~beam_width:1 ~rounds:1 ~abandon:abandon_rule
      ~policy:policy_a
      ~measure:(fun _ -> 100.0)
      comp_abandon
  in
  let w6_replay_fired = ref false in
  let w6_replay_out, w6_replay_ios, w6_replay_windows, w6_replay_id, _ =
    FI.with_callback
      (fun point ->
        if FI.equal_point point FI.Schedule_cache_before_replay && not !w6_replay_fired then (
          w6_replay_fired := true;
          Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ())))
      ~f:(fun () ->
        run_tune_outcome ~cache_dir:abandon_cache_dir ~beam_width:1 ~rounds:1 ~abandon:abandon_rule
          ~policy:policy_a
          ~measure:(fun _ -> 100.0)
          comp_abandon)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_ab_seed && w6_replay_id)
    (abandonment_stores ios_ab_seed @ abandonment_lookups w6_replay_ios)
    "window 6a (abandonment replay): buffer_aliasing A -> B -> A at lookup refuses instead of \
     Search_abandoned"
    ((match ab_seed_out with `Abandoned -> true | _ -> false)
    && !w6_replay_fired
    && has_abandonment_lookup w6_replay_ios
    && List.is_empty w6_replay_windows
    && (not (has_abandonment_store w6_replay_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w6_replay_out);

  Scripted_search.clear_cache_dir abandon_cache_dir;
  let w6_cold_flipped = ref false in
  let w6_cold_out, w6_cold_ios, w6_cold_windows, w6_cold_id, _ =
    run_tune_outcome ~cache_dir:abandon_cache_dir ~beam_width:1 ~rounds:1 ~abandon:abandon_rule
      ~policy:policy_a
      ~measure:(fun _ ->
        if not !w6_cold_flipped then (
          w6_cold_flipped := true;
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a);
        100.0)
      comp_abandon
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w6_cold_id (abandonment_lookups w6_cold_ios)
    "window 6b (cold abandonment): policy A -> B -> A during abandoning search refuses and stores \
     no abandonment entry"
    (!w6_cold_flipped
    && has_abandonment_lookup w6_cold_ios
    && (not (List.is_empty w6_cold_windows))
    && (not (has_abandonment_store w6_cold_ios))
    && is_settings_changed ~expected_op:"Autotune.tune" w6_cold_out);

  (* === Window 7: Train.tune_placements between arms & intra-arm === *)
  (* 7a: between arms (report after arm A) — keyed autotune_timing A -> B -> A *)
  Scripted_search.clear_cache_dir cache_dir;
  let w7a_reports = ref 0 and w7a_on_ship = ref false in
  let w7a_out, w7a_ios, _, w7a_id, _ =
    run_placements_outcome ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~report:(fun _ ->
        Int.incr w7a_reports;
        if !w7a_reports = 1 then
          Utils.with_stated_config [ ("autotune_timing", "isolated") ] (fun () -> ()))
      ~on_ship:(fun _ -> w7a_on_ship := true)
      c comp_place_1
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w7a_id (placement_lookups w7a_ios)
    "window 7a (placement between arms, keyed): autotune_timing A -> B -> A in arm A report \
     refuses with no placement store and no on_ship"
    (!w7a_reports = 1 && (not !w7a_on_ship) && has_placement_lookup w7a_ios
    && (not (has_placement_store w7a_ios))
    && is_settings_changed ~expected_op:"Train.tune_placements" w7a_out);

  (* 7b: between arms (report after arm A) — policy A -> B -> A *)
  Scripted_search.clear_cache_dir cache_dir;
  let w7b_reports = ref 0 and w7b_on_ship = ref false in
  let w7b_out, w7b_ios, _, w7b_id, _ =
    run_placements_outcome ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~report:(fun _ ->
        Int.incr w7b_reports;
        if !w7b_reports = 1 then (
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a))
      ~on_ship:(fun _ -> w7b_on_ship := true)
      c comp_place_1
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w7b_id (placement_lookups w7b_ios)
    "window 7b (placement between arms, policy): policy A -> B -> A in arm A report refuses with \
     no placement store and no on_ship"
    (!w7b_reports = 1 && (not !w7b_on_ship) && has_placement_lookup w7b_ios
    && (not (has_placement_store w7b_ios))
    && is_settings_changed ~expected_op:"Train.tune_placements" w7b_out);

  (* 7c: intra-arm policy A -> B -> A during arm A — zero stores of ANY kind, propagates through
     contain *)
  Scripted_search.clear_cache_dir cache_dir;
  let w7c_flipped = ref false and w7c_on_ship = ref false in
  let w7c_out, w7c_ios, w7c_windows, w7c_id, _ =
    run_placements_outcome ~policy:policy_a
      ~measure:(fun _ ->
        if not !w7c_flipped then (
          w7c_flipped := true;
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a);
        1.0)
      ~on_ship:(fun _ -> w7c_on_ship := true)
      c comp_place_1
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w7c_id
    (placement_lookups w7c_ios @ schedule_lookups w7c_ios)
    "window 7c (placement intra-arm, policy): A -> B -> A inside arm A propagates through contain \
     with zero stores of any kind"
    (!w7c_flipped && (not !w7c_on_ship) && has_placement_lookup w7c_ios
    && (not (List.is_empty w7c_windows))
    && (not (has_any_store w7c_ios))
    && is_settings_changed ~expected_op:"Autotune.tune_deferred" w7c_out);

  (* 7d: intra-arm keyed buffer_aliasing A -> B -> A during arm A — zero stores of ANY kind *)
  Scripted_search.clear_cache_dir cache_dir;
  let w7d_flipped = ref false and w7d_on_ship = ref false in
  let w7d_out, w7d_ios, w7d_windows, w7d_id, _ =
    run_placements_outcome ~policy:policy_a
      ~measure:(fun _ ->
        if not !w7d_flipped then (
          w7d_flipped := true;
          Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ()));
        1.0)
      ~on_ship:(fun _ -> w7d_on_ship := true)
      c comp_place_1
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w7d_id
    (placement_lookups w7d_ios @ schedule_lookups w7d_ios)
    "window 7d (placement intra-arm, keyed): buffer_aliasing A -> B -> A inside arm A propagates \
     through contain with zero stores of any kind"
    (!w7d_flipped && (not !w7d_on_ship) && has_placement_lookup w7d_ios
    && (not (List.is_empty w7d_windows))
    && (not (has_any_store w7d_ios))
    && is_settings_changed ~expected_op:"Autotune.tune_deferred" w7d_out);

  (* === Window 8: Post-report pre-compile, placement replay, and memoized compile_deferred === *)
  (* 8a: flip+restore in arm B's report callback (after both arms finished, before compile_deferred/deliver) *)
  Scripted_search.clear_cache_dir cache_dir;
  let w8a_reports = ref 0 and w8a_on_ship = ref false in
  let w8a_out, w8a_ios, _, w8a_id, _ =
    run_placements_outcome ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~report:(fun _ ->
        Int.incr w8a_reports;
        if !w8a_reports = 2 then (
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a))
      ~on_ship:(fun _ -> w8a_on_ship := true)
      c comp_place_1
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w8a_id (placement_lookups w8a_ios)
    "window 8a (placement post-report pre-compile): policy A -> B -> A in arm B report refuses \
     before on_ship with zero placement stores"
    (!w8a_reports = 2 && (not !w8a_on_ship) && has_placement_lookup w8a_ios
    && (not (has_placement_store w8a_ios))
    &&
    match w8a_out with
    | `Settings_changed (op, s, o) ->
        (String.equal op "Autotune.tune_deferred" || String.equal op "Train.tune_placements")
        && o > s
    | `Ok _ | `Abandoned -> false);

  (* 8b: warm placement replay with keyed flip+restore at FI.Schedule_cache_before_replay *)
  Scripted_search.clear_cache_dir cache_dir;
  let w8b_seed, ios_w8b_seed, _, id_w8b_seed, _ =
    run_placements_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) c comp_place_1
  in
  let w8b_fired = ref false and w8b_on_ship = ref false in
  let w8b_out, w8b_ios, _, w8b_id, _ =
    FI.with_callback
      (fun point ->
        if FI.equal_point point FI.Schedule_cache_before_replay && not !w8b_fired then (
          w8b_fired := true;
          Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ())))
      ~f:(fun () ->
        run_placements_outcome ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          ~on_ship:(fun _ -> w8b_on_ship := true)
          c comp_place_1)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_w8b_seed && w8b_id)
    (placement_stores ios_w8b_seed @ placement_lookups w8b_ios)
    "window 8b (placement replay): buffer_aliasing A -> B -> A at placement lookup refuses before \
     on_ship"
    ((match w8b_seed with `Ok _ -> true | _ -> false)
    && !w8b_fired && (not !w8b_on_ship) && has_placement_lookup w8b_ios
    && (not (has_placement_store w8b_ios))
    && is_settings_changed ~expected_op:"Train.tune_placements" w8b_out);

  (* 8c: memoized compile_deferred refusal after keyed scope exit (both search and cache-hit
     relink) *)
  let check_deferred_memoized ~cache_dir =
    Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
    with_auto_ctx @@ fun ctx ->
    let id = Option.is_some (Context.timing_identity ctx) in
    let rep = ref None in
    let (deferred, _), ios =
      SC.recording_cache_io (fun () ->
          Scripted_search.scripted ~settings:initial_settings
            ~measure:(fun _ -> 1.0)
            (fun () ->
              Autotune.tune_deferred ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                ~report:(fun r -> rep := Some r)
                ctx comp_deferred Ir.Indexing.Empty))
    in
    (* Scope exit above restored [buffer_aliasing] and [autotune_timing], advancing generation. *)
    let attempt () =
      match Autotune.compile_deferred deferred with
      | child, _ ->
          Context.release child;
          `Ok ()
      | exception Utils.Settings_changed { operation; started_at; observed_at } ->
          `Settings_changed (operation, started_at, observed_at)
    in
    let first = attempt () in
    let second = attempt () in
    ( id,
      ios,
      !rep,
      is_settings_changed ~expected_op:"Autotune.tune_deferred" first
      && is_settings_changed ~expected_op:"Autotune.tune_deferred" second )
  in
  let _, _, _, w8c_ok = check_deferred_memoized ~cache_dir:"" in
  p
    "window 8c (deferred compile): keyed scope exit before compile_deferred refuses and memoizes \
     failure on repeat call"
    w8c_ok;
  (* Warm cache hit -> deferred relink refusal *)
  Scripted_search.clear_cache_dir cache_dir;
  let rel_seed_out, ios_rel_seed, _, id_rel_seed, _ =
    run_tune_outcome ~rounds:0 ~policy:policy_a ~measure:(fun _ -> 1.0) comp_deferred
  in
  let id_rel_warm, ios_rel_warm, rep_rel_warm, w8d_ok = check_deferred_memoized ~cache_dir in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_rel_seed && id_rel_warm)
    (schedule_stores ios_rel_seed @ schedule_lookups ios_rel_warm)
    "window 8d (deferred relink): confirmed Cache_replay followed by keyed scope exit refuses and \
     memoizes failure"
    ((match rel_seed_out with `Ok _ -> true | _ -> false)
    && has_schedule_lookup ios_rel_warm
    && Option.exists rep_rel_warm ~f:replayed
    && w8d_ok);

  (* 8e: warm placement replay where [report] flips+restores policy AFTER compilation, exercising
     [Train.tune_placements]'s [deliver] guard and [Context.release (fst compiled)] *)
  Scripted_search.clear_cache_dir cache_dir;
  let w8e_seed, ios_w8e_seed, _, id_w8e_seed, _ =
    run_placements_outcome ~policy:policy_a ~measure:(fun _ -> 1.0) c comp_place_1
  in
  let w8e_report_replayed = ref false and w8e_on_ship = ref false in
  let (w8e_out, w8e_ios, _, w8e_id, _), w8e_created, w8e_released =
    counted "window 8e" @@ fun () ->
    run_placements_outcome ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~report:(fun r ->
        if replayed r && not !w8e_report_replayed then (
          w8e_report_replayed := true;
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a))
      ~on_ship:(fun _ -> w8e_on_ship := true)
      c comp_place_1
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_w8e_seed && w8e_id)
    (placement_stores ios_w8e_seed @ placement_lookups w8e_ios)
    "window 8e (placement deliver release): warm replay report flip+restore refuses before on_ship \
     with balanced contexts"
    ((match w8e_seed with `Ok _ -> true | _ -> false)
    && !w8e_report_replayed && (not !w8e_on_ship) && has_placement_lookup w8e_ios
    && (not (has_placement_store w8e_ios))
    && w8e_created > 0 && w8e_created = w8e_released
    && is_settings_changed ~expected_op:"Train.tune_placements" w8e_out);

  (* 8f: deferred relink with flip+restore DURING [D.link_outcome] inside a stable settings scope,
     exercising [relink]'s post-link [check_or_release] and [release_quietly] *)
  Scripted_search.clear_cache_dir cache_dir;
  let w8f_seed, ios_w8f_seed, _, id_w8f_seed, _ =
    run_tune_outcome ~rounds:0 ~policy:policy_a ~measure:(fun _ -> 1.0) comp_deferred
  in
  let w8f_link_fired = ref false in
  let (w8f_id, ios_w8f_warm, rep_w8f_warm, w8f_first, w8f_second), w8f_created, w8f_released =
    Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
    with_auto_ctx @@ fun ctx ->
    let id = Option.is_some (Context.timing_identity ctx) in
    let rep = ref None in
    Utils.with_stated_config initial_settings @@ fun () ->
    let (deferred, _), ios =
      SC.recording_cache_io (fun () ->
          Scripted_search.scripted
            ~measure:(fun _ -> 1.0)
            (fun () ->
              Hooked_autotune.tune_deferred ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                ~report:(fun r -> rep := Some r)
                ctx comp_deferred Ir.Indexing.Empty))
    in
    let attempt () =
      match Hooked_autotune.compile_deferred deferred with
      | child, _ ->
          Context.release child;
          `Ok ()
      | exception Utils.Settings_changed { operation; started_at; observed_at } ->
          `Settings_changed (operation, started_at, observed_at)
    in
    let (first, second), created, released =
      counted "window 8f" @@ fun () ->
      with_ref link_outcome_hook
        (fun prov run ->
          let res = run () in
          (match prov with
          | SO.Cache_replay when not !w8f_link_fired ->
              w8f_link_fired := true;
              Numerics.set_policy policy_b;
              Numerics.set_policy policy_a
          | _ -> ());
          res)
        (fun () ->
          let first = attempt () in
          let second = attempt () in
          (first, second))
    in
    ((id, ios, !rep, first, second), created, released)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(id_w8f_seed && w8f_id)
    (schedule_stores ios_w8f_seed @ schedule_lookups ios_w8f_warm)
    "window 8f (deferred relink post-link release): flip+restore during D.link_outcome refuses, \
     memoizes, and releases linked context"
    ((match w8f_seed with `Ok _ -> true | _ -> false)
    && has_schedule_lookup ios_w8f_warm
    && Option.exists rep_w8f_warm ~f:replayed
    && !w8f_link_fired && w8f_created > 0 && w8f_created = w8f_released
    && is_settings_changed ~expected_op:"Autotune.tune_deferred" w8f_first
    && is_settings_changed ~expected_op:"Autotune.tune_deferred" w8f_second);

  (* === Window 9: Searchless and lineage-refused untuned fallback paths === *)
  let run_fallback_tune ?(tune = Hooked_autotune.tune) ?(search = false) ?(cache_dir = cache_dir)
      ?timing_ctx comp =
    let reports = ref [] in
    let (out, ios, id), created, released =
      counted "window 9" @@ fun () ->
      Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
      with_auto_ctx @@ fun ctx ->
      let id = Option.is_some (Context.timing_identity ctx) in
      let out, ios =
        Utils.with_stated_config initial_settings @@ fun () ->
        SC.recording_cache_io (fun () ->
            match
              tune ~search ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir ?timing_ctx
                ~report:(fun r -> reports := r :: !reports)
                ctx comp Ir.Indexing.Empty
            with
            | child, _ ->
                Context.release child;
                `Ok ()
            | exception Utils.Settings_changed { operation; started_at; observed_at } ->
                `Settings_changed (operation, started_at, observed_at))
      in
      (out, ios, id)
    in
    (out, ios, id, List.rev !reports, created, released)
  in
  (* 9a: refused dangling-Swap replay with search:false + policy flip+restore at lookup *)
  Scripted_search.clear_cache_dir cache_dir;
  let comp_fb_refused = named "sgsg_fb_refused" (Train.forward c) in
  let w9a_plant_ios, w9a_plant_id =
    Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
    Utils.with_stated_config initial_settings @@ fun () ->
    with_auto_ctx @@ fun ctx ->
    let timing_identity = Context.timing_identity ctx in
    let limits = Context.hardware_limits ctx in
    let capabilities = Context.codegen_capabilities ctx in
    let facts = Context.backend_facts ctx in
    let backend = Context.backend_name ctx in
    let canon = ref None in
    let cctx, _ =
      Context.compile ~name:"sgsg_fb_refused_plant"
        ~lowered_transform:(fun opt ->
          canon := Some (SC.canonicalize ~static_indices:[] opt);
          [ opt ])
        ctx comp_fb_refused Ir.Indexing.Empty
    in
    Context.release cctx;
    let dangling = [ SC.Swap { outer = SC.Minted (0, SC.Split_outer); inner = SC.Base 0 } ] in
    let ios =
      Cache_plant.plant ~saved:dangling ~cache_dir ~backend ~facts ~timing_identity ~limits
        ~capabilities
        (Option.value_exn ~here:[%here] !canon)
    in
    (ios, Option.is_some timing_identity)
  in
  let w9a_fired = ref false in
  let w9a_out, w9a_ios, w9a_id, w9a_reports, w9a_created, w9a_released =
    FI.with_callback
      (fun point ->
        if FI.equal_point point FI.Schedule_cache_before_replay && not !w9a_fired then (
          w9a_fired := true;
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a))
      ~f:(fun () -> run_fallback_tune ~search:false ~cache_dir comp_fb_refused)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:(w9a_plant_id && w9a_id)
    (schedule_stores w9a_plant_ios @ schedule_lookups w9a_ios)
    "window 9a (refused replay, search:false): policy A -> B -> A at lookup refuses fallback with \
     one Pre_search_failure report and balanced contexts"
    (!w9a_fired && has_schedule_lookup w9a_ios
    && (not (has_schedule_store w9a_ios))
    && List.length w9a_reports = 1
    && is_pre_search_failure (List.hd w9a_reports)
    && w9a_created > 0 && w9a_created = w9a_released
    && is_settings_changed ~expected_op:"Autotune.tune" w9a_out);

  (* 9b: cache miss with search:false + explicit empty cache_dir + timing_identity flip+restore *)
  Scripted_search.clear_cache_dir cache_dir;
  let w9b_fired = ref false in
  let w9b_out, w9b_ios, w9b_id, w9b_reports, w9b_created, w9b_released =
    with_ref timing_identity_hook
      (fun () ->
        if not !w9b_fired then (
          w9b_fired := true;
          Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ())))
      (fun () -> run_fallback_tune ~search:false ~cache_dir comp_pre_search)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w9b_id (schedule_lookups w9b_ios)
    "window 9b (cache miss, search:false): buffer_aliasing A -> B -> A in timing_identity refuses \
     fallback with one Pre_search_failure report and balanced contexts"
    (!w9b_fired
    && (not (has_schedule_store w9b_ios))
    && List.length w9b_reports = 1
    && is_pre_search_failure (List.hd w9b_reports)
    && w9b_created > 0 && w9b_created = w9b_released
    && is_settings_changed ~expected_op:"Autotune.tune" w9b_out);

  (* 9c: lineage refusal (materialized timing_ctx vs default virtual caller) + timing_identity
     flip+restore in direct tune *)
  let%op lin_mid = a + b in
  let%op lin_out = relu lin_mid in
  let comp_lin = named "sgsg_lineage_refusal" (Train.forward lin_out) in
  let w9c_differs, w9c_fired, w9c_out, w9c_ios, w9c_id, w9c_reports, w9c_created, w9c_released =
    let tctx = Context.decide_materialized (Context.auto ()) [ lin_mid.Tensor.value ] in
    Exn.protect
      ~finally:(fun () -> Context.release tctx)
      ~f:(fun () ->
        let differs =
          with_auto_ctx @@ fun ctx ->
          not
            (String.equal
               (Train.placement_outcome_digest ctx lin_out comp_lin Ir.Indexing.Empty SC.Default)
               (Train.placement_outcome_digest ~timing_ctx:tctx ctx lin_out comp_lin
                  Ir.Indexing.Empty SC.Default))
        in
        let fired = ref false in
        let out, ios, id, reports, created, released =
          with_ref timing_identity_hook
            (fun () ->
              if not !fired then (
                fired := true;
                Utils.with_stated_config [ ("buffer_aliasing", "true") ] (fun () -> ())))
            (fun () -> run_fallback_tune ~search:true ~cache_dir ~timing_ctx:tctx comp_lin)
        in
        (differs, !fired, out, ios, id, reports, created, released))
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:w9c_id (schedule_lookups w9c_ios)
    "window 9c (lineage refusal, direct tune): buffer_aliasing A -> B -> A in timing_identity \
     refuses untuned fallback with one Pre_search_failure report and balanced contexts"
    (w9c_differs && w9c_fired
    && (not (has_schedule_store w9c_ios))
    && List.length w9c_reports = 1
    && is_pre_search_failure (List.hd w9c_reports)
    && w9c_created > 0 && w9c_created = w9c_released
    && is_settings_changed ~expected_op:"Autotune.tune" w9c_out);

  (* 9d: search:false cache-free path with policy flip+restore DURING [compile_outcome], exercising
     [ships]'s post-compile [check_or_release] *)
  let w9d_fired = ref false in
  let w9d_out, _w9d_ios, _w9d_id, w9d_reports, w9d_created, w9d_released =
    with_ref compile_outcome_hook
      (fun _prov run ->
        let res = run () in
        if not !w9d_fired then (
          w9d_fired := true;
          Numerics.set_policy policy_b;
          Numerics.set_policy policy_a);
        res)
      (fun () -> run_fallback_tune ~search:false ~cache_dir:"" comp_pre_search)
  in
  p
    "window 9d (search:false, cache-free): policy A -> B -> A during untuned compile refuses, \
     emits one Pre_search_failure report, and releases context"
    (!w9d_fired
    && List.length w9d_reports = 1
    && is_pre_search_failure (List.hd w9d_reports)
    && w9d_created > 0 && w9d_created = w9d_released
    && is_settings_changed ~expected_op:"Autotune.tune" w9d_out)
