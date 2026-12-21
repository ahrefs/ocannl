(* gh-ocannl-2875, gh-ocannl-2919: one resolved cache regime per schedule-cache and placement-store
   operation, paired with the settings-generation guard.

   A cache operation uses one resolved [Schedule_cache.regime] for its filename key, its stored
   entry self-description, and its replay guard. Re-evaluating [Schedule_cache.codegen_tag],
   [Schedule_cache.numerics_tag] or [Schedule_cache.objective_tag] between those steps would let a
   configuration or numerics change split the filename key from the entry stored under it, leaving
   an entry that no regime can replay. Since gh-ocannl-2919, mutating a tracked regime-affecting
   setting mid-operation (before or during a search) also refuses the operation with
   [Utils.Settings_changed] rather than storing or shipping across regimes, while a post-compilation
   flip inside [Train.tune_placements]'s [~on_ship] callback still persists consistent initial
   [regime] metadata.

   Note on the codegen key flipped here: [buffer_aliasing] is read per call by
   [Schedule_cache.codegen_tag] on every backend (unlike [cc_grid_min_updates], which is read once
   when [Context.hardware_limits] constructs [limits.codegen_tag]).

   Four legs using [Scripted_search] and [Test_utils.with_policy], with refusal waivers filtered by
   operation and entry kind, absence-of-store-attempt checks kept independent of store refusals, and
   two clean placement recordings so [not_every_store_refused] judges both schedule and placement
   store groups: 0. Pure [Schedule_cache.resolve_regime]: flipping [buffer_aliasing] after
   resolution leaves [SC.cache_key ~regime], [SC.regime_codegen], and [SC.entry_matches_regime]
   agreed on the initial tag. 1. [Autotune.Make] (pre-search codegen flip inside [timing_identity]):
   refuses with [Utils.Settings_changed] and attempts no schedule store. 2. [Autotune.tune]
   (mid-search numerics flip): refuses with [Utils.Settings_changed] and attempts no schedule store.
   3. [Train.tune_placements] (post-compilation [~on_ship] flip): flip [buffer_aliasing],
   [Ir.Numerics.set_policy], and [autotune_timing] after all arms and compilation finish, right
   before [persist]: filename key, stored [placement_entry.{codegen,numerics,objective}], and warm
   replay all agree on the initial regime, alongside a second clean placement recording so both
   schedule and placement store ledgers have two keyed producers. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module SC = Ir.Schedule_cache
module Numerics = Ir.Numerics
module Asgns = Ir.Assignments
module Cache_plant = Test_utils.Cache_plant

let cache_dir = "autotune_cache_regime_agreement"

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let is_store (io : SC.cache_io) = match io.op with SC.Store -> true | SC.Lookup -> false
let is_lookup (io : SC.cache_io) = not (is_store io)
let schedule_stores ios = List.filter (Cache_plant.of_kind `Schedule ios) ~f:is_store
let schedule_lookups ios = List.filter (Cache_plant.of_kind `Schedule ios) ~f:is_lookup
let placement_stores ios = List.filter (Cache_plant.of_kind `Placement ios) ~f:is_store
let placement_lookups ios = List.filter (Cache_plant.of_kind `Placement ios) ~f:is_lookup
let has_schedule_lookup ios = not (List.is_empty (schedule_lookups ios))
let has_schedule_store ios = not (List.is_empty (schedule_stores ios))
let has_placement_store ios = not (List.is_empty (placement_stores ios))

let key_timing_component key =
  (* The Device component is always ["-d"] plus 32 hex chars, immediately followed by ["-t"]. *)
  let len = String.length key in
  let rec find i =
    if i + 36 > len then None
    else if
      Char.equal key.[i] '-'
      && Char.equal key.[i + 1] 'd'
      && Char.equal key.[i + 34] '-'
      && Char.equal key.[i + 35] 't'
      && String.for_all (String.sub key ~pos:(i + 2) ~len:32) ~f:Char.is_hex_digit
    then Some (String.sub key ~pos:(i + 36) ~len:(len - i - 36))
    else find (i + 1)
  in
  find 0

let timing_matches ~facts ~key_timing ~entry_objective =
  match (facts.Ir.Backend_intf.queued_timing, entry_objective) with
  | Queued_deep, "queued" ->
      String.is_prefix key_timing ~prefix:"queued-v"
      && String.length key_timing > String.length "queued-v"
      && String.for_all (String.chop_prefix_exn key_timing ~prefix:"queued-v") ~f:Char.is_digit
  | (Queued_deep | Queued_legacy), _ -> String.equal key_timing entry_objective

let timing_identity_hook : (unit -> unit) ref = ref Fn.id

module Hooked_timing_driver : module type of Autotune.Context_driver = struct
  include Scripted_search.Driver

  let timing_identity ctx =
    !timing_identity_hook ();
    Scripted_search.Driver.timing_identity ctx
end

module Hooked_autotune = Autotune.Make (Hooked_timing_driver)
module Observing = Autotune.Make (Scripted_search.Driver)

let with_timing_identity_hook hook f =
  let prev = !timing_identity_hook in
  timing_identity_hook := hook;
  Exn.protect ~f ~finally:(fun () -> timing_identity_hook := prev)

let with_auto_ctx f =
  let root = Context.auto () in
  Exn.protect ~f:(fun () -> f root) ~finally:(fun () -> Context.release root)

let initial_settings = [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]

let run_search_outcome ?(tune = Observing.tune) ~policy ~measure comp =
  Test_utils.with_policy (fun _ -> policy) @@ fun () ->
  with_auto_ctx @@ fun ctx ->
  let ((outcome, observed), ios), record =
    Scripted_search.scripted ~settings:initial_settings ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            Scripted_search.with_observed_identity (fun () ->
                match
                  tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir ctx comp Ir.Indexing.Empty
                with
                | child, _routine ->
                    Context.release child;
                    `Ok
                | exception Utils.Settings_changed { operation; started_at; observed_at } ->
                    `Settings_changed (operation, started_at, observed_at))))
  in
  let identity = Option.value_exn ~here:[%here] observed in
  (outcome, ios, record.windows, identity)

type placement_run = {
  shipped : Train.shipped;
  windows : (Scripted_search.window * float) list;
  ios : SC.cache_io list;
  identity : bool;
}

let run_placements ?on_ship ~policy ~measure loss comp =
  Test_utils.with_policy (fun _ -> policy) @@ fun () ->
  with_auto_ctx @@ fun ctx ->
  let shipped = ref None and reports = ref [] in
  let ios, record =
    Scripted_search.scripted ~settings:initial_settings ~measure (fun () ->
        let (child, _routine), ios =
          SC.recording_cache_io (fun () ->
              Train.tune_placements ~beam_width:1 ~rounds:1 ~repeats:1 ~inline_flips:0 ~cache_dir
                ~report:(fun r -> reports := r :: !reports)
                ~on_ship:(fun s ->
                  shipped := Some s;
                  Option.iter on_ship ~f:(fun f -> f s))
                ctx loss comp Ir.Indexing.Empty)
        in
        Context.release child;
        ios)
  in
  let shipped = Option.value_exn ~here:[%here] !shipped in
  let identity =
    match shipped.Train.ship_report with
    | Some r -> Option.is_some r.Autotune.timing_identity
    | None -> (
        match !reports with
        | r :: _ -> Option.is_some r.Autotune.timing_identity
        | [] -> failwith "schedule_cache_regime_agreement: tune_placements delivered no report")
  in
  { shipped; windows = record.windows; ios; identity }

let () =
  let base_policy = Numerics.get () in
  let policy_a = { base_policy with Numerics.tf32_matmuls = false } in
  let policy_b = { base_policy with Numerics.tf32_matmuls = true } in
  (* Compute expected codegen tags under [policy_a], matching the runs below: on CUDA,
     [codegen_capabilities_fingerprint] tabulates the MMA arm table, which depends on TF32. *)
  let facts, codegen_off, codegen_on =
    with_auto_ctx @@ fun ctx ->
    let facts = Context.backend_facts ctx in
    let limits = Context.hardware_limits ctx in
    let off, on =
      Test_utils.with_policy
        (fun _ -> policy_a)
        (fun () ->
          let capabilities = Context.codegen_capabilities ctx in
          let off =
            Utils.with_stated_config
              [ ("buffer_aliasing", "false") ]
              (fun () -> SC.codegen_tag ~facts ~limits ~capabilities ())
          in
          let on =
            Utils.with_stated_config
              [ ("buffer_aliasing", "true") ]
              (fun () -> SC.codegen_tag ~facts ~limits ~capabilities ())
          in
          (off, on))
    in
    (facts, off, on)
  in
  let numerics_a = Test_utils.with_policy (fun _ -> policy_a) SC.numerics_tag in
  let numerics_b = Test_utils.with_policy (fun _ -> policy_b) SC.numerics_tag in
  let objective_queued =
    Utils.with_stated_config [ ("autotune_timing", "queued") ] SC.objective_tag
  in
  let objective_isolated =
    Utils.with_stated_config [ ("autotune_timing", "isolated") ] SC.objective_tag
  in
  p "precondition: buffer_aliasing separates Schedule_cache.codegen_tag"
    (not (String.equal codegen_off codegen_on));
  p "precondition: tf32_matmuls separates Schedule_cache.numerics_tag"
    (not (String.equal numerics_a numerics_b));
  p "precondition: autotune_timing separates Schedule_cache.objective_tag"
    (not (String.equal objective_queued objective_isolated));

  let vals8 = [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] in
  let vals8_rev = [| 8.; 7.; 6.; 5.; 4.; 3.; 2.; 1. |] in
  let a = TDSL.ndarray vals8 ~label:[ "scra_a" ] ~output_dims:[ 8 ] () in
  let b = TDSL.ndarray vals8_rev ~label:[ "scra_b" ] ~output_dims:[ 8 ] () in
  let%op c = relu (a + b) in
  let comp_codegen = named "scra_codegen" (Train.forward c) in
  let comp_numerics = named "scra_numerics" (Train.forward c) in
  let comp_placement = named "scra_placement" (Train.forward c) in

  (* A distinct shape for the second clean placement recording so [not_every_store_refused] judges a
     placement-store group of at least two independent attempts in [cache_dir]. *)
  let vals12 = Array.init 12 ~f:(fun i -> Float.of_int (i + 1) *. 0.5) in
  let a2 = TDSL.ndarray vals12 ~label:[ "scra_a2" ] ~output_dims:[ 12 ] () in
  let b2 = TDSL.ndarray vals12 ~label:[ "scra_b2" ] ~output_dims:[ 12 ] () in
  let%op c2 = relu (a2 + b2) in
  let comp_placement_2 = named "scra_placement_2" (Train.forward c2) in

  (* --- Leg 0: Pure Schedule_cache.resolve_regime freezes metadata against later flips --- *)
  let regime_frozen_ok =
    with_auto_ctx @@ fun ctx ->
    let facts = Context.backend_facts ctx in
    let limits = Context.hardware_limits ctx in
    let backend = Context.backend_name ctx in
    let timing_id =
      Some
        { Ir.Backend_intf.device_signature = "scra-synthetic-device"; toolchain_signature = None }
    in
    let canon = ref None in
    let cctx, _ =
      Context.compile
        ~lowered_transform:(fun opt ->
          canon := Some (SC.canonicalize ~static_indices:[] opt);
          [ opt ])
        ctx comp_codegen Ir.Indexing.Empty
    in
    Context.release cctx;
    let canon = Option.value_exn ~here:[%here] !canon in
    Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
    Utils.with_stated_config initial_settings @@ fun () ->
    let capabilities = Context.codegen_capabilities ctx in
    let regime = SC.resolve_regime ~facts ~limits ~capabilities ~backend () in
    Utils.state_config ~key:"buffer_aliasing" ~data:"true";
    Utils.state_config ~key:"autotune_timing" ~data:"isolated";
    Numerics.set_policy policy_b;
    let key =
      Option.value_exn ~here:[%here] (SC.cache_key ~timing_identity:timing_id ~regime canon)
    in
    let entry =
      Cache_plant.entry ~backend:(SC.regime_backend regime) ~numerics:(SC.regime_numerics regime)
        ~codegen:(SC.regime_codegen regime) ~objective:(SC.regime_objective regime)
        ~source_digest:(SC.digest canon) ~best_ms:1.0 ~baseline_ms:2.0 ()
    in
    String.equal (SC.regime_codegen regime) codegen_off
    && String.equal (SC.regime_numerics regime) numerics_a
    && String.equal (SC.regime_objective regime) objective_queued
    && String.is_substring key ~substring:("-c" ^ codegen_off ^ "-")
    && String.is_substring key ~substring:("-n" ^ numerics_a ^ "-")
    && SC.entry_matches_regime regime ~digest:(SC.digest canon) entry
  in
  p "resolve_regime freezes key, entry tags and entry_matches_regime against subsequent flips"
    regime_frozen_ok;

  (* --- Leg 1: Autotune.Make flips buffer_aliasing inside timing_identity (gh-ocannl-2919) --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let cold1_hook_fired = ref false in
  let cold1_outcome, cold1_ios, cold1_windows, cold1_identity =
    with_timing_identity_hook
      (fun () ->
        cold1_hook_fired := true;
        Utils.state_config ~key:"buffer_aliasing" ~data:"true")
      (fun () ->
        run_search_outcome ~tune:Hooked_autotune.tune ~policy:policy_a
          ~measure:(fun _ -> 1.0)
          comp_codegen)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:cold1_identity (schedule_lookups cold1_ios)
    "autotune pre-search codegen flip: hook fired, refuses with Settings_changed, and stores \
     nothing"
    (!cold1_hook_fired && has_schedule_lookup cold1_ios
    && (not (List.is_empty cold1_windows))
    && (not (has_schedule_store cold1_ios))
    &&
    match cold1_outcome with
    | `Settings_changed (op, s, o) -> String.equal op "Autotune.tune" && o > s
    | `Ok -> false);

  (* --- Leg 2: Autotune.tune mid-search numerics flip refuses via settings guard --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let flipped_to_b = ref false in
  let cold2_outcome, cold2_ios, cold2_windows, cold2_identity =
    run_search_outcome ~policy:policy_a
      ~measure:(fun _ ->
        if not !flipped_to_b then (
          flipped_to_b := true;
          Numerics.set_policy policy_b);
        1.0)
      comp_numerics
  in
  (* Require a recorded keyed lookup so caching was active on this run, and waive only on lookup
     refusals -- never store refusals -- so a refused attempted store cannot waive absence of a
     store attempt. *)
  Cache_plant.unless_unkeyed_or_refused ~identity:cold2_identity (schedule_lookups cold2_ios)
    "autotune mid-search numerics flip: keyed lookup ran, refuses with Settings_changed, and no \
     store is attempted"
    (has_schedule_lookup cold2_ios && !flipped_to_b
    && (not (List.is_empty cold2_windows))
    && (not (has_schedule_store cold2_ios))
    &&
    match cold2_outcome with
    | `Settings_changed (op, s, o) -> String.equal op "Autotune.tune" && o > s
    | `Ok -> false);

  (* --- Leg 3: Train.tune_placements post-search on_ship flip + second clean placement store --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let on_ship_fired = ref false in
  let cold3 =
    run_placements ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~on_ship:(fun _ ->
        on_ship_fired := true;
        Utils.state_config ~key:"buffer_aliasing" ~data:"true";
        Utils.state_config ~key:"autotune_timing" ~data:"isolated";
        Numerics.set_policy policy_b)
      c comp_placement
  in
  let leg3_key_and_entry, lookup3_ios =
    SC.recording_cache_io (fun () ->
        match
          List.filter (SC.entry_keys ~dir:cache_dir) ~f:(String.is_prefix ~prefix:"placements-")
        with
        | [ k ] ->
            Option.map (SC.lookup_placements ~dir:cache_dir ~key:(Some k)) ~f:(fun e -> (k, e))
        | _ -> None)
  in
  let warm3 = run_placements ~policy:policy_a ~measure:(fun _ -> 1.0) c comp_placement in
  (* Second clean placement recording in the same [cache_dir] so the placement store group has two
     attempts for [not_every_store_refused]. *)
  let cold3_second = run_placements ~policy:policy_a ~measure:(fun _ -> 1.0) c2 comp_placement_2 in
  Cache_plant.unless_unkeyed_or_refused ~identity:cold3.identity
    (placement_stores cold3.ios @ placement_lookups lookup3_ios)
    "placement store flip: on_ship fired and filename/entry agree on initial codegen tag"
    (!on_ship_fired
    && (not (List.is_empty cold3.windows))
    &&
    match leg3_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.codegen codegen_off
        && String.is_substring key ~substring:("-c" ^ entry.SC.codegen ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity:cold3.identity
    (placement_stores cold3.ios @ placement_lookups lookup3_ios)
    "placement store flip: filename key and stored entry agree on initial numerics tag"
    (match leg3_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.numerics numerics_a
        && String.is_substring key ~substring:("-n" ^ entry.SC.numerics ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity:cold3.identity
    (placement_stores cold3.ios @ placement_lookups lookup3_ios)
    "placement store flip: filename key and stored entry agree on initial objective tag"
    (match leg3_key_and_entry with
    | Some (key, entry) -> (
        String.equal entry.SC.objective objective_queued
        &&
        match key_timing_component key with
        | Some key_timing -> timing_matches ~facts ~key_timing ~entry_objective:entry.SC.objective
        | None -> false)
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(cold3.identity && warm3.identity)
    (placement_stores cold3.ios @ placement_lookups warm3.ios)
    "placement store flip: warm tune_placements replays under the initial regime"
    warm3.shipped.Train.ship_replayed;

  (* Judge schedule and placement stores independently via [Cache_plant.store_ledger], deriving each
     ledger's eligibility from the exact producers charged to it, and require both keyed placement
     runs to attempt a placement store so a dropped singleton group cannot hide behind schedule
     stores. *)
  Cache_plant.unless_unkeyed
    ~identity:(cold3.identity && cold3_second.identity)
    "placement stores: both keyed placement runs attempted a placement store"
    (has_placement_store cold3.ios && has_placement_store cold3_second.ios);
  let schedule_store_ledger = Cache_plant.store_ledger () in
  List.iter
    [
      { Cache_plant.keyed = cold3.identity; ios = schedule_stores cold3.ios };
      { Cache_plant.keyed = cold3_second.identity; ios = schedule_stores cold3_second.ios };
    ]
    ~f:(Cache_plant.charge schedule_store_ledger ~dir:cache_dir ~bound:1);
  Cache_plant.judge_stores schedule_store_ledger ~dir:cache_dir
    "schedule stores: not every schedule store attempted was refused";
  let placement_store_ledger = Cache_plant.store_ledger () in
  List.iter
    [
      { Cache_plant.keyed = cold3.identity; ios = placement_stores cold3.ios };
      { Cache_plant.keyed = cold3_second.identity; ios = placement_stores cold3_second.ios };
    ]
    ~f:(Cache_plant.charge placement_store_ledger ~dir:cache_dir ~bound:1);
  Cache_plant.judge_stores placement_store_ledger ~dir:cache_dir
    "placement stores: not every placement store attempted was refused"
