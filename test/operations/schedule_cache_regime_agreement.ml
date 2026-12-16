(* gh-ocannl-2875: one resolved cache regime per schedule-cache and placement-store operation,
   without cross-regime replay or mixed-regime recording.

   A cache operation uses one resolved [Schedule_cache.regime] for its filename key, its stored
   entry self-description, and its replay guard — and refuses to replay or persist a winner when the
   live configuration or numerics policy drifted from that regime during lookup, compilation, or
   between placement arms.

   Note on the codegen key flipped here: [buffer_aliasing] is read per call by
   [Schedule_cache.codegen_tag] on every backend (unlike [cc_grid_min_updates], which is read once
   when [Context.hardware_limits] constructs [limits.codegen_tag], though live drift detection in
   [Autotune.tune] and [Train.tune_placements] checks [hardware_limits] too).

   Five legs on policy- and aliasing-sensitive computations (a 16x16 matmul and a materialized
   intermediate chain), using [Scripted_search] and [Test_utils.with_policy], each capturing its own
   context's timing identity and scoping refusal waivers to the operations each claim rests on: 1.
   [Autotune.Make] (pre-lookup numerics flip on matmul): flipping TF32 before lookup declines
   cross-policy replay and attempts no schedule store under the drifted regime. 2. [Autotune.Make]
   (pre-search [buffer_aliasing] flip on intermediate chain): flipping [buffer_aliasing] before cold
   search attempts no schedule store (neither a mismatched key vs entry nor a [buffer_aliasing=true]
   winner stored under [buffer_aliasing=false]). 3. [Autotune.tune] (mid-search A -> B -> A numerics
   flip on multi-candidate matmul): switching to TF32 after window 1 and restoring non-TF32 after
   window 2 wins attempts no schedule store. 4. [Train.tune_placements] (post-search [~on_ship] flip
   on intermediate chain): flipping [buffer_aliasing], [Ir.Numerics.set_policy], and
   [autotune_timing] after all arms and compilation finish, right before [persist], stores an entry
   whose filename key, self-described [codegen]/[numerics]/[objective], and warm replay all agree on
   the initial regime. 5. [Train.tune_placements] (between-arms [~report] flip, A -> B -> A, on
   intermediate chain): flipping regime after arm A and restoring after arm B attempts no placement
   store. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module SC = Ir.Schedule_cache
module Numerics = Ir.Numerics
module Asgns = Ir.Assignments
module Cache_plant = Test_utils.Cache_plant

let cache_dir = "autotune_cache_regime_agreement"

let replayed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let has_store_of_kind kind ios =
  List.exists ios ~f:(fun (io : SC.cache_io) ->
      (match io.op with SC.Store -> true | SC.Lookup -> false)
      && String.equal (Cache_plant.store_kind io) kind)

let has_schedule_store ios = has_store_of_kind "schedule" ios
let has_placement_store ios = has_store_of_kind "placement" ios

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

module Hooked_timing_driver = struct
  include Autotune.Context_driver

  let timing_identity ctx =
    !timing_identity_hook ();
    Autotune.Context_driver.timing_identity ctx
end

module Hooked_autotune = Autotune.Make (Hooked_timing_driver)

let with_timing_identity_hook hook f =
  let prev = !timing_identity_hook in
  timing_identity_hook := hook;
  Exn.protect ~f ~finally:(fun () -> timing_identity_hook := prev)

let with_auto_ctx f =
  let root = Context.auto () in
  Exn.protect ~f:(fun () -> f root) ~finally:(fun () -> Context.release root)

let initial_settings = [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]

let run_search ?(tune = Autotune.tune) ?(beam_width = 1) ?(rounds = 1) ~policy ~tag ~measure comp =
  Test_utils.with_policy (fun _ -> policy) @@ fun () ->
  with_auto_ctx @@ fun ctx ->
  Scripted_search.search ~settings:initial_settings ~ctx ~cache_dir ~beam_width ~rounds ~tune ~tag
    ~measure comp

type placement_run = {
  shipped : Train.shipped;
  reports : Autotune.report list;
  windows : (Scripted_search.window * float) list;
  ios : SC.cache_io list;
  identity : bool;
}

let run_placements ?on_ship ?report ~policy ~measure loss comp =
  Test_utils.with_policy (fun _ -> policy) @@ fun () ->
  with_auto_ctx @@ fun ctx ->
  let identity = Option.is_some (Context.timing_identity ctx) in
  let shipped = ref None and reports = ref [] in
  let ios, record =
    Scripted_search.scripted ~settings:initial_settings ~measure (fun () ->
        let (child, _routine), ios =
          SC.recording_cache_io (fun () ->
              Train.tune_placements ~beam_width:1 ~rounds:1 ~repeats:1 ~inline_flips:0 ~cache_dir
                ~report:(fun r ->
                  reports := r :: !reports;
                  Option.iter report ~f:(fun f -> f r))
                ~on_ship:(fun s ->
                  shipped := Some s;
                  Option.iter on_ship ~f:(fun f -> f s))
                ctx loss comp Ir.Indexing.Empty)
        in
        Context.release child;
        ios)
  in
  {
    shipped = Option.value_exn ~here:[%here] !shipped;
    reports = List.rev !reports;
    windows = record.windows;
    ios;
    identity;
  }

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

  (* Policy-sensitive 16x16 matmul (CUDA TF32 arm; multiple schedule candidates on cc and GPU). *)
  let n = 16 in
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:11 ~offset:(-4.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "scra_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "scra_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let comp_matmul_lookup = named "scra_matmul_lookup" (Train.forward mc) in
  let comp_matmul_aba = named "scra_matmul_aba" (Train.forward mc) in

  (* Forward chain with materialized unobservable intermediates (h1, h2 each read twice, exceeding
     default virtualize_max_visits): discriminates [buffer_aliasing] and gives [tune_placements]
     embedded intermediates. *)
  let chain_vals = Array.init 16 ~f:(fun i -> Float.of_int (i + 1) *. 0.25) in
  let ca = TDSL.ndarray chain_vals ~label:[ "scra_ca" ] ~output_dims:[ 16 ] () in
  let cb = TDSL.ndarray chain_vals ~label:[ "scra_cb" ] ~output_dims:[ 16 ] () in
  let%op ch1 = relu (ca + cb) in
  let%op ch2 = relu (ch1 + ch1) in
  let%op cout = relu (ch2 + ch2) in
  let comp_chain_codegen = named "scra_chain_codegen" (Train.forward cout) in
  let comp_chain_on_ship = named "scra_chain_on_ship" (Train.forward cout) in
  let comp_chain_between = named "scra_chain_between" (Train.forward cout) in

  (* --- Leg 1: Autotune.Make pre-lookup numerics flip on matmul --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let setup1 =
    run_search ~policy:policy_a ~tag:"leg1_setup" ~measure:(fun _ -> 1.0) comp_matmul_lookup
  in
  let warm1_hook_fired = ref false in
  let warm1 =
    with_timing_identity_hook
      (fun () ->
        warm1_hook_fired := true;
        Numerics.set_policy policy_b)
      (fun () ->
        run_search ~tune:Hooked_autotune.tune ~policy:policy_a ~tag:"leg1_warm"
          ~measure:(fun _ -> 1.0)
          comp_matmul_lookup)
  in
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(setup1.identity && warm1.identity)
    (setup1.ios @ warm1.ios)
    "autotune pre-lookup numerics flip: hook fired and cross-policy replay is declined"
    (!warm1_hook_fired && not (replayed warm1.report));
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(setup1.identity && warm1.identity)
    (setup1.ios @ warm1.ios)
    "autotune pre-lookup numerics flip: fallback search stores no entry under drifted regime"
    ((not (List.is_empty warm1.windows)) && not (has_schedule_store warm1.ios));

  (* Under [autotune_pin_dir], declining a drifted replay must fail the call strictly rather than
     falling back to a timing-dependent search. *)
  let pin1_hook_fired = ref false in
  let (pin1_identity, pin1_refused, pin1_ios), pin1_record =
    Test_utils.with_policy (fun _ -> policy_a) @@ fun () ->
    with_auto_ctx @@ fun ctx ->
    let id = Option.is_some (Context.timing_identity ctx) in
    Scripted_search.scripted
      ~settings:(("autotune_pin_dir", cache_dir) :: initial_settings)
      ~measure:(fun _ -> 1.0)
      (fun () ->
        with_timing_identity_hook
          (fun () ->
            pin1_hook_fired := true;
            Numerics.set_policy policy_b)
          (fun () ->
            let refused, ios =
              SC.recording_cache_io (fun () ->
                  match
                    Hooked_autotune.tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir ctx
                      comp_matmul_lookup Ir.Indexing.Empty
                  with
                  | child, _ ->
                      Context.release child;
                      false
                  | exception exn when not (Ir.Schedule_outcome.must_propagate exn) ->
                      String.is_substring (Exn.to_string exn) ~substring:"drifted")
            in
            (id, refused, ios)))
  in
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(setup1.identity && pin1_identity)
    (setup1.ios @ pin1_ios)
    "autotune pre-lookup numerics flip under pin dir: hook fired and call fails strictly without \
     searching"
    (!pin1_hook_fired && pin1_refused && List.is_empty pin1_record.windows);

  (* --- Leg 2: Autotune.Make pre-search buffer_aliasing flip on intermediate chain --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let cold2_hook_fired = ref false in
  let cold2 =
    with_timing_identity_hook
      (fun () ->
        cold2_hook_fired := true;
        Utils.state_config ~key:"buffer_aliasing" ~data:"true")
      (fun () ->
        run_search ~tune:Hooked_autotune.tune ~policy:policy_a ~tag:"leg2_cold"
          ~measure:(fun _ -> 1.0)
          comp_chain_codegen)
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:cold2.identity cold2.ios
    "autotune pre-search buffer_aliasing flip: hook fired, search timed, and no entry is stored"
    (!cold2_hook_fired && (not (List.is_empty cold2.windows)) && not (has_schedule_store cold2.ios));

  (* --- Leg 3: Autotune.tune mid-search A -> B -> A numerics flip on multi-candidate matmul --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let aba_to_b = ref false and aba_to_a = ref false in
  let cold3 =
    run_search ~beam_width:2 ~rounds:1 ~policy:policy_a ~tag:"leg3_aba"
      ~measure:(fun (w : Scripted_search.window) ->
        match w.ordinal with
        | 1 ->
            aba_to_b := true;
            Numerics.set_policy policy_b;
            2.0
        | 2 ->
            aba_to_a := true;
            Numerics.set_policy policy_a;
            0.5
        | _ -> 3.0)
      comp_matmul_aba
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:cold3.identity cold3.ios
    "autotune mid-search A->B->A numerics flip: multiple windows ran and flip/restore fired"
    (List.length cold3.windows >= 2 && !aba_to_b && !aba_to_a);
  Cache_plant.unless_unkeyed_or_refused ~identity:cold3.identity cold3.ios
    "autotune mid-search A->B->A numerics flip: stores no mixed-policy schedule entry"
    (not (has_schedule_store cold3.ios));

  (* --- Leg 4: Train.tune_placements post-search on_ship flip (filename, entry, replay agree)
     --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let on_ship_fired = ref false in
  let cold4 =
    run_placements ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~on_ship:(fun _ ->
        on_ship_fired := true;
        Utils.state_config ~key:"buffer_aliasing" ~data:"true";
        Utils.state_config ~key:"autotune_timing" ~data:"isolated";
        Numerics.set_policy policy_b)
      cout comp_chain_on_ship
  in
  let leg4_key_and_entry, lookup4_ios =
    SC.recording_cache_io (fun () ->
        match
          List.filter (SC.entry_keys ~dir:cache_dir) ~f:(String.is_prefix ~prefix:"placements-")
        with
        | [ k ] ->
            Option.map (SC.lookup_placements ~dir:cache_dir ~key:(Some k)) ~f:(fun e -> (k, e))
        | _ -> None)
  in
  let warm4 = run_placements ~policy:policy_a ~measure:(fun _ -> 1.0) cout comp_chain_on_ship in
  Cache_plant.unless_unkeyed_or_refused ~identity:cold4.identity (cold4.ios @ lookup4_ios)
    "placement store post-search flip: on_ship fired and filename/entry agree on initial codegen \
     tag"
    (!on_ship_fired
    && (not (List.is_empty cold4.windows))
    &&
    match leg4_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.codegen codegen_off
        && String.is_substring key ~substring:("-c" ^ entry.SC.codegen ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity:cold4.identity (cold4.ios @ lookup4_ios)
    "placement store post-search flip: filename key and stored entry agree on initial numerics tag"
    (match leg4_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.numerics numerics_a
        && String.is_substring key ~substring:("-n" ^ entry.SC.numerics ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity:cold4.identity (cold4.ios @ lookup4_ios)
    "placement store post-search flip: filename key and stored entry agree on initial objective tag"
    (match leg4_key_and_entry with
    | Some (key, entry) -> (
        String.equal entry.SC.objective objective_queued
        &&
        match key_timing_component key with
        | Some key_timing -> timing_matches ~facts ~key_timing ~entry_objective:entry.SC.objective
        | None -> false)
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(cold4.identity && warm4.identity)
    (cold4.ios @ warm4.ios)
    "placement store post-search flip: warm tune_placements replays under the initial regime"
    warm4.shipped.Train.ship_replayed;

  (* --- Leg 5: Train.tune_placements between-arms report flip (A -> B -> A) --- *)
  Scripted_search.clear_cache_dir cache_dir;
  let arm_count = ref 0 and between_to_b = ref false and between_to_a = ref false in
  let cold5 =
    run_placements ~policy:policy_a
      ~measure:(fun _ -> 1.0)
      ~report:(fun _ ->
        Int.incr arm_count;
        match !arm_count with
        | 1 ->
            between_to_b := true;
            Utils.state_config ~key:"autotune_timing" ~data:"isolated";
            Utils.state_config ~key:"buffer_aliasing" ~data:"true";
            Numerics.set_policy policy_b
        | 2 ->
            between_to_a := true;
            Utils.state_config ~key:"autotune_timing" ~data:"queued";
            Utils.state_config ~key:"buffer_aliasing" ~data:"false";
            Numerics.set_policy policy_a
        | _ -> ())
      cout comp_chain_between
  in
  Cache_plant.unless_unkeyed_or_refused ~identity:cold5.identity cold5.ios
    "placement store between-arms flip: both arms ran and A->B->A report flip fired"
    (List.length cold5.reports >= 2 && !between_to_b && !between_to_a);
  Cache_plant.unless_unkeyed_or_refused ~identity:cold5.identity cold5.ios
    "placement store between-arms flip: records no mixed-regime placement decision"
    (not (has_placement_store cold5.ios));

  Cache_plant.not_every_store_refused
    ~expected:(setup1.identity && cold4.identity)
    "stores: not every store attempted by the recording legs was refused" (setup1.ios @ cold4.ios)
