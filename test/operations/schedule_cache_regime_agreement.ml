(* gh-ocannl-2875: one resolved cache regime per schedule-cache and placement-store operation.

   A cache operation uses the same regime in three places: its filename key, its stored entry
   self-description, and its replay check. Re-evaluating [Schedule_cache.codegen_tag],
   [Schedule_cache.numerics_tag] or [Schedule_cache.objective_tag] between those steps lets a
   configuration or numerics change mid-operation split the filename key from the entry stored under
   it, leaving an entry that no regime can replay.

   Note on the codegen key flipped here: [buffer_aliasing] is read per call by
   [Schedule_cache.codegen_tag] on every backend (unlike [cc_grid_min_updates], which is read once
   when [Context.hardware_limits] constructs [limits.codegen_tag]).

   Three legs, each flipping mutable state between resolution and key/store while the search windows
   are scripted so host load cannot suppress stores: 1. [Autotune.Make]: flip [buffer_aliasing]
   inside [timing_identity] (between regime resolution and [key_of]): filename key, stored
   [entry.codegen] and warm replay all agree on the initial regime. 2. [Autotune.tune]: flip
   [Ir.Numerics.set_policy] inside a measured window (between [key_of] and [Schedule_cache.store]):
   filename key, stored [entry.numerics] and warm replay all agree. 3. [Train.tune_placements]: flip
   [buffer_aliasing], [Ir.Numerics.set_policy] and [autotune_timing] inside [~on_ship] (between
   [placement_key] and [persist]): filename key, stored
   [placement_entry.{codegen,numerics,objective}] and warm replay all agree. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module SC = Ir.Schedule_cache
module Numerics = Ir.Numerics
module Asgns = Ir.Assignments
module Cache_plant = Test_utils.Cache_plant

let cache_dir = "autotune_cache_regime_agreement"

let clean_dir dir =
  if Stdlib.Sys.file_exists dir && Stdlib.Sys.is_directory dir then
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f))

let replayed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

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

let flip_in_timing_identity = ref false

module Flip_timing_driver = struct
  include Autotune.Context_driver

  let timing_identity ctx =
    if !flip_in_timing_identity then Utils.state_config ~key:"buffer_aliasing" ~data:"true";
    Autotune.Context_driver.timing_identity ctx
end

module Flip_autotune = Autotune.Make (Flip_timing_driver)

let with_policy policy f =
  let saved = Numerics.get () in
  Exn.protect
    ~f:(fun () ->
      Numerics.set_policy policy;
      f ())
    ~finally:(fun () -> Numerics.set_policy saved)

let () =
  let ctx = Context.auto () in
  let facts = Context.backend_facts ctx in
  let limits = Context.hardware_limits ctx in
  let capabilities = Context.codegen_capabilities ctx in
  let identity = Option.is_some (Context.timing_identity ctx) in
  let base_policy = Numerics.get () in
  let policy_a = { base_policy with Numerics.tf32_matmuls = false } in
  let policy_b = { base_policy with Numerics.tf32_matmuls = true } in
  let codegen_off =
    Utils.with_stated_config
      [ ("buffer_aliasing", "false") ]
      (fun () -> SC.codegen_tag ~facts ~limits ~capabilities ())
  in
  let codegen_on =
    Utils.with_stated_config
      [ ("buffer_aliasing", "true") ]
      (fun () -> SC.codegen_tag ~facts ~limits ~capabilities ())
  in
  let numerics_a = with_policy policy_a SC.numerics_tag in
  let numerics_b = with_policy policy_b SC.numerics_tag in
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

  let a =
    TDSL.ndarray [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] ~label:[ "scra_a" ] ~output_dims:[ 8 ] ()
  in
  let b =
    TDSL.ndarray [| 8.; 7.; 6.; 5.; 4.; 3.; 2.; 1. |] ~label:[ "scra_b" ] ~output_dims:[ 8 ] ()
  in
  let%op c = relu (a + b) in
  let comp_codegen = named "scra_codegen" (Train.forward c) in
  let comp_numerics = named "scra_numerics" (Train.forward c) in
  let comp_placement = named "scra_placement" (Train.forward c) in

  (* --- Leg 1: Autotune.Make flips buffer_aliasing between regime resolution and key_of --- *)
  clean_dir cache_dir;
  let (_, cold1_ios), _ =
    with_policy policy_a @@ fun () ->
    Utils.with_stated_config [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]
    @@ fun () ->
    Scripted_search.scripted
      ~measure:(fun _ -> 1.0)
      (fun () ->
        SC.recording_cache_io (fun () ->
            flip_in_timing_identity := true;
            Exn.protect
              ~f:(fun () ->
                let c1 = Context.auto () in
                let _c1, _rt1 =
                  Flip_autotune.tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir c1 comp_codegen
                    Ir.Indexing.Empty
                in
                ())
              ~finally:(fun () -> flip_in_timing_identity := false)))
  in
  let leg1_keys =
    List.filter (SC.entry_keys ~dir:cache_dir) ~f:(fun k ->
        not (String.is_prefix k ~prefix:"abandonment-"))
  in
  let leg1_key_and_entry =
    match leg1_keys with
    | [ k ] -> Option.map (SC.lookup ~dir:cache_dir ~key:(Some k)) ~f:(fun e -> (k, e))
    | _ -> None
  in
  let (warm1_report, warm1_ios), _ =
    with_policy policy_a @@ fun () ->
    Utils.with_stated_config [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]
    @@ fun () ->
    Scripted_search.scripted
      ~measure:(fun _ -> 1.0)
      (fun () ->
        SC.recording_cache_io (fun () ->
            let r = ref None in
            let c2 = Context.auto () in
            let _c2, _rt2 =
              Autotune.tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir
                ~report:(fun rep -> r := Some rep)
                c2 comp_codegen Ir.Indexing.Empty
            in
            Option.value_exn ~here:[%here] !r))
  in
  Cache_plant.unless_unkeyed_or_refused ~identity cold1_ios
    "autotune codegen flip: filename key and stored entry agree on initial codegen tag"
    (match leg1_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.codegen codegen_off
        && String.is_substring key ~substring:("-c" ^ entry.SC.codegen ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity (cold1_ios @ warm1_ios)
    "autotune codegen flip: warm tune replays under the initial regime" (replayed warm1_report);

  (* --- Leg 2: Autotune.tune flips numerics policy during search (between key_of and store) --- *)
  clean_dir cache_dir;
  let (_, cold2_ios), _ =
    with_policy policy_a @@ fun () ->
    Utils.with_stated_config [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]
    @@ fun () ->
    let flipped = ref false in
    Scripted_search.scripted
      ~measure:(fun _ ->
        if not !flipped then (
          flipped := true;
          Numerics.set_policy policy_b);
        1.0)
      (fun () ->
        SC.recording_cache_io (fun () ->
            let c1 = Context.auto () in
            let _c1, _rt1 =
              Autotune.tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir c1 comp_numerics
                Ir.Indexing.Empty
            in
            ()))
  in
  let leg2_keys =
    List.filter (SC.entry_keys ~dir:cache_dir) ~f:(fun k ->
        not (String.is_prefix k ~prefix:"abandonment-"))
  in
  let leg2_key_and_entry =
    match leg2_keys with
    | [ k ] -> Option.map (SC.lookup ~dir:cache_dir ~key:(Some k)) ~f:(fun e -> (k, e))
    | _ -> None
  in
  let (warm2_report, warm2_ios), _ =
    with_policy policy_a @@ fun () ->
    Utils.with_stated_config [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]
    @@ fun () ->
    Scripted_search.scripted
      ~measure:(fun _ -> 1.0)
      (fun () ->
        SC.recording_cache_io (fun () ->
            let r = ref None in
            let c2 = Context.auto () in
            let _c2, _rt2 =
              Autotune.tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir
                ~report:(fun rep -> r := Some rep)
                c2 comp_numerics Ir.Indexing.Empty
            in
            Option.value_exn ~here:[%here] !r))
  in
  Cache_plant.unless_unkeyed_or_refused ~identity cold2_ios
    "autotune numerics flip: filename key and stored entry agree on initial numerics tag"
    (match leg2_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.numerics numerics_a
        && String.is_substring key ~substring:("-n" ^ entry.SC.numerics ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity (cold2_ios @ warm2_ios)
    "autotune numerics flip: warm tune replays under the initial regime" (replayed warm2_report);

  (* --- Leg 3: Train.tune_placements flips codegen, numerics and objective before persist --- *)
  clean_dir cache_dir;
  let (_, cold3_ios), _ =
    with_policy policy_a @@ fun () ->
    Utils.with_stated_config [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]
    @@ fun () ->
    Scripted_search.scripted
      ~measure:(fun _ -> 1.0)
      (fun () ->
        SC.recording_cache_io (fun () ->
            let c1 = Context.auto () in
            let _c1, _rt1 =
              Train.tune_placements ~beam_width:1 ~rounds:1 ~repeats:1 ~inline_flips:0 ~cache_dir
                ~on_ship:(fun _ ->
                  Utils.state_config ~key:"buffer_aliasing" ~data:"true";
                  Utils.state_config ~key:"autotune_timing" ~data:"isolated";
                  Numerics.set_policy policy_b)
                c1 c comp_placement Ir.Indexing.Empty
            in
            ()))
  in
  let leg3_keys =
    List.filter (SC.entry_keys ~dir:cache_dir) ~f:(String.is_prefix ~prefix:"placements-")
  in
  let leg3_key_and_entry =
    match leg3_keys with
    | [ k ] -> Option.map (SC.lookup_placements ~dir:cache_dir ~key:(Some k)) ~f:(fun e -> (k, e))
    | _ -> None
  in
  let (warm3_shipped, warm3_ios), _ =
    with_policy policy_a @@ fun () ->
    Utils.with_stated_config [ ("buffer_aliasing", "false"); ("autotune_timing", "queued") ]
    @@ fun () ->
    Scripted_search.scripted
      ~measure:(fun _ -> 1.0)
      (fun () ->
        SC.recording_cache_io (fun () ->
            let shipped = ref None in
            let c2 = Context.auto () in
            let _c2, _rt2 =
              Train.tune_placements ~beam_width:1 ~rounds:1 ~repeats:1 ~inline_flips:0 ~cache_dir
                ~on_ship:(fun s -> shipped := Some s)
                c2 c comp_placement Ir.Indexing.Empty
            in
            Option.value_exn ~here:[%here] !shipped))
  in
  Cache_plant.unless_unkeyed_or_refused ~identity cold3_ios
    "placement store flip: filename key and stored entry agree on initial codegen tag"
    (match leg3_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.codegen codegen_off
        && String.is_substring key ~substring:("-c" ^ entry.SC.codegen ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity cold3_ios
    "placement store flip: filename key and stored entry agree on initial numerics tag"
    (match leg3_key_and_entry with
    | Some (key, entry) ->
        String.equal entry.SC.numerics numerics_a
        && String.is_substring key ~substring:("-n" ^ entry.SC.numerics ^ "-")
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity cold3_ios
    "placement store flip: filename key and stored entry agree on initial objective tag"
    (match leg3_key_and_entry with
    | Some (key, entry) -> (
        String.equal entry.SC.objective objective_queued
        &&
        match key_timing_component key with
        | Some key_timing -> timing_matches ~facts ~key_timing ~entry_objective:entry.SC.objective
        | None -> false)
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused ~identity (cold3_ios @ warm3_ios)
    "placement store flip: warm tune_placements replays under the initial regime"
    warm3_shipped.Train.ship_replayed;

  Cache_plant.not_every_store_refused ~expected:identity
    "stores: not every store attempted by the three legs was refused"
    (cold1_ios @ cold2_ios @ cold3_ios)
