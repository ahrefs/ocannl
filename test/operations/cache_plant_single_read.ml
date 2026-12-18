(* gh-ocannl-2927: [Cache_plant_ctx] and [Scripted_search.search] read a context's timing identity
   once so eligibility, key derivation, and cache planting cannot disagree when a transient OS error
   causes [Context.timing_identity] to flip between [Some] and [None] across calls. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module BI = Ir.Backend_intf
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant

let cache_dir = "autotune_cache_plant_single_read"

let concrete_id : BI.timing_identity option =
  Some
    {
      BI.device_signature = "single-read-device";
      toolchain_signature = Some (Sexp.Atom "single-read-toolchain");
    }

let make_flipping ~first ~rest =
  let calls = ref 0 in
  let read _ctx =
    Int.incr calls;
    if !calls = 1 then first else rest
  in
  (calls, read)

let driver_read : (Context.t -> BI.timing_identity option) ref = ref Context.timing_identity

module Flipping_driver : module type of Autotune.Context_driver = struct
  include Autotune.Context_driver

  let timing_identity ctx = Scripted_search.observe_timing_identity (!driver_read ctx)
end

module Flipping_autotune = Autotune.Make (Flipping_driver)

let with_driver_read read f =
  let prev = !driver_read in
  driver_read := read;
  Exn.protect ~f ~finally:(fun () -> driver_read := prev)

let () =
  let x = TDSL.ndarray [| 1.; 2.; 3.; 4. |] ~label:[ "cpsr_x" ] ~output_dims:[ 4 ] () in
  let%op y = x + x in
  let comp = Train.forward y in
  let ctx = Context.cpu () in
  Exn.protect
    ~finally:(fun () -> Context.release ctx)
    ~f:(fun () ->
      let canon = SC.canonicalize (Context.lowered_for_decisions ctx comp Ir.Indexing.Empty) in
      let expected_key =
        Cache_plant.key ~backend:(Context.backend_name ctx) ~facts:(Context.backend_facts ctx)
          ~timing_identity:concrete_id ~limits:(Context.hardware_limits ctx)
          ~capabilities:(Context.codegen_capabilities ctx)
          canon
      in
      let is_expected_store (io : SC.cache_io) =
        match io.op with
        | SC.Store -> Option.equal String.equal (Some io.key) expected_key
        | SC.Lookup -> false
      in

      (* --- Leg 1: producer_of_ctx with Some -> None --- *)
      Scripted_search.clear_cache_dir cache_dir;
      let calls1, read1 = make_flipping ~first:concrete_id ~rest:None in
      let p1 = Cache_plant_ctx.producer_of_ctx ~timing_identity:read1 ~cache_dir ctx canon in
      let lookup1, lookup1_ios =
        SC.recording_cache_io (fun () -> SC.lookup ~dir:cache_dir ~key:expected_key)
      in
      p "producer_of_ctx (Some -> None): reads timing_identity exactly once" (!calls1 = 1);
      p "producer_of_ctx (Some -> None): producer is keyed from the first read" p1.Cache_plant.keyed;
      Cache_plant.rests_on
        [ p1; { Cache_plant.keyed = p1.keyed; ios = lookup1_ios } ]
        "producer_of_ctx (Some -> None): store committed under the first read's key"
        (List.exists p1.ios ~f:is_expected_store && Option.is_some lookup1);

      (* --- Leg 2: producer_of_ctx with None -> Some --- *)
      Scripted_search.clear_cache_dir cache_dir;
      let calls2, read2 = make_flipping ~first:None ~rest:concrete_id in
      let p2 = Cache_plant_ctx.producer_of_ctx ~timing_identity:read2 ~cache_dir ctx canon in
      let lookup2 = SC.lookup ~dir:cache_dir ~key:expected_key in
      p "producer_of_ctx (None -> Some): reads timing_identity exactly once" (!calls2 = 1);
      p "producer_of_ctx (None -> Some): producer is unkeyed from the first read"
        (not p2.Cache_plant.keyed);
      p_empty ~over:[ p2 ] "producer_of_ctx (None -> Some): no cache I/O is attempted"
        p2.Cache_plant.ios;
      p "producer_of_ctx (None -> Some): no entry is stored" (Option.is_none lookup2);

      (* --- Leg 3: snapshot reused across keyed, key, and plant with Some -> None --- *)
      Scripted_search.clear_cache_dir cache_dir;
      let calls3, read3 = make_flipping ~first:concrete_id ~rest:None in
      let snap3 = Cache_plant_ctx.snapshot ~timing_identity:read3 ctx in
      let k3 = Cache_plant_ctx.key snap3 canon in
      let p3 = Cache_plant_ctx.plant ~cache_dir snap3 canon in
      p "snapshot (Some -> None): reads timing_identity once across keyed, key and plant"
        (!calls3 = 1);
      p "snapshot (Some -> None): keyed, key and plant all agree on the first read"
        (Cache_plant_ctx.keyed snap3
        && Option.equal String.equal k3 expected_key
        && p3.Cache_plant.keyed
        && List.exists p3.ios ~f:is_expected_store);

      let ledger = Cache_plant.store_ledger () in
      Cache_plant.charge ledger ~dir:cache_dir ~bound:1 p1;
      Cache_plant.charge ledger ~dir:cache_dir ~bound:1 p2;
      Cache_plant.charge ledger ~dir:cache_dir ~bound:1 p3;
      Cache_plant.judge_stores ledger ~dir:cache_dir
        "producer_of_ctx/snapshot: not every schedule-cache store was refused";

      (* --- Leg 4: Scripted_search.search with a flipping driver --- *)
      Scripted_search.clear_cache_dir cache_dir;
      let calls4a, read4a = make_flipping ~first:concrete_id ~rest:None in
      let obs4a =
        with_driver_read read4a (fun () ->
            Scripted_search.search ~ctx ~cache_dir ~beam_width:1 ~rounds:0
              ~tune:Flipping_autotune.tune ~tag:"flip_some_none"
              ~measure:(fun _ -> 1.0)
              comp)
      in
      p "Scripted_search.search (Some -> None): driver timing_identity called once" (!calls4a = 1);
      p "Scripted_search.search (Some -> None): observed.identity follows the single read"
        obs4a.Scripted_search.identity;
      Cache_plant.rests_on
        [ { Cache_plant.keyed = obs4a.identity; ios = obs4a.ios } ]
        "Scripted_search.search (Some -> None): cache I/O attempted under the first read"
        (not (List.is_empty obs4a.ios));

      Scripted_search.clear_cache_dir cache_dir;
      let calls4b, read4b = make_flipping ~first:None ~rest:concrete_id in
      let obs4b =
        with_driver_read read4b (fun () ->
            Scripted_search.search ~ctx ~cache_dir ~beam_width:1 ~rounds:0
              ~tune:Flipping_autotune.tune ~tag:"flip_none_some"
              ~measure:(fun _ -> 1.0)
              comp)
      in
      p "Scripted_search.search (None -> Some): driver timing_identity called once" (!calls4b = 1);
      p "Scripted_search.search (None -> Some): observed.identity follows the single read"
        (not obs4b.Scripted_search.identity);
      p_empty ~over:[ obs4b ] "Scripted_search.search (None -> Some): no cache I/O attempted"
        obs4b.ios;

      (* Uninstrumented custom driver must fail loudly rather than infer identity from [ios]. *)
      let module Unobserved_autotune = Autotune.Make (Autotune.Context_driver) in
      let unobserved_raised =
        match
          Scripted_search.search ~ctx ~cache_dir:"" ~beam_width:1 ~rounds:0
            ~tune:Unobserved_autotune.tune ~tag:"unobserved"
            ~measure:(fun _ -> 1.0)
            comp
        with
        | (_ : Scripted_search.observed) -> false
        | exception Failure msg ->
            String.is_substring msg ~substring:"did not observe timing_identity"
      in
      p "Scripted_search.search: uninstrumented custom driver fails loudly" unobserved_raised;

      (* placement_keyed distinguishes a placement lookup from stores and schedule lookups. *)
      let pl_lookup = { SC.op = SC.Lookup; dir = cache_dir; key = "placements-k"; refusal = None }
      and pl_store = { SC.op = SC.Store; dir = cache_dir; key = "placements-k"; refusal = None }
      and sc_lookup = { SC.op = SC.Lookup; dir = cache_dir; key = "sched-k"; refusal = None } in
      p "placement_keyed: true on placement lookup even with no store"
        (Cache_plant_ctx.placement_keyed [ pl_lookup ]);
      p "placement_keyed: false on schedule lookup or placement store alone"
        ((not (Cache_plant_ctx.placement_keyed [ sc_lookup ]))
        && not (Cache_plant_ctx.placement_keyed [ pl_store ])))
