(* A cached winner is replayed only onto the kernels its times were measured on (ahrefs/ocannl#1000
   §4). The cache key is taken before the winner is known, and a winner's fission can promote
   scratch to the device, which decides what the liveness planner may alias and so which pointers
   keep [restrict]. Two programs can share a key and still get different kernels from one schedule.
   The entry records what its schedule made of the program ([Schedule_cache.final_identity]), and a
   replay that would build something else is refused before it is linked, by name.

   Programs that differ only in what is observable are the pairs here: observability enters no key
   of a node that starts as scratch. The refusal reads as a miss: the call searches again and its
   own winner replaces the entry. In a strict pin directory it fails the call instead. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Tn = Ir.Tnode
module LL = Ir.Low_level
module SC = Ir.Schedule_cache
module Asgns = Ir.Assignments
module Outcome = Ir.Schedule_outcome
module FI = Ir.Resource_fault_injection
module Cache_plant = Test_utils.Cache_plant
module Observing = Autotune.Make (Scripted_search.Driver)

(* Lowering, planting and lookup must see the same settings as the searches. Only the strict replay
   leg overrides the pin directory. *)
let () =
  Utils.state_config ~key:"autotune_search" ~data:"true";
  Utils.state_config ~key:"autotune_pin_dir" ~data:"";
  Utils.state_config ~key:"gpu_elide_covered_zeros" ~data:"true";
  Utils.state_config ~key:"schedule_fission" ~data:"true";
  Utils.state_config ~key:"autotune_budget_seconds" ~data:"";
  Utils.state_config ~key:"tune_call_budget_seconds" ~data:""

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let cache_dir = "autotune_cache_final_identity"
let pin_dir = "autotune_cache_final_identity_pin"
let placement_dir = "autotune_cache_final_identity_placement"
let n = 32

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let input l =
  TDSL.init ~l ~prec:Ir.Ops.single ~o:[ n; n ] ~f:(fun i -> Float.of_int (i.(0) + (2 * i.(1)))) ()

type program = { comp : Asgns.comp; promoted : Tn.t; output : Tensor.t }

(* [d]'s transposed read is what the tuner's fission cuts at; [s] crosses that cut. *)
let crossed ?(observed = false) () =
  let a = input "afi_a" in
  let%op s = a *. 2 in
  let%op tap = s + 0 in
  let%op d = a + 1 in
  let%op e = (d *. (d ++ "ij=>ji")) + tap in
  (* Observing Local directly is illegal. This virtual reader protects the promoted buffer exactly
     when a cut makes the reader replayable. *)
  let comp =
    Train.forward e |> named "afi_crossed"
    |> Asgns.with_requests
         ([ (d.Tensor.value, Tn.Materialize); (tap.Tensor.value, Tn.Require_virtual) ]
         @ if observed then [ (tap.Tensor.value, Tn.Observe) ] else [])
    |> Ll_test.with_scratch_proposals ~locals:[ s.Tensor.value ]
  in
  { comp; promoted = s.Tensor.value; output = e }

(* Two scratch nodes and an observable virtual one that reads both: it can be replayed, and then
   keeps the buffers it reads from the planner, only once both are on the device. *)
let partly_cut ~observed () =
  let a = input "afi_a" in
  let%op mid = a + 1 in
  let%op tap = mid + 0 in
  let%op other = a + 3 in
  let%op view = tap + other in
  let%op out = view *. 2 in
  let comp =
    Train.forward out |> named "afi_partly_cut"
    |> Asgns.with_requests
         ([
            (view.Tensor.value, Tn.Require_virtual);
            (view.Tensor.value, Tn.Observe);
            (tap.Tensor.value, Tn.Require_virtual);
          ]
         @ if observed then [ (tap.Tensor.value, Tn.Observe) ] else [])
    |> Ll_test.with_scratch_proposals ~locals:[ mid.Tensor.value; other.Tensor.value ]
  in
  { comp; promoted = mid.Tensor.value; output = out }

let lowered { comp; _ } =
  let captured = ref None in
  let ctx, _ =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.auto ()) comp Ir.Indexing.Empty
  in
  Context.release ctx;
  Option.value_exn ~here:[%here] !captured

type outcome = {
  report : Autotune.report option;
  raised : string option;
  values : float array;
  on_device : bool;
      (** The scratch node, in the routine that shipped, which has several kernels. *)
  timed : int;
  links : int;  (** Links that reached the device, in the tuning call. *)
  kept : int;  (** Pools the tuning call left live: the base's footprint probe frees its own. *)
  log : string list;
  producer : Cache_plant.producer;
}

(* A fissioned candidate wins every search, so what a search stores is a cut. *)
let measure (w : Scripted_search.window) =
  (if String.is_prefix w.label ~prefix:"F_" then 1. else 4.) +. (0.01 *. Float.of_int w.ordinal)

let tune ?(settings = []) ?(cache_dir = cache_dir) ?(root = Context.auto ()) ~aliasing program =
  let settings = ("buffer_aliasing", Bool.to_string aliasing) :: settings in
  let report = ref None and links = ref 0 and kept = ref 0 in
  let pools () = Ir.Alloc_census.(live_pools (snapshot ())) in
  let counting call =
    let before = pools () in
    Exn.protect
      ~f:(fun () ->
        FI.with_callback (function FI.Link_after_delta -> Int.incr links | _ -> ()) ~f:call)
      ~finally:(fun () -> kept := pools () - before)
  in
  let (((shipped, observed), ios), record), log =
    Stderr_capture.lines @@ fun () ->
    Scripted_search.scripted ~settings ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            Scripted_search.with_observed_identity (fun () ->
                match
                  counting (fun () ->
                      Observing.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir ~log:true
                        ~report:(fun r -> report := Some r)
                        root program.comp Ir.Indexing.Empty)
                with
                | exception exn when not (Outcome.is_process_fatal exn) -> Error (Exn.to_string exn)
                | ctx, routine ->
                    let on_device =
                      List.length routine.Context.segments >= 2
                      && List.for_all routine.Context.segments ~f:(fun seg ->
                          Option.exists
                            (Tn.Placements.decided seg.LL.optimize_ctx.placements program.promoted)
                            ~f:(fun (decision, _) -> Tn.equal_decision decision Tn.On_device))
                    in
                    let ctx = Context.run ctx routine in
                    let values = Context.get_values ctx program.output.Tensor.value in
                    Context.release ctx;
                    Ok (values, on_device))))
  in
  let values, on_device = match shipped with Ok shipped -> shipped | Error _ -> ([||], false) in
  {
    report = !report;
    raised = (match shipped with Ok _ -> None | Error raised -> Some raised);
    values;
    on_device;
    timed = List.length record.windows;
    links = !links;
    kept = !kept;
    log;
    producer = { Cache_plant.keyed = Option.value observed ~default:false; ios };
  }

let replayed o =
  Option.exists o.report ~f:(fun r ->
      match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
  && o.timed = 0

let searched o =
  Option.exists o.report ~f:(fun r ->
      match r.Autotune.outcome with Autotune.Searched -> true | _ -> false)
  && o.timed > 0

let differs = "the final identity differs"
let unrecorded = "the entry records no final identity"

(* Refused by the identity check, for [reason]: the typed cause names both. *)
let refused ~reason o =
  Option.exists o.report ~f:(fun r ->
      match r.Autotune.cache_replay_refusal with
      | Some { Outcome.cause = Illegal_schedule { check; detail }; phase = Backend_codegen; _ } ->
          String.equal check "Schedule_cache.final_identity"
          && String.is_prefix detail ~prefix:reason
      | _ -> false)

let logged ~reason o =
  List.exists o.log ~f:(fun line ->
      String.is_substring line ~substring:"re-searching"
      && String.is_substring line ~substring:reason)

let expected program = Scripted_search.untuned ~ctx:(Context.auto ()) program.output program.comp
let right o program = Array.equal Float.equal o.values (expected program)

(* A cold winner is compiled twice even with the cache disabled. Repeat the pure overwrite
   computation after the saved schedule has passed its own checks, so the backend really renders
   extra kernels, with the same values and hardware dispatch. Only the winner compile changes, never
   the search or a later fallback (gh-ocannl-3096). *)
let repeat_schedule scheduled =
  let segments = LL.Scheduled.segments scheduled in
  LL.Scheduled.build_exn (List.hd_exn segments).optimize_ctx (segments @ segments)
    ~f:(fun optimize_ctx _ segment -> { segment with LL.optimize_ctx })

let cold_shipment ~deferred ~drift =
  let armed = ref false and replay = ref None and linked = ref false in
  let candidates = Hashtbl.create (module String) in
  let identity code = SC.final_identity ~static_indices:[] (Context.code_segments code) in
  let module Driver : module type of Autotune.Context_driver = struct
    include Autotune.Context_driver

    let compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx lowering =
      let winner = !armed in
      armed := false;
      let lowered_transform =
        if winner && drift then
          Option.map lowered_transform ~f:(fun transform opt ->
              Result.map (transform opt) ~f:repeat_schedule)
        else lowered_transform
      in
      let result =
        Autotune.Context_driver.compile_lowered_outcome ?lowered_transform ~provenance ?candidate
          ctx lowering
      in
      (match (result, candidate) with
      | Ok code, Some label when winner ->
          replay := Some (code, Hashtbl.find_exn candidates label, identity code)
      | _ -> ());
      result

    let link_outcome ~provenance ?candidate code =
      (match !replay with
      | None ->
          Option.iter candidate ~f:(fun key -> Hashtbl.set candidates ~key ~data:(identity code))
      | Some (winner, _, _) -> if phys_equal winner code then linked := true);
      Autotune.Context_driver.link_outcome ~provenance ?candidate code
  end
  in
  let module Search = Autotune.Make (Driver) in
  let program = crossed () in
  let reference = expected program in
  let pools () = Ir.Alloc_census.(live_pools (snapshot ())) in
  let before = pools () in
  let delivered = ref None and substituted = ref false and before_compile = ref false in
  let report r = delivered := Some r in
  let ship () =
    let caller = Context.auto () in
    Scripted_search.owning (fun () -> caller) @@ fun () ->
    let run (ctx, routine) =
      Scripted_search.owning (fun () -> ctx) @@ fun () ->
      Context.get_values (Context.run ctx routine) program.output.Tensor.value
    in
    if deferred then (
      let timing_ctx = Context.auto () in
      Scripted_search.owning (fun () -> timing_ctx) @@ fun () ->
      let d =
        Search.tune_deferred ~timing_ctx ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:"" ~log:false
          ~progress:false ~report caller program.comp Ir.Indexing.Empty
      in
      before_compile := Option.is_some !delivered && not (Search.shipped_substitute d);
      let shipped = Search.compile_deferred d in
      substituted := Search.shipped_substitute d;
      run shipped)
    else
      run
        (Search.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:"" ~log:false ~progress:false
           ~report caller program.comp Ir.Indexing.Empty)
  in
  let (values, record), log =
    Stderr_capture.capture @@ fun () ->
    Scripted_search.scripted ~measure @@ fun () ->
    FI.with_callback
      (function FI.Autotune_before_winner_replay -> armed := true | _ -> ())
      ~f:ship
  in
  let r = Option.value_exn !delivered in
  let tag =
    (if deferred then "deferred across lineages" else "immediate")
    ^ if drift then " drift" else " control"
  in
  p_all2 (tag ^ " computes the reference") values reference ~f:Float.equal;
  p (tag ^ " leaves no pool after release") (pools () = before);
  let timed = not (List.is_empty record.windows) in
  p
    (tag ^ " only unreadable timing can prevent a crown")
    (timed
    || (r.timings_unreadable > 0 && match r.outcome with Searched_untimed -> true | _ -> false));
  let check what b =
    gated ~aggregation:`Environment ~when_:timed ~on:"unreadable winner timing" (tag ^ " " ^ what) b
  in
  check
    (if drift then "compiled different kernels" else "reproduced the timed kernels")
    (Option.exists !replay ~f:(fun (_, timed, found) ->
         Bool.equal (SC.equal_final_identity timed found) (not drift)));
  check "links the winner exactly when it matches" (Bool.equal !linked (not drift));
  let searched =
    match r.outcome with
    | Searched -> Float.is_finite r.best_ms && not (String.is_empty r.best_label)
    | _ -> false
  in
  if deferred then
    check "reports the crown before compilation and exposes the shipment afterwards"
      (!before_compile && searched && Bool.equal !substituted drift)
  else if drift then
    check "reports fallback without a crown"
      (match r.outcome with
      | Searched_replay_fallback -> Float.is_inf r.best_ms && String.is_empty r.best_label
      | _ -> false)
  else check "reports the searched crown" searched;
  let warns = String.is_substring log ~substring:"did not replay" in
  if drift then
    check "warns with the timed and recompiled identities"
      (warns
      && String.is_substring log ~substring:"shipping the untuned default"
      && String.is_substring log ~substring:differs
      &&
      match !replay with
      | Some (_, SC.Recorded timed, SC.Recorded found) ->
          String.is_substring log
            ~substring:
              ("recorded " ^ String.concat ~sep:"+" timed ^ ", found "
             ^ String.concat ~sep:"+" found ^ ")")
      | _ -> false)
  else check "does not warn" (not warns)

let () =
  List.iter [ false; true ] ~f:(fun deferred ->
      cold_shipment ~deferred ~drift:false;
      cold_shipment ~deferred ~drift:true)

let key ~aliasing program =
  Utils.with_stated_config
    [ ("buffer_aliasing", Bool.to_string aliasing) ]
    (fun () -> SC.digest (SC.canonicalize (lowered program)))

let stores = ref []

(* A claim rests on the cache operations of the calls it names. *)
let claim outcomes label b =
  Cache_plant.rests_on (List.map outcomes ~f:(fun o -> o.producer)) label b

let tune ?settings ?cache_dir ?root ~aliasing program =
  let o = tune ?settings ?cache_dir ?root ~aliasing program in
  stores := !stores @ [ o.producer ];
  o

(* What a search stores, an unchanged second compile accepts, promoted scratch included. *)
let () =
  List.iter [ false; true ] ~f:(fun aliasing ->
      let tag = if aliasing then "aliasing on" else "aliasing off" in
      Scripted_search.clear_cache_dir cache_dir;
      let program = crossed () in
      p
        (tag ^ ": (premise) the lowering seals the crossing node as scratch")
        (Tn.equal_decision
           (Tn.Placements.seal_node (lowered program).LL.optimize_ctx.placements program.promoted)
           Tn.Local);
      let first = tune ~aliasing program in
      p
        (tag ^ ": the search's winner cuts, and the cut promotes it")
        (searched first && first.on_device);
      let second = tune ~aliasing (crossed ()) in
      claim [ first; second ]
        (tag ^ ": an unchanged second compile accepts the stored winner")
        (replayed second && second.on_device && right second program))

(* One schedule, one key, two programs. *)
let () =
  Scripted_search.clear_cache_dir cache_dir;
  p "observing a virtual read of scratch does not enter the key"
    (String.equal
       (key ~aliasing:true (crossed ()))
       (key ~aliasing:true (crossed ~observed:true ())));
  let plain = tune ~aliasing:true (crossed ()) in
  let program = crossed ~observed:true () in
  let observed = tune ~aliasing:true program in
  claim [ plain; observed ] "the other program's winner is refused, for its final identity"
    (refused ~reason:differs observed && logged ~reason:differs observed);
  claim [ plain; observed ] "and the call searches again"
    (searched observed && right observed program);
  let again = tune ~aliasing:true (crossed ~observed:true ()) in
  claim [ plain; observed; again ] "whose winner replaces the entry, and replays" (replayed again);
  Scripted_search.clear_cache_dir cache_dir;
  let plain = tune ~aliasing:false (crossed ()) in
  let observed = tune ~aliasing:false (crossed ~observed:true ()) in
  claim [ plain; observed ] "without buffer_aliasing the kernels agree, and the winner is shared"
    (replayed observed)

(* A pin is never searched over: the call fails, and says why. *)
let () =
  Scripted_search.clear_cache_dir pin_dir;
  let settings = [ ("autotune_pin_dir", pin_dir) ] in
  let tune ?root = tune ?root ~settings ~cache_dir:"" ~aliasing:true in
  let recorded = tune (crossed ()) in
  let again = tune (crossed ()) in
  claim [ recorded; again ] "a pinned winner replays for its own program"
    (Option.is_none recorded.raised && replayed again);
  let program = crossed ~observed:true () in
  let root = Context.auto () in
  let observed = tune ~root program in
  claim [ recorded; observed ] "a pin whose final identity differs fails the call by that name"
    (refused ~reason:differs observed && observed.timed = 0
    && Option.exists observed.raised ~f:(String.is_substring ~substring:differs));
  p "(control) a pin that replays links, and keeps its pools" (again.links > 0 && again.kept > 0);
  claim [ recorded; observed ] "the refused one links nothing and leaves no pool behind"
    (observed.links = 0 && observed.kept = 0);
  (* The lineage it was refused in decides nothing more than before: it lowers the program as a
     fresh one does, and runs it. *)
  let digest ctx =
    SC.digest (SC.canonicalize (Context.lowered_for_decisions ctx program.comp Ir.Indexing.Empty))
  in
  p "and its context lowers and runs the program as a fresh one does"
    (String.equal (digest root) (digest (Context.auto ()))
    && Array.equal Float.equal (expected program)
         (Scripted_search.untuned ~ctx:root program.output program.comp))

let ctx = Context.auto ()
let snap = Cache_plant_ctx.snapshot ctx

let plant ?segments ?compiled opt =
  let producer = Cache_plant_ctx.plant ?segments ?compiled ~cache_dir snap (SC.canonicalize opt) in
  stores := !stores @ [ producer ];
  producer

let segments_of ?block_size ~plan opt =
  let segmentation, tuples =
    Ir.Schedule.or_raise_transform
      (Ir.Schedule.fission_replay ~promote_locals:is_gpu ~plan
         ~schedule:(fun _ seg ->
           Ok
             (Some
                (if is_gpu then
                   Ir.Schedule.default_gpu ?block_size ~min_parallel:1 ~limits:snap.limits seg
                 else [])))
         ~preset:(fun _ -> Ok [])
         ~zero_sched:(fun _ -> [])
         ~static_indices:[] opt)
  in
  List.map (Ir.Schedule.or_raise_transform (SC.save_segments segmentation tuples)) ~f:fst

(* A cut that promotes one of two scratch nodes. Nothing known at the lookup tells the two programs
   apart: with neither promoted, or with both, the planner may alias neither. *)
let () =
  Utils.with_stated_config
    [ ("buffer_aliasing", "true") ]
    (fun () ->
      let program ~observed = partly_cut ~observed () in
      let plain = program ~observed:false and other = program ~observed:true in
      let opt = lowered plain and opt' = lowered other in
      p "a partial cut: the two programs share a key"
        (String.equal (SC.digest (SC.canonicalize opt)) (SC.digest (SC.canonicalize opt')));
      let segments = segments_of ~plan:[ (`Normal, 1); (`Normal, 2) ] opt in
      let leg program =
        Scripted_search.clear_cache_dir cache_dir;
        let planted = plant ~segments ~compiled:(ctx, plain.comp) opt in
        let o = tune ~aliasing:true program in
        ({ o with producer = planted }, o)
      in
      let planted, own = leg plain in
      claim [ planted; own ] "a partial cut: the program it was stored for replays it"
        (replayed own && own.on_device && right own plain);
      let planted, o = leg other in
      claim [ planted; o ]
        "a partial cut: the other is refused for its final identity, and searches"
        (refused ~reason:differs o && searched o && right o other))

(* The splice-segments A/B (gh-1277) replays a hybrid of two winners that nobody searched. Its entry
   takes the identity of the hybrid compiled, and replays. *)
let () =
  Scripted_search.clear_cache_dir cache_dir;
  Utils.with_stated_config
    [ ("buffer_aliasing", "true") ]
    (fun () ->
      let program = partly_cut ~observed:false () in
      let opt = lowered program in
      let plan = [ (`Normal, 1); (`Normal, 2) ] in
      let control = segments_of ~plan opt in
      let treatment =
        if is_gpu then segments_of ~block_size:4 ~plan opt
        else
          let split =
            SC.saved_schedule_of_sexp
              (Sexplib.Sexp.of_string
                 "((Split (axis (Base 0)) (factor 8) (outer Serial) (inner Serial)))")
          in
          List.map control ~f:(fun s -> { s with SC.seg_saved = split })
      in
      let hybrid = [ List.hd_exn control; List.last_exn treatment ] in
      let identity segments =
        match
          Autotune.final_identity_of_saved ctx program.comp Ir.Indexing.Empty ~saved:[]
            ~segments:(Some segments)
        with
        | Ok identity -> identity
        | Error failure -> Outcome.raise_failure failure
      in
      let of_hybrid = identity hybrid in
      p_none "a hybrid of two winners has neither one's identity" [ control; treatment ]
        ~f:(fun winner -> SC.equal_final_identity of_hybrid (identity winner));
      let planted = plant ~segments:hybrid ~compiled:(ctx, program.comp) opt in
      let o = tune ~aliasing:true program in
      claim
        [ { o with producer = planted }; o ]
        "stored with its own, it replays"
        (replayed o && right o program))

(* A GPU backend drops a kernel that only zeroes what the next one accumulates into, after the
   schedule's transform: the kernels shipped are then fewer than the segments the entry stores. The
   spec spells the matrix product out: both axes of [d] are output axes, over which [*] is not one
   but a nest of six loops, a billion updates for every sample of every timing window. *)
let accumulating () =
  let a = input "afi_ma" in
  let%op d = a + 1 in
  let%op c = d +* "ki; kj => ij" d in
  {
    comp =
      named "afi_accumulating"
        (Train.forward c |> Asgns.with_requests [ (d.Tensor.value, Tn.Materialize) ]);
    promoted = d.Tensor.value;
    output = c;
  }

(* The CPU presets leave a nest below [cpu_schedule_min_work] unscheduled, and fission folds the
   zeroing into an unscheduled producer: at [d]'s own [n * n] updates it stays a segment. *)
let () =
  Scripted_search.clear_cache_dir cache_dir;
  Utils.with_stated_config
    [ ("cpu_schedule_min_work", Int.to_string (n * n)); ("buffer_aliasing", "false") ]
    (fun () ->
      let program = accumulating () in
      let first = tune ~aliasing:false program in
      let key = Cache_plant_ctx.key snap (SC.canonicalize (lowered program)) in
      let segments, kernels =
        match SC.lookup ~dir:cache_dir ~key with
        | Some { SC.segments = Some segments; final_identity = Recorded kernels; _ } ->
            (segments, List.length kernels)
        | _ -> ([], 0)
      in
      let zeroing =
        List.exists segments ~f:(fun s -> match s.SC.seg_kind with `Zeros -> true | _ -> false)
      in
      let segments = List.length segments in
      Stdlib.Printf.eprintf "segments %d kernels %d (not part of the golden)\n%!" segments kernels;
      claim [ first ] "a zeroing segment: (premise) the stored winner has one"
        (searched first && zeroing);
      claim [ first ] "a zeroing segment: (premise) its kernel ships on a CPU backend, not on a GPU"
        (if is_gpu then kernels < segments else kernels = segments);
      let second = tune ~aliasing:false (accumulating ()) in
      claim [ first; second ]
        "a zeroing segment: an unchanged second compile accepts the stored winner"
        (replayed second && right second program))

(* A placement decision ships a schedule entry, whose identity the splice-segments A/B computes from
   the caller's context ([Train.placement_final_identity]). For the entry's own schedule it has to
   find the identity the search stored. *)
let () =
  Utils.with_stated_config
    [ ("buffer_aliasing", "true"); ("autotune_keep_fraction", "0.0") ]
    (fun () ->
      let a = input "afi_pa" in
      let%op mid = (a *. 2) + 1 in
      let%op out = (mid *. mid) + (mid ++ "ij=>ji") in
      let comp = named "afi_placement" (Train.forward out) in
      let root = Context.auto () in
      let record () =
        (* A retry must search both arms again. A warm schedule would leave no write for the
           identity check to read back. *)
        Scripted_search.clear_cache_dir placement_dir;
        let reports = ref [] and winner = ref None in
        let ((shipped, _), io), _ =
          Scripted_search.scripted ~measure @@ fun () ->
          SC.recording_cache_io (fun () ->
              Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:placement_dir
                ~placement_store:true ~inline_flips:0 ~ship_arm:Train.Measured_winner
                ~report:(fun r -> reports := r :: !reports)
                ~on_ship:(fun s -> winner := s.Train.ship_report)
                root out comp Ir.Indexing.Empty)
        in
        Context.release shipped;
        let keyed = Option.is_some (List.hd_exn !reports).Autotune.timing_identity in
        let unreadable = List.exists !reports ~f:(fun r -> r.Autotune.timings_unreadable > 0) in
        let producer = { Cache_plant.keyed; ios = io } in
        stores := Cache_plant.only `Schedule producer :: !stores;
        (producer, unreadable, !winner)
      in
      let producer, unreadable, winner =
        Cache_plant.require_single_store ~dir:placement_dir ~kind:`Placement
          ~producer:(fun (p, _, _) -> p)
          ~unreadable:(fun (_, u, _) -> u)
          ~retry:record "the placement search stored its decision" (record ())
      in
      let label = "the identity computed under a placement decision is the one its search stored" in
      (* Cold lookups cannot excuse a missing write. Track the verification reads alongside the
         stores of just the kind being checked. *)
      let read kind lookup =
        let writes =
          List.filter (Cache_plant.of_kind kind producer.ios) ~f:(fun op ->
              match op.op with Store -> true | Lookup -> false)
        in
        let entries, reads =
          SC.recording_cache_io (fun () ->
              List.filter_map writes ~f:(fun op -> lookup ~dir:placement_dir ~key:(Some op.key)))
        in
        (entries, writes @ reads)
      in
      match read `Placement SC.lookup_placements with
      | [], ios ->
          (* The script ranks admitted windows. A physically unreadable window still disqualifies
             the comparison from the ordinary placement store. *)
          if unreadable then
            skipped ~aggregation:`Environment ~backend:"unreadable placement timing" label
          else Cache_plant.unless_unkeyed_or_refused ~identity:producer.keyed ios label false
      | [ placed ], _
        when Option.exists winner ~f:(fun r ->
                 String.equal r.Autotune.source_digest placed.SC.outcome_digest) -> (
          let schedules, ios = read `Schedule SC.lookup in
          match
            List.find schedules ~f:(fun (e : SC.entry) ->
                String.equal e.source_digest placed.SC.outcome_digest)
          with
          | None -> Cache_plant.unless_refused ios label false
          | Some entry ->
              p label
                (match
                   Train.placement_final_identity root out comp Ir.Indexing.Empty placed.SC.decision
                     ~saved:entry.SC.saved ~segments:entry.SC.segments
                 with
                | Ok identity -> SC.equal_final_identity identity entry.SC.final_identity
                | Error _ -> false))
      | _ -> p label false)

(* An entry that says nothing of its kernels is refused as saying nothing, never replayed. *)
let () =
  Scripted_search.clear_cache_dir cache_dir;
  Utils.with_stated_config
    [ ("buffer_aliasing", "false") ]
    (fun () ->
      let program = crossed () in
      let opt = lowered program in
      let segments = segments_of ~plan:[ (`Normal, 2); (`Normal, 1) ] opt in
      let planted = plant ~segments opt in
      let o = tune ~aliasing:false program in
      claim
        [ { o with producer = planted }; o ]
        "an entry planted without a final identity is refused, by that reason"
        (refused ~reason:unrecorded o && logged ~reason:unrecorded o && searched o));
  let entry = Cache_plant.entry ~backend:"b" ~source_digest:"d" () in
  let without_field =
    match SC.sexp_of_entry entry with
    | Sexp.List fields ->
        Sexp.List
          (List.filter fields ~f:(function
            | Sexp.List (Sexp.Atom "final_identity" :: _) -> false
            | _ -> true))
    | atom -> atom
  in
  p "a file without the field does not decode"
    ((not (Sexp.equal without_field (SC.sexp_of_entry entry)))
    &&
    match SC.entry_of_sexp without_field with
    | (_ : SC.entry) -> false
    | exception Sexplib.Conv.Of_sexp_error _ -> true)

let () =
  Cache_plant.not_every_store_refused
    ~expected:(List.count !stores ~f:(fun p -> p.Cache_plant.keyed) >= 2)
    "not every schedule-cache store was refused"
    (List.concat_map !stores ~f:(fun p -> p.Cache_plant.ios))
