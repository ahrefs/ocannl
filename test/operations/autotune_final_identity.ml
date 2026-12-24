(* A cached winner is replayed only onto the kernels its times were measured on (ahrefs/ocannl#1000
   §4). The cache key is taken before the winner is known, and a winner's fission can promote
   scratch to the device, which decides what the liveness planner may alias and so which pointers
   keep [restrict]. Two programs can share a key and still get different kernels from one schedule.
   The entry records what its schedule made of the program ([Schedule_cache.final_identity]), and a
   replay that would build something else is refused before code generation, by name.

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
module Cache_plant = Test_utils.Cache_plant
module Observing = Autotune.Make (Scripted_search.Driver)

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let cache_dir = "autotune_cache_final_identity"
let pin_dir = "autotune_cache_final_identity_pin"
let site = Tn.Site "1000:test-setup"
let n = 32
let scratch (t : Tensor.t) = Tn.update_memory_mode t.value Tn.Local site

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let input l =
  TDSL.init ~l ~prec:Ir.Ops.single ~o:[ n; n ] ~f:(fun i -> Float.of_int (i.(0) + (2 * i.(1)))) ()

type program = { comp : Asgns.comp; promoted : Tn.t; output : Tensor.t }

(* [d]'s transposed read is what the tuner's fission cuts at; [s] crosses that cut. *)
let crossed ?(observed = false) () =
  let a = input "afi_a" in
  let%op s = a *. 2 in
  let%op d = a + 1 in
  let%op e = (d *. (d ++ "ij=>ji")) + s in
  scratch s;
  Train.set_materialized d.Tensor.value;
  if observed then Tn.set_observable s.Tensor.value;
  { comp = named "afi_crossed" (Train.forward e); promoted = s.Tensor.value; output = e }

(* Two scratch nodes and an observable virtual one that reads both: it can be replayed, and then
   keeps the buffers it reads from the planner, only once both are on the device. *)
let partly_cut ~observed () =
  let a = input "afi_a" in
  let%op mid = a + 1 in
  let%op other = a + 3 in
  let%op view = mid + other in
  let%op out = view *. 2 in
  List.iter [ mid; other ] ~f:scratch;
  Tn.update_memory_mode view.Tensor.value Tn.Virtual site;
  Tn.set_observable view.Tensor.value;
  if observed then Tn.set_observable mid.Tensor.value;
  { comp = named "afi_partly_cut" (Train.forward out); promoted = mid.Tensor.value; output = out }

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
  log : string list;
  producer : Cache_plant.producer;
}

(* A fissioned candidate wins every search, so what a search stores is a cut. *)
let measure (w : Scripted_search.window) =
  (if String.is_prefix w.label ~prefix:"F_" then 1. else 4.) +. (0.01 *. Float.of_int w.ordinal)

let tune ?(settings = []) ?(cache_dir = cache_dir) ~aliasing program =
  let settings = ("buffer_aliasing", Bool.to_string aliasing) :: settings in
  let report = ref None in
  let (((shipped, observed), ios), record), log =
    Stderr_capture.lines @@ fun () ->
    Scripted_search.scripted ~settings ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            Scripted_search.with_observed_identity (fun () ->
                match
                  Observing.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir ~log:true
                    ~report:(fun r -> report := Some r)
                    (Context.auto ()) program.comp Ir.Indexing.Empty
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
      | Some { Outcome.cause = Illegal_schedule { check; detail }; phase = Transform; _ } ->
          String.equal check "Schedule_cache.final_identity"
          && String.is_prefix detail ~prefix:reason
      | _ -> false)

let logged ~reason o =
  List.exists o.log ~f:(fun line ->
      String.is_substring line ~substring:"re-searching"
      && String.is_substring line ~substring:reason)

let expected program = Scripted_search.untuned ~ctx:(Context.auto ()) program.output program.comp
let right o program = Array.equal Float.equal o.values (expected program)

let key ~aliasing program =
  Utils.with_stated_config
    [ ("buffer_aliasing", Bool.to_string aliasing) ]
    (fun () -> SC.digest (SC.canonicalize (lowered program)))

let stores = ref []

(* A claim rests on the cache operations of the calls it names. *)
let claim outcomes label b =
  Cache_plant.rests_on (List.map outcomes ~f:(fun o -> o.producer)) label b

let tune ?settings ?cache_dir ~aliasing program =
  let o = tune ?settings ?cache_dir ~aliasing program in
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
  p "observing the scratch node does not enter the key"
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
  let tune = tune ~settings ~cache_dir:"" ~aliasing:true in
  let recorded = tune (crossed ()) in
  let again = tune (crossed ()) in
  claim [ recorded; again ] "a pinned winner replays for its own program"
    (Option.is_none recorded.raised && replayed again);
  let observed = tune (crossed ~observed:true ()) in
  claim [ recorded; observed ] "a pin whose final identity differs fails the call by that name"
    (refused ~reason:differs observed && observed.timed = 0
    && Option.exists observed.raised ~f:(String.is_substring ~substring:differs))

let ctx = Context.auto ()
let snap = Cache_plant_ctx.snapshot ctx

let plant ?segments ?base_opt opt =
  let producer = Cache_plant_ctx.plant ?segments ?base_opt ~cache_dir snap (SC.canonicalize opt) in
  stores := !stores @ [ producer ];
  producer

let segments_of ~plan opt =
  let segmentation, tuples =
    Ir.Schedule.or_raise_transform
      (Ir.Schedule.fission_replay ~promote_locals:is_gpu ~plan
         ~schedule:(fun _ seg ->
           Ok
             (Some
                (if is_gpu then Ir.Schedule.default_gpu ~min_parallel:1 ~limits:snap.limits seg
                 else [])))
         ~preset:(fun _ -> Ok [])
         ~zero_sched:(fun _ -> [])
         ~static_indices:[] opt)
  in
  List.map (SC.save_segments segmentation tuples) ~f:fst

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
        let planted = plant ~segments ~base_opt:opt opt in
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

(* The splice-segments A/B replays the control's schedules everywhere but at the targets (gh-1277):
   the hybrid's identity, put together from the two winners', is the one its own transform gives. *)
let () =
  Utils.with_stated_config
    [ ("buffer_aliasing", "true") ]
    (fun () ->
      let opt = lowered (partly_cut ~observed:false ()) in
      let control = segments_of ~plan:[ (`Normal, 1); (`Normal, 2) ] opt in
      let outer, inner = if is_gpu then ("Grid", "Workgroup") else ("Serial", "Serial") in
      let split =
        SC.saved_schedule_of_sexp
          (Sexplib.Sexp.of_string
             (Printf.sprintf "((Split (axis (Base 0)) (factor 8) (outer %s) (inner %s)))" outer
                inner))
      in
      let treatment = List.map control ~f:(fun s -> { s with SC.seg_saved = split }) in
      let targeted i = i = 1 in
      let hybrid =
        List.map2_exn control treatment ~f:(fun c t -> (c, t))
        |> List.mapi ~f:(fun i (c, t) -> if targeted i then t else c)
      in
      let identity segments =
        Autotune.final_identity_of_saved ~facts:snap.facts ~limits:snap.limits
          ~capabilities:snap.capabilities ~static_indices:[] opt ~saved:[] ~segments:(Some segments)
        |> Result.map_error ~f:Outcome.detail_of_cause
        |> Result.ok_or_failwith
      in
      let control = identity control and treatment = identity treatment in
      let hybrid = identity hybrid in
      p "a splice: (premise) the hybrid is neither winner"
        (not (SC.equal_final_identity hybrid control || SC.equal_final_identity hybrid treatment));
      p "a splice of two winners has the final identity its own schedules give"
        (match SC.splice_final_identity ~control ~treatment ~targeted with
        | Ok spliced -> SC.equal_final_identity spliced hybrid
        | Error _ -> false))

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
