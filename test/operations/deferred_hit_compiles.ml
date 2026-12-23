(* gh-ocannl-1440: a deferred schedule-cache hit compiles its schedule once.

   [Autotune.tune_deferred] validates a cached schedule by compiling its replay -- that compile
   tells a stale entry from a sound one and supplies the report's emission census -- and then
   releases it, so a caller running several searches holds nothing resident (gh-ocannl-1408). The
   routine it ships used to be compiled a second time, from the same entry. Now the validating
   compile's code is kept (it holds no working pools) and the shipped routine is that code linked
   again ([Context.link_outcome]).

   Counted, never timed: [Context.backend_compiles] counts completed backend compiles, each report
   carries the compiles its search completed ([compiles], of which [replay_compiles] are a cached
   schedule's), and [Train.shipped.ship_compiles] what the shipped routine's own compile took. The
   claims, through [Train.tune_placements] with scripted (uncontended, deterministic) timings: - a
   cold call ships a searched winner, recompiled once from its saved form; - a warm call replaying
   the recorded placement decision, and a warm call comparing both arms afresh (placement store
   bypassed, both arms cache hits), each ship with no compile; - for every call, the compiles
   counted over the call are its reports' plus the ship's; - every shipped routine computes the cold
   call's output bit for bit. And on [Autotune.tune_deferred] directly: a second [compile_deferred]
   returns the same routine and compiles nothing more; a relink the device refuses ships the untuned
   default in the schedule's place ([Autotune.shipped_substitute]), and that routine still computes
   the output.

   gh-ocannl-1666: a hit compiles nothing but its schedule. The serial baseline used to be compiled
   by every search before the cache lookup and released unrun on a hit; now the base stage lowers
   only, and the baseline is compiled where a search times it. Counted by the reports ([compiles]
   against [replay_compiles]) and by the compile records ([Autotune.install_compile_observer]): on a
   hit the baseline's only record is the base stage's, which lowered and rendered no kernel.

   The mechanism underneath: compiled code holds no working memory until it is linked
   ([Context.compile_lowered], then [Context.link]), which is why keeping it costs a search nothing
   resident. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module FI = Ir.Resource_fault_injection
module SO = Ir.Schedule_outcome
open Verdict.Claims
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant

let n = 8

let cells modulus offset =
  Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus ~offset ~stride:0.5)

let av = cells 7 (-3.)
let bv = cells 5 (-2.)
let nd label values = TDSL.ndarray values ~label:[ label ] ~output_dims:[ n; n ] ()

(* Dyadic inputs: every product and partial sum is exact, so any schedule computes the same bits. *)
let () =
  p_all "loss products and partial sums are f32-exact"
    [ Array.to_list (Array.mapi av ~f:(fun i a -> Float.max 0. (a *. bv.(i)))) ]
    ~f:(Ll_test.exact_partials ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single))

let a = nd "a" av
let b = nd "b" bv
let%op x = a *. b
let%op y = relu x
let%op loss = y ++ "ij => 0"
let comp = Train.forward loss

let () =
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" (Context.backend_name (Context.auto ()))

let cache_dir = "autotune_cache_deferred_hit_compiles"
let () = Scripted_search.clear_cache_dir cache_dir

(* Arm B (materialize-all) faster than arm A, so the measured winner and the recorded decision are
   B's. The searches are told apart by how many reports have been delivered when a window is
   admitted. An arm-A winner on this fixture is [tune_arm_a_replay]'s subject (gh-ocannl-1480: its
   single-kernel crown did not replay, which had looked like a drift caused by arm B's search). *)
let delivered = ref 0

let measure (w : Scripted_search.window) =
  if String.equal w.label "baseline" then 1000.
  else (if !delivered = 0 then 50. else 4.) +. (Float.of_int w.ordinal /. 64.)

type call = {
  reports : Autotune.report list;
  shipped : Train.shipped;
  compiled : int;  (** [Context.backend_compiles] over the whole call. *)
  output : float array;
  ios : SC.cache_io list;  (** The call's schedule-cache and placement-store operations. *)
  identity : bool;  (** Whether this call's single timing-identity read returned a concrete key. *)
  baseline_records : Autotune.compile_record list;
      (** The call's compile records of attempt [baseline], oldest first. *)
}

let records = ref []
let () = Autotune.install_compile_observer (fun r -> records := r :: !records)

let searched (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Searched -> true | _ -> false

let schedule_stores = Cache_plant.store_ledger ()
let placement_stores = Cache_plant.store_ledger ()

let run ?placement_store tag =
  let reports = ref [] and shipped = ref None in
  delivered := 0;
  records := [];
  let before = Context.backend_compiles () in
  let ((ctx, routine), ios), _record =
    Scripted_search.scripted ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir ?placement_store
              ~report:(fun r ->
                Int.incr delivered;
                reports := r :: !reports)
              ~on_ship:(fun s -> shipped := Some s)
              (Context.auto ()) loss comp Ir.Indexing.Empty))
  in
  let compiled = Context.backend_compiles () - before in
  let ctx = Context.run ctx routine in
  let output = Context.get_values ctx loss.Tensor.value in
  Context.release ctx;
  let shipped =
    match !shipped with Some s -> s | None -> failwith (tag ^ ": on_ship was not called")
  in
  let reports = List.rev !reports in
  let baseline_records =
    List.rev (List.filter !records ~f:(fun r -> String.equal r.Autotune.compile_attempt "baseline"))
  in
  List.iter baseline_records ~f:(fun r ->
      Stdio.eprintf
        "%s (not part of the golden): baseline record, stage %s verdict %s kernels %d\n%!" tag
        r.Autotune.compile_stage r.Autotune.compile_verdict
        r.Autotune.compile_cost.Ir.Compile_cost.kernels);
  Stdio.eprintf
    "%s (not part of the golden): shipped %s replayed %b, ship_compiles %d, call compiles %d, \
     reports [%s]\n\
     %!"
    tag shipped.Train.ship_arm shipped.Train.ship_replayed shipped.Train.ship_compiles compiled
    (String.concat ~sep:"; "
       (List.map reports ~f:(fun r ->
            Printf.sprintf "%s compiles %d replay %d"
              (Autotune.outcome_name r.Autotune.outcome)
              r.Autotune.compiles r.Autotune.replay_compiles)));
  let identity =
    match shipped.Train.ship_report with
    | Some r -> Option.is_some r.Autotune.timing_identity
    | None -> (
        match reports with
        | r :: _ -> Option.is_some r.Autotune.timing_identity
        | [] -> failwith (tag ^ ": tune_placements delivered no report"))
  in
  (* A warm miss can search and store again. Count the searches and the decision independently of
     the cache operations they were supposed to produce. *)
  let producer = { Cache_plant.keyed = identity; ios } in
  Cache_plant.charge schedule_stores ~dir:cache_dir ~bound:(List.count reports ~f:searched)
    (Cache_plant.only `Schedule producer);
  let records_decision = Option.value placement_store ~default:true && not shipped.ship_replayed in
  Cache_plant.charge placement_stores ~dir:cache_dir ~bound:(Bool.to_int records_decision)
    (Cache_plant.only `Placement producer);
  { reports; shipped; compiled; output; ios; identity; baseline_records }

let replay (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

(* gh-ocannl-1666: a cache hit's search compiled nothing but its replay. *)
let compiled_only_its_replay (r : Autotune.report) =
  r.Autotune.compiles = r.Autotune.replay_compiles

(* ... and its baseline was lowered, never rendered: every record of attempt [baseline] is the base
   stage's, a lowering with no kernel, and there is one per search. *)
let baseline_only_lowered c =
  List.length c.baseline_records = List.length c.reports
  && List.for_all c.baseline_records ~f:(fun r ->
      String.equal r.Autotune.compile_stage "base_compile"
      && String.equal r.Autotune.compile_verdict "lowered"
      && r.Autotune.compile_cost.Ir.Compile_cost.kernels = 0)

let accounted tag c =
  p
    (tag ^ ": the call's compiles are its reports' plus the ship's")
    (c.compiled
    = List.sum (module Int) c.reports ~f:(fun r -> r.Autotune.compiles) + c.shipped.ship_compiles)

(* What one compile of the routine counts: 1 where the device compile happens with the code
   generation (cc, CUDA, HIP), 2 where the backend defers it to the first link (Metal). *)
let one_compile =
  let before = Context.backend_compiles () in
  let ctx, _routine = Context.compile (Context.auto ()) comp Ir.Indexing.Empty in
  let counted = Context.backend_compiles () - before in
  Context.release ctx;
  counted

let cold = run "cold"
let warm = run "warm"
let bypass = run ~placement_store:false "bypass"

(* Every claim about a warm hit rests on the cold call's stores and the warm lookups: where either
   call had no timing identity (no cache key) or the filesystem refused one of them, it is an
   environment skip, never a pass. *)
let hit_claim ~identity ios label b = Cache_plant.unless_unkeyed_or_refused ~identity ios label b

let () =
  p "cold: both arms searched, and the A/B winner, arm B, shipped un-replayed"
    (List.length cold.reports = 2
    && List.for_all cold.reports ~f:searched
    && String.equal cold.shipped.ship_arm "B"
    && not cold.shipped.ship_replayed);
  p "cold: the searched winner's shipped routine is one compile, from its saved form"
    (one_compile >= 1 && cold.shipped.ship_compiles = one_compile);
  p_all "cold: no search replayed a cached schedule" cold.reports ~f:(fun r ->
      r.Autotune.replay_compiles = 0);
  accounted "cold" cold;
  let warm_ios = cold.ios @ warm.ios in
  let warm_id = cold.identity && warm.identity in
  hit_claim ~identity:warm_id warm_ios
    "warm: the recorded decision replayed in one search, a schedule-cache hit"
    (warm.shipped.ship_replayed && match warm.reports with [ r ] -> replay r | _ -> false);
  hit_claim ~identity:warm_id warm_ios "warm: the hit compiled its schedule once, to validate it"
    (match warm.reports with [ r ] -> r.Autotune.replay_compiles = one_compile | _ -> false);
  hit_claim ~identity:warm_id warm_ios
    "warm: the shipped routine took no compile -- the validated code, linked again"
    (warm.shipped.ship_compiles = 0);
  hit_claim ~identity:warm_id warm_ios
    "warm: the hit compiled nothing but its schedule -- no serial baseline"
    (match warm.reports with [ r ] -> replay r && compiled_only_its_replay r | _ -> false);
  hit_claim ~identity:warm_id warm_ios "warm: its baseline was lowered, never rendered"
    (baseline_only_lowered warm);
  accounted "warm" warm;
  let shipped_report = bypass.shipped.ship_report in
  let bypass_ios = cold.ios @ bypass.ios in
  let bypass_id = cold.identity && bypass.identity in
  hit_claim ~identity:bypass_id bypass_ios
    "bypass: both arms compared afresh, and arm B shipped, a schedule-cache hit"
    (List.length bypass.reports = 2
    && (not bypass.shipped.ship_replayed)
    && String.equal bypass.shipped.ship_arm "B"
    && Option.exists shipped_report ~f:replay);
  hit_claim ~identity:bypass_id bypass_ios "bypass: that hit compiled its schedule once"
    (Option.exists shipped_report ~f:(fun r -> r.Autotune.replay_compiles = one_compile));
  hit_claim ~identity:bypass_id bypass_ios "bypass: the shipped arm took no compile"
    (bypass.shipped.ship_compiles = 0);
  hit_claim ~identity:bypass_id bypass_ios
    "bypass: each arm's hit compiled nothing but its schedule"
    (List.length bypass.reports = 2
    && List.for_all bypass.reports ~f:(fun r -> replay r && compiled_only_its_replay r));
  hit_claim ~identity:bypass_id bypass_ios "bypass: no baseline was rendered"
    (baseline_only_lowered bypass);
  (* Where a search times its baseline, it compiles it: on a CPU backend the cold searches' records
     are not only the base compile's, so the claims above are not vacuous for want of any baseline
     compile. A GPU backend never dispatches the serial form (gh-ocannl-532), so it compiles
     none. *)
  let dispatched =
    not (Ir.Backend_intf.binds_hardware_grid (Context.backend_facts (Context.auto ())))
  in
  p
    "cold: each search compiled its serial baseline exactly where it is dispatched (CPU), after \
     the base compile"
    (List.length cold.baseline_records = (if dispatched then 2 else 1) * List.length cold.reports
    && List.count cold.baseline_records ~f:(fun r ->
           String.equal r.Autotune.compile_stage "baseline_compile"
           && String.equal r.Autotune.compile_verdict "compiled")
       = if dispatched then List.length cold.reports else 0);
  accounted "bypass" bypass;
  p_all2 "warm: the relinked routine computes the cold output bit for bit" warm.output cold.output
    ~f:Float.equal;
  p_all2 "bypass: the relinked routine computes the cold output bit for bit" bypass.output
    cold.output ~f:Float.equal

(* --- On [Autotune.tune_deferred] directly, warm. --- *)

(* Arm B's context: what its cached entry was searched in. *)
let materialized () =
  let embedded = ref [] in
  Tensor.iter_embedded loss ~f:(fun tn -> embedded := tn :: !embedded);
  Context.decide_materialized (Context.auto ()) !embedded

(* [call_compiles] counts the [tune_deferred] call, [shipping] every [compile_deferred] after it, as
   [Train.tune_placements] counts its [ship_compiles]: both per domain, and these run on this
   one. *)
let deferred ?refuse () =
  let report = ref None in
  let before = Context.backend_compiles () in
  let (d, ios), _record =
    Scripted_search.scripted ~measure (fun () ->
        SC.recording_cache_io (fun () ->
            Autotune.tune_deferred ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
              ~report:(fun r -> report := Some r)
              (materialized ()) comp Ir.Indexing.Empty))
  in
  let call_compiles = Context.backend_compiles () - before in
  Option.iter !report ~f:(fun r ->
      Cache_plant.charge schedule_stores ~dir:cache_dir
        ~bound:(Bool.to_int (searched r))
        { Cache_plant.keyed = Option.is_some r.Autotune.timing_identity; ios });
  let refused = ref 0 in
  let shipping = ref 0 in
  let counted f =
    let before = Context.backend_compiles () in
    Exn.protect ~f ~finally:(fun () ->
        shipping := !shipping + (Context.backend_compiles () - before))
  in
  let compile () =
    counted @@ fun () ->
    match refuse with
    | None -> Autotune.compile_deferred d
    | Some () ->
        FI.with_callback
          (function
            | FI.Delta_pool_allocated when !refused = 0 ->
                Int.incr refused;
                raise
                  (SO.Device_memory_exhausted
                     {
                       backend = "simulated";
                       requested = 1;
                       free = Some 0;
                       detail = "gh-ocannl-1440 simulated refusal of the shipping relink";
                     })
            | _ -> ())
          ~f:(fun () -> Autotune.compile_deferred d)
  in
  (d, !report, call_compiles, compile, shipping, refused, cold.ios @ ios)

let run_routine (ctx, routine) =
  let ctx = Context.run ctx routine in
  let values = Context.get_values ctx loss.Tensor.value in
  Context.release ctx;
  values

let report_keyed tag = function
  | Some r -> Option.is_some r.Autotune.timing_identity
  | None -> failwith (tag ^ ": tune_deferred delivered no report")

let () =
  let d, report, call_compiles, compile, shipping, _, ios = deferred () in
  let def_id = cold.identity && report_keyed "deferred" report in
  hit_claim ~identity:def_id ios "deferred: the warm search is a cache hit"
    (Option.exists report ~f:replay);
  (* The call compiled only what its report counts, and on a hit that is the replay alone: a ship
     compiled before the report would be counted beside it, one compiled after outside it. *)
  hit_claim ~identity:def_id ios "deferred: nothing compiled for the ship before compile_deferred"
    (Option.exists report ~f:(fun r ->
         r.Autotune.compiles = call_compiles && compiled_only_its_replay r));
  let first = compile () in
  let second = compile () in
  hit_claim ~identity:def_id ios
    "deferred: the shipped routine is the validated code linked again, no compile"
    (!shipping = 0 && not (Autotune.shipped_substitute d));
  p "deferred: a second compile_deferred returns the same routine"
    (phys_equal (fst first) (fst second) && phys_equal (snd first) (snd second));
  p_all2 "deferred: it computes the cold output bit for bit" (run_routine first) cold.output
    ~f:Float.equal;
  let d, report_refused, _, compile, shipping, refused, ios = deferred ~refuse:() () in
  let refused_id = cold.identity && report_keyed "refused relink" report_refused in
  let shipped = compile () in
  hit_claim ~identity:refused_id ios
    "refused relink: the device refused the relink's allocation once" (!refused = 1);
  hit_claim ~identity:refused_id ios
    "refused relink: the untuned default shipped in the schedule's place"
    (Autotune.shipped_substitute d && !shipping >= 1);
  p_all2 "refused relink: the untuned default computes the cold output bit for bit"
    (run_routine shipped) cold.output ~f:Float.equal

(* One placement per cold run. Give a transient refusal a second independent chance without
   disturbing the warm searches above. *)
let () =
  Scripted_search.clear_cache_dir cache_dir;
  ignore (run "second cold" : call);
  Cache_plant.judge_stores schedule_stores ~dir:cache_dir
    "deferred hits: not every schedule store was refused";
  Cache_plant.judge_stores placement_stores ~dir:cache_dir
    "deferred hits: not every placement store was refused"

(* --- Compiled code holds no working memory: a link allocates the routine's, so the code a deferred
   hit keeps leaves nothing resident. --- *)

let () =
  let live () = (Ir.Alloc_census.snapshot ()).Ir.Alloc_census.live_working_bytes in
  let ctx = Context.auto () in
  let before = live () in
  let code = Context.compile_lowered ctx (Context.lower ctx comp Ir.Indexing.Empty) in
  p "compiled code: it holds no working bytes before its link" (live () = before);
  let linked, _ = Context.link code in
  Context.release linked;
  p "compiled code: nor after its routine is released" (live () = before)

let () = Stdio.printf "deferred_hit_compiles: done\n"
