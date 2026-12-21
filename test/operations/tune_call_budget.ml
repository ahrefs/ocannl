(* gh-ocannl-1440: one wall-clock budget for a whole [Train.tune_placements] call.

   [tune_call_budget_seconds] (here [?call_budget]) runs one clock from the start of the call. Each
   search the call starts gets a share: what is left, divided among the searches still planned --
   the arms not yet searched plus the flip slots ([inline_flips] before the decision surface is
   read, then the surface's alternatives if fewer) -- and is cut at its share by
   [autotune_budget_seconds]' rule: a non-floor attempt starts only while the search's elapsed time
   is below it. Both arms always search; the flip refinement starts no alternative once the call's
   budget is spent.

   Never timed: both clocks are virtual, counted in candidate attempts
   ([Autotune.on_candidate_attempt], whose first attempt in every search is its "baseline" base
   compile). The call's clock ([Autotune.call_budget_elapsed]) reads the attempts since the call
   started, a search's ([Autotune.budget_elapsed]) those since its own baseline. Timings are
   scripted (arm A fast, arm B slow, every flip hopeless), on cc. The claims, for budgets that cut
   inside arm A, inside the flip chain, and nowhere: - every report carries the call's budget, and
   its share is exactly what was left when its search started divided by the searches still planned,
   from the attempts the test counted; - within each search, no non-floor attempt started at or past
   its share; - no flip search started once the call's budget was spent, while both arms always
   reported; - a tighter per-search budget wins over the share; - the shipped routine computes the
   untuned output bit for bit; - and the budget cuts: the tight call attempts fewer candidates and
   measures fewer flips than the unbudgeted control. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

let backend_name = Context.backend_name (Context.cpu ())

(* The untuned floor a cc search attempts whatever its budget: the default-pipeline seed. *)
let is_floor label =
  String.equal label "baseline"
  || Option.exists
       (Autotune.default_seed_label ~facts:(Context.backend_facts_of_name backend_name))
       ~f:(String.equal label)

let inline_flips = 2

let n = 8
and m = 4

let nd label d modulus offset =
  TDSL.ndarray
    (Array.init (d * d) ~f:(Ll_test.cycle_flat ~dims:[| d; d |] ~modulus ~offset ~stride:0.5))
    ~label:[ label ] ~output_dims:[ d; d ] ()

(* Two branches of different dims: flip candidates, and no structural twins among them. *)
let a1 = nd "a1" n 7 0.
let b1 = nd "b1" n 5 (-2.)
let a3 = nd "a3" m 7 0.
let b3 = nd "b3" m 5 (-2.)
let%op x1 = a1 *. b1
let%op y1 = relu x1
let%op x3 = a3 *. b3
let%op y3 = relu x3
let%op loss = y1 ++ "ij => 0" + (y3 ++ "ij => 0")
let comp = Train.forward loss

let reference =
  let ctx, routine = Context.compile (Context.cpu ()) comp Ir.Indexing.Empty in
  let ctx = Context.run ctx routine in
  let values = Context.get_values ctx loss.Tensor.value in
  Context.release ctx;
  values

let total_alternatives =
  let surface = Autotune.placement_surface (Context.cpu ()) comp Ir.Indexing.Empty in
  List.sum
    (module Int)
    surface.Autotune.ps_candidates
    ~f:(fun fc -> List.length fc.LL.fc_alternatives)

(* One search as the test saw it: its attempts' labels, the call's attempts before it started, and
   its report. *)
type search = { attempts : string list; started_at : int; report : Autotune.report; flip : bool }

type call = {
  searches : search list;
  output : float array;
  total_attempts : int;
  replayed : bool;  (** Whether the shipped placement was the placement store's, replayed. *)
  flips_budget : int;  (** The call's [inline_flips]. *)
  keyed : bool;  (** Whether the search root had a concrete timing identity. *)
  ios : SC.cache_io list;  (** Every cache I/O operation the call performed. *)
}

(* Each call searches in a cache of its own: a search must not replay another call's crown. *)
(* [?jump] is virtual time the call's clock gains once both arms have reported -- the wall time a
   decision-surface lowering might take -- so a budget the arms leave untouched is spent before the
   flips. [?warm] keeps the cache directory an earlier call left. *)
let run ?call_budget ?(settings = []) ?(placement_store = false) ?(jump = 0.) ?(warm = false)
    ?(flips_budget = inline_flips) ~cache_dir tag =
  if not warm then Scripted_search.clear_cache_dir cache_dir;
  let replayed = ref false in
  (* Each attempt with the search it belongs to: a "baseline" attempt opens a search. *)
  let attempts = ref [] and n_searches = ref 0 in
  let reports = ref [] and n_arm = ref 0 in
  let script _ = match !n_arm with 0 -> 4.0 | 1 -> 50.0 | _ -> 100.0 in
  let on_attempt label =
    if String.equal label "baseline" then Int.incr n_searches;
    attempts := (!n_searches, label) :: !attempts
  in
  let search_attempts () =
    List.count !attempts ~f:(fun (s, _) -> s = !n_searches) |> Float.of_int
  in
  let (root, (ctx, routine), ios), _record =
    Autotune.Seam.with_value Autotune.on_candidate_attempt on_attempt @@ fun () ->
    Autotune.Seam.with_value Autotune.call_budget_elapsed (fun _real ->
        Float.of_int (List.length !attempts) +. if !n_arm >= 2 then jump else 0.)
    @@ fun () ->
    Autotune.Seam.with_value Autotune.budget_elapsed (fun _real -> search_attempts ()) @@ fun () ->
    Scripted_search.scripted ~settings
      ~measure:(fun _ -> script ())
      (fun () ->
        let root = Context.cpu () in
        let compiled, ios =
          SC.recording_cache_io (fun () ->
              Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir ~placement_store
                ~inline_flips:flips_budget ?call_budget
                ~on_ship:(fun s -> replayed := s.Train.ship_replayed)
                ~report:(fun r ->
                  Int.incr n_arm;
                  reports := (false, r) :: !reports)
                ~flip_report:(fun r -> reports := (true, r) :: !reports)
                root loss comp Ir.Indexing.Empty)
        in
        (root, compiled, ios))
  in
  let ctx = Context.run ctx routine in
  let output = Context.get_values ctx loss.Tensor.value in
  Context.release ctx;
  Context.release root;
  let attempts = List.rev !attempts and reports = List.rev !reports in
  let keyed =
    match reports with
    | (_, r) :: _ -> Option.is_some r.Autotune.timing_identity
    | [] -> failwith (tag ^ ": tune_placements delivered no report")
  in
  let searches =
    List.mapi reports ~f:(fun i (flip, report) ->
        let own = List.filter_map attempts ~f:(fun (s, l) -> Option.some_if (s = i + 1) l) in
        let started_at = List.count attempts ~f:(fun (s, _) -> s <= i) in
        { attempts = own; started_at; report; flip })
  in
  Stdio.eprintf "%s (not part of the golden): %d attempts; %s\n%!" tag (List.length attempts)
    (String.concat ~sep:" | "
       (List.map searches ~f:(fun s ->
            Printf.sprintf "%s@%d share %s: %s"
              (if s.flip then "flip" else "arm")
              s.started_at
              (Option.value_map s.report.Autotune.call_share_s ~default:"-"
                 ~f:(Printf.sprintf "%.4g"))
              (String.concat ~sep:"," s.attempts))));
  ( {
      searches;
      output;
      total_attempts = List.length attempts;
      replayed = !replayed;
      flips_budget;
      keyed;
      ios;
    },
    List.length attempts = List.length (List.concat_map searches ~f:(fun s -> s.attempts)) )

let arms c = List.filter c.searches ~f:(fun s -> not s.flip)
let flips c = List.filter c.searches ~f:(fun s -> s.flip)

(* The share each search should have had: what was left when it started, over the searches still
   planned then. *)
let expected_shares ~budget c =
  let measured = ref 0 in
  List.mapi c.searches ~f:(fun i s ->
      let left =
        match i with
        | 0 -> 2 + c.flips_budget
        | 1 -> 1 + c.flips_budget
        | _ ->
            (* The flip budget left, or the alternatives not yet considered if fewer, the current
               one included: this fixture has no twins and prunes nothing, so every alternative
               considered before it was measured. *)
            let l = max 1 (min (c.flips_budget - !measured) (total_alternatives - !measured)) in
            Int.incr measured;
            l
      in
      (budget -. Float.of_int s.started_at) /. Float.of_int left)

let check ~tag ?per_search ~budget (c, every_attempt_attributed) =
  p (tag ^ ": every attempt belongs to a reported search") every_attempt_attributed;
  p (tag ^ ": both arms searched and reported, in position") (List.length (arms c) = 2);
  p_all (tag ^ ": every report carries the call's budget") c.searches ~f:(fun s ->
      Option.equal Float.equal s.report.Autotune.call_budget_s (Some budget));
  p
    (tag ^ ": each search's share is what was left over the searches still planned")
    (List.equal (Option.equal Float.equal)
       (List.map c.searches ~f:(fun s -> s.report.Autotune.call_share_s))
       (List.map (expected_shares ~budget c) ~f:Option.some));
  p_all (tag ^ ": no non-floor attempt started at or past its search's cut") c.searches ~f:(fun s ->
      (* A report with no share was cut by nothing the call set: the claim fails for it. *)
      Option.value_map s.report.Autotune.call_share_s ~default:false ~f:(fun share ->
          let share = Float.max 0. share in
          let cut = Option.value_map per_search ~default:share ~f:(Float.min share) in
          List.for_alli s.attempts ~f:(fun i label -> is_floor label || Float.(of_int i < cut))));
  p_empty
    (tag ^ ": no flip search started once the call's budget was spent")
    ~over:c.searches
    (List.filter (flips c) ~f:(fun s -> Float.(of_int s.started_at >= budget)));
  p_all2
    (tag ^ ": the shipped routine computes the untuned output bit for bit")
    c.output reference ~f:Float.equal

(* --- the setting --- *)

let () =
  let parse v =
    Scripted_search.with_settings [ ("tune_call_budget_seconds", v) ] Autotune.call_budget_setting
  in
  p "setting: a positive number of seconds is a call budget"
    (Option.equal Float.equal (parse "90") (Some 90.));
  p_all "setting: empty, zero and negative mean none" [ ""; "0"; "-1" ] ~f:(fun v ->
      Option.is_none (parse v));
  p "setting: unparsable text is refused, naming the key"
    (match parse "soon" with
    | _ -> false
    | exception Utils.Invalid_config_value { key; _ } -> String.equal key "tune_call_budget_seconds")

(* --- the control and three budgets --- *)

let control_cache_dir = "autotune_cache_call_budget_control"
let tight_cache_dir = "autotune_cache_call_budget_tight"
let mid_cache_dir = "autotune_cache_call_budget_mid"
let generous_cache_dir = "autotune_cache_call_budget_generous"
let per_search_cache_dir = "autotune_cache_call_budget_per_search"
let control, _ = run ~cache_dir:control_cache_dir "control"

let () =
  p_all "control: no call budget on any report" control.searches ~f:(fun s ->
      Option.is_none s.report.Autotune.call_budget_s);
  p "control: the flip chain measured flips" (not (List.is_empty (flips control)))

(* Spent inside arm A: its share is 3/(2+2) attempts. *)
let tight = run ~call_budget:3. ~cache_dir:tight_cache_dir "tight"

(* Spent inside the flip chain. With 7 attempts, arm A's share of 7/4 admits the baseline, one
   candidate and the floor (3 attempts), arm B's of 4/3 the same (6), and the first flip's of 1/2
   its baseline (7): the budget is spent before the second flip. A menu change that moves these
   counts moves where 7 cuts, which the two "mid" claims below say. *)
let mid_budget = 7.
let mid = run ~call_budget:mid_budget ~cache_dir:mid_cache_dir "mid"
let generous = run ~call_budget:10000. ~cache_dir:generous_cache_dir "generous"

(* A flip budget past the surface's alternatives, so the alternatives left decide the divisor
   (review round 3: the alternative being searched is among them). *)
let all_slots_cache_dir = "autotune_cache_call_budget_all_slots"

let all_slots =
  run ~call_budget:10000. ~flips_budget:(total_alternatives + 1) ~cache_dir:all_slots_cache_dir
    "all-slots"

let per_search =
  run ~call_budget:10000.
    ~settings:[ ("autotune_budget_seconds", "1") ]
    ~cache_dir:per_search_cache_dir "per-search"

let () =
  check ~tag:"tight" ~budget:3. tight;
  check ~tag:"mid" ~budget:mid_budget mid;
  check ~tag:"generous" ~budget:10000. generous;
  check ~tag:"all-slots" ~budget:10000. all_slots;
  check ~tag:"per-search" ~per_search:1. ~budget:10000. per_search;
  let tight, _ = tight and mid, _ = mid and generous, _ = generous and per_search, _ = per_search in
  p "tight: the call attempted fewer candidates than the control"
    (tight.total_attempts < control.total_attempts);
  p_empty "tight: the budget was spent before the flips, so none was measured" ~over:tight.searches
    (flips tight);
  p "mid: the chain measured a flip, then stopped short of the control's flips"
    (List.length (flips mid) >= 1 && List.length (flips mid) < List.length (flips control));
  p "generous: a budget never spent changes nothing the control did"
    (generous.total_attempts = control.total_attempts
    && List.length (flips generous) = List.length (flips control));
  p_all "generous: no search was cut" generous.searches ~f:(fun s ->
      not s.report.Autotune.budget_cut);
  p_all "per-search: every report carries the per-search budget, the tighter cut"
    per_search.searches ~f:(fun s -> Option.equal Float.equal s.report.Autotune.budget_s (Some 1.))

(* --- the placement store: ordinary caches skip cut chains; a pin directory records them --- *)

let recorded_cache_dir = "autotune_cache_call_budget_recorded"
let stopped_cache_dir = "autotune_cache_call_budget_stopped"
let pinned_stopped_cache_dir = "autotune_cache_call_budget_pinned_stopped"
let pinned_tight_cache_dir = "autotune_cache_call_budget_pinned_tight"

let stored_placement ~cache_dir =
  SC.recording_cache_io (fun () ->
      match
        List.filter (SC.entry_keys ~dir:cache_dir) ~f:(String.is_prefix ~prefix:"placements-")
      with
      | [ k ] -> SC.lookup_placements ~dir:cache_dir ~key:(Some k)
      | _ -> None)

let () =
  (* The control: a budget nothing spends, so the decision is recorded and the next call, with no
     budget, replays it. *)
  let recorded, _ =
    run ~call_budget:10000. ~placement_store:true ~cache_dir:recorded_cache_dir "recorded"
  in
  let after_recorded, _ =
    run ~placement_store:true ~warm:true ~cache_dir:recorded_cache_dir "after-recorded"
  in
  (* The arms' shares are never reached, but the clock jumps past the budget before the flips. *)
  let stopped, _ =
    run ~call_budget:1000. ~jump:1000. ~placement_store:true ~cache_dir:stopped_cache_dir "stopped"
  in
  let after_stopped, _ =
    run ~placement_store:true ~warm:true ~cache_dir:stopped_cache_dir "after-stopped"
  in
  (* Under a pin directory, the cut decision is persisted with [call_budget_stopped_flips = true]
     and replayed by an unbudgeted pinned call, while an ordinary unpinned call ignores it. *)
  let pinned_stopped, _ =
    run ~call_budget:1000. ~jump:1000. ~placement_store:true
      ~settings:[ ("autotune_pin_dir", pinned_stopped_cache_dir) ]
      ~cache_dir:pinned_stopped_cache_dir "pinned-stopped"
  in
  let pinned_stopped_entry, pinned_stopped_verify =
    stored_placement ~cache_dir:pinned_stopped_cache_dir
  in
  let after_pinned_stopped, _ =
    run ~placement_store:true ~warm:true
      ~settings:[ ("autotune_pin_dir", pinned_stopped_cache_dir) ]
      ~cache_dir:pinned_stopped_cache_dir "after-pinned-stopped"
  in
  let ordinary_after_pinned, _ =
    run ~placement_store:true ~warm:true ~cache_dir:pinned_stopped_cache_dir "ordinary-after-pinned"
  in
  (* A tight call budget cuts both the arms' shares ([budget_cut = true]) and the flips: under a pin
     directory the decision is still recorded and replayed without a budget. *)
  let pinned_tight, _ =
    run ~call_budget:3. ~placement_store:true
      ~settings:[ ("autotune_pin_dir", pinned_tight_cache_dir) ]
      ~cache_dir:pinned_tight_cache_dir "pinned-tight"
  in
  let pinned_tight_entry, pinned_tight_verify =
    stored_placement ~cache_dir:pinned_tight_cache_dir
  in
  let after_pinned_tight, _ =
    run ~placement_store:true ~warm:true
      ~settings:[ ("autotune_pin_dir", pinned_tight_cache_dir) ]
      ~cache_dir:pinned_tight_cache_dir "after-pinned-tight"
  in
  p_all ~min:2 "recorded: no search was cut" recorded.searches ~f:(fun s ->
      not s.report.Autotune.budget_cut);
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(recorded.keyed && after_recorded.keyed)
    (Cache_plant.of_kind `Placement (recorded.ios @ after_recorded.ios))
    "recorded: the next call replays the recorded decision"
    (after_recorded.replayed && List.length after_recorded.searches = 1);
  p_all ~min:2 "stopped: no search was cut by its share" stopped.searches ~f:(fun s ->
      not s.report.Autotune.budget_cut);
  p_empty "stopped: the call's budget stopped the flips before any" ~over:stopped.searches
    (flips stopped);
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(stopped.keyed && after_stopped.keyed)
    (Cache_plant.of_kind `Placement after_stopped.ios)
    "stopped: nothing was recorded, so the next call compares the arms afresh"
    ((not after_stopped.replayed) && List.length (arms after_stopped) = 2);
  p_empty "pinned stopped: the call's budget stopped the flips before any"
    ~over:pinned_stopped.searches (flips pinned_stopped);
  Cache_plant.unless_unkeyed_or_refused ~identity:pinned_stopped.keyed
    (pinned_stopped.ios @ pinned_stopped_verify)
    "pinned stopped: recorded with call_budget_stopped_flips = true"
    (Option.exists pinned_stopped_entry ~f:(fun e -> e.SC.call_budget_stopped_flips));
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(pinned_stopped.keyed && after_pinned_stopped.keyed)
    (pinned_stopped.ios @ after_pinned_stopped.ios)
    "pinned stopped: an unbudgeted pinned call replays the cut decision"
    (after_pinned_stopped.replayed && List.length after_pinned_stopped.searches = 1);
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(pinned_stopped.keyed && ordinary_after_pinned.keyed)
    (pinned_stopped.ios @ ordinary_after_pinned.ios)
    "pinned stopped: an ordinary unpinned call ignores the cut placement entry"
    ((not ordinary_after_pinned.replayed) && List.length (arms ordinary_after_pinned) = 2);
  p_exists "pinned tight: at least one arm search was cut by its share" pinned_tight.searches
    ~f:(fun s -> s.report.Autotune.budget_cut);
  p_empty "pinned tight: the call's budget stopped the flips before any" ~over:pinned_tight.searches
    (flips pinned_tight);
  Cache_plant.unless_unkeyed_or_refused ~identity:pinned_tight.keyed
    (pinned_tight.ios @ pinned_tight_verify)
    "pinned tight: recorded with call_budget_stopped_flips = true"
    (Option.exists pinned_tight_entry ~f:(fun e -> e.SC.call_budget_stopped_flips));
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(pinned_tight.keyed && after_pinned_tight.keyed)
    (pinned_tight.ios @ after_pinned_tight.ios)
    "pinned tight: an unbudgeted pinned call replays the cut-arm decision"
    (after_pinned_tight.replayed && List.length after_pinned_tight.searches = 1);
  Cache_plant.not_every_store_refused ~expected:recorded.keyed
    "recorded directory: its stores were not all refused"
    (List.filter (recorded.ios @ after_recorded.ios) ~f:(fun (io : SC.cache_io) ->
         String.equal io.dir recorded_cache_dir));
  Cache_plant.not_every_store_refused ~expected:stopped.keyed
    "stopped directory: its stores were not all refused"
    (List.filter (stopped.ios @ after_stopped.ios) ~f:(fun (io : SC.cache_io) ->
         String.equal io.dir stopped_cache_dir));
  Cache_plant.not_every_store_refused ~expected:pinned_stopped.keyed
    "pinned stopped directory: its stores were not all refused"
    (List.filter (pinned_stopped.ios @ after_pinned_stopped.ios) ~f:(fun (io : SC.cache_io) ->
         String.equal io.dir pinned_stopped_cache_dir));
  Cache_plant.not_every_store_refused ~expected:pinned_tight.keyed
    "pinned tight directory: its stores were not all refused"
    (List.filter (pinned_tight.ios @ after_pinned_tight.ios) ~f:(fun (io : SC.cache_io) ->
         String.equal io.dir pinned_tight_cache_dir))

let () = Stdio.printf "tune_call_budget: done\n"
