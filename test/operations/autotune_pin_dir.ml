(* gh-ocannl-2797, gh-ocannl-2874: a crowned schedule and placement decision pinned across processes
   ([autotune_pin_dir]).

   Before the key, nothing carried a crown from one process to the next except the schedule cache,
   and the cache stores nothing for a search any of whose timing windows was refused; tests empty
   their cache directory first anyway. A near-tie crown was then a coin flip per process. A pin
   directory replaces every schedule store of the process (the configured one, any a caller passes,
   and [Train.tune_placements]' placement store), keeps a search's timed crown even when other
   windows were refused, replays kept pins strictly when another process wins a concurrent pin
   publication, records measured placement decisions keep-first (including chains stopped by
   [tune_call_budget_seconds], stamped with [call_budget_stopped_flips]), and replays pinned crowns
   and placements strictly without timing anything.

   Claimed over [Fissioned_chain]'s small menu on cc, its rankings scripted ([Scripted_search]) by
   each candidate's label and schedule digest, across fresh child processes of this executable:

   - a recording child ranks the candidates one way (the first fastest) and refuses one candidate's
   every window; it crowns X and keeps it in the pin directory despite the refusal; - a control
   child, no pin, ranks them the other way (the last fastest) into an ordinary cache directory: it
   crowns some Y other than X -- so the reversed ranking would not crown X by itself -- and leaves Y
   stored there as a competing winner; - two replay children rank the candidates the reversed way
   too, with the pin set and that ordinary directory passed explicitly: one through [Autotune.tune],
   one through [Autotune.tune_deferred] and [Autotune.compile_deferred]. Each replays X's schedule
   (under the replay's own [W_saved]/[F_saved] label, not the label it was timed under), attempts
   nothing past the base lowering and times nothing, never touches the ordinary directory, ships
   what it reports (no substitute), and computes the untuned output bit for bit; - the same three
   roles over [Train.tune_placements], on a chain whose two placement arms are different programs
   (distinct keys): the recording ranking ships arm A with a refused window, so under
   [autotune_pin_dir] the placement store records the measured decision keep-first, while the
   control's reversed ranking ships arm B into an ordinary cache. The reversed-ranking pinned replay
   replays arm A directly from the placement store with the recorded schedule, timing nothing.

   Then, in this process: a pinned entry that cannot replay (a planted whole-routine schedule with a
   dangling minted-symbol reference, gh-ocannl-1242's shape) ends the call as a
   [Pre_search_failure], with the search on and off, attempting nothing past the base lowering and
   storing nothing over the pin. A pin another process commits after this one finished searching but
   before it publishes (planted at the winner-replay point that precedes publication) is kept rather
   than stored over. A crown whose validating replay is refused ([Resource_fault_injection],
   gh-ocannl-2416's shape) is not pinned. A deferred pinned replay whose final link is refused fails
   [Autotune.compile_deferred], after the call reported [Cache_replay], rather than shipping a
   substitute. A budget-cut crown pinned by a budgeted search replays into an unbudgeted call. A
   search that raises (at its publication, or at the read of its output) leaves no context it
   created unreleased, a failing release still releases the rest, and a context its caller supplied
   still compiles and runs. Before any of it, the producer protocol the children report through
   carries any directory, key and refusal, and refuses a malformed record.

   The cache absorbs a filesystem refusal by design, so every claim resting on cache operations
   follows the shared rule ([Test_utils.Cache_plant]): skipped without a concrete timing identity
   (nothing is keyed), waived where one of the operations it rests on was refused -- its own run's
   stores, replays and the lookups that verify them, children's included (each child reports its
   operations) -- and judged otherwise; a placement A/B's claims rest on the kind of entry they
   read, its schedule pins or its placement decision. Unwaived checks per directory and kind, gated
   on the producers' identities, keep persistent refusals from making those a permanent skip. The
   directories are private to this process and its children, which run one at a time: every handle a
   cache operation opens is closed when it returns, so no other process holds an entry while a leg
   clears its directory. *)

open Base
open Stdio
open Ocannl.Operation.DSL_modules
module SC = Ir.Schedule_cache
module LL = Ir.Low_level
module FP = Lowering_fingerprint
module Cache_plant = Test_utils.Cache_plant
module Train = Ocannl.Train
open Verdict.Claims

let pin_dir = "autotune_cache_pin_dir_pins"
let ordinary_dir = "autotune_cache_pin_dir_ordinary"
let budget_pin_dir = "autotune_cache_pin_dir_budget"
let uncut_pin_dir = "autotune_cache_pin_dir_uncut"
let gpu_legs_dir = "autotune_cache_pin_dir_gpu_legs"

(* The in-process legs share one pin directory, each starting from it cleared, so their real stores
   are judged together by kind. *)
let legs_dir = "autotune_cache_pin_dir_legs"
let pin_env = "OCANNL_AUTOTUNE_PIN_DIR"

(* Every mode states the same menu and turns off the near-tie re-timings (the beam finals and the
   composite playoff), which would add windows the script does not need to reason about. *)
let () =
  Fissioned_chain.small_menu ();
  Fissioned_chain.state
    [ ("autotune_finals_margin", "0"); ("autotune_composite_playoff_width", "0") ]

let backend_name = Context.backend_name (Context.cpu ())
let default_label = Autotune.default_seed_label ~facts:(Context.backend_facts_of_name backend_name)
let is_floor label = Option.exists default_label ~f:(String.equal label)
let chain = Fissioned_chain.chain_with_output ()

(* The two rankings, by the order in which candidates' first windows came, a candidate being its
   label and schedule digest (two placement arms share labels, never digests); the baseline and the
   untuned-default floor are left far behind either way. [`Forward] reads the first candidate
   fastest and refuses every window of the second, [`Reversed] reads the last fastest. *)
let measure ranking =
  let seen = ref [] in
  let rank candidate =
    match List.findi (List.rev !seen) ~f:(fun _ c -> String.equal c candidate) with
    | Some (j, _) -> j
    | None ->
        seen := candidate :: !seen;
        List.length !seen - 1
  in
  fun (w : Scripted_search.window) ->
    if String.equal w.label "baseline" then 1000.
    else if is_floor w.label then 100.
    else
      let j = Float.of_int (rank (w.label ^ "@" ^ w.digest)) in
      match ranking with
      | `Forward -> if Float.equal j 1. then Float.nan else 2. +. (0.1 *. j)
      | `Reversed -> 10. -. (0.1 *. j)

let schedule_text (r : Autotune.report) =
  Sexp.to_string (SC.sexp_of_saved_schedule r.Autotune.best_schedule)

let outcome_tag (r : Autotune.report) =
  match r.Autotune.outcome with
  | Autotune.Searched -> "searched"
  | Cache_replay -> "cache_replay"
  | _ -> "other:" ^ Autotune.outcome_name r.Autotune.outcome

let dirs_touched ios =
  List.dedup_and_sort ~compare:String.compare (List.map ios ~f:(fun (io : SC.cache_io) -> io.dir))

let committed_store dir (io : SC.cache_io) =
  String.equal io.dir dir && Option.is_none io.refusal
  && match io.op with SC.Store -> true | SC.Lookup -> false

let stores_in dir ios = List.exists ios ~f:(committed_store dir)

(* The committed stores in [dir] of entries of [kind]: schedule entries or placement decisions. *)
let committed kind dir ios = List.count (Cache_plant.of_kind kind ios) ~f:(committed_store dir)

(* What a child reports: one [key=value] line each, read back by [field]. *)
let emit key value = printf "%s=%s\n" key value

let field out key =
  List.find_map (String.split_lines out) ~f:(fun line ->
      String.chop_prefix line ~prefix:(key ^ "="))

(* --- The child modes. --- *)

let run_search ~ranking ~cache_dir ~tag =
  let qg, comp = chain in
  let (o : Scripted_search.observed) =
    Scripted_search.search ~cache_dir ~output:qg ~tag ~measure:(measure ranking) comp
  in
  let reference = Scripted_search.untuned qg comp in
  emit "outcome" (outcome_tag o.report);
  emit "label" o.report.Autotune.best_label;
  emit "schedule" (schedule_text o.report);
  emit "contended" (Int.to_string o.report.Autotune.timings_contended);
  emit "attempts" (String.concat ~sep:";" o.attempts);
  emit "windows" (Int.to_string (List.length o.windows));
  emit "dirs" (String.concat ~sep:"," (dirs_touched o.ios));
  emit "stored_pin" (Bool.to_string (stores_in pin_dir o.ios));
  emit "stored_ordinary" (Bool.to_string (stores_in ordinary_dir o.ios));
  Cache_plant.print_producer { Cache_plant.keyed = o.identity; ios = o.ios };
  emit "output_matches" (Bool.to_string (Array.equal Float.equal o.output reference))

module Observing = Autotune.Make (Scripted_search.Driver)

let run_deferred () =
  let qg, comp = chain in
  let report = ref None in
  let (substitute, values, producer), record =
    Scripted_search.scripted ~measure:(measure `Reversed) (fun () ->
        let root = Context.cpu () in
        let (deferred, observed), ios =
          SC.recording_cache_io (fun () ->
              Scripted_search.with_observed_identity (fun () ->
                  Observing.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:ordinary_dir
                    ~report:(fun r -> report := Some r)
                    root comp Ir.Indexing.Empty))
        in
        let keyed = Option.value_exn ~here:[%here] observed in
        let ctx, routine = Observing.compile_deferred deferred in
        let ctx = Context.run ctx routine in
        let values = Context.get_values ctx qg.Tensor.value in
        Context.release ctx;
        Context.release root;
        (Observing.shipped_substitute deferred, values, { Cache_plant.keyed; ios }))
  in
  let r = Option.value_exn ~here:[%here] !report in
  emit "outcome" (outcome_tag r);
  emit "label" r.Autotune.best_label;
  emit "schedule" (schedule_text r);
  emit "attempts" (String.concat ~sep:";" record.Scripted_search.attempts);
  emit "windows" (Int.to_string (List.length record.Scripted_search.windows));
  emit "dirs" (String.concat ~sep:"," (dirs_touched producer.ios));
  Cache_plant.print_producer producer;
  emit "substitute" (Bool.to_string substitute);
  emit "output_matches"
    (Bool.to_string (Array.equal Float.equal values (Scripted_search.untuned qg comp)))

(* The placement chain: [pd] is inlined into the matmul under the default placements (arm A) and
   materialized under arm B, so the two arms are different programs with different keys. *)
let placement_chain =
  let pa = Fissioned_chain.matrix ~label:"pa" ~modulus:11 ~offset:0. ~stride:0.125 in
  let pb = Fissioned_chain.matrix ~label:"pb" ~modulus:7 ~offset:(-3.) ~stride:1. in
  let pc = Fissioned_chain.matrix ~label:"pc" ~modulus:5 ~offset:(-2.) ~stride:0.5 in
  let%op pd = pa + pb in
  let%op pe = pd * pc in
  (pe, Train.forward pe)

let run_placements ~ranking ~cache_dir =
  let pe, comp = placement_chain in
  let shipped = ref None and contended = ref 0 and contention = ref 0 and reports = ref 0 in
  let (s, sr, producer), record =
    Scripted_search.scripted ~measure:(measure ranking) (fun () ->
        let root = Context.cpu () in
        let (), ios =
          SC.recording_cache_io (fun () ->
              let ctx, _routine =
                Train.tune_placements ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir
                  ~report:(fun r ->
                    Int.incr reports;
                    contended := !contended + r.Autotune.timings_contended;
                    contention := !contention + Autotune.contention_refusals r)
                  ~on_ship:(fun s -> shipped := Some s)
                  root pe comp Ir.Indexing.Empty
              in
              Context.release ctx;
              Context.release root)
        in
        let s = Option.value_exn ~here:[%here] !shipped in
        let sr = Option.value_exn ~here:[%here] s.Train.ship_report in
        (s, sr, { Cache_plant.keyed = Option.is_some sr.Autotune.timing_identity; ios }))
  in
  emit "arm" s.Train.ship_arm;
  emit "replayed" (Bool.to_string s.Train.ship_replayed);
  emit "reports" (Int.to_string !reports);
  emit "schedule" (schedule_text sr);
  emit "contended" (Int.to_string !contended);
  emit "ship_contended" (Int.to_string sr.Autotune.timings_contended);
  emit "ship_unbatched" (Int.to_string sr.Autotune.timings_unbatched);
  emit "ship_unreadable" (Int.to_string sr.Autotune.timings_unreadable);
  emit "ship_contention" (Int.to_string (Autotune.contention_refusals sr));
  emit "contention" (Int.to_string !contention);
  emit "windows" (Int.to_string (List.length record.Scripted_search.windows));
  emit "pinned" (Int.to_string (committed `Schedule pin_dir producer.ios));
  emit "decisions" (Int.to_string (committed `Placement pin_dir producer.ios));
  Cache_plant.print_producer producer

(* Two independent pointwise-relu branches of distinct sizes: arm A inlines both intermediates, arm
   B materializes all of them, and flipping one branch yields a lowering with a distinct key from
   both arms so a pinned flip is never shadowed by arm B's pin (gh-ocannl-2874). *)
let budget_chain =
  let mat label d modulus offset stride =
    TDSL.ndarray
      (Array.init (d * d) ~f:(Ll_test.cycle_flat ~dims:[| d; d |] ~modulus ~offset ~stride))
      ~label:[ label ] ~output_dims:[ d; d ] ()
  in
  let a1 = mat "b_a1" 8 7 0. 0.5 in
  let b1 = mat "b_b1" 8 5 (-2.) 1. in
  let a2 = mat "b_a2" 4 3 (-1.) 0.25 in
  let b2 = mat "b_b2" 4 7 1. 0.5 in
  let%op x1 = a1 *. b1 in
  let%op y1 = relu x1 in
  let%op x2 = a2 *. b2 in
  let%op y2 = relu x2 in
  let%op loss = y1 ++ "ij => 0" + (y2 ++ "ij => 0") in
  (loss, Train.forward loss)

(* Runs [Train.tune_placements] on [budget_chain] with arm A at 4 ms, arm B at 50 ms, and any flip
   at 1 ms (so an uncut flip chain ships ["flip"] while a call-budget stop after the arms ships
   ["A"]). When [contend_arm_a] is true, arm A's second candidate window refuses with
   [Float.nan]. *)
let run_budget_placements ?call_budget ?(jump = 0.) ?(contend_arm_a = false) ~pin_dir_used
    ~cache_dir () =
  let loss, comp = budget_chain in
  let shipped = ref None and n_arm = ref 0 and n_flips = ref 0 and attempts = ref 0 in
  let arm_reports = ref [] in
  let arm_a_windows = ref 0 in
  let script _ =
    match !n_arm with
    | 0 ->
        Int.incr arm_a_windows;
        if contend_arm_a && !arm_a_windows = 2 then Float.nan else 4.0
    | 1 -> 50.0
    | _ -> 1.0
  in
  let (values, producer), record =
    Autotune.Seam.with_value Autotune.on_candidate_attempt (fun _ -> Int.incr attempts) @@ fun () ->
    Autotune.Seam.with_value Autotune.call_budget_elapsed (fun _real ->
        Float.of_int !attempts +. if !n_arm >= 2 then jump else 0.)
    @@ fun () ->
    Autotune.Seam.with_value Autotune.budget_elapsed (fun _real -> 0.) @@ fun () ->
    Scripted_search.scripted ~measure:script (fun () ->
        let root = Context.cpu () in
        let values, ios =
          SC.recording_cache_io (fun () ->
              let ctx, routine =
                Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir ~inline_flips:2
                  ?call_budget
                  ~report:(fun r ->
                    Int.incr n_arm;
                    arm_reports := r :: !arm_reports)
                  ~flip_report:(fun _ -> Int.incr n_flips)
                  ~on_ship:(fun s -> shipped := Some s)
                  root loss comp Ir.Indexing.Empty
              in
              let ctx = Context.run ctx routine in
              let values = Context.get_values ctx loss.Tensor.value in
              Context.release ctx;
              Context.release root;
              values)
        in
        let s = Option.value_exn ~here:[%here] !shipped in
        let keyed =
          match s.Train.ship_report with
          | Some r -> Option.is_some r.Autotune.timing_identity
          | None -> (
              match !arm_reports with
              | r :: _ -> Option.is_some r.Autotune.timing_identity
              | [] -> failwith "run_budget_placements: tune_placements delivered no report")
        in
        (values, { Cache_plant.keyed; ios }))
  in
  let s = Option.value_exn ~here:[%here] !shipped in
  let reference = Scripted_search.untuned loss comp in
  emit "arm" s.Train.ship_arm;
  emit "replayed" (Bool.to_string s.Train.ship_replayed);
  emit "schedule" (Option.value_map s.Train.ship_report ~default:"none" ~f:schedule_text);
  emit "flips" (Int.to_string !n_flips);
  emit "windows" (Int.to_string (List.length record.Scripted_search.windows));
  emit "decisions" (Int.to_string (committed `Placement pin_dir_used producer.ios));
  emit "output_matches" (Bool.to_string (Array.equal Float.equal values reference));
  Cache_plant.print_producer producer

let child_mode =
  match Stdlib.Sys.argv with
  | [| _; "--place-record" |] -> Some (fun () -> run_placements ~ranking:`Forward ~cache_dir:"")
  | [| _; "--place-control" |] ->
      Some (fun () -> run_placements ~ranking:`Reversed ~cache_dir:ordinary_dir)
  | [| _; "--place-replay" |] -> Some (fun () -> run_placements ~ranking:`Reversed ~cache_dir:"")
  | [| _; "--budget-record" |] ->
      Some
        (fun () ->
          run_budget_placements ~call_budget:1000. ~jump:1000. ~pin_dir_used:budget_pin_dir
            ~cache_dir:"" ())
  | [| _; "--budget-control" |] ->
      Some (fun () -> run_budget_placements ~pin_dir_used:ordinary_dir ~cache_dir:ordinary_dir ())
  | [| _; "--budget-replay" |] ->
      Some (fun () -> run_budget_placements ~pin_dir_used:budget_pin_dir ~cache_dir:"" ())
  | [| _; "--budget-uncut-contended" |] ->
      Some
        (fun () ->
          run_budget_placements ~contend_arm_a:true ~pin_dir_used:uncut_pin_dir ~cache_dir:"" ())
  | [| _; "--budget-tight-replay" |] ->
      Some
        (fun () ->
          run_budget_placements ~call_budget:1000. ~jump:1000. ~pin_dir_used:uncut_pin_dir
            ~cache_dir:"" ())
  | [| _; "--record" |] -> Some (fun () -> run_search ~ranking:`Forward ~cache_dir:"" ~tag:"record")
  | [| _; "--control" |] ->
      Some (fun () -> run_search ~ranking:`Reversed ~cache_dir:ordinary_dir ~tag:"control")
  | [| _; "--replay" |] ->
      Some (fun () -> run_search ~ranking:`Reversed ~cache_dir:ordinary_dir ~tag:"replay")
  | [| _; "--replay-deferred" |] -> Some run_deferred
  | _ -> None

let () =
  Option.iter child_mode ~f:(fun run ->
      run ();
      Stdlib.exit 0)

(* --- The parent. --- *)

(* The dune sandbox persists across runs: an earlier run's pin would turn the recording into a
   replay, and an earlier control's winner would stand in for this run's. *)
let () =
  List.iter
    [ pin_dir; ordinary_dir; budget_pin_dir; uncut_pin_dir; legs_dir; gpu_legs_dir ]
    ~f:Scripted_search.clear_cache_dir

(* --- The protocol a child reports its producer through ([Test_utils.Cache_plant]). --- *)

let () =
  let sample =
    {
      Cache_plant.keyed = true;
      ios =
        [
          {
            SC.op = SC.Store;
            dir = "dir\twith\ttabs";
            key = "key\nwith a newline";
            refusal = Some "-";
          };
          { SC.op = SC.Lookup; dir = "plain"; key = "placements-k"; refusal = None };
          { SC.op = SC.Store; dir = "\"quoted\\"; key = "k"; refusal = Some "" };
        ];
    }
  in
  let decoded out =
    match Cache_plant.producer_of_output out with
    | producer -> Some producer
    | exception Failure msg ->
        eprintf "protocol (not part of the golden): %s\n%!" msg;
        None
  in
  p "the producer protocol carries tabs, newlines and a refusal reading \"-\" through, typed"
    (Option.equal Poly.equal
       (decoded (String.concat ~sep:"\n" ("outcome=searched" :: Cache_plant.producer_lines sample)))
       (Some sample));
  p_none "a malformed producer record is refused, not dropped"
    [
      "cache-io=store\tdir";
      "cache-io=store\ta\tb\t-";
      "cache-io=upsert\ta\tb\tnone";
      "cache-io=store\ta\\q\tb\tnone";
      "cache-keyed=yes";
      "cache-keyed=true\ncache-keyed=false";
    ] ~f:(fun out -> Option.is_some (decoded out))

(* The children's environment: the ambient one without any pin, plus [pin] where given. *)
let child ?pin mode =
  let ambient = Fresh_process.strip_env_vars ~names:[ pin_env ] (Unix.environment ()) in
  let env =
    match pin with Some dir -> Array.append [| pin_env ^ "=" ^ dir |] ambient | None -> ambient
  in
  let ((status, out, _) as result) = Fresh_process.run ~env [ mode ] in
  let ok = Poly.equal status (Unix.WEXITED 0) in
  if not ok then Fresh_process.report ~label:mode result;
  eprintf "%s (not part of the golden):\n%s%!" mode (Fresh_process.prefixed out);
  (ok, field out, Cache_plant.producer_of_output out)

let is key value get = Option.equal String.equal (get key) (Some value)

(* A claim on children's cache operations rests on the children it names, under the shared rule
   ([Cache_plant.rests_on]): skipped where one had no timing identity, waived where one of their
   operations was refused. A placement A/B's children also read and write the placement-decision
   store: a claim on its schedule pins rests on the schedule entries alone ([~kind:`Schedule]), a
   claim on its decision on those alone. The unwaived store checks at the end of the file keep a
   refusal that persists from making these a permanent skip. *)
let rests_on = Cache_plant.rests_on

(* Only schedules count toward the schedule bounds. A recording child writes just one placement
   decision, below the ledger's two-attempt minimum in each pin directory. *)
let child_schedules = Cache_plant.store_ledger ()

let placement_child ?pin ~schedules mode =
  let dir = Option.value pin ~default:ordinary_dir in
  let ((_, _, producer) as result) = child ?pin mode in
  Cache_plant.charge child_schedules ~dir ~bound:schedules (Cache_plant.only `Schedule producer);
  (if producer.keyed then
     (* Probe a refused write once more before a replay can fill the empty slot. Keep the original
        cold run for all the other claims, since its schedules may now be warm. *)
     let refused =
       List.exists (Cache_plant.of_kind `Placement producer.ios) ~f:(fun io ->
           String.equal io.dir dir && Cache_plant.refused io
           && match io.op with Store -> true | Lookup -> false)
     in
     let stored =
       if refused then
         let ok, _, retry = child ?pin mode in
         ok && committed `Placement dir retry.ios = 1
       else committed `Placement dir producer.ios = 1
     in
     claimf "child in %s: its placement decision was stored" dir stored);
  result

let () =
  let record_ok, record, record' = child ~pin:pin_dir "--record" in
  let control_ok, control, control' = child "--control" in
  let replay_ok, replay, replay' = child ~pin:pin_dir "--replay" in
  let deferred_ok, deferred, deferred' = child ~pin:pin_dir "--replay-deferred" in
  Cache_plant.charge child_schedules ~dir:pin_dir ~bound:1 record';
  Cache_plant.charge child_schedules ~dir:ordinary_dir ~bound:1 control';
  p_all "every child ran to completion" [ record_ok; control_ok; replay_ok; deferred_ok ] ~f:Fn.id;
  p "record: the search ran, and its scripted refusals were counted"
    (is "outcome" "searched" record
    && Option.exists (record "contended") ~f:(fun n -> Int.of_string n > 0));
  rests_on [ record' ] "record: the crown was kept in the pin directory despite the refused windows"
    (is "stored_pin" "true" record);
  rests_on [ record' ] "record: the pin directory was the only store it used"
    (is "dirs" pin_dir record);
  p "control: unpinned, the reversed ranking crowns another schedule"
    (is "outcome" "searched" control
    && Option.is_some (record "schedule")
    && not (Option.equal String.equal (control "schedule") (record "schedule")));
  rests_on [ control' ] "control: its crown is stored in the ordinary directory, a competing winner"
    (is "stored_ordinary" "true" control);
  List.iter
    [ ("replay (tune)", (replay, replay')); ("replay (tune_deferred)", (deferred, deferred')) ]
    ~f:(fun (what, (got, got')) ->
      let claim = rests_on [ record'; got' ] in
      claim
        (what ^ ": the pinned crown is replayed")
        (is "outcome" "cache_replay" got
        && Option.equal String.equal (got "schedule") (record "schedule"));
      claim
        (what ^ ": nothing past the base lowering was attempted, and no window timed")
        (is "attempts" "baseline" got && is "windows" "0" got);
      claim
        (what ^ ": only the pin directory was read, never the one the caller passed")
        (is "dirs" pin_dir got);
      p
        (what ^ ": the shipped routine computes the untuned output bit for bit")
        (is "output_matches" "true" got));
  rests_on [ record'; deferred' ]
    "replay (tune_deferred): what shipped is the replayed crown, not a substitute"
    (is "substitute" "false" deferred);
  p "record and control: their routines compute the untuned output bit for bit"
    (is "output_matches" "true" record && is "output_matches" "true" control)

(* --- The placement A/B, across processes. --- *)

let () =
  let record_ok, record, record' = placement_child ~pin:pin_dir ~schedules:2 "--place-record" in
  let control_ok, control, _ = placement_child ~schedules:2 "--place-control" in
  let replay_ok, replay, replay' = child ~pin:pin_dir "--place-replay" in
  p_all "placements: every child ran to completion" [ record_ok; control_ok; replay_ok ] ~f:Fn.id;
  p "placements: unpinned, the reversed ranking ships arm B"
    (is "arm" "B" control && is "contended" "0" control);
  p "placements: the recording ranking ships arm A, with a refused window"
    (is "arm" "A" record && Option.exists (record "contended") ~f:(fun n -> Int.of_string n > 0));
  rests_on ~kind:`Placement [ record' ]
    "placements: under a pin directory, a measured decision with refused windows is recorded"
    (is "decisions" "1" record);
  rests_on ~kind:`Schedule [ record' ] "placements: both arms are pinned, the losing one included"
    (is "pinned" "2" record);
  rests_on [ record'; replay' ]
    "placements: the reversed-ranking replay replays the recorded decision and arm A's schedule, \
     timing nothing"
    (is "arm" "A" replay && is "replayed" "true" replay && is "reports" "1" replay
    && Option.equal String.equal (replay "schedule") (record "schedule")
    && is "windows" "0" replay);
  (* [Train]'s readers of refused windows read the arm reports' counts, and
     [Autotune.contention_refusals] attributes them by cause; the replay reports the recording's,
     cause by cause. The recording's refusals are the scripted NaNs, degenerate readings. *)
  rests_on [ record'; replay' ]
    "placements: the replay reports the shipped arm's refused windows by cause"
    (let same k = Option.equal String.equal (replay k) (record k) in
     same "ship_contended" && same "ship_unbatched" && same "ship_unreadable"
     && Option.exists (replay "ship_contended") ~f:(fun n -> Int.of_string n > 0));
  rests_on ~kind:`Placement [ record'; replay' ]
    "placements: the replaying child writes no second placement decision"
    (is "decisions" "0" replay);
  rests_on [ record'; replay' ]
    "placements: none of those refusals is host contention, on the recording or on the replay"
    (is "contention" "0" record && is "ship_contention" "0" replay)

(* --- Call-budgeted flip refinement under [autotune_pin_dir], across processes (gh-ocannl-2874). *)

let () =
  let rec_ok, rec_f, rec' = placement_child ~pin:budget_pin_dir ~schedules:2 "--budget-record" in
  let ctrl_ok, ctrl_f, _ = placement_child ~schedules:2 "--budget-control" in
  let rep_ok, rep_f, rep' = child ~pin:budget_pin_dir "--budget-replay" in
  let uncut_ok, uncut_f, uncut' =
    placement_child ~pin:uncut_pin_dir ~schedules:3 "--budget-uncut-contended"
  in
  let tight_ok, tight_f, tight' = child ~pin:uncut_pin_dir "--budget-tight-replay" in
  p_all "budget placements: every child ran to completion"
    [ rec_ok; ctrl_ok; rep_ok; uncut_ok; tight_ok ]
    ~f:Fn.id;
  p "budget placements: unpinned and unbudgeted, the faster flip wins"
    (is "arm" "flip" ctrl_f && is "output_matches" "true" ctrl_f);
  p "budget placements: recording child stops before flips and ships arm A"
    (is "arm" "A" rec_f && is "flips" "0" rec_f && is "output_matches" "true" rec_f);
  let budget_entry, budget_verify =
    SC.recording_cache_io (fun () ->
        match
          List.filter
            (SC.entry_keys ~dir:budget_pin_dir)
            ~f:(String.is_prefix ~prefix:"placements-")
        with
        | [ k ] -> SC.lookup_placements ~dir:budget_pin_dir ~key:(Some k)
        | _ -> None)
  in
  let uncut_entry, uncut_verify =
    SC.recording_cache_io (fun () ->
        match
          List.filter (SC.entry_keys ~dir:uncut_pin_dir) ~f:(String.is_prefix ~prefix:"placements-")
        with
        | [ k ] -> SC.lookup_placements ~dir:uncut_pin_dir ~key:(Some k)
        | _ -> None)
  in
  let budget_verify_p = { Cache_plant.keyed = rec'.Cache_plant.keyed; ios = budget_verify } in
  let uncut_verify_p = { Cache_plant.keyed = uncut'.Cache_plant.keyed; ios = uncut_verify } in
  rests_on ~kind:`Placement [ rec'; budget_verify_p ]
    "budget placements: the cut decision is recorded with call_budget_stopped_flips = true"
    (is "decisions" "1" rec_f
    && Option.exists budget_entry ~f:(fun e -> e.SC.call_budget_stopped_flips));
  rests_on [ rec'; rep' ]
    "budget placements: an unbudgeted replay child ships the cut recording's placement and \
     schedule, timing nothing"
    (is "arm" "A" rep_f && is "replayed" "true" rep_f && is "flips" "0" rep_f
   && is "windows" "0" rep_f
    && Option.equal String.equal (rep_f "schedule") (rec_f "schedule")
    && is "output_matches" "true" rep_f);
  p "budget placements (uncut contended): recording with a refused window ships flip"
    (is "arm" "flip" uncut_f && is "output_matches" "true" uncut_f);
  rests_on ~kind:`Placement [ uncut'; uncut_verify_p ]
    "budget placements (uncut contended): the uncut decision is recorded with \
     call_budget_stopped_flips = false"
    (is "decisions" "1" uncut_f
    && Option.exists uncut_entry ~f:(fun e -> not e.SC.call_budget_stopped_flips));
  rests_on [ uncut'; tight' ]
    "budget placements (uncut contended): a tighter-clock replay still ships flip, timing nothing"
    (is "arm" "flip" tight_f && is "replayed" "true" tight_f && is "windows" "0" tight_f
    && Option.equal String.equal (tight_f "schedule") (uncut_f "schedule")
    && is "output_matches" "true" tight_f)

(* --- In this process: the base lowering a pinned entry is keyed by, for planting one. --- *)

let base_opt =
  let captured = ref None in
  let ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.cpu ()) (snd chain) Ir.Indexing.Empty
  in
  Context.release ctx;
  Option.value_exn ~here:[%here] !captured

let canon = SC.canonicalize base_opt
let base_ctx = Context.cpu ()
let base_snap = Cache_plant_ctx.snapshot base_ctx
let keyed = Cache_plant_ctx.keyed base_snap

(* Charge the writers where they run. A waiver can cite the same planted entry in several legs, and
   a nested recording also reaches its enclosing recorder. *)
let leg_schedules = Cache_plant.store_ledger ()
let leg_placements = Cache_plant.store_ledger ()

let schedule_producer ~bound producer =
  Cache_plant.charge leg_schedules ~dir:legs_dir ~bound (Cache_plant.only `Schedule producer);
  producer

let searched (r : Autotune.report) = match r.outcome with Autotune.Searched -> true | _ -> false

let placement_producer ~reports ~records ~keyed ios =
  let producer = { Cache_plant.keyed; ios } in
  Cache_plant.charge leg_placements ~dir:legs_dir ~bound:(Bool.to_int records)
    (Cache_plant.only `Placement producer);
  schedule_producer ~bound:(List.count reports ~f:searched) producer

(* Planting and lookup under the routine's own key; each call site names its directory as a
   literal-bound constant, so the cache-directory scan can check it. *)
let plant ?saved ?segments ?best_ms ?baseline_ms ?refusals ~cache_dir canon =
  Cache_plant_ctx.plant ?saved ?segments ?best_ms ?baseline_ms ?refusals
    ~compiled:(base_ctx, snd chain)
    ~cache_dir base_snap canon
  |> schedule_producer ~bound:1

(* An entry's schedule as a report's [best_schedule] spells it: the prelude, then each segment's. *)
let flat_saved (e : SC.entry) =
  e.saved
  @ Option.value_map e.segments ~default:[] ~f:(List.concat_map ~f:(fun seg -> seg.SC.seg_saved))

let pin_key = Cache_plant_ctx.key base_snap canon

(* The in-process legs rest their claims on their own producers (each producer's observed timing
   identity and cache operations), the lookups that verify a result among them; their real stores,
   all in [legs_dir], are judged by kind at the end of the file. *)
let all_ios producers = List.concat_map producers ~f:(fun (p : Cache_plant.producer) -> p.ios)

let producer_of_observed ?(can_publish = true) (o : Scripted_search.observed) =
  schedule_producer
    ~bound:(Bool.to_int (can_publish && searched o.report))
    { Cache_plant.keyed = o.identity; ios = o.ios }

let key_producer ios = { Cache_plant.keyed; ios }

let in_process ~reset run =
  reset ();
  run ()

let leg_claim producers label b = Cache_plant.rests_on producers label b

(* --- Strict replay: a pinned entry that cannot replay fails the call. --- *)

let () =
  let _qg, comp = chain in
  List.iter [ true; false ] ~f:(fun search ->
      let label = if search then "search on" else "search off" in
      let report = ref None in
      let (raised, attempts), producers =
        in_process
          ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
          (fun () ->
            report := None;
            let planted =
              plant
                ~saved:[ SC.Swap { outer = SC.Minted (0, SC.Split_outer); inner = SC.Base 0 } ]
                ~cache_dir:legs_dir canon
            in
            let ((raised, observed), ios), record =
              Scripted_search.scripted
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~measure:(fun _ -> 1.)
                (fun () ->
                  SC.recording_cache_io (fun () ->
                      Scripted_search.with_observed_identity (fun () ->
                          match
                            Observing.tune ~search ~beam_width:2 ~rounds:0 ~repeats:1
                              ~report:(fun r -> report := Some r)
                              (Context.cpu ()) comp Ir.Indexing.Empty
                          with
                          | ctx, _routine ->
                              Context.release ctx;
                              false
                          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) ->
                              true)))
            in
            let search_p = { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios } in
            ((raised, record.Scripted_search.attempts), [ planted; search_p ]))
      in
      let ios = all_ios producers in
      leg_claim producers
        ("strict (" ^ label ^ "): a pinned crown that does not replay fails the call")
        (raised
        && Option.exists !report ~f:(fun (r : Autotune.report) ->
            match r.Autotune.outcome with Autotune.Pre_search_failure _ -> true | _ -> false));
      leg_claim producers
        ("strict (" ^ label
       ^ "): nothing past the base lowering was attempted, and nothing was stored over the pin")
        (List.equal String.equal attempts [ "baseline" ]
        && List.count ios ~f:(fun (io : SC.cache_io) ->
               match io.op with SC.Store -> true | SC.Lookup -> false)
           = 1))

module FI = Ir.Resource_fault_injection

let census = Ir.Alloc_census.snapshot

(* [counted tag f]: [f ()] and whether every context created while it ran was released; the counts
   go to stderr. *)
let counted tag f =
  let before = census () in
  let result = f () in
  let after = census () in
  let created = after.Ir.Alloc_census.contexts_created - before.Ir.Alloc_census.contexts_created
  and released =
    after.Ir.Alloc_census.contexts_released - before.Ir.Alloc_census.contexts_released
  in
  eprintf "%s (not part of the golden): created %d, released %d\n%!" tag created released;
  (result, created = released)

(* Refuses the first working-pool allocation after the winner-replay point has been reached. *)
let refuse_first_pool () =
  let armed = ref false and refused = ref 0 in
  let callback (point : FI.point) =
    match point with
    | FI.Autotune_before_winner_replay -> armed := true
    | FI.Delta_pool_allocated when !armed && !refused = 0 ->
        Int.incr refused;
        raise
          (Ir.Schedule_outcome.Device_memory_exhausted
             {
               backend = "simulated";
               requested = 1;
               free = Some 0;
               detail = "gh-ocannl-2797 simulated refusal";
             })
    | _ -> ()
  in
  (callback, refused)

(* --- A pin another process committed after this one finished searching, before it published, is
   kept and strictly replayed by the loser ([tune] and [tune_deferred] alike, gh-ocannl-2874).
   --- *)

let race_refusals = { SC.refused = 3; unbatched = 1; unreadable = 2 }

let plant_race_entry ~cache_dir =
  plant ~saved:[] ~best_ms:1.25 ~baseline_ms:3.5 ~refusals:race_refusals ~cache_dir canon

let report_matches_planted (r : Autotune.report) =
  (match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
  && List.is_empty r.Autotune.best_schedule
  && Float.equal r.Autotune.best_ms 1.25
  && Float.equal r.Autotune.baseline_ms 3.5
  && r.Autotune.timings_contended = 3 && r.Autotune.timings_unbatched = 1
  && r.Autotune.timings_unreadable = 2
  && Autotune.contention_refusals r = 0

let known_nodes ?ctx comp =
  Scripted_search.with_root ?ctx @@ fun root ->
  let lowered = Context.lowered_for_decisions root comp Ir.Indexing.Empty in
  let set = Hash_set.create (module Ir.Tnode) in
  Map.iter_keys lowered.LL.traced_store ~f:(Hash_set.add set);
  Set.iter (Ir.Tnode.Placements.nodes lowered.LL.optimize_ctx.LL.placements) ~f:(Hash_set.add set);
  Hash_set.mem set

let segment_fingerprints ~known (routine : Context.routine) =
  List.map (Ll_test.reopened routine) ~f:(fun (seg : LL.optimized) -> FP.sections ~known seg)

let same_segments a b =
  List.length a = List.length b
  && List.for_all2_exn a b ~f:(fun sa sb -> List.is_empty (FP.differing sa sb))

let search_with_segments ?ctx ~known ~output ~settings ~tag ~measure comp =
  Scripted_search.with_root ?ctx @@ fun root ->
  let report = ref None in
  let (values, segs, producer), _ =
    Scripted_search.scripted ~settings ~measure (fun () ->
        let ((child, routine), observed), ios =
          SC.recording_cache_io (fun () ->
              Scripted_search.with_observed_identity (fun () ->
                  Observing.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
                    ~report:(fun r -> report := Some r)
                    root comp Ir.Indexing.Empty))
        in
        let producer = { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios } in
        let segs = segment_fingerprints ~known routine in
        let shipped = ref child in
        Scripted_search.owning
          (fun () -> !shipped)
          (fun () ->
            shipped := Context.run child routine;
            (Context.get_values !shipped output.Tensor.value, segs, producer)))
  in
  match !report with
  | Some report -> (report, values, segs, producer)
  | None -> failwith (tag ^ ": the search delivered no report")

let () =
  let qg, comp = chain in
  let reference = Scripted_search.untuned qg comp in
  let chain_known = known_nodes comp in
  (* Control: the local winner under [`Forward] with no pin, vs an independent replay of the planted
     schedule. Comparing segment fingerprints proves the race loser actually shipped the planted
     routine rather than merely reporting it while shipping its own local winner. *)
  let _, _, local_control_segs, _ =
    search_with_segments ~known:chain_known ~output:qg
      ~settings:[ ("autotune_pin_dir", ""); ("autotune_cache_dir", "") ]
      ~tag:"race (local control)" ~measure:(measure `Forward) comp
  in
  let planted_replay_segs, planted_replay_producers =
    Scripted_search.clear_cache_dir legs_dir;
    let plant_p = plant_race_entry ~cache_dir:legs_dir in
    let _, _, segs, replay_p =
      search_with_segments ~known:chain_known ~output:qg
        ~settings:[ ("autotune_pin_dir", legs_dir) ]
        ~tag:"race (planted replay)" ~measure:(measure `Forward) comp
    in
    (segs, [ plant_p; replay_p ])
  in
  let ((race_report, race_output, race_segs, stored), balanced), producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let planted = ref None in
        let (race_report, race_output, race_segs, race_p), balanced =
          counted "race (tune)" (fun () ->
              FI.with_callback
                (function
                  (* The winner-replay point before publication: the search is over, nothing is
                     published. *)
                  | FI.Autotune_before_winner_replay when Option.is_none !planted ->
                      planted := Some (plant_race_entry ~cache_dir:legs_dir)
                  | _ -> ())
                ~f:(fun () ->
                  search_with_segments ~known:chain_known ~output:qg
                    ~settings:[ ("autotune_pin_dir", legs_dir) ]
                    ~tag:"race" ~measure:(measure `Forward) comp))
        in
        let stored, verify =
          SC.recording_cache_io (fun () -> SC.lookup ~dir:legs_dir ~key:pin_key)
        in
        ( ((race_report, race_output, race_segs, stored), balanced),
          planted_replay_producers @ Option.to_list !planted @ [ race_p; key_producer verify ] ))
  in
  let local_differs_from_planted = not (same_segments local_control_segs planted_replay_segs) in
  leg_claim producers
    "race (tune): the loser ships the kept pin's routine as Cache_replay with its schedule, times \
     and refusals"
    (report_matches_planted race_report
    && local_differs_from_planted
    && same_segments race_segs planted_replay_segs
    && Option.exists stored ~f:(fun (e : SC.entry) -> List.is_empty e.saved)
    && Array.equal Float.equal race_output reference
    && balanced);
  (* Same concurrent race under [Autotune.tune_deferred] + [compile_deferred], plus strict relink
     refusal of the kept pin. *)
  let ( ( (def_report, def_values, def_segs, def_sub, relink_raised, relink_refused, relink_sub),
          def_balanced ),
        def_producers ) =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let planted1 = ref None and planted2 = ref None in
        let (res, producers), balanced =
          counted "race (tune_deferred)" (fun () ->
              let rep1 = ref None in
              let (values, segs1, sub1), p1 =
                FI.with_callback
                  (function
                    | FI.Autotune_before_winner_replay when Option.is_none !planted1 ->
                        planted1 := Some (plant_race_entry ~cache_dir:legs_dir)
                    | _ -> ())
                  ~f:(fun () ->
                    let (deferred, p), _ =
                      Scripted_search.scripted
                        ~settings:[ ("autotune_pin_dir", legs_dir) ]
                        ~measure:(measure `Forward)
                        (fun () ->
                          let root = Context.cpu () in
                          let (deferred, observed), ios =
                            SC.recording_cache_io (fun () ->
                                Scripted_search.with_observed_identity (fun () ->
                                    Observing.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1
                                      ~report:(fun r -> rep1 := Some r)
                                      root comp Ir.Indexing.Empty))
                          in
                          let keyed = Option.value_exn ~here:[%here] observed in
                          let ctx, routine = Observing.compile_deferred deferred in
                          let segs = segment_fingerprints ~known:chain_known routine in
                          let ctx = Context.run ctx routine in
                          let values = Context.get_values ctx qg.Tensor.value in
                          Context.release ctx;
                          Context.release root;
                          ( (values, segs, Observing.shipped_substitute deferred),
                            { Cache_plant.keyed; ios } ))
                    in
                    (deferred, p))
              in
              Scripted_search.clear_cache_dir legs_dir;
              let (relink_raised, relink_refused, relink_sub), p2 =
                let deferred, p =
                  FI.with_callback
                    (function
                      | FI.Autotune_before_winner_replay when Option.is_none !planted2 ->
                          planted2 := Some (plant_race_entry ~cache_dir:legs_dir)
                      | _ -> ())
                    ~f:(fun () ->
                      let (deferred, p), _ =
                        Scripted_search.scripted
                          ~settings:[ ("autotune_pin_dir", legs_dir) ]
                          ~measure:(measure `Forward)
                          (fun () ->
                            let root = Context.cpu () in
                            let (deferred, observed), ios =
                              SC.recording_cache_io (fun () ->
                                  Scripted_search.with_observed_identity (fun () ->
                                      Observing.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1
                                        root comp Ir.Indexing.Empty))
                            in
                            let keyed = Option.value_exn ~here:[%here] observed in
                            ((root, deferred), { Cache_plant.keyed; ios }))
                      in
                      (deferred, p))
                in
                let root, deferred = deferred in
                let callback, refused = refuse_first_pool () in
                callback FI.Autotune_before_winner_replay;
                let raised =
                  match
                    FI.with_callback callback ~f:(fun () -> Observing.compile_deferred deferred)
                  with
                  | ctx, _routine ->
                      Context.release ctx;
                      false
                  | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true
                in
                Context.release root;
                ((raised, !refused, Observing.shipped_substitute deferred), p)
              in
              ( (!rep1, values, segs1, sub1, relink_raised, relink_refused, relink_sub),
                planted_replay_producers @ Option.to_list !planted1 @ [ p1 ]
                @ Option.to_list !planted2 @ [ p2 ] ))
        in
        ((res, balanced), producers))
  in
  leg_claim def_producers
    "race (tune_deferred): the loser ships the kept pin's routine, computes untuned values, fails \
     strict relink, and releases every context"
    (Option.exists def_report ~f:report_matches_planted
    && local_differs_from_planted
    && same_segments def_segs planted_replay_segs
    && Array.equal Float.equal def_values reference
    && (not def_sub) && relink_raised && relink_refused = 1 && (not relink_sub) && def_balanced);
  (* An unreplayable kept pin fails the loser strictly with ONE [Pre_search_failure] report, leaves
     the planted pin untouched, and releases every search and validating context. *)
  let ((bad_raised, bad_reports, bad_stored), bad_balanced), bad_producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let planted = ref None and reports = ref [] in
        let (raised, search_p), balanced =
          counted "race (unreplayable kept pin)" (fun () ->
              let (raised, search_p), _ =
                FI.with_callback
                  (function
                    | FI.Autotune_before_winner_replay when Option.is_none !planted ->
                        planted :=
                          Some
                            (plant
                               ~saved:
                                 [
                                   SC.Swap
                                     { outer = SC.Minted (0, SC.Split_outer); inner = SC.Base 0 };
                                 ]
                               ~cache_dir:legs_dir canon)
                    | _ -> ())
                  ~f:(fun () ->
                    Scripted_search.scripted
                      ~settings:[ ("autotune_pin_dir", legs_dir) ]
                      ~measure:(measure `Forward)
                      (fun () ->
                        let root = Context.cpu () in
                        let (raised, observed), ios =
                          SC.recording_cache_io (fun () ->
                              Scripted_search.with_observed_identity (fun () ->
                                  match
                                    Observing.tune ~beam_width:2 ~rounds:0 ~repeats:1
                                      ~report:(fun r -> reports := r :: !reports)
                                      root comp Ir.Indexing.Empty
                                  with
                                  | ctx, _routine ->
                                      Context.release ctx;
                                      false
                                  | exception exn
                                    when not (Ir.Schedule_outcome.is_process_fatal exn) ->
                                      true))
                        in
                        Context.release root;
                        ( raised,
                          { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios } )))
              in
              (raised, search_p))
        in
        let stored, verify =
          SC.recording_cache_io (fun () -> SC.lookup ~dir:legs_dir ~key:pin_key)
        in
        ( ((raised, List.rev !reports, stored), balanced),
          Option.to_list !planted @ [ search_p; key_producer verify ] ))
  in
  leg_claim bad_producers
    "race (unreplayable kept pin): fails strictly with one Pre_search_failure report, keeps the \
     pin, and releases every context"
    (bad_raised
    && List.length bad_reports = 1
    && (match bad_reports with
      | [ r ] ->
          (match r.Autotune.outcome with Autotune.Pre_search_failure _ -> true | _ -> false)
          && Option.is_some r.Autotune.cache_replay_refusal
      | _ -> false)
    && Option.exists bad_stored ~f:(fun (e : SC.entry) -> not (List.is_empty e.saved))
    && bad_balanced);
  (* A raising report callback after replaying the kept pin releases the kept pin's replay
     context. *)
  let (cb_raised, cb_balanced), cb_producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let planted = ref None in
        let (raised, search_p), balanced =
          counted "race (raising report callback)" (fun () ->
              let (raised, search_p), _ =
                FI.with_callback
                  (function
                    | FI.Autotune_before_winner_replay when Option.is_none !planted ->
                        planted := Some (plant_race_entry ~cache_dir:legs_dir)
                    | _ -> ())
                  ~f:(fun () ->
                    Scripted_search.scripted
                      ~settings:[ ("autotune_pin_dir", legs_dir) ]
                      ~measure:(measure `Forward)
                      (fun () ->
                        let root = Context.cpu () in
                        let (raised, observed), ios =
                          SC.recording_cache_io (fun () ->
                              Scripted_search.with_observed_identity (fun () ->
                                  match
                                    Observing.tune ~beam_width:2 ~rounds:0 ~repeats:1
                                      ~report:(fun _ -> failwith "gh-ocannl-2874 report boom")
                                      root comp Ir.Indexing.Empty
                                  with
                                  | ctx, _routine ->
                                      Context.release ctx;
                                      false
                                  | exception Failure msg ->
                                      String.equal msg "gh-ocannl-2874 report boom"))
                        in
                        Context.release root;
                        ( raised,
                          { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios } )))
              in
              (raised, search_p))
        in
        ((raised, balanced), Option.to_list !planted @ [ search_p ]))
  in
  leg_claim cb_producers
    "race (raising report callback): the failure propagates and the kept pin's context is released"
    (cb_raised && cb_balanced)

(* --- In-process placement pin legs: strict replay failure, unmeasured-arm refusal, and keep-first
   concurrent placement publication (gh-ocannl-2874). --- *)

let () =
  let loss, comp = budget_chain in
  (* Strict pinned placement replay failure: record a clean placement decision (arm A), corrupt arm
     A's schedule pin so it cannot replay, and assert the next pinned call fails strictly without
     falling back to the arms or touching either entry. *)
  let ( ( (strict_raised, strict_reports, strict_windows, strict_pl_kept, strict_sched_kept),
          strict_balanced ),
        strict_producers ) =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let arm_a_canon =
          let captured = ref None in
          let ctx, _ =
            Context.compile
              ~lowered_transform:(fun opt ->
                captured := Some opt;
                [ opt ])
              (Context.cpu ()) comp Ir.Indexing.Empty
          in
          Context.release ctx;
          SC.canonicalize (Option.value_exn ~here:[%here] !captured)
        in
        let arm_a_key = Cache_plant_ctx.key base_snap arm_a_canon in
        let n_arm = ref 0 and rec_reports = ref [] in
        let rec_ios =
          snd
            (fst
               (Scripted_search.scripted
                  ~settings:[ ("autotune_pin_dir", legs_dir) ]
                  ~measure:(fun _ -> if !n_arm = 0 then 4.0 else 50.0)
                  (fun () ->
                    let root = Context.cpu () in
                    let (), ios =
                      SC.recording_cache_io (fun () ->
                          let ctx, _ =
                            Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~inline_flips:0
                              ~report:(fun r ->
                                Int.incr n_arm;
                                rec_reports := r :: !rec_reports)
                              root loss comp Ir.Indexing.Empty
                          in
                          Context.release ctx;
                          Context.release root)
                    in
                    ((), ios))))
        in
        let rec_keyed =
          match !rec_reports with
          | r :: _ -> Option.is_some r.Autotune.timing_identity
          | [] -> failwith "strict pinned placement replay: recording delivered no report"
        in
        let planted =
          plant
            ~saved:[ SC.Swap { outer = SC.Minted (0, SC.Split_outer); inner = SC.Base 0 } ]
            ~cache_dir:legs_dir arm_a_canon
        in
        let pl_before, verify_before =
          SC.recording_cache_io (fun () ->
              match
                List.filter (SC.entry_keys ~dir:legs_dir)
                  ~f:(String.is_prefix ~prefix:"placements-")
              with
              | [ k ] ->
                  Option.map (SC.lookup_placements ~dir:legs_dir ~key:(Some k)) ~f:(fun e -> (k, e))
              | _ -> None)
        in
        let reports = ref [] and records = ref false in
        let ((raised, ios), record), balanced =
          counted "strict pinned placement replay" (fun () ->
              Scripted_search.scripted
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~measure:(fun _ -> 1.0)
                (fun () ->
                  let root = Context.cpu () in
                  let res =
                    SC.recording_cache_io (fun () ->
                        match
                          Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~inline_flips:0
                            ~report:(fun r -> reports := r :: !reports)
                            ~on_ship:(fun s -> records := not s.Train.ship_replayed)
                            root loss comp Ir.Indexing.Empty
                        with
                        | ctx, _ ->
                            Context.release ctx;
                            false
                        | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true)
                  in
                  Context.release root;
                  res))
        in
        let replay_keyed =
          match !reports with
          | r :: _ -> Option.is_some r.Autotune.timing_identity
          (* Keep the strict-replay claim active when no report was delivered so a missing
             [deliver_pinned_replay_report] fails the [List.length strict_reports = 1] check rather
             than skipping as unkeyed. *)
          | [] -> true
        in
        let (pl_after, sched_after), verify_after =
          SC.recording_cache_io (fun () ->
              let pl =
                Option.bind pl_before ~f:(fun (k, _) ->
                    SC.lookup_placements ~dir:legs_dir ~key:(Some k))
              in
              let sc = SC.lookup ~dir:legs_dir ~key:arm_a_key in
              (pl, sc))
        in
        let pl_kept =
          match (pl_before, pl_after) with
          | Some (_, before), Some after ->
              Sexp.equal (SC.sexp_of_placement_entry before) (SC.sexp_of_placement_entry after)
          | _ -> false
        in
        let sched_kept =
          Option.exists sched_after ~f:(fun (e : SC.entry) -> not (List.is_empty e.saved))
        in
        ( ( ( raised,
              List.rev !reports,
              List.length record.Scripted_search.windows,
              pl_kept,
              sched_kept ),
            balanced ),
          [
            placement_producer ~reports:!rec_reports ~records:true ~keyed:rec_keyed rec_ios;
            planted;
            { Cache_plant.keyed = rec_keyed; ios = verify_before };
            placement_producer ~reports:!reports ~records:!records ~keyed:replay_keyed ios;
            { Cache_plant.keyed = rec_keyed && keyed; ios = verify_after };
          ] ))
  in
  leg_claim strict_producers
    "placements (strict replay): an unreplayable pinned arm fails strictly with no arm search, \
     keeps both entries, and releases every context"
    (strict_raised
    && List.length strict_reports = 1
    && (match strict_reports with
      | [ r ] -> (
          match r.Autotune.outcome with Autotune.Pre_search_failure _ -> true | _ -> false)
      | _ -> false)
    && strict_windows = 0 && strict_pl_kept && strict_sched_kept && strict_balanced);
  (* Unmeasured arm under a cut chain: arm B refuses every window ([Searched_untimed]), so even
     under a pin directory no placement decision is recorded. *)
  let (unm_arm, unm_decisions), unm_producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let n_arm = ref 0 and unm_reports = ref [] and shipped = ref None and attempts = ref 0 in
        let (), ios =
          Autotune.Seam.with_value Autotune.on_candidate_attempt (fun _ -> Int.incr attempts)
          @@ fun () ->
          Autotune.Seam.with_value Autotune.call_budget_elapsed (fun _real ->
              Float.of_int !attempts +. if !n_arm >= 2 then 1000. else 0.)
          @@ fun () ->
          Autotune.Seam.with_value Autotune.budget_elapsed (fun _real -> 0.) @@ fun () ->
          fst
            (Scripted_search.scripted
               ~settings:[ ("autotune_pin_dir", legs_dir) ]
               ~measure:(fun _ -> if !n_arm = 0 then 4.0 else Float.nan)
               (fun () ->
                 let root = Context.cpu () in
                 let (), ios =
                   SC.recording_cache_io (fun () ->
                       let ctx, _ =
                         Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~inline_flips:2
                           ~call_budget:1000.
                           ~report:(fun r ->
                             Int.incr n_arm;
                             unm_reports := r :: !unm_reports)
                           ~on_ship:(fun s -> shipped := Some s)
                           root loss comp Ir.Indexing.Empty
                       in
                       Context.release ctx;
                       Context.release root)
                 in
                 ((), ios)))
        in
        let s = Option.value_exn ~here:[%here] !shipped in
        let unm_keyed =
          match s.Train.ship_report with
          | Some r -> Option.is_some r.Autotune.timing_identity
          | None -> (
              match !unm_reports with
              | r :: _ -> Option.is_some r.Autotune.timing_identity
              | [] -> failwith "placements (unmeasured arm): tune_placements delivered no report")
        in
        ( (s.Train.ship_arm, committed `Placement legs_dir ios),
          [ placement_producer ~reports:!unm_reports ~records:false ~keyed:unm_keyed ios ] ))
  in
  leg_claim unm_producers
    "placements (unmeasured arm): a cut chain over an unmeasured arm records no placement decision"
    (String.equal unm_arm "A" && unm_decisions = 0);
  (* Keep-first concurrent placement publication: plant a valid [Materialize_all] entry inside
     [on_ship] (right before [persist] calls [SC.publish_placements]); the competing entry stays and
     the loser records no committed placement store. *)
  let (kf_shipped, kf_loser_stores, kf_stored_decision), kf_producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let pl_ctx = Context.cpu () in
        let problem = Train.placement_problem pl_ctx loss comp Ir.Indexing.Empty in
        let facts = Context.backend_facts pl_ctx in
        let regime =
          SC.resolve_regime ~facts ~limits:(Context.hardware_limits pl_ctx)
            ~capabilities:(Context.codegen_capabilities pl_ctx)
            ~backend:backend_name ()
        in
        let competing : SC.placement_entry =
          {
            SC.version = SC.placement_entry_version;
            backend = SC.regime_backend regime;
            numerics = SC.regime_numerics regime;
            codegen = SC.regime_codegen regime;
            objective = SC.regime_objective regime;
            problem_digest = SC.digest problem;
            decision = SC.Materialize_all;
            outcome_digest =
              Train.placement_outcome_digest pl_ctx loss comp Ir.Indexing.Empty SC.Materialize_all;
            shipped_ms = 2.0;
            arm_a_ms = 4.0;
            arm_b_ms = 2.0;
            call_budget_stopped_flips = true;
          }
        in
        Context.release pl_ctx;
        let root = Context.cpu () in
        let planted_ios = ref []
        and n_arm = ref 0
        and kf_reports = ref []
        and shipped = ref None
        and pl_key = ref None in
        let (), ios =
          fst
            (Scripted_search.scripted
               ~settings:[ ("autotune_pin_dir", legs_dir) ]
               ~measure:(fun _ -> if !n_arm = 0 then 4.0 else 50.0)
               (fun () ->
                 SC.recording_cache_io (fun () ->
                     let ctx, _ =
                       Train.tune_placements ~beam_width:1 ~rounds:0 ~repeats:1 ~inline_flips:0
                         ~report:(fun r ->
                           Int.incr n_arm;
                           kf_reports := r :: !kf_reports)
                         ~on_ship:(fun s ->
                           shipped := Some s;
                           let tid =
                             match s.Train.ship_report with
                             | Some r -> r.Autotune.timing_identity
                             | None -> (
                                 match !kf_reports with
                                 | r :: _ -> r.Autotune.timing_identity
                                 | [] -> None)
                           in
                           let k = SC.placement_key ~timing_identity:tid ~regime problem in
                           pl_key := k;
                           let (), pio =
                             SC.recording_cache_io (fun () ->
                                 SC.store_placements ~dir:legs_dir ~key:k competing)
                           in
                           planted_ios := pio)
                         root loss comp Ir.Indexing.Empty
                     in
                     Context.release ctx)))
        in
        Context.release root;
        let stored, verify =
          SC.recording_cache_io (fun () -> SC.lookup_placements ~dir:legs_dir ~key:!pl_key)
        in
        (* Subtract the competing store we injected inside [on_ship]: the loser itself must have
           committed zero placement stores. *)
        let loser_stores =
          committed `Placement legs_dir ios - committed `Placement legs_dir !planted_ios
        in
        let s = Option.value_exn ~here:[%here] !shipped in
        let kf_keyed =
          match s.Train.ship_report with
          | Some r -> Option.is_some r.Autotune.timing_identity
          | None -> (
              match !kf_reports with
              | r :: _ -> Option.is_some r.Autotune.timing_identity
              | [] -> failwith "placements (keep-first race): tune_placements delivered no report")
        in
        ( (s.Train.ship_arm, loser_stores, Option.map stored ~f:(fun e -> e.SC.decision)),
          [
            (* The competing writer is keyed by the shipping report. The loser keeps its entry. *)
            placement_producer ~reports:!kf_reports ~records:true ~keyed:kf_keyed (ios @ verify);
          ] ))
  in
  leg_claim kf_producers
    "placements (keep-first race): a competing valid decision committed before persist stays"
    (String.equal kf_shipped "A" && kf_loser_stores = 0
    && Option.equal SC.equal_placement_decision kf_stored_decision (Some SC.Materialize_all))

(* --- A crown whose saved form did not replay is never pinned. --- *)

let () =
  let (o, refused, stored), producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let callback, refused = refuse_first_pool () in
        let (o : Scripted_search.observed) =
          FI.with_callback callback ~f:(fun () ->
              Scripted_search.search
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~tag:"unreplayed" ~measure:(measure `Forward) (snd chain))
        in
        let stored, verify =
          SC.recording_cache_io (fun () -> SC.lookup ~dir:legs_dir ~key:pin_key)
        in
        (* The search reports [Searched], but its failed validation prevents publication. *)
        ((o, !refused, stored), [ producer_of_observed ~can_publish:false o; key_producer verify ]))
  in
  let ios = all_ios producers in
  (* The refusal hits the validating replay before publication; the shipped replay after it is not
     refused, so the process ships its own crown. *)
  leg_claim producers "unreplayed: a crown whose validating replay was refused is not pinned"
    (refused = 1
    && (match o.report.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && (not (stores_in legs_dir ios))
    && Option.is_none stored)

(* --- A deferred pinned replay whose final link is refused fails the compile, never substitutes. *)

let () =
  let (outcome, refused, raised, substitute), producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        (* The pin this replay rests on is recorded here, so the claim rests on its store too. *)
        let (recording : Scripted_search.observed) =
          Scripted_search.search
            ~settings:[ ("autotune_pin_dir", legs_dir) ]
            ~tag:"relink record" ~measure:(measure `Forward) (snd chain)
        in
        let report = ref None in
        let (deferred, observed), ios =
          Scripted_search.with_settings
            [ ("autotune_pin_dir", legs_dir) ]
            (fun () ->
              SC.recording_cache_io (fun () ->
                  Scripted_search.with_observed_identity (fun () ->
                      Observing.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1
                        ~report:(fun r -> report := Some r)
                        (Context.cpu ()) (snd chain) Ir.Indexing.Empty)))
        in
        let callback, refused = refuse_first_pool () in
        (* The relink is the compile's first pool: armed from the start. *)
        callback FI.Autotune_before_winner_replay;
        let raised =
          match FI.with_callback callback ~f:(fun () -> Observing.compile_deferred deferred) with
          | ctx, _routine ->
              Context.release ctx;
              false
          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true
        in
        ( (!report, !refused, raised, Observing.shipped_substitute deferred),
          [
            producer_of_observed recording;
            { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios };
          ] ))
  in
  leg_claim producers
    "deferred relink: a refused link of the pinned replay fails the compile, shipping no substitute"
    (Option.exists outcome ~f:(fun (r : Autotune.report) ->
         match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
    && refused = 1 && raised && not substitute)

(* --- A budget-cut crown, pinned, replays into an unbudgeted call. --- *)

let () =
  let (cut, replay), producers =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let (cut : Scripted_search.observed) =
          Scripted_search.search ~attempt_clock:true
            ~settings:[ ("autotune_pin_dir", legs_dir); ("autotune_budget_seconds", "6") ]
            ~tag:"budget" ~measure:(measure `Forward) (snd chain)
        in
        let (replay : Scripted_search.observed) =
          Scripted_search.search
            ~settings:[ ("autotune_pin_dir", legs_dir) ]
            ~tag:"budget replay" ~measure:(measure `Reversed) (snd chain)
        in
        ((cut, replay), [ producer_of_observed cut; producer_of_observed replay ]))
  in
  p "budget: the budgeted search was cut and crowned"
    (cut.report.Autotune.budget_cut
    && match cut.report.Autotune.outcome with Autotune.Searched -> true | _ -> false);
  leg_claim producers "budget: an unbudgeted pinned call replays the cut crown, timing nothing"
    ((match replay.report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
    && String.equal (schedule_text replay.report) (schedule_text cut.report)
    && List.is_empty replay.windows)

(* --- A cold pinned call ships the compile that validated its pin: [tune] that compile itself, so
   the winner-replay point is reached once; [tune_deferred] its code linked again, strictly. --- *)

let () =
  let reset () = Scripted_search.clear_cache_dir legs_dir in
  let (o, hits, stored), producers =
    in_process ~reset (fun () ->
        let hits = ref 0 in
        let (o : Scripted_search.observed) =
          FI.with_callback
            (function FI.Autotune_before_winner_replay -> Int.incr hits | _ -> ())
            ~f:(fun () ->
              Scripted_search.search
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~tag:"cold" ~measure:(measure `Forward) (snd chain))
        in
        let stored, verify =
          SC.recording_cache_io (fun () -> SC.lookup ~dir:legs_dir ~key:pin_key)
        in
        ((o, !hits, stored), [ producer_of_observed o; key_producer verify ]))
  in
  leg_claim producers
    "cold (tune): the pinned crown ships from the compile that validated it, compiled once"
    (hits = 1
    && (match o.report.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && Option.exists stored ~f:(fun (e : SC.entry) ->
        String.equal
          (Sexp.to_string (SC.sexp_of_saved_schedule (flat_saved e)))
          (schedule_text o.report)));
  let (windows, outcome, refused, raised, substitute), producers =
    in_process ~reset (fun () ->
        let report = ref None in
        let ((deferred, observed), ios), record =
          Scripted_search.scripted
            ~settings:[ ("autotune_pin_dir", legs_dir) ]
            ~measure:(measure `Forward)
            (fun () ->
              SC.recording_cache_io (fun () ->
                  Scripted_search.with_observed_identity (fun () ->
                      Observing.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1
                        ~report:(fun r -> report := Some r)
                        (Context.cpu ()) (snd chain) Ir.Indexing.Empty)))
        in
        let callback, refused = refuse_first_pool () in
        callback FI.Autotune_before_winner_replay;
        let raised =
          match FI.with_callback callback ~f:(fun () -> Observing.compile_deferred deferred) with
          | ctx, _routine ->
              Context.release ctx;
              false
          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true
        in
        ( ( record.Scripted_search.windows,
            !report,
            !refused,
            raised,
            Observing.shipped_substitute deferred ),
          [
            schedule_producer
              ~bound:(Bool.to_int (Option.exists !report ~f:searched))
              { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios };
          ] ))
  in
  let ios = all_ios producers in
  leg_claim producers
    "cold (tune_deferred): a refused link of the freshly pinned crown fails the compile, shipping \
     no substitute"
    ((not (List.is_empty windows))
    && Option.exists outcome ~f:(fun (r : Autotune.report) ->
        match r.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && stores_in legs_dir ios && refused = 1 && raised && not substitute)

(* --- A search that raises leaves no context the harness created, and the caller's usable. --- *)

(* [raising_publication ?ctx tag]: a pinned search whose publication raises at its commit point, in
   [?ctx] when given. Returns whether the injection fired (a publication whose cache-open the
   filesystem refused returns before its commit point, and such a run has exercised nothing),
   whether the call raised, and its producer. *)
let raising_publication ?ctx tag =
  Scripted_search.clear_cache_dir legs_dir;
  let fired = ref false in
  let observed = ref None in
  let module Raising_driver : module type of Autotune.Context_driver = struct
    include Scripted_search.Driver

    let timing_identity ctx =
      let tid = Scripted_search.Driver.timing_identity ctx in
      observed := Some (Option.is_some tid);
      tid
  end
  in
  let module Raising_autotune = Autotune.Make (Raising_driver) in
  let raised, ios =
    SC.recording_cache_io (fun () ->
        match
          FI.with_callback
            (function
              | FI.Schedule_cache_before_commit ->
                  fired := true;
                  raise
                    (Ir.Schedule_outcome.Device_memory_exhausted
                       {
                         backend = "simulated";
                         requested = 1;
                         free = Some 0;
                         detail = "gh-ocannl-2797 simulated publication failure";
                       })
              | _ -> ())
            ~f:(fun () ->
              Scripted_search.search ?ctx ~tune:Raising_autotune.tune
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~tag ~measure:(measure `Forward) (snd chain))
        with
        | (_ : Scripted_search.observed) -> false
        | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true)
  in
  (!fired, raised, { Cache_plant.keyed = Option.value_exn ~here:[%here] !observed; ios })

(* The publication raising releases the validating compile it would have shipped, and the harness
   its root. *)
let () =
  let (fired, raised, producer), balanced =
    counted "raising" (fun () -> raising_publication "raising")
  in
  leg_claim [ producer ]
    "raising publication: the injected failure fired, the call fails, and every context it created \
     was released"
    (fired && raised && balanced)

(* Reading the shipped routine's output raises: the tensor is computed by no routine of the lineage
   and has no host initialization, so [Context.to_host] refuses it as not present -- the failure
   site this leg is about, matched by its refusal naming the tensor, so a raise anywhere earlier
   fails the claim. The harness releases the shipped context, then its root. *)
let () =
  let sa = Fissioned_chain.matrix ~label:"stray_a" ~modulus:3 ~offset:0. ~stride:1. in
  let sb = Fissioned_chain.matrix ~label:"stray_b" ~modulus:5 ~offset:1. ~stride:1. in
  let%op stray = sa + sb in
  let read_refused, balanced =
    counted "raising read" (fun () ->
        match
          Scripted_search.search ~output:stray ~tag:"raising read" ~measure:(measure `Forward)
            (snd chain)
        with
        | (_ : Scripted_search.observed) -> false
        | exception Utils.User_error message ->
            eprintf "raising read (not part of the golden): %s\n%!" message;
            String.is_prefix message ~prefix:"Context.to_host: node "
            && String.is_substring message
                 ~substring:
                   (Stdlib.Format.asprintf "%a is not present in context" Ir.Tnode.Debug_name.pp
                      (Ir.Tnode.debug_name stray.value)))
  in
  p
    "raising output read: the read of the uncomputed output is refused, and every context the \
     search created was released"
    (read_refused && balanced)

(* A context the caller supplied stays the caller's: after the raise it still compiles and runs the
   chain, and is released here. The reference's root is its own ([Scripted_search.untuned] creates
   and releases it), so the census counts every context the leg created. *)
let () =
  let (fired, raised, producer, usable), balanced =
    counted "raising (supplied context)" (fun () ->
        let reference = Scripted_search.untuned (fst chain) (snd chain) in
        let ctx = Context.cpu () in
        let fired, raised, producer = raising_publication ~ctx "raising (supplied context)" in
        let usable =
          match Scripted_search.untuned ~ctx (fst chain) (snd chain) with
          | values -> Array.equal Float.equal values reference
          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) ->
              eprintf "raising (supplied context) (not part of the golden): reuse failed: %s\n%!"
                (Exn.to_string exn);
              false
        in
        Context.release ctx;
        (fired, raised, producer, usable))
  in
  leg_claim [ producer ]
    "raising publication, a supplied context: the call fails, the caller's context still compiles \
     and runs the chain, and every context the leg created was released"
    (fired && raised && usable && balanced)

(* A release that fails on the way out of a returned call: the root the harness created is still
   released, and the release's failure is what propagates. [Scripted_search.untuned] holds its
   contexts in the scopes [search] does, and releases nothing but its shipped context and its root,
   so the injected failure lands on the shipped context's release (which then commits nothing). *)
let () =
  let hits = ref 0 in
  let detail = "gh-ocannl-2797 simulated release failure" in
  let before = census () in
  let failed =
    match
      FI.with_callback
        (function
          | FI.Finalize_before_await ->
              Int.incr hits;
              if !hits = 1 then failwith detail
          | _ -> ())
        ~f:(fun () -> Scripted_search.untuned (fst chain) (snd chain))
    with
    | (_ : float array) -> false
    | exception Failure message -> String.equal message detail
  in
  let after = census () in
  let created = after.Ir.Alloc_census.contexts_created - before.Ir.Alloc_census.contexts_created
  and released =
    after.Ir.Alloc_census.contexts_released - before.Ir.Alloc_census.contexts_released
  in
  eprintf "failing release (not part of the golden): hits %d, created %d, released %d\n%!" !hits
    created released;
  p
    "a failing release of the shipped context: its failure propagates, and every other context the \
     harness created was released"
    (failed && created >= 2 && released = created - 1)

(* --- GPU leg ([Context.auto ()]): exercises device timing identity, dispatchable concurrent pin
   replay, and the pre-codegen [Transform] dispatchable gate on a GPU backend (gh-ocannl-2874).
   Skips cleanly on CPU. --- *)

let gpu_leg_ios = ref []

let () =
  let auto_ctx = Context.auto () in
  let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts auto_ctx) in
  let gpu_snap = Cache_plant_ctx.snapshot auto_ctx in
  let gpu_keyed = Cache_plant_ctx.keyed gpu_snap in
  let gpu_leg = Verdict.leg ~when_:is_gpu ~on:"GPU backend" () in
  let pe, comp = placement_chain in
  let approx_equal a b = Float.(abs (a -. b) <= 1e-4) in
  let run_gpu () =
    Scripted_search.clear_cache_dir gpu_legs_dir;
    let reference = Scripted_search.untuned ~ctx:auto_ctx pe comp in
    let gpu_known = known_nodes ~ctx:auto_ctx comp in
    let gpu_canon =
      let captured = ref None in
      let ctx, _ =
        Context.compile
          ~lowered_transform:(fun opt ->
            captured := Some opt;
            [ opt ])
          auto_ctx comp Ir.Indexing.Empty
      in
      Context.release ctx;
      SC.canonicalize (Option.value_exn ~here:[%here] !captured)
    in
    let gpu_key = Cache_plant_ctx.key gpu_snap gpu_canon in
    let gpu_settings = [ ("autotune_pin_dir", gpu_legs_dir); ("autotune_keep_fraction", "1.0") ] in
    let _, _, _, rec_p =
      search_with_segments ~ctx:auto_ctx ~known:gpu_known ~output:pe ~settings:gpu_settings
        ~tag:"gpu record" ~measure:(measure `Forward) comp
    in
    let recorded_entry, verify_rec =
      SC.recording_cache_io (fun () -> SC.lookup ~dir:gpu_legs_dir ~key:gpu_key)
    in
    (* Independent replay of the recorded dispatchable crown, and unpinned local control under
       [`Reversed]: proves the concurrent race loser ships the kept pin's segments rather than its
       own [`Reversed] winner. *)
    let _, _, gpu_planted_replay_segs, planted_replay_p =
      search_with_segments ~ctx:auto_ctx ~known:gpu_known ~output:pe ~settings:gpu_settings
        ~tag:"gpu planted replay" ~measure:(measure `Reversed) comp
    in
    Scripted_search.clear_cache_dir gpu_legs_dir;
    let _, _, gpu_local_control_segs, _ =
      search_with_segments ~ctx:auto_ctx ~known:gpu_known ~output:pe
        ~settings:
          [
            ("autotune_pin_dir", ""); ("autotune_cache_dir", ""); ("autotune_keep_fraction", "1.0");
          ]
        ~tag:"gpu local control" ~measure:(measure `Reversed) comp
    in
    (* Concurrent race on GPU: clear the directory, run a search under [`Reversed], and plant the
       real dispatchable GPU crown [recorded_entry] (with distinctive times and refusals) at
       [Autotune_before_winner_replay]. *)
    Scripted_search.clear_cache_dir gpu_legs_dir;
    let planted_valid = ref [] in
    let (race_report, race_output, race_segs, race_p), race_balanced =
      counted "gpu race (valid crown)" (fun () ->
          FI.with_callback
            (function
              | FI.Autotune_before_winner_replay when List.is_empty !planted_valid ->
                  Option.iter recorded_entry ~f:(fun (e : SC.entry) ->
                      let modified =
                        {
                          e with
                          SC.best_ms = 1.25;
                          baseline_ms = 3.5;
                          refusals = Some race_refusals;
                        }
                      in
                      let (), pio =
                        SC.recording_cache_io (fun () ->
                            SC.store ~dir:gpu_legs_dir ~key:gpu_key modified)
                      in
                      planted_valid := pio)
              | _ -> ())
            ~f:(fun () ->
              search_with_segments ~ctx:auto_ctx ~known:gpu_known ~output:pe ~settings:gpu_settings
                ~tag:"gpu race" ~measure:(measure `Reversed) comp))
    in
    (* Strict GPU unparallelized concurrent pin: plant an empty whole-routine schedule ([saved =
       []]), which [candidate_transform]'s pre-codegen [dispatchable ~is_gpu:true] gate rejects at
       [Transform] as [Not_dispatched]. *)
    Scripted_search.clear_cache_dir gpu_legs_dir;
    let planted_serial = ref None and bad_reports = ref [] in
    let (bad_raised, bad_p), bad_balanced =
      counted "gpu race (unparallelized pin)" (fun () ->
          let ((raised, observed), ios), _ =
            FI.with_callback
              (function
                | FI.Autotune_before_winner_replay when Option.is_none !planted_serial ->
                    planted_serial :=
                      Some
                        (Cache_plant_ctx.plant ~saved:[] ~cache_dir:gpu_legs_dir gpu_snap gpu_canon)
                | _ -> ())
              ~f:(fun () ->
                Scripted_search.scripted ~settings:gpu_settings ~measure:(measure `Forward)
                  (fun () ->
                    SC.recording_cache_io (fun () ->
                        Scripted_search.with_observed_identity (fun () ->
                            match
                              Observing.tune ~beam_width:2 ~rounds:0 ~repeats:1
                                ~report:(fun r -> bad_reports := r :: !bad_reports)
                                auto_ctx comp Ir.Indexing.Empty
                            with
                            | ctx, _ ->
                                Context.release ctx;
                                false
                            | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) ->
                                true))))
          in
          (raised, { Cache_plant.keyed = Option.value_exn ~here:[%here] observed; ios }))
    in
    let valid_producers =
      [
        rec_p;
        { Cache_plant.keyed = gpu_keyed; ios = verify_rec @ !planted_valid };
        planted_replay_p;
        race_p;
      ]
    in
    let serial_producers = Option.to_list !planted_serial @ [ bad_p ] in
    gpu_leg_ios := all_ios valid_producers @ all_ios serial_producers;
    ( reference,
      recorded_entry,
      gpu_planted_replay_segs,
      gpu_local_control_segs,
      race_report,
      race_output,
      race_segs,
      race_balanced,
      valid_producers,
      bad_raised,
      List.rev !bad_reports,
      bad_balanced,
      serial_producers )
  in
  let gpu_res = if is_gpu then Some (run_gpu ()) else None in
  in_leg ~leg:gpu_leg
    "gpu race: losing recorder ships a dispatchable GPU crown's routine with its times, refusals \
     and values" (fun label ->
      let ( reference,
            recorded_entry,
            gpu_planted_replay_segs,
            gpu_local_control_segs,
            race_report,
            race_output,
            race_segs,
            race_balanced,
            valid_producers,
            _,
            _,
            _,
            _ ) =
        Option.value_exn ~here:[%here] gpu_res
      in
      Cache_plant.rests_on valid_producers label
        ((match race_report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
        && Option.exists recorded_entry ~f:(fun (e : SC.entry) ->
            String.equal
              (Sexp.to_string (SC.sexp_of_saved_schedule (flat_saved e)))
              (schedule_text race_report))
        && (not (same_segments gpu_local_control_segs gpu_planted_replay_segs))
        && same_segments race_segs gpu_planted_replay_segs
        && Float.equal race_report.Autotune.best_ms 1.25
        && race_report.Autotune.timings_contended = 3
        && race_report.Autotune.timings_unbatched = 1
        && race_report.Autotune.timings_unreadable = 2
        && Array.equal approx_equal race_output reference
        && race_balanced));
  in_leg ~leg:gpu_leg
    "gpu race (unparallelized kept pin): pre-codegen dispatchable gate rejects it at Transform \
     with one Pre_search_failure report and balanced contexts" (fun label ->
      let _, _, _, _, _, _, _, _, _, bad_raised, bad_reports, bad_balanced, serial_producers =
        Option.value_exn ~here:[%here] gpu_res
      in
      Cache_plant.rests_on serial_producers label
        (bad_raised
        && List.length bad_reports = 1
        && (match bad_reports with
          | [ r ] -> (
              (match r.Autotune.outcome with Autotune.Pre_search_failure _ -> true | _ -> false)
              &&
              match r.Autotune.cache_replay_refusal with
              | Some
                  {
                    Ir.Schedule_outcome.phase = Ir.Schedule_outcome.Transform;
                    cause = Ir.Schedule_outcome.Not_dispatched _;
                    _;
                  } ->
                  true
              | _ -> false)
          | _ -> false)
        && bad_balanced));
  Context.release auto_ctx;
  in_leg ~leg:gpu_leg "the gpu legs' directory: the GPU legs' stores were not all refused"
    (fun label ->
      Cache_plant.not_every_store_refused ~expected:gpu_keyed label
        (List.filter !gpu_leg_ios ~f:(fun (io : SC.cache_io) -> String.equal io.dir gpu_legs_dir)))

(* --- The unwaived store checks: of the real store attempts there -- two or more each -- not every
   one was refused. A refusal that persists in a directory fails here instead of only skipping the
   claims resting on it. --- *)

let () =
  Cache_plant.judge_stores child_schedules ~dir:pin_dir
    "the pin directory: the children's stores were not all refused";
  Cache_plant.judge_stores child_schedules ~dir:ordinary_dir
    "the ordinary directory: the controls' stores were not all refused";
  Cache_plant.judge_stores child_schedules ~dir:budget_pin_dir
    "the budget pin directory: the recording child's stores were not all refused";
  Cache_plant.judge_stores child_schedules ~dir:uncut_pin_dir
    "the uncut pin directory: the recording child's stores were not all refused";
  Cache_plant.judge_stores leg_schedules ~dir:legs_dir
    "the legs' directory: not every schedule store was refused";
  Cache_plant.judge_stores leg_placements ~dir:legs_dir
    "the legs' directory: not every placement store was refused"
