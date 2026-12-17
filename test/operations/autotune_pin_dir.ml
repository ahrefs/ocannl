(* gh-ocannl-2797: a crowned schedule pinned across processes ([autotune_pin_dir]).

   Before the key, nothing carried a crown from one process to the next except the schedule cache,
   and the cache stores nothing for a search any of whose timing windows was refused; tests empty
   their cache directory first anyway. A near-tie crown was then a coin flip per process. A pin
   directory replaces every schedule store of the process (the configured one, any a caller passes,
   and [Train.tune_placements]' placement store), keeps a search's timed crown even when other
   windows were refused, and replays it in every later process without timing anything -- strictly:
   a pin that no longer replays fails the call instead of being searched over.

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
   (distinct keys): the recording ranking ships arm A with a refused window, so the placement store
   records no decision, and the control's reversed ranking ships arm B. Both arms are pinned, and
   the reversed-ranking replay ships arm A again with the recorded schedule, timing nothing -- the
   decision re-derived from both arms' recorded times.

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
   read, its schedule pins or its placement decision. One unwaived check per directory, over its two
   or more real store attempts and gated on its producers' identities, keeps a refusal that persists
   there from making those a permanent skip. The directories are private to this process and its
   children, which run one at a time: every handle a cache operation opens is closed when it
   returns, so no other process holds an entry while a leg clears its directory. *)

open Base
open Stdio
open Ocannl.Operation.DSL_modules
module SC = Ir.Schedule_cache
module LL = Ir.Low_level
module Cache_plant = Test_utils.Cache_plant
module Train = Ocannl.Train
open Verdict.Claims

let pin_dir = "autotune_cache_pin_dir_pins"
let ordinary_dir = "autotune_cache_pin_dir_ordinary"

(* The in-process legs share one pin directory, each starting from it cleared, so their real stores
   form one group the unwaived store check judges. *)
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

let run_deferred () =
  let qg, comp = chain in
  let report = ref None in
  let (substitute, values, producer), record =
    Scripted_search.scripted ~measure:(measure `Reversed) (fun () ->
        let root = Context.cpu () in
        let keyed = Option.is_some (Context.timing_identity root) in
        let deferred, ios =
          SC.recording_cache_io (fun () ->
              Autotune.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:ordinary_dir
                ~report:(fun r -> report := Some r)
                root comp Ir.Indexing.Empty)
        in
        let ctx, routine = Autotune.compile_deferred deferred in
        let ctx = Context.run ctx routine in
        let values = Context.get_values ctx qg.Tensor.value in
        Context.release ctx;
        Context.release root;
        (Autotune.shipped_substitute deferred, values, { Cache_plant.keyed; ios }))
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
  let shipped = ref None and contended = ref 0 and unbatched = ref 0 and unreadable = ref 0 in
  let contention = ref 0 in
  let producer, record =
    Scripted_search.scripted ~measure:(measure ranking) (fun () ->
        let root = Context.cpu () in
        let keyed = Option.is_some (Context.timing_identity root) in
        let (), ios =
          SC.recording_cache_io (fun () ->
              let ctx, _routine =
                Train.tune_placements ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir
                  ~report:(fun r ->
                    contended := !contended + r.Autotune.timings_contended;
                    unbatched := !unbatched + r.Autotune.timings_unbatched;
                    unreadable := !unreadable + r.Autotune.timings_unreadable;
                    contention := !contention + Autotune.contention_refusals r)
                  ~on_ship:(fun s -> shipped := Some s)
                  root pe comp Ir.Indexing.Empty
              in
              Context.release ctx;
              Context.release root)
        in
        { Cache_plant.keyed; ios })
  in
  let s = Option.value_exn ~here:[%here] !shipped in
  emit "arm" s.Train.ship_arm;
  emit "schedule" (Option.value_map s.Train.ship_report ~default:"none" ~f:schedule_text);
  emit "contended" (Int.to_string !contended);
  emit "unbatched" (Int.to_string !unbatched);
  emit "unreadable" (Int.to_string !unreadable);
  emit "contention" (Int.to_string !contention);
  emit "windows" (Int.to_string (List.length record.Scripted_search.windows));
  emit "pinned" (Int.to_string (committed `Schedule pin_dir producer.ios));
  emit "decisions" (Int.to_string (committed `Placement pin_dir producer.ios));
  Cache_plant.print_producer producer

let child_mode =
  match Stdlib.Sys.argv with
  | [| _; "--place-record" |] -> Some (fun () -> run_placements ~ranking:`Forward ~cache_dir:"")
  | [| _; "--place-control" |] ->
      Some (fun () -> run_placements ~ranking:`Reversed ~cache_dir:ordinary_dir)
  | [| _; "--place-replay" |] -> Some (fun () -> run_placements ~ranking:`Reversed ~cache_dir:"")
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
let () = List.iter [ pin_dir; ordinary_dir; legs_dir ] ~f:Scripted_search.clear_cache_dir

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
  let ambient =
    Array.filter (Unix.environment ()) ~f:(fun kv ->
        not (String.is_prefix kv ~prefix:(pin_env ^ "=")))
  in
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

(* The children's real store attempts, for the unwaived checks, beside the schedule stores each
   keyed child was bound to attempt in its directory: a chain child one, a placement child two (its
   two arms). *)
let child_stores = Cache_plant.store_ledger ()

let () =
  let record_ok, record, record' = child ~pin:pin_dir "--record" in
  let control_ok, control, control' = child "--control" in
  let replay_ok, replay, replay' = child ~pin:pin_dir "--replay" in
  let deferred_ok, deferred, deferred' = child ~pin:pin_dir "--replay-deferred" in
  Cache_plant.charge child_stores ~dir:pin_dir ~bound:1 record';
  Cache_plant.charge child_stores ~dir:ordinary_dir ~bound:1 control';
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
  let record_ok, record, record' = child ~pin:pin_dir "--place-record" in
  let control_ok, control, control' = child "--place-control" in
  let replay_ok, replay, replay' = child ~pin:pin_dir "--place-replay" in
  Cache_plant.charge child_stores ~dir:pin_dir ~bound:2 record';
  Cache_plant.charge child_stores ~dir:ordinary_dir ~bound:2 control';
  p_all "placements: every child ran to completion" [ record_ok; control_ok; replay_ok ] ~f:Fn.id;
  p "placements: unpinned, the reversed ranking ships arm B"
    (is "arm" "B" control && is "contended" "0" control);
  p "placements: the recording ranking ships arm A, with a refused window"
    (is "arm" "A" record && Option.exists (record "contended") ~f:(fun n -> Int.of_string n > 0));
  rests_on ~kind:`Placement [ record' ]
    "placements: the refused window kept the decision out of the placement store"
    (is "decisions" "0" record);
  rests_on ~kind:`Schedule [ record' ] "placements: both arms are pinned, the losing one included"
    (is "pinned" "2" record);
  rests_on ~kind:`Schedule [ record'; replay' ]
    "placements: the reversed-ranking replay ships arm A's recorded schedule, timing nothing"
    (is "arm" "A" replay
    && Option.equal String.equal (replay "schedule") (record "schedule")
    && is "windows" "0" replay);
  (* [Train]'s readers of refused windows -- whether the placement store records the decision, which
     flips a lost twin spares, the family profitability -- read the arm reports' counts, and
     [Autotune.contention_refusals] attributes them by cause; the replay reports the recording's,
     cause by cause. The recording's refusals are the scripted NaNs, degenerate readings. *)
  rests_on ~kind:`Schedule [ record'; replay' ]
    "placements: the replay reports the recording's refused windows by cause"
    (let same k = Option.equal String.equal (replay k) (record k) in
     same "contended" && same "unbatched" && same "unreadable");
  (* It rests on the evidence the replay read -- the recording's arm pins, published, and their
     replay -- and on the replay's own placement-decision operations. *)
  rests_on
    [
      Cache_plant.only `Schedule record';
      Cache_plant.only `Schedule replay';
      Cache_plant.only `Placement replay';
    ]
    "placements: reading the same evidence, the replay records no decision either"
    (is "decisions" "0" replay);
  rests_on ~kind:`Schedule [ record'; replay' ]
    "placements: none of those refusals is host contention, on the recording or on the replay"
    (is "contention" "0" record && is "contention" "0" replay)

(* --- In this process: the base lowering a pinned entry is keyed by, for planting one. --- *)

let canon =
  let captured = ref None in
  let ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some (LL.hermetic_copy opt);
        [ opt ])
      (Context.cpu ()) (snd chain) Ir.Indexing.Empty
  in
  Context.release ctx;
  SC.canonicalize (Option.value_exn ~here:[%here] !captured)

let base_ctx = Context.cpu ()
let timing_identity = Context.timing_identity base_ctx
let keyed = Option.is_some timing_identity

(* Planting and lookup under the routine's own key; each call site names its directory as a
   literal-bound constant, so the cache-directory scan can check it. *)
let plant =
  Cache_plant.plant ~backend:backend_name
    ~facts:(Context.backend_facts_of_name backend_name)
    ~timing_identity
    ~limits:(Context.hardware_limits base_ctx)
    ~capabilities:(Context.codegen_capabilities base_ctx)

(* An entry's schedule as a report's [best_schedule] spells it: the prelude, then each segment's. *)
let flat_saved (e : SC.entry) =
  e.saved
  @ Option.value_map e.segments ~default:[] ~f:(List.concat_map ~f:(fun seg -> seg.SC.seg_saved))

let pin_key =
  Cache_plant.key ~backend:backend_name
    ~facts:(Context.backend_facts_of_name backend_name)
    ~timing_identity
    ~limits:(Context.hardware_limits base_ctx)
    ~capabilities:(Context.codegen_capabilities base_ctx)
    canon

(* The in-process legs rest their claims on their own cache operations under the same shared rule,
   the lookups that verify a result among them; their real stores, all in [legs_dir], are judged
   together by the unwaived check at the end of the file. *)
let leg_ios = ref []

let in_process ~reset run =
  reset ();
  let ((_, ios) as result) = run () in
  leg_ios := !leg_ios @ ios;
  result

let leg_claim ios label b = Cache_plant.unless_unkeyed_or_refused ~identity:keyed ios label b

(* --- Strict replay: a pinned entry that cannot replay fails the call. --- *)

let () =
  let _qg, comp = chain in
  List.iter [ true; false ] ~f:(fun search ->
      let label = if search then "search on" else "search off" in
      let report = ref None in
      let (raised, attempts), ios =
        in_process
          ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
          (fun () ->
            report := None;
            let planted =
              plant
                ~saved:[ SC.Swap { outer = SC.Minted (0, SC.Split_outer); inner = SC.Base 0 } ]
                ~cache_dir:legs_dir canon
            in
            let (raised, ios), record =
              Scripted_search.scripted
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~measure:(fun _ -> 1.)
                (fun () ->
                  SC.recording_cache_io (fun () ->
                      match
                        Autotune.tune ~search ~beam_width:2 ~rounds:0 ~repeats:1
                          ~report:(fun r -> report := Some r)
                          (Context.cpu ()) comp Ir.Indexing.Empty
                      with
                      | ctx, _routine ->
                          Context.release ctx;
                          false
                      | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true))
            in
            ((raised, record.Scripted_search.attempts), planted @ ios))
      in
      leg_claim ios
        ("strict (" ^ label ^ "): a pinned crown that does not replay fails the call")
        (raised
        && Option.exists !report ~f:(fun (r : Autotune.report) ->
            match r.Autotune.outcome with Autotune.Pre_search_failure _ -> true | _ -> false));
      leg_claim ios
        ("strict (" ^ label
       ^ "): nothing past the base lowering was attempted, and nothing was stored over the pin")
        (List.equal String.equal attempts [ "baseline" ]
        && List.count ios ~f:(fun (io : SC.cache_io) ->
               match io.op with SC.Store -> true | SC.Lookup -> false)
           = 1))

module FI = Ir.Resource_fault_injection

(* --- A pin another process committed after this one finished searching, before it published, is
   kept (the race the publication's write lock decides). --- *)

let () =
  let (o, stored), ios =
    in_process
      ~reset:(fun () -> Scripted_search.clear_cache_dir legs_dir)
      (fun () ->
        let planted = ref [] in
        let (o : Scripted_search.observed) =
          FI.with_callback
            (function
              (* The winner-replay point before publication: the search is over, nothing is
                 published. *)
              | FI.Autotune_before_winner_replay when List.is_empty !planted ->
                  planted := plant ~saved:[] ~cache_dir:legs_dir canon
              | _ -> ())
            ~f:(fun () ->
              Scripted_search.search
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~tag:"race" ~measure:(measure `Forward) (snd chain))
        in
        let stored, verify =
          SC.recording_cache_io (fun () -> SC.lookup ~dir:legs_dir ~key:pin_key)
        in
        ((o, stored), !planted @ o.ios @ verify))
  in
  leg_claim ios "race: a pin committed after the search, before its publication, stays"
    ((match o.report.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && (not (List.is_empty o.report.Autotune.best_schedule))
    && Option.exists stored ~f:(fun (e : SC.entry) -> List.is_empty e.saved))

(* --- A crown whose saved form did not replay is never pinned. --- *)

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

let () =
  let (o, refused, stored), ios =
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
        ((o, !refused, stored), o.ios @ verify))
  in
  (* The refusal hits the validating replay before publication; the shipped replay after it is not
     refused, so the process ships its own crown. *)
  leg_claim ios "unreplayed: a crown whose validating replay was refused is not pinned"
    (refused = 1
    && (match o.report.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && (not (stores_in legs_dir ios))
    && Option.is_none stored)

(* --- A deferred pinned replay whose final link is refused fails the compile, never substitutes. *)

let () =
  let (outcome, refused, raised, substitute), ios =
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
        let deferred, ios =
          Scripted_search.with_settings
            [ ("autotune_pin_dir", legs_dir) ]
            (fun () ->
              SC.recording_cache_io (fun () ->
                  Autotune.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1
                    ~report:(fun r -> report := Some r)
                    (Context.cpu ()) (snd chain) Ir.Indexing.Empty))
        in
        let callback, refused = refuse_first_pool () in
        (* The relink is the compile's first pool: armed from the start. *)
        callback FI.Autotune_before_winner_replay;
        let raised =
          match FI.with_callback callback ~f:(fun () -> Autotune.compile_deferred deferred) with
          | ctx, _routine ->
              Context.release ctx;
              false
          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true
        in
        ((!report, !refused, raised, Autotune.shipped_substitute deferred), recording.ios @ ios))
  in
  leg_claim ios
    "deferred relink: a refused link of the pinned replay fails the compile, shipping no substitute"
    (Option.exists outcome ~f:(fun (r : Autotune.report) ->
         match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
    && refused = 1 && raised && not substitute)

(* --- A budget-cut crown, pinned, replays into an unbudgeted call. --- *)

let () =
  let (cut, replay), ios =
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
        ((cut, replay), cut.ios @ replay.ios))
  in
  p "budget: the budgeted search was cut and crowned"
    (cut.report.Autotune.budget_cut
    && match cut.report.Autotune.outcome with Autotune.Searched -> true | _ -> false);
  leg_claim ios "budget: an unbudgeted pinned call replays the cut crown, timing nothing"
    ((match replay.report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false)
    && String.equal (schedule_text replay.report) (schedule_text cut.report)
    && List.is_empty replay.windows)

(* --- A cold pinned call ships the compile that validated its pin: [tune] that compile itself, so
   the winner-replay point is reached once; [tune_deferred] its code linked again, strictly. --- *)

let () =
  let reset () = Scripted_search.clear_cache_dir legs_dir in
  let (o, hits, stored), ios =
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
        ((o, !hits, stored), o.ios @ verify))
  in
  leg_claim ios
    "cold (tune): the pinned crown ships from the compile that validated it, compiled once"
    (hits = 1
    && (match o.report.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && Option.exists stored ~f:(fun (e : SC.entry) ->
        String.equal
          (Sexp.to_string (SC.sexp_of_saved_schedule (flat_saved e)))
          (schedule_text o.report)));
  let (windows, outcome, refused, raised, substitute), ios =
    in_process ~reset (fun () ->
        let report = ref None in
        let (deferred, ios), record =
          Scripted_search.scripted
            ~settings:[ ("autotune_pin_dir", legs_dir) ]
            ~measure:(measure `Forward)
            (fun () ->
              SC.recording_cache_io (fun () ->
                  Autotune.tune_deferred ~beam_width:2 ~rounds:0 ~repeats:1
                    ~report:(fun r -> report := Some r)
                    (Context.cpu ()) (snd chain) Ir.Indexing.Empty))
        in
        let callback, refused = refuse_first_pool () in
        callback FI.Autotune_before_winner_replay;
        let raised =
          match FI.with_callback callback ~f:(fun () -> Autotune.compile_deferred deferred) with
          | ctx, _routine ->
              Context.release ctx;
              false
          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true
        in
        ( ( record.Scripted_search.windows,
            !report,
            !refused,
            raised,
            Autotune.shipped_substitute deferred ),
          ios ))
  in
  leg_claim ios
    "cold (tune_deferred): a refused link of the freshly pinned crown fails the compile, shipping \
     no substitute"
    ((not (List.is_empty windows))
    && Option.exists outcome ~f:(fun (r : Autotune.report) ->
        match r.Autotune.outcome with Autotune.Searched -> true | _ -> false)
    && stores_in legs_dir ios && refused = 1 && raised && not substitute)

(* --- A search that raises leaves no context the harness created, and the caller's usable. --- *)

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

(* [raising_publication ?ctx tag]: a pinned search whose publication raises at its commit point, in
   [?ctx] when given. Returns whether the injection fired (a publication whose cache-open the
   filesystem refused returns before its commit point, and such a run has exercised nothing),
   whether the call raised, and its cache operations. *)
let raising_publication ?ctx tag =
  Scripted_search.clear_cache_dir legs_dir;
  let fired = ref false in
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
              Scripted_search.search ?ctx
                ~settings:[ ("autotune_pin_dir", legs_dir) ]
                ~tag ~measure:(measure `Forward) (snd chain))
        with
        | (_ : Scripted_search.observed) -> false
        | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) -> true)
  in
  (!fired, raised, ios)

(* The publication raising releases the validating compile it would have shipped, and the harness
   its root. *)
let () =
  let (fired, raised, ios), balanced =
    counted "raising" (fun () -> raising_publication "raising")
  in
  leg_claim ios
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
  let (fired, raised, ios, usable), balanced =
    counted "raising (supplied context)" (fun () ->
        let reference = Scripted_search.untuned (fst chain) (snd chain) in
        let ctx = Context.cpu () in
        let fired, raised, ios = raising_publication ~ctx "raising (supplied context)" in
        let usable =
          match Scripted_search.untuned ~ctx (fst chain) (snd chain) with
          | values -> Array.equal Float.equal values reference
          | exception exn when not (Ir.Schedule_outcome.is_process_fatal exn) ->
              eprintf "raising (supplied context) (not part of the golden): reuse failed: %s\n%!"
                (Exn.to_string exn);
              false
        in
        Context.release ctx;
        (fired, raised, ios, usable))
  in
  leg_claim ios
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

(* --- The unwaived store checks, one per directory: of the real store attempts there -- two or more
   each -- not every one was refused. A refusal that persists in a directory fails here instead of
   only skipping the claims resting on it. --- *)

let () =
  Cache_plant.judge_stores child_stores ~dir:pin_dir
    "the pin directory: the children's stores were not all refused";
  Cache_plant.judge_stores child_stores ~dir:ordinary_dir
    "the ordinary directory: the controls' stores were not all refused";
  Cache_plant.not_every_store_refused ~expected:keyed
    "the legs' directory: the in-process legs' stores were not all refused"
    (List.filter !leg_ios ~f:(fun (io : SC.cache_io) -> String.equal io.dir legs_dir))
