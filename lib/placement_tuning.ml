open Base
module Tn = Ir.Tnode
open Ocannl_tensor

type placement_arm = Measured_winner | Force_arm_a | Force_arm_b

let placement_arm_of_string ~source s =
  match String.lowercase (String.strip s) with
  | "auto" | "measured" -> Measured_winner
  | "a" | "default" -> Force_arm_a
  | "b" | "materialize-all" | "materialize_all" -> Force_arm_b
  | other ->
      invalid_arg
        (source ^ " should be auto | a | b (aliases: measured, default, materialize-all); found: "
       ^ other)

let placement_arm_name = function
  | Measured_winner -> "the measured winner"
  | Force_arm_a -> "A (default placements)"
  | Force_arm_b -> "B (materialize-all)"

let embedded_nodes loss =
  let embedded = ref [] in
  Tensor.iter_embedded ~f:(fun tn -> embedded := tn :: !embedded) loss;
  !embedded

let placement_problem ?name ?timing_ctx ctx loss comp bindings =
  let embedded = Set.of_list (module Tn) (embedded_nodes loss) in
  let static_indices = Ir.Indexing.bound_symbols bindings in
  let lowered = Context.lowered_for_decisions ?name ctx comp bindings in
  let timing =
    Option.map timing_ctx ~f:(fun tctx ->
        let tlowered = Context.lowered_for_decisions ?name tctx comp bindings in
        ( Context.placements tctx,
          tlowered.Ir.Low_level.optimize_ctx,
          (* gh-ocannl-1421: how each lineage's lowered program accesses the node, which the tags
             above do not pin (an inherited computation changes the program, not a placement tag).
             Whether a search is [Lineage_refused] depends on the two lowerings, so a decision
             recorded beside such a search should apply only where they agree. Per node, so the
             canonicalizer numbers the nodes and the key is process-independent; accesses rather
             than code, since this key is taken before any compile has settled value bounds and the
             code drifts with them (review round 6). *)
          Autotune.lineage_accesses tlowered,
          Autotune.lineage_accesses lowered ))
  in
  Ir.Schedule_cache.canonicalize_source ~static_indices
    ~node_tag:(fun tn ->
      (if Set.mem embedded tn then ";e" else "")
      ^ Option.value_map timing ~default:"" ~f:(fun (plc, octx, t_access, c_access) ->
          ";t"
          ^ Ir.Schedule_cache.lineage_tag plc octx tn
          ^ ";ta=" ^ t_access tn ^ ";ca=" ^ c_access tn))
    ~lineage:(Context.placements ctx) lowered

(** A recorded placement decision as the three lists the context API takes — materialized, inlined,
    footprint-scoped — resolved against [problem]'s numbering ({!Ir.Schedule_cache.tn_of_ref} raises
    on a node the problem lacks). [embedded] is the loss's embedded set, what [Materialize_all]
    decides. *)
let placement_decision_lists ~embedded problem = function
  | Ir.Schedule_cache.Default -> ([], [], [])
  | Materialize_all -> (embedded, [], [])
  | Refined flips ->
      Ir.Low_level.partition_readings
        (List.map flips ~f:(fun { Ir.Schedule_cache.node; flip } ->
             (Ir.Schedule_cache.tn_of_ref problem node, flip)))

(** The placement-aware digest ({!Ir.Schedule_cache.canonicalize}) of the lowering the decision
    lists produce in the lineage the arms are searched in — [timing_ctx] when given, else [ctx] —
    recomputed analysis-only through {!Context.lowered_for_decisions}. The placement store's replay
    guard (gh-ocannl-786): it must equal the recorded [outcome_digest], which since gh-ocannl-1022
    is the shipped search's own {!Autotune.report.source_digest}. The search lineage, not [ctx],
    because that is where the base lowering every candidate and the shipped winner derive from is
    taken. *)
let decision_lowering_digest ?name ?timing_ctx ctx comp bindings (mat, inl, fp) =
  let module SC = Ir.Schedule_cache in
  SC.digest
    (SC.canonicalize
       ~static_indices:(Ir.Indexing.bound_symbols bindings)
       (Context.lowered_for_decisions ?name ~materialized:mat ~inline:inl ~footprint:fp
          (Option.value timing_ctx ~default:ctx)
          comp bindings))

let placement_outcome_digest ?name ?timing_ctx ctx loss comp bindings decision =
  decision_lowering_digest ?name ?timing_ctx ctx comp bindings
    (placement_decision_lists ~embedded:(embedded_nodes loss)
       (placement_problem ?name ?timing_ctx ctx loss comp bindings)
       decision)

(* gh-ocannl-2874: under a pin directory every compared arm and flip that completed and timed a
   crown is pinned with its times, budget-cut flag and refusal counts, so the placement store keeps
   any decision reached over measured evidence (whether or not the call budget stopped flips) while
   still refusing failed or unmeasured arms. Ordinary caches additionally require clean, uncut
   evidence ([placement_evidence_clean]). *)
let placement_evidence_measured (r : Autotune.report) =
  match r.Autotune.outcome with
  | Autotune.Lineage_refused _ -> true
  | _ -> Option.is_none (Autotune.terminal_failure r) && Float.is_finite r.Autotune.best_ms

let placement_evidence_clean (r : Autotune.report) =
  match r.Autotune.outcome with
  | Autotune.Lineage_refused _ -> true
  | _ ->
      placement_evidence_measured r && r.Autotune.timings_contended = 0 && not r.Autotune.budget_cut

(* gh-ocannl-1424: what the device holds at a placement boundary, as progress-line fields.
   [working_bytes] is the census's live working-pool bytes (process-wide, deterministic: counted at
   the shared allocator seam on every backend), so equal readings at two boundaries mean nothing of
   the work between them stayed in OCANNL's pools. [device_free] is the driver's own free bytes,
   [none] where the backend cannot read them: it also sees what no pool table does (other processes,
   contexts, loaded code, kernel local memory, instantiated graphs). Read only when the progress
   stream is on, so a run without it makes no extra driver call. *)
let placement_memory_fields ?(with_total = false) ctx =
  let working = (Ir.Alloc_census.snapshot ()).Ir.Alloc_census.live_working_bytes in
  let reading = try Context.get_free_and_total_memory ctx with _ -> None in
  let field f = Option.value_map reading ~default:"none" ~f:(fun r -> Int.to_string (f r)) in
  Printf.sprintf " working_bytes=%d device_free=%s%s" working (field fst)
    (if with_total then " device_total=" ^ field snd else "")

type shipped = {
  ship_arm : string;
  ship_replayed : bool;
  ship_routine : string;
  ship_report : Autotune.report option;
  ship_compiles : int;
  ship_substituted : bool;
}

(* The process-level failures no containment here absorbs. *)
let must_propagate = Ir.Schedule_outcome.must_propagate

(* gh-ocannl-1859: giving back a context no caller will receive. A failed release is reported -- as
   "[what] failed", to [log] when given, else on stderr -- and never replaces the failure the caller
   has to act on. *)
let release_quietly ?(log = fun line -> Stdio.eprintf "Train: %s\n%!" line) ~what ctx =
  try Context.release ctx
  with exn when not (must_propagate exn) -> log (what ^ " failed: " ^ Exn.to_string exn)

(* [f], and if it raises, the release of the context [held] then reads -- unless that is [caller]'s
   own unit, which the caller holds. *)
let release_on_raise ?log ~caller ~what held f =
  try f ()
  with exn ->
    let backtrace = Stdlib.Printexc.get_raw_backtrace () in
    if not (Context.same_release_unit (held ()) caller) then release_quietly ?log ~what (held ());
    Stdlib.Printexc.raise_with_backtrace exn backtrace

(* gh-ocannl-1859: what a search over placements decided along the way, in the caller's lineage and
   its timing lineage alike. [ship ()] may compile from any of [minted] (newest first), so they stay
   live until it is done. Then the ancestors of what it shipped go with it, and the rest are
   released here; newest first, since a child is newer than its parent. On a raise nothing shipped,
   so all of them go. *)
let settle_decided ~minted ship =
  let release_all contexts =
    List.iter contexts ~f:(release_quietly ~what:"releasing a placement decision's context")
  in
  match ship () with
  | exception exn ->
      let backtrace = Stdlib.Printexc.get_raw_backtrace () in
      release_all !minted;
      Stdlib.Printexc.raise_with_backtrace exn backtrace
  | (compiled, _) as shipped ->
      let ancestors, others =
        List.partition_tf !minted ~f:(fun ancestor ->
            Context.is_lifecycle_ancestor compiled ~ancestor)
      in
      release_all others;
      List.iter ancestors ~f:(fun ancestor -> Context.adopt_ancestor compiled ~ancestor);
      shipped

(* What a call that consults the placement-decision store holds of it: the decision problem, the key
   its entry lives under, and the cache regime both the key and the entry were resolved in. *)
type placement_store = {
  problem : Ir.Schedule_cache.canonical;
  key : string;
  regime : Ir.Schedule_cache.regime;
}

let tune_placements ?name ?beam_width ?rounds ?repeats ?cache_dir ?timing_ctx ?report ?flip_report
    ?inline_flips ?ship_arm ?placement_store ?call_budget ?log ?progress ?on_ship ctx loss comp
    bindings =
  (* [?log] and [?progress] scope the two streams over the whole call: the arm lines below and every
     nested {!Autotune.tune} read them through {!Autotune.log_enabled} and
     {!Autotune.progress_enabled}. One search at a time (gh-ocannl-1352): the whole call is one
     search, so another domain's [tune] cannot slip in between two arms, and a call made while
     another domain searches raises {!Autotune.Concurrent_search} before it does anything. *)
  Autotune.exclusive_search @@ fun () ->
  let settings_guard =
    Ir.Schedule_cache.capture_settings_guard ~operation:"Train.tune_placements" ()
  in
  Autotune.with_streams ?log ?progress @@ fun () ->
  (* Arm attribution on the same stderr trace as Autotune's [autotune: ] lines — winner-arm
     ambiguity misdirected the CUDA benchmark debugging on PR #140. *)
  let logf fmt =
    Stdlib.Printf.ksprintf
      (fun s -> if Autotune.log_enabled () then Stdio.eprintf "tune_placements: %s\n%!" s)
      fmt
  in
  (* The releases below report on that trace too. *)
  let release_quietly ~what c = release_quietly ~log:(logf "%s") ~what c in
  let release_on_raise ~what held f = release_on_raise ~log:(logf "%s") ~caller:ctx ~what held f in
  (* gh-ocannl-638. Resolved before the first search, and announced there rather than only at the
     decision it changes: a search is minutes to hours, and a measurement that set this on the wrong
     cell should learn it from the head of the log, not from the summary of a run it has finished
     paying for. Unconditional on stderr, not through [logf]: this overrides the optimizer's
     shipping path, which is not something a run should have to have enabled [autotune_log] to find
     out about. *)
  let ship_arm =
    match ship_arm with
    | Some a -> a
    | None ->
        placement_arm_of_string ~source:"ocannl_tune_ship_arm"
          (Utils.get_global_arg ~arg_name:"tune_ship_arm" ~default:"auto")
  in
  let forced = match ship_arm with Measured_winner -> false | Force_arm_a | Force_arm_b -> true in
  if forced then
    Stdio.eprintf
      "Train.tune_placements: tune_ship_arm selects arm %s, which will ship whatever the timings \
       say. This is a measurement-only setting; a normal run ships the measured winner.\n\
       %!"
      (placement_arm_name ship_arm);
  (* gh-ocannl-1440: one wall-clock budget for the whole call, on one clock started here -- before
     the placement-store replay, whose search spends it too. Each search the call starts gets a
     share: what is left, divided among the searches still planned ([~left], the current one
     included), so the time a cache hit or a short search does not use goes to the searches after
     it. The search is cut at its share by {!Autotune.tune}'s own budget rule. *)
  let call_budget =
    match call_budget with
    | Some b -> if Float.(b > 0.) then Some b else None
    | None -> Autotune.call_budget_setting ()
  in
  let call_clock = Autotune.progress_stopwatch () in
  let call_elapsed () = Autotune.Seam.get Autotune.call_budget_elapsed (call_clock ()) in
  let call_share ~left =
    Option.map call_budget ~f:(fun total ->
        {
          Autotune.cb_total_s = total;
          cb_share_s = (total -. call_elapsed ()) /. Float.of_int left;
        })
  in
  let call_budget_spent () =
    Option.exists call_budget ~f:(fun total -> Float.(call_elapsed () >= total))
  in
  (* Set once the call's budget has stopped the flip refinement: a decision reached with flips left
     unsearched is this call's, like one over a cut search, and is not recorded. *)
  let call_budget_stopped_flips = ref false in
  (* gh-ocannl-1440: the backend compiles this call performs outside its searches -- whose own each
     search's report counts ([Autotune.report.compiles]) -- i.e. compiling what ships, a shipping
     compile that failed or was substituted before it included. [shipped.ship_compiles]. *)
  let shipping_compiles = ref 0 in
  let counted f =
    let before = Context.backend_compiles () in
    Exn.protect ~f ~finally:(fun () ->
        shipping_compiles := !shipping_compiles + (Context.backend_compiles () - before))
  in
  let compile_deferred d = counted (fun () -> Autotune.compile_deferred d) in
  (* gh-ocannl-1424: the baseline the arm lines' memory fields compare against. *)
  if Autotune.progress_enabled () then
    Autotune.progressf "event=placements_start%s" (placement_memory_fields ~with_total:true ctx);
  let last = ref None in
  (* Every report this call observes, arms and flips alike: the evidence a recorded placement
     decision rests on (gh-ocannl-786). *)
  let observed = ref [] in
  (* The public [?report] contract is positional — arm A's report then arm B's, which consumers
     (e.g. the benchmark harness) attribute by arrival order — so flip-refinement searches report
     through the separate [?flip_report] instead ([~to_report] selects the callback).

     gh-ocannl-550: the arms are independent experiments, so one arm's terminal failure is no
     evidence about another arm's completed result — and must not destroy it. Per-candidate
     containment inside a search is {!Autotune.tune}'s job (gh-ocannl-533/536) and it holds: on the
     reproduction that motivated this (benchmarks/report-gh528-gpt2-cuda.md §3, five of five tf32
     gpt2_mini runs) the OOMing candidates were absorbed as ordinary [Backend_link] declines and the
     search ran to its end. What escaped is the aftermath: with the device exhausted, the arm's
     winner replay could not compile and neither could its untuned-default fallback, so
     [Autotune.tune] raised — and with no handler here, arm B's failure took arm A's already
     finished, already cached winner (106.389 ms, the best arm-A result of that whole leg) out of
     the process with it. Catching per arm is the whole fix: a failed search returns [Error] and
     ranks at [infinity], which is not the same as a completed search that timed nothing (which
     returns the untuned default compile and also ranks at [infinity] — hence [Result.t] rather than
     a sentinel time). *)
  (* The arms are contained; two classes of failure are not the arm's to absorb, and they are the
     same two {!Ir.Schedule_outcome.classify_raw} refuses to classify one level down — containing
     them here would re-absorb exactly what that policy exists to refuse.

     - Process-level ([Out_of_memory] on the host heap, [Sys.Break]): no evidence about this arm and
       nothing to fall back to. Swallowing an interrupt to go run the other arm would make Ctrl-C
       during a half-hour search do nothing.
     - Compiler invariant violations ([Assert_failure], [Stack_overflow]): a tuner bug, not a
       schedule that lost. Demoting one to "that arm lost" would let a process exit 0 with a shipped
       winner and the bug unmentioned outside the report. (A stale cache entry tripping an assert is
       already turned into a classified decline inside {!Autotune.tune} under [Cache_replay]
       provenance, so it never reaches here as an exception.)

     The device OOM this containment exists for stays contained: a typed device-memory refusal
     surfaces as the [Utils.User_error] its [Resource_exceeded] cause renders to (gh-ocannl-1326),
     and any other driver failure as an ordinary [Invalid_argument]. *)
  (* A [report] callback exception is the caller's failure, not the search's — {!Autotune.tune}
     propagates it deliberately on the completion path — so it is re-raised rather than reclassified
     as an arm failure (which would hide it, and could ship the other arm even though this search
     completed). It is marked by WRAPPING it at the raise site: a nullary exception ([Exit],
     [End_of_file]) is a singleton value, so physical identity cannot tell a callback's [Exit] from
     an arm failure's, and the tuner's fatal path deliberately swallows the callback's exception and
     raises the arm's — the very case a same-value collision would misread as "the callback failed".
     A wrapper the tuner never constructs cannot collide: whatever comes out unwrapped is the
     search's. The rendered message is carried alongside because the tuner prints the wrapper with
     the default exception printer when it swallows it, and that printer shows string fields
     only. *)
  let exception Report_callback_failed of string * exn * Stdlib.Printexc.raw_backtrace in
  (* gh-ocannl-1408: a search's result is its DEFERRED compile ({!Autotune.tune_deferred}): nothing
     an arm or a flip compiled stays resident while the next one searches, and only the placement
     that ships is compiled ([ship]). *)
  let contain f =
    match f () with
    | v -> Ok v
    | exception exn ->
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        if must_propagate exn then Stdlib.Printexc.raise_with_backtrace exn backtrace
        else Error (exn, backtrace)
  in
  (* One timing-identity read per call (gh-ocannl-2953), shared across the placement store and every
     arm, flip and replay search so a transient OS error in [Cc_backend.timing_identity] cannot make
     placement and arm searches disagree on whether the call is keyed. Lazy so a search-less call
     with no cache directory, or one failing before cache identity resolution, performs no read. *)
  let timing_identity = lazy (Autotune.read_timing_identity ctx) in
  let tune ?to_report ?(progress_note = "") ?abandon ~left arm ctx timing_ctx =
    let to_report = Option.value to_report ~default:report in
    let capture r =
      last := Some r;
      observed := r :: !observed;
      Option.iter to_report ~f:(fun f ->
          match f r with
          | () -> ()
          (* Wrapped so it can be told apart from the search's own failures — except when it is
             process-fatal, where that distinction is pointless and the wrapper would hide it from
             the tuner's own guard on the fatal path (which re-raises such exceptions rather than
             swallowing them). *)
          | exception exn when must_propagate exn -> raise exn
          | exception exn ->
              raise
                (Report_callback_failed
                   (Exn.to_string exn, exn, Stdlib.Printexc.get_raw_backtrace ())))
    in
    let call_budget = call_share ~left in
    logf "arm %s search:%s" arm
      (Option.value_map call_budget ~default:"" ~f:(fun cb ->
           Printf.sprintf " a %.4g s share of the call's %g s budget (%d search(es) planned)"
             cb.Autotune.cb_share_s cb.Autotune.cb_total_s left));
    (* gh-ocannl-1061: the arm-level cost record, on {!Autotune.progressf}'s stream. *)
    let stopwatch = Autotune.progress_stopwatch () in
    let memory_fields () =
      if Autotune.progress_enabled () then placement_memory_fields ctx else ""
    in
    Autotune.progressf "event=arm_start arm=%S%s%s" arm progress_note (memory_fields ());
    last := None;
    let result =
      match
        contain (fun () ->
            Autotune.tune_deferred ?name ?beam_width ?rounds ?repeats ?cache_dir ?timing_ctx
              ~timing_identity ?abandon ?call_budget ~report:capture ctx comp bindings)
      with
      (* Unwrapped, so the caller sees its own exception with its own backtrace: the wrapper is an
         internal marker, not part of this function's contract. *)
      | Error (Report_callback_failed (_, callback_exn, callback_backtrace), _) ->
          Stdlib.Printexc.raise_with_backtrace callback_exn callback_backtrace
      | result -> result
    in
    (* [?report] is positional and consumers name arms by arrival order, so a failing arm must still
       occupy its slot. It does: {!Autotune.tune} reports exactly once per call on every path that
       does any work, each pre-search failure carrying the phase it died at. *)
    let r = !last in
    let best_ms =
      match result with
      (* Not [r.best_ms]: a [Search_died] report's best is a measurement of the search context, and
         no routine was compiled from [ctx] for it. There is nothing to ship at that time. *)
      | Error _ -> Float.infinity
      | Ok _ -> Option.value_map r ~default:Float.infinity ~f:(fun r -> r.Autotune.best_ms)
    in
    (match result with
    | Error (Autotune.Search_abandoned ab, _) ->
        (* gh-ocannl-1110: the flip's best at the verdict's depth, not the [infinity] it ships
           at. *)
        Autotune.progressf
          "event=arm_done arm=%S%s result=abandoned best_ms=%s after=%d incumbent_ms=%s \
           elapsed_s=%.1f%s"
          arm progress_note
          (Autotune.progress_ms ab.Autotune.ab_best_ms)
          ab.Autotune.ab_timed
          (Autotune.progress_ms ab.Autotune.ab_incumbent_ms)
          (stopwatch ()) (memory_fields ())
    | _ ->
        Autotune.progressf "event=arm_done arm=%S%s result=%s best_ms=%s elapsed_s=%.1f%s" arm
          progress_note
          (match result with Ok _ -> "ok" | Error _ -> "failed")
          (Autotune.progress_ms best_ms) (stopwatch ()) (memory_fields ()));
    (match result with
    | Error (Autotune.Search_abandoned ab, _) ->
        let timing_source =
          match r with
          | Some { Autotune.outcome = Autotune.Abandonment_replay _; _ } -> "cached timings"
          | _ -> "timed candidates"
        in
        logf
          "arm %s ABANDONED after %d %s: its best %.4f ms trails the incumbent's %.4f ms at the \
           same depth by more than %.4gx"
          arm ab.Autotune.ab_timed timing_source ab.Autotune.ab_best_ms ab.Autotune.ab_incumbent_ms
          ab.Autotune.ab_ratio
    | Error (exn, _) ->
        logf "arm %s FAILED, it loses the comparison (%s): %s" arm
          (Option.value_map r ~default:"it reported nothing" ~f:(fun r ->
               if Float.is_inf r.Autotune.best_ms then "it had timed nothing"
               else
                 Printf.sprintf "its pre-failure best of %.4f ms is not shippable"
                   r.Autotune.best_ms))
          (Exn.to_string exn)
    | Ok _ ->
        logf "arm %s best: %.4f ms (%s)" arm best_ms
          (Option.value_map r ~default:"no report" ~f:(fun r ->
               Printf.sprintf "%s%s%s, best tensorized %s%s"
                 (match r.Autotune.outcome with
                 | Autotune.Searched | Autotune.Cache_replay -> r.Autotune.best_label
                 | Autotune.Searched_budget_fallback ->
                     "budget cut before timing the untuned default"
                 | Autotune.Searched_replay_fallback ->
                     (* Defensive: [tune_placements] searches through [tune_deferred], whose report
                        precedes [compile_deferred] and reports replay substitution via
                        [shipped_substitute] / [ship_substituted]. *)
                     "winner replay failed; shipped the untuned default"
                 | Autotune.Searched_untimed -> "nothing timed"
                 | ( Autotune.Search_disabled | Autotune.Lineage_refused _ | Autotune.Search_died _
                   | Autotune.Pre_search_failure _ | Autotune.Abandoned _
                   | Autotune.Abandonment_replay _ ) as outcome ->
                     Autotune.outcome_name outcome)
                 (* What the schedule asked for, and next to it what the emission delivered
                    (gh-ocannl-626): "[tensorized]" alone has read as a tensor-core claim over a
                    kernel whose every [Tile_mma] fell back to the lane-0 scalar loop. *)
                 (if r.Autotune.best_tensorized then
                    Printf.sprintf " [tensorized/%s]"
                      (Option.value_map r.Autotune.best_tensorization ~default:"no census"
                         ~f:Ir.C_syntax.tensorization_name)
                  else "")
                 (* The same pairing for a Grid placement (gh-ocannl-1702): the crown asked for a
                    Grid loop, and its routine's census says which outermost Grid loops the CPU pool
                    rendered and why each other one stayed serial. Only when it asked, as for
                    tensorization -- a Grid loop the default pipeline placed is not a claim the
                    label makes -- and only on a pool backend: on a GPU a Grid loop is a hardware
                    grid and the census is empty. *)
                 (match r.Autotune.best_grid with
                 | Some grid
                   when grid.Ir.C_syntax.pool
                        && Autotune.schedule_asks_grid r.Autotune.best_schedule ->
                     Printf.sprintf " [%s]" (Ir.C_syntax.grid_summary_string grid)
                 | _ -> "")
                 (if Float.is_inf r.Autotune.mma_best_ms then "none"
                  else Printf.sprintf "%.4f ms" r.Autotune.mma_best_ms)
                 (* Ranked candidates that asked for a Grid loop and were timed with one serial: the
                    crown may be pool-rendered while its rivals were not. *)
                 (match List.length r.Autotune.grid_serial_timed with
                 | 0 -> ""
                 | n -> Printf.sprintf ", %d ranked Grid-asking candidate(s) rendered serially" n))));
    (result, best_ms, r)
  in
  (* gh-ocannl-550 asked what becomes of every arm and flip result that does not ship: dropping the
     OCaml value frees nothing (the backend's pool table roots the slabs, see {!Context.release}).
     Since gh-ocannl-1408 there is nothing to drop: a result is a deferred compile, holding no device
     resources, and only the one that ships is compiled. So arm A's routine is not resident while
     arm B searches -- on a step over half the device, that residency refused arm B's base compile
     and made every placement A/B single-arm -- and no routine is compiled for a losing arm or
     flip. *)
  (* The arms are independent experiments but they are not independent lineages: the B arm searches
     in a {!Context.decide_materialized} sibling, which shares the execution ledger. A failure whose
     damage the backend could not bound ([Writes_may_have_occurred], or an unattributed launch/sync
     failure) poisons that ledger, and every timing run in the sibling then refuses to execute — so
     the next arm cannot produce a result, only burn a search proving it. Propagate the failure that
     poisoned it instead, which is also the honest error: the second arm's failures would all be
     consequences of the first (gh-ocannl-550). Giving each arm its own root lineage is the other
     way out, at the cost of re-initializing the caller's parameters per arm. *)
  let search_lineage = Option.value timing_ctx ~default:ctx in
  let lineage_poisoned () = Option.is_some (Context.poisoned_failure search_lineage) in
  let propagate_if_poisoned who = function
    | Error (exn, backtrace) when lineage_poisoned () ->
        logf "arm %s poisoned the shared %s lineage, so no sibling arm can run: propagating" who
          (if Option.is_some timing_ctx then "timing" else "caller's");
        Stdlib.Printexc.raise_with_backtrace exn backtrace
    | _ -> ()
  in
  let embedded = embedded_nodes loss in
  (* [decide_materialized] skips the nodes constrained away from materialization (constants,
     declared-virtual), mirroring [every_non_literal_materialized]'s guards at the decision
     level. *)
  let minted = ref [] in
  let decided from c =
    if not (Context.same_release_unit c from) then minted := c :: !minted;
    c
  in
  let materialize c = decided c (Context.decide_materialized c embedded) in
  (* gh-ocannl-786: the placement-decision store. The schedule cache persists each arm's and each
     flip's crowned schedule with its timings, so on a warm cache the arms and the chain replay
     their measurements -- but the DECISION (which arm shipped, which flips the chain accepted) was
     re-derived every process: candidate enumeration, per-arm and per-flip specialization, a [tune]
     per candidate. It is recorded here instead, keyed by the decision problem's structural identity
     ({!Ir.Schedule_cache.canonicalize_source}: the raw program plus what the lineage already
     decided -- the decision itself is what the entry holds, so it is outside the key), in the same
     directory under the same regime as the schedule entries it complements.

     Opened by the same rule as the schedule cache ({!Autotune.resolve_cache_dir}), and never under
     a forced arm: forcing ships a chosen artifact whatever the evidence says, which is neither a
     decision to replay nor one to record. Nor under [placement_store = false] (gh-ocannl-1020),
     which asks for the arms' comparison itself, schedule cache warm or not. Every failure of the
     store -- an unreadable entry, a lowering that declined, a device whose limits cannot be read --
     degrades to the cold path, which reports it in position; only the two process-level classes
     propagate from here. *)
  let module SC = Ir.Schedule_cache in
  let cache_dir = Autotune.resolve_cache_dir ?cache_dir ~search:(Autotune.search_setting ()) () in
  let pinning = not (String.is_empty (Autotune.pin_dir_setting ())) in
  let placement_store =
    match placement_store with
    | Some b -> b
    | None -> Utils.get_global_flag ~default:true ~arg_name:"tune_placement_store"
  in
  if (not placement_store) && not forced then
    logf "placement store bypassed (tune_placement_store=false): the arms are compared afresh";
  let store =
    if forced || (not placement_store) || String.is_empty cache_dir then None
    else (
      (* gh-ocannl-1061: the store's problem is a lowering, and a replay check another -- steps that
         can block, so a line names them first, as {!Autotune.tune} does its own. *)
      Autotune.progressf "event=stage stage=placement_store";
      match
        let problem = placement_problem ?name ?timing_ctx ctx loss comp bindings in
        if SC.complete problem then
          let limits = Context.hardware_limits ctx in
          let capabilities = Context.codegen_capabilities ctx in
          let backend = Context.backend_name ctx in
          let facts = Context.backend_facts ctx in
          let regime = SC.resolve_regime ~facts ~limits ~capabilities ~backend () in
          Option.map
            (SC.placement_key ~timing_identity:(Lazy.force timing_identity) ~regime problem)
            ~f:(fun key -> { problem; key; regime })
        else None
      with
      | store -> store
      | exception exn when not (must_propagate exn) ->
          logf "placement store not consulted: %s" (Exn.to_string exn);
          None)
  in
  (* A decision as the three lists the context API takes ({!placement_decision_lists}); the context
     it yields; and, at replay, the lowering it produces in the search lineage, whose
     placement-aware digest is the entry's guard ({!decision_lowering_digest}). *)
  let decisions_of problem = placement_decision_lists ~embedded problem in
  let apply decisions c = decided c (Context.decide_readings c decisions) in
  let outcome_digest decisions =
    decision_lowering_digest ?name ?timing_ctx ctx comp bindings decisions
  in
  (* The refined vector's flips by structural position, [None] when a flipped node has none (every
     flip candidate is a node the raw code sets or reads, so this is defensive). *)
  let refined_decision accepted =
    match store with
    | None -> Some (SC.Refined [])
    | Some { problem; _ } ->
        let registry = SC.base_registry problem in
        Option.map
          (List.map accepted ~f:(fun (tn, flip) ->
               Option.map (SC.resolve_tn registry tn) ~f:(fun node -> { SC.node; flip }))
          |> Option.all)
          ~f:(fun flips -> SC.Refined flips)
  in
  (* Recorded only when the evidence is the kind the schedule cache itself keeps (gh-ocannl-855's
     rule, one level up): every search this call observed completed with no contention-refused
     window and MEASURED something -- a competitor that timed nothing (a search that lost every
     candidate, or [autotune_search=false] over a schedule cache holding only the other arm) was
     never compared, and recording the winner over it would let a later search-enabled process skip
     the unmeasured competitor for good. A decision reached because an arm failed, or over refused
     windows, is likewise this process's to make and not the next one's to inherit. So is one whose
     crown came from a search its wall-clock budget cut (gh-ocannl-1409): the schedule cache lets
     only a budgeted call replay such a crown, and a decision recorded from it would reach every
     later call, budgeted or not.

     gh-ocannl-1022: the entry's [outcome_digest] is the SHIPPED search's own
     {!Autotune.report.source_digest} -- the digest of the base lowering it tuned, and the key its
     schedule entry lives under -- not a re-lowering of the decision after the fact. The replay
     guard still recomputes it ({!decision_lowering_digest}); that the two agree is lowering
     determinism, which [test/operations/placement_store.ml] asserts directly. A shipped search that
     reached no base lowering has no digest to record, and records nothing. *)
  (* Set when [replay] rejects an existing placement entry whose decision no longer reproduces the
     program ([decisions_of] / [outcome_digest]): under a pin directory, [persist]'s keep-first
     predicate permits replacing that specific stale entry while keeping any different valid
     publication committed meanwhile, without running lowering under the cache write lock
     (gh-ocannl-2874). *)
  let rejected_stale = ref None in
  let persist ~decision ~(shipped : Autotune.report option) ~shipped_ms ~a_ms ~b_ms =
    match store with
    | None -> ()
    | Some { problem; key; regime } ->
        let unclean =
          if pinning then not (List.for_all !observed ~f:placement_evidence_measured)
          else
            !call_budget_stopped_flips || not (List.for_all !observed ~f:placement_evidence_clean)
        in
        let outcome_digest =
          Option.value_map shipped ~default:"" ~f:(fun r -> r.Autotune.source_digest)
        in
        if unclean || not (Float.is_finite shipped_ms) then
          logf "placement store: decision %s not recorded (%s)" (SC.shipped_label decision)
            (if pinning then "a compared search failed or timed nothing"
             else
               "a compared search failed, timed nothing, had contention-refused windows, or was \
                cut by its budget, or the call's budget stopped the flip refinement")
        else if String.is_empty outcome_digest then
          logf "placement store: decision %s not recorded (its search reported no source digest)"
            (SC.shipped_label decision)
        else
          let entry =
            {
              SC.version = SC.placement_entry_version;
              backend = SC.regime_backend regime;
              numerics = SC.regime_numerics regime;
              codegen = SC.regime_codegen regime;
              objective = SC.regime_objective regime;
              problem_digest = SC.digest problem;
              decision;
              outcome_digest;
              shipped_ms;
              arm_a_ms = a_ms;
              arm_b_ms = b_ms;
              call_budget_stopped_flips = !call_budget_stopped_flips;
            }
          in
          if pinning then
            let problem_digest = SC.digest problem in
            let stale_sexp = Option.map !rejected_stale ~f:SC.sexp_of_placement_entry in
            let keep (existing : SC.placement_entry) =
              SC.placement_matches_regime regime ~problem_digest existing
              && not
                   (Option.exists stale_sexp ~f:(fun stale ->
                        Sexp.equal (SC.sexp_of_placement_entry existing) stale))
            in
            match SC.publish_placements ~dir:cache_dir ~key:(Some key) ~keep entry with
            | SC.Published ->
                logf "placement store: pinned decision %s (%.4f ms%s)" (SC.shipped_label decision)
                  shipped_ms
                  (if !call_budget_stopped_flips then ", flips stopped by call budget" else "")
            | SC.Kept_existing existing ->
                if not (SC.equal_placement_decision existing.SC.decision decision) then
                  Stdio.eprintf
                    "Train.tune_placements: another process pinned placement decision %s in %s \
                     while this one shipped %s; keeping %s for later calls (gh-ocannl-2874)\n\
                     %!"
                    (SC.shipped_label existing.SC.decision)
                    cache_dir (SC.shipped_label decision)
                    (SC.shipped_label existing.SC.decision)
                else
                  logf "placement store: another process already pinned decision %s; keeping it"
                    (SC.shipped_label existing.SC.decision)
            | SC.Not_published None -> ()
            | SC.Not_published (Some why) ->
                Stdio.eprintf
                  "Train.tune_placements: the placement decision %s could not be pinned in %s (%s) \
                   (gh-ocannl-2874)\n\
                   %!"
                  (SC.shipped_label decision) cache_dir why
          else (
            SC.store_placements ~dir:cache_dir ~key:(Some key) entry;
            logf "placement store: recorded decision %s (%.4f ms)" (SC.shipped_label decision)
              shipped_ms)
  in
  let replay =
    match store with
    | None -> None
    | Some { problem; key; regime } -> (
        match SC.lookup_placements ~dir:cache_dir ~key:(Some key) with
        | None ->
            logf "placement store: no decision recorded for this problem";
            None
        | Some e when not (SC.placement_matches_regime regime ~problem_digest:(SC.digest problem) e)
          ->
            (* Belt-and-braces like the schedule cache's: the key carries every one of these, so
               only a hand-moved file fails here -- and every one is checked, since a decision
               crowned under isolated timing accepted under a queued filename would skip exactly the
               comparison the objective component keeps apart (gh-ocannl-755). *)
            logf "placement store: the entry's self-description does not match its key; ignored";
            None
        | Some e when e.SC.call_budget_stopped_flips && not pinning ->
            logf
              "placement store: the recorded decision %s was reached after a call budget stopped \
               flips and this call is not pinned; re-tuning (gh-ocannl-2874)"
              (SC.shipped_label e.SC.decision);
            None
        | Some e -> (
            match decisions_of problem e.SC.decision with
            | exception exn when not (must_propagate exn) ->
                rejected_stale := Some e;
                logf "placement store: the recorded decision cannot be applied (%s); re-tuning"
                  (Exn.to_string exn);
                None
            | decisions -> (
                match outcome_digest decisions with
                | outcome when String.equal outcome e.SC.outcome_digest -> Some (e, decisions)
                | _ ->
                    rejected_stale := Some e;
                    logf
                      "placement store: the recorded decision %s no longer reproduces the program \
                       it was measured on; re-tuning"
                      (SC.shipped_label e.SC.decision);
                    None
                | exception exn when not (must_propagate exn) ->
                    (* Failed to validate, not proved stale: leave [rejected_stale] unset so a
                       transient failure does not overwrite a valid pin (gh-ocannl-2874). *)
                    logf
                      "placement store: the recorded decision could not be validated (%s); \
                       re-tuning"
                      (Exn.to_string exn);
                    None)))
  in
  (* gh-ocannl-638: the one place that knows what shipped, on the one path that ships. The caller
     has no handle on [compiled] until this returns, so whatever raises here releases it first:
     dropping the OCaml value frees nothing (the backend's pool table roots the slabs), and a
     repeatedly-tuning process with a flaky callback would accumulate one routine footprint per
     call. *)
  let deliver ?(replayed = false) ?(substituted = false) ~what ~report ~commit compiled =
    let or_release ~what f = release_on_raise ~what (fun () -> fst compiled) f in
    (* gh-ocannl-2919: universal publication gate right before [on_ship] and [commit ()] — every
       cold decision, replayed decision, forced arm and fallback converges here. [on_ship] sits
       after this gate so a post-compilation mutation inside [on_ship] does not abort the
       already-shipped routine and [commit ()] records the frozen initial [regime]. *)
    or_release ~what:"release after a settings-changed refusal" (fun () ->
        SC.check_settings_guard settings_guard);
    (* A raising callback is the caller's failure and propagates, like [report]'s. *)
    or_release ~what:"release after a failing on_ship callback" (fun () ->
        Option.iter on_ship ~f:(fun f ->
            f
              {
                ship_arm = what;
                ship_replayed = replayed;
                ship_routine = (snd compiled).Context.name;
                ship_report = report;
                ship_compiles = !shipping_compiles;
                ship_substituted = substituted;
              }));
    (* gh-ocannl-786: recorded once the artifact has actually shipped -- after the callback, whose
       failure means nothing shipped. *)
    or_release ~what:"release after a failing placement recording" commit;
    compiled
  in
  (* The unwrap is the type-level statement of an invariant established on every path that reaches
     it: on the cold path both arms [Error] propagated, [a_wins] never picks a failed arm, and the
     flip chain only ever replaces its incumbent with a strictly faster {e completed} search
     ([infinity] ranks a failed one); on the replay path the one search's failure propagates like a
     forced arm's.

     gh-ocannl-1408: shipping is where the one compile from [ctx] happens. A compile that fails is
     that placement failing after all, which the arms' containment (gh-ocannl-550) answers by
     shipping the next completed result: [fallbacks], in order, each shipped under its own name and
     never recorded -- the evidence the recording would rest on includes a placement that did not
     compile. A forced arm passes none, so its failure propagates. *)
  let rec ship ?(fallbacks = []) ?(last_resort = false) ?replayed ~what ~report ~commit = function
    | Ok deferred -> (
        (* A later arm can poison the lineage after this one succeeded. With a [timing_ctx] that is
           the scratch lineage and the winner — compiled from [ctx] — is unaffected. WITHOUT one the
           arms search in the caller's own lineage, so the winner's first [Context.run] is
           guaranteed to raise: handing it back would report success for a routine that cannot
           execute, and blame it on whichever routine poisoned the ledger. The poisoning failure is
           the honest answer, at the point where it is known -- and before the compile, which would
           only be wasted. *)
        match if Option.is_none timing_ctx then Context.poisoned_failure ctx else None with
        | Some poisoned ->
            logf "the winner cannot ship: a later arm poisoned the caller's lineage";
            raise poisoned
        | None -> (
            match compile_deferred deferred with
            | exception exn
              when (not (must_propagate exn)) && List.is_empty fallbacks && last_resort ->
                (* Every completed result failed to compile after an earlier one shipped a
                   substitute and was released for them. Rather than failing a call that had a
                   usable routine, the caller's own untuned compile ships: from [ctx], the default
                   placements, so it ships as arm A whichever placement the substitute was. *)
                logf
                  "%s's compile failed (%s): shipping the untuned default of the default \
                   placements (arm A) after all, unrecorded"
                  what (Exn.to_string exn);
                deliver ~substituted:true ~what:"A" ~report:None
                  ~commit:(fun () ->
                    logf "placement store: nothing recorded, no measured placement compiled")
                  (counted (fun () -> Autotune.untuned_compile ?name ctx comp bindings))
            | exception exn when (not (must_propagate exn)) && not (List.is_empty fallbacks) ->
                let fallback_what, fallback, fallback_report = List.hd_exn fallbacks in
                logf "%s's compile failed (%s): shipping %s instead, unrecorded" what
                  (Exn.to_string exn) fallback_what;
                ship ~fallbacks:(List.tl_exn fallbacks) ~last_resort ~what:fallback_what
                  ~report:fallback_report
                  ~commit:(fun () ->
                    logf "placement store: nothing recorded, the measured winner did not compile")
                  fallback
            | compiled when Autotune.shipped_substitute deferred && not (List.is_empty fallbacks) ->
                (* The compile shipped the untuned default in place of the schedule the search
                   reported, so this placement won the ranking on a time nothing it ships was
                   measured at: the next completed result ships instead, as for a failed compile. *)
                release_quietly ~what:"release of a substituted compile" (fst compiled);
                let fallback_what, fallback, fallback_report = List.hd_exn fallbacks in
                logf
                  "%s's compile shipped the untuned default in place of its measured schedule: \
                   shipping %s instead, unrecorded"
                  what fallback_what;
                ship ~fallbacks:(List.tl_exn fallbacks) ~last_resort:true ~what:fallback_what
                  ~report:fallback_report
                  ~commit:(fun () ->
                    logf "placement store: nothing recorded, the measured winner did not compile")
                  fallback
            | compiled ->
                (* Nothing to fall back to: it ships, but its decision is not recorded -- the
                   recorded time would be a schedule's that this routine is not. *)
                let commit =
                  if Autotune.shipped_substitute deferred then fun () ->
                    logf
                      "placement store: nothing recorded, %s shipped the untuned default in place \
                       of its measured schedule"
                      what
                  else commit
                in
                deliver ?replayed
                  ~substituted:(Autotune.shipped_substitute deferred)
                  ~what ~report ~commit compiled))
    | Error (exn, backtrace) -> Stdlib.Printexc.raise_with_backtrace exn backtrace
  in
  (* The completed results among [candidates], as [ship]'s fallbacks. *)
  let completed candidates = List.filter candidates ~f:(fun (_, r, _) -> Result.is_ok r) in
  let cold () =
    (* Resolved before the arms (gh-ocannl-1440): the call budget's split plans the flip slots the
       arms share it with. *)
    let inline_flips =
      match inline_flips with
      | Some n -> n
      | None -> Utils.registered_int ~arg_name:"tune_inline_flips"
    in
    let planned_flips = if forced then 0 else max 0 inline_flips in
    let a, a_ms, a_report =
      tune ~left:(2 + planned_flips) "A (default placements)" ctx timing_ctx
    in
    propagate_if_poisoned "A" a;
    SC.check_settings_guard settings_guard;
    let b, b_ms, b_report =
      tune ~left:(1 + planned_flips) "B (materialize-all)" (materialize ctx)
        (Option.map timing_ctx ~f:materialize)
    in
    (* Both arms gone: there is no winner to ship, and the first failure is the one that has not
       been cascaded from — a device the other arm's failure exhausted or a lineage it poisoned
       would otherwise be reported as the cause. *)
    (match (a, b) with
    | Error (a_exn, a_backtrace), Error (b_exn, b_backtrace) ->
        (* gh-ocannl-638: which failure to propagate is the selector's question too. With an arm
           forced, the caller asked for THAT artifact and its failure is the answer — handing back
           the other arm's exception would report a search the caller did not select, and contradict
           the documented promise that a forced arm's failure propagates rather than being replaced.
           With no arm forced the first failure still wins, for the original reason: it is the one
           that has not been cascaded from (a device the other arm exhausted, or a lineage it
           poisoned, would otherwise be reported as the cause). *)
        let exn, backtrace =
          match ship_arm with
          | Measured_winner | Force_arm_a -> (a_exn, a_backtrace)
          | Force_arm_b -> (b_exn, b_backtrace)
        in
        logf "both arms failed, nothing to ship (A: %s; B: %s); propagating %s"
          (Exn.to_string a_exn) (Exn.to_string b_exn)
          (match ship_arm with
          | Measured_winner -> "arm A's, the failure that has not been cascaded from"
          | Force_arm_a -> "arm A's, the forced arm"
          | Force_arm_b -> "arm B's, the forced arm");
        Stdlib.Printexc.raise_with_backtrace exn backtrace
    | _ -> ());
    let measured_a_wins =
      match (a, b) with
      (* A failed arm never wins, whatever the other arm's time is — including [infinity], which a
         completed search that timed nothing legitimately reports. *)
      | Ok _, Error _ -> true
      | Error _, Ok _ -> false
      | Ok _, Ok _ | Error _, Error _ -> Float.( <= ) a_ms b_ms
    in
    (* gh-ocannl-638: the measured comparison is still computed and still logged under a forced arm
       — it is the number the measurement reports — but it no longer decides. *)
    let a_wins =
      match ship_arm with
      | Measured_winner -> measured_a_wins
      | Force_arm_a -> true
      | Force_arm_b -> false
    in
    let arm_ms r ms = match r with Error _ -> "FAILED" | Ok _ -> Printf.sprintf "%.4f ms" ms in
    logf "winner: arm %s (A %s vs B %s)"
      (if measured_a_wins then "A" else "B")
      (arm_ms a a_ms) (arm_ms b b_ms);
    if forced then (
      Stdio.eprintf
        "Train.tune_placements: shipping arm %s by tune_ship_arm; the measured winner is arm %s (A \
         %s vs B %s)%s.\n\
         %!"
        (if a_wins then "A" else "B")
        (if measured_a_wins then "A" else "B")
        (arm_ms a a_ms) (arm_ms b b_ms)
        (if Bool.equal a_wins measured_a_wins then ", so the override changed nothing"
         else ", so the override changed what ships");
      (* A forced arm has no fallback: shipping the other one would return an artifact the caller
         did not ask for, under a setting whose whole purpose is that the returned routine IS the
         profiled one. Said here because the propagation below is otherwise indistinguishable from
         an ordinary both-arms-failed run. *)
      match if a_wins then a else b with
      | Ok _ -> ()
      | Error (exn, _) ->
          Stdio.eprintf
            "Train.tune_placements: the arm tune_ship_arm selected failed, so its failure \
             propagates rather than the other arm shipping in its place: %s\n\
             %!"
            (Exn.to_string exn));
    (* gh-ocannl-546: a tensorized winner of the arm that is then discarded reaches no artifact and
       no end-to-end number, so the placement A/B is where it has to be said. Stated as the margin
       it lost by, not as a bare flag: on a small routine the arms can be separated by less than the
       candidate-level timing spread. *)
    let shipped, dropped = if a_wins then (a_report, b_report) else (b_report, a_report) in
    Option.iter dropped ~f:(fun d ->
        if d.Autotune.best_tensorized then
          logf
            "NOTE arm %s crowned a tensorized candidate (%s at %.4f ms%s) and did NOT ship: arm %s \
             %s at %.4f ms%s"
            (if a_wins then "B" else "A")
            d.Autotune.best_label d.Autotune.best_ms
            (* A failed arm's crown is mid-search: it lost the A/B by failing, not by its time. *)
            (if Option.is_some (Autotune.terminal_failure d) then ", before that arm failed" else "")
            (if a_wins then "A" else "B")
            (* Under a forced arm the shipped one need not have won anything (gh-ocannl-638). *)
            (if forced then "ships by tune_ship_arm" else "wins the placement A/B")
            (if a_wins then a_ms else b_ms)
            (Option.value_map shipped ~default:"" ~f:(fun s ->
                 if s.Autotune.best_tensorized then " (which is tensorized too)"
                 else if Float.is_inf s.Autotune.mma_best_ms then
                   " (no tensorized candidate was timed in the shipping arm)"
                 else
                   Printf.sprintf " (its own best tensorized candidate: %.4f ms)"
                     s.Autotune.mma_best_ms)));
    let winner, winner_ms, winner_report =
      if a_wins then (a, a_ms, a_report) else (b, b_ms, b_report)
    in
    (* gh-ocannl-638: the chain walks from arm A toward arm B one node at a time, so a refined
       result is neither arm — which is exactly what a forced arm asks not to ship. Skipped rather
       than rejected: the combination arises from configuration (a config file's flip budget plus a
       commandline arm), so it is a request to resolve, not a caller error to fail. *)
    let inline_flips =
      if forced && inline_flips > 0 then (
        Stdio.eprintf
          "Train.tune_placements: tune_ship_arm forces an arm, so the %d-flip inline refinement is \
           skipped -- a refined placement vector is neither arm.\n\
           %!"
          inline_flips;
        0)
      else inline_flips
    in
    let winner_arm = if a_wins then "A" else "B" in
    let winner_decision = if a_wins then SC.Default else SC.Materialize_all in
    let commit_winner () =
      persist ~decision:winner_decision ~shipped:winner_report ~shipped_ms:winner_ms ~a_ms ~b_ms
    in
    (* gh-ocannl-1408: the other arm, should the winner fail to compile -- never under a forced arm,
       whose failure propagates. *)
    let winner_fallbacks =
      if forced then []
      else completed [ (if a_wins then ("B", b, b_report) else ("A", a, a_report)) ]
    in
    let ship_winner () =
      ship ~fallbacks:winner_fallbacks ~what:winner_arm ~report:winner_report ~commit:commit_winner
        winner
    in
    if inline_flips <= 0 then ship_winner ()
    else if call_budget_spent () then (
      (* gh-ocannl-1440 review round 1: no flip can start, so the decision surface -- a lowering and
         its analyses, which can block for long on a large step -- is not read either. *)
      call_budget_stopped_flips := true;
      logf "flip refinement skipped: the call budget of %g s is spent after the arms"
        (Option.value call_budget ~default:0.);
      Autotune.progressf "event=call_budget_spent budget_s=%g elapsed_s=%.1f measured=0"
        (Option.value call_budget ~default:0.)
        (call_clock ());
      ship_winner ())
    else
      let (* gh-555: greedy per-node refinement over the inlining decision vector. The vector lives
             on the default-policy arm (arm B's placements are caller-seeded wholesale, so its
             compile reports no policy decisions to flip), so the chain refines from arm A's context
             — a Materialize chain walks from A toward B one node at a time — and the refined result
             ships only if it beats the A/B winner. The decision surface is read analyze-only
             (gh-560; the arms' compiles already populated the analysis cache, so this costs
             specialization replays).

             gh-514, the placement-space search over this chain: the surface arrives ranked
             enablement-first ({!Autotune.placement_surface} — the gh-558 ordering lesson: a flip's
             value includes which sketch families become expressible under it, so family-unlocking
             Materialize flips outrank cost), and under config [autotune_bound_pruning] a
             [`Materialize] flip whose partial-vector roofline floor
             ({!Ir.Cost_model.completion_floor}, monotone in the chain's accumulated commitments)
             already meets the chain's best measured time is fathomed without spending budget — the
             admissible direction, exactly phase 4b's rule one level up. The budget counts {e
             measured} flips, so a fathomed candidate lets the next one in. *)
        module
        LL =
        Ir.Low_level
      in
      let
          (* gh-514 follow-up gh-ocannl-579: the enablement prior prices which sketch families a
             flip makes EXPRESSIBLE, and nothing about whether they pay. The arms just searched
             settle that, for free: arm B is the all-materialized specialization the prior derives
             its enablement set from, so its report's best tensorized time against its best time
             says what the promoted flips' family is worth on this device, on this computation, in
             this session. Under [tune_flip_ordering=profitable] (the default) a family measured to
             lose here voids the prior and the surface ranks by cost — on gh-514's metal/f16 cell
             the promotion displaced the winning cheap inline flip out of a budget-5 chain. Both
             arms' reports are handed over, including a failing arm's: its timings are measurements
             of the family even though its [best_ms] is not shippable. The surface derives the
             verdict, and only when the ordering in force consults one. *)
          evidence =
        List.filter_opt [ a_report; b_report ]
      in
      let surface =
        SC.check_settings_guard settings_guard;
        (* Outside the tuner's failure containment; a lowering failure (the A/B searches above can
           still have crowned a winner) must skip the refinement, not fail the tune. *)
        Autotune.progressf "event=stage stage=flip_surface";
        match Autotune.placement_surface ?name ~evidence ctx comp bindings with
        | s -> Some s
        (* This containment is for a lowering that declined, and for nothing else. The process-level
           classes and any malformed registered setting (including [tune_flip_profit_margin],
           gh-ocannl-2920) propagate via [must_propagate]. *)
        | exception exn when must_propagate exn ->
            Stdlib.Printexc.raise_with_backtrace exn (Stdlib.Printexc.get_raw_backtrace ())
        | exception exn ->
            logf "flip refinement skipped: the decision-surface lowering failed: %s"
              (Exn.to_string exn);
            None
      in
      match surface with
      | None -> ship_winner ()
      | Some surface ->
          let bound_pruning = Utils.registered_flag ~arg_name:"autotune_bound_pruning" in
          (* gh-ocannl-1110: a flip is abandoned once its best after its first [beam_width] timed
             candidates trails the incumbent's best at the same depth by more than this ratio
             ({!Autotune.flip_abandon_ratio}). Read once, here, so a malformed margin fails the
             chain before any flip rather than midway. It propagates, like the surface's own reading
             of it above. *)
          let abandon_ratio = Autotune.flip_abandon_ratio () in
          (* Against the incumbent's own timed record, which a report without one (an entry cached
             before the field) leaves empty: no comparison, so the flip runs its full search. *)
          let abandon_against (incumbent : Autotune.report option) =
            Option.map incumbent ~f:(fun r ->
                { Autotune.incumbent_steps = r.Autotune.best_steps; trailing_ratio = abandon_ratio })
          in
          let candidates = surface.Autotune.ps_candidates in
          logf "flip refinement: %d candidate(s), %d enablement-promoted, ranked by %s, budget %d%s"
            (List.length candidates)
            (Set.length surface.Autotune.ps_enablement)
            (let name =
               match surface.Autotune.ps_ordering with
               | `Cost -> "cost"
               | `Enablement -> "enablement"
             in
             match surface.Autotune.ps_profit with
             | Some profit -> name ^ " (" ^ Autotune.family_profit_summary profit ^ ")"
             | None -> name ^ " (configured unconditionally, so no profitability evidence was read)")
            inline_flips
            (if bound_pruning then ", bound pruning on" else "");
          Autotune.progressf "event=flips_start candidates=%d budget=%d" (List.length candidates)
            inline_flips;
          (* The incumbent: its result, time, contexts, and the report of the search that produced
             it -- what a refined decision's recording reads its outcome digest from
             (gh-ocannl-1022). *)
          let chain = ref (a, a_ms, ctx, timing_ctx, a_report) in
          (* The accepted flips in chain order, the placement vector a refined result ships under
             and what the placement store records for it (gh-ocannl-786). *)
          let accepted = ref [] in
          (* The chain's accumulated placement commitments, for the floor: an accepted
             [`Materialize] flip and a rejected [`Inline] flip both leave the node certainly
             materialized in every completion the chain can still reach; the other two outcomes
             leave it open (inline commitments never tighten the floor). *)
          let certain_mat = ref [] in
          (* A candidate's alternatives are its node's mutually exclusive readings (gh-ocannl-616),
             so they are measured as ONE group, each from the chain's own context against the same
             incumbent, and the best of them is committed when it beats the incumbent — applied one
             after another, the second would be measured on top of the first's acceptance. Only a
             node whose DEFAULT reading is [`Materialize] (the candidate's own field,
             gh-ocannl-1017) is left certainly materialized by a group whose every alternative
             lost. *)
          let measured = ref 0 and pruned = ref 0 and abandoned = ref 0 and twinned = ref 0 in
          (* gh-ocannl-1274: the structural-twin rule. The identity of every alternative measured
             and lost in this chain -- abandoned, or searched and not accepted -- with the label of
             the first flip that lost under it. An alternative whose identity is already here is a
             canonically identical local reading ({!Autotune.placement_surface}'s
             [ps_twin_identity]) of a flip that lost, so it is skipped as [twin-of] that flip
             without a budget slot: on rog's approximate CUDA gpt2_mini cell the per-layer q/k/v
             flips took the first 11 slots of the chain and each set's members lost by the same
             figure, so a budget of 2 never reached past layer 1's k and v. Deterministic in what
             the chain measured, so a warm chain, whose anchors replay their abandonments or their
             crowns, skips the same twins. *)
          let lost = Hashtbl.create (module String) in
          let chain_reading n = List.Assoc.find !accepted n ~equal:Tn.equal in
          (* The flips are measured in the timing lineage, so a twin must agree on what THAT lineage
             brings to each neighbour too -- the tag {!placement_problem} gives it -- and on the
             placement the timing lowering DECIDED from it, which an inherited computation or a
             virtualization cap can make differ from the surface's for the same code. A timing
             lineage whose decision surface cannot be read disables the rule rather than twinning on
             half the evidence. *)
          let twin_tag =
            match timing_ctx with
            | None -> Some (fun _ -> Some "")
            | Some tctx -> (
                match
                  ( Context.placements tctx,
                    (Context.lowered_for_decisions ?name tctx comp bindings).LL.optimize_ctx )
                with
                | plc, octx ->
                    Some
                      (fun n ->
                        (* A computation an earlier routine of THAT lineage stored is replayed where
                           the flips are measured, and the source does not show it. *)
                        if Context.inherits_computation tctx n then None
                        else
                          Some
                            (";t"
                            ^ Ir.Schedule_cache.lineage_tag plc octx n
                            ^
                            match Tn.Placements.get octx.LL.placements n with
                            | None -> ";td=u"
                            | Some (m, _) -> ";td=" ^ Sexp.to_string (Tn.sexp_of_memory_mode m)))
                | exception exn when must_propagate exn ->
                    (* A process-level class propagates. *)
                    Stdlib.Printexc.raise_with_backtrace exn (Stdlib.Printexc.get_raw_backtrace ())
                | exception exn ->
                    logf "structural-twin rule off: the timing lineage's lowering failed: %s"
                      (Exn.to_string exn);
                    None)
          in
          (* gh-ocannl-1440: the flip searches the call budget's split still plans -- the flip
             budget left, or the alternatives not yet considered if fewer (a pruned or twinned
             alternative is considered without a search; review round 1) -- and the stop once the
             call's budget is spent, checked before every alternative, a group's included: each
             alternative measured is compared against the same incumbent, and a group whose
             alternatives were not all measured leaves its node open, as a pruned alternative
             does. *)
          let unconsidered =
            ref (List.sum (module Int) candidates ~f:(fun fc -> List.length fc.LL.fc_alternatives))
          in
          let flips_left () = max 1 (min (inline_flips - !measured) !unconsidered) in
          let call_stopped = ref false in
          let stop_for_call_budget () =
            if (not !call_stopped) && call_budget_spent () then (
              call_stopped := true;
              call_budget_stopped_flips := true;
              logf "flip refinement stopped: the call budget of %g s is spent (%d flip(s) measured)"
                (Option.value call_budget ~default:0.)
                !measured;
              Autotune.progressf "event=call_budget_spent budget_s=%g elapsed_s=%.1f measured=%d"
                (Option.value call_budget ~default:0.)
                (call_clock ()) !measured);
            !call_stopped
          in
          let rec walk = function
            | [] -> ()
            | _ when !measured >= inline_flips -> ()
            | _ when stop_for_call_budget () -> ()
            (* Same lineage, same rule as the A/B above: a poisoned one refuses every timing run, so
               a further search can only fail. Unlike the arms, there is nothing to propagate here —
               the A/B winner is already in hand — so the refinement just stops. *)
            | _ when lineage_poisoned () ->
                logf "flip refinement stopped: the shared lineage is poisoned"
            | (fc : LL.flip_candidate) :: rest ->
                let tn = fc.LL.fc_tn in
                let chain_result, chain_ms, base_ctx, base_timing, chain_report = !chain in
                (* Only against a shippable incumbent: a failed arm A still starts the chain, with
                   its partial record, and a flip may then be the only result that ships. *)
                let abandon =
                  match chain_result with Ok _ -> abandon_against chain_report | Error _ -> None
                in
                (* A group started is a group finished: the budget is checked between candidates,
                   not between a node's alternatives, or the comparison against the same incumbent
                   that the group exists for would be cut short by an exhausted budget. *)
                let consider (fa : LL.flip_alternative) =
                  let arm =
                    Stdlib.Format.asprintf "flip %s %a (cost %d%s)"
                      (LL.reading_to_string fa.LL.fa_flip)
                      Tn.Debug_name.pp (Tn.debug_name tn) fa.LL.fa_recompute_cost
                      (if Set.mem surface.Autotune.ps_enablement tn then ", enablement" else "")
                  in
                  let identity =
                    Option.bind twin_tag ~f:(fun node_tag ->
                        surface.Autotune.ps_twin_identity ~node_tag ~chain:chain_reading fc fa)
                  in
                  match Option.bind identity ~f:(Hashtbl.find lost) with
                  | Some anchor ->
                      (* Lost by its twin: rejected, like a measured loss, at no budget. *)
                      Int.incr twinned;
                      logf "%s skipped: twin-of %s, which lost (no budget slot)" arm anchor;
                      Autotune.progressf "event=flip_twin arm=%S twin_of=%S" arm anchor;
                      Some `Twin
                  | None -> (
                      let floor =
                        match fa.LL.fa_flip with
                        | `Materialize when bound_pruning ->
                            surface.Autotune.ps_floor_ms ~materialized:(tn :: !certain_mat)
                        | `Materialize | `Inline | `Footprint -> None
                      in
                      match floor with
                      | Some fl when Float.(fl >= chain_ms) ->
                          (* Fathomed: the floor lower-bounds every completion with this node
                             materialized, so no nested search from here can beat the incumbent. The
                             node's placement stays open — nothing to commit. *)
                          Int.incr pruned;
                          logf "%s bound-pruned: floor %.4f ms >= incumbent %.4f ms" arm fl chain_ms;
                          None
                      | _ when stop_for_call_budget () -> Some `Cut
                      | _ ->
                          let apply c = decided c (Context.decide_reading c fa.LL.fa_flip [ tn ]) in
                          let ctx' = apply base_ctx in
                          let timing' = Option.map base_timing ~f:apply in
                          let r, ms, rep =
                            tune ~to_report:flip_report ~left:(flips_left ())
                              ~progress_note:
                                (Printf.sprintf " flip=%d/%d" (!measured + 1) inline_flips)
                              ?abandon arm ctx' timing'
                          in
                          (* An abandoned flip spent a budget slot: it was measured, briefly, and
                             lost. *)
                          Int.incr measured;
                          SC.check_settings_guard settings_guard;
                          (match r with
                          | Error (Autotune.Search_abandoned _, _) -> Int.incr abandoned
                          | Ok _ | Error _ -> ());
                          Some (`Measured (fa, r, ms, ctx', timing', rep, (arm, identity))))
                in
                (* The alternative leaves [unconsidered] once its own share is taken (review round
                   3): its search is among those still planned when it starts. *)
                let try_alternative fa =
                  Exn.protect ~f:(fun () -> consider fa) ~finally:(fun () -> Int.decr unconsidered)
                in
                let outcomes = List.filter_map fc.LL.fc_alternatives ~f:try_alternative in
                let results =
                  List.filter_map outcomes ~f:(function
                    | `Measured m -> Some m
                    | `Twin | `Cut -> None)
                in
                (* gh-ocannl-1440 review round 2: a group the call's budget cut is a comparison not
                   made -- its unmeasured alternatives might have beaten the measured ones -- so
                   nothing of it is committed, and its node stays open. *)
                let group_cut = List.exists outcomes ~f:(function `Cut -> true | _ -> false) in
                let best =
                  List.min_elt results ~compare:(fun (_, _, a, _, _, _, _) (_, _, b, _, _, _, _) ->
                      Float.compare a b)
                in
                (* Every alternative that lost to the incumbent on clean evidence becomes a twin
                   anchor: abandoned, or completed at a finite time no faster than the incumbent. A
                   failed search measured nothing about the flip, and a sibling that beat the
                   incumbent but not the group's best did not lose. *)
                List.iter results ~f:(fun (_, r, ms, _, _, rep, (arm, identity)) ->
                    (* Only clean evidence anchors: a search with a refused (contended) window
                       ranked an incomplete candidate set, and one that timed nothing measured
                       nothing -- its twin gets its own chance. The search-disabled and
                       lineage-refused reports are the exception: nothing is ever timed there,
                       nothing can ship from such a flip, and anchoring is what makes a search-off
                       chain list its twin classes -- and what keeps the timing tag's refusal the
                       thing that separates two flips of a lineage-refused chain
                       (gh-ocannl-1421). *)
                    let search_off, clean =
                      match rep with
                      | Some
                          {
                            Autotune.outcome = Autotune.Search_disabled | Autotune.Lineage_refused _;
                            _;
                          } ->
                          (true, true)
                      | Some rep -> (false, rep.Autotune.timings_contended = 0)
                      | None -> (false, false)
                    in
                    let lost_to_incumbent =
                      match r with
                      | Error (Autotune.Search_abandoned _, _) -> clean
                      | Ok _ when search_off -> true
                      | Ok _ -> clean && Float.is_finite ms && Float.(ms >= chain_ms)
                      | Error _ -> false
                    in
                    match identity with
                    | Some id when lost_to_incumbent -> Hashtbl.add lost ~key:id ~data:arm |> ignore
                    | _ -> ());
                (match best with
                | Some _ when group_cut ->
                    logf
                      "flip group %s: cut by the call budget after %d of its %d alternative(s); \
                       nothing of it is committed"
                      (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
                      (List.length results)
                      (List.length fc.LL.fc_alternatives)
                | _ when group_cut -> ()
                | Some (bfa, r, ms, ctx', timing', rep, _) when Float.(ms < chain_ms) -> (
                    chain := (r, ms, ctx', timing', rep);
                    accepted := (tn, bfa.LL.fa_flip) :: !accepted;
                    if List.length fc.LL.fc_alternatives > 1 then
                      logf "flip group %s: %s wins at %.4f ms"
                        (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
                        (LL.reading_to_string bfa.LL.fa_flip)
                        ms;
                    match bfa.LL.fa_flip with
                    | `Materialize -> certain_mat := tn :: !certain_mat
                    | `Inline | `Footprint -> ())
                | _ ->
                    (* Every alternative measured and rejected: a default-materialized node stays
                       materialized in every completion the chain can still reach; a virtual or
                       footprint-scoped one keeps its reading and stays open. A pruned alternative
                       leaves the node open too. *)
                    if
                      LL.equal_reading fc.LL.fc_default `Materialize
                      && List.length outcomes = List.length fc.LL.fc_alternatives
                    then certain_mat := tn :: !certain_mat);
                walk rest
          in
          walk candidates;
          if !pruned > 0 then
            logf "flip refinement: %d flip(s) bound-pruned, %d measured" !pruned !measured;
          if !abandoned > 0 then
            logf "flip refinement: %d of %d measured flip(s) abandoned early" !abandoned !measured;
          if !twinned > 0 then
            logf "flip refinement: %d flip(s) skipped as structural twins of a lost flip" !twinned;
          let chain_result, chain_ms, _, _, chain_report = !chain in
          Autotune.progressf
            "event=flips_done candidates=%d budget=%d measured=%d pruned=%d abandoned=%d \
             twinned=%d improved=%b best_ms=%s"
            (List.length candidates) inline_flips !measured !pruned !abandoned !twinned
            Float.(chain_ms < winner_ms)
            (Autotune.progress_ms (Float.min chain_ms winner_ms));
          if Float.(chain_ms < winner_ms) then (
            logf "flip refinement ships: %.4f ms (the placement A/B winner was %.4f ms)" chain_ms
              winner_ms;
            let commit () =
              match refined_decision (List.rev !accepted) with
              | Some decision ->
                  persist ~decision ~shipped:chain_report ~shipped_ms:chain_ms ~a_ms ~b_ms
              | None ->
                  logf
                    "placement store: the refined vector names a node outside the decision \
                     problem, so it is not recorded"
            in
            ship
              ~fallbacks:(completed [ (winner_arm, winner, winner_report) ] @ winner_fallbacks)
              ~what:"flip" ~report:chain_report ~commit chain_result)
          else (
            logf "flip refinement did not improve on the A/B winner (%.4f ms vs %.4f ms)" chain_ms
              winner_ms;
            ship_winner ())
  in
  settle_decided ~minted @@ fun () ->
  match replay with
  | Some (e, decisions) -> (
      SC.check_settings_guard settings_guard;
      (* The recorded decision, applied as the search applied it, then the one search the decision
         produces -- normally a schedule-cache replay too, and a search when the schedule entry is
         cold (contention kept it so, or the directory was swept). Exactly one report reaches
         [report]: the shipped placement's -- delivered once the search and its compile have
         succeeded, so a replay that fails and falls back to the arms below never occupies an arm
         slot (the arms then report in position, as on a cold run, and a positional consumer names
         them right). *)
      let what = SC.shipped_label e.SC.decision in
      logf "placement store: replaying decision %s (recorded at %.4f ms; A %.4f ms vs B %.4f ms)"
        what e.SC.shipped_ms e.SC.arm_a_ms e.SC.arm_b_ms;
      let deferred = ref None in
      let arm = what ^ " (replayed placement)" in
      let r, _ms, replay_report =
        tune ~left:1
          ~to_report:(Some (fun r -> deferred := Some r))
          arm (apply decisions ctx)
          (Option.map timing_ctx ~f:(apply decisions))
      in
      (* Compiled here under arm containment: a replayed decision that does not compile is a failed
         replay, which the arms below answer. *)
      let r =
        Result.bind r ~f:(fun compiled ->
            let stopwatch = Autotune.progress_stopwatch () in
            let c =
              contain (fun () ->
                  ignore (compile_deferred compiled : Context.t * Context.routine);
                  compiled)
            in
            if Result.is_error c then
              Autotune.progressf "event=replay_compile_failed arm=%S elapsed_s=%.1f" arm
                (stopwatch ());
            c)
      in
      propagate_if_poisoned what r;
      let deliver_pinned_replay_report () =
        match (report, !deferred) with
        | Some f, Some rep -> (
            try f rep
            with report_exn when not (must_propagate report_exn) ->
              Stdio.eprintf "Train.tune_placements: pinned replay report callback failed: %s\n%!"
                (Exn.to_string report_exn))
        | _ -> ()
      in
      match r with
      | Ok compiled when Autotune.shipped_substitute compiled ->
          (* The replay validated, but its compile shipped the untuned default in place of the
             schedule the decision was recorded for: under a pin directory that is a strict failure
             (gh-ocannl-2874); otherwise treat it as stale and search the arms. *)
          release_quietly ~what:"release of a substituted replay" (fst (compile_deferred compiled));
          if pinning then (
            Stdio.eprintf
              "Train.tune_placements: pinned placement decision %s in %s shipped a substitute in \
               place of its measured schedule: failing the call rather than searching the arms \
               (gh-ocannl-2874)\n\
               %!"
              what cache_dir;
            deliver_pinned_replay_report ();
            raise
              (Utils.User_error
                 (Printf.sprintf
                    "Train.tune_placements: pinned placement decision %s shipped a substitute in \
                     place of its measured schedule"
                    what)))
          else (
            logf
              "placement store: the replayed decision %s shipped the untuned default in place of \
               its schedule; treating it as stale and searching the arms"
              what;
            observed := [];
            cold ())
      | Ok compiled ->
          (* The caller's callback, with the caller's exception: it propagates, and nothing ships
             (gh-ocannl-550), so the routine compiled for it is released first. *)
          (match (report, !deferred) with
          | Some f, Some rep ->
              release_on_raise ~what:"release after a failing report callback"
                (fun () -> fst (compile_deferred compiled))
                (fun () -> f rep)
          | _ -> ());
          ship ~replayed:true ~what ~report:replay_report ~commit:(fun () -> ()) r
      | Error (exn, backtrace) when pinning ->
          (* gh-ocannl-2874: a pinned placement decision that fails to replay fails the call
             strictly rather than falling back to [cold ()] and shipping another placement. *)
          Stdio.eprintf
            "Train.tune_placements: pinned placement decision %s in %s failed to replay (%s): \
             failing the call rather than searching the arms (gh-ocannl-2874)\n\
             %!"
            what cache_dir (Exn.to_string exn);
          deliver_pinned_replay_report ();
          Stdlib.Printexc.raise_with_backtrace exn backtrace
      | Error (exn, _) ->
          (* A replayed search that fails without poisoning the lineage is the cold path's losing
             arm, one level up (gh-ocannl-550): a cached materialize-all decision can meet a
             recoverable device OOM under today's memory pressure while the default arm would still
             compile, and the cold path ships that sibling. So the recorded decision is treated as
             stale and the arms are searched; the failed replay's report is no evidence about the
             decision they reach, so it is dropped from what a recording rests on, and it was never
             delivered to [report] (it ships nothing, and the arms take the two slots). *)
          logf
            "placement store: the replayed decision %s failed (%s); treating it as stale and \
             searching the arms"
            what (Exn.to_string exn);
          observed := [];
          cold ())
  | None -> cold ()
