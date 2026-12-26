(* gh-ocannl-1384: a padded conv's training step is keyed by the schedule cache, and a tuned run of
   it stores in pass 1 and replays in pass 2.

   Every padded node computed in a routine gets its margins reset by
   [Low_level.loop_over_padding_region], and its left-margin and middle strips used to share one
   loop symbol. The canonical render calls a re-bound binder shadowed, so [Schedule_cache.complete]
   was false for every routine computing a padded conv operand or its gradient, and [Autotune.tune]
   silently neither looked up nor stored: each later call searched again.

   Four legs: - the margin walk itself, on hand-sized dims: every loop binds its own symbol, and the
   cells it visits are exactly the margin, each once; - the lowered step of a small two-conv padded
   network (the shape of the benchmark's [cifar_resnet]: a batch slice feeding a padded conv, a relu
   feeding a second one): its padded nodes are really padded, every loop binder in it is distinct,
   and its canonical form is complete; - executed: [Autotune.tune] over that step searches in pass 1
   and replays in pass 2 (a fresh context, the same cache directory), and both passes' gradients
   match the untuned compile's; - the contention hatch (gh-ocannl-2530, gh-ocannl-2586): a pass-1
   [Searched_untimed] outcome caused by windows refused for host contention takes the ["pass 1
   searched"] claim's hatch, recorded as a bypass, while any other non-[Searched] outcome still
   fails, pinned via [Autotune.with_contended_test_windows] and negative controls in child processes
   so forced bypasses do not pollute this action's sweep verdict records. *)

open Base
open Ocannl
open Nn_blocks.DSL_modules
module IDX = Train.IDX
module LL = Ir.Low_level
module SC = Ir.Schedule_cache
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

let distinct_binders label llc =
  p_pairwise_distinct label
    (List.map (Ll_test.loop_sites llc) ~f:(fun s -> s.Ll_test.ls_index))
    ~equal:Ir.Indexing.equal_symbol ~to_string:Ir.Indexing.symbol_ident

let pass1_refused_on (r : Autotune.report) =
  if Autotune.contention_refusals r > 0 then "a contended pass 1"
  else if r.Autotune.timings_unbatched > 0 then
    "a pass 1 whose queued calibration measured no batch"
  else if r.Autotune.timings_unreadable > 0 then
    "a pass 1 whose timing windows were refused (degenerate clock)"
  else Printf.sprintf "a non-clean pass 1 (%s)" (Autotune.outcome_name r.Autotune.outcome)

let pass1_searched_label = "pass 1 searched"

(* gh-ocannl-2530, gh-ocannl-2586: a search whose every timing window was refused for host
   contention reports [Searched_untimed] (gh-ocannl-2310); the ["pass 1 searched"] claim takes that
   as its run-time hatch, recorded as a bypass, rather than a load-triggered false red. Any other
   non-[Searched] outcome (declined candidates with zero refused windows, refusals that are not
   contention, [Search_disabled], [Cache_replay], [Search_died], fallbacks, ...) still fails. *)
let claim_pass1_searched (r : Autotune.report) = Tune_counts.searched pass1_searched_label r

let clean_search (r : Autotune.report) =
  (match r.Autotune.outcome with Autotune.Searched -> true | _ -> false)
  && r.Autotune.timings_contended = 0 && r.Autotune.candidates_timed > 0

let build_padded_network () =
  let n_batches = 2 and batch_size = 2 in
  let x_nd =
    Ir.Ndarray.init_array ~debug:"xs" Ir.Ops.single
      ~dims:[| n_batches * batch_size; 6; 6; 2 |]
      ~padding:None
      ~f:(fun idx ->
        Float.of_int ((Array.fold idx ~init:7 ~f:(fun acc i -> (acc * 31) + i) % 13) - 6) /. 4.)
  in
  let xs = TDSL.rebatch ~l:"xs" x_nd () in
  let batch_n, bindings = IDX.get_static_symbol ~static_range:n_batches IDX.empty in
  let%op batch_x = xs @| batch_n in
  let%op h1 =
    relu (Nn_blocks.conv2d ~label:[ "c1" ] ~use_padding:true ~out_channels:3 () batch_x)
  in
  let%op h2 = Nn_blocks.conv2d ~label:[ "c2" ] ~use_padding:true ~out_channels:2 () h1 in
  let%op loss = (h2 *. h2) ++ "...|... => |->0" in
  let step = Train.grad_update loss in
  let comp = { step with asgns = Ir.Assignments.Block_comment ("padded_conv_step", step.asgns) } in
  let fwd = Train.forward loss in
  let fwd_comp =
    { fwd with asgns = Ir.Assignments.Block_comment ("padded_conv_forward", fwd.asgns) }
  in
  (batch_n, bindings, batch_x, h1, loss, comp, fwd_comp)

(* Runs on [Context.cpu ()] so the child-process contention fixtures stay fast and never open a
   second GPU device context alongside the parent's run. *)
let run_cpu_fwd ~search ~scope () =
  let _batch_n, bindings, _batch_x, _h1, loss, _comp, fwd_comp = build_padded_network () in
  let ctx = Train.init_params (Context.cpu ()) bindings loss in
  let report = ref None in
  let ctx, _routine =
    scope (fun () ->
        Autotune.tune ~search ~beam_width:1 ~rounds:0 ~repeats:1 ~timing:Autotune.Isolated
          ~cache_dir:""
          ~report:(fun r -> report := Some r)
          ctx fwd_comp bindings)
  in
  Context.release ctx;
  Option.value_exn ~here:[%here] !report

let contended_child_mode = "--gate-contended-child"
let disabled_child_mode = "--gate-disabled-child"
let synthetic_child_mode = "--gate-synthetic-child"

let synthetic_report case_name =
  let base = Autotune.no_search_report ~timing:Autotune.Isolated in
  let fatal : Autotune.terminal_failure =
    { phase = Ir.Schedule_outcome.Backend_link; candidate = None; detail = "fatal" }
  in
  match case_name with
  | "untimed-declined" ->
      { base with outcome = Autotune.Searched_untimed; timings_contended = 0; candidates_timed = 0 }
  | "search-died-contended" ->
      {
        base with
        outcome = Autotune.Search_died fatal;
        timings_contended = 1;
        candidates_timed = 0;
      }
  | "searched-partial-contention" ->
      { base with outcome = Autotune.Searched; timings_contended = 1; candidates_timed = 1 }
  | other -> invalid_arg ("unknown synthetic child case: " ^ other)

let run_main () =
  (* --- Leg 1: the margin walk, executed. Its body increments the cell it visits, so after one run
     each cell holds its visit count: 1 on the margin, 0 in the data region. --- *)
  let dims = [| 2; 5; 6 |] in
  let padding =
    Ir.Ops.[| { left = 0; right = 0 }; { left = 1; right = 2 }; { left = 2; right = 1 } |]
  in
  let tn = Ll_test.node_factory ~first_id:91384 ~dims () "margin_probe" in
  let llc =
    LL.loop_over_padding_region ~dims ~padding ~body:(fun idcs ->
        let idcs = Ir.Indexing.Index_vec.to_array idcs in
        Ll_test.set tn idcs (Ll_test.add (Ll_test.get tn idcs) (Ll_test.c 1.)))
  in
  distinct_binders "every margin loop binds its own symbol" llc;
  let n = Array.fold dims ~init:1 ~f:( * ) in
  let _o, got =
    Ll_test.optimize_and_execute ~requests:(Ll_test.stored tn) ~name:"pcc_margin_walk" llc
      ~seed:[ (tn, Array.create ~len:n 0.) ]
      ~read:[ tn ]
  in
  let got = List.hd_exn got in
  let expected =
    Array.init n ~f:(fun i ->
        let h = i / 6 % 5 and w = i % 6 in
        if h < 1 || h >= 5 - 2 || w < 2 || w >= 6 - 1 then 1. else 0.)
  in
  p_all2 "the margin walk visits every margin cell once and no data cell" got expected
    ~f:Float.equal;
  (* --- Legs 2 and 3: a small padded two-conv network's training step. --- *)
  let batch_n, bindings, batch_x, h1, loss, comp, fwd_comp = build_padded_network () in
  let kernels =
    Set.to_list loss.Tensor.params
    |> List.filter ~f:(fun t ->
        Test_utils.Node_lookup.has_name_substring t.Tensor.value ~substring:"kernel")
  in
  let grads_of ctx =
    List.concat_map kernels ~f:(fun t ->
        Array.to_list (Context.get_values ctx (Option.value_exn ~here:[%here] t.Tensor.diff).grad))
    |> Array.of_list
  in
  let fresh () =
    let ctx = Context.auto () in
    Train.init_params ctx bindings loss
  in
  let run_with ctx routine =
    let routine_ref = IDX.find_exn routine.Context.bindings batch_n in
    routine_ref := 1;
    Context.run ctx routine
  in
  (* Leg 2: the lowered step, as the tuner's baseline sees it. *)
  let captured = ref None in
  let ctx = fresh () in
  let _ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      ctx comp bindings
  in
  let opt = Option.value_exn ~here:[%here] !captured in
  let padded t = Option.is_some (Ir.Tnode.get_padding t.Tensor.value) in
  p "the conv operands are padded nodes" (padded batch_x && padded h1);
  distinct_binders "every loop binder of the padded step is distinct" opt.LL.llc;
  let canon = SC.canonicalize ~static_indices:[ batch_n ] opt in
  p "the padded step's canonical form is complete" (SC.complete canon);
  p "a complete canonical form records no incompleteness reason"
    (Option.is_none (SC.incomplete_reason canon));
  (* Leg 3: tune twice against one cache directory. *)
  let cache_dir = "autotune_cache_padded_conv" in
  if Stdlib.Sys.file_exists cache_dir && Stdlib.Sys.is_directory cache_dir then
    Array.iter (Stdlib.Sys.readdir cache_dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat cache_dir f));
  let untuned_grads () =
    let ctx = fresh () in
    let ctx, routine = Context.compile ctx comp bindings in
    grads_of (run_with ctx routine)
  in
  let reports = ref [] in
  (* Each pass's own context's timing identity (what its cache key rests on) and the cache I/O it
     made, for the waivers below. Pass 1 also tunes the forward-only step, a second padded-conv
     routine into the same directory, so the claim no refusal waives has two schedule stores to
     judge. *)
  let module Observing = Autotune.Make (Scripted_search.Driver) in
  let tune_once ~with_forward () =
    let ctx = fresh () in
    let (grads, identity, fwd_report, fwd_identity), ios =
      SC.recording_cache_io (fun () ->
          let (ctx, routine), observed =
            Scripted_search.with_observed_identity (fun () ->
                Observing.tune ~beam_width:1 ~rounds:1 ~repeats:1 ~cache_dir
                  ~report:(fun r -> reports := r :: !reports)
                  ctx comp bindings)
          in
          let identity = Option.value_exn ~here:[%here] observed in
          let grads = grads_of (run_with ctx routine) in
          let fwd_report = ref None in
          let fwd_identity =
            if with_forward then
              let (_ : Context.t * Context.routine), fwd_obs =
                Scripted_search.with_observed_identity (fun () ->
                    Observing.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                      ~report:(fun r -> fwd_report := Some r)
                      (fresh ()) fwd_comp bindings)
              in
              Option.value_exn ~here:[%here] fwd_obs
            else false
          in
          (grads, identity, !fwd_report, fwd_identity))
    in
    (grads, identity, ios, fwd_report, fwd_identity)
  in
  let reference = untuned_grads () in
  (* An all-zero reference (a relu that killed everything) would let any routine match it. *)
  p_exists "the untuned gradients are not all zero" (Array.to_list reference) ~f:(fun g ->
      Float.(abs g > 1e-3));
  let tuned1, identity1, ios1, fwd_report, fwd_identity = tune_once ~with_forward:true () in
  let tuned2, identity2, ios2, _, _ = tune_once ~with_forward:false () in
  let r2, r1 =
    match !reports with [ r2; r1 ] -> (r2, r1) | _ -> failwith "expected two reports"
  in
  let approx_tol b = Float.(1e-4 *. (1. + abs b)) in
  p_close "pass 1's tuned gradients match the untuned compile" tuned1 reference ~tol:approx_tol;
  p_close "pass 2's gradients match the untuned compile" tuned2 reference ~tol:approx_tol;
  (* A search whose timings were refused for contention is not stored, by design
     ([Autotune.search_measurements_cacheable]), and when every window is refused it reports
     [Searched_untimed] (gh-ocannl-2310); that is not this issue's question, so ["pass 1 searched"]
     takes its contention hatch and the cache claims close their gates rather than failing or
     passing vacuously. The device-identity gate and the refusal waiver are [Cache_plant]'s. *)
  claim_pass1_searched r1;
  let clean = clean_search r1 in
  Stdio.eprintf
    "pass 1 (not part of the golden): outcome=%s, %d candidate(s) timed, %d timing(s) refused \
     (contention %d, unbatched %d, unreadable %d), %d cache operation(s); pass 2: %d\n\
     %!"
    (Autotune.outcome_name r1.Autotune.outcome)
    r1.Autotune.candidates_timed r1.Autotune.timings_contended (Autotune.contention_refusals r1)
    r1.Autotune.timings_unbatched r1.Autotune.timings_unreadable (List.length ios1)
    (List.length ios2);
  let schedule_stores ios =
    List.filter ios ~f:(fun (io : SC.cache_io) ->
        (match io.op with SC.Store -> true | SC.Lookup -> false)
        && String.equal (Cache_plant.store_kind io) "schedule")
  in
  let cache_claim ~identity ios label b =
    if clean then Cache_plant.unless_unkeyed_or_refused ~identity ios label b
    else gated ~aggregation:`Environment ~when_:false ~on:(pass1_refused_on r1) label b
  in
  cache_claim ~identity:identity1 ios1 "pass 1 committed a schedule-cache entry"
    (List.exists (schedule_stores ios1) ~f:(Fn.non Cache_plant.refused));
  cache_claim ~identity:(identity1 && identity2) (ios1 @ ios2) "pass 2 replayed the cached winner"
    (match r2.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false);
  (* The claim no refusal waives: pass 1's two clean, keyed searches were each bound to attempt a
     schedule store, and a cache that refuses every store fails here instead of skipping above. *)
  Cache_plant.not_every_store_refused
    ~expected:(identity1 && fwd_identity && clean && Option.exists fwd_report ~f:clean_search)
    "not every schedule store pass 1 attempted was refused" ios1;
  (* --- Leg 4 (gh-ocannl-2530, gh-ocannl-2586): the contention hatch of ["pass 1 searched"]. --- *)
  let base = Autotune.no_search_report ~timing:Autotune.Isolated in
  let fatal : Autotune.terminal_failure =
    { phase = Ir.Schedule_outcome.Backend_link; candidate = None; detail = "fatal" }
  in
  let ab : Autotune.abandonment =
    { ab_timed = 1; ab_best_ms = 10.; ab_incumbent_ms = 1.; ab_ratio = 2. }
  in
  let gate_cases =
    [
      ( "Searched_untimed with contention refusal takes the hatch",
        {
          base with
          outcome = Autotune.Searched_untimed;
          timings_contended = 2;
          candidates_timed = 0;
        },
        true );
      ( "Searched_untimed with only an unbatched refusal is still checked",
        {
          base with
          outcome = Autotune.Searched_untimed;
          timings_contended = 1;
          timings_unbatched = 1;
          candidates_timed = 0;
        },
        false );
      ( "Searched_untimed with only an unreadable clock is still checked",
        {
          base with
          outcome = Autotune.Searched_untimed;
          timings_contended = 1;
          timings_unreadable = 1;
          candidates_timed = 0;
        },
        false );
      ( "Searched_untimed with zero refused timings is still checked",
        synthetic_report "untimed-declined",
        false );
      ( "Searched with partial contention is still checked",
        synthetic_report "searched-partial-contention",
        false );
      ( "Search_disabled is still checked",
        { base with outcome = Autotune.Search_disabled; timings_contended = 0 },
        false );
      ( "Cache_replay is still checked",
        { base with outcome = Autotune.Cache_replay; timings_contended = 0 },
        false );
      ( "Search_died even after a refused timing is still checked",
        synthetic_report "search-died-contended",
        false );
      ( "Searched_budget_fallback even after a refused timing is still checked",
        { base with outcome = Autotune.Searched_budget_fallback; timings_contended = 1 },
        false );
      ( "Searched_replay_fallback even after a refused timing is still checked",
        { base with outcome = Autotune.Searched_replay_fallback; timings_contended = 1 },
        false );
      ( "Pre_search_failure is still checked",
        { base with outcome = Autotune.Pre_search_failure fatal; timings_contended = 1 },
        false );
      ( "Abandoned is still checked",
        { base with outcome = Autotune.Abandoned ab; timings_contended = 1 },
        false );
      ( "Abandonment_replay is still checked",
        { base with outcome = Autotune.Abandonment_replay ab; timings_contended = 0 },
        false );
      ( "Lineage_refused is still checked",
        {
          base with
          outcome = Autotune.Lineage_refused { caller_digest = "a"; timing_digest = "b" };
          timings_contended = 0;
        },
        false );
    ]
  in
  p_all "only Searched_untimed with contention refusals takes the pass 1 searched hatch" gate_cases
    ~f:(fun (what, r, want) ->
      let got = Tune_counts.untimed_by_contention r in
      if not (Bool.equal got want) then
        Stdio.eprintf "%s (not part of the golden): untimed_by_contention=%b, want %b\n%!" what got
          want;
      Bool.equal got want);
  let exe = Stdlib.Filename.basename Stdlib.Sys.executable_name in
  let bypass_record =
    String.concat ~sep:"\t"
      [ "OCANNL_TOOL_VERDICT_BYPASS"; Tune_counts.untimed_hatch; exe; pass1_searched_label ]
  in
  let ((c_status, c_out, c_err) as contended_child) = Fresh_process.run [ contended_child_mode ] in
  let contended_ok =
    Poly.equal c_status (Unix.WEXITED 0)
    && String.is_substring c_out
         ~substring:"forced contention produced Searched_untimed with refused timings: true"
    && String.is_substring c_out ~substring:(pass1_searched_label ^ ": true")
    && String.is_substring c_err
         ~substring:("BYPASSED (" ^ Tune_counts.untimed_hatch ^ "): " ^ pass1_searched_label)
    && String.is_substring c_err ~substring:bypass_record
  in
  if not contended_ok then Fresh_process.report ~label:"forced-contention child" contended_child;
  p "forced contention takes the pass 1 searched hatch as a recorded bypass" contended_ok;
  let must_fail_child ?extra_out ~label args =
    let ((status, out, err) as child) = Fresh_process.run args in
    let extra_ok =
      match extra_out with None -> true | Some substring -> String.is_substring out ~substring
    in
    let ok =
      Poly.equal status (Unix.WEXITED 1)
      && extra_ok
      && String.is_substring out ~substring:(pass1_searched_label ^ ": false")
      && String.is_substring err ~substring:("FAIL: " ^ pass1_searched_label ^ ": false")
      && (not (String.is_substring err ~substring:"BYPASSED ("))
      && (not (String.is_substring err ~substring:"OCANNL_TOOL_VERDICT_BYPASS"))
      && (not (String.is_substring err ~substring:"SKIPPED on"))
      && not (String.is_substring err ~substring:"OCANNL_TOOL_VERDICT_SKIP")
    in
    if not ok then Fresh_process.report ~label child;
    ok
  in
  p "a real Search_disabled pass 1 still fails the pass 1 searched claim"
    (must_fail_child ~extra_out:"search-disabled fixture produced Search_disabled: true"
       ~label:"search-disabled child" [ disabled_child_mode ]);
  p "a Searched_untimed pass 1 with zero refused timings still fails the pass 1 searched claim"
    (must_fail_child ~label:"untimed-declined child" [ synthetic_child_mode; "untimed-declined" ]);
  p "a Search_died pass 1 after refused timings still fails the pass 1 searched claim"
    (must_fail_child ~label:"search-died-contended child"
       [ synthetic_child_mode; "search-died-contended" ]);
  let ((p_status, p_out, p_err) as partial_child) =
    Fresh_process.run [ synthetic_child_mode; "searched-partial-contention" ]
  in
  let partial_ok =
    Poly.equal p_status (Unix.WEXITED 0)
    && String.is_substring p_out ~substring:(pass1_searched_label ^ ": true")
    && (not (String.is_substring p_err ~substring:"BYPASSED ("))
    && (not (String.is_substring p_err ~substring:"OCANNL_TOOL_VERDICT_BYPASS"))
    && (not (String.is_substring p_err ~substring:"SKIPPED on"))
    && not (String.is_substring p_err ~substring:"OCANNL_TOOL_VERDICT_SKIP")
  in
  if not partial_ok then Fresh_process.report ~label:"partial-contention child" partial_child;
  p "a Searched pass 1 with partial contention evaluates and passes without a bypass or a skip"
    partial_ok

let () =
  match Array.to_list (Sys.get_argv ()) with
  | [ _; mode ] when String.equal mode contended_child_mode ->
      let r = run_cpu_fwd ~search:true ~scope:Autotune.with_contended_test_windows () in
      Stdio.eprintf
        "forced-contention child (not part of the golden): outcome=%s timed=%d refused=%d \
         (contention=%d unbatched=%d unreadable=%d)\n\
         %!"
        (Autotune.outcome_name r.Autotune.outcome)
        r.Autotune.candidates_timed r.Autotune.timings_contended (Autotune.contention_refusals r)
        r.Autotune.timings_unbatched r.Autotune.timings_unreadable;
      p "forced contention produced Searched_untimed with refused timings"
        ((match r.Autotune.outcome with Autotune.Searched_untimed -> true | _ -> false)
        && Autotune.contention_refusals r > 0
        && r.Autotune.candidates_timed = 0
        && not (clean_search r));
      claim_pass1_searched r
  | [ _; mode ] when String.equal mode disabled_child_mode ->
      let r = run_cpu_fwd ~search:false ~scope:(fun f -> f ()) () in
      Stdio.eprintf
        "search-disabled child (not part of the golden): outcome=%s timed=%d refused=%d\n%!"
        (Autotune.outcome_name r.Autotune.outcome)
        r.Autotune.candidates_timed r.Autotune.timings_contended;
      p "search-disabled fixture produced Search_disabled"
        ((match r.Autotune.outcome with Autotune.Search_disabled -> true | _ -> false)
        && r.Autotune.timings_contended = 0);
      claim_pass1_searched r
  | [ _; mode; case_name ] when String.equal mode synthetic_child_mode ->
      claim_pass1_searched (synthetic_report case_name)
  | _ -> run_main ()
