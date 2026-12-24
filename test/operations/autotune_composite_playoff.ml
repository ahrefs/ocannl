(* gh-ocannl-1166: the composite playoff. A per-segment single is timed as the whole routine with
   every other segment on its untuned preset, so near-tie singles are ranked through that backdrop's
   noise; the playoff re-times them inside the recombined composite, one keyed segment at a time,
   and a faster alternate becomes the incumbent the later segments build on.

   The ranking is the machine's unless the test decides it, so every admitted window is scripted
   through [Autotune.on_candidate_measured] (gh-ocannl-1027) and the windows are opted out of host
   contention ([with_uncontended_test_windows], gh-ocannl-1156). Everything that is not a
   per-segment sketch is scripted far slower than any of them, so the crown is a composite's by
   construction. Every search is over one two-matmul chain.

   Each search compiles every single it times, and those compiles are the test's cost: unpruned, the
   chain offers 21 singles per segment, and the test took about 430 s on mac-studio. So every search
   runs on [Fissioned_chain]'s small menu (the roofline pre-filter keeping a fifth of each segment's
   sketches, [Train.tune_placements]' arms included): eight and seven singles per segment at the
   vector width the small menu pins, which is all the playoff's claims need. Which ones is the
   model's choice and no claim depends on it; that each segment still offers three or more, without
   which the width claims could not fail, is claimed ([menu]).

   In [ties] every single measures the same, so each segment has near-tie contenders, and each later
   composite is scripted faster than the one before: every admitted playoff window swaps, so each
   window challenges the previous one, differs from it in one segment, and the crown is the last
   window.

   In [slower] the singles tie the same way but each later composite is slower: nothing swaps, every
   window differs from the recombined composite in one segment, and that composite keeps the crown.

   In [near] the singles are 0.3% apart in attempt order, inside the playoff margin, so each
   segment's runner-up single plays and the one behind it (0.6%) does not; in [spread] they are 1%
   apart, wider than the margin, so the playoff times nothing. [wide] is [spread] with
   [autotune_composite_playoff_margin=0.015]: over the same singles, the runner-up 1% behind its
   segment's best now plays and the one 2% behind does not, so the margin, not the width, decides
   which singles enter.

   Those searches pin the finals off ([autotune_finals_margin=0]), which also turns off the
   playoff's own near-tie finals (gh-ocannl-1665): their composites differ by 0.1 ms in attempt
   order, near ties that would each be re-timed. The [contended] searches at the end are that
   mechanism's: an alternate within the finals margin of its incumbent is decided by a finals of the
   two rather than by readings from different windows.

   [off] is [ties] with [autotune_composite_playoff_width=0] (gh-ocannl-1259): it must time exactly
   the candidates [ties] timed outside its playoff, in the same order, and crown the recombined
   composite; [one] is [ties] at width 1, which plays one alternate per segment and so fewer windows
   than [ties].

   Every search runs with the timing trace observed ([Autotune.with_timing_call_observer], whose
   records carry the decision of gh-ocannl-1199), which must attribute each playoff window to the
   [playoff] phase; [ties] is searched once more with the trace unobserved, and must crown and time
   exactly the same. The report's settle-by-admission counts (gh-ocannl-1263) must be the traced
   calls' own, the untuned control's left out, whether or not the trace observes them.

   Every search passes [tune]'s [?log] explicitly, so none depends on the ambient [autotune_log].
   [ties] is searched once more with [~log:true], which adds the untuned-default in-process control
   after the crown: exactly one more timing decision, the last, attributed to no phase. That search
   also passes [~progress:true] with stderr captured, so both per-call stream overrides are claimed
   on what they write -- the [autotune:] diagnostics and the [autotune-progress:] record, including
   the control's own [untuned_control] stage line -- and on ending with the call. A last leg runs
   [Train.tune_placements] with both overrides on one matmul: its own arm lines and both nested arm
   searches must see them.

   Pinned to cc: the seeding and the scripted ranking are backend-independent, and cc is always
   available. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Cache_plant = Test_utils.Cache_plant

let is_single = Fissioned_chain.is_single
let is_composite = Fissioned_chain.is_composite

type observed = {
  report : Autotune.report;
  measured : string list;  (** Every admitted window's label, in attempt order. *)
  composite_ms : (string * float) list;  (** Every admitted composite window, in attempt order. *)
  calls : Autotune.timing_call list;
      (** Every timing call's record, in order; empty when the trace was unobserved. *)
  phases : string option list;  (** The search phase of each of [calls]. *)
}

let playoff_width_key = "autotune_composite_playoff_width"
let playoff_margin_key = "autotune_composite_playoff_margin"

(* The small menu (see the header), for every search here: stated before the first search. *)
let () = Fissioned_chain.small_menu ()

(* A list of records as a report counts them: per (settle, admission), in constructor order. *)
let tally (calls : Autotune.timing_call list) =
  List.map calls ~f:(fun c -> (c.decision.settle, c.decision.admission))
  |> List.sort_and_group ~compare:Poly.compare
  |> List.map ~f:(fun group ->
      let settle, admission = List.hd_exn group in
      (settle, admission, List.length group))

let counted (r : Autotune.report) =
  List.sum (module Int) r.timing_decisions ~f:(fun (_, _, calls) -> calls)

(* One search under a scripted ranking: [single n] is the n-th single's time (0-based, attempt
   order), [composite n] the n-th composite's. [?width] states [autotune_composite_playoff_width]
   and [?margin] [autotune_composite_playoff_margin] for this search only (at the config-file level;
   the stanza declares both keys' environment variables, so an ambient override reruns the test,
   whose width and margin claims then fail). *)
let search ?(trace = true) ?(log = false) ?progress ?width ?margin ~tag ~single ~composite () =
  let singles = ref 0 and composites = ref 0 and calls = ref [] in
  let observed body =
    if trace then Autotune.with_timing_call_observer (fun c -> calls := c :: !calls) body
    else body ()
  in
  (* The beam finals (gh-ocannl-1635) off: these searches script near-tie composites, which the
     finals would re-time after the playoff, and every claim here counts composite windows. The
     finals are [autotune_beam_finals]' subject. *)
  let settings =
    [ ("autotune_finals_margin", "0") ]
    @ Option.value_map width ~default:[] ~f:(fun w -> [ (playoff_width_key, Int.to_string w) ])
    @ Option.value_map margin ~default:[] ~f:(fun m -> [ (playoff_margin_key, Float.to_string m) ])
  in
  let (o : Scripted_search.observed) =
    observed @@ fun () ->
    Scripted_search.search ~settings ~log ?progress ~tag
      ~measure:(fun w ->
        if is_single w.label then (
          let ms = single !singles in
          Int.incr singles;
          ms)
        else if is_composite w.label then (
          let ms = composite !composites in
          Int.incr composites;
          ms)
        else 1000.)
      (Fissioned_chain.chain ())
  in
  let composite_ms =
    List.filter_map o.windows ~f:(fun (w, ms) ->
        Option.some_if (is_composite w.label) (w.label, ms))
  in
  let r = o.report in
  Stdio.eprintf
    "%s (not part of the golden): singles %d, composite %s, playoff timed %d swaps %d, crown %s \
     %.2f ms\n\
     %!"
    tag !singles
    (match r.Autotune.fiss_sketch_composite with
    | `Timed -> "timed"
    | `Refused -> "refused"
    | `Proposed -> "proposed"
    | `Singles_refused -> "singles refused"
    | `Ineligible -> "ineligible")
    r.Autotune.fiss_sketch_playoff_timed r.Autotune.fiss_sketch_playoff_swaps r.Autotune.best_label
    r.Autotune.best_ms;
  List.iter composite_ms ~f:(fun (label, ms) ->
      Stdio.eprintf "  %s window (not part of the golden): %s %.2f ms\n%!" tag label ms);
  let calls = List.rev !calls in
  {
    report = r;
    measured = o.measured;
    composite_ms;
    calls;
    phases = List.map calls ~f:(fun c -> c.Autotune.decision.phase);
  }

(* The [autotune-progress:] lines among [lines] that carry every one of [fields] ([key=value], the
   value unquoted). *)
let progress_lines lines fields =
  Stderr_capture.Progress.count lines
    (List.map fields ~f:(fun field -> String.lsplit2_exn field ~on:'='))

let streams_off () = (not (Autotune.log_enabled ())) && not (Autotune.progress_enabled ())

(* A composite's per-segment entries: its label lists one per keyed segment, in key order. *)
let entries label =
  String.chop_prefix_exn label ~prefix:"F_sketch["
  |> String.chop_suffix_exn ~suffix:"]"
  |> String.split ~on:','

(* The segment positions where two composites differ. *)
let changed a b =
  let a = entries a and b = entries b in
  if List.length a <> List.length b then [ -1 ]
  else
    List.filter_mapi (List.zip_exn a b) ~f:(fun i (x, y) ->
        if String.equal x y then None else Some i)

(* Per-segment width: no segment position is challenged by more than [width] windows, given each
   window's challenged positions. *)
let width_claim name ~width positions =
  let all = List.concat positions in
  p_all name (List.dedup_and_sort all ~compare:Int.compare) ~f:(fun pos ->
      List.count all ~f:(Int.equal pos) <= width)

let faster n = 10. -. (0.1 *. Float.of_int n)

(* Bound at the top level: the trace claims at the end compare it with an unobserved rerun. *)
let ties = search ~tag:"ties" ~single:(fun _ -> 100.) ~composite:faster ()

let () =
  (* The width claims below can fail only where a segment offers more singles than the width. *)
  Fissioned_chain.menu_claim ties.measured;
  let r = ties.report in
  p "ties: the coarse composite was timed" (Poly.equal r.Autotune.fiss_sketch_composite `Timed);
  p "ties: the playoff timed alternates" (r.Autotune.fiss_sketch_playoff_timed >= 1);
  (* The coarse composite plus every playoff window, and nothing else: playoff windows are counted
     apart from [fiss_sketch_timed], and the scripted composites are the only multi-entry
     candidates. *)
  p "ties: every composite window is the recombination's or the playoff's"
    (List.length ties.composite_ms = 1 + r.Autotune.fiss_sketch_playoff_timed);
  p "ties: each faster alternate replaced the incumbent"
    (r.Autotune.fiss_sketch_playoff_swaps = r.Autotune.fiss_sketch_playoff_timed);
  (* Every window swapped, so each window's incumbent is the window before it: an alternate built
     from the recombined composite instead of the swapped incumbent differs from it in two segments.
     Exactly one: a sketch's label renders every parameter (gh-ocannl-1230), so two register-tile
     geometries of one tile print apart and a one-segment change cannot read as none. *)
  let labels = List.map ties.composite_ms ~f:fst in
  let challenges =
    List.zip_exn (List.drop_last_exn labels) (List.tl_exn labels)
    |> List.map ~f:(fun (incumbent, window) -> changed incumbent window)
  in
  p_all "ties: each window differs from the incumbent it challenged in exactly one segment"
    challenges ~f:(fun c -> List.length c = 1);
  width_claim "ties: no segment is challenged by more than two windows" ~width:2 challenges;
  (match List.last ties.composite_ms with
  | Some (label, ms) ->
      p "ties: the crown is the last alternate" (String.equal r.Autotune.best_label label);
      p "ties: the crown's time is the last alternate's" (Float.equal r.Autotune.best_ms ms)
  | None ->
      p "ties: the crown is the last alternate" false;
      p "ties: the crown's time is the last alternate's" false);
  let slower =
    search ~tag:"slower"
      ~single:(fun _ -> 100.)
      ~composite:(fun n -> 10. +. (0.1 *. Float.of_int n))
      ()
  in
  let r = slower.report in
  p "slower: the playoff timed alternates" (r.Autotune.fiss_sketch_playoff_timed >= 1);
  p "slower: no slower alternate replaced the incumbent" (r.Autotune.fiss_sketch_playoff_swaps = 0);
  (match slower.composite_ms with
  | (first, _) :: windows ->
      p "slower: the crown is the recombined composite" (String.equal r.Autotune.best_label first);
      let challenges = List.map windows ~f:(fun (window, _) -> changed first window) in
      p_all "slower: each window differs from the recombined composite in exactly one segment"
        challenges ~f:(fun c -> List.length c = 1);
      width_claim "slower: no segment is challenged by more than two windows" ~width:2 challenges
  | [] ->
      p "slower: the crown is the recombined composite" false;
      p "slower: each window differs from the recombined composite in exactly one segment" false;
      p "slower: no segment is challenged by more than two windows" false);
  let near =
    search ~tag:"near" ~single:(fun n -> 100. *. Float.int_pow 1.003 n) ~composite:faster ()
  in
  let r = near.report in
  p "near: singles 0.3% apart reach the playoff" (r.Autotune.fiss_sketch_playoff_timed >= 1);
  let labels = List.map near.composite_ms ~f:fst in
  let challenges =
    match labels with
    | [] -> []
    | _ ->
        List.zip_exn (List.drop_last_exn labels) (List.tl_exn labels)
        |> List.map ~f:(fun (incumbent, window) -> changed incumbent window)
  in
  width_claim "near: only the single within the margin plays, one per segment" ~width:1 challenges;
  let spread =
    search ~tag:"spread" ~single:(fun n -> 100. *. Float.int_pow 1.01 n) ~composite:faster ()
  in
  let r = spread.report in
  p "spread: the coarse composite was timed" (Poly.equal r.Autotune.fiss_sketch_composite `Timed);
  p "spread: singles 1% apart leave the playoff nothing to time"
    (r.Autotune.fiss_sketch_playoff_timed = 0 && List.length spread.composite_ms = 1);
  let wide =
    search ~margin:0.015 ~tag:"wide"
      ~single:(fun n -> 100. *. Float.int_pow 1.01 n)
      ~composite:faster ()
  in
  let r = wide.report in
  p "wide: the same singles as spread, so only the margin differs"
    (List.equal String.equal
       (List.filter wide.measured ~f:is_single)
       (List.filter spread.measured ~f:is_single));
  (* The recombined composite holds each segment's best single, so its runner-up is the one
     contender a segment has. *)
  p "wide: a 1.5% margin lets each segment's runner-up 1% behind reach the playoff"
    (r.Autotune.fiss_sketch_playoff_timed
    = List.length (Fissioned_chain.singles_per_segment wide.measured));
  let labels = List.map wide.composite_ms ~f:fst in
  let challenges =
    match labels with
    | [] -> []
    | _ ->
        List.zip_exn (List.drop_last_exn labels) (List.tl_exn labels)
        |> List.map ~f:(fun (incumbent, window) -> changed incumbent window)
  in
  width_claim "wide: only the single within the wider margin plays, one per segment" ~width:1
    challenges

(* gh-ocannl-1259: the playoff's width is a setting, and 0 is off. [ties] is the reference: its
   composite windows are the recombined composite and then exactly its playoff windows (claimed
   above), so dropping every composite after the first leaves what a search without the playoff
   times. *)
let () =
  let without_playoff (o : observed) =
    match o.composite_ms with
    | [] -> o.measured
    | _ :: playoff_windows ->
        let windows = List.map playoff_windows ~f:fst in
        List.filter o.measured ~f:(fun label -> not (List.mem windows label ~equal:String.equal))
  in
  let off = search ~width:0 ~tag:"off" ~single:(fun _ -> 100.) ~composite:faster () in
  let r = off.report in
  p "off: the reference search played windows a width-0 search must drop"
    (ties.report.Autotune.fiss_sketch_playoff_timed >= 1);
  p "off: width 0 times no playoff window"
    (r.Autotune.fiss_sketch_playoff_timed = 0 && r.Autotune.fiss_sketch_playoff_swaps = 0);
  p "off: width 0 times exactly the reference's candidates outside its playoff, in order"
    (List.equal String.equal off.measured (without_playoff ties));
  p_none "off: no timing decision is in the playoff phase" off.phases
    ~f:(Option.equal String.equal (Some "playoff"));
  (match ties.composite_ms with
  | (recombined, _) :: _ ->
      p "off: the crown is the recombined composite" (String.equal r.Autotune.best_label recombined)
  | [] -> p "off: the crown is the recombined composite" false);
  let one = search ~width:1 ~tag:"one" ~single:(fun _ -> 100.) ~composite:faster () in
  let r = one.report in
  p "one: width 1 still plays" (r.Autotune.fiss_sketch_playoff_timed >= 1);
  p "one: width 1 plays fewer windows than width 2"
    (r.Autotune.fiss_sketch_playoff_timed < ties.report.Autotune.fiss_sketch_playoff_timed);
  let labels = List.map one.composite_ms ~f:fst in
  let challenges =
    match labels with
    | [] -> []
    | _ ->
        List.zip_exn (List.drop_last_exn labels) (List.tl_exn labels)
        |> List.map ~f:(fun (incumbent, window) -> changed incumbent window)
  in
  width_claim "one: no segment is challenged by more than one window" ~width:1 challenges

(* gh-ocannl-1199: the decision trace carries the playoff phase, and observing it moves nothing. *)
let () =
  let traced = ties in
  let quiet = search ~trace:false ~tag:"quiet" ~single:(fun _ -> 100.) ~composite:faster () in
  let in_phase name = List.count traced.phases ~f:(Option.equal String.equal (Some name)) in
  Stdio.eprintf "trace (not part of the golden): %s\n%!"
    (String.concat ~sep:" " (List.map traced.phases ~f:(Option.value ~default:"-")));
  p "trace: one decision per playoff window says phase playoff"
    (traced.report.Autotune.fiss_sketch_playoff_timed >= 1
    && in_phase "playoff" = traced.report.Autotune.fiss_sketch_playoff_timed);
  p_empty "trace: an unobserved seam reports nothing" ~over:traced.phases quiet.phases;
  p "trace: the same windows, crown and time with the seam observed and unobserved"
    (List.equal Poly.equal traced.composite_ms quiet.composite_ms
    && String.equal traced.report.Autotune.best_label quiet.report.Autotune.best_label
    && Float.equal traced.report.Autotune.best_ms quiet.report.Autotune.best_ms);
  (* gh-ocannl-1263: the search counts its own calls through [time_routine]'s [on_call], apart from
     the domain observer the trace uses -- so the two agree, and the count is there unobserved. *)
  p_all "trace: every traced call is one of the search's own, tagged" traced.calls ~f:(fun c ->
      c.Autotune.tagged);
  p "trace: the report counts exactly the traced calls by settle and admission"
    (Poly.equal traced.report.Autotune.timing_decisions (tally traced.calls));
  p "trace: an unobserved search counts as many calls"
    (counted quiet.report = List.length traced.calls)

(* The untuned control under a scoped [~log:true]: the logged search times everything the unlogged
   [ties] did, in the same phases, then the control once more with no phase. Its window is real (the
   measurement seam scripts candidates only), so it moves no crown. *)
let check_search_streams () =
  p "streams: the ambient config leaves both diagnostic streams off" (streams_off ());
  let logged, lines =
    Stderr_capture.lines (fun () ->
        search ~log:true ~progress:true ~tag:"logged" ~single:(fun _ -> 100.) ~composite:faster ())
  in
  Stdio.eprintf "logged trace (not part of the golden): %s\n%!"
    (String.concat ~sep:" " (List.map logged.phases ~f:(Option.value ~default:"-")));
  p "log: the logged search adds exactly one decision, last and phase-less (the untuned control)"
    (List.equal (Option.equal String.equal) logged.phases (ties.phases @ [ None ]));
  p "log: the report's counts leave out the untuned control, the one untagged call"
    (List.count logged.calls ~f:(fun c -> not c.Autotune.tagged) = 1
    && (not (List.last_exn logged.calls).Autotune.tagged)
    && Poly.equal logged.report.Autotune.timing_decisions
         (tally (List.filter logged.calls ~f:(fun c -> c.Autotune.tagged))));
  p "log: the same windows, crown and time with the control on and off"
    (List.equal Poly.equal logged.composite_ms ties.composite_ms
    && String.equal logged.report.Autotune.best_label ties.report.Autotune.best_label
    && Float.equal logged.report.Autotune.best_ms ties.report.Autotune.best_ms);
  p "log: the scoped search wrote autotune: diagnostics"
    (List.exists lines ~f:(String.is_prefix ~prefix:"autotune: "));
  p "progress: the scoped search wrote one search_start and one search_done"
    (progress_lines lines [ "event=search_start" ] = 1
    && progress_lines lines [ "event=search_done" ] = 1);
  p "progress: the untuned control, under both overrides, wrote its stage line once"
    (progress_lines lines [ "event=stage"; "stage=untuned_control" ] = 1);
  p "streams: both overrides end with the search" (streams_off ())

(* [Train.tune_placements]' [?log] and [?progress] cover the whole call: its own arm lines (no
   longer a config read of their own) and, by inheritance, both arms' searches. Every window is
   scripted alike: nothing here is about the ranking. *)
let check_placement_streams () =
  let pa = Fissioned_chain.matrix ~label:"pa" ~modulus:11 ~offset:0. ~stride:0.125 in
  let pb = Fissioned_chain.matrix ~label:"pb" ~modulus:7 ~offset:(-3.) ~stride:1. in
  let%op pc = pa * pb in
  let comp = Train.forward pc in
  let ((), _), lines =
    Stderr_capture.lines (fun () ->
        Scripted_search.scripted
          ~measure:(fun _ -> 1.)
          (fun () ->
            let ctx, _routine =
              Train.tune_placements ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:"" ~log:true
                ~progress:true (Context.cpu ()) pc comp Ir.Indexing.Empty
            in
            Context.release ctx))
  in
  let arm_line arm =
    List.exists lines ~f:(String.is_prefix ~prefix:("tune_placements: arm " ^ arm ^ " "))
  in
  p "tune_placements: ~log reached its own arm lines, for both arms" (arm_line "A" && arm_line "B");
  p "tune_placements: ~progress framed both arms" (progress_lines lines [ "event=arm_start" ] = 2);
  p "tune_placements: both arm searches inherited both overrides (an untuned-control stage each)"
    (progress_lines lines [ "event=search_done" ] = 2
    && progress_lines lines [ "event=stage"; "stage=untuned_control" ] = 2);
  p "streams: both overrides end with the tune_placements call" (streams_off ())

(* Give just the two captured calls a quiet enclosing scope. Even when trace parity turns both
   streams on, their lines must come from the overrides and both switches must be restored. *)
let () =
  Autotune.with_streams ~log:false ~progress:false @@ fun () ->
  check_search_streams ();
  check_placement_streams ()

(* gh-ocannl-1665: the playoff's near ties are decided in shared windows. The composites' times are
   scripted by what each holds, relative to the recombined composite [R], the first composite timed:
   an alternate choice at the first keyed segment costs 0.2 ms (it is slower), at the second it
   saves 0.3 ms (faster), at any other 3 ms, around R's 10 ms -- so the true best is R with its
   second segment swapped, at 9.7 ms. R's FIRST window reads 0.5 ms slow, a contended window; its
   later ones read true. The singles tie, as in [ties], so every segment sends two alternates.

   With the finals off ([autotune_finals_margin=0]) the playoff compares each alternate's reading
   with R's contended one, the old comparison: the first segment's slower alternate (10.2 ms)
   replaces R (10.5 ms), the second segment's alternates are then built on it, and the true best is
   never timed, so nothing after the playoff can crown it. With the default margin every alternate
   reads within it of its incumbent, so each is decided by a finals of the two -- the palindrome of
   the two, faster first reading first: R wins its rematch against the first segment's alternates,
   and the true best wins its own against R and is crowned. In [refused] every finals window of R is
   refused (a reading that is not finite), so its finals are inconclusive and the readings decide,
   as with the finals off; those refusals count neither as candidate refusals nor as playoff
   windows. *)
let () =
  let search ?(refuse_r_finals = false) ?(lucky_r = false) ?kept ?beam_width ?cache_dir
      ~finals_margin ~tag () =
    let r = ref None and window_index = Scripted_search.window_index () and calls = ref [] in
    let composite (w : Scripted_search.window) =
      let k = window_index w in
      if Option.is_none !r then r := Some w.label;
      let r = Option.value_exn !r in
      if String.equal w.label r then
        if k = 0 then if lucky_r then 9.5 else 10.5
        else if refuse_r_finals then Float.nan
        else match kept with Some beam_ms when k > 8 -> beam_ms | _ -> 10.
      else
        let r = entries r and e = entries w.label in
        if List.length r <> List.length e then 1000.
        else
          List.foldi (List.zip_exn r e) ~init:10. ~f:(fun i acc (x, y) ->
              if String.equal x y then acc
              else
                acc
                +.
                match i with
                | 0 -> 0.2
                | 1 -> if Option.is_some kept then 0.3 else -0.3
                | _ -> 3.)
    in
    let settings =
      Option.value_map finals_margin ~default:[] ~f:(fun m -> [ ("autotune_finals_margin", m) ])
    in
    let (o : Scripted_search.observed) =
      Autotune.with_timing_call_observer
        (fun c -> calls := c :: !calls)
        (fun () ->
          Scripted_search.search ~settings ?beam_width ?cache_dir ~log:false ~tag
            ~measure:(fun w ->
              if is_single w.label then 100.
              else if is_composite w.label then composite w
              else 1000.)
            (Fissioned_chain.chain ()))
    in
    let rep = o.report in
    Stdio.eprintf
      "%s (not part of the golden): playoff timed %d swaps %d finals %d (%d windows, %d admitted), \
       crown %s %.2f ms\n\
       measured: %s\n\
       %!"
      tag rep.Autotune.fiss_sketch_playoff_timed rep.fiss_sketch_playoff_swaps
      rep.fiss_sketch_playoff_finals rep.fiss_sketch_playoff_finals_timed
      rep.fiss_sketch_playoff_finals_admitted rep.best_label rep.best_ms
      (String.concat ~sep:"; " o.measured);
    let phases = List.rev_map !calls ~f:(fun c -> c.Autotune.decision.phase) in
    (o, Option.value_exn !r, phases)
  in
  (* The true best's shape: R's choice at the first segment, another at the second. *)
  let true_best ~r label = is_composite label && List.equal Int.equal (changed r label) [ 1 ] in
  (* R loses both ordinary places to the first segment's 10.2 alternates. The second segment's 10.3
     alternates also undercut R's first reading, outside the beam. *)
  let kept_dir = "autotune_cache_playoff_kept" in
  Scripted_search.clear_cache_dir kept_dir;
  let kept, r_kept, _ = search ~kept:10. ~cache_dir:kept_dir ~finals_margin:None ~tag:"kept" () in
  let k = kept.report in
  p "kept: four playoff finals keep R and the beam finals crown it at its search reading"
    (k.Autotune.fiss_sketch_playoff_finals = 4
    && k.fiss_sketch_playoff_swaps = 0 && String.equal k.best_label r_kept
    && Float.equal k.best_ms 10.5
    && Poly.equal k.finals_outcome Autotune.Finals_swapped);
  p "kept: the two ordinary places remain and R adds exactly two windows"
    (k.finals_playoff_extra && k.finals_timed = 6 && k.finals_admitted = 6
    &&
    match k.finals with
    | [ x; y; r ] ->
        Float.equal x.contender_search_ms 10.2
        && Float.equal y.contender_search_ms 10.2
        && (not (String.equal x.contender_label y.contender_label))
        && String.equal r.contender_label r_kept
        && Option.equal Float.equal r.contender_finals_ms (Some 10.)
        && List.equal String.equal
             (List.rev kept.measured |> Fn.flip List.take 6)
             [
               x.contender_label;
               y.contender_label;
               r_kept;
               r_kept;
               y.contender_label;
               x.contender_label;
             ]
    | _ -> false);
  (* R's first eight re-timings are the four playoff palindromes. A lucky run there earns a place,
     but a slower reading in the shared beam windows loses it. *)
  let slower, _, _ = search ~kept:10.4 ~finals_margin:None ~tag:"kept slower" () in
  let slow = slower.report in
  p "kept slower: R earns the extra place but loses to the ordinary head"
    (slow.Autotune.fiss_sketch_playoff_finals = 4
    && slow.fiss_sketch_playoff_swaps = 0
    && slow.finals_playoff_extra && Float.equal slow.best_ms 10.2
    && Poly.equal slow.finals_outcome Autotune.Finals_kept
    && Option.exists (List.last slow.finals) ~f:(fun c ->
        Option.equal Float.equal c.contender_finals_ms (Some 10.4)));
  let one, _, _ = search ~kept:10. ~beam_width:1 ~finals_margin:None ~tag:"kept singleton" () in
  p "kept singleton: the playoff cannot start a new four-window beam finals"
    (one.report.Autotune.fiss_sketch_playoff_finals = 4
    && one.report.finals_timed = 0
    && not one.report.finals_playoff_extra);
  let off, r_off, _ = search ~finals_margin:(Some "0") ~tag:"contended off" () in
  let on, r_on, phases_on = search ~finals_margin:None ~tag:"contended on" () in
  let refused, r_refused, _ =
    search ~refuse_r_finals:true ~finals_margin:None ~tag:"contended refused" ()
  in
  let crown (o : Scripted_search.observed) = o.report.Autotune.best_label in
  p "contended: the three searches recombined the same composite"
    (String.equal r_off r_on && String.equal r_off r_refused);
  p "contended: the singles tie, so every segment sends two alternates"
    (off.report.Autotune.fiss_sketch_playoff_timed
    = 2 * List.length (Fissioned_chain.singles_per_segment off.measured));
  (* The flaw: an alternate's reading against the incumbent's from an earlier window. *)
  p "off: no playoff finals ran" (off.report.Autotune.fiss_sketch_playoff_finals = 0);
  p "off: the first segment's slower alternate replaced R, read against R's contended window"
    (match changed r_off (crown off) with 0 :: _ -> true | _ -> false);
  p_none "off: the true best was never timed" off.measured ~f:(true_best ~r:r_off);
  (* The fix. *)
  p "on: every playoff alternate was a near tie, decided by a finals of the two"
    (on.report.Autotune.fiss_sketch_playoff_finals >= 1
    && on.report.Autotune.fiss_sketch_playoff_finals = on.report.Autotune.fiss_sketch_playoff_timed
    );
  p "on: four windows per finals, all admitted"
    (on.report.Autotune.fiss_sketch_playoff_finals_timed
     = 4 * on.report.Autotune.fiss_sketch_playoff_finals
    && on.report.Autotune.fiss_sketch_playoff_finals_admitted
       = on.report.Autotune.fiss_sketch_playoff_finals_timed);
  (match List.filter on.measured ~f:is_composite with
  | first :: alternate :: rest ->
      p "on: the first finals is the palindrome of the alternate and R, faster first reading first"
        (String.equal first r_on
        && List.equal String.equal (List.take rest 4) [ alternate; r_on; r_on; alternate ])
  | _ ->
      p "on: the first finals is the palindrome of the alternate and R, faster first reading first"
        false);
  p "on: only the true best replaced R" (on.report.Autotune.fiss_sketch_playoff_swaps = 1);
  p "on: the playoff winner already in the beam takes no extra place"
    ((not on.report.Autotune.finals_playoff_extra) && on.report.finals_timed = 4);
  p "on: the true best is crowned" (true_best ~r:r_on (crown on));
  p "on: the playoff's finals windows are not candidate timings or playoff windows"
    (on.report.Autotune.candidates_timed = off.report.Autotune.candidates_timed
    && on.report.Autotune.fiss_sketch_playoff_timed = off.report.Autotune.fiss_sketch_playoff_timed
    );
  p "on: every playoff window and playoff finals window is in the playoff phase"
    (List.count phases_on ~f:(Option.equal String.equal (Some "playoff"))
    = on.report.Autotune.fiss_sketch_playoff_timed
      + on.report.Autotune.fiss_sketch_playoff_finals_timed);
  (* An inconclusive finals. *)
  p "refused: R's finals windows were refused, the alternates' admitted"
    (refused.report.Autotune.fiss_sketch_playoff_finals >= 1
    && refused.report.Autotune.fiss_sketch_playoff_finals_admitted
       < refused.report.Autotune.fiss_sketch_playoff_finals_timed);
  p "refused: the readings decided R's inconclusive finals, so its first segment was swapped as off"
    (match changed r_refused (crown refused) with 0 :: _ -> true | _ -> false);
  p "refused: the finals' refusals are not the search's"
    (refused.report.Autotune.timings_contended = off.report.Autotune.timings_contended
    && refused.report.Autotune.timings_unreadable = off.report.Autotune.timings_unreadable);
  (* gh-ocannl-1725: a fissioned crown whose search reading sits above a reading the playoff ranked,
     explained by the record the report carries -- on the search, and on its replay. R's first
     window reads 9.5 ms, lucky, below the true best's 9.7 ms; its later windows read its true 10
     ms. The playoff's finals keep R against the first segment's alternates and swap the true best
     in at the second, and later keep it on a tie. Every playoff window enters the beam by its
     search reading, so the beam's head is still R. The beam finals then re-time R against the true
     best and crown the true best at its search reading, 9.7 ms, above R's 9.5 -- which the finals
     record explains ([Autotune.finals_outranked]), so the claim "every candidate's search reading
     is no faster than the crown's, or was outranked" holds for a fissioned crown the playoff
     swapped in, with no record of the playoff's own. The search stores its entry; a replay of it
     carries the same record and explains its own times, and the same entry stripped of the record
     -- the shape of an entry written before the record existed -- replays as finals that did not
     run, leaving R's reading unexplained. *)
  let cache_dir = "autotune_cache_playoff_lucky" in
  Scripted_search.clear_cache_dir cache_dir;
  let lucky, r_lucky, _ =
    search ~lucky_r:true ~cache_dir ~finals_margin:None ~tag:"contended lucky" ()
  in
  (* Every candidate's search reading: its first admitted window, the one the beam ranked it by. A
     later window of the same label is a finals window. *)
  let search_readings (o : Scripted_search.observed) =
    List.fold o.windows ~init:[] ~f:(fun acc ((w : Scripted_search.window), ms) ->
        if List.Assoc.mem acc ~equal:String.equal w.label then acc else (w.label, ms) :: acc)
    |> List.rev
  in
  let readings = search_readings lucky in
  let r_ms = List.Assoc.find readings ~equal:String.equal r_lucky in
  (* Seed-only ([~rounds:0]), so no rejected round's band applies. *)
  let explained (r : Autotune.report) ms =
    Float.(r.Autotune.best_ms <= ms) || Autotune.finals_outranked r ~search_ms:ms
  in
  let unrecorded (r : Autotune.report) =
    {
      r with
      Autotune.finals_outcome = Autotune.Finals_not_run;
      finals = [];
      finals_playoff_extra = false;
    }
  in
  p_all "kept: the record explains every undercut, including both evicted alternates"
    (search_readings kept) ~f:(fun (_, ms) -> explained k ms);
  let unmarked = { k with finals_playoff_extra = false } in
  p "kept: only an extra winner explains an evicted 10.3 reading"
    (Autotune.finals_outranked k ~search_ms:10.3
    && (not (Autotune.finals_outranked unmarked ~search_ms:10.3))
    && Autotune.finals_outranked unmarked ~search_ms:10.2
    && (not (Autotune.finals_outranked k ~search_ms:10.1))
    && not (Autotune.finals_outranked k ~search_ms:10.6));
  p "kept: a tied ordinary finalist or a cleared crown invalidates the indirect explanation"
    (match k.finals with
    | first :: rest ->
        let tied = { k with finals = { first with contender_finals_ms = Some 10. } :: rest } in
        (not (Autotune.finals_outranked tied ~search_ms:10.3))
        && not (Autotune.finals_outranked { k with best_ms = Float.infinity } ~search_ms:10.3)
    | [] -> false);
  let old =
    Ir.Schedule_cache.finals_record_of_sexp
      (Sexp.List
         [ List [ Atom "outcome"; Atom "Finals_kept" ]; List [ Atom "contenders"; List [] ] ])
  in
  p "legacy finals record: no playoff place before the marker" (not old.playoff_extra);
  p "lucky: R's first window is the fastest search reading"
    (Option.exists r_ms ~f:(fun r_ms ->
         Float.equal r_ms 9.5 && List.for_all readings ~f:(fun (_, ms) -> Float.(ms >= r_ms))));
  p "lucky: the playoff swapped only the true best in, and the beam finals crowned it over R"
    (lucky.report.Autotune.fiss_sketch_playoff_swaps = 1
    && true_best ~r:r_lucky (crown lucky)
    && Poly.equal lucky.report.Autotune.finals_outcome Autotune.Finals_swapped
    && Float.equal lucky.report.Autotune.best_ms 9.7);
  p_all
    "lucky: every candidate's search reading is no faster than the crown's, or was outranked in \
     the beam finals"
    readings ~f:(fun (_, ms) -> explained lucky.report ms);
  p "lucky control: without the finals record, R's reading under the crown's is unexplained"
    (Option.exists r_ms ~f:(fun r_ms -> not (explained (unrecorded lucky.report) r_ms)));
  p "lucky: the ranked 9.7 beats the extra 9.7 on the finals tie"
    (lucky.report.Autotune.finals_playoff_extra && lucky.report.finals_timed = 6
    &&
    match lucky.report.finals with
    | [ _; ranked; extra ] ->
        String.equal ranked.contender_label (crown lucky)
        && (not (String.equal extra.contender_label (crown lucky)))
        && Option.equal Float.equal extra.contender_finals_ms ranked.contender_finals_ms
    | _ -> false);
  let replay ?(cache_dir = cache_dir) ~tag () =
    Scripted_search.search ~cache_dir ~log:false ~tag
      ~measure:(fun _ -> 1000.)
      (Fissioned_chain.chain ())
  in
  let replayed (o : Scripted_search.observed) =
    match o.report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false
  in
  let warm_kept = replay ~cache_dir:kept_dir ~tag:"kept replay" () in
  Cache_plant.unless_unkeyed_or_refused ~identity:warm_kept.identity (kept.ios @ warm_kept.ios)
    "kept replay: the stored extra winner explains both ranked and evicted readings"
    (replayed warm_kept && warm_kept.report.Autotune.finals_playoff_extra
   && warm_kept.report.finals_timed = 0
    && Float.equal warm_kept.report.best_ms k.best_ms
    && List.equal Ir.Schedule_cache.equal_finals_contender warm_kept.report.finals k.finals
    && Autotune.finals_outranked warm_kept.report ~search_ms:10.2
    && Autotune.finals_outranked warm_kept.report ~search_ms:10.3);
  let warm = replay ~tag:"contended lucky replay" () in
  Cache_plant.unless_unkeyed_or_refused ~identity:warm.identity (lucky.ios @ warm.ios)
    "lucky replay: the replay carries the storing search's finals and times, and explains them"
    (replayed warm
    && Bool.equal warm.report.Autotune.finals_playoff_extra
         lucky.report.Autotune.finals_playoff_extra
    && Poly.equal warm.report.Autotune.finals_outcome lucky.report.Autotune.finals_outcome
    && List.equal Ir.Schedule_cache.equal_finals_contender warm.report.Autotune.finals
         lucky.report.Autotune.finals
    && Float.equal warm.report.Autotune.best_ms lucky.report.Autotune.best_ms
    && warm.report.Autotune.finals_timed = 0
    && List.for_all readings ~f:(fun (_, ms) -> explained warm.report ms));
  (* The stored entry, re-stored without its record. *)
  let stored_key =
    List.find_map lucky.ios ~f:(fun (io : Ir.Schedule_cache.cache_io) ->
        match io.op with
        | Ir.Schedule_cache.Store when Option.is_none io.refusal -> Some io.key
        | _ -> None)
  in
  let stripped, strip_ios =
    Ir.Schedule_cache.recording_cache_io (fun () ->
        Option.bind stored_key ~f:(fun key ->
            Option.map (Ir.Schedule_cache.lookup ~dir:cache_dir ~key:(Some key)) ~f:(fun entry ->
                Ir.Schedule_cache.store ~dir:cache_dir ~key:(Some key) { entry with finals = None };
                Option.is_some entry.Ir.Schedule_cache.finals)))
  in
  let legacy = replay ~tag:"contended lucky legacy replay" () in
  Cache_plant.unless_unkeyed_or_refused ~identity:legacy.identity
    (lucky.ios @ strip_ios @ legacy.ios)
    "lucky legacy: an entry without the record replays as finals that did not run, leaving R's \
     reading unexplained"
    (Option.equal Bool.equal stripped (Some true)
    && replayed legacy
    && Poly.equal legacy.report.Autotune.finals_outcome Autotune.Finals_not_run
    && List.is_empty legacy.report.Autotune.finals
    && Option.exists r_ms ~f:(fun r_ms -> not (explained legacy.report r_ms)))

(* With an empty start, the first key's bare singles tie. The second key's first staffed single is
   R. The first key challenges it twice under the new backdrop. *)
let () =
  let original = ref None and labels = ref [] in
  let measure (w : Scripted_search.window) =
    match !original with
    | Some r when String.equal r.Scripted_search.digest w.digest ->
        labels := w.label :: !labels;
        10.
    | _ when Fissioned_chain.is_staffed w.label ->
        if Option.is_none !original then original := Some w;
        10.5
    | _ when is_composite w.label -> 10.2
    | _ when is_single w.label -> 100.
    | _ -> 1000.
  in
  let o =
    Autotune.Seam.with_value Autotune.on_staffed_start (fun ~menu:_ _ -> []) @@ fun () ->
    Scripted_search.search
      ~settings:[ ("autotune_staffed_singles", "true") ]
      ~log:false ~tag:"kept staffed" ~measure (Fissioned_chain.chain ())
  in
  let r = o.report in
  p "staffed: the evicted incumbent is crowned under its original single label"
    (r.Autotune.finals_playoff_extra && r.fiss_sketch_playoff_finals = 2
   && r.fiss_sketch_playoff_swaps = 0 && Float.equal r.best_ms 10.5
    && Option.exists !original ~f:(fun w -> String.equal r.best_label w.label));
  p "staffed: both playoff contests use the composite label and only beam finals use the single"
    (match !labels with
    | [ b; a; x; y; z; t ] ->
        String.equal b r.best_label && String.equal a b && is_composite x && String.equal x y
        && String.equal y z && String.equal z t
    | _ -> false)
