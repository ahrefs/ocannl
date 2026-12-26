(* gh-ocannl-1138: staffed singles. A per-segment sketch single used to be timed as the whole
   routine with every other segment on its untuned preset, a backdrop several times the composite
   the single would join, so a search's best stayed flat until the recombination composites it timed
   last. With config [autotune_staffed_singles] the search sweeps the keyed segments one at a time,
   each single staffed with the running composite's choice for every other key, and after a key's
   sweep its fastest single joins the composite.

   The ranking is the test's: every admitted window is scripted through
   [Autotune.on_candidate_measured] (gh-ocannl-1027), the windows opted out of host contention
   ([with_uncontended_test_windows], gh-ocannl-1156). The script is ADDITIVE, the model the sweep is
   built for: a per-segment candidate measures the sum of its scheduled segments' costs plus a
   preset's cost for each keyed segment it leaves alone, a segment's cost a function of its label
   entry ([params @key]); every other candidate measures far slower, so the crown is a per-segment
   one by construction. The searches run over [Fissioned_chain]'s two-matmul chain on its small
   menu, so the chain keys two segments with three or more singles each ([menu_claim]); on cc no
   seeded untuned plan exists, so the running composite starts empty unless [on_staffed_start] gives
   it a start.

   [off] is the reference search; [on] the same search staffed. From the script alone the test
   derives the composite each key's sweep must have been staffed with, and claims every staffed
   single carried exactly that staff; that the staffed search times the reference's singles in the
   reference's order, only their backdrops differing, and one window fewer (the reference's coarse
   composite, which the last key's winning staffed single already timed), with the playoff off in
   both so the count is the sweep's alone; that its best reaches the crown inside the seed pass,
   where the reference's stays short of it until the composite; and that the crowned routine
   computes what the untuned compile computes, bit for bit (the chain's inputs are dyadic and its
   sums exact, so no reassociation can move a bit). The crown then replays from a schedule cache,
   computing the same.

   [start] gives the composite a start: the first key's last single, scripted the fastest of its
   key, and the second key's last single, scripted the slowest. The first key's own choice is swept
   first, staffed with the second's; every slower replacement leaves it as it was; the second key's
   start choice, by then the timed composite itself, is not compiled again; and a faster single
   replaces it.

   [refused] fault-injects a refusal of the first staffed single ([on_candidate_preflight]): it is
   retried bare at once, and that bare twin is timed. [refused_all] refuses every attempt of the
   second key, staffed and bare: none is admitted, so every staffed refusal is retried bare, and the
   progress record never counts past an announced total; once a staffed single of the key is
   admitted ([refused_after]), no later refusal is retried. [slower] keeps a key whose sketches all
   lose to its preset out of the composite, and [shrunk] keeps a timed composite's outcome after a
   bare replacement. [refused_staffed] refuses only the second key's staffed attempts: their bare
   retries are timed, and the composite takes the fastest of them, the crown. [refused] and
   [refused_staffed] also run with the refusal at the compile instead of the run, through a wrapped
   driver ([compile_refused], [compile_refused_staffed]). [partial] cuts a search at its first
   admitted staffed window: the partial report already says the composite was timed.

   [ties] runs the playoff over a staffed search whose singles tie within each key: the last key's
   sweep ran inside the crowned composite already, so only the first key's alternates play.

   [contended] decides a key's join in shared windows (gh-ocannl-1698): a near tie between the key's
   fastest single and its incumbent, read in different windows, is settled by a finals of the two.

   Pinned to cc: the scripted ranking is backend-independent, and cc is always available. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let staffed_key = "autotune_staffed_singles"
let width_key = "autotune_composite_playoff_width"
let () = Fissioned_chain.small_menu ()

(* A per-segment label's entries ([params @key]), its focus and its staff apart. *)
let parts label =
  let body =
    String.chop_prefix_exn label ~prefix:"F_sketch["
    |> String.chop_suffix_exn ~suffix:"]"
    |> String.chop_prefix_if_exists ~prefix:"fine "
  in
  let entries s = if String.is_empty s then [] else String.split s ~on:',' in
  let sep = " | staff " in
  match String.substr_index body ~pattern:sep with
  | Some i ->
      (entries (String.prefix body i), entries (String.drop_prefix body (i + String.length sep)))
  | None -> (entries body, [])

let focus label = fst (parts label)
let staff label = snd (parts label)
let key_of entry = List.last_exn (String.split entry ~on:'@')
let is_sketch label = String.is_prefix label ~prefix:"F_sketch["
let is_single = Fissioned_chain.is_single
let is_composite = Fissioned_chain.is_composite
let is_staffed = Fissioned_chain.is_staffed

(* A bare single's label from a staffed one's: its focus alone. *)
let bare label = Fissioned_chain.focus label ^ if is_staffed label then "]" else ""

(* A segment's scripted cost when scheduled by [entry]: a spread of distinct values, so each key has
   one fastest single. *)
let hashed entry = 2. +. (Float.of_int (Stdlib.Hashtbl.hash entry % 1000) /. 100.)
let preset_ms = 50.
let keyed_segments = 2

let routine_ms ?(keyed = keyed_segments) ~cost label =
  if is_sketch label then
    let f, s = parts label in
    let entries = f @ s in
    List.sum (module Float) entries ~f:cost
    +. (preset_ms *. Float.of_int (keyed - List.length entries))
  else 1000.

(* An entry's label text, as [parts] reads it off a candidate label. *)
let entry_of key p =
  Autotune.fiss_sketch_label ~fine:false [ (key, p) ]
  |> String.chop_prefix_exn ~prefix:"F_sketch["
  |> String.chop_suffix_exn ~suffix:"]"

type observed = Scripted_search.observed

(* The beam finals (gh-ocannl-1635) off in every search here: the scripts tie composites, which the
   finals would re-time after the search's own windows, and the claims count the composite windows.
   The finals are [autotune_beam_finals]' subject. *)
let finals_off = ("autotune_finals_margin", "0")

(* One search under the additive script [cost]. [?staffed] and [?width] state
   [autotune_staffed_singles] and [autotune_composite_playoff_width] for this search only, and
   [~finals:true] leaves the finals at their default margin; [?start] gives the running composite
   its start; [?refuse] refuses (at pre-dispatch validation, a contained decline) every attempt
   whose label it holds for; [?offset] adds to a window's scripted reading (a contended window);
   [?tune] is the tuner, [Autotune.tune] unless a test wraps the driver. *)
let search ?(staffed = true) ?(finals = false) ?(log = false) ?(progress = false) ?keyed ?width
    ?start ?refuse ?(offset = fun _ -> 0.) ?(cache_dir = "") ?chain ?tune ~tag ~cost () =
  let qg, comp = match chain with Some c -> c | None -> Fissioned_chain.chain_with_output () in
  let current = ref "" in
  let settings =
    ((staffed_key, Bool.to_string staffed) :: (if finals then [] else [ finals_off ]))
    @ Option.value_map width ~default:[] ~f:(fun w -> [ (width_key, Int.to_string w) ])
  in
  let (o : observed) =
    Autotune.Seam.with_value Autotune.on_candidate_attempt (fun label -> current := label)
    @@ fun () ->
    Autotune.Seam.with_value Autotune.on_candidate_preflight (fun _routine ->
        match refuse with
        | Some refused when refused !current -> failwith ("injected refusal of " ^ !current)
        | Some _ | None -> ())
    @@ fun () ->
    Autotune.Seam.with_value Autotune.on_staffed_start (fun ~menu seeded ->
        match start with Some f -> f ~menu | None -> seeded)
    @@ fun () ->
    Scripted_search.search ~settings ~output:qg ~cache_dir ~log ~progress ?tune ~tag
      ~measure:(fun w -> routine_ms ?keyed ~cost w.label +. offset w)
      comp
  in
  let report = o.report in
  Stdio.eprintf
    "%s (not part of the golden): timed %d, staffed %d, fallbacks %d, playoff %d, crown %s %.2f ms\n\
     %!"
    tag report.Autotune.candidates_timed report.Autotune.fiss_sketch_staffed_timed
    report.Autotune.fiss_sketch_backdrop_fallbacks report.Autotune.fiss_sketch_playoff_timed
    report.Autotune.best_label report.Autotune.best_ms;
  o

(* The keys in sweep order, by their singles' first appearance among [measured]. *)
let keys measured =
  List.filter measured ~f:is_single
  |> List.map ~f:(fun l -> key_of (List.hd_exn (focus l)))
  |> List.fold ~init:[] ~f:(fun seen k ->
      if List.mem seen k ~equal:String.equal then seen else k :: seen)
  |> List.rev

let singles_of key measured =
  List.filter measured ~f:(fun l ->
      is_single l && String.equal (key_of (List.hd_exn (focus l))) key)

(* The fastest single of [key] under [cost], by its focus entry: within one key's sweep the backdrop
   is common to every single, so the ranking is the entries' own. *)
let fastest ~cost key measured =
  List.map (singles_of key measured) ~f:(fun l -> List.hd_exn (focus l))
  |> List.min_elt ~compare:(fun a b -> Float.compare (cost a) (cost b))

(* 1-based position of the first admitted window labeled [label]. *)
let position measured label =
  Option.map (List.findi measured ~f:(fun _ l -> String.equal l label)) ~f:(fun (i, _) -> i + 1)

let last_step (r : Autotune.report) = List.last r.Autotune.best_steps

(* --- off and on: the same search, bare and staffed --- *)

let cost = hashed
let cache_dir = "autotune_cache_staffed"

(* An earlier run's entries would turn the staffed search into a replay. *)
let () = Scripted_search.clear_cache_dir cache_dir
let chain = Fissioned_chain.chain_with_output ()
let reference = Scripted_search.untuned (fst chain) (snd chain)
let off = search ~staffed:false ~width:0 ~tag:"off" ~cost ()
let on = search ~width:0 ~cache_dir ~chain ~tag:"on" ~cost ()

let () =
  Fissioned_chain.menu_claim off.measured;
  let r = on.report in
  p_none "off: no candidate carries a staff" off.attempts ~f:is_staffed;
  p "off: the report counts no staffed window or fallback"
    (off.report.Autotune.fiss_sketch_staffed_timed = 0
    && off.report.Autotune.fiss_sketch_backdrop_fallbacks = 0);
  (match keys on.measured with
  | [ first; second ] ->
      p_all "on: the first key is swept bare (the composite starts empty)"
        (singles_of first on.measured) ~f:(fun l -> List.is_empty (staff l));
      (match fastest ~cost first on.measured with
      | Some best ->
          p_all "on: every single of the second key is staffed with the first key's fastest"
            (singles_of second on.measured) ~f:(fun l -> List.equal String.equal (staff l) [ best ])
      | None -> p "on: every single of the second key is staffed with the first key's fastest" false);
      p "on: every staffed window is counted"
        (r.Autotune.fiss_sketch_staffed_timed = List.length (singles_of second on.measured));
      (* The crown is the composite of each key's fastest. *)
      p "on: the crown is a staffed single holding each key's fastest"
        (is_staffed r.Autotune.best_label
        && List.equal String.equal
             (List.sort ~compare:String.compare
                (focus r.Autotune.best_label @ staff r.Autotune.best_label))
             (List.sort ~compare:String.compare
                (List.filter_opt
                   [ fastest ~cost first on.measured; fastest ~cost second on.measured ])))
  | ks ->
      Stdio.eprintf "on: swept keys %s\n%!" (String.concat ~sep:" " ks);
      p "on: the search swept the chain's two keys" false);
  p "on: no bare retry without a refusal" (r.Autotune.fiss_sketch_backdrop_fallbacks = 0);
  (* Candidate coverage: staffing changes a single's backdrop, never which singles are timed or in
     what order. *)
  p "on: the reference's singles, in the reference's order, only their backdrops differing"
    (List.equal String.equal
       (List.filter off.measured ~f:is_single)
       (List.map (List.filter on.measured ~f:is_single) ~f:bare));
  p "on: one window fewer than the reference, its coarse composite timed already"
    (r.Autotune.candidates_timed = off.report.Autotune.candidates_timed - 1);
  p_none "on: no composite window was timed" on.measured ~f:is_composite;
  p "on and off: the same crown time" (Float.equal r.Autotune.best_ms off.report.Autotune.best_ms);
  (* The best improves during the seeds: it reaches the crown at the crown's own window, a staffed
     single, where the reference's reaches it only at its coarse composite. *)
  let reached_at (o : observed) =
    match last_step o.report with
    | Some (n, ms) ->
        Float.equal ms o.report.Autotune.best_ms
        && Option.equal Int.equal (Some n) (position o.measured o.report.Autotune.best_label)
    | None -> false
  in
  p "on: the best reaches the crown at the crown's own window" (reached_at on);
  p "off: the best reaches the crown at the crown's own window" (reached_at off);
  p "on: the crown's window is a single of the seed pass" (is_single r.Autotune.best_label);
  p "off: the reference's crown is its coarse composite (the flat best this fixes)"
    (is_composite off.report.Autotune.best_label);
  (* Executed: the crown computes what the untuned compile does. *)
  p_all2 "on: the crowned routine computes the untuned output bit for bit" on.output reference
    ~f:Float.equal;
  let replay = search ~width:0 ~cache_dir ~chain ~tag:"replay" ~cost () in
  p "replay: the staffed crown replays from the schedule cache"
    (match replay.report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false);
  (* A replay is labeled by its saved form, so it is the schedule and the stored time that match. *)
  p "replay: the crown's schedule, at the time the search stored"
    (Poly.equal replay.report.Autotune.best_schedule r.Autotune.best_schedule
    && Float.equal replay.report.Autotune.best_ms r.Autotune.best_ms);
  p_all2 "replay: the replayed routine computes the untuned output bit for bit" replay.output
    reference ~f:Float.equal

(* --- start: a composite with a choice for each key before its sweep --- *)

let () =
  let cheap = ref "" and dear = ref "" in
  let start ~menu =
    match menu with
    | [ (k1, ps1); (k2, ps2) ] ->
        let p1 = List.last_exn ps1 and p2 = List.last_exn ps2 in
        cheap := entry_of k1 p1;
        dear := entry_of k2 p2;
        [ (k1, p1); (k2, p2) ]
    | _ -> []
  in
  let cost entry =
    if String.equal entry !cheap then 1. else if String.equal entry !dear then 20. else hashed entry
  in
  let o = search ~width:0 ~start ~tag:"start" ~cost () in
  let r = o.report in
  p "start: the seam gave both keys a choice"
    ((not (String.is_empty !cheap)) && not (String.is_empty !dear));
  match keys o.measured with
  | [ first; second ] -> (
      let firsts = singles_of first o.measured and seconds = singles_of second o.measured in
      (match firsts with
      | head :: _ ->
          p "start: the first key's own choice is swept first, staffed with the second's"
            (List.equal String.equal (focus head) [ !cheap ]
            && List.equal String.equal (staff head) [ !dear ])
      | [] -> p "start: the first key's own choice is swept first, staffed with the second's" false);
      p_all "start: every slower replacement left the first key's choice as it was" seconds
        ~f:(fun l -> List.equal String.equal (staff l) [ !cheap ]);
      p_none "start: the second key's start choice, the timed composite by then, is not timed again"
        seconds ~f:(fun l -> List.equal String.equal (focus l) [ !dear ]);
      match fastest ~cost second o.measured with
      | Some best ->
          p "start: a faster single replaced the second key's start choice"
            ((not (String.equal best !dear))
            && List.equal String.equal
                 (List.sort ~compare:String.compare
                    (focus r.Autotune.best_label @ staff r.Autotune.best_label))
                 (List.sort ~compare:String.compare [ !cheap; best ]))
      | None -> p "start: a faster single replaced the second key's start choice" false)
  | _ -> p "start: the search swept the chain's two keys" false

(* --- start_refused: the timed composite proves its staff compatible --- *)

(* As in [start], both keys start with a choice. After the first key's sweep the composite is timed,
   and the second key's own choice is that composite: reused without a compile, it proves the second
   key's staff compatible (Codex P2 on PR #1215), so its later staffed singles, all refused here,
   are not retried bare. *)
let () =
  let second = ref "" in
  let start ~menu =
    match menu with
    | [ (k1, ps1); (k2, ps2) ] ->
        second := key_of (entry_of k2 (List.last_exn ps2));
        [ (k1, List.last_exn ps1); (k2, List.last_exn ps2) ]
    | _ -> []
  in
  let refuse label =
    is_staffed label
    && String.equal (key_of (List.hd_exn (focus label))) !second
    && not (String.is_empty !second)
  in
  let o = search ~width:0 ~start ~refuse ~tag:"start_refused" ~cost () in
  let refused_attempts =
    List.count o.attempts ~f:(fun l ->
        is_staffed l && String.equal (key_of (List.hd_exn (focus l))) !second)
  in
  p "start_refused: no refusal after the reused composite is retried bare"
    (refused_attempts >= 3 && o.report.Autotune.fiss_sketch_backdrop_fallbacks = 0)

(* --- The two ways an attempt is declined: its run refused, or its compile --- *)

(* A declined staffed attempt is retried bare (gh-ocannl-1138), whichever arm of [compile_and_time]
   declined it: a run that wrote nothing ([on_candidate_preflight], [search]'s [?refuse]), or a
   compile. [`Compile] refuses through a driver wrapping [Autotune.Context_driver]: the attempt
   compiles as usual, past the search's own gates (dedup, dispatchability), and its compile is then
   answered with a contained backend rejection. The [refused] and [refused_staffed] cases run under
   both, their claims shared. *)
let compile_refusal_stage = "injected_compile_refusal"
let compile_refuse : (string -> bool) ref = ref (fun _ -> false)

module Compile_refusing_driver : module type of Autotune.Context_driver = struct
  include Scripted_search.Driver

  let compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx lowering =
    let outcome =
      Autotune.Context_driver.compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx
        lowering
    in
    match (outcome, provenance, candidate) with
    | Ok _, Ir.Schedule_outcome.Candidate, Some label when !compile_refuse label ->
        Error
          (Ir.Schedule_outcome.Classified
             {
               phase = Backend_compile;
               cause =
                 Backend_rejected
                   {
                     backend = "cc";
                     stage = compile_refusal_stage;
                     severity = Expected;
                     detail = "injected refusal of " ^ label;
                   };
               execution_effect = No_device_writes;
             })
    | _ -> outcome
end

module Compile_refusing = Autotune.Make (Compile_refusing_driver)

(* [tag], the claims' prefix; [declined_as], the census key the mechanism's refusal is recorded
   under, and the claim saying so. *)
type mechanism = {
  tag : string;
  refusing :
    log:bool -> refuse:(string -> bool) -> tag:string -> cost:(string -> float) -> observed;
  declined_as : string * (Ir.Schedule_outcome.rejection_key -> bool);
}

let run_refusal =
  {
    tag = "refused";
    refusing = (fun ~log ~refuse ~tag ~cost -> search ~log ~width:0 ~refuse ~tag ~cost ());
    declined_as =
      ( "the refusal is a contained pre-dispatch decline",
        function
        | Ir.Schedule_outcome.Unclassified_key (Ir.Schedule_outcome.Preflight, _) -> true
        | _ -> false );
  }

let compile_refusal =
  {
    tag = "compile_refused";
    refusing =
      (fun ~log ~refuse ~tag ~cost ->
        compile_refuse := refuse;
        Exn.protect
          ~finally:(fun () -> compile_refuse := fun _ -> false)
          ~f:(fun () -> search ~log ~width:0 ~tune:Compile_refusing.tune ~tag ~cost ()));
    declined_as =
      ( "the refusal is the injected compile decline",
        function
        | Ir.Schedule_outcome.Backend_rejected_key (_, stage, Expected) ->
            String.equal stage compile_refusal_stage
        | _ -> false );
  }

(* --- refused: a staffed refusal is retried bare --- *)

(* The first staffed single is refused: it is retried bare at once, and that bare twin is timed. *)
let refused m =
  let claim what = m.tag ^ ": " ^ what in
  let refused = ref None in
  let refuse label =
    match !refused with
    | None when is_staffed label ->
        refused := Some label;
        true
    | Some l -> String.equal l label
    | None -> false
  in
  let o = m.refusing ~log:false ~refuse ~tag:m.tag ~cost in
  let r = o.report in
  match !refused with
  | None -> p (claim "a staffed single was refused") false
  | Some label ->
      p
        (claim "one staffed single refused, one bare retry")
        (r.Autotune.fiss_sketch_backdrop_fallbacks = 1);
      (match List.findi o.attempts ~f:(fun _ l -> String.equal l label) with
      | Some (i, _) ->
          p
            (claim "the attempt after the refusal is its bare twin")
            (Option.equal String.equal (List.nth o.attempts (i + 1)) (Some (bare label)))
      | None -> p (claim "the attempt after the refusal is its bare twin") false);
      p (claim "the bare twin was timed") (Option.is_some (position o.measured (bare label)));
      p_none (claim "the refused staffed single was never timed") o.measured ~f:(String.equal label);
      let what, declined = m.declined_as in
      p (claim what) (List.exists r.Autotune.declines ~f:(fun d -> declined d.Autotune.key))

let () = List.iter [ run_refusal; compile_refusal ] ~f:refused

(* --- refused_all: until a staffed single of the key is admitted, every refusal is retried --- *)

(* Every attempt of the second key is refused, staffed and bare: no staffed single of it is ever
   admitted, so nothing shows its staff compatible, and each staffed refusal is retried bare (Codex
   P1 on PR #1215). The search's progress record, captured, never counts an attempt past its phase's
   announced total (Codex P2 on PR #1215: the retries are attempts the seed total did not count). *)
let () =
  let second = ref None in
  (* The second key is the first one a staffed attempt focuses on. *)
  let refuse label =
    if is_staffed label && Option.is_none !second then
      second := Some (key_of (List.hd_exn (focus label)));
    is_sketch label
    && (not (is_composite label))
    && Option.exists !second ~f:(fun k -> String.equal k (key_of (List.hd_exn (focus label))))
  in
  let o, lines =
    Stderr_capture.lines (fun () ->
        search ~progress:true ~width:0 ~refuse ~tag:"refused_all" ~cost ())
  in
  let r = o.report in
  (match !second with
  | None -> p "refused_all: a staffed single was refused" false
  | Some k ->
      let ofk =
        List.filter o.attempts ~f:(fun l ->
            is_single l && String.equal (key_of (List.hd_exn (focus l))) k)
      in
      let staffed_n = List.count ofk ~f:is_staffed in
      p "refused_all: every staffed refusal was retried bare, none of them admitted"
        (staffed_n >= 3
        && r.Autotune.fiss_sketch_backdrop_fallbacks = staffed_n
        && List.count ofk ~f:(fun l -> not (is_staffed l)) = staffed_n));
  (* [tried=<k>/<total>], with [?] for a phase announced without a total. *)
  let tried =
    List.filter_map (Stderr_capture.Progress.of_lines lines) ~f:(fun line ->
        Option.bind (Stderr_capture.Progress.field line "tried") ~f:(fun v ->
            match String.split v ~on:'/' with [ k; t ] -> Some (k, t) | _ -> None))
  in
  p_all "progress: no attempt is counted past its phase's announced total" tried ~f:(fun (k, t) ->
      String.equal t "?" || Int.of_string k <= Int.of_string t)

(* --- refused_after: once a staffed single of the key is admitted, refusals are its seeds' own
   --- *)

(* The second key's first staffed single is admitted, and every later attempt of that key, staffed
   or bare, is refused: its staff is shown compatible, so no refusal is retried bare. *)
let () =
  let second = ref None and admitted = ref false in
  let refuse label =
    if not (is_staffed label) then false
    else
      let k = key_of (List.hd_exn (focus label)) in
      if Option.is_none !second then second := Some k;
      if not (Option.exists !second ~f:(String.equal k)) then false
      else if !admitted then true
      else (
        admitted := true;
        false)
  in
  let o = search ~width:0 ~refuse ~tag:"refused_after" ~cost () in
  let r = o.report in
  match !second with
  | Some k ->
      let staffed_of_k =
        List.count o.attempts ~f:(fun l ->
            is_staffed l && String.equal (key_of (List.hd_exn (focus l))) k)
      in
      p "refused_after: after an admitted staffed single, no refusal of the key is retried bare"
        (staffed_of_k >= 3 && r.Autotune.fiss_sketch_backdrop_fallbacks = 0)
  | None -> p "refused_after: the second key was swept staffed" false

(* --- slower: a key whose every single is slower than its preset stays on it --- *)

(* The second key's sketches all cost more than its preset: the running composite, which holds the
   key on its preset and was timed whole, is that key's incumbent, so none of its singles joins
   (Codex P1 on PR #1215), by the search's own log lines. *)
let () =
  let second = ref None in
  let cost entry =
    if Option.exists !second ~f:(String.equal (key_of entry)) then preset_ms +. hashed entry
    else hashed entry
  in
  let refuse label =
    if is_staffed label && Option.is_none !second then
      second := Some (key_of (List.hd_exn (focus label)));
    false
  in
  let o, lines =
    Stderr_capture.lines (fun () -> search ~log:true ~width:0 ~refuse ~tag:"slower" ~cost ())
  in
  let staffed_lines = List.filter lines ~f:(String.is_prefix ~prefix:"autotune: staffed: ") in
  let joins k l =
    String.is_prefix l ~prefix:("autotune: staffed: segment " ^ k ^ ": ")
    && String.is_substring l ~substring:"joins the running composite"
  in
  match (keys o.measured, !second) with
  | [ first; k ], Some k' when String.equal k k' ->
      p_exists "slower: the first key joined the composite" staffed_lines ~f:(joins first);
      p_none "slower: no single of the slower key joined it" staffed_lines ~f:(joins k);
      p "slower: the crown is the first key's single, the second on its preset"
        (List.length (focus o.report.Autotune.best_label) = 1
        && (not (is_staffed o.report.Autotune.best_label))
        && String.equal (key_of (List.hd_exn (focus o.report.Autotune.best_label))) first)
  | _ -> p "slower: the search swept the chain's two keys" false

(* --- shrunk: a composite window timed stays the outcome after a bare replacement --- *)

(* Three keys: the first two are swept into a timed composite, then the third key's staffed singles
   are all refused and its bare single, the faster whole routine, replaces the composite. The
   composite window completed, so the report still says Timed (Codex P2 on PR #1215). *)
let () =
  let seen = ref [] in
  let early k = List.mem (List.take (List.rev !seen) 2) k ~equal:String.equal in
  let refuse label =
    if is_single label then (
      let k = key_of (List.hd_exn (focus label)) in
      if not (List.mem !seen k ~equal:String.equal) then seen := k :: !seen;
      is_staffed label && not (early k))
    else false
  in
  let cost entry =
    if early (key_of entry) then 40. +. (hashed entry /. 10.) else hashed entry /. 10.
  in
  let o, lines =
    Stderr_capture.lines (fun () ->
        search ~log:true ~width:0 ~keyed:3 ~refuse
          ~chain:(Fissioned_chain.chain_with_output ~third:true ())
          ~tag:"shrunk" ~cost ())
  in
  p "shrunk: three keys were swept" (List.length (keys o.measured) = 3);
  p "shrunk: the third key's bare single replaced the composite"
    (List.exists lines ~f:(fun l ->
         String.is_prefix l ~prefix:"autotune: staffed: segment "
         && String.is_substring l ~substring:"replaces the running composite"));
  p "shrunk: the report keeps the composite window it timed"
    (Poly.equal o.report.Autotune.fiss_sketch_composite `Timed)

(* --- refused_staffed: a key whose staffed singles all decline competes as a whole routine --- *)

(* Every staffed attempt of the second key is refused, none of its bare ones, so each is retried
   bare and timed. The key cannot join the running composite -- the composite holding both is the
   very code refused -- but a bare single is the composite of its key alone, a whole routine like
   the running composite, so the faster of the two carries on (Codex P1 on PR #1215). The script
   makes the second key's bare singles the faster: they replace the composite, by the search's own
   log line, and its bare retry, the fastest routine the search timed, is the crown: the retry's
   timing was admitted into what the search ranks. *)
let refused_staffed m =
  let claim what = m.tag ^ "_staffed: " ^ what in
  let second = ref None in
  let key_of_label l = key_of (List.hd_exn (focus l)) in
  (* The labels the mechanism actually refused, each once: what the retries are held to. *)
  let refused = ref [] in
  let refuse label =
    let refuses =
      is_staffed label
      &&
      let k = key_of_label label in
      if Option.is_none !second then second := Some k;
      Option.exists !second ~f:(String.equal k)
    in
    if refuses && not (List.mem !refused label ~equal:String.equal) then
      refused := label :: !refused;
    refuses
  in
  let cost entry =
    if Option.exists !second ~f:(String.equal (key_of entry)) then hashed entry /. 10.
    else hashed entry
  in
  let o, lines =
    Stderr_capture.lines (fun () -> m.refusing ~log:true ~refuse ~tag:(m.tag ^ "_staffed") ~cost)
  in
  let r = o.report in
  match !second with
  | Some k ->
      let bare_of_k l = is_single l && (not (is_staffed l)) && String.equal (key_of_label l) k in
      let sorted = List.dedup_and_sort ~compare:String.compare in
      let twins = sorted (List.map !refused ~f:bare) in
      (* Each refused label's bare twin, and only those, attempted and timed: a retry skipped drops
         its twin from both, and a fallback count over the timed ones alone would fall with it. *)
      p
        (claim "every refused staffed single was retried bare and timed")
        (List.length !refused >= 3
        && r.Autotune.fiss_sketch_backdrop_fallbacks = List.length !refused
        && List.equal String.equal twins (sorted (List.filter o.attempts ~f:bare_of_k))
        && List.equal String.equal twins (sorted (List.filter o.measured ~f:bare_of_k)));
      let replaced =
        List.filter lines ~f:(fun l ->
            String.is_prefix l ~prefix:"autotune: staffed: segment "
            && String.is_substring l ~substring:"replaces the running composite")
      in
      (match fastest ~cost k o.measured with
      | Some best ->
          (* The entry is [<params> @<key>]; the log names the key and [W_sketch[<params>]]. *)
          let params = String.prefix best (String.rindex_exn best '@' - 1) in
          p
            (claim "the key's fastest bare retry, the faster routine, replaced the composite")
            (match replaced with
            | [ line ] ->
                String.is_substring line ~substring:("segment " ^ k ^ ": ")
                && String.is_substring line ~substring:("W_sketch[" ^ params ^ "]")
            | _ -> false)
      | None ->
          p (claim "the key's fastest bare retry, the faster routine, replaced the composite") false);
      p
        (claim "the crown is that bare single")
        (Option.equal String.equal (fastest ~cost k o.measured)
           (match focus r.Autotune.best_label with
           | [ e ] when not (is_staffed r.Autotune.best_label) -> Some e
           | _ -> None))
  | None -> p (claim "the second key's staffed singles were refused") false

let () = List.iter [ run_refusal; compile_refusal ] ~f:refused_staffed

(* --- partial: a cut search reports the staffed composite it timed --- *)

(* The search is cut at the first admitted staffed window, by a callback raising after admission:
   the partial report must already say a coarse composite was timed (Codex P2 on PR #1215), as it
   does for an explicit composite's window. *)
let () =
  let report = ref None and staffed_attempt = ref false and injected = ref false in
  ignore
    ( Autotune.Seam.with_value Autotune.on_candidate_attempt (fun label ->
          staffed_attempt := is_staffed label)
    @@ fun () ->
      Scripted_search.scripted
        ~settings:[ (staffed_key, "true"); finals_off ]
        ~measure:(fun w -> routine_ms ~cost w.label)
      @@ fun () ->
      Autotune.Seam.with_value Autotune.on_candidate_timed (fun _ ~timed_so_far:_ ->
          if !staffed_attempt then (
            injected := true;
            raise Stdlib.Exit))
      @@ fun () ->
      match
        Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:"" ~log:false ~progress:false
          ~report:(fun r -> report := Some r)
          (Context.cpu ()) (Fissioned_chain.chain ()) Ir.Indexing.Empty
      with
      | ctx, _ -> Context.release ctx
      | exception Stdlib.Exit when !injected -> () );
  match !report with
  | Some r when !injected ->
      p "partial: the cut search's report says the staffed composite was timed"
        (Poly.equal r.Autotune.fiss_sketch_composite `Timed
        && r.Autotune.fiss_sketch_staffed_timed = 1
        && match r.Autotune.outcome with Autotune.Search_died _ -> true | _ -> false)
  | _ -> p "partial: the cut search's report says the staffed composite was timed" false

(* --- ties: the playoff over a staffed composite --- *)

let () =
  let cost _ = 3. in
  let o = search ~tag:"ties" ~cost () in
  let r = o.report in
  match keys o.measured with
  | [ first; second ] ->
      let playoff = List.filter o.measured ~f:is_composite in
      p "ties: the playoff timed alternates" (r.Autotune.fiss_sketch_playoff_timed >= 1);
      p "ties: every composite window is the playoff's"
        (List.length playoff = r.Autotune.fiss_sketch_playoff_timed);
      let crowned_second =
        List.find
          (focus r.Autotune.best_label @ staff r.Autotune.best_label)
          ~f:(fun e -> String.equal (key_of e) second)
      in
      p_all "ties: only the first key plays; the last key's sweep ran inside the composite" playoff
        ~f:(fun l ->
          Option.exists crowned_second ~f:(fun e -> List.mem (focus l) e ~equal:String.equal)
          && List.exists (focus l) ~f:(fun e -> String.equal (key_of e) first))
  | _ -> p "ties: the search swept the chain's two keys" false

(* gh-ocannl-1665: [ties] with the finals on. Every alternate reads the running composite's time, a
   near tie, so each is decided by a finals of the two; the running composite was timed by a staffed
   single's window, under another spec, so its finals windows recompile it as the explicit composite
   of its choices, and the tie keeps it. *)
let () =
  let off = search ~tag:"ties" ~cost:(fun _ -> 3.) () in
  let o = search ~finals:true ~tag:"ties finals" ~cost:(fun _ -> 3.) () in
  let r = o.report in
  let alternates = List.filter off.measured ~f:is_composite in
  p "ties finals: the same playoff alternates as with the finals off"
    (r.Autotune.fiss_sketch_playoff_timed >= 1
    && r.Autotune.fiss_sketch_playoff_timed = off.report.Autotune.fiss_sketch_playoff_timed);
  p "ties finals: every alternate was decided by a finals, four windows each, all admitted"
    (r.Autotune.fiss_sketch_playoff_finals = r.Autotune.fiss_sketch_playoff_timed
    && r.Autotune.fiss_sketch_playoff_finals_timed = 4 * r.Autotune.fiss_sketch_playoff_finals
    && r.Autotune.fiss_sketch_playoff_finals_admitted = r.Autotune.fiss_sketch_playoff_finals_timed
    );
  p_exists "ties finals: the running composite was re-timed as an explicit composite, no alternate"
    (List.filter o.measured ~f:is_composite) ~f:(fun l ->
      not (List.mem alternates l ~equal:String.equal));
  p "ties finals: a tie keeps the running composite" (r.Autotune.fiss_sketch_playoff_swaps = 0)

(* --- contended: a staffed join decided in shared windows (gh-ocannl-1698) --- *)

(* Both keys start with a choice, as in [start]: the first key's [a0], the fastest of its key, and
   the second key's [b0], which its sweep keeps (every other single of the second key is far
   slower). The first key's sweep times [a0] first, staffed with [b0], and that FIRST window reads
   0.3 ms slow, a contended window; its later windows read true. One other single of the first key,
   [a1], reads near [a0]: 0.2 ms slower, so [a0] stays the key's true fastest; the rest read far
   slower. A single joins by beating its incumbent, whose reading another window took.

   With the finals off ([off]) [a1]'s reading undercuts [a0]'s contended one, and [a1] joins: every
   single of the second key is staffed with it, the wrong join. With the default margin ([on]) the
   two read within it, so a finals of the two decides: the palindrome a1 a0 a0 a1 (faster first
   reading first) runs right after the first key's singles, [a0] wins it, and every single of the
   second key is staffed with [a0]. [faster] is the control on the finals' direction: [a1] reads 0.1
   ms FASTER than [a0], wins the same finals and joins. The playoff is off, so no other finals runs
   before the beam's. *)
let () =
  let run ~finals ~a1_cost ~tag =
    let a0 = ref "" and a1 = ref "" and b0 = ref "" in
    let start ~menu =
      match menu with
      | [ (k1, ps1); (k2, ps2) ] ->
          a0 := entry_of k1 (List.last_exn ps1);
          a1 := entry_of k1 (List.hd_exn ps1);
          b0 := entry_of k2 (List.last_exn ps2);
          [ (k1, List.last_exn ps1); (k2, List.last_exn ps2) ]
      | _ -> []
    in
    let cost entry =
      if String.equal entry !a0 then 1.
      else if String.equal entry !a1 then a1_cost
      else if String.equal entry !b0 then 5.
      else 20.
    in
    let window_index = Scripted_search.window_index () in
    let offset (w : Scripted_search.window) =
      let first = window_index w = 0 in
      if first && is_sketch w.label && List.equal String.equal (focus w.label) [ !a0 ] then 0.3
      else 0.
    in
    let o = search ~finals ~width:0 ~start ~offset ~tag ~cost () in
    let r = o.report in
    Stdio.eprintf "%s (not part of the golden): staffed finals %d (%d windows, %d admitted)\n%!" tag
      r.Autotune.staffed_finals r.Autotune.staffed_finals_timed r.Autotune.staffed_finals_admitted;
    (o, !a0, !a1, !b0)
  in
  let off, a0, a1, b0 = run ~finals:false ~a1_cost:1.2 ~tag:"contended off" in
  let on, a0', a1', b0' = run ~finals:true ~a1_cost:1.2 ~tag:"contended on" in
  let faster, a0'', a1'', _ = run ~finals:true ~a1_cost:0.9 ~tag:"contended faster" in
  p "contended: the seam gave both keys a choice, the first key a near-tie challenger"
    ((not (String.is_empty a0))
    && (not (String.is_empty a1))
    && (not (String.equal a0 a1))
    && String.equal a0 a0' && String.equal a0 a0'' && String.equal a1 a1' && String.equal a1 a1''
    && String.equal b0 b0');
  (* The singles of the key swept second, and the windows before its first one. *)
  let second_key (o : observed) =
    match keys o.measured with
    | [ first; second ] when String.equal first (key_of a0) ->
        let before =
          List.take_while o.measured ~f:(fun l ->
              not (is_single l && String.equal (key_of (List.hd_exn (focus l))) second))
        in
        Some (singles_of second o.measured, before)
    | _ -> None
  in
  let staffed_with entry (o : observed) =
    Option.exists (second_key o) ~f:(fun (seconds, _) ->
        (not (List.is_empty seconds))
        && List.for_all seconds ~f:(fun l -> List.equal String.equal (staff l) [ entry ]))
  in
  (* The flaw: [a1] read against [a0]'s contended window. *)
  p "contended off: no staffed finals ran" (off.report.Autotune.staffed_finals = 0);
  p
    "contended off: a1 joined, read against a0's contended window: the second key is staffed with \
     a1"
    (staffed_with a1 off);
  (* The fix. *)
  p "contended on: one staffed finals, four windows, all admitted"
    (on.report.Autotune.staffed_finals = 1
    && on.report.Autotune.staffed_finals_timed = 4
    && on.report.Autotune.staffed_finals_admitted = 4);
  p
    "contended on: the finals is the palindrome of a1 and a0, staffed with b0, before the second \
     key"
    (Option.exists (second_key on) ~f:(fun (_, before) ->
         let last4 = List.drop before (List.length before - 4) in
         List.length last4 = 4
         && List.equal (List.equal String.equal) (List.map last4 ~f:focus)
              [ [ a1 ]; [ a0 ]; [ a0 ]; [ a1 ] ]
         && List.for_all last4 ~f:(fun l -> List.equal String.equal (staff l) [ b0 ])));
  p "contended on: a0 won its finals and stayed: the second key is staffed with a0"
    (staffed_with a0 on);
  p "contended on: the finals' windows are not candidate or staffed windows"
    (on.report.Autotune.candidates_timed = off.report.Autotune.candidates_timed
    && on.report.Autotune.fiss_sketch_staffed_timed = off.report.Autotune.fiss_sketch_staffed_timed
    );
  (* The control: the finals decide by their readings, not for the incumbent. *)
  p "contended faster: one staffed finals" (faster.report.Autotune.staffed_finals = 1);
  p "contended faster: a1 won its finals and joined: the second key is staffed with a1"
    (staffed_with a1 faster)

(* --- heavy: the keys are swept heaviest first --- *)

(* The chain with its second product four times the rows: by the model the heavier of the two, yet
   the second enumerated, so sweeping in enumeration order would fail the order claim. The weights
   are the search's own, read off its [autotune_log] lines. *)
let () =
  let o, lines =
    Stderr_capture.lines (fun () ->
        search ~log:true ~width:0
          ~chain:(Fissioned_chain.chain_with_output ~rows:64 ())
          ~tag:"heavy" ~cost ())
  in
  let weights =
    List.filter_map lines ~f:(fun line ->
        match String.chop_prefix line ~prefix:"autotune: staffed: segment " with
        | None -> None
        | Some rest -> (
            match String.split rest ~on:' ' with
            | [ tag; "weighs"; w ] -> Option.map (Float.of_string_opt w) ~f:(fun w -> (tag, w))
            | _ -> None))
  in
  Stdio.eprintf "heavy weights (not part of the golden): %s\n%!"
    (String.concat ~sep:" " (List.map weights ~f:(fun (tag, w) -> Printf.sprintf "%s=%.3e" tag w)));
  match weights with
  | [ (_, first); (_, second) ] ->
      p "heavy: the model weighs the second enumerated key the heavier" Float.(second > first);
      let by_weight =
        List.map ~f:fst (List.stable_sort weights ~compare:(fun (_, a) (_, b) -> Float.compare b a))
      in
      p "heavy: the keys are swept heaviest first"
        (List.equal String.equal (keys o.measured) by_weight)
  | _ -> p "heavy: the search logged a weight for each of the two keys" false

(* --- split: the split-reduce sites keep a running composite too --- *)

(* Two skinny matvec accumulations, each a split-reduce site (the multi-site workload of
   [autotune_split_reduce]): the sites are swept in their cost order, each single's prelude staffed
   with the other site's block count. The script is additive over the sites a split candidate
   splits, every other candidate far slower. The inputs are dyadic, and the leg derives from their
   readers that both matvecs' sums are exact in any order, so the split's reassociation moves no
   bit. *)
let () =
  let out = 8 and red1 = 128 and red2 = 256 in
  let matrix_r red =
    Ll_test.operand ~b:[] ~o:[ out ] ~i:[ red ]
      (Ll_test.cycle ~dims:[| out; red |] ~modulus:5 ~offset:0. ~stride:0.25)
  in
  let vector_r red =
    Ll_test.operand ~b:[] ~o:[ red ] ~i:[]
      (Ll_test.cycle ~dims:[| red |] ~modulus:3 ~offset:(-0.5) ~stride:0.5)
  in
  let m1_r = matrix_r red1 and v1_r = vector_r red1 in
  let m2_r = matrix_r red2 and v2_r = vector_r red2 in
  (* The bitwise premise: [z]'s cell [o] sums both matvecs' products, [m1.(o, k) * v1.(k)] then
     [m2.(o, k) * v2.(k)], and every partial sum of the two reductions and of their sum is a sum of
     a subset of that one population -- each exact in f32, in any order, derived here. The sums run
     on cc at f32, which no tensor unit renders, so mixed signs need no sign condition. *)
  let products =
    Ll_test.reduction_cells ~out:[| out |]
      ~over:[| red1 + red2 |]
      (fun o r ->
        if r.(0) < red1 then m1_r [| o.(0); r.(0) |] *. v1_r [| r.(0) |]
        else m2_r [| o.(0); r.(0) - red1 |] *. v2_r [| r.(0) - red1 |])
  in
  p_all "split: every partial sum of every cell of z is exact in f32" products
    ~f:(Ll_test.exact_partials ~any_sign:true ~sig_bits:(Ir.Ops.significand_bits Ir.Ops.single));
  let matrix label red =
    let r = matrix_r red in
    TDSL.ndarray
      (Array.init (out * red) ~f:(fun i -> r (Ll_test.unflat ~dims:[| out; red |] i)))
      ~label:[ label ] ~input_dims:[ red ] ~output_dims:[ out ] ()
  in
  let vector label red =
    let r = vector_r red in
    TDSL.ndarray (Array.init red ~f:(fun i -> r [| i |])) ~label:[ label ] ~output_dims:[ red ] ()
  in
  let m1 = matrix "ss_m1" red1 and v1 = vector "ss_v1" red1 in
  let m2 = matrix "ss_m2" red2 and v2 = vector "ss_v2" red2 in
  let%op y1 = m1 * v1 in
  let%op y2 = m2 * v2 in
  let%op z = y1 + y2 in
  let comp =
    Train.forward z
    |> Ir.Assignments.with_requests
         [ (y1.Tensor.value, Ir.Tnode.Materialize); (y2.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let comp =
    { comp with Ir.Assignments.asgns = Ir.Assignments.Block_comment ("ss_pair", comp.asgns) }
  in
  (* [Scripted_search.untuned], spelled out: the premise's executed reference is read from the run
     in this item. *)
  let reference =
    let ctx, routine =
      Context.compile
        ~requests:[ (z.Tensor.value, Materialize); (z.Tensor.value, Observe) ]
        (Context.cpu ()) comp Ir.Indexing.Empty
    in
    let ctx = Context.run ctx routine in
    let values = Context.get_values ctx z.Tensor.value in
    Context.release ctx;
    values
  in
  p_all2 "split: the untuned output is the premise's host sums" reference
    (Array.of_list (List.map products ~f:(List.sum (module Float) ~f:Fn.id)))
    ~f:Float.equal;
  let is_split label = String.is_prefix label ~prefix:"F_split[" in
  let split_parts label =
    let body =
      String.chop_prefix_exn label ~prefix:"F_split[" |> String.chop_suffix_exn ~suffix:"]"
    in
    let entries s = if String.is_empty s then [] else String.split s ~on:',' in
    match String.substr_index body ~pattern:" | staff " with
    | Some i -> (entries (String.prefix body i), entries (String.drop_prefix body (i + 9)))
    | None -> (entries body, [])
  in
  (* A site entry without its block count: which site it splits. *)
  let site entry =
    String.split entry ~on:' '
    |> List.filter ~f:(fun w ->
        not
          (String.length w > 1
          && Char.equal w.[0] 'b'
          && String.for_all (String.drop_prefix w 1) ~f:Char.is_digit))
    |> String.concat ~sep:" "
  in
  let cost entry = hashed entry in
  let split_ms label =
    if is_split label then
      let f, s = split_parts label in
      List.sum (module Float) (f @ s) ~f:cost
      +. (preset_ms *. Float.of_int (2 - List.length (f @ s)))
    else 1000.
  in
  let (o : observed) =
    Scripted_search.search
      ~settings:[ (staffed_key, "true"); finals_off ]
      ~output:z ~log:false ~progress:false ~tag:"split"
      ~measure:(fun w -> split_ms w.label)
      comp
  in
  let measured = o.measured and output = o.output in
  let singles =
    List.filter measured ~f:(fun l -> is_split l && List.length (fst (split_parts l)) = 1)
  in
  let sites =
    List.fold singles ~init:[] ~f:(fun seen l ->
        let s = site (List.hd_exn (fst (split_parts l))) in
        if List.mem seen s ~equal:String.equal then seen else s :: seen)
    |> List.rev
  in
  let of_site s =
    List.filter singles ~f:(fun l -> String.equal (site (List.hd_exn (fst (split_parts l)))) s)
  in
  let fastest s =
    List.map (of_site s) ~f:(fun l -> List.hd_exn (fst (split_parts l)))
    |> List.min_elt ~compare:(fun a b -> Float.compare (cost a) (cost b))
  in
  match sites with
  | [ first; second ] ->
      let r = o.report in
      p_all "split: the first site is swept bare" (of_site first) ~f:(fun l ->
          List.is_empty (snd (split_parts l)));
      p_all "split: every single of the second site is staffed with the first site's fastest"
        (of_site second) ~f:(fun l ->
          Option.exists (fastest first) ~f:(fun e ->
              List.equal String.equal (snd (split_parts l)) [ e ]));
      p "split: the composite was eligible and its window counted"
        (r.Autotune.split_reduce_composite_eligible && r.Autotune.split_reduce_composite_timed);
      p_none "split: no window re-timed the composite, the last accepted staffed single"
        (List.filter measured ~f:is_split) ~f:(fun l -> List.length (fst (split_parts l)) >= 2);
      p "split: the crown is a staffed single holding each site's fastest"
        (is_split r.Autotune.best_label
        && List.equal String.equal
             (List.sort ~compare:String.compare
                (fst (split_parts r.Autotune.best_label) @ snd (split_parts r.Autotune.best_label)))
             (List.sort ~compare:String.compare (List.filter_opt [ fastest first; fastest second ]))
        );
      p_all2 "split: the crowned routine computes the untuned output bit for bit" output reference
        ~f:Float.equal
  | _ ->
      Stdio.eprintf "split: sites %s\n%!" (String.concat ~sep:"; " sites);
      p "split: the search swept the workload's two sites" false
