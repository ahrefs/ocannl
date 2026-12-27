(* gh-ocannl-1526: a search lowers its routine once, and every candidate compile reuses that
   lowering.

   Every candidate of [Autotune.tune] builds its code from the one base lowering the search
   captured; the fresh lowering each candidate compile used to make contributed only a fork of the
   lineage state, at the price of a whole lowering per candidate. The search now lowers once
   ([Context.lower_outcome]) and holds the lowering: every compile handed a lowering in the search's
   context reuses it. The searches here run over a driver that observes those calls ([Observed]:
   what the search lowered, how often it compiled the held lowering, what each compile was handed).
   What a compile is handed is the search's base code ([Context.rebase_lowering]), whichever
   lowering its lineage state comes from (gh-ocannl-3012): of the held lowering that is its own
   code, of the control's fresh lowerings and of a winner's in another lineage it is not. What this
   test holds that to:

   1. Equivalence: audited, what every compile is handed is compared with a fresh lowering of the
   routine, and the two agree in every section of [Lowering_fingerprint] -- the code, the traced
   store, every placement, the stored computations, the preference and alias sets, the companions.
   The fingerprint is checked to be non-vacuous (the lineage carries a virtual node, an inherited
   computation and an inline preference) and discriminating (a flipped placement, a dropped
   preference and a toggled traced flag each change it). 2. Isolation: the held lowering
   fingerprints the same at the end of the search as right after the base stage, codegen, links,
   refusals and duplicates of every candidate in between. 3. The saving: a search makes fewer
   analysis-cache lookups (one per fresh lowering) than it has compiled candidates; the same search
   over a driver that lowers afresh in its place makes at least as many, so the counter
   discriminates. 4. Executed parity: scripted measurements crown, in turn, each of several compiled
   candidates; the routine each such search ships takes the reference step.

   The step is [autotune_timing_state_restore]'s SGD step with momentum over a matmul, warmed by one
   step so that its lineage holds stored computations, then given an inline preference. Every value
   is exact by construction (small integers, eighths, power-of-two rates), so a step run by any
   schedule agrees with the untuned reference bitwise. The measurements are scripted; what the
   claims read is never a time. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module IDX = Train.IDX
module LL = Ir.Low_level
module FP = Lowering_fingerprint

(* What the search in progress asked of its driver. *)
type observed = {
  mutable lowerings : Context.lowering list;  (** Every lowering it made, newest first. *)
  mutable reuses : int;  (** How many compiles it put the lowering it holds, its first, to. *)
  mutable compiles : int;  (** How many compiles it handed a lowering. *)
}

let observing : observed option ref = ref None

(* The audit: called with a compile's context and the code it is handed, before the compile touches
   it. *)
let audit_hook : (Context.t -> LL.optimized -> unit) option ref = ref None

(* The control: each reuse is a fresh lowering instead, as every compile's was before
   gh-ocannl-1526. *)
let relower = ref false

module Observed : module type of Autotune.Context_driver = struct
  include Autotune.Context_driver

  (* The held lowering's program, lowered again. *)
  let again : (unit -> Context.lowering Ir.Schedule_outcome.outcome) ref =
    ref (fun () -> failwith "no lowering yet")

  let lower_outcome ?name ~provenance ?candidate ctx comp bindings =
    let lower () =
      Autotune.Context_driver.lower_outcome ?name ~provenance ?candidate ctx comp bindings
    in
    let outcome = lower () in
    (match (outcome, !observing) with
    | Ok lowering, Some o ->
        o.lowerings <- lowering :: o.lowerings;
        again := lower
    | _ -> ());
    outcome

  (* Every compile's lowering passes through here on its way to the compile, the held one
     included. *)
  let rebase_lowering ~base lowering =
    let held =
      Option.exists !observing ~f:(fun o ->
          Option.exists (List.last o.lowerings) ~f:(phys_equal lowering))
    in
    if held then Option.iter !observing ~f:(fun o -> o.reuses <- o.reuses + 1);
    let lowering =
      if held && !relower then
        match !again () with
        | Ok fresh ->
            Option.iter !observing ~f:(fun o -> o.lowerings <- fresh :: o.lowerings);
            fresh
        | Error _ -> failwith "the control's fresh lowering failed"
      else lowering
    in
    Autotune.Context_driver.rebase_lowering ~base lowering

  let compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx lowering =
    Option.iter !observing ~f:(fun o -> o.compiles <- o.compiles + 1);
    Option.iter !audit_hook ~f:(fun audit -> audit ctx (Context.lowered lowering));
    Autotune.Context_driver.compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx
      lowering
end

module Search = Autotune.Make (Observed)

let n = 16

(* One observer for the process (observers accumulate): the records of the search in progress. *)
let current_records : Autotune.compile_record list ref option ref = ref None
let on_base_compile : (unit -> unit) ref = ref (fun () -> ())
let at_stage stage (r : Autotune.compile_record) = String.equal r.compile_stage stage

let () =
  Autotune.install_compile_observer (fun r ->
      Option.iter !current_records ~f:(fun acc -> acc := r :: !acc);
      if at_stage "base_compile" r then !on_base_compile ())

let compiled_candidates records =
  List.filter records ~f:(fun (r : Autotune.compile_record) ->
      at_stage "candidate" r && String.equal r.compile_verdict "compiled")

(* The base only lowers, and logging's untuned control uses plain [compile]. All other attempts here
   go through [compile_lowered_outcome], even those deduplicated or refused. *)
let lowered_compiles records =
  List.count records ~f:(fun r -> not (at_stage "base_compile" r || at_stage "untuned_control" r))

let lookups () =
  let hits, misses = LL.analysis_cache_stats () in
  hits + misses

let () =
  Tensor.unsafe_reinitialize ();
  let x =
    TDSL.ndarray
      (Array.init (n * n)
         ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:(-3.) ~stride:1.))
      ~input_dims:[ n ] ~output_dims:[ n ] ()
  in
  let w_init =
    Array.init (n * n)
      ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:9 ~offset:(-4.) ~stride:0.125)
  in
  let w = TDSL.param ~values:w_init "w" ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op y = w * x in
  let%op loss = y ++ "...|...->... => 0" in
  let%op learning_rate = 0.0078125 in
  let comp =
    Ir.Assignments.sequence
      [ Train.grad_update loss; Train.sgd_update ~learning_rate ~momentum:0.5 loss ]
  in
  (* gh-ocannl-1724: a lineage refuses a tensor fragment compiled twice. This test's recompiles in
     one lineage exercise compiling and tuning a step its lineage already compiled, which an unowned
     copy of the program ([Ll_test.unowned_copy]) still does. *)
  let comp = Ll_test.unowned_copy comp in
  (* A lineage holding stored computations (the warm-up step's) and an inline preference. *)
  let lineage () =
    let ctx = Train.init_params (Context.auto ()) IDX.empty loss in
    let ctx, routine = Context.compile ctx comp IDX.empty in
    Context.decide_inline (Context.run ctx routine) [ y.Tensor.value ]
  in
  let read ctx = Context.get_values ctx w.Tensor.value in
  let stepped_once =
    let ctx, routine = Context.compile (lineage ()) comp IDX.empty in
    read (Context.run ctx routine)
  in
  (* The routine's own nodes, as a fresh lowering holds them: the shipped segments of two compiles
     agree on these by identity, and on the nodes their schedule minted by first occurrence. *)
  let known =
    let lowered = Context.lowered_for_decisions (lineage ()) comp IDX.empty in
    let set = Hash_set.create (module Ir.Tnode) in
    Map.iter_keys lowered.LL.traced_store ~f:(Hash_set.add set);
    Set.iter (Ir.Tnode.Placements.nodes lowered.LL.optimize_ctx.LL.placements) ~f:(Hash_set.add set);
    Hash_set.mem set
  in
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" (Context.backend_name (Context.auto ()));
  (* One search on a fresh lineage, its windows scripted by [measure]; what it did and shipped. *)
  let search ?(audit = false) ?(disabled = false) ?timing_ctx ?log ~measure tag =
    let records = ref [] and audits = ref [] and report = ref None in
    let o = { lowerings = []; reuses = 0; compiles = 0 } in
    let at_base = ref None in
    current_records := Some records;
    (on_base_compile :=
       fun () ->
         at_base := Option.map (List.last o.lowerings) ~f:(fun l -> FP.sections (Context.lowered l)));
    let ctx = lineage () in
    let lookups0 = lookups () in
    let tune () =
      Search.tune ~search:true ~beam_width:2 ~rounds:0 ~repeats:1 ~timing:Autotune.Isolated
        ~cache_dir:""
        ~report:(fun r -> report := Some r)
        ?timing_ctx ?log ctx comp IDX.empty
    in
    observing := Some o;
    relower := disabled;
    (* Each compile's lowering as it is handed over, against a lowering of the routine made then and
       there on the compile's context. *)
    if audit then
      audit_hook :=
        Some
          (fun ctx handed ->
            let fresh = Context.lowered_for_decisions ctx comp IDX.empty in
            audits := (FP.sections handed, FP.sections fresh) :: !audits);
    let (shipped_ctx, routine), _ =
      Exn.protect
        ~f:(fun () -> Scripted_search.scripted ~measure tune)
        ~finally:(fun () ->
          observing := None;
          audit_hook := None;
          relower := false)
    in
    let lookups = lookups () - lookups0 in
    current_records := None;
    (on_base_compile := fun () -> ());
    let step = read (Context.run shipped_ctx routine) in
    let shipped =
      List.map (Ll_test.reopened routine) ~f:(fun (seg : LL.optimized) -> FP.sections ~known seg)
    in
    let records = List.rev !records in
    Stdio.eprintf "%s stages: %s (not part of the golden)\n%!" tag
      (String.concat ~sep:" "
         (List.map records ~f:(fun (r : Autotune.compile_record) ->
              r.compile_stage ^ "/" ^ r.compile_verdict)));
    Stdio.eprintf
      "%s: %d compile records, %d compiled candidates, %d analysis-cache lookups, %d lowering(s), \
       %d reuses of the held one, %d compiles (not part of the golden)\n\
       %!"
      tag (List.length records)
      (List.length (compiled_candidates records))
      lookups (List.length o.lowerings) o.reuses o.compiles;
    ( records,
      o,
      List.rev !audits,
      !at_base,
      Option.value_exn ~here:[%here] !report,
      step,
      lookups,
      shipped )
  in
  let by_ordinal (w : Scripted_search.window) = Float.of_int w.ordinal in
  (* 1, 2. The audited search. *)
  let records, o, audits, at_base, _, step, _, _ =
    search ~audit:true ~measure:by_ordinal "audited"
  in
  let candidates = compiled_candidates records in
  p "audited: the search compiled at least three candidates" (List.length candidates >= 3);
  p "audited: the search lowered its routine once" (List.length o.lowerings = 1);
  (* The base stage's record keeps both halves of its cost: the lowering, and the preparation of the
     base (its canonical form, the dispatch check), which was a compile's transform before the stage
     was a lowering. Counted as present, never compared. *)
  p_exists "audited: the base stage's record times its lowering and its preparation" records
    ~f:(fun (r : Autotune.compile_record) ->
      at_stage "base_compile" r
      && Float.(r.compile_cost.Ir.Compile_cost.lower_s > 0.)
      && Float.(r.compile_cost.Ir.Compile_cost.transform_s > 0.));
  p "audited: every candidate compile reused that lowering, and the audit saw every one"
    (o.compiles >= List.length candidates
    && o.reuses = o.compiles
    && List.length audits = o.compiles);
  p_all
    "audited: what every compile was handed equals a fresh lowering of the routine, section by \
     section"
    audits ~f:(fun (r, f) ->
      let differing = FP.differing r f in
      if not (List.is_empty differing) then
        Stdio.eprintf "reuse differs from a fresh lowering in: %s\n%!"
          (String.concat ~sep:", " differing);
      List.is_empty differing);
  let held = List.hd o.lowerings in
  p "audited: the search holds its lowering" (Option.is_some held);
  Option.iter held ~f:(fun held ->
      let snapshot = Context.lowered held in
      let plc = snapshot.LL.optimize_ctx.LL.placements in
      let placed = Set.to_list (Ir.Tnode.Placements.nodes plc) in
      p_exists "the fingerprint is non-vacuous: the lineage places a node virtual" placed
        ~f:(Ir.Tnode.Placements.known_virtual plc);
      p "the fingerprint is non-vacuous: the lineage stores a computation"
        (Map.length snapshot.LL.optimize_ctx.LL.computations > 0);
      p "the fingerprint is non-vacuous: the lineage carries an inline preference"
        (not (Ir.Tnode.Request_map.is_empty (Ir.Tnode.Placements.request_map plc)));
      let base = FP.sections snapshot in
      let perturbed_opt section transform =
        List.equal String.equal (FP.differing base (FP.sections (transform snapshot))) [ section ]
      in
      p "the fingerprint discriminates a flipped placement"
        (perturbed_opt "placements" (fun copy ->
             let ctx = copy.LL.optimize_ctx in
             (* The lineage committed most entries, and a commit is final: rebuild the value with
                one virtual node placed the other way. *)
             let flipped =
               List.find_exn placed ~f:(Ir.Tnode.Placements.known_virtual ctx.placements)
             in
             let placements =
               List.fold placed ~init:Ir.Tnode.Placements.empty ~f:(fun plc tn ->
                   let mode, prov = Option.value_exn (Ir.Tnode.Placements.get ctx.placements tn) in
                   let mode = if Ir.Tnode.equal tn flipped then Ir.Tnode.On_device else mode in
                   Ir.Tnode.Placements.update plc tn mode prov)
             in
             let placements =
               match
                 Ir.Tnode.Placements.apply_requests placements
                   ~requests:
                     (Ir.Tnode.Request_map.to_list (Ir.Tnode.Placements.request_map ctx.placements))
                   ()
               with
               | Ok plc -> plc
               | Error _ -> placements
             in
             { copy with LL.optimize_ctx = { ctx with placements } }));
      p "the fingerprint discriminates a dropped inline preference"
        (perturbed_opt "placement_requests" (fun copy ->
             let ctx = copy.LL.optimize_ctx in
             let placements =
               List.fold placed ~init:Ir.Tnode.Placements.empty ~f:(fun plc tn ->
                   let mode, prov = Option.value_exn (Ir.Tnode.Placements.get ctx.placements tn) in
                   Ir.Tnode.Placements.update plc tn mode prov)
             in
             { copy with LL.optimize_ctx = { ctx with placements } }));
      p "the fingerprint discriminates a toggled traced flag"
        (perturbed_opt "traced_store" (fun copy ->
             match Map.min_elt copy.LL.traced_store with
             | None -> copy
             | Some (tn, t) ->
                 {
                   copy with
                   LL.traced_store =
                     Map.set copy.LL.traced_store ~key:tn
                       ~data:{ t with LL.read_only = not t.LL.read_only };
                 }));
      p "isolation: the held lowering is unchanged from the base stage to the end of the search"
        (Option.exists at_base ~f:(fun at_base -> List.is_empty (FP.differing at_base base))));
  p "audited: the shipped routine takes the reference step" (Poly.equal step stepped_once);
  (* 3. The saving, and its control. *)
  let records, o, _, _, _, step, lookups, _ = search ~measure:by_ordinal "reusing" in
  let candidates = compiled_candidates records in
  let check_reuse tag records o =
    pf
      "%s: every compile reused the one lowering, the winner's into the search's own context \
       included"
      tag
      (List.exists records ~f:(at_stage "winner_compile")
      && List.length o.lowerings = 1
      && o.compiles = lowered_compiles records
      && o.reuses = o.compiles)
  in
  check_reuse "reusing" records o;
  p "reusing: fewer fresh lowerings (analysis-cache lookups) than compiled candidates"
    (List.length candidates >= 3 && lookups < List.length candidates);
  p "reusing: the shipped routine takes the reference step" (Poly.equal step stepped_once);
  let logged_records, logged, _, _, _, _, _, _ = search ~log:true ~measure:by_ordinal "logged" in
  p "logged: exactly one untuned control was recorded"
    (List.count logged_records ~f:(at_stage "untuned_control") = 1);
  check_reuse "logged" logged_records logged;
  let control_records, control, _, _, _, control_step, control_lookups, _ =
    search ~disabled:true ~measure:by_ordinal "disabled"
  in
  p "control: with each reuse lowering afresh, a fresh lowering per compiled candidate"
    (List.length control.lowerings = control.reuses + 1
    && control_lookups >= List.length (compiled_candidates control_records)
    && not (List.is_empty (compiled_candidates control_records)));
  p "control: the shipped routine takes the reference step" (Poly.equal control_step stepped_once);
  (* 4. Executed parity, candidate by candidate: each crowned in turn. *)
  let labels =
    List.dedup_and_sort ~compare:String.compare
      (List.map candidates ~f:(fun (r : Autotune.compile_record) -> r.compile_attempt))
  in
  let crowned = List.take labels 4 in
  Stdio.eprintf "crowning in turn: %s (not part of the golden)\n%!" (String.concat ~sep:" " crowned);
  p "parity: at least three distinct candidates to crown" (List.length crowned >= 3);
  (* Each crowned twice, from the held lowering and from fresh ones: the kernels shipped must be the
     same segments -- covering-zero elision included on a GPU backend, which a compile through the
     as-written seam would skip. *)
  p_all
    "parity: each crowned candidate ships the segments the fresh-lowering control ships, and takes \
     the reference step"
    crowned ~f:(fun label ->
      let crown ~disabled =
        let _, _, _, _, report, step, _, shipped =
          search ~disabled
            ~measure:(fun (w : Scripted_search.window) ->
              if String.equal w.label label then 0.5 else 10. +. Float.of_int w.ordinal)
            ((if disabled then "crown (disabled) " else "crown ") ^ label)
        in
        (String.equal report.Autotune.best_label label, step, shipped)
      in
      let crowned, step, shipped = crown ~disabled:false in
      let control_crowned, control_step, control_shipped = crown ~disabled:true in
      let same_segments =
        List.length shipped = List.length control_shipped
        && List.for_all2_exn shipped control_shipped ~f:(fun a b ->
            List.is_empty (FP.differing a b))
      in
      if not same_segments then
        Stdio.eprintf
          "%s: %d shipped segment(s) from the held lowering, %d from fresh lowerings; differing: %s\n\
           %!"
          label (List.length shipped) (List.length control_shipped)
          (String.concat ~sep:" | "
             (match List.zip shipped control_shipped with
             | Ok pairs ->
                 List.map pairs ~f:(fun (a, b) -> String.concat ~sep:"," (FP.differing a b))
             | Unequal_lengths -> [ "the segment counts" ]));
      crowned && control_crowned && same_segments && Poly.equal step stepped_once
      && Poly.equal control_step stepped_once);

  (* 5. Ownership: one lowering serves the context it was lowered on, compile after compile; a
     compile handing it to another context is refused, and a search on a [timing_ctx] compiles its
     winner into the caller's lineage from a lowering of its own (behind [Lineage_refused]). *)
  let mine = lineage () and other = lineage () in
  let lowering = Context.lower mine comp IDX.empty in
  let refused ctx =
    match Context.compile_lowered ctx lowering with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"compilation lineage"
  in
  p "ownership: a lowering compiles, and compiles again, on the context it was lowered on"
    ((not (refused mine)) && not (refused mine));
  p "ownership: a compile from another context is refused" (refused other);
  let records, o, _, _, _, step, _, _ =
    search ~timing_ctx:(lineage ()) ~measure:by_ordinal "timing_ctx"
  in
  p
    "timing_ctx: the candidates reused the search's lowering, the winner compiled into the \
     caller's lineage a lowering of its own"
    (List.exists records ~f:(at_stage "winner_compile")
    && List.length o.lowerings = 2
    && o.compiles = lowered_compiles records
    && o.reuses = o.compiles - 1);
  p "timing_ctx: the shipped routine takes the reference step" (Poly.equal step stepped_once)
