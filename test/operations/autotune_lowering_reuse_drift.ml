(* gh-ocannl-1526: under node-bounds drift, a search's candidates get the lineage state of the code
   they are rebased on -- the base's -- not that of a lowering taken after the drift.

   A search lowers its routine once ([Context.lower_outcome]) and every candidate compiles that
   lowering. The one way the inputs of that lowering change during a search is a link proposing node
   value bounds: [Host_inits] uploads an index tensor and records its scanned range, and a lowering
   taken after that folds the gather's in-range guard the base kept (gh-ocannl-1614's drift). Every
   candidate's CODE is the base's either way; before gh-ocannl-1526 its lineage fork came from a
   fresh lowering taken after the drift -- decided under other code. The held lowering keeps the
   base's.

   The fixture is [tune_warm_cache_key]'s embedding gather, tuned first in the process so that
   nothing has uploaded the ids before the cold search. The searches run over a driver that observes
   the search's lowerings and what each compile is handed ([Observed]). The cold leg is audited:
   what each compile is handed is also compared with the lowering that compile would have made then
   and there, and some such comparison differing is the precondition that makes the leg non-vacuous
   (the drift happened mid-search). What every cold compile is handed is the routine as lowered
   before the search (its base's inputs), not the program a lowering after the drift gives, and the
   routine it ships computes the host reference. A second, warm search then lowers its base AFTER
   the drift; a winner is stored for the blind lowering, so the call rebases on that
   (gh-ocannl-1614) and must hold the blind lowering from then on: what the warm replay's compile is
   handed is the blind lowering too, and the replayed routine computes the reference.

   The schedule itself can fold the guard again. Compare the sealed kernels timed and shipped, then
   replay on fresh ids too: on cc the baseline links before the first scheduled candidate, so only
   the fresh ids expose a fold that the recorded candidate got from that link.

   A last search times on a scratch lineage and ships into the caller's (gh-ocannl-3012). The
   winner's lineage state then comes from a lowering taken after the drift, but what its compile is
   handed is still the base's code ([Context.rebase_lowering]), which every reader of the lowering
   consults: that compile and the same candidate's in the search lineage agree on their inputs,
   alias candidates, live spans, planned allocation and output. It runs under [buffer_aliasing], on
   a routine with two zeros sharing a reader. The compile receives the unsunk base and sinking again
   leaves the transform input unchanged. A warm call then finds the winner under the blind
   lowering's key, which names the sunk form the cold call stored it under.

   Every value is a multiple of 1/4 small enough that any summation order computes it exactly, so
   outputs are compared bit for bit. *)

open Base
open Ocannl
open Ocannl.Nn_blocks.DSL_modules
open Verdict.Claims
module FP = Lowering_fingerprint

(* What the search in progress asked of its driver: the lowerings it made, newest first, and the
   code each compile was handed, as handed. *)
type observed = {
  mutable lowerings : Context.lowering list;
  mutable handed : (string * string) list list;  (** [FP.sections] of each, newest first. *)
  mutable received : Ir.Low_level.optimized list;  (** What their transforms got, newest first. *)
  mutable linked : (string option * (Ir.Low_level.optimized * Context.routine)) list;
      (** The routines linked, by candidate label, newest first, each beside what its transform got.
      *)
}

let observing : observed option ref = ref None

(* The audit: called with a compile's context and the code it is handed, before the compile touches
   it. *)
let audit_hook : (Context.t -> Ir.Low_level.optimized -> unit) option ref = ref None

module Observed : module type of Autotune.Context_driver = struct
  include Autotune.Context_driver

  let lower_outcome ?name ~provenance ?candidate ctx comp bindings =
    let outcome =
      Autotune.Context_driver.lower_outcome ?name ~provenance ?candidate ctx comp bindings
    in
    (match (outcome, !observing) with
    | Ok lowering, Some o -> o.lowerings <- lowering :: o.lowerings
    | _ -> ());
    outcome

  let compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx lowering =
    let handed = Context.lowered lowering in
    Option.iter !observing ~f:(fun o -> o.handed <- FP.sections handed :: o.handed);
    Option.iter !audit_hook ~f:(fun audit -> audit ctx handed);
    let lowered_transform =
      Option.map lowered_transform ~f:(fun transform opt ->
          Option.iter !observing ~f:(fun o -> o.received <- opt :: o.received);
          transform opt)
    in
    Autotune.Context_driver.compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx
      lowering

  let link_outcome ~provenance ?candidate code =
    let outcome = Autotune.Context_driver.link_outcome ~provenance ?candidate code in
    (match (outcome, !observing) with
    | Ok (_, routine), Some o ->
        o.linked <- (candidate, (List.hd_exn o.received, routine)) :: o.linked
    | _ -> ());
    outcome
end

module Search = Autotune.Make (Observed)

let tokens = 2048
let vocab = 16
let embed = 32
let id_of t = ((t * 7) + (t / 5)) % vocab
let table_value c = Float.of_int ((c * 5 % 9) - 4) /. 4.

let reference =
  Array.init embed ~f:(fun o ->
      let acc = ref 0. in
      for t = 0 to tokens - 1 do
        acc := !acc +. table_value ((o * vocab) + id_of t)
      done;
      !acc)

let inputs label =
  let ids = Nn_blocks.class_ids_of_int_list ~label:(label ^ "_ids") (List.init tokens ~f:id_of) in
  let table =
    TDSL.ndarray
      (Array.init (embed * vocab) ~f:table_value)
      ~label:[ label ^ "_table" ]
      ~input_dims:[ vocab ] ~output_dims:[ embed ] ()
  in
  (ids, table)

let ids, table = inputs "lrd"
let%op lrd_emb = table * Nn_blocks.one_hot_of_ids ~num_classes:vocab ids
let%op lrd_out = lrd_emb ++ "b|o => o"
let gather = Train.forward lrd_out
let cache_dir = "autotune_cache_lowering_reuse_drift"
let () = Scripted_search.clear_cache_dir cache_dir

(* A fissioned candidate wins, as in [tune_warm_cache_key]: the warm call's replay then checks each
   segment's digest against the code it cuts. *)
let measure (w : Scripted_search.window) =
  if String.is_prefix w.label ~prefix:"F_" then 1. +. (Float.of_int w.ordinal /. 64.) else 50.

type searched = { report : Autotune.report; output : float array }

let show_refusal tag (report : Autotune.report) =
  Option.iter report.cache_replay_refusal ~f:(fun c ->
      Stdio.eprintf "%s replay refusal (not part of the golden): %s\n%!" tag
        (Ir.Schedule_outcome.detail_of_cause c.cause))

(* One search, observing its lowerings and what each compile is handed; with [~audit], each handed
   copy beside the lowering that compile would have made then and there. *)
let search ?(audit = false) tag gather out =
  let o = { lowerings = []; handed = []; received = []; linked = [] }
  and audits = ref []
  and report = ref None in
  observing := Some o;
  if audit then
    audit_hook :=
      Some
        (fun ctx handed ->
          let fresh = Context.lowered_for_decisions ctx gather Ir.Indexing.Empty in
          audits := FP.differing (FP.sections handed) (FP.sections fresh) :: !audits);
  let output, _ =
    Exn.protect
      ~f:(fun () ->
        Scripted_search.scripted ~measure (fun () ->
            let ctx, routine =
              Search.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
                ~report:(fun r -> report := Some r)
                (Context.auto ()) gather Ir.Indexing.Empty
            in
            let ctx = Context.run ctx routine in
            let values = Context.get_values ctx out.Tensor.value in
            Context.release ctx;
            values))
      ~finally:(fun () ->
        observing := None;
        audit_hook := None)
  in
  let report =
    match !report with Some r -> r | None -> failwith (tag ^ ": the search delivered no report")
  in
  Stdio.eprintf
    "%s (not part of the golden): %s, crowned %S, %d lowering(s), %d compile(s) handed one, %d \
     audited\n\
     %!"
    tag
    (Autotune.outcome_name report.Autotune.outcome)
    report.Autotune.best_label (List.length o.lowerings) (List.length o.handed)
    (List.length !audits);
  show_refusal tag report;
  ({ report; output }, o, List.rev !audits)

(* The routine as a fresh compile would lower it now, with the node bounds read or not. *)
let lowered_now ~blind =
  let lower () = Context.lowered_for_decisions (Context.auto ()) gather Ir.Indexing.Empty in
  FP.sections (if blind then Ir.Low_level.without_node_bounds lower else lower ())

(* What the search's first compile was handed. *)
let first_handed (o : observed) = List.last o.handed

(* The last link ships the winner. Its earlier link under the crowned label was timed. *)
let winner_links (o : observed) crowned =
  let shipped = snd (List.hd_exn o.linked) in
  let searched =
    List.find_map (List.tl_exn o.linked) ~f:(fun (label, compiled) ->
        Option.some_if (Option.equal String.equal label (Some crowned)) compiled)
  in
  (shipped, searched)

let () =
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" (Context.backend_name (Context.auto ()));
  p "setup: nothing had proposed the ids' bounds before the cold search"
    (Option.is_none (Ir.Tnode.bounds_candidate ids.Tensor.value));
  (* The routine lowered under the base's inputs: before anything of the search linked. *)
  let before = lowered_now ~blind:false in
  let cold, observed, audits = search ~audit:true "cold" gather lrd_out in
  p "cold: the call searched"
    (match cold.report.Autotune.outcome with Autotune.Searched -> true | _ -> false);
  p "cold: a link proposed the ids' bounds during the search"
    (Option.is_some (Ir.Tnode.bounds_candidate ids.Tensor.value));
  p_exists
    "cold: the drift happened mid-search -- what a compile was handed differs from the lowering it \
     would have made"
    audits ~f:(fun differing -> not (List.is_empty differing));
  let blind = lowered_now ~blind:true and bounded = lowered_now ~blind:false in
  Option.iter (first_handed observed) ~f:(fun snap ->
      Stdio.eprintf
        "cold lowering vs the lowering before the search: [%s]; vs the bounded one now: [%s] (not \
         part of the golden)\n\
         %!"
        (String.concat ~sep:"," (FP.differing snap before))
        (String.concat ~sep:"," (FP.differing snap bounded)));
  p "precondition: the routine lowers to two programs, blind and bounded"
    (not (List.is_empty (FP.differing blind bounded)));
  (* Against a lowering taken BEFORE the search, not a blind one taken now: a link also changes
     inputs of the flip pricing ([Host_inits] membership among them), so a lowering taken after the
     search differs from the base in [flip_candidates] even blind to bounds (seen on HIP). *)
  p_all
    "cold: every compile was handed the base's lowering, the routine as lowered before the search"
    observed.handed ~f:(fun s -> List.is_empty (FP.differing s before));
  p_all "cold: ... and not the program a lowering after the drift gives" observed.handed
    ~f:(fun s -> List.mem (FP.differing s bounded) "llc" ~equal:String.equal);
  p "cold: the shipped routine computes the host reference bit for bit"
    (Array.equal Float.equal cold.output reference);
  let (_, shipped), timed = winner_links observed cold.report.best_label in
  let identity (r : Context.routine) =
    Ir.Schedule_cache.final_identity ~static_indices:[] r.segments
  in
  Verdict.claim "cold: the shipped kernels are the ones the winner was timed on"
    (Option.exists timed ~f:(fun (_, r) ->
         Ir.Schedule_cache.equal_final_identity (identity r) (identity shipped)));
  let warm, observed, _ = search "warm" gather lrd_out in
  p "warm: the call replayed the cold winner"
    (match warm.report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false);
  p_all "warm: every compile was handed the blind lowering, not the base lowered after the drift"
    observed.handed ~f:(fun s -> List.is_empty (FP.differing s blind));
  p "warm: the shipped routine computes the host reference bit for bit"
    (Array.equal Float.equal warm.output reference);
  let twin_ids, twin_table = inputs "lrd_twin" in
  let%op twin_emb = twin_table * Nn_blocks.one_hot_of_ids ~num_classes:vocab twin_ids in
  let%op twin_out = twin_emb ++ "b|o => o" in
  Verdict.claim "twin: the ids have no proposed bounds"
    (Option.is_none (Ir.Tnode.bounds_candidate twin_ids.Tensor.value));
  let twin, _, _ = search "twin" (Train.forward twin_out) twin_out in
  Verdict.claim "twin: the same base program under fresh names"
    (String.equal cold.report.source_digest twin.report.source_digest);
  Verdict.claim "twin: the winner replays before the first upload of these ids"
    (match twin.report.outcome with Autotune.Cache_replay -> true | _ -> false);
  Verdict.claim "twin: the replay computes the host reference bit for bit"
    (Array.equal Float.equal twin.output reference)

(* The cross-lineage search, on a gather of ids of its own that nothing has uploaded. [zero_a] and
   [zero_b] must sink across the unrelated forward computation to reach their shared reader.
   Starting them there would leave the sunk and unsunk forms indistinguishable. *)
let ids = Nn_blocks.class_ids_of_int_list ~label:"lrd_cross_ids" (List.init tokens ~f:id_of)
let node_name tn = Stdlib.Format.asprintf "%a" Ir.Tnode.Debug_name.pp (Ir.Tnode.debug_name tn)
let vector label = NTDSL.term ~label:[ label ] ~input_dims:[] ~output_dims:[ embed ] ()
let bias = vector "lrd_bias"
let zero_a = vector "lrd_zero_a"
let zero_b = vector "lrd_zero_b"
let step_0 = vector "lrd_step_0"
let step_1 = vector "lrd_step_1"
let step_2 = vector "lrd_step_2"
let result = vector "lrd_result"
let%op cross_emb = table * Nn_blocks.one_hot_of_ids ~num_classes:vocab ids
let%op cross_out = cross_emb ++ "b|o => o"

let () =
  let forward = Train.forward cross_out in
  let zero (t : Tensor.t) =
    Ir.Assignments.(
      to_comp
        (Leaf
           (Fetch
              { array = t.value; fetch_op = Constant 0.; dims = lazy (Ir.Tnode.dims_array t.value) })))
  in
  let tail =
    [%cd
      step_0 =: zero_a + zero_b;
      step_1 =: step_0 + cross_out + bias;
      step_2 =: step_1 + 1;
      result =: step_2 + bias]
  in
  let comp =
    Ir.Assignments.sequence [ zero zero_a; zero zero_b; forward; tail ]
    |> Ir.Assignments.with_requests
         [
           (bias.Tensor.value, Ir.Tnode.Materialize);
           (zero_a.Tensor.value, Ir.Tnode.Materialize);
           (zero_b.Tensor.value, Ir.Tnode.Materialize);
           (step_0.Tensor.value, Ir.Tnode.Materialize);
           (step_1.Tensor.value, Ir.Tnode.Materialize);
           (step_2.Tensor.value, Ir.Tnode.Materialize);
           (result.Tensor.value, Ir.Tnode.Materialize);
           (result.Tensor.value, Ir.Tnode.Observe);
         ]
  in
  let bias_value i = Float.of_int (i % 5) /. 4. in
  let expected = Array.mapi reference ~f:(fun i v -> v +. (2. *. bias_value i) +. 1.) in
  let seeded () =
    Context.set_values (Context.auto ()) bias.Tensor.value (Array.init embed ~f:bias_value)
  in
  (* The output of a routine's run, its context released. *)
  let output_of (ctx, routine) =
    Scripted_search.owning
      (fun () -> ctx)
      (fun () -> Context.get_values (Context.run ctx routine) result.Tensor.value)
  in
  Scripted_search.with_settings [ ("buffer_aliasing", "true") ] @@ fun () ->
  let cross_cache_dir = "autotune_cache_lowering_reuse_cross" in
  Scripted_search.clear_cache_dir cross_cache_dir;
  let caller = seeded () in
  Scripted_search.owning (fun () -> caller) @@ fun () ->
  let o = { lowerings = []; handed = []; received = []; linked = [] } and report = ref None in
  observing := Some o;
  let output, _ =
    let timing_ctx = seeded () in
    Scripted_search.owning (fun () -> timing_ctx) @@ fun () ->
    Exn.protect
      ~finally:(fun () -> observing := None)
      ~f:(fun () ->
        Scripted_search.scripted ~measure (fun () ->
            output_of
              (Search.tune ~search:true ~beam_width:1 ~rounds:0 ~repeats:1
                 ~cache_dir:cross_cache_dir ~timing_ctx
                 ~report:(fun r -> report := Some r)
                 caller comp Ir.Indexing.Empty)))
  in
  let crowned = Option.value_map !report ~default:"" ~f:(fun r -> r.Autotune.best_label) in
  let own_lowering = Context.lowered (List.hd_exn o.lowerings) in
  let base = Context.lowered (List.last_exn o.lowerings) in
  let sink = Context.lowered_transform_input in
  let section name sections = List.Assoc.find_exn sections name ~equal:String.equal in
  let llc opt = section "llc" (FP.sections opt) in
  let base_sections = FP.sections base in
  let is_base sections =
    List.for_all [ "llc"; "source"; "traced_store" ] ~f:(fun name ->
        String.equal (section name sections) (section name base_sections))
  in
  p "cross-lineage: the winner's own lowering was taken after the drift, and is another program"
    (not (String.equal (llc own_lowering) (llc base)));
  p_all
    "cross-lineage: every compile, the winner's included, was handed the base's code and records"
    o.handed ~f:is_base;
  let sunk = sink base in
  p "cross-lineage: sinking the base's zeros changes the code"
    (not (String.equal (llc base) (llc sunk)));
  p "cross-lineage: sinking the base's zeros a second time preserves the code"
    (String.equal (llc sunk) (llc (sink sunk)));
  p_all "cross-lineage: every transform received the base's code with its zeros sunk once"
    o.received ~f:(fun opt -> String.equal (llc opt) (llc sunk));
  (* The same candidate twice: compiled in the search lineage from the held lowering, and shipped
     into the caller's. *)
  let (shipped_from, shipped), searched = winner_links o crowned in
  let stmt_serial =
    Option.is_none (Context.hardware_limits caller).Ir.Backend_intf.max_threads_per_workgroup
  in
  let codes (r : Context.routine) = List.map r.segments ~f:(fun seg -> seg.Ir.Low_level.llc) in
  let spans (r : Context.routine) =
    let candidates =
      Set.union_list
        (module Ir.Tnode)
        (List.map r.segments ~f:(fun seg ->
             seg.Ir.Low_level.optimize_ctx.Ir.Low_level.alias_candidates))
    in
    Ir.Low_level.buffer_access_spans ~stmt_serial (codes r)
    |> Option.value_map ~default:[] ~f:Hashtbl.to_alist
    |> List.filter ~f:(fun (tn, _) -> Set.mem candidates tn)
    |> List.sort ~compare:(fun (a, _) (b, _) -> Ir.Tnode.compare a b)
  in
  let show (r : Context.routine) =
    Printf.sprintf "%d segment(s), inputs [%s], live [%s]" (List.length r.segments)
      (String.concat ~sep:" " (List.map (Set.to_list r.inputs) ~f:node_name))
      (String.concat ~sep:" "
         (List.map (spans r) ~f:(fun (tn, (lo, hi)) ->
              Printf.sprintf "%s:%d-%d" (node_name tn) lo hi)))
  in
  Stdio.eprintf "cross-lineage: crowned %S; shipped %s; searched %s (not part of the golden)\n%!"
    crowned (show shipped)
    (Option.value_map searched ~default:"-" ~f:(fun (_, routine) -> show routine));
  p "cross-lineage: the winner is fissioned, reads the seeded input and has nodes that may alias"
    (List.length shipped.segments >= 2
    && Set.mem shipped.inputs bias.Tensor.value
    && not (List.is_empty (spans shipped)));
  p "cross-lineage: the search lineage compiled the winner too" (Option.is_some searched);
  Option.iter searched ~f:(fun (searched_from, searched) ->
      p "cross-lineage: both compiles have the same inputs"
        (Set.equal shipped.inputs searched.inputs);
      p "cross-lineage: both compiles have the same alias candidates and live spans"
        (List.equal
           (fun (a, (lo, hi)) (b, (lo', hi')) -> Ir.Tnode.equal a b && lo = lo' && hi = hi')
           (spans shipped) (spans searched));
      let delta lowered r = Ll_test.link_delta_of_shipped caller ~lowered r in
      p "cross-lineage: both compiles plan the same allocation"
        (Context.equal_link_delta (delta shipped_from shipped) (delta searched_from searched)));
  p "cross-lineage: the shipped routine computes the host reference bit for bit"
    (Array.equal Float.equal output expected);
  let warm = ref None in
  let output, _ =
    let warm_caller = seeded () in
    Scripted_search.owning (fun () -> warm_caller) @@ fun () ->
    Scripted_search.scripted ~measure (fun () ->
        output_of
          (Search.tune ~search:true ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:cross_cache_dir
             ~report:(fun r -> warm := Some r)
             warm_caller comp Ir.Indexing.Empty))
  in
  Option.iter !warm ~f:(show_refusal "cross-lineage");
  p "cross-lineage: a warm call after the drift replays the winner stored for the sunk blind base"
    (match !warm with
    | Some { Autotune.outcome = Autotune.Cache_replay; _ } -> true
    | Some _ | None -> false);
  p "cross-lineage: the replayed routine computes the host reference bit for bit"
    (Array.equal Float.equal output expected)
