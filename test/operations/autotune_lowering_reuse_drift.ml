(* gh-ocannl-1526: under node-bounds drift, a search's candidates get the lineage state of the code
   they are rebased on -- the base's -- not that of a lowering taken after the drift.

   A search lowers its routine once ([Context.lower_outcome]) and every candidate compiles a copy of
   that lowering ([Context.copy_lowering]). The one way the inputs of that lowering change during a
   search is a link proposing node value bounds: [Host_inits] uploads an index tensor and records
   its scanned range, and a lowering taken after that folds the gather's in-range guard the base
   kept (gh-ocannl-1614's drift). Every candidate's CODE is the base's either way; before
   gh-ocannl-1526 its lineage fork came from a fresh lowering taken after the drift -- decided under
   other code. A copy keeps the base's.

   The fixture is [tune_warm_cache_key]'s embedding gather, tuned first in the process so that
   nothing has uploaded the ids before the cold search. The searches run over a driver that observes
   the search's lowerings and what each compile is handed ([Observed]). The cold leg is audited:
   every copy a compile is handed is also compared with the lowering that compile would have made
   then and there, and some such comparison differing is the precondition that makes the leg
   non-vacuous (the drift happened mid-search). What every cold compile is handed is the routine as
   lowered before the search (its base's inputs), not the program a lowering after the drift gives,
   and the routine it ships computes the host reference. A second, warm search then lowers its base
   AFTER the drift; a winner is stored for the blind lowering, so the call rebases on that
   (gh-ocannl-1614) and must hold the blind lowering from then on: what the warm replay's compile is
   handed is the blind lowering too, and the replayed routine computes the reference. Every value is
   a multiple of 1/4 small enough that any summation order computes it exactly, so outputs are
   compared bit for bit. *)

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
    Autotune.Context_driver.compile_lowered_outcome ?lowered_transform ~provenance ?candidate ctx
      lowering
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

let ids = Nn_blocks.class_ids_of_int_list ~label:"lrd_ids" (List.init tokens ~f:id_of)

let table =
  TDSL.ndarray
    (Array.init (embed * vocab) ~f:table_value)
    ~label:[ "lrd_table" ] ~input_dims:[ vocab ] ~output_dims:[ embed ] ()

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

(* One search, observing its lowerings and what each compile is handed; with [~audit], each handed
   copy beside the lowering that compile would have made then and there. *)
let search ?(audit = false) tag =
  let o = { lowerings = []; handed = [] } and audits = ref [] and report = ref None in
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
            let values = Context.get_values ctx lrd_out.Tensor.value in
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
  ({ report; output }, o, List.rev !audits)

(* The routine as a fresh compile would lower it now, with the node bounds read or not. *)
let lowered_now ~blind =
  let lower () = Context.lowered_for_decisions (Context.auto ()) gather Ir.Indexing.Empty in
  FP.sections (if blind then Ir.Low_level.without_node_bounds lower else lower ())

(* What the search's first compile was handed. *)
let first_handed (o : observed) = List.last o.handed

let () =
  Stdio.eprintf "backend: %s (not part of the golden)\n%!" (Context.backend_name (Context.auto ()));
  p "setup: nothing had proposed the ids' bounds before the cold search"
    (Option.is_none (Ir.Tnode.bounds_candidate ids.Tensor.value));
  (* The routine lowered under the base's inputs: before anything of the search linked. *)
  let before = lowered_now ~blind:false in
  let cold, observed, audits = search ~audit:true "cold" in
  p "cold: the call searched"
    (match cold.report.Autotune.outcome with Autotune.Searched -> true | _ -> false);
  p "cold: a link proposed the ids' bounds during the search"
    (Option.is_some (Ir.Tnode.bounds_candidate ids.Tensor.value));
  p_exists
    "cold: the drift happened mid-search -- a copy differs from the lowering its compile would \
     have made"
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
  let warm, observed, _ = search "warm" in
  p "warm: the call replayed the cold winner"
    (match warm.report.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false);
  p_all "warm: every compile was handed the blind lowering, not the base lowered after the drift"
    observed.handed ~f:(fun s -> List.is_empty (FP.differing s blind));
  p "warm: the shipped routine computes the host reference bit for bit"
    (Array.equal Float.equal warm.output reference)
