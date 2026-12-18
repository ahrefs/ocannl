(* gh-ocannl-514: the placement levels of the untuned regime — [Autotune.model_default] under config
   [model_default_placements] = N > 0 branch-and-bounds over the top-N flip candidates of the
   decision surface before compiling, scoring each vector's hermetic lowering with the same
   selection that scores the pipelines, and applying the winning vector via the context-level
   placement decisions. The dune rule pins the cc backend, [model_default_placements=4], and a
   compute-bound envelope (peak_flops 1e9, peak_bandwidth 1e12).

   gh-ocannl-2149: the two capped scalar reductions now have legal, modeled Inline flips. The ranked
   surface keeps them, and a cut of four includes them plus the two pointwise candidates. The test
   checks those flips against lowering with inline preferred, then checks that the whole-surface
   model argmin still reaches the profitable materialization of y.

   The graph makes a placement flip the model-argmin deterministically: [y = exp u] is read by two
   consumer statements yet stays policy-virtual, so both consumers replay the exp and the surface
   reports the [`Materialize] flip; materializing trades y's buffer traffic (one write, one read per
   consumer statement) for the 64 duplicated exp evaluations, which the compute-bound envelope
   prices as a strict win — the placement argmin reverses the greedy default in exactly the
   direction the recompute-cost bound cannot see. The pick must fire, the emitted label must carry
   the placement decision, and the executed values must match a plain compile (the
   structural-vs-executable rule: a placement pick that computed different values would be a
   miscompile, not a schedule choice). *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module Asgns = Ir.Assignments
open Verdict.Claims

let approx_tol _ = 1e-4

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let m = 64

let () =
  let uv = Array.init m ~f:(fun i -> Float.of_int (i % 9) *. 0.25) in
  let u = TDSL.ndarray uv ~label:[ "u" ] ~output_dims:[ m ] () in
  let%op y = exp u in
  let%op s1 = relu y in
  let%op total = s1 ++ "i => 0" + (y ++ "i => 0") in
  ignore (y, s1);
  let comp = named "mdp" (Train.forward total) in
  (let module LL = Ir.Low_level in
   let module Tn = Ir.Tnode in
   let show title candidates =
     Stdio.printf "%s:\n" title;
     List.iter candidates ~f:(fun fc ->
         Stdio.printf "  %-8s %-11s -> %s\n"
           (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name fc.LL.fc_tn))
           (LL.reading_to_string fc.LL.fc_default)
           (String.concat ~sep:", "
              (List.map fc.LL.fc_alternatives ~f:(fun fa ->
                   Printf.sprintf "%s cost %d%s"
                     (LL.reading_to_string fa.LL.fa_flip)
                     fa.LL.fa_recompute_cost
                     (Option.value_map fa.LL.fa_refused ~default:"" ~f:(fun code ->
                          " refused " ^ code))))))
   in
   let lowered = Context.decision_surface (Context.auto ()) comp Ir.Indexing.Empty in
   show "decision surface (as lowered)" lowered;
   let surface = Autotune.placement_surface (Context.auto ()) comp Ir.Indexing.Empty in
   show "ranked surface" surface.Autotune.ps_candidates;
   let flips cands =
     List.concat_map cands ~f:(fun fc -> List.map fc.LL.fc_alternatives ~f:(fun fa -> (fc, fa)))
   in
   let refused = List.filter (flips lowered) ~f:(fun (_, fa) -> Option.is_some fa.LL.fa_refused) in
   let reductions =
     List.filter (flips lowered) ~f:(fun (fc, fa) ->
         Tn.num_elems fc.LL.fc_tn = 1 && LL.equal_reading fa.LL.fa_flip `Inline)
   in
   p "the lowered surface carries the two scalar reductions' legal flips"
     (List.length reductions = 2);
   p_all "each scalar reduction is modeled and has no refusal" reductions ~f:(fun (_, fa) ->
       fa.LL.fa_modeled && Option.is_none fa.LL.fa_refused);
   p_all "each scalar reduction serves its preferred Inline reading" reductions ~f:(fun (fc, _) ->
       let o =
         Context.lowered_for_decisions ~inline:[ fc.LL.fc_tn ] (Context.auto ()) comp
           Ir.Indexing.Empty
       in
       Tn.Placements.known_virtual o.LL.optimize_ctx.placements fc.LL.fc_tn);
   p_none "no flip on the ranked surface is refused" (flips surface.Autotune.ps_candidates)
     ~f:(fun (_, fa) -> Option.is_some fa.LL.fa_refused);
   p "the ranked surface keeps every flip not refused"
     (List.length (flips surface.Autotune.ps_candidates)
     = List.length (flips lowered) - List.length refused);
   p "the ranked surface keeps every node with an eligible flip"
     (List.length surface.Autotune.ps_candidates
     = List.count lowered ~f:(fun fc ->
         List.exists fc.LL.fc_alternatives ~f:(fun fa -> Option.is_none fa.LL.fa_refused))));
  (* Reference values from a plain compile. *)
  let ctx_ref, routine_ref = Context.compile (Context.auto ()) comp Ir.Indexing.Empty in
  let ctx_ref = Context.run ctx_ref routine_ref in
  let expected = Context.get_values ctx_ref total.Tensor.value in
  let choice = ref None in
  let ctx, routine =
    Autotune.model_default
      ~report:(fun r -> choice := Some r)
      (Context.auto ()) comp Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  let got = Context.get_values ctx total.Tensor.value in
  p_close "model_default with placement levels returns a routine with correct values" got expected
    ~tol:approx_tol;
  match !choice with
  | None -> Stdio.printf "expected a model_choice report\n"
  | Some r ->
      p "selection ran (scored the default pipeline and the placement leaves)"
        (r.Autotune.mc_scored >= 2);
      p "the placement pick fired and the label carries it"
        (String.is_prefix r.Autotune.mc_label ~prefix:"placements[");
      p "the pick materializes y" (String.is_substring r.Autotune.mc_label ~substring:"mat:exp_y")

(* gh-ocannl-1390: the pick's fallback recompiles from the default placements on a CLASSIFIED
   rejection only. It used to catch every [Invalid_argument] out of the compile under the picked
   placements, so a transform bug there -- fatal under [strict_failure_classification], the default
   -- was retried from the default placements and the routine came back as though nothing had
   happened. The injection is [Schedule.with_transform_fault], firing at the LAST op application a
   clean run makes: the placement search scores hermetic lowerings first and the compile under the
   picked placements applies its pipeline last, so that call is inside the picked compile (the pick
   must fire, as above). A clean run's count is checked stable first, since the injected run is
   located by it. The graph keeps the flip -- [y = exp u] read twice, now within one elementwise
   statement -- at 16384 cells, each costing at least a store, so it reaches
   [cpu_schedule_min_work]'s default and the default CPU pipeline is not empty: it retypes the
   parallel loop to [Grid], which is what gives the compile op applications to fault (the graph
   above, whose consumers are scalar reductions, applies none). *)
let () =
  let m = 16384 in
  let uv = Array.init m ~f:(fun i -> Float.of_int (i % 9) *. 0.25) in
  let u = TDSL.ndarray uv ~label:[ "u_fault" ] ~output_dims:[ m ] () in
  let%op y = exp u in
  let%op total = relu y + y in
  ignore y;
  let comp = named "mdp_fault" (Train.forward total) in
  let picked = ref false in
  let is_pick r = String.is_prefix r.Autotune.mc_label ~prefix:"placements[" in
  let run fault =
    Ir.Schedule.with_transform_fault fault (fun () ->
        Autotune.model_default
          ~report:(fun r -> picked := is_pick r)
          (Context.auto ()) comp Ir.Indexing.Empty)
  in
  let count () =
    let n = ref 0 in
    ignore
      (run (fun _ ->
           Int.incr n;
           Ok ())
        : Context.t * Context.routine);
    !n
  in
  let calls = count () in
  let picked_clean = !picked in
  Stdio.eprintf "clean run: %d op application(s), pick fired: %b (not part of the golden)\n" calls
    picked_clean;
  p "a clean run's op applications are counted, and the pick fires there" (calls > 0 && picked_clean);
  p "the count is stable across clean runs" (count () = calls);
  let injected = "injected transform bug in the picked compile (gh-ocannl-1390)" in
  let n = ref 0 in
  let fired = ref false in
  let outcome =
    match
      run (fun _ ->
          Int.incr n;
          if !n = calls then (
            fired := true;
            invalid_arg injected);
          Ok ())
    with
    | (_ : Context.t * Context.routine) -> `Returned
    | exception Invalid_argument detail when String.equal detail injected -> `Propagated
    | exception exn -> `Other (Exn.to_string exn)
  in
  p "the injected transform bug fired" !fired;
  p
    "an untyped transform exception in the picked compile propagates, never retried from the \
     default placements"
    (match outcome with
    | `Propagated -> true
    | `Returned -> false
    | `Other e ->
        Stdio.eprintf "unexpected exception (not part of the golden): %s\n" e;
        false);
  (* gh-ocannl-1859: the pick's decided context is this call's to give back, whichever way it ends.
     Each case releases what it holds, and the census must be where it started. *)
  let unreleased () = Ir.Alloc_census.(unreleased_contexts (snapshot ())) in
  let leaves_nothing label f =
    let before = unreleased () in
    let root = Context.auto () in
    f root;
    Context.release root;
    p (label ^ ": no context the compile minted is left") (unreleased () = before)
  in
  let pick ?report root = Autotune.model_default ?report root comp Ir.Indexing.Empty in
  let choice = ref None in
  let record_choice r = choice := Some r in
  leaves_nothing "the pick compiled" (fun root ->
      let ctx, routine = pick root ~report:record_choice in
      p "the owned compile took the pick" (Option.exists !choice ~f:is_pick);
      p "the kept pick reports its placement rank"
        (Option.exists !choice ~f:(fun r -> Option.is_some r.Autotune.mc_placement_rank_ms));
      ignore (Context.run ctx routine : Context.t);
      Context.release ctx);
  leaves_nothing "the pick's report raised" (fun root ->
      p "the report's failure reaches the caller"
        (match pick root ~report:(fun _ -> failwith "gh1859 report") with
        | (_ : Context.t * Context.routine) -> false
        | exception Failure m -> String.equal m "gh1859 report"));
  leaves_nothing "the picked compile raised" (fun root ->
      let n = ref 0 in
      p "the injected failure reaches the caller"
        (match
           Ir.Schedule.with_transform_fault
             (fun _ ->
               Int.incr n;
               if !n = calls then invalid_arg injected;
               Ok ())
             (fun () -> pick root)
         with
        | (_ : Context.t * Context.routine) -> false
        | exception Invalid_argument _ -> true));
  leaves_nothing "the pick fell back to the caller's placements" (fun root ->
      let refused = ref 0 in
      choice := None;
      let ctx, routine =
        Ir.Resource_fault_injection.with_callback
          (fun point ->
            match point with
            | Ir.Resource_fault_injection.Delta_pool_allocated when !refused = 0 ->
                Int.incr refused;
                raise
                  (Ir.Schedule_outcome.Device_memory_exhausted
                     {
                       backend = "simulated";
                       requested = 1;
                       free = Some 0;
                       detail = "gh-ocannl-1859";
                     })
            | _ -> ())
          ~f:(fun () -> pick root ~report:record_choice)
      in
      p "the picked placements' compile was refused, and the pick abandoned"
        (!refused = 1 && Option.exists !choice ~f:(fun r -> not (is_pick r)));
      p "the fallback reports no placement rank from the abandoned pick"
        (Option.exists !choice ~f:(fun r -> Option.is_none r.Autotune.mc_placement_rank_ms));
      ignore (Context.run ctx routine : Context.t);
      Context.release ctx)
