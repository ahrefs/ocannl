(* Autotune follow-ups: per-fission-segment tuning and the matmul sketch generator.

   Covered here, backend-independent (all printed booleans hold on every backend):

   - [Schedule.fission_scheduled] (the exposed fission pipeline with caller-supplied per-segment
   schedules) splits the canonical two-nest chain with a forced-materialized intermediate into two
   [`Normal] segments; compiling them through the [?lowered_transform] seam executes correctly. - A
   hand-crafted fissioned cache entry (per-segment schedules keyed by pre-schedule segment digests)
   replays through [Autotune.tune]'s cache-hit path: the report says [fissioned], and the values are
   correct — exercising [F_saved] rebinding of per-segment saved schedules. - [Autotune.tune] on a
   fissionable computation searches whole-routine and fissioned candidates and returns correct
   values; the second call hits the cache when the first search had no contention refusals, and
   otherwise retries; its search reaches several candidates, measuring the ones the backend can
   dispatch and accounting for the rest in the decline census (gh-ocannl-543 — on GPU backends only
   the fissioned preset is measured). - The matmul sketch generator detects a 32x32 matmul and seeds
   tile-size instantiations of the register-blocktiling (GPU) / operand-packing (CPU) pipelines,
   plus the tensorized (tile-MMA) pipelines (unstaged and cooperatively staged [Tensorize] on
   backends with an mma capability; whole-triple and Grid-split register-tiled [Tile_mma] on the C
   backends); the tuned routine matches the serial twin, and the schedules round-trip through the
   saved form when a sketch wins. - Per-fission-segment sketches ([F_sketch]): on a fissionable
   chain whose consumer is a matmul, the matmul's [Zero_out] fissions into its own [`Zeros] segment,
   so the whole-routine sketches never fit the segment's (unzeroed) site — the per-segment seeds
   must apply instead ([fiss_sketch_candidates]), get timed ([fiss_sketch_timed]), and the tuned
   routine matches the serial twin. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Sched = Ir.Schedule
module SC = Ir.Schedule_cache
module Asgns = Ir.Assignments
open Verdict.Claims
module Cache_plant = Test_utils.Cache_plant

(* The report's outcome as the questions this test asks of it (gh-ocannl-677): the outcome is a
   variant naming one of five mutually exclusive states, so a claim names the state it means instead
   of combining flags — [not (replayed r)] in particular does NOT say a search ran. *)
let replayed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

let completed (r : Autotune.report) =
  match r.Autotune.outcome with
  | Autotune.Searched | Autotune.Searched_untimed | Autotune.Searched_budget_fallback
  | Autotune.Searched_replay_fallback ->
      true
  | Autotune.Search_died _ | Autotune.Cache_replay | Autotune.Abandonment_replay _
  | Autotune.Search_disabled | Autotune.Pre_search_failure _ | Autotune.Abandoned _
  | Autotune.Lineage_refused _ ->
      false

(* Zeros compare equal to zeros. A fragment mapping that reads outside the staged block, a kernel
   that never ran, or a reference whose own setup silently collapsed all yield all-zeros, and a
   parity check between two zero arrays passes while covering nothing (gh-ocannl-481 item 3). Every
   reference array is pinned nonzero where it is produced, so the parity claims below have
   content. *)
let nonzero name (a : float array) =
  if not (Array.exists a ~f:(fun x -> Float.(x <> 0.))) then
    failwith (name ^ ": the reference is all zeros — the parity checks against it are vacuous");
  a

let approx_tol _ = 1e-2

(* Which candidates a search times is host-dependent (gh-ocannl-892): a timing window that is mostly
   host stalls is refused ([Autotune.admitted_timing_ms]) and grows [timings_contended] instead of
   [candidates_timed]. The cross-machine sweep runs test/operations in parallel, and processes
   sharing one GPU refuse whole searches this small: the 09-03 cuda run emptied the chain search
   below, whose only dispatchable candidate on a GPU backend is the fissioned preset
   (gh-ocannl-543), so [candidates_timed] was 0 with nothing wrong in the tuner. Every claim here
   about what a search timed or measured therefore admits the load's own evidence as its one
   alternative -- a search that refused nothing still has to satisfy all of them -- and the
   accounting goes to stderr so a red run names the numbers instead of leaving them to be
   re-derived. *)
let accounting stage (r : Autotune.report) =
  Stdio.eprintf
    "%s (not part of the golden): %d candidate(s) timed, %d timing(s) refused over %d distinct \
     candidate(s), %d candidate(s) failed, default %s\n"
    stage r.Autotune.candidates_timed r.Autotune.timings_contended r.Autotune.candidates_contended
    r.Autotune.candidates_failed
    (match r.Autotune.default_ms with
    | Some _ -> "measured"
    | None -> if r.Autotune.default_refused then "refused" else "not measured")

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let is_gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend_name)
let is_cpu = Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend_name)

(* The per-segment searches below count and time the staffed sweep's [F_sketch] candidates. Where
   the seeded untuned plan has a segmentation of its own (CUDA and HIP, whenever the seeding gate
   seeds a product: gh-ocannl-2279 widened that on CUDA), the default seeded sweep times [F_swap]
   singles of the plan in their place (gh-ocannl-1664), so those searches -- and only those: the
   whole-routine ones keep the default seeded path -- turn it off for their own scope, stated in
   process, as autotune_sketch_placements does through [Scripted_search.search ~settings]. *)
let without_seeded_singles f = Utils.with_stated_config [ ("autotune_seeded_singles", "false") ] f

(* The dune sandbox persists across runs: stale entries written by an older binary (digest
   ingredients and the saved-schedule format evolve) would break miss-then-hit assertions. *)
let clean_cache dir =
  if Stdlib.Sys.file_exists dir && Stdlib.Sys.is_directory dir then
    Array.iter (Stdlib.Sys.readdir dir) ~f:(fun f ->
        Stdlib.Sys.remove (Stdlib.Filename.concat dir f))

(* The multi-site searches below tune [Fissioned_chain]'s two-matmul chain and its single-site
   halves, whose 21 per-segment singles each search compiles. On the CPU backends they run on the
   small menu ([Fissioned_chain.keep_fraction] passed to those searches alone, and the envelope cc
   lacks, stated before the first search because the envelope is read once per process): about five
   singles per segment, which is all the multi-site claims need -- that both sites still seed more
   than one is the claim that guards them. Every other search keeps its whole menu, and a GPU
   backend keeps every menu: its families and advisory envelope are its own, and this test is
   [@slow], where the GPU runs are the daily sweep's. *)
let multi_site_keep_fraction = if is_cpu then Some Fissioned_chain.keep_fraction else None

(* Before the first search, in an item of its own: a search seeds from the vector file as it is when
   it starts (gh-ocannl-1368). *)
let () = if is_cpu then Fissioned_chain.small_menu_envelope ()

let () =
  List.iter
    [ "autotune_cache_fission"; "autotune_cache_fission2"; "autotune_cache_sketch" ]
    ~f:clean_cache;
  (* === The fissionable chain: d = a + b (forced materialized), e = d *. d^T. The transposed read
     keeps the cross-nest edge misaligned, so the aligned cross-nest rule cannot merge the pair and
     the chain still fissions (a plain pointwise consumer would now stay one kernel). === *)
  let n = 16 in
  let av =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let bv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let expected_e =
    Array.init (n * n) ~f:(fun idx ->
        let i = idx / n and j = idx % n in
        let dv k l = av.((k * n) + l) +. bv.((k * n) + l) in
        dv i j *. dv j i)
  in
  let a = TDSL.ndarray av ~label:[ "a" ] ~output_dims:[ n; n ] () in
  let b = TDSL.ndarray bv ~label:[ "b" ] ~output_dims:[ n; n ] () in
  let%op d = a + b in
  let%op e = d *. (d ++ "ij=>ji") in
  let chain_comp =
    named "af_chain" (Train.forward e)
    |> Ir.Assignments.with_requests [ (d.Tensor.value, Ir.Tnode.Materialize) ]
  in

  (* --- fission_scheduled + the plural transforms seam, directly --- *)
  let seg_kinds = ref [] in
  let ctx = Context.auto () in
  let limits = Context.hardware_limits ctx in
  let ctx, routine =
    Context.compile
      ~kernels_transform:(fun opt ->
        let preset o =
          if is_gpu then Sched.default_gpu ~min_parallel:1 ~limits o
          else if is_cpu then Sched.default_cpu ~min_work:0 o
          else []
        in
        let zero_sched tns = if is_gpu then Sched.zero_expansion ~limits tns else [] in
        let result = Sched.fission ~preset ~zero_sched ~static_indices:[] opt in
        seg_kinds := List.map result.tuples ~f:(fun (kind, _, _, _) -> kind);
        result.scheduled)
      ctx chain_comp Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  let got_e = Context.get_values ctx e.Tensor.value in
  p "fission_scheduled splits the chain into two normal segments"
    (match !seg_kinds with [ `Normal; `Normal ] -> true | _ -> false);
  p_close "fissioned segments through lowered_transform compute correctly" got_e expected_e
    ~tol:approx_tol;

  (* --- a hand-crafted fissioned cache entry replays through tune's cache-hit path --- *)
  let cache_dir = "autotune_cache_fission" in
  let base_capture = ref None in
  let bctx = Context.auto () in
  let _bctx, _br =
    Context.compile
      ~lowered_transform:(fun opt ->
        base_capture := Some opt;
        [ opt ])
      bctx chain_comp Ir.Indexing.Empty
  in
  let base_opt = Option.value_exn ~here:[%here] !base_capture in
  let base_canon = SC.canonicalize base_opt in
  let saved_segments = ref [] in
  let fctx = Context.auto () in
  let _fctx, _fr =
    Context.compile
      ~kernels_transform:(fun opt ->
        let preset o =
          if is_gpu then Sched.default_gpu ~min_parallel:1 ~limits o
          else if is_cpu then Sched.default_cpu ~min_work:0 o
          else []
        in
        let zero_sched tns = if is_gpu then Sched.zero_expansion ~limits tns else [] in
        let result =
          Sched.or_raise_transform
            (Sched.fission_result
               ~preset:(fun o -> Ok (preset o))
               ~zero_sched ~static_indices:[] opt)
        in
        (* The saved form keys each segment on its structural canon (see
           Schedule_cache.canonicalize's [with_placements]). *)
        saved_segments :=
          List.map (Sched.or_raise_transform (SC.save_segments result.plan result.tuples)) ~f:fst;
        result.scheduled)
      fctx chain_comp Ir.Indexing.Empty
  in
  let module Observing = Autotune.Make (Scripted_search.Driver) in
  let bctx_snap = Cache_plant_ctx.snapshot bctx in
  let plant_keyed = Cache_plant_ctx.keyed bctx_snap in
  (* Also pre-gh-579: no stored tensorized best, so a replay of it reports none. *)
  ignore
    (Cache_plant_ctx.plant ~segments:!saved_segments
       ~compiled:(Context.auto (), chain_comp)
       ~cache_dir bctx_snap base_canon
      : Cache_plant.producer);
  let hit_report = ref None in
  let hctx = Context.auto () in
  let (hctx, hroutine), hit_observed =
    Scripted_search.with_observed_identity (fun () ->
        Observing.tune ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir
          ~report:(fun r -> hit_report := Some r)
          hctx chain_comp Ir.Indexing.Empty)
  in
  let hit_keyed = Option.value_exn ~here:[%here] hit_observed in
  let hctx = Context.run hctx hroutine in
  let got_hit = Context.get_values hctx e.Tensor.value in
  let cache_claim = Cache_plant.unless_unkeyed ~identity:(plant_keyed && hit_keyed) in
  (match !hit_report with
  | Some r ->
      cache_claim "hand-crafted fissioned entry hits the cache" (replayed r);
      cache_claim "cache-hit replay is fissioned" r.Autotune.fissioned
  | None ->
      cache_claim "hand-crafted fissioned entry hits the cache" false;
      cache_claim "cache-hit replay is fissioned" false);
  p_close "fissioned cache-hit replay computes correctly" got_hit expected_e ~tol:approx_tol;

  (* --- tune end-to-end on the fissionable chain (fresh cache dir: search, then hit) --- *)
  let cache_dir2 = "autotune_cache_fission2" in
  let reports = ref [] in
  let tune_chain () =
    let ctx = Context.auto () in
    let (ctx, routine), observed =
      Scripted_search.with_observed_identity (fun () ->
          Observing.tune ~beam_width:2 ~rounds:1 ~repeats:1 ~cache_dir:cache_dir2
            ~report:(fun r -> reports := r :: !reports)
            ctx chain_comp Ir.Indexing.Empty)
    in
    let keyed = Option.value_exn ~here:[%here] observed in
    let ctx = Context.run ctx routine in
    (Context.get_values ctx e.Tensor.value, keyed)
  in
  let got_t1, t1_keyed = tune_chain () in
  let got_t2, t2_keyed = tune_chain () in
  let r2, r1 =
    match !reports with [ r2; r1 ] -> (r2, r1) | _ -> failwith "expected two reports"
  in
  accounting "chain search" r1;
  accounting "chain second call" r2;
  p_close "tuned fissionable chain values correct" got_t1 expected_e ~tol:approx_tol;
  let chain_first_cacheable = t1_keyed && t2_keyed && r1.Autotune.timings_contended = 0 in
  (* The load's own evidence, for the claims below that a refused search cannot satisfy — scoped to
     the report whose absence it explains, and within it to the candidate whose refusal explains it
     (Codex P2 on PR #608, twice). A refusal in one call says nothing about what the other could
     measure; and a report-wide refusal count says nothing about WHICH digest went unmeasured, so it
     cannot separate a contention-refused reference from the gh-ocannl-552 regression of never
     proposing or attributing the default seed. [default_refused] is that fact, recorded where the
     refusal happens. *)
  let reference_measured (r : Autotune.report) =
    match r.Autotune.default_ms with
    | Some d -> Float.is_finite d
    | None -> r.Autotune.default_refused
  in
  p "chain tune replays exactly after a contention-free search"
    (completed r1 && Bool.equal (replayed r2) chain_first_cacheable);
  let chain_cache_committed =
    (t1_keyed && r1.Autotune.timings_contended = 0)
    || (t2_keyed && completed r2 && r2.Autotune.timings_contended = 0)
  in
  (* gh-ocannl-552: the untuned-default reference is measured by the search — the config-thresholds
     fissioned seed is the first candidate that binds a hardware dimension on GPU, and on CPU it is
     timed or dedups against a timed twin — and persists through the cache entry, so a cache-hit
     report still answers "did tuning beat the default?". The default seed's own window can be the
     refused one, which leaves no measurement to be the reference — admitted only against the
     refusal count (gh-ocannl-892). *)
  (* The winner beats the default it is reported against, unless the beam finals (gh-ocannl-1635)
     crowned it over the default -- judged on the report's own default and finals. *)
  let beats_default (r : Autotune.report) =
    match r.Autotune.default_ms with
    | Some d -> Float.(r.Autotune.best_ms <= d) || Autotune.finals_outranked r ~search_ms:d
    | None -> true
  in
  p
    "the default reference is measured and survives the cache round-trip, or is contention-refused \
     (gh-ocannl-552)"
    (reference_measured r1 && reference_measured r2 && beats_default r1);
  (* The second call's report, a cache replay (whose best, default and finals are the first search's
     stored entry, gh-ocannl-1725) or a search of its own, is held to the same judgement. *)
  p "the second call's winner beats its default, or the finals outranked it (gh-ocannl-1725)"
    (beats_default r2);
  (* Codex P2 on PR #279: the cache key covers neither the scheduling gates nor the preset
     thresholds, so a config change can redefine the default pipeline without missing the cache.
     Simulated by rewriting the stored entry's fingerprint: the entry still hits — the winner replay
     is config-independent — but the config-relative default reference is dropped. *)
  let key2 = Cache_plant_ctx.key bctx_snap base_canon in
  (match SC.lookup ~dir:cache_dir2 ~key:key2 with
  | Some entry ->
      (* gh-ocannl-995: the old GPU fingerprint carried only config, so a changed default policy
         must invalidate its timing too. Keep the real legacy spelling as the control. *)
      let stale_fingerprint =
        if Ir.Backend_intf.binds_hardware_grid (Context.backend_facts bctx) then
          let bs = Utils.registered_int ~arg_name:"gpu_schedule_block_size" in
          let mp = Utils.registered_int ~arg_name:"gpu_schedule_min_parallel" in
          Printf.sprintf "gpu:fission=%b:block_size=%d:min_parallel=%d"
            (Sched.default_pipeline_fissions ())
            bs mp
        else "a-different-config"
      in
      SC.store ~dir:cache_dir2 ~key:key2
        { entry with SC.default_fingerprint = Some stale_fingerprint };
      let r3 = ref None in
      let c3 = Context.auto () in
      let (c3, rt3), c3_observed =
        Scripted_search.with_observed_identity (fun () ->
            Observing.tune ~beam_width:2 ~rounds:1 ~repeats:1 ~cache_dir:cache_dir2
              ~report:(fun r -> r3 := Some r)
              c3 chain_comp Ir.Indexing.Empty)
      in
      let c3_keyed = Option.value_exn ~here:[%here] c3_observed in
      let (_ : Context.t) = Context.run c3 rt3 in
      Cache_plant.unless_unkeyed ~identity:c3_keyed
        "a stored stale default fingerprint drops the reference but not the hit (gh-ocannl-552)"
        (match !r3 with
        | Some r -> replayed r && Option.is_none r.Autotune.default_ms
        | None -> false)
  | None ->
      (* Nothing is committed without a timing identity, so there this checks nothing. *)
      gated ~aggregation:`Environment ~when_:plant_keyed ~on:"a device with no timing identity"
        "a stored stale default fingerprint drops the reference but not the hit (gh-ocannl-552)"
        (not chain_cache_committed));
  (* gh-ocannl-543: [candidates_timed >= 2] is a cc-shaped assertion. This chain's candidate space
     is the same on every backend, but most of it is serial forms — the whole-routine presets dedup
     to the unscheduled base, and the beam's Split/Swap/Vectorize moves off that base cannot bind a
     hardware dimension — so a GPU backend times exactly one candidate (the fissioned preset) and
     refuses the rest under gh-ocannl-532, where cc times all of them at full single-core speed. The
     portable statement is over the population the census now covers: at least one candidate reached
     a timing window, and the search reached several, whether measured or refused as unparallelized.
     A refused candidate is a candidate the search reached, so it belongs in that second count — but
     as a DISTINCT candidate, which [timings_contended] is not: it counts windows, and a refused
     digest is dropped from [seen] so an equivalent seed can retry it, so one candidate refused
     twice would stand for two (Codex P2 on PR #608). [candidates_contended] is the distinct-digest
     count, over refusals no later seed managed to time, so the three terms below partition the
     candidates this search reached and no waiver is needed. Reaching a window at all is a
     per-window fact and does take the raw sum. *)
  let not_dispatched (r : Autotune.report) =
    List.sum
      (module Int)
      r.Autotune.declines
      ~f:(fun d ->
        match d.Autotune.key with
        | Ir.Schedule_outcome.Not_dispatched_key _ -> d.Autotune.count
        | _ -> 0)
  in
  p "chain tune dispatched a candidate to a timing window (timed, or refused by contention)"
    (r1.Autotune.candidates_timed + r1.Autotune.timings_contended >= 1);
  p "chain tune reached multiple candidates (timed, refused by contention, or unparallelized)"
    (r1.Autotune.candidates_timed + r1.Autotune.candidates_contended + not_dispatched r1 >= 2);
  p "chain tune: candidates refused as unparallelized exactly on GPU"
    (if is_gpu then not_dispatched r1 > 0 else not_dispatched r1 = 0);
  p_close "chain cache-hit values correct" got_t2 expected_e ~tol:approx_tol;

  (* === The matmul sketch: 32x32 times 32x32 === *)
  let m = 32 in
  let mav =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let mbv =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:17 ~offset:(-8.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "ma" ] ~input_dims:[ m ] ~output_dims:[ m ] () in
  let mb = TDSL.ndarray mbv ~label:[ "mb" ] ~input_dims:[ m ] ~output_dims:[ m ] () in
  let%op mc0 = ma * mb in
  let serial_comp = named "af_mm_serial" (Train.forward mc0) in
  let sctx = Context.auto () in
  let sctx, sroutine =
    Context.compile ~lowered_transform:(fun opt -> [ opt ]) sctx serial_comp Ir.Indexing.Empty
  in
  let sctx = Context.run sctx sroutine in
  let got_serial = nonzero "af_mm_serial" (Context.get_values sctx mc0.Tensor.value) in
  (* Whether the search proposes a tensorized sketch for a site at all is the backend's call: a GPU
     backend seeds [sk_mma] sketches only where its descriptor advertises an mma format for the
     site's f32 triple (Metal's simdgroup, CUDA's tf32 arm), and HIP's rocWMMA advertises none for
     f32, so on HIP every MMA counter of an f32 site is zero by design. The claims that count MMA
     candidates are gated on that CAPABILITY, never on the seeds they count (gh-ocannl-1115): where
     the backend advertises the tile a missing seed fails the claim, and only where it does not do
     they say so through [skipped]; the scalar seeding and the value parity stay pinned on every
     backend. The skip's scope says WHY the tile is missing, derived by
     [Ll_test.tensorized_matmul_capability]: HIP's absence is a backend fact, CUDA's is the
     repository default [tf32_matmuls=false] -- the measurement environment's choice, not the
     backend's limit, so that skip aggregates as environment non-coverage (the sibling companion
     test draws the same line). *)
  let mma_capability ctx ~a ~b ~d =
    Ll_test.tensorized_matmul_capability ~is_gpu ~is_cpu ~limits:(Context.hardware_limits ctx)
      ~a:a.Tensor.value ~b:b.Tensor.value ~d:d.Tensor.value
  in
  let mma_claim ~capability name b =
    match capability with
    | `Advertised -> p name b
    | `Withheld aggregation ->
        Stdio.eprintf "af: %s advertises no tensorized pipeline for this site\n" backend_name;
        skipped ~aggregation ~backend:backend_name name
  in
  let mm_mma = mma_capability sctx ~a:ma ~b:mb ~d:mc0 in
  let%op mc1 = ma * mb in
  let mm_comp = named "af_mm_tuned" (Train.forward mc1) in
  let cache_dir3 = "autotune_cache_sketch" in
  let mm_reports = ref [] in
  let tune_mm () =
    let ctx = Context.auto () in
    (* [timing_ctx]: candidates compile and time against a scratch lineage; only the winner is
       compiled from [ctx] (the caller's buffers are never touched by timing runs). *)
    let (ctx, routine), observed =
      Scripted_search.with_observed_identity (fun () ->
          Observing.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:cache_dir3
            ~timing_ctx:(Context.auto ())
            ~report:(fun r -> mm_reports := r :: !mm_reports)
            ctx mm_comp Ir.Indexing.Empty)
    in
    let keyed = Option.value_exn ~here:[%here] observed in
    (* Run twice (the forward is idempotent): fresh buffers are already zero, so a winner's zero
       companion or zero segment that misses cells shows only over the first run's sums
       (gh-ocannl-1625). *)
    let ctx = Context.run (Context.run ctx routine) routine in
    (Context.get_values ctx mc1.Tensor.value, keyed)
  in
  let got_mm1, mm1_keyed = tune_mm () in
  let got_mm2, mm2_keyed = tune_mm () in
  let mr2, mr1 =
    match !mm_reports with [ r2; r1 ] -> (r2, r1) | _ -> failwith "expected two mm reports"
  in
  p "matmul sketch instantiations seeded" (mr1.Autotune.sketch_candidates > 0);
  (* [mma_candidates] records the decision after the seeded candidates reached candidate compile; it
     is stronger than reconstructing a per-dialect minimum from the aggregate sketch count. *)
  mma_claim ~capability:mm_mma "tensorized (mma) sketch instantiations seeded"
    (mr1.Autotune.mma_candidates > 0);
  Stdio.eprintf "matmul MMA accounting (not part of the golden): %d total, %d fission-scoped\n"
    mr1.Autotune.mma_candidates mr1.Autotune.fiss_mma_candidates;
  mma_claim ~capability:mm_mma "whole-routine MMA candidates stay out of the fission-scoped counter"
    (mr1.Autotune.fiss_mma_candidates < mr1.Autotune.mma_candidates);
  p_close "tuned matmul matches the serial twin" got_mm1 got_serial ~tol:approx_tol;
  p "matmul tune replays exactly after a contention-free search"
    (completed mr1
    && Bool.equal (replayed mr2) (mm1_keyed && mm2_keyed && mr1.Autotune.timings_contended = 0));
  p_close "matmul cache-hit values match the serial twin" got_mm2 got_serial ~tol:approx_tol;
  (* As in the split-reduce controls, Empty bindings and fatal CPU launch/sync failures make each
     observed family preflight a completed window at admission or normal return. Count all promised
     MMA specs, including per-segment sketches, so even all-refused whole seeds keep exact scope. *)
  let partial_mma = ref None and injected_mma = ref false and mma_attempt = ref false in
  let mma_windows = ref 0 and old_preflight = Autotune.Seam.get Autotune.on_candidate_preflight in
  let old_attempt = Autotune.Seam.get Autotune.on_candidate_attempt
  and old_timed = Autotune.Seam.get Autotune.on_candidate_timed in
  ( Autotune.Seam.set Autotune.on_candidate_attempt @@ fun label ->
    mma_attempt :=
      (String.is_prefix label ~prefix:"W_sketch[" || String.is_prefix label ~prefix:"F_sketch[")
      && String.is_substring label ~substring:"mma-cpu" );
  ( Autotune.Seam.set Autotune.on_candidate_preflight @@ fun _ ->
    if !mma_attempt then Int.incr mma_windows );
  ( Autotune.Seam.set Autotune.on_candidate_timed @@ fun _ ~timed_so_far:_ ->
    if !mma_attempt then (
      injected_mma := true;
      raise Stdlib.Exit) );
  Exn.protect
    ~finally:(fun () ->
      Autotune.Seam.set Autotune.on_candidate_attempt old_attempt;
      Autotune.Seam.set Autotune.on_candidate_preflight old_preflight;
      Autotune.Seam.set Autotune.on_candidate_timed old_timed)
    ~f:(fun () ->
      match
        Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
          ~report:(fun r -> partial_mma := Some r)
          (Context.cpu ()) mm_comp Ir.Indexing.Empty
      with
      | ctx, _ -> Context.release ctx
      | exception Stdlib.Exit when !injected_mma -> ());
  (match !partial_mma with
  | Some r when !injected_mma ->
      p "partial report retains admitted MMA timing"
        (!mma_windows > 0
        && r.Autotune.mma_timed = !mma_windows
        && Float.is_finite r.Autotune.mma_best_ms
        && match r.Autotune.outcome with Autotune.Search_died _ -> true | _ -> false)
  | Some r
    when completed r && !mma_windows > 0
         && r.Autotune.mma_timed = !mma_windows
         && (not (Float.is_finite r.Autotune.mma_best_ms))
         && r.Autotune.timings_contended >= !mma_windows ->
      skipped ~aggregation:`Environment ~backend:"cc" "partial report retains admitted MMA timing"
  | _ -> fail "expected an admitted MMA failure injection");

  (* On GPU the serial baseline binds no hardware dimension and is never timed. The first admitted
     candidate must therefore replace the infinite incumbent, irrespective of host timing noise.
     Cutting here pins the partial winner's time and identity together. *)
  let best_claim = "partial report replaces the unmeasured incumbent after admission" in
  (if not is_gpu then skipped ~backend:backend_name best_claim
   else
     let partial_best = ref None and injected_best = ref false and attempt = ref "" in
     let old_attempt = Autotune.Seam.get Autotune.on_candidate_attempt
     and old_timed = Autotune.Seam.get Autotune.on_candidate_timed in
     (Autotune.Seam.set Autotune.on_candidate_attempt @@ fun label -> attempt := label);
     ( Autotune.Seam.set Autotune.on_candidate_timed @@ fun _ ~timed_so_far ->
       if timed_so_far = 1 then (
         injected_best := true;
         raise Stdlib.Exit) );
     Exn.protect
       ~finally:(fun () ->
         Autotune.Seam.set Autotune.on_candidate_attempt old_attempt;
         Autotune.Seam.set Autotune.on_candidate_timed old_timed)
       ~f:(fun () ->
         match
           Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
             ~report:(fun r -> partial_best := Some r)
             (Context.auto ()) mm_comp Ir.Indexing.Empty
         with
         | ctx, _ -> Context.release ctx
         | exception Stdlib.Exit when !injected_best -> ());
     match !partial_best with
     | Some r when !injected_best ->
         p best_claim
           (r.Autotune.candidates_timed = 1
           && Float.is_finite r.Autotune.best_ms
           && String.equal r.Autotune.best_label !attempt
           && match r.Autotune.outcome with Autotune.Search_died _ -> true | _ -> false)
     | Some r
       when completed r && r.Autotune.candidates_timed = 0 && r.Autotune.candidates_contended > 0 ->
         skipped ~aggregation:`Environment ~backend:backend_name best_claim
     | _ -> fail "expected a first-admission partial best report");

  (* === Per-fission-segment sketches (F_sketch): qd = qa + qb (forced materialized), then the
     matmul qe = qd * qc. The chain fissions; covering zeros are per-cell companions on GPU
     (gh-ocannl-1175), while CPU keeps its whole-node form. [detect_matmul] must fire per segment
     and the sketch pipelines handle the site's initialization in either representation. === *)
  let q = 32 in
  let qav =
    Array.init (q * q) ~f:(Ll_test.cycle_flat ~dims:[| q; q |] ~modulus:11 ~offset:0. ~stride:0.125)
  in
  let qbv =
    Array.init (q * q) ~f:(Ll_test.cycle_flat ~dims:[| q; q |] ~modulus:7 ~offset:(-3.) ~stride:1.)
  in
  let qcv =
    Array.init (q * q) ~f:(Ll_test.cycle_flat ~dims:[| q; q |] ~modulus:5 ~offset:(-2.) ~stride:0.5)
  in
  let qa = TDSL.ndarray qav ~label:[ "qa" ] ~input_dims:[ q ] ~output_dims:[ q ] () in
  let qb = TDSL.ndarray qbv ~label:[ "qb" ] ~input_dims:[ q ] ~output_dims:[ q ] () in
  let qc = TDSL.ndarray qcv ~label:[ "qc" ] ~input_dims:[ q ] ~output_dims:[ q ] () in
  let%op qd0 = qa + qb in
  let%op qe0 = qd0 * qc in
  let fs_serial_comp =
    named "af_fs_serial" (Train.forward qe0)
    |> Ir.Assignments.with_requests [ (qd0.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let qsctx = Context.auto () in
  (* The per-segment claim's subject is the fissioned matmul segment's site, [qd0 * qc]; its
     capability is a property of that site's nodes, whatever the fission pipeline makes of the whole
     routine. *)
  let fs_mma = mma_capability qsctx ~a:qd0 ~b:qc ~d:qe0 in
  let qsctx, qsroutine =
    Context.compile ~lowered_transform:(fun opt -> [ opt ]) qsctx fs_serial_comp Ir.Indexing.Empty
  in
  let qsctx = Context.run qsctx qsroutine in
  let got_fs_serial = Context.get_values qsctx qe0.Tensor.value in
  let%op qd1 = qa + qb in
  let%op qe1 = qd1 * qc in
  let fs_comp =
    named "af_fs_tuned" (Train.forward qe1)
    |> Ir.Assignments.with_requests [ (qd1.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let fs_report = ref None in
  let fsctx = Context.auto () in
  let fsctx, fsroutine =
    without_seeded_singles @@ fun () ->
    Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
      ~report:(fun r -> fs_report := Some r)
      fsctx fs_comp Ir.Indexing.Empty
  in
  (* Twice, as [tune_mm] runs: the fissioned matmul's [`Zeros] segment (gh-ocannl-1625). *)
  let fsctx = Context.run (Context.run fsctx fsroutine) fsroutine in
  let got_fs = Context.get_values fsctx qe1.Tensor.value in
  (match !fs_report with
  | Some r ->
      (* The per-segment counter says that fission seeding happened; [mma_candidates] says a
         tensorized member actually reached candidate compile. The MMA counter is fission-scoped: a
         whole-routine MMA candidate cannot satisfy this assertion. *)
      p "per-segment sketch candidates seeded" (r.Autotune.fiss_sketch_candidates > 0);
      mma_claim ~capability:fs_mma "per-segment tensorized sketch candidates seeded"
        (r.Autotune.fiss_mma_candidates > 0);
      p "per-segment sketch candidates timed" (r.Autotune.fiss_sketch_timed > 0)
  | None ->
      p "per-segment sketch candidates seeded" false;
      p "per-segment tensorized sketch candidates seeded" false;
      p "per-segment sketch candidates timed" false);
  p_close "tuned fissioned matmul matches the serial twin" got_fs got_fs_serial ~tol:approx_tol;

  (* === Multi-site F_sketch enumeration: two matmul segments with different geometries in one
     fissioned chain. Each parameter set of each site must be proposed ALONE (the other segment
     falling back to its default preset), so the combined candidate count is [site_a + site_b] — no
     site's seed can mask another site's seeds from being timed. Zipped combos fail this: index
     pairing (n-th combo = every segment's n-th set) gives [max site_a site_b], and pinning the
     others to their first set adds masking through an invalid first seed (observed on cifar_conv,
     PR #174: the fc matmul's invalid packrest-grid seed masked the conv segments' row-block seed).
     Cross-segment combination is recovered by one extra composite candidate that applies each
     site's best-timed single simultaneously — counted in [fiss_sketch_timed] but not in the seeded
     [fiss_sketch_candidates]. === *)
  let q2 = 16 in
  let qc16v =
    Array.init (q2 * q)
      ~f:(Ll_test.cycle_flat ~dims:[| q2; q |] ~modulus:9 ~offset:(-4.) ~stride:0.25)
  in
  let qc16 = TDSL.ndarray qc16v ~label:[ "qc16" ] ~input_dims:[ q ] ~output_dims:[ q2 ] () in
  let tune_candidates tag comp y =
    let report = ref None in
    let ctx = Context.auto () in
    let ctx, routine =
      without_seeded_singles @@ fun () ->
      Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
        ?keep_fraction:multi_site_keep_fraction
        ~report:(fun r -> report := Some r)
        ctx (named tag comp) Ir.Indexing.Empty
    in
    (* Twice, as [tune_mm] runs (gh-ocannl-1625). *)
    let ctx = Context.run (Context.run ctx routine) routine in
    let got = Context.get_values ctx y.Tensor.value in
    match !report with
    | Some r ->
        accounting tag r;
        (r, got)
    | None ->
        fail "expected a multi-site report";
        Stdlib.exit 1
  in
  let%op qd2 = qa + qb in
  let qd2 = Tensor.with_forward_requests [ (qd2.Tensor.value, Ir.Tnode.Materialize) ] qd2 in
  let%op qe2 = qd2 * qc in
  let report_a, _ = tune_candidates "af_ms_a" (Train.forward qe2) qe2 in
  let%op qd3 = qa + qb in
  let qd3 = Tensor.with_forward_requests [ (qd3.Tensor.value, Ir.Tnode.Materialize) ] qd3 in
  let%op qf3 = qc16 * qd3 in
  let report_b, _ = tune_candidates "af_ms_b" (Train.forward qf3) qf3 in
  let%op qd4 = qa + qb in
  let%op qe4 = qd4 * qc in
  let%op qg4 = qc16 * qe4 in
  let ms_comp =
    Train.forward qg4
    |> Ir.Assignments.with_requests
         [ (qd4.Tensor.value, Ir.Tnode.Materialize); (qe4.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let report_ab, got_ms = tune_candidates "af_ms_ab" ms_comp qg4 in
  let%op qd5 = qa + qb in
  let%op qe5 = qd5 * qc in
  let%op qg5 = qc16 * qe5 in
  let ms_serial_comp =
    named "af_ms_serial" (Train.forward qg5)
    |> Ir.Assignments.with_requests
         [ (qd5.Tensor.value, Ir.Tnode.Materialize); (qe5.Tensor.value, Ir.Tnode.Materialize) ]
  in
  let msctx = Context.auto () in
  let msctx, msroutine =
    Context.compile ~lowered_transform:(fun opt -> [ opt ]) msctx ms_serial_comp Ir.Indexing.Empty
  in
  let msctx = Context.run msctx msroutine in
  let got_ms_serial = Context.get_values msctx qg5.Tensor.value in
  let cand_a = report_a.Autotune.fiss_sketch_candidates in
  let cand_b = report_b.Autotune.fiss_sketch_candidates in
  let cand_ab = report_ab.Autotune.fiss_sketch_candidates in
  let timed_ab = report_ab.Autotune.fiss_sketch_timed in
  let composite_eligible r =
    match r.Autotune.fiss_sketch_composite with
    | `Proposed | `Refused | `Timed -> true
    | `Ineligible | `Singles_refused -> false
  in
  let composite_timed r =
    match r.Autotune.fiss_sketch_composite with
    | `Refused | `Timed -> true
    | `Ineligible | `Singles_refused | `Proposed -> false
  in
  let eligible = composite_eligible report_ab in
  Stdio.eprintf "multi-site composite (not part of the golden): %s\n"
    (match report_ab.Autotune.fiss_sketch_composite with
    | `Ineligible -> "ineligible"
    | `Singles_refused -> "missing singles were refused"
    | `Proposed -> "proposed without a completed window"
    | `Refused -> "composite window refused"
    | `Timed -> "composite window admitted");
  p "multi-site: both sites seed per-segment sketches" (cand_a > 1 && cand_b > 1);
  p "multi-site: unmasked singles combo count (a + b)" (cand_ab = cand_a + cand_b);
  p "multi-site: best-timed singles recombined into a composite candidate"
    (* Refused single windows still count as timed, but cannot staff a composite. The eligibility
       fact comes from usable singles for two distinct segments, never from a report-wide contention
       waiver. Every eligible composite must reach its own window. *)
    (((not eligible) || composite_timed report_ab)
    &&
    if is_cpu then
      (* A staffed search (config [autotune_staffed_singles], gh-ocannl-1138) times its composite as
         its last accepted staffed single, not as a window of its own. *)
      timed_ab = cand_ab + if Autotune.staffed_singles_setting () then 0 else Bool.to_int eligible
    else timed_ab > 0);
  p_close "multi-site: tuned two-matmul chain matches the serial twin" got_ms got_ms_serial
    ~tol:approx_tol;

  (* A post-admission failure must not erase the window from the partial report. The attempt label
     identifies the coarse multi-entry candidate; the timed hook guarantees that the injection
     happens after admission, not merely after dispatch. Pin this report-ordering control to cc,
     where the normal leg's exact singles count establishes that both sites are viable; GPU
     transform-capability differences must not gate a bookkeeping control. *)
  let partial = ref None and injected = ref false and composite_attempt = ref false in
  let old_attempt = Autotune.Seam.get Autotune.on_candidate_attempt in
  let old_timed = Autotune.Seam.get Autotune.on_candidate_timed in
  ( Autotune.Seam.set Autotune.on_candidate_attempt @@ fun label ->
    composite_attempt :=
      String.is_prefix label ~prefix:"F_sketch["
      && (not (String.is_prefix label ~prefix:"F_sketch[fine "))
      && (String.mem label ',' || String.is_substring label ~substring:" | staff ") );
  ( Autotune.Seam.set Autotune.on_candidate_timed @@ fun _ ~timed_so_far:_ ->
    if !composite_attempt then (
      injected := true;
      raise Stdlib.Exit) );
  Exn.protect
    ~finally:(fun () ->
      Autotune.Seam.set Autotune.on_candidate_attempt old_attempt;
      Autotune.Seam.set Autotune.on_candidate_timed old_timed)
    ~f:(fun () ->
      match
        Autotune.tune ~beam_width:2 ~rounds:0 ~repeats:1 ~cache_dir:""
          ?keep_fraction:multi_site_keep_fraction
          ~report:(fun r -> partial := Some r)
          (Context.cpu ()) (named "af_ms_partial" ms_comp) Ir.Indexing.Empty
      with
      | ctx, _ -> Context.release ctx
      | exception Stdlib.Exit when !injected -> ());
  let partial_claim = "multi-site: partial report retains admitted composite timing" in
  (match !partial with
  | Some r when !injected ->
      p partial_claim
        (Poly.equal r.Autotune.fiss_sketch_composite `Timed
        && r.Autotune.fiss_sketch_timed > 0
        && (if Autotune.staffed_singles_setting () then
              (* Cut at the first staffed window, the first composite a staffed search times. *)
              r.Autotune.fiss_sketch_staffed_timed = 1
            else r.Autotune.fiss_sketch_timed = r.Autotune.fiss_sketch_candidates + 1)
        && match r.Autotune.outcome with Autotune.Search_died _ -> true | _ -> false)
  | Some r -> (
      if not (completed r) then fail "untriggered injection did not complete its search";
      match r.Autotune.fiss_sketch_composite with
      | `Singles_refused | `Refused -> skipped ~aggregation:`Environment ~backend:"cc" partial_claim
      | `Ineligible | `Proposed | `Timed -> p partial_claim false)
  | None -> fail "expected the post-admission search report");

  (* --- timing_ctx on a different backend is rejected (Codex P2 on PR #109): candidates timed
     elsewhere do not predict the target device, and the winner would be cached under the target
     backend's key without ever having been timed on it. sync_cc vs multicore_cc are both always
     available. --- *)
  p "timing_ctx on a different backend rejected"
    (match
       Autotune.tune ~rounds:0 ~repeats:1 ~cache_dir:"" ~timing_ctx:(Context.cpu ~threads:4 ())
         (Context.cpu ()) mm_comp Ir.Indexing.Empty
     with
    | _ -> false
    | exception Invalid_argument msg -> String.is_substring msg ~substring:"same backend")
