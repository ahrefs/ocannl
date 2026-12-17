(* Fast scripted [cc] twin of [autotune_fission_sketch] (follow-up from
   lukstafi/ocannl-staging#2771, item B21).

   [autotune_fission_sketch] is an unscripted [@slow] test that times real searches across backends,
   so [tools/tuner-trace-parity.sh] skips it as expected noise. This twin pins the fission-sketch
   candidate generation, ranking, cache replay, and multi-site recombination paths on [cc] under
   [Fissioned_chain.small_menu] and deterministic [Scripted_search] timings, leaving [~log] and
   [~progress] un-silenced so [tools/tuner-trace-parity.sh] automatically derives and compares its
   traces across G12/G13 tuner refactors. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module SC = Ir.Schedule_cache
module Asgns = Ir.Assignments
module Cache_plant = Test_utils.Cache_plant
open Verdict.Claims

let () = Fissioned_chain.small_menu ()
let approx_tol _ = 1e-2

let replayed (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Cache_replay -> true | _ -> false

let searched (r : Autotune.report) =
  match r.Autotune.outcome with Autotune.Searched -> true | _ -> false

let nonzero name (a : float array) =
  if not (Array.exists a ~f:(fun x -> Float.(x <> 0.))) then
    failwith (name ^ ": the reference is all zeros — parity checks against it are vacuous");
  a

let named name (comp : Asgns.comp) : Asgns.comp =
  { comp with asgns = Asgns.Block_comment (name, comp.asgns) }

let is_fiss_mma label =
  String.is_prefix label ~prefix:"F_sketch[" && String.is_substring label ~substring:"mma-cpu"

let f_sketch_entries label =
  let body =
    String.chop_prefix_exn label ~prefix:"F_sketch["
    |> String.chop_suffix_exn ~suffix:"]"
    |> String.chop_prefix_if_exists ~prefix:"fine "
  in
  let body =
    match String.substr_index body ~pattern:" | staff " with
    | Some i -> String.prefix body i
    | None -> body
  in
  if String.is_empty body then [] else String.split body ~on:','

let serial_values_and_plant ~tag comp (output : Tensor.t) =
  let root = Context.cpu () in
  let opt_ref = ref None in
  let ctx, routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        opt_ref := Some opt;
        [ opt ])
      root comp Ir.Indexing.Empty
  in
  let ctx = Context.run ctx routine in
  let values = Context.get_values ctx output.Tensor.value in
  let canon = SC.canonicalize (Option.value_exn ~here:[%here] !opt_ref) in
  let root_tid = Context.timing_identity root in
  let plant_info =
    ( Option.is_some root_tid,
      Context.backend_name root,
      Context.backend_facts root,
      root_tid,
      Context.hardware_limits root,
      Context.codegen_capabilities root,
      canon )
  in
  Context.release ctx;
  Context.release root;
  (nonzero tag values, plant_info)

let serial_values ~tag comp (output : Tensor.t) = fst (serial_values_and_plant ~tag comp output)

let plant_entry ~cache_dir (_id, backend, facts, timing_identity, limits, capabilities, canon) =
  Cache_plant.plant ~cache_dir ~backend ~facts ~timing_identity ~limits ~capabilities canon

let double_run_tune ?settings ?timing_ctx ~beam_width ~rounds ~cache_dir ~measure ~output comp =
  let report = ref None in
  let (got, identity, ios), record =
    Scripted_search.scripted ?settings ~measure (fun () ->
        let root = Context.cpu () in
        let tctx = Option.map timing_ctx ~f:(fun mk -> mk ()) in
        let search_ctx = Option.value tctx ~default:root in
        let identity = Option.is_some (Context.timing_identity search_ctx) in
        Exn.protect
          ~finally:(fun () ->
            Option.iter tctx ~f:Context.release;
            Context.release root)
          ~f:(fun () ->
            let (ctx, routine), ios =
              SC.recording_cache_io (fun () ->
                  Autotune.tune ~beam_width ~rounds ~repeats:1 ~cache_dir ?timing_ctx:tctx
                    ~report:(fun r -> report := Some r)
                    root comp Ir.Indexing.Empty)
            in
            let ctx = Context.run (Context.run ctx routine) routine in
            let values = Context.get_values ctx output.Tensor.value in
            Context.release ctx;
            (values, identity, ios)))
  in
  let report = Option.value_exn ~here:[%here] !report in
  (report, got, record.windows, identity, ios)

let () =
  let cache_chain = "autotune_cache_fss_chain" in
  let cache_mm = "autotune_cache_fss_mm" in
  Scripted_search.clear_cache_dir cache_chain;
  Scripted_search.clear_cache_dir cache_mm;
  let ledger = Cache_plant.store_ledger () in

  (* === Leg 1: fissionable chain (d = a + b materialized, e = d *. d^T), search -> hit -> stale
     default fingerprint === *)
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
  let a = TDSL.ndarray av ~label:[ "fss_a" ] ~output_dims:[ n; n ] () in
  let b = TDSL.ndarray bv ~label:[ "fss_b" ] ~output_dims:[ n; n ] () in
  let%op d = a + b in
  Train.set_materialized d.Tensor.value;
  let%op e = d *. (d ++ "ij=>ji") in
  let chain_comp = named "fss_chain" (Train.forward e) in
  let chain_measure (w : Scripted_search.window) =
    if String.is_prefix w.label ~prefix:"F_preset[" then 1.0 +. (0.01 *. Float.of_int w.ordinal)
    else if String.equal w.label "baseline" then 4.0
    else 2.0 +. (0.01 *. Float.of_int w.ordinal)
  in
  let obs_c1 =
    Scripted_search.search ~output:e ~cache_dir:cache_chain ~beam_width:2 ~rounds:1 ~tag:"fss_c1"
      ~measure:chain_measure chain_comp
  in
  let obs_c2 =
    Scripted_search.search ~output:e ~cache_dir:cache_chain ~beam_width:2 ~rounds:1 ~tag:"fss_c2"
      ~measure:chain_measure chain_comp
  in
  p "chain: cold search completed and crowned a fissioned candidate"
    (searched obs_c1.report && obs_c1.report.Autotune.fissioned
    && obs_c1.report.Autotune.candidates_timed >= 2);
  p "chain: default reference measured and winner beats default"
    (match obs_c1.report.Autotune.default_ms with
    | Some d_ms -> Float.(obs_c1.report.Autotune.best_ms <= d_ms)
    | None -> false);
  Cache_plant.unless_unkeyed_or_refused
    ~identity:(obs_c1.identity && obs_c2.identity)
    (obs_c1.ios @ obs_c2.ios)
    "chain: second call hits the cache and preserves fissioned crown and default_ms"
    (replayed obs_c2.report && obs_c2.report.Autotune.fissioned
    && Option.is_some obs_c2.report.Autotune.default_ms);
  p_close "chain: searched values match expected" obs_c1.output expected_e ~tol:approx_tol;
  p_close "chain: cached replay values match expected" obs_c2.output expected_e ~tol:approx_tol;

  (* Rewrite stored entry's default_fingerprint to verify stale reference is dropped while hit
     survives. *)
  let bctx = Context.cpu () in
  let bctx_tid = Context.timing_identity bctx in
  let bctx_identity = Option.is_some bctx_tid in
  let base_opt = ref None in
  let bctx2, _ =
    Context.compile
      ~lowered_transform:(fun opt ->
        base_opt := Some opt;
        [ opt ])
      bctx chain_comp Ir.Indexing.Empty
  in
  let base_canon = SC.canonicalize (Option.value_exn ~here:[%here] !base_opt) in
  let bctx_backend = Context.backend_name bctx
  and bctx_facts = Context.backend_facts bctx
  and bctx_limits = Context.hardware_limits bctx
  and bctx_caps = Context.codegen_capabilities bctx in
  let regime =
    SC.resolve_regime ~facts:bctx_facts ~limits:bctx_limits ~capabilities:bctx_caps
      ~backend:bctx_backend ()
  in
  let key_chain = SC.cache_key ~timing_identity:bctx_tid ~regime base_canon in
  Context.release bctx2;
  Context.release bctx;
  let stale_lookup, stale_lookup_ios =
    SC.recording_cache_io (fun () -> SC.lookup ~dir:cache_chain ~key:key_chain)
  in
  let chain_extra_store_ios =
    match stale_lookup with
    | Some stale_entry ->
        let (), stale_store_ios =
          SC.recording_cache_io (fun () ->
              SC.store ~dir:cache_chain ~key:key_chain
                { stale_entry with SC.default_fingerprint = Some "a-different-config" })
        in
        let obs_c3 =
          Scripted_search.search ~output:e ~cache_dir:cache_chain ~beam_width:2 ~rounds:1
            ~tag:"fss_c3" ~measure:chain_measure chain_comp
        in
        Cache_plant.unless_unkeyed_or_refused
          ~identity:(obs_c1.identity && bctx_identity && obs_c3.identity)
          (obs_c1.ios @ stale_lookup_ios @ stale_store_ios @ obs_c3.ios)
          "chain: stale default_fingerprint drops default_ms while keeping cache hit"
          (replayed obs_c3.report && Option.is_none obs_c3.report.Autotune.default_ms);
        p_close "chain: stale-fingerprint replay values match expected" obs_c3.output expected_e
          ~tol:approx_tol;
        stale_store_ios
    | None ->
        let chain_ios = obs_c1.ios @ stale_lookup_ios in
        Cache_plant.unless_unkeyed_or_refused
          ~identity:(obs_c1.identity && bctx_identity)
          chain_ios "chain: stale default_fingerprint drops default_ms while keeping cache hit"
          false;
        Cache_plant.unless_unkeyed_or_refused
          ~identity:(obs_c1.identity && bctx_identity)
          chain_ios "chain: stale-fingerprint replay values match expected" false;
        (* Attempt a second independent keyed store into [cache_chain] even when [stale_lookup]
           missed so [not_every_store_refused] always judges two attempts in [cache_chain]. *)
        Cache_plant.plant ~cache_dir:cache_chain ~backend:bctx_backend ~facts:bctx_facts
          ~timing_identity:bctx_tid ~limits:bctx_limits ~capabilities:bctx_caps base_canon
  in
  Cache_plant.charge ledger ~dir:cache_chain ~bound:1
    { Cache_plant.keyed = obs_c1.identity; ios = obs_c1.ios };
  Cache_plant.charge ledger ~dir:cache_chain ~bound:0
    { Cache_plant.keyed = obs_c2.identity; ios = obs_c2.ios };
  Cache_plant.charge ledger ~dir:cache_chain ~bound:1
    { Cache_plant.keyed = bctx_identity; ios = chain_extra_store_ios };
  Cache_plant.judge_stores ledger ~dir:cache_chain
    "chain: not every schedule-cache store was refused";

  (* === Leg 2: whole-routine 32x32 matmul sketch with timing_ctx (search -> hit) === *)
  let m = 32 in
  let mav =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:13 ~offset:0. ~stride:0.25)
  in
  let mbv =
    Array.init (m * m) ~f:(Ll_test.cycle_flat ~dims:[| m; m |] ~modulus:17 ~offset:(-8.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "fss_ma" ] ~input_dims:[ m ] ~output_dims:[ m ] () in
  let mb = TDSL.ndarray mbv ~label:[ "fss_mb" ] ~input_dims:[ m ] ~output_dims:[ m ] () in
  let%op mc0 = ma * mb in
  let got_mm_serial, mm_plant_info =
    serial_values_and_plant ~tag:"fss_mm_serial" (named "fss_mm_serial" (Train.forward mc0)) mc0
  in
  let mm_plant_id, _, _, _, _, _, _ = mm_plant_info in
  let%op mc1 = ma * mb in
  let mm_comp = named "fss_mm_tuned" (Train.forward mc1) in
  let mm_measure (w : Scripted_search.window) =
    if
      String.is_prefix w.label ~prefix:"W_sketch["
      && String.is_substring w.label ~substring:"mma-cpu"
    then 0.5 +. (0.01 *. Float.of_int w.ordinal)
    else if String.is_prefix w.label ~prefix:"W_sketch[" then 1.5 +. (0.01 *. Float.of_int w.ordinal)
    else 3.0 +. (0.01 *. Float.of_int w.ordinal)
  in
  let mr1, got_mm1, _, mm1_id, mm1_ios =
    double_run_tune ~timing_ctx:Context.cpu ~beam_width:2 ~rounds:0 ~cache_dir:cache_mm
      ~measure:mm_measure ~output:mc1 mm_comp
  in
  let mr2, got_mm2, _, mm2_id, mm2_ios =
    double_run_tune ~timing_ctx:Context.cpu ~beam_width:2 ~rounds:0 ~cache_dir:cache_mm
      ~measure:mm_measure ~output:mc1 mm_comp
  in
  p "matmul: whole-routine sketch and MMA candidates seeded outside fission counter"
    (searched mr1
    && mr1.Autotune.sketch_candidates > 0
    && mr1.Autotune.mma_candidates > 0
    && mr1.Autotune.fiss_mma_candidates < mr1.Autotune.mma_candidates);
  Cache_plant.unless_unkeyed_or_refused ~identity:(mm1_id && mm2_id) (mm1_ios @ mm2_ios)
    "matmul: second call replays cached crown" (replayed mr2);
  p_close "matmul: searched routine matches serial twin on double run" got_mm1 got_mm_serial
    ~tol:approx_tol;
  p_close "matmul: cached replay matches serial twin on double run" got_mm2 got_mm_serial
    ~tol:approx_tol;
  (* Second independent keyed store into [cache_mm] after [mr2] has replayed, so persistent store
     refusals in [cache_mm] cannot turn replay coverage into a permanent skip. *)
  let mm_plant_ios = plant_entry ~cache_dir:cache_mm mm_plant_info in
  Cache_plant.charge ledger ~dir:cache_mm ~bound:1 { Cache_plant.keyed = mm1_id; ios = mm1_ios };
  Cache_plant.charge ledger ~dir:cache_mm ~bound:0 { Cache_plant.keyed = mm2_id; ios = mm2_ios };
  Cache_plant.charge ledger ~dir:cache_mm ~bound:1
    { Cache_plant.keyed = mm_plant_id; ios = mm_plant_ios };
  Cache_plant.judge_stores ledger ~dir:cache_mm "matmul: not every schedule-cache store was refused";

  (* === Leg 3: single-site per-fission-segment sketches (F_sketch) === *)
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
  let qa = TDSL.ndarray qav ~label:[ "fss_qa" ] ~input_dims:[ q ] ~output_dims:[ q ] () in
  let qb = TDSL.ndarray qbv ~label:[ "fss_qb" ] ~input_dims:[ q ] ~output_dims:[ q ] () in
  let qc = TDSL.ndarray qcv ~label:[ "fss_qc" ] ~input_dims:[ q ] ~output_dims:[ q ] () in
  let%op qd0 = qa + qb in
  Train.set_materialized qd0.Tensor.value;
  let%op qe0 = qd0 * qc in
  let got_fs_serial =
    serial_values ~tag:"fss_fs_serial" (named "fss_fs_serial" (Train.forward qe0)) qe0
  in
  let%op qd1 = qa + qb in
  Train.set_materialized qd1.Tensor.value;
  let%op qe1 = qd1 * qc in
  (* Decreasing times over admitted MMA sketches make the last admitted MMA sketch fastest, so
     neither a keep-first bug nor a declined-MMA fallback can satisfy the crown claim. *)
  let fs_measure (w : Scripted_search.window) =
    if is_fiss_mma w.label then Float.max 0.1 (0.9 -. (0.01 *. Float.of_int w.ordinal))
    else if String.is_prefix w.label ~prefix:"F_sketch[" then 1.5 +. (0.01 *. Float.of_int w.ordinal)
    else 3.0 +. (0.01 *. Float.of_int w.ordinal)
  in
  let fs_report, got_fs, windows_fs, _, _ =
    double_run_tune
      ~settings:
        [
          ("autotune_seeded_singles", "false");
          ("autotune_staffed_singles", "false");
          ("autotune_finals_margin", "0");
        ]
      ~beam_width:2 ~rounds:0 ~cache_dir:"" ~measure:fs_measure ~output:qe1
      (named "fss_fs_tuned" (Train.forward qe1))
  in
  let admitted_fiss_mma = List.filter windows_fs ~f:(fun (w, _) -> is_fiss_mma w.label) in
  let fastest_fiss_mma =
    List.min_elt admitted_fiss_mma ~compare:(fun (_, a) (_, b) -> Float.compare a b)
  in
  p "fission sketch: per-segment sketch and MMA candidates seeded and timed"
    (searched fs_report
    && fs_report.Autotune.fiss_sketch_candidates > 0
    && fs_report.Autotune.fiss_mma_candidates > 0
    && fs_report.Autotune.fiss_sketch_timed > 0);
  p_exists "fission sketch: at least one per-segment MMA sketch was admitted and timed"
    (Scripted_search.measured windows_fs)
    ~f:is_fiss_mma;
  p "fission sketch: scripted fastest admitted MMA sketch is crowned"
    (match fastest_fiss_mma with
    | Some (w, _) -> String.equal fs_report.Autotune.best_label w.label
    | None -> false);
  p_close "fission sketch: tuned fissioned matmul matches serial twin on double run" got_fs
    got_fs_serial ~tol:approx_tol;

  (* === Leg 4: multi-site F_sketch enumeration and composite recombination === *)
  let q2 = 16 in
  let qc16v =
    Array.init (q2 * q)
      ~f:(Ll_test.cycle_flat ~dims:[| q2; q |] ~modulus:9 ~offset:(-4.) ~stride:0.25)
  in
  let qc16 = TDSL.ndarray qc16v ~label:[ "fss_qc16" ] ~input_dims:[ q ] ~output_dims:[ q2 ] () in
  (* Decreasing times over unmasked singles make the last admitted single of each segment fastest,
     so recombination must pick the fastest single per segment rather than the first or slowest. *)
  let ms_measure (w : Scripted_search.window) =
    if Fissioned_chain.is_composite w.label then 0.4 +. (0.001 *. Float.of_int w.ordinal)
    else if Fissioned_chain.is_single w.label then
      Float.max 0.7 (2.0 -. (0.01 *. Float.of_int w.ordinal))
    else 4.0 +. (0.01 *. Float.of_int w.ordinal)
  in
  let ms_settings =
    [
      ("autotune_seeded_singles", "false");
      ("autotune_staffed_singles", "false");
      ("autotune_finals_margin", "0");
      ("autotune_composite_playoff_width", "0");
    ]
  in
  let tune_ms tag comp output =
    double_run_tune ~settings:ms_settings ~beam_width:2 ~rounds:0 ~cache_dir:"" ~measure:ms_measure
      ~output (named tag comp)
  in
  let%op qd3 = qa + qb in
  Train.set_materialized qd3.Tensor.value;
  let%op qf3 = qc16 * qd3 in
  let report_b, _, _, _, _ = tune_ms "fss_ms_b" (Train.forward qf3) qf3 in
  let qg_ab, ms_comp = Fissioned_chain.chain_with_output () in
  let got_ms_serial =
    serial_values ~tag:"fss_ms_serial" (named "fss_ms_serial" (Ll_test.unowned_copy ms_comp)) qg_ab
  in
  let report_ab, got_ms, windows_ab, _, _ = tune_ms "fss_ms_ab" ms_comp qg_ab in
  let measured_ab = Scripted_search.measured windows_ab in
  Fissioned_chain.menu_claim measured_ab;
  (* Reuse Leg 3's single-site [qd * qc] search as site A rather than searching the same site
     twice. *)
  let cand_a = fs_report.Autotune.fiss_sketch_candidates
  and cand_b = report_b.Autotune.fiss_sketch_candidates
  and cand_ab = report_ab.Autotune.fiss_sketch_candidates
  and timed_ab = report_ab.Autotune.fiss_sketch_timed in
  let singles_ab = List.filter windows_ab ~f:(fun (w, _) -> Fissioned_chain.is_single w.label) in
  let fastest_per_segment =
    List.sort_and_group singles_ab ~compare:(fun (wa, _) (wb, _) ->
        String.compare (Fissioned_chain.segment_of wa.label) (Fissioned_chain.segment_of wb.label))
    |> List.filter_map ~f:(fun grp ->
        List.min_elt grp ~compare:(fun (_, a) (_, b) -> Float.compare a b)
        |> Option.map ~f:(fun ((w : Scripted_search.window), _) ->
            List.hd_exn (f_sketch_entries w.label)))
    |> List.sort ~compare:String.compare
  in
  let composites_ab =
    List.filter windows_ab ~f:(fun (w, _) -> Fissioned_chain.is_composite w.label)
  in
  p "multi-site: both sites seed multiple per-segment sketches" (cand_a > 1 && cand_b > 1);
  p "multi-site: unmasked singles combo count equals a + b" (cand_ab = cand_a + cand_b);
  p "multi-site: best-timed singles recombined into one timed composite"
    (Poly.equal report_ab.Autotune.fiss_sketch_composite `Timed
    && timed_ab = cand_ab + 1
    && List.length composites_ab = 1);
  p "multi-site: recombined composite pairs the fastest admitted single of each segment"
    (match composites_ab with
    | [ (comp_w, _) ] ->
        List.length fastest_per_segment = 2
        && List.equal String.equal
             (List.sort (f_sketch_entries comp_w.label) ~compare:String.compare)
             fastest_per_segment
    | _ -> false);
  p "multi-site: recombined composite is crowned"
    (match composites_ab with
    | [ (comp_w, _) ] -> String.equal report_ab.Autotune.best_label comp_w.label
    | _ -> false);
  p_close "multi-site: tuned two-matmul chain matches serial twin on double run" got_ms
    got_ms_serial ~tol:approx_tol
