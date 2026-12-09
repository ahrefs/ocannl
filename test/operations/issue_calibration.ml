(* gh-ocannl-1442: the issue-rate calibration behind tools/calibrate_issue_rate.exe.

   [Calibrate.fit_issue_rate] fits [time = latency + ops / rate] by Theil-Sen (median pairwise slope
   and median intercept) over a sweep of the seeded sketch; its readings are exercised on synthetic
   sweeps -- an exact line, a high-k rate drop (the rog k >= 16384 spill that gave OLS a negative
   intercept and 2.04 relative residual), a low-k launch floor, a sweep whose time does not grow,
   too few points -- and [Calibrate.issue_sweep] is run on the configured backend: at toy extents on
   CUDA and HIP, where only structural facts are claimed (every point seeded one scalar kernel whose
   operations grow with the extent), and elsewhere, where the seeded default does not apply and the
   sweep must refuse rather than time the default's kernel under the sketch's name. No time reaches
   the golden. *)

(* cc-fp-contract: not-executed -- the bitwise claim compares two fill fits computed in OCaml over
   synthetic sweeps *)

open Base
open Verdict.Claims
module Cal = Ocannl.Calibrate

let point ~ops ~ms =
  {
    Cal.ip_k = 1;
    ip_scalar_ops = ops;
    ip_mma_ops = 0;
    ip_kernels = 1;
    ip_ms = ms;
    ip_rank_ms = None;
    ip_bound_ms = None;
    ip_contexts = [];
  }

let close name got want = Verdict.within name got want ~tol:(fun w -> 1e-9 *. Float.abs w)

let () =
  (* 2e12 operations/s with a 0.1 ms intercept: exact dyadic-free inputs, so compare closely. *)
  let line =
    List.map [ 1; 2; 4; 8 ] ~f:(fun g ->
        point ~ops:(g * 1_000_000_000) ~ms:(0.1 +. (0.5 *. Float.of_int g)))
  in
  (let label = "an exact line fits its rate and intercept" in
   p label
     (match Cal.fit_issue_rate line with
     | Cal.Issue_fit { rate; latency_ms; max_residual; points } ->
         close label [| rate; latency_ms |] [| 2e12; 0.1 |]
         && Float.(max_residual < 1e-9)
         && points = 4
     | Cal.Issue_unfittable _ -> false));
  (let label = "points without operations are not fitted" in
   p label
     (match Cal.fit_issue_rate (point ~ops:0 ~ms:5. :: line) with
     | Cal.Issue_fit { rate; points; _ } -> close label [| rate |] [| 2e12 |] && points = 4
     | Cal.Issue_unfittable _ -> false));
  p "a time that does not grow with the operations fits nothing"
    (match Cal.fit_issue_rate [ point ~ops:1_000 ~ms:2.; point ~ops:2_000 ~ms:1. ] with
    | Cal.Issue_unfittable _ -> true
    | Cal.Issue_fit _ -> false);
  p "one operation count fits nothing"
    (match Cal.fit_issue_rate [ point ~ops:1_000 ~ms:1.; point ~ops:1_000 ~ms:1.1 ] with
    | Cal.Issue_unfittable _ -> true
    | Cal.Issue_fit _ -> false);
  (* gh-ocannl-1442 / #1537: a high-k slowdown (rog's k >= 16384 drop on the 512x512 sweep) tilts
     OLS's slope and drives its intercept negative, inflating small-k relative residuals; Theil-Sen
     keeps the unperturbed regime's rate and positive intercept. *)
  let high_k_drop =
    List.map [ 256; 512; 1024; 2048; 4096; 8192; 16384; 32768 ] ~f:(fun k ->
        let ops = 2 * 512 * 512 * k in
        let r = if k < 16384 then 3.6e12 else 2.7e12 in
        { (point ~ops ~ms:(0.015 +. (Float.of_int ops /. r *. 1e3))) with Cal.ip_k = k })
  in
  (let label = "a high-k rate drop leaves the fitted rate and positive intercept intact" in
   p label
     (match Cal.fit_issue_rate high_k_drop with
     | Cal.Issue_fit { rate; latency_ms; max_residual; points } ->
         close label [| rate; latency_ms |] [| 3.6e12; 0.015 |]
         && Float.(max_residual < 0.3)
         && points = 8
     | Cal.Issue_unfittable _ -> false));
  (* A low-k launch floor (like tuf's small-kernel floor) leaves the steady-state rate intact. *)
  let low_k_floor =
    List.map [ 256; 512; 1024; 2048; 4096; 8192; 16384; 32768 ] ~f:(fun k ->
        let ops = 2 * 512 * 512 * k in
        let linear = 0.01 +. (Float.of_int ops /. 2.0e12 *. 1e3) in
        { (point ~ops ~ms:(Float.max 0.15 linear)) with Cal.ip_k = k })
  in
  let label = "a low-k launch floor leaves the steady-state rate and intercept intact" in
  p label
    (match Cal.fit_issue_rate low_k_floor with
    | Cal.Issue_fit { rate; latency_ms; points; _ } ->
        close label [| rate; latency_ms |] [| 2.0e12; 0.01 |] && points = 8
    | Cal.Issue_unfittable _ -> false)

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let seeds_here = Autotune.seeded_default_backend (Context.backend_facts_of_name backend_name)

let () =
  let ks = [ 64; 256 ] in
  let sweep () = Cal.issue_sweep ~m:256 ~n:256 ~ks ~repeats:1 (Context.auto ()) in
  (* One golden on every backend: each claim is gated, and a closed gate prints the same row. *)
  let points = if seeds_here then sweep () else [] in
  gated_all ~min:(List.length ks) ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP every swept extent is timed, seeded as one scalar kernel's contraction" points
    ~f:(fun pt -> Float.(pt.Cal.ip_ms > 0.) && pt.Cal.ip_scalar_ops > 0 && pt.Cal.ip_mma_ops = 0);
  gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP the kernel's operations grow with the reduction extent"
    (match points with [ a; b ] -> b.Cal.ip_scalar_ops > a.Cal.ip_scalar_ops | _ -> false);
  gated ~when_:(not seeds_here) ~on:backend_name
    "where the seeded default does not apply, the sweep refuses rather than time the default"
    ((not seeds_here)
    &&
    match sweep () with
    | _ -> false
    | exception Utils.User_error msg -> String.is_substring msg ~substring:"does not apply")

(* gh-ocannl-1479: the launch-fill fit. Synthetic sweeps generated from the capped fill at P = 70, t
   = 128 and a 4e12 full-fill rate, over two block widths (64 and 256 threads) from 1 block to many:
   the fit recovers t, the rate and the intercept, the same points' raw-operation line reads a
   fill-depressed rate (the pre-fill fit's reading), and the uncapped form fits worse. A sweep that
   never leaves full fill identifies no saturation, and tile-MMA work or too few points refuse. *)
let () =
  let np = 70 and t = 128 and rate = 4e12 and latency = 0.01 in
  let context ?chains ~blocks ~threads ~ops ~tile () =
    {
      Ir.Cost_model.lc_blocks = blocks;
      lc_threads = threads;
      lc_tile_mma = tile;
      lc_chains = chains;
      lc_ops = ops;
    }
  in
  let lpoint ?(tile = false) ?chains ~blocks ~threads ops =
    let contexts = [ context ?chains ~blocks ~threads ~ops ~tile () ] in
    let eff = Cal.effective_ops ~multiprocessors:np ~fill_threads:t contexts in
    {
      Cal.lp_geometry = Printf.sprintf "t%d" threads;
      lp_m = blocks;
      lp_n = 1;
      lp_k = 1;
      lp_contexts = contexts;
      lp_ms = eff /. rate *. 1e3;
    }
  in
  let sweep =
    List.map [ 1; 4; 16; 64; 256; 1024 ] ~f:(fun b ->
        lpoint ~blocks:b ~threads:64 ((1 lsl 31) + (b * 4096)))
    @ List.map [ 1; 4; 16; 64; 256 ] ~f:(fun b ->
        lpoint ~blocks:b ~threads:256 ((1 lsl 30) + (b * 8192)))
  in
  let rel name got want =
    Verdict.within name [| got |] [| want |] ~tol:(fun w -> 1e-6 *. Float.abs w)
  in
  (let label = "the fill fit recovers the saturating threads and the full-fill rate" in
   p label
     (match Cal.fit_fill ~multiprocessors:np sweep with
     | Cal.Fill_fit f -> f.saturation = t && rel label f.rate rate && Float.(f.max_residual < 1e-6)
     | Cal.Fill_at_upper_edge _ | Cal.Fill_unfittable _ -> false));
  (* gh-ocannl-1639: the ILP cap. The launch sweep's 4x4 tiles carry 16 chains a thread, so under
     any cap up to 16 the fit is the thread-only one -- [fill_threads] needs no refit -- while a
     sweep of 4-chain threads generated under a cap of 8 is fitted back to [t] only when the fit
     reads the cap. *)
  let chained c =
    List.map [ 1; 4; 16; 64; 256; 1024 ] ~f:(fun b ->
        lpoint ~chains:c ~blocks:b ~threads:64 ((1 lsl 31) + (b * 4096)))
    @ List.map [ 1; 4; 16; 64; 256 ] ~f:(fun b ->
        lpoint ~chains:c ~blocks:b ~threads:256 ((1 lsl 30) + (b * 8192)))
  in
  let same_fit a b =
    match (a, b) with
    | Cal.Fill_fit f, Cal.Fill_fit g ->
        f.saturation = g.saturation && Float.equal f.rate g.rate
        && Float.equal f.max_residual g.max_residual
    | _ -> false
  in
  p_all ~min:4 "a 16-chain sweep fits bitwise as thread-only under every cap up to 16"
    [ 1; 2; 8; 16 ] ~f:(fun l ->
      same_fit
        (Cal.fit_fill ~fill_chains:l ~multiprocessors:np (chained 16))
        (Cal.fit_fill ~multiprocessors:np sweep));
  let refused = function
    | Cal.Fill_unfittable _ -> true
    | Cal.Fill_fit _ | Cal.Fill_at_upper_edge _ -> false
  in
  p "a cap above the chains the sweep's threads carry is refused: it cannot identify t under it"
    (refused (Cal.fit_fill ~fill_chains:8 ~multiprocessors:np (chained 4))
    && refused (Cal.fit_fill ~fill_chains:32 ~multiprocessors:np (chained 16)));
  p "an uncounted sweep is refused above a cap of 1, and fits at 1"
    (refused (Cal.fit_fill ~fill_chains:2 ~multiprocessors:np sweep)
    && not (refused (Cal.fit_fill ~fill_chains:1 ~multiprocessors:np sweep)));
  (* The pre-fill fit over a reduction-extent sweep of one partially filled launch (16 blocks of 64
     threads: fill 1024 / 8960) reads the full-fill rate times that fill -- the depressed rate the
     launch fit normalizes. *)
  let partial_fill = 1024. /. 8960. in
  let ksweep =
    List.map [ 1; 2; 4; 8 ] ~f:(fun g ->
        let ops = g * (1 lsl 28) in
        {
          (point ~ops ~ms:(latency +. (Float.of_int ops /. partial_fill /. rate *. 1e3))) with
          Cal.ip_contexts = [ context ~blocks:16 ~threads:64 ~ops ~tile:false () ];
        })
  in
  (let label =
     "the pre-fill fit over a partially filled launch reads the full-fill rate times its fill"
   in
   p label
     (match Cal.fit_issue_rate ksweep with
     | Cal.Issue_fit { rate = raw; _ } ->
         rel label raw (rate *. partial_fill) && Float.(raw < 0.5 *. rate)
     | Cal.Issue_unfittable _ -> false));
  (let label = "under the fill model the same sweep reads the full-fill rate" in
   p label
     (match
        Cal.fit_issue_rate
          ~fill:
            {
              Ir.Cost_model.fm_multiprocessors = np;
              fm_fill_threads = t;
              fm_tail = false;
              fm_chains = 1;
              fm_lane_width = 1;
            }
          ksweep
      with
     | Cal.Issue_fit { rate = normalized; _ } -> rel label normalized rate
     | Cal.Issue_unfittable _ -> false));
  p "the uncapped form fits the capped sweep worse"
    (match Cal.fit_fill ~multiprocessors:np sweep with
    | Cal.Fill_fit { uncapped = Some (_, r); max_residual; _ } -> Float.(r > max_residual)
    | _ -> false);
  p "a sweep that never leaves full fill identifies no saturation"
    (match
       Cal.fit_fill ~multiprocessors:np
         (List.map [ 1024; 2048; 4096; 8192 ] ~f:(fun b ->
              lpoint ~blocks:b ~threads:256 ((1 lsl 30) + (b * 8192))))
     with
    | Cal.Fill_unfittable _ -> true
    | Cal.Fill_fit _ | Cal.Fill_at_upper_edge _ -> false);
  p "a point with tile-MMA work refuses: the fill is a scalar fit"
    (match
       Cal.fit_fill ~multiprocessors:np (lpoint ~tile:true ~blocks:4 ~threads:64 (1 lsl 20) :: sweep)
     with
    | Cal.Fill_unfittable _ -> true
    | Cal.Fill_fit _ | Cal.Fill_at_upper_edge _ -> false);
  p "a single geometry whose every point is partial identifies no saturation"
    (match
       Cal.fit_fill ~multiprocessors:np
         (List.map [ 1; 2; 4; 8 ] ~f:(fun b -> lpoint ~blocks:b ~threads:64 (1 lsl 30)))
     with
    | Cal.Fill_unfittable _ -> true
    | Cal.Fill_fit _ | Cal.Fill_at_upper_edge _ -> false);
  (let label = "the rate is the caller's lead geometry's, whatever the series' names sort to" in
   p label
     (let scaled =
        List.map sweep ~f:(fun lp ->
            if String.equal lp.Cal.lp_geometry "t256" then { lp with lp_ms = 2. *. lp.Cal.lp_ms }
            else lp)
      in
      let t256_first =
        List.filter scaled ~f:(fun lp -> String.equal lp.Cal.lp_geometry "t256")
        @ List.filter scaled ~f:(fun lp -> String.equal lp.Cal.lp_geometry "t64")
      in
      match
        (Cal.fit_fill ~multiprocessors:np scaled, Cal.fit_fill ~multiprocessors:np t256_first)
      with
      | Cal.Fill_fit a, Cal.Fill_fit b -> rel label a.rate rate && rel label b.rate (rate /. 2.)
      | _ -> false));
  p "fewer than three points refuse"
    (match Cal.fit_fill ~multiprocessors:np (List.take sweep 2) with
    | Cal.Fill_unfittable _ -> true
    | Cal.Fill_fit _ | Cal.Fill_at_upper_edge _ -> false);
  (* gh-ocannl-2647: a fit whose winning saturation is the largest candidate in the grid reports
     [Fill_at_upper_edge], independent of candidate order, while extending the grid past the true
     saturation recovers an interior [Fill_fit]. *)
  let default_grid_max = List.fold Cal.default_fill_candidates ~init:Int.min_value ~f:max in
  let sweep_for ~np:p_count ~t:t_true ~b64 ~b256 =
    let mk ~blocks ~threads ops =
      let contexts = [ context ~blocks ~threads ~ops ~tile:false () ] in
      let eff = Cal.effective_ops ~multiprocessors:p_count ~fill_threads:t_true contexts in
      {
        Cal.lp_geometry = Printf.sprintf "t%d" threads;
        lp_m = blocks;
        lp_n = 1;
        lp_k = 1;
        lp_contexts = contexts;
        lp_ms = eff /. rate *. 1e3;
      }
    in
    List.map b64 ~f:(fun b -> mk ~blocks:b ~threads:64 ((1 lsl 31) + (b * 4096)))
    @ List.map b256 ~f:(fun b -> mk ~blocks:b ~threads:256 ((1 lsl 30) + (b * 8192)))
  in
  let np_hi = 16 and t_hi = default_grid_max * 2 in
  let sweep_hi =
    sweep_for ~np:np_hi ~t:t_hi ~b64:[ 128; 256; 512; 1024; 2048 ] ~b256:[ 32; 64; 128; 256; 512 ]
  in
  p "a sweep saturating above the default grid reports Fill_at_upper_edge at the grid maximum"
    (match Cal.fit_fill ~multiprocessors:np_hi sweep_hi with
    | Cal.Fill_at_upper_edge f -> f.saturation = default_grid_max
    | Cal.Fill_fit _ | Cal.Fill_unfittable _ -> false);
  (let label = "extending the grid past the true saturation recovers an interior Fill_fit" in
   let extended =
     Cal.default_fill_candidates
     @ [ default_grid_max + (default_grid_max / 2); t_hi; t_hi + (t_hi / 2) ]
   in
   p label
     (match Cal.fit_fill ~candidates:extended ~multiprocessors:np_hi sweep_hi with
     | Cal.Fill_fit f ->
         f.saturation = t_hi && rel label f.rate rate && Float.(f.max_residual < 1e-6)
     | Cal.Fill_at_upper_edge _ | Cal.Fill_unfittable _ -> false));
  (let label = "a sweep saturating right at the grid maximum also reports Fill_at_upper_edge" in
   let sweep_at_edge =
     sweep_for ~np:np_hi ~t:default_grid_max ~b64:[ 64; 128; 256; 512; 1024 ]
       ~b256:[ 16; 32; 64; 128; 256 ]
   in
   p label
     (match Cal.fit_fill ~multiprocessors:np_hi sweep_at_edge with
     | Cal.Fill_at_upper_edge f ->
         f.saturation = default_grid_max && rel label f.rate rate && Float.(f.max_residual < 1e-6)
     | Cal.Fill_fit _ | Cal.Fill_unfittable _ -> false));
  p "the upper-edge check uses the maximum candidate regardless of list order"
    (let above_custom =
       match Cal.fit_fill ~candidates:[ 96; 64; 48 ] ~multiprocessors:np sweep with
       | Cal.Fill_at_upper_edge f -> f.saturation = 96
       | Cal.Fill_fit _ | Cal.Fill_unfittable _ -> false
     in
     let interior_last =
       match Cal.fit_fill ~candidates:[ 64; 256; 128 ] ~multiprocessors:np sweep with
       | Cal.Fill_fit f -> f.saturation = 128
       | Cal.Fill_at_upper_edge _ | Cal.Fill_unfittable _ -> false
     in
     above_custom && interior_last);
  p "tied candidates pick the smaller saturation regardless of list order"
    (let tied =
       (* For 64-thread blocks, every [t <= 64] yields the same capped fill [min 1 (B / P)], so 16
          and 32 have identical SSE; both candidate orders must resolve to the smaller (interior)
          16. *)
       sweep_for ~np:4 ~t:16 ~b64:[ 1; 2; 4 ] ~b256:[]
     in
     let fits_16 candidates =
       match Cal.fit_fill ~candidates ~multiprocessors:4 tied with
       | Cal.Fill_fit f -> f.saturation = 16
       | Cal.Fill_at_upper_edge _ | Cal.Fill_unfittable _ -> false
     in
     fits_16 [ 16; 32 ] && fits_16 [ 32; 16 ]);
  p "an unidentifiable sweep whose best candidate is the grid maximum still returns Fill_unfittable"
    (let unstraddled =
       (* At P = 16, B*T = 28672 exceeds 16*1536 = 24576 (nonzero SSE for all t <= 1536) yet stays
          below 0.9 * 16*2048 = 29491.2 (all partial at t = 2048, so 2048 uniquely minimizes SSE but
          no geometry straddles its knee). *)
       sweep_for ~np:np_hi ~t:t_hi ~b64:[ 112; 224; 448 ] ~b256:[ 28; 56; 112 ]
     in
     match Cal.fit_fill ~multiprocessors:np_hi unstraddled with
     | Cal.Fill_unfittable why ->
         String.is_substring why ~substring:(Int.to_string default_grid_max)
     | Cal.Fill_fit _ | Cal.Fill_at_upper_edge _ -> false)

let gpu_here =
  String.is_substring backend_name ~substring:"cuda"
  || String.is_substring backend_name ~substring:"hip"
  || String.is_substring backend_name ~substring:"metal"

let () =
  let sizes = [ 64; 128 ] in
  let sweep () =
    Cal.launch_sweep
      ~geometries:[ (32, 32, 8, 4, 4) ]
      ~sizes ~target_ops:(1 lsl 20) ~repeats:1 (Context.auto ())
  in
  let points = if gpu_here then sweep () else [] in
  gated_all ~min:(List.length sizes) ~when_:gpu_here ~on:backend_name
    "on a GPU backend every launch point is timed, one scalar context of 64-thread blocks" points
    ~f:(fun lp ->
      Float.(lp.Cal.lp_ms > 0.)
      &&
      match List.filter lp.Cal.lp_contexts ~f:(fun c -> c.Ir.Cost_model.lc_ops > 0) with
      | [ c ] -> c.Ir.Cost_model.lc_threads = 64 && not c.lc_tile_mma
      | _ -> false);
  gated ~when_:gpu_here ~on:backend_name "on a GPU backend the launch's blocks grow with the output"
    (match points with
    | [ a; b ] -> (
        match (a.Cal.lp_contexts, b.Cal.lp_contexts) with
        | ca :: _, cb :: _ -> cb.Ir.Cost_model.lc_blocks = 4 * ca.Ir.Cost_model.lc_blocks
        | _ -> false)
    | _ -> false);
  gated ~when_:(not gpu_here) ~on:backend_name
    "without the GPU sketch family the launch sweep refuses"
    ((not gpu_here)
    &&
    match sweep () with
    | _ -> false
    | exception Utils.User_error msg -> String.is_substring msg ~substring:"no GPU sketch family")
