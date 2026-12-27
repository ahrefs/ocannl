(* gh-ocannl-1442: ranking agreement at one site -- what the cost model's ranking score says of each
   whole-routine candidate beside what the autotuner measures of it.

   [BENCH_SITE] picks the computation: - [wgrad] (default): gpt2_mini_train's [l*_ffn_w2] weight
   gradient, the layer bench_wgrad times, at [BENCH_SITE_DIMS=b,s,o,i] (default [8,128,256,1024]); -
   [fp8mm]: the gh-ocannl-1190 site, an fp8 [m x k] by [k x n] matmul with an f32 result, at
   [BENCH_SITE_DIMS=m,n,k] (default [8192,32,4096]); - [qkv]: gpt2_mini's q/k/v projection
   [d[b,s,h,e] += w[h,e,k] * x[b,s,k]], whose column tile the coalesced branch's [coal-n] layout
   merges across heads (gh-ocannl-1165), at [BENCH_SITE_DIMS=b,s,h,e,k] (default [8,128,8,32,256]);
   - [outproj]: its out projection [d[b,s,j] += w[j,h,e] * x[b,s,h,e]], whose contraction the
   [coal-k] layout merges (gh-ocannl-1279), at [BENCH_SITE_DIMS=b,s,j,h,e] (default
   [8,128,256,8,32]).

   [rank-site: seed] names the listing's plan, or [none] for the default pipeline.

   Always: one [rank-site: explain] line per candidate [Autotune.model_explain ~coalesced:true]
   lists -- the incumbent, then every whole-routine sketch leaf, then the coalesced branch's leaves
   the tuner seeds beside them (gh-ocannl-1278; [admitted] there says whether the leaf's uncoalesced
   form is) -- with its ranking score and the score's two legs under the configuration in force
   (pass the box's fitted [model_*] constants, or [none] for the ceilings), and the accepted
   tile-MMA work and device gathers the compute leg divides by their rates (gh-ocannl-1495). With
   [BENCH_TUNE=1], the same computation then goes through [Autotune.tune] with seed candidates only
   ([~rounds:0]) and no schedule cache: every timed candidate appends a calibration row (label and
   measured time) to config [autotune_calibration_file], which the driver joins with the explain
   lines by label (benchmarks/gh1442_agreement.py). The labels are the ones [autotune_log] prints,
   which [model_explain] uses too. [anchor=true] marks the leaf [model_default] anchors its walk at
   under seeding, the seeded plan's own sketch (gh-ocannl-1477): a leaf must rank strictly below it.
   Nothing here is a value check: the tuner's own validation and the timings are the point. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules

let with_candidate_sources ctx ~name run =
  if not Utils.settings.output_debug_files_in_build_directory then run name
  else
    let extension = (Context.backend_facts ctx).Ir.Backend_intf.source_extension in
    let run_suffix = Printf.sprintf "%d_%s" (Utils.os_process_id ()) (Utils.process_nonce ()) in
    let output_dir = Utils.build_file ("rank_site_" ^ run_suffix) in
    Unix.mkdir output_dir 0o700;
    (* The fresh directory also gives the backend source its own routine name. A shared routine name
       lets another debug run replace the source before we copy it. *)
    let compile_name = name ^ "_" ^ run_suffix in
    let latest_compile = ref None in
    Autotune.install_compile_observer (fun record -> latest_compile := Some record);
    let seam = Autotune.on_candidate_timed in
    let previous = Autotune.Seam.get seam in
    Autotune.Seam.with_value seam
      (fun name ~timed_so_far ->
        previous name ~timed_so_far;
        (* The admitted timing follows its compile synchronously. The next compile can overwrite the
           shared artifact, including when it compiles a finalist or the winner. *)
        let record = Option.value_exn !latest_compile in
        let kernels = record.Autotune.compile_cost.kernels in
        if kernels = 0 || not (String.equal record.compile_verdict "compiled") then
          failwith "bench_rank_site: admitted timing has no compiled source";
        let artifact_name =
          if kernels = 1 then name
          else
            (* The backends name the full batch source by the common prefix of its kernel names. *)
            let segment = Ir.Kernel_code_cache.segment_kernel_name ~routine:name in
            String.common_prefix2 (segment 0) (segment 1)
        in
        let label = record.compile_attempt in
        let digest = Stdlib.Digest.(to_hex (string label)) in
        let filename = Utils.routine_artifact_name ~suffix:("-" ^ digest) ~extension label in
        let path = Stdlib.Filename.concat output_dir filename in
        let data =
          Stdio.In_channel.read_all (Utils.routine_artifact_lookup ~extension artifact_name)
        in
        Stdio.Out_channel.write_all path ~data;
        Stdio.eprintf "rank-site: source label=%S path=%S\n%!" label path)
      (fun () -> run compile_name)

let () =
  Bench_harness.install_timing_trace ();
  let site = Option.value (Stdlib.Sys.getenv_opt "BENCH_SITE") ~default:"wgrad" in
  let dims default =
    Option.value (Stdlib.Sys.getenv_opt "BENCH_SITE_DIMS") ~default
    |> String.split ~on:',' |> List.map ~f:Int.of_string
  in
  let tune = Option.equal String.equal (Stdlib.Sys.getenv_opt "BENCH_TUNE") (Some "1") in
  let cyc n m stride = Array.init n ~f:(fun c -> Float.of_int (1 + (c % m)) *. stride) in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let name, comp =
    match site with
    | "wgrad" ->
        let nb, ns, no, ni =
          match dims "8,128,256,1024" with
          | [ b; s; o; i ] -> (b, s, o, i)
          | _ -> failwith "BENCH_SITE_DIMS must be b,s,o,i for the wgrad site"
        in
        (* The contraction alone, as one routine: inside a training step's backprop the GPU search
           times per-segment candidates only, which no whole-routine leaf of [model_explain]
           names. *)
        let k = nb * ns in
        let dy = NTDSL.ndarray (cyc (k * no) 7 0.25) ~label:[ "rs_dy" ] ~output_dims:[ k; no ] () in
        let x = NTDSL.ndarray (cyc (k * ni) 5 0.125) ~label:[ "rs_x" ] ~output_dims:[ k; ni ] () in
        let%op dw = dy +* "ko; ki => oi" x in
        (Printf.sprintf "rs_wgrad_b%d" nb, Train.forward dw)
    | "fp8mm" ->
        let m, n, k =
          match dims "8192,32,4096" with
          | [ m; n; k ] -> (m, n, k)
          | _ -> failwith "BENCH_SITE_DIMS must be m,n,k for the fp8mm site"
        in
        let fa idx = Float.of_int (1 + (((idx.(0) * 17) + (idx.(1) * 13)) % 7 / 3 % 2)) in
        let fb idx = Float.of_int (1 + (((idx.(0) * 13) + (idx.(1) * 19)) % 11 / 5 % 2)) in
        let a = NTDSL.init ~l:"rs_a" ~prec:Ir.Ops.fp8 ~i:[ k ] ~o:[ m ] ~f:fa () in
        let b = NTDSL.init ~l:"rs_b" ~prec:Ir.Ops.fp8 ~i:[ n ] ~o:[ k ] ~f:fb () in
        let%op t = a * b in
        Ir.Tnode.update_prec t.Tensor.value Ir.Ops.single;
        ("rs_fp8mm", Train.forward t)
    | "qkv" ->
        let nb, ns, nh, ne, nk =
          match dims "8,128,8,32,256" with
          | [ b; s; h; e; k ] -> (b, s, h, e, k)
          | _ -> failwith "BENCH_SITE_DIMS must be b,s,h,e,k for the qkv site"
        in
        let w = NTDSL.init ~l:"rs_wqkv" ~prec:Ir.Ops.single ~o:[ nh; ne ] ~i:[ nk ] ~f:cell () in
        let x = NTDSL.init ~l:"rs_xqkv" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ nk ] ~f:cell () in
        let%op d = w * x in
        (Printf.sprintf "rs_qkv_b%d" nb, Train.forward d)
    | "outproj" ->
        let nb, ns, nj, nh, ne =
          match dims "8,128,256,8,32" with
          | [ b; s; j; h; e ] -> (b, s, j, h, e)
          | _ -> failwith "BENCH_SITE_DIMS must be b,s,j,h,e for the outproj site"
        in
        let w = NTDSL.init ~l:"rs_wout" ~prec:Ir.Ops.single ~o:[ nj ] ~i:[ nh; ne ] ~f:cell () in
        let x =
          NTDSL.init ~l:"rs_xout" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ nh; ne ] ~f:cell ()
        in
        let%op d = w * x in
        (Printf.sprintf "rs_outproj_b%d" nb, Train.forward d)
    | other -> failwith ("BENCH_SITE must be wgrad, fp8mm, qkv or outproj, got " ^ other)
  in
  let ctx = Context.auto () in
  let ms = Option.value_map ~default:"n/a" ~f:(Printf.sprintf "%.6f") in
  let sum =
    Option.value_map ~default:"n/a" ~f:(fun xs ->
        Printf.sprintf "%.6e" (List.fold xs ~init:0. ~f:Float.( + )))
  in
  List.iter
    (Autotune.model_explain ~name ~coalesced:true ctx comp Ir.Indexing.Empty).Autotune.x_routine
    ~f:(fun (label, ex) ->
      Stdio.printf
        "rank-site: explain site=%s label=%S rank_ms=%s compute_ms=%s memory_ms=%s floor_ms=%s \
         admitted=%b anchor=%b fills=%s mma_work=%s gathers=%s\n\
         %!"
        site label (ms ex.Autotune.ex_rank_ms) (ms ex.ex_compute_ms) (ms ex.ex_memory_ms)
        (ms ex.ex_floor_ms) ex.ex_admitted ex.ex_anchor
        (Option.value_map ex.ex_fills ~default:"n/a" ~f:(fun fills ->
             String.concat ~sep:"," (List.map fills ~f:(Printf.sprintf "%.4f"))))
        (* gh-ocannl-1495: summed over kernels, as the compute leg divides them by their rates --
           what [gh1442_agreement.py --fit-mma] fits the tile-MMA and device-gather rates from. *)
        (sum ex.ex_mma_work)
        (sum ex.ex_device_gathers);
      (* gh-ocannl-1600: per kernel, its two legs, its fill-weighted excess memory transactions
         (32-, 64- and 128-byte sectors), its uncovered accesses, workgroup bytes and block threads
         -- what [gh1442_agreement.py --fit-txn] re-scores offline (the score sums each kernel's
         larger leg, so the routine's summed legs cannot rebuild it) -- and, gh-ocannl-1821, its
         fill-weighted staged-copy bytes, what [gh1600_txn_fit.py --staged-rate] re-scores,
         gh-ocannl-2262, its fill-weighted excess shared loads, what [--shared-rate] re-scores,
         gh-ocannl-2280, its fill-weighted partition-guarded idle bytes, what [--idle-rate]
         re-scores, and gh-ocannl-2516, its fill-weighted workgroup barriers, what [--barrier-rate]
         re-scores. *)
      Option.iter ex.ex_kernels ~f:(fun kernels ->
          Stdio.printf "rank-site: kernels site=%s label=%S kernels=%s\n%!" site label
            (String.concat ~sep:";"
               (List.map kernels ~f:(fun (k : Autotune.explain_kernel) ->
                    Printf.sprintf
                      "c=%s,m=%s,txn=%.6e,txn64=%s,txn128=%s,unc=%d,wg=%d,thr=%d,occ=%.6f,stg=%.6e,shl=%.6e,idl=%.6e,bar=%.6e"
                      (ms k.ek_compute_ms) (ms k.ek_memory_ms) k.ek_transactions
                      (Option.value_map ~default:"n/a" ~f:(Printf.sprintf "%.6e")
                         (List.Assoc.find k.ek_transactions_by_sector 64 ~equal:Int.equal))
                      (Option.value_map ~default:"n/a" ~f:(Printf.sprintf "%.6e")
                         (List.Assoc.find k.ek_transactions_by_sector 128 ~equal:Int.equal))
                      k.ek_transactions_uncovered k.ek_workgroup_bytes k.ek_block_threads
                      k.ek_occupancy k.ek_staged_bytes k.ek_shared_loads k.ek_idle_bytes
                      k.ek_barriers)))));
  let facts = Context.backend_facts ctx in
  let seed_label plan = Option.value_map plan ~default:"none" ~f:Autotune.seeded_plan_label in
  let listing_seed () =
    let limits = Context.hardware_limits ctx in
    let caps = Context.codegen_capabilities ctx in
    Context.lowered_for_decisions ~name ctx comp Ir.Indexing.Empty
    |> Context.lowered_transform_input
    |> Autotune.seeded_plan ~capabilities:caps ~facts ~limits
         ~accum_prec:caps.Ir.Backend_intf.accum_prec ~static_indices:[]
    |> seed_label
  in
  let print_seed label = Stdio.printf "rank-site: seed site=%s seeded_label=%S\n%!" site label in
  let pick_enabled = Option.equal String.equal (Stdlib.Sys.getenv_opt "BENCH_PICK") (Some "1") in
  (* A GPU search derives this same plan on its base lowering. Observe it there when possible:
     deriving it twice prints two gate and plan records, which gh1253_gate_compare rejects. *)
  let observe_search = tune && (not pick_enabled) && Ir.Backend_intf.binds_hardware_grid facts in
  let seeded_label = lazy (listing_seed ()) in
  if not observe_search then print_seed (Lazy.force seeded_label);
  (* [BENCH_PICK=1] (gh-ocannl-1278): what [Autotune.model_default] actually picks here under the
     configuration in force. A profile's [auto] gate can seed a different plan than the timing
     cell's pinned threshold. Join a [seeded] pick to a timing only for that same plan. *)
  if pick_enabled then (
    let seeded_label = Lazy.force seeded_label in
    let pick = ref None in
    let pick_ctx, pick_routine =
      Autotune.model_default ~name:(name ^ "_pick")
        ~report:(fun c -> pick := Some c)
        ctx comp Ir.Indexing.Empty
    in
    (* gh-ocannl-1479: the pick timed by itself, beside the configuration's untuned plan
       ([Autotune.seeded_default]: the seeded plan, or the default where nothing seeds) timed the
       same way -- a pick the timing cell never timed still gets a measured comparison. Both are
       re-timed together by [Bench_retime] (gh-ocannl-1524): BENCH_RETIME_CALLS (default 6)
       independent [Autotune.time_routine] calls each, interleaved, so the ratio is paired call by
       call and carries its range. *)
    if Option.is_some (Stdlib.Sys.getenv_opt "BENCH_PICK_REPEATS") then
      failwith
        "bench_rank_site: BENCH_PICK_REPEATS is retired; the pick is re-timed by Bench_retime \
         (BENCH_RETIME_CALLS timing calls per routine, gh-ocannl-1524)";
    let untuned_ctx, untuned_routine =
      Autotune.seeded_default ~name:(name ^ "_untuned") ctx comp Ir.Indexing.Empty
    in
    let timing, readings =
      Bench_retime.retime [ (pick_ctx, pick_routine); (untuned_ctx, untuned_routine) ]
    in
    let pick_r, untuned_r = match readings with [ p; u ] -> (p, u) | _ -> assert false in
    let pick_s = Bench_retime.spread_of pick_r and untuned_s = Bench_retime.spread_of untuned_r in
    match !pick with
    | None -> Stdio.printf "rank-site: pick site=%s no report\n%!" site
    | Some c ->
        (* [pick_ms=... untuned_ms=...] stay adjacent and first: gh1442_agreement.py reads them
           so. *)
        Stdio.printf
          "rank-site: pick site=%s label=%S rank_ms=%s seeded_label=%S pick_ms=%.6f \
           untuned_ms=%.6f %s %s %s timing=%s\n\
           %!"
          site c.Autotune.mc_label (ms c.mc_rank_ms) seeded_label pick_s.Bench_retime.ms
          untuned_s.Bench_retime.ms
          (Bench_retime.ratio_fields ~name:"pick_over_untuned"
             (Bench_retime.paired_ratio ~num:pick_r ~den:untuned_r))
          (Bench_retime.bounds_fields ~name:"pick_ms" pick_s)
          (Bench_retime.bounds_fields ~name:"untuned_ms" untuned_s)
          (Autotune.timing_string timing));
  if tune then
    let report = ref None in
    let phase_trace =
      Option.equal String.equal (Stdlib.Sys.getenv_opt "BENCH_PHASE_TRACE") (Some "1")
    in
    let search () =
      with_candidate_sources ctx ~name (fun name ->
          Autotune.tune ~search:true ~rounds:0 ~cache_dir:"" ~name
            ~report:(fun r -> report := Some r)
            ctx comp Ir.Indexing.Empty)
    in
    let run_tune () =
      if not observe_search then search ()
      else
        let observed = ref None in
        let seam = Autotune.on_seeded_plan in
        let previous = Autotune.Seam.get seam in
        let result =
          Autotune.Seam.with_value seam
            (fun plan ->
              observed := Some (seed_label plan);
              previous plan)
            search
        in
        print_seed (Option.value_or_thunk !observed ~default:listing_seed);
        result
    in
    let _ctx, _routine =
      if not phase_trace then run_tune ()
      else
        let probes = ref 0 in
        let aligned = ref 0 in
        let padded = ref 0 in
        let declined = ref 0 in
        let unavailable = ref 0 in
        let pad_hist : (int, int) Hashtbl.t = Hashtbl.create (module Int) in
        (* Staffed and playoff pair finals can revisit a label within the same search stage. *)
        let visits = Hashtbl.create (module String) in
        let on_probe ~raised_field ~identity
            ({ Ir.Hip_timing_phase.ids; padding } : Ir.Hip_timing_phase.reading) =
          Int.incr probes;
          match padding with
          | Some 0 ->
              Int.incr aligned;
              Stdio.eprintf "hip-phase: probe=%d site=%s status=aligned pad=0%s%s\n%!" !probes site
                raised_field identity
          | Some pad ->
              Int.incr padded;
              Hashtbl.incr pad_hist pad;
              Stdio.eprintf "hip-phase: probe=%d site=%s status=padded pad=%d%s%s\n%!" !probes site
                pad raised_field identity
          | None ->
              Int.incr declined;
              Stdio.eprintf "hip-phase: probe=%d site=%s status=declined%s parity=%s ids=%s%s\n%!"
                !probes site raised_field
                (Ir.Hip_timing_phase.parity_string ids)
                (Ir.Hip_timing_phase.ids_hex ids) identity
        in
        let on_phase ~raised ~label ~stage event =
          Hashtbl.incr visits label;
          Option.iter event ~f:(fun event ->
              let raised_field = if raised then Printf.sprintf " raised_label=%S" label else "" in
              let identity =
                Printf.sprintf " label=%S stage=%s visit=%d" label
                  (Option.value stage ~default:"none")
                  (Hashtbl.find_exn visits label)
              in
              match event with
              | Error reason ->
                  Int.incr unavailable;
                  Stdio.eprintf "hip-phase: site=%s status=unavailable reason=%S%s%s\n%!" site
                    reason raised_field identity
              | Ok reading -> on_probe ~raised_field ~identity reading)
        in
        let res =
          Autotune.with_timing_call_observer
            (fun (c : Autotune.timing_call) ->
              on_phase ~raised:false
                ~label:(Option.value c.call_label ~default:"none")
                ~stage:c.decision.phase c.timing_phase)
            (fun () ->
              Autotune.with_timing_call_raised_observer
                (fun (r : Autotune.timing_call_raised) ->
                  on_phase ~raised:true ~label:r.raised_label ~stage:r.raised_search_phase
                    r.raised_timing_phase)
                run_tune)
        in
        let pad_hist_str =
          Hashtbl.to_alist pad_hist
          |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
          |> List.map ~f:(fun (pad, cnt) -> Printf.sprintf "%d:%d" pad cnt)
          |> String.concat ~sep:","
        in
        Stdio.eprintf
          "hip-phase: summary site=%s probes=%d recognized=%d aligned=%d padded=%d declined=%d \
           unavailable=%d pad_hist=%s label=\"all\" stage=all\n\
           %!"
          site !probes (!aligned + !padded) !aligned !padded !declined !unavailable
          (if String.is_empty pad_hist_str then "none" else pad_hist_str);
        res
    in
    match !report with
    | None -> Stdio.printf "rank-site: tune site=%s no report\n" site
    | Some r ->
        let timing_decisions =
          match Bench_harness.timing_decisions_wire r.Autotune.timing_decisions with
          | [] -> "none"
          | ds ->
              String.concat ~sep:","
                (List.map ds ~f:(fun (settle, admission, count) ->
                     Printf.sprintf "%s:%s=%d" settle admission count))
        in
        Stdio.printf
          "rank-site: tune site=%s outcome=%s crowned=%S best_ms=%.6f timed=%d %s \
           timing_decisions=%s\n\
           %!"
          site
          (Autotune.outcome_name r.Autotune.outcome)
          r.Autotune.best_label r.Autotune.best_ms r.Autotune.candidates_timed
          (Autotune.finals_fields r) timing_decisions
