(* gh-ocannl-1442: ranking agreement at one site -- what the cost model's ranking score says of each
   whole-routine candidate beside what the autotuner measures of it.

   [BENCH_SITE] picks the computation: - [wgrad] (default): gpt2_mini_train's [l*_ffn_w2] weight
   gradient, the layer bench_wgrad times, at [BENCH_SITE_DIMS=b,s,o,i] (default [8,128,256,1024]); -
   [fp8mm]: the gh-ocannl-1190 site, an fp8 [m x k] by [k x n] matmul with an f32 result, at
   [BENCH_SITE_DIMS=m,n,k] (default [8192,32,4096]); - [qkv]: gpt2_mini's q/k/v projection
   [d[b,s,h,e] += w[h,e,k] * x[b,s,k]], whose column tile the coalesced branch's [coal-n] layout
   merges across heads (gh-ocannl-1165), at [BENCH_SITE_DIMS=b,s,h,e,k] (default [8,128,8,32,256]);
   - [qkv_tail]: that projection, then a per-column bias and a relu, whose [coal-n] leaves fuse the
   tail (gh-ocannl-1306), at the same dimensions; - [outproj]: its out projection [d[b,s,j] +=
   w[j,h,e] * x[b,s,h,e]], whose contraction the [coal-k] layout merges (gh-ocannl-1279), at
   [BENCH_SITE_DIMS=b,s,j,h,e] (default [8,128,256,8,32]); - [gpt2]: a forward pass of the GPT-2
   graph of test/gpt2 with random weights, whose [q], [k] and [v] are [qkv_tail]'s product and bias
   inside a real model, at [BENCH_SITE_DIMS=layers,seq,h,e,vocab] (default [1,128,8,32,1024]). It is
   a program of many segments: read which seeds they get in the seeding census
   ([autotune_log_seeding]) and the calibration rows, not in the whole-routine explain lines.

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
   Nothing in those lines is a value check: the tuner's own validation and the timings are the
   point.

   [BENCH_FUSED_COLUMNS=1], with [BENCH_TUNE=1] on CUDA or HIP (gh-ocannl-3209): what
   [Autotune.model_admits]' refusal of the fused [coal-n] leaves costs here. After the search, four
   routines are re-timed together, each linked twice: what [Autotune.model_default] compiles
   ([kept]), the leaf it would pick were those leaves admitted ([lifted]; [kept] again where none
   ranks strictly below every admitted candidate), and the fused [coal-n] and the uncoalesced
   whole-routine leaf the search itself read as fastest, taken from the rows it appends to config
   [autotune_calibration_file], which must be set. [BENCH_RETIME_CALLS] (default 24, which balances
   the visiting order for 4, 6 and 8 links) readings each. A round with a refused reading is dropped
   whole. One [rank-site: duel] line per comparison carries [Bench_retime.controlled_ratio]'s
   verdict and the median ratio of each identical pair ([base_repeat], [variant_repeat]), and the
   outputs of all links must be equal: every input is a small dyadic, so every order sums exactly.
   [zeros] counts the outputs the relu clipped. *)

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

let is_fused_columns (p : Autotune.sketch_params) =
  p.sk_epilogue && match p.sk_coalesce with Some Autotune.Coalesce_columns -> true | _ -> false

(* As the search and [model_explain] label a whole-routine sketch. *)
let whole_label p = "W_sketch[" ^ Autotune.sketch_params_label p ^ "]"

(* The whole-routine leaves the search seeds on [opt], from its own enumeration. *)
let whole_leaves ctx opt =
  let capabilities = Context.codegen_capabilities ctx and limits = Context.hardware_limits ctx in
  (Autotune.search_seeding
     ~census:(fun ~where:_ _ -> ())
     ~capabilities ~is_gpu:true ~is_cpu:false ~limits ~static_indices:[] opt)
    .Autotune.ss_whole

(* What the search read for each candidate, by label: the calibration rows it appended to [file]
   past [from] bytes. The search ranks a candidate by that same number, the least per-launch time of
   its admitted window. *)
let search_readings ~file ~from =
  let text =
    Stdio.In_channel.with_file file ~f:(fun ic ->
        Stdio.In_channel.seek ic from;
        Stdio.In_channel.input_all ic)
  in
  List.fold (String.split_lines text)
    ~init:(Map.empty (module String))
    ~f:(fun readings line ->
      match Ir.Calibration.of_line line with
      | None -> failwith ("bench_rank_site: unreadable calibration row: " ^ line)
      | Some { admission = Admitted; measured_ms = Some ms; label; _ } ->
          Map.update readings label ~f:(Option.value_map ~default:ms ~f:(Float.min ms))
      | Some _ -> readings)

let compile_leaf ctx ~name comp label =
  let limits = Context.hardware_limits ctx in
  let accum_prec = (Context.codegen_capabilities ctx).Ir.Backend_intf.accum_prec in
  Context.compile ~name
    ~lowered_transform:(fun opt ->
      match List.find (whole_leaves ctx opt) ~f:(fun p -> String.equal (whole_label p) label) with
      | None -> failwith ("bench_rank_site: the compile has no leaf " ^ label)
      | Some p ->
          Autotune.validate_segments_for_model ~limits
            [
              Ir.Schedule.or_raise_transform
                (Autotune.apply_seeded_candidate ~accum_prec ~static_indices:[] p opt);
            ])
    ctx comp Ir.Indexing.Empty

(* [timed]: {!search_readings} of the search. *)
let fused_columns_duel ~site ~name ~timed ctx comp (result : Tensor.t) =
  let leaves =
    Context.lowered_for_decisions ~name ctx comp Ir.Indexing.Empty
    |> Context.lowered_transform_input |> whole_leaves ctx
  in
  let labels ~f = List.filter leaves ~f |> List.map ~f:whole_label in
  let fused = labels ~f:is_fused_columns in
  let uncoalesced = labels ~f:(fun p -> Option.is_none p.Autotune.sk_coalesce) in
  let fastest what among =
    List.filter_map among ~f:(fun l -> Option.map (Map.find timed l) ~f:(fun ms -> (l, ms)))
    |> List.min_elt ~compare:(fun (_, a) (_, b) -> Float.compare a b)
    |> function
    | Some (l, ms) ->
        Stdio.printf "rank-site: fastest site=%s among=%S label=%S search_ms=%.6f\n%!" site what l
          ms;
        l
    | None -> failwith (Printf.sprintf "bench_rank_site: the search timed no %s leaf" what)
  in
  let fastest_fused = fastest "fused coal-n" fused
  and fastest_uncoalesced = fastest "uncoalesced" uncoalesced in
  let links = ref 0 in
  let link compile =
    Int.incr links;
    compile ~name:(Printf.sprintf "%s_duel%d" name !links)
  in
  let pick = ref None in
  let compile_kept ~name =
    Autotune.model_default ~name ~report:(fun c -> pick := Some c) ctx comp Ir.Indexing.Empty
  in
  let kept_link = link compile_kept in
  let kept = (Option.value_exn !pick).Autotune.mc_label in
  (* The walk's threshold is the best rank among the incumbent, its anchor and the admitted leaves,
     and only a strictly better coalesced leaf displaces it, where the model visits those leaves at
     all. *)
  let coalesced = Autotune.model_ranks_coalesced ~limits:(Context.hardware_limits ctx) in
  let lifted =
    let ranked ~f =
      (Autotune.model_explain ~name ~coalesced:true ctx comp Ir.Indexing.Empty).Autotune.x_routine
      |> List.filter_map ~f:(fun (l, ex) ->
          if f l ex then Option.map ex.Autotune.ex_rank_ms ~f:(fun ms -> (l, ms)) else None)
      |> List.min_elt ~compare:(fun (_, a) (_, b) -> Float.compare a b)
    in
    match
      ( ranked ~f:(fun l _ -> List.mem fused l ~equal:String.equal),
        ranked ~f:(fun _ ex -> ex.ex_admitted) )
    with
    | Some (l, rank), Some (_, threshold) when coalesced && Float.(rank < threshold) -> l
    | _ -> kept
  in
  let arms =
    List.dedup_and_sort [ lifted; fastest_fused; fastest_uncoalesced ] ~compare:String.compare
    |> List.filter ~f:(fun l -> not (String.equal l kept))
  in
  let compile label =
    if String.equal label kept then compile_kept else fun ~name -> compile_leaf ctx ~name comp label
  in
  let first = (kept, kept_link) :: List.map arms ~f:(fun l -> (l, link (compile l))) in
  (* The repeats are linked in the reverse order, so neither copy is always the older one. *)
  let again = List.rev_map first ~f:(fun (l, _) -> (l, link (compile l))) in
  let all = List.map (first @ again) ~f:snd in
  let calls = Bench_retime.calls_of_env ~default:24 () in
  let timing, readings = Bench_retime.retime ~calls all in
  let complete =
    Array.init calls ~f:(fun i -> List.for_all readings ~f:(fun r -> Option.is_some r.(i)))
  in
  let readings =
    List.map readings ~f:(Array.mapi ~f:(fun i ms -> if complete.(i) then ms else None))
  in
  let n = List.length all in
  let balance =
    Bench_design.orders ~arms:n ~batches:calls
    |> Array.filteri ~f:(fun i _ -> complete.(i))
    |> Bench_design.balance ~arms:n
  in
  let balanced = balance.histograms_equal && balance.pairs_exchanged in
  let k = List.length first in
  let column links ~offset label =
    let i, _ = List.findi_exn links ~f:(fun _ (l, _) -> String.equal l label) in
    List.nth_exn readings (offset + i)
  in
  let base = column first ~offset:0 and repeat = column again ~offset:k in
  let values =
    List.map all ~f:(fun (ctx, routine) ->
        Context.get_values (Context.run ctx routine) result.Tensor.value)
  in
  let equal_values = List.for_all values ~f:(Array.equal Float.equal (List.hd_exn values)) in
  List.iter
    [
      ("lifted_over_kept", lifted, kept);
      ("fused_over_uncoalesced", fastest_fused, fastest_uncoalesced);
      ("fused_over_kept", fastest_fused, kept);
    ]
    ~f:(fun (what, variant, against) ->
      if String.equal variant against then
        Stdio.printf "rank-site: duel site=%s what=%s variant=%S base=%S verdict=same\n%!" site what
          variant against
      else
        let r =
          Bench_retime.controlled_ratio ~base:(base against) ~base_repeat:(repeat against)
            ~variant:(base variant) ~variant_repeat:(repeat variant)
        in
        Stdio.printf
          "rank-site: duel site=%s what=%s variant=%S base=%S verdict=%s ratio=%.4f effect_lo=%.4f \
           effect_hi=%.4f base_repeat=%.4f variant_repeat=%.4f control_factor=%.4f rounds=%d/%d \
           balanced=%b %s %s timing=%s\n\
           %!"
          site what variant against
          (if not (balanced && r.treatment.resolved) then "unresolved"
           else if Float.(r.effect_hi < 1.) then "faster"
           else "slower")
          r.treatment.ratio r.effect_lo r.effect_hi r.base_control.ratio r.variant_control.ratio
          r.control_factor (Array.count complete ~f:Fn.id) calls balanced
          (Bench_retime.spread_fields ~name:"variant_ms" (Bench_retime.spread_of (base variant)))
          (Bench_retime.spread_fields ~name:"base_ms" (Bench_retime.spread_of (base against)))
          (Autotune.timing_string timing));
  if not equal_values then failwith "bench_rank_site: the duel's links computed different values";
  let cells = List.hd_exn values in
  Stdio.printf "rank-site: values site=%s links=%d equal=true zeros=%d/%d\n%!" site n
    (Array.count cells ~f:(Float.equal 0.))
    (Array.length cells)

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
  (* Signed, and mixed from the index in order: exchanging two axes or skipping the relu changes the
     result, which [cell]'s positive values and index sums would hide. In eighths within [-1, 1], so
     a sum of products over any [k] here is exact in single precision. *)
  let signed salt idx =
    let mix acc i =
      let h = acc lxor (i + 1) * 0x9E3779B1 land 0x7FFFFFFF in
      h lxor (h lsr 15)
    in
    Float.of_int ((Array.fold idx ~init:salt ~f:mix % 17) - 8) *. 0.125
  in
  let name, result =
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
        (Printf.sprintf "rs_wgrad_b%d" nb, dw)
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
        ("rs_fp8mm", t)
    | "qkv" ->
        let nb, ns, nh, ne, nk =
          match dims "8,128,8,32,256" with
          | [ b; s; h; e; k ] -> (b, s, h, e, k)
          | _ -> failwith "BENCH_SITE_DIMS must be b,s,h,e,k for the qkv site"
        in
        let w = NTDSL.init ~l:"rs_wqkv" ~prec:Ir.Ops.single ~o:[ nh; ne ] ~i:[ nk ] ~f:cell () in
        let x = NTDSL.init ~l:"rs_xqkv" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ nk ] ~f:cell () in
        let%op d = w * x in
        (Printf.sprintf "rs_qkv_b%d" nb, d)
    | "qkv_tail" ->
        let nb, ns, nh, ne, nk =
          match dims "8,128,8,32,256" with
          | [ b; s; h; e; k ] -> (b, s, h, e, k)
          | _ -> failwith "BENCH_SITE_DIMS must be b,s,h,e,k for the qkv_tail site"
        in
        let w =
          NTDSL.init ~l:"rs_wqkvt" ~prec:Ir.Ops.single ~o:[ nh; ne ] ~i:[ nk ] ~f:(signed 1) ()
        in
        let x =
          NTDSL.init ~l:"rs_xqkvt" ~prec:Ir.Ops.single ~b:[ nb; ns ] ~o:[ nk ] ~f:(signed 2) ()
        in
        let b = NTDSL.init ~l:"rs_bqkvt" ~prec:Ir.Ops.single ~o:[ nh; ne ] ~f:(signed 3) () in
        let%op d = relu ((w * x) + b) in
        (Printf.sprintf "rs_qkv_tail_b%d" nb, d)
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
        (Printf.sprintf "rs_outproj_b%d" nb, d)
    | "gpt2" ->
        let n_layers, seq_len, n_heads, d_head, vocab_size =
          match dims "1,128,8,32,1024" with
          | [ l; s; h; e; v ] -> (l, s, h, e, v)
          | _ -> failwith "BENCH_SITE_DIMS must be layers,seq,h,e,vocab for the gpt2 site"
        in
        let d_model = n_heads * d_head in
        let config =
          {
            Gpt2_model.vocab_size;
            n_positions = seq_len;
            d_model;
            n_layers;
            n_heads;
            d_head;
            d_ff = 4 * d_model;
            epsilon = 1e-5;
          }
        in
        let ids =
          Nn_blocks.token_ids_of_array ~max_len:seq_len
            (Array.init seq_len ~f:(fun i -> i * 7 % vocab_size))
        in
        ("rs_gpt2", Gpt2_model.gpt2 ~config ~src:Gpt2_model.Random ~seq_len () ids)
    | other ->
        failwith ("BENCH_SITE must be wgrad, fp8mm, qkv, qkv_tail, outproj or gpt2, got " ^ other)
  in
  let comp = Train.forward result in
  let duel = Option.equal String.equal (Stdlib.Sys.getenv_opt "BENCH_FUSED_COLUMNS") (Some "1") in
  let ctx = Context.auto () in
  if duel && not (tune && (Context.backend_facts ctx).Ir.Backend_intf.seeds_untuned_default) then
    failwith "bench_rank_site: BENCH_FUSED_COLUMNS=1 needs BENCH_TUNE=1 on CUDA or HIP";
  let calibration_file = Utils.registered_text ~arg_name:"autotune_calibration_file" in
  if duel && String.is_empty calibration_file then
    failwith "bench_rank_site: BENCH_FUSED_COLUMNS=1 needs --ocannl_autotune_calibration_file=PATH";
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
    (* The rows, not [on_candidate_measured]: a replaced seam turns the search's hopeless-window cut
       off. *)
    let rows_before =
      if duel && Stdlib.Sys.file_exists calibration_file then
        Stdio.In_channel.with_file calibration_file ~f:Stdio.In_channel.length
      else 0L
    in
    let _ctx, _routine =
      if not phase_trace then run_tune ()
      else Bench_phase_trace.observe ~site ~emit:(fun line -> Stdio.eprintf "%s\n%!" line) run_tune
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
          (Autotune.finals_fields r) timing_decisions;
        if duel then
          let timed = search_readings ~file:calibration_file ~from:rows_before in
          fused_columns_duel ~site ~name ~timed ctx comp result
