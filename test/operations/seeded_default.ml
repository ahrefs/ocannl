(* gh-ocannl-1324: the seeded untuned default gives large GPU contractions operand reuse without
   changing a result.

   One dense layer with a bias, [y = w * x + b], backpropagated through [loss = sum (y *. dy)], so
   its weight gradient lowers as backprop lowers every weight gradient of a training step -- [for b,
   s, o, i: w.grad[o,i] += dy[b,s,o] * x[b,s,i]], the contraction loops outermost -- with a
   reduction extent of [nb * ns] = 256, while the forward product reduces over [ni] = 96. The bias
   gradient [b.grad[o] += dy[b,s,o]] reduces over the same rows, which is what lets the default
   fission keep it in the weight gradient's kernel as a companion no sketch covers: the seeding has
   to cut that segment finer to reach the site.

   The routine is compiled twice from fresh contexts, on the default pipeline and through
   [Autotune.seeded_default] at a threshold of 128 (between the two reduction extents), and both
   gradients are compared bitwise. The inputs are NOT dyadic: every partial sum rounds, so equality
   holds only if the seeded schedule keeps each output's summation order -- the property that keeps
   a training run's losses unchanged. On CUDA and HIP the seeding must seed, refine and not fall
   back; elsewhere it must leave the default alone. *)

(* cc-fp-contract: same-shape -- cc seeds no untuned default, so both sides are the plain compile *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

(* gh-ocannl-998: the bitwise claims are about summation order, so every product accumulation is an
   explicit FMA -- the contraction licence, pinned on here. With the licence off (the default) the
   update is a plain [acc + a * b], and whether it fuses is the GPU compiler's call, kernel by
   kernel: on HIP (gfx1102) clang's [-ffast-math] contracted the seeded tiled kernel and the default
   kernel differently, which is a different rounding, not a different order, and failed the
   claims. *)
let () = Unix.putenv "OCANNL_FP_CONTRACT" "true"
let seeds_here = (Context.backend_facts_of_name backend_name).Ir.Backend_intf.seeds_untuned_default
let with_mma_seeding f = Utils.with_stated_config [ ("gpu_default_sketch_min_reduction", "1") ] f

let mma_standin =
  let open Ir.Backend_intf in
  let limits =
    Ll_test.mma_8x8x8_limits
      [
        (Mma_f16, Mma_f16, Mma_f32);
        (Mma_bf16, Mma_bf16, Mma_f32);
        (Mma_fp8_e5m2, Mma_fp8_e5m2, Mma_f32);
      ]
  in
  let target = Ll_test.cuda_model_target ~limits () in
  (* The CUDA syntax stand-in has no MMA hook. Give the model a matrix unit that accepts the
     scheduled tile so the advertised matrix rate is used; the device leg reads its own hook. *)
  let capabilities =
    {
      target.mt_capabilities with
      mma_accepts =
        (fun ~d_prec:_
          ~a_prec:_
          ~b_prec:_
          ~ta:_
          ~tb:_
          ~m:_
          ~n:_
          ~k:_
          ~fragment_target:_
          ~d:_
          ~a:_
          ~b:_
        -> true);
    }
  in
  { target with mt_capabilities = capabilities }

let mma_k = 512

(* Nonnegative dyadic operands also suit the one-sign requirement of gfx11's WMMA. A partial sum has
   at most [mma_k * 144] units of 1/16, within the f32 accumulator's 24 significant bits. *)
let mma_operand weights = Ll_test.weighted ~weights ~modulus:13 ~offset:0. ~stride:0.25
let mma_a = mma_operand [| 1; 5 |]
let mma_b = mma_operand [| 3; 7 |]

let mma_site prec =
  let n = 256 in
  let init label ~i ~o f = NTDSL.init ~l:label ~prec ~i:[ i ] ~o:[ o ] ~f () in
  let a = init "sd_mma_a" ~i:mma_k ~o:n mma_a and b = init "sd_mma_b" ~i:n ~o:mma_k mma_b in
  let%op out = a * b in
  Ir.Tnode.update_prec out.Tensor.value Ir.Ops.single;
  (Train.forward out, out.Tensor.value)

let mma_formats = [ ("f16", Ir.Ops.half); ("bf16", Ir.Ops.bfloat16); ("fp8", Ir.Ops.fp8) ]

let mma_census ctx ?target (name, prec) =
  let comp, _ = mma_site prec in
  let explained =
    with_mma_seeding (fun () ->
        Autotune.model_explain ~name:("sd_mma_" ^ name) ?target ctx comp Ir.Indexing.Empty)
  in
  let rows =
    explained.Autotune.x_routine
    @ List.concat_map explained.Autotune.x_segments ~f:(fun seg -> seg.Autotune.xs_candidates)
  in
  let tensorized =
    List.filter rows ~f:(fun (_, row) ->
        Option.exists row.Autotune.ex_mma_work ~f:(List.exists ~f:(fun work -> Float.(work > 0.))))
  in
  (* The tiles several warps divide are the search's alone (gh-ocannl-3107). *)
  let several, one_warp =
    List.partition_tf tensorized ~f:(fun (label, _) ->
        String.is_substring label ~substring:" warps")
  in
  let count_admitted = List.count ~f:(fun (_, row) -> row.Autotune.ex_admitted) in
  let available = List.length one_warp and admitted = count_admitted one_warp in
  let several = (List.length several, count_admitted several) in
  let seeded = String.equal (fst (List.hd_exn explained.Autotune.x_routine)) "seeded" in
  Stdio.eprintf "%s %s: seeded=%b, admits %d/%d tensorized candidates (not part of the golden)\n"
    (if Option.is_some target then "stand-in" else Context.backend_name ctx)
    name seeded admitted available;
  (seeded, available, admitted, several)

let mma_parity () =
  let comp, out = mma_site Ir.Ops.half in
  let run (ctx, routine) =
    let ctx = Context.run ctx routine in
    Context.sync ctx;
    let values = Context.get_values ctx out in
    Context.release ctx;
    (values, routine.Context.mma)
  in
  let plain, _ =
    run (Context.compile ~name:"sd_mma_reference" (Context.auto ()) comp Ir.Indexing.Empty)
  in
  let model, census =
    with_mma_seeding (fun () ->
        run
          (Autotune.model_default ~name:"sd_mma_selected" (Context.auto ()) comp Ir.Indexing.Empty))
  in
  let same =
    Array.exists plain ~f:(fun value -> Float.(value > 0.))
    && Array.equal (fun a b -> Float.is_finite a && Float.equal a b) plain model
  in
  let tensorized = List.exists (Ll_test.renderings census) ~f:Ir.C_syntax.is_tensorized_rendering in
  Stdio.eprintf "%s f16 parity: tensorized=%b, %d output cells (not part of the golden)\n"
    backend_name tensorized (Array.length model);
  (same, tensorized)

let mma_child = "--mma-ranking"

let () =
  if Array.exists Stdlib.Sys.argv ~f:(String.equal mma_child) then (
    let ctx = Context.auto () in
    let print_census (seeded, available, admitted, (several, several_admitted)) =
      Stdio.printf "%b %d %d %d %d\n" seeded available admitted several several_admitted
    in
    List.iter mma_formats ~f:(fun format ->
        print_census (mma_census ctx ~target:mma_standin format);
        print_census (mma_census ctx format));
    let same, tensorized = mma_parity () in
    Stdio.printf "%b %b\n" same tensorized;
    Stdlib.exit 0)

let nb = 4
and ns = 64
and no = 64
and ni = 96

(* Deterministic values with full mantissas: [k / 1009 - 1/2] over a stride coprime to 1009. *)
let values ~n ~stride =
  Array.init n ~f:(fun c -> (Float.of_int (c * stride % 1009) /. 1009.) -. 0.5)

let w =
  Operation.init ~l:"sd_w" ~prec:Ir.Ops.single ~i:[ ni ] ~o:[ no ]
    ~f:(fun idx ->
      Ll_test.weighted ~weights:[| 31; 17 |] ~modulus:1013 ~offset:(-506.5) ~stride:(1. /. 1013.)
        idx)
    ~grad_spec:Tensor.Require_grad ()

let b =
  Operation.init ~l:"sd_b" ~prec:Ir.Ops.single ~o:[ no ]
    ~f:(fun idx -> Float.of_int (idx.(0) * 13 % 101) /. 101.)
    ~grad_spec:Tensor.Require_grad ()

let x_values = values ~n:(nb * ns * ni) ~stride:389
let dy_values = values ~n:(nb * ns * no) ~stride:577
let x = NTDSL.ndarray x_values ~label:[ "sd_x" ] ~batch_dims:[ nb; ns ] ~output_dims:[ ni ] ()
let dy = NTDSL.ndarray dy_values ~label:[ "sd_dy" ] ~batch_dims:[ nb; ns ] ~output_dims:[ no ] ()

(* The fixture's order sensitivity, the control that gives the bitwise claims below their teeth:
   [w.grad] reduced on the host in f32, over the rows in REVERSE order. *)
let f32 v = Int32.float_of_bits (Int32.bits_of_float v)

let wgrad_reversed =
  Array.init (no * ni) ~f:(fun c ->
      let o = c / ni and i = c % ni in
      let acc = ref 0. in
      for r = (nb * ns) - 1 downto 0 do
        acc := f32 (!acc +. f32 (f32 dy_values.((r * no) + o) *. f32 x_values.((r * ni) + i)))
      done;
      !acc)

let%op y = (w * x) + b
let%op loss = (y *. dy) ++ "... => 0"
let grad_of t = (Option.value_exn ~here:[%here] t.Tensor.diff).Tensor.grad
let wgrad = grad_of w
let bgrad = grad_of b

let comp =
  Train.grad_update loss
  |> Ir.Assignments.with_requests
       [ (wgrad, Materialize); (wgrad, Observe); (bgrad, Materialize); (bgrad, Observe) ]

let bitwise a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

(* One compile and run from a fresh context: the two gradients' values, and the seeding report. *)
let run compile =
  let ctx, routine = compile (Context.auto ()) comp Ir.Indexing.Empty in
  let ctx = Context.run ctx routine in
  Context.sync ctx;
  (Context.get_values ctx wgrad, Context.get_values ctx bgrad)

let seeded_gated seed_gate =
  let report = ref None in
  let values =
    run (fun ctx comp bindings ->
        Autotune.seeded_default ~seed_gate ~report:(fun r -> report := Some r) ctx comp bindings)
  in
  (values, Option.value_exn ~here:[%here] !report)

let seeded ~min_reduction = seeded_gated (Autotune.Min_reduction min_reduction)

(* The structural leg (gh-ocannl-1626): per-PR CI runs cc, where the CUDA/HIP claims below are
   skipped. What the seeded default seeds and refines is its plan, derived on the host
   ([Autotune.seeded_plan]), so it is derived here for "cuda" whatever the host, on the lowering
   this host captures, at the executed leg's thresholds and gates. The controls: the same derivation
   for cc (where the seeded default leaves the default alone) derives no plan, and above every
   reduction extent the plan seeds nothing, so the census is the seeding's, not the fixture's. *)
let () =
  let opt = Context.lowered_for_decisions (Context.auto ()) comp Ir.Indexing.Empty in
  let derive ?(limits = Ir.Backend_intf.no_hardware_limits) ?min_reduction ?seed_gate backend =
    Autotune.seeded_plan ?min_reduction ?seed_gate
      ~facts:(Context.backend_facts_of_name backend)
      ~limits ~accum_prec:Fn.id ~static_indices:[] opt
  in
  let rated = Ll_test.rated_limits in
  let plan ~backend ~min_reduction = Ll_test.seeded_census (derive ~min_reduction backend) in
  let cuda = plan ~backend:"cuda" ~min_reduction:128 in
  p "structural: the plan derived for cuda seeds a segment at the threshold of 128"
    (Option.exists cuda ~f:(fun c -> c.Ll_test.sketched >= 1));
  p "structural: it cuts the bias gradient's companion away to seed the weight gradient"
    (Option.exists cuda ~f:(fun c -> c.Ll_test.refined >= 1));
  p "structural control: the same derivation for cc derives no plan"
    (Option.is_none (plan ~backend:"cc" ~min_reduction:128));
  p "structural control: above every reduction extent the plan derived for cuda seeds nothing"
    (Option.for_all
       (plan ~backend:"cuda" ~min_reduction:(nb * ns * 2))
       ~f:(fun c -> c.Ll_test.sketched = 0 && c.refined = 0));
  let ranked capacity = Autotune.Ranked { Ir.Cost_model.no_rates.preset with capacity } in
  let decisions plan =
    match plan with
    | Some { Autotune.sp_segments = Some (_, ds); _ } ->
        List.map ds ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Autotune.sketch_params_label params
          | Autotune.Seeded_sunk { swaps; _ } -> Printf.sprintf "sunk %d" swaps
          | Autotune.Seeded_preset -> "preset")
    | _ -> []
  in
  let d32 = decisions (derive ~min_reduction:32 "cuda") in
  let d_auto = decisions (derive ~limits:rated ~seed_gate:(ranked (Some 0)) "cuda") in
  let d_cached = decisions (derive ~limits:rated ~seed_gate:(ranked (Some Int.max_value)) "cuda") in
  let sketched ds =
    List.count ds ~f:(fun d -> not (String.equal d "preset" || String.is_prefix d ~prefix:"sunk"))
  in
  Stdio.eprintf "structural: t32 [%s] auto [%s] cached [%s] (not part of the golden)\n"
    (String.concat ~sep:"; " d32) (String.concat ~sep:"; " d_auto)
    (String.concat ~sep:"; " d_cached);
  (* The [auto] gate prices a sketch against the preset at the device's rated ceilings, which
     [no_hardware_limits] leaves unset: stand-in rated limits, as cost_model_reuse states them. *)
  p
    "structural: on rated limits, past capacity the auto gate decides for cuda what threshold 32 \
     decides"
    (sketched d32 >= 1 && List.equal String.equal d_auto d32);
  p
    "structural: on rated limits, below capacity the auto gate seeds fewer segments than threshold \
     32"
    (sketched d_cached < sketched d32);
  (* gh-ocannl-2724: a caller's occupancy policy reaches the staffed start's gate_tag, which joins
     the search trajectory's identity: an explicit [Disabled] tags [occ=off], where [Auto] (the
     residency fallback) and a capacity table do not. Each policy must derive a staffed start, so a
     missing one cannot pass for a missing tag. *)
  let occ_off wg_capacity =
    derive ~limits:rated
      ~seed_gate:
        (Autotune.Ranked { Ir.Cost_model.no_rates.preset with capacity = Some 0; wg_capacity })
      "cuda"
    |> Option.bind ~f:(fun p -> p.Autotune.sp_start)
    |> Option.map ~f:(fun s -> String.is_substring s.Autotune.gate_tag ~substring:"occ=off")
  in
  p
    "structural: an explicit Disabled occupancy policy tags the staffed start occ=off, Auto and a \
     capacity table do not"
    (Option.equal Bool.equal (occ_off Disabled) (Some true)
    && Option.equal Bool.equal (occ_off Auto) (Some false)
    && Option.equal Bool.equal (occ_off (Capacity 65536)) (Some false))

let () =
  let w_default, b_default = run Context.compile in
  let (w_seeded, b_seeded), r = seeded ~min_reduction:128 in
  List.iter r.Autotune.sd_seeded ~f:(fun (at, p) ->
      Stdio.eprintf "seeded: unit %d %s (not part of the golden)\n" at
        (Autotune.sketch_params_label p));
  Verdict.gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP the seeded default seeds a segment at a threshold below the weight gradient's \
     reduction"
    (not (List.is_empty r.sd_seeded));
  Verdict.gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP it cuts the bias gradient's companion away from the weight gradient to seed it"
    (r.sd_refined >= 1);
  Verdict.gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP the seeded routine compiles without falling back to the default"
    (not r.sd_fell_back);
  Verdict.gated ~when_:(not seeds_here) ~on:backend_name
    "off CUDA/HIP the seeded default seeds nothing"
    (List.is_empty r.sd_seeded && r.sd_refined = 0);
  p_exists "the weight gradient is not trivially zero" (Array.to_list w_default) ~f:(fun v ->
      Float.(abs v > 1e-3));
  p_exists "the fixture is order-sensitive: a reversed f32 reduction differs from it in some cell"
    (List.zip_exn (Array.to_list wgrad_reversed) (Array.to_list w_default))
    ~f:(fun (a, b) -> not (bitwise a b));
  p_all2 "the seeded weight gradient is bitwise the default pipeline's" w_seeded w_default
    ~f:bitwise;
  p_all2 "the seeded bias gradient is bitwise the default pipeline's" b_seeded b_default ~f:bitwise;
  (* The threshold: above every reduction extent nothing qualifies, and 0 disables the seeding. *)
  let (w_high, _), r_high = seeded ~min_reduction:(nb * ns * 2) in
  p "a threshold above every reduction extent seeds nothing"
    (List.is_empty r_high.sd_seeded && r_high.sd_refined = 0);
  p_all2 "that routine computes the default pipeline's weight gradient" w_high w_default ~f:bitwise;
  let _, r_off = seeded ~min_reduction:0 in
  p "a threshold of 0 disables the seeding" (List.is_empty r_off.sd_seeded);
  (* gh-ocannl-1253, the [auto] gate: seed where the ranking score puts the sketch below the preset.
     With a capacity every working set exceeds, the charge is on everywhere, and the gate must seed
     exactly what threshold 32 seeds here (both matmul sites, refinement included); with a capacity
     none reaches, the scores are distinct-cell rooflines and it must seed less. *)
  let census r =
    List.map r.Autotune.sd_seeded ~f:(fun (at, p) -> (at, Autotune.sketch_params_label p))
  in
  let _, r32 = seeded ~min_reduction:32 in
  let (w_auto, b_auto), r_auto =
    seeded_gated (Autotune.Ranked { Ir.Cost_model.no_rates.preset with capacity = Some 0 })
  in
  let _, r_auto_cached =
    seeded_gated
      (Autotune.Ranked { Ir.Cost_model.no_rates.preset with capacity = Some Int.max_value })
  in
  List.iter (census r_auto) ~f:(fun (at, label) ->
      Stdio.eprintf "auto seeded: unit %d %s (not part of the golden)\n" at label);
  Verdict.gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP, past capacity the auto gate seeds the census threshold 32 seeds"
    ((not (List.is_empty (census r32)))
    && List.equal (fun (a, l) (b, m) -> a = b && String.equal l m) (census r_auto) (census r32));
  Verdict.gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP, below capacity the auto gate seeds fewer segments than threshold 32"
    (List.length r_auto_cached.sd_seeded < List.length r32.sd_seeded);
  p_all2 "the auto-gated weight gradient is bitwise the default pipeline's" w_auto w_default
    ~f:bitwise;
  p_all2 "the auto-gated bias gradient is bitwise the default pipeline's" b_auto b_default
    ~f:bitwise

(* gh-ocannl-1253: the analytic model starts from the seeded plan. On CUDA/HIP [model_default]'s
   incumbent is the seeded untuned plan under the configured gate ([auto] unless the test config
   says otherwise), and its sketch candidates are the seeding's numerics-preserving forms, so its
   pick -- whichever it is -- computes both gradients bitwise as the default pipeline does, on the
   same order-sensitive inputs. Elsewhere the model starts from the default pipeline, and its pick
   may round differently (the C backends' packed mma sketches), so only the report is checked. *)
let () =
  let report = ref None in
  let w_model, b_model =
    run (fun ctx comp bindings ->
        Autotune.model_default ~report:(fun r -> report := Some r) ctx comp bindings)
  in
  let w_default, b_default = run Context.compile in
  let r = Option.value_exn ~here:[%here] !report in
  Stdio.eprintf
    "model_default picked: %s, %d candidates not numerics-preserving (not part of the golden)\n"
    r.Autotune.mc_label r.Autotune.mc_excluded;
  p "the model reports a pick" (not (String.is_empty r.Autotune.mc_label));
  Verdict.gated ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP the model starts from the seeded plan: its pick is the seeded plan or beats it, \
     never the plain default pipeline"
    (not (String.equal r.Autotune.mc_label "default"));
  Verdict.gated_all ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP the model's weight gradient is bitwise the default pipeline's"
    (List.zip_exn (Array.to_list w_model) (Array.to_list w_default))
    ~f:(fun (m, d) -> bitwise m d);
  Verdict.gated_all ~when_:seeds_here ~on:backend_name
    "on CUDA/HIP the model's bias gradient is bitwise the default pipeline's"
    (List.zip_exn (Array.to_list b_model) (Array.to_list b_default))
    ~f:(fun (m, d) -> bitwise m d);
  (* gh-ocannl-1780: [model_pick] is [model_default]'s decision without the compile, the link the
     structural legs below rest on. Where this backend rates an envelope (the GPUs), the model ranks
     and the two must name the same pick; elsewhere both report the default pipeline unranked. *)
  let limits = Context.hardware_limits (Context.auto ()) in
  Verdict.gated
    ~when_:(Option.is_some limits.peak_flops || Option.is_some limits.peak_memory_bandwidth)
    ~on:backend_name
    "where the backend rates an envelope, model_pick names model_default's pick without compiling"
    (String.equal
       (Autotune.model_pick ~name:"sd_pick_here" (Context.auto ()) comp Ir.Indexing.Empty)
         .Autotune.mc_label
       r.Autotune.mc_label)

(* gh-ocannl-1780: the model claims' premise on every backend. [Autotune.model_pick] decides what
   [model_default] would compile, for a CUDA stand-in target ([Ll_test.cuda_model_target]: CUDA's
   facts, the CUDA dialect's capabilities, rated ceilings), on this host's hermetic lowering; the
   bitwise claims stay the device's. The leg is the configuration's: where the untuned seeding is
   off for that target, [model_default] starts from the default pipeline there too. The control
   takes the envelope away: without rated ceilings the model ranks nothing and picks the default. *)
let () =
  let target = Ll_test.cuda_model_target () in
  let seeds_for_target =
    Option.is_some
      (Autotune.model_seeding ~facts:target.Autotune.mt_facts ~limits:target.Autotune.mt_limits)
  in
  let leg =
    Verdict.leg ~aggregation:`Environment ~when_:seeds_for_target
      ~on:(backend_name ^ ", untuned seeding off for the cuda stand-in")
      ()
  in
  let pick =
    lazy (Autotune.model_pick ~name:"sd_pick" ~target (Context.auto ()) comp Ir.Indexing.Empty)
  in
  Verdict.in_leg ~leg
    "structural: for the cuda stand-in the model starts from the seeded plan: its pick is never \
     the plain default pipeline" (fun label ->
      let r = Lazy.force pick in
      Stdio.eprintf "structural: model_pick for cuda: %s (not part of the golden)\n"
        r.Autotune.mc_label;
      p label (not (String.equal r.Autotune.mc_label "default")));
  p "structural control: without rated ceilings the cuda stand-in's pick is the default pipeline"
    (String.equal
       (Autotune.model_pick ~name:"sd_pick_unrated"
          ~target:{ target with mt_limits = Ir.Backend_intf.no_hardware_limits }
          (Context.auto ()) comp Ir.Indexing.Empty)
         .Autotune.mc_label
       "default")

(* Run each profile in a fresh process so its payload and the model's price constants resolve before
   the ranking reads them. Exact dyadic operands give both f16 schedules the same reference at every
   output cell regardless of summation order. *)
let () =
  let host_dot load_a =
    List.init mma_k ~f:(fun k -> load_a k *. mma_b [| k; 0 |]) |> List.sum (module Float) ~f:Fn.id
  in
  let normal = host_dot (fun k -> mma_a [| 0; k |]) in
  let transposed =
    (* Transpose each 16x16 input fragment in place, keeping the addresses inside A. *)
    host_dot (fun k ->
        let lane = k % 16 in
        mma_a [| lane; k - lane |])
  in
  p "transposing A fragments changes the host reference at output cell (0, 0)"
    Float.(normal <> transposed);
  (* The performance payload relies on the built-in default for this key. *)
  let env =
    Array.filter (Unix.environment ()) ~f:(fun entry ->
        match String.lsplit2 entry ~on:'=' with
        | Some (name, _) -> (
            match Utils.classify_env_var name with
            | Utils.Env_config_key "model_default_tensorize" -> false
            | _ -> true)
        | None -> true)
  in
  let results profile =
    let ((status, stdout, stderr) as child) =
      Fresh_process.run ~env
        [
          mma_child;
          "--ocannl_profile=" ^ profile;
          "--ocannl_backend=" ^ backend_name;
          "--ocannl_model_default_schedule=true";
          "--ocannl_automatic_gpu_schedule=true";
          "--ocannl_schedule_fission=true";
          "--ocannl_fp16_arithmetic=false";
          "--ocannl_bf16_arithmetic=false";
          "--ocannl_debug_log_from_routines=false";
          "--ocannl_model_peak_flops=1e14";
          "--ocannl_model_peak_memory_bandwidth=1e15";
          "--ocannl_model_issue_rate=1e12";
          "--ocannl_model_mma_rate=1e14";
          "--ocannl_model_dram_bandwidth=1e15";
          "--ocannl_model_cache_capacity=none";
          "--ocannl_model_cache_bandwidth=none";
          "--ocannl_model_fill_threads=none";
          "--ocannl_model_workgroup_bytes_per_multiprocessor=none";
          "--ocannl_model_device_gather_rate=none";
          "--ocannl_model_transaction_rate=none";
          "--ocannl_model_staged_copy_rate=none";
          "--ocannl_model_staged_idle_rate=none";
          "--ocannl_model_shared_load_rate=none";
          "--ocannl_model_barrier_rate=none";
        ]
    in
    match (status, String.split_lines stdout) with
    | Unix.WEXITED 0, [ hf16; df16; hbf16; dbf16; hfp8; dfp8; parity ] ->
        Stdio.eprintf "%s:\n%s%!" profile stderr;
        let census line =
          Stdlib.Scanf.sscanf line "%B %d %d %d %d"
            (fun seeded available admitted several several_admitted ->
              (seeded, available, admitted, (several, several_admitted)))
        in
        ( List.map [ hf16; hbf16; hfp8 ] ~f:census,
          List.map [ df16; dbf16; dfp8 ] ~f:census,
          Stdlib.Scanf.sscanf parity "%B %B" (fun same tensorized -> (same, tensorized)) )
    | _ ->
        Fresh_process.report ~label:profile child;
        failwith "seeded model ranking child failed"
  in
  let host_performance, device_performance, (same_performance, tensorized_performance) =
    results "performance"
  in
  let host_reproducible, device_reproducible, (same_reproducible, tensorized_reproducible) =
    results "reproducible"
  in
  let all_admitted (seeded, available, admitted, _) =
    seeded && available > 0 && admitted = available
  in
  let none_admitted (seeded, available, admitted, _) = seeded && available > 0 && admitted = 0 in
  p_all ~min:3
    "structural: the seeded performance model admits every one-warp f16, bf16 and fp8 MMA leaf"
    host_performance ~f:all_admitted;
  p_all ~min:6 "structural: neither profile's seeded model admits a tile several warps divide"
    (host_performance @ host_reproducible) ~f:(fun (_, _, _, (several, admitted)) ->
      several > 0 && admitted = 0);
  p_all ~min:3 "structural: the seeded reproducible model excludes every f16, bf16 and fp8 MMA leaf"
    host_reproducible ~f:none_admitted;
  p "the f32 output of the model's f16 matmul equals the nonzero reference in both profiles"
    (same_performance && same_reproducible);
  let ctx = Context.auto () in
  let limits = Context.hardware_limits ctx in
  let device_leg prec =
    let available, aggregation =
      if not seeds_here then (false, `Backend)
      else
        match
          Ll_test.tensorized_capability ~is_gpu:true ~is_cpu:false ~limits ~a_prec:prec ~b_prec:prec
            ~d_prec:Ir.Ops.single
        with
        | `Advertised -> (true, `Backend)
        | `Withheld aggregation -> (false, aggregation)
    in
    Verdict.leg ~when_:available ~aggregation ~on:backend_name ()
  in
  List.iter2_exn mma_formats (List.zip_exn device_performance device_reproducible)
    ~f:(fun (name, prec) (performance, reproducible) ->
      let leg = device_leg prec in
      Verdict.in_leg ~leg ("seeded performance admits " ^ name) (fun label ->
          p label (all_admitted performance));
      Verdict.in_leg ~leg ("seeded reproducible excludes " ^ name) (fun label ->
          p label (none_admitted reproducible)));
  let f16_leg = device_leg Ir.Ops.half in
  Verdict.in_leg ~leg:f16_leg "the admitted f16 pick executes a tensorized kernel" (fun label ->
      p label tensorized_performance);
  Verdict.in_leg ~leg:f16_leg "the reproducible f16 pick executes without tensorization"
    (fun label -> p label (not tensorized_reproducible))

(* gh-ocannl-2516: model-ordered untuned seeding selects deep-K coal-k on outproj b256 under both
   discrete HIP (tuf_like) and CUDA (rog_like) limits instead of 64x64x8/4x4, while unrated limits
   and exact-tie ceilings preserve the fallback seeded_geometries order. *)
let () =
  let open Ir.Backend_intf in
  let cell idx = Float.of_int (1 + (Array.fold idx ~init:0 ~f:( + ) % 7)) *. 0.125 in
  let w = NTDSL.init ~l:"sd_2516_w" ~prec:Ir.Ops.single ~o:[ 256 ] ~i:[ 8; 32 ] ~f:cell () in
  let x = NTDSL.init ~l:"sd_2516_x" ~prec:Ir.Ops.single ~b:[ 256; 128 ] ~o:[ 8; 32 ] ~f:cell () in
  let%op d = w * x in
  let base =
    Context.lowered_for_decisions ~name:"sd_2516_outproj256" (Context.cpu ()) (Train.forward d)
      Ir.Indexing.Empty
  in
  let rog_like =
    {
      no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 49152;
      workgroup_residency =
        [
          {
            mp_count = 46;
            mp_max_threads = 1536;
            mp_max_blocks = Some 24;
            mp_warp_size = Some 32;
            mp_workgroup_memory_bytes = 102400;
            mp_workgroup_memory_reserve_bytes = 1024;
            mp_integrated = false;
          };
        ];
      max_workgroup_dims = Some (1024, 1024, 64);
      max_grid_yz = Some 65535;
      simdgroup_width = Some 32;
      peak_flops = Some 1.5e13;
      peak_memory_bandwidth = Some 8.0e12;
      untimed =
        seal_untimed
          {
            no_untimed_limits with
            cache_capacity_bytes = Some (12 * 1024 * 1024 * 1024);
            cache_bandwidth = Some 1.8e12;
            issue_rate = Some 8.2e12;
            dram_bandwidth = Some 6.0e11;
            max_resident_threads = Some (46 * 1536);
            multiprocessors = Some 46;
            fill_threads = Some 256;
            transaction_rate = Some 1.0e12;
            staged_copy_rate = Some 1.6e12;
            shared_load_rate = Some 2.5e12;
            fill_lane_width = Some 32;
            barrier_rate = Some 2.5e11;
          };
    }
  in
  let tuf_like =
    {
      no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 65536;
      workgroup_residency =
        [
          {
            mp_count = 16;
            mp_max_threads = 2048;
            mp_max_blocks = Some 32;
            mp_warp_size = Some 32;
            mp_workgroup_memory_bytes = 131072;
            mp_workgroup_memory_reserve_bytes = 0;
            mp_integrated = false;
          };
        ];
      max_workgroup_dims = Some (1024, 1024, 1024);
      max_grid_yz = Some 65535;
      simdgroup_width = Some 32;
      peak_flops = Some 1.0e13;
      peak_memory_bandwidth = Some 6.0e12;
      untimed =
        seal_untimed
          {
            no_untimed_limits with
            cache_capacity_bytes = Some (2 * 1024 * 1024 * 1024);
            cache_bandwidth = Some 1.3e12;
            issue_rate = Some 1.9e12;
            dram_bandwidth = Some 2.6e11;
            max_resident_threads = Some (16 * 2048);
            multiprocessors = Some 16;
            fill_threads = Some 512;
            transaction_rate = Some 1.0e11;
            workgroup_bytes_per_multiprocessor = Some 131072;
            staged_copy_rate = Some 5.0e11;
            staged_idle_rate = Some 3.0e11;
            shared_load_rate = Some 6.3e11;
            fill_lane_width = Some 32;
            barrier_rate = Some 2.0e10;
          };
    }
  in
  let label_of limits =
    Option.map
      (Autotune.seeded_params ~limits ~min_reduction:32 base)
      ~f:Autotune.sketch_params_label
  in
  let plan_seed_label ~facts ~limits =
    match
      Autotune.seeded_plan ~min_reduction:32 ~facts ~limits ~accum_prec:Fn.id ~static_indices:[]
        base
    with
    | Some { Autotune.sp_segments = Some (_, segs); _ } ->
        List.find_map segs ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some (Autotune.sketch_params_label params)
          | _ -> None)
    | _ -> None
  in
  let unrated_like =
    {
      no_hardware_limits with
      max_threads_per_workgroup = Some 1024;
      max_workgroup_memory_bytes = Some 65536;
      max_workgroup_dims = Some (1024, 1024, 1024);
      max_grid_yz = Some 65535;
    }
  in
  p "gh2516: seeded_params on tuf_like outproj b256 picks 64x64x32/4x4 bgrid coal-k nopad"
    (Option.equal String.equal (label_of tuf_like) (Some "gpu 64x64x32/4x4 bgrid coal-k nopad"));
  p "gh2516: seeded_params on rog_like outproj b256 picks 64x64x64/4x4 bgrid coal-k"
    (Option.equal String.equal (label_of rog_like) (Some "gpu 64x64x64/4x4 bgrid coal-k"));
  p "gh2516: seeded_plan on tuf_like outproj b256 picks 64x64x32/4x4 bgrid coal-k nopad"
    (Option.equal String.equal
       (plan_seed_label ~facts:hip_facts ~limits:tuf_like)
       (Some "gpu 64x64x32/4x4 bgrid coal-k nopad"));
  p "gh2516: seeded_plan on rog_like outproj b256 picks 64x64x64/4x4 bgrid coal-k"
    (Option.equal String.equal
       (plan_seed_label ~facts:cuda_facts ~limits:rog_like)
       (Some "gpu 64x64x64/4x4 bgrid coal-k"));
  p "gh2516: unrated negative control falls back to 64x64x8/4x4 bgrid"
    (Option.equal String.equal (label_of unrated_like) (Some "gpu 64x64x8/4x4 bgrid"));
  p "gh2516: threshold 0 still refuses seeding"
    (Option.is_none
       (Autotune.seeded_plan ~min_reduction:0 ~facts:cuda_facts ~limits:rog_like ~accum_prec:Fn.id
          ~static_indices:[] base));
  (* gh-ocannl-2516: when the leaf scorer's top-ranked sketch fails the auto gate against the preset
     (on 32x32x128: shared_load_rate penalizes 32x32x16/2x2 so 64-thread 32x32x8/4x4 wins leaf
     ranking, then loses to the DRAM-bound preset under the auto gate while 256-thread 32x32x16/2x2
     beats it because the gate ignores shared_load_rate), Ranked seeding falls through to the
     highest-ranked eligible sketch that beats the preset instead of retaining the preset. *)
  let sw = NTDSL.init ~l:"sd_2516_sw" ~prec:Ir.Ops.single ~o:[ 32 ] ~i:[ 128 ] ~f:cell () in
  let sx = NTDSL.init ~l:"sd_2516_sx" ~prec:Ir.Ops.single ~o:[ 128 ] ~i:[ 32 ] ~f:cell () in
  let%op sd = sw * sx in
  let small_base =
    Context.lowered_for_decisions ~name:"sd_2516_small_fallthrough" (Context.cpu ())
      (Train.forward sd) Ir.Indexing.Empty
  in
  let fallthrough_limits =
    Limits_fixtures.with_untimed rog_like (fun u ->
        {
          u with
          cache_capacity_bytes = Some 0;
          cache_bandwidth = None;
          transaction_rate = None;
          issue_rate = Some 2.0e11;
          dram_bandwidth = Some 5.0e9;
          staged_copy_rate = Some 1.0e12;
          shared_load_rate = Some 1.0e6;
          barrier_rate = None;
          fill_threads = Some 256;
          multiprocessors = Some 46;
        })
  in
  let fallthrough_gate =
    Autotune.Ranked
      {
        Ir.Cost_model.no_rates.preset with
        capacity = Some 0;
        scalar_rate = (Limits_fixtures.untimed fallthrough_limits).issue_rate;
        dram_rate = (Limits_fixtures.untimed fallthrough_limits).dram_bandwidth;
        fill = Autotune.ranking_fill_model ~limits:fallthrough_limits;
        copy_rate = (Limits_fixtures.untimed fallthrough_limits).staged_copy_rate;
      }
  in
  let fallthrough_leaf =
    Option.map
      (Autotune.seeded_params ~limits:fallthrough_limits ~min_reduction:1 small_base)
      ~f:Autotune.sketch_params_label
  in
  let fallthrough_plan =
    match
      Autotune.seeded_plan ~seed_gate:fallthrough_gate ~facts:cuda_facts ~limits:fallthrough_limits
        ~accum_prec:Fn.id ~static_indices:[] small_base
    with
    | Some { Autotune.sp_segments = Some (_, segs); _ } ->
        List.find_map segs ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some (Autotune.sketch_params_label params)
          | _ -> None)
    | _ -> None
  in
  p
    "gh2516: Ranked seeding falls through past a top leaf that loses the auto gate to one that \
     beats the preset"
    (Option.equal String.equal fallthrough_leaf (Some "gpu 32x32x8/4x4")
    && Option.equal String.equal fallthrough_plan (Some "gpu 32x32x16/2x2"));
  (* Delivery-mode candidate ordering resolves leaf-only rates (idle_rate, shared_rate, sync_rate)
     from [limits] and config -- the [Ranked] gate record carries none (gh-ocannl-2724): on a
     fixture where both 32x32x8/4x4 and 32x32x16/2x2 beat the preset, pricing [shared_load_rate] in
     [limits] under one gate flips their order. *)
  let order_limits_unpriced =
    Limits_fixtures.with_untimed fallthrough_limits (fun u ->
        { u with dram_bandwidth = Some 5.0e8; shared_load_rate = None })
  in
  let order_limits_priced =
    Limits_fixtures.with_untimed order_limits_unpriced (fun u ->
        { u with shared_load_rate = Some 1.0e6 })
  in
  let order_gate_base =
    {
      Ir.Cost_model.no_rates.preset with
      capacity = Some 0;
      scalar_rate = (Limits_fixtures.untimed order_limits_unpriced).issue_rate;
      dram_rate = (Limits_fixtures.untimed order_limits_unpriced).dram_bandwidth;
      fill = Autotune.ranking_fill_model ~limits:order_limits_unpriced;
      copy_rate = (Limits_fixtures.untimed order_limits_unpriced).staged_copy_rate;
    }
  in
  let order_pick ~limits gate =
    match
      Autotune.seeded_plan ~seed_gate:(Autotune.Ranked gate) ~facts:cuda_facts ~limits
        ~accum_prec:Fn.id ~static_indices:[] small_base
    with
    | Some { Autotune.sp_segments = Some (_, segs); _ } ->
        List.find_map segs ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some (Autotune.sketch_params_label params)
          | _ -> None)
    | _ -> None
  in
  let pick_unpriced = order_pick ~limits:order_limits_unpriced order_gate_base in
  let pick_priced = order_pick ~limits:order_limits_priced order_gate_base in
  p "delivery-mode Ranked ordering resolves leaf-only rates from limits rather than the gate record"
    (Option.equal String.equal pick_unpriced (Some "gpu 32x32x16/2x2")
    && Option.equal String.equal pick_priced (Some "gpu 32x32x8/4x4"));
  (* gh-ocannl-2516: the auto gate's preset comparison ignores barrier_rate and staged_idle_rate
     (ocannl_config.reference). Pin with a single fixed eligible candidate (16x16x8/4x4 via thread
     and shared-memory caps) so a geometry change cannot mask admission: even an extreme 1/s barrier
     and idle rate leaves preset admission unchanged. *)
  let fixed_limits_off =
    Limits_fixtures.with_untimed
      {
        fallthrough_limits with
        max_threads_per_workgroup = Some 32;
        max_workgroup_memory_bytes = Some 2048;
      } (fun u ->
        {
          u with
          dram_bandwidth = Some 5.0e8;
          shared_load_rate = None;
          staged_idle_rate = None;
          barrier_rate = None;
        })
  in
  let fixed_limits_extreme =
    Limits_fixtures.with_untimed fixed_limits_off (fun u ->
        { u with staged_idle_rate = Some 1.0; barrier_rate = Some 1.0 })
  in
  let fixed_gate limits =
    Autotune.Ranked
      {
        Ir.Cost_model.no_rates.preset with
        capacity = Some 0;
        scalar_rate = (Limits_fixtures.untimed limits).issue_rate;
        dram_rate = (Limits_fixtures.untimed limits).dram_bandwidth;
        fill = Autotune.ranking_fill_model ~limits;
        copy_rate = (Limits_fixtures.untimed limits).staged_copy_rate;
      }
  in
  let fixed_pick limits =
    match
      Autotune.seeded_plan ~seed_gate:(fixed_gate limits) ~facts:cuda_facts ~limits
        ~accum_prec:Fn.id ~static_indices:[] small_base
    with
    | Some { Autotune.sp_segments = Some (_, segs); _ } ->
        List.find_map segs ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some (Autotune.sketch_params_label params)
          | _ -> None)
    | _ -> None
  in
  p "gh2516: auto gate preset comparison ignores barrier_rate on a fixed leaf"
    (Option.equal String.equal (fixed_pick fixed_limits_off) (Some "gpu 16x16x8/4x4")
    && Option.equal String.equal (fixed_pick fixed_limits_extreme) (Some "gpu 16x16x8/4x4"));
  (* gh-ocannl-2516: idle-only fixed-leaf witness on guarded wgrad (64x64x8/4x4 keeps its Workgroup
     i < 8 copy guard and reports strictly positive staged_idle_copies). With [fill = None] and
     [copy_rate = Some _], [first_viable_seeded_candidate] tries only the first geometry
     (64x64x8/4x4) without reordering or falling through, so restoring [staged_idle_rate] inside
     [seeded_ranker] would immediately reject admission under [staged_idle_rate = Some 1.0]. *)
  let wg_dy = NTDSL.init ~l:"sd_2516_wg_dy" ~prec:Ir.Ops.single ~o:[ 128; 512 ] ~f:cell () in
  let wg_x = NTDSL.init ~l:"sd_2516_wg_x" ~prec:Ir.Ops.single ~o:[ 128; 1024 ] ~f:cell () in
  let%op wg_dw = wg_dy +* "ko; ki => oi" wg_x in
  let wg_base =
    Context.lowered_for_decisions ~name:"sd_2516_wgrad_idle" (Context.cpu ()) (Train.forward wg_dw)
      Ir.Indexing.Empty
  in
  let wg_idle_bytes =
    match Autotune.seeded_params ~limits:unrated_like ~min_reduction:32 wg_base with
    | None -> 0.
    | Some sp ->
        let post =
          Ir.Schedule.apply
            (Ir.Schedule.or_raise_transform
               (Autotune.sketch_schedule ~accum_prec:Fn.id ~p:sp wg_base))
            wg_base
        in
        let census =
          Ir.Cost_model.operand_census ~is_staged:(Ir.Cost_model.staged_in post) post.llc
        in
        List.sum (module Float) census.oc_idle ~f:(fun c -> c.Ir.Cost_model.cx_count)
  in
  p "gh2516: guarded wgrad 64x64x8/4x4 leaf reports strictly positive staged_idle_copies"
    Float.(wg_idle_bytes > 0.);
  let idle_limits_off =
    Limits_fixtures.with_untimed rog_like (fun u ->
        {
          u with
          cache_capacity_bytes = Some 0;
          cache_bandwidth = None;
          transaction_rate = None;
          multiprocessors = None;
          fill_threads = None;
          issue_rate = Some 1.0e12;
          dram_bandwidth = Some 1.0e9;
          staged_copy_rate = Some 1.0e12;
          shared_load_rate = None;
          staged_idle_rate = None;
          barrier_rate = None;
        })
  in
  let idle_limits_extreme =
    Limits_fixtures.with_untimed idle_limits_off (fun u -> { u with staged_idle_rate = Some 1.0 })
  in
  let idle_gate =
    Autotune.Ranked
      {
        Ir.Cost_model.no_rates.preset with
        capacity = Some 0;
        scalar_rate = (Limits_fixtures.untimed idle_limits_off).issue_rate;
        dram_rate = (Limits_fixtures.untimed idle_limits_off).dram_bandwidth;
        copy_rate = (Limits_fixtures.untimed idle_limits_off).staged_copy_rate;
      }
  in
  let idle_pick limits =
    match
      Autotune.seeded_plan ~seed_gate:idle_gate ~facts:cuda_facts ~limits ~accum_prec:Fn.id
        ~static_indices:[] wg_base
    with
    | Some { Autotune.sp_segments = Some (_, segs); _ } ->
        List.find_map segs ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some (Autotune.sketch_params_label params)
          | _ -> None)
    | _ -> None
  in
  p "gh2516: auto gate preset comparison ignores staged_idle_rate on a guarded fixed leaf"
    (Option.equal String.equal (idle_pick idle_limits_off) (Some "gpu 64x64x8/4x4")
    && Option.equal String.equal (idle_pick idle_limits_extreme) (Some "gpu 64x64x8/4x4"));
  (* gh-ocannl-2516: eight-head QKV (8 heads x 32 columns -> coalesced width 256) must judge
     coalesced padding on the prepared coalesced width rather than uncoalesced m_nj = 32, so untuned
     seeding admits and picks 64x64x8/4x4 bgrid coal-n. *)
  let qkv_w = NTDSL.init ~l:"sd_2516_wqkv" ~prec:Ir.Ops.single ~o:[ 8; 32 ] ~i:[ 256 ] ~f:cell () in
  let qkv_x =
    NTDSL.init ~l:"sd_2516_xqkv" ~prec:Ir.Ops.single ~b:[ 256; 128 ] ~o:[ 256 ] ~f:cell ()
  in
  let%op qkv_d = qkv_w * qkv_x in
  let qkv_base =
    Context.lowered_for_decisions ~name:"sd_2516_qkv_b256" (Context.cpu ()) (Train.forward qkv_d)
      Ir.Indexing.Empty
  in
  let qkv_pick =
    match
      Autotune.seeded_plan ~min_reduction:32 ~facts:cuda_facts ~limits:rog_like ~accum_prec:Fn.id
        ~static_indices:[] qkv_base
    with
    | Some { Autotune.sp_segments = Some (_, segs); _ } ->
        List.find_map segs ~f:(function
          | Autotune.Seeded_sketch { params; _ } -> Some (Autotune.sketch_params_label params)
          | _ -> None)
    | _ -> None
  in
  p "gh2516: seeded_plan on 8-head qkv b256 admits and picks 64x64x8/4x4 bgrid coal-n"
    (Option.equal String.equal qkv_pick (Some "gpu 64x64x8/4x4 bgrid coal-n"))
