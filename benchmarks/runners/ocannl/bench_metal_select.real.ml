(* gh-ocannl-2400. Replay fixed Metal kernel segments with short-circuiting [?:] ([No_blend]) and
   local-value blending ([Blend_over_locals] with [`Stmt_expr], [Blend_speculable]), then compile
   and time a whole training step (the [cifar_conv] two-conv classifier with ReLU and 2x2 max
   pooling, forward, backward and SGD) under [No_blend], [Blend_serial_loop] (Metal's default),
   [Blend_speculable], and a second [No_blend] compile as its control. Context.compile and
   Autotune.untuned_compile bypass the schedule cache.

   The parallel pointwise fixtures span both divergent within-simdgroup densities (1/32 sparse,
   16/32 half, 31/32 dense) and simdgroup-uniform densities (0/32 all-false, alternating
   all-true/all-false simdgroups), plus a causal-mask score-load kernel ([where mask (score * scale)
   (-inf)], matching gh-ocannl-2427's shape), a load-free register arm ([reg_arm]), the realistic
   ReLU + 2x2 max-pool backward kernel, and a single-threaded serial accumulation loop
   ([serial_relu_accum], matching [cifar_conv]'s unparallelized bias-grad shape) across densities.
   These timings compare short-circuiting [?:] against eager local-value blending end to end on
   Metal without claiming whether AGX lowers the AIR [br i1] to a hardware branch or a predicated
   load.

   The source check reads only this compile's returned MSL source. It detects the renderer's first
   arm local by its declared name and compares the segments' control source byte for byte. The step
   lowers as well as renders under each choice, so its placements may differ; its check compares the
   control's source with the short arm's up to what each lowering mints afresh ([canonical] below).
   Because the landed untuned reduction split moves [bias_sel_conv1]'s gradient out of a serial
   kernel (so the default [Blend_serial_loop] arm may emit zero blend sites), [compare_step] also
   compiles and executes a split-disabled positive control ([~min_serial:0]) under [No_blend] and
   [Blend_serial_loop], pinning the one-thread bias writer, its emitted serial blend site, and step
   value parity. The dry run checks emitted forms and host parity in every cell, and the step's
   values across the arms and positive control, before enabling timings. *)
open Base
open Ocannl
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level

type fixture = { seeds : (Ir.Tnode.t * float array) list; want : float array }

type workload = {
  name : string;
  segment : LL.optimized;
  output : Ir.Tnode.t;
  fixtures : (string * (unit -> fixture)) list;
}

let unwritten = -12345.
let value i = Float.of_int (1 + (i * 67 % 997)) *. 0.125
let p fmt = Bench_out.p fmt

type pointwise = Where_zero | Relu_gate | Where_eq | Where_masked | Control
type density = Uniform_zero | Uniform_half | Sparse | Half_div | Dense

let pointwise ~elements ~node kind =
  let open Ll_test in
  let name =
    match kind with
    | Where_zero -> "where_zero"
    | Relu_gate -> "relu_gate"
    | Where_eq -> "where_eq"
    | Where_masked -> "where_masked"
    | Control -> "control"
  in
  let flag = node "flag" and payload = node "payload" and equal_to = node "equal_to" in
  let output = node "output" in
  let block = 256 in
  let group = sym () and lane = sym () in
  let idx = aff [ (block, group); (1, lane) ] 0 in
  let at tn = get tn [| idx |] in
  let where test = where_own test (at payload) (c 0.) in
  let active = match kind with Where_masked -> elements * 3 / 4 | _ -> elements in
  let expr, materialized =
    match kind with
    | Control -> (binop_own Ops.Add (at flag) (at payload), [ flag; payload; output ])
    | Where_zero | Where_masked -> (where (at flag), [ flag; payload; output ])
    | Relu_gate -> (binop_own Ops.Relu_gate (at flag) (at payload), [ flag; payload; output ])
    | Where_eq ->
        let cond = binop_own Ops.Cmpeq (at flag) (at equal_to) in
        (where cond, [ flag; payload; equal_to; output ])
  in
  let write = set_at output idx expr in
  let body = if active = elements then write else if_idx (lt (embed_idx idx) (ic active)) write in
  let code =
    loop_n ~axis:LL.Grid group (elements / block) (loop_n ~axis:LL.Workgroup lane block body)
  in
  List.iter materialized ~f:materialize;
  let segment = optimize ~name code in
  let fixture density () =
    let take i =
      let one_per_simd = i % 32 = ((i / 32 * 13) + 7) % 32 in
      match density with
      | Uniform_zero -> false
      | Uniform_half -> i / 32 % 2 = 0
      | Sparse -> one_per_simd
      | Half_div -> i % 2 = 0
      | Dense -> not one_per_simd
    in
    let flags =
      Array.init elements ~f:(fun i ->
          match kind with
          | Control | Where_eq -> value i
          | Relu_gate -> if take i then 1. else -1.
          | Where_zero | Where_masked -> if take i then 1. else 0.)
    in
    let data = Array.init elements ~f:(fun i -> value (i + 73)) in
    let seeds = [ (flag, flags); (payload, data) ] in
    let seeds =
      match kind with
      | Where_eq ->
          (equal_to, Array.mapi flags ~f:(fun i f -> if take i then f else f +. 1.)) :: seeds
      | _ -> seeds
    in
    let want =
      Array.mapi data ~f:(fun i g ->
          match kind with
          | Control -> flags.(i) +. g
          | _ -> if i >= active then unwritten else if take i then g else 0.)
    in
    { seeds; want }
  in
  let fixtures =
    match kind with
    | Control -> [ ("control", fixture Sparse) ]
    | _ ->
        [
          ("uniform_zero", fixture Uniform_zero);
          ("uniform_half", fixture Uniform_half);
          ("sparse", fixture Sparse);
          ("half_div", fixture Half_div);
          ("dense", fixture Dense);
        ]
  in
  { name; segment; output; fixtures }

(* [out[i] = where mask[i] (score[i] * 0.125) (-inf)] over a causal lower-triangular mask, modeling
   gh-ocannl-2427's online-softmax score load on Metal: ~50% masked, mostly simdgroup-uniform
   upper-triangle blocks. *)
let causal_mask ~elements ~node =
  let open Ll_test in
  let name = "causal_mask" in
  let mask = node "cm_mask" and score = node "cm_score" and output = node "cm_output" in
  let block = 256 in
  let group = sym () and lane = sym () in
  let idx = aff [ (block, group); (1, lane) ] 0 in
  let at tn = get tn [| idx |] in
  let scaled = binop_own Ops.Mul (at score) (c 0.125) in
  let expr = where_own (at mask) scaled (c Float.neg_infinity) in
  let code =
    loop_n ~axis:LL.Grid group (elements / block)
      (loop_n ~axis:LL.Workgroup lane block (set_at output idx expr))
  in
  List.iter [ mask; score; output ] ~f:materialize;
  let segment = optimize ~name code in
  let seq = if elements >= 512 * 512 && elements % (512 * 512) = 0 then 512 else 16 in
  let fixture () =
    let masks =
      Array.init elements ~f:(fun i ->
          let within = i % (seq * seq) in
          let q = within / seq and k = within % seq in
          if k <= q then 1. else 0.)
    in
    let scores = Array.init elements ~f:(fun i -> value (i + 19)) in
    let want =
      Array.init elements ~f:(fun i ->
          if Float.(masks.(i) <> 0.) then scores.(i) *. 0.125 else Float.neg_infinity)
    in
    { seeds = [ (mask, masks); (score, scores) ]; want }
  in
  { name; segment; output; fixtures = [ ("causal", fixture) ] }

(* Register-only arm ([out[i] = where flag[i] (flag[i] * 0.5 + 1.0) 0] where the arm holds no device
   load, via a scalar local bound before the select): tests gh-ocannl-2427's load-free arm-cost rule
   on Metal. *)
let reg_arm ~elements ~node =
  let open Ll_test in
  let name = "reg_arm" in
  let flag = node "ra_flag" and output = node "ra_output" in
  let block = 256 in
  let group = sym () and lane = sym () in
  let idx = aff [ (block, group); (1, lane) ] 0 in
  let at tn = get tn [| idx |] in
  let local_v = LL.get_scope (node "ra_loc") in
  virtualize local_v.tn;
  let decl_local = declare_local local_v in
  let init_local =
    LL.Set_local (local_v, binop_own Ops.Add (binop_own Ops.Mul (at flag) (c 0.5)) (c 1.))
  in
  let arm = binop_own Ops.Mul (LL.Get_local local_v) (c 0.25) in
  let expr = where_own (at flag) arm (c 0.) in
  let body = LL.Seq (decl_local, LL.Seq (init_local, set_at output idx expr)) in
  let code =
    loop_n ~axis:LL.Grid group (elements / block) (loop_n ~axis:LL.Workgroup lane block body)
  in
  List.iter [ flag; output ] ~f:materialize;
  let segment = optimize ~name code in
  let fixture density () =
    let take i =
      let one_per_simd = i % 32 = ((i / 32 * 13) + 7) % 32 in
      match density with
      | Uniform_zero -> false
      | Uniform_half -> i / 32 % 2 = 0
      | Sparse -> one_per_simd
      | Half_div -> i % 2 = 0
      | Dense -> not one_per_simd
    in
    let flags = Array.init elements ~f:(fun i -> if take i then value i else 0.) in
    let want =
      Array.map flags ~f:(fun f -> if Float.(f <> 0.) then ((f *. 0.5) +. 1.) *. 0.25 else 0.)
    in
    { seeds = [ (flag, flags) ]; want }
  in
  {
    name;
    segment;
    output;
    fixtures =
      [
        ("uniform_zero", fixture Uniform_zero); ("sparse", fixture Sparse); ("dense", fixture Dense);
      ];
  }

(* Single-threaded serial accumulation loop matching [cifar_conv]'s [bias_sel_conv1_grad] shape:
   zero [Grid]/[Workgroup] loops, accumulating into 32 output channels over [iters / 32] outer
   serial iterations (which also activates Metal's [volatile_serial_accumulation]). *)
let serial_relu_accum () =
  let open Ll_test in
  let name = "serial_relu_accum" in
  let channels = 32 in
  let outer_n = 8192 in
  let total = outer_n * channels in
  let mk ~id ~dims label =
    Ir.Tnode.create (Ir.Tnode.Specified Ir.Ops.single) ~id ~label:(Ir.Tnode.Label.of_string label)
      ~unpadded_dims:(lazy dims)
      ~padding:(lazy None)
      ()
  in
  let flag = mk ~id:29000 ~dims:[| total |] "sra_flag" in
  let payload = mk ~id:29001 ~dims:[| total |] "sra_payload" in
  let output = mk ~id:29002 ~dims:[| channels |] "sra_output" in
  let o = sym () and c = sym () in
  let idx = aff [ (channels, o); (1, c) ] 0 in
  let gate = binop_own Ops.Relu_gate (get flag [| idx |]) (get payload [| idx |]) in
  let accum = set_at output (iter c) (binop_own Ops.Add (get output [| iter c |]) gate) in
  let code =
    LL.Seq
      ( LL.Zero_out output,
        loop_n ~axis:LL.Serial o outer_n (loop_n ~axis:LL.Serial c channels accum) )
  in
  List.iter [ flag; payload; output ] ~f:materialize;
  let segment = optimize ~name code in
  let dyadic i = Float.of_int ((i % 7) - 3) *. 0.125 in
  let payloads = Array.init total ~f:dyadic in
  let fixture density () =
    let take i =
      match density with
      | Uniform_zero -> false
      | Uniform_half -> i / 32 % 2 = 0
      | Sparse -> i % 20 = 0
      | Half_div -> i % 2 = 0
      | Dense -> true
    in
    let flags = Array.init total ~f:(fun i -> if take i then 1. else -1.) in
    let want = Array.create ~len:channels 0. in
    for i = 0 to total - 1 do
      if Float.(flags.(i) > 0.) then want.(i % channels) <- want.(i % channels) +. payloads.(i)
    done;
    { seeds = [ (flag, flags); (payload, payloads) ]; want }
  in
  {
    name;
    segment;
    output;
    fixtures =
      [
        ("uniform_zero", fixture Uniform_zero);
        ("sparse", fixture Sparse);
        ("half_div", fixture Half_div);
        ("dense", fixture Dense);
      ];
  }

let pool ~root ~elements =
  let batches = elements / 16 in
  let grad t = (Option.value_exn ~here:[%here] t.Tensor.diff).Tensor.grad in
  let xval b r c = Float.of_int ((((b * 11) + (r * 3) + (c * 5)) % 7) - 3) in
  let weight b r c = 0.25 *. Float.of_int (1 + (((b * 17) + r + (2 * c)) % 251)) in
  let h b r c = Float.max (xval b r c) 0. in
  let pooled b r c =
    List.fold
      [ (0, 0); (0, 1); (1, 0); (1, 1) ]
      ~init:0.
      ~f:(fun acc (dr, dc) -> Float.max acc (h b ((2 * r) + dr) ((2 * c) + dc)))
  in
  let x =
    Operation.init ~l:"pool_x" ~prec:Ir.Ops.single ~b:[ batches ] ~o:[ 4; 4 ]
      ~f:(fun i -> xval i.(0) i.(1) i.(2))
      ~grad_spec:Tensor.Require_grad ()
  in
  let w =
    Operation.init ~l:"pool_w" ~prec:Ir.Ops.single ~b:[ batches ] ~o:[ 2; 2 ]
      ~f:(fun i -> weight i.(0) i.(1) i.(2))
      ~grad_spec:Tensor.Prohibit_grad ()
  in
  let%op y = Nn_blocks.max_pool2d () (relu x) in
  let%op loss = (y *. w) ++ "... | ... => 0" in
  let output = grad x and upstream = grad y in
  List.iter [ output; upstream; y.Tensor.value ] ~f:Train.set_materialized;
  let ctx, pipeline =
    Context.compile ~name:"pool_pipeline" root (Train.grad_update loss) Ir.Indexing.Empty
  in
  let segment =
    Exn.protect
      ~finally:(fun () -> Context.release ctx)
      ~f:(fun () ->
        let writes_output seg =
          match Ir.Low_level.zero_initializer_target seg.LL.llc with
          | Some _ -> false
          | None -> List.mem (Bench_harness.writes_of seg.LL.llc) output ~equal:Ir.Tnode.equal
        in
        match List.filter pipeline.Context.segments ~f:writes_output with
        | [ segment ] -> segment
        | _ -> failwith "expected one data-writing max-pool backward kernel")
  in
  let fixture () =
    let small f = Array.init (batches * 4) ~f:(fun i -> f (i / 4) (i % 4 / 2) (i % 2)) in
    let want =
      Array.init elements ~f:(fun i ->
          let b = i / 16 and r = i % 16 / 4 and c = i % 4 in
          let wr = r / 2 and wc = c / 2 in
          if Float.(xval b r c > 0. && h b r c = pooled b wr wc) then weight b wr wc else 0.)
    in
    { seeds = [ (y.Tensor.value, small pooled); (upstream, small weight) ]; want }
  in
  { name = "pool_backward"; segment; output; fixtures = [ ("pool", fixture) ] }

let has_local src = String.is_substring src ~substring:(Ir.C_syntax.blend_local_a ^ " =")

(* Two lowerings of one program, as text that compares equal where only what each lowering mints
   afresh differs: [Ir.Kernel_code_cache.canonical_kernel] renames loop symbols and scope locals by
   first occurrence, the schedule's minted nodes ([..__n<n>_..]) join its renamed [bound] names, and
   whitespace goes, since line breaks follow the identifiers' lengths. *)
let canonical src =
  let is_ident c = Char.is_alphanum c || Char.equal c '_' in
  let schedule_node w =
    List.exists (String.substr_index_all w ~may_overlap:false ~pattern:"__n") ~f:(fun k ->
        let rest = String.drop_prefix w (k + 3) in
        match String.lfindi rest ~f:(fun _ c -> not (Char.is_digit c)) with
        | None -> not (String.is_empty rest)
        | Some d -> d > 0 && Char.equal rest.[d] '_')
  in
  let bound =
    String.map src ~f:(fun c -> if is_ident c then c else ' ')
    |> String.split ~on:' ' |> List.filter ~f:schedule_node
    |> List.dedup_and_sort ~compare:String.compare
  in
  Ir.Kernel_code_cache.canonical_kernel ~bound src
  |> String.filter ~f:(fun c -> not (Char.is_whitespace c))

let compile ~root ~blend work =
  let (ctx, routine), sources =
    Metal_backend.with_select_rendering ~blend (fun () ->
        Context.link
          (Context.compile_lowered
             ~lowered_transform:(fun segment -> [ segment ])
             root
             (Context.lowering_as_written ~name:work.name
                (Bench_harness.scratch_segment work.segment))))
  in
  match sources with
  | [ source ] -> ((ctx, routine), source)
  | _ ->
      Context.release ctx;
      failwith (work.name ^ ": expected one emitted Metal source")

let check label (ctx, routine) work { seeds; want } =
  let ctx = Context.set_values ctx work.output (Array.create ~len:(Array.length want) unwritten) in
  let ctx =
    List.fold seeds ~init:ctx ~f:(fun ctx (node, values) -> Context.set_values ctx node values)
  in
  let ctx = Context.run ctx routine in
  let got = Context.get_values ctx work.output in
  let same_bits a b = Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b) in
  Verdict.pass_fail_all2 (label ^ " host parity") got want ~f:same_bits;
  if Verdict.any_failed () then (
    if Array.length got = Array.length want then
      Option.iter
        (Array.findi got ~f:(fun i a -> not (same_bits a want.(i))))
        ~f:(fun (i, a) -> p "%s cell %d got %h expected %h\n" label i a want.(i));
    failwith (label ^ ": readback failed"));
  (ctx, routine)

let measure (ctx, routine) =
  Autotune.admitted_timing_ms (Autotune.time_routine ~timing:Autotune.Queued ~repeats:3 ctx routine)

(* Each round times every arm once in {!Bench_design.orders}' spread mirrored rotation, so every
   pair of arms is exchanged equally often and position histograms equalize at exact multiples of
   the arm count (e.g. multiples of 4 for the four-arm comparisons). [measure_arm] defaults to
   {!measure} ([Autotune.time_routine]); stateful training-step arms pass a single-step synchronized
   sampler that restores the exact parameter snapshot before every launch. [ratios] name numerator
   and denominator arms by name. *)
let compare_times ?(measure_arm = measure) ~calls ~label
    ~(arms : (string * (Context.t * Context.routine)) list) ~ratios () =
  let n = List.length arms in
  let arms = Array.of_list arms in
  let orders = Bench_design.orders ~arms:n ~batches:calls in
  let rows =
    Array.map orders ~f:(fun order ->
        let row = Array.create ~len:n None in
        Array.iter order ~f:(fun k -> row.(k) <- measure_arm (snd arms.(k)));
        row)
  in
  (* Treatment and control have to use the same rounds for their spreads to be comparable. *)
  let rows =
    Array.map rows ~f:(fun row ->
        if Array.for_all row ~f:Option.is_some then row else Array.create ~len:n None)
  in
  let column name =
    match Array.findi arms ~f:(fun _ (arm, _) -> String.equal arm name) with
    | Some (k, _) -> Array.map rows ~f:(fun row -> row.(k))
    | None -> failwith (label ^ ": no arm " ^ name)
  in
  let show (name, _) =
    Bench_retime.spread_fields ~name:(name ^ "_ms") (Bench_retime.spread_of (column name))
  in
  let ratio (num, den) =
    let r = Bench_retime.paired_ratio ~num:(column num) ~den:(column den) in
    if r.pairs < Bench_retime.min_readings then
      failwith (Printf.sprintf "%s: only %d of %d timing rounds admitted" label r.pairs calls);
    Bench_retime.ratio_fields ~name:(num ^ "_over_" ^ den) r
  in
  p "%s %s %s\n" label
    (String.concat ~sep:" " (List.map (Array.to_list arms) ~f:show))
    (String.concat ~sep:" " (List.map ratios ~f:ratio))

let dump_source ~name ~arm src =
  Option.iter (Stdlib.Sys.getenv_opt "BENCH_SELECT_SOURCES") ~f:(fun dir ->
      Stdlib.Out_channel.with_open_text (Printf.sprintf "%s/%s_%s.metal" dir name arm) (fun oc ->
          Stdlib.Out_channel.output_string oc src))

let compare_code ~root ~control work f =
  let short, src_a = compile ~root ~blend:false work in
  Exn.protect
    ~finally:(fun () -> Context.release (fst short))
    ~f:(fun () ->
      let blend, src_b = compile ~root ~blend:true work in
      Exn.protect
        ~finally:(fun () -> Context.release (fst blend))
        ~f:(fun () ->
          let label = "metal/" ^ work.name in
          let matches =
            if control then String.equal src_a src_b && not (has_local src_b)
            else (not (has_local src_a)) && has_local src_b
          in
          dump_source ~name:work.name ~arm:"short" src_a;
          dump_source ~name:work.name ~arm:"blend" src_b;
          Verdict.pass_fail (label ^ " emitted rendering") matches;
          if Verdict.any_failed () then failwith (label ^ ": source check failed");
          f ~label short blend))

(* === The training step === *)

(* A cifar-scale two-conv classifier (benchmarks/README.md's [cifar_conv] geometry: 3-channel 44x44
   images, valid 5x5 convs into 32 then 64 channels, each followed by ReLU and a 2x2 max pool, then
   fc 128, fc 84 and 10 logits) on generated inputs, one step of cross-entropy, backward and SGD.
   Its backward holds both selects the segments above isolate: ReLU's gate and max-pool's [where (m
   = h) g 0]. *)
type step = {
  loss : Tensor.t;
  comp : Ir.Assignments.comp;
  init_ctx : Context.t;
  snapshot : (Ir.Tnode.t * float array) list;
  bias_param : Ir.Tnode.t;
  bias_grad : Ir.Tnode.t;
}

let build_step ~root ~batch =
  let x =
    Operation.init ~l:"sel_step_x" ~prec:Ir.Ops.single ~b:[ batch ] ~o:[ 44; 44; 3 ]
      ~f:(fun i ->
        Float.of_int ((((i.(0) * 7) + (i.(1) * 3) + (i.(2) * 5) + i.(3)) % 17) - 8) /. 8.)
      ~grad_spec:Tensor.Prohibit_grad ()
  in
  let targets =
    Operation.init ~l:"sel_step_y" ~prec:Ir.Ops.single ~b:[ batch ] ~o:[ 10 ]
      ~f:(fun i -> if i.(1) = i.(0) * 3 % 10 then 1. else 0.)
      ~grad_spec:Tensor.Prohibit_grad ()
  in
  let conv label c = Nn_blocks.conv2d ~label ~kernel_size:5 ~use_padding:false ~out_channels:c () in
  let conv1_params = ref [] in
  let conv1 =
    let saved = !Tensor.param_postprocess in
    (Tensor.param_postprocess :=
       fun p ->
         let p = saved p in
         conv1_params := p :: !conv1_params;
         p);
    Exn.protect
      ~f:(fun () -> conv [ "sel_conv1" ] 32)
      ~finally:(fun () -> Tensor.param_postprocess := saved)
  in
  let conv2 = conv [ "sel_conv2" ] 64 in
  let pool1 = Nn_blocks.max_pool2d ~stride:2 ~window_size:2 () in
  let pool2 = Nn_blocks.max_pool2d ~stride:2 ~window_size:2 () in
  let fc1 = Nn_blocks.mlp_layer ~label:[ "sel_fc1" ] ~hid_dim:128 () in
  let fc2 = Nn_blocks.mlp_layer ~label:[ "sel_fc2" ] ~hid_dim:84 () in
  let%op logits =
    ({ w_logits } * fc2 (fc1 (pool2 (relu (conv2 (pool1 (relu (conv1 x)))))))) + { b_logits = 0. }
  in
  let%op loss =
    Nn_blocks.cross_entropy_loss ~spec:"...|v" ~normalize_by:!..batch () ~logits ~targets
  in
  let bias_param, bias_grad =
    match
      List.filter_map !conv1_params ~f:(fun p ->
          (* [conv2d] builds [{ bias = 0. }] as a leaf term ([children = []]) and [{ kernel }] from
             the default uniform initializer expression (non-empty [children]). *)
          if List.is_empty p.Tensor.children then
            Option.map p.Tensor.diff ~f:(fun d -> (p.Tensor.value, d.Tensor.grad))
          else None)
    with
    | [ pair ] -> pair
    | pairs ->
        failwith
          (Printf.sprintf "sel_step: expected one bias_sel_conv1 parameter with grad, got %d"
             (List.length pairs))
  in
  let update = Train.grad_update loss in
  let sgd = Train.sgd_update ~learning_rate:(TDSL.O.( !. ) 0.01) loss in
  let comp = Ir.Assignments.sequence [ update; sgd ] in
  let init_ctx = Train.init_params root Ir.Indexing.Empty loss in
  let snapshot = Bench_harness.param_values init_ctx loss in
  { loss; comp; init_ctx; snapshot; bias_param; bias_grad }

let compile_step ?(name = "sel_step") ?min_serial ?lowered_transform ~policy step =
  let (ctx, routine), sources =
    Metal_backend.with_select_rendering_policy ~policy (fun () ->
        match (lowered_transform, min_serial) with
        | Some lowered_transform, _ ->
            Context.compile ~name ~lowered_transform step.init_ctx step.comp Ir.Indexing.Empty
        | None, None -> Autotune.untuned_compile ~name step.init_ctx step.comp Ir.Indexing.Empty
        | None, Some min_serial ->
            Autotune.seeded_default ~name ~min_serial step.init_ctx step.comp Ir.Indexing.Empty)
  in
  (* The routine that runs is the extent's last compile: an untuned compile may retry after a
     rejected attempt that already emitted, so only the last source describes it. *)
  match List.last sources with
  | Some source ->
      if List.length sources > 1 then
        p "%s: %d compiles in the extent, the last one checked\n" name (List.length sources);
      ((ctx, routine), source)
  | None ->
      Context.release ctx;
      failwith (name ^ ": expected emitted Metal source")

(* One step from the initial parameters: the updated context, then the loss and every updated
   parameter, in order. *)
let run_step step (ctx, routine) =
  let ctx =
    List.fold step.snapshot ~init:ctx ~f:(fun ctx (tn, values) -> Context.set_values ctx tn values)
  in
  let ctx = Context.run ctx routine in
  let outputs =
    Array.concat
      (Context.get_values ctx step.loss.Tensor.value
      :: List.map step.snapshot ~f:(fun (tn, _) -> Context.get_values ctx tn))
  in
  (ctx, outputs)

let step_outputs step cr = snd (run_step step cr)
let count_sub src ~sub = List.length (String.substr_index_all src ~may_overlap:false ~pattern:sub)

let step_close a b =
  Float.is_finite a && Float.is_finite b && Float.(abs (a -. b) <= 1e-4 *. max 1. (abs b))

let arrays_bitwise_equal a b =
  Array.length a = Array.length b
  && Array.for_all2_exn a b ~f:(fun x y ->
      Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y))

let launch_threads (seg : LL.optimized) =
  let dims = LL.launch_dims seg.LL.llc in
  Array.fold dims.grid ~init:(LL.launch_block_threads dims) ~f:( * )

(* Mirrors Metal's [Blend_serial_loop] predicate in [C_syntax]: at least one [Serial] loop and no
   hardware-parallel [Grid], [Workgroup], or [Workgroup_reduce] loops. *)
let is_serial_loop_kernel (llc : LL.t) =
  let hooks =
    {
      (LL.Access_fold.hooks ()) with
      statement =
        (fun _ (has_serial, has_parallel) stmt ->
          match stmt with
          | LL.For_loop { axis = LL.Serial; _ } -> LL.Access_fold.Continue (true, has_parallel)
          | LL.For_loop { axis = LL.Grid | LL.Workgroup | LL.Workgroup_reduce; _ } ->
              LL.Access_fold.Continue (has_serial, true)
          | _ -> LL.Access_fold.Continue (has_serial, has_parallel));
    }
  in
  let has_serial, has_parallel =
    LL.Access_fold.fold ~policy:LL.Access_fold.structural ~hooks ~init:(false, false) llc
  in
  has_serial && not has_parallel

(* True when [llc] writes a non-zero value to [target] (excluding both whole-node [Zero_out] and
   expanded zero-fills, even when several nodes share one zero-init segment). *)
let writes_value target (llc : LL.t) =
  let hooks =
    {
      (LL.Access_fold.hooks ()) with
      statement =
        (fun _ found stmt ->
          if found then LL.Access_fold.Prune true
          else
            match stmt with
            | LL.Zero_out _ -> LL.Access_fold.Continue false
            | LL.Set { llsc = LL.Constant c; _ } when Float.(c = 0.) ->
                LL.Access_fold.Continue false
            | _ -> (
                match LL.direct_write stmt with
                | Some tn when Ir.Tnode.equal tn target -> LL.Access_fold.Prune true
                | _ -> LL.Access_fold.Continue false));
    }
  in
  LL.Access_fold.fold ~policy:LL.Access_fold.structural ~hooks ~init:false llc

let seg_kernel_name ~routine segments idx =
  if List.length segments = 1 then routine
  else Ir.Kernel_code_cache.segment_kernel_name ~routine idx

let kernel_source ~name src =
  let marker = "kernel void " ^ name ^ "(" in
  let rec find = function
    | [] -> None
    | line :: rest when String.is_prefix line ~prefix:marker ->
        let body =
          List.take_while rest ~f:(fun l -> not (String.is_prefix l ~prefix:"kernel void "))
        in
        Some (String.concat ~sep:"\n" (line :: body))
    | _ :: rest -> find rest
  in
  find (String.split_lines src)

(* gh-ocannl-2520: positive serial-blend control. The landed untuned reduction split moves
   [bias_sel_conv1]'s gradient out of a serial kernel, so the default [serial_loop] arm emits zero
   blend sites. Compiling the same step with splitting disabled ([~min_serial:0]) keeps
   [bias_sel_conv1_grad] as a one-thread serial accumulation, so a broken [Blend_serial_loop] path
   still fails here. *)
let check_unsplit_serial_control ~label ~want step =
  let module BI = Ir.Backend_intf in
  let routine_name = "sel_step_unsplit" in
  let control_label = label ^ "/unsplit_serial_control" in
  let blend_pat = Ir.C_syntax.blend_local_a ^ " =" in
  let linked = ref [] in
  (* At the default 64-cell mapping threshold (> 32 channels), [Autotune.seeded_default
     ~min_serial:0] leaves [bias_sel_conv1_grad] on one serial thread. When the caller lowers
     [gpu_schedule_min_parallel] to 32 or below, pin the control's own schedule at 64 so the timed
     arms keep the caller's threshold while the positive control still exercises
     [Blend_serial_loop]. *)
  let control_min_parallel = 64 in
  let lowered_transform =
    if Utils.registered_int ~arg_name:"gpu_schedule_min_parallel" > 32 then None
    else
      let limits = Context.hardware_limits step.init_ctx in
      let preset = Ir.Schedule.default_gpu ~min_parallel:control_min_parallel ~limits in
      let zero_sched = Ir.Schedule.zero_expansion ~min_parallel:control_min_parallel ~limits in
      let keep_mapping = Ir.Schedule.mapping_probe preset in
      Some
        (fun opt ->
          Ir.Schedule.fission_scheduled ~keep_mapping ~preset ~zero_sched ~static_indices:[] opt
          |> List.map ~f:(fun (_, _, _, seg) -> seg))
  in
  Exn.protect
    ~finally:(fun () -> List.iter !linked ~f:Context.release)
    ~f:(fun () ->
      let compile policy =
        let (((ctx, _), _) as arm) =
          compile_step ~name:routine_name ~min_serial:0 ?lowered_transform ~policy step
        in
        linked := ctx :: !linked;
        arm
      in
      let unsplit_short, src_short = compile BI.No_blend in
      let unsplit_serial, src_serial = compile BI.Blend_serial_loop in
      dump_source ~name:"train_step_unsplit" ~arm:"short" src_short;
      dump_source ~name:"train_step_unsplit" ~arm:"serial_loop" src_serial;
      let bias_writers segments =
        List.filter_mapi segments ~f:(fun idx seg ->
            if writes_value step.bias_grad seg.LL.llc then Some (idx, seg) else None)
      in
      let short_segments = (snd unsplit_short).Context.segments in
      let serial_segments = (snd unsplit_serial).Context.segments in
      let short_has_one_thread_writer =
        match bias_writers short_segments with
        | [ (_, seg) ] -> launch_threads seg = 1 && is_serial_loop_kernel seg.LL.llc
        | _ -> false
      in
      let bias_writer_desc, bias_threads, bias_is_serial_loop, bias_kernel_src =
        match bias_writers serial_segments with
        | [ (idx, seg) ] ->
            let kname = seg_kernel_name ~routine:routine_name serial_segments idx in
            ( kname,
              launch_threads seg,
              is_serial_loop_kernel seg.LL.llc,
              kernel_source ~name:kname src_serial )
        | writers -> (Printf.sprintf "<count=%d>" (List.length writers), 0, false, None)
      in
      let bias_blend_locals =
        Option.value_map bias_kernel_src ~default:0 ~f:(count_sub ~sub:blend_pat)
      in
      let locals_serial = count_sub src_serial ~sub:blend_pat in
      let serial_seg_blend_locals =
        List.foldi serial_segments ~init:0 ~f:(fun idx acc seg ->
            if is_serial_loop_kernel seg.LL.llc then
              let kname = seg_kernel_name ~routine:routine_name serial_segments idx in
              acc
              + Option.value_map
                  (kernel_source ~name:kname src_serial)
                  ~default:0 ~f:(count_sub ~sub:blend_pat)
            else acc)
      in
      p
        "%s short_has_local=%b serial_loop_locals=%d bias_writer=%s bias_writer_threads=%d \
         bias_writer_serial_loop=%b bias_writer_blend_locals=%d non_serial_blend_locals=%d\n"
        control_label (has_local src_short) locals_serial bias_writer_desc bias_threads
        bias_is_serial_loop bias_blend_locals
        (locals_serial - serial_seg_blend_locals);
      Verdict.pass_fail
        (control_label ^ " one-thread bias writer")
        (short_has_one_thread_writer && bias_threads = 1 && bias_is_serial_loop
       && Option.is_some bias_kernel_src);
      Verdict.pass_fail
        (control_label ^ " emitted serial blend")
        ((not (has_local src_short))
        && bias_blend_locals >= 1
        && Int.equal locals_serial serial_seg_blend_locals);
      if Verdict.any_failed () then failwith (control_label ^ ": source check failed");
      let _, got_short = run_step step unsplit_short in
      let serial_ctx, got_serial = run_step step unsplit_serial in
      let bias_updated = Context.get_values serial_ctx step.bias_param in
      let bias_nonzero =
        Array.for_all bias_updated ~f:Float.is_finite
        && Array.exists bias_updated ~f:(fun v -> Float.(v <> 0.))
      in
      let bitwise_unsplit = arrays_bitwise_equal got_serial got_short in
      let bitwise_split = arrays_bitwise_equal got_serial want in
      p
        "%s step_values=%d bias_nonzero=%b bitwise_equal_to_unsplit_short=%b \
         bitwise_equal_to_short=%b loss=%.6f\n"
        control_label (Array.length got_serial) bias_nonzero bitwise_unsplit bitwise_split
        got_serial.(0);
      Verdict.pass_fail (control_label ^ " bias updated nonzero") bias_nonzero;
      Verdict.pass_fail_all2
        (control_label ^ " step parity with unsplit short")
        got_serial got_short ~f:step_close;
      Verdict.pass_fail_all2
        (control_label ^ " step parity with short")
        got_serial want ~f:step_close;
      if Verdict.any_failed () then failwith (control_label ^ ": step parity failed"))

let compare_step ~dry ~step_segments ~calls step =
  let module BI = Ir.Backend_intf in
  let linked = ref [] in
  Exn.protect
    ~finally:(fun () -> List.iter !linked ~f:Context.release)
    ~f:(fun () ->
      let arms =
        List.map
          [
            ("short", BI.No_blend);
            ("serial_loop", BI.Blend_serial_loop);
            ("blend", BI.Blend_speculable);
            ("control", BI.No_blend);
          ]
          ~f:(fun (name, policy) ->
            let (((ctx, _), _) as arm) = compile_step ~policy step in
            linked := ctx :: !linked;
            (name, arm))
      in
      let get name = List.Assoc.find_exn arms ~equal:String.equal name in
      let _, src_a = get "short" in
      let _, src_s = get "serial_loop" in
      let _, src_b = get "blend" in
      let _, src_c = get "control" in
      let label = "metal/train_step" in
      let same x y = String.equal (canonical x) (canonical y) in
      let control_matches = same src_a src_c in
      if not control_matches then (
        let la = String.split_lines src_a and lc = String.split_lines src_c in
        p "%s control source differs: %d vs %d lines\n" label (List.length la) (List.length lc);
        Option.iter
          (let n = Int.min (List.length la) (List.length lc) in
           List.findi
             (List.zip_exn (List.take la n) (List.take lc n))
             ~f:(fun _ (x, y) -> not (String.equal x y)))
          ~f:(fun (k, (x, y)) ->
            let cut s = String.prefix s 240 in
            p "%s line %d short:   %s\n%s line %d control: %s\n" label (k + 1) (cut x) label (k + 1)
              (cut y)));
      let locals_s = count_sub src_s ~sub:(Ir.C_syntax.blend_local_a ^ " =") in
      let locals_b = count_sub src_b ~sub:(Ir.C_syntax.blend_local_a ^ " =") in
      p "%s control_matches=%b short_has_local=%b serial_loop_locals=%d blend_locals=%d\n" label
        control_matches (has_local src_a) locals_s locals_b;
      (* The untuned split can move every selected accumulation out of a serial kernel. The
         serial-only policy may then emit the same selects as the short-circuit control. *)
      Verdict.pass_fail (label ^ " emitted rendering")
        (control_matches && (not (has_local src_a)) && locals_s < locals_b);
      if Verdict.any_failed () then failwith (label ^ ": source check failed");
      List.iter arms ~f:(fun (name, (_, src)) ->
          dump_source ~name:"train_step" ~arm:name src;
          p "%s/%s source_bytes=%d blend_locals=%d short_selects=%d\n" label name
            (String.length src)
            (count_sub src ~sub:(Ir.C_syntax.blend_local_a ^ " ="))
            (count_sub src ~sub:" ? "));
      let want =
        let c, _ = get "short" in
        step_outputs step c
      in
      List.iter arms ~f:(fun (name, (c, _)) ->
          let got = step_outputs step c in
          let bitwise = arrays_bitwise_equal got want in
          p "%s/%s step_values=%d bitwise_equal_to_short=%b loss=%.6f\n" label name
            (Array.length got) bitwise got.(0);
          Verdict.pass_fail_all2
            (label ^ "/" ^ name ^ " step parity with short")
            got want ~f:step_close;
          if Verdict.any_failed () then failwith (label ^ ": step parity failed"));
      check_unsplit_serial_control ~label ~want step;
      (* Restore the exact parameter snapshot and synchronize before every single timed step so
         parameters, ReLU masks, and pooling masks stay identical across every sample and arm. *)
      let measure_step (ctx, routine) =
        let ctx =
          List.fold step.snapshot ~init:ctx ~f:(fun ctx (tn, values) ->
              Context.set_values ctx tn values)
        in
        Context.sync ctx;
        let t0 = Mtime_clock.counter () in
        let ctx = Context.run ctx routine in
        Context.sync ctx;
        let ms = Mtime.Span.to_float_ns (Mtime_clock.count t0) /. 1e6 in
        if Float.is_finite ms && Float.is_positive ms then Some ms else None
      in
      if not dry then (
        List.iter arms ~f:(fun (_, (c, _)) -> ignore (measure_step c : float option));
        compare_times ~measure_arm:measure_step ~calls ~label
          ~arms:(List.map arms ~f:(fun (name, (c, _)) -> (name, c)))
          ~ratios:
            [
              ("serial_loop", "short");
              ("blend", "short");
              ("blend", "serial_loop");
              ("control", "short");
            ]
          ();
        if step_segments then (
          let (short_ctx, short_routine), _ = get "short" in
          let (blend_ctx, blend_routine), _ = get "blend" in
          let seg_identity i (seg : Ir.Low_level.optimized) =
            (* Match shared graph writers by UID so distinct tensors sharing a stable label (e.g.
               separate [relu] nodes) do not collide as duplicates; exclude namespaced staging
               buffers whose UIDs increment per compile, and keep rendered labels for display. *)
            let key =
              List.filter_map (Bench_harness.writes_of seg.Ir.Low_level.llc) ~f:(fun tn ->
                  if String.equal tn.Ir.Tnode.namespace Ir.Tnode.default_namespace then
                    Some tn.Ir.Tnode.uid
                  else None)
              |> List.sort ~compare:Int.compare |> List.map ~f:Int.to_string
              |> String.concat ~sep:","
            in
            let display =
              Bench_harness.written_tensor_names seg
              |> List.sort ~compare:String.compare |> String.concat ~sep:","
            in
            let geom = Bench_harness.segment_geometry seg in
            let stmts = List.length (Ir.Low_level.flat_lines [ seg.Ir.Low_level.llc ]) in
            let io = Bench_harness.segment_io seg in
            (i, seg, key, display, geom, stmts, io)
          in
          let short_ids = List.mapi short_routine.Context.segments ~f:seg_identity in
          let blend_ids = List.mapi blend_routine.Context.segments ~f:seg_identity in
          let group_by_key xs =
            let tbl = Hashtbl.create (module String) in
            List.iter xs ~f:(fun ((_, _, key, _, _, _, _) as entry) ->
                Hashtbl.add_multi tbl ~key ~data:entry);
            tbl
          in
          let short_by_key = group_by_key short_ids in
          let blend_by_key = group_by_key blend_ids in
          let matched_blend_indices = Hash_set.create (module Int) in
          let report_unmatched ~arm ~idx ~reason ~geom ~stmts ~io ~display =
            p "%s/unmatched_segment arm=%s idx=%d reason=%s %s stmts=%d %s w:%s\n" label arm idx
              reason geom stmts io
              (if String.is_empty display then "<none>" else display)
          in
          List.iter short_ids ~f:(fun (si, s_seg, key, display, s_geom, s_stmts, s_io) ->
              let s_group = Hashtbl.find_multi short_by_key key in
              let b_group = Hashtbl.find_multi blend_by_key key in
              if String.is_empty key then
                report_unmatched ~arm:"short" ~idx:si ~reason:"no_writes" ~geom:s_geom
                  ~stmts:s_stmts ~io:s_io ~display
              else if List.length s_group <> 1 then
                report_unmatched ~arm:"short" ~idx:si ~reason:"duplicate_short_writes" ~geom:s_geom
                  ~stmts:s_stmts ~io:s_io ~display
              else
                match b_group with
                | [] ->
                    report_unmatched ~arm:"short" ~idx:si ~reason:"missing_in_blend" ~geom:s_geom
                      ~stmts:s_stmts ~io:s_io ~display
                | _ :: _ :: _ ->
                    report_unmatched ~arm:"short" ~idx:si ~reason:"duplicate_blend_writes"
                      ~geom:s_geom ~stmts:s_stmts ~io:s_io ~display
                | [ (bi, b_seg, _, b_display, b_geom, b_stmts, b_io) ] ->
                    if
                      not
                        (String.equal s_geom b_geom && Int.equal s_stmts b_stmts
                       && String.equal s_io b_io)
                    then (
                      report_unmatched ~arm:"short" ~idx:si ~reason:"identity_mismatch" ~geom:s_geom
                        ~stmts:s_stmts ~io:s_io ~display;
                      report_unmatched ~arm:"blend" ~idx:bi ~reason:"identity_mismatch" ~geom:b_geom
                        ~stmts:b_stmts ~io:b_io ~display:b_display;
                      Hash_set.add matched_blend_indices bi)
                    else (
                      Hash_set.add matched_blend_indices bi;
                      let seg_name = Printf.sprintf "sel_step_seg%d_%d" si bi in
                      let compile_one ctx ~blend seg =
                        let (c, r), srcs =
                          Metal_backend.with_select_rendering ~blend (fun () ->
                              Context.link
                                (Context.compile_lowered
                                   ~lowered_transform:(fun s -> [ s ])
                                   ctx
                                   (Context.lowering_as_written ~name:seg_name
                                      (Bench_harness.scratch_segment seg))))
                        in
                        ((c, r), String.concat ~sep:"\n" srcs)
                      in
                      let sc, _s_src = compile_one short_ctx ~blend:false s_seg in
                      Exn.protect
                        ~finally:(fun () -> Context.release (fst sc))
                        ~f:(fun () ->
                          let bc, b_src = compile_one blend_ctx ~blend:true b_seg in
                          Exn.protect
                            ~finally:(fun () -> Context.release (fst bc))
                            ~f:(fun () ->
                              if has_local b_src then
                                compare_times ~calls
                                  ~label:
                                    (Printf.sprintf "%s/seg%d(blend=%d)[w:%s]" label si bi display)
                                  ~arms:[ ("short", sc); ("blend", bc) ]
                                  ~ratios:[ ("blend", "short") ]
                                  ()))));
          List.iter blend_ids ~f:(fun (bi, _, key, b_display, b_geom, b_stmts, b_io) ->
              if not (Hash_set.mem matched_blend_indices bi) then
                let reason =
                  if String.is_empty key then "no_writes"
                  else if List.length (Hashtbl.find_multi blend_by_key key) <> 1 then
                    "duplicate_blend_writes"
                  else if List.is_empty (Hashtbl.find_multi short_by_key key) then
                    "missing_in_short"
                  else "duplicate_short_writes"
                in
                report_unmatched ~arm:"blend" ~idx:bi ~reason ~geom:b_geom ~stmts:b_stmts ~io:b_io
                  ~display:b_display))))

let () =
  let args = Bench_args.create "bench_metal_select" in
  let elements = Bench_args.int args 0 ~name:"elements" ~default:(1 lsl 22) in
  let batch = Bench_args.int args 1 ~flag:"step-batch" ~name:"step-batch" ~default:64 in
  let dry = Bench_args.flag args ~name:"dry-run" in
  let step_only = Bench_args.flag args ~name:"step-only" in
  let step_segments = Bench_args.flag args ~name:"step-segments" in
  if elements % 256 <> 0 then invalid_arg "elements must be a multiple of 256";
  if not (String.equal (Utils.get_global_arg ~arg_name:"metal_kernel_cache_mib" ~default:"64") "0")
  then invalid_arg "set OCANNL_METAL_KERNEL_CACHE_MIB=0 to witness every Metal compile";
  let root = Context.auto () in
  Exn.protect
    ~finally:(fun () -> Context.release root)
    ~f:(fun () ->
      let backend = Context.backend_name root in
      if not (String.equal backend "metal") then
        invalid_arg "bench_metal_select requires --ocannl_backend=metal";
      let calls =
        match Stdlib.Sys.getenv_opt "BENCH_RETIME_CALLS" with
        | None -> 8
        | Some _ -> Bench_retime.calls_of_env ()
      in
      if calls % 4 <> 0 then
        invalid_arg
          (Printf.sprintf
             "bench_metal_select: BENCH_RETIME_CALLS=%d must be a multiple of 4 for the four-arm \
              comparisons"
             calls);
      let caps = Metal_backend.host_capabilities () in
      let cap k = Option.value ~default:"unknown" (List.Assoc.find caps ~equal:String.equal k) in
      p
        "backend=%s elements=%d pool_images=%d \
         densities=uniform_zero,uniform_half,sparse,half_div,dense step=cifar_conv step_batch=%d \
         timing=queued calls=%d dry_run=%b metal_math_api=%s metal_driver_build=%s\n"
        backend elements (elements / 16) batch calls dry (cap "metal_math_api")
        (cap "metal_driver_build");
      p "4-arm %s\n" (Bench_design.describe ~arms:4 ~batches:calls);
      let node = Ll_test.node_factory ~first_id:20000 ~dims:[| elements |] () in
      let control = pointwise ~elements ~node Control in
      let workloads =
        if step_only then []
        else
          List.map [ Where_zero; Relu_gate; Where_eq; Where_masked ] ~f:(pointwise ~elements ~node)
          @ [
              causal_mask ~elements ~node;
              reg_arm ~elements ~node;
              serial_relu_accum ();
              pool ~root ~elements;
            ]
      in
      let step = build_step ~root ~batch in
      Exn.protect
        ~finally:(fun () -> Context.release step.init_ctx)
        ~f:(fun () ->
          if not step_only then
            compare_code ~root ~control:true control (fun ~label control_short control_blend ->
                let fixture = (snd (List.hd_exn control.fixtures)) () in
                let control_short = check (label ^ "/short") control_short control fixture in
                let control_blend = check (label ^ "/blend") control_blend control fixture in
                List.iter workloads ~f:(fun work ->
                    compare_code ~root ~control:false work (fun ~label short blend ->
                        List.iter work.fixtures ~f:(fun (density, fixture) ->
                            let label = label ^ "/" ^ density in
                            let fixture = fixture () in
                            if String.equal density "pool" || String.equal density "causal" then
                              p "%s nonzero_or_active=%d/%d\n" label
                                (Array.count fixture.want ~f:(fun v ->
                                     Float.(is_finite v && v <> 0.)))
                                (Array.length fixture.want);
                            let short = check (label ^ "/short") short work fixture in
                            let blend = check (label ^ "/blend") blend work fixture in
                            if not dry then
                              compare_times ~calls ~label
                                ~arms:
                                  [
                                    ("short", short);
                                    ("control_short", control_short);
                                    ("blend", blend);
                                    ("control_blend", control_blend);
                                  ]
                                ~ratios:[ ("blend", "short"); ("control_blend", "control_short") ]
                                ()))));
          compare_step ~dry ~step_segments ~calls step))
