(* gh-ocannl-2928: one precision-aware type rule ([Low_level.preserves_elision_types]) for erasing a
   shut gate's operand and a decided [Where]'s dead arm, mirrored in [fold_llc]'s [Where] folds.

   1. On integer slots, erasing a [float_valued] dead [Where] arm when the kept arm is not
   [float_valued] turns C's promoted float arithmetic into integer arithmetic: [((x + Where (1, y,
   sin z)) / 2) * 2] drops from odd [x + y] to even [((x + y) / 2) * 2]. Both polarities ([Where (1,
   ...)] and [Where (0, ...)]) and [fold_llc]'s identical-index shortcut ([Where (i == i, ...)]) are
   compared against the unelided IR installed via [Ll_test.optimize_scoped ~raw] and independently
   worked values.

   2. On narrow float slots ([half]), erasing a dead [Where] arm or condition carrying an RNG
   conversion ([mentions_rng_conversion]) unpins [rendered_store_prec] / [Skip_accum_pinned] from
   storage width to f32. Elementwise [((x + Where (1, y, draw)) - x) + y] discriminates [y] vs [2y]
   on widening backends (cc with [narrow_compute_f32 = true]), a [single]-annotated [Where]
   condition holding a shut RNG gate inside a [half] store pins why RNG preservation cannot be gated
   on local slot precision alone, and an accumulating [half] reduction under [Fp16_wide]
   discriminates numerically on CUDA and HIP as well as cc.

   3. Under [Div] on a float slot, [fold_llc] must not collapse a [Where] whose kept arm is
   [int_typed] and whose dropped arm is float-typed, or float division becomes integer division.

   4. On float slots ([single], [double]), [float_valued] cannot alter C arithmetic promotion, so
   nested shut gates over decided [Where] arms ([Relu_gate (-1., Where (1, gx, sin z))] and depth-2
   nesting) elide in ONE pass inside [virtual_llc]'s [walk_scalar_operands] — isolated on a
   materialized consumer (where pass 2 never runs) as well as a deferred template. *)

open Base
open Ll_test
open Verdict.Claims
module LL = Ir.Low_level
module Ops = Ir.Ops
module Tn = Ir.Tnode

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let supports_f64 = (Context.codegen_capabilities (Context.auto ())).Ir.Backend_intf.supports_f64
let f64_leg = Verdict.leg ~when_:supports_f64 ~on:backend_name ()

let c_int_truth_leg =
  Verdict.leg ~when_:(not (String.equal backend_name "metal")) ~on:backend_name ()

let dim = 4
let next_first_id = ref 29280

let fresh_node ?(dims = [| dim |]) ~prec label =
  next_first_id := !next_first_id + 1;
  node_factory ~prec ~first_id:!next_first_id ~dims () label

let inputs (o : LL.optimized) =
  let (ins, _), _ = LL.input_and_output_nodes o in
  ins

let template_count (ctx : LL.optimize_ctx) self ~f =
  Option.map (Hashtbl.find ctx.LL.computations self) ~f:(fun comps ->
      List.sum (module Int) comps ~f:(fun (_, body) -> count_scalar ~f body))

let read_of tn = function LL.Get (t, _) -> Tn.equal t tn | _ -> false
let is_sin = function LL.Unop (Ops.Sin, _) -> true | _ -> false
let is_cos = function LL.Unop (Ops.Cos, _) -> true | _ -> false
let is_where = function LL.Ternop (Ops.Where, _, _, _) -> true | _ -> false
let has_rng_conversion (llc : LL.t) = count_scalar ~f:LL.mentions_rng_conversion llc > 0
let rng_draw = LL.Unop (Ops.Uint4x32_to_prec_uniform1, (LL.Constant_bits (-1L), Ops.uint4x32))

(* Raw carrier for [optimize_scoped ~raw]: mentions every input and writes [out] so the traced store
   and input/output sets match the unelided [scoped] program. *)
let raw_carrier ~out ins =
  let s = sym () in
  let at = [| iter s |] in
  let sum = List.fold ins ~init:(c 0.) ~f:(fun acc tn -> add_own acc (get tn at)) in
  loop_n s dim (set out at sum)

let check_differential ~label ~name ~prec ~make_rhs ~seed_vals ~expected ?(check_opt = fun _ -> ())
    ?(c_int_worked = false) () =
  let x = fresh_node ~prec (name ^ "_x")
  and y = fresh_node ~prec (name ^ "_y")
  and z = fresh_node ~prec (name ^ "_z")
  and out_opt = fresh_node ~prec (name ^ "_out_opt")
  and out_raw = fresh_node ~prec (name ^ "_out_raw") in
  List.iter [ x; y; z; out_opt; out_raw ] ~f:materialize;
  let build out =
    let s = sym () in
    let at = [| iter s |] in
    loop_n s dim (set out at (make_rhs s (get x at) (get y at) (get z at)))
  in
  let code_opt = build out_opt in
  let code_raw = build out_raw in
  let o_opt = optimize ~name:(name ^ "_opt") code_opt in
  check_opt o_opt;
  let o_raw =
    optimize_scoped ~name:(name ^ "_raw") ~raw:(raw_carrier ~out:out_raw [ x; y; z ]) code_raw
  in
  let sx, sy, sz = seed_vals in
  let got_opt =
    execute ~name:(name ^ "_opt") o_opt
      ~seed:[ (x, sx); (y, sy); (z, sz); (out_opt, blank dim) ]
      ~read:[ out_opt ]
    |> List.hd_exn
  in
  let got_raw =
    execute ~name:(name ^ "_raw") o_raw
      ~seed:[ (x, sx); (y, sy); (z, sz); (out_raw, blank dim) ]
      ~read:[ out_raw ]
    |> List.hd_exn
  in
  p_all2 (label ^ ": optimized matches unelided") got_opt got_raw ~f:Float.equal;
  if c_int_worked then
    in_leg ~leg:c_int_truth_leg (label ^ ": optimized matches worked values") (fun claim ->
        p_all2 claim got_opt expected ~f:Float.equal)
  else p_all2 (label ^ ": optimized matches worked values") got_opt expected ~f:Float.equal

let case_int32_where () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 1)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 2)) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  let expected = Array.map2_exn sx sy ~f:( +. ) in
  let wrap x sel = mul_own (binop_own Ops.Div (add_own x sel) (c 2.)) (c 2.) in
  check_differential ~label:"int32 where 1 (dead sin else-arm)" ~name:"wet_i32_true" ~prec:Ops.int32
    ~seed_vals:(sx, sy, sz) ~expected
    ~make_rhs:(fun _ x y z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      wrap x (where_own (ic 1) y sin_z))
    ();
  check_differential ~label:"int32 where 0 (dead sin then-arm)" ~name:"wet_i32_false"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected
    ~make_rhs:(fun _ x y z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      wrap x (where_own (ic 0) sin_z y))
    ();
  check_differential ~label:"int32 where (i == i) (dead sin else-arm)" ~name:"wet_i32_eq"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected
    ~make_rhs:(fun s x y z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      let cond = binop_own Ops.Cmpeq (embed s) (embed s) in
      wrap x (where_own cond y sin_z))
    ();
  (* Deferred virtual producer across two routines. *)
  let build_deferred tag =
    let x = fresh_node ~prec:Ops.int32 (tag ^ "_x")
    and y = fresh_node ~prec:Ops.int32 (tag ^ "_y")
    and z = fresh_node ~prec:Ops.int32 (tag ^ "_z")
    and v = fresh_node ~prec:Ops.int32 (tag ^ "_v")
    and out = fresh_node ~prec:Ops.int32 (tag ^ "_out") in
    List.iter [ x; y; z; out ] ~f:materialize;
    let s1 = sym () and s2 = sym () in
    let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| get z [| iter s1 |] |] in
    let llc_a =
      loop_n s1 dim
        (set v
           [| iter s1 |]
           (wrap (get x [| iter s1 |]) (where_own (ic 1) (get y [| iter s1 |]) sin_z)))
    in
    let llc_b = loop_n s2 dim (set out [| iter s2 |] (get v [| iter s2 |])) in
    (x, y, z, v, out, llc_a, llc_b)
  in
  let x, y, z, v, out, llc_a, llc_b = build_deferred "wet_i32_def" in
  let ctx = LL.empty_optimize_ctx () in
  let o_a = optimize_in ctx ~name:"wet_i32_def_a" llc_a in
  p "int32 deferred where: routine A defers v" (known_virtual o_a v);
  p "int32 deferred where: stored template keeps sin z"
    (Option.value (template_count ctx v ~f:is_sin) ~default:0 > 0);
  let o_b = optimize_in ctx ~name:"wet_i32_def_b" llc_b in
  let got =
    execute ~name:"wet_i32_def_b" o_b
      ~seed:[ (x, sx); (y, sy); (z, sz); (out, blank dim) ]
      ~read:[ out ]
    |> List.hd_exn
  in
  let xm, ym, zm, vm, outm, llc_am, llc_bm = build_deferred "wet_i32_defm" in
  materialize vm;
  let ctx_m = LL.empty_optimize_ctx () in
  let o_am = optimize_in ctx_m ~name:"wet_i32_defm_a" llc_am in
  let o_bm = optimize_in ctx_m ~name:"wet_i32_defm_b" llc_bm in
  let after_am = run ~name:"wet_i32_defm_a" o_am ~seed:[ (xm, sx); (ym, sy); (zm, sz) ] in
  let got_m =
    execute ~ctx:after_am ~name:"wet_i32_defm_b" o_bm ~seed:[ (outm, blank dim) ] ~read:[ outm ]
    |> List.hd_exn
  in
  p_all2 "int32 deferred where: deferred agrees with materialized" got got_m ~f:Float.equal;
  p_all2 "int32 deferred where: deferred matches worked values" got expected ~f:Float.equal;
  (* Positive control: kept arm is already [float_valued] ([cos y]), so dead [sin z] IS elided. *)
  let xc = fresh_node ~prec:Ops.int32 "wet_i32_ctrl_x"
  and yc = fresh_node ~prec:Ops.int32 "wet_i32_ctrl_y"
  and zc = fresh_node ~prec:Ops.int32 "wet_i32_ctrl_z"
  and vc = fresh_node ~prec:Ops.int32 "wet_i32_ctrl_v"
  and outc = fresh_node ~prec:Ops.int32 "wet_i32_ctrl_out" in
  List.iter [ xc; yc; zc; outc ] ~f:materialize;
  let s1 = sym () and s2 = sym () in
  let cos_y = LL.apply_op (Ops.Unop Ops.Cos) [| get yc [| iter s1 |] |] in
  let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| get zc [| iter s1 |] |] in
  let llc_ca =
    loop_n s1 dim
      (set vc [| iter s1 |] (wrap (get xc [| iter s1 |]) (where_own (ic 1) cos_y sin_z)))
  in
  let llc_cb = loop_n s2 dim (set outc [| iter s2 |] (get vc [| iter s2 |])) in
  let ctx_c = LL.empty_optimize_ctx () in
  let o_ca = optimize_in ctx_c ~name:"wet_i32_ctrl_a" llc_ca in
  p "int32 float-kept control: routine A defers v" (known_virtual o_ca vc);
  p "int32 float-kept control: dead sin z is elided from template"
    (Option.equal Int.equal (template_count ctx_c vc ~f:(read_of zc)) (Some 0)
    && Option.equal Int.equal (template_count ctx_c vc ~f:is_sin) (Some 0));
  let o_cb = optimize_in ctx_c ~name:"wet_i32_ctrl_b" llc_cb in
  p "int32 float-kept control: z is not an input of routine B" (not (Set.mem (inputs o_cb) zc))

let case_half_where () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int (i + 1) *. 0x1p-13) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 5)) in
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.narrow_compute_f32 = true; fp16_arithmetic = Ir.Numerics.Fp16_auto })
    (fun () ->
      let check_rng label o =
        p (label ^ ": optimized IR retains mentions_rng_conversion") (has_rng_conversion o.LL.llc)
      in
      let expr x y sel = add_own (binop_own Ops.Sub (add_own x sel) x) y in
      check_differential ~label:"half where 1 (dead draw else-arm)" ~name:"wet_h_true"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where 1 (dead draw else-arm)")
        ~make_rhs:(fun _ x y _ -> expr x y (where_own (ic 1) y rng_draw))
        ();
      check_differential ~label:"half where 0 (dead draw then-arm)" ~name:"wet_h_false"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where 0 (dead draw then-arm)")
        ~make_rhs:(fun _ x y _ -> expr x y (where_own (ic 0) rng_draw y))
        ();
      check_differential ~label:"half where (i == i) (dead draw else-arm)" ~name:"wet_h_eq"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where (i == i) (dead draw else-arm)")
        ~make_rhs:(fun s x y _ ->
          let cond = binop_own Ops.Cmpeq (embed s) (embed s) in
          expr x y (where_own cond y rng_draw))
        ();
      check_differential ~label:"half where (1 + Relu_gate (-1, draw)) (condition RNG in fold_llc)"
        ~name:"wet_h_cond_rng" ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where (1 + Relu_gate (-1, draw)) (condition RNG in fold_llc)")
        ~make_rhs:(fun _ x y z ->
          let cond = add_own (c 1.) (binop_own Ops.Relu_gate (c (-1.)) rng_draw) in
          expr x y (where_own cond y z))
        ();
      check_differential ~label:"half where with single-annotated shut RNG gate condition"
        ~name:"wet_h_het_cond" ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where with single-annotated shut RNG gate condition")
        ~make_rhs:(fun _ x y z ->
          let cond =
            LL.Binop (Ops.Relu_gate, (LL.Constant (-1.), Ops.single), (rng_draw, Ops.single))
          in
          expr x y (LL.Ternop (Ops.Where, (cond, Ops.single), (z, Ops.half), (y, Ops.half))))
        ());
  (* Accumulating half reduction under [Fp16_wide]: discriminates numerically on GPU backends (CUDA,
     HIP) where [compute_prec half = half] natively, as well as on cc. *)
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.narrow_compute_f32 = true; fp16_arithmetic = Ir.Numerics.Fp16_wide })
    (fun () ->
      let kdim = 16 in
      let base_vals = Array.init dim ~f:(fun i -> 16. +. (4. *. Float.of_int i)) in
      let delta_vals =
        Array.init (dim * kdim) ~f:(fun flat ->
            let i = flat / kdim and k = flat % kdim in
            Float.of_int (k + 1 + i) *. 0x1p-12)
      in
      let init_tn = fresh_node ~prec:Ops.half "wet_hacc_init"
      and delta_tn = fresh_node ~dims:[| dim; kdim |] ~prec:Ops.half "wet_hacc_delta"
      and out_opt = fresh_node ~prec:Ops.half "wet_hacc_opt"
      and out_raw = fresh_node ~prec:Ops.half "wet_hacc_raw" in
      List.iter [ init_tn; delta_tn; out_opt; out_raw ] ~f:materialize;
      let build out =
        let s1 = sym () and s2 = sym () and k = sym () in
        seq
          (loop_n s1 dim (set out [| iter s1 |] (get init_tn [| iter s1 |])))
          (loop_n s2 dim
             (loop_n k kdim
                (set out
                   [| iter s2 |]
                   (add_own
                      (get out [| iter s2 |])
                      (where_own (ic 1) (get delta_tn [| iter s2; iter k |]) rng_draw)))))
      in
      let raw_acc =
        let s = sym () and k = sym () in
        loop_n s dim
          (loop_n k kdim
             (set out_raw
                [| iter s |]
                (add_own (get init_tn [| iter s |]) (get delta_tn [| iter s; iter k |]))))
      in
      let o_opt = optimize ~name:"wet_hacc_opt" (build out_opt) in
      let o_raw = optimize_scoped ~name:"wet_hacc_raw" ~raw:raw_acc (build out_raw) in
      p "half accum where RNG: optimized IR retains mentions_rng_conversion"
        (has_rng_conversion o_opt.LL.llc);
      let got_opt =
        execute ~name:"wet_hacc_opt" o_opt
          ~seed:[ (init_tn, base_vals); (delta_tn, delta_vals); (out_opt, blank dim) ]
          ~read:[ out_opt ]
        |> List.hd_exn
      in
      let got_raw =
        execute ~name:"wet_hacc_raw" o_raw
          ~seed:[ (init_tn, base_vals); (delta_tn, delta_vals); (out_raw, blank dim) ]
          ~read:[ out_raw ]
        |> List.hd_exn
      in
      p_all2 "half accum where RNG: optimized matches unelided" got_opt got_raw ~f:Float.equal;
      p_all2 "half accum where RNG: stays pinned to half accumulation" got_opt base_vals
        ~f:Float.equal)

let case_float_div_int_typed () =
  let sx = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let sy = Array.init dim ~f:(fun i -> 10. +. Float.of_int i) in
  let sz = Array.init dim ~f:(fun i -> 20. +. Float.of_int i) in
  let expected_float = Array.map sx ~f:(fun x -> x +. 0.5) in
  check_differential ~label:"single div over where(1, x < y, x)" ~name:"wet_f32_div_truth"
    ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:expected_float
    ~check_opt:(fun o ->
      p "single div over where(1, x < y, x): fold_llc keeps the Where" (count_where o > 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      add_own x (binop_own Ops.Div (where_own (ic 1) t1 x) denom))
    ();
  (* Both arms [int_typed] under float [Div]: [walk_scalar_operands] must keep the dead truth arm
     (rather than replacing it with float-typed [Constant 0.]), so [fold_llc] folds [Where] to the
     truth and preserves C integer division ([0] on cc/CUDA/HIP, matching the unelided IR; Metal
     casts float-slot truths to float, so the worked C-int value is gated by [c_int_truth_leg]). *)
  check_differential ~label:"single div over where(1, x < y, x < z)" ~name:"wet_f32_div_both_true"
    ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~check_opt:(fun o ->
      p "single div over where(1, x < y, x < z): fold_llc folds the Where" (count_where o = 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      add_own x (binop_own Ops.Div (where_own (ic 1) t1 t2) denom))
    ();
  check_differential ~label:"single div over where(0, x < z, x < y)" ~name:"wet_f32_div_both_false"
    ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~check_opt:(fun o ->
      p "single div over where(0, x < z, x < y): fold_llc folds the Where" (count_where o = 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      add_own x (binop_own Ops.Div (where_own (ic 0) t2 t1) denom))
    ()

let case_one_pass_nested_gates () =
  let ell_vals = Array.init dim ~f:(fun i -> 25. +. Float.of_int i) in
  let gx_vals = Array.init dim ~f:(fun i -> 55. +. Float.of_int i) in
  let z_vals = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  (* Direct materialized consumer: pass 2 ([check_and_store_virtual]) never runs on [out], so only
     [virtual_llc]'s [walk_scalar_operands] pass 1 can elide [gx] and [z]. *)
  let check_consumer ~prec ~prec_label ~depth =
    let tag = Printf.sprintf "wet_1p_%s_d%d" prec_label depth in
    let ell = fresh_node ~prec (tag ^ "_ell")
    and gx = fresh_node ~prec (tag ^ "_gx")
    and z = fresh_node ~prec (tag ^ "_z")
    and out = fresh_node ~prec (tag ^ "_out") in
    List.iter [ ell; gx; z; out ] ~f:materialize;
    let s = sym () in
    let at = [| iter s |] in
    let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| get z at |] in
    let inner = binop_own Ops.Relu_gate (c (-1.)) (where_own (ic 1) (get gx at) sin_z) in
    let gated =
      if depth = 1 then inner else binop_own Ops.Relu_gate (c (-1.)) (where_own (ic 1) inner sin_z)
    in
    let llc = loop_n s dim (set out at (add_own (get ell at) gated)) in
    let o = optimize ~name:tag llc in
    let label = Printf.sprintf "one-pass consumer (%s, depth %d)" prec_label depth in
    p (label ^ ": gx is elided in pass 1") (count_get o gx = 0);
    p (label ^ ": z is elided in pass 1") (count_get o z = 0);
    p (label ^ ": ell stays live") (count_get o ell = 1);
    let ins = inputs o in
    let no_dead_inputs = (not (Set.mem ins gx)) && not (Set.mem ins z) in
    p (label ^ ": neither gx nor z is an input") no_dead_inputs;
    let is_f64 = Ops.equal_prec prec Ops.double in
    if no_dead_inputs then
      if is_f64 then
        let got =
          if supports_f64 then
            execute ~name:tag o ~seed:[ (ell, ell_vals); (out, blank dim) ] ~read:[ out ]
            |> List.hd_exn
          else [||]
        in
        in_leg ~leg:f64_leg (label ^ ": executed values equal ell") (fun claim ->
            p_all2 claim got ell_vals ~f:Float.equal)
      else
        let got =
          execute ~name:tag o ~seed:[ (ell, ell_vals); (out, blank dim) ] ~read:[ out ]
          |> List.hd_exn
        in
        p_all2 (label ^ ": executed values equal ell") got ell_vals ~f:Float.equal
  in
  check_consumer ~prec:Ops.single ~prec_label:"single" ~depth:1;
  check_consumer ~prec:Ops.single ~prec_label:"single" ~depth:2;
  check_consumer ~prec:Ops.double ~prec_label:"double" ~depth:1;
  check_consumer ~prec:Ops.double ~prec_label:"double" ~depth:2;
  (* Merge-tainted virtual [v] in consumer pass 1 (depth 1 and depth 2): would fail with a
     cross-routine merge-splice error if pass 1 descended into the shut gate. *)
  List.iter [ 1; 2 ] ~f:(fun depth ->
      let tag = Printf.sprintf "wet_1p_merge_d%d" depth in
      let msrc = fresh_node ~prec:Ops.single (tag ^ "_msrc")
      and v = fresh_node ~prec:Ops.single (tag ^ "_v")
      and ell = fresh_node ~prec:Ops.single (tag ^ "_ell")
      and z = fresh_node ~prec:Ops.single (tag ^ "_z")
      and out = fresh_node ~prec:Ops.single (tag ^ "_out") in
      List.iter [ msrc; ell; z; out ] ~f:materialize;
      let ctx = LL.empty_optimize_ctx () in
      let s1 = sym () in
      let o_a =
        optimize_in ctx ~name:(tag ^ "_a")
          (loop_n s1 dim (set v [| iter s1 |] (LL.Get_merge_buffer (msrc, [| iter s1 |]))))
      in
      let label = Printf.sprintf "one-pass merge consumer (depth %d)" depth in
      p (label ^ ": routine A defers v") (known_virtual o_a v);
      let s2 = sym () in
      let at = [| iter s2 |] in
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| get z at |] in
      let inner = binop_own Ops.Relu_gate (c (-1.)) (where_own (ic 1) (get v at) sin_z) in
      let gated =
        if depth = 1 then inner
        else binop_own Ops.Relu_gate (c (-1.)) (where_own (ic 1) inner sin_z)
      in
      let llc_b = loop_n s2 dim (set out at (add_own (get ell at) gated)) in
      match
        try Ok (optimize_in ctx ~name:(tag ^ "_b") llc_b) with Utils.User_error msg -> Error msg
      with
      | Error msg -> p (label ^ ": routine B compiles legally (refused: " ^ msg ^ ")") false
      | Ok o_b ->
          p (label ^ ": routine B compiles legally") true;
          let no_merge = Option.is_none o_b.LL.merge_node in
          p (label ^ ": routine B declares no merge buffer") no_merge;
          if no_merge && not (Set.mem (inputs o_b) z) then
            let got =
              execute ~name:(tag ^ "_b") o_b
                ~seed:[ (ell, ell_vals); (out, blank dim) ]
                ~read:[ out ]
              |> List.hd_exn
            in
            p_all2 (label ^ ": executed values equal ell") got ell_vals ~f:Float.equal);
  (* Deferred depth-2 template (routine A -> routine B) on single and double. *)
  List.iter
    [ (Ops.single, "single"); (Ops.double, "double") ]
    ~f:(fun (prec, prec_label) ->
      let build tag =
        let gx = fresh_node ~prec (tag ^ "_gx")
        and z = fresh_node ~prec (tag ^ "_z")
        and ell = fresh_node ~prec (tag ^ "_ell")
        and v = fresh_node ~prec (tag ^ "_v")
        and out = fresh_node ~prec (tag ^ "_out") in
        List.iter [ gx; z; ell; out ] ~f:materialize;
        let s1 = sym () and s2 = sym () in
        let at = [| iter s1 |] in
        let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| get z at |] in
        let d2 =
          binop_own Ops.Relu_gate (c (-1.))
            (where_own (ic 1)
               (binop_own Ops.Relu_gate (c (-1.)) (where_own (ic 1) (get gx at) sin_z))
               sin_z)
        in
        let llc_a = loop_n s1 dim (set v at (add_own (get ell at) d2)) in
        let llc_b = loop_n s2 dim (set out [| iter s2 |] (get v [| iter s2 |])) in
        (gx, z, ell, v, out, llc_a, llc_b)
      in
      let tag = "wet_d2_" ^ prec_label in
      let gx, z, ell, v, out, llc_a, llc_b = build tag in
      let ctx = LL.empty_optimize_ctx () in
      let o_a = optimize_in ctx ~name:(tag ^ "_a") llc_a in
      let label = Printf.sprintf "deferred depth-2 gate (%s)" prec_label in
      p (label ^ ": routine A defers v") (known_virtual o_a v);
      p
        (label ^ ": stored template elides gx and z")
        (Option.equal Int.equal (template_count ctx v ~f:(read_of gx)) (Some 0)
        && Option.equal Int.equal (template_count ctx v ~f:(read_of z)) (Some 0));
      let o_b = optimize_in ctx ~name:(tag ^ "_b") llc_b in
      let ins_b = inputs o_b in
      let no_dead_inputs = (not (Set.mem ins_b gx)) && not (Set.mem ins_b z) in
      p (label ^ ": neither gx nor z is an input of routine B") no_dead_inputs;
      let is_f64 = Ops.equal_prec prec Ops.double in
      if no_dead_inputs then (
        let run_both () =
          let got =
            execute ~name:(tag ^ "_b") o_b ~seed:[ (ell, ell_vals); (out, blank dim) ] ~read:[ out ]
            |> List.hd_exn
          in
          let gxm, zm, ellm, vm, outm, llc_am, llc_bm = build (tag ^ "_m") in
          materialize vm;
          let ctx_m = LL.empty_optimize_ctx () in
          let o_am = optimize_in ctx_m ~name:(tag ^ "_ma") llc_am in
          let o_bm = optimize_in ctx_m ~name:(tag ^ "_mb") llc_bm in
          let after_am =
            run ~name:(tag ^ "_ma") o_am ~seed:[ (ellm, ell_vals); (gxm, gx_vals); (zm, z_vals) ]
          in
          let got_m =
            execute ~ctx:after_am ~name:(tag ^ "_mb") o_bm
              ~seed:[ (outm, blank dim) ]
              ~read:[ outm ]
            |> List.hd_exn
          in
          (got, got_m)
        in
        if is_f64 then (
          let got, got_m = if supports_f64 then run_both () else ([||], [||]) in
          in_leg ~leg:f64_leg (label ^ ": deferred agrees with materialized") (fun claim ->
              p_all2 claim got got_m ~f:Float.equal);
          in_leg ~leg:f64_leg (label ^ ": executed values equal ell") (fun claim ->
              p_all2 claim got ell_vals ~f:Float.equal))
        else
          let got, got_m = run_both () in
          p_all2 (label ^ ": deferred agrees with materialized") got got_m ~f:Float.equal;
          p_all2 (label ^ ": executed values equal ell") got ell_vals ~f:Float.equal))

let case_simplify_llc_direct () =
  let simp llc =
    let s1 = LL.simplify_llc [] llc in
    let s2 = LL.simplify_llc [] s1 in
    (s1, LL.equal s1 s2)
  in
  let i32_x = fresh_node ~prec:Ops.int32 "wet_simp_i32_x"
  and i32_y = fresh_node ~prec:Ops.int32 "wet_simp_i32_y"
  and i32_z = fresh_node ~prec:Ops.int32 "wet_simp_i32_z"
  and i32_out = fresh_node ~prec:Ops.int32 "wet_simp_i32_out" in
  let h_y = fresh_node ~prec:Ops.half "wet_simp_h_y"
  and h_z = fresh_node ~prec:Ops.half "wet_simp_h_z"
  and h_out = fresh_node ~prec:Ops.half "wet_simp_h_out" in
  let f_x = fresh_node ~prec:Ops.single "wet_simp_f_x"
  and f_y = fresh_node ~prec:Ops.single "wet_simp_f_y"
  and f_z = fresh_node ~prec:Ops.single "wet_simp_f_z"
  and f_out = fresh_node ~prec:Ops.single "wet_simp_f_out" in
  let check_stmt label llc pred =
    let s1, stable = simp llc in
    p (label ^ ": expected shape") (pred s1);
    p (label ^ ": simplify_llc is idempotent") stable
  in
  let s = sym () in
  let at = [| iter s |] in
  let sin_i32 = LL.apply_op (Ops.Unop Ops.Sin) [| get i32_z at |] in
  let cos_i32 = LL.apply_op (Ops.Unop Ops.Cos) [| get i32_y at |] in
  let eq_idx = binop_own Ops.Cmpeq (embed s) (embed s) in
  check_stmt "simplify_llc int32 where(1, y, sin z)"
    (loop_n s dim (set i32_out at (where_own (ic 1) (get i32_y at) sin_i32)))
    (fun llc -> count_scalar ~f:is_where llc = 1 && count_scalar ~f:is_sin llc = 1);
  check_stmt "simplify_llc int32 where(0, sin z, y)"
    (loop_n s dim (set i32_out at (where_own (ic 0) sin_i32 (get i32_y at))))
    (fun llc -> count_scalar ~f:is_where llc = 1 && count_scalar ~f:is_sin llc = 1);
  check_stmt "simplify_llc int32 where(i == i, y, sin z)"
    (loop_n s dim (set i32_out at (where_own eq_idx (get i32_y at) sin_i32)))
    (fun llc -> count_scalar ~f:is_where llc = 1 && count_scalar ~f:is_sin llc = 1);
  check_stmt "simplify_llc int32 safe control where(1, cos y, sin z)"
    (loop_n s dim (set i32_out at (where_own (ic 1) cos_i32 sin_i32)))
    (fun llc ->
      count_scalar ~f:is_where llc = 0
      && count_scalar ~f:is_sin llc = 0
      && count_scalar ~f:is_cos llc = 1);
  check_stmt "simplify_llc int32 safe control where(1, y, z)"
    (loop_n s dim (set i32_out at (where_own (ic 1) (get i32_y at) (get i32_z at))))
    (fun llc -> count_scalar ~f:is_where llc = 0 && count_scalar ~f:(read_of i32_z) llc = 0);
  check_stmt "simplify_llc half where(1, y, draw)"
    (loop_n s dim (set h_out at (where_own (ic 1) (get h_y at) rng_draw)))
    (fun llc -> count_scalar ~f:is_where llc = 1 && has_rng_conversion llc);
  check_stmt "simplify_llc half where(0, draw, y)"
    (loop_n s dim (set h_out at (where_own (ic 0) rng_draw (get h_y at))))
    (fun llc -> count_scalar ~f:is_where llc = 1 && has_rng_conversion llc);
  check_stmt "simplify_llc half where(i == i, y, draw)"
    (loop_n s dim (set h_out at (where_own eq_idx (get h_y at) rng_draw)))
    (fun llc -> count_scalar ~f:is_where llc = 1 && has_rng_conversion llc);
  check_stmt "simplify_llc half where(1 + Relu_gate(-1, draw), y, z)"
    (loop_n s dim
       (set h_out at
          (where_own
             (add_own (c 1.) (binop_own Ops.Relu_gate (c (-1.)) rng_draw))
             (get h_y at) (get h_z at))))
    (fun llc -> count_scalar ~f:is_where llc = 1 && has_rng_conversion llc);
  check_stmt "simplify_llc single safe control where(1, y, sin z)"
    (loop_n s dim
       (set f_out at
          (where_own (ic 1) (get f_y at) (LL.apply_op (Ops.Unop Ops.Sin) [| get f_z at |]))))
    (fun llc -> count_scalar ~f:is_where llc = 0 && count_scalar ~f:is_sin llc = 0);
  check_stmt "simplify_llc single div over where(1, x < y, x)"
    (loop_n s dim
       (set f_out at
          (binop_own Ops.Div
             (where_own (ic 1) (binop_own Ops.Cmplt (get f_x at) (get f_y at)) (get f_x at))
             (binop_own Ops.Cmplt (get f_x at) (get f_z at)))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc single div over where(1, x < y, x < z)"
    (loop_n s dim
       (set f_out at
          (binop_own Ops.Div
             (where_own (ic 1)
                (binop_own Ops.Cmplt (get f_x at) (get f_y at))
                (binop_own Ops.Cmplt (get f_x at) (get f_z at)))
             (binop_own Ops.Cmplt (get f_x at) (get f_z at)))))
    (fun llc -> count_scalar ~f:is_where llc = 0);
  (* Ensure [i32_x] is used cleanly in a safe control for completeness. *)
  check_stmt "simplify_llc int32 safe control where(0, x, y)"
    (loop_n s dim (set i32_out at (where_own (ic 0) (get i32_x at) (get i32_y at))))
    (fun llc -> count_scalar ~f:is_where llc = 0 && count_scalar ~f:(read_of i32_x) llc = 0)

let () =
  case_int32_where ();
  case_half_where ();
  case_float_div_int_typed ();
  case_one_pass_nested_gates ();
  case_simplify_llc_direct ()
