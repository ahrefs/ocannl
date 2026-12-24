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

   3. C-type promotion beyond integer [float_valued]: [fold_llc] must not collapse a [Where] when
   the kept arm has a narrower C type ([c_int_typed] or [not renders_no_wider], e.g. [uint32]
   [-Where (1, x < y, x) / denom], [single] [Neg (Where (1, x < y, x))], [single] [Div], or [double]
   [Where (1, Tanh_approx x, y) + (x < y)]) than the ternary, and [walk_scalar_operands] must not
   replace a dead arm with [elided_operand] when neither arm is [typed_at_slot] (both [c_int_typed]
   or narrower). Child simplification in [fold_llc]'s [Where] arm must also preserve each child's
   typing and RNG obligations ([sin z * 0], [1 < 2], [mul_own rng_draw (c 0.)], [Or (1, rng_draw)]),
   and every fold route must keep the replaced [Where]'s annotation for heterogeneous consumers.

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

let signed_zero_leg =
  Verdict.leg
    ~when_:(not (String.equal backend_name "hip" && Ir.Cuda_like_config.hip_fast_math ()))
    ~on:backend_name ()

let gpu_unsigned_gate_leg =
  Verdict.leg
    ~when_:(String.equal backend_name "cuda" || String.equal backend_name "hip")
    ~on:backend_name ()

let cpu_signed_gate_leg =
  Verdict.leg
    ~when_:(not (String.equal backend_name "cuda" || String.equal backend_name "hip"))
    ~on:backend_name ()

let cc_leg = Verdict.leg ~when_:(String.equal backend_name "cc") ~on:backend_name ()
let dim = 4
let next_first_id = ref 29280

let fresh_node ?(dims = [| dim |]) ~prec label =
  next_first_id := !next_first_id + 1;
  node_factory ~prec ~first_id:!next_first_id ~dims () label

let inputs (o : LL.optimized) =
  let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o) in
  ins

let template_count (ctx : LL.optimize_ctx) self ~f =
  Option.map (Map.find ctx.LL.computations self) ~f:(fun comps ->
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
    ?(c_int_worked = false) ?(signed_zero_worked = false) ?(f64_worked = false) ?expected_gpu_gate
    () =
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
  let is_f64 = Ops.equal_prec prec Ops.double in
  if is_f64 then (
    let got_opt, got_raw =
      if supports_f64 then
        ( execute ~name:(name ^ "_opt") o_opt
            ~seed:[ (x, sx); (y, sy); (z, sz); (out_opt, blank dim) ]
            ~read:[ out_opt ]
          |> List.hd_exn,
          execute ~name:(name ^ "_raw") o_raw
            ~seed:[ (x, sx); (y, sy); (z, sz); (out_raw, blank dim) ]
            ~read:[ out_raw ]
          |> List.hd_exn )
      else ([||], [||])
    in
    in_leg ~leg:f64_leg (label ^ ": optimized matches unelided") (fun claim ->
        p_all2 claim got_opt got_raw ~f:Float.equal);
    match expected_gpu_gate with
    | Some expected_gpu ->
        in_leg ~leg:gpu_unsigned_gate_leg (label ^ ": GPU matches worked values") (fun claim ->
            p_all2 claim got_opt expected_gpu ~f:Float.equal);
        in_leg ~leg:cc_leg (label ^ ": cc matches worked values") (fun claim ->
            p_all2 claim got_opt expected ~f:Float.equal)
    | None ->
        in_leg ~leg:f64_leg (label ^ ": optimized matches worked values") (fun claim ->
            p_all2 claim got_opt expected ~f:Float.equal))
  else
    let prefill =
      if Ops.equal_prec prec Ops.uint32 || Ops.equal_prec prec Ops.uint64 then
        Array.create ~len:dim 777.
      else blank dim
    in
    let got_opt =
      execute ~name:(name ^ "_opt") o_opt
        ~seed:[ (x, sx); (y, sy); (z, sz); (out_opt, prefill) ]
        ~read:[ out_opt ]
      |> List.hd_exn
    in
    let got_raw =
      execute ~name:(name ^ "_raw") o_raw
        ~seed:[ (x, sx); (y, sy); (z, sz); (out_raw, prefill) ]
        ~read:[ out_raw ]
      |> List.hd_exn
    in
    p_all2 (label ^ ": optimized matches unelided") got_opt got_raw ~f:Float.equal;
    match expected_gpu_gate with
    | Some expected_gpu ->
        in_leg ~leg:gpu_unsigned_gate_leg (label ^ ": GPU unsigned gate matches worked values")
          (fun claim -> p_all2 claim got_opt expected_gpu ~f:Float.equal);
        in_leg ~leg:cpu_signed_gate_leg (label ^ ": CPU/Metal signed gate matches worked values")
          (fun claim -> p_all2 claim got_opt expected ~f:Float.equal)
    | None ->
        if c_int_worked then
          in_leg ~leg:c_int_truth_leg (label ^ ": optimized matches worked values") (fun claim ->
              p_all2 claim got_opt expected ~f:Float.equal)
        else if signed_zero_worked then
          in_leg ~leg:signed_zero_leg (label ^ ": optimized matches worked values") (fun claim ->
              p_all2 claim got_opt expected ~f:Float.equal)
        else if f64_worked then
          in_leg ~leg:f64_leg (label ^ ": optimized matches worked values") (fun claim ->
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
  (* Dead arm [sin z * 0]: [fp_algebra_step] would fold [sin z * 0] to integer [0] and erase
     [float_valued] before [preserves_where_fold] runs unless [preserve_where_arm] retains it. *)
  check_differential ~label:"int32 where 1 (dead sin z * 0 else-arm)" ~name:"wet_i32_sin0_true"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected
    ~check_opt:(fun o ->
      p "int32 where 1 (dead sin z * 0 else-arm): fold_llc keeps the Where" (count_where o > 0))
    ~make_rhs:(fun _ x y z ->
      let sin_z_zero = mul_own (LL.apply_op (Ops.Unop Ops.Sin) [| z |]) (c 0.) in
      wrap x (where_own (ic 1) y sin_z_zero))
    ();
  check_differential ~label:"int32 where 0 (dead sin z * 0 then-arm)" ~name:"wet_i32_sin0_false"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected
    ~check_opt:(fun o ->
      p "int32 where 0 (dead sin z * 0 then-arm): fold_llc keeps the Where" (count_where o > 0))
    ~make_rhs:(fun _ x y z ->
      let sin_z_zero = mul_own (LL.apply_op (Ops.Unop Ops.Sin) [| z |]) (c 0.) in
      wrap x (where_own (ic 0) sin_z_zero y))
    ();
  check_differential ~label:"int32 where (i == i) (dead sin z * 0 else-arm)" ~name:"wet_i32_sin0_eq"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected
    ~check_opt:(fun o ->
      p "int32 where (i == i) (dead sin z * 0 else-arm): fold_llc keeps the Where"
        (count_where o > 0))
    ~make_rhs:(fun s x y z ->
      let sin_z_zero = mul_own (LL.apply_op (Ops.Unop Ops.Sin) [| z |]) (c 0.) in
      let cond = binop_own Ops.Cmpeq (embed s) (embed s) in
      wrap x (where_own cond y sin_z_zero))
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
  let o_a, o_a_next = optimize_chain ctx ~name:"wet_i32_def_a" llc_a in
  p "int32 deferred where: routine A defers v" (known_virtual o_a v);
  p "int32 deferred where: stored template keeps sin z"
    (Option.value (template_count o_a.LL.optimize_ctx v ~f:is_sin) ~default:0 > 0);
  let o_b = optimize_in o_a_next ~name:"wet_i32_def_b" llc_b in
  let got =
    execute ~name:"wet_i32_def_b" o_b
      ~seed:[ (x, sx); (y, sy); (z, sz); (out, blank dim) ]
      ~read:[ out ]
    |> List.hd_exn
  in
  let xm, ym, zm, vm, outm, llc_am, llc_bm = build_deferred "wet_i32_defm" in
  materialize vm;
  let ctx_m = LL.empty_optimize_ctx () in
  let o_am, o_am_next = optimize_chain ctx_m ~name:"wet_i32_defm_a" llc_am in
  let o_bm = optimize_in o_am_next ~name:"wet_i32_defm_b" llc_bm in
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
  let o_ca, o_ca_next = optimize_chain ctx_c ~name:"wet_i32_ctrl_a" llc_ca in
  p "int32 float-kept control: routine A defers v" (known_virtual o_ca vc);
  p "int32 float-kept control: dead sin z is elided from template"
    (Option.equal Int.equal (template_count o_ca.LL.optimize_ctx vc ~f:(read_of zc)) (Some 0)
    && Option.equal Int.equal (template_count o_ca.LL.optimize_ctx vc ~f:is_sin) (Some 0));
  let o_cb = optimize_in o_ca_next ~name:"wet_i32_ctrl_b" llc_cb in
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
        ();
      (* Dead arm [mul_own rng_draw (c 0.)] has natural annotation [uint4x32], so [fp_algebra_step]
         would fold it to [0] and drop the RNG pin unless [preserve_where_arm] keeps it. *)
      check_differential ~label:"half where 1 (dead draw * 0 else-arm)" ~name:"wet_h_draw0_true"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where 1 (dead draw * 0 else-arm)")
        ~make_rhs:(fun _ x y _ -> expr x y (where_own (ic 1) y (mul_own rng_draw (c 0.))))
        ();
      check_differential ~label:"half where 0 (dead draw * 0 then-arm)" ~name:"wet_h_draw0_false"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where 0 (dead draw * 0 then-arm)")
        ~make_rhs:(fun _ x y _ -> expr x y (where_own (ic 0) (mul_own rng_draw (c 0.)) y))
        ();
      check_differential ~label:"half where (i == i) (dead draw * 0 else-arm)"
        ~name:"wet_h_draw0_eq" ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where (i == i) (dead draw * 0 else-arm)")
        ~make_rhs:(fun s x y _ ->
          let cond = binop_own Ops.Cmpeq (embed s) (embed s) in
          expr x y (where_own cond y (mul_own rng_draw (c 0.))))
        ();
      (* Condition [Or (1, draw)]: [try_interval_fold] would fold the condition to [1] and drop the
         RNG pin unless [fold_llc]'s [Where] condition simplification retains it. *)
      check_differential ~label:"half where (1 || draw) (condition RNG across interval fold)"
        ~name:"wet_h_or_rng" ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_rng "half where (1 || draw) (condition RNG across interval fold)")
        ~make_rhs:(fun _ x y z ->
          let cond = binop_own Ops.Or (ic 1) rng_draw in
          expr x y (where_own cond y z))
        ());
  (* Accumulating half reduction under [Fp16_wide]: discriminates numerically on GPU backends (CUDA,
     HIP) where [compute_prec half = half] natively, as well as on cc. Each delta has both an exact
     half-representable increment [(k + 1 + i) * 2^-6] (so dropped updates fail both claims) and a
     sub-ulp residue [(k + 1 + i) * 2^-12 < 2^-7] (dropped at every narrow half step, accumulated
     under f32 widening). *)
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.narrow_compute_f32 = true; fp16_arithmetic = Ir.Numerics.Fp16_wide })
    (fun () ->
      let kdim = 16 in
      let base_vals = Array.init dim ~f:(fun i -> 16. +. (4. *. Float.of_int i)) in
      let delta_vals =
        Array.init (dim * kdim) ~f:(fun flat ->
            let i = flat / kdim and k = flat % kdim in
            Float.of_int (k + 1 + i) *. (0x1p-6 +. 0x1p-12))
      in
      let expected_narrow =
        Array.init dim ~f:(fun i ->
            let inc =
              List.init kdim ~f:(fun k -> Float.of_int (k + 1 + i) *. 0x1p-6)
              |> List.fold ~init:0. ~f:( +. )
            in
            base_vals.(i) +. inc)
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
      p_all2 "half accum where RNG: matches narrow half sum (not base or f32)" got_opt
        expected_narrow ~f:Float.equal)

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
    ();
  (* Dead constant comparison [1 < 2] is [c_int_typed]: [preserve_where_arm] must keep it from
     folding to float [Constant 1.] so [Where (1, x < y, 1 < 2)] folds to [x < y] (integer division
     [0] on cc/CUDA/HIP, matching raw). *)
  check_differential ~label:"single div over where(1, x < y, 1 < 2)" ~name:"wet_f32_div_const_cmp"
    ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~check_opt:(fun o ->
      p "single div over where(1, x < y, 1 < 2): fold_llc folds the Where" (count_where o = 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let c_true = binop_own Ops.Cmplt (c 1.) (c 2.) in
      let denom = add_own t2 t3 in
      add_own x (binop_own Ops.Div (where_own (ic 1) t1 c_true) denom))
    ();
  (* Observable C conversions beyond float [Div]: (a) [uint32] unsigned wrap on [-Where (1, x < y,
     x) / denom] (and dual both-truth case); (b) [single] signed zero on [Neg (Where (1, x < y, x))]
     with [x > y], observed via [Recip]; (c) [double] [Tanh_approx] float-to-double promotion on
     [Where (1, Tanh_approx x, y) + (x < y)]. *)
  let expected_u32_wrap = Array.map sx ~f:(fun x -> x +. 2147483647.) in
  check_differential ~label:"uint32 neg where(1, x < y, x) / denom" ~name:"wet_u32_neg_wrap"
    ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:expected_u32_wrap
    ~check_opt:(fun o ->
      p "uint32 neg where(1, x < y, x) / denom: fold_llc keeps the Where" (count_where o > 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      let neg_sel = LL.apply_op (Ops.Unop Ops.Neg) [| where_own (ic 1) t1 x |] in
      add_own x (binop_own Ops.Div neg_sel denom))
    ();
  check_differential ~label:"uint32 neg where(1, x < y, x < z) / denom" ~name:"wet_u32_neg_both_int"
    ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~check_opt:(fun o ->
      p "uint32 neg where(1, x < y, x < z) / denom: fold_llc folds the Where" (count_where o = 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      let neg_sel = LL.apply_op (Ops.Unop Ops.Neg) [| where_own (ic 1) t1 t2 |] in
      add_own x (binop_own Ops.Div neg_sel denom))
    ();
  (* Cross-backend unsigned gates: CUDA and HIP emit [0u] / [0ULL] for unsigned [Relu_gate] and
     [Satur01_gate], promoting [Where (1, x < y, gate)] (and arithmetic around [gate]) to unsigned
     on GPU while cc and Metal keep it signed [int]. [c_int_typed ~strict:true] excludes those gates
     so [fold_llc] retains the [Where] and matches the raw backend type everywhere. *)
  check_differential ~label:"uint32 neg where(1, x < y, Relu_gate(x, x < z)) / denom"
    ~name:"wet_u32_relu_gate" ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:sx
    ~expected_gpu_gate:expected_u32_wrap
    ~check_opt:(fun o ->
      p "uint32 neg where(1, x < y, Relu_gate(x, x < z)) / denom: fold_llc keeps the Where"
        (count_where o > 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      let gate = binop_own Ops.Relu_gate x t2 in
      let neg_sel = LL.apply_op (Ops.Unop Ops.Neg) [| where_own (ic 1) t1 gate |] in
      add_own x (binop_own Ops.Div neg_sel denom))
    ();
  check_differential ~label:"uint32 neg where(1, x < y, (x < z) + Satur01_gate(x, x < z)) / denom"
    ~name:"wet_u32_sat01_gate_add" ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:sx
    ~expected_gpu_gate:expected_u32_wrap
    ~check_opt:(fun o ->
      p
        "uint32 neg where(1, x < y, (x < z) + Satur01_gate(x, x < z)) / denom: fold_llc keeps the \
         Where"
        (count_where o > 0))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      let gate_sum = add_own t2 (binop_own Ops.Satur01_gate x t2) in
      let neg_sel = LL.apply_op (Ops.Unop Ops.Neg) [| where_own (ic 1) t1 gate_sum |] in
      add_own x (binop_own Ops.Div neg_sel denom))
    ();
  let expected_u64_wrap = Array.map sx ~f:(fun x -> x +. 100.) in
  check_differential ~label:"uint64 neg where(1, x < y, Relu_gate(x, x < z)) / denom"
    ~name:"wet_u64_relu_gate" ~prec:Ops.uint64 ~seed_vals:(sx, sy, sz) ~expected:sx
    ~expected_gpu_gate:expected_u64_wrap
    ~check_opt:(fun o ->
      p "uint64 neg where(1, x < y, Relu_gate(x, x < z)) / denom: fold_llc keeps the inner Where"
        (count_where o = 2))
    ~make_rhs:(fun _ x y z ->
      let t1 = binop_own Ops.Cmplt x y in
      let t2 = binop_own Ops.Cmplt x z in
      let t3 = binop_own Ops.Cmplt y z in
      let denom = add_own t2 t3 in
      let gate = binop_own Ops.Relu_gate x t2 in
      let neg_sel = LL.apply_op (Ops.Unop Ops.Neg) [| where_own (ic 1) t1 gate |] in
      let quot = binop_own Ops.Div neg_sel denom in
      let wrapped = binop_own Ops.Cmplt (c 1000.) quot in
      LL.Ternop (Ops.Where, (wrapped, Ops.uint64), (add_own x (c 100.), Ops.uint64), (x, Ops.uint64)))
    ();
  let sx_gt = Array.init dim ~f:(fun i -> 10. +. Float.of_int i) in
  let sy_lt = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let expected_neg_x = Array.map sx_gt ~f:Float.neg in
  check_differential ~label:"single signed zero Neg (Where (1, x < y, x))" ~name:"wet_f32_neg_zero"
    ~prec:Ops.single ~seed_vals:(sx_gt, sy_lt, sz) ~expected:expected_neg_x ~signed_zero_worked:true
    ~check_opt:(fun o ->
      p "single signed zero Neg (Where (1, x < y, x)): fold_llc keeps the inner Where"
        (count_where o = 2))
    ~make_rhs:(fun _ x y _ ->
      let t1 = binop_own Ops.Cmplt x y in
      let neg_zero = LL.apply_op (Ops.Unop Ops.Neg) [| where_own (ic 1) t1 x |] in
      let recip = LL.apply_op (Ops.Unop Ops.Recip) [| neg_zero |] in
      let is_neg = binop_own Ops.Cmplt recip (c 0.) in
      where_own is_neg (LL.apply_op (Ops.Unop Ops.Neg) [| x |]) x)
    ();
  let sx_tiny = Array.init dim ~f:(fun i -> Float.ldexp 1. (-30 + i)) in
  let sy_gt = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let sz_two = Array.init dim ~f:(fun i -> 2. +. Float.of_int i) in
  let expected_f64_tanh = Array.map sx_tiny ~f:(fun x -> 1. +. x) in
  check_differential ~label:"double where(1, Tanh_approx x, y) + (x < y)" ~name:"wet_f64_tanh"
    ~prec:Ops.double ~seed_vals:(sx_tiny, sy_gt, sz_two) ~expected:expected_f64_tanh
    ~check_opt:(fun o ->
      p "double where(1, Tanh_approx x, y) + (x < y): fold_llc keeps the Where" (count_where o > 0))
    ~make_rhs:(fun _ x y _ ->
      let tanh_x = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| x |] in
      add_own (where_own (ic 1) tanh_x y) (binop_own Ops.Cmplt x y))
    ();
  (* Nonfinite C99 literals ([INFINITY], [-INFINITY], [NAN]) have type [float] even at [double].
     Because [Tanh_approx x] cannot independently establish [double], [walk_scalar_operands] must
     not replace [INFINITY] with double [0.0], preserving [float] rounding on cc ([1 + 2i]) while
     CUDA/HIP compute [tanh] in [double] ([1 + 2i + x]). *)
  let expected_f64_inf_cc = Array.init dim ~f:(fun i -> 1. +. Float.of_int (2 * i)) in
  let expected_f64_inf_gpu = Array.mapi sx_tiny ~f:(fun i x -> 1. +. Float.of_int (2 * i) +. x) in
  check_differential ~label:"double where(1, Tanh_approx x, INFINITY) + (x < y)"
    ~name:"wet_f64_tanh_inf" ~prec:Ops.double ~seed_vals:(sx_tiny, sy_gt, sz_two)
    ~expected:expected_f64_inf_cc ~expected_gpu_gate:expected_f64_inf_gpu
    ~check_opt:(fun o ->
      p "double where(1, Tanh_approx x, INFINITY) + (x < y): fold_llc keeps the Where"
        (count_where o > 0))
    ~make_rhs:(fun s x y _ ->
      let tanh_x = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| x |] in
      let sum = add_own (where_own (ic 1) tanh_x (c Float.infinity)) (binop_own Ops.Cmplt x y) in
      add_own (mul_own (embed s) (c 2.)) sum)
    ();
  (* Nested nonfinite [Where (1, INFINITY, y)] is [double]-typed because [y] is [double]; folding it
     to [float]-typed [INFINITY] would demote an enclosing [Where (0, ..., Tanh_approx x)] to
     [float] on cc. *)
  check_differential ~label:"double where(0, where(1, INFINITY, y), Tanh_approx x) + (x < y)"
    ~name:"wet_f64_nested_inf" ~prec:Ops.double ~seed_vals:(sx_tiny, sy_gt, sz_two)
    ~expected:expected_f64_inf_gpu
    ~check_opt:(fun o ->
      p
        "double where(0, where(1, INFINITY, y), Tanh_approx x) + (x < y): fold_llc keeps both \
         Wheres"
        (count_where o = 2))
    ~make_rhs:(fun s x y _ ->
      let tanh_x = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| x |] in
      let inner = where_own (ic 1) (c Float.infinity) y in
      let sum = add_own (where_own (ic 0) inner tanh_x) (binop_own Ops.Cmplt x y) in
      add_own (mul_own (embed s) (c 2.)) sum)
    ();
  (* Integer-slot real arithmetic: [C_syntax.integer_op] routes [Real_valued] ops to [int_math_prec
     = double] on f64 backends, where cc still renders [Tanh_approx] as [tanhf] ([float]). [Where
     (1, Tanh_approx (x - i), Sin y)] promotes [tanhf(9)] to [double], so [tanhf(9) + tanhf(10 + i)]
     stays [< 2] (truncating to [1]) instead of rounding to [2.0f]. *)
  let sx_i32_tanh = Array.init dim ~f:(fun i -> Float.of_int (9 + i)) in
  let sy_i32_tanh = Array.init dim ~f:(fun i -> Float.of_int (1 + i)) in
  let sz_i32_tanh = Array.init dim ~f:(fun i -> Float.of_int (10 + i)) in
  let expected_i32_tanh = Array.init dim ~f:(fun i -> Float.of_int ((10 * i) + 1)) in
  check_differential ~label:"int32 where(1, Tanh_approx (x - i), Sin y) + Tanh_approx z"
    ~name:"wet_i32_tanh" ~prec:Ops.int32
    ~seed_vals:(sx_i32_tanh, sy_i32_tanh, sz_i32_tanh)
    ~expected:expected_i32_tanh ~f64_worked:true
    ~check_opt:(fun o ->
      p "int32 where(1, Tanh_approx (x - i), Sin y) + Tanh_approx z: fold_llc keeps the Where"
        (count_where o > 0))
    ~make_rhs:(fun s x y z ->
      let tanh_9 = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| binop_own Ops.Sub x (embed s) |] in
      let sin_y = LL.apply_op (Ops.Unop Ops.Sin) [| y |] in
      let tanh_z = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| z |] in
      let base_off = mul_own (embed s) (c 10.) in
      add_own base_off (add_own (where_own (ic 1) tanh_9 sin_y) tanh_z))
    ()

let case_nested_where_cond_prec () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 1)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int ((4 * i) + 2)) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 9)) in
  let sa = Array.init dim ~f:(fun i -> Float.of_int ((i + 1) * 10)) in
  let sb = Array.init dim ~f:(fun i -> Float.of_int ((i + 1) * 100)) in
  let run_route ~label ~name ~make_inner =
    let x = fresh_node ~prec:Ops.int32 (name ^ "_x")
    and y = fresh_node ~prec:Ops.int32 (name ^ "_y")
    and z = fresh_node ~prec:Ops.int32 (name ^ "_z")
    and a = fresh_node ~prec:Ops.int32 (name ^ "_a")
    and b = fresh_node ~prec:Ops.int32 (name ^ "_b")
    and out_opt = fresh_node ~prec:Ops.int32 (name ^ "_out_opt")
    and out_raw = fresh_node ~prec:Ops.int32 (name ^ "_out_raw") in
    List.iter [ x; y; z; a; b; out_opt; out_raw ] ~f:materialize;
    let build out =
      let s = sym () in
      let at = [| iter s |] in
      let inner = make_inner s (binop_own Ops.Div (get x at) (get y at)) (get z at) in
      loop_n s dim (set out at (where_own inner (get a at) (get b at)))
    in
    let o_opt = optimize ~name:(name ^ "_opt") (build out_opt) in
    p (label ^ ": inner Where folds while outer Where remains") (count_where o_opt = 1);
    let o_raw =
      optimize_scoped ~name:(name ^ "_raw")
        ~raw:(raw_carrier ~out:out_raw [ x; y; z; a; b ])
        (build out_raw)
    in
    let got_opt =
      execute ~name:(name ^ "_opt") o_opt
        ~seed:[ (x, sx); (y, sy); (z, sz); (a, sa); (b, sb); (out_opt, blank dim) ]
        ~read:[ out_opt ]
      |> List.hd_exn
    in
    let got_raw =
      execute ~name:(name ^ "_raw") o_raw
        ~seed:[ (x, sx); (y, sy); (z, sz); (a, sa); (b, sb); (out_raw, blank dim) ]
        ~read:[ out_raw ]
      |> List.hd_exn
    in
    p_all2 (label ^ ": optimized matches unelided") got_opt got_raw ~f:Float.equal;
    p_all2 (label ^ ": folded condition stays single (selects a)") got_opt sa ~f:Float.equal
  in
  run_route ~label:"nested where condition (interval true)" ~name:"wet_cond_true"
    ~make_inner:(fun _ div_xy z -> where_own (ic 1) div_xy z);
  run_route ~label:"nested where condition (interval false)" ~name:"wet_cond_false"
    ~make_inner:(fun _ div_xy z -> where_own (ic 0) z div_xy);
  run_route ~label:"nested where condition (i == i shortcut)" ~name:"wet_cond_eq"
    ~make_inner:(fun s div_xy z ->
      let eq_f32 = LL.Binop (Ops.Cmpeq, (embed s, Ops.single), (embed s, Ops.single)) in
      where_own eq_f32 div_xy z)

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
      let o_a, o_a_next =
        optimize_chain ctx ~name:(tag ^ "_a")
          (loop_n s1 dim
             (set v [| iter s1 |] (LL.Get_merge_buffer (msrc, Idx.Index_vec.singleton (iter s1)))))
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
        try Ok (optimize_in o_a_next ~name:(tag ^ "_b") llc_b)
        with Utils.User_error msg -> Error msg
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
      let o_a, o_a_next = optimize_chain ctx ~name:(tag ^ "_a") llc_a in
      let label = Printf.sprintf "deferred depth-2 gate (%s)" prec_label in
      p (label ^ ": routine A defers v") (known_virtual o_a v);
      p
        (label ^ ": stored template elides gx and z")
        (Option.equal Int.equal (template_count o_a.LL.optimize_ctx v ~f:(read_of gx)) (Some 0)
        && Option.equal Int.equal (template_count o_a.LL.optimize_ctx v ~f:(read_of z)) (Some 0));
      let o_b = optimize_in o_a_next ~name:(tag ^ "_b") llc_b in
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
          let o_am, o_am_next = optimize_chain ctx_m ~name:(tag ^ "_ma") llc_am in
          let o_bm = optimize_in o_am_next ~name:(tag ^ "_mb") llc_bm in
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
  let u32_x = fresh_node ~prec:Ops.uint32 "wet_simp_u32_x"
  and u32_y = fresh_node ~prec:Ops.uint32 "wet_simp_u32_y"
  and u32_z = fresh_node ~prec:Ops.uint32 "wet_simp_u32_z"
  and u32_out = fresh_node ~prec:Ops.uint32 "wet_simp_u32_out" in
  let u64_x = fresh_node ~prec:Ops.uint64 "wet_simp_u64_x"
  and u64_y = fresh_node ~prec:Ops.uint64 "wet_simp_u64_y"
  and u64_z = fresh_node ~prec:Ops.uint64 "wet_simp_u64_z"
  and u64_out = fresh_node ~prec:Ops.uint64 "wet_simp_u64_out" in
  let d_x = fresh_node ~prec:Ops.double "wet_simp_d_x"
  and d_y = fresh_node ~prec:Ops.double "wet_simp_d_y"
  and d_out = fresh_node ~prec:Ops.double "wet_simp_d_out" in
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
    (fun llc -> count_scalar ~f:is_where llc = 0 && count_scalar ~f:(read_of i32_x) llc = 0);
  check_stmt "simplify_llc int32 where(1, y, sin z * 0)"
    (loop_n s dim (set i32_out at (where_own (ic 1) (get i32_y at) (mul_own sin_i32 (c 0.)))))
    (fun llc -> count_scalar ~f:is_where llc = 1 && count_scalar ~f:is_sin llc = 1);
  check_stmt "simplify_llc half where(1, y, draw * 0)"
    (loop_n s dim (set h_out at (where_own (ic 1) (get h_y at) (mul_own rng_draw (c 0.)))))
    (fun llc -> count_scalar ~f:is_where llc = 1 && has_rng_conversion llc);
  check_stmt "simplify_llc half where(1 || draw, y, z)"
    (loop_n s dim
       (set h_out at (where_own (binop_own Ops.Or (ic 1) rng_draw) (get h_y at) (get h_z at))))
    (fun llc -> count_scalar ~f:is_where llc = 1 && has_rng_conversion llc);
  check_stmt "simplify_llc single div over where(1, x < y, 1 < 2)"
    (loop_n s dim
       (set f_out at
          (binop_own Ops.Div
             (where_own (ic 1)
                (binop_own Ops.Cmplt (get f_x at) (get f_y at))
                (binop_own Ops.Cmplt (c 1.) (c 2.)))
             (binop_own Ops.Cmplt (get f_x at) (get f_z at)))))
    (fun llc -> count_scalar ~f:is_where llc = 0);
  check_stmt "simplify_llc uint32 where(1, x < y, x)"
    (loop_n s dim
       (set u32_out at
          (where_own (ic 1) (binop_own Ops.Cmplt (get u32_x at) (get u32_y at)) (get u32_x at))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc double where(1, Tanh_approx x, y)"
    (loop_n s dim
       (set d_out at
          (where_own (ic 1) (LL.apply_op (Ops.Unop Ops.Tanh_approx) [| get d_x at |]) (get d_y at))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc double where(1, INFINITY, y)"
    (loop_n s dim (set d_out at (where_own (ic 1) (c Float.infinity) (get d_y at))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc int32 where(1, Tanh_approx x, Sin y)"
    (loop_n s dim
       (set i32_out at
          (where_own (ic 1)
             (LL.apply_op (Ops.Unop Ops.Tanh_approx) [| get i32_x at |])
             (LL.apply_op (Ops.Unop Ops.Sin) [| get i32_y at |]))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc uint32 where(1, x < y, Relu_gate(x, x < z))"
    (loop_n s dim
       (set u32_out at
          (where_own (ic 1)
             (binop_own Ops.Cmplt (get u32_x at) (get u32_y at))
             (binop_own Ops.Relu_gate (get u32_x at)
                (binop_own Ops.Cmplt (get u32_x at) (get u32_z at))))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc uint32 where(1, x < y, (x < z) + Satur01_gate(x, x < z))"
    (loop_n s dim
       (set u32_out at
          (where_own (ic 1)
             (binop_own Ops.Cmplt (get u32_x at) (get u32_y at))
             (add_own
                (binop_own Ops.Cmplt (get u32_x at) (get u32_z at))
                (binop_own Ops.Satur01_gate (get u32_x at)
                   (binop_own Ops.Cmplt (get u32_x at) (get u32_z at)))))))
    (fun llc -> count_scalar ~f:is_where llc = 1);
  check_stmt "simplify_llc uint64 where(1, x < y, Relu_gate(x, x < z))"
    (loop_n s dim
       (set u64_out at
          (where_own (ic 1)
             (binop_own Ops.Cmplt (get u64_x at) (get u64_y at))
             (binop_own Ops.Relu_gate (get u64_x at)
                (binop_own Ops.Cmplt (get u64_x at) (get u64_z at))))))
    (fun llc -> count_scalar ~f:is_where llc = 1)

let () =
  case_int32_where ();
  case_half_where ();
  case_float_div_int_typed ();
  case_nested_where_cond_prec ();
  case_one_pass_nested_gates ();
  case_simplify_llc_direct ()
