(* gh-ocannl-2946, gh-ocannl-2999: [Low_level.fold_llc]'s algebraic ([fp_algebra_step]), constant
   unary and binary, interval ([try_interval_fold]), pure-index-conjunction, and [Arg1]/[Arg2]
   projection-stripping rewrites preserve C arithmetic promotion width ([float_valued],
   [c_int_typed], [renders_no_wider_at_slot]) and store-width RNG pinning
   ([mentions_rng_conversion]).

   1. [fp_algebra_step] [* 0] / [0 /] at [int32] keeps [float_valued]: [((x + (sin z * 0)) / 2) *
   2], mirrored [0 * sin z], and [0 / (sin z + 2)] stay odd [x] instead of integer-dividing to [x -
   1].

   2. [fp_algebra_step] inspects [eval] rather than [prec] and keeps [mentions_rng_conversion]: at
   [half] under [narrow_compute_f32=true, fp16_arithmetic=Fp16_auto], [((x + (y + draw * 0)) - x) +
   y] keeps [rendered_store_prec = half] (returning [y] on cc instead of [2y]); direct
   [LL.fp_algebra_step] controls and executed [Ir.Fp_algebra.rewrite] [finite_math]-only legs
   separate [eval]-vs-[prec] licensing from the RNG guard, and pin [Fp_algebra.rewrite]'s threaded
   [eval] and [preserve_c_type] against dropping [float_valued] on [0 * Sin z] in an [int32] store,
   dropping float promotion on [((x < y) + 0.) / denom] at [single], or stripping [+ 0.] from [Trunc
   (1. < x) + 0.] inside a [uint32] store.

   3. [fold_llc] constant [Binop] folding, [try_interval_fold], [And -> Mul], and identity stripping
   preserve observable C-[int] truth types and slot annotations under the single structural rule
   ([preserve_c_type = false] only at store roots, [If]/[Where] conditions, [And]/[Or] operands,
   [Not] at float slots, and transparent [Arg1]/[Arg2]/[Identity] wrappers): at [single]
   (cc/CUDA/HIP), [(1 < 2) / denom], [(i < dim) / denom], [((0 <= i) && (i < dim)) / denom], and
   [((x < y) * 1.) / (denom * 1.)] keep their C arithmetic promotion; at [double], [Tanh_approx x +
   (1 < 2)] and [Tanh_approx x + (i < dim)] retain the tiny addend; at [uint32], [-(1 < 2) / denom]
   and unsigned widening under [Tanh_approx] / [Sin] / [Mul3] preserve signedness; while truth-only
   contexts ([If], [Where] conditions, direct comparison stores, and typed-operand identities)
   continue to fold.

   4. [try_interval_fold] keeps [mentions_rng_conversion] on [And (0, draw)] and [Or (1, draw)]
   (including at truth-only positions), and declined interval folds leave proposed node bounds in
   [Bounds_proposed] rather than calling [settle_srcs].

   5. [Arg1]/[Arg2] projection stripping in [virtual_walk_scalar], [close_replay_scalar], and
   [fold_llc] preserves an RNG pin carried only by the discarded operand using a closed witness
   without retaining dead buffer reads or instantiating dead computations, while ordinary and
   already-pinned projections still strip. *)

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
    ~when_:
      ((not (String.equal backend_name "metal"))
      && not (String.equal backend_name "hip" && Ir.Cuda_like_config.hip_fast_math ()))
    ~on:backend_name ()

let metal_leg = Verdict.leg ~when_:(String.equal backend_name "metal") ~on:backend_name ()
let cc_leg = Verdict.leg ~when_:(String.equal backend_name "cc") ~on:backend_name ()
let dim = 4
let next_first_id = ref 29460

let fresh_node ?(dims = [| dim |]) ~prec label =
  next_first_id := !next_first_id + 1;
  node_factory ~prec ~first_id:!next_first_id ~dims () label

let inputs (o : LL.optimized) =
  let (ins, _), _ = LL.input_and_output_nodes (Ll_test.sealed o) in
  ins

let template_count (ctx : LL.optimize_ctx) self ~f =
  Option.map (Map.find ctx.LL.computations self) ~f:(fun comps ->
      List.sum (module Int) comps ~f:(fun (_, body) -> count_scalar ~f body))

let is_sin = function LL.Unop (Ops.Sin, _) -> true | _ -> false
let is_cmplt = function LL.Binop (Ops.Cmplt, _, _) -> true | _ -> false
let is_mul = function LL.Binop (Ops.Mul, _, _) -> true | _ -> false
let is_projection = function LL.Binop ((Ops.Arg1 | Ops.Arg2), _, _) -> true | _ -> false
let has_rng_conversion (llc : LL.t) = count_scalar ~f:LL.mentions_rng_conversion llc > 0
let rng_draw = LL.Unop (Ops.Uint4x32_to_prec_uniform1, (LL.Constant_bits (-1L), Ops.uint4x32))

let widen_half = function
  | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ -> Ops.single
  | p -> p

let find_set_rhs ~target (llc : LL.t) : LL.scalar_t option =
  let found = ref None in
  walk llc ~on_stmt:(function
    | LL.Set { tn; llsc; _ } when Option.is_none !found && Tn.equal tn target -> found := Some llsc
    | _ -> ());
  !found

let check_half_pin label ~target (o : LL.optimized) =
  p (label ^ ": optimized IR retains mentions_rng_conversion") (has_rng_conversion o.LL.llc);
  let rhs_pinned =
    match find_set_rhs ~target o.LL.llc with
    | Some rhs ->
        LL.mentions_rng_conversion rhs
        && Ops.equal_prec
             (LL.rendered_store_prec ~comp_prec:widen_half ~store_prec:Ops.half rhs)
             Ops.half
    | None -> false
  in
  p (label ^ ": store RHS keeps rendered_store_prec = half") rhs_pinned

let count_if_stmts (llc : LL.t) = count_stmt ~f:(function LL.If _ -> true | _ -> false) llc

let raw_carrier ~out ins =
  let s = sym () in
  let at = [| iter s |] in
  let sum = List.fold ins ~init:(c 0.) ~f:(fun acc tn -> add_own acc (get tn at)) in
  loop_n s dim (set out at sum)

let check_differential ~label ~name ~prec ?in_precs ~make_rhs ~seed_vals ~expected
    ?(check_worked = true) ?(transform_opt = Fn.id) ?(check_opt = fun ~target:_ _ -> ())
    ?(c_int_worked = false) ?(cc_only_worked = false) ?(signed_zero_worked = false) ?expected_metal
    () =
  let px, py, pz = Option.value in_precs ~default:(prec, prec, prec) in
  let x = fresh_node ~prec:px (name ^ "_x")
  and y = fresh_node ~prec:py (name ^ "_y")
  and z = fresh_node ~prec:pz (name ^ "_z")
  and out_opt = fresh_node ~prec (name ^ "_out_opt")
  and out_raw = fresh_node ~prec (name ^ "_out_raw") in
  let requests out = List.concat_map [ x; y; z; out ] ~f:stored in
  let build out =
    let s = sym () in
    let at = [| iter s |] in
    loop_n s dim (set out at (make_rhs s (get x at) (get y at) (get z at)))
  in
  let code_opt = transform_opt (build out_opt) in
  let code_raw = build out_raw in
  let o_opt = optimize ~requests:(requests out_opt) ~name:(name ^ "_opt") code_opt in
  check_opt ~target:out_opt o_opt;
  let o_raw =
    optimize_scoped ~requests:(requests out_raw) ~name:(name ^ "_raw")
      ~raw:(raw_carrier ~out:out_raw [ x; y; z ])
      code_raw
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
    if check_worked then
      if c_int_worked then
        in_leg ~leg:c_int_truth_leg (label ^ ": optimized matches worked values") (fun claim ->
            p_all2 claim got_opt expected ~f:Float.equal)
      else if signed_zero_worked then (
        in_leg ~leg:signed_zero_leg (label ^ ": optimized matches worked values") (fun claim ->
            p_all2 claim got_opt expected ~f:Float.equal);
        Option.iter expected_metal ~f:(fun exp_m ->
            in_leg ~leg:metal_leg (label ^ ": metal matches worked values") (fun claim ->
                p_all2 claim got_opt exp_m ~f:Float.equal)))
      else if cc_only_worked then
        in_leg ~leg:cc_leg (label ^ ": cc matches worked values") (fun claim ->
            p_all2 claim got_opt expected ~f:Float.equal)
      else p_all2 (label ^ ": optimized matches worked values") got_opt expected ~f:Float.equal

let case_fp_algebra_int32_float_valued () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 3)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 2)) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  let wrap x term = mul_own (binop_own Ops.Div (add_own x term) (c 2.)) (c 2.) in
  check_differential ~label:"int32 sin(z) * 0 preserves float_valued" ~name:"flt_i32_sin_mul0"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected:sx
    ~check_opt:(fun ~target:_ o ->
      p "int32 sin(z) * 0 preserves float_valued: sin survives" (count_scalar ~f:is_sin o.LL.llc > 0))
    ~make_rhs:(fun _ x _ z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      wrap x (mul_own sin_z (c 0.)))
    ();
  check_differential ~label:"int32 0 * sin(z) preserves float_valued" ~name:"flt_i32_0_mul_sin"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected:sx
    ~check_opt:(fun ~target:_ o ->
      p "int32 0 * sin(z) preserves float_valued: sin survives" (count_scalar ~f:is_sin o.LL.llc > 0))
    ~make_rhs:(fun _ x _ z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      wrap x (mul_own (c 0.) sin_z))
    ();
  check_differential ~label:"int32 0 / (sin(z) + 2) preserves float_valued"
    ~name:"flt_i32_0_div_sin" ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected:sx
    ~check_opt:(fun ~target:_ o ->
      p "int32 0 / (sin(z) + 2) preserves float_valued: sin survives"
        (count_scalar ~f:is_sin o.LL.llc > 0))
    ~make_rhs:(fun _ x _ z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      wrap x (binop_own Ops.Div (c 0.) (add_own sin_z (c 2.))))
    ();
  (* Positive control: non-float-valued [y * 0] still folds to [0] at [int32]. *)
  let expected_even = Array.map sx ~f:(fun v -> v -. 1.) in
  check_differential ~label:"int32 y * 0 positive control folds" ~name:"flt_i32_y_mul0_ctrl"
    ~prec:Ops.int32 ~seed_vals:(sx, sy, sz) ~expected:expected_even
    ~check_opt:(fun ~target:_ o ->
      p "int32 y * 0 positive control folds: y eliminated from inputs" (Set.length (inputs o) = 1))
    ~make_rhs:(fun _ x y _ -> wrap x (mul_own y (c 0.)))
    ();
  (* Local review finding 1: [float_valued] arithmetic in an [int32] slot evaluates in floating
     point ([C_syntax.integer_op]), so unlicensed reassociation must not fire. For [x = 2^(30-i)],
     [Recip(x) < 2^-23] is below half-ULP of [2^30] even in double, so [((Recip(x) + 2^30) - 2^30) *
     2^30] is [0] unassociated, whereas reassociation cancels [2^30] and yields [2^i]. *)
  let big = 1073741824. in
  let sx_reassoc = Array.init dim ~f:(fun i -> Float.ldexp 1. (30 - i)) in
  let exp_reassoc = Array.init dim ~f:(fun i -> Float.of_int (10 + i)) in
  check_differential ~label:"int32 float_valued ((Recip(x) + 2^30) - 2^30) * 2^30 avoids reassoc"
    ~name:"flt_i32_fv_no_reassoc" ~prec:Ops.int32 ~seed_vals:(sx_reassoc, sy, sz)
    ~expected:exp_reassoc
    ~make_rhs:(fun s x _ _ ->
      let recip_x = LL.apply_op (Ops.Unop Ops.Recip) [| x |] in
      let shifted = binop_own Ops.Sub (add_own recip_x (c big)) (c big) in
      add_own (add_own (c 10.) (embed s)) (mul_own shifted (c big)))
    ()

let case_fp_algebra_half_rng_and_eval () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int (i + 1) *. 0x1p-13) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 5)) in
  let two_y = Array.map sy ~f:(fun v -> 2. *. v) in
  let cancel x y term = add_own (binop_own Ops.Sub (add_own x (add_own y term)) x) y in
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.narrow_compute_f32 = true; fp16_arithmetic = Ir.Numerics.Fp16_auto })
    (fun () ->
      check_differential ~label:"half draw * 0 keeps RNG pin" ~name:"flt_h_draw_mul0" ~prec:Ops.half
        ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half draw * 0 keeps RNG pin")
        ~make_rhs:(fun _ x y _ -> cancel x y (mul_own rng_draw (c 0.)))
        ();
      check_differential ~label:"half 0 * draw keeps RNG pin" ~name:"flt_h_0_mul_draw"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half 0 * draw keeps RNG pin")
        ~make_rhs:(fun _ x y _ -> cancel x y (mul_own (c 0.) rng_draw))
        ();
      check_differential ~label:"half 0 / (draw + 2) keeps RNG pin" ~name:"flt_h_0_div_draw"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half 0 / (draw + 2) keeps RNG pin")
        ~make_rhs:(fun _ x y _ -> cancel x y (binop_own Ops.Div (c 0.) (add_own rng_draw (c 2.))))
        ();
      (* Widening control without RNG: cc computes at single and returns [2y]. *)
      check_differential ~label:"half widening control without draw returns 2y on cc"
        ~name:"flt_h_widen_ctrl" ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:two_y
        ~cc_only_worked:true
        ~make_rhs:(fun _ x y _ -> add_own (binop_own Ops.Sub (add_own x y) x) y)
        ();
      (* Isolates the [mentions_rng_conversion] guard inside [fp_algebra_step] independently of
         [eval] vs [prec] and without [Where]'s condition rescue: running [Ir.Fp_algebra.rewrite
         LL.Fp_licence.all] (as [fp_finite_math=true] does) calls [fp_algebra_step] with
         [finite_math=true] on the [half]-annotated [draw * 0], so only [not
         (mentions_rng_conversion v)] prevents [draw * 0] from folding to [0.] and unpinning the
         [half] store. *)
      let x = fresh_node ~prec:Ops.half "flt_fpa_x"
      and y = fresh_node ~prec:Ops.half "flt_fpa_y"
      and out_opt = fresh_node ~prec:Ops.half "flt_fpa_opt"
      and out_raw = fresh_node ~prec:Ops.half "flt_fpa_raw" in
      let s1 = sym () and s2 = sym () in
      let build_fpa s out =
        let at = [| iter s |] in
        let gx = get x at and gy = get y at in
        let draw0 = LL.Binop (Ops.Mul, (rng_draw, Ops.uint4x32), (c 0., Ops.half)) in
        let y_plus_draw0 = LL.Binop (Ops.Add, (gy, Ops.half), (draw0, Ops.half)) in
        loop_n s dim (set out at (add_own (binop_own Ops.Sub (add_own gx y_plus_draw0) gx) gy))
      in
      let finite_math_only = { LL.Fp_licence.exact with finite_math = true } in
      let code_opt = Ir.Fp_algebra.rewrite finite_math_only (build_fpa s1 out_opt) in
      let o_opt =
        optimize
          ~requests:(List.concat_map [ x; y; out_opt ] ~f:Ll_test.stored)
          ~name:"flt_h_fpa_draw0_opt" code_opt
      in
      check_half_pin "half Fp_algebra finite_math draw * 0 keeps RNG pin" ~target:out_opt o_opt;
      let o_raw =
        optimize_scoped
          ~requests:(List.concat_map [ x; y; out_raw ] ~f:Ll_test.stored)
          ~name:"flt_h_fpa_draw0_raw"
          ~raw:(raw_carrier ~out:out_raw [ x; y ])
          (build_fpa s2 out_raw)
      in
      let got_opt =
        execute ~name:"flt_h_fpa_draw0_opt" o_opt
          ~seed:[ (x, sx); (y, sy); (out_opt, blank dim) ]
          ~read:[ out_opt ]
        |> List.hd_exn
      in
      let got_raw =
        execute ~name:"flt_h_fpa_draw0_raw" o_raw
          ~seed:[ (x, sx); (y, sy); (out_raw, blank dim) ]
          ~read:[ out_raw ]
        |> List.hd_exn
      in
      p_all2 "half Fp_algebra finite_math draw * 0 keeps RNG pin: optimized matches unelided"
        got_opt got_raw ~f:Float.equal;
      p_all2 "half Fp_algebra finite_math draw * 0 keeps RNG pin: optimized matches worked values"
        got_opt sy ~f:Float.equal);
  (* Direct [LL.fp_algebra_step] unit controls separating [eval]-vs-[prec] from RNG pinning. *)
  let s = sym () in
  let at = [| iter s |] in
  let h_x = fresh_node ~prec:Ops.half "flt_unit_hx" in
  let i32_x = fresh_node ~prec:Ops.int32 "flt_unit_i32x" in
  let draw_free_int_ann = LL.Binop (Ops.Mul, (get h_x at, Ops.int32), (c 0., Ops.int32)) in
  p "fp_algebra_step: exact licence at eval=half refuses integer-annotated draw-free * 0"
    (Option.is_none
       (LL.fp_algebra_step ~eval:Ops.half LL.Fp_licence.exact (draw_free_int_ann, Ops.int32)));
  let draw_free_half = LL.Binop (Ops.Mul, (get h_x at, Ops.half), (c 0., Ops.half)) in
  p "fp_algebra_step: finite_math licence at eval=half folds draw-free * 0 and keeps prec"
    (match LL.fp_algebra_step ~eval:Ops.half LL.Fp_licence.all (draw_free_half, Ops.half) with
    | Some (LL.Constant 0., p_out) -> Ops.equal_prec p_out Ops.half
    | _ -> false);
  let draw_mul0 = LL.Binop (Ops.Mul, (rng_draw, Ops.uint4x32), (c 0., Ops.half)) in
  p "fp_algebra_step: finite_math licence at eval=half refuses draw * 0"
    (Option.is_none (LL.fp_algebra_step ~eval:Ops.half LL.Fp_licence.all (draw_mul0, Ops.half)));
  let zero_div_draw = LL.Binop (Ops.Div, (c 0., Ops.half), (rng_draw, Ops.uint4x32)) in
  p "fp_algebra_step: finite_math licence at eval=half refuses 0 / draw"
    (Option.is_none (LL.fp_algebra_step ~eval:Ops.half LL.Fp_licence.all (zero_div_draw, Ops.half)));
  let int_mul0 = LL.Binop (Ops.Mul, (get i32_x at, Ops.int32), (c 0., Ops.int32)) in
  p "fp_algebra_step: exact licence at eval=int32 folds draw-free non-float * 0"
    (match LL.fp_algebra_step ~eval:Ops.int32 LL.Fp_licence.exact (int_mul0, Ops.int32) with
    | Some (LL.Constant 0., p_out) -> Ops.equal_prec p_out Ops.int32
    | _ -> false);
  let int_sin_mul0 =
    LL.Binop
      (Ops.Mul, (LL.apply_op (Ops.Unop Ops.Sin) [| get i32_x at |], Ops.int32), (c 0., Ops.int32))
  in
  p "fp_algebra_step: finite_math licence at eval=int32 refuses sin(x) * 0"
    (Option.is_none
       (LL.fp_algebra_step ~eval:Ops.int32 LL.Fp_licence.all (int_sin_mul0, Ops.int32)))

let case_binop_const_and_interval_c_type () =
  let sx = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let sy = Array.init dim ~f:(fun i -> 10. +. Float.of_int i) in
  let sz = Array.init dim ~f:(fun i -> 20. +. Float.of_int i) in
  (* Constant comparison under float Div: [1 / 2 = 0], not [1.0f / 2 = 0.5]. *)
  check_differential ~label:"single (1 < 2) / ((x < z) + (y < z))" ~name:"flt_f32_const_cmp_div"
    ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~make_rhs:(fun _ x y z ->
      let num = binop_own Ops.Cmplt (c 1.) (c 2.) in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  (* Interval-proven comparison under float Div: [(i < dim) / ((x < z) + (y < z))]. *)
  check_differential ~label:"single (i < dim) / ((x < z) + (y < z))" ~name:"flt_f32_ival_cmp_div"
    ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~make_rhs:(fun s x y z ->
      let num = binop_own Ops.Cmplt (embed s) (c (Float.of_int dim)) in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  (* Pure index conjunction under float Div: [((0 <= i) && (i < dim)) / denom]. Using [Fixed_idx]
     operands gives every comparison and operand [iprec ()] annotation, matching
     [is_pure_index_conjunction] while staying descriptive under [validate_operand_precisions]. *)
  check_differential ~label:"single ((0 <= i) && (i < dim)) / ((x < z) + (y < z))"
    ~name:"flt_f32_and_conj_div" ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx
    ~c_int_worked:true
    ~make_rhs:(fun s x y z ->
      let lo = binop_own Ops.Cmple (embed_idx (fixed 0)) (embed s) in
      let hi = binop_own Ops.Cmplt (embed s) (embed_idx (fixed dim)) in
      let num = binop_own Ops.And lo hi in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  (* Adding a constant or interval-proven truth retains the tiny double [tanh] result. *)
  let sx_tiny = Array.init dim ~f:(fun i -> Float.ldexp 1. (-30 + i)) in
  let sy_gt = Array.init dim ~f:(fun i -> 1. +. Float.of_int i) in
  let sz_two = Array.init dim ~f:(fun i -> 2. +. Float.of_int i) in
  let exp_f64 = Array.mapi sx_tiny ~f:(fun i x -> 1. +. Float.of_int (2 * i) +. x) in
  check_differential ~label:"double Tanh_approx x + (1 < 2)" ~name:"flt_f64_tanh_const_cmp"
    ~prec:Ops.double ~seed_vals:(sx_tiny, sy_gt, sz_two) ~expected:exp_f64
    ~make_rhs:(fun s x _ _ ->
      let tanh_x = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| x |] in
      let cmp = binop_own Ops.Cmplt (c 1.) (c 2.) in
      add_own (mul_own (embed s) (c 2.)) (add_own tanh_x cmp))
    ();
  check_differential ~label:"double Tanh_approx x + (i < dim)" ~name:"flt_f64_tanh_ival_cmp"
    ~prec:Ops.double ~seed_vals:(sx_tiny, sy_gt, sz_two) ~expected:exp_f64
    ~make_rhs:(fun s x _ _ ->
      let tanh_x = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| x |] in
      let cmp = binop_own Ops.Cmplt (embed s) (c (Float.of_int dim)) in
      add_own (mul_own (embed s) (c 2.)) (add_own tanh_x cmp))
    ();
  (* Uint32 Neg over constant comparison: [-(1 < 2) / denom = -1 / 2 = 0], not [2147483647]. *)
  check_differential ~label:"uint32 -(1 < 2) / ((x < z) + (y < z))" ~name:"flt_u32_neg_const_cmp"
    ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:sx ~c_int_worked:true
    ~make_rhs:(fun _ x y z ->
      let neg_cmp = LL.apply_op (Ops.Unop Ops.Neg) [| binop_own Ops.Cmplt (c 1.) (c 2.) |] in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div neg_cmp denom))
    ();
  (* Local review finding 2: unit/signed-zero/integer-zero identity stripping must not drop C
     promotion under [preserve_c_type]. *)
  let exp_f32_half = Array.map sx ~f:(fun x -> x +. 0.5) in
  check_differential ~label:"single ((1 < 2) * 1.0f) / ((x < z) + (y < z))"
    ~name:"flt_f32_const_cmp_mul1_div" ~prec:Ops.single ~seed_vals:(sx, sy, sz)
    ~expected:exp_f32_half
    ~make_rhs:(fun _ x y z ->
      let num = mul_own (binop_own Ops.Cmplt (c 1.) (c 2.)) (c 1.) in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  check_differential ~label:"single ((x < y) * 1.0f) / ((x < z) + (y < z))"
    ~name:"flt_f32_rt_cmp_mul1_div" ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:exp_f32_half
    ~make_rhs:(fun _ x y z ->
      let num = mul_own (binop_own Ops.Cmplt x y) (c 1.) in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  check_differential ~label:"single ((1 < 2) - 0.0f) / ((x < z) + (y < z))"
    ~name:"flt_f32_const_cmp_sub0_div" ~prec:Ops.single ~seed_vals:(sx, sy, sz)
    ~expected:exp_f32_half
    ~make_rhs:(fun _ x y z ->
      let num = binop_own Ops.Sub (binop_own Ops.Cmplt (c 1.) (c 2.)) (c 0.) in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  check_differential ~label:"double (Tanh_approx x * 1.0) + (x < y)" ~name:"flt_f64_tanh_mul1_cmp"
    ~prec:Ops.double ~seed_vals:(sx_tiny, sy_gt, sz_two) ~expected:exp_f64
    ~make_rhs:(fun s x y _ ->
      let tanh_x = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| x |] in
      let promoted = mul_own tanh_x (c 1.) in
      add_own (mul_own (embed s) (c 2.)) (add_own promoted (binop_own Ops.Cmplt x y)))
    ();
  let exp_u32_wrap = Array.map sx ~f:(fun x -> x +. 2147483647.) in
  check_differential ~label:"uint32 -((x < y) + 0) / ((x < z) + (y < z))"
    ~name:"flt_u32_neg_cmp_add0" ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:exp_u32_wrap
    ~make_rhs:(fun _ x y z ->
      let promoted = add_own (binop_own Ops.Cmplt x y) (c 0.) in
      let neg_p = LL.apply_op (Ops.Unop Ops.Neg) [| promoted |] in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div neg_p denom))
    ();
  (* Review checkpoint Blocking 1a: simultaneous identity removal on both operands of [Div] must
     keep promotion on at least one operand so [((x < y) * 1.) / (((x < z) + (y < z)) * 1.)] stays
     [0.5] instead of turning into integer division [0]. *)
  check_differential ~label:"single ((x < y) * 1.) / (((x < z) + (y < z)) * 1.)"
    ~name:"flt_f32_both_mul1_div" ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:exp_f32_half
    ~make_rhs:(fun _ x y z ->
      let num = mul_own (binop_own Ops.Cmplt x y) (c 1.) in
      let denom = mul_own (add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z)) (c 1.) in
      add_own x (binop_own Ops.Div num denom))
    ();
  (* Review checkpoint Blocking 1b: [Mul3 (2 < 1, Neg (x < y), z)] renders left-associated as [((2 <
     1) * (-(x < y))) * z], yielding [+0.0f] ([Recip = +inf]) on C-[int]-truth backends; folding [2
     < 1] to [0.0f] would yield [-0.0f] ([Recip = -inf]), selecting [-x] instead of [x]. On Metal,
     comparisons cast to [float], so [+0.0f * -1.0f = -0.0f] legitimately selects [-x]. *)
  check_differential ~label:"single Mul3 (2 < 1, Neg (x < y), z) preserves +0.0f"
    ~name:"flt_f32_mul3_signed_zero" ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:sx
    ~signed_zero_worked:true ~expected_metal:(Array.map sx ~f:Float.neg)
    ~make_rhs:(fun _ x y z ->
      let prod =
        LL.apply_op (Ops.Ternop Ops.Mul3)
          [|
            binop_own Ops.Cmplt (c 2.) (c 1.);
            LL.apply_op (Ops.Unop Ops.Neg) [| binop_own Ops.Cmplt x y |];
            z;
          |]
      in
      let recip = LL.apply_op (Ops.Unop Ops.Recip) [| prod |] in
      where_own (binop_own Ops.Cmplt recip (c 0.)) (LL.apply_op (Ops.Unop Ops.Neg) [| x |]) x)
    ();
  (* Review checkpoint Blocking 1c: unsigned subtraction before widening to floating point
     ([C_syntax.integer_op]) must preserve signedness: [2 + Tanh_approx ((2 < 1) - (x < y))] yields
     [1] ([2 + tanh(-1) = 1.238]), whereas folding [2 < 1] to [0u] wraps to [0xFFFFFFFFu] and yields
     [3]. Same when widened by a [float_valued] sibling ([Sin z]). *)
  let exp_u32_tanh = Array.init dim ~f:(fun i -> Float.of_int ((10 * i) + 1)) in
  check_differential ~label:"uint32 10*i + 2 + Tanh_approx ((2 < 1) - (x < y))"
    ~name:"flt_u32_tanh_sub_cmp" ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz) ~expected:exp_u32_tanh
    ~c_int_worked:true
    ~make_rhs:(fun s x y _ ->
      let diff = binop_own Ops.Sub (binop_own Ops.Cmplt (c 2.) (c 1.)) (binop_own Ops.Cmplt x y) in
      let t = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| diff |] in
      add_own (mul_own (embed s) (c 10.)) (add_own (c 2.) t))
    ();
  let exp_u32_sin_sub =
    Array.init dim ~f:(fun i ->
        let v = Float.of_int (10 * i) +. 4. +. ((Float.sin sz.(i) -. 1.) /. 2.) in
        Float.round_towards_zero v)
  in
  check_differential ~label:"uint32 10*i + 4 + (Sin z + ((2 < 1) - (x < y))) / 2"
    ~name:"flt_u32_sin_add_sub_cmp" ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz)
    ~expected:exp_u32_sin_sub ~c_int_worked:true
    ~make_rhs:(fun s x y z ->
      let diff = binop_own Ops.Sub (binop_own Ops.Cmplt (c 2.) (c 1.)) (binop_own Ops.Cmplt x y) in
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      add_own
        (mul_own (embed s) (c 10.))
        (add_own (c 4.) (binop_own Ops.Div (add_own sin_z diff) (c 2.))))
    ();
  (* Confirm checkpoint Blocking 1: [uint32] [Mul3] with a [float_valued] third operand widens all
     three operands separately in [C_syntax.integer_op]; folding [2 < 1] to [0u] wraps [(2 < 1) - (x
     < y)] to [4294967295u] and stores [10*i + 3] instead of [10*i + 1]. *)
  let sz_sin_pos = [| 1.; 2.; 3.; 1. |] in
  check_differential ~label:"uint32 10*i + 2 + Tanh_approx (Mul3 ((2 < 1) - (x < y), z, Sin z))"
    ~name:"flt_u32_mul3_tanh_sub_cmp" ~prec:Ops.uint32 ~seed_vals:(sx, sy, sz_sin_pos)
    ~expected:exp_u32_tanh ~c_int_worked:true
    ~make_rhs:(fun s x y z ->
      let diff = binop_own Ops.Sub (binop_own Ops.Cmplt (c 2.) (c 1.)) (binop_own Ops.Cmplt x y) in
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      let prod = LL.apply_op (Ops.Ternop Ops.Mul3) [| diff; z; sin_z |] in
      let t = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| prod |] in
      add_own (mul_own (embed s) (c 10.)) (add_own (c 2.) t))
    ();
  (* Review checkpoint Blocking 2: arithmetic identity stripping ([* 1.], [+ 0.]) must preserve the
     replaced expression's annotation for heterogeneous slots such as [Ll_builders.where_]'s [iprec
     ()]-annotated condition. For [x = 0.5, 0.25, 0.75, 0.125], [(int32_t)x = 0] selects [b],
     whereas losing the [int32] annotation evaluates at [single] and selects [a]. *)
  let sx_frac = [| 0.5; 0.25; 0.75; 0.125 |] in
  let sa_arms = Array.init dim ~f:(fun i -> 10. +. Float.of_int i) in
  let sb_arms = Array.init dim ~f:(fun i -> 100. +. Float.of_int i) in
  check_differential ~label:"single Where (x * 1. at iprec, a, b) keeps condition annotation"
    ~name:"flt_where_cond_mul1_ann" ~prec:Ops.single ~seed_vals:(sx_frac, sa_arms, sb_arms)
    ~expected:sb_arms
    ~make_rhs:(fun _ x a b -> where_ (mul_own x (c 1.)) a b)
    ();
  check_differential ~label:"single Where (x + 0. at iprec, a, b) keeps condition annotation"
    ~name:"flt_where_cond_add0_ann" ~prec:Ops.single ~seed_vals:(sx_frac, sa_arms, sb_arms)
    ~expected:sb_arms
    ~make_rhs:(fun _ x a b -> where_ (add_own x (c 0.)) a b)
    ();
  (* Review checkpoint Blocking 3 & confirm Blocking 2: [Ir.Fp_algebra.rewrite] threads [eval] and
     [preserve_c_type] so under [fp_finite_math=true] it skips integer stores ([0. * Sin z] at
     [int32], [Trunc (1. < x) + 0.] at [uint32]) and declines stripping [+ 0.] from C-[int]
     comparisons inside floating arithmetic ([((x < y) + 0.) / denom] at [single]). *)
  let finite_math_only = { LL.Fp_licence.exact with finite_math = true } in
  let sx_odd = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 3)) in
  let sy_even = Array.init dim ~f:(fun i -> Float.of_int ((2 * i) + 2)) in
  let sz_pos = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  check_differential ~label:"int32 Fp_algebra finite_math 0. * Sin z keeps float_valued"
    ~name:"flt_fpa_i32_0_mul_sin" ~prec:Ops.int32 ~seed_vals:(sx_odd, sy_even, sz_pos)
    ~expected:sx_odd
    ~transform_opt:(Ir.Fp_algebra.rewrite finite_math_only)
    ~make_rhs:(fun _ x _ z ->
      let sin_z = LL.apply_op (Ops.Unop Ops.Sin) [| z |] in
      let term = mul_own (c 0.) sin_z in
      mul_own (binop_own Ops.Div (add_own x term) (c 2.)) (c 2.))
    ();
  check_differential ~label:"single Fp_algebra finite_math ((x < y) + 0.) / denom keeps float"
    ~name:"flt_fpa_f32_cmp_add0_div" ~prec:Ops.single ~seed_vals:(sx, sy, sz) ~expected:exp_f32_half
    ~transform_opt:(Ir.Fp_algebra.rewrite finite_math_only)
    ~c_int_worked:true
    ~make_rhs:(fun _ x y z ->
      let num = add_own (binop_own Ops.Cmplt x y) (c 0.) in
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      add_own x (binop_own Ops.Div num denom))
    ();
  let sx_gt1 = Array.init dim ~f:(fun i -> Float.of_int (i + 2)) in
  let exp_u32_trunc_wrap = Array.init dim ~f:(fun i -> Float.of_int ((10 * i) + 3)) in
  check_differential
    ~label:"uint32 Fp_algebra finite_math 10*i + 2 + Tanh_approx (Neg (Trunc (1. < x) + 0.))"
    ~name:"flt_fpa_u32_trunc_add0" ~prec:Ops.uint32 ~seed_vals:(sx_gt1, sy_even, sz_pos)
    ~expected:exp_u32_trunc_wrap
    ~transform_opt:(Ir.Fp_algebra.rewrite finite_math_only)
    ~c_int_worked:true
    ~make_rhs:(fun s x _ _ ->
      let cmp = binop_own Ops.Cmplt (c 1.) x in
      let tr = LL.apply_op (Ops.Unop Ops.Trunc) [| cmp |] in
      let neg = LL.apply_op (Ops.Unop Ops.Neg) [| add_own tr (c 0.) |] in
      let t = LL.apply_op (Ops.Unop Ops.Tanh_approx) [| neg |] in
      add_own (mul_own (embed s) (c 10.)) (add_own (c 2.) t))
    ();
  (* Confirm round 2 Blocking 1: [fp_algebra_step]'s [mul_div] interchange arms must not move a
     floating operand across a C-[int] inner division, under both [single] and [int32] input
     annotations. For [x < y < z], [p = (x < y) = 1], [d = (x < z) + (y < z) = 2], [t = d + p = 3]:
     [p / d = 0] and [t / d = 1] in integer division. *)
  let reassociate_only = { LL.Fp_licence.exact with reassociate = true } in
  let contract_only = { LL.Fp_licence.exact with contract = true } in
  let sx_md = Array.init dim ~f:(fun i -> Float.of_int (i + 3)) in
  let sy_md = Array.init dim ~f:(fun i -> Float.of_int (i + 4)) in
  let sz_md = Array.init dim ~f:(fun i -> Float.of_int (i + 5)) in
  let exp_2x = Array.map sx_md ~f:(fun v -> 2. *. v) in
  let mul_div_shapes =
    [
      ( "x * (p / d)",
        "mul_div1",
        sx_md,
        fun _ x y z ->
          let p = binop_own Ops.Cmplt x y in
          let d = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
          add_own x (mul_own x (binop_own Ops.Div p d)) );
      ( "d * (p / d)",
        "mul_div2",
        sx_md,
        fun _ x y z ->
          let p = binop_own Ops.Cmplt x y in
          let d = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
          add_own x (mul_own d (binop_own Ops.Div p d)) );
      ( "x / (t / d)",
        "mul_div3",
        exp_2x,
        fun _ x y z ->
          let p = binop_own Ops.Cmplt x y in
          let d = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
          let t = add_own d p in
          add_own x (binop_own Ops.Div x (binop_own Ops.Div t d)) );
      ( "(p / d) / x",
        "mul_div4",
        sx_md,
        fun _ x y z ->
          let p = binop_own Ops.Cmplt x y in
          let d = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
          add_own x (binop_own Ops.Div (binop_own Ops.Div p d) x) );
    ]
  in
  List.iter mul_div_shapes ~f:(fun (desc, tag, expected, make_rhs) ->
      check_differential
        ~label:("single Fp_algebra reassociate " ^ desc ^ " keeps int division")
        ~name:("flt_fpa_f32_" ^ tag) ~prec:Ops.single ~seed_vals:(sx_md, sy_md, sz_md) ~expected
        ~transform_opt:(Ir.Fp_algebra.rewrite reassociate_only)
        ~c_int_worked:true ~make_rhs ();
      check_differential
        ~label:("int32->single Fp_algebra reassociate " ^ desc ^ " keeps int division")
        ~name:("flt_fpa_i32f32_" ^ tag) ~prec:Ops.single ~in_precs:(Ops.int32, Ops.int32, Ops.int32)
        ~seed_vals:(sx_md, sy_md, sz_md) ~expected
        ~transform_opt:(Ir.Fp_algebra.rewrite reassociate_only)
        ~c_int_worked:true ~make_rhs ());
  (* Confirm round 2 Blocking 2: [Fp_algebra.rewrite] skips subexpressions whose annotation differs
     from [eval] ([Ops.equal_prec prec eval]), so mixed-precision operands ([int32] [x] with
     [single] [y, z] in a [single] store) never leave stale annotations that fail
     [validate_operand_precisions] on entry to [optimize]. *)
  let mixed_sin_cases =
    [
      ( "finite_math Sin (x * 0.)",
        "sin_mul0",
        finite_math_only,
        fun _ x _ _ -> LL.apply_op (Ops.Unop Ops.Sin) [| mul_own x (c 0.) |] );
      ( "reassociate Sin ((x + 1.) + 2.)",
        "sin_add_reassoc",
        reassociate_only,
        fun _ x _ _ -> LL.apply_op (Ops.Unop Ops.Sin) [| add_own (add_own x (c 1.)) (c 2.) |] );
      ( "contract Sin (x + y * z)",
        "sin_fma",
        contract_only,
        fun _ x y z -> LL.apply_op (Ops.Unop Ops.Sin) [| add_own x (mul_own y z) |] );
      ( "reassociate Sin ((x / y) / z)",
        "sin_div_div",
        reassociate_only,
        fun _ x y z ->
          LL.apply_op (Ops.Unop Ops.Sin) [| binop_own Ops.Div (binop_own Ops.Div x y) z |] );
    ]
  in
  List.iter mixed_sin_cases ~f:(fun (desc, tag, licence, make_rhs) ->
      check_differential
        ~label:("mixed int32/single Fp_algebra " ^ desc ^ " passes optimize")
        ~name:("flt_fpa_mix_" ^ tag) ~prec:Ops.single
        ~in_precs:(Ops.int32, Ops.single, Ops.single)
        ~seed_vals:(sx_md, sy_md, sz_md) ~expected:[||] ~check_worked:false
        ~transform_opt:(Ir.Fp_algebra.rewrite licence) ~make_rhs ());
  (* Confirm round 3 Blocking 1 & 2: [fp_algebra_step] annotates every newly constructed homogeneous
     child with [eval] and [Fp_algebra.rewrite] re-enters recursive normalization at the enclosing
     [prec], so mixed [half]/[single] expressions neither manufacture invalid [half] annotations
     ([0. - (x * 0.)], [(x - 0.) - z]) nor break 1-application fixpoint / [Rewrites.apply]'s round
     limit ([a - q2], [a - q8]). *)
  let finite_and_reassoc = { LL.Fp_licence.exact with finite_math = true; reassociate = true } in
  let sx_half = [| 10.; 20.; 30.; 40. |] in
  let sy_half = [| 1.; 2.; 3.; 4. |] in
  let sz_a = [| 100.; 200.; 300.; 400. |] in
  check_differential ~label:"half/single Fp_algebra finite_math 0. - (x * 0.) passes optimize"
    ~name:"flt_fpa_f16f32_sub0_mul0" ~prec:Ops.single
    ~in_precs:(Ops.half, Ops.single, Ops.single)
    ~seed_vals:(sx_half, sy_md, sz_md) ~expected:[| 0.; 0.; 0.; 0. |]
    ~transform_opt:(Ir.Fp_algebra.rewrite finite_math_only)
    ~make_rhs:(fun _ x _ _ -> binop_own Ops.Sub (c 0.) (mul_own x (c 0.)))
    ();
  let exp_half_sub_z = Array.init dim ~f:(fun i -> sx_half.(i) -. sz_md.(i)) in
  check_differential
    ~label:"half/single Fp_algebra finite_math+reassociate (x - 0.) - z passes optimize"
    ~name:"flt_fpa_f16f32_sub0_sub_z" ~prec:Ops.single
    ~in_precs:(Ops.half, Ops.single, Ops.single)
    ~seed_vals:(sx_half, sy_md, sz_md) ~expected:exp_half_sub_z
    ~transform_opt:(Ir.Fp_algebra.rewrite finite_and_reassoc)
    ~make_rhs:(fun _ x _ z -> binop_own Ops.Sub (binop_own Ops.Sub x (c 0.)) z)
    ();
  let build_sub_chain ~n a x b =
    let q = Fn.apply_n_times ~n (fun acc -> binop_own Ops.Sub acc b) x in
    binop_own Ops.Sub a q
  in
  let s_q2 = sym () in
  let at_q2 = [| iter s_q2 |] in
  let q2_a = fresh_node ~prec:Ops.single "flt_q2_a"
  and q2_x = fresh_node ~prec:Ops.half "flt_q2_x"
  and q2_b = fresh_node ~prec:Ops.half "flt_q2_b"
  and q2_out = fresh_node ~prec:Ops.single "flt_q2_out" in
  let raw_q2 =
    loop_n s_q2 dim
      (set q2_out at_q2 (build_sub_chain ~n:2 (get q2_a at_q2) (get q2_x at_q2) (get q2_b at_q2)))
  in
  let q2_once = Ir.Fp_algebra.rewrite reassociate_only raw_q2 in
  let q2_twice = Ir.Fp_algebra.rewrite reassociate_only q2_once in
  p "half/single Fp_algebra reassociate a - q2 reaches fixpoint in one application"
    (LL.equal q2_once q2_twice && not (LL.equal raw_q2 q2_once));
  let exp_q8 = Array.init dim ~f:(fun i -> sz_a.(i) -. sx_half.(i) +. (8. *. sy_half.(i))) in
  check_differential ~label:"half/single Rewrites.apply fp_reassociate a - q8 completes"
    ~name:"flt_fpa_f16f32_sub_q8" ~prec:Ops.single ~in_precs:(Ops.half, Ops.half, Ops.single)
    ~seed_vals:(sx_half, sy_half, sz_a) ~expected:exp_q8
    ~transform_opt:(fun llc ->
      Utils.with_stated_config
        [ ("fp_reassociate", "true"); ("fp_finite_math", "false"); ("fp_contract", "false") ]
        (fun () -> Ir.Rewrites.apply llc))
    ~make_rhs:(fun _ x y a -> build_sub_chain ~n:8 a x y)
    ();
  (* Positive controls: truth-only contexts and typed-operand identities still fold. *)
  let s = sym () in
  let at = [| iter s |] in
  let f_x = fresh_node ~prec:Ops.single "flt_pos_fx" in
  let f_out = fresh_node ~prec:Ops.single "flt_pos_fout" in
  let i_out = fresh_node ~prec:Ops.int32 "flt_pos_iout" in
  let simp_idemp llc =
    let s1 = LL.simplify_llc [] llc in
    let s2 = LL.simplify_llc [] s1 in
    (s1, LL.equal s1 s2)
  in
  let if_const, if_const_ok =
    simp_idemp
      (loop_n s dim
         (if_at Ops.single (binop_own Ops.Cmplt (c 1.) (c 2.)) (set f_out at (get f_x at))))
  in
  p "positive control: If (1 < 2) erases guard" (count_if_stmts if_const = 0 && if_const_ok);
  let if_ival, if_ival_ok =
    simp_idemp
      (loop_n s dim
         (if_at Ops.int32 (binop_own Ops.Cmplt (embed s) (ic dim)) (set f_out at (get f_x at))))
  in
  p "positive control: If (i < dim) erases guard" (count_if_stmts if_ival = 0 && if_ival_ok);
  let store_f32, store_f32_ok =
    simp_idemp (loop_n s dim (set f_out at (binop_own Ops.Cmplt (c 1.) (c 2.))))
  in
  p "positive control: direct single store (1 < 2) folds to Constant"
    (count_scalar ~f:is_cmplt store_f32 = 0 && store_f32_ok);
  let store_i32, store_i32_ok =
    simp_idemp (loop_n s dim (set i_out at (binop_own Ops.Cmplt (c 1.) (c 2.))))
  in
  p "positive control: direct int32 store (1 < 2) folds to Constant"
    (count_scalar ~f:is_cmplt store_i32 = 0 && store_i32_ok);
  let where_ival, where_ival_ok =
    simp_idemp
      (loop_n s dim
         (set f_out at (where_ (binop_own Ops.Cmplt (embed s) (ic dim)) (get f_x at) (c 0.))))
  in
  let where_ival_is_x =
    match find_set_rhs ~target:f_out where_ival with
    | Some (LL.Get (tn, idcs)) ->
        Tn.equal tn f_x && Ir.Indexing.Index_vec.equal idcs (Ir.Indexing.Index_vec.of_array at)
    | _ -> false
  in
  p "positive control: Where (i < dim, x, 0) folds to x" (where_ival_is_x && where_ival_ok);
  let typed_ident, typed_ident_ok =
    simp_idemp (loop_n s dim (set f_out at (add_own (mul_own (get f_x at) (c 1.)) (get f_x at))))
  in
  p "positive control: typed operand identity (x * 1.) + x strips * 1."
    (count_scalar ~f:is_mul typed_ident = 0 && typed_ident_ok)

let case_constant_unop () =
  let sx = [| 1.; 2.; 3.; 4. |] and sy = [| 5.; 6.; 7.; 8. |] and sz = [| 9.; 10.; 11.; 12. |] in
  let seed_vals = (sx, sy, sz) in
  let not_zero = LL.Unop (Ops.Not, (c 0., Ops.uint32)) in
  (* The two true comparisons sum to signed 2. Negating a truth gives -1, whereas negating a uint32
     literal wraps before the division. *)
  check_differential ~label:"uint32 -(Not 0) / two truths" ~name:"flt_u32_not_div" ~prec:Ops.uint32
    ~seed_vals ~expected:sx ~c_int_worked:true
    ~make_rhs:(fun _ x y z ->
      let denom = add_own (binop_own Ops.Cmplt x z) (binop_own Ops.Cmplt y z) in
      let neg = LL.Unop (Ops.Neg, (not_zero, Ops.uint32)) in
      add_own x (binop_own Ops.Div neg denom))
    ();
  let tiny = 0x1p-30 in
  let tanh v = LL.Unop (Ops.Tanh_approx, (c v, Ops.double)) in
  check_differential ~label:"double Tanh_approx constant plus truth" ~name:"flt_f64_tanh_const"
    ~prec:Ops.double ~seed_vals
    ~expected:(Array.map sx ~f:(fun x -> x +. 1. +. tiny))
    ~make_rhs:(fun _ x y z -> add_own x (add_own (tanh tiny) (binop_own Ops.Cmplt y z)))
    ();
  (* The condition stays nonzero in double even for an input smaller than the float range. *)
  check_differential ~label:"double Tanh_approx of a tiny constant remains true"
    ~name:"flt_f64_tanh_truth" ~prec:Ops.double ~seed_vals ~expected:sx
    ~make_rhs:(fun _ x y _ -> where_own (tanh 0x1p-170) x y)
    ();
  let i = sym () in
  let at = [| iter i |] in
  let out = fresh_node ~prec:Ops.uint32 "flt_not_out" in
  let body = set out at (embed i) in
  let folded = LL.simplify_llc [] (loop_n i dim (if_at Ops.uint32 not_zero body)) in
  p "truth-only If (Not 0) folds to its body" (LL.equal folded (loop_n i dim body));
  let h_out = fresh_node ~prec:Ops.half "flt_draw_out" in
  let draw = LL.Unop (Ops.Uint4x32_to_prec_uniform1, (c 1., Ops.uint4x32)) in
  let code = loop_n i dim (set h_out at draw) in
  p "simplification keeps the constant RNG conversion" (LL.equal (LL.simplify_llc [] code) code)

(* gh-ocannl-3049, gh-ocannl-3086. Shared runner for executed literal-truth twins: a single output
   lets Metal run even double guards; the as-written schedule bypasses constant closing, so give its
   narrow literal the slot rounding that closing would perform, independently of any fold. *)
let run_literal_truth_twin ~label ~prec ~value ~out ~raw_carrier ~program ~taken
    ?(inspect = fun _ -> ()) () =
  let build x = program (c x) in
  let raw = build (Ops.round_to_prec prec value) in
  let simplified = LL.simplify_llc [] (build value) in
  let run suffix code =
    let name = label ^ suffix in
    let o = optimize_scoped ~requests:(Ll_test.stored out) ~name ~raw:raw_carrier code in
    execute ~name o ~seed:[ (out, blank dim) ] ~read:[ out ] |> List.hd_exn
  in
  let reference = run "_raw" raw in
  let got = run "_simplified" simplified in
  let expected = if taken then [| 5.; 6.; 7.; 8. |] else [| 1.; 2.; 3.; 4. |] in
  p_all2 (label ^ ": as written matches worked values") reference expected ~f:Float.equal;
  p_all2 (label ^ ": simplified matches as written") got reference ~f:Float.equal;
  inspect simplified;
  p (label ^ ": stable on second pass") (LL.equal simplified (LL.simplify_llc [] simplified))

let case_literal_truth () =
  let check name prec value ~zero =
    let i = sym () in
    let at = [| iter i |] in
    let out = fresh_node ~prec:Ops.single name in
    let lo = tick i and hi = add (tick i) (c 4.) in
    let store = set out at in
    let raw_carrier = loop_n i dim (store lo) in
    let test label program taken =
      run_literal_truth_twin ~label:(name ^ label) ~prec ~value ~out ~raw_carrier
        ~program:(fun x -> loop_n i dim (program x))
        ~taken ()
    in
    test "_if" (fun x -> seq (store lo) (if_at prec x (store hi))) (not zero);
    let select cond =
      store (LL.Ternop (Ops.Where, (cond, prec), (hi, Ops.single), (lo, Ops.single)))
    in
    let neg x = LL.Unop (Ops.Not, (x, prec)) in
    let binary op a b = LL.Binop (op, (a, prec), (b, prec)) in
    test "_not" (fun x -> select (neg x)) zero;
    test "_relu_gate" (fun x -> select (binary Ops.Relu_gate x (c 2.))) (not zero);
    test "_cmpne" (fun x -> select (binary Ops.Cmpne x (c 0.))) (not zero);
    test "_and" (fun x -> select (binary Ops.And (c 1.) x)) (not zero);
    test "_or" (fun x -> select (binary Ops.Or x (c 0.))) (not zero);
    test "_sat_payload" (fun x -> select (binary Ops.Satur01_gate (c 0.5) (neg x))) zero;
    test "_sat_gate" (fun x -> select (binary Ops.Satur01_gate x (c 2.))) (not zero);
    if Ops.equal_prec prec Ops.double then (
      test "_eq" (fun _ -> select (binary Ops.Cmpeq (c 16777216.) (c 16777217.))) zero;
      (* An unresolved Not also keeps its consumers in the kernel. The reciprocal compares 1/2 with
         1 on Metal, and 1 with 1 on a backend that preserves the tiny literal. *)
      let unary op x = LL.Unop (op, (x, prec)) in
      test "_relu_not" (fun x -> select (unary Ops.Relu (neg x))) zero;
      test "_sat_not" (fun x -> select (unary Ops.Satur01 (neg x))) zero;
      test "_recip_not"
        (fun x ->
          let recip = unary Ops.Recip (binary Ops.Add (c 1.) (neg x)) in
          select (binary Ops.Cmplt recip (c 1.)))
        zero)
  in
  check "flt_half_tiny" Ops.half 1e-8 ~zero:true;
  check "flt_double_tiny" Ops.double 0x1p-170 ~zero:(String.equal backend_name "metal");
  in_leg ~leg:metal_leg "Metal accepts every scalar double operator" (fun label ->
      (* Double guards on single stores exercise the scalar table without requiring f64
         declarations. Threefry only produces packed state. Its scalar consumers take a block. *)
      let a = (c 0.5, Ops.double) and b = (c 1.5, Ops.double) in
      (* A double draw takes the high word (zero), a single draw the low word (0.5). *)
      let block = (LL.Constant_bits 0x80000000L, Ops.uint4x32) in
      let guards =
        List.map Ops.all_of_unop ~f:(fun op ->
            LL.Unop (op, if Ops.is_homogeneous_prec_unop op then a else block))
        @ List.filter_map Ops.all_of_binop ~f:(function
          | Ops.Threefry4x32_crypto | Ops.Threefry4x32_light -> None
          | Ops.Uint4x32_to_prec_uniform_lane as op ->
              Some (LL.Binop (op, block, (c 0., Ops.int32)))
          | op -> Some (LL.Binop (op, a, b)))
        @ List.map Ops.all_of_ternop ~f:(fun op -> LL.Ternop (op, a, b, a))
      in
      let name = "flt_double_ops" in
      let n = List.length guards in
      let out = fresh_node ~dims:[| n |] ~prec:Ops.single name in
      let i = sym () in
      let raw = loop_n i n (set out [| iter i |] (tick i)) in
      let code =
        List.mapi guards ~f:(fun k guard -> if_at Ops.double guard (set out [| fixed k |] (c 1.)))
        |> List.reduce_exn ~f:seq
      in
      let o = optimize_scoped ~requests:(Ll_test.stored out) ~name ~raw code in
      let got = execute ~name o ~seed:[ (out, blank n) ] ~read:[ out ] |> List.hd_exn in
      let expected =
        List.map guards ~f:(fun guard ->
            (* Of the operators on 0.5 and 1.5, only these produce zero. *)
            match guard with
            | LL.Unop ((Ops.Trunc | Ops.Not | Ops.Uint4x32_to_prec_uniform1), _)
            | LL.Binop ((Ops.Cmpeq | Ops.Uint4x32_to_prec_uniform_lane), _, _) ->
                sentinel
            | _ -> 1.)
      in
      p_all2 label got (Array.of_list expected) ~f:Float.equal);
  in_leg ~leg:metal_leg "Metal still refuses double storage" (fun label ->
      let name = "flt_double_store" in
      let out = fresh_node ~prec:Ops.double name in
      let i = sym () in
      let o =
        optimize ~requests:(Ll_test.stored out) ~name
          (loop_n i dim (set out [| iter i |] (embed i)))
      in
      p label
        (match run ~name o ~seed:[] with
        | exception Utils.User_error msg ->
            String.equal msg "Metal backend does not support double precision"
        | _ -> false));
  let body = LL.Comment "taken" in
  let folds prec cond expected =
    LL.equal (LL.simplify_llc [] (if_at prec cond body)) (if expected then body else LL.Noop)
  in
  p_all "ordinary Not and If literals still fold" [ Ops.half; Ops.single; Ops.double ]
    ~f:(fun prec ->
      let neg x = LL.Unop (Ops.Not, (c x, prec)) in
      folds prec (neg 0.5) false
      && folds prec (neg 0.) true
      && folds prec (c 1.) true
      && folds prec (c 0.) false);
  let binary prec op x y = LL.Binop (op, (c x, prec), (c y, prec)) in
  p_all "half predicates read rounded operands"
    [
      (Ops.And, 1., 1e-8);
      (Ops.Or, 1e-8, 0.);
      (Ops.Relu_gate, 1e-8, 2.);
      (Ops.Satur01_gate, 0.9999, 2.);
      (Ops.Cmpne, 1e-8, 0.);
      (Ops.Cmplt, 1., 1.0001);
    ]
    ~f:(fun (op, x, y) -> folds Ops.half (binary Ops.half op x y) false);
  let stays prec cond =
    let code = if_at prec cond body in
    LL.equal (LL.simplify_llc [] code) code
  in
  p "double comparison stays when only single rounds the operands equal"
    (stays Ops.double (binary Ops.double Ops.Cmpeq 16777216. 16777217.));
  p "single subnormal truth stays on the device" (stays Ops.single (c 0x1p-140));
  (* gh-ocannl-3074: at an integer precision the device converts a constant guard before testing it,
     so fractional literals (+/-0.5) truncate to zero and must not fold to true, while ordinary
     integers and fractional floating literals still fold in one pass. *)
  let is_signed_int prec =
    match Ops.integer_range prec with Some (lo, _) -> Float.(lo < 0.) | None -> false
  in
  let int_guard_cases prec =
    let base = [ (0.5, false, false); (0., false, true); (1., true, true); (2., true, true) ] in
    if is_signed_int prec then (-0.5, false, false) :: (-1., true, true) :: base else base
  in
  List.iter Ops.integer_precs ~f:(fun prec ->
      let ps = Ops.prec_string prec in
      let cases = int_guard_cases prec in
      let n = List.length cases in
      let name = "flt_int_if_" ^ ps in
      let out = fresh_node ~dims:[| n |] ~prec:Ops.single name in
      let i = sym () in
      let lo k = c (Float.of_int (k + 1)) in
      let hi k = c (Float.of_int (k + 1 + n)) in
      let raw =
        List.mapi cases ~f:(fun k (value, _, _) ->
            seq (set out [| fixed k |] (lo k)) (if_at prec (c value) (set out [| fixed k |] (hi k))))
        |> List.reduce_exn ~f:seq
      in
      let simplified = LL.simplify_llc [] raw in
      let run suffix code =
        let run_name = name ^ suffix in
        let o =
          optimize_scoped ~requests:(Ll_test.stored out) ~name:run_name
            ~raw:(loop_n i n (set out [| iter i |] (tick i)))
            code
        in
        execute ~name:run_name o ~seed:[ (out, blank n) ] ~read:[ out ] |> List.hd_exn
      in
      let reference = run "_raw" raw in
      let got = run "_simplified" simplified in
      let expected =
        Array.of_list_mapi cases ~f:(fun k (_, taken, _) ->
            Float.of_int (k + 1 + if taken then n else 0))
      in
      p_all2 (name ^ ": as written matches worked values") reference expected ~f:Float.equal;
      p_all2 (name ^ ": simplified matches as written") got reference ~f:Float.equal;
      p (name ^ ": stable on second pass") (LL.equal simplified (LL.simplify_llc [] simplified));
      p_all (name ^ ": one-pass fold matches integer-guard rule") ((1.5, true, false) :: cases)
        ~f:(fun (value, taken, should_fold) ->
          if should_fold then folds prec (c value) taken else stays prec (c value)));
  p_all "out-of-range bare If conditions raise Unrepresentable_integer_constant"
    [ (Ops.byte, 300.); (Ops.uint32, -1.) ]
    ~f:(fun (prec, value) ->
      match LL.simplify_llc [] (if_at prec (c value) body) with
      | exception
          LL.Unrepresentable_integer_constant { tn = None; scope = None; prec = p; value = v } ->
          Ops.equal_prec p prec && Float.equal v value
      | _ -> false);
  p_all "fractional float If literals still fold in one pass" [ Ops.half; Ops.single; Ops.double ]
    ~f:(fun prec -> folds prec (c 0.5) true && folds prec (c (-0.5)) true)

(* gh-ocannl-3086: a bare Constant Where condition shares [literal_truth] with [If] guards so
   non-integral float literals (0.5) and narrow literals that round to zero (half 1e-8) fold in one
   pass while retaining every [preserves_where_fold] safeguard and the replaced [Where]'s
   annotation. *)
let case_where_literal_condition () =
  let count_where (llc : LL.t) =
    count_scalar ~f:(function LL.Ternop (Ops.Where, _, _, _) -> true | _ -> false) llc
  in
  let check_exec ~name ~prec ~value ~taken ~folds =
    let i = sym () in
    let at = [| iter i |] in
    let out = fresh_node ~prec:Ops.single name in
    let lo = tick i and hi = add (tick i) (c 4.) in
    run_literal_truth_twin ~label:name ~prec ~value ~out
      ~raw_carrier:(loop_n i dim (set out at lo))
      ~program:(fun cond ->
        loop_n i dim
          (set out at (LL.Ternop (Ops.Where, (cond, prec), (hi, Ops.single), (lo, Ops.single)))))
      ~taken
      ~inspect:(fun simplified ->
        p
          (name ^ if folds then ": folds Where in one pass" else ": keeps Where unfolded")
          (count_where simplified = if folds then 0 else 1))
      ()
  in
  check_exec ~name:"flt_where_half_tiny" ~prec:Ops.half ~value:1e-8 ~taken:false ~folds:true;
  check_exec ~name:"flt_where_half_05" ~prec:Ops.half ~value:0.5 ~taken:true ~folds:true;
  check_exec ~name:"flt_where_single_05" ~prec:Ops.single ~value:0.5 ~taken:true ~folds:true;
  check_exec ~name:"flt_where_double_05" ~prec:Ops.double ~value:0.5 ~taken:true ~folds:true;
  check_exec ~name:"flt_where_int32_05" ~prec:Ops.int32 ~value:0.5 ~taken:false ~folds:false;
  check_exec ~name:"flt_where_int32_0" ~prec:Ops.int32 ~value:0. ~taken:false ~folds:true;
  check_exec ~name:"flt_where_int32_1" ~prec:Ops.int32 ~value:1. ~taken:true ~folds:true;
  check_exec ~name:"flt_where_int32_m1" ~prec:Ops.int32 ~value:(-1.) ~taken:true ~folds:true;
  let i = sym () in
  let at = [| iter i |] in
  let f_x = fresh_node ~prec:Ops.single "flt_wc_fx"
  and f_y = fresh_node ~prec:Ops.single "flt_wc_fy"
  and f_out = fresh_node ~prec:Ops.single "flt_wc_fout"
  and h_y = fresh_node ~prec:Ops.half "flt_wc_hy"
  and h_out = fresh_node ~prec:Ops.half "flt_wc_hout"
  and i_x = fresh_node ~prec:Ops.int32 "flt_wc_ix"
  and i_y = fresh_node ~prec:Ops.int32 "flt_wc_iy"
  and i_out = fresh_node ~prec:Ops.int32 "flt_wc_iout"
  and d_y = fresh_node ~prec:Ops.double "flt_wc_dy"
  and d_out = fresh_node ~prec:Ops.double "flt_wc_dout" in
  let stays_unfolded code =
    let s1 = LL.simplify_llc [] code in
    count_where s1 = 1 && LL.equal s1 code && LL.equal s1 (LL.simplify_llc [] s1)
  in
  p "single subnormal Where condition stays unfolded"
    (stays_unfolded
       (loop_n i dim
          (set f_out at
             (LL.Ternop
                ( Ops.Where,
                  (c 0x1p-140, Ops.single),
                  (get f_x at, Ops.single),
                  (get f_y at, Ops.single) )))));
  p "preserves_where_fold refuses bare 0.5 when dropped arm carries RNG pin"
    (stays_unfolded
       (loop_n i dim
          (set h_out at
             (LL.Ternop
                (Ops.Where, (c 0.5, Ops.half), (get h_y at, Ops.half), (rng_draw, Ops.uint4x32))))));
  p "preserves_where_fold refuses bare 0.5 when kept arm is C-int typed and dropped arm is not"
    (stays_unfolded
       (loop_n i dim
          (set f_out at
             (LL.Ternop
                ( Ops.Where,
                  (c 0.5, Ops.single),
                  (binop_own Ops.Cmplt (get f_x at) (get f_y at), Ops.single),
                  (get f_y at, Ops.single) )))));
  p "preserves_where_fold refuses bare 0.5 when dropped arm is float_valued in int32 store"
    (stays_unfolded
       (loop_n i dim
          (set i_out at
             (LL.Ternop
                ( Ops.Where,
                  (c 0.5, Ops.single),
                  (get i_x at, Ops.int32),
                  (LL.Unop (Ops.Sin, (get i_y at, Ops.int32)), Ops.int32) )))));
  p "preserves_where_fold refuses bare 0.5 when kept INFINITY is float-typed"
    (stays_unfolded
       (loop_n i dim
          (set d_out at
             (LL.Ternop
                ( Ops.Where,
                  (c 0.5, Ops.double),
                  (c Float.infinity, Ops.double),
                  (get d_y at, Ops.double) )))));
  let nested_ann =
    LL.simplify_llc []
      (loop_n i dim
         (set f_out at
            (LL.Ternop
               ( Ops.Where,
                 ( LL.Ternop
                     ( Ops.Where,
                       (c 0.5, Ops.single),
                       (get f_x at, Ops.single),
                       (get f_y at, Ops.single) ),
                   Ops.double ),
                 (get f_x at, Ops.single),
                 (get f_y at, Ops.single) ))))
  in
  p "folded bare-constant Where keeps its own annotation for heterogeneous consumers"
    (match find_set_rhs ~target:f_out nested_ann with
    | Some (LL.Ternop (Ops.Where, (LL.Get (tn, _), prec), _, _)) ->
        Tn.equal tn f_x && Ops.equal_prec prec Ops.double
        && LL.equal nested_ann (LL.simplify_llc [] nested_ann)
    | _ -> false);
  p_all "ordinary integer and float 0/1 Where literals fold in one pass"
    [ Ops.half; Ops.single; Ops.double ] ~f:(fun prec ->
      let check v want_x =
        let s1 =
          LL.simplify_llc []
            (loop_n i dim
               (set f_out at
                  (LL.Ternop
                     (Ops.Where, (c v, prec), (get f_x at, Ops.single), (get f_y at, Ops.single)))))
        in
        count_where s1 = 0
        && LL.equal s1 (LL.simplify_llc [] s1)
        &&
        match find_set_rhs ~target:f_out s1 with
        | Some (LL.Get (tn, _)) -> Tn.equal tn (if want_x then f_x else f_y)
        | _ -> false
      in
      check 0. false && check 1. true);
  let b_cmp = fresh_node ~prec:Ops.int32 "flt_wc_bcmp" in
  Tn.propose_bounds ~what:"fold_llc_types" b_cmp (Ir.Interval.of_int_range 0 3);
  let cmp_folded =
    LL.simplify_llc []
      (loop_n i dim
         (set f_out at
            (LL.Ternop
               ( Ops.Where,
                 (LL.Binop (Ops.Cmplt, (get b_cmp at, Ops.int32), (c 10., Ops.int32)), Ops.int32),
                 (get f_x at, Ops.single),
                 (get f_y at, Ops.single) ))))
  in
  p "interval-decided comparison Where folds in one pass and settles bounds"
    (count_where cmp_folded = 0
    && LL.equal cmp_folded (LL.simplify_llc [] cmp_folded)
    &&
    match (find_set_rhs ~target:f_out cmp_folded, b_cmp.Tn.bounds) with
    | Some (LL.Get (tn, _)), Tn.Bounds_settled _ -> Tn.equal tn f_x
    | _ -> false);
  let b_get = fresh_node ~prec:Ops.int32 "flt_wc_bget" in
  Tn.propose_bounds ~what:"fold_llc_types" b_get (Ir.Interval.of_int_range 1 3);
  let get_folded =
    LL.simplify_llc []
      (loop_n i dim
         (set f_out at
            (LL.Ternop
               ( Ops.Where,
                 (get b_get at, Ops.int32),
                 (get f_x at, Ops.single),
                 (get f_y at, Ops.single) ))))
  in
  p "interval-decided Get Where folds in one pass and settles bounds"
    (count_where get_folded = 0
    && LL.equal get_folded (LL.simplify_llc [] get_folded)
    &&
    match (find_set_rhs ~target:f_out get_folded, b_get.Tn.bounds) with
    | Some (LL.Get (tn, _)), Tn.Bounds_settled _ -> Tn.equal tn f_x
    | _ -> false);
  (* Selected comparison arms must revisit under the enclosing slot's [preserve_c_type]: a direct
     store folds [Where(0.5, 1 < 2, 2 < 1)] to [Constant 1.] in one pass, while an enclosing [Div]
     keeps the selected comparison unfolded so C integer division is preserved. *)
  let cmp_sel_out = fresh_node ~prec:Ops.single "flt_where_cmp_sel" in
  let cmp_sel_raw =
    loop_n i dim
      (set cmp_sel_out at
         (where_own (c 0.5) (binop_own Ops.Cmplt (c 1.) (c 2.)) (binop_own Ops.Cmplt (c 2.) (c 1.))))
  in
  let cmp_sel_simp = LL.simplify_llc [] cmp_sel_raw in
  let run_cmp_sel suffix code =
    let name = "flt_where_cmp_sel" ^ suffix in
    let o =
      optimize_scoped ~requests:(Ll_test.stored cmp_sel_out) ~name
        ~raw:(loop_n i dim (set cmp_sel_out at (c 0.)))
        code
    in
    execute ~name o ~seed:[ (cmp_sel_out, blank dim) ] ~read:[ cmp_sel_out ] |> List.hd_exn
  in
  let cmp_sel_ref = run_cmp_sel "_raw" cmp_sel_raw in
  let cmp_sel_got = run_cmp_sel "_simplified" cmp_sel_simp in
  p_all2 "flt_where_cmp_sel: as written matches worked values" cmp_sel_ref
    (Array.create ~len:dim 1.) ~f:Float.equal;
  p_all2 "flt_where_cmp_sel: simplified matches as written" cmp_sel_got cmp_sel_ref ~f:Float.equal;
  p "flt_where_cmp_sel: folds Where and selected comparison in one pass"
    (count_where cmp_sel_simp = 0
    && count_scalar ~f:is_cmplt cmp_sel_simp = 0
    &&
    match find_set_rhs ~target:cmp_sel_out cmp_sel_simp with
    | Some (LL.Constant v) -> Float.equal v 1.
    | _ -> false);
  p "flt_where_cmp_sel: stable on second pass"
    (LL.equal cmp_sel_simp (LL.simplify_llc [] cmp_sel_simp));
  let f_z = fresh_node ~prec:Ops.single "flt_wc_fz" in
  let cmp_div_simp =
    LL.simplify_llc []
      (loop_n i dim
         (set f_out at
            (binop_own Ops.Div
               (where_own (c 0.5)
                  (binop_own Ops.Cmplt (c 1.) (c 2.))
                  (binop_own Ops.Cmplt (c 2.) (c 1.)))
               (add_own
                  (binop_own Ops.Cmplt (get f_x at) (get f_z at))
                  (binop_own Ops.Cmplt (get f_y at) (get f_z at))))))
  in
  p "Where selecting a comparison under Div folds Where but keeps C-int comparison in one pass"
    (count_where cmp_div_simp = 0
    && count_scalar ~f:is_cmplt cmp_div_simp = 3
    && LL.equal cmp_div_simp (LL.simplify_llc [] cmp_div_simp));
  p "out-of-range bare byte Where condition still raises Unrepresentable_integer_constant"
    (match
       LL.simplify_llc []
         (loop_n i dim
            (set f_out at
               (LL.Ternop
                  (Ops.Where, (c 300., Ops.byte), (get f_x at, Ops.single), (get f_y at, Ops.single)))))
     with
    | exception LL.Unrepresentable_integer_constant { tn; scope = None; prec; value } ->
        Option.equal Tn.equal tn (Some f_out)
        && Ops.equal_prec prec Ops.byte && Float.equal value 300.
    | _ -> false);
  let refused_fp16 code =
    match LL.simplify_llc [] code with
    | exception Utils.User_error msg -> String.is_substring msg ~substring:"is too big for FP16"
    | _ -> false
  in
  p_all "fp16-cutoff bare half Where condition in half store is still refused" [ 70000.; 16380. ]
    ~f:(fun v ->
      refused_fp16
        (loop_n i dim
           (set h_out at
              (LL.Ternop (Ops.Where, (c v, Ops.half), (get h_y at, Ops.half), (c 0., Ops.half))))));
  let wide_half_cond =
    LL.simplify_llc []
      (loop_n i dim
         (set f_out at
            (LL.Ternop
               (Ops.Where, (c 70000., Ops.half), (get f_x at, Ops.single), (get f_y at, Ops.single)))))
  in
  p "bare half 70000 Where condition in single store folds in one pass"
    (count_where wide_half_cond = 0
    && LL.equal wide_half_cond (LL.simplify_llc [] wide_half_cond)
    &&
    match find_set_rhs ~target:f_out wide_half_cond with
    | Some (LL.Get (tn, _)) -> Tn.equal tn f_x
    | _ -> false)

let case_precision_agreement () =
  let sx = [| 1.; 2.; 3.; 4. |] and sy = [| 5.; 6.; 7.; 8. |] in
  let expected =
    Array.mapi sx ~f:(fun i x -> if i = 0 && String.equal backend_name "metal" then sy.(i) else x)
  in
  (* Plain reads let the outer Where fold. A subtraction tests it directly, while a comparison can
     already disappear in try_interval_fold before Where sees it. *)
  let check name label guard =
    check_differential ~label ~name ~prec:Ops.single ~seed_vals:(sx, sy, sx) ~expected
      ~check_opt:(fun ~target o ->
        p (label ^ ": selection survives")
          (match find_set_rhs ~target o.LL.llc with
          | Some (LL.Ternop (Ops.Where, (_, prec), _, _)) -> Ops.equal_prec prec Ops.double
          | _ -> false))
      ~make_rhs:(fun i x y _ ->
        let e = (embed_idx (aff [ (1, i) ] 16777217), Ops.double) in
        let limit = (c 16777216., Ops.double) in
        LL.Ternop (Ops.Where, (guard e limit, Ops.double), (x, Ops.single), (y, Ops.single)))
      ()
  in
  check "flt_f32_where_sub" "single Where with double difference" (fun e limit ->
      LL.Binop (Ops.Sub, e, limit));
  check "flt_f32_where_lt" "single Where with double comparison" (fun e limit ->
      LL.Binop (Ops.Cmplt, limit, e));
  let i = sym () in
  let at = [| iter i |] in
  let out = fresh_node ~prec:Ops.double "flt_agree_out" in
  let bounded label lo hi =
    let tn = fresh_node ~prec:Ops.int32 label in
    Tn.propose_bounds ~what:"fold_llc_types" tn (Ir.Interval.of_int_range lo hi);
    tn
  in
  let a = bounded "flt_large" 16777217 16777221 in
  let b = bounded "flt_small" 1 3 in
  let simplify rhs = LL.simplify_llc [] (loop_n i dim (set out at rhs)) in
  let declined = simplify (binop_own Ops.Cmplt (c 5.) (get a at)) in
  p "single cannot prove the double comparison: bounds remain proposed"
    (count_scalar ~f:is_cmplt declined = 1
    && LL.equal declined (LL.simplify_llc [] declined)
    && match a.Tn.bounds with Tn.Bounds_proposed _ -> true | _ -> false);
  (* Or is proved by a alone in double. At single a is outside the exact integer range, so only b
     proves it. Both become dependencies of the folded literal. *)
  let folded = simplify (binop_own Ops.Or (get a at) (get b at)) in
  p "unanimous double Or folds and settles both proofs"
    (match (find_set_rhs ~target:out folded, a.Tn.bounds, b.Tn.bounds) with
    | Some (LL.Constant 1.), Tn.Bounds_settled _, Tn.Bounds_settled _ ->
        LL.equal folded (LL.simplify_llc [] folded)
    | _ -> false)

(* Metal compares the double guard in float. At offset 2^24 both iterations pass it, so only the
   inner guard keeps cell 1 untouched. One step lower the outer guard alone pins i to zero, even in
   float. *)
let case_guard_narrowing () =
  let check name prec offset ~pins =
    let i = sym () in
    let out = fresh_node ~dims:[| 2 |] ~prec:Ops.single name in
    let guard = cmp_at prec Ops.Cmpeq (embed_idx (aff [ (1, i) ] offset)) (ic offset) in
    let guarded body = loop_n i 2 (if_at prec guard body) in
    let store = set out [| iter i |] (tick i) in
    let raw = guarded (if_idx (lt (embed i) (ic 1)) store) in
    let simplified = LL.simplify_llc [] raw in
    let run suffix code =
      let name = name ^ suffix in
      let o = optimize_scoped ~requests:(Ll_test.stored out) ~name ~raw code in
      execute ~name o ~seed:[ (out, blank 2) ] ~read:[ out ] |> List.hd_exn
    in
    let reference = run "_raw" raw in
    let got = run "_simplified" simplified in
    p_all2 (name ^ ": as written matches worked values") reference [| 1.; sentinel |] ~f:Float.equal;
    p_all2 (name ^ ": simplified matches as written") got reference ~f:Float.equal;
    p
      (name ^ ": inner guard erased exactly for a pin")
      (count_if_stmts simplified = if pins then 1 else 2);
    (* Ask the parallel-store check about a single shared cell under the outer guard alone. Never
       launch the potentially conflicting stores. *)
    let slot = (`Grid, 0) in
    let conflict =
      LL.unseparated_thread_write ~active:[ slot ]
        ~thread:(fun _ -> Some slot)
        ~deferred:(Fn.const false) ~storage:(Fn.const `Device)
        (guarded (set out [| fixed 0 |] (tick i)))
    in
    p
      (name ^ ": only a pin separates writes to one cell")
      (Bool.equal (Option.is_none conflict) pins)
  in
  check "flt_double_exact" Ops.double 16777215 ~pins:true;
  check "flt_single_rounded" Ops.single 16777216 ~pins:false;
  check "flt_double_rounded" Ops.double 16777216 ~pins:false

let case_try_interval_fold_rng_and_bounds () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int (i + 1) *. 0x1p-13) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 5)) in
  let cancel x y term = add_own (binop_own Ops.Sub (add_own x (add_own y term)) x) y in
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.narrow_compute_f32 = true; fp16_arithmetic = Ir.Numerics.Fp16_auto })
    (fun () ->
      check_differential ~label:"half And (0, draw) keeps RNG pin" ~name:"flt_h_and0_draw"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half And (0, draw) keeps RNG pin")
        ~make_rhs:(fun _ x y _ -> cancel x y (binop_own Ops.And (ic 0) rng_draw))
        ();
      check_differential ~label:"half Or (1, draw) - 1 keeps RNG pin" ~name:"flt_h_or1_draw"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half Or (1, draw) - 1 keeps RNG pin")
        ~make_rhs:(fun _ x y _ ->
          cancel x y (binop_own Ops.Sub (binop_own Ops.Or (ic 1) rng_draw) (c 1.)))
        ());
  (* Truth-only isolation: direct store [h_out[i] = Or (1, draw)] has [preserve_c_type = false], so
     only [try_interval_fold]'s [mentions_rng_conversion] guard stops it from folding to [1.]. *)
  let s = sym () in
  let at = [| iter s |] in
  let h_out = fresh_node ~prec:Ops.half "flt_ival_truth_hout" in
  let truth_only_or = loop_n s dim (set h_out at (binop_own Ops.Or (ic 1) rng_draw)) in
  let s1 = LL.simplify_llc [] truth_only_or in
  let s2 = LL.simplify_llc [] s1 in
  p "try_interval_fold truth-only Or (1, draw): retains mentions_rng_conversion"
    (has_rng_conversion s1);
  p "try_interval_fold truth-only Or (1, draw): simplify_llc is idempotent" (LL.equal s1 s2);
  let truth_only_and = loop_n s dim (set h_out at (binop_own Ops.And (ic 0) rng_draw)) in
  let a1 = LL.simplify_llc [] truth_only_and in
  let a2 = LL.simplify_llc [] a1 in
  p "try_interval_fold truth-only And (0, draw): retains mentions_rng_conversion"
    (has_rng_conversion a1);
  p "try_interval_fold truth-only And (0, draw): simplify_llc is idempotent" (LL.equal a1 a2);
  (* Non-settlement of proposed bounds when [try_interval_fold] declines (both RNG and C-type
     refusals), contrasted with settlement on a safe consuming fold. [b_rng] is read directly by
     [Or] (with positive bounds [1, 3] deciding [Or] true without any inner comparison child) so
     only [Or]'s own [try_interval_fold] could consume its bounds. *)
  let b_rng = fresh_node ~prec:Ops.int32 "flt_bounds_rng" in
  Tn.propose_bounds ~what:"fold_llc_types" b_rng (Ir.Interval.of_int_range 1 3);
  let _ =
    LL.simplify_llc [] (loop_n s dim (set h_out at (binop_own Ops.Or (get b_rng at) rng_draw)))
  in
  p "try_interval_fold declined by RNG guard: bounds remain Bounds_proposed"
    (match b_rng.Tn.bounds with Tn.Bounds_proposed _ -> true | _ -> false);
  let b_rng_ok = fresh_node ~prec:Ops.int32 "flt_bounds_rng_ok" in
  let h_other = fresh_node ~prec:Ops.half "flt_bounds_hother" in
  Tn.propose_bounds ~what:"fold_llc_types" b_rng_ok (Ir.Interval.of_int_range 1 3);
  let _ =
    LL.simplify_llc []
      (loop_n s dim (set h_out at (binop_own Ops.Or (get b_rng_ok at) (get h_other at))))
  in
  p "try_interval_fold draw-free Or with [1, 3] bounds: settles bounds"
    (match b_rng_ok.Tn.bounds with Tn.Bounds_settled _ -> true | _ -> false);
  let b_ctype = fresh_node ~prec:Ops.int32 "flt_bounds_ctype" in
  Tn.propose_bounds ~what:"fold_llc_types" b_ctype (Ir.Interval.of_int_range 0 3);
  let f_x = fresh_node ~prec:Ops.single "flt_bounds_fx"
  and f_y = fresh_node ~prec:Ops.single "flt_bounds_fy"
  and f_z = fresh_node ~prec:Ops.single "flt_bounds_fz"
  and f_out = fresh_node ~prec:Ops.single "flt_bounds_fout" in
  let _ =
    LL.simplify_llc []
      (loop_n s dim
         (set f_out at
            (binop_own Ops.Div
               (binop_own Ops.Cmplt (get b_ctype at) (ic 10))
               (add_own
                  (binop_own Ops.Cmplt (get f_x at) (get f_z at))
                  (binop_own Ops.Cmplt (get f_y at) (get f_z at))))))
  in
  p "try_interval_fold declined by preserve_c_type guard: bounds remain Bounds_proposed"
    (match b_ctype.Tn.bounds with Tn.Bounds_proposed _ -> true | _ -> false);
  let b_ok = fresh_node ~prec:Ops.int32 "flt_bounds_settled" in
  Tn.propose_bounds ~what:"fold_llc_types" b_ok (Ir.Interval.of_int_range 0 3);
  let folded_b =
    LL.simplify_llc [] (loop_n s dim (set f_out at (binop_own Ops.Cmplt (get b_ok at) (ic 10))))
  in
  p "try_interval_fold safe fold: folds comparison and settles bounds"
    (count_scalar ~f:is_cmplt folded_b = 0
    && match b_ok.Tn.bounds with Tn.Bounds_settled _ -> true | _ -> false)

let case_arg1_arg2_projections () =
  let sx = Array.init dim ~f:(fun i -> Float.of_int (i + 1)) in
  let sy = Array.init dim ~f:(fun i -> Float.of_int (i + 1) *. 0x1p-13) in
  let sz = Array.init dim ~f:(fun i -> Float.of_int (i + 5)) in
  let cancel x y sel = add_own (binop_own Ops.Sub (add_own x sel) x) y in
  let arg1_draw kept = LL.Binop (Ops.Arg1, (kept, Ops.half), (rng_draw, Ops.uint4x32)) in
  let arg2_draw kept = LL.Binop (Ops.Arg2, (rng_draw, Ops.uint4x32), (kept, Ops.half)) in
  Test_utils.with_policy
    (fun pol ->
      { pol with Ir.Numerics.narrow_compute_f32 = true; fp16_arithmetic = Ir.Numerics.Fp16_auto })
    (fun () ->
      (* 1. Direct routine ([virtual_walk_scalar] + [fold_llc]). *)
      check_differential ~label:"half Arg1 (y, draw) keeps RNG pin" ~name:"flt_h_arg1_draw"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half Arg1 (y, draw) keeps RNG pin")
        ~make_rhs:(fun _ x y _ -> cancel x y (arg1_draw y))
        ();
      check_differential ~label:"half Arg2 (draw, y) keeps RNG pin" ~name:"flt_h_arg2_draw"
        ~prec:Ops.half ~seed_vals:(sx, sy, sz) ~expected:sy
        ~check_opt:(check_half_pin "half Arg2 (draw, y) keeps RNG pin")
        ~make_rhs:(fun _ x y _ -> cancel x y (arg2_draw y))
        ();
      (* 2. Two-routine deferred/replayed lineage (exercises [close_replay_scalar]
         independently). *)
      let check_deferred ~tag ~label ~make_proj =
        let build pfx =
          let x = fresh_node ~prec:Ops.half (pfx ^ "_x")
          and y = fresh_node ~prec:Ops.half (pfx ^ "_y")
          and v = fresh_node ~prec:Ops.half (pfx ^ "_v")
          and out = fresh_node ~prec:Ops.half (pfx ^ "_out") in
          let s1 = sym () and s2 = sym () in
          let llc_a =
            loop_n s1 dim
              (set v
                 [| iter s1 |]
                 (cancel
                    (get x [| iter s1 |])
                    (get y [| iter s1 |])
                    (make_proj (get y [| iter s1 |]))))
          in
          let llc_b = loop_n s2 dim (set out [| iter s2 |] (get v [| iter s2 |])) in
          (x, y, v, out, llc_a, llc_b)
        in
        let x, y, v, out, llc_a, llc_b = build tag in
        let ctx = LL.empty_optimize_ctx () in
        let o_a, o_a_next =
          optimize_chain
            ~requests:(Ll_test.stored x @ Ll_test.stored y)
            ctx ~name:(tag ^ "_a") llc_a
        in
        p (label ^ ": routine A defers v") (known_virtual o_a v);
        p
          (label ^ ": stored template retains mentions_rng_conversion")
          (Option.value
             (template_count o_a.LL.optimize_ctx v ~f:LL.mentions_rng_conversion)
             ~default:0
          > 0);
        let o_b = optimize_in ~requests:(Ll_test.stored out) o_a_next ~name:(tag ^ "_b") llc_b in
        check_half_pin label ~target:out o_b;
        let got =
          execute ~name:(tag ^ "_b") o_b ~seed:[ (x, sx); (y, sy); (out, blank dim) ] ~read:[ out ]
          |> List.hd_exn
        in
        let xm, ym, vm, outm, llc_am, llc_bm = build (tag ^ "m") in
        let ctx_m = LL.empty_optimize_ctx () in
        let o_am, o_am_next =
          optimize_chain
            ~requests:(List.concat_map [ xm; ym; vm ] ~f:Ll_test.stored)
            ctx_m ~name:(tag ^ "m_a") llc_am
        in
        let o_bm =
          optimize_in ~requests:(Ll_test.stored outm) o_am_next ~name:(tag ^ "m_b") llc_bm
        in
        let after_am = run ~name:(tag ^ "m_a") o_am ~seed:[ (xm, sx); (ym, sy) ] in
        let got_m =
          execute ~ctx:after_am ~name:(tag ^ "m_b") o_bm ~seed:[ (outm, blank dim) ] ~read:[ outm ]
          |> List.hd_exn
        in
        p_all2 (label ^ ": deferred agrees with materialized") got got_m ~f:Float.equal;
        p_all2 (label ^ ": deferred matches worked values") got sy ~f:Float.equal
      in
      check_deferred ~tag:"flt_h_def_arg1" ~label:"half deferred Arg1 (y, draw)"
        ~make_proj:arg1_draw;
      check_deferred ~tag:"flt_h_def_arg2" ~label:"half deferred Arg2 (draw, y)"
        ~make_proj:arg2_draw;
      (* 3. Discarded draw reading a buffer: closed witness drops the dead buffer read so
         [dead_seed] is absent from inputs and unseeded at execution while the pin survives. *)
      let x = fresh_node ~prec:Ops.half "flt_dead_x"
      and y = fresh_node ~prec:Ops.half "flt_dead_y"
      and dead_seed = fresh_node ~prec:Ops.uint4x32 "flt_dead_seed"
      and out = fresh_node ~prec:Ops.half "flt_dead_out" in
      let s = sym () in
      let at = [| iter s |] in
      let dead_draw = LL.Unop (Ops.Uint4x32_to_prec_uniform1, (get dead_seed at, Ops.uint4x32)) in
      let llc_dead =
        loop_n s dim
          (set out at
             (cancel (get x at) (get y at)
                (LL.Binop (Ops.Arg1, (get y at, Ops.half), (dead_draw, Ops.uint4x32)))))
      in
      let o_dead =
        optimize
          ~requests:(List.concat_map [ x; y; out ] ~f:Ll_test.stored)
          ~name:"flt_h_arg1_dead_seed" llc_dead
      in
      p "half Arg1 with dead buffer draw: dead_seed absent from inputs"
        (not (Set.mem (inputs o_dead) dead_seed));
      check_half_pin "half Arg1 with dead buffer draw" ~target:out o_dead;
      let got_dead =
        execute ~name:"flt_h_arg1_dead_seed" o_dead
          ~seed:[ (x, sx); (y, sy); (out, blank dim) ]
          ~read:[ out ]
        |> List.hd_exn
      in
      p_all2 "half Arg1 with dead buffer draw: executes without dead_seed and matches worked values"
        got_dead sy ~f:Float.equal);
  (* 4. Direct [simplify_llc] controls isolating [fold_llc]'s [Arg1]/[Arg2] arms and positive
     controls for ordinary and already-pinned projections. *)
  let s = sym () in
  let at = [| iter s |] in
  let h_y = fresh_node ~prec:Ops.half "flt_simp_hy"
  and h_z = fresh_node ~prec:Ops.half "flt_simp_hz"
  and h_out = fresh_node ~prec:Ops.half "flt_simp_hout" in
  let check_simp label llc pred =
    let s1 = LL.simplify_llc [] llc in
    let s2 = LL.simplify_llc [] s1 in
    p (label ^ ": expected shape") (pred s1);
    p (label ^ ": simplify_llc is idempotent") (LL.equal s1 s2)
  in
  check_simp "simplify_llc Arg1 (y, draw)"
    (loop_n s dim (set h_out at (arg1_draw (get h_y at))))
    (fun llc -> has_rng_conversion llc && count_scalar ~f:is_projection llc = 1);
  check_simp "simplify_llc Arg2 (draw, y)"
    (loop_n s dim (set h_out at (arg2_draw (get h_y at))))
    (fun llc -> has_rng_conversion llc && count_scalar ~f:is_projection llc = 1);
  check_simp "simplify_llc ordinary Arg1 (y, z) strips"
    (loop_n s dim
       (set h_out at (LL.Binop (Ops.Arg1, (get h_y at, Ops.half), (get h_z at, Ops.half)))))
    (fun llc -> count_scalar ~f:is_projection llc = 0);
  check_simp "simplify_llc already-pinned Arg1 (draw, draw) strips"
    (loop_n s dim
       (set h_out at (LL.Binop (Ops.Arg1, (rng_draw, Ops.uint4x32), (rng_draw, Ops.uint4x32)))))
    (fun llc -> has_rng_conversion llc && count_scalar ~f:is_projection llc = 0)

let case_cc_tanh () =
  let module Generated = Test_utils.Generated in
  let open Ocannl.Operation.DSL_modules in
  let inputs = [| -100.; -0.5; -1e-5; 1e-5; 0.5; 100. |] in
  let run ~name ~prec =
    let x =
      NTDSL.init ~mutable_:true ~l:"input" ~prec ~o:[ Array.length inputs ] ~f:(fun _ -> 0.) ()
    in
    let y = NTDSL.O.tanh x in
    let ctx, routine =
      Context.compile ~name (Context.cpu ()) (Ocannl.Train.forward y) Ocannl.Train.IDX.empty
    in
    let ctx = Context.run (Context.set_values ctx x.value inputs) routine in
    let values = Context.get_values ctx y.value in
    Context.release ctx;
    (values, Generated.main_logic (Generated.read name))
  in
  let output_debug_files = Utils.settings.output_debug_files_in_build_directory in
  if String.equal backend_name "cc" then (
    Utils.settings.output_debug_files_in_build_directory <- true;
    Generated.init ~backend_name);
  let double = lazy (run ~name:"flt_cc_tanh_double" ~prec:Ops.double) in
  in_leg ~leg:cc_leg "cc double tensor tanh agrees with host within two double ulps" (fun claim ->
      let got, _ = Lazy.force double in
      let step = Stdlib.Float.next_after in
      let twice_toward x dir = step (step x dir) dir in
      p_all2 claim got inputs ~f:(fun actual input ->
          let want = Stdlib.tanh input in
          let lower = twice_toward want Float.neg_infinity in
          let upper = twice_toward want Float.infinity in
          Stdio.eprintf "(not part of the golden) cc tanh(%h) = %h, host = %h\n" input actual want;
          Float.(lower <= actual && actual <= upper)));
  in_leg ~leg:cc_leg "cc double tensor emits tanh" (fun claim ->
      let _, source = Lazy.force double in
      p claim (String.is_substring source ~substring:"tanh("));
  List.iter
    [ ("single", Ops.single); ("half", Ops.half); ("bfloat16", Ops.bfloat16) ]
    ~f:(fun (label, prec) ->
      in_leg ~leg:cc_leg
        ("cc " ^ label ^ " tensor emits tanhf")
        (fun claim ->
          let _, source = run ~name:("flt_cc_tanh_" ^ label) ~prec in
          p claim (String.is_substring source ~substring:"tanhf(")));
  Utils.settings.output_debug_files_in_build_directory <- output_debug_files

let () =
  case_cc_tanh ();
  case_fp_algebra_int32_float_valued ();
  case_fp_algebra_half_rng_and_eval ();
  case_binop_const_and_interval_c_type ();
  case_try_interval_fold_rng_and_bounds ();
  case_arg1_arg2_projections ();
  case_precision_agreement ();
  case_guard_narrowing ();
  case_constant_unop ();
  case_literal_truth ();
  case_where_literal_condition ()
