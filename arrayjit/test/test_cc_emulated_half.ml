(* Exercises emitted cc kernels compiled with [-U__FLT16_MAX__], so [HAS_NATIVE_FLOAT16] is 0 and
   [HALF_T] is [uint16_t] (gh-ocannl-2868).

   Every host box in the fleet has a C compiler that defines [__FLT16_MAX__], so ordinary cc runs
   select native [_Float16] and never execute the emulated [uint16_t] code paths in emitted kernels
   -- in particular [Cc_backend.CC_syntax_config.condition_decodes_to_single (Half_prec _)], which
   decodes [half] conditions in [Where], [If], and short-circuiting arm guards so [-0.0] ([0x8000])
   tests false rather than non-zero.

   The dune rule launches this executable with [--ocannl_cc_backend_probe_cache=false] and
   [--ocannl_cc_backend_compiler_command="%{ocaml-config:c_compiler} -U__FLT16_MAX__"] (both are
   process-lifetime settings), so [Context.cpu ()] runs the full production probe, codegen, compile,
   link, and execution pipeline under the emulated compiler. *)
open Base
open Verdict.Claims
module B = Ll_builders
module Cc = Context.Cc_backend
module LL = Ir.Low_level
module Ops = Ir.Ops

let same_float_bits a b =
  (Float.is_nan a && Float.is_nan b) || Int64.equal (Int64.bits_of_float a) (Int64.bits_of_float b)

let with_policy f body =
  let saved = Ir.Numerics.get () in
  Exn.protect
    ~finally:(fun () -> Ir.Numerics.set_policy saved)
    ~f:(fun () ->
      Ir.Numerics.set_policy (f saved);
      body ())

let optimize ~name llc =
  LL.optimize (LL.empty_optimize_ctx ()) ~unoptim_ll_source:None ~ll_source:None ~name [] llc

let run_optimized ~name ~seed ~read opt =
  let root = Context.cpu () in
  Exn.protect
    ~finally:(fun () -> Context.release root)
    ~f:(fun () ->
      let lowering = Context.lowering_as_written ~name opt in
      let code = Context.compile_lowered ~lowered_transform:(fun o -> [ o ]) root lowering in
      let linked, routine = Context.link code in
      let current = ref linked in
      Exn.protect
        ~finally:(fun () -> Context.release !current)
        ~f:(fun () ->
          List.iter seed ~f:(fun (tn, vals) -> current := Context.set_values !current tn vals);
          current := Context.run !current routine;
          List.map read ~f:(Context.get_values !current)))

let run_kernel ~name ~seed ~read llc = run_optimized ~name ~seed ~read (optimize ~name llc)

let check_values ~label ~got ~want =
  Array.iteri want ~f:(fun i w ->
      let g = got.(i) in
      if not (same_float_bits g w) then
        Stdio.eprintf "(not part of the golden) %s[%d]: got %h, want %h\n%!" label i g w);
  p_all2 label got want ~f:same_float_bits

let run_where_case ~first_id ~name ~cond_prec ~arm_prec ~cond_vals ~then_vals ~else_vals ~label =
  let n = Array.length cond_vals in
  let cond_node = (B.node_factory ~prec:cond_prec ~first_id ~dims:[| n |] ()) (name ^ "_cond") in
  let arm_node = B.node_factory ~prec:arm_prec ~first_id:(first_id + 10) ~dims:[| n |] () in
  let then_tn = arm_node (name ^ "_then") in
  let else_tn = arm_node (name ^ "_else") in
  let out_tn = arm_node (name ^ "_out") in
  List.iter [ cond_node; then_tn; else_tn; out_tn ] ~f:B.materialize;
  let s = B.sym () in
  let i = [| B.iter s |] in
  let expr =
    LL.Ternop
      ( Ops.Where,
        (B.get cond_node i, cond_prec),
        (B.get then_tn i, arm_prec),
        (B.get else_tn i, arm_prec) )
  in
  let llc = B.loop_n s n (B.set out_tn i expr) in
  let prefill = Array.create ~len:n 99. in
  let got =
    List.hd_exn
      (run_kernel ~name
         ~seed:
           [ (cond_node, cond_vals); (then_tn, then_vals); (else_tn, else_vals); (out_tn, prefill) ]
         ~read:[ out_tn ] llc)
  in
  let want =
    Array.mapi cond_vals ~f:(fun idx c ->
        if Float.(c <> 0.) then then_vals.(idx) else else_vals.(idx))
  in
  check_values ~label ~got ~want

let run_if_case ~first_id ~name ~cond_vals ~src_vals ~init_vals ~label =
  let n = Array.length cond_vals in
  let node = B.node_factory ~prec:Ops.half ~first_id ~dims:[| n |] () in
  let cond_tn = node (name ^ "_cond") in
  let src_tn = node (name ^ "_src") in
  let out_tn = node (name ^ "_out") in
  List.iter [ cond_tn; src_tn; out_tn ] ~f:B.materialize;
  let s = B.sym () in
  let i = [| B.iter s |] in
  let llc = B.loop_n s n (B.if_at Ops.half (B.get cond_tn i) (B.set out_tn i (B.get src_tn i))) in
  let got =
    List.hd_exn
      (run_kernel ~name
         ~seed:[ (cond_tn, cond_vals); (src_tn, src_vals); (out_tn, init_vals) ]
         ~read:[ out_tn ] llc)
  in
  let want =
    Array.mapi cond_vals ~f:(fun idx c ->
        if Float.(c <> 0.) then src_vals.(idx) else init_vals.(idx))
  in
  check_values ~label ~got ~want

(* Short-circuiting [Where] at [half] result with a [half] condition and [Local_scope]s in both
   arms: exercises [C_syntax]'s positive and negated arm-guard emissions over a decoded [half]
   condition. Putting a scoped computation in the else-arm makes a raw-bit guard on [-0.0]
   observable even if the final select decodes [-0.0] properly, because skipping the else-arm guard
   leaves its local at zero instead of [else_tn[i] + 20]. *)
let run_where_arm_scope_case ~first_id ~name ~cond_vals ~then_vals ~else_vals ~label =
  let n = Array.length cond_vals in
  let node = B.node_factory ~prec:Ops.half ~first_id ~dims:[| n |] () in
  let cond_tn = node (name ^ "_cond") in
  let then_tn = node (name ^ "_then") in
  let else_tn = node (name ^ "_else") in
  let out_tn = node (name ^ "_out") in
  let then_loc_tn = node ~dims:[| 1 |] (name ^ "_then_loc") in
  let else_loc_tn = node ~dims:[| 1 |] (name ^ "_else_loc") in
  List.iter [ cond_tn; then_tn; else_tn; out_tn ] ~f:B.materialize;
  B.virtualize then_loc_tn;
  B.virtualize else_loc_tn;
  let s = B.sym () in
  let i = [| B.iter s |] in
  let then_id = LL.get_scope then_loc_tn in
  let then_scope_body =
    B.seq
      (LL.Set_local (then_id, B.get then_tn i))
      (LL.Set_local
         (then_id, LL.Binop (Ops.Add, (LL.Get_local then_id, Ops.half), (LL.Constant 10., Ops.half))))
  in
  let scoped_then = B.scope_of then_id then_scope_body in
  let else_id = LL.get_scope else_loc_tn in
  let else_scope_body =
    B.seq
      (LL.Set_local (else_id, B.get else_tn i))
      (LL.Set_local
         (else_id, LL.Binop (Ops.Add, (LL.Get_local else_id, Ops.half), (LL.Constant 20., Ops.half))))
  in
  let scoped_else = B.scope_of else_id else_scope_body in
  let scoped =
    B.loop_n s n
      (B.set out_tn i
         (LL.Ternop
            ( Ops.Where,
              (B.get cond_tn i, Ops.half),
              (scoped_then, Ops.half),
              (scoped_else, Ops.half) )))
  in
  let raw =
    B.loop_n s n
      (B.set out_tn i
         (LL.Ternop
            ( Ops.Where,
              (B.get cond_tn i, Ops.half),
              (B.get then_tn i, Ops.half),
              (B.get else_tn i, Ops.half) )))
  in
  let opt = { (optimize ~name raw) with LL.llc = scoped } in
  let prefill = Array.create ~len:n 99. in
  let got =
    List.hd_exn
      (run_optimized ~name
         ~seed:
           [ (cond_tn, cond_vals); (then_tn, then_vals); (else_tn, else_vals); (out_tn, prefill) ]
         ~read:[ out_tn ] opt)
  in
  let want =
    Array.mapi cond_vals ~f:(fun idx c ->
        if Float.(c <> 0.) then then_vals.(idx) +. 10. else else_vals.(idx) +. 20.)
  in
  check_values ~label ~got ~want

(* Exercises emulated [HALF_TO_FP], [FLOAT_TO_HALF], and [OCANNL_HALF_FMA] in real emitted kernels.
   For [a = b = 1 + 2^-10] and [c = -(1 + 2^-9)], [fma(a, b, c) = 2^-20] while [half(half(a * b) +
   c) = 0] (gh-ocannl-2137), and [-0.0 + -0.0 = -0.0]. *)
let run_half_arithmetic_case ~first_id ~name ~fused_expected ~unfused_expected ~label_prefix =
  let a_vals = [| 1. +. Float.ldexp 1. (-10); -.(1. +. Float.ldexp 1. (-10)); -0.; 0.5 |] in
  let b_vals = [| 1. +. Float.ldexp 1. (-10); 1. +. Float.ldexp 1. (-10); 1.; -3. |] in
  let c_vals = [| -.(1. +. Float.ldexp 1. (-9)); 1. +. Float.ldexp 1. (-9); -0.; 0.25 |] in
  let n = Array.length a_vals in
  let node = B.node_factory ~prec:Ops.half ~first_id ~dims:[| n |] () in
  let a_tn = node (name ^ "_a") in
  let b_tn = node (name ^ "_b") in
  let c_tn = node (name ^ "_c") in
  let out_fma = node (name ^ "_fma") in
  let out_mul_add = node (name ^ "_mul_add") in
  List.iter [ a_tn; b_tn; c_tn; out_fma; out_mul_add ] ~f:B.materialize;
  let s = B.sym () in
  let i = [| B.iter s |] in
  let at v = (v, Ops.half) in
  let fma_expr = LL.Ternop (Ops.FMA, at (B.get a_tn i), at (B.get b_tn i), at (B.get c_tn i)) in
  let mul_add_expr =
    LL.Binop
      (Ops.Add, at (LL.Binop (Ops.Mul, at (B.get a_tn i), at (B.get b_tn i))), at (B.get c_tn i))
  in
  let llc = B.loop_n s n (B.seq (B.set out_fma i fma_expr) (B.set out_mul_add i mul_add_expr)) in
  let prefill = Array.create ~len:n 99. in
  match
    run_kernel ~name
      ~seed:
        [
          (a_tn, a_vals); (b_tn, b_vals); (c_tn, c_vals); (out_fma, prefill); (out_mul_add, prefill);
        ]
      ~read:[ out_fma; out_mul_add ] llc
  with
  | [ got_fma; got_mul_add ] ->
      check_values
        ~label:(label_prefix ^ ": emulated half FMA matches expected values")
        ~got:got_fma ~want:fused_expected;
      check_values
        ~label:(label_prefix ^ ": emulated half Mul+Add matches expected values")
        ~got:got_mul_add ~want:unfused_expected
  | _ -> assert false

let () =
  case "emulated half kernels on cc" @@ fun () ->
  let caps = Cc.host_capabilities () in
  let fp16_cap = List.Assoc.find caps ~equal:String.equal "fp16" in
  Stdio.eprintf "test_cc_emulated_half: compiler=%s fp16=%s (not part of the golden)\n%!"
    (Cc.compiler_command ())
    (Option.value fp16_cap ~default:"<missing>");
  p "cc backend reports fp16=none under -U__FLT16_MAX__"
    (Option.equal String.equal fp16_cap (Some "none"));
  p "cc backend reports no native fp16 arithmetic" (not (Cc.has_native_fp16_arithmetic ()));
  let cond_basic = [| 0.5; 0.; -0.; 1. |] in
  let cond_extended =
    [| 0.5; 0.; -0.; 1.; -2.; Float.ldexp 1. (-24); -.Float.ldexp 1. (-24); Float.infinity |]
  in
  let then_ext = [| 1.; 2.; 3.; 4.; -0.; Float.infinity; Float.neg_infinity; 8. |] in
  let else_ext = [| 11.; 12.; -0.; 14.; 15.; 16.; 17.; 18. |] in
  let then_4 = [| 1.; 2.; 3.; 4. |] in
  let else_4 = [| 5.; 6.; 7.; 8. |] in
  with_policy
    (fun p -> { p with Ir.Numerics.narrow_compute_f32 = false })
    (fun () ->
      run_where_case ~first_id:41000 ~name:"eh_where_hhh" ~cond_prec:Ops.half ~arm_prec:Ops.half
        ~cond_vals:cond_extended ~then_vals:then_ext ~else_vals:else_ext
        ~label:
          "narrow_compute_f32=false: half Where with half condition handles -0.0, subnormals, \
           specials and preserves arm bits";
      run_where_case ~first_id:41100 ~name:"eh_where_fhh" ~cond_prec:Ops.single ~arm_prec:Ops.half
        ~cond_vals:cond_basic ~then_vals:then_4 ~else_vals:else_4
        ~label:
          "narrow_compute_f32=false: half Where with f32 condition selects fractional 0.5 and \
           rejects -0.0";
      run_where_case ~first_id:41200 ~name:"eh_where_hff" ~cond_prec:Ops.half ~arm_prec:Ops.single
        ~cond_vals:cond_basic ~then_vals:then_4 ~else_vals:else_4
        ~label:
          "narrow_compute_f32=false: f32 Where with half condition decodes -0.0 to false and 0.5 \
           to true";
      run_where_case ~first_id:41300 ~name:"eh_where_hii" ~cond_prec:Ops.half ~arm_prec:Ops.int32
        ~cond_vals:cond_basic ~then_vals:then_4 ~else_vals:else_4
        ~label:
          "narrow_compute_f32=false: int32 Where with half condition decodes -0.0 to false and 0.5 \
           to true";
      run_if_case ~first_id:41400 ~name:"eh_if_h" ~cond_vals:cond_basic ~src_vals:then_4
        ~init_vals:else_4
        ~label:
          "narrow_compute_f32=false: If with half condition skips -0.0 and executes on 0.5 and 1";
      run_where_arm_scope_case ~first_id:41500 ~name:"eh_where_scope_h" ~cond_vals:cond_basic
        ~then_vals:then_4 ~else_vals:else_4
        ~label:
          "narrow_compute_f32=false: short-circuiting half Where with Local_scope arm decodes -0.0 \
           to false";
      run_half_arithmetic_case ~first_id:41600 ~name:"eh_arith_narrow"
        ~fused_expected:[| Float.ldexp 1. (-20); -.Float.ldexp 1. (-20); -0.; -1.25 |]
        ~unfused_expected:[| 0.; 0.; -0.; -1.25 |] ~label_prefix:"narrow_compute_f32=false");
  with_policy
    (fun p -> { p with Ir.Numerics.narrow_compute_f32 = true })
    (fun () ->
      run_where_case ~first_id:41700 ~name:"eh_where_wide_hhh" ~cond_prec:Ops.half
        ~arm_prec:Ops.half ~cond_vals:cond_extended ~then_vals:then_ext ~else_vals:else_ext
        ~label:
          "narrow_compute_f32=true: half Where with half condition handles -0.0, subnormals and \
           specials";
      run_half_arithmetic_case ~first_id:41800 ~name:"eh_arith_wide"
        ~fused_expected:[| Float.ldexp 1. (-20); -.Float.ldexp 1. (-20); -0.; -1.25 |]
        ~unfused_expected:[| Float.ldexp 1. (-20); -.Float.ldexp 1. (-20); -0.; -1.25 |]
        ~label_prefix:"narrow_compute_f32=true")
