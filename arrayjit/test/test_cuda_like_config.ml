open Base
open Verdict.Claims
module Cs = Ir.C_syntax
module Ops = Ir.Ops

module Input = struct
  let procs = [||]
end

module Cuda =
  Ir.Cuda_like_config.Make
    (struct
      include Ir.Cuda_like_config.Cuda

      let builtins = []
    end)
    (Input)

module Hip =
  Ir.Cuda_like_config.Make
    (struct
      include Ir.Cuda_like_config.Hip

      let builtins = []
    end)
    (Input)

let a = PPrint.string "a"
let b = PPrint.string "b"

let render ?(width = 110) doc =
  let buffer = Buffer.create 128 in
  PPrint.ToBuffer.pretty 1.0 width buffer doc;
  Buffer.contents buffer

(* One representative per shared Relu_gate arm, forcing both layouts even for the shortest integer
   predicate and the longest half intrinsic. *)
let () =
  List.iter
    Ops.[ int32; bfloat16; half; single; double; uint4x32; uint32; uint64 ]
    ~f:(fun prec ->
      let gate = Cuda.binop_syntax prec Ops.Relu_gate a b in
      Stdlib.Printf.printf "Relu_gate %s\n%s\n%s\n" (Ops.prec_string prec) (render ~width:12 gate)
        (render ~width:120 gate))

let () =
  p "CUDA bfloat16 addition keeps its intrinsic"
    (String.equal (render (Cuda.binop_syntax Ops.bfloat16 Ops.Add a b)) "__hadd(a, b)");
  p "HIP bfloat16 addition keeps its native operator"
    (String.equal (render (Hip.binop_syntax Ops.bfloat16 Ops.Add a b)) "(a + b)");
  (* gh-ocannl-1710: the intrinsic under CUDA's fast math only. The key is stated per value in
     process, above any ambient statement of it (gh-ocannl-2354); the expectation follows the
     reader. *)
  p_all "CUDA approximate tanh is its intrinsic under fast math, and the library's without it"
    [ "true"; "false" ] ~f:(fun value ->
      Utils.with_stated_config
        [ ("cuda_fast_math", value) ]
        (fun () ->
          let got = render (Cuda.unop_syntax Ops.single Ops.Tanh_approx a) in
          let want = if Ir.Cuda_like_config.cuda_fast_math () then "__tanhf(a)" else "tanhf(a)" in
          String.equal got want));
  p "HIP approximate tanh keeps its library function"
    (String.equal (render (Hip.unop_syntax Ops.single Ops.Tanh_approx a)) "tanhf(a)");
  (* gh-ocannl-1779: CUDA's half functions are hardware approximations under either switch set, so
     under [cuda_fast_math] off they render as the precise f32 function of the widened operand,
     narrowed once; HIP's half functions are ROCm's OCML ones whatever [hip_fast_math] says. *)
  let half_rows =
    [
      (Ops.Exp, "hexp(a)", "__float2half(expf(__half2float(a)))");
      (Ops.Log, "hlog(a)", "__float2half(logf(__half2float(a)))");
      (Ops.Exp2, "hexp2(a)", "__float2half(exp2f(__half2float(a)))");
      (Ops.Log2, "hlog2(a)", "__float2half(log2f(__half2float(a)))");
      (Ops.Sin, "hsin(a)", "__float2half(sinf(__half2float(a)))");
      (Ops.Cos, "hcos(a)", "__float2half(cosf(__half2float(a)))");
      (Ops.Sqrt, "hsqrt(a)", "__float2half(sqrtf(__half2float(a)))");
      (Ops.Recip, "hrcp(a)", "__float2half((1.0f / (__half2float(a))))");
      (Ops.Recip_sqrt, "hrsqrt(a)", "__float2half((1.0f / sqrtf(__half2float(a))))");
      (Ops.Tanh_approx, "htanh_approx(a)", "__float2half(tanhf(__half2float(a)))");
    ]
  in
  let with_key key value f = Utils.with_stated_config [ (key, value) ] f in
  let policies = [ "true"; "false" ] in
  p_all ~min:20
    "CUDA half unary functions are its intrinsics under fast math, and the precise f32 function of \
     the widened operand narrowed once without it" (List.cartesian_product policies half_rows)
    ~f:(fun (value, (op, intrinsic, widened)) ->
      with_key "cuda_fast_math" value (fun () ->
          String.equal
            (render (Cuda.unop_syntax Ops.half op a))
            (if Ir.Cuda_like_config.cuda_fast_math () then intrinsic else widened)));
  p_all ~min:20 "HIP half unary functions are ROCm's half functions under either hip_fast_math"
    (List.cartesian_product policies half_rows) ~f:(fun (value, (op, intrinsic, _)) ->
      with_key "hip_fast_math" value (fun () ->
          String.equal (render (Hip.unop_syntax Ops.half op a)) intrinsic));
  (* gh-ocannl-1336: HIP's fast-math [sinf]/[cosf] map +-inf to a finite value, so f32 and bfloat16
     (widened into f32) route through [Builtins_hip]'s NaN-preserving wrappers; CUDA's keep NaN
     there and render bare. *)
  p_all "HIP f32 and bfloat16 sin and cos render through the NaN-preserving wrappers"
    [
      (Ops.single, Ops.Sin, "ocannl_sinf(a)");
      (Ops.single, Ops.Cos, "ocannl_cosf(a)");
      (Ops.bfloat16, Ops.Sin, "__float2bfloat16(ocannl_sinf(__bfloat162float(a)))");
      (Ops.bfloat16, Ops.Cos, "__float2bfloat16(ocannl_cosf(__bfloat162float(a)))");
    ]
    ~f:(fun (prec, op, want) -> String.equal (render (Hip.unop_syntax prec op a)) want);
  p_all "HIP's NaN-preserving sin and cos wrappers are defined in its builtins table"
    [ "ocannl_sinf"; "ocannl_cosf" ] ~f:(fun key ->
      List.exists Builtins_hip.builtins ~f:(fun (k, _, _) -> String.equal k key));
  (* gh-ocannl-1684: HIP's fast-math [sqrtf] reads an f32 subnormal as zero and its [fmodf] gives a
     signed zero where C gives NaN, so f32 and bfloat16 (widened) route through [Builtins_hip]'s
     wrappers, and half [fmod] widens into them too -- on both dialects, since two [__half] operands
     make [fmod] an ambiguous call. *)
  p_all "HIP sqrt, rsqrt and fmod render through their wrappers"
    [
      (Hip.unop_syntax Ops.single Ops.Sqrt a, "ocannl_sqrtf(a)");
      ( Hip.unop_syntax Ops.bfloat16 Ops.Sqrt a,
        "__float2bfloat16(ocannl_sqrtf(__bfloat162float(a)))" );
      (Hip.unop_syntax Ops.single Ops.Recip_sqrt a, "(1.0f / ocannl_sqrtf(a))");
      ( Hip.unop_syntax Ops.bfloat16 Ops.Recip_sqrt a,
        "__float2bfloat16(1.0f / ocannl_sqrtf(__bfloat162float(a)))" );
      (Hip.binop_syntax Ops.single Ops.Mod a b, "ocannl_fmodf(a, b)");
      ( Hip.binop_syntax Ops.bfloat16 Ops.Mod a b,
        "__float2bfloat16(ocannl_fmodf(__bfloat162float(a), __bfloat162float(b)))" );
      ( Hip.binop_syntax Ops.half Ops.Mod a b,
        "__float2half(ocannl_fmodf(__half2float(a), __half2float(b)))" );
    ]
    ~f:(fun (doc, want) -> String.equal (render doc) want);
  (* gh-ocannl-1730: at f64, HIP's [fmod] shares the f32 defect, and its fast-math [1.0 / sqrt(x)]
     is NaN for +-0 and +inf, where ROCm's [rsqrt] is not. *)
  p_all "HIP f64 rsqrt renders as ROCm's rsqrt and f64 fmod through its wrapper"
    [
      (Hip.unop_syntax Ops.double Ops.Recip_sqrt a, "rsqrt(a)");
      (Hip.binop_syntax Ops.double Ops.Mod a b, "ocannl_fmod(a, b)");
    ]
    ~f:(fun (doc, want) -> String.equal (render doc) want);
  p_all "HIP's sqrt and fmod wrappers are defined in its builtins table"
    [ "ocannl_sqrtf"; "ocannl_fmodf"; "ocannl_fmod" ] ~f:(fun key ->
      List.exists Builtins_hip.builtins ~f:(fun (k, _, _) -> String.equal k key));
  p_all "CUDA sqrt, rsqrt and fmod keep the library functions, half fmod widened"
    [
      (Cuda.unop_syntax Ops.single Ops.Sqrt a, "sqrtf(a)");
      (Cuda.unop_syntax Ops.single Ops.Recip_sqrt a, "(1.0f / sqrtf(a))");
      (Cuda.binop_syntax Ops.single Ops.Mod a b, "fmodf(a, b)");
      (Cuda.unop_syntax Ops.double Ops.Recip_sqrt a, "(1.0 / sqrt(a))");
      (Cuda.binop_syntax Ops.double Ops.Mod a b, "fmod(a, b)");
      ( Cuda.binop_syntax Ops.half Ops.Mod a b,
        "__float2half(fmodf(__half2float(a), __half2float(b)))" );
    ]
    ~f:(fun (doc, want) -> String.equal (render doc) want);
  p "CUDA f32 sin and cos keep the library functions"
    (String.equal (render (Cuda.unop_syntax Ops.single Ops.Sin a)) "sinf(a)"
    && String.equal (render (Cuda.unop_syntax Ops.single Ops.Cos a)) "cosf(a)");
  p "CUDA bfloat16 ReLU keeps NaN-propagating half intrinsic"
    (String.equal
       (render (Cuda.unop_syntax Ops.bfloat16 Ops.Relu a))
       "__hmax_nan(__ushort_as_bfloat16((unsigned short)0x0000U), a)");
  p "HIP bfloat16 ReLU keeps its float bridge"
    (String.equal
       (render (Hip.unop_syntax Ops.bfloat16 Ops.Relu a))
       "__float2bfloat16(fmaxf(0.0f, __bfloat162float(a)))");
  let prefix, suffix = Hip.convert_precision ~from:Ops.bfloat16 ~to_:Ops.fp8 in
  p "HIP widens bfloat16 to f32 before the guarded fp8 conversion"
    (String.equal (prefix ^ "a" ^ suffix) "ocannl_single_to_fp8_uniform(__bfloat162float(a))");
  let bridges unop binop ternop =
    [
      render (unop Ops.fp8 Ops.Exp a);
      render (binop Ops.fp8 Ops.Add a b);
      render (ternop Ops.fp8 Ops.FMA a b a);
    ]
  in
  p_all "every HIP arithmetic arity narrows fp8 through the guard"
    (bridges Hip.unop_syntax Hip.binop_syntax Hip.ternop_syntax)
    ~f:(String.is_prefix ~prefix:"ocannl_single_to_fp8_uniform(");
  p_all "every CUDA arithmetic arity narrows fp8 through the vendor type"
    (bridges Cuda.unop_syntax Cuda.binop_syntax Cuda.ternop_syntax)
    ~f:(String.is_prefix ~prefix:"(__nv_fp8_e5m2)(");
  p_all "both shared dialects preserve operand evaluation contracts"
    [
      (Cuda.binop_syntax, Cuda.ternop_syntax, Cuda.select_blend_syntax);
      (Hip.binop_syntax, Hip.ternop_syntax, Hip.select_blend_syntax);
    ]
    ~f:(fun (binop_syntax, ternop_syntax, select_blend_syntax) ->
      List.is_empty
        (Cs.operand_conditionality_violations ~binop_syntax ~ternop_syntax ~select_blend_syntax));
  (* gh-ocannl-1695: HIP blends a value select over [auto] locals at every float compute precision
     but fp8, CUDA at none (ptxas if-converts the short-circuiting spelling itself), and the blend's
     truth is the dialect's own spelling of the open unit interval. *)
  let float_precs = [ Ops.half; Ops.bfloat16; Ops.single; Ops.double ] in
  p_all "HIP blends value selects over auto locals at f16, bf16, f32 and f64" float_precs
    ~f:(fun prec ->
      match Hip.select_blend_syntax prec with
      | Some (Cs.Blend_over_locals { decl = "auto"; wrap = `Lambda }) -> true
      | _ -> false);
  p_all "HIP keeps fp8's short-circuiting select, and CUDA every precision's"
    (Ops.fp8 :: float_precs) ~f:(fun prec ->
      Option.is_none (Cuda.select_blend_syntax prec)
      && ((not (Ops.equal_prec prec Ops.fp8)) || Option.is_none (Hip.select_blend_syntax prec)));
  (* gh-ocannl-2386: [C_syntax.codegen_capabilities] derives [select_blend] directly from
     [select_blend_syntax] and tracks [with_select_blend] per call. *)
  let module BI = Ir.Backend_intf in
  let hip_caps = Cs.codegen_capabilities (module Hip) in
  let cuda_caps = Cs.codegen_capabilities (module Cuda) in
  let module Pure = Cs.Pure_C_config (struct
    let procs = [||]
    let full_printf_support = true
  end) in
  let pure_caps = Cs.codegen_capabilities (module Pure) in
  let kind_of_syntax = function
    | None -> None
    | Some (Cs.Blend_truth _) -> Some `Blend_truth
    | Some (Cs.Blend_over_locals _) -> Some `Blend_over_locals
  in
  let same_blend = Option.equal Poly.equal in
  p_all
    "codegen_capabilities.select_blend derives HIP's over-locals blend and drops it under override"
    Ops.all_precs ~f:(fun prec ->
      let expected =
        if List.mem float_precs prec ~equal:Ops.equal_prec then Some `Blend_over_locals else None
      in
      let hip_default = hip_caps.BI.select_blend prec in
      same_blend hip_default expected
      && same_blend hip_default (kind_of_syntax (Hip.select_blend_syntax prec))
      && BI.with_select_blend ~facts:BI.hip_facts ~blend:false (fun () ->
          let hip_off = hip_caps.BI.select_blend prec in
          same_blend hip_off None
          && same_blend hip_off (kind_of_syntax (Hip.select_blend_syntax prec))));
  p_all
    "codegen_capabilities.select_blend is None on CUDA by default and over-locals under override"
    Ops.all_precs ~f:(fun prec ->
      let expected =
        if List.mem float_precs prec ~equal:Ops.equal_prec then Some `Blend_over_locals else None
      in
      let cuda_default = cuda_caps.BI.select_blend prec in
      same_blend cuda_default None
      && same_blend cuda_default (kind_of_syntax (Cuda.select_blend_syntax prec))
      && BI.with_select_blend ~facts:BI.cuda_facts ~blend:true (fun () ->
          let cuda_on = cuda_caps.BI.select_blend prec in
          same_blend cuda_on expected
          && same_blend cuda_on (kind_of_syntax (Cuda.select_blend_syntax prec))));
  p_all "Pure_C_config and no_codegen_capabilities report no select blend even under override"
    Ops.all_precs ~f:(fun prec ->
      Option.is_none (pure_caps.BI.select_blend prec)
      && Option.is_none (BI.no_codegen_capabilities.BI.select_blend prec)
      && BI.with_select_blend ~facts:BI.metal_facts ~blend:true (fun () ->
          Option.is_none (pure_caps.BI.select_blend prec)
          && Option.is_none (BI.no_codegen_capabilities.BI.select_blend prec)));
  let module Synthetic_blend : Cs.C_syntax_config = struct
    include Pure

    let select_blend_syntax = function
      | Ops.Single_prec _ -> Some (Cs.Blend_truth (fun _ a _ -> a))
      | Ops.Half_prec _ -> Some (Cs.Blend_over_locals { decl = "auto"; wrap = `Lambda })
      | _ -> None
  end
  in
  let synth_caps = Cs.codegen_capabilities (module Synthetic_blend) in
  p "codegen_capabilities.select_blend derives both blend kinds directly from select_blend_syntax"
    (match
       ( synth_caps.BI.select_blend Ops.single,
         synth_caps.BI.select_blend Ops.half,
         synth_caps.BI.select_blend Ops.double )
     with
    | Some `Blend_truth, Some `Blend_over_locals, None -> true
    | _ -> false);
  let x = PPrint.string "x" and g = PPrint.string "g" in
  let gate =
    render
      (Cs.Over_locals.blend_gate ~wrap:`Lambda ~decl:"auto" ~binop_syntax:Hip.binop_syntax
         Ops.single Ops.Satur01_gate x g)
  in
  let gate_stmt =
    render
      (Cs.Over_locals.blend_gate ~wrap:`Stmt_expr ~decl:"auto" ~binop_syntax:Hip.binop_syntax
         Ops.single Ops.Satur01_gate x g)
  in
  p "the GPU Satur01 blend binds its operand, then keeps the dialect's own test over the local"
    (String.is_prefix gate ~prefix:"[&]() { auto ocannl_sel_a__ = g;"
    && String.is_substring gate ~substring:"ocannl_sat01_open((x), 0.0f, 1.0f)"
    && String.is_substring gate ~substring:"? ocannl_sel_a__ : 0.0f"
    && String.is_prefix gate_stmt ~prefix:"({ auto ocannl_sel_a__ = g;"
    && String.is_suffix gate_stmt ~suffix:"; })");
  let where =
    render
      (Cs.Over_locals.blend_where ~wrap:`Lambda ~decl:"auto" ~ternop_syntax:Hip.ternop_syntax
         Ops.single x a b)
  in
  let where_stmt =
    render
      (Cs.Over_locals.blend_where ~wrap:`Stmt_expr ~decl:"auto" ~ternop_syntax:Hip.ternop_syntax
         Ops.single x a b)
  in
  p "the GPU Where blend binds both arms, then selects between them with the dialect's own ternary"
    (String.equal where
       "[&]() { auto ocannl_sel_a__ = a; auto ocannl_sel_b__ = b; return ((x) ? ocannl_sel_a__ : \
        ocannl_sel_b__); }()"
    && String.equal where_stmt
         "({ auto ocannl_sel_a__ = a; auto ocannl_sel_b__ = b; ((x) ? ocannl_sel_a__ : \
          ocannl_sel_b__); })")

(* gh-ocannl-707: each dialect's vendor-header table reaches the EFFECTIVE config. It is checked
   through [kernel_ident] of the instantiated syntax rather than by membership in the list: [Make]
   includes [Pure_C_config], whose own empty [vendor_routine_idents] a same-named binding inside
   [Make] silently picked up, leaving the table built and unused (local Codex review). The tables
   are measured per toolchain (gh-ocannl-1338, [tools/vendor_idents.exe]), so the exemplars are each
   dialect's own: names its compiler rejected as a kernel name, one per class -- a type, a macro, a
   C-linkage function -- plus one of the reserved namespace, which a rule covers instead. *)
module Cuda_syntax = Cs.C_syntax (Cuda)
module Hip_syntax = Cs.C_syntax (Hip)

let cuda_exemplars =
  [
    ("half2", "half2__");
    ("nv_bfloat16", "nv_bfloat16__");
    ("CUDARTAPI", "CUDARTAPI__");
    ("rsqrtf", "rsqrtf__");
    ("__hadd", "k__hadd");
  ]

let hip_exemplars =
  [
    ("half2", "half2__");
    ("float4", "float4__");
    ("HIPRT_INF_FP16", "HIPRT_INF_FP16__");
    ("FLT_MAX", "FLT_MAX__");
    ("__hadd", "k__hadd");
  ]

let () =
  p_all "CUDA routine names avoid the names nvrtc rejects as a kernel name" cuda_exemplars
    ~f:(fun (name, emitted) -> String.equal (Cuda_syntax.kernel_ident name) emitted);
  p_all "HIP routine names avoid the names hiprtc rejects as a kernel name" hip_exemplars
    ~f:(fun (name, emitted) -> String.equal (Hip_syntax.kernel_ident name) emitted);
  p_all "every name of the CUDA table is mangled by the CUDA config"
    Ir.Cuda_like_config.Cuda.vendor_routine_idents ~f:(fun name ->
      not (String.equal (Cuda_syntax.kernel_ident name) name));
  p_all "every name of the HIP table is mangled by the HIP config"
    Ir.Cuda_like_config.Hip.vendor_routine_idents ~f:(fun name ->
      not (String.equal (Hip_syntax.kernel_ident name) name));
  p_all "ordinary CUDA and HIP routine names stay unmangled" [ "c_fwd"; "half_step"; "gh707" ]
    ~f:(fun name ->
      String.equal (Cuda_syntax.kernel_ident name) name
      && String.equal (Hip_syntax.kernel_ident name) name)

(* The floor policy reads the rendered predicate and the prelude it selects. *)
let () =
  let source prec =
    let proc_doc = Cuda.binop_syntax prec Ops.Satur01_gate a b in
    Cuda_syntax.filter_and_prepend_builtins ~routine_names:[] ~includes:""
      ~builtins:Builtins_cuda.builtins ~proc_doc ()
  in
  let arch_options = Ir.Cuda_mma.gpu_arch_options ~target:Floor ~device_cc:70 in
  let single = source Ops.single in
  p_empty "CUDA f32 Satur01_gate keeps the default PTX target" ~over:[ single ]
    (arch_options single);
  p "CUDA f16 Satur01_gate selects the half arithmetic target"
    (List.equal String.equal (arch_options (source Ops.half)) [ "--gpu-architecture=compute_70" ])

(* gh-ocannl-2535: HIP disables unrolling on multi-iteration barrier-carrying serial and scan loops
   behind [backend_facts.disables_barrier_loop_unroll]; CUDA and Pure_C leave the pragma unset. *)
let () =
  let module Pure = Cs.Pure_C_config (struct
    let procs = [||]
    let full_printf_support = true
  end) in
  p "HIP sets barrier_loop_nounroll_pragma to #pragma nounroll; CUDA and Pure_C leave it None"
    (Option.equal String.equal Hip.barrier_loop_nounroll_pragma (Some "#pragma nounroll")
    && Option.is_none Cuda.barrier_loop_nounroll_pragma
    && Option.is_none Pure.barrier_loop_nounroll_pragma);
  (* gh-ocannl-2891: dialects declare only [truth_conversion] and keep raw comparison spellings in
     [binop_syntax]; [C_syntax.C_syntax] applies [truth_conversion] centrally across [binop_expr],
     [gate_entries] and [debug_float]. *)
  let eq_pair (a1, a2) (b1, b2) = String.equal a1 b1 && String.equal a2 b2 in
  let expected_cuda_truth prec =
    match prec with
    | Ops.Half_prec _ -> ("__float2half((float)", ")")
    | Ops.Bfloat16_prec _ -> ("__float2bfloat16((float)", ")")
    | Ops.Double_prec _ -> ("((double)", ")")
    | _ -> ("", "")
  in
  p_all "CUDA and HIP declare truth_conversion for half, bfloat16 and double only" Ops.storage_precs
    ~f:(fun prec ->
      let want = expected_cuda_truth prec in
      eq_pair (Cuda.truth_conversion prec) want
      && eq_pair (Hip.truth_conversion prec) want
      && eq_pair (Pure.truth_conversion prec) ("", ""));
  p_all
    "raw CUDA and HIP binop_syntax render plain comparisons at half, bfloat16, single and double"
    [ Ops.half; Ops.bfloat16; Ops.single; Ops.double ] ~f:(fun prec ->
      String.equal (render (Cuda.binop_syntax prec Ops.Cmplt a b)) "(a < b)"
      && String.equal (render (Hip.binop_syntax prec Ops.Cmplt a b)) "(a < b)");
  let module Tn = Ir.Tnode in
  let module LL = Ir.Low_level in
  let module B = Ll_builders in
  let mk_node id label prec =
    let make = B.node_factory ~prec ~first_id:(id - 1) ~dims:[| 1 |] () in
    make label
  in
  let compile_cuda ~logged llc =
    let optimized : LL.optimized =
      {
        traced_store = Map.empty (module Tn);
        optimize_ctx =
          B.admit
            ~requests:(List.concat_map (LL.touched_tns_in_order llc) ~f:B.stored)
            (LL.empty_optimize_ctx ());
        llc;
        merge_node = None;
        workgroup_shared = Set.empty (module Tn);
        simdgroup_fragments = Set.empty (module Tn);
        masked_fragments = Set.empty (module Tn);
        swizzled = Map.empty (module Tn);
        pipelined = Map.empty (module Tn);
        privatized_tiles = [];
        zero_fringe = Set.empty (module Tn);
        flip_candidates = [];
        spliced_rbw = Set.empty (module Tn);
        source = llc;
      }
    in
    Utils.with_stated_config
      [ ("ll_ident_style", "heuristic") ]
      (fun () ->
        let module Cuda_proc =
          Ir.Cuda_like_config.Make
            (struct
              include Ir.Cuda_like_config.Cuda

              let builtins = []
            end)
            (struct
              let procs = [| llc |]
            end)
        in
        let module S = Cs.C_syntax (Cuda_proc) in
        let prev_log = Utils.settings.debug_log_from_routines in
        let prev_level = Utils.settings.log_level in
        Exn.protect
          ~f:(fun () ->
            Utils.settings.debug_log_from_routines <- logged;
            if logged then Utils.set_log_level 2;
            let _kparams, doc, _launch =
              S.compile_proc ~name:"truth_probe" [] (Ll_builders.sealed optimized)
            in
            S.doc_to_string doc)
          ~finally:(fun () ->
            Utils.settings.debug_log_from_routines <- prev_log;
            Utils.set_log_level prev_level))
  in
  p_all "C_syntax functor wraps truth ops in binop_expr at half, bfloat16 and double, not single"
    [
      (Ops.half, "__float2half((float)(");
      (Ops.bfloat16, "__float2bfloat16((float)(");
      (Ops.double, "((double)(");
    ]
    ~f:(fun (prec, marker) ->
      let na = mk_node 910 "ta" prec
      and nb = mk_node 911 "tb" prec
      and out = mk_node 912 "tout" prec in
      let llc = B.set out [||] (B.cmp_at prec Ops.Cmplt (B.get na [||]) (B.get nb [||])) in
      let src = compile_cuda ~logged:false llc in
      String.is_substring src ~substring:marker);
  let na_s = mk_node 920 "sa" Ops.single
  and nb_s = mk_node 921 "sb" Ops.single
  and out_s = mk_node 922 "sout" Ops.single in
  let src_single =
    compile_cuda ~logged:false
      (B.set out_s [||] (B.cmp_at Ops.single Ops.Cmplt (B.get na_s [||]) (B.get nb_s [||])))
  in
  p "C_syntax functor leaves CUDA single comparisons unconverted"
    (String.is_substring src_single ~substring:"(t_sa[0] < t_sb[0])"
    && not (String.is_substring src_single ~substring:"(float)(t_sa[0] < t_sb[0])"));
  let na_h = mk_node 930 "ha" Ops.half
  and nb_h = mk_node 931 "hb" Ops.half
  and out_h = mk_node 932 "hout" Ops.half in
  let scope_id = LL.get_scope (mk_node 933 "hloc" Ops.half) in
  let gated_and =
    B.set out_h [||]
      (B.cmp_at Ops.half Ops.And (B.get na_h [||])
         (B.where_own (B.get nb_h [||])
            (B.scope_of scope_id
               (B.seq
                  (LL.Set_local (scope_id, B.get na_h [||]))
                  (LL.Set_local (scope_id, B.add_own (LL.Get_local scope_id) (B.get nb_h [||])))))
            (B.c 0.)))
  in
  let gated_src = compile_cuda ~logged:false gated_and in
  p "C_syntax functor wraps And/Or truth checks emitted by gate_entries"
    (String.is_substring gated_src ~substring:"__float2half((float)(t_ha[0] && 1.0))"
    && String.is_substring gated_src ~substring:"__float2half((float)(t_ha[0] && 0.0))");
  let logged_cmp =
    B.set out_h [||] (B.cmp_at Ops.half Ops.Cmplt (B.get na_h [||]) (B.get nb_h [||]))
  in
  let logged_src = compile_cuda ~logged:true logged_cmp in
  let printf_lines =
    String.split_lines logged_src
    |> List.filter ~f:(fun line -> String.is_substring line ~substring:"printf(")
  in
  p "C_syntax functor wraps truth ops emitted by debug_float under routine logging"
    (List.exists printf_lines ~f:(fun line ->
         String.is_substring line ~substring:"__float2half((float)(ha["))

(* The effective graph-capture predicate, which both backends' [sequence_segments] and both
   schedule-cache tags ask (ahrefs/ocannl#2666, row H1): the setting, except while routines log. *)
let () =
  let at ~logged f =
    let prev_log = Utils.settings.debug_log_from_routines in
    let prev_level = Utils.settings.log_level in
    Exn.protect
      ~f:(fun () ->
        Utils.settings.debug_log_from_routines <- logged;
        if logged then Utils.set_log_level 2;
        f ())
      ~finally:(fun () ->
        Utils.settings.debug_log_from_routines <- prev_log;
        Utils.set_log_level prev_level)
  in
  let captures () = Ir.Cuda_like_config.graph_capture_enabled () in
  p "graph capture follows its setting while routines do not log"
    (Bool.equal (at ~logged:false captures)
       (Utils.get_global_flag ~default:true ~arg_name:"gpu_graph_capture"));
  p "graph capture is off while routines log, whatever its setting" (not (at ~logged:true captures));
  p_all ~min:4 "the CUDA and HIP schedule-cache tags open with the regime the predicate names"
    [
      (false, fun () -> Ir.Cuda_like_config.Cuda.codegen_tag ());
      (true, fun () -> Ir.Cuda_like_config.Cuda.codegen_tag ());
      (false, fun () -> Ir.Cuda_like_config.Hip.codegen_tag ~target_archs:[ "gfx1102" ] ());
      (true, fun () -> Ir.Cuda_like_config.Hip.codegen_tag ~target_archs:[ "gfx1102" ] ());
    ]
    ~f:(fun (logged, tag) ->
      at ~logged (fun () ->
          String.is_prefix (tag ())
            ~prefix:(if captures () then "graph-capture" else "no-graph-capture")))
