open Base
module Lazy = Utils.Lazy
open Ir

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_CC_BACKEND=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_CC_BACKEND"]

include Backend_impl.No_device_buffer_and_copying ()
open Backend_intf

let name = Cc_toolchain.name

(* The surface of the modules this file is built on that others reach as [Cc_backend.x]:
   [cc_backend.mli] documents it. *)

type probed_pool_topology = Cc_toolchain.probed_pool_topology = {
  classes : Utils.Cpu_topology.core_class list;
  hypervisor : [ `Yes | `No | `Unknown ];
  effective : int;
  affinity_mask : int64 option;
}

type probes = Cc_toolchain.probes = {
  compiler : string option;
  target_fp : string option;
  arch : string option;
  simd : string option;
  fma_chain : string option;
  avx512 : bool option;
  native_vector_file : (int * int) option;
  fp16 : [ `None | `Promoted | `Native ] option;
  parallel_grid : [ `None | `Dispatch | `Openmp ] option;
  pool_topology : probed_pool_topology option;
  omp_env : (string -> string option) option;
}

type split_settings = Cc_identity.split_settings = {
  part_weight : int;
  jobs : int;
  unit_min_bytes : int;
}

type load_refusal = Cc_compile.load_refusal = Load_defect | Code_signing_refusal | Library_missing
[@@deriving sexp_of, equal]

type 'lib load_outcome = 'lib Cc_compile.load_outcome =
  | Loaded of 'lib
  | Loaded_on_retry of { lib : 'lib; first_dlerror : string }
  | Refused of { refusal : load_refusal; dlerror : string; first_dlerror : string option }

let no_probes = Cc_toolchain.no_probes
let compiler_command = Cc_toolchain.compiler_command
let compiler_executable_identity = Cc_toolchain.compiler_executable_identity
let with_temporaries = Cc_toolchain.with_temporaries
let contraction_off = Cc_toolchain.contraction_off
let has_native_fp16_arithmetic = Cc_toolchain.has_native_fp16_arithmetic
let auto_vector_bytes = Cc_toolchain.auto_vector_bytes
let vector_bytes_setting = Cc_toolchain.vector_bytes_setting
let vector_file_setting = Cc_toolchain.vector_file_setting
let kernel_link_flags = Cc_toolchain.kernel_link_flags
let kernel_compiler_flags = Cc_toolchain.kernel_compiler_flags
let pool_decision = Cc_pool.pool_decision
let effective_pool_width = Cc_pool.effective_pool_width
let pool_tag = Cc_pool.pool_tag
let pool_parallel_grid = Cc_pool.pool_parallel_grid
let with_split_settings = Cc_identity.with_split_settings
let codegen_tag = Cc_identity.codegen_tag
let host_capabilities = Cc_identity.host_capabilities
let timing_identity = Cc_identity.timing_identity
let translation_units_compiled = Cc_compile.translation_units_compiled
let compile_failure_detail = Cc_compile.compile_failure_detail
let classify_load_refusal = Cc_compile.classify_load_refusal
let load_refusal_severity = Cc_compile.load_refusal_severity
let load_retrying_signing_refusal = Cc_compile.load_retrying_signing_refusal

module Tn = Tnode

type procedure = {
  bindings : Indexing.unit_bindings;
  name : string;
  result : Cc_compile.library;
  symbol : string;
      (** What [result] exports this kernel as: [name] unless the kernel code cache answered with
          code compiled under another name (gh-ocannl-1525); [name] stays the one diagnostics use.
      *)
  kparams : (string * kparam_source) list;
}
[@@deriving sexp_of]

module CC_syntax_config (Procs : sig
  val procs : Low_level.t array
end) =
struct
  include C_syntax.Pure_C_config (struct
    let procs = Procs.procs
    let full_printf_support = C_syntax.printf_support_unless_uniform ()
  end)

  let node_ident_prefix = Backend_intf.cc_facts.node_ident_prefix
  let compiler_contraction_off () = contraction_off ()

  (* The prelude's linkage macro and the outlined parts' attribute (gh-ocannl-1603) are macros: a
     node or routine spelled like one would expand. *)
  let ident_blacklist =
    ident_blacklist
    @ C_syntax.builtin_idents Builtins_cc.builtins
    @ [ "ARRAYJIT_BUILTIN_LINKAGE"; Kernel_outline.part_attribute ]

  let check_lane_bounds = Cc_identity.check_lane_bounds_setting ()
  let parallel_grid_syntax = Cc_toolchain.parallel_grid_syntax_setting ()
  let parallel_grid_chunks = Cc_pool.parallel_grid_chunks_setting ()

  (* gh-ocannl-1669: a CPU thread's stack is small and fixed, its heap is not. *)
  let heap_local_arrays = true
  let vector_file = vector_file_setting ()

  let outline_part_weight () =
    match Cc_identity.part_weight_setting () with 0 -> None | weight -> Some weight

  (* gh-ocannl-517: a CPU has no 16-bit arithmetic -- the narrow arms of the operator renderings
     below are widen/op/narrow round-trips through f32, and [_Float16] arithmetic, where the type
     exists at all, is promoted to float by the compiler on targets without AVX512-FP16. So the
     arithmetic runs in f32 and the narrow format is a storage format: one widen per load, one
     narrow per store. Under [narrow_compute_f32 = false] the narrow arms below take over again and
     every operator rounds to the target's storage precision (the pre-gh-517 semantics). *)
  (* gh-ocannl-516: fp16 is the one narrow format a CPU can execute natively, and where it does,
     computing in it doubles the lane count against f32. Opt-in, and only where the arithmetic is
     genuinely 16-bit -- on a target that merely promotes to float there is no throughput to win,
     so the policy is ignored rather than silently costing mantissa. The resolution itself lives in
     [Numerics.cpu_compute_prec] so autotune's seeding shares it verbatim (gh-ocannl-575). *)
  let compute_prec prec =
    Numerics.cpu_compute_prec ~native_fp16_arithmetic:(has_native_fp16_arithmetic ()) prec

  (* On CPU a reduction accumulator is an assignment intermediate like any other: it resides at the
     compute precision (gh-ocannl-639) — except under [Fp16_wide], whose contract is f32 f16
     residency on every backend unconditionally, [narrow_compute_f32 = false] included
     (gh-ocannl-680). Restated next to the [compute_prec] override because the pair binds at
     [include] time (see the signature's coupling note, gh-ocannl-663); the resolution itself lives
     in [Numerics.cpu_accum_prec] so autotune's seeding shares it verbatim, exactly as
     [compute_prec] shares [cpu_compute_prec]. *)
  let accum_prec prec =
    Numerics.cpu_accum_prec ~native_fp16_arithmetic:(has_native_fp16_arithmetic ()) prec

  (* The explicit vector renderings work at the compute precision, so admitting fp16 here is
     admitting native 16-bit vector arithmetic -- [vec_ext_typ] mints a [HALF_T] vector and the lane
     count doubles.

     The condition is the target's, not the policy's, and the two are not the same question.
     Arriving here at [Half_prec] does not mean [fp16_arithmetic] chose it: [narrow_compute_f32 =
     false] also leaves half alone, on any target, and there [HALF_T] is [uint16_t] -- a vector of
     those would do integer arithmetic on raw half bit patterns and quietly corrupt the loop. So ask
     the probe directly. Declining on a merely [`Promoted] target costs nothing that existed before
     gh-ocannl-516, when half never vectorized at all. *)
  let vector_prec_ok prec =
    match prec with
    | Ops.Single_prec _ | Ops.Double_prec _ -> true
    | Ops.Half_prec _ -> has_native_fp16_arithmetic ()
    | _ -> false

  (* Override operation syntax to handle special precision types *)
  (* An operator's result computed in [float] for bf16 or fp8 arithmetic, narrowed back by the C
     reference's own conversion, which casts it to [float] first: the operator's C type can be [int]
     (a comparison) or [double] (a [0.0] or [1.0 /] literal), which the conversion builtin's
     [float] parameter would narrow implicitly (gh-ocannl-1768). *)
  let narrow_from_single prec float_result =
    let opening, closing = Ops.c_convert_precision ~from:Ops.single ~to_:prec in
    PPrint.(string opening ^^ float_result ^^ string closing)

  (* gh-ocannl-516: a narrow precision's operators compute in [float]: how an operand is widened and
     how the result is narrowed back; [None] for a precision computed as it is. A half operand goes
     through [HALF_TO_FP], the *identity* on a native [_Float16] target, but the result is narrowed
     with [FLOAT_TO_HALF], not with [FP_TO_HALF], its identity counterpart: that would leave the f32
     result of a library call ([expf], [sqrtf], [fmaxf]) at f32 -- and C's usual arithmetic
     conversions then keep every enclosing operator at f32 too, all the way to the store. The
     fp16-arithmetic policy promises fp16 intermediates, 10-bit mantissa and a 65504 ceiling
     included, so the narrowing has to be a real cast. A no-op where the ring operators already
     compute in [_Float16], and unchanged on the emulated path, where both macros are
     [float_to_half_emulated]. *)
  let single_bridge prec =
    let bridge (opening, closing) =
      Some
        ( (fun operand -> PPrint.(string opening ^^ operand ^^ string closing)),
          narrow_from_single prec )
    in
    match prec with
    | Ops.Half_prec _ -> bridge ("HALF_TO_FP(", ")")
    | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ ->
        bridge (Ops.c_convert_precision ~from:prec ~to_:Ops.single)
    | _ -> None

  (* Software-encoded narrow floats store raw bits (and [half] does too where [_Float16] is
     unavailable), so [-0.0] is non-zero as an integer bit pattern; decode before any C truth test
     (gh-ocannl-2868). *)
  let condition_decodes_to_single = function
    | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Fp8_prec _ -> true
    | _ -> false

  let base_ternop_syntax = ternop_syntax

  let ternop_syntax prec op v1 v2 v3 =
    match (prec, op) with
    (* gh-ocannl-516: at fp16 compute precision the FMA goes through the shared macro, so the scalar
       path and the vector rendering's per-lane fallback are the same operation -- see
       [Vector_spelling.vec_acc_fma]. *)
    | Ops.Half_prec _, Ops.FMA ->
        let open PPrint in
        group
          (string "OCANNL_HALF_FMA(" ^^ v1 ^^ string ","
          ^^ ifflat (space ^^ v2) (nest 2 (break 1 ^^ v2))
          ^^ string ","
          ^^ ifflat (space ^^ v3) (nest 2 (break 1 ^^ v3))
          ^^ string ")")
    | (Ops.Bfloat16_prec _ | Ops.Half_prec _ | Ops.Fp8_prec _), Ops.Where ->
        (* [C_syntax] decodes [v1] at the condition's own precision when needed, and [v2]/[v3]
           already hold [prec]'s storage type, so select them directly without a float round-trip.
           Cast the ternary back to [typ_of_prec prec] so C's integer promotions on [unsigned
           short]/[unsigned char]/emulated [HALF_T] do not widen its type to [int]
           (gh-ocannl-2868). *)
        let open PPrint in
        group
          (parens
             (string ("(" ^ typ_of_prec prec ^ ")") ^^ base_ternop_syntax Ops.single op v1 v2 v3))
    | _ -> (
        match single_bridge prec with
        | Some (widen, narrow) ->
            narrow (base_ternop_syntax Ops.single op (widen v1) (widen v2) (widen v3))
        | None -> base_ternop_syntax prec op v1 v2 v3)

  let binop_syntax prec op v1 v2 =
    match op with
    | (Ops.Threefry4x32_crypto | Ops.Threefry4x32_light | Ops.Uint4x32_to_prec_uniform_lane) as op
      ->
        let call fn v1 v2 =
          let open PPrint in
          group (string (fn ^ "(") ^^ v1 ^^ string ", " ^^ v2 ^^ string ")")
        in
        (* gh-ocannl-1867: the lane count is the RENDERED precision's -- the block the builtin this
           call names converts to -- whatever precision the lane index was sized for. *)
        let v2 =
          match (op, prec) with
          | Ops.Uint4x32_to_prec_uniform_lane, (Ops.Uint4x32_prec _ | Ops.Void_prec) -> v2
          | Ops.Uint4x32_to_prec_uniform_lane, _ when check_lane_bounds ->
              let prec_id = Builtins_cc.lane_precision_id (Ops.prec_string prec) in
              let open PPrint in
              string "OCANNL_CHECKED_LANE(" ^^ v2
              ^^ string (Printf.sprintf ", %d, %d)" (Ops.vec_unop_lanes prec) prec_id)
          | _ -> v2
        in
        C_syntax.rng_binop_syntax ~backend:"CC" ~call prec op v1 v2
    | _ -> (
        let infix prec v1 v2 =
          let op_prefix, op_infix, op_suffix = Ops.binop_c_syntax prec op in
          let open PPrint in
          group
            (string op_prefix ^^ v1 ^^ string op_infix
            ^^ ifflat (space ^^ v2) (nest 2 (break 1 ^^ v2))
            ^^ string op_suffix)
        in
        match single_bridge prec with
        | Some (widen, narrow) -> narrow (infix Ops.single (widen v1) (widen v2))
        | None -> infix prec v1 v2)

  (* gh-ocannl-1622: a value select renders as a GNU statement expression that evaluates both arms
     into [__auto_type] locals before selecting between them. The arms are then plain values, so the
     compiler if-converts ([fcsel] / [bsl] on AArch64, [cmov] / blends on x86) instead of branching
     around an arm's load, as it must for a short-circuiting [?:]. The locals take each arm's own C
     type and the final selection, [OCANNL_SELECT] ([Builtins_cc]), applies the usual arithmetic
     conversions to them, so the blend has EXACTLY the type and value of the [?:] spelling it
     replaces. A gate's zero literal has the arithmetic precision's type too. [OCANNL_SELECT] is
     that [?:] over the locals, except under gcc, which still branches on it at x86 (a float
     equality test, an arm converted to the result type) and gets a select of the bit patterns
     instead (gh-ocannl-1660). It is a true select, not a multiply by a mask: NaN, infinities and
     signed zeros pass unchanged. Inner blends shadow the names in their own block, and no arm can
     mention them. Only at the two compute precisions whose [?:] spellings above are the plain [Ops]
     ones; the bridged narrow precisions keep [?:]. *)
  let builtin_param_guards = Some C_syntax.C_guards

  let select_blend_policy () =
    (Backend_intf.effective_facts Backend_intf.cc_facts).select_blend_policy

  let select_blend_syntax prec =
    let blend truth a b =
      let open PPrint in
      group
        (string "({ __auto_type ocannl_sel_a__ ="
        ^^ nest 2 (break 1 ^^ a)
        ^^ string ";" ^^ break 1
        ^^ string "__auto_type ocannl_sel_b__ ="
        ^^ nest 2 (break 1 ^^ b)
        ^^ string ";" ^^ break 1 ^^ string "OCANNL_SELECT(" ^^ truth
        ^^ string ", ocannl_sel_a__, ocannl_sel_b__); })")
    in
    if Backend_intf.equal_select_blend_policy (select_blend_policy ()) No_blend then None
    else
      match prec with
      | Ops.Single_prec _ | Ops.Double_prec _ -> Some (C_syntax.Blend_truth blend)
      | _ -> None

  (* On native Windows (MSVCRT mingw-w64), [sin]/[cos]/[sinf]/[cosf] lose argument reduction past
     ~2^22 (gh-ocannl-2614), so route [Sin]/[Cos] through [Builtins_cc]'s Payne-Hanek helpers there
     while keeping non-Windows codegen byte-identical. *)
  let cc_unop_c_syntax prec op =
    if Sys.win32 then
      match (op, prec) with
      | Ops.Sin, (Ops.Single_prec _ | Ops.Half_prec _ | Ops.Bfloat16_prec _) ->
          ("ocannl_cc_sinf(", ")")
      | Ops.Cos, (Ops.Single_prec _ | Ops.Half_prec _ | Ops.Bfloat16_prec _) ->
          ("ocannl_cc_cosf(", ")")
      | Ops.Sin, _ -> ("ocannl_cc_sin(", ")")
      | Ops.Cos, _ -> ("ocannl_cc_cos(", ")")
      | _ -> Ops.unop_c_syntax prec op
    else Ops.unop_c_syntax prec op

  let unop_syntax prec op v =
    let call prec v =
      let op_prefix, op_suffix = cc_unop_c_syntax prec op in
      PPrint.(group (string op_prefix ^^ v ^^ string op_suffix))
    in
    match (op, single_bridge prec) with
    (* Heterogeneous op: the argument is uint4x32 whatever the result precision, so the float bridge
       must not wrap it (e.g. [fp8_to_single] on a uint4x32_t would not even compile); the builtin
       already returns the result precision's storage type. *)
    | Ops.Uint4x32_to_prec_uniform1, _ | _, None -> call prec v
    | _, Some (widen, narrow) -> narrow (call Ops.single (widen v))
end

let codegen_capabilities () =
  let module Config = CC_syntax_config (struct
    let procs = [||]
  end) in
  C_syntax.codegen_capabilities (module Config)

module Compile = C_syntax.Compile_driver (CC_syntax_config)

(* {2 The kernel code cache (gh-ocannl-1525)}

   The C compiler's cost is per kernel, and large: a [gpt2_mini_train] search candidate of 16
   kernels spent 10-37 s in it on mac-studio, so a cc search could time a handful of candidates in a
   budget. As on HIP and CUDA ([Kernel_code_cache], gh-ocannl-1314/1529), a batch compiles only the
   kernels no earlier compile in this process produced -- its misses, one library of them per batch
   -- and reuses the rest. A kernel's key is its canonical standalone source ([render_batch]'s
   [key_text]: the names it owns renamed, its segment index dropped) plus the toolchain it compiles
   under: the compiler command, the executable it resolves to, the kernel compiler flags and the
   link flags, the same identity the toolchain diagnosis keys on. A reused kernel is looked up in
   its library by the symbol it was compiled under. Process-local, bounded by [cc_kernel_cache_mib]
   (library file bytes); 0 disables it, and every batch compiles as one library of all its kernels,
   as before. Bypassed under device debugging, as on the GPUs. A library the cache holds stays
   loaded while it does; under OpenMP a library is never unloaded anyway. *)
let kernel_cache_capacity_bytes =
  lazy
    (Kernel_code_cache.check_capacity_mib ~key:"cc_kernel_cache_mib"
       (Utils.registered_int ~arg_name:"cc_kernel_cache_mib")
    * 1024 * 1024)

let kernel_cache : (Cc_compile.library * string) Kernel_code_cache.t =
  Kernel_code_cache.create ~capacity_bytes:(fun () -> Lazy.force kernel_cache_capacity_bytes)

let kernel_cache_stats () = Kernel_code_cache.stats kernel_cache

(* Held from the lookups of a batch's misses to their publication, so two domains compiling the same
   kernels compile them once. *)
let kernel_compile_lock = Stdlib.Mutex.create ()

let write_source_artifact ~name source =
  if Utils.settings.output_debug_files_in_build_directory then (
    let build_file = Utils.open_build_file ~extension:Backend_intf.cc_facts.source_extension name in
    Out_channel.output_string build_file.oc source;
    build_file.finalize ())

let compile_kernels ~batch ~names bindings (lowereds : Low_level.sealed_routine array) :
    procedure array =
  Compile_cost.record_reuse_capable ();
  let r =
    Compile.render_batch ~names bindings lowereds ~includes:Builtins_cc.includes
      ~builtins:Builtins_cc.builtins ()
  in
  let n = Array.length r.entries in
  Compile_cost.record_kernels ~rendered:n ~compiled:0;
  let all = List.init n ~f:Fn.id in
  let kernel_names = Array.map r.entries ~f:(fun (_, name, _) -> name) in
  (* The artifacts' name, as [Compile_driver.drive] derives it. *)
  let name =
    if batch then
      String.(strip ~drop:(equal_char '_') @@ common_prefix (Array.to_list kernel_names))
    else kernel_names.(0)
  in
  (* Not under device debugging, as on the GPUs, nor when the caller asked for the routine's library
     as an artifact ([output_dlls_in_build_directory]): what is kept is then the routine's own whole
     library, compiled as before. *)
  let enabled =
    Kernel_code_cache.enabled kernel_cache
    && (not (Utils.with_runtime_debug ()))
    && not (Utils.get_global_flag ~default:false ~arg_name:"output_dlls_in_build_directory")
  in
  (* One library of [idxs]. A library of every kernel in batch order compiles the routine's own
     source as [<name>.c]; any other is compiled as [<name>.part<k>.c], and the routine's full
     source is still written as [<name>.c] (what tests read through [Generated] does not depend on
     what the cache held). [.part<k>] is a spelling no routine name takes. *)
  let compile_group ~group ~n_groups idxs =
    let whole = n_groups = 1 && List.equal Int.equal idxs all in
    let part = if whole then "" else ".part" ^ Int.to_string group in
    (* Before the call: a failed compile was still given these kernels. *)
    Compile_cost.record_kernels ~rendered:0 ~compiled:(List.length idxs);
    let lib =
      let { part_weight = _; jobs; unit_min_bytes } = Cc_identity.split_settings () in
      let sources =
        if jobs <= 1 then [ r.assemble idxs ]
        else r.assemble_units idxs ~max_units:jobs ~min_unit_bytes:unit_min_bytes
      in
      (* Several units: the routine's full source is still [<name>.c] (read through [Generated]). *)
      if List.length sources > 1 && whole then write_source_artifact ~name (r.assemble all);
      try Compile_cost.time_device (fun () -> Cc_compile.compile_source ~name ~part sources)
      with exn ->
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        r.attribute idxs exn backtrace
    in
    (lib, lib.bytes)
  in
  let resolved =
    if not enabled then
      let lib, _ = compile_group ~group:0 ~n_groups:1 all in
      Array.map kernel_names ~f:(fun symbol -> (lib, symbol))
    else
      let toolchain =
        [
          compiler_command ();
          compiler_executable_identity (compiler_command ());
          kernel_compiler_flags ();
          Lazy.force kernel_link_flags;
        ]
      in
      let keys =
        Array.init n ~f:(fun i -> Kernel_code_cache.key ~parts:(toolchain @ [ r.key_text i ]))
      in
      let resolved =
        Kernel_code_cache.resolve kernel_cache ~lock:kernel_compile_lock ~keys
          ~options:(Array.create ~len:n toolchain) ~symbols:kernel_names
          ~compile_group:(fun ~group ~n_groups _ idxs -> compile_group ~group ~n_groups idxs)
          ()
      in
      (* The routine's own full source as [<name>.c], whatever was compiled (a whole-batch library
         wrote the same text there already). *)
      write_source_artifact ~name (r.assemble all);
      resolved
  in
  Array.mapi r.entries ~f:(fun i (kparams, name, _launch) ->
      let result, symbol = resolved.(i) in
      { result; kparams; bindings; name; symbol })

let%diagn_sexp compile ~(name : string) bindings (lowered : Low_level.sealed_routine) : procedure =
  (compile_kernels ~batch:false ~names:[| name |] bindings [| lowered |]).(0)

let%diagn_sexp compile_batch ~names bindings (lowereds : Low_level.sealed_routine array) :
    procedure array =
  compile_kernels ~batch:true ~names bindings lowereds

let%track3_sexp link_compiled ?lowered_bindings ~merge_buffer ~resolve ~runner_label ctx_buffers
    (code : procedure) =
  let _name : string = code.name in
  let stem = Utils.routine_artifact_stem code.name in
  (* The path only: the log tree is prepared for a write (gh-ocannl-2570) where a kernel is handed
     the file to open, so a routine that logs nothing leaves [log_files/] alone. *)
  let log_file = [%string "debug-%{runner_label}-%{stem}.log"] in
  let log_file_name = Utils.log_file_lookup log_file in
  (* When [lowered_bindings] is given (batch linking, e.g. fissioned segments of one routine), the
     static-index refs are shared: looked up by the [Static_idx] param's symbol rather than freshly
     minted, so one bindings assoc drives every procedure of the batch. *)
  let idx_ref s =
    match lowered_bindings with
    | Some lb -> Indexing.find_exn lb s
    | None -> Indexing.fresh_launch_param ()
  in
  let run_variadic =
    [%log_level
      0;
      let rec link :
          'a 'b 'idcs.
          'idcs Indexing.bindings ->
          kparam_source list ->
          ('a -> 'b) Ctypes.fn ->
          ('a -> 'b, 'idcs, 'p1, 'p2) Indexing.variadic =
       fun (type a b idcs) (binds : idcs Indexing.bindings) kparams (cs : (a -> b) Ctypes.fn) ->
        match (binds, kparams) with
        | Empty, [] -> Indexing.Result (Foreign.foreign ~from:code.result.lib code.symbol cs)
        | Bind _, [] -> invalid_arg "Cc_backend.link: too few static index params"
        | Bind (_, bs), Static_idx s :: ps -> Param_idx (idx_ref s, link bs ps Ctypes.(int @-> cs))
        | Empty, Static_idx _ :: _ -> invalid_arg "Cc_backend.link: too many static index params"
        | bs, Log_file_name :: ps ->
            (* The kernel opens its log with C's [fopen], whose failure it skips silently. *)
            let log_file_name = Utils.diagn_log_file log_file in
            Utils.require_artifact_dir log_file_name;
            Param_1 (ref (Some log_file_name), link bs ps Ctypes.(string @-> cs))
        | bs, Merge_buffer :: ps ->
            (* The device's merge buffer is a [buffer_loc] set (lazily) by a transfer routine;
               resolve it to the backend pointer at execution time. *)
            Param_2f (resolve, merge_buffer, link bs ps Ctypes.(ptr void @-> cs))
        | bs, Kparam_ptr tn :: ps ->
            let c_ptr =
              match Map.find ctx_buffers tn with
              | Some loc -> resolve loc
              | None ->
                  (* After gh-ocannl-333 there is no host array to fall back on: every in-context
                     node must be present in [ctx_buffers], put there by [Backends.allocate_delta]
                     before this link. The [buffer_loc -> base] resolution is backend-private (the
                     shared layer hands us locations, never pointers). *)
                  raise
                  @@ Utils.User_error
                       (Stdlib.Format.asprintf
                          "Cc_backend.link_compiled: node %a missing from context: %s"
                          Tn.Debug_name.pp (Tn.debug_name tn)
                          (Tn.debug_memory_mode tn.Tn.memory_mode_intent))
            in
            Param_2 (ref (Some c_ptr), link bs ps Ctypes.(ptr void @-> cs))
        | _, Kparam_serial_scratch _ :: _ -> invalid_arg "Cc_backend.link: CUDA scratch parameter"
        | _, (Kparam_pool_slab _ | Kparam_pool_slots _) :: _ ->
            Backend_intf.unexpected_pooled_kparam ~backend:"Cc_backend"
      in
      (* Reverse the input order because [Indexing.apply] will reverse it again. Important:
         [code.bindings] are traversed in the wrong order but that's OK because [link] only uses
         them to check the number of indices. *)
      let kparams = List.rev_map code.kparams ~f:(fun (_, p) -> p) in
      link code.bindings kparams Ctypes.(void @-> returning void)]
  in
  let bindings =
    match lowered_bindings with
    | Some lb -> lb
    | None -> Indexing.lowered_bindings code.bindings run_variadic
  in
  let%diagn_sexp work () : unit =
    [%log_result _name];
    (* Launch-side validation of the values the kernel is about to read, mirroring the GPU backends'
       [Static_idx] checks: a task scheduled without [Context.run]'s pre-dispatch check must not
       launch on an unassigned parameter (gh-ocannl-940). *)
    Indexing.validate_lowered_bindings ~width64:Utils.settings.large_models bindings;
    Indexing.apply run_variadic ();
    if Utils.debug_log_from_routines () then
      Utils.log_debug_routine_file ~log_file_name ~stream_name:runner_label
  in
  ( bindings,
    Task.Task
      {
        (* In particular, keep code alive so it doesn't get unloaded. *)
        context_lifetime = (ctx_buffers, code);
        description = "executes " ^ code.name ^ " on " ^ runner_label;
        work;
      } )
