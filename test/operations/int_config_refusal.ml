(* gh-ocannl-2920, gh-ocannl-2957, gh-ocannl-3008: every malformed integer/keyword setting
   (including [log_level], [cc_parallel_grid], [cc_vector_registers > 256], [*_kernel_cache_mib],
   [*_printf_fifo_size], [cuda_host_register_min_bytes], [toc_entry_minimal_span] and
   [tune_flip_profit_margin]) fails with [Utils.Invalid_config_value] naming the key, rather than
   raising a bare [Failure "Int.of_string"], [Invalid_argument], [Utils.User_error], or silently
   dropping it.

   Also pins: - [Low_level.virtualize_settings] is read on first use, so linking [arrayjit.ir]
   without compiling exits 0 even under [OCANNL_VIRTUALIZE_MAX_VISITS=x] and populates no
   [virtualize_*] records in [Utils.resolved_config ()]; -
   [Sketch_families.cpu_grid_rendering_disabled] propagates malformed [cc_parallel_chunks] and
   [cc_parallel_grid] ([Invalid_config_value]) instead of swallowing them into [None]; -
   [Train.tune_placements] propagates malformed [tune_flip_profit_margin] via [must_propagate]
   without a [Utils.User_error] special case; - malformed [log_level] fails cleanly at [Utils]
   initialization even from a bare executable ([tools/routine_artifact.exe]). *)

open Base
open Stdio
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Sspace = Ir.Schedule_space

let run_probe_action f =
  match f () with
  | label ->
      printf "OK:%s\n%!" label;
      Stdlib.exit 0
  | exception (Utils.Invalid_config_value { key; value; expected } as exn) ->
      eprintf "INVALID_CONFIG key=%s value=%S expected=%s printed=%s\n%!" key value expected
        (Exn.to_string exn);
      Stdlib.exit 10
  | exception exn ->
      eprintf "OTHER_EXN %s\n%!" (Exn.to_string exn);
      Stdlib.exit 11

let is_integer_kind = function
  | Utils.Integer | Utils.Exact_integer | Utils.Integer_or_unset -> true
  | Flag | Float_number | Keyword | Text | Positive_float_or_unset | Float_at_least _ -> false

let registered_integer_keys =
  List.filter_map Utils.config_key_defaults ~f:(fun (key, (kind, _)) ->
      Option.some_if (is_integer_kind kind) (key, kind))

let virtualize_config_keys =
  Set.of_list
    (module String)
    [
      "virtualize_max_visits";
      "virtualize_max_inline_reduction";
      "virtualize_max_inline_fanin";
      "virtualize_footprint_materialization";
      "inline_scalar_constexprs";
      "inline_simple_computations";
      "inline_complex_computations";
    ]

(* Pure IR matmul lowering -- no [Context.compile] -- so [Autotune.matmul_sketch_tree] is the first
   and only call site that forces [Sketch_families.cpu_grid_rendering_disabled]. *)
let make_small_matmul_opt () =
  let open Ll_test in
  let nn = 64 in
  let mk = node_factory ~first_id:29210 ~dims:[| nn; nn |] () in
  let a = mk "icr_mm_a" in
  let b = mk "icr_mm_b" in
  let c = mk "icr_mm_c" in
  materialize a;
  materialize b;
  materialize c;
  let i = sym () and j = sym () and k = sym () in
  let llc =
    loop_n i nn
      (loop_n j nn
         (seq
            (set c [| iter i; iter j |] (Ir.Low_level.Constant 0.))
            (loop_n k nn
               (set c
                  [| iter i; iter j |]
                  (add
                     (get c [| iter i; iter j |])
                     (mul (get a [| iter i; iter k |]) (get b [| iter k; iter j |])))))))
  in
  optimize ~materialized:[ a; b; c ] ~name:"icr_mm" llc

let make_tune_problem () =
  let n = 8 in
  let mav =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:7 ~offset:0. ~stride:0.5)
  in
  let mbv =
    Array.init (n * n) ~f:(Ll_test.cycle_flat ~dims:[| n; n |] ~modulus:5 ~offset:(-2.) ~stride:1.)
  in
  let ma = TDSL.ndarray mav ~label:[ "icr_ma" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let mb = TDSL.ndarray mbv ~label:[ "icr_mb" ] ~input_dims:[ n ] ~output_dims:[ n ] () in
  let%op mc = ma * mb in
  let%op t2 = relu mc in
  (t2, Train.forward t2)

let cpu_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    simd_vector = { Ir.Vector_file.bytes = 32; registers = 16 };
  }

let compile_trivial_on ~make =
  let a = TDSL.range 4 in
  let%op b = a + a in
  let comp = Train.forward b in
  Context_test.with_root ~make (fun root ->
      let _ctx, _routine = Context.compile root comp Ir.Indexing.Empty in
      "compiled")

let run_child mode extra =
  match mode with
  | "noop" ->
      run_probe_action (fun () ->
          let virt_records =
            List.count (Utils.resolved_config ()) ~f:(fun r ->
                Set.mem virtualize_config_keys r.Utils.key)
          in
          Printf.sprintf "noop virt_records=%d log_level=%d" virt_records Utils.settings.log_level)
  | "cc-codegen-tag" ->
      run_probe_action (fun () ->
          Context.Cc_backend.codegen_tag
            ~probes:
              {
                Context.Cc_backend.no_probes with
                compiler = Some "cc";
                target_fp = Some "fp";
                arch = Some "";
                simd = Some "";
                fma_chain = Some "";
                avx512 = Some false;
                native_vector_file = Some (16, 16);
                fp16 = Some `None;
                parallel_grid = Some `None;
              }
            ())
  | "cc-vector-bytes" ->
      run_probe_action (fun () -> Int.to_string (Context.Cc_backend.vector_bytes_setting ()))
  | "cc-vector-registers" ->
      run_probe_action (fun () ->
          Int.to_string (Context.Cc_backend.vector_file_setting ()).registers)
  | "cc-parallel-grid" ->
      run_probe_action (fun () ->
          match Ir.C_syntax.explicit_parallel_grid () with
          | None -> "auto"
          | Some `Dispatch -> "dispatch"
          | Some `Openmp -> "openmp"
          | Some `None -> "none")
  | "cc-parallel-chunks" ->
      run_probe_action (fun () ->
          match Ir.C_syntax.explicit_parallel_chunks () with
          | None -> "none"
          | Some n -> Int.to_string n)
  | "cc-grid-cap" ->
      run_probe_action (fun () ->
          Int.to_string (Lazy.force Ir.C_syntax.per_chunk_private_bytes_cap))
  | "cc-grid-floor" -> run_probe_action (fun () -> Int.to_string (Ir.C_syntax.grid_min_updates ()))
  | "cc-compile" -> run_probe_action (fun () -> compile_trivial_on ~make:(fun () -> Context.cpu ()))
  | "metal-kernel-cache" ->
      run_probe_action (fun () -> compile_trivial_on ~make:(fun () -> Context.metal ()))
  | "cuda-compile" ->
      run_probe_action (fun () -> compile_trivial_on ~make:(fun () -> Context.cuda ()))
  | "hip-kernel-cache" ->
      run_probe_action (fun () -> compile_trivial_on ~make:(fun () -> Context.hip ()))
  | "cuda-host-register" ->
      run_probe_action (fun () ->
          let a =
            Operation.init ~mutable_:true ~l:"icr_hr_a" ~prec:Ir.Ops.single ~o:[ 4 ]
              ~f:(fun _ -> 0.)
              ~grad_spec:Tensor.Prohibit_grad ()
          in
          let%op b = a + a in
          let comp = Train.forward b in
          Context_test.with_root
            ~make:(fun () -> Context.cuda ())
            (fun root ->
              let ctx, _routine = Context.compile root comp Ir.Indexing.Empty in
              let ba = Bigarray.Genarray.create Bigarray.float32 Bigarray.c_layout [| 4 |] in
              let host = Ir.Ndarray.as_array Ir.Ops.Single ba in
              ignore (Context.from_host ctx a.Tensor.value host : Context.t);
              "transferred"))
  | "cuda-device-open" ->
      run_probe_action (fun () ->
          Context_test.with_root ~make:(fun () -> Context.cuda ()) (fun _ctx -> "opened"))
  | "hip-device-open" ->
      run_probe_action (fun () ->
          Context_test.with_root ~make:(fun () -> Context.hip ()) (fun _ctx -> "opened"))
  | "virtualize-settings" ->
      run_probe_action (fun () ->
          let s = Ir.Low_level.virtualize_settings () in
          Printf.sprintf "%d:%d:%d" s.max_visits s.max_inline_reduction s.max_inline_fanin)
  | "virtualize-optimize" ->
      run_probe_action (fun () ->
          let open Ll_test in
          let mk = node_factory ~first_id:29200 ~dims:[| 4 |] () in
          let out = mk "icr_out" in
          materialize out;
          let i = sym () in
          let llc = loop_n i 4 (set out [| iter i |] (Ir.Low_level.Constant 1.)) in
          ignore (optimize ~materialized:[ out ] ~name:"icr_virt" llc : Ir.Low_level.optimized);
          "optimized")
  | "virtualize-mutate-then-optimize" ->
      run_probe_action (fun () ->
          let initial = (Ir.Low_level.virtualize_settings ()).max_visits in
          (Ir.Low_level.virtualize_settings ()).max_visits <- 1;
          let open Ll_test in
          let mk = node_factory ~first_id:29201 ~dims:[| 4 |] () in
          let out = mk "icr_out2" in
          materialize out;
          let i = sym () in
          let llc = loop_n i 4 (set out [| iter i |] (Ir.Low_level.Constant 1.)) in
          ignore (optimize ~materialized:[ out ] ~name:"icr_virt2" llc : Ir.Low_level.optimized);
          let after = (Ir.Low_level.virtualize_settings ()).max_visits in
          Printf.sprintf "initial=%d after=%d" initial after)
  | "multidev-num-devices" ->
      run_probe_action (fun () ->
          let ctx = Context.cpu ~threads:2 () in
          Context.release ctx;
          "multidev")
  | "stack-threshold" ->
      run_probe_action (fun () ->
          let tn = Ll_test.node_factory ~first_id:29202 ~dims:[| 4 |] () "icr_stack_tn" in
          match Ir.Tnode.most_local_materialized_mode tn with
          | Local -> "local"
          | On_device -> "on_device"
          | Virtual | Never_virtual | Effectively_constant -> "other")
  | "max-shape-error-origins" ->
      run_probe_action (fun () ->
          let a = TDSL.range 4 in
          let b = TDSL.range 4 in
          let%op c = a + b in
          ignore (Train.forward c : Ir.Assignments.comp);
          "inferred")
  | "sketch-tree" ->
      run_probe_action (fun () ->
          let opt = make_small_matmul_opt () in
          match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt with
          | None -> "no-site"
          | Some tree ->
              let has_chunk_witness =
                List.exists (Sspace.refutations tree) ~f:(fun (_, w) ->
                    String.is_prefix w ~prefix:"cc_parallel_chunks=1:")
              in
              if has_chunk_witness then "tree-chunk-witnessed" else "tree-unwitnessed")
  | "flip-abandon-ratio" ->
      run_probe_action (fun () -> Printf.sprintf "%.4f" (Autotune.flip_abandon_ratio ()))
  | "tune-placements" ->
      run_probe_action (fun () ->
          let t2, comp = make_tune_problem () in
          let ctx, _routine =
            Train.tune_placements ~inline_flips:1 ~beam_width:1 ~rounds:0 ~repeats:1 ~cache_dir:""
              ~placement_store:false ~log:false ~progress:false (Context.cpu ()) t2 comp
              Ir.Indexing.Empty
          in
          Context.release ctx;
          "tuned")
  | "registered-getter" -> (
      match extra with
      | Some key ->
          run_probe_action (fun () ->
              match Utils.registered_config_default key with
              | Some ((Utils.Integer | Utils.Exact_integer), _) ->
                  Int.to_string (Utils.registered_int ~arg_name:key)
              | Some (Utils.Integer_or_unset, _) ->
                  Option.value_map
                    (Utils.registered_int_or_unset ~arg_name:key)
                    ~default:"" ~f:Int.to_string
              | _ -> invalid_arg ("not a registered integer key: " ^ key))
      | None ->
          eprintf "registered-getter requires --key <name>\n%!";
          Stdlib.exit 2)
  | other ->
      eprintf "unknown probe mode: %s\n%!" other;
      Stdlib.exit 2

let clean_env = Fresh_process.strip_ocannl_env (Unix.environment ())
let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let run_probe ?(extra_env = []) ?key mode extra_args =
  let env = Array.append clean_env (Array.of_list extra_env) in
  let key_args = match key with Some k -> [ "--key"; k ] | None -> [] in
  Fresh_process.run ~env (("--probe" :: mode :: key_args) @ extra_args)

let run_exe_probe ~exe ?(extra_env = []) args =
  let env = Array.append clean_env (Array.of_list extra_env) in
  Fresh_process.run ~exe ~env args

let refused_runtime ~label ~key ~expected_substrings result =
  let ok =
    Fresh_process.matches ~stream:`Stderr ~exit:10
      ~contains:(("INVALID_CONFIG key=" ^ key) :: ("ocannl_" ^ key) :: expected_substrings)
      result
  in
  if not ok then Fresh_process.report ~label result;
  ok

let refused_startup ~label ~key ~value ~expected ((_, stdout, _) as result) =
  let expected_msg =
    Printf.sprintf "OCANNL: invalid setting ocannl_%s=%S: expected %s" key (String.strip value)
      expected
  in
  let ok =
    String.is_empty stdout
    && Fresh_process.matches ~stream:`Stderr ~exit:2 ~contains:[ expected_msg ] result
  in
  if not ok then Fresh_process.report ~label result;
  ok

let succeeded_with ~label ~stdout_substring result =
  let ok = Fresh_process.matches ~stream:`Stdout ~exit:0 ~contains:[ stdout_substring ] result in
  if not ok then Fresh_process.report ~label result;
  ok

(* Real read-site probes for every non-startup integer key this issue migrates (plus the cc_grid
   siblings). Any other registered non-startup integer key is probed through its registered getter
   below, so the claim derives its list from [Utils.config_key_defaults]. *)
let real_site_probe_for =
  Map.of_alist_exn
    (module String)
    [
      ("cc_backend_optimization_level", "cc-codegen-tag");
      ("cc_vector_bytes", "cc-vector-bytes");
      ("cc_vector_registers", "cc-vector-registers");
      ("cc_parallel_chunks", "cc-parallel-chunks");
      ("cc_grid_private_bytes_cap", "cc-grid-cap");
      ("cc_grid_min_updates", "cc-grid-floor");
      ("cc_kernel_cache_mib", "cc-compile");
      ("cc_kernel_part_weight", "cc-compile");
      ("cc_compile_unit_min_bytes", "cc-compile");
      ("virtualize_max_visits", "virtualize-settings");
      ("virtualize_max_inline_reduction", "virtualize-settings");
      ("virtualize_max_inline_fanin", "virtualize-settings");
      ("multidev_num_devices", "multidev-num-devices");
      ("stack_threshold_in_bytes", "stack-threshold");
      ("max_shape_error_origins", "max-shape-error-origins");
    ]

let run_parent routine_artifact_exe =
  (* 1. Registry-derived refusal claim over every registered integer key ([Integer],
     [Exact_integer], [Integer_or_unset]). Non-startup keys in [real_site_probe_for] are driven
     through their real library read sites; startup keys are driven through real [Utils]
     initialization. *)
  p_all ~min:30
    "every registered integer key refuses a malformed value with Invalid_config_value naming the \
     key"
    registered_integer_keys ~f:(fun (key, kind) ->
      let malformed = match kind with Utils.Exact_integer -> "2 " | _ -> "abc" in
      let expected =
        match kind with
        | Utils.Integer_or_unset -> "an integer, or nothing to leave it unset"
        | _ -> "an integer"
      in
      let flag = Printf.sprintf "--ocannl_%s=%s" key malformed in
      if Set.mem Utils.eager_config_keys key then
        refused_startup ~label:("startup/" ^ key) ~key ~value:malformed ~expected
          (run_probe "noop" [ flag ])
      else
        match Map.find real_site_probe_for key with
        | Some mode ->
            refused_runtime ~label:("real-site/" ^ key) ~key ~expected_substrings:[ expected ]
              (run_probe mode [ flag ])
        | None ->
            refused_runtime ~label:("getter/" ^ key) ~key ~expected_substrings:[ expected ]
              (run_probe ~key "registered-getter" [ flag ]));

  (* Pin that every real-site probe key (plus the startup, GPU-backend and unset-allowed debug
     integer keys) is actually registered as an integer kind in the registry: leaving any of them
     [plain] removes it from [registered_integer_keys] above and fails here. *)
  let registered_set = Set.of_list (module String) (List.map registered_integer_keys ~f:fst) in
  p_all
    "every integer key with a real-site probe (plus log_level, the GPU cache/split/host/printf \
     keys and the five unset-allowed debug integer keys) is registered as an integer kind"
    (Map.keys real_site_probe_for
    @ [
        "log_level";
        "metal_kernel_cache_mib";
        "cuda_kernel_cache_mib";
        "cuda_compile_program_min_kernels";
        "hip_kernel_cache_mib";
        "cuda_host_register_min_bytes";
        "cuda_printf_fifo_size";
        "hip_printf_fifo_size";
        "diff_max_distance_factor";
        "debug_log_prune_upto";
        "debug_log_truncate_children";
        "toc_entry_minimal_depth";
        "toc_entry_minimal_size";
      ])
    ~f:(fun key -> Set.mem registered_set key);
  p_all "grid and compile modes are registered as Keyword with default auto"
    [ "cc_parallel_grid"; "cc_compile_jobs"; "cuda_compile_programs" ] ~f:(fun key ->
      match Utils.registered_config_default key with
      | Some (Utils.Keyword, "auto") -> true
      | _ -> false);

  (* gh-ocannl-3008: use cold compiles so a cache hit cannot bypass the split settings. CUDA
     constructs its concurrent compiler only with kernel caching enabled. *)
  let split_refusal mode args (key, value) =
    refused_runtime
      ~label:(key ^ "=" ^ value)
      ~key ~expected_substrings:[]
      (run_probe mode (("--ocannl_" ^ key ^ "=" ^ value) :: args))
  in
  let split_success mode args values =
    let flags = List.map values ~f:(fun (key, value) -> "--ocannl_" ^ key ^ "=" ^ value) in
    succeeded_with ~label:(String.concat ~sep:" " flags) ~stdout_substring:"OK:compiled"
      (run_probe mode (flags @ args))
  in
  p_all "cc compile propagates Invalid_config_value naming the invalid split setting"
    [
      ("cc_kernel_part_weight", "-1");
      ("cc_compile_unit_min_bytes", "-1");
      ("cc_compile_jobs", "abc");
      ("cc_compile_jobs", "-1");
    ]
    ~f:(split_refusal "cc-compile" []);
  p_all "cc compile accepts auto, zero and positive split counts" [ " Auto "; "0"; " 2 " ]
    ~f:(fun jobs ->
      split_success "cc-compile" []
        [
          ("cc_compile_jobs", jobs);
          ("cc_kernel_part_weight", "0");
          ("cc_compile_unit_min_bytes", "0");
        ]);

  (* 2. [virtualize_settings] read on first use: linking [arrayjit.ir] without compiling exits 0
     even under a malformed virtualize cap env var and records no [virtualize_*] reads. *)
  p_all
    "linking arrayjit.ir without compiling exits 0 under malformed virtualize cap env vars and \
     reads no virtualize keys"
    [
      "OCANNL_VIRTUALIZE_MAX_VISITS=x";
      "OCANNL_VIRTUALIZE_MAX_INLINE_REDUCTION=x";
      "OCANNL_VIRTUALIZE_MAX_INLINE_FANIN=x";
    ] ~f:(fun env_var ->
      succeeded_with ~label:("lazy-noop/" ^ env_var) ~stdout_substring:"OK:noop virt_records=0"
        (run_probe ~extra_env:[ env_var ] "noop" []));
  p "first optimization under OCANNL_VIRTUALIZE_MAX_VISITS=x refuses with Invalid_config_value"
    (refused_runtime ~label:"virtualize-optimize" ~key:"virtualize_max_visits"
       ~expected_substrings:[ "an integer" ]
       (run_probe ~extra_env:[ "OCANNL_VIRTUALIZE_MAX_VISITS=x" ] "virtualize-optimize" []));
  p
    "virtualize_settings resolves OCANNL_VIRTUALIZE_MAX_VISITS=3 on first call and preserves an \
     in-process mutation to 1 across optimization"
    (succeeded_with ~label:"virtualize-mutate" ~stdout_substring:"OK:initial=3 after=1"
       (run_probe
          ~extra_env:[ "OCANNL_VIRTUALIZE_MAX_VISITS=3" ]
          "virtualize-mutate-then-optimize" []));

  (* 3. [toc_entry_minimal_span]: malformed spellings fail at startup with [Invalid_config_value]
     naming the key; valid ns/us/ms and empty spellings succeed. *)
  p_all "malformed toc_entry_minimal_span is refused at startup naming the key"
    [ "abms"; "ms"; "10s"; "x"; "-5ms" ] ~f:(fun value ->
      refused_startup ~label:("span=" ^ value) ~key:"toc_entry_minimal_span" ~value
        ~expected:"a non-negative integer followed by ns, us or ms, or nothing to leave it unset"
        (run_probe "noop" [ "--ocannl_toc_entry_minimal_span=" ^ value ]));
  p_all "valid toc_entry_minimal_span spellings (ns, us, ms, stripped/case, empty) succeed"
    [ "10ms"; "500us"; "100ns"; " 25MS "; "" ] ~f:(fun value ->
      succeeded_with ~label:("span-ok=" ^ value) ~stdout_substring:"OK:noop"
        (run_probe "noop" [ "--ocannl_toc_entry_minimal_span=" ^ value ]));

  (* 4. [Sketch_families.cpu_grid_rendering_disabled]: malformed [cc_parallel_chunks] and
     [cc_parallel_grid] propagate rather than being swallowed into [None]. *)
  p
    "Autotune.matmul_sketch_tree propagates Invalid_config_value on malformed cc_parallel_chunks \
     naming the key"
    (refused_runtime ~label:"sketch-tree/chunks=abc" ~key:"cc_parallel_chunks"
       ~expected_substrings:[ "an integer" ]
       (run_probe "sketch-tree"
          [ "--ocannl_cc_parallel_grid=auto"; "--ocannl_cc_parallel_chunks=abc" ]));
  p
    "Autotune.matmul_sketch_tree propagates Invalid_config_value on malformed cc_parallel_grid \
     naming the key"
    (refused_runtime ~label:"sketch-tree/grid=bogus" ~key:"cc_parallel_grid"
       ~expected_substrings:[ "auto, dispatch, openmp, none or false" ]
       (run_probe "sketch-tree" [ "--ocannl_cc_parallel_grid=bogus" ]));
  p_all
    "C_syntax.explicit_parallel_grid refuses malformed cc_parallel_grid with Invalid_config_value"
    [ "bogus"; ""; "   " ] ~f:(fun value ->
      refused_runtime ~label:("cc-parallel-grid=" ^ value) ~key:"cc_parallel_grid"
        ~expected_substrings:[ "auto, dispatch, openmp, none or false" ]
        (run_probe "cc-parallel-grid" [ "--ocannl_cc_parallel_grid=" ^ value ]));
  p_all "C_syntax.explicit_parallel_grid accepts every valid cc_parallel_grid spelling"
    [
      ("auto", "OK:auto");
      (" Auto ", "OK:auto");
      ("dispatch", "OK:dispatch");
      ("openmp", "OK:openmp");
      ("none", "OK:none");
      ("false", "OK:none");
      (" NONE ", "OK:none");
    ]
    ~f:(fun (value, expected_out) ->
      succeeded_with ~label:("cc-parallel-grid-ok=" ^ value) ~stdout_substring:expected_out
        (run_probe "cc-parallel-grid" [ "--ocannl_cc_parallel_grid=" ^ value ]));
  p "Autotune.matmul_sketch_tree with cc_parallel_chunks=1 still refutes CPU Grid shapes"
    (succeeded_with ~label:"sketch-tree/chunks=1" ~stdout_substring:"OK:tree-chunk-witnessed"
       (run_probe "sketch-tree"
          [
            "--ocannl_cc_parallel_grid=auto";
            "--ocannl_cc_parallel_chunks=1";
            "--ocannl_cc_grid_min_updates=0";
          ]));

  (* 5. [tune_flip_profit_margin]: malformed values raise [Invalid_config_value] naming the key,
     both directly and propagating through [Train.tune_placements] without a [User_error] arm. *)
  p_all
    "Autotune.flip_abandon_ratio refuses malformed, <1.0, non-finite and empty \
     tune_flip_profit_margin with Invalid_config_value" [ "abc"; "0.5"; "inf"; "nan"; "" ]
    ~f:(fun value ->
      refused_runtime ~label:("margin=" ^ value) ~key:"tune_flip_profit_margin"
        ~expected_substrings:[]
        (run_probe "flip-abandon-ratio" [ "--ocannl_tune_flip_profit_margin=" ^ value ]));
  p_all
    "Train.tune_placements propagates Invalid_config_value for malformed tune_flip_profit_margin"
    [ "abc"; "0.5"; "inf" ] ~f:(fun value ->
      refused_runtime
        ~label:("tune-placements/margin=" ^ value)
        ~key:"tune_flip_profit_margin" ~expected_substrings:[]
        (run_probe "tune-placements" [ "--ocannl_tune_flip_profit_margin=" ^ value ]));
  p "Train.tune_placements accepts a valid tune_flip_profit_margin=1.5"
    (succeeded_with ~label:"tune-placements/margin=1.5" ~stdout_substring:"OK:tuned"
       (run_probe "tune-placements" [ "--ocannl_tune_flip_profit_margin=1.5" ]));

  (* 6. gh-ocannl-2957: [log_level] startup refusal (including from a bare executable),
     [cc_vector_registers > 256] range refusal, [cc_kernel_cache_mib < 0] refusal, and positive
     controls for stripped valid integers and unset [Integer_or_unset]. *)
  p_all "malformed log_level is refused at Utils startup with Invalid_config_value naming the key"
    [
      ("cmdline-abc", "abc", [], [ "--ocannl_log_level=abc" ]);
      ("cmdline-empty", "", [], [ "--ocannl_log_level=" ]);
      ("env-spaces", "   ", [ "OCANNL_LOG_LEVEL=   " ], []);
    ]
    ~f:(fun (label, value, extra_env, extra_args) ->
      refused_startup ~label:("log-level/" ^ label) ~key:"log_level" ~value ~expected:"an integer"
        (run_probe ~extra_env "noop" extra_args));
  p_all "tools/routine_artifact.exe refuses malformed log_level cleanly with full printed message"
    [
      ("env-abc", "abc", [ "OCANNL_LOG_LEVEL=abc" ], []);
      ("cmdline-abc", "abc", [], [ "--ocannl_log_level=abc" ]);
    ]
    ~f:(fun (label, value, extra_env, extra_args) ->
      refused_startup
        ~label:("routine-artifact/log-level/" ^ label)
        ~key:"log_level" ~value ~expected:"an integer"
        (run_exe_probe ~exe:routine_artifact_exe ~extra_env
           ([ "--routine"; "icr_probe"; "--ext"; ".c" ] @ extra_args)));
  p "tools/routine_artifact.exe succeeds under valid OCANNL_LOG_LEVEL= 0 "
    (succeeded_with ~label:"routine-artifact/log-level-ok" ~stdout_substring:"icr_probe.c"
       (run_exe_probe ~exe:routine_artifact_exe ~extra_env:[ "OCANNL_LOG_LEVEL= 0 " ]
          [ "--routine"; "icr_probe"; "--ext"; ".c" ]));
  p_all "cc_vector_registers > 256 is refused with Invalid_config_value naming the key"
    [ "257"; "999" ] ~f:(fun value ->
      refused_runtime ~label:("cc-vector-registers=" ^ value) ~key:"cc_vector_registers"
        ~expected_substrings:[ "-1 (auto) or a count from 0 to 256" ]
        (run_probe "cc-vector-registers" [ "--ocannl_cc_vector_registers=" ^ value ]));
  p_all "negative cc_kernel_cache_mib is refused with Invalid_config_value naming the key"
    [ "-1"; "-64" ] ~f:(fun value ->
      refused_runtime ~label:("cc-kernel-cache=" ^ value) ~key:"cc_kernel_cache_mib"
        ~expected_substrings:[ "a non-negative integer (MiB)" ]
        (run_probe "cc-compile" [ "--ocannl_cc_kernel_cache_mib=" ^ value ]));
  p_all "valid stripped integers and unset Integer_or_unset settings are accepted"
    [
      ("noop", [ "--ocannl_log_level= 0 " ], "OK:noop virt_records=0 log_level=0");
      ("noop", [ "--ocannl_log_level= 1 " ], "OK:noop virt_records=0 log_level=1");
      ("cc-codegen-tag", [ "--ocannl_cc_backend_optimization_level= 2 " ], "OK:");
      ("cc-vector-bytes", [ "--ocannl_cc_vector_bytes= 16 " ], "OK:16");
      ("cc-vector-registers", [ "--ocannl_cc_vector_registers=-1" ], "OK:");
      ("cc-vector-registers", [ "--ocannl_cc_vector_registers=0" ], "OK:0");
      ("cc-vector-registers", [ "--ocannl_cc_vector_registers= 8 " ], "OK:8");
      ("cc-vector-registers", [ "--ocannl_cc_vector_registers=256" ], "OK:256");
      ("cc-parallel-chunks", [ "--ocannl_cc_parallel_chunks= 4 " ], "OK:4");
      ("cc-compile", [ "--ocannl_cc_kernel_cache_mib= 0 " ], "OK:compiled");
      ("cc-compile", [ "--ocannl_cc_kernel_cache_mib= 256 " ], "OK:compiled");
      ("stack-threshold", [ "--ocannl_stack_threshold_in_bytes= 8192 " ], "OK:local");
      ("noop", [ "--ocannl_debug_log_prune_upto= 4 " ], "OK:noop");
      ("noop", [ "--ocannl_debug_log_prune_upto=" ], "OK:noop");
      ("noop", [ "--ocannl_diff_max_distance_factor= 3 " ], "OK:noop");
      ("noop", [ "--ocannl_toc_entry_minimal_depth= 2 " ], "OK:noop");
      ("noop", [ "--ocannl_toc_entry_minimal_size= 10 " ], "OK:noop");
      ("noop", [ "--ocannl_debug_log_truncate_children= 5 " ], "OK:noop");
    ]
    ~f:(fun (mode, args, expected_out) ->
      succeeded_with
        ~label:("positive/" ^ mode ^ "/" ^ String.concat ~sep:" " args)
        ~stdout_substring:expected_out (run_probe mode args));

  (* 7. Backend-gated real-site probes for Metal, CUDA and HIP settings (gh-ocannl-2957). *)
  let metal_leg = Verdict.leg ~when_:(String.equal backend_name "metal") ~on:backend_name () in
  in_leg ~leg:metal_leg
    "Metal compile refuses malformed and negative metal_kernel_cache_mib with Invalid_config_value"
    (fun label ->
      p_all label
        [ ("abc", "an integer"); ("-1", "a non-negative integer (MiB)") ]
        ~f:(fun (value, expected) ->
          refused_runtime ~label:("metal-kernel-cache=" ^ value) ~key:"metal_kernel_cache_mib"
            ~expected_substrings:[ expected ]
            (run_probe "metal-kernel-cache" [ "--ocannl_metal_kernel_cache_mib=" ^ value ])));
  in_leg ~leg:metal_leg "Metal compile accepts valid metal_kernel_cache_mib values (0 and 64)"
    (fun label ->
      p_all label [ " 0 "; " 64 " ] ~f:(fun value ->
          succeeded_with
            ~label:("metal-kernel-cache-ok=" ^ value)
            ~stdout_substring:"OK:compiled"
            (run_probe "metal-kernel-cache" [ "--ocannl_metal_kernel_cache_mib=" ^ value ])));

  let cuda_leg = Verdict.leg ~when_:(String.equal backend_name "cuda") ~on:backend_name () in
  let cuda_split_args = [ "--ocannl_cuda_kernel_cache_mib=64"; "--ocannl_log_level=0" ] in
  in_leg ~leg:cuda_leg
    "CUDA compile propagates Invalid_config_value naming the invalid split setting" (fun label ->
      p_all label
        [
          ("cuda_compile_program_min_kernels", "abc");
          ("cuda_compile_program_min_kernels", "-1");
          ("cuda_compile_programs", "abc");
          ("cuda_compile_programs", "-1");
        ]
        ~f:(split_refusal "cuda-compile" cuda_split_args));
  in_leg ~leg:cuda_leg "CUDA compile accepts auto, zero and positive split counts" (fun label ->
      p_all label [ " Auto "; "0"; " 2 " ] ~f:(fun programs ->
          split_success "cuda-compile" cuda_split_args
            [ ("cuda_compile_programs", programs); ("cuda_compile_program_min_kernels", "0") ]));
  in_leg ~leg:cuda_leg
    "CUDA compile refuses malformed and negative cuda_kernel_cache_mib with Invalid_config_value"
    (fun label ->
      p_all label
        [ ("abc", "an integer"); ("-1", "a non-negative integer (MiB)") ]
        ~f:(fun (value, expected) ->
          refused_runtime ~label:("cuda-kernel-cache=" ^ value) ~key:"cuda_kernel_cache_mib"
            ~expected_substrings:[ expected ]
            (run_probe "cuda-compile" [ "--ocannl_cuda_kernel_cache_mib=" ^ value ])));
  in_leg ~leg:cuda_leg "CUDA compile accepts valid cuda_kernel_cache_mib values (0 and 64)"
    (fun label ->
      p_all label [ " 0 "; " 64 " ] ~f:(fun value ->
          succeeded_with ~label:("cuda-kernel-cache-ok=" ^ value) ~stdout_substring:"OK:compiled"
            (run_probe "cuda-compile" [ "--ocannl_cuda_kernel_cache_mib=" ^ value ])));
  in_leg ~leg:cuda_leg
    "CUDA device open refuses malformed and non-positive cuda_printf_fifo_size with \
     Invalid_config_value" (fun label ->
      p_all label
        [
          ("abc", "an integer, or nothing to leave it unset");
          ("0", "a positive integer (bytes), or nothing to leave it unset");
          ("-1", "a positive integer (bytes), or nothing to leave it unset");
        ]
        ~f:(fun (value, expected) ->
          refused_runtime ~label:("cuda-printf-fifo=" ^ value) ~key:"cuda_printf_fifo_size"
            ~expected_substrings:[ expected ]
            (run_probe "cuda-device-open"
               [
                 "--ocannl_log_level=2";
                 "--ocannl_debug_log_from_routines=true";
                 "--ocannl_cuda_printf_fifo_size=" ^ value;
               ])));
  in_leg ~leg:cuda_leg
    "CUDA device open accepts unset and valid positive cuda_printf_fifo_size values" (fun label ->
      p_all label [ ""; " 1048576 " ] ~f:(fun value ->
          succeeded_with ~label:("cuda-printf-fifo-ok=" ^ value) ~stdout_substring:"OK:opened"
            (run_probe "cuda-device-open"
               [
                 "--ocannl_log_level=2";
                 "--ocannl_debug_log_from_routines=true";
                 "--ocannl_cuda_printf_fifo_size=" ^ value;
               ])));
  let cuda_host_reg_leg =
    Verdict.sub_leg cuda_leg ~aggregation:`Environment
      ~when_:
        (lazy
          (Context_test.with_auto_root (fun ctx ->
               Option.value ~default:0 (Ll_test.debug_counter ctx "host_register_eligible_devices")
               > 0)))
      ~on:"cuda (integrated or no host-register support)"
  in
  in_leg ~leg:cuda_host_reg_leg
    "CUDA host transfer refuses malformed and negative cuda_host_register_min_bytes with \
     Invalid_config_value" (fun label ->
      p_all label
        [ ("abc", "an integer"); ("-1", "a non-negative integer (bytes)") ]
        ~f:(fun (value, expected) ->
          refused_runtime ~label:("cuda-host-register=" ^ value) ~key:"cuda_host_register_min_bytes"
            ~expected_substrings:[ expected ]
            (run_probe "cuda-host-register" [ "--ocannl_cuda_host_register_min_bytes=" ^ value ])));
  in_leg ~leg:cuda_host_reg_leg
    "CUDA host transfer accepts valid cuda_host_register_min_bytes values (0 and 4194304)"
    (fun label ->
      p_all label [ " 0 "; " 4194304 " ] ~f:(fun value ->
          succeeded_with
            ~label:("cuda-host-register-ok=" ^ value)
            ~stdout_substring:"OK:transferred"
            (run_probe "cuda-host-register" [ "--ocannl_cuda_host_register_min_bytes=" ^ value ])));

  let hip_leg = Verdict.leg ~when_:(String.equal backend_name "hip") ~on:backend_name () in
  in_leg ~leg:hip_leg
    "HIP compile refuses malformed and negative hip_kernel_cache_mib with Invalid_config_value"
    (fun label ->
      p_all label
        [ ("abc", "an integer"); ("-1", "a non-negative integer (MiB)") ]
        ~f:(fun (value, expected) ->
          refused_runtime ~label:("hip-kernel-cache=" ^ value) ~key:"hip_kernel_cache_mib"
            ~expected_substrings:[ expected ]
            (run_probe "hip-kernel-cache" [ "--ocannl_hip_kernel_cache_mib=" ^ value ])));
  in_leg ~leg:hip_leg "HIP compile accepts valid hip_kernel_cache_mib values (0 and 256)"
    (fun label ->
      p_all label [ " 0 "; " 256 " ] ~f:(fun value ->
          succeeded_with ~label:("hip-kernel-cache-ok=" ^ value) ~stdout_substring:"OK:compiled"
            (run_probe "hip-kernel-cache" [ "--ocannl_hip_kernel_cache_mib=" ^ value ])));
  in_leg ~leg:hip_leg
    "HIP device open refuses malformed and non-positive hip_printf_fifo_size with \
     Invalid_config_value" (fun label ->
      p_all label
        [
          ("abc", "an integer, or nothing to leave it unset");
          ("0", "a positive integer (bytes), or nothing to leave it unset");
          ("-1", "a positive integer (bytes), or nothing to leave it unset");
        ]
        ~f:(fun (value, expected) ->
          refused_runtime ~label:("hip-printf-fifo=" ^ value) ~key:"hip_printf_fifo_size"
            ~expected_substrings:[ expected ]
            (run_probe "hip-device-open"
               [
                 "--ocannl_log_level=2";
                 "--ocannl_debug_log_from_routines=true";
                 "--ocannl_hip_printf_fifo_size=" ^ value;
               ])));
  in_leg ~leg:hip_leg "HIP device open accepts unset and valid positive hip_printf_fifo_size values"
    (fun label ->
      p_all label [ ""; " 1048576 " ] ~f:(fun value ->
          succeeded_with ~label:("hip-printf-fifo-ok=" ^ value) ~stdout_substring:"OK:opened"
            (run_probe "hip-device-open"
               [
                 "--ocannl_log_level=2";
                 "--ocannl_debug_log_from_routines=true";
                 "--ocannl_hip_printf_fifo_size=" ^ value;
               ])))

let () =
  let argv = Stdlib.Sys.argv in
  let probe_mode = ref None in
  let probe_key = ref None in
  for i = 1 to Array.length argv - 2 do
    if String.equal argv.(i) "--probe" then probe_mode := Some argv.(i + 1)
    else if String.equal argv.(i) "--key" then probe_key := Some argv.(i + 1)
  done;
  match !probe_mode with
  | Some mode -> run_child mode !probe_key
  | None ->
      if Array.length argv < 2 then (
        eprintf "usage: %s <routine_artifact.exe>\n%!" argv.(0);
        Stdlib.exit 2);
      run_parent argv.(1)
