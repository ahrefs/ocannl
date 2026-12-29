(* gh-ocannl-596: the classification and the cache key agree, key by key.

   [digest_completeness] checks the registry's SHAPE: every key classified, every claimed component
   existing, no codegen-stage read classified code-borne. What review kept finding instead was the
   registry and the cache key disagreeing about one key -- a key classified [Keyed "backend"] that
   moved only the codegen tag, a [Keyed] key whose component never hashed it (its read in a
   codegen-stage module was all the stage check saw), a gate hashed raw where only its effective
   predicate bites. Each of those is mechanically visible: state the key, recompute the identity,
   and compare against what the classification promises. [digest_identity_flips] does that for a
   handful of representatives; this sweeps the classification itself.

   Over a fixed canonical form (the digest cannot move, so only the configuration does):

   - every [Keyed c] key is flipped and must move component [c] -- on the backends whose key
   computation reads it, which the table below names by the predicate the code itself uses, and
   nothing at all on the others; - every other key must not be READ while the key is computed: the
   computation runs with [Utils.accessed_global_args] emptied, in the plain regime and in the one
   where routine logs reach the kernel (where the gated reads happen), and what it records is
   compared against the classification. A read is the over-keying hazard whether or not the value
   happens to move anything: a non-[Keyed] key that reaches the key costs a full retune per flip; -
   the keys resolved once at startup, which a trace cannot see, are flipped through their resolver
   (a [Utils.settings] field, or the memoized numerics policy) and held to the same promise; the
   settings-borne set is DERIVED from [config.ml] and [utils.ml]'s [settings.field <- ...]
   assignments, so a new one cannot be swept by a config poke that changes nothing; - the
   search-shaping keys, whose defaults and kinds [Utils.config_key_defaults] owns, are flipped off
   their default too and must move nothing.

   That is stage 1: the registry against the key. Stage 2 is the oracle for the half both can get
   wrong together -- a key that changes the emitted kernel, is classified as leaving it alone
   (execution-neutral, placement-shaping, untimed-model), and is not hashed: every such key a
   compile reads is flipped, the probe recompiled, and a changed kernel under an unchanged key is
   reported by name. [compile_probe] runs with empty kernel code caches
   ([Ir.Kernel_code_cache.with_cold_caches], gh-ocannl-2478) so both the traced compile and every
   flip execute the backend's full compile and post-compile path rather than hitting the kernel
   cache; the traced compile pins [kernels_compiled > 0 && kernels_reused = 0] on every backend, and
   on [cc] every per-compile oracle-class key statically read in cc's modules
   ([Codegen_stage_modules.cc_modules]) outside [codegen_not_traced] must be traced. Because dynamic
   tracing sees only the running backend's reads, stage 2 also cross-checks [emitted_flips] /
   [emitted_exemptions] / [codegen_not_traced] / [settings_flips] statically against the same
   [Test_scan.Codegen_stage_modules.modules] set [digest_completeness] scans (gh-ocannl-2440), so a
   new GPU-only codegen-stage read fails on cc before merge rather than first turning a GPU loop
   red. [codegen_not_traced] stays disjoint from [emitted_exemptions] and is refused if
   [compile_probe] ever traces one of its keys, so a lazy/init-only exemption cannot silently weaken
   the dynamic flip oracle.

   Static cross-check boundary: reads the OCaml parse trees of [config.ml] and [utils.ml] and every
   module in [Test_scan.Codegen_stage_modules.modules] (all required present in the rule's response
   file, with no duplicate basenames) via [Test_scan.Config_key_scan.keys_by_file] (literal
   [~arg_name] reads and [Utils.settings] field/predicate reads), filtered to [Execution_neutral |
   Placement_shaping | Untimed_model]. Deliberately does not scan modules outside
   [Codegen_stage_modules.modules] (covered by dynamic tracing during [compile_probe] and by
   [digest_completeness]) or dynamic/forwarded key names (refused by [test_config_consistency]).

   A [Keyed] key the sweep cannot flip in-process says why ([unflippable]), is varied another way --
   the backend name through [cache_key_components]' argument, the two lazily resolved cc settings in
   child processes -- and the reason stays true: such a key must not be read per lookup by the key
   computation, or it could have been flipped. That table and the oracle's exemptions are the
   reviewable artifacts, printed below. *)

open Base
open Stdio
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module SC = Ir.Schedule_cache

let timing_identity =
  Some
    {
      Ir.Backend_intf.device_signature = "synthetic-device";
      toolchain_signature = Some (Sexp.Atom "synthetic-compiler");
    }

(* Which backends' key computation reads a key: the predicates the code that hashes it uses. *)
type scope =
  | Every_backend
  | Cpu
      (** the cc backend's own tag ([Schedulers.cpu_mma_limits]): the backends whose facts render on
          the host pool *)
  | Gpu
      (** [Backend_intf.binds_hardware_grid] of the backend's facts, which
          [Schedule_cache.codegen_tag] gates on *)
  | Cuda_hip  (** the CUDA and HIP backends' own tags *)
  | Cuda  (** the CUDA backend's own tag *)
  | Hip  (** the HIP backend's own tag *)
  | Metal  (** the Metal backend's own tag *)

let in_scope scope backend =
  match scope with
  | Every_backend -> true
  | Cpu -> Ir.Backend_intf.renders_on_host_pool (Context.backend_facts_of_name backend)
  | Gpu -> Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend)
  | Cuda_hip -> List.mem [ "cuda"; "hip" ] (String.lowercase backend) ~equal:String.equal
  | Cuda -> String.equal (String.lowercase backend) "cuda"
  | Hip -> String.equal (String.lowercase backend) "hip"
  | Metal -> String.equal (String.lowercase backend) "metal"

let scope_name = function
  | Every_backend -> "every backend"
  | Cpu -> "CPU backends"
  | Gpu -> "GPU backends"
  | Cuda_hip -> "CUDA and HIP"
  | Cuda -> "CUDA"
  | Hip -> "HIP"
  | Metal -> "Metal"

(* How a flip reaches the reader. *)
type resolver =
  | Per_lookup  (** stated in process; the reader resolves it on every call *)
  | Settings of (string -> (unit -> unit) option)
      (** sets a snapshot field directly and returns its restorer when the field changes *)
  | Numerics_policy  (** resolved into the memoized [Numerics] policy: re-resolved *)

(* The regime a flip is compared in: what is set before the baseline and the flipped key are
   computed alike. A gate's own keys bite only behind it, so they are flipped behind it. *)
type setup =
  | Routine_logs of bool
  | Log_level of int
  | Stated of string * string
      (** a key stated in process for the comparison: a gate that is itself a setting *)

(* A [Stated] setup the commandline states otherwise: an in-process statement outranks the
   environment and every profile, but [Utils.state_config] refuses to contradict the commandline
   (gh-ocannl-2354), so the regime cannot be established in this process and the flips that need it
   are not made. *)
exception Setup_outranked of string

type flip = {
  resolver : resolver;
  candidates : string list;
      (** values to state; the claim needs ONE that moves the component, so a box whose baseline
          already sits at one value still has the other to flip to *)
  under : setup list;
  scope : scope;
}

let flag = [ "true"; "false" ]

let config ?(under = []) ?(scope = Every_backend) candidates =
  { resolver = Per_lookup; candidates; under; scope }

let flip_field get set parse value =
  let prior = get () and next = parse value in
  if Poly.equal prior next then None
  else (
    set next;
    Some (fun () -> set prior))

let setting ?under ?scope flip candidates =
  { (config ?under ?scope candidates) with resolver = Settings flip }

let large_models_alias = "big_models"

let flip_large_models =
  flip_field
    (fun () -> Utils.settings.large_models)
    (fun value -> Utils.settings.large_models <- value)
    Bool.of_string

let flip_debug_files =
  flip_field
    (fun () -> Utils.settings.output_debug_files_in_build_directory)
    (fun value -> Utils.settings.output_debug_files_in_build_directory <- value)
    Bool.of_string

let logging = [ Routine_logs true; Log_level 2 ]

(* Every [Keyed] key, with how it is flipped -- or, in [unflippable], why it cannot be. Held equal
   to the class by the first claim below. *)
let keyed_flips =
  [
    ("tf32_matmuls", { (config flag) with resolver = Numerics_policy });
    ("narrow_compute_f32", { (config flag) with resolver = Numerics_policy });
    ("fp16_arithmetic", { (config [ "true"; "false" ]) with resolver = Numerics_policy });
    ("bf16_arithmetic", { (config [ "true"; "false" ]) with resolver = Numerics_policy });
    ("cc_backend_optimization_level", config ~scope:Cpu [ "1"; "2" ]);
    ("cc_backend_compiler_command", config ~scope:Cpu [ "flipped-cc" ]);
    ("cc_backend_arch_flags", config ~scope:Cpu [ "-mflipped-arch" ]);
    ("cc_backend_simd_flags", config ~scope:Cpu [ "-mflipped-simd" ]);
    ("cc_backend_fp_contract", config ~scope:Cpu [ "off"; "on" ]);
    ("cc_backend_fast_math", config ~scope:Cpu flag);
    ("cc_kernel_part_weight", config ~scope:Cpu [ "0"; "1" ]);
    ("debug_check_lane_bounds", config ~scope:Cpu flag);
    ("cc_vector_bytes", config ~scope:Cpu [ "0"; "64" ]);
    ("cc_vector_registers", config ~scope:Cpu [ "7"; "8" ]);
    ("cc_fp16_arithmetic", config ~scope:Cpu [ "none"; "promoted" ]);
    ("cc_parallel_grid", config ~scope:Cpu [ "none"; "openmp" ]);
    (* Read per compile, and only behind a parallel grid, so flipped behind one like the chunk
       count. *)
    ( "cc_grid_min_updates",
      config ~scope:Cpu ~under:[ Stated ("cc_parallel_grid", "openmp") ] [ "0"; "4096" ] );
    (* The chunk count reaches the emitted code only through a parallel grid, so it is flipped
       behind one: stating the mode probes nothing, and nothing is compiled here, so OpenMP serves
       on a box whose own [auto] resolves to no grid. *)
    ( "cc_parallel_chunks",
      config ~scope:Cpu ~under:[ Stated ("cc_parallel_grid", "openmp") ] [ "3"; "5" ] );
    ("large_models", setting flip_large_models flag);
    ( "log_level",
      setting ~under:[ Routine_logs true ]
        (flip_field
           (fun () -> Utils.settings.log_level)
           (fun value -> Utils.settings.log_level <- value)
           Int.of_string)
        [ "2"; "0" ] );
    ( "debug_log_from_routines",
      setting ~under:[ Log_level 2 ]
        (flip_field
           (fun () -> Utils.settings.debug_log_from_routines)
           (fun value -> Utils.settings.debug_log_from_routines <- value)
           Bool.of_string)
        flag );
    ("debug_log_to_stream_files", config ~under:logging flag);
    ( "output_debug_files_in_build_directory",
      setting ~under:[ Log_level 2 ] ~scope:Cuda_hip flip_debug_files flag );
    ("prefer_backend_uniformity", config ~under:logging flag);
    ("buffer_aliasing", config flag);
    ("gpu_graph_capture", config ~scope:Cuda_hip flag);
    ("cuda_fast_math", config ~scope:Cuda flag);
    ("hip_fast_math", config ~scope:Hip flag);
    ("hip_extra_compile_options", config ~scope:Hip [ "-fapprox-func"; "-freciprocal-math" ]);
    ("metal_fp_contract", config ~scope:Metal [ "auto"; "off" ]);
    ("cuda_ptx_target", config ~scope:Cuda [ "floor"; "native" ]);
    ("gpu_elide_covered_zeros", config ~scope:Gpu flag);
    ("model_default_tensorize", config ~scope:Cuda_hip flag);
    ("autotune_timing", config [ "isolated"; "queued" ]);
  ]

(* Components that move WITH a classified one by derivation, not by a second reading of the key: the
   codegen tag hashes what the numerics policy resolves to on this backend
   ([Backend_intf.codegen_capabilities_fingerprint], gh-ocannl-1117), so a policy flip may move it
   too. And the codegen tag hashes the device description's Key-class projection
   ([Backend_intf.limits_key]), whose [worker_pool_tag] field is the very pool decision the pool
   component renders, and the cc tag hashes the parallel-grid chunk count, whose auto value is four
   times the decided pool's width ([Cc_pool.parallel_grid_chunks_setting]) -- so a pool decision
   that changes moves codegen too, by those two routes and no other, which the pool-class children
   pin exactly (rog-nv-linux, a hybrid Core Ultra 9 275HX, is where both showed). Each listed pair
   is one fact under two views, which partitions the cache no finer than the classified component
   alone. *)
let derived_components = [ ("numerics", [ "codegen" ]); ("pool", [ "codegen" ]) ]

(* The [Keyed] keys the sweep varies through an argument or in a fresh process. *)
let unflippable =
  [
    ( "backend",
      "a parameter, not a lookup: backends are process-wide singletons, and the component is the \
       backend name the caller passes -- varied through that argument" );
    ( large_models_alias,
      "the compatibility alias initializes Utils.settings.large_models when large_models is unset \
       -- varied at startup in child processes" );
    ( "cc_pool_core_class",
      "resolved once, by the lazy [Cc_pool.pool_restriction] the first compile forces; the pool \
       tag it decides is what the component hashes -- varied in child processes, held to \
       separating exactly the pool decisions that differ and to moving codegen only through that \
       decision: its tag in the limits record, and the auto chunk count its width sets" );
    ( "cc_grid_private_bytes_cap",
      "resolved once, by the lazy [C_syntax.per_chunk_private_bytes_cap] the first compile forces; \
       the codegen tag hashes that resolved value -- varied in child processes" );
  ]

(* What the backend reaches besides its own name component -- through its facts, never its name
   (gh-ocannl-1723): the codegen tag gates on [binds_hardware_grid] and [seeds_untuned_default], and
   the timing component spells the [Queued_deep] policy's generation. *)
let facts_derived_components = [ "codegen"; "timing" ]

(* Run as a child with this flag, the executable prints its cache-key components (and, on a CPU
   backend, the pool width the cc backend decided) instead of sweeping. *)
let child_flag = "--components"

(* The keys resolved into [Utils.settings] but classified other than [Keyed]: flipped the same way,
   and held to moving nothing. With [keyed_flips]' [Settings] entries they must cover exactly what
   [config.ml] and [utils.ml] assign from configuration. *)
let settings_flips =
  [
    ( "fixed_state_for_init",
      setting
        (flip_field
           (fun () -> Utils.settings.fixed_state_for_init)
           (fun value -> Utils.settings.fixed_state_for_init <- value)
           (fun value -> Some (Int.of_string value)))
        [ "7"; "8" ] );
    ( "print_decimals_precision",
      setting
        (flip_field
           (fun () -> Utils.settings.print_decimals_precision)
           (fun value -> Utils.settings.print_decimals_precision <- value)
           Int.of_string)
        [ "9"; "3" ] );
    ( "check_half_prec_constants_cutoff",
      setting
        (flip_field
           (fun () -> Utils.settings.check_half_prec_constants_cutoff)
           (fun value -> Utils.settings.check_half_prec_constants_cutoff <- value)
           Float.of_string_opt)
        [ "100.0"; "200.0" ] );
    ( "default_prng_variant",
      setting
        (flip_field
           (fun () -> Utils.settings.default_prng_variant)
           (fun value -> Utils.settings.default_prng_variant <- value)
           Fn.id)
        [ "crypto"; "light" ] );
  ]

(* Values off a registered key's default, by its kind: [Utils.config_key_defaults] owns both. A
   keyword the read site's [~parse] rejects is fine: a key read while the cache key is computed is
   the finding, whether it raises or not. *)
let off_default (kind : Utils.config_value_kind) default =
  (* The default itself as well: where a source already states the off-default value, the default is
     the candidate that flips it. *)
  (fun off -> off @ [ default ])
  @@
  match kind with
  | Flag -> if String.equal default "true" then [ "false" ] else [ "true" ]
  | Integer | Exact_integer -> [ Int.to_string (Int.of_string default + 1) ]
  | Integer_or_unset ->
      [ (if String.is_empty default then "1" else Int.to_string (Int.of_string default + 1)) ]
  | Float_number -> [ Float.to_string ((Float.of_string default *. 2.) +. 1.) ]
  | Keyword -> [ "flipped-mode" ]
  | Text -> [ "flipped-text" ]
  | Positive_float_or_unset -> [ "1.5" ]
  | Float_at_least { floor } -> [ Float.to_string (floor +. 3.) ]

(* Stage 2 (gh-ocannl-596's codegen-diff oracle). Stage 1 checks the registry against the key; it
   cannot see a key that changes the emitted kernel, is classified neither [Keyed] nor
   search-shaping, AND is not hashed -- both halves agree, and both are wrong. [buffer_aliasing] was
   exactly that until gh-ocannl-572's review: dropping the [restrict] qualifier is a textual change
   in the emitted C no part of the registry knew about. So every key a compile reads whose class
   promises an unchanged kernel -- execution-neutral, placement-shaping, untimed-model -- is flipped
   here, the kernel recompiled, and a changed kernel under an unchanged key is an under-keying,
   reported by name. The other classes are out by their own statements: [Search_shaping] shapes the
   untuned default pipeline, which a cached winner replays its own ops over, so a different default
   kernel under one key is what the class says; and a [Code_borne] key changes the lowered code, so
   the digest carries it, and a flip of one the probe does not exercise (online softmax on a probe
   with no attention) could never fail here (Codex P2, round 2). That class's guards are
   [digest_completeness]'s check 3 (no code-borne key read at codegen) and the representatives of
   [digest_identity_flips].

   Which keys a compile reads is TRACED, not listed, so a key that starts being read at compile time
   joins the oracle the day it does; this table must then give it values, or the first claim of the
   stage names it. Rows for keys this backend's compile does not read are other backends'. The
   settings-borne keys take their values from [settings_flips]. *)
let emitted_flips =
  [
    ("cc_backend_post_compile_timeout", [ "2.5" ]);
    ("cc_compile_jobs", [ "1"; "4" ]);
    ("cc_compile_unit_min_bytes", [ "0"; "1048576" ]);
    ("cuda_compile_programs", [ "1"; "4" ]);
    ("cuda_compile_program_min_kernels", [ "1"; "64" ]);
    ("cuda_host_register_min_bytes", [ "0"; "1" ]);
    ("output_dlls_in_build_directory", flag);
    ("output_prec_in_ll_files", flag);
    ("cd_ident_style", [ "name_only"; "name_and_label" ]);
  ]

(* Read at compile time, in the classes the oracle covers, and deliberately not flipped. *)
let emitted_exemptions =
  [
    ( "ll_ident_style",
      "identifier spelling: the canonical rendering alpha-renames identifiers away, and code that \
       differs only in their names compiles to the same kernel -- a changed text is what the key \
       is right to ignore" );
    ( "cc_backend_verify_codesign",
      "a check on the compiled library, which signs it or refuses it and never touches the source: \
       stated on a host without codesign (every Linux CI box) it refuses every compile, so no \
       kernel comes back to compare" );
    ( "build_files_prefix",
      "it moves the very artifacts this oracle reads, and Generated refuses a set prefix" );
  ]

(* Statically read in a codegen-stage module, in the classes the oracle covers, and NOT traced by a
   cold, post-init [compile_probe] (resolved once by a module-level [lazy], read only at device
   init, or read behind a setting that is off by default). Kept separate from [emitted_exemptions]
   so a key listed here fails immediately if [compile_probe] ever starts reading it per compile
   instead of silently bypassing the dynamic flip oracle. *)
let codegen_not_traced =
  [
    ( "cc_backend_probe_cache",
      "read only inside module-level lazy toolchain probes (Cc_toolchain.cached_probe); memoizes \
       probe results on disk without altering emitted source" );
    ( "cc_kernel_cache_mib",
      "resolved once by the module-level lazy Cc_backend.kernel_cache_capacity_bytes; bounds \
       in-process compiled-kernel cache capacity without altering emitted source" );
    ( "cuda_kernel_cache_mib",
      "resolved once by the module-level lazy Cuda_backend.kernel_cache_capacity_bytes; bounds \
       in-process compiled-kernel cache capacity without altering emitted source" );
    ( "hip_kernel_cache_mib",
      "resolved once by the module-level lazy Hip_backend.kernel_cache_capacity_bytes; bounds \
       in-process compiled-kernel cache capacity without altering emitted source" );
    ( "metal_kernel_cache_mib",
      "resolved once by the module-level lazy Metal_backend.kernel_cache_capacity_bytes; bounds \
       in-process compiled-kernel cache capacity without altering emitted source" );
    ( "hip_scratch_validation",
      "resolved once by the module-level lazy Hip_backend.hip_scratch_validation; gates pre-launch \
       scratch-size validation without altering emitted source" );
    ( "schedule_log_declines",
      "resolved once by the module-level lazy C_syntax.log_declines; logs rendering declines to \
       stderr without altering emitted source" );
    ( "schedule_log_launches",
      "resolved once by the module-level lazy Schedule.log_launches; logs launch geometry to \
       stderr without altering emitted source" );
    ( "cuda_printf_fifo_size",
      "read once at device initialization under debug_log_from_routines; sets the device printf \
       FIFO size without altering emitted source" );
    ( "hip_printf_fifo_size",
      "read once at device initialization under debug_log_from_routines; sets the device printf \
       FIFO size without altering emitted source" );
    ( "debug_check_upload_arenas",
      "resolved once by the module-level lazy Backends.debug_check_upload_arenas; checks upload \
       arena ownership without altering emitted source" );
    ( "legality_crosscheck",
      "resolved once by the module-level lazy Affine.crosscheck_enabled; compares two legality \
       analyses and reports a divergence without altering emitted source" );
    ( "log_buffer_aliasing",
      "read only once buffer_aliasing has planned live spans, and buffer_aliasing is off by \
       default; prints the candidates to stderr without altering emitted source" );
    ( "multidev_num_devices",
      "resolved once by the lazy in Schedulers.Multidev's num_devices; sets how many devices open \
       without altering emitted source" );
  ]

(* [~lower_only] stops the compile once the lowered code is canonicalized, before anything is
   rendered or handed to a compiler. *)
exception Lowered

let canonical_of ?(lower_only = false) ctx =
  let a =
    TDSL.ndarray [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] ~label:[ "cka_a" ] ~output_dims:[ 8 ] ()
  in
  let c = TDSL.O.(relu a + a) in
  let canon = ref None in
  (try
     ignore
       (Context.compile
          ~lowered_transform:(fun opt ->
            canon := Some (SC.canonicalize ~static_indices:[] opt);
            if lower_only then raise Lowered;
            [ opt ])
          ctx (Train.forward c) Ir.Indexing.Empty
         : Context.t * Context.routine)
   with exn when lower_only && Option.is_some !canon -> ignore (exn : exn));
  Option.value_exn ~here:[%here] !canon

(* Whether the commandline states [key] as something other than [value]: the one source an
   in-process statement cannot outrank, since [Utils.state_config] refuses the contradiction
   (gh-ocannl-2354). *)
let commandline_contradicts key value =
  match Utils.read_cmdline_var key with Some (v, _) -> not (String.equal v value) | None -> false

(* Whether the in-process statement is where [key] now resolves from, stating [value]. *)
let stated_in_process key value =
  match Utils.profile_key_source key with
  | Some (v, Utils.From_in_process) -> String.equal v value
  | Some _ | None -> false

let with_setup setups f =
  let level0 = Utils.settings.log_level and logs0 = Utils.settings.debug_log_from_routines in
  let stated =
    List.filter_map setups ~f:(function
      | Stated (key, value) -> Some (key, value, Utils.stated_config key)
      | Routine_logs _ | Log_level _ -> None)
  in
  let restore () =
    Utils.settings.log_level <- level0;
    Utils.settings.debug_log_from_routines <- logs0;
    List.iter stated ~f:(fun (key, _, previous) ->
        match previous with
        | None -> Utils.unstate_config key
        | Some data -> Utils.state_config ~key ~data)
  in
  Exn.protect ~finally:restore ~f:(fun () ->
      List.iter setups ~f:(function
        | Routine_logs on -> Utils.settings.debug_log_from_routines <- on
        | Log_level level -> Utils.settings.log_level <- level
        | Stated (key, value) ->
            if commandline_contradicts key value then raise (Setup_outranked key);
            Utils.state_config ~key ~data:value;
            if not (stated_in_process key value) then raise (Setup_outranked key));
      f ())

let resync = function
  | Per_lookup | Settings _ -> ()
  | Numerics_policy -> Ir.Numerics.set_policy (Ir.Numerics.default ())

(* Whether stating [value] would change nothing: the key already resolves to it, from whatever
   source (Codex P2, round 5) -- a candidate equal to its baseline is no flip, and a claim that
   nothing moved under it would be vacuous. A key no source states resolves to its read site's
   default, which this cannot see; every table therefore carries a candidate off that default. *)
let same_as_baseline key value =
  let norm v = String.lowercase (String.strip v) in
  match Utils.profile_key_source key with
  | Some (current, _) -> String.equal (norm current) (norm value)
  | None -> false

(* Run [f] with a different effective value. The commandline can block a statement, while a snapshot
   field is varied directly and restored after the probe. *)
let with_flip key value resolver f =
  match resolver with
  | _ when commandline_contradicts key value -> None
  | Settings flip -> Option.map (flip value) ~f:(fun restore -> Exn.protect ~f ~finally:restore)
  | _ when same_as_baseline key value -> None
  | _ ->
      let previous = Utils.stated_config key in
      Utils.state_config ~key ~data:value;
      let restore () =
        (match previous with
        | None -> Utils.unstate_config key
        | Some data -> Utils.state_config ~key ~data);
        resync resolver
      in
      if not (stated_in_process key value) then (
        restore ();
        None)
      else
        Some
          (Exn.protect
             ~f:(fun () ->
               resync resolver;
               f ())
             ~finally:restore)

let components_of ?(facts_of = Context.backend_facts_of_name) ctx canon ~backend =
  let regime =
    SC.resolve_regime ~facts:(facts_of backend) ~limits:(Context.hardware_limits ctx)
      ~capabilities:(Context.codegen_capabilities ctx)
      ~backend ()
  in
  Option.value_exn ~here:[%here] (SC.cache_key_components ~timing_identity ~regime canon)
  |> List.map ~f:(fun (c, v) -> (Utils.key_component_name c, v))

let () =
  if Array.mem Stdlib.Sys.argv child_flag ~equal:String.equal then (
    let ctx = Context.auto () in
    let backend = Context.backend_name ctx in
    (* Lowered and canonicalized, never compiled: a child states a cc grid mode the host's compiler
       may lack (clang without libomp), and the components need no kernel -- the codegen and pool
       tags force the two lazies themselves. *)
    let canon = canonical_of ~lower_only:true ctx in
    List.iter (components_of ctx canon ~backend) ~f:(fun (name, value) ->
        printf "component\t%s\t%s\n" name value);
    if not (Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend)) then
      printf "pool-tag\t%s\n" (Context.Cc_backend.pool_tag ());
    (* The codegen tag as it would read without the pool decision in the limits record: what must
       not move across pool classes, if the decision is all a pool class changes. *)
    if not (Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend)) then
      printf "pool-width\t%d\n" (Context.Cc_backend.effective_pool_width ());
    printf "codegen-sans-pool\t%s\n"
      (SC.codegen_tag
         ~facts:(Context.backend_facts_of_name backend)
         ~limits:{ (Context.hardware_limits ctx) with Ir.Backend_intf.worker_pool_tag = None }
         ~capabilities:(Context.codegen_capabilities ctx)
         ());
    Out_channel.flush stdout;
    Stdlib.exit 0)

let () =
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  Verdict.in_leg
    ~leg:(Verdict.leg ~when_:(String.equal backend "hip") ~on:backend ())
    "HIP cache identity contains the selected production math switches, including the default \
     regime"
    (fun label ->
      let switches =
        Ir.Compiler_options.render
          (Ir.Compiler_options.hip_math_options ~fast_math:(Ir.Cuda_like_config.hip_fast_math ()))
      in
      let tag = Option.value (Context.hardware_limits ctx).codegen_tag ~default:"" in
      Stdio.eprintf "HIP cache math switches: %s; backend tag: %s\n" switches tag;
      Verdict.p label (String.is_substring tag ~substring:("/hiprtc-math:" ^ switches)));
  (* A flip the commandline outranks is not made, and says so as a skip rather than leaving a claim
     that reads as if it had been (Codex P2, round 3): rerunning a test with an [--ocannl_<key>]
     argument is supported, and the key it states is the one this run cannot flip. An ambient
     [OCANNL_<KEY>] no longer outranks a flip: the in-process statement is above it
     (gh-ocannl-2354). Announced, not printed: which keys are stated is the run's, and the golden
     holds no row per key (gh-ocannl-1819; the [-outranked] rule pins it). *)
  let outranked = ref [] in
  (* The [-outranked] rule forces these skips on every box, where the plain run makes the flips: its
     records must not read as the fleet never covering them. *)
  let forced_outranked = Array.mem Stdlib.Sys.argv "outranked" ~equal:String.equal in
  let skip_outranked ~what key =
    outranked := (what, key) :: !outranked;
    Verdict.announce_skip
      ~aggregation:
        (if forced_outranked then
           `Outside_sweep
             (Verdict.Plain_run
                { alias = "test/operations/runtest-cache_key_agreement"; forcing = "outranked" })
         else `Environment)
      ~backend:(Context.backend_name ctx)
      (Printf.sprintf
         "%s of %s: the key, or the regime it is flipped in, is stated on the commandline, or \
          already resolves to every candidate value"
         what key)
  in
  let backend = Context.backend_name ctx in
  (* A backend-uniform golden cannot say which backend the sweep ran on (gh-ocannl-622). *)
  eprintf "cache_key_agreement: sweeping on the %s backend (not part of the golden)\n%!" backend;
  (* Before the first compile, as [Generated] requires: [canonical_of] compiles, and with debug
     artifacts configured on it would write through [build_files/] before [init]'s cleanup and
     symlink refusals ran (Codex P1, round 1). *)
  Test_utils.Generated.init ~backend_name:backend;
  let canon = canonical_of ctx in
  let components () = components_of ctx canon ~backend in
  let moved before after =
    List.filter_map (List.zip_exn before after) ~f:(fun ((name, a), (_, b)) ->
        Option.some_if (not (String.equal a b)) name)
  in
  (* What the key computation reads per lookup, in [setups]' regime. *)
  let reads ?(components = components) setups =
    let saved = Hash_set.to_list Utils.accessed_global_args in
    Hash_set.clear Utils.accessed_global_args;
    let read =
      Exn.protect
        ~f:(fun () ->
          ignore (with_setup setups components : (string * string) list);
          Hash_set.to_list Utils.accessed_global_args)
        ~finally:(fun () -> List.iter saved ~f:(Hash_set.add Utils.accessed_global_args))
    in
    Set.of_list (module String) read
  in
  let keyed =
    List.concat_map Utils.config_key_classification ~f:(fun (c, _, keys) ->
        match c with
        | Utils.Keyed component ->
            List.map keys ~f:(fun k -> (k, Utils.key_component_name component))
        | _ -> [])
  in
  let keyed_names = Set.of_list (module String) (List.map keyed ~f:fst) in
  let tabled =
    Set.of_list (module String) (List.map keyed_flips ~f:fst @ List.map unflippable ~f:fst)
  in
  (* 1. The tables cover the [Keyed] class exactly: a key added to it is flipped from the day it is
     classified, and a key that leaves it does not keep a stale row. *)
  p_empty ~min:20 "the flip and unflippable tables cover exactly the Keyed class"
    ~over:(Set.to_list keyed_names)
    (Set.to_list (Set.union (Set.diff keyed_names tabled) (Set.diff tabled keyed_names)));
  (* 2. The assignments in [config.ml] and [utils.ml] own the coverage set for field and startup
     flips, and the codegen-stage modules (shared with [digest_completeness]) own the static
     compile-time read set cross-checked in stage 2 (gh-ocannl-2440). *)
  let expanded_argv = Test_scan.Scan_argv.expand Stdlib.Sys.argv in
  let source_files =
    Test_scan.Config_key_scan.sources_among (Array.to_list (Array.subo expanded_argv ~pos:1))
  in
  let duplicate_basenames = Test_scan.Config_key_scan.duplicate_basenames source_files in
  let settings_sources = Test_scan.Config_key_scan.settings_sources in
  let expected_sources = settings_sources @ Test_scan.Codegen_stage_modules.modules in
  let present_basenames =
    List.map source_files ~f:Stdlib.Filename.basename |> Set.of_list (module String)
  in
  let missing_sources =
    List.filter expected_sources ~f:(fun base -> not (Set.mem present_basenames base))
  in
  List.iter missing_sources ~f:(fun base ->
      eprintf "cache_key_agreement: expected source missing from arguments: %s\n" base);
  List.iter duplicate_basenames ~f:(fun base ->
      eprintf "cache_key_agreement: duplicate source basename in arguments: %s\n" base);
  p_empty ~min:8
    "the source scan covers config.ml, utils.ml and every codegen-stage module without duplicate \
     basenames"
    ~over:expected_sources
    (missing_sources @ duplicate_basenames);
  let settings_borne =
    List.filter source_files ~f:(fun path ->
        List.mem settings_sources (Stdlib.Filename.basename path) ~equal:String.equal)
    |> Test_scan.Config_key_scan.settings_initializers |> Map.data |> List.concat
    |> Set.of_list (module String)
  in
  let codegen_by_file =
    let codegen_sources =
      List.filter source_files ~f:(fun path ->
          List.mem Test_scan.Codegen_stage_modules.modules (Stdlib.Filename.basename path)
            ~equal:String.equal)
    in
    Test_scan.Config_key_scan.keys_by_file codegen_sources
  in
  let codegen_read = List.map codegen_by_file ~f:snd |> Set.union_list (module String) in
  let codegen_readers key =
    List.filter_map codegen_by_file ~f:(fun (base, keys) -> Option.some_if (Set.mem keys key) base)
  in
  let flipped_through_settings =
    List.filter_map keyed_flips ~f:(fun (key, flip) ->
        match flip.resolver with Settings _ -> Some key | Per_lookup | Numerics_policy -> None)
    @ List.map settings_flips ~f:fst @ [ large_models_alias ]
    |> Set.of_list (module String)
  in
  p_empty ~min:6
    "every key resolved into Utils.settings is flipped through its field or startup resolution, \
     and only those"
    ~over:(Set.to_list settings_borne)
    (Set.to_list
       (Set.union
          (Set.diff settings_borne flipped_through_settings)
          (Set.diff flipped_through_settings settings_borne)));
  (* 3. Each [Keyed] key moves its own component where its scope says the key computation reads it,
     and nothing elsewhere. *)
  let outcome ?(components = components) (key, flip) =
    let component = List.Assoc.find_exn keyed key ~equal:String.equal in
    (* Reapply the regime for each probe so gated reads see it on both sides of the flip. *)
    let in_regime () = with_setup flip.under components in
    let flips =
      match in_regime () with
      | exception Setup_outranked gate ->
          eprintf "%s: its regime needs %s, which the commandline states otherwise\n" key gate;
          []
      | before ->
          List.filter_map flip.candidates ~f:(fun value ->
              match with_flip key value flip.resolver in_regime with
              | None -> None
              | Some after -> Some (value, moved before after)
              | exception exn ->
                  eprintf "%s=%s: computing the key raised %s\n" key value (Exn.to_string exn);
                  Some (value, [ "<raised>" ]))
    in
    (key, component, flip.scope, flips)
  in
  let outcomes = List.map keyed_flips ~f:outcome in
  let took_effect =
    List.filter outcomes ~f:(fun (key, _, _, flips) ->
        if List.is_empty flips then skip_outranked ~what:"the Keyed flip" key;
        not (List.is_empty flips))
  in
  let here, elsewhere =
    List.partition_tf took_effect ~f:(fun (_, _, scope, _) -> in_scope scope backend)
  in
  let describe flips =
    String.concat ~sep:"; "
      (List.map flips ~f:(fun (value, moved) ->
           value ^ " moved [" ^ String.concat ~sep:", " moved ^ "]"))
  in
  p_all ~min:8 "every Keyed key the running backend hashes moves its own component when flipped"
    here ~f:(fun (key, component, _, flips) ->
      let ok =
        List.exists flips ~f:(fun (_, moved) -> List.mem moved component ~equal:String.equal)
      in
      if not ok then
        eprintf "%s is classified Keyed %S, but no flip moved it: %s\n" key component
          (describe flips);
      ok);
  (* And no other component, beyond what [derived_components] says follows from it: a flip that also
     moves a component its classification does not name is over-keying there, or a misclassification
     (Codex P2, round 1). A candidate equal to the baseline moves nothing and passes. *)
  p_all ~min:8 "and no Keyed flip moves a component its classification does not account for" here
    ~f:(fun (key, component, _, flips) ->
      let allowed =
        component
        :: Option.value ~default:[]
             (List.Assoc.find derived_components component ~equal:String.equal)
      in
      let ok =
        List.for_all flips ~f:(fun (_, moved) ->
            List.for_all moved ~f:(List.mem allowed ~equal:String.equal))
      in
      if not ok then
        eprintf "%s is classified Keyed %S, but a flip moved another component: %s\n" key component
          (describe flips);
      ok);
  p_all ~min:1 "every Keyed key outside the running backend's scope moves nothing when flipped"
    elsewhere ~f:(fun (key, _, scope, flips) ->
      let ok = List.for_all flips ~f:(fun (_, moved) -> List.is_empty moved) in
      if not ok then
        eprintf "%s is hashed only on %s, yet a flip moved the %s key\n" key (scope_name scope)
          backend;
      ok);
  (* 3b. The structural leg (gh-ocannl-1626): per-PR CI runs cc, where the GPU-scoped keys land in
     [elsewhere] above and only their silence is checked. The keys the shared key computation reads
     on a GPU backend's behalf ([Schedule_cache.codegen_tag] gates them on the backend name) are
     flipped here with the components computed for "cuda" whatever the host, and each must move its
     own component. Which keys those are is the read trace's verdict under "cuda", not a list: a key
     hashed on cuda but not on cc that the shared computation never reads is read by the CUDA
     backend's own code, out of this host's reach (stderr names it). *)
  (let cuda_components () = components_of ctx canon ~backend:"cuda" in
   let cuda_reads =
     Set.union (reads ~components:cuda_components []) (reads ~components:cuda_components logging)
   in
   let gpu_only =
     List.filter keyed_flips ~f:(fun (_, flip) ->
         in_scope flip.scope "cuda" && not (in_scope flip.scope "cc"))
   in
   let shared, own = List.partition_tf gpu_only ~f:(fun (key, _) -> Set.mem cuda_reads key) in
   List.iter own ~f:(fun (key, _) ->
       eprintf
         "%s: read by the GPU backends' own code, not flipped for cuda (not part of the golden)\n"
         key);
   (* As in 3: a flip the commandline outranks is not made, and says so. *)
   let outcomes = List.map shared ~f:(outcome ~components:cuda_components) in
   let took_effect =
     List.filter outcomes ~f:(fun (key, _, _, flips) ->
         if List.is_empty flips then skip_outranked ~what:"the Keyed flip for cuda" key;
         not (List.is_empty flips))
   in
   let claim =
     "structural: every GPU-scoped Keyed key the shared key computation reads for cuda moves its \
      own component when flipped there"
   in
   if List.is_empty took_effect && not (List.is_empty outcomes) then
     Verdict.skipped ~aggregation:`Environment ~backend claim
   else
     p_all claim took_effect ~f:(fun (key, component, _, flips) ->
         let ok =
           List.exists flips ~f:(fun (_, moved) -> List.mem moved component ~equal:String.equal)
         in
         if not ok then
           eprintf "%s is classified Keyed %S, but no flip for cuda moved it: %s\n" key component
             (describe flips);
         ok));
  (* 4. Nothing outside the [Keyed] class is read per lookup while the key is computed -- in the
     plain regime, and behind the routine-log gate where the gated reads happen. *)
  let read = Set.union (reads []) (reads logging) in
  let non_keyed =
    Set.diff (Set.of_list (module String) (Set.to_list Utils.known_config_keys)) keyed_names
    |> Set.to_list
  in
  p_none ~min:60 "no key outside the Keyed class is read while the cache key is computed" non_keyed
    ~f:(fun key ->
      let found = Set.mem read key in
      if found then eprintf "%s is read while the cache key is computed\n" key;
      found);
  p_exists "the key computation reads its Keyed keys per lookup, so the trace sees reads"
    (Set.to_list read) ~f:(Set.mem keyed_names);
  p_none ~min:1 "no unflippable Keyed key is read per lookup by the key computation" unflippable
    ~f:(fun (key, _) ->
      let found = Set.mem read key in
      if found then eprintf "%s is unflippable, yet read per lookup -- flip it instead\n" key;
      found);
  (* 4b. Varying what no in-process flip reaches. The backend name, through the argument, with the
     backend's facts held: it must move its own component, and nothing else -- every decision the
     key records about the backend reaches it through the facts (gh-ocannl-1723). Then the facts,
     with the name held: each fact the key reads, flipped, moves only the components the facts
     reach, and some. *)
  (let before = components () in
   let facts = Context.backend_facts ctx in
   let after = components_of ~facts_of:(fun _ -> facts) ctx canon ~backend:(backend ^ "_flipped") in
   let name_moved = moved before after in
   p "the backend name moves its own component" (List.mem name_moved "backend" ~equal:String.equal);
   p_all ~min:1 "and only components it reaches" name_moved ~f:(fun c -> String.equal c "backend");
   let flipped =
     {
       facts with
       Ir.Backend_intf.grid_execution =
         (if Ir.Backend_intf.binds_hardware_grid facts then Host_pool else Hardware_grid);
       queued_timing =
         (match facts.queued_timing with
         | Queued_deep -> Queued_legacy
         | Queued_legacy -> Queued_deep);
     }
   in
   let facts_moved = moved before (components_of ~facts_of:(fun _ -> flipped) ctx canon ~backend) in
   p_all ~min:1 "the backend's facts move only the components they reach" facts_moved ~f:(fun c ->
       List.mem facts_derived_components c ~equal:String.equal));
  (* A child reports its cache-key components and the pool the cc backend decided. *)
  let child ?env args =
    let ((status, out, _) as run) = Fresh_process.run ?env (child_flag :: args) in
    match status with
    | Unix.WEXITED 0 ->
        let lines = List.map (String.split_lines out) ~f:(String.split ~on:'\t') in
        Some
          ( List.filter_map lines ~f:(function
              | [ "component"; name; value ] -> Some (name, value)
              | _ -> None),
            List.find_map lines ~f:(function [ "pool-tag"; tag ] -> Some tag | _ -> None),
            ( List.find_map lines ~f:(function
                | [ "codegen-sans-pool"; tag ] -> Some tag
                | _ -> None),
              List.find_map lines ~f:(function
                | [ "pool-width"; width ] -> Int.of_string_opt width
                | _ -> None) ) )
    | _ ->
        Fresh_process.report ~label:"cache_key_agreement child" run;
        None
  in
  (* Leave the canonical spelling unset so the alias supplies the value. The children share the
     test's working directory, where startup cleanup could remove other probes' artifacts. *)
  let alias_env =
    Array.filter (Unix.environment ()) ~f:(fun entry ->
        match String.lsplit2 entry ~on:'=' with
        | Some (name, _) -> (
            match Utils.classify_env_var name with
            | Utils.Env_config_key ("large_models" | "profile") -> false
            | _ -> true)
        | None -> true)
  in
  let alias_child value =
    child ~env:alias_env
      [
        "--ocannl_backend=" ^ backend;
        "--ocannl_no_config_file=true";
        "--ocannl_clean_up_build_files_on_startup=false";
        "--ocannl_clean_up_log_files_on_startup=false";
        "--ocannl_" ^ large_models_alias ^ "=" ^ value;
      ]
  in
  p "big_models at startup moves only its classified component when large_models is unset"
    (match (alias_child "false", alias_child "true") with
    | Some (before, _, _), Some (after, _, _) ->
        let component = List.Assoc.find_exn keyed large_models_alias ~equal:String.equal in
        List.equal String.equal (moved before after) [ component ]
    | _ -> false);
  let grid = "--ocannl_cc_parallel_grid=openmp" in
  let cpu = not (Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend)) in
  let cap_flip =
    (* Both values stated, so neither child resolves the cap from an ambient source that might equal
       the other's (Codex P2, round 5). *)
    match
      ( child [ grid; "--ocannl_cc_grid_private_bytes_cap=4096" ],
        child [ grid; "--ocannl_cc_grid_private_bytes_cap=1024" ] )
    with
    | Some (before, _, _), Some (after, _, _) -> Some (moved before after)
    | _ -> None
  in
  p
    "cc_grid_private_bytes_cap, stated in a child, moves the codegen component alone on a CPU \
     backend, and nothing on a GPU one"
    (Option.value_map cap_flip ~default:false ~f:(fun moved ->
         if cpu then List.equal String.equal moved [ "codegen" ] else List.is_empty moved));
  (* The stage 2 oracle's flip of an execution-neutral key resolved once: the first merge of two
     constraints forces it, so a trace never sees it and a flip in this process would change
     nothing. Its one reader is shape inference, whose every effect on the kernel passes through the
     lowered code, so the digest speaks for it; 0 is the cap at its harshest, keeping no origin at
     all. *)
  let origins_flip =
    match
      ( child [ "--ocannl_max_shape_error_origins=0" ],
        child [ "--ocannl_max_shape_error_origins=20" ] )
    with
    | Some (before, _, _), Some (after, _, _) -> Some (moved before after)
    | _ -> None
  in
  p "max_shape_error_origins, stated in a child, moves nothing in the cache key"
    (Option.exists origins_flip ~f:List.is_empty);
  (* Each pool class twice: with the chunk count left to its auto value, which follows the decided
     pool's width, and with it stated, which takes that route away. *)
  let pool_children chunks =
    List.filter_map [ "all"; "performance"; "efficiency" ] ~f:(fun cls ->
        Option.map
          (child ([ grid; "--ocannl_cc_pool_core_class=" ^ cls ] @ chunks))
          ~f:(fun (components, decision, (sans_pool, width)) ->
            (cls, components, (decision, sans_pool, width))))
  in
  (* Auto stated as such ([0]), so an ambient or configured count cannot stand in for it. *)
  let pools = pool_children [ "--ocannl_cc_parallel_chunks=0" ] in
  let pools_fixed_chunks = pool_children [ "--ocannl_cc_parallel_chunks=8" ] in
  p "every child run of the pool-class flips completed"
    (List.length pools = 3 && List.length pools_fixed_chunks = 3);
  let pairs_of pools =
    List.concat_mapi pools ~f:(fun i a ->
        List.filteri pools ~f:(fun j _ -> j > i) |> List.map ~f:(fun b -> (a, b)))
  in
  let pairs = pairs_of pools in
  let pool_allowed =
    "pool"
    :: Option.value ~default:[] (List.Assoc.find derived_components "pool" ~equal:String.equal)
  in
  p_all "no pool-class flip moves a component other than the pool and what follows from it" pairs
    ~f:(fun ((_, ca, _), (_, cb, _)) ->
      List.for_all (moved ca cb) ~f:(List.mem pool_allowed ~equal:String.equal));
  (* The two routes from the pool decision to codegen, each pinned: with [worker_pool_tag] blanked
     from the limits record, the codegen tags of two classes differ exactly when their pools' widths
     do (the auto chunk count); and with the chunk count stated as well, they are one tag. A pool
     class that reached anything else the codegen tag reads would split it. *)
  p_all ~min:3
    "with the chunk count auto, codegen beyond the pool tag moves exactly when the pool width does"
    pairs ~f:(fun ((_, _, (_, sa, wa)), (_, _, (_, sb, wb))) ->
      Option.is_some sa
      && Bool.equal (Option.equal String.equal sa sb) (Option.equal Int.equal wa wb));
  p_all ~min:3
    "with the chunk count stated, a pool-class flip moves codegen only through the pool tag"
    (pairs_of pools_fixed_chunks) ~f:(fun ((_, _, (_, sa, _)), (_, _, (_, sb, _))) ->
      Option.is_some sa && Option.equal String.equal sa sb);
  (* The pool component separates exactly the pools the cc backend decided apart: two classes whose
     decisions ([Cc_backend.pool_tag], what the restriction settled on) differ get different pool
     components, and two whose decisions agree share one. Which classes the host can tell apart is
     its own business -- a host without core classes to restrict to decides one pool for all three
     -- so the claim is over the pairs, whatever they decided. A GPU backend has no pool. *)
  p_all ~min:3 "the pool component separates exactly the pool decisions that differ" pairs
    ~f:(fun ((_, ca, (ta, _, _)), (_, cb, (tb, _, _))) ->
      Bool.equal (Option.equal String.equal ta tb)
        (not (List.mem (moved ca cb) "pool" ~equal:String.equal)));
  (* 5. The keys a trace cannot see -- resolved once into [Utils.settings] -- flipped through their
     resolver: each flip must change the settings record (or the flip proves nothing) and move no
     component. *)
  let settings_outcomes =
    List.map settings_flips ~f:(fun (key, flip) ->
        let before = components () and settings0 = Utils.sexp_of_settings Utils.settings in
        let flips =
          List.filter_map flip.candidates ~f:(fun value ->
              with_flip key value flip.resolver (fun () ->
                  ( not (Sexp.equal settings0 (Utils.sexp_of_settings Utils.settings)),
                    moved before (components ()) )))
        in
        (key, flips))
    |> List.filter ~f:(fun (key, flips) ->
        if List.is_empty flips then skip_outranked ~what:"the settings flip" key;
        not (List.is_empty flips))
  in
  p_all ~min:4 "each settings-borne key outside Keyed changes its settings field" settings_outcomes
    ~f:(fun (key, flips) ->
      let ok = List.exists flips ~f:fst in
      if not ok then eprintf "%s: no flip changed Utils.settings\n" key;
      ok);
  p_all ~min:4 "and moves no component of the cache key" settings_outcomes ~f:(fun (key, flips) ->
      let ok = List.for_all flips ~f:(fun (_, moved) -> List.is_empty moved) in
      if not ok then eprintf "%s is not Keyed, yet its flip moved the cache key\n" key;
      ok);
  (* 6. The search-shaping and other per-lookup keys, flipped off the defaults
     [Utils.config_key_defaults] registers; startup settings are flipped directly in section 5. *)
  let registered =
    List.filter Utils.config_key_defaults ~f:(fun (key, _) ->
        (not (Set.mem keyed_names key)) && not (Set.mem Utils.eager_config_keys key))
  in
  let registered =
    List.filter registered ~f:(fun (key, (kind, default)) ->
        let flippable =
          List.exists (off_default kind default) ~f:(fun value ->
              Option.is_some (with_flip key value Per_lookup (fun () -> ())))
        in
        if not flippable then skip_outranked ~what:"the registered flip" key;
        flippable)
  in
  p_none ~min:20 "no registered non-Keyed key moves the cache key when flipped off its default"
    registered ~f:(fun (key, (kind, default)) ->
      let before = components () in
      List.exists (off_default kind default) ~f:(fun value ->
          match with_flip key value Per_lookup (fun () -> moved before (components ())) with
          | None | Some [] -> false
          | Some moved ->
              eprintf "%s=%s moved [%s]\n" key value (String.concat ~sep:", " moved);
              true
          | exception exn ->
              eprintf "%s=%s: the key computation read it and raised %s\n" key value
                (Exn.to_string exn);
              true));
  (* 7. Stage 2: the codegen-diff oracle. A fresh graph per compile, under one routine name with
     debug artifacts on, so that [Generated] can read the kernel each compile emits: a flip then
     acts on the whole pipeline -- the front end, the placements, the lowering and the rendering --
     so a key read anywhere on it enters the oracle. Fresh builds of one program emit one kernel up
     to the numbers minted into identifiers (gh-ocannl-1473), which [Generated.normalize_minted]
     renames away. Each compile runs under [Ir.Kernel_code_cache.with_cold_caches] (gh-ocannl-2478):
     the baseline forces one-time lazy probes, and emptying the kernel code cache ensures the traced
     second compile and every flip miss the cache and execute the backend's full compile and
     post-compile path (reading [cc_compile_jobs], [cc_compile_unit_min_bytes],
     [cc_backend_post_compile_timeout], [cc_backend_verify_codesign], etc.) instead of reusing the
     baseline kernel. *)
  let routine = "cka_probe" in
  let probe () =
    let a =
      TDSL.ndarray [| 1.; 2.; 3.; 4.; 5.; 6.; 7.; 8. |] ~label:[ "cka_p" ] ~output_dims:[ 8 ] ()
    in
    Train.forward TDSL.O.(relu a + (a *. a))
  in
  let compile_probe () =
    Ir.Kernel_code_cache.with_cold_caches (fun () ->
        Test_utils.Generated.arm routine;
        let canon = ref None in
        let _ctx, _routine =
          Context.compile ~name:routine
            ~lowered_transform:(fun opt ->
              canon := Some (SC.canonicalize ~static_indices:[] opt);
              [ opt ])
            ctx (probe ()) Ir.Indexing.Empty
        in
        let canon = Option.value_exn ~here:[%here] !canon in
        let key =
          let regime =
            SC.resolve_regime ~facts:(Context.backend_facts ctx)
              ~limits:(Context.hardware_limits ctx)
              ~capabilities:(Context.codegen_capabilities ctx)
              ~backend ()
          in
          Option.value_exn ~here:[%here] (SC.cache_key ~timing_identity ~regime canon)
        in
        ( key,
          Test_utils.Generated.normalize_minted ~facts:(Context.backend_facts ctx)
            (Test_utils.Generated.read routine) ))
  in
  let oracle () =
    let baseline_key, baseline_src = compile_probe () in
    let traced_reads =
      let saved = Hash_set.to_list Utils.accessed_global_args in
      Hash_set.clear Utils.accessed_global_args;
      let (again_key, again_src), traced_census = Ir.Compile_cost.with_census compile_probe in
      let r = Hash_set.to_list Utils.accessed_global_args in
      List.iter saved ~f:(Hash_set.add Utils.accessed_global_args);
      let stable = String.equal again_key baseline_key && String.equal again_src baseline_src in
      if not stable then
        eprintf "two compiles of the probe, normalized:\n%s\n----\n%s\n" baseline_src again_src;
      p "two fresh builds of the probe compile to the same kernel under the same key" stable;
      let cold = traced_census.kernels_compiled > 0 && traced_census.kernels_reused = 0 in
      if not cold then
        eprintf "traced compile_probe census: kernels=%d kernels_compiled=%d kernels_reused=%d\n"
          traced_census.kernels traced_census.kernels_compiled traced_census.kernels_reused;
      p "the traced compile_probe compiles cold without reusing a cached kernel" cold;
      Set.of_list (module String) r
    in
    let oracle_class key =
      match Utils.classify_config_key key with
      | Some ((Utils.Execution_neutral | Utils.Placement_shaping | Utils.Untimed_model), _) -> true
      | Some ((Utils.Code_borne | Utils.Keyed _ | Utils.Search_shaping | Utils.Aggregate), _) | None
        ->
          false
    in
    let settings_rows =
      Set.of_list (module String) (List.map settings_flips ~f:fst) |> Set.filter ~f:oracle_class
    in
    let population =
      Set.union (Set.filter traced_reads ~f:oracle_class) settings_rows |> Set.to_list
    in
    let exempt key = List.Assoc.mem emitted_exemptions key ~equal:String.equal in
    let values key =
      match List.Assoc.find settings_flips key ~equal:String.equal with
      | Some flip -> Some (flip.resolver, flip.candidates)
      | None ->
          Option.map (List.Assoc.find emitted_flips key ~equal:String.equal) ~f:(fun c ->
              (Per_lookup, c))
    in
    p_all ~min:4
      "every key a compile reads whose class promises an unchanged kernel has oracle values or an \
       exemption"
      population ~f:(fun key ->
        let ok = exempt key || Option.is_some (values key) in
        if not ok then eprintf "%s is read during a compile; give it values in emitted_flips\n" key;
        ok);
    (* Static cross-check against [Codegen_stage_modules.modules] (gh-ocannl-2440): dynamic tracing
       above sees only the active backend, so a GPU-only codegen-stage read escaped cc gates. *)
    let not_traced key = List.Assoc.mem codegen_not_traced key ~equal:String.equal in
    let codegen_oracle_keys = Set.filter codegen_read ~f:oracle_class in
    p_all ~min:10
      "every key read in a codegen-stage module whose class promises an unchanged kernel has \
       oracle values or an exemption"
      (Set.to_list codegen_oracle_keys) ~f:(fun key ->
        let ok = exempt key || not_traced key || Option.is_some (values key) in
        if not ok then
          eprintf
            "%s is read in a codegen-stage module (%s); give it values in emitted_flips, or \
             document it in emitted_exemptions or codegen_not_traced\n"
            key
            (String.concat ~sep:", " (codegen_readers key));
        ok);
    let emitted_entries =
      List.map emitted_flips ~f:(fun (k, candidates) -> (k, `Flip candidates))
      @ List.map emitted_exemptions ~f:(fun (k, _) -> (k, `Exempt))
    in
    let table_keys =
      List.map emitted_flips ~f:fst
      @ List.map emitted_exemptions ~f:fst
      @ List.map codegen_not_traced ~f:fst
      @ List.map settings_flips ~f:fst
    in
    let table_dups = List.find_all_dups table_keys ~compare:String.compare in
    List.iter table_dups ~f:(fun key ->
        eprintf
          "%s appears more than once across emitted_flips, emitted_exemptions, codegen_not_traced, \
           and settings_flips\n"
          key);
    p_empty ~min:10
      "emitted_flips, emitted_exemptions, codegen_not_traced, and settings_flips are disjoint with \
       no duplicate keys"
      ~over:table_keys table_dups;
    p_all ~min:10
      "every emitted_flips and emitted_exemptions row is in an oracle class, has non-empty flip \
       candidates, and is read at codegen or during compile_probe"
      emitted_entries ~f:(fun (key, entry) ->
        let in_class = oracle_class key in
        let has_candidates =
          match entry with `Flip cs -> not (List.is_empty cs) | `Exempt -> true
        in
        let is_read = Set.mem codegen_read key || Set.mem traced_reads key in
        if not in_class then
          eprintf "%s is in emitted_flips/emitted_exemptions but not in an oracle class\n" key;
        if not has_candidates then eprintf "%s in emitted_flips has no candidate values\n" key;
        if not is_read then
          eprintf
            "%s is in emitted_flips/emitted_exemptions but read neither in a codegen-stage module \
             nor during compile_probe\n"
            key;
        in_class && has_candidates && is_read);
    p_all ~min:5
      "every codegen_not_traced row is an oracle-class key read in a codegen-stage module and not \
       traced during compile_probe"
      codegen_not_traced ~f:(fun (key, _) ->
        let in_class = oracle_class key in
        let at_codegen = Set.mem codegen_read key in
        let untraced = not (Set.mem traced_reads key) in
        if not in_class then eprintf "%s is in codegen_not_traced but not in an oracle class\n" key;
        if not at_codegen then
          eprintf "%s is in codegen_not_traced but no codegen-stage module reads it\n" key;
        if not untraced then
          eprintf
            "%s is in codegen_not_traced yet compile_probe traced it -- move it to emitted_flips \
             (or emitted_exemptions)\n"
            key;
        in_class && at_codegen && untraced);
    let cc_backend_oracle_keys =
      List.filter_map codegen_by_file ~f:(fun (base, keys) ->
          Option.some_if
            (List.mem Test_scan.Codegen_stage_modules.cc_modules base ~equal:String.equal)
            keys)
      |> Set.union_list (module String)
      |> Set.filter ~f:(fun key -> oracle_class key && not (not_traced key))
      |> Set.to_list
    in
    Verdict.gated_all ~when_:(String.equal backend "cc") ~on:backend ~min:5
      "every per-compile oracle-class key read in cc's modules is traced by compile_probe on cc"
      cc_backend_oracle_keys ~f:(fun key ->
        let traced = Set.mem traced_reads key in
        if not traced then
          eprintf
            "%s is read in one of cc's modules outside codegen_not_traced, yet compile_probe on cc \
             did not trace it\n"
            key;
        traced);
    let flipped =
      List.filter population ~f:(fun key ->
          (not (exempt key))
          &&
          match values key with
          | None -> true
          | Some (resolver, candidates) ->
              let flippable =
                List.exists candidates ~f:(fun value ->
                    Option.is_some (with_flip key value resolver (fun () -> ())))
              in
              if not flippable then skip_outranked ~what:"the codegen-diff flip" key;
              flippable)
    in
    p_none ~min:4 "no such key changes the emitted kernel while leaving the cache key unchanged"
      flipped ~f:(fun key ->
        match values key with
        | None -> false
        | Some (resolver, candidates) ->
            List.exists candidates ~f:(fun value ->
                match with_flip key value resolver compile_probe with
                | None -> false
                | Some (key', src) ->
                    let under =
                      String.equal key' baseline_key && not (String.equal src baseline_src)
                    in
                    if under then
                      eprintf "%s=%s changes the emitted kernel but not the cache key\n" key value;
                    under
                | exception exn ->
                    eprintf "%s=%s: the probe compile raised %s\n" key value (Exn.to_string exn);
                    true))
  in
  (let key = "output_debug_files_in_build_directory" in
   if commandline_contradicts key "true" then
     Verdict.fail
       "output_debug_files_in_build_directory is stated otherwise on the commandline, so the \
        oracle cannot read the kernels it compiles"
   else
     match flip_debug_files "true" with
     | Some restore -> Exn.protect ~f:oracle ~finally:restore
     | None -> oracle ());
  (* The [-outranked] rule states these keys so that the plain golden is diffed against a run whose
     flips were outranked: a claim, printing no row, so its stdout stays the golden's. Without it
     the diff passes as well in a run where nothing outranked anything. *)
  if forced_outranked then
    List.iter [ "cc_kernel_part_weight"; "cuda_ptx_target" ] ~f:(fun key ->
        claimf "the stated %s outranked its Keyed flip" key
          (List.mem !outranked ("the Keyed flip", key) ~equal:Poly.equal));
  (* The reviewable part: what this sweep takes on trust, and why. *)
  printf "\nKeyed keys this sweep cannot flip in-process:\n";
  List.iter unflippable ~f:(fun (key, why) -> printf "  %s -- %s\n" key why);
  printf "\nKeys a compile reads that the codegen-diff oracle does not flip:\n";
  List.iter emitted_exemptions ~f:(fun (key, why) -> printf "  %s -- %s\n" key why);
  printf
    "\n\
     Keys read in a codegen-stage module that compile_probe does not trace (resolved once, at \
     device init, or behind a setting that is off):\n";
  List.iter codegen_not_traced ~f:(fun (key, why) -> printf "  %s -- %s\n" key why);
  printf "\nKeyed keys hashed only on some backends:\n";
  List.iter keyed_flips ~f:(fun (key, flip) ->
      match flip.scope with
      | Every_backend -> ()
      | scope -> printf "  %s -- %s\n" key (scope_name scope))
