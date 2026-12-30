(* gh-ocannl-2522: default schedule-cache key continuity across new configuration gates.

   In staging#2405 (gh-ocannl-1663), [cache_key_agreement] confirmed that flipping the new
   [model_default_tensorize] flag moved the [codegen] component, yet the first implementation hashed
   the flag when ON -- its built-in default -- which would have silently invalidated every existing
   default CUDA and HIP schedule-cache entry across an upgrade. [cache_key_agreement] checks which
   component a flip moves, not whether a new gate's built-in default leaves existing default keys
   intact.

   This witness pins continuity in four layers, run inside clean child processes (every [OCANNL_*]
   environment variable stripped and [--ocannl_no_config_file=true]) so neither [test/config]'s
   config file nor ambient overrides can mask a default drift:

   1. Exhaustive wiring over [Utils.config_key_classification]: [keyed_defaults] must match the
   [Keyed _] class exactly (as sorted lists, catching missing, stale and duplicate keys). Every new
   key classified as reaching cache identity therefore joins this test the day it is added.

   2. Independent baseline pin across six synthetic backend fact profiles ([cc], [cc-pool], [metal],
   [cuda], [hip], [hip-gfx1102]) on fixed synthetic [(canonical, timing_identity, limits,
   capabilities)] -- the [cuda] and [hip] profiles with their backends' structured toolchain
   signatures, the [cc], [cc-pool] and [metal] ones with a synthetic atom (a fixture choice: Metal
   observes an atom, while cc's own signature, a list of observations, is not pinned here) --
   invoking the production [Cc_backend.codegen_tag], [Cuda_like_config.Cuda.codegen_tag],
   [Cuda_like_config.Hip.codegen_tag], and [Compiler_options.metal_regime_tag] builders. Any gate
   added to [Schedule_cache.codegen_tag], [numerics_tag], [objective_tag], [Cc_backend.codegen_tag],
   [Cuda_like_config.Cuda.codegen_tag], [Cuda_like_config.Hip.codegen_tag],
   [Backend_intf.Limits_key], or [Numerics.t] that perturbs a default key on any backend fails here
   on every host (including CPU-only CI), with exit 1 so [dune promote] cannot accept it. Update the
   pinned baseline only for intentional, reviewed regime or versioned-component changes (such as a
   [Schedule_cache.cache_regime_version] or targeted [queued_objective_version] bump), never to
   bless a new gate hashing its built-in default.

   3. Explicit-default invariance and non-default discrimination: stating every [Keyed] key at its
   built-in default -- individually (both plain and behind its parent gate), all together, and per
   startup/lazy key in fresh children with matching parent gates -- must preserve the baseline keys
   (across all six synthetic profiles and on the live running backend), while stating its
   off-default value must move its classified component on in-scope profiles/backends and leave
   out-of-scope profiles untouched. Every reported result table is held to exact sorted key-name
   equality against the expected keys from [keyed_defaults].

   4. Built-in negative controls: the same [check_continuity] oracle is run on five synthetic
   perturbations (forced Tile_mma decline leaking into [Schedule_cache.codegen_tag], a backend tag
   leaking a default token, a CUDA/HIP-only default leak matching staging#2405, a perturbed default
   [Numerics.t], and a perturbed default [autotune_timing]) and must flag the exact affected
   profiles and components. *)

open Base
open Stdio
open Verdict.Claims
module BI = Ir.Backend_intf
module CO = Ir.Compiler_options
module CLC = Ir.Cuda_like_config
module SC = Ir.Schedule_cache

type scope = Every_backend | Cpu | Gpu | Cuda_hip | Cuda | Hip | Metal

let in_scope_facts scope ~(backend : string) ~(facts : BI.backend_facts) =
  match scope with
  | Every_backend -> true
  | Cpu -> BI.renders_on_host_pool facts
  | Gpu -> BI.binds_hardware_grid facts
  | Cuda_hip -> List.mem [ "cuda"; "hip" ] (String.lowercase backend) ~equal:String.equal
  | Cuda -> String.equal (String.lowercase backend) "cuda"
  | Hip -> String.equal (String.lowercase backend) "hip"
  | Metal -> String.equal (String.lowercase backend) "metal"

type setup = Routine_logs of bool | Log_level of int | Stated of string * string

type mechanism =
  | Synthetic_per_lookup of { default : string; off_defaults : string list; under : setup list }
      (** Read per lookup by [Schedule_cache] or by the production GPU tag builders
          ([Cuda_like_config.Cuda.codegen_tag], [Cuda_like_config.Hip.codegen_tag]) evaluated on
          every host. *)
  | Shared_numerics of { default : string; off_defaults : string list }
      (** Read by [Ir.Numerics.default ()] into [Schedule_cache.numerics_tag]. *)
  | Synthetic_settings of {
      default : string;
      off_defaults : string list;
      under : setup list;
      extra_gates : string list list;
      flip : string -> (unit -> unit) option;
    }
      (** Resolved at startup into [Utils.settings] and read by [Schedule_cache.codegen_tag] or the
          production CUDA/HIP tag builders. The plain unset-gate probe always runs unconditionally;
          [extra_gates] lists additional parent-gate probes. *)
  | Live_only_per_lookup of { default : string; off_defaults : string list; under : setup list }
      (** Read per lookup only by the live backend's own [hardware_limits.codegen_tag] ([Cc_backend]
          or [Metal_backend]). *)
  | Startup_alias of { default : string; off_default : string }
      (** Startup compatibility alias ([big_models]). *)
  | Startup_lazy of { default : string; extra_gates : string list list }
      (** Resolved once lazily on startup/first use ([cc_pool_core_class],
          [cc_grid_private_bytes_cap]). The plain probe always runs unconditionally; [extra_gates]
          lists additional parent-gate probes. *)
  | Parameter  (** Passed explicitly as [~backend] to [Schedule_cache.cache_key]. *)

type keyed_entry = { scope : scope; mechanism : mechanism }

let flip_field get set parse value =
  let prior = get () and next = parse value in
  if Poly.equal prior next then None
  else (
    set next;
    Some (fun () -> set prior))

let flip_large_models =
  flip_field
    (fun () -> Utils.settings.large_models)
    (fun v -> Utils.settings.large_models <- v)
    Bool.of_string

let flip_log_level =
  flip_field
    (fun () -> Utils.settings.log_level)
    (fun v -> Utils.settings.log_level <- v)
    Int.of_string

let flip_routine_logs =
  flip_field
    (fun () -> Utils.settings.debug_log_from_routines)
    (fun v -> Utils.settings.debug_log_from_routines <- v)
    Bool.of_string

let flip_debug_files =
  flip_field
    (fun () -> Utils.settings.output_debug_files_in_build_directory)
    (fun v -> Utils.settings.output_debug_files_in_build_directory <- v)
    Bool.of_string

let logging = [ Routine_logs true; Log_level 2 ]
let openmp_grid = [ Stated ("cc_parallel_grid", "openmp") ]

(* Every key classified [Keyed _] in [Utils.config_key_classification], with its built-in default,
   scope, parent gate(s), and off-default value(s). Held equal to the [Keyed _] class below as
   sorted lists. *)
let keyed_defaults : (string * keyed_entry) list =
  [
    ("backend", { scope = Every_backend; mechanism = Parameter });
    ( "tf32_matmuls",
      {
        scope = Every_backend;
        mechanism = Shared_numerics { default = "false"; off_defaults = [ "true" ] };
      } );
    ( "narrow_compute_f32",
      {
        scope = Every_backend;
        mechanism = Shared_numerics { default = "true"; off_defaults = [ "false" ] };
      } );
    ( "fp16_arithmetic",
      {
        scope = Every_backend;
        mechanism = Shared_numerics { default = "auto"; off_defaults = [ "true"; "false" ] };
      } );
    ( "bf16_arithmetic",
      {
        scope = Every_backend;
        mechanism = Shared_numerics { default = "auto"; off_defaults = [ "true"; "false" ] };
      } );
    ( "cc_pool_core_class",
      {
        scope = Cpu;
        mechanism =
          Startup_lazy
            { default = "auto"; extra_gates = [ [ "--ocannl_cc_parallel_grid=openmp" ] ] };
      } );
    ( "cc_backend_optimization_level",
      {
        scope = Cpu;
        mechanism = Synthetic_per_lookup { default = "3"; off_defaults = [ "1"; "2" ]; under = [] };
      } );
    ( "cc_backend_compiler_command",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = ""; off_defaults = [ "flipped-cc" ]; under = [] };
      } );
    ( "cc_backend_arch_flags",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "auto"; off_defaults = [ "-mflipped-arch" ]; under = [] };
      } );
    ( "cc_backend_simd_flags",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "auto"; off_defaults = [ "-mflipped-simd" ]; under = [] };
      } );
    ( "cc_backend_fp_contract",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "auto"; off_defaults = [ "off"; "on" ]; under = [] };
      } );
    ( "cc_backend_fast_math",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "cc_kernel_part_weight",
      {
        scope = Cpu;
        mechanism = Synthetic_per_lookup { default = "256"; off_defaults = [ "1" ]; under = [] };
      } );
    ( "debug_check_lane_bounds",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "cc_vector_bytes",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "-1"; off_defaults = [ "0"; "64" ]; under = [] };
      } );
    ( "cc_vector_registers",
      {
        scope = Cpu;
        mechanism = Synthetic_per_lookup { default = "-1"; off_defaults = [ "7"; "8" ]; under = [] };
      } );
    ( "cc_fp16_arithmetic",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup
            { default = "auto"; off_defaults = [ "none"; "promoted" ]; under = [] };
      } );
    ( "cc_parallel_grid",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup
            { default = "auto"; off_defaults = [ "dispatch"; "none"; "openmp" ]; under = [] };
      } );
    ( "cc_parallel_chunks",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup { default = "0"; off_defaults = [ "3"; "5" ]; under = openmp_grid };
      } );
    ( "cc_grid_private_bytes_cap",
      {
        scope = Cpu;
        mechanism =
          Startup_lazy
            { default = "262144"; extra_gates = [ [ "--ocannl_cc_parallel_grid=openmp" ] ] };
      } );
    ( "cc_grid_min_updates",
      {
        scope = Cpu;
        mechanism =
          Synthetic_per_lookup
            { default = "16384"; off_defaults = [ "0"; "4096" ]; under = openmp_grid };
      } );
    ( "large_models",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_settings
            {
              default = "false";
              off_defaults = [ "true" ];
              under = [];
              extra_gates = [];
              flip = flip_large_models;
            };
      } );
    ( "big_models",
      {
        scope = Every_backend;
        mechanism = Startup_alias { default = "false"; off_default = "true" };
      } );
    ( "log_level",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_settings
            {
              default = "0";
              off_defaults = [ "2" ];
              under = [ Routine_logs true ];
              extra_gates = [ [ "--ocannl_debug_log_from_routines=true" ] ];
              flip = flip_log_level;
            };
      } );
    ( "debug_log_from_routines",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_settings
            {
              default = "false";
              off_defaults = [ "true" ];
              under = [ Log_level 2 ];
              extra_gates = [ [ "--ocannl_log_level=2" ] ];
              flip = flip_routine_logs;
            };
      } );
    ( "debug_log_to_stream_files",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_per_lookup { default = "false"; off_defaults = [ "true" ]; under = logging };
      } );
    ( "output_debug_files_in_build_directory",
      {
        scope = Cuda_hip;
        mechanism =
          Synthetic_settings
            {
              default = "false";
              off_defaults = [ "true" ];
              under = [ Log_level 2 ];
              extra_gates = [ [ "--ocannl_log_level=2" ] ];
              flip = flip_debug_files;
            };
      } );
    ( "prefer_backend_uniformity",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_per_lookup { default = "false"; off_defaults = [ "true" ]; under = logging };
      } );
    ( "buffer_aliasing",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "gpu_graph_capture",
      {
        scope = Cuda_hip;
        mechanism =
          Synthetic_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "cuda_fast_math",
      {
        scope = Cuda;
        mechanism =
          Synthetic_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "hip_fast_math",
      {
        scope = Hip;
        mechanism =
          Synthetic_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "hip_extra_compile_options",
      {
        scope = Hip;
        mechanism =
          Synthetic_per_lookup
            { default = ""; off_defaults = [ "-fapprox-func"; "-freciprocal-math" ]; under = [] };
      } );
    ( "metal_fp_contract",
      {
        scope = Metal;
        mechanism = Live_only_per_lookup { default = "auto"; off_defaults = [ "off" ]; under = [] };
      } );
    ( "cuda_ptx_target",
      {
        scope = Cuda;
        mechanism =
          Synthetic_per_lookup { default = "floor"; off_defaults = [ "native" ]; under = [] };
      } );
    ( "gpu_elide_covered_zeros",
      {
        scope = Gpu;
        mechanism =
          Synthetic_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "model_default_tensorize",
      {
        scope = Cuda_hip;
        mechanism =
          Synthetic_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "autotune_timing",
      {
        scope = Every_backend;
        mechanism =
          Synthetic_per_lookup { default = "queued"; off_defaults = [ "isolated" ]; under = [] };
      } );
  ]

let keyed_classification () =
  List.concat_map Utils.config_key_classification ~f:(fun (c, _, keys) ->
      match c with
      | Utils.Keyed component -> List.map keys ~f:(fun k -> (k, Utils.key_component_name component))
      | _ -> [])

let synthetic_canon () = SC.canonicalize_code ~node_tag:(fun _ -> "") Ir.Low_level.Noop

let synthetic_timing_identity =
  Some
    {
      BI.device_signature = "continuity-device";
      toolchain_signature = Some (Sexp.Atom "continuity-toolchain");
    }

(* gh-ocannl-2826: CUDA and HIP report their toolchain signature as a [Sexp.message], which the
   [device] component hashes as the printed text the field carried before it was typed. Each fixture
   has the shape its backend's [timing_toolchain] builds. The CUDA one is [schedule_cache_device]'s
   procfs fixture: an atom with spaces, parentheses and an [@], which [Sexp.to_string] quotes. *)
let cuda_timing_identity =
  Some
    {
      BI.device_signature = "model-A:sm80:memory320";
      toolchain_signature =
        Some
          (Sexp.message "cuda_toolchain"
             [
               ("driver_api", Sexp.Atom "13000");
               ("nvrtc", Sexp.List [ Atom "13"; Atom "0" ]);
               ( "driver_build",
                 Sexp.Atom
                   "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.70.06  Release \
                    Build  (dvs-builder@U22-I3-H15-02-4)  Sat Oct 31 19:11:53 UTC 2026" );
             ]);
    }

let hip_timing_identity =
  Some
    {
      BI.device_signature = "continuity-device";
      toolchain_signature =
        Some
          (Sexp.message "hip_toolchain"
             [
               ("runtime", Sexp.Atom "60443484");
               ("hiprtc", Sexp.List [ Atom "6"; Atom "4" ]);
               ( "probe_targets",
                 Sexp.List
                   [
                     List [ Atom "gfx1102"; Atom "false" ];
                     List [ Atom "gfx90a:sramecc+:xnack-"; Atom "true" ];
                   ] );
             ]);
    }

type synthetic_profile = {
  label : string;
  backend : string;
  facts : BI.backend_facts;
  timing_identity : BI.timing_identity option;
  limits : unit -> BI.hardware_limits;
}

(* Fixed native hybrid host topology (2 P-cores + 2 E-cores, unpinned) fed through the production
   [Cc_backend.pool_decision] and [Cc_backend.codegen_tag] so [cc_pool_core_class] and
   [Cpu_topology.decide_pool_restriction] drive both [worker_pool_tag] and auto [cc_parallel_chunks]
   together (gh-ocannl-2522). *)
let synthetic_hybrid_topology : Context.Cc_backend.probed_pool_topology =
  {
    classes =
      [
        { Utils.Cpu_topology.perf_rank = 1; count = 2; mask = 0x3L };
        { Utils.Cpu_topology.perf_rank = 0; count = 2; mask = 0xcL };
      ];
    hypervisor = `No;
    effective = 4;
    affinity_mask = Some 0xfL;
  }

(* Production CPU tag builder with fixed host/toolchain probe results injected inside each resolver
   so the [cc] and [cc-pool] profiles execute the real [Cc_backend.codegen_tag] configuration
   resolution deterministically on every host (gh-ocannl-2522). *)
let synthetic_probes ?(fma_chain = "") ~parallel_grid () : Context.Cc_backend.probes =
  {
    compiler = Some "synthetic-cc";
    target_fp = Some "synthetic-target";
    arch = Some "-march=synthetic";
    simd = Some "";
    fma_chain = Some fma_chain;
    avx512 = Some false;
    native_vector_file = Some (16, 16);
    fp16 = Some `Promoted;
    parallel_grid = Some parallel_grid;
    pool_topology = Some synthetic_hybrid_topology;
    omp_env = Some (fun _ -> None);
  }

let synthetic_cc_tag ?fma_chain ~parallel_grid () =
  Context.Cc_backend.codegen_tag ~probes:(synthetic_probes ?fma_chain ~parallel_grid ()) ()

let synthetic_pool_decision () =
  Context.Cc_backend.pool_decision ~probes:(synthetic_probes ~parallel_grid:`Openmp ()) ()

(* Six synthetic profiles exercising [Schedule_cache] together with the production CPU and GPU tag
   builders ([Cc_backend.pool_decision], [Cc_backend.codegen_tag],
   [Cuda_like_config.Cuda.codegen_tag], [Cuda_like_config.Hip.codegen_tag], and
   [Compiler_options.metal_regime_tag]) on every host, including CPU-only CI. *)
let synthetic_profiles : synthetic_profile list =
  [
    {
      label = "cc";
      backend = "cc";
      facts = BI.cc_facts;
      timing_identity = synthetic_timing_identity;
      limits =
        (fun () ->
          {
            BI.no_hardware_limits with
            codegen_tag = Some (synthetic_cc_tag ~parallel_grid:`None ());
          });
    };
    {
      label = "cc-pool";
      backend = "cc";
      facts = BI.cc_facts;
      timing_identity = synthetic_timing_identity;
      limits =
        (fun () ->
          let pool = synthetic_pool_decision () in
          {
            BI.no_hardware_limits with
            worker_pool_tag = Some pool.Utils.Cpu_topology.pool_tag;
            codegen_tag = Some (synthetic_cc_tag ~parallel_grid:`Openmp ());
          });
    };
    {
      label = "metal";
      backend = "metal";
      facts = BI.metal_facts;
      timing_identity = synthetic_timing_identity;
      limits =
        (fun () ->
          {
            BI.no_hardware_limits with
            codegen_tag = CO.metal_regime_tag ~contraction_off:false CO.Modern_split;
          });
    };
    {
      label = "cuda";
      backend = "cuda";
      facts = BI.cuda_facts;
      timing_identity = cuda_timing_identity;
      limits =
        (fun () -> { BI.no_hardware_limits with codegen_tag = Some (CLC.Cuda.codegen_tag ()) });
    };
    {
      label = "hip";
      backend = "hip";
      facts = BI.hip_facts;
      timing_identity = hip_timing_identity;
      limits =
        (fun () ->
          {
            BI.no_hardware_limits with
            codegen_tag = Some (CLC.Hip.codegen_tag ~target_archs:[] ());
          });
    };
    {
      label = "hip-gfx1102";
      backend = "hip";
      facts = BI.hip_facts;
      timing_identity = hip_timing_identity;
      limits =
        (fun () ->
          {
            BI.no_hardware_limits with
            codegen_tag = Some (CLC.Hip.codegen_tag ~target_archs:[ "gfx1102" ] ());
          });
    };
  ]

type profile_snapshot = { label : string; full_key : string; components : (string * string) list }

let snapshot_of ?(map_limits = fun _ l -> l) canon (p : synthetic_profile) =
  let limits = map_limits p (p.limits ()) in
  let regime =
    SC.resolve_regime ~facts:p.facts ~limits ~capabilities:BI.no_codegen_capabilities
      ~backend:p.backend ()
  in
  let components =
    Option.value_exn ~here:[%here]
      (SC.cache_key_components ~timing_identity:p.timing_identity ~regime canon)
    |> List.map ~f:(fun (c, v) -> (Utils.key_component_name c, v))
  in
  let full_key =
    Option.value_exn ~here:[%here] (SC.cache_key ~timing_identity:p.timing_identity ~regime canon)
  in
  { label = p.label; full_key; components }

let snapshots_of ?map_limits canon = List.map synthetic_profiles ~f:(snapshot_of ?map_limits canon)

(* Independent baseline snapshots for [synthetic_profiles] under built-in defaults. Deliberately NOT
   derived from [Schedule_cache] or [Cuda_like_config]: an independent reference is what catches a
   new gate accidentally hashing its built-in default (gh-ocannl-2522, staging#2405). Update only on
   an intentional, reviewed regime or versioned-component change (for example a
   [Schedule_cache.cache_regime_version] bump or a targeted [queued_objective_version] bump, without
   requiring a global cache purge when only one component's version moved); never update it to bless
   a new gate hashing its built-in default. *)
let pinned_regime_version = 9

let pinned_baselines : profile_snapshot list =
  (* The [device] components are the base's before gh-ocannl-2826 (388718106), which keyed the
     signature's printed text: the atom fixture's and the CUDA one's measured there (the CUDA value
     was [schedule_cache_device]'s pin), the HIP one derived from the same printed-text
     rendering. *)
  let mk ?(device = "d071f2a09ab4137f3adbb7739e09b229f") ~label ~backend ~codegen ~pool ~timing () =
    let digest = "ad5440c8c1f07671c84329c1b00feb90" in
    let numerics = "n67906526" in
    let components =
      [
        ("digest", digest);
        ("backend", backend);
        ("numerics", numerics);
        ("codegen", codegen);
        ("pool", pool);
        ("device", device);
        ("timing", timing);
      ]
    in
    let full_key =
      String.concat ~sep:"-"
        (List.filter_map components ~f:(fun (_, v) -> Option.some_if (not (String.is_empty v)) v))
    in
    { label; full_key; components }
  in
  [
    mk ~label:"cc" ~backend:"cc" ~codegen:"c814d1e52" ~pool:"" ~timing:"tqueued" ();
    mk ~label:"cc-pool" ~backend:"cc" ~codegen:"c782f95e5" ~pool:"pw2P" ~timing:"tqueued" ();
    mk ~label:"metal" ~backend:"metal" ~codegen:"c0848c3d8" ~pool:"" ~timing:"tqueued" ();
    mk ~device:"d7c06bf93eb70f4e91b713aa22825f9fb" ~label:"cuda" ~backend:"cuda"
      ~codegen:"cc354dbf2" ~pool:"" ~timing:"tqueued-v3" ();
    (* gh-ocannl-2535: Hip.codegen_tag carries /guarded-barrier-nounroll to retire pre-fix HIP
       crowns across the 64x64x8/4x4 vs 32x32x8/4x4 winner reversal. *)
    mk ~device:"d44b54fd3248bbea979d8927a04bf1ffd" ~label:"hip" ~backend:"hip" ~codegen:"c36b38cbb"
      ~pool:"" ~timing:"tqueued-v3" ();
    mk ~device:"d44b54fd3248bbea979d8927a04bf1ffd" ~label:"hip-gfx1102" ~backend:"hip"
      ~codegen:"c219724f1" ~pool:"" ~timing:"tqueued-v3" ();
  ]

(* Compare observed profile snapshots against a baseline, returning [(label, field, message)] for
   every drifted profile and component. Shared by the live continuity check and the built-in
   negative controls. *)
let check_continuity ~(baseline : profile_snapshot list) ~(observed : profile_snapshot list) =
  let base_by_label = List.map baseline ~f:(fun s -> (s.label, s)) in
  let obs_by_label = List.map observed ~f:(fun s -> (s.label, s)) in
  let label_mismatch =
    let base_labels = List.map baseline ~f:(fun s -> s.label) in
    let obs_labels = List.map observed ~f:(fun s -> s.label) in
    if List.equal String.equal base_labels obs_labels then []
    else
      [
        ( "<profiles>",
          "labels",
          Printf.sprintf "profile list mismatch: expected [%s], got [%s]"
            (String.concat ~sep:", " base_labels)
            (String.concat ~sep:", " obs_labels) );
      ]
  in
  let per_profile =
    List.concat_map base_by_label ~f:(fun (label, base) ->
        match List.Assoc.find obs_by_label label ~equal:String.equal with
        | None -> [ (label, "missing", Printf.sprintf "%s: missing from observed snapshots" label) ]
        | Some obs ->
            let comp_diffs =
              if List.length base.components <> List.length obs.components then
                [
                  ( label,
                    "components",
                    Printf.sprintf "%s: component count mismatch (%d vs %d)" label
                      (List.length base.components) (List.length obs.components) );
                ]
              else
                List.filter_map (List.zip_exn base.components obs.components)
                  ~f:(fun ((bn, bv), (on, ov)) ->
                    if String.equal bn on && String.equal bv ov then None
                    else
                      Some
                        ( label,
                          bn,
                          Printf.sprintf "%s.%s drifted: expected %s=%S, got %s=%S" label bn bn bv
                            on ov ))
            in
            let key_diff =
              if String.equal base.full_key obs.full_key then []
              else
                [
                  ( label,
                    "full_key",
                    Printf.sprintf "%s.full_key drifted: expected %S, got %S" label base.full_key
                      obs.full_key );
                ]
            in
            comp_diffs @ key_diff)
  in
  label_mismatch @ per_profile

let serialize_drift diffs =
  List.map diffs ~f:(fun (label, field, _) -> label ^ "." ^ field)
  |> List.sort ~compare:String.compare |> String.concat ~sep:","

let moved_components before after =
  List.filter_map (List.zip_exn before after) ~f:(fun ((name, a), (_, b)) ->
      Option.some_if (not (String.equal a b)) name)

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
        | Stated (key, value) -> Utils.state_config ~key ~data:value);
      f ())

let with_stated_key key value ~resync_numerics f =
  let previous = Utils.stated_config key in
  Utils.state_config ~key ~data:value;
  let restore () =
    (match previous with
    | None -> Utils.unstate_config key
    | Some data -> Utils.state_config ~key ~data);
    if resync_numerics then Ir.Numerics.set_policy (Ir.Numerics.default ())
  in
  Exn.protect ~finally:restore ~f:(fun () ->
      if resync_numerics then Ir.Numerics.set_policy (Ir.Numerics.default ());
      let took_effect =
        match Utils.profile_key_source key with
        | Some (v, Utils.From_in_process) -> String.equal v value
        | Some _ | None -> false
      in
      (took_effect, f ()))

let serialize_components comps =
  String.concat ~sep:";" (List.map comps ~f:(fun (k, v) -> k ^ "=" ^ v))

let parse_components s =
  String.split s ~on:';'
  |> List.map ~f:(fun part ->
      match String.lsplit2 part ~on:'=' with
      | Some kv -> kv
      | None -> failwith ("malformed component entry: " ^ part))

let print_snapshots snapshots =
  List.iter snapshots ~f:(fun s ->
      printf "profile\t%s\t%s\t%s\n" s.label s.full_key (serialize_components s.components))

(* Default continuity contract for a backend's own [hardware_limits.codegen_tag] at clean built-in
   defaults. *)
let expected_cuda_default_tag = "graph-capture/no-device-debug"

let expected_hip_default_tag ~target_archs =
  let target_part =
    match CO.hip_target_options ~target_archs with
    | [] -> ""
    | options -> "/hiprtc-target:" ^ CO.render options
  in
  "graph-capture/no-device-debug" ^ target_part
  ^ "/load-free-selects/guarded-barrier-nounroll/hiprtc-math:"
  ^ CO.render (CO.hip_math_options ~fast_math:true)

let live_default_tag_matches ~backend tag =
  match String.lowercase backend with
  | "cuda" -> Option.equal String.equal tag (Some expected_cuda_default_tag)
  | "metal" ->
      Option.equal String.equal tag (CO.metal_regime_tag ~contraction_off:false CO.Modern_split)
      || Option.equal String.equal tag (CO.metal_regime_tag ~contraction_off:false CO.Legacy)
  | "hip" ->
      Option.equal String.equal tag (Some (expected_hip_default_tag ~target_archs:[]))
      || Option.equal String.equal tag (Some (expected_hip_default_tag ~target_archs:[ "gfx1102" ]))
  | _ ->
      (* Host-pool backends hash host-dependent toolchain fingerprints; check non-empty here and pin
         invariance against every CPU Keyed key's explicit default below. *)
      Option.exists tag ~f:(fun s -> not (String.is_empty s))

let child_synthetic_flag = "--child-synthetic"
let child_live_flag = "--child-live"
let child_snapshot_flag = "--child-snapshot"

let run_child_synthetic () =
  let keyed = keyed_classification () in
  let unstated_ok =
    List.for_all keyed ~f:(fun (key, _) -> Option.is_none (Utils.profile_key_source key))
  in
  printf "unstated-ok\t%b\n" unstated_ok;
  let canon = synthetic_canon () in
  let unset_snaps = snapshots_of canon in
  print_snapshots unset_snaps;
  (* Check explicit-default invariance for every non-startup, non-parameter Keyed key -- both in the
     default regime and inside [under] when the key is gated behind another setting. *)
  let per_lookup_defaults =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        match entry.mechanism with
        | Synthetic_per_lookup { default; under; _ } | Live_only_per_lookup { default; under; _ } ->
            Some (key, default, false, under)
        | Shared_numerics { default; _ } -> Some (key, default, true, [])
        | Synthetic_settings _ | Startup_alias _ | Startup_lazy _ | Parameter -> None)
  in
  List.iter per_lookup_defaults ~f:(fun (key, default, resync_numerics, under) ->
      let check_in_regime setups =
        with_setup setups (fun () ->
            let base = snapshots_of canon in
            let took_effect, snaps =
              with_stated_key key default ~resync_numerics (fun () -> snapshots_of canon)
            in
            let diffs = check_continuity ~baseline:base ~observed:snaps in
            if not (took_effect && List.is_empty diffs) then
              eprintf "child-synthetic explicit default %s=%S: took_effect=%b diffs=[%s]\n" key
                default took_effect
                (String.concat ~sep:"; " (List.map diffs ~f:(fun (_, _, d) -> d)));
            took_effect && List.is_empty diffs)
      in
      let ok = check_in_regime [] && (List.is_empty under || check_in_regime under) in
      printf "explicit-default-each\t%s\t%b\n" key ok);
  (* State ALL per-lookup and numerics Keyed keys simultaneously at their defaults. *)
  let all_default_ok =
    let restores =
      List.map per_lookup_defaults ~f:(fun (key, default, _, _) ->
          let prev = Utils.stated_config key in
          Utils.state_config ~key ~data:default;
          (key, prev))
    in
    Exn.protect
      ~finally:(fun () ->
        List.iter restores ~f:(fun (key, prev) ->
            match prev with
            | None -> Utils.unstate_config key
            | Some data -> Utils.state_config ~key ~data);
        Ir.Numerics.set_policy (Ir.Numerics.default ()))
      ~f:(fun () ->
        Ir.Numerics.set_policy (Ir.Numerics.default ());
        let took_all =
          List.for_all per_lookup_defaults ~f:(fun (key, default, _, _) ->
              match Utils.profile_key_source key with
              | Some (v, Utils.From_in_process) -> String.equal v default
              | Some _ | None -> false)
        in
        let snaps = snapshots_of canon in
        let diffs = check_continuity ~baseline:unset_snaps ~observed:snaps in
        if not (took_all && List.is_empty diffs) then
          eprintf "child-synthetic explicit-default-all: took_all=%b diffs=[%s]\n" took_all
            (String.concat ~sep:"; " (List.map diffs ~f:(fun (_, _, d) -> d)));
        took_all && List.is_empty diffs)
  in
  printf "explicit-default-all\t%b\n" all_default_ok;
  (* Check off-default discrimination on every synthetic-reachable Keyed key (shared + production
     CUDA/HIP tag builders) across all six synthetic profiles. *)
  List.iter keyed_defaults ~f:(fun (key, entry) ->
      let component = List.Assoc.find_exn keyed key ~equal:String.equal in
      let check_off ~under run_off =
        with_setup under (fun () ->
            let base_in_regime = snapshots_of canon in
            let moved_per_profile =
              run_off (fun () ->
                  let after = snapshots_of canon in
                  List.map2_exn base_in_regime after ~f:(fun b a ->
                      let p =
                        List.find_exn synthetic_profiles ~f:(fun sp ->
                            String.equal sp.label b.label)
                      in
                      (p, moved_components b.components a.components)))
            in
            List.exists moved_per_profile ~f:(fun per_prof ->
                List.for_all per_prof ~f:(fun (p, moved) ->
                    if in_scope_facts entry.scope ~backend:p.backend ~facts:p.facts then
                      List.mem moved component ~equal:String.equal
                    else List.is_empty moved)))
      in
      match entry.mechanism with
      | Synthetic_per_lookup { off_defaults; under; _ } ->
          let ok =
            check_off ~under (fun probe ->
                List.map off_defaults ~f:(fun v ->
                    let _, res = with_stated_key key v ~resync_numerics:false probe in
                    res))
          in
          if not ok then eprintf "child-synthetic off-default failed for %s\n" key;
          printf "synthetic-off-default\t%s\t%b\n" key ok
      | Shared_numerics { off_defaults; _ } ->
          let ok =
            check_off ~under:[] (fun probe ->
                List.map off_defaults ~f:(fun v ->
                    let _, res = with_stated_key key v ~resync_numerics:true probe in
                    res))
          in
          if not ok then eprintf "child-synthetic off-default failed for %s\n" key;
          printf "synthetic-off-default\t%s\t%b\n" key ok
      | Synthetic_settings { off_defaults; under; flip; _ } ->
          let ok =
            check_off ~under (fun probe ->
                List.filter_map off_defaults ~f:(fun v ->
                    Option.map (flip v) ~f:(fun restore -> Exn.protect ~finally:restore ~f:probe)))
          in
          if not ok then eprintf "child-synthetic off-default failed for %s\n" key;
          printf "synthetic-off-default\t%s\t%b\n" key ok
      | Live_only_per_lookup _ | Startup_alias _ | Startup_lazy _ | Parameter -> ());
  (* Production CPU and GPU tag builders and pure helpers at clean built-in defaults. *)
  let cc_pool_decision = synthetic_pool_decision () in
  let cc_serial_tag = synthetic_cc_tag ~parallel_grid:`None () in
  let cc_gcc_fma_tag =
    synthetic_cc_tag ~fma_chain:"--param=avoid-fma-max-bits=0" ~parallel_grid:`None ()
  in
  let cc_openmp_tag = synthetic_cc_tag ~parallel_grid:`Openmp () in
  let cuda_tag = CLC.Cuda.codegen_tag () in
  let hip_plain_tag = CLC.Hip.codegen_tag ~target_archs:[] () in
  let hip_gfx1102_tag = CLC.Hip.codegen_tag ~target_archs:[ "gfx1102" ] () in
  let pure_backend_defaults_ok =
    String.equal cc_pool_decision.Utils.Cpu_topology.pool_tag "w2P"
    && Int.equal cc_pool_decision.Utils.Cpu_topology.pool_width 2
    && String.equal cc_serial_tag "26ff7357"
    && String.equal cc_gcc_fma_tag "9e391ebe"
    && String.equal cc_openmp_tag "840b553a"
    && String.equal cuda_tag expected_cuda_default_tag
    && String.equal hip_plain_tag (expected_hip_default_tag ~target_archs:[])
    && String.equal hip_gfx1102_tag (expected_hip_default_tag ~target_archs:[ "gfx1102" ])
    && Option.is_none (CO.metal_regime_tag ~contraction_off:false CO.Modern_split)
    && Option.is_some (CO.metal_regime_tag ~contraction_off:true CO.Modern_split)
    && CLC.cuda_fast_math ()
    && (not (CLC.Cuda.compiler_contraction_off ()))
    && Poly.equal (Ir.Cuda_mma.current_ptx_target ()) Ir.Cuda_mma.Floor
    && CLC.hip_fast_math ()
    && (not (CLC.Hip.compiler_contraction_off ()))
    && List.is_empty (CLC.hip_extra_compile_options ())
  in
  if not pure_backend_defaults_ok then
    eprintf
      "child-synthetic production default tags: cc-pool-tag=%S cc-pool-width=%d cc=%S cc-openmp=%S \
       cuda=%S hip=%S hip-gfx1102=%S\n"
      cc_pool_decision.Utils.Cpu_topology.pool_tag cc_pool_decision.Utils.Cpu_topology.pool_width
      cc_serial_tag cc_openmp_tag cuda_tag hip_plain_tag hip_gfx1102_tag;
  printf "pure-backend-defaults\t%b\n" pure_backend_defaults_ok;
  (* Synthetic negative controls: every perturbation must be detected by [check_continuity], naming
     the exact affected profiles and components. *)
  let neg_forced_mma =
    let prev = !Utils.force_tile_mma_decline in
    Utils.force_tile_mma_decline := Some true;
    let snaps =
      Exn.protect
        ~finally:(fun () -> Utils.force_tile_mma_decline := prev)
        ~f:(fun () -> snapshots_of canon)
    in
    check_continuity ~baseline:unset_snaps ~observed:snaps
  in
  printf "neg-forced-mma\t%s\n" (serialize_drift neg_forced_mma);
  let neg_leaked_tag =
    let snaps =
      snapshots_of
        ~map_limits:(fun _ l -> { l with BI.codegen_tag = Some "leaked-default-gate" })
        canon
    in
    check_continuity ~baseline:unset_snaps ~observed:snaps
  in
  printf "neg-leaked-tag\t%s\n" (serialize_drift neg_leaked_tag);
  let neg_cuda_hip_only =
    let snaps =
      snapshots_of
        ~map_limits:(fun p l ->
          if p.facts.BI.seeds_untuned_default then
            { l with BI.codegen_tag = Some "leaked-cuda-hip-default" }
          else l)
        canon
    in
    check_continuity ~baseline:unset_snaps ~observed:snaps
  in
  printf "neg-cuda-hip-only\t%s\n" (serialize_drift neg_cuda_hip_only);
  let neg_perturbed_numerics =
    let prev = Ir.Numerics.get () in
    Ir.Numerics.set_policy { prev with Ir.Numerics.tf32_matmuls = true };
    let snaps =
      Exn.protect ~finally:(fun () -> Ir.Numerics.set_policy prev) ~f:(fun () -> snapshots_of canon)
    in
    check_continuity ~baseline:unset_snaps ~observed:snaps
  in
  printf "neg-perturbed-numerics\t%s\n" (serialize_drift neg_perturbed_numerics);
  let neg_perturbed_timing =
    let _, snaps =
      with_stated_key "autotune_timing" "isolated" ~resync_numerics:false (fun () ->
          snapshots_of canon)
    in
    check_continuity ~baseline:unset_snaps ~observed:snaps
  in
  printf "neg-perturbed-timing\t%s\n" (serialize_drift neg_perturbed_timing);
  Out_channel.flush stdout

let run_child_live () =
  let keyed = keyed_classification () in
  let unstated_ok =
    List.for_all keyed ~f:(fun (key, _) ->
        String.equal key "backend" || Option.is_none (Utils.profile_key_source key))
  in
  printf "live-unstated-ok\t%b\n" unstated_ok;
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let facts = Context.backend_facts ctx in
  let canon = synthetic_canon () in
  let live_key_and_comps () =
    let limits = Context.hardware_limits ctx in
    let capabilities = Context.codegen_capabilities ctx in
    let regime = SC.resolve_regime ~facts ~limits ~capabilities ~backend () in
    let comps =
      Option.value_exn ~here:[%here]
        (SC.cache_key_components ~timing_identity:synthetic_timing_identity ~regime canon)
      |> List.map ~f:(fun (c, v) -> (Utils.key_component_name c, v))
    in
    let key =
      Option.value_exn ~here:[%here]
        (SC.cache_key ~timing_identity:synthetic_timing_identity ~regime canon)
    in
    (limits.BI.codegen_tag, key, comps)
  in
  let base_tag, base_key, base_comps = live_key_and_comps () in
  let default_tag_ok = live_default_tag_matches ~backend base_tag in
  if not default_tag_ok then
    eprintf "child-live (%s): unexpected default codegen_tag = %s\n" backend
      (Option.value ~default:"<None>" base_tag);
  printf "live-default-tag-ok\t%b\n" default_tag_ok;
  printf "live-key\t%s\n" base_key;
  (* Check explicit-default invariance and off-default movement for every in-scope Keyed key. *)
  List.iter keyed_defaults ~f:(fun (key, entry) ->
      if in_scope_facts entry.scope ~backend ~facts then
        let component = List.Assoc.find_exn keyed key ~equal:String.equal in
        match entry.mechanism with
        | Synthetic_per_lookup { default; off_defaults; under }
        | Live_only_per_lookup { default; off_defaults; under } ->
            let check_live_default setups =
              with_setup setups (fun () ->
                  let reg_tag, reg_key, reg_comps = live_key_and_comps () in
                  let took_effect, (tag', key', comps') =
                    with_stated_key key default ~resync_numerics:false live_key_and_comps
                  in
                  took_effect
                  && Option.equal String.equal reg_tag tag'
                  && String.equal reg_key key'
                  && List.is_empty (moved_components reg_comps comps'))
            in
            let def_ok =
              check_live_default [] && (List.is_empty under || check_live_default under)
            in
            if not def_ok then
              eprintf "child-live (%s): explicit default %s=%S changed live key\n" backend key
                default;
            printf "live-default-each\t%s\t%b\n" key def_ok;
            let off_ok =
              with_setup under (fun () ->
                  let _, _, regime_comps = live_key_and_comps () in
                  List.exists off_defaults ~f:(fun v ->
                      let _, (_, _, after_comps) =
                        with_stated_key key v ~resync_numerics:false live_key_and_comps
                      in
                      List.mem
                        (moved_components regime_comps after_comps)
                        component ~equal:String.equal))
            in
            if not off_ok then
              eprintf "child-live (%s): off-default for %s failed to move %s\n" backend key
                component;
            printf "live-off-default-each\t%s\t%b\n" key off_ok
        | Shared_numerics { default; off_defaults } ->
            let took_effect, (tag', key', comps') =
              with_stated_key key default ~resync_numerics:true live_key_and_comps
            in
            let def_ok =
              took_effect
              && Option.equal String.equal base_tag tag'
              && String.equal base_key key'
              && List.is_empty (moved_components base_comps comps')
            in
            if not def_ok then
              eprintf "child-live (%s): explicit default %s=%S changed live key\n" backend key
                default;
            printf "live-default-each\t%s\t%b\n" key def_ok;
            let off_ok =
              List.exists off_defaults ~f:(fun v ->
                  let _, (_, _, after_comps) =
                    with_stated_key key v ~resync_numerics:true live_key_and_comps
                  in
                  List.mem (moved_components base_comps after_comps) component ~equal:String.equal)
            in
            if not off_ok then
              eprintf "child-live (%s): off-default for %s failed to move %s\n" backend key
                component;
            printf "live-off-default-each\t%s\t%b\n" key off_ok
        | Synthetic_settings { off_defaults; under; flip; _ } ->
            let off_ok =
              with_setup under (fun () ->
                  let _, _, regime_comps = live_key_and_comps () in
                  List.exists off_defaults ~f:(fun v ->
                      match flip v with
                      | None -> false
                      | Some restore ->
                          Exn.protect ~finally:restore ~f:(fun () ->
                              let _, _, after_comps = live_key_and_comps () in
                              List.mem
                                (moved_components regime_comps after_comps)
                                component ~equal:String.equal)))
            in
            if not off_ok then
              eprintf "child-live (%s): off-default settings flip for %s failed to move %s\n"
                backend key component;
            printf "live-off-default-each\t%s\t%b\n" key off_ok
        | Startup_alias _ | Startup_lazy _ | Parameter -> ());
  Out_channel.flush stdout

let run_child_snapshot () =
  let canon = synthetic_canon () in
  print_snapshots (snapshots_of canon);
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let key =
    let regime =
      SC.resolve_regime ~facts:(Context.backend_facts ctx) ~limits:(Context.hardware_limits ctx)
        ~capabilities:(Context.codegen_capabilities ctx)
        ~backend ()
    in
    Option.value_exn ~here:[%here]
      (SC.cache_key ~timing_identity:synthetic_timing_identity ~regime canon)
  in
  printf "live-key\t%s\n" key;
  Out_channel.flush stdout

let () =
  if Array.mem Stdlib.Sys.argv child_synthetic_flag ~equal:String.equal then (
    run_child_synthetic ();
    Stdlib.exit 0)
  else if Array.mem Stdlib.Sys.argv child_live_flag ~equal:String.equal then (
    run_child_live ();
    Stdlib.exit 0)
  else if Array.mem Stdlib.Sys.argv child_snapshot_flag ~equal:String.equal then (
    run_child_snapshot ();
    Stdlib.exit 0)

let clean_env = Fresh_process.strip_ocannl_env (Unix.environment ())

let clean_base_args =
  [
    "--ocannl_no_config_file=true";
    "--ocannl_suppress_welcome_message=true";
    "--ocannl_clean_up_build_files_on_startup=false";
    "--ocannl_clean_up_log_files_on_startup=false";
  ]

type child_result = { label : string; lines : string list list; stderr : string }

let run_child ~label args =
  let ((status, out, err) as run) = Fresh_process.run ~env:clean_env (args @ clean_base_args) in
  match status with
  | Unix.WEXITED 0 ->
      Some
        {
          label;
          lines = List.map (String.split_lines out) ~f:(String.split ~on:'\t');
          stderr = err;
        }
  | _ ->
      Fresh_process.report ~label run;
      None

let surface_child_stderr child =
  if not (String.is_empty child.stderr) then
    eprintf "%s stderr:\n%s\n%!" child.label (Fresh_process.prefixed child.stderr)

let parse_profiles lines =
  List.filter_map lines ~f:(function
    | [ "profile"; label; full_key; comps ] ->
        Some { label; full_key; components = parse_components comps }
    | _ -> None)

let find_bool lines tag =
  List.find_map lines ~f:(function
    | [ t; "true" ] when String.equal t tag -> Some true
    | [ t; "false" ] when String.equal t tag -> Some false
    | _ -> None)
  |> Option.value ~default:false

let find_string lines tag =
  List.find_map lines ~f:(function [ t; v ] when String.equal t tag -> Some v | _ -> None)

let keyed_rows lines tag =
  List.filter_map lines ~f:(function
    | [ t; key; v ] when String.equal t tag -> Some (key, Bool.of_string v)
    | _ -> None)

let exact_key_set ~label ~expected ~observed =
  let exp_sorted = List.sort expected ~compare:String.compare in
  let obs_sorted = List.sort observed ~compare:String.compare in
  let ok = List.equal String.equal exp_sorted obs_sorted in
  (if not ok then
     let es = Set.of_list (module String) exp_sorted in
     let os = Set.of_list (module String) obs_sorted in
     let missing = Set.diff es os |> Set.to_list in
     let extra = Set.diff os es |> Set.to_list in
     let dups = List.find_all_dups observed ~compare:String.compare in
     eprintf "%s key-set mismatch: missing=[%s] extra=[%s] dups=[%s]\n" label
       (String.concat ~sep:", " missing) (String.concat ~sep:", " extra)
       (String.concat ~sep:", " dups));
  ok

let expected_drift profiles field =
  List.concat_map profiles ~f:(fun p -> [ p ^ "." ^ field; p ^ ".full_key" ])
  |> List.sort ~compare:String.compare |> String.concat ~sep:","

let () =
  (* 1. Exhaustive wiring over [Utils.config_key_classification]'s [Keyed _] class. *)
  let keyed_names = keyed_classification () |> List.map ~f:fst in
  let tabled_names = List.map keyed_defaults ~f:fst in
  p "keyed_defaults covers exactly the Keyed class of Utils.config_key_classification"
    (exact_key_set ~label:"keyed_defaults" ~expected:keyed_names ~observed:tabled_names);

  (* 2. Clean synthetic default-key continuity across all six backend fact profiles (including
     production CUDA and HIP codegen tag builders). *)
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let facts = Context.backend_facts ctx in
  eprintf "schedule_cache_key_continuity: running on %s (not part of the golden)\n%!" backend;
  let synthetic_child = run_child ~label:"child-synthetic" [ child_synthetic_flag ] in
  let synthetic_lines = Option.value_map synthetic_child ~default:[] ~f:(fun c -> c.lines) in
  let dump_synthetic_on_fail ok =
    if not ok then Option.iter synthetic_child ~f:surface_child_stderr;
    ok
  in
  p "the clean-default synthetic child completed with every Keyed key unstated"
    (dump_synthetic_on_fail (find_bool synthetic_lines "unstated-ok"));
  let observed_profiles = parse_profiles synthetic_lines in
  p "Schedule_cache.cache_regime_version matches the pinned continuity baseline regime"
    (Int.equal (SC.Version.number SC.cache_regime_version) pinned_regime_version);
  (* The baselines pin the generation as text, so a key that spelled it as a literal would keep
     matching them after a bump. *)
  p_all ~min:3 "every versioned queued key spells Schedule_cache.queued_objective_version"
    (List.filter_map observed_profiles ~f:(fun s ->
         Option.bind
           (List.Assoc.find s.components "timing" ~equal:String.equal)
           ~f:(String.chop_prefix ~prefix:"tqueued-v")))
    ~f:(String.equal (Int.to_string (SC.Version.number SC.queued_objective_version)));
  let baseline_diffs = check_continuity ~baseline:pinned_baselines ~observed:observed_profiles in
  List.iter baseline_diffs ~f:(fun (_, _, d) -> eprintf "continuity drift: %s\n" d);
  p_empty ~min:6
    "clean built-in default cache keys match the pinned baseline on cc, cc-pool, metal, cuda, hip, \
     and hip-gfx1102"
    ~over:observed_profiles baseline_diffs;

  (* 3. Explicit-default invariance and non-default discrimination on synthetic profiles, with exact
     sorted key-set completeness checks. *)
  let expected_explicit_keys =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        match entry.mechanism with
        | Synthetic_per_lookup _ | Live_only_per_lookup _ | Shared_numerics _ -> Some key
        | Synthetic_settings _ | Startup_alias _ | Startup_lazy _ | Parameter -> None)
  in
  let explicit_each = keyed_rows synthetic_lines "explicit-default-each" in
  p "explicit-default synthetic checks report one result per per-lookup and numerics Keyed key"
    (dump_synthetic_on_fail
       (exact_key_set ~label:"explicit-default-each" ~expected:expected_explicit_keys
          ~observed:(List.map explicit_each ~f:fst)));
  p_all ~min:25
    "stating any per-lookup or numerics Keyed key at its built-in default preserves all six \
     synthetic default cache keys"
    explicit_each ~f:(fun (_, ok) -> dump_synthetic_on_fail ok);
  p "stating all per-lookup and numerics Keyed keys together at their defaults preserves the keys"
    (dump_synthetic_on_fail (find_bool synthetic_lines "explicit-default-all"));

  let expected_synthetic_off_keys =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        match entry.mechanism with
        | Synthetic_per_lookup _ | Shared_numerics _ | Synthetic_settings _ -> Some key
        | Live_only_per_lookup _ | Startup_alias _ | Startup_lazy _ | Parameter -> None)
  in
  let synthetic_off = keyed_rows synthetic_lines "synthetic-off-default" in
  p "synthetic off-default checks report one result per shared, CPU, and CUDA/HIP Keyed key"
    (dump_synthetic_on_fail
       (exact_key_set ~label:"synthetic-off-default" ~expected:expected_synthetic_off_keys
          ~observed:(List.map synthetic_off ~f:fst)));
  p_all ~min:30
    "flipping each shared, CPU, or CUDA/HIP Keyed gate off its default moves its classified \
     component on in-scope synthetic profiles and leaves out-of-scope profiles unchanged"
    synthetic_off ~f:(fun (_, ok) -> dump_synthetic_on_fail ok);
  p
    "production CPU and GPU default tag builders (CC, CUDA, HIP, Metal) stay at their continuity \
     defaults"
    (dump_synthetic_on_fail (find_bool synthetic_lines "pure-backend-defaults"));

  (* 4. Live backend default-key continuity (zero backend-skip branches), with exact sorted key-set
     completeness checks. *)
  let live_child =
    run_child ~label:"child-live" [ child_live_flag; "--ocannl_backend=" ^ backend ]
  in
  let live_lines = Option.value_map live_child ~default:[] ~f:(fun c -> c.lines) in
  let dump_live_on_fail ok =
    if not ok then Option.iter live_child ~f:surface_child_stderr;
    ok
  in
  p "the clean-default live child completed with every Keyed key other than backend unstated"
    (dump_live_on_fail (find_bool live_lines "live-unstated-ok"));
  p "the running backend's default hardware_limits.codegen_tag preserves its continuity contract"
    (dump_live_on_fail (find_bool live_lines "live-default-tag-ok"));
  let expected_live_default_keys =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        if not (in_scope_facts entry.scope ~backend ~facts) then None
        else
          match entry.mechanism with
          | Synthetic_per_lookup _ | Live_only_per_lookup _ | Shared_numerics _ -> Some key
          | Synthetic_settings _ | Startup_alias _ | Startup_lazy _ | Parameter -> None)
  in
  let live_default_each = keyed_rows live_lines "live-default-each" in
  p "live explicit-default checks report one result per in-scope per-lookup and numerics Keyed key"
    (dump_live_on_fail
       (exact_key_set ~label:"live-default-each" ~expected:expected_live_default_keys
          ~observed:(List.map live_default_each ~f:fst)));
  p_all ~min:8
    "on the running backend, stating every in-scope per-lookup or numerics Keyed key at its \
     built-in default preserves the live default cache key and backend tag"
    live_default_each ~f:(fun (_, ok) -> dump_live_on_fail ok);
  let expected_live_off_keys =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        if not (in_scope_facts entry.scope ~backend ~facts) then None
        else
          match entry.mechanism with
          | Synthetic_per_lookup _ | Live_only_per_lookup _ | Shared_numerics _
          | Synthetic_settings _ ->
              Some key
          | Startup_alias _ | Startup_lazy _ | Parameter -> None)
  in
  let live_off_each = keyed_rows live_lines "live-off-default-each" in
  p "live off-default checks report one result per in-scope non-lazy Keyed key"
    (dump_live_on_fail
       (exact_key_set ~label:"live-off-default-each" ~expected:expected_live_off_keys
          ~observed:(List.map live_off_each ~f:fst)));
  p_all ~min:10
    "on the running backend, flipping every in-scope non-lazy Keyed key off its default moves its \
     classified component"
    live_off_each ~f:(fun (_, ok) -> dump_live_on_fail ok);

  (* 5. Per-key startup and lazy Keyed default invariance: every startup key runs its plain
     unset-gate probe unconditionally, plus any [extra_gates] parent-gate probes, requiring every
     child to emit all six synthetic profiles and a concrete [live-key]. *)
  let startup_cases =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        match entry.mechanism with
        | Synthetic_settings { default; extra_gates; _ } | Startup_lazy { default; extra_gates } ->
            Some (key, default, extra_gates)
        | Startup_alias { default; _ } -> Some (key, default, [])
        | Synthetic_per_lookup _ | Shared_numerics _ | Live_only_per_lookup _ | Parameter -> None)
  in
  let snapshot_cache = Hashtbl.create (module String) in
  let unset_snapshot_for gate_args =
    let cache_key = String.concat ~sep:" " gate_args in
    Hashtbl.find_or_add snapshot_cache cache_key ~default:(fun () ->
        run_child
          ~label:("child-unset-gate[" ^ cache_key ^ "]")
          ([ child_snapshot_flag; "--ocannl_backend=" ^ backend ] @ gate_args))
  in
  let startup_results =
    List.map startup_cases ~f:(fun (key, default, extra_gates) ->
        let gates = [] :: extra_gates in
        let probes_run = ref 0 in
        let ok =
          List.for_all gates ~f:(fun gate_args ->
              Int.incr probes_run;
              match
                ( unset_snapshot_for gate_args,
                  run_child ~label:("child-startup-default-" ^ key)
                    ([ child_snapshot_flag; "--ocannl_backend=" ^ backend ]
                    @ gate_args
                    @ [ "--ocannl_" ^ key ^ "=" ^ default ]) )
              with
              | Some base_child, Some def_child ->
                  let base_profiles = parse_profiles base_child.lines in
                  let def_profiles = parse_profiles def_child.lines in
                  let profiles_present =
                    List.length base_profiles = List.length synthetic_profiles
                    && List.length def_profiles = List.length synthetic_profiles
                  in
                  let diffs = check_continuity ~baseline:base_profiles ~observed:def_profiles in
                  let live_eq =
                    match
                      ( find_string base_child.lines "live-key",
                        find_string def_child.lines "live-key" )
                    with
                    | Some base_key, Some def_key -> String.equal base_key def_key
                    | _ -> false
                  in
                  let plain_matches_pinned =
                    (not (List.is_empty gate_args))
                    || List.is_empty
                         (check_continuity ~baseline:pinned_baselines ~observed:def_profiles)
                  in
                  let gate_ok =
                    profiles_present && List.is_empty diffs && live_eq && plain_matches_pinned
                  in
                  if not gate_ok then (
                    eprintf
                      "startup-default %s=%S (gate=[%s]): profiles=%d/%d live=%s pinned=%s \
                       diffs=[%s]\n"
                      key default
                      (String.concat ~sep:" " gate_args)
                      (List.length base_profiles) (List.length def_profiles)
                      (if live_eq then "same" else "MISSING-OR-DRIFT")
                      (if plain_matches_pinned then "same" else "DRIFT")
                      (String.concat ~sep:"; " (List.map diffs ~f:(fun (_, _, d) -> d)));
                    surface_child_stderr base_child;
                    surface_child_stderr def_child);
                  gate_ok
              | _ -> false)
        in
        (key, !probes_run >= 1 && ok))
  in
  p "startup-default checks cover every startup and lazy Keyed key"
    (exact_key_set ~label:"startup-defaults"
       ~expected:(List.map startup_cases ~f:(fun (k, _, _) -> k))
       ~observed:(List.map startup_results ~f:fst));
  p_all ~min:7
    "stating each startup or lazy Keyed key individually at its built-in default (plain and behind \
     its parent gate) preserves all six synthetic keys and the live backend key"
    startup_results ~f:snd;

  let alias_on_child =
    run_child ~label:"child-alias-on"
      [ child_snapshot_flag; "--ocannl_backend=" ^ backend; "--ocannl_big_models=true" ]
  in
  let alias_on_profiles =
    Option.value_map alias_on_child ~default:[] ~f:(fun c -> parse_profiles c.lines)
  in
  p_all ~min:6
    "stating the startup alias big_models=true moves only the codegen component away from baseline"
    (List.zip_exn observed_profiles alias_on_profiles) ~f:(fun (before, after) ->
      let ok =
        List.equal String.equal (moved_components before.components after.components) [ "codegen" ]
      in
      if not ok then Option.iter alias_on_child ~f:surface_child_stderr;
      ok);

  (* 6. Built-in negative controls: the continuity oracle must reject any default-perturbing gate
     and identify the exact drifted profiles and components. *)
  let all_labels = List.map synthetic_profiles ~f:(fun p -> p.label) in
  let controls =
    [
      ( "forced Tile_mma decline (shared codegen_tag)",
        find_string synthetic_lines "neg-forced-mma",
        expected_drift all_labels "codegen" );
      ( "leaked backend codegen_tag token",
        find_string synthetic_lines "neg-leaked-tag",
        expected_drift all_labels "codegen" );
      ( "leaked CUDA/HIP-only default gate (staging#2405 shape)",
        find_string synthetic_lines "neg-cuda-hip-only",
        expected_drift [ "cuda"; "hip"; "hip-gfx1102" ] "codegen" );
      ( "perturbed default Numerics.t",
        find_string synthetic_lines "neg-perturbed-numerics",
        expected_drift all_labels "numerics" );
      ( "perturbed default autotune_timing",
        find_string synthetic_lines "neg-perturbed-timing",
        expected_drift all_labels "timing" );
    ]
  in
  p_all ~min:5
    "negative controls: a gate perturbing default codegen, backend tag, CUDA/HIP seeding gate, \
     numerics, or timing is rejected on the exact affected profiles and components"
    controls ~f:(fun (desc, got, expected) ->
      let ok = Option.equal String.equal got (Some expected) in
      if not ok then (
        eprintf "negative control %s: expected [%s], got [%s]\n" desc expected
          (Option.value ~default:"<missing>" got);
        Option.iter synthetic_child ~f:surface_child_stderr);
      ok)
