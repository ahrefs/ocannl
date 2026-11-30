(* gh-ocannl-2522: default schedule-cache key continuity across new configuration gates.

   In staging#2405 (gh-ocannl-1663), [cache_key_agreement] confirmed that flipping the new
   [model_default_tensorize] flag moved the [codegen] component, yet the first implementation hashed
   the flag when ON -- its built-in default -- which would have silently invalidated every existing
   default CUDA and HIP schedule-cache entry across an upgrade. [cache_key_agreement] checks which
   component a flip moves, not whether a new gate's built-in default leaves existing default keys
   intact.

   This witness pins continuity in three layers, run inside clean child processes (every [OCANNL_*]
   environment variable stripped and [--ocannl_no_config_file=true]) so neither [test/config]'s
   config file nor ambient overrides can mask a default drift:

   1. Exhaustive wiring over [Utils.config_key_classification]: [keyed_defaults] must match the
   [Keyed _] class exactly (as sorted lists, catching missing, stale and duplicate keys). Every new
   key classified as reaching cache identity therefore joins this test the day it is added.

   2. Independent regime-baseline pin across all four backend fact profiles ([cc], [cc-pool],
   [metal], [cuda], [hip]) on fixed synthetic [(canonical, timing_identity, limits, capabilities)]
   tied to [Schedule_cache.cache_regime_version]. Any gate added to [Schedule_cache.codegen_tag],
   [numerics_tag], [objective_tag], [Backend_intf.Limits_key], or [Numerics.t] that perturbs a
   default key on any backend fails here on every host (including CPU-only CI), with exit 1 so [dune
   promote] cannot accept it. Only an intentional [cache_regime_version] bump updates this baseline.

   3. Explicit-default invariance and non-default discrimination: stating every [Keyed] key at its
   built-in default -- individually, all together, and at startup for startup/lazy keys -- must
   preserve the baseline keys (both across the five synthetic profiles and on the live running
   backend), while stating its off-default value must move its classified component on in-scope
   backends and leave out-of-scope profiles untouched. On the live backend, the backend's own
   default [hardware_limits.codegen_tag] is also held to its continuity contract.

   4. Built-in negative controls: the same [check_continuity] oracle is run on four synthetic
   perturbations (forced Tile_mma decline leaking into [Schedule_cache.codegen_tag], a backend tag
   leaking a default token, a perturbed default [Numerics.t], and a perturbed default
   [autotune_timing]) and must flag every affected profile and component. *)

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
  | Shared_per_lookup of { default : string; off_defaults : string list; under : setup list }
  | Shared_numerics of { default : string; off_defaults : string list }
  | Shared_settings of {
      default : string;
      off_defaults : string list;
      under : setup list;
      flip : string -> (unit -> unit) option;
    }
  | Backend_per_lookup of { default : string; off_defaults : string list; under : setup list }
  | Backend_settings of {
      default : string;
      off_defaults : string list;
      under : setup list;
      flip : string -> (unit -> unit) option;
    }
  | Startup_alias of { default : string; off_default : string }
  | Startup_lazy of { default : string }
  | Parameter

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
   scope, and off-default value(s). Held equal to the [Keyed _] class below as sorted lists. *)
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
    ("cc_pool_core_class", { scope = Cpu; mechanism = Startup_lazy { default = "auto" } });
    ( "cc_backend_optimization_level",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = "3"; off_defaults = [ "1"; "2" ]; under = [] };
      } );
    ( "cc_backend_compiler_command",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = ""; off_defaults = [ "flipped-cc" ]; under = [] };
      } );
    ( "cc_backend_arch_flags",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup { default = "auto"; off_defaults = [ "-mflipped-arch" ]; under = [] };
      } );
    ( "cc_backend_simd_flags",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup { default = "auto"; off_defaults = [ "-mflipped-simd" ]; under = [] };
      } );
    ( "cc_backend_fp_contract",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup { default = "auto"; off_defaults = [ "off"; "on" ]; under = [] };
      } );
    ( "cc_backend_fast_math",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "cc_kernel_part_weight",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = "256"; off_defaults = [ "1" ]; under = [] };
      } );
    ( "debug_check_lane_bounds",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "cc_vector_bytes",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = "-1"; off_defaults = [ "0"; "64" ]; under = [] };
      } );
    ( "cc_vector_registers",
      {
        scope = Cpu;
        mechanism = Backend_per_lookup { default = "-1"; off_defaults = [ "7"; "8" ]; under = [] };
      } );
    ( "cc_fp16_arithmetic",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup { default = "auto"; off_defaults = [ "none"; "promoted" ]; under = [] };
      } );
    ( "cc_parallel_grid",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup { default = "auto"; off_defaults = [ "none"; "openmp" ]; under = [] };
      } );
    ( "cc_parallel_chunks",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup { default = "0"; off_defaults = [ "3"; "5" ]; under = openmp_grid };
      } );
    ("cc_grid_private_bytes_cap", { scope = Cpu; mechanism = Startup_lazy { default = "262144" } });
    ( "cc_grid_min_updates",
      {
        scope = Cpu;
        mechanism =
          Backend_per_lookup
            { default = "16384"; off_defaults = [ "0"; "4096" ]; under = openmp_grid };
      } );
    ( "large_models",
      {
        scope = Every_backend;
        mechanism =
          Shared_settings
            { default = "false"; off_defaults = [ "true" ]; under = []; flip = flip_large_models };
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
          Shared_settings
            {
              default = "0";
              off_defaults = [ "2" ];
              under = [ Routine_logs true ];
              flip = flip_log_level;
            };
      } );
    ( "debug_log_from_routines",
      {
        scope = Every_backend;
        mechanism =
          Shared_settings
            {
              default = "false";
              off_defaults = [ "true" ];
              under = [ Log_level 2 ];
              flip = flip_routine_logs;
            };
      } );
    ( "debug_log_to_stream_files",
      {
        scope = Every_backend;
        mechanism =
          Shared_per_lookup { default = "false"; off_defaults = [ "true" ]; under = logging };
      } );
    ( "output_debug_files_in_build_directory",
      {
        scope = Cuda_hip;
        mechanism =
          Backend_settings
            {
              default = "false";
              off_defaults = [ "true" ];
              under = [ Log_level 2 ];
              flip = flip_debug_files;
            };
      } );
    ( "prefer_backend_uniformity",
      {
        scope = Every_backend;
        mechanism =
          Shared_per_lookup { default = "false"; off_defaults = [ "true" ]; under = logging };
      } );
    ( "buffer_aliasing",
      {
        scope = Every_backend;
        mechanism = Shared_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "gpu_graph_capture",
      {
        scope = Cuda_hip;
        mechanism = Backend_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "cuda_fast_math",
      {
        scope = Cuda;
        mechanism = Backend_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "hip_fast_math",
      {
        scope = Hip;
        mechanism = Backend_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "hip_extra_compile_options",
      {
        scope = Hip;
        mechanism =
          Backend_per_lookup
            { default = ""; off_defaults = [ "-fapprox-func"; "-freciprocal-math" ]; under = [] };
      } );
    ( "metal_fp_contract",
      {
        scope = Metal;
        mechanism = Backend_per_lookup { default = "auto"; off_defaults = [ "off" ]; under = [] };
      } );
    ( "cuda_ptx_target",
      {
        scope = Cuda;
        mechanism =
          Backend_per_lookup { default = "floor"; off_defaults = [ "native" ]; under = [] };
      } );
    ( "gpu_elide_covered_zeros",
      {
        scope = Gpu;
        mechanism = Shared_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "gpu_default_seed_narrow_storage",
      {
        scope = Cuda_hip;
        mechanism = Shared_per_lookup { default = "false"; off_defaults = [ "true" ]; under = [] };
      } );
    ( "model_default_tensorize",
      {
        scope = Cuda_hip;
        mechanism = Shared_per_lookup { default = "true"; off_defaults = [ "false" ]; under = [] };
      } );
    ( "autotune_timing",
      {
        scope = Every_backend;
        mechanism =
          Shared_per_lookup { default = "queued"; off_defaults = [ "isolated" ]; under = [] };
      } );
  ]

let keyed_classification () =
  List.concat_map Utils.config_key_classification ~f:(fun (c, _, keys) ->
      match c with Utils.Keyed component -> List.map keys ~f:(fun k -> (k, component)) | _ -> [])

let synthetic_canon () = SC.canonicalize_code ~node_tag:(fun _ -> "") Ir.Low_level.Noop

let synthetic_timing_identity =
  Some
    { BI.device_signature = "continuity-device"; toolchain_signature = Some "continuity-toolchain" }

type synthetic_profile = {
  label : string;
  backend : string;
  facts : BI.backend_facts;
  limits : BI.hardware_limits;
}

let synthetic_profiles : synthetic_profile list =
  [
    { label = "cc"; backend = "cc"; facts = BI.cc_facts; limits = BI.no_hardware_limits };
    {
      label = "cc-pool";
      backend = "cc";
      facts = BI.cc_facts;
      limits = { BI.no_hardware_limits with worker_pool_tag = Some "w4" };
    };
    { label = "metal"; backend = "metal"; facts = BI.metal_facts; limits = BI.no_hardware_limits };
    { label = "cuda"; backend = "cuda"; facts = BI.cuda_facts; limits = BI.no_hardware_limits };
    { label = "hip"; backend = "hip"; facts = BI.hip_facts; limits = BI.no_hardware_limits };
  ]

type profile_snapshot = { label : string; full_key : string; components : (string * string) list }

let snapshot_of ?(map_limits = fun _ l -> l) canon (p : synthetic_profile) =
  let limits = map_limits p p.limits in
  let components =
    Option.value_exn ~here:[%here]
      (SC.cache_key_components ~facts:p.facts ~timing_identity:synthetic_timing_identity ~limits
         ~capabilities:BI.no_codegen_capabilities canon ~backend:p.backend)
  in
  let full_key =
    Option.value_exn ~here:[%here]
      (SC.cache_key ~facts:p.facts ~timing_identity:synthetic_timing_identity ~limits
         ~capabilities:BI.no_codegen_capabilities canon ~backend:p.backend)
  in
  { label = p.label; full_key; components }

let snapshots_of ?map_limits canon = List.map synthetic_profiles ~f:(snapshot_of ?map_limits canon)

(* Independent regime-8 baseline snapshots for [synthetic_profiles] under built-in defaults.
   Deliberately NOT derived from [Schedule_cache]: an independent reference is what catches a new
   gate accidentally hashing its built-in default (gh-ocannl-2522, staging#2405). Update only on an
   intentional [Schedule_cache.cache_regime_version] bump. *)
let pinned_regime_version = 8

let pinned_baselines : profile_snapshot list =
  let mk ~label ~backend ~codegen ~pool ~timing =
    let digest = "ad5440c8c1f07671c84329c1b00feb90" in
    let numerics = "n67906526" in
    let device = "d071f2a09ab4137f3adbb7739e09b229f" in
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
    mk ~label:"cc" ~backend:"cc" ~codegen:"c3781b555" ~pool:"" ~timing:"tqueued";
    mk ~label:"cc-pool" ~backend:"cc" ~codegen:"cf9cbe24e" ~pool:"pw4" ~timing:"tqueued";
    mk ~label:"metal" ~backend:"metal" ~codegen:"c0848c3d8" ~pool:"" ~timing:"tqueued";
    mk ~label:"cuda" ~backend:"cuda" ~codegen:"c0848c3d8" ~pool:"" ~timing:"tqueued-v3";
    mk ~label:"hip" ~backend:"hip" ~codegen:"c0848c3d8" ~pool:"" ~timing:"tqueued-v3";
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
let live_default_tag_matches ~backend tag =
  match String.lowercase backend with
  | "cuda" -> Option.equal String.equal tag (Some "graph-capture/no-device-debug")
  | "metal" ->
      Option.equal String.equal tag (CO.metal_regime_tag ~contraction_off:false CO.Modern_split)
      || Option.equal String.equal tag (CO.metal_regime_tag ~contraction_off:false CO.Legacy)
  | "hip" ->
      let suffix =
        "/load-free-selects/hiprtc-math:" ^ CO.render (CO.hip_math_options ~fast_math:true)
      in
      let plain = "graph-capture/no-device-debug" ^ suffix in
      let gfx1102 =
        "graph-capture/no-device-debug/hiprtc-target:"
        ^ CO.render (CO.hip_target_options ~target_archs:[ "gfx1102" ])
        ^ suffix
      in
      Option.equal String.equal tag (Some plain) || Option.equal String.equal tag (Some gfx1102)
  | _ ->
      (* Host-pool backends hash host-dependent toolchain fingerprints; check non-empty here and pin
         invariance against every CPU Keyed key's explicit default below. *)
      Option.exists tag ~f:(fun s -> not (String.is_empty s))

let child_synthetic_flag = "--child-synthetic"
let child_live_flag = "--child-live"
let child_startup_defaults_flag = "--child-startup-defaults"
let child_alias_on_flag = "--child-alias-on"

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
        | Shared_per_lookup { default; under; _ } | Backend_per_lookup { default; under; _ } ->
            Some (key, default, false, under)
        | Shared_numerics { default; _ } -> Some (key, default, true, [])
        | Shared_settings _ | Backend_settings _ | Startup_alias _ | Startup_lazy _ | Parameter ->
            None)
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
        took_all && List.is_empty (check_continuity ~baseline:unset_snaps ~observed:snaps))
  in
  printf "explicit-default-all\t%b\n" all_default_ok;
  (* Check off-default discrimination on every shared Keyed key across the five synthetic
     profiles. *)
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
      | Shared_per_lookup { off_defaults; under; _ } ->
          let ok =
            check_off ~under (fun probe ->
                List.map off_defaults ~f:(fun v ->
                    let _, res = with_stated_key key v ~resync_numerics:false probe in
                    res))
          in
          if not ok then eprintf "child-synthetic off-default failed for %s\n" key;
          printf "shared-off-default\t%s\t%b\n" key ok
      | Shared_numerics { off_defaults; _ } ->
          let ok =
            check_off ~under:[] (fun probe ->
                List.map off_defaults ~f:(fun v ->
                    let _, res = with_stated_key key v ~resync_numerics:true probe in
                    res))
          in
          if not ok then eprintf "child-synthetic off-default failed for %s\n" key;
          printf "shared-off-default\t%s\t%b\n" key ok
      | Shared_settings { off_defaults; under; flip; _ } ->
          let ok =
            check_off ~under (fun probe ->
                List.filter_map off_defaults ~f:(fun v ->
                    Option.map (flip v) ~f:(fun restore -> Exn.protect ~finally:restore ~f:probe)))
          in
          if not ok then eprintf "child-synthetic off-default failed for %s\n" key;
          printf "shared-off-default\t%s\t%b\n" key ok
      | Backend_per_lookup _ | Backend_settings _ | Startup_alias _ | Startup_lazy _ | Parameter ->
          ());
  (* Pure backend-default helpers in [arrayjit.ir]. *)
  let pure_backend_defaults_ok =
    Option.is_none (CO.metal_regime_tag ~contraction_off:false CO.Modern_split)
    && Option.is_some (CO.metal_regime_tag ~contraction_off:true CO.Modern_split)
    && CLC.cuda_fast_math ()
    && (not (CLC.Cuda.compiler_contraction_off ()))
    && Poly.equal (Ir.Cuda_mma.current_ptx_target ()) Ir.Cuda_mma.Floor
    && CLC.hip_fast_math ()
    && (not (CLC.Hip.compiler_contraction_off ()))
    && List.is_empty (CLC.hip_extra_compile_options ())
  in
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
    let comps =
      Option.value_exn ~here:[%here]
        (SC.cache_key_components ~facts ~timing_identity:synthetic_timing_identity ~limits
           ~capabilities canon ~backend)
    in
    let key =
      Option.value_exn ~here:[%here]
        (SC.cache_key ~facts ~timing_identity:synthetic_timing_identity ~limits ~capabilities canon
           ~backend)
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
        | Shared_per_lookup { default; off_defaults; under }
        | Backend_per_lookup { default; off_defaults; under } ->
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
            printf "live-default-each\t%s\t%b\n" key def_ok;
            let off_ok =
              List.exists off_defaults ~f:(fun v ->
                  let _, (_, _, after_comps) =
                    with_stated_key key v ~resync_numerics:true live_key_and_comps
                  in
                  List.mem (moved_components base_comps after_comps) component ~equal:String.equal)
            in
            printf "live-off-default-each\t%s\t%b\n" key off_ok
        | Shared_settings { off_defaults; under; flip; _ }
        | Backend_settings { off_defaults; under; flip; _ } ->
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

let run_child_startup_defaults () =
  let canon = synthetic_canon () in
  print_snapshots (snapshots_of canon);
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let key =
    Option.value_exn ~here:[%here]
      (SC.cache_key ~facts:(Context.backend_facts ctx) ~timing_identity:synthetic_timing_identity
         ~limits:(Context.hardware_limits ctx)
         ~capabilities:(Context.codegen_capabilities ctx)
         canon ~backend)
  in
  printf "live-key\t%s\n" key;
  Out_channel.flush stdout

let run_child_alias_on () =
  let canon = synthetic_canon () in
  print_snapshots (snapshots_of canon);
  Out_channel.flush stdout

let () =
  if Array.mem Stdlib.Sys.argv child_synthetic_flag ~equal:String.equal then (
    run_child_synthetic ();
    Stdlib.exit 0)
  else if Array.mem Stdlib.Sys.argv child_live_flag ~equal:String.equal then (
    run_child_live ();
    Stdlib.exit 0)
  else if Array.mem Stdlib.Sys.argv child_startup_defaults_flag ~equal:String.equal then (
    run_child_startup_defaults ();
    Stdlib.exit 0)
  else if Array.mem Stdlib.Sys.argv child_alias_on_flag ~equal:String.equal then (
    run_child_alias_on ();
    Stdlib.exit 0)

let clean_env =
  Array.filter (Unix.environment ()) ~f:(fun entry ->
      match String.lsplit2 entry ~on:'=' with
      | Some (name, _) -> not (String.is_prefix (String.uppercase name) ~prefix:"OCANNL_")
      | None -> true)

let clean_base_args =
  [
    "--ocannl_no_config_file=true";
    "--ocannl_suppress_welcome_message=true";
    "--ocannl_clean_up_build_files_on_startup=false";
    "--ocannl_clean_up_log_files_on_startup=false";
  ]

let run_child ~label args =
  let ((status, out, _) as run) = Fresh_process.run ~env:clean_env (args @ clean_base_args) in
  match status with
  | Unix.WEXITED 0 -> Some (List.map (String.split_lines out) ~f:(String.split ~on:'\t'))
  | _ ->
      Fresh_process.report ~label run;
      None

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

let expected_drift profiles field =
  List.concat_map profiles ~f:(fun p -> [ p ^ "." ^ field; p ^ ".full_key" ])
  |> List.sort ~compare:String.compare |> String.concat ~sep:","

let () =
  (* 1. Exhaustive wiring over [Utils.config_key_classification]'s [Keyed _] class. *)
  let keyed_names =
    keyed_classification () |> List.map ~f:fst |> List.sort ~compare:String.compare
  in
  let tabled_names = List.map keyed_defaults ~f:fst |> List.sort ~compare:String.compare in
  let exact_coverage = List.equal String.equal keyed_names tabled_names in
  (if not exact_coverage then
     let ks = Set.of_list (module String) keyed_names in
     let ts = Set.of_list (module String) tabled_names in
     let missing = Set.diff ks ts |> Set.to_list in
     let extra = Set.diff ts ks |> Set.to_list in
     let dups = List.find_all_dups (List.map keyed_defaults ~f:fst) ~compare:String.compare in
     eprintf "keyed_defaults coverage mismatch: missing=[%s] extra=[%s] dups=[%s]\n"
       (String.concat ~sep:", " missing) (String.concat ~sep:", " extra)
       (String.concat ~sep:", " dups));
  p "keyed_defaults covers exactly the Keyed class of Utils.config_key_classification"
    exact_coverage;

  (* 2. Clean synthetic default-key continuity across all four backend fact profiles. *)
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  eprintf "schedule_cache_key_continuity: running on %s (not part of the golden)\n%!" backend;
  let synthetic_lines =
    match run_child ~label:"child-synthetic" [ child_synthetic_flag ] with
    | Some lines -> lines
    | None -> []
  in
  p "the clean-default synthetic child completed with every Keyed key unstated"
    (find_bool synthetic_lines "unstated-ok");
  let observed_profiles = parse_profiles synthetic_lines in
  p "Schedule_cache.cache_regime_version matches the pinned continuity baseline regime"
    (Int.equal SC.cache_regime_version pinned_regime_version);
  let baseline_diffs = check_continuity ~baseline:pinned_baselines ~observed:observed_profiles in
  List.iter baseline_diffs ~f:(fun (_, _, d) -> eprintf "continuity drift: %s\n" d);
  p_empty ~min:5
    "clean built-in default cache keys match the pinned regime baseline on cc, cc-pool, metal, \
     cuda, and hip"
    ~over:observed_profiles baseline_diffs;

  (* 3. Explicit-default invariance and non-default discrimination on synthetic profiles. *)
  let explicit_each = keyed_rows synthetic_lines "explicit-default-each" in
  p_all ~min:25
    "stating any per-lookup or numerics Keyed key at its built-in default preserves all five \
     synthetic default cache keys"
    explicit_each ~f:snd;
  p "stating all per-lookup and numerics Keyed keys together at their defaults preserves the keys"
    (find_bool synthetic_lines "explicit-default-all");
  let shared_off = keyed_rows synthetic_lines "shared-off-default" in
  p_all ~min:12
    "flipping each shared Keyed gate off its default moves its classified component on in-scope \
     profiles and leaves out-of-scope profiles unchanged"
    shared_off ~f:snd;
  p "pure backend-default helpers (Metal, CUDA, HIP) stay at their continuity defaults"
    (find_bool synthetic_lines "pure-backend-defaults");

  (* 4. Live backend default-key continuity (zero backend-skip branches). *)
  let live_lines =
    match run_child ~label:"child-live" [ child_live_flag; "--ocannl_backend=" ^ backend ] with
    | Some lines -> lines
    | None -> []
  in
  p "the clean-default live child completed with every Keyed key other than backend unstated"
    (find_bool live_lines "live-unstated-ok");
  p "the running backend's default hardware_limits.codegen_tag preserves its continuity contract"
    (find_bool live_lines "live-default-tag-ok");
  let live_default_each = keyed_rows live_lines "live-default-each" in
  p_all ~min:8
    "on the running backend, stating every in-scope per-lookup or numerics Keyed key at its \
     built-in default preserves the live default cache key and backend tag"
    live_default_each ~f:snd;
  let live_off_each = keyed_rows live_lines "live-off-default-each" in
  p_all ~min:10
    "on the running backend, flipping every in-scope non-lazy Keyed key off its default moves its \
     classified component"
    live_off_each ~f:snd;

  (* 5. Startup and lazy Keyed keys stated explicitly at their built-in defaults vs alias flip. *)
  let startup_default_flags =
    List.filter_map keyed_defaults ~f:(fun (key, entry) ->
        match entry.mechanism with
        | Shared_settings { default; _ }
        | Backend_settings { default; _ }
        | Startup_alias { default; _ }
        | Startup_lazy { default } ->
            Some ("--ocannl_" ^ key ^ "=" ^ default)
        | Shared_per_lookup _ | Shared_numerics _ | Backend_per_lookup _ | Parameter -> None)
  in
  let startup_lines =
    match
      run_child ~label:"child-startup-defaults"
        ([ child_startup_defaults_flag; "--ocannl_backend=" ^ backend ] @ startup_default_flags)
    with
    | Some lines -> lines
    | None -> []
  in
  let startup_profiles = parse_profiles startup_lines in
  let startup_diffs = check_continuity ~baseline:pinned_baselines ~observed:startup_profiles in
  List.iter startup_diffs ~f:(fun (_, _, d) -> eprintf "startup-default drift: %s\n" d);
  p_empty ~min:5
    "stating every startup and lazy Keyed key at its built-in default preserves all five synthetic \
     baseline keys"
    ~over:startup_profiles startup_diffs;
  p
    "stating every startup and lazy Keyed key at its built-in default preserves the live backend \
     key"
    (Option.equal String.equal
       (find_string live_lines "live-key")
       (find_string startup_lines "live-key"));
  let alias_on_lines =
    match run_child ~label:"child-alias-on" [ child_alias_on_flag; "--ocannl_big_models=true" ] with
    | Some lines -> lines
    | None -> []
  in
  let alias_on_profiles = parse_profiles alias_on_lines in
  p_all ~min:5
    "stating the startup alias big_models=true moves only the codegen component away from baseline"
    (List.zip_exn observed_profiles alias_on_profiles) ~f:(fun (before, after) ->
      List.equal String.equal (moved_components before.components after.components) [ "codegen" ]);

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
        expected_drift [ "cuda"; "hip" ] "codegen" );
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
      if not ok then
        eprintf "negative control %s: expected [%s], got [%s]\n" desc expected
          (Option.value ~default:"<missing>" got);
      ok)
