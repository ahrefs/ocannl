(* gh-ocannl-1253: every field of the device description has a cache-identity class, and the cache
   key hashes the Key-class projection only.

   The types hold the classes (gh-ocannl-2665). [Backend_intf.limits_key] destructures the whole
   [hardware_limits] record with no [; _], copying each [Key] field into [Limits_key.t], and the
   record carries the [Untimed] and the [Reporting] fields as sealed components: a new field is a
   compile error until it is classified, and reading a non-[Key] one takes a function whose alert
   the reader waives. This test holds what the compiler cannot.

   Executed: the classes are read off the projection's and the components' own sexps, they partition
   what the full record prints, and a toggle per field covers that set. Toggling a field outside
   [Key] leaves the schedule cache's codegen component ([Schedule_cache.codegen_tag], which hashes
   the projection) unchanged; toggling a [Key] field changes it. The projection renders
   byte-identically to the full record with both components unset, so the key of every record that
   existed before them is the key it had, on every preset here ([schedule_cache_device] makes the
   same claim on the running backend's own limits; this test holds no backend). *)

open Base
open Stdio
open Verdict.Claims
module BI = Ir.Backend_intf
module SC = Ir.Schedule_cache

(* A record with every field present (options [Some], the [[@sexp.option]] ones included), so its
   derived sexp names every field. A full literal, not a [with] update: a new field fails to compile
   here until it is given a value -- and a toggle below. *)
let full =
  {
    BI.max_bound_pools = Some 31;
    max_threads_per_workgroup = Some 1024;
    max_workgroup_memory_bytes = Some 49152;
    workgroup_residency =
      [
        {
          BI.mp_count = 64;
          mp_max_threads = 1536;
          mp_max_blocks = Some 24;
          mp_warp_size = Some 32;
          mp_workgroup_memory_bytes = 102400;
          mp_workgroup_memory_reserve_bytes = 1024;
          mp_integrated = false;
        };
      ];
    max_thread_private_bytes = Some 4096;
    max_work_items_per_dim = Some 0xffff_ffff;
    max_workgroup_dims = Some (1024, 1024, 64);
    max_grid_x = Some 0x7fff_ffff;
    max_grid_yz = Some 65535;
    mma = Some BI.minimal_mma_capability;
    simd_vector = { Ir.Vector_file.bytes = 16; registers = 32 };
    peak_flops = Some 1e13;
    peak_memory_bandwidth = Some 1e12;
    untimed =
      BI.seal_untimed
        {
          cache_capacity_bytes = Some (1 lsl 30);
          max_resident_threads = Some 65536;
          cache_bandwidth = Some 2e12;
          issue_rate = Some 3e12;
          dram_bandwidth = Some 5e11;
          mma_rate = Some 1e13;
          device_gather_rate = Some 3e10;
          multiprocessors = Some 64;
          fill_threads = Some 256;
          fill_chains = Some 8;
          transaction_rate = Some 2e11;
          device_wavefronts = [ Some 32 ];
          workgroup_bytes_per_multiprocessor = Some 131072;
          staged_copy_rate = Some 1e12;
          staged_idle_rate = Some 1e12;
          shared_load_rate = Some 1e13;
          fill_lane_width = Some 32;
          barrier_rate = Some 1.5e11;
        };
    reporting =
      BI.seal_reporting
        {
          mma_peak_f16 =
            Some
              {
                BI.mma_peak_flops = 3e13;
                mma_peak_provenance = Datasheet_class "f16";
                mma_peak_accum = F32_accum_only;
              };
          mma_peak_bf16 =
            Some
              {
                BI.mma_peak_flops = 3e13;
                mma_peak_provenance = Datasheet_class "bf16";
                mma_peak_accum = F32_accum_only;
              };
          mma_peak_tf32 =
            Some
              {
                BI.mma_peak_flops = 1.5e13;
                mma_peak_provenance = Datasheet_class "tf32";
                mma_peak_accum = F32_accum_only;
              };
          mma_peak_fp8 =
            Some
              {
                BI.mma_peak_flops = 6e13;
                mma_peak_provenance = Datasheet_class "fp8";
                mma_peak_accum = F32_accum_only;
              };
          mma_uses_scalar_peak = true;
        };
    native_fp16_arithmetic = true;
    simdgroup_width = Some 32;
    lane_scalar_recompute_cheap = true;
    lane_all_reduce_simdgroups = 4;
    online_softmax_auto_block = 16;
    worker_pool_tag = Some "w8";
    codegen_tag = Some "tag";
  }

(* Each toggle sets a value different from [full]. The vector file and workgroup residency have
   independent components that must move the key on their own. *)
let toggles : (string * (BI.hardware_limits -> BI.hardware_limits)) list =
  let untimed = Limits_fixtures.with_untimed and reporting = Limits_fixtures.with_reporting in
  [
    ("max_bound_pools", fun l -> { l with max_bound_pools = Some 7 });
    ("max_threads_per_workgroup", fun l -> { l with max_threads_per_workgroup = Some 512 });
    ("max_workgroup_memory_bytes", fun l -> { l with max_workgroup_memory_bytes = Some 1 });
    ( "workgroup_residency",
      fun l ->
        {
          l with
          workgroup_residency =
            [
              {
                BI.mp_count = 16;
                mp_max_threads = 2048;
                mp_max_blocks = Some 32;
                mp_warp_size = Some 32;
                mp_workgroup_memory_bytes = 131072;
                mp_workgroup_memory_reserve_bytes = 0;
                mp_integrated = false;
              };
            ];
        } );
    (* Identical occupancy limits can seed different nopad menus on integrated and discrete GPUs. *)
    ( "workgroup_residency",
      fun l ->
        {
          l with
          workgroup_residency =
            List.map l.workgroup_residency ~f:(fun mp -> { mp with mp_integrated = true });
        } );
    ("max_thread_private_bytes", fun l -> { l with max_thread_private_bytes = Some 1 });
    ("max_workgroup_dims", fun l -> { l with max_workgroup_dims = Some (1, 1, 1) });
    ("max_grid_x", fun l -> { l with max_grid_x = Some 1 });
    ("max_work_items_per_dim", fun l -> { l with max_work_items_per_dim = Some 1 });
    ("max_grid_yz", fun l -> { l with max_grid_yz = Some 1 });
    ("mma", fun l -> { l with mma = None });
    (* Both halves of the vector file (gh-ocannl-1399): each moves the key on its own. *)
    ("simd_vector", fun l -> { l with simd_vector = { l.simd_vector with bytes = 64 } });
    ("simd_vector", fun l -> { l with simd_vector = { l.simd_vector with registers = 16 } });
    ("peak_flops", fun l -> { l with peak_flops = Some 1. });
    ("peak_memory_bandwidth", fun l -> { l with peak_memory_bandwidth = Some 1. });
    ("cache_capacity_bytes", fun l -> untimed l (fun u -> { u with cache_capacity_bytes = Some 1 }));
    ("max_resident_threads", fun l -> untimed l (fun u -> { u with max_resident_threads = Some 1 }));
    ("cache_bandwidth", fun l -> untimed l (fun u -> { u with cache_bandwidth = Some 1. }));
    ("issue_rate", fun l -> untimed l (fun u -> { u with issue_rate = Some 1. }));
    ("dram_bandwidth", fun l -> untimed l (fun u -> { u with dram_bandwidth = Some 1. }));
    ("mma_rate", fun l -> untimed l (fun u -> { u with mma_rate = Some 1. }));
    ("device_gather_rate", fun l -> untimed l (fun u -> { u with device_gather_rate = Some 1. }));
    ("multiprocessors", fun l -> untimed l (fun u -> { u with multiprocessors = Some 1 }));
    ("fill_threads", fun l -> untimed l (fun u -> { u with fill_threads = Some 1 }));
    ("fill_chains", fun l -> untimed l (fun u -> { u with fill_chains = Some 1 }));
    ("transaction_rate", fun l -> untimed l (fun u -> { u with transaction_rate = Some 1. }));
    ("device_wavefronts", fun l -> untimed l (fun u -> { u with device_wavefronts = [ Some 64 ] }));
    ( "workgroup_bytes_per_multiprocessor",
      fun l -> untimed l (fun u -> { u with workgroup_bytes_per_multiprocessor = Some 1 }) );
    ("staged_copy_rate", fun l -> untimed l (fun u -> { u with staged_copy_rate = Some 1. }));
    ("staged_idle_rate", fun l -> untimed l (fun u -> { u with staged_idle_rate = Some 1. }));
    ("shared_load_rate", fun l -> untimed l (fun u -> { u with shared_load_rate = Some 1. }));
    ("fill_lane_width", fun l -> untimed l (fun u -> { u with fill_lane_width = Some 64 }));
    ("barrier_rate", fun l -> untimed l (fun u -> { u with barrier_rate = Some 1. }));
    ( "mma_peak_f16",
      fun l ->
        reporting l (fun r ->
            {
              r with
              mma_peak_f16 =
                Some
                  {
                    BI.mma_peak_flops = 1.;
                    mma_peak_provenance = Measured_run "toggle";
                    mma_peak_accum = Any_accum;
                  };
            }) );
    ( "mma_peak_bf16",
      fun l ->
        reporting l (fun r ->
            {
              r with
              mma_peak_bf16 =
                Some
                  {
                    BI.mma_peak_flops = 1.;
                    mma_peak_provenance = Measured_run "toggle";
                    mma_peak_accum = Any_accum;
                  };
            }) );
    ( "mma_peak_tf32",
      fun l ->
        reporting l (fun r ->
            {
              r with
              mma_peak_tf32 =
                Some
                  {
                    BI.mma_peak_flops = 1.;
                    mma_peak_provenance = Measured_run "toggle";
                    mma_peak_accum = Any_accum;
                  };
            }) );
    ( "mma_peak_fp8",
      fun l ->
        reporting l (fun r ->
            {
              r with
              mma_peak_fp8 =
                Some
                  {
                    BI.mma_peak_flops = 1.;
                    mma_peak_provenance = Measured_run "toggle";
                    mma_peak_accum = Any_accum;
                  };
            }) );
    ("mma_uses_scalar_peak", fun l -> reporting l (fun r -> { r with mma_uses_scalar_peak = false }));
    ("native_fp16_arithmetic", fun l -> { l with native_fp16_arithmetic = false });
    ("simdgroup_width", fun l -> { l with simdgroup_width = Some 64 });
    ("lane_scalar_recompute_cheap", fun l -> { l with lane_scalar_recompute_cheap = false });
    ("lane_all_reduce_simdgroups", fun l -> { l with lane_all_reduce_simdgroups = 1 });
    ("online_softmax_auto_block", fun l -> { l with online_softmax_auto_block = 0 });
    ("worker_pool_tag", fun l -> { l with worker_pool_tag = Some "w24" });
    ("codegen_tag", fun l -> { l with codegen_tag = Some "other" });
  ]

let field_names sexp =
  match sexp with
  | Sexp.List fields ->
      List.filter_map fields ~f:(function
        | Sexp.List (Sexp.Atom name :: _) -> Some name
        | _ -> None)
  | Sexp.Atom _ -> []

let all_fields = field_names (BI.sexp_of_hardware_limits full)
let key_fields = field_names (BI.Limits_key.sexp_of_t (BI.limits_key full))
let is_key name = List.mem key_fields name ~equal:String.equal
let untimed_fields = field_names (BI.sexp_of_sealed_untimed full.untimed)
let reporting_fields = field_names (BI.sexp_of_sealed_reporting full.reporting)

let key_of limits =
  SC.codegen_tag ~facts:Ir.Backend_intf.cuda_facts ~limits ~capabilities:BI.no_codegen_capabilities
    ()

let () =
  let names = List.map toggles ~f:fst in
  p_all ~min:1 "every field of the record has a toggle here" all_fields ~f:(fun f ->
      List.mem names f ~equal:String.equal);
  p_all ~min:1 "every toggle here names a field of the record" names ~f:(fun f ->
      List.mem all_fields f ~equal:String.equal);
  (* The ranking score's capacity, residency, its cache, issue, DRAM, tile-MMA, device-gather,
     memory-transaction and staged-copy rates, its launch fill's three constants and its occupancy
     capacity. *)
  p "the Untimed fields are the ranking score's capacities, residency, seven rates and launch fill"
    (List.equal String.equal
       (List.sort untimed_fields ~compare:String.compare)
       [
         "barrier_rate";
         "cache_bandwidth";
         "cache_capacity_bytes";
         "device_gather_rate";
         "device_wavefronts";
         "dram_bandwidth";
         "fill_chains";
         "fill_lane_width";
         "fill_threads";
         "issue_rate";
         "max_resident_threads";
         "mma_rate";
         "multiprocessors";
         "shared_load_rate";
         "staged_copy_rate";
         "staged_idle_rate";
         "transaction_rate";
         "workgroup_bytes_per_multiprocessor";
       ]);
  p "the Reporting fields are the four per-format MMA peaks and the scalar-ALU flag"
    (List.equal String.equal
       (List.sort reporting_fields ~compare:String.compare)
       [ "mma_peak_bf16"; "mma_peak_f16"; "mma_peak_fp8"; "mma_peak_tf32"; "mma_uses_scalar_peak" ]);
  p "the Key, Untimed and Reporting projections partition hardware_limits pairwise-disjointly"
    ((* Two components may each declare the same name, which the record then prints twice. *)
     let combined = key_fields @ untimed_fields @ reporting_fields in
     (not (List.contains_dup combined ~compare:String.compare))
     && List.equal String.equal
          (List.sort combined ~compare:String.compare)
          (List.sort all_fields ~compare:String.compare));
  let printed limits name =
    match BI.sexp_of_hardware_limits limits with
    | Sexp.List fields ->
        List.find fields ~f:(function
          | Sexp.List (Sexp.Atom field :: _) -> String.equal field name
          | _ -> false)
    | Sexp.Atom _ -> None
  in
  p_all ~min:(List.length all_fields)
    "every toggle here changes its own field of the printed record" toggles
    ~f:(fun (name, toggle) ->
      not (Option.equal Sexp.equal (printed full name) (printed (toggle full) name)));
  let base = key_of full in
  p_all ~min:(List.length all_fields)
    "toggling a Key field changes the cache key, toggling an Untimed or Reporting field leaves it \
     unchanged"
    toggles ~f:(fun (name, toggle) ->
      let moved = not (String.equal base (key_of (toggle full))) in
      if Bool.equal moved (is_key name) then true
      else (
        eprintf "field %s: key %s, class %s\n" name
          (if moved then "moved" else "unchanged")
          (if is_key name then "Key" else "non-Key");
        false))

let presets =
  [
    ("no_hardware_limits", BI.no_hardware_limits);
    ("every field present", full);
    ( "a CUDA-shaped record",
      {
        BI.no_hardware_limits with
        max_threads_per_workgroup = Some 1024;
        max_workgroup_memory_bytes = Some 49152;
        workgroup_residency =
          [
            {
              BI.mp_count = 70;
              mp_max_threads = 1536;
              mp_max_blocks = Some 24;
              mp_warp_size = Some 32;
              mp_workgroup_memory_bytes = 102400;
              mp_workgroup_memory_reserve_bytes = 1024;
              mp_integrated = false;
            };
          ];
        max_workgroup_dims = Some (1024, 1024, 64);
        max_grid_x = Some 0x7fff_ffff;
        max_grid_yz = Some 65535;
        mma = Some BI.minimal_mma_capability;
        simdgroup_width = Some 32;
        lane_scalar_recompute_cheap = true;
        lane_all_reduce_simdgroups = 4;
        peak_flops = Some 1.5e13;
        peak_memory_bandwidth = Some 8.0e12;
        untimed =
          BI.seal_untimed
            {
              cache_capacity_bytes = Some (1 lsl 30);
              max_resident_threads = Some 71680;
              cache_bandwidth = Some 3e12;
              issue_rate = Some 3.4e12;
              dram_bandwidth = Some 5.8e11;
              mma_rate = Some 1.37e13;
              device_gather_rate = Some 2.9e10;
              multiprocessors = Some 70;
              fill_threads = Some 128;
              fill_chains = Some 8;
              transaction_rate = Some 2e11;
              device_wavefronts = [ Some 32 ];
              workgroup_bytes_per_multiprocessor = Some 65536;
              staged_copy_rate = Some 1e12;
              staged_idle_rate = Some 1e12;
              shared_load_rate = Some 1e13;
              fill_lane_width = Some 32;
              barrier_rate = Some 1.5e11;
            };
        codegen_tag = Some "graph-capture/no-device-debug";
      } );
  ]

let () =
  p_all ~min:(List.length presets)
    "the Key projection renders as the full record with its Untimed and Reporting fields absent, \
     on every preset"
    presets ~f:(fun (name, l) ->
      let without =
        {
          l with
          untimed = BI.seal_untimed BI.no_untimed_limits;
          reporting = BI.seal_reporting BI.no_reporting_limits;
        }
      in
      let ok =
        Sexp.equal (BI.Limits_key.sexp_of_t (BI.limits_key l)) (BI.sexp_of_hardware_limits without)
      in
      if not ok then eprintf "preset %s: projection differs\n" name;
      ok)
