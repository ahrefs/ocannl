(* gh-ocannl-2532: HIP cost-model ranking rates on unified, discrete, mixed integrated+discrete,
   non-RDNA, and live HIP hosts.

   On a mixed integrated+discrete RDNA wave32 host, [not all_integrated] is true while
   [all_discrete] is false. Requiring a uniform memory class for [shared_load_rate] keeps either
   class’s register-reuse fit off mixed hosts. Only discrete RDNA wave32 also publishes
   [fill_lane_width]. Because no fleet machine has both an integrated and a discrete AMD GPU, the
   fixture claims exercise the production [Ir.Hip_limits.ranking_rates] selector directly, while the
   HIP-gated leg verifies that a live HIP host's [Context.hardware_limits] agrees with
   [Ir.Hip_limits.ranking_rates] on its [Context.static_properties] device list. *)

open Base
open Verdict.Claims
module HL = Ir.Hip_limits

(* The residency sizes stay 0: [HL.ranking_rates] reads none of them. *)
let summary ~integrated ~gcn_arch_name ~warp_size =
  {
    HL.integrated;
    gcn_arch_name;
    warp_size;
    multiprocessor_count = 0;
    max_threads_per_multiprocessor = 0;
    shared_mem_per_multiprocessor = 0;
  }

let unified_rdna3 = summary ~integrated:true ~gcn_arch_name:"gfx1151" ~warp_size:32
let discrete_rdna3 = summary ~integrated:false ~gcn_arch_name:"gfx1102" ~warp_size:32
let discrete_gfx12 = summary ~integrated:false ~gcn_arch_name:"gfx1200" ~warp_size:32
let rdna3_wave64 = summary ~integrated:false ~gcn_arch_name:"gfx1102" ~warp_size:64
let cdna_wave64 = summary ~integrated:false ~gcn_arch_name:"gfx90a" ~warp_size:64

let expected_unified_rdna3 =
  {
    HL.cache_capacity = None;
    cache_rate = Some 1.7e12;
    scalar_rate = Some 2.8e12;
    dram_rate = Some 2.35e11;
    saturation_threads = Some 384;
    sector_rate = Some 1.0e11;
    workgroup_capacity = Some 131072;
    copy_rate = None;
    idle_rate = None;
    shared_rate = Some 7.9e13;
    lane_width = None;
    sync_rate = None;
  }

let expected_discrete_rdna3 =
  {
    HL.cache_capacity = Some (2 * 1024 * 1024 * 1024);
    cache_rate = Some 1.3e12;
    scalar_rate = Some 1.9e12;
    dram_rate = Some 2.6e11;
    saturation_threads = Some 512;
    sector_rate = Some 1.0e11;
    workgroup_capacity = Some 131072;
    copy_rate = Some 5.0e11;
    idle_rate = Some 3.0e11;
    shared_rate = Some 6.3e11;
    lane_width = Some 32;
    sync_rate = Some 2.0e10;
  }

let expected_mixed_rdna3 =
  {
    expected_discrete_rdna3 with
    sector_rate = None;
    copy_rate = None;
    idle_rate = None;
    shared_rate = None;
    lane_width = None;
    sync_rate = None;
  }

let expected_non_rdna_discrete = { expected_mixed_rdna3 with workgroup_capacity = None }

let () =
  let unified = HL.ranking_rates ~wave:32 [| unified_rdna3 |] in
  p
    "unified RDNA3 wave32 (minix-like) selects unified base rates, transaction_rate, LDS capacity, \
     and shared_load_rate without a lane width or staging rates"
    (HL.equal_ranking_rates unified expected_unified_rdna3);

  let integrated_wave64 = { unified_rdna3 with warp_size = 64 } in
  p "unified wave64 leaves the wave32 register-reuse rate unset"
    (Option.is_none (HL.ranking_rates ~wave:64 [| integrated_wave64 |]).shared_rate);

  let discrete = HL.ranking_rates ~wave:32 [| discrete_rdna3 |] in
  p
    "discrete RDNA3 wave32 (tuf-like) selects discrete base rates, transaction_rate, LDS capacity, \
     staged_copy_rate, staged_idle_rate, shared_load_rate, and fill_lane_width"
    (HL.equal_ranking_rates discrete expected_discrete_rdna3);

  let mixed_orders = [ [| unified_rdna3; discrete_rdna3 |]; [| discrete_rdna3; unified_rdna3 |] ] in
  p_all ~min:2
    "mixed integrated+discrete RDNA3 wave32 leaves shared_load_rate and fill_lane_width unset \
     alongside transaction_rate, staged_copy_rate, and staged_idle_rate"
    mixed_orders ~f:(fun devices ->
      let r = HL.ranking_rates ~wave:32 devices in
      Option.is_none r.shared_rate && Option.is_none r.lane_width && Option.is_none r.sector_rate
      && Option.is_none r.copy_rate && Option.is_none r.idle_rate);

  p_all ~min:2
    "mixed integrated+discrete RDNA3 wave32 matches the expected mixed rate table in both device \
     orders"
    mixed_orders ~f:(fun devices ->
      HL.equal_ranking_rates (HL.ranking_rates ~wave:32 devices) expected_mixed_rdna3);

  let discrete_g12 = HL.ranking_rates ~wave:32 [| discrete_gfx12 |] in
  p "discrete gfx12 wave32 receives the discrete RDNA wave32 ranking rates"
    (HL.equal_ranking_rates discrete_g12 expected_discrete_rdna3);

  let non_rdna_cases =
    [ [| cdna_wave64 |]; [| discrete_rdna3; cdna_wave64 |]; [| rdna3_wave64 |]; [||] ]
  in
  p_all ~min:4
    "CDNA wave64, mixed RDNA+CDNA, RDNA wave64, and empty device sets leave every RDNA wave32 rate \
     unset"
    non_rdna_cases ~f:(fun devices ->
      HL.equal_ranking_rates (HL.ranking_rates ~wave:32 devices) expected_non_rdna_discrete)

let device_summary_of_fields fields =
  let find key = List.Assoc.find fields key ~equal:String.equal in
  match (find "integrated", find "gcn_arch_name", find "warp_size") with
  | Some integrated_s, Some gcn_arch_s, Some warp_s -> (
      try
        Some
          (summary ~integrated:(Bool.t_of_sexp integrated_s)
             ~gcn_arch_name:(String.t_of_sexp gcn_arch_s) ~warp_size:(Int.t_of_sexp warp_s))
      with _ -> None)
  | _ -> None

let ranking_rates_of_limits (l : Ir.Backend_intf.hardware_limits) =
  let u = Limits_fixtures.untimed l in
  {
    HL.cache_capacity = u.cache_capacity_bytes;
    cache_rate = u.cache_bandwidth;
    scalar_rate = u.issue_rate;
    dram_rate = u.dram_bandwidth;
    saturation_threads = u.fill_threads;
    sector_rate = u.transaction_rate;
    workgroup_capacity = u.workgroup_bytes_per_multiprocessor;
    copy_rate = u.staged_copy_rate;
    idle_rate = u.staged_idle_rate;
    shared_rate = u.shared_load_rate;
    lane_width = u.fill_lane_width;
    sync_rate = u.barrier_rate;
  }

let () =
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let on_hip = String.equal backend "hip" in
  let hip_leg = Verdict.leg ~when_:on_hip ~on:backend () in
  let live_devices () =
    match Ir.Backend_intf.parse_static_properties (Context.static_properties ctx) with
    | Some { devices; _ } ->
        Option.map (Option.all (List.map devices ~f:device_summary_of_fields)) ~f:Array.of_list
    | None -> None
  in
  in_leg ~leg:hip_leg
    "on HIP, static_properties enumerates devices and hardware_limits agrees with \
     Hip_limits.ranking_rates" (fun label ->
      let devices = live_devices () in
      let limits = Context.hardware_limits ctx in
      let observed = ranking_rates_of_limits limits in
      let ok =
        match devices with
        | Some devs when not (Array.is_empty devs) ->
            let expected = HL.ranking_rates ~wave:32 devs in
            Stdio.eprintf
              "hip_ranking_rates: devices (residency sizes not queried, shown as 0)=%s observed=%s \
               expected=%s (not part of the golden)\n\
               %!"
              (Sexp.to_string_mach (Array.sexp_of_t HL.sexp_of_device_summary devs))
              (Sexp.to_string_mach (HL.sexp_of_ranking_rates observed))
              (Sexp.to_string_mach (HL.sexp_of_ranking_rates expected));
            HL.equal_ranking_rates observed expected
        | _ -> false
      in
      p label ok)
