open Base
module Lazy = Utils.Lazy
open Ir

(* gh-ocannl-530 (docs/design/gh-ocannl-530-pool-uniformity.md): on hybrid CPUs, one pool mixing two
   core speeds costs the tuned schedules 20-31% -- chunked Grid loops end at a barrier, so the step
   is set by the slowest worker -- while restricting the pool to a uniform core class recovers
   25-34% of tuned time at no measured cost to the default (untuned) baselines. So [cc] restricts
   its worker pool to the highest-performance core class by default, on hybrid, native
   (non-virtualized) topologies; everything else -- libdispatch pools, fabricated guest topologies
   (WSL2), externally pinned processes, uniform machines -- is a conservative no-op. *)
let pool_core_class_of_string = function
  | "auto" -> Some `Auto
  | "all" -> Some `All
  | "performance" -> Some `Performance
  | "efficiency" -> Some `Efficiency
  | _ -> None

let pool_decision ?(probes = Cc_toolchain.no_probes) () =
  let open Utils.Cpu_topology in
  let setting_str =
    String.lowercase (Utils.get_global_arg ~default:"auto" ~arg_name:"cc_pool_core_class")
  in
  let setting =
    match pool_core_class_of_string setting_str with
    | Some s -> s
    | None ->
        invalid_arg
          ("cc_pool_core_class: expected auto | all | performance | efficiency, got " ^ setting_str)
  in
  let openmp =
    match Cc_toolchain.parallel_grid_syntax_setting ~probes () with
    | `Openmp -> true
    | `Dispatch | `None -> false
  in
  let effective, affinity_mask, classes, hypervisor =
    match probes.pool_topology with
    | Some topo ->
        (topo.effective, topo.affinity_mask, (fun () -> topo.classes), fun () -> topo.hypervisor)
    | None -> (effective_cpu_count (), current_affinity_mask (), core_classes, hypervisor_present)
  in
  (* The class and hypervisor probes only matter where a restriction is possible at all; skip their
     syscalls when the outcome is structurally "keep". *)
  if (not openmp) || Poly.equal setting `All then unrestricted_decision ~effective ~affinity_mask
  else
    decide_pool_restriction ~openmp ~setting ~classes:(classes ()) ~hypervisor:(hypervisor ())
      ~effective ~affinity_mask

let pool_restriction =
  lazy
    (let open Utils.Cpu_topology in
     let decision = pool_decision () in
     match decision.pool_restrict with
     | None -> decision
     | Some cls -> (
         match restrict_process_to_mask cls.mask with
         | Ok () -> decision
         | Error msg ->
             (* Degrade to the unrestricted pool; failing to pin must not fail the run. *)
             Stdlib.Printf.eprintf "OCANNL cc backend: cc_pool_core_class not applied: %s\n%!" msg;
             unrestricted_decision ~effective:(effective_cpu_count ())
               ~affinity_mask:(current_affinity_mask ())))

let effective_pool_width () = (Lazy.force pool_restriction).Utils.Cpu_topology.pool_width
let pool_tag () = (Lazy.force pool_restriction).Utils.Cpu_topology.pool_tag

let parallel_grid_chunks_setting ?(probes = Cc_toolchain.no_probes) () =
  match C_syntax.explicit_parallel_chunks () with
  | Some n -> n
  (* Auto: a small multiple of the worker-pool width -- enough chunks that uneven per-chunk cost
     load-balances, few enough that per-chunk overhead stays negligible. The width is the
     pool-policy result (gh-ocannl-530), which is affinity-respecting -- unlike
     [Domain.recommended_domain_count], which on Windows reports the full machine under any pinning,
     silently mis-sizing the grid decomposition of a pinned run. *)
  | None ->
      let width =
        match probes.pool_topology with
        | None -> effective_pool_width ()
        | Some _ -> (pool_decision ~probes ()).pool_width
      in
      4 * width

let pool_parallel_grid () =
  (not (Poly.equal (Cc_toolchain.parallel_grid_syntax_setting ()) `None))
  && parallel_grid_chunks_setting () > 1
  && not (Utils.debug_log_from_routines ())
