open Base
module Lazy = Utils.Lazy

type demand = Sized of (int * string) Lazy.t | Described of string Lazy.t
type counts = { retries : int; refusals : int }

let pauses = [ 0.5; 1.; 2.; 4.; 8. ]

module Make
    (B : Cuda_like_driver.Backend)
    (Slab : sig
      val resolve_pool : B.device -> Backend_intf.buffer_loc -> B.Driver.Deviceptr.t
    end)
    (Vendor : sig
      val issue : string
      val sleep : float -> unit
    end) =
struct
  open Backend_intf
  module Driver = B.Driver

  let retries = Atomic.make 0
  let refusals = Atomic.make 0
  let counts () = { retries = Atomic.get retries; refusals = Atomic.get refusals }

  let is_out_of_memory = function
    | Resource_fault_injection.Simulated_launch_oom _ -> true
    | exn -> (
        match Driver.error_of_exn exn with
        | Some { out_of_memory; _ } -> out_of_memory
        | None -> false)

  let with_memory_backoff ?(verb = "launching") ~name ~demand call =
    let artifact = Resource_fault_injection.Routine { name } in
    let free_and_total () =
      try
        Resource_fault_injection.hit ~artifact Gpu_launch_backoff_before_mem_query;
        Driver.Device.get_free_and_total_mem ()
      with exn when Option.is_some (Driver.error_of_exn exn) -> (-1, -1)
    in
    let rec attempt pauses =
      try
        Resource_fault_injection.hit ~artifact Gpu_launch_before_submit;
        call ()
      with exn when is_out_of_memory exn -> (
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        let detail, free, total, hopeless =
          match demand with
          | Sized demand ->
              let bytes, detail = Lazy.force demand in
              let free, total = free_and_total () in
              (detail, free, total, total >= 0 && bytes > total)
          | Described detail ->
              let free, total = free_and_total () in
              (Lazy.force detail, free, total, false)
        in
        let report outcome =
          Stdio.eprintf
            "%s: %s %s was refused device memory (%s): %s, with %d of %d B free; %s (%s)\n%!" B.name
            verb name Driver.out_of_memory_status detail free total outcome Vendor.issue
        in
        let give_up why =
          report why;
          Atomic.incr refusals;
          Stdlib.Printexc.raise_with_backtrace exn backtrace
        in
        match pauses with
        | _ when hopeless -> give_up "more than the device holds, so not retried"
        | [] -> give_up "giving up after the back-off"
        | pause :: pauses ->
            report (Printf.sprintf "retrying in %gs" pause);
            Atomic.incr retries;
            Vendor.sleep pause;
            attempt pauses)
    in
    attempt pauses

  type buffers = { locations : ctx_buffers; bases : Driver.Deviceptr.t Map.M(Tnode).t }

  let resolve_buffers device locations =
    { locations; bases = Map.map locations ~f:(Slab.resolve_pool device) }

  let args (device : B.device) ~log_id { locations; bases } lowered_bindings kparams :
      Driver.Stream.kernel_param list =
    let at base (loc : buffer_loc) =
      Driver.Stream.Tensor_at (Driver.Deviceptr.offset base ~bytes:loc.offset)
    in
    (* TODO: should we prohibit or warn about local-only tensors that are in the context's
       buffers? *)
    List.map kparams ~f:(function
      | _name, Kparam_ptr tn ->
          let loc = Option.value_exn ~here:[%here] @@ Map.find locations tn in
          at (Map.find_exn bases tn) loc
      | _name, Log_file_name -> Driver.Stream.Int log_id
      | _name, Merge_buffer ->
          let loc = Option.value_exn ~here:[%here] !(device.merge_buffer) in
          at (Slab.resolve_pool device loc) loc
      | _name, Static_idx s ->
          let i = Indexing.find_exn lowered_bindings s in
          (* Shared bind-time validation: negativity, range -- inclusive [0, range] for symbolic
             extents (gh-490), strict [0, range) for indices -- and index width. *)
          Indexing.validate_bound_value ~width64:Utils.settings.large_models s !i;
          Driver.Stream.Int !i
      | _name, Kparam_serial_scratch _ ->
          invalid_arg (B.error_prefix ^ ".link: CUDA scratch parameter")
      | _name, (Kparam_pool_slab _ | Kparam_pool_slots _) ->
          unexpected_pooled_kparam ~backend:B.error_prefix)

  (* Launch dimensions derived from hardware-annotated loops (axis-types proposal §4); all-Serial
     kernels launch 1x1x1. Static [__shared__] declarations do not use the dynamic pool, so
     [shared_mem_bytes] stays 0. *)
  let submit (device : B.device) func ~(launch : Low_level.launch_dims) args =
    Driver.Stream.launch_kernel func ~grid_dim_x:launch.grid.(0) ~grid_dim_y:launch.grid.(1)
      ~grid_dim_z:launch.grid.(2) ~block_dim_x:launch.block.(0) ~block_dim_y:launch.block.(1)
      ~block_dim_z:launch.block.(2) ~shared_mem_bytes:0 device.runner args

  let with_routine_log ~log_id ~stream_name launch =
    if Utils.debug_log_from_routines () then
      (* The routine's log lines are device-side [printf]: under [debug_log_to_stream_files] the
         window keeps them off stdout even when no caller opened one, draining the device before it
         closes (the debug-only synchronization [await] uses, gh-ocannl-1636). *)
      Utils.routine_log_window ~drain:Driver.Context.synchronize (fun () ->
          Utils.add_log_processor
            ~prefix:(Int.to_string log_id ^ ": ")
            (fun log_contents -> Utils.log_debug_routine_logs ~log_contents ~stream_name);
          launch ())
    else launch ()
end
