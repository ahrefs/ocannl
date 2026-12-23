open Base
open Ir
module Tn = Tnode
module Lazy = Utils.Lazy
module Cu = Cuda
open Backend_intf

let with_select_rendering ~blend f =
  Backend_intf.with_select_rendering ~facts:Backend_intf.cuda_facts ~blend f

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_CUDA_BACKEND=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_CUDA_BACKEND"]

let () =
  Cu.cuda_call_hook :=
    Some
      (fun ~message:_message ~status:_status ->
        [%debug_sexp
          [%log5_block
            _message;
            if not @@ Cu.is_success _status then [%log (_status : Cu.result)]]])

module Backend_buffer = struct
  type buffer_ptr = Cu.Deviceptr.t

  let sexp_of_buffer_ptr ptr = Sexp.Atom (Cu.Deviceptr.string_of ptr)
end

module Device_config = struct
  include Backend_buffer

  type dev = {
    dev : Cu.Device.t;
    primary_context : Cu.Context.t;
    resident_threads : int;
        (** Multiprocessors x threads per multiprocessor: every thread the device can keep resident,
            which the driver backs a kernel's local memory for (gh-ocannl-1773). *)
    total_memory : int;
    max_shared_memory_per_block : int;
        (** The device's per-block shared-memory limit, the backstop a linked kernel's static
            allocation is checked against ({!check_linked_kernel}). *)
    stack_size_baseline : int;
        (** The primary context's [STACK_SIZE] limit when this device was set up, before any of our
            launches grew it: what {!bound_local_memory} restores (gh-ocannl-1872). *)
    host_register_eligible : bool;
        (** Whether discrete host-array page-locking ([cuMemHostRegister_v2]) is worthwhile and
            supported on this device (gh-ocannl-1854). *)
  }
  [@@deriving sexp_of]

  type runner = Cu.Stream.t [@@deriving sexp_of]
  type event = { device_id : int; raw : Cu.Delimited_event.t } [@@deriving sexp_of]

  let name = "cuda"
end

module Device_stream = Backend_impl.Device_types_ll (Device_config)
open Device_config

let set_ctx ctx = Cu.Context.set_current ctx

(* The CUDA slab allocator: a private [(device_id, pool_id) -> CUdeviceptr] table backing the shared
   {!Backend_intf.Slab_alloc}. *)
module Slab = struct
  open Backend_intf

  type device = Device_stream.device
  type buffer_ptr = Cu.Deviceptr.t

  (* Requested sizes are tracked alongside the pointers so [get_used_memory] can report the bytes
     OCANNL allocated on the device (gh-ocannl-289): the driver's [get_free_and_total_mem] moves in
     allocation granules (~2 MiB), which hides sub-granule effects such as the liveness planner's
     arena savings (gh-ocannl-489) and counts other processes' memory. *)
  let pools : (int * int, buffer_ptr * int) Hashtbl.Poly.t = Hashtbl.Poly.create ()

  (* gh-ocannl-2728: the table is shared by every device of the backend, and independent contexts on
     separate domains reach it at once (allocation, constant reclamation, address resolution,
     [get_used_memory]). A Base hashtable is not domain-safe -- a lookup racing an insert or a
     resize can miss an existing key, and concurrent inserts into one bucket can lose one -- so, as
     in [Backend_impl.Make_slab], every access goes through [pools_mutex]. No driver call runs while
     it is held: the driver's call hook is public, and a hook that reads the table (or waits on a
     domain that does) would re-enter the non-reentrant mutex or deadlock. *)
  let pools_mutex = Stdlib.Mutex.create ()
  let with_pools f = Stdlib.Mutex.protect pools_mutex f
  let on_invalidate_merge_slab : (device -> unit) ref = ref (fun _ -> ())

  (* The removed entry owns the pointer exclusively across the driver call. A refusal clears the
     binding's flag, whereas a hook raising after success leaves it set. Restore only the table
     entry: for a replaced merge slab the location, capacity, writer and graphs remain invalid, so
     the next copy retries replacement before use. *)
  let free_removed ((device_id, pool_id) as key) ((ptr, _) as entry) =
    try
      let artifact = Resource_fault_injection.Pool { device_id; pool_id; constant = None } in
      Resource_fault_injection.hit ~artifact Gpu_slab_before_free;
      Cu.Deviceptr.mem_free ptr;
      Resource_fault_injection.hit ~artifact Gpu_slab_freed
    with exn ->
      let bt = Stdlib.Printexc.get_raw_backtrace () in
      if not (Cu.Deviceptr.is_freed ptr) then
        (* A concurrent install wins. Never replace its live mapping with the old pointer, whose
           binding finalizer can then retry the free. *)
        with_pools (fun () -> ignore (Hashtbl.add pools ~key ~data:entry : [ `Ok | `Duplicate ]));
      Stdlib.Printexc.raise_with_backtrace exn bt

  let alloc_pool (device : device) ~pool_id ~size_in_bytes =
    set_ctx device.dev.primary_context;
    let key = (device.device_id, pool_id) in
    let size_in_bytes = max 1 size_in_bytes in
    (* Free-first replacement avoids requiring both merge slabs to fit. Invalidate the complete
       ownership transaction (including any cached graphs referencing the old merge slab) before the
       fallible free/allocation sequence. *)
    let is_merge_slab = Int.equal pool_id merge_buffer_pool_id in
    (* The graph-cache callback synchronizes the stream and destroys graphs, so it runs before
       [pools_mutex] is taken; the claim's removal is then one transaction under it, and the old
       slab is freed only after that made it unreachable, outside the mutex as in [Make_slab]. *)
    if is_merge_slab && with_pools (fun () -> Hashtbl.mem pools key) then
      !on_invalidate_merge_slab device;
    let old =
      with_pools (fun () ->
          let old = Hashtbl.find pools key in
          Option.iter old ~f:(fun _ ->
              if is_merge_slab then
                invalidate_merge_slab device ~remove_slab_claim:(fun () -> Hashtbl.remove pools key)
              else Hashtbl.remove pools key);
          old)
    in
    Option.iter old ~f:(free_removed key);
    if is_merge_slab then
      Resource_fault_injection.hit
        ~artifact:(Merge_slab { device_id = device.device_id; size_in_bytes })
        Merge_slab_before_allocate;
    let ptr =
      try Cu.Deviceptr.mem_alloc ~size_in_bytes
      with
      | Cu.Cuda_error { status; message }
      when match Cu.sexp_of_result status with
           | Sexp.Atom "CUDA_ERROR_OUT_OF_MEMORY" -> true
           | _ -> false
      ->
        (* gh-ocannl-1326: typed here, where the refused size is known, so that every allocation
           site reports one backend-independent shape ([Schedule_outcome.protect] classifies it). *)
        let free =
          try Some (fst (Cu.Device.get_free_and_total_mem ())) with Cu.Cuda_error _ -> None
        in
        raise
          (Schedule_outcome.Device_memory_exhausted
             {
               backend = name;
               requested = size_in_bytes;
               free;
               detail = "CUDA_ERROR_OUT_OF_MEMORY raised by " ^ message;
             })
    in
    with_pools (fun () ->
        if is_merge_slab then
          commit_merge_slab device ~size_in_bytes ~install_slab_claim:(fun () ->
              Hashtbl.set pools ~key ~data:(ptr, size_in_bytes))
        else Hashtbl.set pools ~key ~data:(ptr, size_in_bytes))

  let free_pool =
    Some
      (fun (device : device) ~pool_id ->
        let key = (device.device_id, pool_id) in
        (* Remove before freeing so nobody resolves or frees an in-flight slab. On refusal
           [finalize] retains the id and retries the restored entry. [free_pools_continuing] has no
           retry owner: a refused slab stays counted in [used_memory]. *)
        Option.iter (with_pools (fun () -> Hashtbl.find_and_remove pools key)) ~f:(free_removed key))

  let has_pool (device : device) ~pool_id =
    with_pools (fun () -> Hashtbl.mem pools (device.device_id, pool_id))

  let resolve_pool (device : device) { pool_id; offset = _ } : buffer_ptr =
    (* Return the slab base. The byte offset is NOT folded into the handle here; callers apply it
       via the cudajit ?offset / ?dst_offset / ?src_offset params or via Cu.Deviceptr.offset. *)
    with_pools (fun () -> fst (Hashtbl.find_exn pools (device.device_id, pool_id)))

  let used_memory (device : device) =
    with_pools (fun () ->
        Hashtbl.fold pools ~init:0 ~f:(fun ~key:(dev_id, _) ~data:(_, size) acc ->
            if dev_id = device.device_id then acc + size else acc))

  let zero_ranges (device : device) ranges =
    List.iter ranges ~f:(fun (loc, size_in_bytes) ->
        let base = resolve_pool device loc in
        if size_in_bytes > 0 then
          Cu.Stream.memset_d8 ~offset:loc.offset base Unsigned.UChar.zero ~length:size_in_bytes
            device.runner)
end

(* The [-I] nvrtc needs to find <cuda_fp8.h> and friends, discovered from the environment: CUDA_PATH
   where it is set, the no-spaces junction ocaml-cudajit creates on Windows (whose SDK path
   otherwise contains spaces), and /usr/local/cuda as the Linux fallback. Separated out of the
   compile path for the same reason [Cuda_mma.gpu_arch_options] is: it is a policy other nvrtc
   callers need to agree with, and tools/fp8_soak.ml is one -- a soak that looked only in
   /usr/local/cuda would report the CUDA arm ready and then fail to compile its kernel on every
   Windows installation and every Linux one outside that prefix (Codex P2 on PR #463). *)
let cuda_include_options () =
  (* On Windows, check for the no-spaces junction created by ocaml-cudajit *)
  let cuda_path =
    if String.(Stdlib.Sys.os_type = "Win32" || Stdlib.Sys.os_type = "Cygwin") then
      let junction_path =
        match Sys.getenv "LOCALAPPDATA" with
        | Some local_appdata -> local_appdata ^ "/cuda_path_link"
        | None -> ( match Sys.getenv "CUDA_PATH" with Some p -> p | None -> "")
      in
      if Stdlib.Sys.file_exists (junction_path ^ "/include") then Some junction_path
      else Sys.getenv "CUDA_PATH"
    else Sys.getenv "CUDA_PATH"
  in
  match cuda_path with
  | Some cuda_path ->
      (* Normalize path separators for Windows *)
      let include_path =
        if String.(Stdlib.Sys.os_type = "Win32" || Stdlib.Sys.os_type = "Cygwin") then
          String.map ~f:(fun c -> if Char.(c = '\\') then '/' else c) (cuda_path ^ "/include")
        else cuda_path ^ "/include"
      in
      [ "-I" ^ include_path ]
  | None ->
      if
        (* Fallback to common location if CUDA_PATH is not set *)
        Stdlib.Sys.file_exists "/usr/local/cuda/include"
      then [ "-I/usr/local/cuda/include" ]
      else []

(* cuDriverGetVersion reports the driver's CUDA API level. Driver builds that implement the same API
   can still produce different timings. *)
let driver_build () = Utils.capability_file "/proc/driver/nvidia/version"

let timing_toolchain () =
  let api =
    try Some ("driver_api", [%sexp_of: int] (Cu.driver_get_version ()))
    with Cu.Cuda_error _ -> None
  in
  let nvrtc =
    try Some ("nvrtc", [%sexp_of: int * int] (Nvrtc.version ())) with Nvrtc.Nvrtc_error _ -> None
  in
  let build = Option.map (driver_build ()) ~f:(fun s -> ("driver_build", Sexp.Atom s)) in
  match List.filter_opt [ api; nvrtc; build ] with
  | [] -> None
  | fields -> Some (Sexp.message "cuda_toolchain" fields)

module Impl : sig
  include Ir.Backend_impl.Lowered_backend

  val routine_name_probe : unit -> Ir.C_syntax.routine_name_probe
end = struct
  include Backend_impl.Device (Device_stream) (Slab)

  (* The concrete [buffer_ptr]/[buffer] + sexps for the impl-facing interface (no longer carried by
     the shared [Device_config_common]). *)
  include Backend_buffer

  let ctx_of (context : context) = context.device.dev.primary_context
  let event_device_id event = Some event.device_id
  let is_done event = Cu.Delimited_event.query event.raw
  let will_wait_for context event = Cu.Delimited_event.wait context.device.runner event.raw
  let sync event = Cu.Delimited_event.synchronize event.raw
  let events_recorded = Atomic.make 0

  let all_work (device : device) =
    Atomic.incr events_recorded;
    { device_id = device.device_id; raw = Cu.Delimited_event.record device.runner }

  (* Driver initialization and device discovery are lazy: the singleton [Impl] module initializes at
     program startup (Backends instantiates it eagerly for nameable types), and cudajit is a depopt
     -- the library being installed does not imply a usable driver/GPU. Forcing here, at first
     device use, keeps CPU-only runs from touching the driver and lets [Context.auto] catch
     unusable-CUDA failures per call, as the retired per-call [fresh_backend] did. Guarded by
     [init_lock] rather than [lazy] so concurrent cold opens from two domains serialize cleanly
     instead of raising [Lazy.Undefined]. *)
  let initialized = Atomic.make false
  let init_lock = Stdlib.Mutex.create ()

  let ensure_initialized () =
    if not (Atomic.get initialized) then
      Stdlib.Mutex.protect init_lock (fun () ->
          if not (Atomic.get initialized) then (
            Cu.init ();
            Atomic.set initialized true))

  let num_devices () =
    ensure_initialized ();
    Cu.Device.get_count ()

  (* Per-ordinal initialization state and the opened-device cache (gh-ocannl-2693). Lock order:
     [Utils.with_device_init_deadline] -> [ordinal_init.lock] -> [devices_lock]. [devices_lock]
     protects only table lookups/inserts and is never held across driver calls. [fifo_initialized]
     is set under [ordinal_init.lock] before [Cu.Stream.create], so a retry after stream creation
     fails still skips [set_limit PRINTF_FIFO_SIZE] (CUDA refuses the limit once a printf kernel has
     launched), while concurrent opens of one ordinal serialize on [ordinal_init.lock] and then
     return the cached device without setting the limit twice or creating a second stream. *)
  type ordinal_init = { lock : Stdlib.Mutex.t; mutable fifo_initialized : bool }

  let devices_lock = Stdlib.Mutex.create ()
  let devices : (int, device) Hashtbl.t = Hashtbl.create (module Int)
  let published_devices : device list Atomic.t = Atomic.make []
  let ordinal_inits : (int, ordinal_init) Hashtbl.t = Hashtbl.create (module Int)

  let ordinal_init_state ordinal =
    Stdlib.Mutex.protect devices_lock (fun () ->
        Hashtbl.find_or_add ordinal_inits ordinal ~default:(fun () ->
            { lock = Stdlib.Mutex.create (); fifo_initialized = false }))

  (* Lock-free snapshot of fully published devices so [at_exit] and debug queries never block on or
     re-enter [devices_lock]. *)
  let open_devices () = Atomic.get published_devices

  (* Minimum compute capability across devices as [major * 10 + minor] (e.g. 89 for sm_89, 120 for
     sm_120), memoized behind [lazy] (driver init and device enumeration must not run at
     backend-module initialization). Tensor cores (wmma) need sm_70+, bf16 wmma sm_80+, fp8 mma.sync
     sm_89+ (docs/design/tensorize-mma.md T3). *)
  let min_compute_capability =
    let cc =
      lazy
        ((* Device discovery a compile can force first: under the device-init deadline
            (gh-ocannl-1281, [Backends.With_device_init_deadline]). *)
         Utils.with_device_init_deadline ~backend_name:name (fun () ->
             let n = num_devices () in
             if n = 0 then 0
             else
               Array.init n ~f:(fun ordinal ->
                   let a : Cu.Device.attributes =
                     Cu.Device.get_attributes (Cu.Device.get ~ordinal)
                   in
                   (a.compute_capability_major * 10) + a.compute_capability_minor)
               |> Array.min_elt ~compare:Int.compare
               |> Option.value ~default:0))
    in
    fun () -> Lazy.force cc

  (* Bytes OCANNL has allocated on this device via [Slab], exact rather than the driver's
     granule-quantized [total - free] (gh-ocannl-289). Device-wide across contexts, matching the
     [Context.get_used_memory] contract. *)
  let get_used_memory (device : device) = Slab.used_memory device

  let get_free_and_total_memory (device : device) =
    set_ctx device.dev.primary_context;
    Some (Cu.Device.get_free_and_total_mem ())

  (* The merge buffer is the device's reserved single-tenant pool (id [merge_buffer_pool_id]); grow
     it in place when a larger node arrives ([Slab.alloc_pool] overwrites the reserved entry). *)
  let opt_alloc_merge_buffer ~size_in_bytes (device : device) : unit =
    if device.merge_buffer_capacity < size_in_bytes || Option.is_none !(device.merge_buffer) then
      Slab.alloc_pool device ~pool_id:merge_buffer_pool_id ~size_in_bytes

  let%track4_sexp finalize_device (device : device) =
    Cu.Context.set_current device.dev.primary_context;
    Cu.Context.synchronize ();
    (* Note: this is not necessary as releasing the primary context by GC will reset the context.
       gh-ocannl-344: constants are bump-packed, so several cache entries share one constant pool
       slab; free each distinct [pool_id] exactly once (freeing per-entry would double-free / free a
       sub-region pointer). [Slab.free_pool] frees the slab and drops its table entry. *)
    Hashtbl.data device.constant_buffer_cache
    |> List.map ~f:(fun (loc : Backend_intf.buffer_loc) -> loc.pool_id)
    |> List.dedup_and_sort ~compare:Int.compare
    |> List.iter ~f:(fun pool_id ->
        Option.iter Slab.free_pool ~f:(fun free -> free device ~pool_id))

  let with_conditional_includes cu_src =
    C_syntax.prepend_conditional_includes
      ~conditional_includes:Cuda_like_config.Cuda.conditional_includes cu_src

  (* The options nvrtc compiles [cu_src] -- the source with its conditional includes applied --
     with: the target arch its markers floor (over the device set), the include paths, the numerics
     flags, the debug flag. A function of the source, the device set and the PTX target
     ([Cuda_mma.with_ptx_target], gh-ocannl-1674) alone, so the kernel code cache keys on it
     (gh-ocannl-1529). *)
  let nvrtc_options cu_src =
    let arch_opts =
      Cuda_mma.gpu_arch_options ~target:(Cuda_mma.current_ptx_target ())
        ~device_cc:(min_compute_capability ()) cu_src
    in
    (* gh-ocannl-784: assembled by [Compiler_options.nvrtc], the pure module the HIP backend already
       shares, so the exact vector -- semantic state for fast-math numerics -- is pinned by a
       GPU-free test (arrayjit/test/test_cuda_compile_options.ml) instead of only by whichever box
       happens to have a device. Its header carries the measured reassociation boundary. *)
    Compiler_options.nvrtc ~cuda_include_options:(cuda_include_options ()) ~arch_options:arch_opts
      ~fast_math:(Cuda_like_config.cuda_fast_math ())
      ~with_device_debug:(Utils.with_runtime_debug ())
      ~with_line_info:Utils.settings.output_debug_files_in_build_directory ()

  let write_source_artifact ?suffix ~name cu_src =
    if Utils.settings.output_debug_files_in_build_directory then (
      let build_file =
        Utils.open_build_file ?suffix ~extension:Backend_intf.cuda_facts.source_extension name
      in
      Stdio.Out_channel.output_string build_file.oc cu_src;
      build_file.finalize ())

  (* The nvrtc call alone: no logging and no artifact, so a concurrent compile (gh-ocannl-1603) can
     run it on a domain of its own; [with_debug] is read by the caller, on the calling domain.
     [with_debug] only asks NVRTC to keep the compilation log on a SUCCESSFUL compile (a failing one
     carries its log in the exception either way), and the only reader of that log is the [.cu_log]
     build file [write_ptx_artifacts] writes -- so it wants exactly the flag that writes it, and
     that file's [Option.value_exn] is what makes the implication load-bearing. The [|| log_level >
     0] disjunct it used to carry made the log's retention hostage to a verbosity knob that nothing
     here consults (gh-ocannl-595). Kernel debug codegen is separate: it comes from
     [Utils.with_runtime_debug ()] via [--device-debug] in [nvrtc_options]. *)
  let nvrtc_compile ?suffix ~name ~options ~with_debug cu_src =
    let program_name =
      Utils.routine_artifact_name ?suffix ~extension:Backend_intf.cuda_facts.source_extension name
    in
    C_syntax.with_compiler_options ~compiler:"nvrtc" ~options
      ~enrich:(fun exn ~suffix ->
        match exn with
        | Nvrtc.Nvrtc_error { status; message } ->
            Some (Nvrtc.Nvrtc_error { status; message = message ^ suffix })
        | _ -> None)
      (fun () -> Nvrtc.compile_to_ptx ~cu_src ~name:program_name ~options ~with_debug)

  (* A compiled program's [.ptx] and [.cu_log] artifacts; [log_header] opens the [.cu_log]: the
     kernel cache's account of which kernels this program compiled. *)
  let write_ptx_artifacts ?suffix ~name ~log_header ptx =
    if Utils.settings.output_debug_files_in_build_directory then (
      let oc =
        Out_channel.open_text @@ Utils.routine_artifact_path ?suffix ~extension:".ptx" name
      in
      Stdio.Out_channel.output_string oc @@ Nvrtc.string_from_ptx ptx;
      Stdio.Out_channel.flush oc;
      Stdio.Out_channel.close oc;
      let oc =
        Out_channel.open_text @@ Utils.routine_artifact_path ?suffix ~extension:".cu_log" name
      in
      Stdio.Out_channel.output_string oc log_header;
      Stdio.Out_channel.output_string oc
      @@ Option.value_exn ~here:[%here] (Nvrtc.compilation_log ptx);
      Stdio.Out_channel.flush oc;
      Stdio.Out_channel.close oc)

  (* One nvrtc program, [cu_src] with its conditional includes applied. *)
  let%diagn2_sexp compile_program ?suffix ~name ?(log_header = "") ~options cu_src =
    [%log "compiling to PTX"];
    [%log "nvrtc options", (options : string list)];
    let ptx =
      nvrtc_compile ?suffix ~name ~options
        ~with_debug:Utils.settings.output_debug_files_in_build_directory cu_src
    in
    write_ptx_artifacts ?suffix ~name ~log_header ptx;
    ptx

  let run_options () =
    if Utils.with_runtime_debug () then
      Cu.Module.[ GENERATE_DEBUG_INFO true; GENERATE_LINE_INFO true ]
    else []

  (* gh-ocannl-550: [Cu.Module] exposes no explicit unload — a module is unloaded by cudajit's own
     GC finalizer — so loads counted against unloads is the only way to see whether a schedule
     search's per-candidate modules are being reclaimed at all. The added finalizer only counts; the
     unload stays cudajit's, and the two finalizers on one module are independent. *)
  let load_module ptx =
    let m = Cu.Module.load_data_ex ptx (run_options ()) in
    Alloc_census.count_module_loaded ();
    Stdlib.Gc.finalise (fun _ -> Alloc_census.count_module_unloaded ()) m;
    m

  let%track3_sexp get_device ~(ordinal : int) : device =
    let n = num_devices () in
    (* No devices at all is "this backend is not available here" ([Context.auto] moves on); asking
       for an ordinal past an existing device is an ordinary caller error. A driver that fails to
       initialize propagates out of [num_devices] unchanged — see
       {!Backend_intf.Backend_unavailable}. *)
    if n = 0 then
      raise
      @@ Backend_intf.Backend_unavailable
           { backend = name; detail = "the driver reports no CUDA devices" };
    if ordinal < 0 || n <= ordinal then
      invalid_arg [%string "Exec_as_cuda.get_device %{ordinal#Int}: not enough devices"];
    match Stdlib.Mutex.protect devices_lock (fun () -> Hashtbl.find devices ordinal) with
    | Some device -> device
    | None ->
        let init_state = ordinal_init_state ordinal in
        Stdlib.Mutex.protect init_state.lock (fun () ->
            match Stdlib.Mutex.protect devices_lock (fun () -> Hashtbl.find devices ordinal) with
            | Some device -> device
            | None ->
                let dev = Cu.Device.get ~ordinal in
                let primary_context : Cu.Context.t = Cu.Context.get_primary dev in
                let attributes = Cu.Device.get_attributes dev in
                (* The memory query and the limit read below answer for the current context. *)
                set_ctx primary_context;
                let dev =
                  {
                    dev;
                    primary_context;
                    resident_threads =
                      attributes.multiprocessor_count * attributes.max_threads_per_multiprocessor;
                    total_memory = snd (Cu.Device.get_free_and_total_mem ());
                    max_shared_memory_per_block = attributes.max_shared_memory_per_block;
                    stack_size_baseline = Cu.Context.get_limit Cu.Context.STACK_SIZE;
                    host_register_eligible =
                      attributes.host_register_supported && not attributes.integrated;
                  }
                in
                if Utils.debug_log_from_routines () && not init_state.fifo_initialized then
                  Utils.registered_int_or_unset ~arg_name:"cuda_printf_fifo_size"
                  |> Option.iter ~f:(fun size ->
                      if size <= 0 then
                        raise
                          (Utils.Invalid_config_value
                             {
                               key = "cuda_printf_fifo_size";
                               value = Int.to_string size;
                               expected = "a positive integer (bytes), or nothing to leave it unset";
                             });
                      Cu.Context.(set_limit PRINTF_FIFO_SIZE) size);
                init_state.fifo_initialized <- true;
                (* With one compute stream per device, the runner (CUDA stream) is created with the
                   device. *)
                let cu_stream = Cu.Stream.create ~non_blocking:true () in
                let result = make_device dev cu_stream ~ordinal in
                Stdlib.Gc.finalise finalize_device result;
                Stdlib.Mutex.protect devices_lock (fun () ->
                    Hashtbl.set devices ~key:ordinal ~data:result;
                    Atomic.set published_devices (Hashtbl.data devices));
                result)

  let await (device : device) : unit =
    set_ctx device.dev.primary_context;
    (* Match the HIP logging contract: device-side [printf] must be fully drained before a caller
       closes or restores captured stdout. The stronger synchronization is debug-only. *)
    if Utils.debug_log_from_routines () then Cu.Context.synchronize ()
    else Cu.Stream.synchronize device.runner

  let is_idle (device : device) = Cu.Stream.is_ready device.runner

  (* gh-ocannl-1854: page-lock recurring host arrays on discrete CUDA devices via [Cu.Host_memory]
     ([cuMemHostRegister_v2] / [cuMemHostUnregister]). Registration happens on the SECOND
     host-to-device transfer of the same live array at or above [cuda_host_register_min_bytes] (4
     MiB default; 0 disables), so single-shot uploads never pay registration cost; unregistration
     runs from the array's GC finaliser (or at process exit once streams are idle). The registration
     is by raw address ([register_unsafe]): {!Host_pinning} tracks arrays by address across their
     element kinds, and owns their lifetime. *)
  module Host_register = struct
    (* Portable first; a driver that answers [CUDA_ERROR_NOT_SUPPORTED] to the flag gets the
       default. *)
    let is_not_supported = function
      | Cu.Cuda_error { status; _ } -> (
          match Cu.sexp_of_result status with
          | Sexp.Atom "CUDA_ERROR_NOT_SUPPORTED" -> true
          | _ -> false)
      | _ -> false

    let min_bytes () =
      match Utils.registered_int ~arg_name:"cuda_host_register_min_bytes" with
      | n when n >= 0 -> n
      | n ->
          raise
            (Utils.Invalid_config_value
               {
                 key = "cuda_host_register_min_bytes";
                 value = Int.to_string n;
                 expected = "a non-negative integer (bytes)";
               })

    type token = { addr : nativeint; primary_context : Cu.Context.t }

    let active_context : Cu.Context.t option Stdlib.Domain.DLS.key =
      Stdlib.Domain.DLS.new_key (fun () -> None)

    let register ~addr ~bytes : token option =
      match Stdlib.Domain.DLS.get active_context with
      | None -> None
      | Some primary_context -> (
          let ptr = Ctypes.ptr_of_raw_address addr in
          let register flags = Cu.Host_memory.register_unsafe ~flags ~ptr ~size_in_bytes:bytes () in
          try
            Resource_fault_injection.hit
              ~artifact:(Resource_fault_injection.Host_registration { bytes })
              Cuda_host_register_before_pin;
            (try register [ Cu.Host_memory.PORTABLE ]
             with exn when is_not_supported exn -> register []);
            Some { addr; primary_context }
          with Cu.Cuda_error _ -> None)

    let unregister { addr; primary_context } =
      Cu.Context.push_current primary_context;
      Exn.protect
        ~finally:(fun () -> ignore (Cu.Context.pop_current () : Cu.Context.t))
        ~f:(fun () -> Cu.Host_memory.unregister_unsafe ~ptr:(Ctypes.ptr_of_raw_address addr))

    let state : token Host_pinning.t = Host_pinning.create ~min_bytes ~register ~unregister

    let with_transfer ~(device : device) (nd : Ndarray.t) f =
      if not device.dev.host_register_eligible then f ~registered:false
      else
        let saved = Stdlib.Domain.DLS.get active_context in
        Stdlib.Domain.DLS.set active_context (Some device.dev.primary_context);
        Exn.protect
          ~finally:(fun () -> Stdlib.Domain.DLS.set active_context saved)
          ~f:(fun () -> Host_pinning.with_transfer state nd f)

    let unregister_all () = Host_pinning.unregister_all state
    let stats () = Host_pinning.stats state
  end

  (* Transfers take {!Backend_intf.buffer_loc} and resolve to the concrete [CUdeviceptr] here,
     against the device's private pool table. We pass [~length] explicitly to [memcpy_H_to_D] /
     [memcpy_D_to_H]: without it the cudajit impl computes [size_in_bytes = full_size - offset],
     which would reduce the copy to 0 bytes when the tensor is placed at an offset equal to its own
     size (the common bump-packed case). *)
  let from_host ~dst ~dst_loc hosted =
    set_ctx @@ ctx_of dst;
    let base = Slab.resolve_pool dst.device dst_loc in
    Host_register.with_transfer ~device:dst.device hosted (fun ~registered ->
        let f src =
          let full_bytes = Bigarray.Genarray.size_in_bytes src in
          let elem_bytes = Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind src) in
          Cu.Stream.memcpy_H_to_D ~length:(full_bytes / elem_bytes) ~dst_offset:dst_loc.offset
            ~dst:base ~src dst.device.runner
        in
        Ndarray.apply { f } hosted;
        if registered then (
          (* Page-locked [cuMemcpyHtoDAsync] returns while DMA is still reading [hosted], whereas a
             pageable transfer waits until host memory has been read. Synchronize here so every
             caller (including [Backends.allocate_delta], which does not await immediately) keeps
             the same completion contract, and keep [hosted] alive past the sync. *)
          Cu.Stream.synchronize dst.device.runner;
          ignore (Stdlib.Sys.opaque_identity hosted)))

  let to_host ~src ~src_loc hosted =
    set_ctx @@ ctx_of src;
    let base = Slab.resolve_pool src.device src_loc in
    let f dst =
      let full_bytes = Bigarray.Genarray.size_in_bytes dst in
      let elem_bytes = Bigarray.kind_size_in_bytes (Bigarray.Genarray.kind dst) in
      Cu.Stream.memcpy_D_to_H ~length:(full_bytes / elem_bytes) ~src_offset:src_loc.offset ~dst
        ~src:base src.device.runner
    in
    Ndarray.apply { f } hosted

  let device_to_device tn ~into_merge_buffer ~dst_loc ~dst ~src_loc ~src =
    let dev = dst.device in
    let same_device = dev.ordinal = src.device.ordinal in
    let size_in_bytes = Tn.size_in_bytes_peek tn in
    let src_base = Slab.resolve_pool src.device src_loc in
    let src_offset = src_loc.offset in
    let memcpy ~dst_base ~dst_offset =
      if same_device then
        Cu.Stream.memcpy_D_to_D ~size_in_bytes ~dst_offset ~src_offset ~dst:dst_base ~src:src_base
          dst.device.runner
      else
        Cu.Stream.memcpy_peer ~size_in_bytes ~dst_offset ~src_offset ~dst:dst_base
          ~dst_ctx:(ctx_of dst) ~src:src_base ~src_ctx:(ctx_of src) dst.device.runner
    in
    match (into_merge_buffer, dst_loc) with
    | No, None -> invalid_arg "Cuda_backend.device_to_device: missing dst_loc"
    | No, Some dst_loc ->
        set_ctx @@ ctx_of dst;
        let dst_base = Slab.resolve_pool dst.device dst_loc in
        memcpy ~dst_base ~dst_offset:dst_loc.offset
    | Copy, _ ->
        set_ctx @@ ctx_of dst;
        opt_alloc_merge_buffer ~size_in_bytes dst.device;
        let loc = Option.value_exn ~here:[%here] !(dst.device.merge_buffer) in
        let dst_base = Slab.resolve_pool dst.device loc in
        memcpy ~dst_base ~dst_offset:loc.offset

  (* One nvrtc program's PTX. [program_id] identifies it. With the kernel code cache
     (gh-ocannl-1529) the kernels of one batch can come from several programs: the ones it reused
     from earlier compiles, and the one program it compiled its cache misses into.

     [modules] holds the program's loaded module per CUDA context, loaded on the first link into
     that context and kept with the program ([module_of]): the driver's PTX JIT costs about as much
     per kernel as nvrtc does (measured for gh-ocannl-1529: 4.6 ms against 12.9 ms per kernel on
     sm_120), so a reused program that was loaded again on every link would pay it again for every
     kernel it holds, the unchanged ones included. A loaded module holds device code memory for as
     long as the program lives -- the cache's retention ([cuda_kernel_cache_mib]) or a compiled
     routine holding it -- and is unloaded by cudajit's finalizer once neither does. Sharing one
     module between routines is sound because OCANNL's kernels keep no mutable module-scope state:
     the only module-scope data are the builtins' [__constant__] tables. *)
  type program = {
    program_id : int;
    ptx : Nvrtc.compile_to_ptx_result;
    mutable modules : ((Cu.Context.t * Cu.Module.t) list[@sexp.opaque]);
    modules_lock : (Stdlib.Mutex.t[@sexp.opaque]);
  }
  [@@deriving sexp_of]

  type code = {
    code : program;
    symbol : string;
        (** What [code] holds this kernel under: [name] unless the kernel code cache answered with
            code compiled under another name (gh-ocannl-1525). *)
    kparams : (string * kparam_source) list;
    bindings : Indexing.unit_bindings;
    name : string;
    launch : Low_level.launch_dims;
  }
  [@@deriving sexp_of]

  type code_batch = {
    programs : (program * string) array;
        (** Per kernel, in batch order: the program holding it, and the symbol it holds it under
            (gh-ocannl-1525: not necessarily the kernel's current name, which diagnostics use). *)
    bindings : Indexing.unit_bindings;
    kparams_and_names : ((string * kparam_source) list * string * Low_level.launch_dims) array;
  }
  [@@deriving sexp_of]

  let serial_private_array_stack_bytes = 16 * 1024

  (* CUDA programs are shared across the attached devices. Emit the scratch ABI only when each of
     them can run the stream-ordered allocation used by both plain and graph launches. *)
  let stream_ordered_scratch_supported =
    lazy
      (Utils.with_device_init_deadline ~backend_name:name (fun () ->
           let count = num_devices () in
           count > 0
           && List.for_all (List.init count ~f:Fn.id) ~f:(fun ordinal ->
               let props = Cu.Device.get_attributes (Cu.Device.get ~ordinal) in
               props.memory_pools_supported)))

  let serial_scratch_budget () =
    Option.some_if (Lazy.force stream_ordered_scratch_supported) serial_private_array_stack_bytes

  module Cuda_syntax_config (Input : sig
    val procs : Low_level.t array
  end) =
  struct
    include
      Cuda_like_config.Make
        (struct
          include Cuda_like_config.Cuda

          let builtins = Builtins_cuda.builtins
        end)
        (Input)

    let serial_device_scratch_budget = serial_scratch_budget

    (* gh-ocannl-487 phase 2: [cp.async] staging for software-pipelined tiles (the
       [ocannl_cp_async*] builtins; their name doubles as the [Cuda_mma.gpu_arch_options] floor
       marker). Gated on the attached devices' minimum compute capability, not the emission call:
       pre-Ampere devices keep the portable synchronous rendering, which is correct at any depth —
       the same posture as a hand-built pipelined schedule on a backend without the hook. *)
    let async_copy =
      if min_compute_capability () >= Cuda_mma.async_copy_floor then
        Some
          {
            C_syntax.ac_copy =
              (fun ~dst ~src ~bytes ->
                PPrint.(
                  string (Printf.sprintf "ocannl_cp_async%d(" bytes)
                  ^^ dst ^^ string ", " ^^ src ^^ string ");"));
            ac_wait_all = "ocannl_cp_async_wait_all();";
          }
      else None

    (* gh-ocannl-663: serial-rendered reduction accumulators mirror the mma legs' residency, so a
       narrow reduction's width does not depend on whether a schedule tensorized it. bf16 has no
       accumulator format on NVIDIA hardware — the uniform-bf16 [mma.sync] arm holds f32 per-lane
       registers across the whole [k] extent and narrows once at the [d] boundary — so serial bf16
       accumulation resides in f32 and narrows once per nest. fp8 likewise accumulates f32-only (and
       its serial arithmetic already bridges through float per operator); f16 accumulates natively
       at f16 in its seeded wmma triple and stays at storage width.

       The bf16 residency is STRUCTURAL — not gated on [narrow_compute_f32] — for the same reason
       Metal's fp8 one is: the seeded uniform-bf16 [mma.sync] arm accumulates f32 in hardware
       unconditionally, so honoring the off setting on the serial legs would re-introduce the
       schedule-dependent width this hook exists to remove (Codex P1 round 3 on PR #396). fp8 DOES
       honor the policy: no backend seeds an fp8-destination mma triple, so per-step fp8 semantics
       under policy-off are schedule-uniform. Compute precision stays the identity either way, so
       pointwise narrow arithmetic OUTSIDE recognized accumulations remains native. Within one, the
       whole update — contribution included — renders at the accumulator's residency, deliberately
       (Codex P1 on PR #396): operand widenings are exact, a bf16xbf16 product is exact in f32 — the
       same full-precision-product-into-f32 semantics the tensor cores apply per element — and the
       FMA form stays one [fmaf]. Rounding the contribution to bf16 first would mint a third
       numerics matching neither the mma legs nor the CPU serial rendering, whose f32 chain
       accum_width.ml pins bitwise across cc and CUDA. *)
    let accum_prec prec =
      match prec with
      | Ops.Bfloat16_prec _ -> Ops.single
      (* gh-ocannl-680: [Fp16_wide] gives f16 accumulators f32 residency on every backend, and since
         gh-ocannl-2195 so does [Fp16_auto] here ([Cuda_mma.fp16_accum_wide]); the uniform-f16 mma
         legs keep width-uniform with it through the f32-accumulate inline-PTX m16n8k16 arm per
         statement (m16n8k8 below sm_80, gh-ocannl-2284) and the wmma f32 fragments with a converted
         [d] in fragment scope (gh-ocannl-925), both in [mma_f16_wide_acc_scopes]. Under
         [Fp16_narrow] f16 keeps storage residency, matching the f16-accumulate wmma triple. *)
      | Ops.Half_prec _ when Cuda_mma.fp16_accum_wide () -> Ops.single
      | Ops.Fp8_prec _ when (Numerics.get ()).Numerics.narrow_compute_f32 -> Ops.single
      | _ -> prec

    (* The arm variant both mma hooks dispatch on, projected: [Cuda_mma.resolve_arm] and its floors,
       markers and tiles are pure functions of precisions, policy, scope and compute capability,
       kept outside this [cudajit]-gated library so they are tested wherever OCANNL builds
       (gh-ocannl-1214, gh-ocannl-1232). Resolved at the attached devices' minimum capability, as
       the hooks resolve it (gh-ocannl-2284: uniform f16 per statement is m16n8k8 below sm_80). *)
    let mma_arm ~a_prec ~b_prec ~d_prec ~scope =
      Cuda_mma.mma_arm ~cc:(min_compute_capability ()) ~a_prec ~b_prec ~d_prec ~scope

    (* The converted [d] boundary of a wmma accumulator-fragment array whose element type is not the
       destination's storage type (gh-ocannl-925, [wc_d_cvt]): [`Load] fills [frag][__mi][__ni] from
       the [mt] x [nt] 16x16 tiles of [__mma_dp] widened, [`Store] writes them back narrowed.

       NOT the HIP/Metal element copy through a same-shaped fragment of the destination type. That
       copy assumes the [float] and [__half] accumulator fragments place element [x[i]] at the same
       matrix coordinate, and for [nvcuda::wmma] nothing says so: the CUDA programming guide calls
       the mapping of matrix elements to fragment storage unspecified and subject to change across
       architectures, and the PTX ISA leaves the [wmma] fragment layouts opaque too. An element copy
       that happens to validate on one device is evidence about that device's compiler only. So the
       coordinates are read from the ACCUMULATOR FRAGMENT TYPE ITSELF: each lane [load_matrix_sync]s
       the row-major table [ocannl_wmma_rc16] (entry [16 * row + col] holds that very number, exact
       in f32) into a fragment of exactly [frag]'s type, after which [x[i]] of that fragment names
       the (row, col) that [x[i]] of every fragment of that type holds. What this relies on is only
       [load_matrix_sync]'s documented contract (element (row, col) of the described matrix lands at
       the fragment position representing (row, col)) plus the fact that the position is a property
       of the type and lane, not of the data or of the call — which [mma_sync] itself requires,
       being one instruction sequence however its operands were loaded. If an element were held by
       several lanes, [`Store] would have each write the same value to the same cell. The table
       costs one extra cached fragment load per boundary, twice per fragment scope. *)
    let wmma_d_boundary_lines ~dir ~acc_frag ~frag ~widen ~narrow ~ldd ~mt ~nt =
      let cell =
        Printf.sprintf "__mma_dp[(__mi * 16 + (__rc >> 4)) * %d + __ni * 16 + (__rc & 15)]" ldd
      in
      let elt = Printf.sprintf "%s[__mi][__ni].x[__t]" frag in
      [
        "{ /* wmma converted d boundary: coordinates from ocannl_wmma_rc16 */";
        Printf.sprintf "  %s __mma_rc;" acc_frag;
        "  nvcuda::wmma::load_matrix_sync(__mma_rc, ocannl_wmma_rc16, 16, \
         nvcuda::wmma::mem_row_major);";
        Printf.sprintf "  for (int __mi = 0; __mi < %d; ++__mi) {" mt;
        Printf.sprintf "    for (int __ni = 0; __ni < %d; ++__ni) {" nt;
        "      for (int __t = 0; __t < __mma_rc.num_elements; ++__t) {";
        "        const int __rc = (int)__mma_rc.x[__t];";
        (match dir with
        | `Load -> Printf.sprintf "        %s = %s(%s);" elt widen cell
        | `Store -> Printf.sprintf "        %s = %s(%s);" cell narrow elt);
        "      }";
        "    }";
        "  }";
        "}";
      ]

    (* Operand predicates shared by [mma_syntax] and [mma_fragment_syntax], so a fragment scope
       accepts exactly the operands its nested update-only calls do. *)
    let mma_loadable = function
      | `Device | `Shared -> true (* generic-address loads cover both *)
      | `Thread | `Fragment _ -> false

    let mma_plain = function `Plain -> true | `Swizzled_b128 -> false

    (* An operand as the hooks receive it, as the [Cuda_mma] acceptance predicates take it: a
       [`Fragment] [a] or [b] is never an addressed one. *)
    let mma_addressed space layout =
      match space with
      | `Fragment _ -> None
      | (`Device | `Shared | `Thread) as space -> Some (space, layout)

    (* The wmma arms' one acceptance predicate ([Cuda_mma.wmma_accepts], gh-ocannl-1456) at this
       device's compute capability. *)
    let mma_wmma_accepts kind ~m ~n ~k ~d ~a:(lda, a_space, a_layout) ~b:(ldb, b_space, b_layout) =
      match (mma_addressed a_space a_layout, mma_addressed b_space b_layout) with
      | Some a, Some b ->
          Cuda_mma.wmma_accepts kind ~cc:(min_compute_capability ()) ~m ~n ~k ~d ~a:(lda, a)
            ~b:(ldb, b)
      | _ -> false

    (* An operand eligible for the warp-cooperative [ldmatrix] load (gh-ocannl-481 item 3):
       [Cuda_mma.ldmatrix_eligible] (shared memory in the swizzled 16-byte-unit layout); a fragment
       is never one. Everything else keeps the per-lane gathers, which stay correct for plain shared
       tiles and device pointers alike. Note the asymmetry the arms rely on: eligibility is [space
       AND layout], but the DECLINE is on the layout alone — a swizzled operand an arm cannot
       [ldmatrix] must not silently fall through to row-major gathers, whatever space it sits in. *)
    let mma_ldm = function
      | ((`Shared | `Device | `Thread) as space), layout ->
          Cuda_mma.ldmatrix_eligible (space, layout)
      | `Fragment _, (`Plain | `Swizzled_b128) -> false

    let mma_operand_loads ~a_prec ~b_prec ~d_prec ~scope =
      Cuda_mma.operand_loads ~cc:(min_compute_capability ()) ~a_prec ~b_prec ~d_prec ~scope

    let mma_operand_fragments ~a_prec ~b_prec ~d_prec ~scope =
      Cuda_mma.operand_fragments ~cc:(min_compute_capability ()) ~a_prec ~b_prec ~d_prec ~scope

    (* The inline-PTX arms' one operand predicate ([Cuda_mma.inline_ptx_accepts], gh-ocannl-1511),
       shared by statement and scope at this device's compute capability; a [`Fragment] operand is
       never an addressed one. Destination conditions remain with the callers. *)
    let mma16_operands_ok inline ~m ~n ~k ~a:(a_space, a_layout) ~b:(b_space, b_layout) =
      match (mma_addressed a_space a_layout, mma_addressed b_space b_layout) with
      | Some a, Some b ->
          Cuda_mma.inline_ptx_accepts inline ~cc:(min_compute_capability ()) ~m ~n ~k ~a ~b
      | _ -> false

    (* Tensorize-mma T3: cooperative tile-MMA emission for [Low_level.Tile_mma]. Two renderings:

       - The CUDA wmma C++ API for the 16-bit combinations: f16 x f16 -> f32 (the flagship), f16 x
       f16 -> f16 (under [Numerics.Fp16_narrow] only — the wide resolution, [Fp16_wide] and since
       gh-ocannl-2195 [Fp16_auto], routes the uniform-f16 combination to the f32-accumulate arms
       instead, gh-ocannl-680), and bf16 x bf16 -> f32 (sm_80+; the [(wmma-bf16)] marker makes
       [nvrtc_options] select the arch). 16x16x16 fragment blocks are resident across the whole [k]
       extent, mirroring the Metal emission. - Inline-PTX
       [mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32] for fp8 x fp8 -> f32 (OCANNL's fp8 is
       e5m2), which wmma cannot express. sm_89+ (Ada); the [(mma-fp8)] marker makes [nvrtc_options]
       target compute_89, whose PTX the driver forward-JIT-compiles on newer GPUs (e.g. sm_120
       Blackwell GeForce) — deliberately NOT the device arch, where the plain e5m2 encoding gives
       way to the family-specific [kind::f8f6f4] forms.

       The extent-32 lane loop binds threadIdx.x, so the 32 consecutive .x threads reaching the
       statement form the cooperating warp. Transposed operand storage ([ta]/[tb]) loads wmma
       fragments as [col_major] with swapped offset arithmetic; both inline-PTX arms index every
       gathered element at the transposed (col, row) address instead (gh-ocannl-481 item 1). Uniform
       f32 targets the wmma tf32 shape m16n16k8 on sm_80+ (the [(wmma-tf32)] marker selects the
       arch) when the numerics policy opts in ([Numerics.t.tf32_matmuls], gh-ocannl-478): tf32
       truncates the mantissa to 10 bits, so with the policy off — the default — uniform f32 stays
       on the scalar path with full f32 numerics. Declines (the barrier-bracketed lane-0 fallback
       renders instead) on: other precision combinations, extents not multiples of the intrinsic
       tile, leading dimensions violating wmma's stride constraint (a multiple of 8 elements for
       16-bit types, 4 for f32; the fp8 path loads per-lane bytes and has no stride constraint),
       thread-space operands (per-thread stacks are not a jointly-owned tile), and devices below the
       arch floor. *)
    let mma_syntax =
      Some
        (fun ~d_prec
          ~a_prec
          ~b_prec
          ~ta
          ~tb
          ~m
          ~n
          ~k
          ~d:(d_ptr, ldd, d_space, d_layout)
          ~a:(lda, a_space, a_layout)
          ~b:(ldb, b_space, b_layout)
        ->
          (* The arm, resolved once (gh-ocannl-1232). An update-only call against a fragment array
             takes the arm of the scope that declared the array (gh-ocannl-1063, gh-ocannl-925);
             every other call is a per-statement one. Each arm's conditions below decline to the
             caller's scalar fallback, never to another arm. *)
          let arm =
            Cuda_mma.resolve_arm ~cc:(min_compute_capability ()) ~a_prec ~b_prec ~d_prec
              ~scope:
                (match d_space with
                | `Fragment _ -> Backend_intf.Mma_fragment_scope
                | `Device | `Shared | `Thread -> Backend_intf.Mma_per_statement)
          in
          let loadable = mma_loadable and plain = mma_plain in
          let a_swz = mma_ldm (a_space, a_layout) and b_swz = mma_ldm (b_space, b_layout) in
          (* gh-ocannl-1063: an update-only call against the register fragment array the inline-PTX
             arms' [mma_fragment_syntax] scope declared. *)
          let resident =
            match (arm, d_space) with
            | Some (Cuda_mma.Inline_ptx _), `Fragment frag -> Some frag
            | _, (`Fragment _ | `Device | `Shared | `Thread) -> None
          in
          match arm with
          | None -> None
          | Some (Cuda_mma.Inline_ptx inline) ->
              if
                plain d_layout
                && (loadable d_space || Option.is_some resident)
                && mma16_operands_ok inline ~m ~n ~k ~a:(a_space, a_layout) ~b:(b_space, b_layout)
              then
                (* The loops are [Cuda_mma.inline_ptx_statement_lines] (gh-ocannl-1511), where the
                   per-lane fragment layouts, the [ldmatrix] entry points and the update-only form
                   against a [resident] register fragment are documented. *)
                let open PPrint in
                let title, body_lines =
                  Cuda_mma.inline_ptx_statement_lines inline ~a_prec ~b_prec ~resident ~ta ~tb ~lda
                    ~ldb ~ldd ~a_swz ~b_swz ~m ~n ~k
                in
                let elt_typ, _ = Cuda_mma.inline_ptx_d_storage inline in
                let ptr_decl name typ ptr =
                  string (Printf.sprintf "%s *%s = " typ name) ^^ ptr ^^ semi
                in
                (* fp8 reads its operands as bytes; the 16-bit arms at their element type. *)
                let operand_decl name ptr =
                  match inline with
                  | Cuda_mma.Fp8_m16n8k32 ->
                      string
                        (Printf.sprintf "const unsigned char *%s = (const unsigned char *)(" name)
                      ^^ ptr ^^ string ");"
                  | Cuda_mma.M16n8k16 _ | Cuda_mma.M16n8k8_f16 ->
                      ptr_decl name ("const " ^ elt_typ) ptr
                in
                let body ~a_ptr ~b_ptr =
                  (match resident with
                    | Some _ -> empty
                    | None -> ptr_decl "__mma_dp" elt_typ d_ptr ^^ hardline)
                  ^^ operand_decl "__mma_ap" a_ptr ^^ hardline ^^ operand_decl "__mma_bp" b_ptr
                  ^^ hardline
                  ^^ separate_map hardline string body_lines
                in
                Some
                  (fun ~a_ptr ~b_ptr ->
                    group
                      (string title ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr) ^^ hardline ^^ rbrace))
              else None
          | Some (Cuda_mma.Wmma kind as arm) -> (
              (* wmma fragments are opaque: [load_matrix_sync] assumes row-major (or column-major)
                 pointer+stride storage and there is no supported way to feed one from [ldmatrix]
                 destination registers. So the whole template path declines swizzled operands
                 (gh-ocannl-481 item 3, D2) — the caller then reaches for the scalar fallback. That
                 and the arm's extent, stride, space and floor conditions are
                 [Cuda_mma.wmma_accepts], which [mma_fragment_syntax] decides by too. *)
              let accepts d =
                mma_wmma_accepts kind ~m ~n ~k ~d ~a:(lda, a_space, a_layout)
                  ~b:(ldb, b_space, b_layout)
              in
              let { Cuda_mma.wc_acc_prec = acc_prec; wc_d_cvt = d_cvt; _ } =
                Cuda_mma.wmma_info kind
              in
              let wc_tm, wc_tn, _ = Cuda_mma.arm_tile arm in
              let marker = Cuda_mma.arm_marker arm in
              let open PPrint in
              let mt = m / wc_tm and nt = n / wc_tn in
              let frag = Cuda_mma.wmma_frag_typ kind in
              let ptr_decl name typ ptr =
                string (Printf.sprintf "%s *%s = " typ name) ^^ ptr ^^ semi
              in
              let barrier = "__syncthreads();" in
              let k_loop_lines ~acc =
                Cuda_mma.wmma_k_loop_lines kind ~acc ~ta ~tb ~lda ~ldb ~m ~n ~k
              in
              match d_space with
              | `Fragment fragment when accepts (`Resident d_layout) ->
                  (* Update-only steps against the accumulator-fragment array [fragment] declared by
                     the enclosing [mma_fragment_syntax] scope (gh-ocannl-480): no per-statement
                     load/store of [d]. The trailing barrier releases the staged shared tiles for
                     the next serial iteration's cooperative loads. *)
                  let body ~a_ptr ~b_ptr =
                    ptr_decl "__mma_ap" ("const " ^ typ_of_prec a_prec) a_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_bp" ("const " ^ typ_of_prec b_prec) b_ptr
                    ^^ hardline
                    ^^ separate_map hardline string (k_loop_lines ~acc:fragment @ [ barrier ])
                  in
                  Some
                    (fun ~a_ptr ~b_ptr ->
                      group
                        (string
                           (Printf.sprintf "{ /* tile_mma fragment update %dx%dx%d (%s) */" m n k
                              marker)
                        ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                        ^^ hardline ^^ rbrace))
              (* A converted destination (gh-ocannl-925) renders only against the fragment array
                 above: the per-statement scope never resolves to such an arm (the wide-f16
                 statement is an inline-PTX arm's, m16n8k16 or m16n8k8), so the guard only keeps a
                 self-contained rendering from ever being minted for one. *)
              | (`Device | `Shared | `Thread) as d_space
                when Option.is_none d_cvt && accepts (`Addressed (ldd, (d_space, d_layout))) ->
                  let body_lines =
                    [
                      barrier;
                      Printf.sprintf "%s __mma_acc[%d][%d];"
                        (frag "accumulator" (typ_of_prec acc_prec) None)
                        mt nt;
                      Printf.sprintf "for (int __mi = 0; __mi < %d; ++__mi) {" mt;
                      Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
                      Printf.sprintf
                        "    nvcuda::wmma::load_matrix_sync(__mma_acc[__mi][__ni], __mma_dp + __mi \
                         * %d * %d + __ni * %d, %d, nvcuda::wmma::mem_row_major);"
                        wc_tm ldd wc_tn ldd;
                      "  }";
                      "}";
                    ]
                    @ k_loop_lines ~acc:"__mma_acc"
                    @ [
                        Printf.sprintf "for (int __mi = 0; __mi < %d; ++__mi) {" mt;
                        Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
                        Printf.sprintf
                          "    nvcuda::wmma::store_matrix_sync(__mma_dp + __mi * %d * %d + __ni * \
                           %d, __mma_acc[__mi][__ni], %d, nvcuda::wmma::mem_row_major);"
                          wc_tm ldd wc_tn ldd;
                        "  }";
                        "}";
                        barrier;
                      ]
                  in
                  let body ~a_ptr ~b_ptr =
                    ptr_decl "__mma_dp" (typ_of_prec d_prec) d_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_ap" ("const " ^ typ_of_prec a_prec) a_ptr
                    ^^ hardline
                    ^^ ptr_decl "__mma_bp" ("const " ^ typ_of_prec b_prec) b_ptr
                    ^^ hardline
                    ^^ separate_map hardline string body_lines
                  in
                  Some
                    (fun ~a_ptr ~b_ptr ->
                      group
                        (string (Printf.sprintf "{ /* tile_mma %dx%dx%d (%s) */" m n k marker)
                        ^^ nest 2 (hardline ^^ body ~a_ptr ~b_ptr)
                        ^^ hardline ^^ rbrace))
              | _ -> None))

    (* Cross-[k_o] accumulator residency (gh-ocannl-480), following the Metal emission: the marked
       local tile becomes a wmma accumulator-fragment array declared once, loaded from the backing
       target before the serial reduction body and stored after it; the nested [Tile_mma] sees
       [`Fragment] and emits update-only mma steps. Both hooks resolve that inner call to this
       scope's arm ([Cuda_mma.resolve_arm] at [Mma_fragment_scope]), and the acceptance conditions
       mirror [mma_syntax]'s wmma arm exactly (the same extent/stride/space/arch checks), so an
       accepted scope never strands its inner call. Swizzled operands decline the wmma rendering
       because opaque fragments cannot be fed from [ldmatrix].

       Uniform bf16 and fp8 instead render as the inline-PTX arm's own per-lane registers held
       across the reduction ([Cuda_mma.inline_ptx_d_storage]): [float frag[mt][nt][4]] in the
       architected m16n8 f32 accumulator layout shared by m16n8k16 and m16n8k32. The destination
       boundary converts bf16 or directly moves f32 once at each end, with nested calls rendering
       update-only. Plain and swizzled staged twins share this scope regardless of how their operand
       registers arrive. *)
    let mma_fragment_syntax =
      Some
        (fun ~d_prec
          ~a_prec
          ~b_prec
          ~m
          ~n
          ~k
          ~fragment
          ~target:(d_ptr, ldd, d_space, d_layout)
          ~a:(lda, a_space, a_layout)
          ~b:(ldb, b_space, b_layout)
          ~body
        ->
          let loadable = mma_loadable and plain = mma_plain in
          let barrier = "__syncthreads();" in
          let d_decl =
            PPrint.(string (Printf.sprintf "%s *__mma_dp = " (typ_of_prec d_prec)) ^^ d_ptr ^^ semi)
          in
          (* Bracketing barriers: sibling statements (the zeroing of [d], cooperative staging)
             execute lane-partitioned, so the fragment loads must observe the other lanes' writes,
             and later statements the stores. *)
          let scope_doc ~title ~lines_before ~lines_after =
            let open PPrint in
            group
              (string title
              ^^ nest 2
                   (hardline ^^ d_decl ^^ hardline
                   ^^ separate_map hardline string lines_before
                   ^^ hardline ^^ body () ^^ hardline
                   ^^ separate_map hardline string lines_after)
              ^^ hardline ^^ rbrace)
          in
          match
            Cuda_mma.resolve_arm ~cc:(min_compute_capability ()) ~a_prec ~b_prec ~d_prec
              ~scope:Backend_intf.Mma_fragment_scope
          with
          | Some (Cuda_mma.Inline_ptx inline as arm)
            when plain d_layout && loadable d_space
                 && mma16_operands_ok inline ~m ~n ~k ~a:(a_space, a_layout) ~b:(b_space, b_layout)
            ->
              let marker = Cuda_mma.arm_marker arm in
              let mt = m / 16 and nt = n / 8 in
              let boundary dir =
                Cuda_mma.inline_ptx_d_boundary_lines inline ~dir ~frag:fragment ~ldd ~mt ~nt
              in
              Some
                (scope_doc
                   ~title:
                     (Printf.sprintf "{ /* mma.sync register fragment %dx%d across k_o (%s) */" m n
                        marker)
                   ~lines_before:
                     ([ barrier; Printf.sprintf "float %s[%d][%d][4];" fragment mt nt ]
                     @ boundary `Load
                     @ [ "/* mma.sync fragment reduction body begins */" ])
                   ~lines_after:
                     (("/* mma.sync fragment reduction body ends */" :: boundary `Store)
                     @ [ barrier ]))
          | Some (Cuda_mma.Wmma kind as arm)
            when match d_space with
                 | `Fragment _ -> false
                 | (`Device | `Shared | `Thread) as d_space ->
                     mma_wmma_accepts kind ~m ~n ~k
                       ~d:(`Addressed (ldd, (d_space, d_layout)))
                       ~a:(lda, a_space, a_layout) ~b:(ldb, b_space, b_layout) ->
              let { Cuda_mma.wc_acc_prec = acc_prec; wc_d_cvt = d_cvt; _ } =
                Cuda_mma.wmma_info kind
              in
              let wc_tm, wc_tn, wc_tk = Cuda_mma.arm_tile arm in
              let mt = m / wc_tm and nt = n / wc_tn in
              let acc_frag =
                Printf.sprintf "nvcuda::wmma::fragment<nvcuda::wmma::accumulator, %d, %d, %d, %s>"
                  wc_tm wc_tn wc_tk (typ_of_prec acc_prec)
              in
              (* The [d] boundary: the fragment array's own loads and stores, or — for a destination
                 whose storage type is not the accumulator's (gh-ocannl-925) — the element-wise
                 conversion through the layout-independent coordinate table. *)
              let boundary dir =
                match d_cvt with
                | Some (widen, narrow) ->
                    wmma_d_boundary_lines ~dir ~acc_frag ~frag:fragment ~widen ~narrow ~ldd ~mt ~nt
                | None ->
                    [
                      Printf.sprintf "for (int __mi = 0; __mi < %d; ++__mi) {" mt;
                      Printf.sprintf "  for (int __ni = 0; __ni < %d; ++__ni) {" nt;
                      (match dir with
                      | `Load ->
                          Printf.sprintf
                            "    nvcuda::wmma::load_matrix_sync(%s[__mi][__ni], __mma_dp + __mi * \
                             %d * %d + __ni * %d, %d, nvcuda::wmma::mem_row_major);"
                            fragment wc_tm ldd wc_tn ldd
                      | `Store ->
                          Printf.sprintf
                            "    nvcuda::wmma::store_matrix_sync(__mma_dp + __mi * %d * %d + __ni \
                             * %d, %s[__mi][__ni], %d, nvcuda::wmma::mem_row_major);"
                            wc_tm ldd wc_tn fragment ldd);
                      "  }";
                      "}";
                    ]
              in
              let lines_before =
                [ barrier; Printf.sprintf "%s %s[%d][%d];" acc_frag fragment mt nt ]
                @ boundary `Load
                @ [ "/* wmma fragment reduction body begins */" ]
              in
              let lines_after =
                ("/* wmma fragment reduction body ends */" :: boundary `Store) @ [ barrier ]
              in
              Some
                (scope_doc
                   ~title:(Printf.sprintf "{ /* wmma fragment %dx%d across k_o */" m n)
                   ~lines_before ~lines_after)
          | _ -> None)
  end

  let backend_facts = Backend_intf.cuda_facts

  let codegen_capabilities () =
    let module Config = Cuda_syntax_config (struct
      let procs = [||]
    end) in
    C_syntax.codegen_capabilities (module Config)

  let cuda_includes () =
    Cuda_like_config.Cuda.header_prelude
    ^
    if Utils.debug_log_from_routines () then "\n__device__ int printf (const char * format, ... );"
    else ""

  (* gh-ocannl-1338: the kernel-name harvest's view of this backend ([tools/vendor_idents.ml]): the
     prelude with the conditional includes ahead of it, compiled by nvrtc under the options a kernel
     of that source compiles with. *)
  let routine_name_probe () =
    let module Syntax = C_syntax.C_syntax (Cuda_syntax_config (struct
      let procs = [||]
    end))
    in
    let prelude =
      String.concat ~sep:"\n" (List.map Cuda_like_config.Cuda.conditional_includes ~f:snd)
      ^ "\n" ^ cuda_includes ()
    in
    let compile source =
      match
        nvrtc_compile ~name:"vendor_idents_probe" ~options:(nvrtc_options source) ~with_debug:false
          source
      with
      | _ -> Ok ()
      | exception Nvrtc.Nvrtc_error { message; _ } -> Error message
    in
    Syntax.routine_name_probe ~prelude ~compile

  module Compile = C_syntax.Compile_driver (Cuda_syntax_config)

  let next_program_id = Atomic.make 0

  let new_program ptx =
    (* Every program this process compiled, with the arch its PTX targets (gh-ocannl-1674). *)
    Cuda_mma.record_ptx_compile ~device_cc:(min_compute_capability ()) (Nvrtc.string_from_ptx ptx);
    {
      program_id = Atomic.fetch_and_add next_program_id 1;
      ptx;
      modules = [];
      modules_lock = Stdlib.Mutex.create ();
    }

  (* {2 The kernel code cache (gh-ocannl-1529)}

     The HIP backend's cache (gh-ocannl-1314), ported: a search candidate re-renders the whole
     routine and typically changes a handful of its kernels, so the batch path compiles only the
     kernels no earlier compile in this process produced -- its cache misses -- as ONE program, and
     reuses the rest. On CUDA the case rests on per-KERNEL cost rather than hiprtc's per-program
     overhead. Measured on rog (sm_120, nvrtc 13.4, driver cache disabled) on a [gpt2_mini_train]
     step's 269 kernels: nvrtc costs 18 ms per program plus 12.9 ms per kernel, the driver's PTX JIT
     4.6 ms per kernel. A cold search's candidates spent a median 1.42 s in nvrtc and 0.95 s in the
     JIT of a 2.77 s compile, compiling all 261 kernels where a sketch changes about 12. Every
     kernel as its own program costs 2.6x the joint program, and nvrtc's threads recover only 1.7x
     of that, so compiling FEWER kernels in one program is the lever, as on HIP.

     A kernel's key is its canonical standalone source ([render_batch]'s [key_text i]: the includes
     and the builtins it uses verbatim, its definition with the names it owns renamed by first
     occurrence and its segment index dropped, [Kernel_code_cache.canonical_kernel],
     gh-ocannl-1525), and the complete nvrtc option list its standalone source, conditional includes
     applied, compiles under ([nvrtc_options]: the arch the device set and the source's markers
     floor, the include paths, the numerics flags, the debug flag). Misses with different option
     lists compile as separate programs, so a kernel's PTX always came from its own option list;
     misses with equal keys compile once ([Kernel_code_cache.resolve]). The reused PTX was compiled
     from the same kernel text up to that renaming -- a bijection on names the kernel binds --
     possibly beside other kernels and possibly under another name: the builtins are
     [__forceinline__] helpers and [__constant__] tables, so a companion changes nothing it
     computes, and the function is looked up by the symbol the cache stored with it ([code.symbol]).
     Process-local and bounded by [cuda_kernel_cache_mib] (PTX bytes; each retained program also
     keeps its loaded modules, see [program]); 0 disables it, and every batch compiles as one
     program of all its kernels, as before. Parameters, bindings and launch geometry always come
     from the current rendering. *)
  let kernel_cache_capacity_bytes =
    lazy
      (Kernel_code_cache.check_capacity_mib ~key:"cuda_kernel_cache_mib"
         (Utils.registered_int ~arg_name:"cuda_kernel_cache_mib")
      * 1024 * 1024)

  let kernel_cache : (program * string) Kernel_code_cache.t =
    Kernel_code_cache.create ~capacity_bytes:(fun () -> Lazy.force kernel_cache_capacity_bytes)

  (* Held from the cache lookups to the publication of what they missed, so two domains compiling
     the same kernels cannot both miss and both compile them: the second finds the first's PTX.
     nvrtc's threads overlap little (8 threads recovered 1.7x on separate programs), so serializing
     here gives up little. *)
  let kernel_compile_lock = Stdlib.Mutex.create ()

  (* {2 Concurrent programs (gh-ocannl-1603)}

     The cache cannot help a search's FIRST compile: every kernel misses, and the joint program of a
     [gpt2_mini_train] step's 269 kernels took 4.73 s (nvrtc 3.49 s, load 1.24 s; rog, sm_120, nvrtc
     13.4, [CUDA_CACHE_DISABLE=1], [benchmarks/gh1529_nvrtc_cost.sh]'s [chunks] rows). The same
     kernels as 4 programs of contiguous kernels, compiled on 4 threads at once and loaded one after
     another, took 2.56 s, as 8 programs 2.14-2.18 s; as 269 per-kernel programs on 8 threads, 7.22
     s. So nvrtc does run apart programs in parallel, and only its per-program cost forbids going
     fine. A group of misses is compiled as up to [cuda_compile_programs] programs of at least
     [cuda_compile_program_min_kernels] kernels each, by [Kernel_code_cache.resolve]'s concurrent
     path: one domain per program, the calling one included, every one joined under the compile
     lock. A kernel's code does not depend on its companions (see the cache's comment above), and
     its key is its own, so the partition changes neither what a kernel computes nor what it keys
     as. Module loads stay where they were: lazy and serial, per program and context
     ([module_of]). *)
  let compile_split () : Kernel_code_cache.split =
    match Kernel_code_cache.current_split_override () with
    | Some split -> split
    | None ->
        let max_programs =
          Utils.registered_keyword ~arg_name:"cuda_compile_programs"
            ~expected:"auto or a non-negative integer" ~parse:Utils.parse_compile_count
        in
        let min_kernels =
          Utils.check_non_negative_int ~key:"cuda_compile_program_min_kernels"
            (Utils.registered_int ~arg_name:"cuda_compile_program_min_kernels")
        in
        { max_programs; min_kernels }

  let compile_kernels ~batch ~names bindings lowereds =
    Compile_cost.record_reuse_capable ();
    Kernel_code_cache.record_split_capable ();
    let r =
      Compile.render_batch ~names bindings lowereds ~includes:(cuda_includes ())
        ~builtins:Builtins_cuda.builtins
        ~conditional_includes:Cuda_like_config.Cuda.conditional_includes ()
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
    (* The routine's full source, as codegen emitted it, is its [.cu] artifact whatever was
       compiled: the debug view of what codegen emitted (and what tests read) does not depend on
       what the cache held. The renaming is the key's alone; nvrtc compiles the emitted text. *)
    let full_source = with_conditional_includes (r.assemble all) in
    Backend_intf.record_select_source ~facts:Backend_intf.cuda_facts full_source;
    write_source_artifact ~name full_source;
    (* Not under device debugging: PTX debug info names the source file it was compiled from, which
       a later compile of the same routine rewrites, so reuse would point a debugger at text that is
       not the code's. Every kernel compiles, as with the cache off. *)
    let enabled = Kernel_code_cache.enabled kernel_cache && not (Utils.with_runtime_debug ()) in
    (* Clears what an earlier compile of this name left, which is not this compile's; with
       [log_header], writes the [.cu_log] an all-hit compile has no nvrtc call to write. *)
    let clear_artifacts ?log_header () =
      if Utils.settings.output_debug_files_in_build_directory then (
        let dir = Stdlib.Filename.dirname (Utils.routine_artifact_path ~extension:".ptx" name) in
        let part_prefix = Utils.routine_artifact_name ~suffix:".part" ~extension:"" name in
        let ours file =
          List.exists [ ".ptx"; ".cu_log" ] ~f:(fun extension ->
              String.equal file (Utils.routine_artifact_name ~extension name))
          || String.is_prefix file ~prefix:part_prefix
        in
        (try
           Array.iter (Stdlib.Sys.readdir dir) ~f:(fun file ->
               if ours file then
                 try Stdlib.Sys.remove (Stdlib.Filename.concat dir file) with Sys_error _ -> ())
         with Sys_error _ -> ());
        Option.iter log_header ~f:(fun data ->
            Stdio.Out_channel.write_all
              (Utils.routine_artifact_path ~extension:".cu_log" name)
              ~data))
    in
    let log_header n_compiled =
      Printf.sprintf "/* kernel code cache: compiled %d of %d kernels, reused %d */\n" n_compiled n
        (n - n_compiled)
    in
    (* One program of [idxs]. A program of every kernel in batch order is the routine's own source,
       already written as [<name>.cu]; any other program is written as [<name>.part<k>.cu] beside
       its PTX and log, under the name nvrtc was given, so its diagnostics point at the text it
       compiled. [.part<k>] is a spelling no routine name takes. *)
    let compile_group ~log_header ~group ~n_groups options idxs =
      let whole = n_groups = 1 && List.equal Int.equal idxs all in
      let suffix = if whole then "" else ".part" ^ Int.to_string group in
      let source = with_conditional_includes (r.assemble idxs) in
      if not whole then write_source_artifact ~suffix ~name source;
      (* Before the call: a program nvrtc refuses was still given these kernels. *)
      Compile_cost.record_kernels ~rendered:0 ~compiled:(List.length idxs);
      let ptx =
        try
          Compile_cost.time_device (fun () ->
              compile_program ~suffix ~name ~log_header ~options source)
        with exn ->
          let backtrace = Stdlib.Printexc.get_raw_backtrace () in
          r.attribute idxs exn backtrace
      in
      (new_program ptx, String.length (Nvrtc.string_from_ptx ptx))
    in
    (* gh-ocannl-1603: the same program as [compile_group], in [Kernel_code_cache.resolve]'s three
       stages. Here, on the calling domain: its source and artifact, its census record. On a domain
       of its own: the nvrtc call alone, a failure raised as it is. Back here, in batch order: its
       PTX artifacts and its program, or its failure attributed as [compile_group] attributes it --
       here, because attribution prints the exception, and nvrtc's printer (cudajit's) uses
       [Format.str_formatter], which is not domain-safe. The device time is the concurrent phase's
       wall time, timed here: the census is domain-local, and a sum over the overlapping compiles
       would overstate it. *)
    let concurrent ~header :
        (program, string * Nvrtc.compile_to_ptx_result) Kernel_code_cache.concurrent =
      {
        split = compile_split ();
        prepare =
          (fun ~group ~n_groups:_ options idxs ->
            let suffix = ".part" ^ Int.to_string group in
            let source = with_conditional_includes (r.assemble idxs) in
            write_source_artifact ~suffix ~name source;
            Compile_cost.record_kernels ~rendered:0 ~compiled:(List.length idxs);
            let with_debug = Utils.settings.output_debug_files_in_build_directory in
            fun () -> (suffix, nvrtc_compile ~suffix ~name ~options ~with_debug source));
        finish =
          (fun ~group:_ (suffix, ptx) ->
            write_ptx_artifacts ~suffix ~name ~log_header:!header ptx;
            (new_program ptx, String.length (Nvrtc.string_from_ptx ptx)));
        reraise = (fun ~group:_ idxs exn backtrace -> r.attribute idxs exn backtrace);
        phase = Compile_cost.time_device;
      }
    in
    if not enabled then
      (* As before the cache: one program of every kernel, each looked up by its own name. *)
      let log_header = log_header n in
      Stdlib.Mutex.protect kernel_compile_lock (fun () ->
          clear_artifacts ();
          let program, _ =
            compile_group ~log_header ~group:0 ~n_groups:1 (nvrtc_options full_source) all
          in
          (Array.map kernel_names ~f:(fun symbol -> (program, symbol)), r.entries))
    else
      (* Each kernel keyed by its canonical standalone source ([render_batch]'s [key_text]: the
         names it owns renamed, its segment index dropped, gh-ocannl-1525) plus the complete nvrtc
         option list its standalone source, conditional includes applied, compiles under. *)
      let options =
        Array.init n ~f:(fun i -> nvrtc_options (with_conditional_includes (r.assemble [ i ])))
      in
      let keys =
        Array.init n ~f:(fun i -> Kernel_code_cache.key ~parts:(options.(i) @ [ r.key_text i ]))
      in
      let header = ref "" in
      let resolved =
        Kernel_code_cache.resolve kernel_cache ~lock:kernel_compile_lock ~keys ~options
          ~symbols:kernel_names ~always_lock:Utils.settings.output_debug_files_in_build_directory
          ~before_compile:(fun ~n_compiled ~n_groups ->
            header := log_header n_compiled;
            clear_artifacts ?log_header:(if n_groups = 0 then Some !header else None) ())
          ~concurrent:(concurrent ~header)
          ~compile_group:(fun ~group ~n_groups options idxs ->
            compile_group ~log_header:!header ~group ~n_groups options idxs)
          ()
      in
      (resolved, r.entries)

  let%diagn2_sexp compile ~name bindings lowered =
    let programs, entries = compile_kernels ~batch:false ~names:[| name |] bindings [| lowered |] in
    let kparams, name, launch = entries.(0) in
    let code, symbol = programs.(0) in
    { code; symbol; kparams; bindings; name; launch }

  let%diagn2_sexp compile_batch ~names bindings lowereds =
    let programs, kparams_and_names = compile_kernels ~batch:true ~names bindings lowereds in
    { programs; kparams_and_names; bindings }

  (* [program]'s module in [prior_context]'s CUDA context: loaded on the program's first link into
     that context, then shared by every kernel and every routine the program holds there. *)
  let module_of prior_context (program : program) =
    let ctx = ctx_of prior_context in
    Stdlib.Mutex.protect program.modules_lock (fun () ->
        match List.Assoc.find program.modules ~equal:phys_equal ctx with
        | Some run_module -> run_module
        | None ->
            set_ctx ctx;
            let run_module = load_module program.ptx in
            program.modules <- (ctx, run_module) :: program.modules;
            run_module)

  (* gh-ocannl-1773: a launch can be refused device memory ([CUDA_ERROR_OUT_OF_MEMORY] out of
     [cu_launch_kernel], [cu_graph_instantiate_with_flags] or [cu_graph_launch]) although it
     allocates no buffer. The driver backs every kernel's local memory (its [__local_depot]: [Local]
     arrays, spills) for every thread the device can keep resident -- per-thread bytes x threads per
     multiprocessor x multiprocessors, whatever the launch geometry -- and grows that reservation at
     the first launch needing more. Measured on rog-nv's RTX 5070 Ti (46 x 1536 resident threads):
     the unscheduled [schedule_strided_1x1] resnet-block reference, one thread with a 48 KiB depot,
     reserves 3.3 GiB; the driver keeps a grown reservation until the context's stack limit is set
     again, which {!bound_local_memory} now does for such frames (gh-ocannl-1872). Under a
     concurrent GPU batch the reservation is what fails, and it can succeed once a neighbour
     releases memory, so the launch backs off and retries -- unless the reservation exceeds the
     device's total memory, which no wait helps. The driver's own exception is re-raised when the
     back-off gives up: its text is what the sweep's serial-rerun table keys on ([tools/sweep.sh]
     [ENVIRONMENT_REFUSALS]), and [classify_failure] already contains it in a search as a
     [No_device_writes] decline. *)
  let launch_memory_backoff_seconds = [ 0.5; 1.; 2.; 4.; 8. ]
  let launch_memory_retries = Atomic.make 0
  let launch_memory_refusals = Atomic.make 0

  let is_out_of_memory = function
    | Cu.Cuda_error { status; _ } -> (
        match Cu.sexp_of_result status with
        | Sexp.Atom "CUDA_ERROR_OUT_OF_MEMORY" -> true
        | _ -> false)
    | Resource_fault_injection.Simulated_launch_oom _ -> true
    | _ -> false

  type memory_reservation = Depot of int Lazy.t | Scratch of int

  (* Retry one driver call that can refuse memory before submitting work. A plain scratch allocation
     precedes the kernel and has its own retry. For a launch or graph instantiation, the depot is
     the kernel's [CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES], read at link ({!check_linked_kernel}).
     Cleanup and the stack reset stay outside every retry because they can surface a failure after
     successful submission. *)
  let launch_with_memory_backoff ?(verb = "launching") ~(device : device) ~name ~reservation call =
    let artifact = Resource_fault_injection.Routine { name } in
    let rec attempt pauses =
      try
        Resource_fault_injection.hit ~artifact Gpu_launch_before_submit;
        call ()
      with exn when is_out_of_memory exn ->
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        let bytes, detail =
          match reservation with
          | Depot depot ->
              let resident = device.dev.resident_threads in
              let depot = Lazy.force depot in
              let bytes = depot * resident in
              ( bytes,
                Printf.sprintf
                  "its local memory reservation is %d B per thread x %d resident threads = %d B"
                  depot resident bytes )
          | Scratch bytes -> (bytes, Printf.sprintf "its serial scratch request is %d B" bytes)
        in
        let free, total =
          try
            Resource_fault_injection.hit ~artifact Gpu_launch_backoff_before_mem_query;
            Cu.Device.get_free_and_total_mem ()
          with Cu.Cuda_error _ -> (-1, -1)
        in
        let hopeless = total >= 0 && bytes > total in
        let give_up = hopeless || List.is_empty pauses in
        Stdio.eprintf
          "cuda: %s %s was refused device memory (CUDA_ERROR_OUT_OF_MEMORY): %s, with %d of %d B \
           free; %s (gh-ocannl-1773)\n\
           %!"
          verb name detail free total
          (if hopeless then "more than the device holds, so not retried"
           else if give_up then "giving up after the back-off"
           else Printf.sprintf "retrying in %gs" (List.hd_exn pauses));
        if give_up then (
          Atomic.incr launch_memory_refusals;
          Stdlib.Printexc.raise_with_backtrace exn backtrace)
        else (
          Atomic.incr launch_memory_retries;
          Unix.sleepf (List.hd_exn pauses);
          attempt (List.tl_exn pauses))
    in
    attempt launch_memory_backoff_seconds

  (* gh-ocannl-1872: bound the reservation's LIFETIME. The driver grows the context's per-thread
     local memory to the largest frame launched so far and never shrinks it on its own, so one
     launch of a large-frame kernel held [depot x resident threads] for the rest of the process --
     [schedule_strided_1x1]'s one-thread s11d_ref, 48 KiB x 70656 threads = 3.3 GiB on rog-nv, whose
     neighbours' launches then failed. Setting [CU_LIMIT_STACK_SIZE] back to the context's baseline
     releases it. Measured on rog-nv's RTX 5070 Ti (11.8 GB, 70656 resident threads, the 48 KiB
     frame): the free memory returns in full (+3244 MiB), whether the kernel was launched plainly or
     inside a graph whose exec stays alive; the call takes 1.5 ms on an idle device, and BLOCKS
     until the context's preceding work completes; the next launch of the kernel regrows the
     reservation, costing about 4 ms. Setting the limit to its current (grown) value frees nothing.
     So the reset is gated to reservations past a share of device memory -- the s11d_ref class, all
     but serial references -- where a host wait for the kernel and a few milliseconds per launch are
     worth gigabytes returned to every neighbour; ordinary launches stay asynchronous. The frame is
     the driver's own [CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES], JIT spills included. *)
  let local_memory_reset_share = 16
  let local_memory_resets = Atomic.make 0

  (* Graph launches refused device memory, whose exec was dropped for a plain run (see
     [sequence_segments]'s [launch_graph]). *)
  let graph_launch_memory_drops = Atomic.make 0

  let passes_reset_share ~(device : device) ~depot =
    let reservation = depot * device.dev.resident_threads in
    reservation > 0 && reservation > device.dev.total_memory / local_memory_reset_share

  (* While [sequence_segments] stream-captures a routine's segments, the kernel tasks it runs only
     RECORD their launches: they must neither sleep through a back-off nor reset the limit (which
     waits for the context's work) mid-capture. Instead each records its depot here, and the graph
     launch uses their largest for its own back-off and reset. Per domain, since the capture runs
     the tasks on the capturing domain. *)
  let capture_depot : int ref option Stdlib.Domain.DLS.key =
    Stdlib.Domain.DLS.new_key (fun () -> None)

  (* After a successful submission: never inside the back-off's handler, so a failure here (it can
     surface an earlier kernel's asynchronous fault) is never retried as a refused launch, and
     propagates as the driver raised it. The current context is the launch's. *)
  let bound_local_memory ~(device : device) ~depot =
    if passes_reset_share ~device ~depot then (
      Cu.Context.set_limit Cu.Context.STACK_SIZE device.dev.stack_size_baseline;
      Atomic.incr local_memory_resets)

  let reject_link resource ~requested ~limit detail =
    raise
    @@ Schedule_outcome.Cause_at
         ( Schedule_outcome.Backend_link,
           Schedule_outcome.Resource_exceeded { resource; requested; limit = Some limit; detail } )

  (* gh-ocannl-536, gh-ocannl-1530: what the linked kernel can be launched with, asked of the driver
     ([cuFuncGetAttribute]) before the first launch, in the shape of Metal's post-link checks
     (metal_backend.ml, [link_proc]). [Schedule.check_hardware_limits] judged the schedule against
     DEVICE-wide limits; the compiled kernel can be stricter. Typed [Resource_exceeded] causes, so a
     tuner candidate declines rather than ending the search, and a hand-written schedule gets the
     [Utils.User_error] rendering at [Context.compile].

     - [MAX_THREADS_PER_BLOCK] drops below the device width under register pressure, exactly as
     Metal's [maxTotalThreadsPerThreadgroup] does; a wider block would be refused at launch with
     [CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES]. - [SHARED_SIZE_BYTES], the static [__shared__]
     allocation, a backstop against the limit the schedule layer used (the JIT refuses a module over
     the hardware's static limit at load), and the figure the routine's [Compiled_kernels] census
     records. - [LOCAL_SIZE_BYTES], the per-thread local frame ([Local] arrays, spills, callee
     frames), which the driver backs for every thread the device can keep resident whatever the
     launch geometry (gh-ocannl-1773). A frame whose reservation exceeds the device's total memory
     can never launch, so it is declined here instead of reaching the launch back-off's hopeless
     refusal. Returned as well, for the launch's back-off and {!bound_local_memory}. *)
  let check_linked_kernel ~(device : device) ~name ~symbol ~block_threads func =
    let attribute = Cu.Module.get_function_attribute func in
    let max_threads = attribute Cu.Module.MAX_THREADS_PER_BLOCK in
    if block_threads > max_threads then
      reject_link Schedule_outcome.Workgroup_threads ~requested:block_threads ~limit:max_threads
        [%string
          "CUDA: block size %{block_threads#Int} for %{name} exceeds the compiled kernel's \
           CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK %{max_threads#Int}"];
    let static_bytes = attribute Cu.Module.SHARED_SIZE_BYTES in
    Compiled_kernels.record ~kernel:symbol ~static_workgroup_bytes:static_bytes;
    let max_bytes = device.dev.max_shared_memory_per_block in
    if static_bytes > max_bytes then
      reject_link Schedule_outcome.Workgroup_memory ~requested:static_bytes ~limit:max_bytes
        [%string
          "CUDA: compiled kernel %{name} statically allocates %{static_bytes#Int} bytes of shared \
           memory, exceeding the device limit of %{max_bytes#Int} bytes"];
    let local_bytes = attribute Cu.Module.LOCAL_SIZE_BYTES in
    let resident = device.dev.resident_threads in
    (if resident > 0 && local_bytes * resident > device.dev.total_memory then
       let limit = device.dev.total_memory / resident in
       reject_link Schedule_outcome.Thread_scratch ~requested:local_bytes ~limit
         [%string
           "CUDA: kernel %{name} needs %{local_bytes#Int} bytes of local memory per thread, above \
            the %{limit#Int} bytes the device's %{device.dev.total_memory#Int} B can back for its \
            %{resident#Int} resident threads (gh-ocannl-1773)"]);
    local_bytes

  let link_proc ~prior_context ~name ~symbol ~(kparams : (string * kparam_source) list)
      ~(launch : Low_level.launch_dims) ~ctx_buffers lowered_bindings run_module =
    let func = Cu.Module.get_function run_module ~name:symbol in
    let depot =
      Lazy.from_val
        (check_linked_kernel ~device:prior_context.device ~name ~symbol
           ~block_threads:(Low_level.launch_block_threads launch)
           func)
    in
    let device = prior_context.device in
    let stream_name = get_name device in
    (* Pre-resolve slab bases to keep the owning [Deviceptr.t]'s alive for the lifetime of the task
       closure; region views ([Tensor_at]) are non-owning and must not outlive the slab base. *)
    let ctx_bases = Map.map ctx_buffers ~f:(Slab.resolve_pool device) in
    let scratch, params =
      List.partition_map kparams ~f:(function
        | _, Kparam_serial_scratch bytes -> First bytes
        | param -> Second param)
    in
    let scratch =
      match scratch with
      | [] -> None
      | [ bytes ] -> Some bytes
      | _ -> invalid_arg "Cuda_backend.link: multiple serial scratch parameters"
    in
    let%diagn3_sexp work () : unit =
      let log_id = Utils.get_global_run_id () in
      let log_id_prefix = Int.to_string log_id ^ ": " in
      [%log_result
        "Launching",
        name,
        "on",
        stream_name,
        (log_id : int),
        (kparams : (string * kparam_source) list)];
      let module S = Cu.Stream in
      let args : S.kernel_param list =
        (* TODO: should we prohibit or warn about local-only tensors that are in
           prior_context.ctx_buffers? *)
        List.map params ~f:(function
          | _name, Kparam_serial_scratch _ -> assert false
          | _name, Kparam_ptr tn ->
              let loc = Option.value_exn ~here:[%here] @@ Map.find ctx_buffers tn in
              let base = Map.find_exn ctx_bases tn in
              S.Tensor_at (Cu.Deviceptr.offset base ~bytes:loc.offset)
          | _name, Log_file_name -> S.Int log_id
          | _name, Merge_buffer ->
              let loc = Option.value_exn ~here:[%here] !(device.merge_buffer) in
              let base = Slab.resolve_pool device loc in
              S.Tensor_at (Cu.Deviceptr.offset base ~bytes:loc.offset)
          | _name, Static_idx s ->
              let i = Indexing.find_exn lowered_bindings s in
              (* Shared bind-time validation: negativity, range -- inclusive [0, range] for symbolic
                 extents (gh-490), strict [0, range) for indices -- and index width. *)
              Indexing.validate_bound_value ~width64:Utils.settings.large_models s !i;
              S.Int !i
          | _name, (Kparam_pool_slab _ | Kparam_pool_slots _) ->
              Backend_intf.unexpected_pooled_kparam ~backend:"Cuda_backend")
      in
      set_ctx @@ ctx_of prior_context;
      [%log "launching the kernel"];
      (* Stdio.printf "launching %s\n" name; *)
      (* Launch dimensions derived from hardware-annotated loops (axis-types proposal §4);
         all-Serial kernels launch 1x1x1, as before. Static [__shared__] declarations do not use the
         dynamic pool, so [shared_mem_bytes] stays 0. *)
      let submit args () =
        S.launch_kernel func ~grid_dim_x:launch.Low_level.grid.(0)
          ~grid_dim_y:launch.Low_level.grid.(1) ~grid_dim_z:launch.Low_level.grid.(2)
          ~block_dim_x:launch.Low_level.block.(0) ~block_dim_y:launch.Low_level.block.(1)
          ~block_dim_z:launch.Low_level.block.(2) ~shared_mem_bytes:0 device.runner args
      in
      let launch_kernel () =
        let capture = Stdlib.Domain.DLS.get capture_depot in
        let launch args =
          match capture with
          | Some _ -> submit args ()
          | None ->
              launch_with_memory_backoff ~device ~name ~reservation:(Depot depot) (submit args)
        in
        (match scratch with
        | None -> launch args
        | Some size_in_bytes -> (
            (* An allocation and free in the same stream delimit this invocation. During capture
               they become graph nodes, so neither a cached graph nor shared PTX owns writable
               scratch outside an invocation. The free stays outside the launch retry. *)
            let allocate () = S.mem_alloc device.runner ~size_in_bytes in
            let ptr =
              match capture with
              | Some _ -> allocate ()
              | None ->
                  launch_with_memory_backoff ~verb:"allocating scratch for" ~device ~name
                    ~reservation:(Scratch size_in_bytes) allocate
            in
            let scratch_artifact =
              Resource_fault_injection.Scratch_frame
                { device_id = device.device_id; bytes = size_in_bytes }
            in
            let free () =
              S.mem_free device.runner ptr;
              Resource_fault_injection.hit ~artifact:scratch_artifact Cuda_scratch_freed
            in
            (* CUDA submits on the caller's domain. The hooks count successful driver calls,
               including construction of graph nodes, before an injected failure can escape. *)
            match
              Resource_fault_injection.hit ~artifact:scratch_artifact Cuda_scratch_allocated;
              launch (args @ [ S.Tensor ptr ])
            with
            | () -> free ()
            | exception exn ->
                let backtrace = Stdlib.Printexc.get_raw_backtrace () in
                (* A submission can invalidate a capture. Its abort path discards those nodes.
                   [free] runs a fault-injection hook as well as the driver call, so any ordinary
                   failure of it is dropped, keeping the failure being propagated; a process-fatal
                   one propagates in its place (gh-ocannl-2793). *)
                (try free ()
                 with cleanup when not (Schedule_outcome.is_process_fatal cleanup) -> ());
                Stdlib.Printexc.raise_with_backtrace exn backtrace));
        match capture with
        | Some largest -> largest := max !largest (Lazy.force depot)
        | None -> bound_local_memory ~device ~depot:(Lazy.force depot)
      in
      if Utils.debug_log_from_routines () then
        (* The routine's log lines are device-side [printf]: under [debug_log_to_stream_files] the
           window keeps them off stdout even when no caller opened one, draining the device before
           it closes (the debug-only synchronization [await] uses, gh-ocannl-1636). *)
        Utils.routine_log_window
          ~drain:(fun () -> Cu.Context.synchronize ())
          (fun () ->
            Utils.add_log_processor ~prefix:log_id_prefix (fun log_contents ->
                Utils.log_debug_routine_logs ~log_contents ~stream_name);
            launch_kernel ())
      else launch_kernel ();
      [%log "kernel launched"]
    in
    Task.Task
      {
        context_lifetime = (run_module, ctx_bases);
        description = "launches " ^ name ^ " on " ^ stream_name;
        work;
      }

  let%track3_sexp link prior_context (code : code) ctx_buffers =
    let ctx = ctx_of prior_context in
    let run_module = module_of prior_context code.code in
    set_ctx ctx;
    let idx_params = Indexing.bound_symbols code.bindings in
    let lowered_bindings : Indexing.lowered_bindings =
      List.map idx_params ~f:(fun s -> (s, Indexing.fresh_launch_param ()))
    in
    let task =
      link_proc ~prior_context ~name:code.name ~symbol:code.symbol ~kparams:code.kparams
        ~launch:code.launch ~ctx_buffers lowered_bindings run_module
    in
    (lowered_bindings, task)

  let%track3_sexp link_batch prior_context (code_batch : code_batch) ctx_buffers =
    let idx_params = Indexing.bound_symbols code_batch.bindings in
    let lowered_bindings : Indexing.lowered_bindings =
      List.map idx_params ~f:(fun s -> (s, Indexing.fresh_launch_param ()))
    in
    let ctx = ctx_of prior_context in
    (* Each distinct program's module is loaded once per context ([module_of]); every task keeps its
       own kernel's module alive through its [context_lifetime], as before. *)
    let count = Array.length code_batch.kparams_and_names in
    let procs =
      Array.mapi code_batch.kparams_and_names ~f:(fun i (kparams, name, launch) ->
          Resource_fault_injection.hit
            ~artifact:(Routine_segment { routine = name; index = i; count })
            Link_batch_before_segment;
          let program, symbol = code_batch.programs.(i) in
          let run_module = module_of prior_context program in
          set_ctx ctx;
          link_proc ~prior_context ~name ~symbol ~kparams ~launch ~ctx_buffers lowered_bindings
            run_module)
    in
    (lowered_bindings, procs)

  (* gh-ocannl-1445: a graph-captured routine's instantiated graphs, by capture key, in FIFO order
     for eviction. Destroyed when each release unit of the routine's context is released
     ([destroy_graphs], one of its [routine_releases]) and at process exit (below), not only on
     eviction: a cached exec otherwise lived as long as its routine's task, and to the end of the
     process for a routine nobody dropped. *)
  type graph_cache = {
    graphs_device : device;
    routine_name : string;
    uses_merge_buffer : bool;
    cache : (string, Cu.Graph.exec) Hashtbl.t;
    order : string Queue.t;
    mutable undestroyed : (string * Cu.Graph.exec) list;
        (** Execs whose destruction raised, with their capture keys, awaiting the next
            [destroy_graphs] (gh-ocannl-2727). Never replayed, and apart from [cache]: a sibling
            upload fork can recapture the same key while the destruction is in flight, and the
            replacement must not shadow the failed exec. *)
    lock : Stdlib.Mutex.t;
        (** Held by every run of the routine and by [destroy_graphs]: upload forks share their
            context's release hooks and can be released from different domains. *)
  }

  let graph_caches : graph_cache Backend_impl.Weak_registry.t = Backend_impl.Weak_registry.create ()
  let graph_execs_created = Atomic.make 0
  let graph_execs_destroyed = Atomic.make 0

  let live_graph_execs () =
    List.sum
      (module Int)
      (Backend_impl.Weak_registry.live graph_caches)
      ~f:(fun g ->
        Stdlib.Mutex.protect g.lock (fun () -> Hashtbl.length g.cache + List.length g.undestroyed))

  (* Idempotent, and the routine stays runnable: its next run captures afresh. The stream is
     synchronized first, since a cached exec may still have a launch pending on it; the cache and
     [g.undestroyed] are emptied under its lock, and every exec taken out of them is attempted
     outside it, with any exec whose destruction raised moved to [g.undestroyed] so a retry release
     destroys it without double-destroying already-freed handles, and the first failure re-raised.
     Not back into [g.cache] (gh-ocannl-2727): a run on a sibling upload fork can capture under the
     same key meanwhile. *)
  let destroy_graphs g =
    let execs =
      Stdlib.Mutex.protect g.lock (fun () ->
          if Hashtbl.is_empty g.cache && List.is_empty g.undestroyed then []
          else (
            set_ctx g.graphs_device.dev.primary_context;
            Cu.Stream.synchronize g.graphs_device.runner;
            let execs = g.undestroyed @ Hashtbl.to_alist g.cache in
            Hashtbl.clear g.cache;
            Queue.clear g.order;
            g.undestroyed <- [];
            execs))
    in
    let failed = ref [] in
    let destroy_one (key, exec) () =
      try
        Resource_fault_injection.hit
          ~artifact:
            (Graph_capture
               { device_id = g.graphs_device.device_id; routine = g.routine_name; key = Some key })
          Graph_exec_before_destroy;
        Cu.Graph.exec_destroy exec;
        Atomic.incr graph_execs_destroyed
      with exn ->
        let bt = Stdlib.Printexc.get_raw_backtrace () in
        failed := (key, exec) :: !failed;
        Stdlib.Printexc.raise_with_backtrace exn bt
    in
    Exn.protect
      ~f:(fun () -> Backend_impl.attempt_each (List.map execs ~f:destroy_one))
      ~finally:(fun () ->
        if not (List.is_empty !failed) then
          Stdlib.Mutex.protect g.lock (fun () -> g.undestroyed <- g.undestroyed @ List.rev !failed))

  let () =
    Slab.on_invalidate_merge_slab :=
      fun device ->
        Backend_impl.Weak_registry.live graph_caches
        |> List.filter ~f:(fun g -> g.uses_merge_buffer && phys_equal g.graphs_device device)
        |> List.map ~f:(fun g () -> destroy_graphs g)
        |> Backend_impl.attempt_each

  (* gh-ocannl-1048: destroy each opened device's stream at process exit, as HIP does
     (gh-ocannl-1036), under the one [exit_stream_teardown_timeout] bound
     ([Utils.bounded_exit_teardown]): [Cu.Stream.destroy] synchronizes unboundedly, so it is called
     only once [is_ready] says there is nothing to wait for, and a hung device cannot hold the
     process. The device's cached graph execs go first (gh-ocannl-1445): [destroy_graphs]
     synchronizes the stream, which must still be alive then. Registered at module initialization
     for the same reason as HIP's: [at_exit] handlers run most-recent first, so every program
     handler that might still run a routine runs before this. The device records stay in [devices],
     so no finalizer reaches a destroyed stream through [finalize_device], [Cu.Stream.destroy] is
     idempotent (cudajit 0.9.0), and a buffer finalized later still frees: cudajit defers a
     [mem_free] on a destroyed stream to [cuMemFree]. Unlike HIP's, the CUDA driver reports nothing
     when a stream outlives the process, so this is parity, not a leak fix. *)
  let () =
    Stdlib.at_exit (fun () ->
        let devs = open_devices () in
        let outcomes =
          Utils.bounded_exit_teardown
            (List.map devs ~f:(fun (device : device) : Utils.exit_teardown_resource ->
                 {
                   what = [%string "the CUDA stream of device %{device.ordinal#Int}"];
                   is_idle =
                     (fun () ->
                       set_ctx device.dev.primary_context;
                       Cu.Stream.is_ready device.runner);
                   teardown =
                     (fun () ->
                       (* Every cache is attempted, and the stream is destroyed whatever they
                          raise. *)
                       Exn.protect
                         ~f:(fun () ->
                           Backend_impl.Weak_registry.live graph_caches
                           |> List.filter ~f:(fun g -> phys_equal g.graphs_device device)
                           |> List.map ~f:(fun g () -> destroy_graphs g)
                           |> Backend_impl.attempt_each)
                         ~finally:(fun () -> Cu.Stream.destroy device.runner));
                 }))
        in
        (* gh-ocannl-1854: unregister any still-live page-locked host arrays once every CUDA stream
           is drained and destroyed; if one was still busy past [exit_stream_teardown_timeout] (or
           the teardown is disabled), skip unregistration and let the driver reclaim on process exit
           -- a queued copy may still be reading the pages. *)
        if
          (Host_register.stats ()).live_bytes > 0
          && List.for_all outcomes ~f:(function Utils.Torn_down -> true | _ -> false)
        then
          ignore
            (Utils.bounded_exit_teardown
               [
                 {
                   what = "registered CUDA host arrays";
                   is_idle = (fun () -> true);
                   teardown = (fun () -> Host_register.unregister_all ());
                 };
               ]
              : Utils.exit_teardown_outcome list))

  (* One CUDA graph for a fissioned routine's whole segment batch (gh-ocannl-488): stream-capture
     the segment launch loop once per distinct set of launch-time-varying arguments — static-index
     binding values, plus the merge-buffer position when the routine reads it — instantiate, and
     replay with a single cuGraphLaunch per step instead of one cuLaunchKernel per segment. Baking
     kernel arguments into the graph is sound because context buffer bases are pre-resolved at link
     time (tnode pools are never reallocated in place while their routines are live; the merge pool,
     which can be, is part of the key by pointer identity) and every other varying argument is part
     of the key. The same-stream linear dependency chain the capture records is exactly the FIFO
     ordering the per-segment launch loop relies on. Instantiated graphs are retained in a bounded
     FIFO cache, so a training loop cycling through batch-index bindings replays cached graphs from
     the second epoch on. Transparent fallback to per-segment launches: when kernel logging is on
     (the log id is a fresh kernel argument every run), when disabled via [gpu_graph_capture=false],
     or permanently for this routine if the driver rejects capture. *)
  let sequence_segments (context : context) ~name ~(bindings : Indexing.lowered_bindings)
      ~uses_merge_buffer (tasks : Task.t list) : (Task.t * (unit -> unit)) option =
    let use_capture =
      List.length tasks > 1
      && Utils.get_global_flag ~default:true ~arg_name:"gpu_graph_capture"
      && not (Utils.debug_log_from_routines ())
    in
    if not use_capture then None
    else
      let device = context.device in
      let max_cached_graphs = 128 in
      let graphs =
        {
          graphs_device = device;
          routine_name = name;
          uses_merge_buffer;
          cache = Hashtbl.create (module String);
          order = Queue.create ();
          undestroyed = [];
          lock = Stdlib.Mutex.create ();
        }
      in
      Backend_impl.Weak_registry.register graph_caches graphs;
      let cache = graphs.cache and order = graphs.order in
      let broken = ref false in
      let run_plain () = List.iter tasks ~f:Task.run in
      (* The largest local depot of the captured kernels (gh-ocannl-1872): every capture key records
         the same kernels, so one value serves the routine, for the instantiation's back-off and the
         reservation's reset after a graph launch. *)
      let graph_depot = ref 0 in
      let drop_exec_and_run_plain ~key ~message exec =
        Atomic.incr graph_launch_memory_drops;
        Stdio.eprintf
          "cuda: launching the graph of %s was refused device memory (%s): dropping its exec and \
           running its segments plainly this time (gh-ocannl-1872)\n\
           %!"
          name message;
        Cu.Context.set_limit Cu.Context.STACK_SIZE device.dev.stack_size_baseline;
        Hashtbl.remove cache key;
        Queue.filter_inplace order ~f:(fun k -> not (String.equal k key));
        Cu.Stream.synchronize device.runner;
        Cu.Graph.exec_destroy exec;
        Atomic.incr graph_execs_destroyed;
        run_plain ()
      in
      (* A graph launch refused device memory is NEVER retried on its exec (gh-ocannl-1872).
         Measured on rog-nv under a neighbour's hold: after a refused [cuGraphLaunch] of a cached
         exec, the retry was accepted although the memory was still held, and the replay then
         faulted ([CUDA_ERROR_LAUNCH_FAILED], sticky): the driver relaunched without regrowing the
         reservation. So the refusal sets the stack limit back to the baseline, which puts the
         driver's view of the reservation back in step, drops and destroys the exec, and runs the
         segments plainly this time -- where each kernel launch backs off correctly, and a lasting
         refusal surfaces as its own -- and the next run captures afresh. Called under
         [graphs.lock]. *)
      let launch_graph ~key exec =
        let artifact =
          Resource_fault_injection.Graph_capture
            { device_id = device.device_id; routine = name; key = Some key }
        in
        match
          Resource_fault_injection.hit ~artifact Graph_capture_replay;
          Cu.Graph.launch exec device.runner
        with
        | () -> bound_local_memory ~device ~depot:!graph_depot
        | exception (Cu.Cuda_error { message; _ } as exn) when is_out_of_memory exn ->
            drop_exec_and_run_plain ~key ~message exec
        | exception Resource_fault_injection.Simulated_graph_replay_oom message ->
            drop_exec_and_run_plain ~key ~message exec
      in
      let current_key () =
        let idx = List.map bindings ~f:(fun (_, r) -> Int.to_string !r) in
        let merge =
          if not uses_merge_buffer then []
          else
            match !(device.merge_buffer) with
            | Some loc ->
                [ Cu.Deviceptr.string_of (Slab.resolve_pool device loc); Int.to_string loc.offset ]
            | None -> [ "no-merge" ]
        in
        String.concat ~sep:";" (idx @ merge)
      in
      let capture ~key () =
        let artifact =
          Resource_fault_injection.Graph_capture
            { device_id = device.device_id; routine = name; key = Some key }
        in
        (* RELAXED, not THREAD_LOCAL: GC finalizers (module unloads, buffer frees of dead handles)
           can fire at any allocation point on the capturing thread, and stricter modes make the
           driver reject such "potentially unsafe" calls mid-capture — with the exception then
           escaping [Gc.finalise] at an arbitrary program point. The finalizers only release dead
           handles, so they are genuinely safe to run concurrently with capture. *)
        Resource_fault_injection.hit ~artifact Graph_capture_begin;
        Cu.Graph.begin_capture ~mode:Cu.Graph.RELAXED device.runner;
        let graph =
          try
            let largest = ref 0 in
            let prior = Stdlib.Domain.DLS.get capture_depot in
            Stdlib.Domain.DLS.set capture_depot (Some largest);
            Exn.protect
              ~f:(fun () ->
                Resource_fault_injection.hit ~artifact Graph_capture_launch;
                run_plain ())
              ~finally:(fun () -> Stdlib.Domain.DLS.set capture_depot prior);
            graph_depot := max !graph_depot !largest;
            Resource_fault_injection.hit ~artifact Graph_capture_end;
            Cu.Graph.end_capture device.runner
          with exn ->
            (* Terminate the capture before propagating, else the stream stays in capture mode. *)
            (try Cu.Graph.destroy (Cu.Graph.end_capture device.runner) with Cu.Cuda_error _ -> ());
            raise exn
        in
        (* Instantiation is where a graph's kernels first reserve their local memory (measured on
           rog-nv: a hopeless frame is refused by [cu_graph_instantiate_with_flags], not by the
           launch), so it gets the launch's back-off too. *)
        Exn.protect
          ~f:(fun () ->
            Resource_fault_injection.hit ~artifact Graph_capture_instantiate;
            launch_with_memory_backoff ~verb:"instantiating" ~device ~name:("the graph of " ^ name)
              ~reservation:(Depot (lazy !graph_depot))
              (fun () -> Cu.Graph.instantiate graph))
          ~finally:(fun () -> Cu.Graph.destroy graph)
      in
      Some
        ( Task.Task
            {
              (* Holding [graphs] here keeps the registry's weak pointer alive exactly as long as
                 the routine's schedule. *)
              context_lifetime = (tasks, graphs);
              description = "graph-captured segments of " ^ name ^ " on " ^ get_name device;
              work =
                (fun () ->
                  if !broken then run_plain ()
                  else
                    Stdlib.Mutex.protect graphs.lock (fun () ->
                        set_ctx @@ ctx_of context;
                        let key = current_key () in
                        match Hashtbl.find cache key with
                        | Some exec -> launch_graph ~key exec
                        | None -> (
                            match capture ~key () with
                            | exec ->
                                Atomic.incr graph_execs_created;
                                if Queue.length order >= max_cached_graphs then (
                                  let victim = Queue.dequeue_exn order in
                                  (* The evicted exec may still have a pending launch on the
                                     stream. *)
                                  Cu.Stream.synchronize device.runner;
                                  Cu.Graph.exec_destroy (Hashtbl.find_exn cache victim);
                                  Atomic.incr graph_execs_destroyed;
                                  Hashtbl.remove cache victim);
                                Hashtbl.set cache ~key ~data:exec;
                                Queue.enqueue order key;
                                launch_graph ~key exec
                            | exception (Cu.Cuda_error { message; _ } as exn)
                              when is_out_of_memory exn ->
                                (* Refused device memory after the back-off, which says nothing
                                   about capture: run the segments plainly this time, where a
                                   lasting refusal surfaces as the kernel launch's own, and capture
                                   again on the next run (gh-ocannl-1872). *)
                                Stdio.eprintf
                                  "ocannl: the CUDA graph of routine %s was refused device memory \
                                   (%s); running its segments plainly this time\n\
                                   %!"
                                  name message;
                                run_plain ()
                            | exception
                                (( Resource_fault_injection.Simulated_capture_error _
                                 | Cu.Cuda_error _ ) as exn) ->
                                (* E.g. capture unsupported on this driver: fall back to per-segment
                                   launches for this routine (same-stream FIFO supplies the segment
                                   ordering), and re-run outside capture so a genuine launch failure
                                   surfaces on the plain path. Both real driver errors and simulated
                                   fault-injection errors flow through this single handler. *)
                                let reason =
                                  match exn with
                                  | Resource_fault_injection.Simulated_capture_error msg -> msg
                                  | Cu.Cuda_error { status; message } ->
                                      Printf.sprintf "%s: %s" message
                                        (Sexp.to_string_hum @@ Cu.sexp_of_result status)
                                  | _ -> assert false
                                in
                                broken := true;
                                Stdio.eprintf
                                  "ocannl: disabling CUDA graph capture for routine %s (%s)\n%!"
                                  name reason;
                                run_plain ())));
            },
          fun () -> destroy_graphs graphs )

  (* The stream-ordered allocator's and the graph allocator's reserved backing, summed over the
     devices ([Cu.Mem_pool], [Cu.Graph.get_mem_attribute]). Graph allocation nodes have a separate
     allocator from the stream pool. A device whose query fails makes the total ["unavailable"], so
     the diagnostics stay readable on drivers that lack the accounting. *)
  module Async_memory_debug = struct
    let stream_reserved device =
      Cu.Mem_pool.get_attribute (Cu.Mem_pool.get_current device) Cu.Mem_pool.RESERVED_MEM_CURRENT

    let graph_reserved device = Cu.Graph.get_mem_attribute device Cu.Graph.RESERVED_MEM_CURRENT

    (* [None] for a driver that cannot answer; an interrupt during the queries propagates
       (gh-ocannl-2793). *)
    let total query =
      match
        List.init (num_devices ()) ~f:(fun ordinal -> query (Cu.Device.get ~ordinal))
        |> List.fold ~init:Unsigned.UInt64.zero ~f:Unsigned.UInt64.add
      with
      | bytes -> Some bytes
      | exception Cu.Cuda_error _ -> None

    let field name query =
      ( name,
        Sexp.Atom
          (match total query with
          | Some bytes -> Unsigned.UInt64.to_string bytes
          | None -> "unavailable") )
  end

  let get_global_debug_info () =
    let hp = Host_register.stats () in
    let eligible_devices =
      List.count (open_devices ()) ~f:(fun (d : device) -> d.dev.host_register_eligible)
    in
    Sexp.message "cuda_global_debug"
      [
        ("live_streams", [%sexp_of: int] @@ Cu.Stream.get_total_live_streams ());
        ("live_graph_execs", [%sexp_of: int] @@ live_graph_execs ());
        ("graph_execs_created", [%sexp_of: int] @@ Atomic.get graph_execs_created);
        ("graph_execs_destroyed", [%sexp_of: int] @@ Atomic.get graph_execs_destroyed);
        ("events_recorded", [%sexp_of: int] @@ Atomic.get events_recorded);
        (* gh-ocannl-1773: launches refused device memory, retried and given up on. *)
        ("launch_memory_retries", [%sexp_of: int] @@ Atomic.get launch_memory_retries);
        ("launch_memory_refusals", [%sexp_of: int] @@ Atomic.get launch_memory_refusals);
        (* gh-ocannl-1872: local-memory reservations released after a gated launch. *)
        ("local_memory_resets", [%sexp_of: int] @@ Atomic.get local_memory_resets);
        (* The gate's denominator: a reservation past [total memory / this] is reset. Reported so
           tests size their frames from it rather than restating it. *)
        ("local_memory_reset_share", [%sexp_of: int] local_memory_reset_share);
        ( "serial_device_scratch_budget",
          [%sexp_of: int] (Option.value (serial_scratch_budget ()) ~default:0) );
        ("graph_launch_memory_drops", [%sexp_of: int] @@ Atomic.get graph_launch_memory_drops);
        (* gh-ocannl-1854: automatic page-locking of recurring host arrays. *)
        ("host_registrations", [%sexp_of: int] hp.registered);
        ("host_unregistrations", [%sexp_of: int] hp.unregistered);
        ("host_register_declined", [%sexp_of: int] hp.declined);
        ("host_unregister_failures", [%sexp_of: int] hp.unregister_failures);
        ("live_host_registered_bytes", [%sexp_of: int] hp.live_bytes);
        ("host_register_eligible_devices", [%sexp_of: int] eligible_devices);
        Async_memory_debug.field "stream_pool_reserved_bytes" Async_memory_debug.stream_reserved;
        Async_memory_debug.field "graph_pool_reserved_bytes" Async_memory_debug.graph_reserved;
      ]

  let static_properties () =
    let device_properties =
      Array.init (num_devices ()) ~f:(fun ordinal ->
          let dev = Cu.Device.get ~ordinal in
          let attributes = Cu.Device.get_attributes dev in
          let props =
            [
              ("device_name", Sexp.Atom attributes.name);
              ("device_ordinal", [%sexp_of: int] ordinal);
              ("multiprocessor_count", [%sexp_of: int] attributes.multiprocessor_count);
              ("clock_rate", [%sexp_of: int] attributes.clock_rate);
              ("async_engine_count", [%sexp_of: int] attributes.async_engine_count);
              ("compute_capability_major", [%sexp_of: int] attributes.compute_capability_major);
              ("compute_capability_minor", [%sexp_of: int] attributes.compute_capability_minor);
              ("max_threads_per_block", [%sexp_of: int] attributes.max_threads_per_block);
              (* The launch-dimension limits the schedule layer gates against, mirroring the HIP
                 dump: [max_block_dim] bounds a workgroup per-dimension beyond the
                 [max_threads_per_block] product (gh-ocannl-679), and [max_grid_dim] is the device's
                 reading of what [hardware_limits.max_grid_yz] asserts architecturally. Surfaced so
                 a run on hardware can read back what the gates compare against --
                 [bin/device_props.ml] prints exactly this (gh-ocannl-684). *)
              ( "max_block_dim",
                [%sexp_of: int * int * int]
                  ( attributes.max_block_dim_x,
                    attributes.max_block_dim_y,
                    attributes.max_block_dim_z ) );
              ( "max_grid_dim",
                [%sexp_of: int * int * int]
                  (attributes.max_grid_dim_x, attributes.max_grid_dim_y, attributes.max_grid_dim_z)
              );
              ("unified_addressing", [%sexp_of: bool] attributes.unified_addressing);
              (* The memory model, as HIP's dump states it: an integrated part (a Jetson, a GB10)
                 shares host DRAM, a discrete one has its own. gh1133_cells.sh's kprof step states
                 it for every traced cell from here (gh-ocannl-1444). *)
              ("integrated", [%sexp_of: bool] attributes.integrated);
            ]
          in
          Sexp.message "device" props)
    in
    Sexp.List (Sexp.Atom "cuda_devices" :: Array.to_list device_properties)

  (* Conservative per-workgroup device limits for the schedule layer (schedule-ir-optops §6):
     minimum across devices, so code compiled once is valid wherever it links. *)
  (* Memoized behind [lazy]: driver init and device enumeration must not run at backend-module
     initialization ([num_devices] forces [ensure_initialized]). *)
  let timing_identity (device : device) =
    try
      let attributes = Cu.Device.get_attributes device.dev.dev in
      Some
        {
          Backend_intf.device_signature =
            Sexp.to_string
              (Sexp.message "device_capabilities"
                 [
                   ("name", Sexp.Atom attributes.name);
                   ( "compute_capability",
                     [%sexp_of: int * int]
                       (attributes.compute_capability_major, attributes.compute_capability_minor) );
                   ("multiprocessor_count", [%sexp_of: int] attributes.multiprocessor_count);
                   ("clock_rate", [%sexp_of: int] attributes.clock_rate);
                   ("memory_clock_rate", [%sexp_of: int] attributes.memory_clock_rate);
                   ("global_memory_bus_width", [%sexp_of: int] attributes.global_memory_bus_width);
                   ("l2_cache_size", [%sexp_of: int] attributes.l2_cache_size);
                   ("max_threads_per_block", [%sexp_of: int] attributes.max_threads_per_block);
                   ( "max_threads_per_multiprocessor",
                     [%sexp_of: int] attributes.max_threads_per_multiprocessor );
                   ( "max_shared_memory_per_block",
                     [%sexp_of: int] attributes.max_shared_memory_per_block );
                   ( "max_shared_memory_per_multiprocessor",
                     [%sexp_of: int] attributes.max_shared_memory_per_multiprocessor );
                   ("max_registers_per_block", [%sexp_of: int] attributes.max_registers_per_block);
                   ( "max_registers_per_multiprocessor",
                     [%sexp_of: int] attributes.max_registers_per_multiprocessor );
                   ("warp_size", [%sexp_of: int] attributes.warp_size);
                 ]);
          toolchain_signature = timing_toolchain ();
        }
    with Cu.Cuda_error _ -> None

  let hardware_limits =
    let limits =
      lazy
        (let attrs =
           Array.init (num_devices ()) ~f:(fun ordinal ->
               Cu.Device.get_attributes (Cu.Device.get ~ordinal))
         in
         let min_over f = Array.map attrs ~f |> Array.min_elt ~compare:Int.compare in
         (* The warp: the shuffles' width and the issue group the launch fill counts lanes in. *)
         let warp = 32 in
         let mma_peaks = Cuda_mma.mma_peaks ~cc:(min_compute_capability ()) in
         {
           Backend_intf.max_threads_per_workgroup =
             min_over (fun (a : Cu.Device.attributes) -> a.max_threads_per_block);
           max_workgroup_memory_bytes =
             min_over (fun (a : Cu.Device.attributes) -> a.max_shared_memory_per_block);
           (* Keep each device's SM residency tuple intact (gh-ocannl-2518): cross-device minima can
              hide a residency drop on a higher-capacity device (e.g. A100 beside an RTX). *)
           workgroup_residency =
             Array.to_list attrs
             |> List.filter_map ~f:(fun (a : Cu.Device.attributes) ->
                 if
                   a.multiprocessor_count > 0
                   && a.max_threads_per_multiprocessor > 0
                   && a.max_shared_memory_per_multiprocessor > 0
                 then
                   Some
                     {
                       Backend_intf.mp_count = a.multiprocessor_count;
                       mp_integrated = a.integrated;
                       mp_max_threads = a.max_threads_per_multiprocessor;
                       mp_max_blocks =
                         (if a.max_blocks_per_multiprocessor > 0 then
                            Some a.max_blocks_per_multiprocessor
                          else None);
                       mp_warp_size = (if a.warp_size > 0 then Some a.warp_size else None);
                       mp_workgroup_memory_bytes = a.max_shared_memory_per_multiprocessor;
                       mp_workgroup_memory_reserve_bytes =
                         Int.max 0 a.reserved_shared_memory_per_block;
                     }
                 else None)
             |> List.dedup_and_sort ~compare:Backend_intf.compare_mp_residency_limits;
           (* gh-ocannl-1341: on the RTX 5070 Ti Laptop, NVRTC 13.5 and the driver JIT accepted
              two-block kernels through 1 MiB per thread, past the documented 512 KiB. No compiler
              refusal to predict here. [check_linked_kernel] compares the actual frame, spills
              included, with total memory / resident threads (175593 B there). *)
           max_thread_private_bytes = None;
           (* Per-dimension workgroup caps (gh-ocannl-679). Queried rather than asserted from the
              Compute Capability tables (where they are (1024, 1024, 64) from cc 2.0 up) because the
              driver answers per device and the fold below shows the query costs nothing extra. The
              [.z] entry is the point of the field: at 64 it sits 16x below [max_threads_per_block],
              so a 2 x 2 x 128 workgroup has a legal 512-thread product and is still an invalid
              launch configuration. *)
           max_workgroup_dims =
             (match
                ( min_over (fun (a : Cu.Device.attributes) -> a.max_block_dim_x),
                  min_over (fun (a : Cu.Device.attributes) -> a.max_block_dim_y),
                  min_over (fun (a : Cu.Device.attributes) -> a.max_block_dim_z) )
              with
             | Some x, Some y, Some z -> Some (x, y, z)
             (* No devices: [min_over] is [None] on all three, and an empty machine advertises no
                cap rather than a spurious one. *)
             | _ -> None);
           (* CUDA's gridDim.y and gridDim.z cap is 65535 on every architecture (the Compute
              Capability tables), unlike the per-device limits queried above — a constant, not an
              attribute. gridDim.x is 2^31-1 and needs no gate. *)
           max_bound_pools = None;
           max_grid_yz = Some 65535;
           (* Tensor cores: the descriptor of the attached devices' minimum compute capability, from
              [Cuda_mma.capability], whose cutoffs are tested against the arm floors of the hooks
              below on both sides of each one (gh-ocannl-1214). *)
           mma = Cuda_mma.capability ~cc:(min_compute_capability ());
           simd_vector = Ir.Vector_file.none;
           native_fp16_arithmetic = false;
           simdgroup_width = Some warp;
           (* gh-ocannl-1124: measured true on the RTX of rog-nv; see the field. *)
           lane_scalar_recompute_cheap = true;
           (* gh-ocannl-1168, gh-ocannl-1256: measured on the RTX of rog-nv -- heads of 64 and 128
              on the cross-simdgroup all-reduce train 16-63% faster; see the field. *)
           lane_all_reduce_simdgroups = 4;
           (* gh-ocannl-1194: the tuned f32 transformer loses with the block fold on the measured
              RTX, while the two-pass rewrite keeps the tf32 gain. Keep unmeasured CUDA devices
              conservative too; an explicit block size still requests the fold. *)
           online_softmax_auto_block = 0;
           worker_pool_tag = None;
           (* Filled fresh by the accessor below, not here: both inputs are process-mutable
              ([Train.CDSL.enable_all_debugs] flips the debug settings at any point), and this
              record is memoized (Codex P1 on PR #337). *)
           codegen_tag = None;
           (* Advisory roofline envelope (gh-ocannl-491): documented rough constants for the sm_70+
              class. Flops: RTX-30/40 mid-range ~15 fp32 TFLOP/s — the model only ranks, so a
              class-typical number suffices. Bandwidth is a class CEILING per the [hardware_limits]
              contract (gh-ocannl-578): an RTX 4090 already sustains ~1 TB/s (above the previous
              4.5e11) and HBM3e datacenter parts reach ~8 TB/s. Per-device queries (SM count x
              clock, memory clock x bus width) remain calibration follow-up work. *)
           peak_flops = Some 1.5e13;
           peak_memory_bandwidth = Some 8.0e12;
           (* gh-ocannl-1253: the ranking score's two tiers and residency, read only by the untimed
              choosers (Untimed, outside the schedule-cache key). Residency is queried --
              multiprocessors times resident threads per multiprocessor, minimum over devices. The
              capacity and the cache bandwidth come from benchmarks/gh1253_cells.sh on the RTX 5070
              Ti of rog-nv (2026-10-19, 84b727ea): the untiled weight gradient's requested rate
              stays on a 1.8 TB/s cache plateau up to a 4.6 GB working set and is still at 1.26 TB/s
              at 9.3 GB, falling towards the 582 GB/s DRAM rate by 18.6 GB (1.04 TB/s there, at the
              split threshold); the fit put the capacity near 13 GB. *)
           cache_capacity_bytes = Some (12 * 1024 * 1024 * 1024);
           cache_bandwidth = Some 1.8e12;
           (* gh-ocannl-1442: the ranking score's own rates, below the envelope's ceilings, from
              benchmarks/gh1253_cells.sh on the RTX 5070 Ti of rog-nv (2026-10-21, 46d84231): the
              STREAM triad's 603 GB/s, and the seeded register-blocktiled sketch's 3.44e12 scalar
              operations/s (its 512 x 512 sweep), which predicted the seeded weight gradient at b1,
              b8 and b256 within 0.87-1.17x. One device's rates for the class, like the cache tier's
              above: override per machine with model_dram_bandwidth / model_issue_rate. *)
           issue_rate = Some 3.4e12;
           dram_bandwidth = Some 6.0e11;
           (* gh-ocannl-1495: the tile-MMA rate and the device-gather rate, fitted
              (benchmarks/gh1442_agreement.py --fit-mma) on the gh-ocannl-1190 fp8 site
              (8192x32x4096, inline-PTX m16n8k32, f32 accumulator) on rog-nv's RTX 5070 Ti, timed by
              benchmarks/gh1253_cells.sh (2026-10-21, 46d84231): the four staged tensorized leaves'
              geometric-mean rate (1.37e13 operations/s, under the 1.5e13 ceiling), and the per-lane
              device gathers (2.93e10/s) that make the two unstaged leaves' excess over it
              (predicted 0.372 and 0.534 ms, measured 0.373 and 0.532). One device and one format
              for the class, overridable by model_mma_rate / model_device_gather_rate. *)
           mma_rate = Some 1.37e13;
           device_gather_rate = Some 2.93e10;
           max_resident_threads =
             min_over (fun (a : Cu.Device.attributes) ->
                 a.multiprocessor_count * a.max_threads_per_multiprocessor);
           (* gh-ocannl-1479: the launch fill -- the multiprocessor count, queried, and the threads
              per multiprocessor at which scalar issue saturates, fitted by
              tools/calibrate_issue_rate.exe's launch sweep on rog-nv's RTX 5070 Ti Laptop GPU (46
              multiprocessors; 2026-10-25, ffeac5f8). The 512 x 512 calibration kernel launches
              16384 threads, full under it, so issue_rate above needs no normalization. One device's
              constant for the class, overridable by model_fill_threads. *)
           multiprocessors = min_over (fun (a : Cu.Device.attributes) -> a.multiprocessor_count);
           fill_threads = Some 256;
           (* gh-ocannl-1639: the launch fill's ILP cap stays unset (the thread-only fill). Fitted
              rank-only on rog's RTX 5070 Ti against gh-1821's five gh-1479 cells (EXPLAIN_ONLY,
              FILL_CHAINS=1..16, 65a02428; L=1 reproduces that window's shipped ranks exactly): no
              cap above 1 raised any cell's pairwise agreement or moved an admitted+coalesced
              argmin, and 16 lowered outproj b8's (84.9% -> 83.3%). The cap does fit the
              under-filled 2x2/4x4 pairs at equal block tile -- mean |log(model/measured)| over 21
              pairs 0.54 at L=1, 0.37 at 8, 0.31 at 12 -- but those leaves sit far from every
              argmin, so it changes no ranking decision; set it with evidence from a site where an
              under-filled one-accumulator candidate competes near the argmin. *)
           fill_chains = None;
           (* gh-ocannl-1600: the memory-transaction rate, fitted (benchmarks/gh1600_txn_fit.py) on
              the gh-ocannl-1479 cells on rog-nv's RTX 5070 Ti (2026-10-26, 630016bd): once a lane's
              innermost run counts as one footprint (L1 serves it), the qkv and outproj kernels
              carry no excess, and only the weight gradient's transposed operand does; agreement
              there rises 50.0 -> 58.3% over 7.9e11-1.6e12, everywhere else unchanged. Since the
              count takes a block's lane groups together (after gh-ocannl-1661's partitioned copies,
              whose sibling warps read the halves of the same sectors), no candidate at those cells
              carries excess, so the rate is inert there; it stays as fitted. No coalesced layouts
              here regardless: no occupancy capacity (below). Overridable by
              model_transaction_rate. *)
           transaction_rate = Some 1.0e12;
           device_wavefronts =
             Backend_intf.device_wavefronts_of_warp_sizes
               (Array.to_list attrs |> List.map ~f:(fun (a : Cu.Device.attributes) -> a.warp_size));
           (* gh-ocannl-1600: no occupancy capacity. At the gh-ocannl-1479 outproj cells on rog the
              physical 100 KiB per SM leaves the deep-K coalesced argmin 1.23x slower, and at b8 (64
              blocks over 46 SMs) residency does not bind at all. With the staged-copy term below it
              still hurts (gh-ocannl-1821: outproj b256 then picks a 64x64x32 coal-k tile 1.21x
              slower than the fastest leaf), so the coalesced layouts enter model_default through
              the copy rate instead. Overridable by model_workgroup_bytes_per_multiprocessor. *)
           workgroup_bytes_per_multiprocessor = None;
           (* gh-ocannl-1821: the staged-copy rate, fitted on the gh-ocannl-1479 cells' timings on
              rog-nv's RTX 5070 Ti (gh-ocannl-1600's M1 window, b36a8d66, five replicates per leaf;
              benchmarks/gh1821_geometry_fit.py) together with the launch tail it switches on: the
              copies' volume orders the 64-, 32- and 16-wide staged block tiles as measured
              (within-cell R^2 0.71 alone, against 0.007 for the k-step count), and the tail keeps
              the b8 cells -- 64 blocks of a 64-wide tile over 46 SMs -- on the 32-wide tiles that
              measured faster there. Under both, the admitted+coalesced argmin is the fastest leaf
              at outproj and qkv b256 (against 1.48x and 1.24x slower) and an uncoalesced leaf at
              b8, agreement rising at every cell; any rate in 5e11-8e12 B/s does the same. One
              device's constant for the class, over issue_rate above (refit both together); read by
              model_default's ranking, not the auto seeding gate. Overridable by
              model_staged_copy_rate. *)
           staged_copy_rate = Some 1.0e12;
           (* gh-ocannl-2280: unset on CUDA -- guarded 64x64x8/4x4 leaves run faster on rog (L2
              traffic dominates, gh-ocannl-1821). Overridable by model_staged_idle_rate. *)
           staged_idle_rate = None;
           (* gh-ocannl-2262: the register-reuse rate and the fill in warps, fitted together on the
              gh-ocannl-1479 cells' timings on rog-nv's RTX 5070 Ti (gh-ocannl-1821's window rows,
              re-scored by EXPLAIN_ONLY listings; benchmarks/gh1600_txn_fit.py --shared-rate). At
              one block tile the 2x2 and 4x4 register tiles tied; measured, the 2x2/4x4 ratio is
              1.16-1.28 at 32x32 (256 against 64 threads) and 0.50-0.53 at 16x16 (64 against 16):
              the two terms put it at 1.24 and 0.59. No argmin of the five cells moves, agreement
              rises at every cell (mean 81% -> 96%) across 1.3e12-3.2e12 loads/s, about half the
              shared memory's 5.5e12 cells/s. Within that plateau the rate is where the saturated
              pairs' ratios fit best (mean |log error| 0.08 at 2.5e12, 0.12 at its log-midpoint
              2e12; the minimum, 0.06 at 4e12, is past the plateau). staged_copy_rate's plateau
              beside it (5e11-6.3e12 B/s) keeps 1e12. Overridable by model_shared_load_rate and
              model_fill_lane_width. *)
           shared_load_rate = Some 2.5e12;
           fill_lane_width = Some warp;
           (* gh-ocannl-2516: explicit workgroup-barrier rate, fitted on the exclusive gh-1479
              window on rog-nv's RTX 5070 Ti (benchmarks/gh1600_txn_fit.py --barrier-rate sweep)
              beside the shared-memory saturation occupancy cap. Separates 64x64x64/4x4 bgrid coal-k
              (4.2e6 thread-barriers, 0.442 ms) from guard-free 64x64x8/4x4 bgrid (3.39e7
              thread-barriers, 0.558 ms) at outproj b256 and raises agreement across qkv b256 (93.1
              -> 96.1%), outproj b8 (84.5 -> 92.0%), and outproj b256 (83.0 -> 93.3%). Overridable
              by model_barrier_rate. *)
           barrier_rate = Some 1.5e11;
           (* gh-ocannl-1092: advisory per-format dense tensor-core peaks (reporting-only, never
              feeds autotune ranking or bound pruning), gated by attached devices' minimum compute
              capability via [Cuda_mma.mma_peaks]. *)
           mma_peak_f16 = mma_peaks.f16;
           mma_peak_bf16 = mma_peaks.bf16;
           mma_peak_tf32 = mma_peaks.tf32;
           mma_peak_fp8 = mma_peaks.fp8;
           mma_uses_scalar_peak = false;
         })
    in
    (* gh-ocannl-572: the kernel source is a function of the lowered code, the device capabilities
       and the numerics policy, all covered by the record itself — but two dispatch- and
       compilation-mechanics regimes are not. Graph capture fires only for multi-segment routines
       and only without routine logging, so it changes a fissioned candidate's launch overhead
       relative to a whole-routine one, and a crown from one regime is not evidence about the other;
       runtime debug switches this compiler to debug compilation, which no other backend's does.
       Both are the EFFECTIVE predicates and both are recomputed per call, since the settings behind
       them are mutable within a process (Codex P1/P2 on PR #337). *)
    let codegen_tag = Cuda_like_config.Cuda.codegen_tag in
    fun () -> { (Lazy.force limits) with Backend_intf.codegen_tag = Some (codegen_tag ()) }

  (* {2 Failure classification (gh-ocannl-536)}

     A driver error code is the only evidence a launch or sync failure leaves, and only this backend
     can read it: [Cu.Cuda_error] and [Nvrtc.Nvrtc_error] are opaque to the common policy, which
     therefore treats every one of them as unclassified — fatal at [Launch]/[Sync] regardless of
     [strict_failure_classification], since {!Ir.Schedule_outcome.classify_raw} only softens
     compile-side phases. One candidate the driver refuses ends the whole search, and takes the
     measurements already collected with it.

     Two axes, per {!Ir.Schedule_outcome}: attribution (is this candidate at fault) and damage (what
     the device may have written). CUDA splits cleanly on the second, and that split is why this is
     worth writing:

     - Statuses the driver returns {e before any thread runs} — a launch configuration refused, an
     allocation denied, a module that will not load — are [No_device_writes]. The tuner withdraws
     the routine's execution claim and keeps searching. This is the containment win, and on this
     backend it is the whole of it: [CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES], the status a
     register-heavy or over-wide candidate actually gets, is non-sticky and write-free. - The fault
     family (illegal address, misaligned address, device-side assert, watchdog timeout) is
     asynchronous: the kernel was running, whatever it wrote before faulting stays written, and the
     CUDA context is left sticky — every later call in it fails with the same code. These are
     [Writes_may_have_occurred]: the tuner counts the decline, then escalates and poisons the
     lineage. Classifying them does not make them survivable — nothing recovers a sticky context
     (device recovery after a launch failure is unbuilt) — but it puts the driver's own verdict in
     the report instead of an opaque [Cuda_error], and states the damage rather than leaving it to
     the phase default.

     Everything else stays [None], deliberately. An environment or toolchain fault (no JIT compiler,
     PTX newer than the driver, no binary for this GPU, an unavailable device) fails every candidate
     identically; absorbing it as a decline would turn a broken installation into a silent "nothing
     worked" report instead of an error. Same for a bare [CUDA_ERROR_INVALID_VALUE] outside
     [Launch], where it means API misuse rather than a rejected launch geometry.

     {3 The pre-launch launchability validator}

     The other half of gh-ocannl-536 for this backend is the post-link check in the shape of
     Metal's, {!check_linked_kernel}: it asks the {e compiled} kernel ([cuFuncGetAttribute] through
     cudajit's [Cu.Module.get_function_attribute]) what it can be launched with, before launching
     it, and declines with a typed [Resource_exceeded] whose [requested]/[limit] are the driver's
     own figures. Note what it does and does not buy on CUDA: a better message and a populated
     cause, not more containment, because the conditions it predicts are already contained here. The
     statuses below carry no such figures, so (per the proposal's rule, a cause that cannot populate
     those fields is [Backend_rejected] rather than a [Resource_exceeded] with invented numbers)
     every case below is [Backend_rejected]. *)

  let status_name sexp_of status =
    match sexp_of status with Sexp.Atom name -> name | sexp -> Sexp.to_string sexp

  let classify_failure phase exn =
    let reject ~stage ~severity ~execution_effect detail =
      Some
        {
          Schedule_outcome.phase;
          cause = Schedule_outcome.Backend_rejected { backend = name; stage; severity; detail };
          execution_effect;
        }
    in
    match exn with
    | Cu.Cuda_error { status; message } -> (
        let stage = status_name Cu.sexp_of_result status in
        let detail = [%string "CUDA driver: %{stage} raised by %{message}"] in
        match stage with
        (* Refused before execution, context left usable: the block's register x width or static
           shared-memory demand exceeds what an SM can give this kernel; the cluster or cooperative
           launch shape is out of range; a device allocation was denied. *)
        | "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES" | "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE"
        | "CUDA_ERROR_INVALID_CLUSTER_SIZE" | "CUDA_ERROR_OUT_OF_MEMORY" ->
            reject ~stage ~severity:Schedule_outcome.Expected
              ~execution_effect:Schedule_outcome.No_device_writes detail
        (* Only informative where the driver is validating a launch geometry we chose. *)
        | "CUDA_ERROR_INVALID_VALUE" when Schedule_outcome.equal_phase phase Schedule_outcome.Launch
          ->
            reject ~stage ~severity:Schedule_outcome.Expected
              ~execution_effect:Schedule_outcome.No_device_writes detail
        (* Our PTX, rejected by the driver's JIT before anything ran: a codegen bug, not the user's
           and not the environment's. Counted and logged even though the search survives it. *)
        | "CUDA_ERROR_INVALID_PTX" | "CUDA_ERROR_INVALID_SOURCE" | "CUDA_ERROR_INVALID_IMAGE" ->
            reject ~stage ~severity:Schedule_outcome.Compiler_bug
              ~execution_effect:Schedule_outcome.No_device_writes detail
        (* Asynchronous device faults: partial writes, sticky context. *)
        | "CUDA_ERROR_ILLEGAL_ADDRESS" | "CUDA_ERROR_MISALIGNED_ADDRESS"
        | "CUDA_ERROR_INVALID_ADDRESS_SPACE" | "CUDA_ERROR_INVALID_PC"
        | "CUDA_ERROR_ILLEGAL_INSTRUCTION" | "CUDA_ERROR_HARDWARE_STACK_ERROR" | "CUDA_ERROR_ASSERT"
        | "CUDA_ERROR_LAUNCH_FAILED" ->
            reject ~stage ~severity:Schedule_outcome.Compiler_bug
              ~execution_effect:Schedule_outcome.Writes_may_have_occurred detail
        (* Same damage, but the kernel was merely slower than the display driver's watchdog allows —
           that is the candidate's shape, not a codegen bug. *)
        | "CUDA_ERROR_LAUNCH_TIMEOUT" ->
            reject ~stage ~severity:Schedule_outcome.Expected
              ~execution_effect:Schedule_outcome.Writes_may_have_occurred detail
        | _ -> None)
    | Nvrtc.Nvrtc_error { status; message } -> (
        let status = status_name Nvrtc.sexp_of_result status in
        match status with
        (* The generated CUDA C did not compile. Nothing was allocated or launched, and cudajit puts
           nvrtc's compilation log in [message]. [stage] matches the cc backend's, so the blocker
           census groups "our codegen does not compile" across backends.

           Except for a header nvrtc could not open ("cannot open source file", a missing or
           mismatched CUDA include tree), which it reports under this same status but which fails
           every candidate alike ([C_syntax.missing_include], ahrefs/ocannl#1387).

           This status only. [NVRTC_ERROR_BUILTIN_OPERATION_FAILURE] in particular stays
           unclassified: it reports nvrtc failing on its own builtins, which an incomplete or
           mismatched CUDA installation reproduces for every candidate — precisely the
           fails-identically class this classifier must let propagate. *)
        | "NVRTC_ERROR_COMPILATION" when not (C_syntax.missing_include message) ->
            reject ~stage:"compiler" ~severity:Schedule_outcome.Compiler_bug
              ~execution_effect:Schedule_outcome.No_device_writes
              [%string
                "OCANNL cuda backend: generated code failed to compile (%{status}).\n\
                 This is a bug in OCANNL. Please file an issue with the generated .cu file.\n\
                 nvrtc output:\n\
                 %{message}"]
        | _ -> None)
    | _ -> None
end

(* Compute capability and device limits require a device query. The running driver identifies itself
   in procfs even before the backend initializes. *)
let host_capabilities () =
  [
    ( "cuda_include",
      (* The headers kernels include, read off the text that includes them. *)
      Utils.capability_dir
        ~requires:
          (Cuda_like_config.Cuda.prelude_headers () @ Cuda_like_config.Cuda.conditional_headers ())
        (List.find_map (cuda_include_options ()) ~f:(String.chop_prefix ~prefix:"-I")) );
  ]
  @ Option.to_list
      (Option.map (driver_build ()) ~f:(fun version -> ("cuda_driver_version", version)))
