(** Bindings to the AMD HIP runtime (the `amdhip64` library), mirroring the API of the [Cuda]
    module from the `cudajit` package.

    HIP's module / kernel-launch API deliberately mirrors the CUDA driver API, so most functions
    correspond 1:1. See:
    {{:https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api_reference.html}
     the HIP runtime API reference}.

    Finalizers suppress all exceptions, including those from {!hip_call_hook}, because they would
    otherwise surface at an unrelated allocation. This includes [Sys.Break], so an interrupt
    delivered during finalization can be lost. To observe cleanup errors, call {!Deviceptr.mem_free},
    {!Stream.mem_free}, {!Graph.destroy} or {!Graph.exec_destroy} directly. For stream
    cleanup, see {!Stream.destroy}.
    Do not call {!Device.primary_ctx_release} for a reference from {!Context.get_primary}.
    Its finalizer always attempts the release.

    While a graph capture begun by {!Graph.begin_capture} is open, on any thread and in any mode,
    finalizers release only contexts and capturing streams: see {!Graph.begin_capture}.

    A finalizer that the program attaches to a value of this library with [Gc.finalise] can make the
    value reachable again, but that does not stop this library's finalizer: OCaml runs both after the
    same collection, usually the program's first. So do not use the value in such a finalizer, or
    after it, unless a capture stays open until the finalizers of that collection have run. Then the
    value was not released and is as good as new, except for a context or a capturing stream.
    None of this concerns a {!Module.t}, a {!Module.func} or a pointer from {!Module.get_global}:
    the module is unloaded only once no finalizer can make any of them reachable again.

    Differences from `cudajit` worth knowing:
    - Device pointers are [void*] on the AMD platform; {!Deviceptr.t} still supports byte-offset
      arithmetic.
    - Peer-to-peer copies take device ordinals ({!Device.t}) instead of contexts.
    - Contexts are deprecated in HIP in favor of the current device ({!Device.set_current}); the
      {!Context} module is provided for CUDA-driver-API-style code and works with primary contexts.
    - Events do not support the CUDA "external" record/wait flags. *)

type result
(** See
    {{:https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/global_defines_enums_structs_files/global_enum_and_defines.html}
     enum hipError_t}. *)

val sexp_of_result : result -> Sexplib0.Sexp.t

exception Hip_error of { status : result; message : string }
(** Error codes returned by HIP functions are converted to exceptions. The message stores a
    snake-case variant of the offending HIP function name (see {!Hip_ffi.Bindings.Functions} for
    the direct function bindings). *)

exception Use_after_free of { func : string; arg : string }
(** Raised instead of calling HIP when argument [arg] of function [func] was already released: a
    freed {!Deviceptr.t}, a destroyed {!Stream.t}, or a destroyed {!Graph.t} / {!Graph.exec}. *)

exception
  Library_not_found of {
    library : string;  (** E.g. ["the HIP runtime (amdhip64)"]. *)
    built_against : string;  (** The HIP version hipjit was built against, e.g. ["7.1"]. *)
    attempts : (string * string) list;
        (** Each location tried, with why it did not work; in search order. *)
  }
(** hipjit does not link the HIP runtime: it loads it on the first call that needs it, so an
    executable linking hipjit starts whether or not the runtime is installed. When it cannot be
    found, that call raises [Library_not_found] (the same exception as
    {!Hiprtc.Library_not_found}; it has a registered printer). Search order: on Windows the
    system's DLL search first (the display driver installs the runtime in [System32]); then the
    SDK named by [HIP_PATH] at run time, the SDK hipjit was built against, on Windows every
    [%ProgramFiles%\AMD\ROCm\<version>], and the system's default search. Only a runtime of the
    major HIP version hipjit was built against is accepted. See {!Hipjit_loader}. *)

val library_available : unit -> bool
(** Whether the HIP runtime library can be loaded (loading it if not loaded yet). Never raises.
    Says nothing about devices: see {!init} and {!Device.get_count}. *)

val is_success : result -> bool

val error_name : result -> string
(** The name of the error, as reported by [hipGetErrorName]. *)

val error_string : result -> string
(** The description of the error, as reported by [hipGetErrorString]. *)

val hip_call_hook : (message:string -> status:result -> unit) option ref
(** When set, the callback is invoked after every HIP call with the function name (converted to
    snake case) and its status, before errors are raised as exceptions. Useful for logging.
    [hipGetStreamDeviceId], which returns no status, is reported as a success. So is a query of an
    event or a stream ([hipEventQuery], [hipStreamQuery]) that HIP answers with
    [HIP_ERROR_NOT_READY]: the work is still pending, which is no error. The calls behind
    {!error_name} and {!error_string} are not reported, so that the hook can use these functions.

    The hook can raise. If it does so after the driver created something, the constructor attempts
    to release the new resource immediately and propagates the hook's exception, even if the release
    fails or its hook raises too. This holds for {!Context.create}, {!Context.get_primary},
    {!Module.load_data_ex}, {!Deviceptr.mem_alloc}, {!Stream.create}, {!Stream.mem_alloc},
    {!Event.create}, {!Delimited_event.record}, {!Graph.end_capture} and {!Graph.instantiate}. A
    refusal by the driver creates nothing, so nothing is released. Any other call that succeeded
    keeps its effect when the hook raises.

    The hook can also change the current device. These releases neither depend on it nor change
    it. But a hook that runs inside a finalizer must leave the current device as it found it: a
    finalizer can run at any allocation, also between a change of the device and the call that the
    change is for.

    The calls behind a free on {!Stream.no_stream} (see {!Stream.mem_free}) are reported only after
    the last of them, when the previous device is current again. *)

val init : ?flags:int -> unit -> unit
(** Must be called before any other function. [flags] must be [0]. See
    {{:https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/initialization_and_version.html}
     hipInit}. *)

val driver_get_version : unit -> int
(** [hipDriverGetVersion]. NOTE: on AMD this returns [HIP_VERSION], i.e. the version of the HIP
    runtime library -- {e not} the identity of the independently installed kernel / display
    driver. For that, see {!Provenance.driver}. *)

val runtime_get_version : unit -> int
(** The HIP runtime version. *)

(** Managing a GPU device and its primary context. *)
module Device : sig
  type t

  val sexp_of_t : t -> Sexplib0.Sexp.t

  val get_count : unit -> int
  (** The number of visible HIP devices. *)

  val get : ordinal:int -> t
  (** The device at the given position. *)

  val get_ordinal : t -> int
  (** The inverse of {!get}: on HIP, devices are identified by their ordinal. *)

  val primary_ctx_release : t -> unit
  (** Has no effect on the AMD platform, "by design" according to HIP's header: the primary context
      lives as long as the process, and the last release destroys nothing (see
      {!primary_ctx_reset}). Note: {!Context.get_primary} already attaches this to the OCaml GC. *)

  val primary_ctx_reset : t -> unit
  (** Has no effect on the AMD platform, unlike in CUDA: HIP returns success and leaves the primary
      context as it was, at the same address. Memory (also from {!Stream.mem_alloc}), events,
      modules, streams and graphs all survive. They stay usable, their clean-ups still have to
      reach HIP, and no newer memory can have got the address of an older allocation. To give memory
      back, free it.

      This was observed on ROCm 7.1 (Linux, a discrete GPU), and HIP's published sources for ROCm
      6.0, 6.4, 7.1 and 7.2 agree. hipjit relies on it: clean-ups do not check for a reset. It does
      not bind [hipDeviceReset], which does destroy what the device holds; do not use values from
      before such a call by other code, nor let them be finalized after it. *)

  val get_free_and_total_mem : unit -> int * int
  (** Gets the free memory of the current device, and its total memory; in bytes. *)

  val total_mem : t -> int
  (** The device's total memory in bytes. *)

  val set_current : t -> unit
  (** Sets the current device for the calling host thread ([hipSetDevice]). This is the idiomatic
      HIP alternative to context management. *)

  val get_current : unit -> t
  (** The current device for the calling host thread. *)

  val can_access_peer : dst:t -> src:t -> bool
  (** Whether [dst] can directly access the memory of [src]. *)

  val enable_peer_access : ?flags:int -> t -> unit
  (** Enables the {e current} device to access the memory of the given peer device. [flags] must
      be [0]. *)

  val disable_peer_access : t -> unit
  (** Disables the current device's access to the memory of the given peer device. *)

  type attributes = {
    name : string;  (** The device's marketing name, e.g. "AMD Radeon(TM) 8060S Graphics". *)
    gcn_arch_name : string;
        (** The GPU architecture name, e.g. "gfx1151"; pass to hiprtc as
            [--offload-arch=<gcn_arch_name>]. *)
    total_global_mem : int;
    shared_mem_per_block : int;
    regs_per_block : int;
    warp_size : int;  (** The wavefront size: 32 on RDNA GPUs, 64 on CDNA/GCN GPUs. *)
    max_threads_per_block : int;
    max_threads_dim : int * int * int;
    max_grid_size : int * int * int;
    clock_rate : int;  (** In kilohertz. *)
    total_const_mem : int;
    compute_capability_major : int;
    compute_capability_minor : int;
    multiprocessor_count : int;  (** The number of compute units. *)
    integrated : bool;  (** APU vs. discrete GPU. *)
    can_map_host_memory : bool;
    compute_mode : int;
    concurrent_kernels : bool;
    pci_bus_id : int;
    pci_device_id : int;
    pci_domain_id : int;
    async_engine_count : int;
    unified_addressing : bool;
    memory_clock_rate : int;  (** In kilohertz. *)
    memory_bus_width : int;  (** In bits. *)
    l2_cache_size : int;
    max_threads_per_multiprocessor : int;
    shared_mem_per_multiprocessor : int;
    managed_memory : bool;
    is_multi_gpu_board : bool;
    host_native_atomic_supported : bool;
    pageable_memory_access : bool;
    concurrent_managed_access : bool;
    cooperative_launch : bool;
    cooperative_multi_device_launch : bool;
    memory_pools_supported : bool;
        (** Whether the device supports [hipMallocAsync] ({!Stream.mem_alloc}). *)
    max_shared_memory_per_multiprocessor : int;
    clock_instruction_rate : int;  (** HIP only: timer frequency of device-side "clock*". *)
    is_large_bar : bool;  (** HIP only. *)
    asic_revision : int;  (** HIP only. *)
  }

  val sexp_of_attributes : attributes -> Sexplib0.Sexp.t

  val get_attributes : t -> attributes
  (** The device's properties, from [hipGetDeviceProperties]. *)
end

(** Identity of the software, driver and firmware stack the process actually runs on, beyond what
    the HIP version numbers convey. Intended for keying caches of measurements (e.g. kernel
    timings) that an update of any of these inputs can invalidate: on AMD, {!driver_get_version}
    reports the HIP runtime version, and the ROCm components (the runtime, hiprtc, comgr, LLVM, the
    HSA runtime, the kernel driver and firmware) are often packaged and updated independently --
    e.g. a distribution can update [libamd_comgr] or [libLLVM] without changing
    [hipRuntimeGetVersion] or [hiprtcVersion]. For the header files a compilation read, see
    {!Hiprtc.compile_to_code_with_includes}.

    Contract for unavailable metadata: none of these functions raises; a query that is not
    supported on the platform, or whose source is unreadable, contributes no entries (an empty
    list in the worst case). Entries come in a deterministic order, so equal inputs yield equal
    results. Callers that need content identity should fingerprint the returned file paths
    themselves (e.g. size and mtime, or a hash). *)
module Provenance : sig
  type library = {
    component : string;
        (** One of ["amdhip64"], ["hiprtc"], ["hiprtc-builtins"], ["amd_comgr"], ["llvm"],
            ["clang-cpp"], ["hsa-runtime64"], ["hsakmt"], ["drm_amdgpu"],
            ["rocprofiler-register"]. *)
    path : string;
        (** The file the process actually mapped (e.g.
            [/usr/lib/x86_64-linux-gnu/libamdhip64.so.7.1.52801]), suitable for fingerprinting:
            on Linux it comes from [/proc/self/maps] (symlinks resolved) and is reported only
            while that path still names the very file that is mapped -- same device and inode,
            not deleted. A library an upgrade replaced after the process loaded it is therefore
            omitted rather than reported under the new file's path. On Windows, the loaded
            module's file name (Windows keeps loaded DLLs from being overwritten). *)
  }

  val sexp_of_library : library -> Sexplib0.Sexp.t

  val loaded_libraries : unit -> library list
  (** The HIP-stack shared objects currently mapped into the process (Linux: [dl_iterate_phdr];
      Windows: [EnumProcessModules]), sorted by component. This reports what the loader selected,
      not what a search path suggests.

      hipjit loads the HIP runtime and hiprtc at their first use; this function first loads both
      (when they can be found), so that they are reported whatever was called before.

      NOTE: other components are loaded lazily too -- hiprtc loads comgr (and through it LLVM) on
      the first compilation -- so query this after the first compilation to observe the full set. *)

  val all_loaded_libraries : unit -> string list
  (** All shared objects mapped into the process, unfiltered. *)

  val driver : unit -> (string * string) list
  (** Host-wide kernel / display driver identity.

      - Linux: ["kernel_release"] and ["kernel_version"] (the in-tree [amdgpu] driver is versioned
        with the kernel; the latter distinguishes rebuilds of the same release),
        ["amdgpu_version"] (only present for an out-of-tree DKMS [amdgpu] driver), and
        ["amdgpu_srcversion"] (the checksum of the loaded [amdgpu] module's sources).
      - Windows: for each AMD display adapter driver in the registry (the display device class),
        ["display/<subkey>/<field>"] for [<field>] among [DriverDesc], [DriverVersion],
        [DriverDate], [RadeonSoftwareVersion], [MatchingDeviceId]. *)

  val device_firmware : Device.t -> (string * string) list
  (** Per-device firmware identity; no entries if the device's properties cannot be queried.
      Linux, from the device's PCI sysfs directory:
      ["vbios_version"] and ["fw_version/<block>"] (e.g. [fw_version/mec_fw_version]) for each
      firmware block [amdgpu] exposes. Windows: no entries (the AMD display driver package bundles
      the firmware, so {!driver}'s [DriverVersion] covers it). *)
end

(** All of HIP's context management functionality. Note that contexts are deprecated on the AMD
    platform in favor of the current device: this module is provided for compatibility with
    CUDA-driver-API-style code (cudajit); it works with primary contexts. *)
module Context : sig
  type t

  val sexp_of_t : t -> Sexplib0.Sexp.t

  type flag =
    | SCHED_AUTO
    | SCHED_SPIN
    | SCHED_YIELD
    | SCHED_BLOCKING_SYNC
    | SCHED_MASK
    | MAP_HOST  (** Always allowed on ROCm. *)
    | LMEM_RESIZE_TO_MAX  (** Silently ignored on ROCm. *)

  val sexp_of_flag : flag -> Sexplib0.Sexp.t

  type flags = flag list

  val sexp_of_flags : flags -> Sexplib0.Sexp.t

  val create : flags -> Device.t -> t
  (** NOTE: on HIP this is deprecated; prefer {!get_primary}, which stands for the same device and
      never touches the context stack, not even when its result is garbage-collected.

      Creating the context also pushes it on the thread's context stack. The context is destroyed
      when it is garbage-collected, or at once if {!hip_call_hook} raises after the creation. HIP
      has one context per device, and destroying it pops the top of the stack if that is the same
      device's context, whoever pushed it. So the caller's stack can change. In particular:
      - The garbage collector destroys the context at an arbitrary time, and on the stack of
        whichever thread runs the finalizer. An entry of that thread's for the same device is popped
        when it is on top, for example if the context itself was already popped. If another device's
        context is on top, nothing is popped, and the context's own entry stays if it is still there.
      - If the hook popped the new context and raises, an entry of the caller's for the same device
        is popped too when it is on top.
      - If the hook raises and leaves another device's context above the new one, the new context
        stays on the stack below it.

      If the hook raises but left the stack alone, the stack is as before the call.

      Destroying the context never changes the current device. A lost entry shows up later: a
      {!pop_current} returns the entry below it, or raises {!Hip_error} if there is none. *)

  val get_primary : Device.t -> t
  (** The primary context of the given device, retained. The primary context reference is released
      when the result is garbage-collected. Note: on HIP, unlike CUDA, the primary context is
      automatically initialized by runtime-style calls, so this is mostly useful for
      {!set_current} / {!push_current} idioms. *)

  val get_device : unit -> Device.t
  (** The device of the current context. *)

  val pop_current : unit -> t
  (** Detaches the top context from the current thread's stack and returns it. *)

  val get_current : unit -> t
  val push_current : t -> unit
  val set_current : t -> unit

  val synchronize : unit -> unit
  (** Blocks until all the current device's tasks complete ([hipDeviceSynchronize]; HIP deprecates
      [hipCtxSynchronize], for primary-context usage the semantics coincide). *)

  type limit = STACK_SIZE | PRINTF_FIFO_SIZE | MALLOC_HEAP_SIZE

  val sexp_of_limit : limit -> Sexplib0.Sexp.t

  val set_limit : limit -> int -> unit
  (** Note: on HIP, limits are scoped to the current device rather than a context. *)

  val get_limit : limit -> int
end

(** A device pointer with associated use-after-free protection and byte-offset arithmetic. *)
module Deviceptr : sig
  type t
  (** A pointer to device memory. An operation on a pointer keeps it alive until its HIP call has
      returned, also when the program does not use the pointer again, so a finalizer cannot free the
      memory before that. The work of an asynchronous operation can still be pending then: see
      {!Stream.memcpy_H_to_D}. *)

  val sexp_of_t : t -> Sexplib0.Sexp.t

  type region = { base : t; offset_bytes : int }
  (** A sub-region of a device allocation, for use as a kernel argument (see
      {!Stream.kernel_param.Tensor_at}). *)

  val offset : t -> bytes:int -> region
  val region_of : t -> region
  val equal : t -> t -> bool
  val hash : t -> int
  val string_of : t -> string

  val mem_alloc : size_in_bytes:int -> t
  (** The finalizer attempts to free the memory if it hasn't already been freed. It ignores
      exceptions from the free, including driver errors and exceptions from {!hip_call_hook}.

      If {!hip_call_hook} raises after the allocation, the memory is freed immediately. If the
      driver refuses that free, a finalizer retries it. *)

  val is_freed : t -> bool
  (** [is_freed ptr] reads the binding's flag. It is true while a free is in progress and stays
      true on success, even if {!hip_call_hook} raises. With exclusive access, a caller catching
      an exception from {!mem_free} can retry if the flag is false. This snapshot neither
      synchronizes concurrent access nor checks whether HIP still owns the allocation. *)

  val mem_free : t -> unit
  (** While a free is in progress or after it succeeds, another free returns immediately and
      operations checking the handle raise {!Use_after_free}. A non-success status clears the
      flag before {!hip_call_hook} runs, allowing a later call or the finalizer to retry. *)

  val alloc_and_memcpy : ('a, 'b, 'c) Bigarray.Genarray.t -> t
  (** Combines {!mem_alloc} and {!memcpy_H_to_D}. *)

  val memcpy_H_to_D :
    ?host_offset:int ->
    ?length:int ->
    ?dst_offset:int ->
    dst:t ->
    src:('a, 'b, 'c) Bigarray.Genarray.t ->
    unit ->
    unit
  (** Copies the bigarray (or its interval) into the device memory. [host_offset] and [length]
      are in numbers of elements; [dst_offset] is in bytes. NOTE: [host_offset] requires
      [length]. The bigarray is kept alive until the HIP call returns, which is as long as the copy
      uses it. *)

  val memcpy_H_to_D_unsafe : dst:t -> src:unit Ctypes.ptr -> size_in_bytes:int -> unit
  (** Raw pointer variant of {!memcpy_H_to_D}. *)

  val memcpy_D_to_H :
    ?host_offset:int ->
    ?length:int ->
    ?src_offset:int ->
    dst:('a, 'b, 'c) Bigarray.Genarray.t ->
    src:t ->
    unit ->
    unit
  (** Copies from the device memory into the bigarray (or its interval). [host_offset] and
      [length] are in numbers of elements; [src_offset] is in bytes. The bigarray is kept alive
      until the HIP call returns, which is as long as the copy uses it. *)

  val memcpy_D_to_H_unsafe : dst:unit Ctypes.ptr -> src:t -> size_in_bytes:int -> unit
  (** Raw pointer variant of {!memcpy_D_to_H}. *)

  val memcpy_D_to_D :
    ?kind:('a, 'b) Bigarray.kind ->
    ?length:int ->
    ?size_in_bytes:int ->
    ?dst_offset:int ->
    ?src_offset:int ->
    dst:t ->
    src:t ->
    unit ->
    unit
  (** Copies between two device allocations (or their intervals) on the same device. Provide
      either both [kind] and [length], or just [size_in_bytes]; the offsets are in bytes. *)

  val memcpy_peer :
    ?kind:('a, 'b) Bigarray.kind ->
    ?length:int ->
    ?size_in_bytes:int ->
    ?dst_offset:int ->
    ?src_offset:int ->
    dst:t ->
    dst_device:Device.t ->
    src:t ->
    src_device:Device.t ->
    unit ->
    unit
  (** Copies between memory on two different devices. Provide either both [kind] and [length], or
      just [size_in_bytes]; the offsets are in bytes. Note: unlike CUDA, HIP identifies peers by
      device rather than by context. *)

  val memset_d8 : ?offset:int -> t -> Unsigned.uchar -> length:int -> unit
  (** Sets the [length] bytes at (offset bytes from) the device pointer to the given value. *)

  val memset_d16 : ?offset:int -> t -> Unsigned.ushort -> length:int -> unit
  (** Sets [length] 16-bit values; [offset] is in bytes and must be 2-byte aligned. *)

  val memset_d32 : ?offset:int -> t -> int -> length:int -> unit
  (** Sets [length] 32-bit values; [offset] is in bytes and must be 4-byte aligned. *)
end

(** Loading of compiled code objects, and kernel retrieval. *)
module Module : sig
  type func
  (** A kernel extracted from a loaded module. The value retains its module, so the module is not
      unloaded while the kernel is reachable (or queued on a stream), also when a finalizer made it
      reachable again. *)

  val sexp_of_func : func -> Sexplib0.Sexp.t

  type t

  val sexp_of_t : t -> Sexplib0.Sexp.t

  (** NOTE: on the AMD platform, [hipModuleLoadDataEx] ignores most JIT options; they are accepted
      for CUDA-driver-API compatibility. *)
  type jit_option =
    | MAX_REGISTERS of int
    | THREADS_PER_BLOCK of int
    | OPTIMIZATION_LEVEL of int
    | GENERATE_DEBUG_INFO of bool
    | LOG_VERBOSE of bool
    | GENERATE_LINE_INFO of bool
    | FAST_COMPILE of bool
    | POSITION_INDEPENDENT_CODE of bool
    | MIN_CTA_PER_SM of int
    | MAX_THREADS_PER_BLOCK of int

  val sexp_of_jit_option : jit_option -> Sexplib0.Sexp.t

  val load_data_ex : Hiprtc.compile_to_code_result -> jit_option list -> t
  (** Loads the compiled code object into the current device. The module is unloaded when the
      result is garbage-collected, and not while the result, a {!func} of it or a pointer from
      {!get_global} is reachable. *)

  val load_data : Hiprtc.compile_to_code_result -> t
  (** Same as {!load_data_ex} with no options. *)

  val get_function : t -> name:string -> func
  (** Retrieves the kernel with the given name (as compiled, i.e. the [extern "C"] name or the
      mangled name) from the module. *)

  type function_attribute = Hip_ffi.Bindings_types.hip_function_attribute =
    | HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
    | HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
    | HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES
    | HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
    | HIP_FUNC_ATTRIBUTE_NUM_REGS
    | HIP_FUNC_ATTRIBUTE_PTX_VERSION
    | HIP_FUNC_ATTRIBUTE_BINARY_VERSION
    | HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA
    | HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    | HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
    | HIP_FUNC_ATTRIBUTE_UNCATEGORIZED of int64

  val sexp_of_function_attribute : function_attribute -> Sexplib0.Sexp.t

  val get_function_attribute : func -> function_attribute -> int
  (** [hipFuncGetAttribute] on a linked kernel. The attribute of most interest to a code generator
      is [HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]: the kernel's private (scratch) segment size per
      work-item. The compiler decides it, and the runtime only validates it at dispatch — by which
      point an over-budget kernel aborts the queue rather than failing gracefully. Querying it
      after linking lets a caller decline such a kernel before it is ever launched. *)

  val occupancy_max_active_blocks_per_multiprocessor :
    ?shared_mem_bytes:int -> ?disable_caching_override:bool -> func -> block_size:int -> int
  (** [hipModuleOccupancyMaxActiveBlocksPerMultiprocessor], the counterpart of CUDA's
      [cuOccupancyMaxActiveBlocksPerMultiprocessor]: how many blocks of [block_size] work-items can
      be resident on one compute unit at once, given the kernel's register and shared-memory
      demands. Multiply by the device's [multiprocessor_count] ({!Device.get_attributes}) to size a
      persistent-block grid, or compare against the device's per-CU work-item ceiling for an
      occupancy ratio.

      [shared_mem_bytes] is the dynamic shared memory per block the kernel would be launched with
      (default [0]), same quantity as {!Stream.launch_kernel}'s [~shared_mem_bytes].
      [disable_caching_override] (default [false]) switches to the [...WithFlags] entry point with
      [hipOccupancyDisableCachingOverride]. The AMD runtime accepts the flag but currently ignores
      it (the query returns the same answer as the default), so it is only worth passing for
      source compatibility with CUDA code that sets
      [CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE]. *)

  val occupancy_max_potential_block_size :
    ?shared_mem_bytes:int -> ?block_size_limit:int -> func -> int * int
  (** [hipModuleOccupancyMaxPotentialBlockSize], the counterpart of CUDA's
      [cuOccupancyMaxPotentialBlockSize]: returns [(min_grid_size, block_size)], a block size that
      achieves the maximum potential occupancy for the kernel, and the minimum grid size needed to
      fill the device with blocks of that size.

      [shared_mem_bytes] is the dynamic shared memory per block (default [0]); [block_size_limit]
      caps the block size, with [0] (the default) meaning no limit beyond the kernel's own. *)

  val get_global : t -> name:string -> Deviceptr.t * Unsigned.size_t
  (** Retrieves the device pointer and size of the [__device__] global variable with the given
      name. The result does not own its memory (freeing it is a no-op for the module's lifetime;
      do not call [mem_free] on it). The memory belongs to the module. The pointer retains the
      module, so the module is not unloaded while the pointer is reachable. *)
end

(** A stream (queue) of asynchronous operations on a specific device, with kernel-argument
    lifetime bookkeeping and {!Delimited_event} ownership. *)
module Stream : sig
  type t

  val sexp_of_t : t -> Sexplib0.Sexp.t

  val no_stream : t
  (** The NULL stream, which is the main synchronization stream of a device. *)

  val create : ?non_blocking:bool -> ?lower_priority:int -> unit -> t
  (** Creates a stream on the current device. [non_blocking] means the stream does not synchronize
      with the NULL stream. Streams with higher [lower_priority] numbers are lower priority. The
      stream is destroyed (after synchronizing it) when the result is garbage-collected.
      If {!hip_call_hook} raises after successful creation, cleanup is attempted immediately
      and the original exception is re-raised. Failed creation leaves no stream counted. *)

  val destroy : t -> unit
  (** Attempts synchronization, release of each owned event, removal from the live count and
      driver destruction, even when an earlier step raises. Only the first call takes effect,
      including calls from a hook or the finalizer. Do not enqueue further work once destruction
      starts.

      A direct call re-raises the first exception after cleanup, including [Hip_error] from
      synchronization or {!hip_call_hook}. The finalizer suppresses all exceptions.
      A successful synchronization releases retained arguments even if its hook raises.
      If HIP fails to confirm completion, the binding keeps outstanding arguments and launched
      graph executables alive for the rest of the process, since work may outlive the stream.
      In that case each owned event is synchronized separately before release. If that wait
      also fails, the event remains usable and its finalizer takes over cleanup.

      If {!mem_free} or the finalizer of one of the stream's allocations is freeing at the same
      time, the driver destruction happens when that free is done, and {!mem_free} raises its error.

      Once destruction starts, every function that would pass the stream to HIP raises
      {!Use_after_free} instead, also when called from a hook during the destruction. Only
      {!mem_free} still works. This is no protection from another domain: except for {!mem_free},
      the caller must ensure that no operation on the stream is running when it is destroyed.

      Destroying {!no_stream} is a no-op. *)

  val get_device : t -> Device.t
  val get_device_id : t -> int

  val is_ready : t -> bool
  (** Returns [false] when the stream has pending operations, [true] otherwise (releasing kernel
      argument lifetimes in the latter case). *)

  val synchronize : t -> unit
  (** Blocks until the stream's tasks complete; releases kernel-argument lifetimes and the
      stream's {!Delimited_event}s. *)

  val mem_alloc : t -> size_in_bytes:int -> Deviceptr.t
  (** Stream-ordered allocation ([hipMallocAsync]); requires
      {!Device.attributes.memory_pools_supported}. The finalizer attempts a stream-ordered free
      and ignores exceptions as in {!Deviceptr.mem_alloc}.

      On {!no_stream} the finalizer frees on the default stream of the memory's own device, as
      {!mem_free} does.
      During a graph capture, HIP crashes in that free and in an allocation on {!no_stream}: see
      {!mem_free}. The finalizer waits for a capture begun by {!Graph.begin_capture}, unless another
      thread is already running the finalizer when the capture begins. It does not wait for a capture
      started by other code. In both cases it can crash.

      The allocation does not keep the stream alive. A stream dropped after a launch is finalized
      (see {!create}), which releases the launch's arguments to be collected in turn. Once the
      driver has destroyed the stream (see {!destroy}), the allocation's finalizer uses [hipFree].
      If destruction could not synchronize the stream, that finalizer does not free the memory,
      since work may still use it.

      If {!hip_call_hook} raises after the allocation, the memory is freed immediately:
      stream-ordered, or with [hipFree] on {!no_stream} and once the driver has destroyed the
      stream, synchronized or not. When the hook calls {!destroy} but an earlier free delays the
      driver destruction, the free is still stream-ordered. If the driver refuses the free, a
      finalizer retries it. *)

  val mem_free : t -> Deviceptr.t -> unit
  (** Stream-ordered free with the retry and concurrency rules of {!Deviceptr.mem_free}.
      A successful enqueue leaves {!Deviceptr.is_freed} true.

      On {!no_stream} this frees on the default stream of the device that the memory belongs to,
      whichever device is current and however the memory was allocated. It asks HIP for that device,
      makes it current for the free, and then makes the previous device current again, also when HIP
      refuses the free. If HIP refuses a call before the free, the memory is not freed and the error
      is raised. {!hip_call_hook} hears of all the calls, and if it raises, the first exception is
      raised after the last call is reported. An exception from elsewhere, such as a finalizer that
      runs during the free, never leaves the wrong device current, and never leaves a pointer marked
      as freed that HIP did not free.

      Once the driver has destroyed the stream, this frees by the rule of the allocation's
      finalizer (see {!mem_alloc}): with [hipFree], or not at all if {!destroy} could not
      synchronize the stream. In the latter case {!Deviceptr.is_freed} stays false, and a caller
      who knows that the device is done with the memory can call {!Deviceptr.mem_free}. When
      {!destroy} has returned but an earlier free delays the driver destruction, the free is still
      stream-ordered, whether or not the synchronization succeeded. It is safe to destroy the
      stream on another domain during this call.

      Do not free on {!no_stream} while any stream is capturing a graph, in any mode and on any
      thread: the process ends with a segmentation fault inside HIP, not with an exception. End the
      capture first. {!mem_alloc} on {!no_stream} crashes in the same way. On another stream that is
      not capturing, HIP refuses the free with an error, and it can be retried after the capture.
      The binding does not check for this, since it cannot see a capture started by other code. The
      crash was seen on a gfx1102 device with every ROCm version tried: 6.4.0, 7.0.0, 7.1.0, 7.1.1,
      7.2.0 and 7.2.4. *)

  val memcpy_H_to_D :
    ?host_offset:int ->
    ?length:int ->
    ?dst_offset:int ->
    dst:Deviceptr.t ->
    src:('a, 'b, 'c) Bigarray.Genarray.t ->
    t ->
    unit
  (** Asynchronous version of {!Deviceptr.memcpy_H_to_D}. NOTE: the caller must keep the bigarray
      and the device pointer alive until the copy completes (e.g. until {!synchronize} returns). The
      binding keeps them only until the HIP call returns, which can be before the copy is done. If
      the collector frees the bigarray earlier, HIP reads or writes freed memory, without an error.

      A variable that is still in scope does not keep its value alive after its last use. Use the
      bigarray after the synchronization, for example with [ignore (Sys.opaque_identity src)].

      A copy captured into a graph (see {!Graph.begin_capture}) uses the bigarray's memory at each
      launch of the graph. The graph does not retain the bigarray or the device pointer: keep both
      alive until the last launch completes. *)

  val memcpy_D_to_H :
    ?host_offset:int ->
    ?length:int ->
    ?src_offset:int ->
    dst:('a, 'b, 'c) Bigarray.Genarray.t ->
    src:Deviceptr.t ->
    t ->
    unit
  (** Asynchronous version of {!Deviceptr.memcpy_D_to_H}; same lifetime caveats as
      {!memcpy_H_to_D}. *)

  val memcpy_D_to_D :
    ?kind:('a, 'b) Bigarray.kind ->
    ?length:int ->
    ?size_in_bytes:int ->
    ?dst_offset:int ->
    ?src_offset:int ->
    dst:Deviceptr.t ->
    src:Deviceptr.t ->
    t ->
    unit
  (** Asynchronous version of {!Deviceptr.memcpy_D_to_D}. *)

  val memcpy_peer :
    ?kind:('a, 'b) Bigarray.kind ->
    ?length:int ->
    ?size_in_bytes:int ->
    ?dst_offset:int ->
    ?src_offset:int ->
    dst:Deviceptr.t ->
    dst_device:Device.t ->
    src:Deviceptr.t ->
    src_device:Device.t ->
    t ->
    unit
  (** Asynchronous version of {!Deviceptr.memcpy_peer}. *)

  val memset_d8 : ?offset:int -> Deviceptr.t -> Unsigned.uchar -> length:int -> t -> unit
  val memset_d16 : ?offset:int -> Deviceptr.t -> Unsigned.ushort -> length:int -> t -> unit
  val memset_d32 : ?offset:int -> Deviceptr.t -> int -> length:int -> t -> unit

  type size_t = Unsigned.size_t

  val sexp_of_size_t : size_t -> Sexplib0.Sexp.t

  (** Kernel launch arguments. *)
  type kernel_param =
    | Tensor of Deviceptr.t  (** A device pointer argument. *)
    | Tensor_at of Deviceptr.region  (** A device pointer argument at a byte offset. *)
    | Int of int  (** A C [int] argument. *)
    | Size_t of size_t  (** A C [size_t] argument. *)
    | Single of float  (** A C [float] argument. *)
    | Double of float  (** A C [double] argument. *)

  val sexp_of_kernel_param : kernel_param -> Sexplib0.Sexp.t

  val launch_kernel :
    Module.func ->
    grid_dim_x:int ->
    ?grid_dim_y:int ->
    ?grid_dim_z:int ->
    block_dim_x:int ->
    ?block_dim_y:int ->
    ?block_dim_z:int ->
    shared_mem_bytes:int ->
    t ->
    kernel_param list ->
    unit
  (** Launches the kernel on the stream. [shared_mem_bytes] is the dynamic shared memory size.
      The arguments' lifetimes are retained by the stream until it is synchronized or ready.

      Raises [Invalid_argument] naming the argument and its value if a grid dimension, block
      dimension, or [shared_mem_bytes] is outside the unsigned 32-bit range (0 through 4294967295).
      The check runs before converting the sizes, allocating kernel parameters or calling the
      driver. Zero passes this check.

      HIP separately requires the grid dimension times the block dimension on each axis to be
      less than 2{^32}. This and device-specific launch limits remain the responsibility of the
      caller and the driver. *)

  val total_unreleased_unfinished_delimited_events : t -> int * int * int
  (** Debugging helper: (total, unreleased, unreleased-and-unfinished) delimited events owned by
      the stream. An event is unfinished while {!Delimited_event.query} returns [false], that is,
      while work it captured is still pending. *)

  val get_total_live_streams : unit -> int
  (** Debugging helper: the number of streams created and not yet destroyed. *)
end

(** Events for synchronizing (within) streams, and for timing. *)
module Event : sig
  type t

  val sexp_of_t : t -> Sexplib0.Sexp.t

  val create : ?blocking_sync:bool -> ?enable_timing:bool -> ?interprocess:bool -> unit -> t
  (** The event is destroyed when the result is garbage-collected (there is deliberately no public
      [destroy]: it would double-destroy with the GC finalizer; see also {!Delimited_event}). *)

  val query : t -> bool

  val record : t -> Stream.t -> unit
  (** Captures in the event the contents of the stream at the time of the call. *)

  val synchronize : t -> unit
  (** Blocks until the completion of all work captured in the event. *)

  val wait : Stream.t -> t -> unit
  (** Makes all future work submitted to the stream wait for the event. *)

  val elapsed_time : start:t -> end_:t -> float
  (** In milliseconds (with a resolution of around 1 microsecond); both events must have
      [enable_timing]. *)
end

(** Events optimized for once-per-event synchronization, that are automatically destroyed after
    the first (successful) synchronization. Delimited events are owned by the stream they are
    recorded on: the stream also releases them on {!Stream.synchronize}. An event keeps its stream
    alive until it is released. *)
module Delimited_event : sig
  type t

  val sexp_of_t : t -> Sexplib0.Sexp.t

  val record : ?blocking_sync:bool -> ?interprocess:bool -> Stream.t -> t
  (** Records an event capturing the work scheduled on the stream so far; the event is owned by
      the stream. If recording fails, or {!hip_call_hook} raises or destroys the stream meanwhile,
      the event is destroyed immediately and the stream does not own it. When the hook destroyed the
      stream without raising, {!Use_after_free} is raised. *)

  val query : t -> bool
  (** Returns [true] if the event is released (i.e. already synchronized). *)

  val synchronize : t -> unit
  (** Blocks until the event completes, then destroys (releases) it. No-op if already released. *)

  val wait : Stream.t -> t -> unit
  (** Makes all future work submitted to the stream wait for the event; no-op if the event is
      released. *)

  val is_released : t -> bool
end

(** HIP graphs: capture a sequence of stream operations once, then replay it with a single launch
    call. Mirrors the CUDA graph API (cudajit's [Cuda.Graph]). *)
module Graph : sig
  type t
  (** A captured graph template ([hipGraph_t]), not yet executable. The graph value retains the
      OCaml-side resources of the kernel launches captured into it (kernels — and through them their
      modules — kernel parameters, device pointers), so a {!Stream.synchronize} of the capture
      stream cannot free what a replayed launch still needs. It retains nothing for captured copies:
      the caller must keep their memory alive (see {!Stream.memcpy_H_to_D}). *)

  type exec
  (** An instantiated, executable graph ([hipGraphExec_t]); retains the captured launches'
      resources like {!t}. *)

  val sexp_of_t : t -> Sexplib0.Sexp.t
  val sexp_of_exec : exec -> Sexplib0.Sexp.t

  type capture_mode = GLOBAL | THREAD_LOCAL | RELAXED
  (** [hipStreamCaptureMode]. [GLOBAL] (the HIP default) invalidates the capture on potentially
      unsafe API calls from any thread; [THREAD_LOCAL] restricts that to the capturing thread;
      [RELAXED] imposes no cross-thread restrictions. *)

  val sexp_of_capture_mode : capture_mode -> Sexplib0.Sexp.t

  val begin_capture : ?mode:capture_mode -> Stream.t -> unit
  (** Starts capturing work submitted to the (non-default) stream instead of executing it. [mode]
      defaults to [GLOBAL].

      HIP refuses many releases during a capture, and some of them invalidate it. So while a capture
      is open, on any thread and in any mode, finalizers release only:
      - Contexts, which HIP allows.
      - Capturing streams, since nobody else can end the capture of an unreachable one. The
        destruction ends it, and other captures stay valid.

      Any other garbage is left to a later garbage collection, and released when its finalizer runs
      while no capture is open. Which collection that is, is not specified: the end of a capture
      releases nothing itself, and the next collection can be a minor one, which need not find the
      garbage. If the process exits first, what waits is left to the exit, like every value that is
      still alive then.

      A capture is ended by {!end_capture}, also when that raises for an invalidated or unjoined
      capture, or by {!Stream.destroy} of the capturing stream.

      Waiting for the end of a capture covers none of the following:
      - Captures started by other code, not through this function.
      - A finalizer's release that has already started when a capture begins: on another thread, or
        because {!hip_call_hook} begins the capture when it hears of a call of that release.
      - Memory that {!Stream.mem_alloc} allocated on the capturing stream during the capture. It
        belongs to the graph. Once it is freed after the capture, by the finalizer or explicitly,
        ROCm 7.1 crashes when the graph is instantiated, or refuses to launch it again. Free it by
        {!Stream.mem_free} during the capture.
      - Explicit releases, such as {!Deviceptr.mem_free}, and the releases that {!hip_call_hook}
        describes. They reach HIP during a capture too, and HIP can refuse them. In
        {!Stream.mem_free} on {!Stream.no_stream} it crashes instead, and so it does in
        {!Stream.mem_alloc} there: do neither during a capture. *)

  val end_capture : Stream.t -> t
  (** Ends the capture begun by {!begin_capture} and returns the captured graph. Raises
      [Hip_error] if the capture was invalidated, or if another stream has captured work that no
      event joins back to this stream ([HIP_ERROR_STREAM_CAPTURE_UNJOINED]). The graph value is
      finalized using [hipGraphDestroy]; it can also be released eagerly with {!destroy}.

      A capture that must end on the thread that began it goes on when another thread's call raises.
      An invalidated or unjoined capture ends, and its stream can be used, or captured again, once
      this has raised; so can the other streams of the capture. HIP itself would go on refusing work
      on them, including the stream-ordered frees of their allocations. To prevent that, this begins
      and ends an empty capture on the stream, in one step for finalizers and for the other threads
      of the domain. What remains for the caller to prevent:
      - Another domain must not use the stream during this call, and no HIP call on it may still be
        running on another thread. Such work can end up in the empty capture and be lost.
      - A synchronous copy or memset on another thread can invalidate the empty capture too. The
        stream then goes on refusing work, until {!begin_capture} and this function make an empty
        capture that ends well.

      {!hip_call_hook} hears of the calls for the empty capture after that of the refusal; after an
      unjoined capture they start with a [hipStreamQuery], which HIP refuses. What the hook raises
      for them is suppressed: this raises the refusal, or what the hook raised for it.

      If {!hip_call_hook} raises after the driver ended the capture, the graph is destroyed and the
      stream is no longer capturing: it can be used, or captured again. *)

  val instantiate : t -> exec
  (** Creates an executable graph from a captured graph; the template can be destroyed afterwards.
      The exec value is finalized using [hipGraphExecDestroy]; it can also be released eagerly with
      {!exec_destroy}, but only once no launch of it is pending (synchronize the stream first). *)

  val launch : exec -> Stream.t -> unit
  (** Enqueues the whole captured work sequence on the stream, as one API call. The stream retains
      the exec until it is synchronized (mirroring {!Stream.launch_kernel}'s argument retention),
      so dropping the last reference to a launched exec cannot destroy it while the launch is
      pending. *)

  val destroy : t -> unit
  (** Eagerly destroys the graph template. Idempotent; the finalizer covers the non-eager case. *)

  val exec_destroy : exec -> unit
  (** Eagerly destroys the executable graph. Idempotent; the finalizer covers the non-eager case.
  *)
end
